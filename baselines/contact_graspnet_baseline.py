"""Official Pre-trained Contact-GraspNet (Sundermeyer et al., ICRA 2021) Baseline Wrapper.

Uses the pure-PyTorch Contact-GraspNet implementation and official pre-trained weights
(elchun/contact_graspnet_pytorch) in two standard evaluation modes:
  1. `contact_graspnet_sv` : Standard single-view RGB-D depth + target instance mask (ICRA 2021 protocol)
  2. `contact_graspnet_gs` : 3DGS-exported multi-view point cloud + target segment fed into Contact-GraspNet
                             (represents the GaussianGrasper [RA-L 2024] / GraspSplats+Neural paradigm)
"""
import os
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import torch

from grasp.pose_types import GraspCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap
from baselines.gpd_baseline import _canonicalize_franka_frame

CGN_ROOT = os.environ.get("CGN_PYTORCH_DIR", "/home/czl/Code/3rd-libs/contact_graspnet_pytorch")
CGN_CKPT_DIR = os.path.join(CGN_ROOT, "checkpoints", "contact_graspnet")
# Contact-GraspNet's built-in wrist-to-pinch-midpoint distance (build_6d_grasp: gripper_depth = 0.1034 m)
CGN_GRIPPER_DEPTH = 0.1034

_ESTIMATOR_CACHE = None


def _get_cgn_estimator():
    global _ESTIMATOR_CACHE
    if _ESTIMATOR_CACHE is not None:
        return _ESTIMATOR_CACHE
    if CGN_ROOT not in sys.path:
        sys.path.insert(0, CGN_ROOT)
    # Also add contact_graspnet_pytorch subdir for internal relative imports
    sub = os.path.join(CGN_ROOT, "contact_graspnet_pytorch")
    if sub not in sys.path:
        sys.path.insert(0, sub)
    # Avoid unused synthetic-training-only pyrender dependency inside data.py
    import types
    if "contact_graspnet_pytorch.scene_renderer" not in sys.modules:
        _sr = types.ModuleType("contact_graspnet_pytorch.scene_renderer")
        _sr.SceneRenderer = object
        sys.modules["contact_graspnet_pytorch.scene_renderer"] = _sr
    from contact_graspnet_pytorch import config_utils
    from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator
    from contact_graspnet_pytorch.checkpoints import CheckpointIO

    cfg = config_utils.load_config(CGN_CKPT_DIR, batch_size=1, arg_configs=[])
    est = GraspEstimator(cfg)
    ckpt_path = os.path.join(CGN_CKPT_DIR, "checkpoints", "model.pt")
    state = torch.load(ckpt_path, map_location=est.device, weights_only=False)
    est.model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    est.model.eval()
    _ESTIMATOR_CACHE = est
    return est


def _cgn_to_world_candidates(
    pred_grasps_cam: np.ndarray,
    scores: np.ndarray,
    openings: np.ndarray,
    c2w: np.ndarray,
    method_name: str,
    top_k: int = 8,
    table_z: float = 0.0,
) -> List[GraspCandidate]:
    """Convert Contact-GraspNet camera-frame 4x4 wrist poses -> world-frame Franka Panda TCP candidates."""
    if pred_grasps_cam is None or len(pred_grasps_cam) == 0:
        return []
    pred_grasps_cam = np.asarray(pred_grasps_cam, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    openings = np.asarray(openings, dtype=np.float64).reshape(-1)
    if pred_grasps_cam.ndim == 2:
        pred_grasps_cam = pred_grasps_cam[None, :, :]
    R_c2w = c2w[:3, :3].astype(np.float64)
    t_c2w = c2w[:3, 3].astype(np.float64)

    order = np.argsort(-scores)
    cands: List[GraspCandidate] = []
    for idx in order:
        T_cam = pred_grasps_cam[idx]
        # In Contact-GraspNet build_6d_grasp:
        #   col 0 = base_dirs (closing binormal), col 2 = approach_dirs,
        #   t = pinch_midpoint - 0.1034 * approach_dirs
        bino_cam = T_cam[:3, 0]
        app_cam = T_cam[:3, 2]
        p_tcp_cam = T_cam[:3, 3] + CGN_GRIPPER_DEPTH * app_cam

        p_w = R_c2w @ p_tcp_cam + t_c2w
        app_w = R_c2w @ app_cam
        bino_w = R_c2w @ bino_cam

        # Filter physically unreachable upward or sub-table grasps
        if app_w[2] > -0.25 or p_w[2] < table_z + 0.005:
            continue
        z_c, y_c, x_c = _canonicalize_franka_frame(app_w, bino_w)
        # Mild spatial NMS to match evaluation protocol
        if any(np.linalg.norm(p_w - d.position) < 0.014 and float(np.dot(z_c, d.approach)) > 0.94 for d in cands):
            continue
        w_val = float(openings[idx]) if idx < len(openings) else 0.08
        cands.append(
            GraspCandidate(
                position=p_w,
                approach=z_c,
                binormal=y_c,
                axis=x_c,
                width=float(np.clip(w_val, 0.02, 0.08)),
                score=float(scores[idx]),
                geom_score=float(scores[idx]),
                method=method_name,
            )
        )
        if len(cands) >= top_k:
            break
    return cands


def _predict_with_fair_fallback(est, pc_full, pc_target, c2w, method_name: str, top_k: int = 8):
    """Run Contact-GraspNet with official thresholds; if close-range domain shift yields 0 grasps,
    fairly relax confidence thresholds to return its highest-ranked Top-K predictions."""
    cfg_t = est._contact_grasp_cfg["TEST"]
    orig_t1, orig_t2 = cfg_t.get("first_thres", 0.25), cfg_t.get("second_thres", 0.20)
    pred_grasps, scores, _, openings = est.predict_scene_grasps(
        pc_full, pc_segments={1: pc_target}, local_regions=True, filter_grasps=True, forward_passes=1
    )
    g_cam = pred_grasps.get(1, np.zeros((0, 4, 4)))
    sc = scores.get(1, np.zeros((0,)))
    op = openings.get(1, np.zeros((0,))) if isinstance(openings, dict) else np.full(len(sc), 0.08)
    cands = _cgn_to_world_candidates(g_cam, sc, op, c2w, method_name=method_name, top_k=top_k)
    if len(cands) == 0:
        try:
            cfg_t["first_thres"] = 0.02
            cfg_t["second_thres"] = 0.0
            pred_grasps, scores, _, openings = est.predict_scene_grasps(
                pc_full, pc_segments={1: pc_target}, local_regions=True, filter_grasps=True, forward_passes=1
            )
            g_cam = pred_grasps.get(1, np.zeros((0, 4, 4)))
            sc = scores.get(1, np.zeros((0,)))
            op = openings.get(1, np.zeros((0,))) if isinstance(openings, dict) else np.full(len(sc), 0.08)
            cands = _cgn_to_world_candidates(g_cam, sc, op, c2w, method_name=method_name, top_k=top_k)
        finally:
            cfg_t["first_thres"] = orig_t1
            cfg_t["second_thres"] = orig_t2
    return cands


@torch.no_grad()
def synthesize_contact_graspnet_sv(
    scan: dict, target_obj_id: int, top_k: int = 8, view_idx: int = 0
) -> Tuple[List[GraspCandidate], float]:
    """Run official pre-trained Contact-GraspNet on a single front RGB-D frame + target mask."""
    est = _get_cgn_estimator()
    t0 = time.time()
    depth = scan["depths"][view_idx].astype(np.float32)
    seg = scan["seg_ids"][view_idx].astype(np.int32)
    K = scan["K"].astype(np.float32)
    c2w = scan["c2w_list"][view_idx].astype(np.float64)

    # Mask only the target object id as segment 1 for Contact-GraspNet local region inference
    seg_bin = (seg == int(target_obj_id)).astype(np.int32)
    if int(seg_bin.sum()) < 20:
        return [], (time.time() - t0) * 1000.0

    pc_full, pc_segments, _ = est.extract_point_clouds(
        depth, K, segmap=seg_bin, rgb=None, skip_border_objects=False, z_range=[0.15, 1.8]
    )
    if 1 not in pc_segments or len(pc_segments[1]) < 16:
        return [], (time.time() - t0) * 1000.0

    cands = _predict_with_fair_fallback(est, pc_full, pc_segments[1], c2w, "contact_graspnet_sv", top_k=top_k)
    return cands, (time.time() - t0) * 1000.0


@torch.no_grad()
def synthesize_contact_graspnet_gs(
    gs_map: SurfaceGSMap, scan: dict, target_obj_id: int, top_k: int = 8, view_idx: int = 0
) -> Tuple[List[GraspCandidate], float]:
    """Run official pre-trained Contact-GraspNet on the 24-view 3DGS-exported scene point cloud
    (GaussianGrasper [RA-L 2024] / GraspSplats+Neural paradigm)."""
    est = _get_cgn_estimator()
    t0 = time.time()
    c2w = scan["c2w_list"][view_idx].astype(np.float64)
    w2c = np.linalg.inv(c2w)
    R, t = w2c[:3, :3], w2c[:3, 3]

    keep = gs_map.opacities >= 0.22
    xyz_w = gs_map.xyz[keep].astype(np.float64)
    oid = gs_map.obj_ids[keep]
    # Transform multi-view 3DGS point cloud into OpenCV camera coordinates expected by Contact-GraspNet
    pc_full = (xyz_w @ R.T + t[None, :]).astype(np.float32)
    m_t = oid == int(target_obj_id)
    if int(m_t.sum()) < 20:
        return [], (time.time() - t0) * 1000.0
    pc_target = pc_full[m_t]
    if len(pc_full) > 28000:
        pc_full = pc_full[np.linspace(0, len(pc_full) - 1, 28000, dtype=int)]
    if len(pc_target) > 6000:
        pc_target = pc_target[np.linspace(0, len(pc_target) - 1, 6000, dtype=int)]

    cands = _predict_with_fair_fallback(est, pc_full, pc_target, c2w, "contact_graspnet_gs", top_k=top_k)
    return cands, (time.time() - t0) * 1000.0
