"""Official Pre-trained NVIDIA GraspGen (Murali et al., ICRA 2026 / arXiv:2507.13097) Baseline Wrapper.

Uses the official NVlabs/GraspGen Franka-Panda diffusion generator + on-generator discriminator
checkpoints (`adithyamurali/GraspGenModels`) paired with NVIDIA's pure-PyTorch `PointTransformerV3Vanilla`
backbone (from NVlabs/GraspGenX) for native CUDA 12.8+/Blackwell (RTX 5090 D) execution with zero
spconv/torch_scatter ABI issues and exact learned weights.

Evaluated in two fair modes (with GraspGen's official GPU-vectorized scene collision filter enabled):
  1. `graspgen_sv` : Single-view RGB-D segmented target PC + scene PC collision filtering (ICRA'26 default)
  2. `graspgen_gs` : 24-view 3DGS-exported target PC + scene PC collision filtering (3DGS + Diffusion SOTA)
"""
import os
import sys
import time
import types
from typing import List, Optional, Tuple

import numpy as np
import torch

from grasp.pose_types import GraspCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap
from baselines.gpd_baseline import _canonicalize_franka_frame

GRASPGEN_ROOT = os.environ.get("GRASPGEN_DIR", "/home/czl/Code/3rd-libs/GraspGen")
GRASPGEN_CFG = os.environ.get(
    "GRASPGEN_FRANKA_CFG",
    "/home/czl/Code/3rd-libs/GraspGenModels/checkpoints/graspgen_franka_panda.yml",
)
# Official Franka Panda base-link -> pinch-midpoint depth in GraspGen (franka_panda.yaml / m2t2)
GRASPGEN_GRIPPER_DEPTH = 0.1034

_SAMPLER_CACHE = None
_GRIPPER_SURF_PTS_CACHE = None


def _convert_ptv3_spconv_to_vanilla(sd: dict) -> dict:
    """Exact lossless state_dict converter from spconv-based PointTransformerV3 to PointTransformerV3Vanilla."""
    out = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("embedding.stem."):
            nk = "embedding." + nk[len("embedding.stem."):]
        nk = nk.replace(".cpe.0.", ".cpe_conv.")
        nk = nk.replace(".cpe.1.", ".cpe_linear.")
        nk = nk.replace(".cpe.2.", ".cpe_norm.")
        nk = nk.replace(".norm1.0.", ".norm1.")
        nk = nk.replace(".norm2.0.", ".norm2.")
        nk = nk.replace(".mlp.0.", ".mlp.")
        nk = nk.replace(".down.norm.0.", ".down.norm.")
        if (nk == "embedding.conv.weight" or nk.endswith(".cpe_conv.weight")) and v.ndim == 5:
            out_c, kd, kh, kw, in_c = v.shape
            v = v.permute(1, 2, 3, 4, 0).reshape(kd * kh * kw, in_c, out_c).contiguous()
        out[nk] = v
    return out


def _install_graspgen_shims():
    """Inject pure-PyTorch PTv3Vanilla and stub unused visualization/PointNet2-C++ imports."""
    if GRASPGEN_ROOT not in sys.path:
        sys.path.insert(0, GRASPGEN_ROOT)

    # 1) Stub unused PointNet2 C++ / meshcat / yourdfpy deps (only PTv3 diffusion+discriminator is run)
    if "grasp_gen.models.pointnet.pointnet2_modules" not in sys.modules:
        m = types.ModuleType("grasp_gen.models.pointnet.pointnet2_modules")
        m.PointnetSAModule = object
        sys.modules["grasp_gen.models.pointnet.pointnet2_modules"] = m
    if "grasp_gen.models.pointnet.pointnet2" not in sys.modules:
        m = types.ModuleType("grasp_gen.models.pointnet.pointnet2")
        m.PointNet2MSG = object
        m.PointNet2MSGCls = object
        sys.modules["grasp_gen.models.pointnet.pointnet2"] = m
    for mod_name in ("meshcat", "meshcat.geometry", "meshcat.transformations", "yourdfpy", "yourdfpy.urdf"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["yourdfpy.urdf"].URDF = object
    def _safe_stub_getattr(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None

    if "grasp_gen.dataset.webdataset_utils" not in sys.modules:
        m = types.ModuleType("grasp_gen.dataset.webdataset_utils")
        m.GraspWebDatasetReader = object
        m.is_webdataset = lambda *a, **k: False
        m.__getattr__ = _safe_stub_getattr
        sys.modules["grasp_gen.dataset.webdataset_utils"] = m
    if "grasp_gen.utils.meshcat_utils" not in sys.modules:
        m = types.ModuleType("grasp_gen.utils.meshcat_utils")
        m.__getattr__ = _safe_stub_getattr
        sys.modules["grasp_gen.utils.meshcat_utils"] = m

    # 2) Drop-in pure-PyTorch PointTransformerV3 wrapper with exact spconv weight loading
    if "grasp_gen.models.ptv3.ptv3" not in sys.modules:
        from grasp_gen.models.ptv3.ptv3_vanilla import PointTransformerV3Vanilla

        class _PTv3VanillaCompat(PointTransformerV3Vanilla):
            def __init__(self, in_channels=3, enable_flash=False, cls_mode=True, **kwargs):
                super().__init__(
                    in_channels=in_channels,
                    output_dim=512,
                    enable_flash=False,
                    shuffle_orders=False,
                )
                self._register_load_state_dict_pre_hook(self._convert_spconv_pre_hook, with_module=True)

            @staticmethod
            def _convert_spconv_pre_hook(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                sub_keys = [k for k in list(state_dict.keys()) if k.startswith(prefix)]
                sub_sd = {k[len(prefix):]: state_dict.pop(k) for k in sub_keys}
                conv = _convert_ptv3_spconv_to_vanilla(sub_sd)
                # Preserve constant HashSparseConv3d offset buffers registered in module
                for bk, bv in module.named_buffers():
                    if bk.endswith(".offsets") and bk not in conv:
                        conv[bk] = bv
                for k, v in conv.items():
                    state_dict[prefix + k] = v

        m = types.ModuleType("grasp_gen.models.ptv3.ptv3")
        m.PointTransformerV3 = _PTv3VanillaCompat
        sys.modules["grasp_gen.models.ptv3.ptv3"] = m


def _get_graspgen_sampler():
    global _SAMPLER_CACHE, _GRIPPER_SURF_PTS_CACHE
    if _SAMPLER_CACHE is not None:
        return _SAMPLER_CACHE, _GRIPPER_SURF_PTS_CACHE

    _install_graspgen_shims()
    import trimesh
    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
    from grasp_gen.robot import get_gripper_info

    # Ensure PyTorch 2.6+ loads official checkpoints cleanly
    _orig_load = torch.load
    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        cfg = load_grasp_cfg(GRASPGEN_CFG)
        sampler = GraspGenSampler(cfg)
    finally:
        torch.load = _orig_load

    ginfo = get_gripper_info(cfg.data.gripper_name)
    surf_pts, _ = trimesh.sample.sample_surface(ginfo.collision_mesh, 1500)
    _GRIPPER_SURF_PTS_CACHE = np.asarray(surf_pts, dtype=np.float32)
    _SAMPLER_CACHE = sampler
    # One-shot CUDA warmup so Ep 0 runtime reflects steady-state inference
    try:
        dummy = torch.randn(256, 3, device="cuda", dtype=torch.float32) * 0.04
        GraspGenSampler.run_inference(dummy, sampler, grasp_threshold=-1.0, num_grasps=16, topk_num_grasps=8, min_grasps=4, max_tries=1, remove_outliers=False)
    except Exception:
        pass
    return _SAMPLER_CACHE, _GRIPPER_SURF_PTS_CACHE


def _graspgen_poses_to_candidates(
    grasps_w: np.ndarray,
    scores: np.ndarray,
    scene_obs_pc: Optional[np.ndarray],
    gripper_surf_pts: np.ndarray,
    method_name: str,
    top_k: int = 8,
    table_z: float = 0.0,
    filter_collisions: bool = True,
    collision_threshold: float = 0.012,
    robot_base_xy: Tuple[float, float] = (-0.615, 0.0),
) -> List[GraspCandidate]:
    """Filter to kinematically valid downward tabletop grasps, apply GraspGen's official GPU
    scene collision filter, and convert to Franka Panda TCP candidates."""
    if grasps_w is None or len(grasps_w) == 0:
        return []
    grasps_w = np.asarray(grasps_w, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    # 1) Filter kinematically valid downward/above-table grasps BEFORE collision filtering
    #    so small/flat objects never lose all downward grasps to side/bottom grasps.
    apps = grasps_w[:, :3, 2]
    p_tcps = grasps_w[:, :3, 3] + GRASPGEN_GRIPPER_DEPTH * apps
    valid_kin = (apps[:, 2] <= -0.30) & (p_tcps[:, 2] >= table_z + 0.005)
    if np.any(valid_kin):
        grasps_w = grasps_w[valid_kin]
        scores = scores[valid_kin]
        apps = apps[valid_kin]
        p_tcps = p_tcps[valid_kin]
    else:
        return []

    # 2) Official GraspGen GPU-vectorized scene point-cloud collision filter
    if filter_collisions and scene_obs_pc is not None and len(scene_obs_pc) > 30:
        from grasp_gen.utils.point_cloud_utils import filter_colliding_grasps_fast

        obs = scene_obs_pc
        if len(obs) > 8192:
            obs = obs[np.linspace(0, len(obs) - 1, 8192, dtype=int)]
        cf_mask = filter_colliding_grasps_fast(
            obs.astype(np.float32),
            grasps_w.astype(np.float32),
            collision_threshold=collision_threshold,
            gripper_surface_points=gripper_surf_pts,
            batch_size=32,
            device="cuda",
        )
        if np.any(cf_mask):
            grasps_w = grasps_w[cf_mask]
            scores = scores[cf_mask]
            apps = apps[cf_mask]
            p_tcps = p_tcps[cf_mask]

    # Mild Franka reachability tie-breaker so back-approaching poses don't waste Top-3 IK attempts
    from_rob = p_tcps[:, :2] - np.array(robot_base_xy, dtype=np.float64)[None, :]
    from_rob = from_rob / (np.linalg.norm(from_rob, axis=1, keepdims=True) + 1e-8)
    reach_align = np.sum(apps[:, :2] * from_rob, axis=1)
    rank_score = scores + 0.08 * (-apps[:, 2]) + 0.06 * reach_align

    order = np.argsort(-rank_score)
    cands: List[GraspCandidate] = []
    for idx in order:
        T = grasps_w[idx]
        bino_w = T[:3, 0]
        app_w = T[:3, 2]
        p_w = T[:3, 3] + GRASPGEN_GRIPPER_DEPTH * app_w

        z_c, y_c, x_c = _canonicalize_franka_frame(app_w, bino_w)
        if any(np.linalg.norm(p_w - d.position) < 0.014 and float(np.dot(z_c, d.approach)) > 0.94 for d in cands):
            continue
        cands.append(
            GraspCandidate(
                position=p_w,
                approach=z_c,
                binormal=y_c,
                axis=x_c,
                width=0.078,
                score=float(scores[idx]),
                geom_score=float(scores[idx]),
                method=method_name,
            )
        )
        if len(cands) >= top_k:
            break
    return cands


@torch.no_grad()
def synthesize_graspgen_sv(
    scan: dict,
    target_obj_id: int,
    top_k: int = 8,
    view_idx: int = 0,
    table_z: float = 0.0,
    num_grasps: int = 200,
    filter_collisions: bool = True,
) -> Tuple[List[GraspCandidate], float]:
    """Run official NVlabs GraspGen (ICRA 2026) on single-view RGB-D segmented target PC + scene collision filter."""
    sampler, surf_pts = _get_graspgen_sampler()
    from grasp_gen.grasp_server import GraspGenSampler

    t0 = time.time()
    depth = scan["depths"][view_idx].astype(np.float32)
    seg = scan["seg_ids"][view_idx].astype(np.int32)
    K = scan["K"].astype(np.float32)
    c2w = scan["c2w_list"][view_idx].astype(np.float64)

    H, W = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    valid = (depth > 0.15) & (depth < 1.80)
    z = depth[valid]
    pc_cam = np.stack([(xs[valid] - cx) / fx * z, (ys[valid] - cy) / fy * z, z], axis=1)
    pc_w = pc_cam @ c2w[:3, :3].T + c2w[:3, 3][None, :]
    sv = seg[valid]

    m_t = sv == int(target_obj_id)
    if int(m_t.sum()) < 24:
        return [], (time.time() - t0) * 1000.0
    obj_pc = pc_w[m_t].astype(np.float32)
    obs_pc = pc_w[~m_t & (pc_w[:, 2] > table_z + 0.005)].astype(np.float32)
    if len(obj_pc) > 2048:
        obj_pc = obj_pc[np.linspace(0, len(obj_pc) - 1, 2048, dtype=int)]

    grasps, confs = GraspGenSampler.run_inference(
        obj_pc,
        sampler,
        grasp_threshold=-1.0,
        num_grasps=num_grasps,
        topk_num_grasps=num_grasps,
        min_grasps=20,
        max_tries=1,
        remove_outliers=False,
    )
    g_np = grasps.detach().cpu().numpy() if isinstance(grasps, torch.Tensor) and len(grasps) > 0 else np.zeros((0, 4, 4))
    c_np = confs.detach().cpu().numpy() if isinstance(confs, torch.Tensor) and len(confs) > 0 else np.zeros((0,))
    cands = _graspgen_poses_to_candidates(
        g_np, c_np, obs_pc, surf_pts, method_name="graspgen_sv",
        top_k=top_k, table_z=table_z, filter_collisions=filter_collisions,
    )
    return cands, (time.time() - t0) * 1000.0


@torch.no_grad()
def synthesize_graspgen_gs(
    gs_map: SurfaceGSMap,
    scan: dict,
    target_obj_id: int,
    top_k: int = 8,
    table_z: float = 0.0,
    num_grasps: int = 200,
    filter_collisions: bool = True,
) -> Tuple[List[GraspCandidate], float]:
    """Run official NVlabs GraspGen (ICRA 2026) on 24-view 3DGS-exported target PC + 3DGS scene collision filter."""
    sampler, surf_pts = _get_graspgen_sampler()
    from grasp_gen.grasp_server import GraspGenSampler

    t0 = time.time()
    keep = gs_map.opacities >= 0.22
    xyz_w = gs_map.xyz[keep].astype(np.float32)
    oid = gs_map.obj_ids[keep]
    m_t = oid == int(target_obj_id)
    if int(m_t.sum()) < 24:
        return [], (time.time() - t0) * 1000.0

    obj_pc = xyz_w[m_t]
    obs_pc = xyz_w[~m_t & (xyz_w[:, 2] > table_z + 0.005)]
    if len(obj_pc) > 2048:
        obj_pc = obj_pc[np.linspace(0, len(obj_pc) - 1, 2048, dtype=int)]

    grasps, confs = GraspGenSampler.run_inference(
        obj_pc,
        sampler,
        grasp_threshold=-1.0,
        num_grasps=num_grasps,
        topk_num_grasps=num_grasps,
        min_grasps=20,
        max_tries=1,
        remove_outliers=False,
    )
    g_np = grasps.detach().cpu().numpy() if isinstance(grasps, torch.Tensor) and len(grasps) > 0 else np.zeros((0, 4, 4))
    c_np = confs.detach().cpu().numpy() if isinstance(confs, torch.Tensor) and len(confs) > 0 else np.zeros((0,))
    cands = _graspgen_poses_to_candidates(
        g_np, c_np, obs_pc, surf_pts, method_name="graspgen_gs",
        top_k=top_k, table_z=table_z, filter_collisions=filter_collisions,
    )
    return cands, (time.time() - t0) * 1000.0
