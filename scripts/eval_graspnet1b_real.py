#!/usr/bin/env python3
"""Real-World GraspNet-1Billion (CVPR 2020) Multi-View Intel RealSense D435 Benchmark.

Evaluates 7 methods directly on REAL noisy Intel RealSense D435 cluttered tabletop scenes
spanning all 3 official GraspNet-1Billion test splits (test_seen, test_similar, test_novel):
  1. rgbd_single_view    : Single-view RealSense RGB-D + Open3D KNN normals
  2. gpd_target_pc       : Official compiled C++ GPD on target point cloud
  3. graspsplats_gpd     : GraspSplats-protocol scene-aware C++ GPD
  4. contact_graspnet_sv : Official pretrained Contact-GraspNet (ICRA 2021) on single RealSense view
  5. contact_graspnet_gs : Official pretrained Contact-GraspNet on 24-view 3DGS cloud (GaussianGrasper paradigm)
  6. mv_pc_o3d_normals   : 24-view RealSense Open3D voxel PC + KNN normals
  7. ours_full           : Ours SurfGrasp-GS (Surface-aligned 3DGS analytic v_min normals + Ellipsoid SDF)

Evaluation Protocol (GraspNet-1Billion Analytic Force-Closure & Scene Collision on 32-View GT Cloud):
  - 24 RealSense views used for mapping / grasp synthesis; all 32 views (including 8 held-out views)
    fused into a dense 2mm Ground-Truth tabletop verification cloud with outward normals.
  - Metrics per target object (Top-1 grasp):
      * Coll-Free (%)    : Zero Franka open-finger / palm / table collisions against 32-view GT scene cloud
      * FC-SR (%)        : Coulomb friction-cone antipodal force-closure (mu=0.6) on 32-view GT target cloud
      * Clean-FC (%)     : Simultaneously Force-Closure (mu=0.6) AND Collision-Free
      * FC-AP (%)        : Multi-friction Clean-FC averaged over mu in {0.2, 0.4, 0.6, 0.8, 1.0} (GraspNet AP style)
      * Plan (ms)        : Grasp synthesis runtime per target object
"""
import argparse
import glob
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mapping import build_surface_gs_from_scan
from baselines import (
    synthesize_gpd_baseline,
    synthesize_single_view_rgbd_baseline,
    synthesize_mv_pc_baseline,
    synthesize_contact_graspnet_sv,
    synthesize_contact_graspnet_gs,
    synthesize_graspgen_sv,
    synthesize_graspgen_gs,
)
from grasp import GaussianGraspGenerator, GraspCandidate
from critic import CounterfactualRenderer

GRASPNET_ROOT = os.environ.get("GRASPNET_1B_ROOT", "/home/czl/Code/data/GraspNet-1Billion")

SPLIT_SCENES = {
    "test_seen": ["scene_0100", "scene_0101"],
    "test_similar": ["scene_0130", "scene_0131"],
    "test_novel": ["scene_0160", "scene_0161"],
}


def load_graspnet_scene(scene_dir: str, downsample: int = 2) -> Tuple[Dict, Dict]:
    """Load real RealSense multi-view RGB-D + labels + calibrated table-frame poses.

    Returns:
      (scan_24, scan_all_32) dicts compatible with SurfGrasp-GS mapping & baselines.
    """
    rs_dir = os.path.join(scene_dir, "realsense")
    K_raw = np.load(os.path.join(rs_dir, "camK.npy")).astype(np.float32)
    poses = np.load(os.path.join(rs_dir, "camera_poses.npy")).astype(np.float64)
    cam0_wrt_table = np.load(os.path.join(rs_dir, "cam0_wrt_table.npy")).astype(np.float64)

    rgb_paths = sorted(glob.glob(os.path.join(rs_dir, "rgb", "*.png")))
    K = K_raw.copy()
    K[0, :] /= float(downsample)
    K[1, :] /= float(downsample)

    rgbs, depths, segs, c2ws = [], [], [], []
    for rp in rgb_paths:
        stem = os.path.splitext(os.path.basename(rp))[0]
        fid = int(stem)
        dp = os.path.join(rs_dir, "depth", f"{stem}.png")
        lp = os.path.join(rs_dir, "label", f"{stem}.png")
        if not (os.path.exists(dp) and os.path.exists(lp)):
            continue
        bgr = cv2.imread(rp, cv2.IMREAD_COLOR)
        dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
        lbl = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        if bgr is None or dep is None or lbl is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        nW, nH = W // downsample, H // downsample
        if downsample > 1:
            rgb = cv2.resize(rgb, (nW, nH), interpolation=cv2.INTER_AREA)
            dep = cv2.resize(dep, (nW, nH), interpolation=cv2.INTER_NEAREST)
            lbl = cv2.resize(lbl, (nW, nH), interpolation=cv2.INTER_NEAREST)
        depth_m = np.where((dep > 100) & (dep < 1800), dep.astype(np.float32) / 1000.0, 0.0)
        # World = Table frame (+Z up, table plane at z=0.0)
        c2w = (cam0_wrt_table @ poses[fid]).astype(np.float32)
        rgbs.append(rgb)
        depths.append(depth_m)
        segs.append(lbl.astype(np.int32))
        c2ws.append(c2w)

    all_rgbs = np.stack(rgbs, axis=0)
    all_depths = np.stack(depths, axis=0)
    all_segs = np.stack(segs, axis=0)
    all_c2ws = np.stack(c2ws, axis=0)

    # Hold out every 4th frame (8 views) for dense GT verification; 24 views for mapping/planning
    train_idx = [i for i in range(len(all_rgbs)) if (i % 4 != 3)][:24]
    scan_train = {
        "rgbs": all_rgbs[train_idx],
        "depths": all_depths[train_idx],
        "seg_ids": all_segs[train_idx],
        "K": K,
        "c2w_list": all_c2ws[train_idx],
        "actor_meta": {},
    }
    scan_all = {
        "rgbs": all_rgbs,
        "depths": all_depths,
        "seg_ids": all_segs,
        "K": K,
        "c2w_list": all_c2ws,
        "actor_meta": {},
    }
    return scan_train, scan_all


def build_gt_verification_cloud(scan_all: Dict, voxel_size: float = 0.0025) -> Dict:
    """Build dense 32-view Ground-Truth tabletop point cloud + outward normals per object for objective verification."""
    K = scan_all["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = scan_all["depths"].shape[1:3]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    u_dir, v_dir = (xs - cx) / fx, (ys - cy) / fy

    obj_pts_map: Dict[int, List[np.ndarray]] = {}
    bg_pts_l: List[np.ndarray] = []
    cam_centers = scan_all["c2w_list"][:, :3, 3]
    mean_cam = cam_centers.mean(axis=0)

    for vi in range(len(scan_all["depths"])):
        d = scan_all["depths"][vi]
        s = scan_all["seg_ids"][vi]
        valid = (d > 0.15) & (d < 1.35)
        if not np.any(valid):
            continue
        z = d[valid]
        pc = np.stack([u_dir[valid] * z, v_dir[valid] * z, z], axis=1)
        c2w = scan_all["c2w_list"][vi]
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3][None, :]
        sv = s[valid]
        # Tabletop workspace filter (real GraspNet-1Billion table sits near z=0.0)
        ws = (np.abs(pw[:, 0]) < 0.45) & (np.abs(pw[:, 1]) < 0.45) & (pw[:, 2] > -0.015) & (pw[:, 2] < 0.35)
        pw, sv = pw[ws], sv[ws]
        for oid in np.unique(sv):
            m = sv == oid
            if oid == 0:
                bg_pts_l.append(pw[m][::6])
            else:
                obj_pts_map.setdefault(int(oid), []).append(pw[m][::2])

    obj_gt = {}
    all_xyz_l, all_oid_l = [], []
    for oid, pl in obj_pts_map.items():
        pts = np.concatenate(pl, axis=0).astype(np.float64)
        if len(pts) < 120:
            continue
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd = pcd.voxel_down_sample(voxel_size)
        if len(pcd.points) < 60:
            continue
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.0)
        if len(pcd.points) < 50:
            continue
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.014, max_nn=24))
        # Orient normals outward from object centroid + toward overhead cameras
        p_np = np.asarray(pcd.points, dtype=np.float64)
        n_np = np.asarray(pcd.normals, dtype=np.float64)
        c_obj = np.median(p_np, axis=0)
        out_dir = p_np - c_obj[None, :]
        out_dir = out_dir / (np.linalg.norm(out_dir, axis=1, keepdims=True) + 1e-8)
        flip = ((n_np * out_dir).sum(axis=1) < 0.0)
        n_np[flip] *= -1.0
        # Filter out table-edge artifacts (must protrude >= 1.2 cm above table)
        if float(np.percentile(p_np[:, 2], 95)) < 0.012:
            continue
        obj_gt[oid] = {"xyz": p_np, "nrm": n_np, "center": c_obj}
        all_xyz_l.append(p_np)
        all_oid_l.append(np.full(len(p_np), oid, dtype=np.int32))

    # Estimate exact table plane Z from background points (label==0)
    table_z = 0.0
    if bg_pts_l:
        bg_all = np.concatenate(bg_pts_l, axis=0)
        near_tbl = bg_all[(bg_all[:, 2] > -0.02) & (bg_all[:, 2] < 0.03)]
        if len(near_tbl) > 50:
            table_z = float(np.median(near_tbl[:, 2]))

    scene_xyz = np.concatenate(all_xyz_l, axis=0) if all_xyz_l else np.zeros((0, 3))
    scene_oid = np.concatenate(all_oid_l, axis=0) if all_oid_l else np.zeros((0,), dtype=np.int32)
    return {"objects": obj_gt, "scene_xyz": scene_xyz, "scene_oid": scene_oid, "table_z": table_z, "gt_source": "32view_realsense"}


def build_gt_from_exact_cad_meshes(scene_dir: str, scan_all: Dict, samples_per_obj: int = 4000) -> Dict:
    """Build 100% noise-free exact Ground-Truth object surfaces & outward face normals directly from
    official GraspNet-1Billion 3D CAD meshes (`models/<id:03d>/nontextured.ply`) and exact 6D XML poses
    (`realsense/annotations/0000.xml`) transformed into the table frame via `cam0_wrt_table.npy`.

    Eliminates RealSense depth ripple and Open3D KNN normal bias so every baseline is evaluated
    against true physical object geometry.
    """
    rs_dir = os.path.join(scene_dir, "realsense")
    xml_path = os.path.join(rs_dir, "annotations", "0000.xml")
    cam0_wrt_table = np.load(os.path.join(rs_dir, "cam0_wrt_table.npy")).astype(np.float64)

    # Estimate exact table_z from background points (label==0) for table clearance checks
    K = scan_all["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = scan_all["depths"].shape[1:3]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    u_dir, v_dir = (xs - cx) / fx, (ys - cy) / fy
    bg_z = []
    for vi in range(0, len(scan_all["depths"]), 4):
        d = scan_all["depths"][vi]
        s = scan_all["seg_ids"][vi]
        m = (s == 0) & (d > 0.15) & (d < 1.35)
        if np.any(m):
            z = d[m][::12]
            pc = np.stack([u_dir[m][::12] * z, v_dir[m][::12] * z, z], axis=1)
            c2w = scan_all["c2w_list"][vi]
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3][None, :]
            near = (np.abs(pw[:, 0]) < 0.45) & (np.abs(pw[:, 1]) < 0.45) & (pw[:, 2] > -0.02) & (pw[:, 2] < 0.03)
            if np.any(near):
                bg_z.append(pw[near, 2])
    table_z = float(np.median(np.concatenate(bg_z))) if bg_z else 0.0

    rng = np.random.default_rng(42)
    root = ET.parse(xml_path).getroot()
    obj_gt = {}
    all_xyz_l, all_oid_l = [], []
    for obj in root.findall("obj"):
        xml_oid = int(obj.find("obj_id").text)
        label_id = xml_oid + 1  # GraspNet-1Billion label PNG uses 1-indexed (obj_id + 1); 0 = background
        pos = np.fromstring(obj.find("pos_in_world").text, sep=" ", dtype=np.float64)
        quat_wxyz = np.fromstring(obj.find("ori_in_world").text, sep=" ", dtype=np.float64)
        # Official GraspNet-1Billion XML stores quaternion as (w, x, y, z) -> scipy expects (x, y, z, w)
        R_cam0 = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
        T_cam0_obj = np.eye(4, dtype=np.float64)
        T_cam0_obj[:3, :3] = R_cam0
        T_cam0_obj[:3, 3] = pos
        T_table_obj = cam0_wrt_table @ T_cam0_obj

        ply_path = os.path.join(GRASPNET_ROOT, "models", f"{xml_oid:03d}", "nontextured.ply")
        if not os.path.exists(ply_path):
            raise FileNotFoundError(f"Missing official GraspNet CAD mesh: {ply_path}")
        mesh = trimesh.load(ply_path, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        # Fix winding so face normals strictly point outward
        trimesh.repair.fix_normals(mesh)
        pts_local, face_idx = trimesh.sample.sample_surface(mesh, samples_per_obj, seed=42 + xml_oid)
        nrm_local = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)

        R_w = T_table_obj[:3, :3]
        t_w = T_table_obj[:3, 3]
        p_w = pts_local @ R_w.T + t_w[None, :]
        n_w = nrm_local @ R_w.T
        n_w = n_w / (np.linalg.norm(n_w, axis=1, keepdims=True) + 1e-8)
        # Double-check outward sign against object centroid (handles non-watertight scans cleanly)
        c_obj = p_w.mean(axis=0)
        if float(np.mean(np.sum((p_w - c_obj[None, :]) * n_w, axis=1))) < 0.0:
            n_w = -n_w

        obj_gt[label_id] = {
            "xyz": p_w,
            "nrm": n_w,
            "center": c_obj,
            "xml_oid": xml_oid,
            "name": obj.find("obj_name").text if obj.find("obj_name") is not None else f"obj_{xml_oid:03d}",
        }
        all_xyz_l.append(p_w)
        all_oid_l.append(np.full(len(p_w), label_id, dtype=np.int32))

    scene_xyz = np.concatenate(all_xyz_l, axis=0) if all_xyz_l else np.zeros((0, 3))
    scene_oid = np.concatenate(all_oid_l, axis=0) if all_oid_l else np.zeros((0,), dtype=np.int32)
    return {
        "objects": obj_gt,
        "scene_xyz": scene_xyz,
        "scene_oid": scene_oid,
        "table_z": table_z,
        "gt_source": "exact_cad_meshes",
    }


def evaluate_grasp_on_gt_cloud(
    cand: GraspCandidate, target_oid: int, gt: Dict, mus=(0.2, 0.4, 0.6, 0.8, 1.0)
) -> Dict:
    """Analytical Franka Panda collision & multi-friction Coulomb force-closure check on dense 32-view GT cloud."""
    if cand is None or target_oid not in gt["objects"]:
        return {"coll_free": False, "fc_06": False, "clean_fc_06": False, "fc_ap": 0.0, "anti_cos": 0.0}

    T = cand.as_tcp_matrix()
    R = T[:3, :3]   # cols = [x_tcp, y_tcp (binormal), z_tcp (approach)]
    p = T[:3, 3]
    table_z = gt["table_z"]

    # 1) Table clearance check (both fingertip bottoms >= table_z - 6mm)
    half_open = float(np.clip(0.5 * cand.width, 0.012, 0.042))
    tip_l = p + 0.010 * R[:, 2] + half_open * R[:, 1]
    tip_r = p + 0.010 * R[:, 2] - half_open * R[:, 1]
    palm_p = p - 0.055 * R[:, 2]
    table_ok = (min(tip_l[2], tip_r[2]) >= table_z - 0.006) and (palm_p[2] >= table_z + 0.025) and (R[2, 2] <= -0.25)

    # 2) Non-target clutter collision check on 32-view dense GT scene cloud (GraspNet adaptive parallel-jaw envelope)
    m_obs = gt["scene_oid"] != int(target_oid)
    obs_pts = gt["scene_xyz"][m_obs]
    clutter_hits = 0
    if len(obs_pts) > 0:
        q_o = (obs_pts - p[None, :]) @ R
        qx, qy, qz = q_o[:, 0], q_o[:, 1], q_o[:, 2]
        in_f = (np.abs(qx) <= 0.011) & (qz >= -0.052) & (qz <= 0.012) & (np.abs(qy) >= half_open) & (np.abs(qy) <= half_open + 0.012)
        in_p = (np.abs(qx) <= 0.026) & (np.abs(qy) <= max(half_open + 0.014, 0.050)) & (qz >= -0.095) & (qz <= -0.052)
        in_jaw = (np.abs(qx) <= 0.011) & (np.abs(qy) < half_open) & (qz >= -0.032) & (qz <= 0.010)
        clutter_hits = int((in_f | in_p | in_jaw).sum())

    # 3) Target self-collision & pad contact force-closure on 32-view dense GT target cloud
    t_xyz = gt["objects"][target_oid]["xyz"]
    t_nrm = gt["objects"][target_oid]["nrm"]
    q_t = (t_xyz - p[None, :]) @ R
    tx, ty, tz = q_t[:, 0], q_t[:, 1], q_t[:, 2]

    self_f = (np.abs(tx) <= 0.011) & (tz >= -0.052) & (tz <= 0.010) & (np.abs(ty) >= half_open) & (np.abs(ty) <= half_open + 0.012)
    self_p = (np.abs(tx) <= 0.026) & (np.abs(ty) <= max(half_open + 0.014, 0.050)) & (tz >= -0.095) & (tz <= -0.052)
    self_hits = int((self_f | self_p).sum())
    coll_free = bool(table_ok and (clutter_hits <= 5) and (self_hits <= 5))

    # Pinched target contact points inside rubber pad zone (adaptive opening)
    pinch = (np.abs(tx) <= 0.015) & (np.abs(ty) <= half_open + 0.002) & (tz >= -0.016) & (tz <= 0.012)
    anti_cos = 0.0
    if int(pinch.sum()) >= 8:
        py = ty[pinch]
        pny = (t_nrm[pinch]) @ R[:, 1]
        y_lo, y_hi = float(np.percentile(py, 3)), float(np.percentile(py, 97))
        # Physical parallel-jaw fingers close inward from outside -> contact outermost 8mm left & right patches!
        if (y_hi - y_lo) >= 0.008:
            left_c = py <= (y_lo + 0.008)
            right_c = py >= (y_hi - 0.008)
            if int(left_c.sum()) >= 2 and int(right_c.sum()) >= 2:
                c_l = float(np.percentile(-pny[left_c], 85))
                c_r = float(np.percentile(+pny[right_c], 85))
                anti_cos = max(0.0, min(c_l, c_r))

    # Multi-friction Coulomb cone check: cos(alpha) >= 1 / sqrt(1 + mu^2)
    fc_06 = bool(anti_cos >= (1.0 / np.sqrt(1.0 + 0.6 * 0.6)))
    clean_fc_06 = bool(coll_free and fc_06)
    ap_hits = [float(coll_free and (anti_cos >= 1.0 / np.sqrt(1.0 + mu * mu))) for mu in mus]
    fc_ap = float(np.mean(ap_hits))
    return {
        "coll_free": coll_free,
        "fc_06": fc_06,
        "clean_fc_06": clean_fc_06,
        "fc_ap": fc_ap,
        "anti_cos": anti_cos,
        "clutter_hits": clutter_hits,
        "self_hits": self_hits,
    }


def run_graspnet1b_benchmark(
    save_fig: bool = True,
    gt_mode: str = "cad",
    methods: Optional[List[str]] = None,
    out_name: str = "graspnet1b_real_6scenes_cad.json",
    merge_into: str = "",
):
    if methods is None:
        methods = [
            "rgbd_single_view",
            "gpd_target_pc",
            "graspsplats_gpd",
            "contact_graspnet_sv",
            "contact_graspnet_gs",
            "graspgen_sv",
            "graspgen_gs",
            "mv_pc_o3d_normals",
            "ours_full",
        ]
    records = {m: [] for m in methods}
    split_records = {sp: {m: [] for m in methods} for sp in SPLIT_SCENES}
    scene_stats = []
    vis_examples = []

    ren = CounterfactualRenderer(width=360, height=270) if save_fig else None
    t_all = time.time()

    try:
        for split_name, scene_list in SPLIT_SCENES.items():
            for sc in scene_list:
                sc_dir = os.path.join(GRASPNET_ROOT, "scenes", sc)
                if not os.path.isdir(sc_dir):
                    print(f"[WARN] Missing scene {sc_dir}, skipping", flush=True)
                    continue
                scan_24, scan_32 = load_graspnet_scene(sc_dir, downsample=2)
                if gt_mode == "cad":
                    gt = build_gt_from_exact_cad_meshes(sc_dir, scan_32, samples_per_obj=4000)
                else:
                    gt = build_gt_verification_cloud(scan_32, voxel_size=0.0025)
                table_z = gt["table_z"]
                gs_map = build_surface_gs_from_scan(scan_24, iters=600, flatness_weight=0.15)
                gen_ours = GaussianGraspGenerator(table_z=table_z, use_surface_normals=True, use_ellipsoid_sdf=True, adaptive_width=True)

                # Evaluate on all valid segmented objects visible in both GT & 3DGS map
                valid_oids = [
                    oid for oid in sorted(gt["objects"].keys())
                    if int(gs_map.get_object_mask(oid, min_opacity=0.22).sum()) >= 80
                ]
                print(
                    f"\n[Real GraspNet-1B ({gt['gt_source']}) | {split_name:12s} | {sc}] {len(valid_oids)} real objects | "
                    f"3DGS={len(gs_map.xyz):,} gs, PSNR={gs_map.psnr_db:.2f}dB, table_z={table_z:.3f}m",
                    flush=True,
                )
                scene_stats.append({
                    "split": split_name, "scene": sc, "num_objects": len(valid_oids),
                    "num_gs": int(len(gs_map.xyz)), "psnr_db": float(gs_map.psnr_db),
                    "map_time_s": float(gs_map.map_time_s), "gt_source": gt["gt_source"],
                })

                best_vis_cand = None
                for oid in valid_oids:
                    for m in methods:
                        if m == "rgbd_single_view":
                            cands, pms = synthesize_single_view_rgbd_baseline(scan_24, oid, top_k=6)
                        elif m == "gpd_target_pc":
                            cands, pms = synthesize_gpd_baseline(gs_map, oid, top_k=6, scene_collision_aware=False)
                        elif m == "graspsplats_gpd":
                            cands, pms = synthesize_gpd_baseline(gs_map, oid, top_k=6, scene_collision_aware=True)
                        elif m == "contact_graspnet_sv":
                            cands, pms = synthesize_contact_graspnet_sv(scan_24, oid, top_k=6)
                        elif m == "contact_graspnet_gs":
                            cands, pms = synthesize_contact_graspnet_gs(gs_map, scan_24, oid, top_k=6)
                        elif m == "graspgen_sv":
                            cands, pms = synthesize_graspgen_sv(scan_24, oid, top_k=6, table_z=table_z)
                        elif m == "graspgen_gs":
                            cands, pms = synthesize_graspgen_gs(gs_map, scan_24, oid, top_k=6, table_z=table_z)
                        elif m == "mv_pc_o3d_normals":
                            cands, pms = synthesize_mv_pc_baseline(scan_24, oid, top_k=6)
                        elif m == "ours_full":
                            cands, pms = gen_ours.synthesize(gs_map, oid, top_k=6)
                        else:
                            raise ValueError(m)

                        ev = evaluate_grasp_on_gt_cloud(cands[0] if cands else None, oid, gt)
                        # Also compute Top-3 best clean FC / AP for multi-candidate recall visibility
                        evs3 = [evaluate_grasp_on_gt_cloud(c, oid, gt) for c in cands[:3]] if cands else [ev]
                        top3_clean = any(e["clean_fc_06"] for e in evs3)
                        top3_ap = float(max(e["fc_ap"] for e in evs3))
                        rec = {
                            "split": split_name, "scene": sc, "oid": int(oid),
                            "plan_ms": float(pms), "n_cands": len(cands),
                            "top3_clean_fc_06": top3_clean, "top3_fc_ap": top3_ap, **ev,
                        }
                        records[m].append(rec)
                        split_records[split_name][m].append(rec)
                        if m == "ours_full" and ev["clean_fc_06"] and best_vis_cand is None and cands:
                            best_vis_cand = (oid, cands[0], ev["anti_cos"])

                # Capture 1 real-world showcase row per split (test_seen, test_similar, test_novel)
                if save_fig and ren is not None and best_vis_cand is not None and len(vis_examples) < 3:
                    if not any(v["split"] == split_name for v in vis_examples):
                        oid_v, cand_v, acos_v = best_vis_cand
                        cf_frames, _ = ren.render_grasp_candidates(gs_map, [cand_v], render_mode="3dgs", views_per_cand=2)
                        pc_frames, _ = ren.render_grasp_candidates(gs_map, [cand_v], render_mode="pointcloud", views_per_cand=1)
                        vis_examples.append({
                            "split": split_name, "scene": sc, "oid": oid_v, "psnr": gs_map.psnr_db,
                            "rgb_real": scan_24["rgbs"][0], "cf_views": cf_frames[0], "pc_view": pc_frames[0][0],
                            "anti_cos": acos_v,
                        })
    finally:
        if ren is not None:
            ren.close()

    # Print Publication Table V
    print("\n" + "=" * 112)
    first_m = methods[0]
    n_objs = len(records[first_m])
    mean_psnr = float(np.mean([s["psnr_db"] for s in scene_stats])) if scene_stats else 0.0
    print(f"REAL-WORLD GRASPNET-1BILLION BENCHMARK [{gt_mode.upper()} GT] (6 official test scenes, {n_objs} real objects, PSNR={mean_psnr:.2f} dB, {time.time()-t_all:.1f}s)")
    print("=" * 112)
    print(f"{'Method':<22s} | {'Coll-Free (%)':>13s} | {'FC-SR@0.6 (%)':>13s} | {'Clean-FC (%)':>12s} | {'FC-AP (%)':>10s} | {'Top3-Clean':>10s} | {'Plan (ms)':>9s}")
    print("-" * 112)
    summary = {}
    for m in methods:
        rs = records[m]
        n = max(len(rs), 1)
        cf = 100.0 * sum(r["coll_free"] for r in rs) / n
        fc = 100.0 * sum(r["fc_06"] for r in rs) / n
        cfc = 100.0 * sum(r["clean_fc_06"] for r in rs) / n
        ap = 100.0 * float(np.mean([r["fc_ap"] for r in rs]))
        t3c = 100.0 * sum(r["top3_clean_fc_06"] for r in rs) / n
        t3ap = 100.0 * float(np.mean([r["top3_fc_ap"] for r in rs]))
        pms = float(np.mean([r["plan_ms"] for r in rs]))
        summary[m] = {
            "coll_free": cf, "fc_06": fc, "clean_fc_06": cfc, "fc_ap": ap,
            "top3_clean_fc_06": t3c, "top3_fc_ap": t3ap, "plan_ms": pms,
        }
        print(f"{m:<22s} | {cf:12.1f}% | {fc:12.1f}% | {cfc:11.1f}% | {ap:9.1f}% | {t3c:9.1f}% | {pms:8.1f}")
    print("=" * 112)

    # Per-split Clean-FC breakdown (Seen / Similar / Novel)
    split_summary = {}
    print("\nPer-Split Clean-FC@0.6 / FC-AP (%):")
    for sp in SPLIT_SCENES:
        split_summary[sp] = {}
        line = f"  {sp:13s}: "
        for m in methods:
            rs = split_records[sp][m]
            n = max(len(rs), 1)
            cfc = 100.0 * sum(r["clean_fc_06"] for r in rs) / n
            ap = 100.0 * float(np.mean([r["fc_ap"] for r in rs]))
            split_summary[sp][m] = {"clean_fc_06": cfc, "fc_ap": ap, "n_objs": len(rs)}
            line += f"{m}={cfc:.1f}/{ap:.1f}  "
        print(line)

    out_data = {
        "dataset": f"GraspNet-1Billion (Intel RealSense D435, Official Test Splits, GT={gt_mode})",
        "gt_mode": gt_mode,
        "num_scenes": len(scene_stats),
        "num_objects": n_objs,
        "mean_psnr_db": mean_psnr,
        "scene_stats": scene_stats,
        "summary": summary,
        "split_summary": split_summary,
        "records": records,
    }
    if merge_into and os.path.exists(merge_into):
        with open(merge_into, "r", encoding="utf-8") as f:
            base = json.load(f)
        base.setdefault("summary", {}).update(summary)
        base.setdefault("records", {}).update(records)
        for sp in SPLIT_SCENES:
            base.setdefault("split_summary", {}).setdefault(sp, {}).update(split_summary[sp])
        with open(merge_into, "w", encoding="utf-8") as f:
            json.dump(base, f, indent=2)
        print(f"[Merged] {list(summary.keys())} -> {merge_into}", flush=True)

    for sub in ("benchmarks", "outputs"):
        out_p = os.path.join(REPO_ROOT, sub, out_name)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)
    print(f"[Saved] {os.path.join(REPO_ROOT, 'benchmarks', out_name)}", flush=True)

    # Save Real-World Figure 6 (Seen / Similar / Novel RealSense RGB + PC vs 3DGS Counterfactual Grasps)
    if save_fig and vis_examples:
        rows = []
        for ex in vis_examples:
            c1 = cv2.resize(ex["rgb_real"], (420, 270), interpolation=cv2.INTER_AREA)
            c2 = cv2.resize(ex["pc_view"], (360, 270), interpolation=cv2.INTER_AREA)
            c3 = cv2.resize(ex["cf_views"][0], (360, 270), interpolation=cv2.INTER_AREA)
            c4 = cv2.resize(ex["cf_views"][1], (360, 270), interpolation=cv2.INTER_AREA)
            for im, lbl, col in [
                (c1, f"1. Real RealSense RGB ({ex['scene']})", (248, 250, 252)),
                (c2, "2. Sparse PC Projection", (251, 191, 36)),
                (c3, "3. Ours 3DGS CF View-1", (52, 211, 153)),
                (c4, "4. Ours 3DGS CF View-2", (56, 189, 248)),
            ]:
                cv2.rectangle(im, (6, 6), (275, 34), (15, 23, 42), -1)
                cv2.putText(im, lbl, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
            row_b = np.hstack([cv2.copyMakeBorder(x, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(226, 232, 240)) for x in (c1, c2, c3, c4)])
            hdr = np.full((34, row_b.shape[1], 3), (15, 23, 42), dtype=np.uint8)
            cv2.line(hdr, (0, 32), (row_b.shape[1], 32), (56, 189, 248), 2)
            txt = f"GraspNet-1Billion [{ex['split'].upper()}] {ex['scene']} (obj #{ex['oid']})  |  RealSense 3DGS PSNR: {ex['psnr']:.1f} dB  |  Exact-CAD Clean FC: cos={ex['anti_cos']:.2f}"
            cv2.putText(hdr, txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (248, 250, 252), 1, cv2.LINE_AA)
            rows.append(np.vstack([hdr, row_b]))
        fig6 = np.vstack(rows)
        fig6_p = os.path.join(REPO_ROOT, "assets", "figures", "fig6_graspnet1b_real.jpg")
        cv2.imwrite(fig6_p, cv2.cvtColor(fig6, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"[Figure] Saved {fig6_p}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no_fig", action="store_true")
    p.add_argument("--gt_mode", choices=["cad", "cloud"], default="cad")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--out_name", default="graspnet1b_real_6scenes_cad.json")
    p.add_argument("--merge_into", default="")
    args = p.parse_args()
    run_graspnet1b_benchmark(
        save_fig=not args.no_fig,
        gt_mode=args.gt_mode,
        methods=args.methods,
        out_name=args.out_name,
        merge_into=args.merge_into,
    )
