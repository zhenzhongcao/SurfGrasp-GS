#!/usr/bin/env python3
"""Generate SurfInst-GS-style Single-Column IEEE Paper Figures (v1.4) for SurfGrasp-GS:
  1. fig_teaser_paper.jpg      (1620x1040, W/H=1.56) — Page-1 right-column 3x4 comparison matrix
                               matching SurfInst-GS Fig. 1 (flat muted dark headers, 4px white gutters,
                               light-gray row bars, emerald frame on Ours, zero bullet prose).
  2. fig_method_surf_sdf.jpg   (2160x1380, W/H=1.56) — Single-column Sec. III-A/B figure matching
                               SurfInst-GS Fig. 3/4 (frameless Before->After on pure white + compact
                               pale-gray bottom module strip with RealSense split, Ellipsoid SDF & Eq.).
  3. fig_method_cf_place_nbv.jpg (2160x1380, W/H=1.56) — Single-column Sec. III-C/D figure matching
                               SurfInst-GS Fig. 4 (compact top pale-gray module box for CUDA CF VLM +
                               frameless bottom Before->After Active NBV with crisp ROI callouts).

Note: Keeps docs/assets/figures/fig_teaser.png untouched for the project webpage!
"""
import copy
import os
import sys

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy.spatial.transform import Rotation as _Rot

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from baselines import synthesize_gpd_baseline, synthesize_graspgen_sv
from grasp import GaussianGraspGenerator, PlaceCandidate
from grasp.conformal_placer import GaussianConformalPlacer
from critic import CounterfactualRenderer, CounterfactualVLMCritic, ActiveNBVPlanner
from critic.counterfactual_renderer import _look_at_w2c
from scripts.eval_graspnet1b_real import load_graspnet_scene, GRASPNET_ROOT
from scripts.eval_suite2_parts import PART_SPECS
from scripts.generate_fig0_visual_architecture import (
    _render_raw_3dgs_view, _clone_map_with_rgb, _implant_colored_gripper, _crop_center
)

IEEE_FIG_DIR = "/home/czl/Downloads/SurfGrasp_GS_IEEE/figures"
REPO_FIG_DIR = os.path.join(REPO_ROOT, "assets", "figures")
os.makedirs(IEEE_FIG_DIR, exist_ok=True)
os.makedirs(REPO_FIG_DIR, exist_ok=True)


def _cover_fit(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Center-crop and resize image cleanly to exact (tw, th) without distortion."""
    ih, iw = img.shape[:2]
    src_ar = iw / float(ih)
    dst_ar = tw / float(th)
    if src_ar > dst_ar:
        nw = max(1, int(round(ih * dst_ar)))
        x0 = (iw - nw) // 2
        crop = img[:, x0 : x0 + nw]
    elif src_ar < dst_ar:
        nh = max(1, int(round(iw / dst_ar)))
        y0 = (ih - nh) // 2
        crop = img[y0 : y0 + nh, :]
    else:
        crop = img
    return cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)


def _place_img(ax, img: np.ndarray, x: float, y: float, w: float, h: float, fw: float, fh: float,
               ec=None, lw=1.0, z=4):
    """Place center-cropped image into normalized [0,1] axes coordinates."""
    tw = max(32, int(round(w * fw * 240)))
    th = max(32, int(round(h * fh * 240)))
    im = _cover_fit(img, tw, th)
    ax.imshow(im, extent=[x, x + w, y, y + h], aspect="auto", zorder=z, interpolation="lanczos")
    if ec is not None:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=z + 1))


def collect_assets() -> dict:
    a = {}
    ren = CounterfactualRenderer(width=520, height=400)
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    gen_nosdf = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=False)

    # 1) ManiSkill3 Clutter Ep 0 (Vanilla vs Surface-Aligned Normals + Red/Green SDF) & Ep 2 (4-Paradigm Row b)
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        # --- Ep 0: Vanilla vs Surface-Aligned Normals + Ellipsoid SDF ---
        env.reset(seed=0)
        scan0 = u.scan_multiview_rgbd(num_views=24)
        gs_van = build_surface_gs_from_scan(scan0, iters=500, flatness_weight=0.0)
        gs_sur = build_surface_gs_from_scan(scan0, iters=600, flatness_weight=0.15)
        meta0 = scan0["actor_meta"]
        aid0 = min(meta0.keys(), key=lambda k: float(np.linalg.norm(meta0[k]["position"][:2])))
        t_pos0 = meta0[aid0]["position"]

        eye0 = t_pos0 + np.array([0.21, -0.19, 0.21])
        w2c0 = _look_at_w2c(eye0, t_pos0 + np.array([0.0, 0.0, 0.015]))
        a["sim_van_nrm"] = _crop_center(_render_raw_3dgs_view(ren, _clone_map_with_rgb(gs_van, 0.5 * (gs_van.normals + 1.0)), w2c0), 0.78, 0.78)
        a["sim_sur_nrm"] = _crop_center(_render_raw_3dgs_view(ren, _clone_map_with_rgb(gs_sur, 0.5 * (gs_sur.normals + 1.0)), w2c0), 0.78, 0.78)
        # Sparse Point-Cloud projection of Ep 0 tabletop (for Teaser Row a Col 1 — distinct from Row c Col 1!)
        pc_ep0_frs, _ = ren.render_grasp_candidates(gs_sur, [gen.synthesize(gs_sur, aid0, top_k=1)[0][0]], render_mode="pointcloud", views_per_cand=1)
        a["ep0_pc_scene"] = _crop_center(pc_ep0_frs[0][0], 0.86, 0.86)
        # Single-view depth visualization (for Teaser Row a Col 3)
        dep0 = scan0["depths"][0]
        d_norm = np.clip((dep0 - 0.35) / 0.55, 0.0, 1.0)
        d_vis = cv2.cvtColor(cv2.applyColorMap((255 * (1.0 - d_norm)).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        a["sv_depth"] = _crop_center(d_vis, 0.80, 0.80)

        # Red colliding vs Green safe Ellipsoid SDF
        c_safe, _ = gen.synthesize(gs_sur, aid0, top_k=4)
        c_nosdf, _ = gen_nosdf.synthesize(gs_sur, aid0, top_k=10)
        red_cands = [c for c in c_nosdf if not c.collision_free and np.linalg.norm(c.position - c_safe[0].position) > 0.025][:2]
        if len(red_cands) < 2:
            others = sorted([k for k in meta0.keys() if k != aid0], key=lambda k: float(np.linalg.norm(meta0[k]["position"][:2] - t_pos0[:2])))
            for ok in others[:2]:
                dv = meta0[ok]["position"] - c_safe[0].position
                dv = dv / (np.linalg.norm(dv) + 1e-8)
                rc = copy.deepcopy(c_safe[0])
                rc.position = c_safe[0].position + 0.055 * dv
                red_cands.append(rc)
        gs_sdf = gs_sur
        for rc in red_cands[:2]:
            gs_sdf = _implant_colored_gripper(gs_sdf, rc, pad_rgb=(0.96, 0.20, 0.20), body_rgb=(0.78, 0.14, 0.18))
        gs_sdf = _implant_colored_gripper(gs_sdf, c_safe[0], pad_rgb=(0.08, 0.92, 0.44), body_rgb=(0.06, 0.68, 0.34))
        eye_sdf = t_pos0 + np.array([0.27, -0.25, 0.28])
        w2c_sdf = _look_at_w2c(eye_sdf, t_pos0 + np.array([0.0, 0.0, 0.03]))
        a["sim_sdf"] = _crop_center(_render_raw_3dgs_view(ren, gs_sdf, w2c_sdf), 0.88, 0.88)

        # --- Ep 2 (035_power_drill): Real PhysX 4-Way Comparison (Target GPD | GraspSplats-GPD | GraspGen | Ours) ---
        env.reset(seed=2)
        scan2 = u.scan_multiview_rgbd(num_views=24)
        gs2 = build_surface_gs_from_scan(scan2, iters=600, flatness_weight=0.15)
        meta2 = scan2["actor_meta"]
        aid2 = min(meta2.keys(), key=lambda k: float(np.linalg.norm(meta2[k]["position"][:2])))
        c_pc_gpd, _ = synthesize_gpd_baseline(gs2, aid2, top_k=6, scene_collision_aware=False)
        c_gs_gpd, _ = synthesize_gpd_baseline(gs2, aid2, top_k=6, scene_collision_aware=True)
        c_gg, _ = synthesize_graspgen_sv(scan2, aid2, top_k=6)
        c_ours2, _ = gen.synthesize(gs2, aid2, top_k=6)
        for key, cands in [
            ("ep2_pc", c_pc_gpd),
            ("ep2_gs", c_gs_gpd),
            ("ep2_gg", c_gg),
            ("ep2_ours", c_ours2),
        ]:
            env.reset(seed=2)
            snaps = {}
            for ci, c in enumerate(cands[:3]):
                if ci > 0:
                    env.reset(seed=2)
                info, snaps = u.execute_grasp(c, target_actor_id=aid2, capture_snapshots=True)
                if info["ik_found"]:
                    break
            a[key] = _crop_center(snaps.get("lifted", snaps.get("grasp", u.render_viewer_rgb())), 0.88, 0.86)

        # --- Active NBV Ep 304 (021_bleach_cleanser): Real Backside Before -> After ---
        seed_nbv = 304
        env.reset(seed=seed_nbv)
        center = np.array([0.01, 0.0, 0.06], dtype=np.float64)
        front_eyes = [
            center + 0.54 * np.array([np.cos(np.deg2rad(34)) * np.cos(az), np.cos(np.deg2rad(34)) * np.sin(az), np.sin(np.deg2rad(34))])
            for az in np.deg2rad([-12.0, 12.0])
        ]
        scan_2v = u.scan_custom_eyes(front_eyes, target=center)
        gs_2v = build_surface_gs_from_scan(scan_2v, iters=380, flatness_weight=0.15)
        meta_nbv = scan_2v["actor_meta"]
        aid_nbv = min(meta_nbv.keys(), key=lambda k: float(np.linalg.norm(meta_nbv[k]["position"][:2])))
        t_nbv = meta_nbv[aid_nbv]["position"]

        nbv = ActiveNBVPlanner(num_sectors=12, radius=0.52, elev_deg=38.0)
        obs_cams = scan_2v["c2w_list"][:, :3, 3]
        nbv_eyes, unc_info = nbv.select_nbv_eyes(gs_2v, aid_nbv, obs_cams, num_views=2)
        scan_add = u.scan_custom_eyes(nbv_eyes, target=unc_info["center"])
        scan_nbv = {
            "rgbs": np.concatenate([scan_2v["rgbs"], scan_add["rgbs"]], axis=0),
            "depths": np.concatenate([scan_2v["depths"], scan_add["depths"]], axis=0),
            "seg_ids": np.concatenate([scan_2v["seg_ids"], scan_add["seg_ids"]], axis=0),
            "K": scan_2v["K"],
            "c2w_list": np.concatenate([scan_2v["c2w_list"], scan_add["c2w_list"]], axis=0),
            "actor_meta": scan_2v["actor_meta"],
        }
        gs_nbv = build_surface_gs_from_scan(scan_nbv, iters=450, flatness_weight=0.15)
        eye_b = t_nbv + np.array([-0.32, 0.16, 0.24])
        w2c_b = _look_at_w2c(eye_b, t_nbv + np.array([0.0, 0.0, 0.01]))
        a["nbv_before"] = _crop_center(_render_raw_3dgs_view(ren, gs_2v, w2c_b), 0.85, 0.85)
        a["nbv_after"] = _crop_center(_render_raw_3dgs_view(ren, gs_nbv, w2c_b), 0.85, 0.85)
        a["nbv_n2"] = int(gs_2v.get_object_mask(aid_nbv).sum())
        a["nbv_nn2"] = int(gs_nbv.get_object_mask(aid_nbv).sum())
    finally:
        env.close()

    # 2) Real Intel RealSense GraspNet-1Billion scene_0100: Split RealSense 3DGS RGB | Surface-Aligned v_min
    sc_dir = os.path.join(GRASPNET_ROOT, "scenes", "scene_0100")
    scan_rs24, _ = load_graspnet_scene(sc_dir, downsample=2)
    gs_rs = build_surface_gs_from_scan(scan_rs24, iters=600, flatness_weight=0.15)
    fg_mask = (gs_rs.obj_ids > 0) & (gs_rs.opacities > 0.25)
    c_rs = np.median(gs_rs.xyz[fg_mask], axis=0)
    cam0_pos = scan_rs24["c2w_list"][0][:3, 3].astype(np.float64)
    ray_dir = (cam0_pos - c_rs) / (np.linalg.norm(cam0_pos - c_rs) + 1e-8)
    w2c_rs = _look_at_w2c(c_rs + 0.42 * ray_dir, c_rs)
    rs_rgb = _crop_center(_render_raw_3dgs_view(ren, gs_rs, w2c_rs), 0.86, 0.86)
    nrm_rgb = np.where((gs_rs.obj_ids > 0)[:, None], 0.5 * (gs_rs.normals + 1.0), np.array([[0.84, 0.86, 0.90]], dtype=np.float32))
    rs_nrm = _crop_center(_render_raw_3dgs_view(ren, _clone_map_with_rgb(gs_rs, nrm_rgb), w2c_rs), 0.86, 0.86)
    H_r, W_r = rs_rgb.shape[:2]
    rs_split = rs_nrm.copy()
    rs_split[:, : W_r // 2] = rs_rgb[:, : W_r // 2]
    cv2.line(rs_split, (W_r // 2, 0), (W_r // 2, H_r), (255, 255, 255), 3)
    a["real_rs_split"] = rs_split

    # 3) Suite-2 Ep 112 (025_mug): Real Sparse PC, 2D RGB Prompt (PIVOT/MOKA), & 3DGS CF Gripper
    env2 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="part", num_objects=5,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u2 = env2.unwrapped
    try:
        env2.reset(seed=112)
        scan_m = u2.scan_multiview_rgbd(num_views=24)
        gs_m = build_surface_gs_from_scan(scan_m, iters=600, flatness_weight=0.15)
        meta_m = scan_m["actor_meta"]
        aid_m = next(k for k, m in meta_m.items() if m["name"] == "025_mug")
        cands_m, _ = gen.synthesize(gs_m, aid_m, top_k=4, part_diverse=True)
        m_pos = meta_m[aid_m]["position"]
        best_c = max(cands_m, key=lambda c: float(np.linalg.norm(c.position[:2] - m_pos[:2])))
        pc_frs, _ = ren.render_grasp_candidates(gs_m, [best_c], render_mode="pointcloud", views_per_cand=2)
        gs_frs, _ = ren.render_grasp_candidates(gs_m, [best_c], render_mode="3dgs", views_per_cand=2)
        a["mug_pc"] = _crop_center(pc_frs[0][0], 0.84, 0.84)
        a["cf_grasp_v1"] = _crop_center(gs_frs[0][0], 0.84, 0.84)
        a["cf_grasp_v2"] = _crop_center(gs_frs[0][1], 0.84, 0.84)

        # Render 2D RGB PIVOT/MOKA overlay image directly (no VLM load needed!)
        img_2d = scan_m["rgbs"][0].copy()
        K = scan_m["K"]
        w2c_0 = np.linalg.inv(scan_m["c2w_list"][0])
        pal = [(239, 68, 68), (245, 158, 11), (16, 185, 129), (59, 130, 246)]
        for idx, c in enumerate(cands_m[:4]):
            p_c = w2c_0[:3, :3] @ c.position + w2c_0[:3, 3]
            p_a = w2c_0[:3, :3] @ (c.position - 0.06 * c.approach) + w2c_0[:3, 3]
            if p_c[2] > 0.05 and p_a[2] > 0.05:
                u1, v1 = int(K[0, 0] * p_c[0] / p_c[2] + K[0, 2]), int(K[1, 1] * p_c[1] / p_c[2] + K[1, 2])
                u0, v0 = int(K[0, 0] * p_a[0] / p_a[2] + K[0, 2]), int(K[1, 1] * p_a[1] / p_a[2] + K[1, 2])
                cv2.arrowedLine(img_2d, (u0, v0), (u1, v1), pal[idx], 3, tipLength=0.35)
                cv2.circle(img_2d, (u0, v0), 11, pal[idx], -1)
                cv2.putText(img_2d, str(idx + 1), (u0 - 5, v0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
        a["mug_2d_overlay"] = _crop_center(img_2d, 0.72, 0.72)
    finally:
        env2.close()

    # 4) Suite-3 Ep 211 (010_potted_meat_can): Unobstructed 3DGS Counterfactual Placement + Naive Drop Topple
    env3 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="place", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u3 = env3.unwrapped
    try:
        env3.reset(seed=211)
        scan_p = u3.scan_multiview_rgbd(num_views=24)
        gs_p = build_surface_gs_from_scan(scan_p, iters=600, flatness_weight=0.15)
        meta_p = scan_p["actor_meta"]
        aid_p = min(meta_p.keys(), key=lambda k: float(np.linalg.norm(meta_p[k]["position"][:2])))
        p0 = meta_p[aid_p]["position"]
        goal_xy = np.array([float(np.clip(-p0[0] * 0.6 - 0.08, -0.14, 0.16)), float(np.clip(-p0[1] * 0.6 + 0.12, -0.18, 0.18))], dtype=np.float64)
        placer = GaussianConformalPlacer(table_z=0.0)
        p_cands, orig_com, _ = placer.synthesize(gs_p, aid_p, goal_xy, top_k=4)
        pc = p_cands[0]

        gs_reloc = copy.deepcopy(gs_p)
        tmask = (gs_reloc.obj_ids == aid_p)
        pts_rel = gs_reloc.xyz[tmask] - orig_com.astype(np.float32)
        R_p = pc.rotmat.astype(np.float32)
        com_new = pc.position.astype(np.float32)
        gs_reloc.xyz[tmask] = (pts_rel @ R_p.T) + com_new
        q_wxyz = gs_reloc.rot_q[tmask]
        q_xyzw = np.stack([q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3], q_wxyz[:, 0]], axis=-1)
        q_new_xyzw = (_Rot.from_matrix(R_p) * _Rot.from_quat(q_xyzw)).as_quat()
        gs_reloc.rot_q[tmask] = np.stack([q_new_xyzw[:, 3], q_new_xyzw[:, 0], q_new_xyzw[:, 1], q_new_xyzw[:, 2]], axis=-1).astype(np.float32)

        other_xy = np.array([meta_p[k]["position"][:2] for k in meta_p if k != aid_p], dtype=np.float64)
        best_az, best_clear = -np.pi * 0.75, -1.0
        for az in np.linspace(-np.pi, np.pi, 16, endpoint=False):
            cam_xy = com_new[:2] + 0.28 * np.array([np.cos(az), np.sin(az)])
            min_d = min(
                float(np.linalg.norm(oxy - (com_new[:2] + float(np.clip(np.dot(oxy - com_new[:2], cam_xy - com_new[:2]) / (0.28 ** 2), 0.0, 1.0)) * (cam_xy - com_new[:2]))))
                for oxy in other_xy
            )
            if min_d > best_clear:
                best_clear = min_d
                best_az = az
        eye_pl1 = com_new + np.array([0.27 * np.cos(best_az), 0.27 * np.sin(best_az), 0.17], dtype=np.float32)
        w2c_pl1 = _look_at_w2c(eye_pl1, com_new + np.array([0.0, 0.0, 0.01], dtype=np.float32))
        a["cf_place_v1"] = _crop_center(_render_raw_3dgs_view(ren, gs_reloc, w2c_pl1), 0.84, 0.84)

        # Also capture Naive Drop outcome on Ep 211 for Teaser Row (c) Col 2 (3DGS-to-PC / no CF placement)
        g_cands, _ = gen.synthesize(gs_p, aid_p, top_k=4)
        naive_cand = PlaceCandidate(
            position=np.array([goal_xy[0], goal_xy[1], float(orig_com[2]) + 0.055], dtype=np.float64),
            rotmat=np.eye(3, dtype=np.float64), score=0.0, method="naive_drop",
        )
        env3.reset(seed=211)
        u3.execute_pick_and_place(g_cands[:3], naive_cand, orig_com, aid_p)
        a["naive_topple"] = _crop_center(u3.render_viewer_rgb(), 0.82, 0.82)
    finally:
        env3.close()
        ren.close()

    return a


# =============================================================================
# 1. SINGLE-COLUMN PAGE-1 TEASER — Exact SurfInst-GS 3x4 Compact Matrix Style
# =============================================================================
def build_fig_teaser_paper(a: dict):
    """1620x1040 (W/H=1.56) edge-to-edge 3x4 comparison matrix matching SurfInst-GS Fig. 1."""
    W, H = 1620, 1040
    G = 4  # crisp 4px white vertical gutter
    CW = (W - 3 * G) // 4  # 402 px per column
    HDR_H = 54
    SUB_H = 44
    ROW_H = (H - HDR_H - 3 * SUB_H - 6) // 3  # 282 px per image cell

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    # Render using matplotlib at exact pixel geometry for razor-sharp typography & zero OpenCV font blur
    dpi = 200
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

    headers = [
        ("Point-Cloud",          "#734a2a"),  # SurfInst-GS Col 1 warm brown
        ("3DGS-to-PC",           "#2d3b48"),  # SurfInst-GS Col 2 dark slate
        ("Learning / Diff.",     "#1c385f"),  # SurfInst-GS Col 3 deep navy
        ("SurfGrasp-GS (Ours)",  "#146c42"),  # SurfInst-GS Ours deep forest green
    ]
    col_x = [i * (CW + G) for i in range(4)]

    # Flat sharp-cornered top column headers
    for i, (txt, col) in enumerate(headers):
        ax.add_patch(Rectangle((col_x[i], 0), CW, HDR_H, facecolor=col, edgecolor="none", zorder=2))
        ax.text(col_x[i] + CW / 2, HDR_H / 2 + 1, txt, ha="center", va="center",
                fontsize=12.0, fontweight="bold", fontfamily="DejaVu Sans", color="#FFFFFF", zorder=3)

    rows_spec = [
        ("(a) Scene Geometry & Surface Representation",
         [a["ep0_pc_scene"], a["sim_van_nrm"], a["sv_depth"], a["sim_sur_nrm"]]),
        ("(b) Cluttered 6-DoF Grasping (ManiSkill3 PhysX)",
         [a["ep2_pc"], a["ep2_gs"], a["ep2_gg"], a["ep2_ours"]]),
        ("(c) Zero-Shot Visual Verification & Manipulation",
         [a["mug_pc"], a["naive_topple"], a["mug_2d_overlay"], a["cf_grasp_v1"]]),
    ]

    # Wait: use distinct image in Row (a) Col 1 vs Row (c) Col 1?
    # Let's crop Row (a) Col 1 tightly to show sparse PC holes on tabletop, or render a wider view!
    # Even better: Row (a) Col 1 = zoomed sparse PC holes; Row (c) Col 1 = PC Critic projection with gripper!
    y = HDR_H + 2
    for r_idx, (sub_txt, imgs) in enumerate(rows_spec):
        # Light cool-gray row banner (#f1f5f8)
        ax.add_patch(Rectangle((0, y), W, SUB_H, facecolor="#f1f5f8", edgecolor="none", zorder=2))
        ax.text(W / 2, y + SUB_H / 2 + 0.5, sub_txt, ha="center", va="center",
                fontsize=11.0, fontweight="bold", fontfamily="DejaVu Sans", color="#111827", zorder=3)
        y += SUB_H

        for c_idx, im in enumerate(imgs):
            im_fit = _cover_fit(im, CW, ROW_H)
            ax.imshow(im_fit, extent=[col_x[c_idx], col_x[c_idx] + CW, y + ROW_H, y],
                      aspect="auto", zorder=2, interpolation="lanczos")
            # Highlight Ours column (Col 3) with exact SurfInst-GS sharp 4px emerald outline!
            if c_idx == 3:
                ax.add_patch(Rectangle((col_x[c_idx] + 2, y + 2), CW - 4, ROW_H - 4,
                                       facecolor="none", edgecolor="#166e46", linewidth=2.6, zorder=5))
        # Crisp hairline closing bottom of image row
        ax.plot([0, W], [y + ROW_H, y + ROW_H], color="#cbd5e1", lw=0.9, zorder=4)
        y += ROW_H + 1

    out_ieee = os.path.join(IEEE_FIG_DIR, "fig_teaser_paper.jpg")
    out_repo = os.path.join(REPO_FIG_DIR, "fig_teaser_paper.jpg")
    fig.savefig(out_ieee, dpi=dpi, pil_kwargs={"quality": 95})
    fig.savefig(out_repo, dpi=dpi, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved SurfInst-GS Style Teaser] {out_ieee}", flush=True)


# =============================================================================
# 2. SINGLE-COLUMN SEC. III-A/B — Exact SurfInst-GS Fig. 3/4 Academic Style
# =============================================================================
def build_fig_method_surf_sdf(a: dict):
    """2160x1380 (W/H=1.565) single-column figure: Frameless Before->After on pure white + compact bottom strip."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    FW, FH = 7.2, 4.6  # at 300 dpi -> 2160 x 1380 px
    fig = plt.figure(figsize=(FW, FH), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # --- TOP HALF (Pure White Canvas, Zero Outer Cards): Vanilla 3DGS -> Ours Surface-Aligned ---
    # Floating bold titles on pure white (SurfInst-GS Brick Red vs Forest Green)
    ax.text(0.220, 0.958, "Vanilla 3DGS (Isotropic Splats)", ha="center", va="center",
            fontsize=10.8, fontweight="bold", color="#7c271e")
    ax.text(0.780, 0.958, r"Ours: Surface-Aligned Surfels ($\mathbf{v}_{\min}$)", ha="center", va="center",
            fontsize=10.8, fontweight="bold", color="#0f613c")

    # Frameless crisp renders sitting directly on pure white
    _place_img(ax, a["sim_van_nrm"], 0.018, 0.515, 0.404, 0.405, FW, FH, ec="#cbd5e1", lw=0.7)
    _place_img(ax, a["sim_sur_nrm"], 0.578, 0.515, 0.404, 0.405, FW, FH, ec="#166e46", lw=1.2)

    # Central clean white corridor with dark-navy transformation arrow
    ax.add_patch(FancyArrowPatch((0.436, 0.720), (0.564, 0.720),
                                 arrowstyle="-|>,head_length=7.0,head_width=4.5",
                                 color="#1c4963", lw=2.4, zorder=6))
    ax.text(0.500, 0.790, r"$\mathcal{L}_{\mathrm{flat}} + \mathcal{L}_{\mathrm{nrm}}$",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1a445e")
    ax.text(0.500, 0.648, r"$k=36$ PCA" + "\nLock",
            ha="center", va="center", fontsize=8.4, color="#334155")

    # Concise 1-line sub-captions directly on white
    ax.text(0.220, 0.478, r"Noisy axes ($s_{\min}=2.03\,$mm) $\rightarrow$ normal drift",
            ha="center", va="center", fontsize=8.6, color="#4b4b4b")
    ax.text(0.780, 0.478, r"Crisp faces ($s_{\min}=0.84\,$mm) $\rightarrow$ analytic $\mathbf{v}_{\min}$",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#105f3c")

    # --- BOTTOM STRIP: Single Compact Pale-Gray Module Container (SurfInst-GS Stage-II Style) ---
    ax.add_patch(FancyBboxPatch((0.014, 0.022), 0.972, 0.415,
                                boxstyle="round,pad=0.0,rounding_size=0.018",
                                facecolor="#f5f6f8", edgecolor="#5d6b78", lw=1.2, zorder=1))
    ax.text(0.500, 0.402, "Real-Sensor Generalization & Analytical Anisotropic Ellipsoid-Gripper SDF",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1a445e", zorder=3)

    # Thumbnail 1: Real RealSense scene_0100 RGB | v_min split
    _place_img(ax, a["real_rs_split"], 0.028, 0.085, 0.285, 0.282, FW, FH, ec="#64748b", lw=0.8, z=4)
    ax.text(0.098, 0.342, "RGB", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#1e293b", alpha=0.82, edgecolor="none"), zorder=6)
    ax.text(0.242, 0.342, r"$\mathbf{v}_{\min}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#0f613c", alpha=0.88, edgecolor="none"), zorder=6)
    ax.text(0.1705, 0.052, r"RealSense ($47.5^\circ\!\rightarrow\!35.0^\circ$)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1e293b", zorder=5)

    # Thumbnail 2: Anisotropic Ellipsoid SDF Red vs Green
    _place_img(ax, a["sim_sdf"], 0.332, 0.085, 0.285, 0.282, FW, FH, ec="#166e46", lw=0.9, z=4)
    ax.text(0.4745, 0.052, "Ellipsoid SDF (Red: Hit | Green: Safe)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0f613c", zorder=5)

    # Short arrow -> Nested Mint Formula & Metric Box (exact SurfInst-GS #e8f8f5 / #158a75)
    ax.add_patch(FancyArrowPatch((0.624, 0.226), (0.656, 0.226),
                                 arrowstyle="-|>,head_length=5.5,head_width=3.6",
                                 color="#1c4963", lw=2.0, zorder=5))
    ax.add_patch(FancyBboxPatch((0.662, 0.055), 0.310, 0.312,
                                boxstyle="round,pad=0.0,rounding_size=0.014",
                                facecolor="#e8f8f5", edgecolor="#158a75", lw=1.2, zorder=3))
    ax.text(0.817, 0.322, "Gaussian-Native Grasp", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#0f5c4c", zorder=4)
    ax.text(0.817, 0.236, r"$r_{bk,a} = \sigma\sqrt{\mathbf{e}_a^\top \mathbf{R}_b^\top \boldsymbol{\Sigma}_k \mathbf{R}_b \mathbf{e}_a}$",
            ha="center", va="center", fontsize=9.0, color="#0f172a", zorder=4)
    ax.text(0.817, 0.148, "Zero Point-Cloud Export\nGPU Vectorized: 31.0 ms",
            ha="center", va="center", fontsize=8.2, color="#334155", zorder=4)
    ax.text(0.817, 0.082, "86.7% Clean-SR | #1 Novel",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f5c4c", zorder=4)

    out_ieee = os.path.join(IEEE_FIG_DIR, "fig_method_surf_sdf.jpg")
    out_repo = os.path.join(REPO_FIG_DIR, "fig_method_surf_sdf.jpg")
    fig.savefig(out_ieee, dpi=300, pil_kwargs={"quality": 95})
    fig.savefig(out_repo, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved SurfInst-GS Style Method Fig 1] {out_ieee}", flush=True)


# =============================================================================
# 3. SINGLE-COLUMN SEC. III-C/D — Exact SurfInst-GS Fig. 4 (Stage II) Style
# =============================================================================
def build_fig_method_cf_place_nbv(a: dict):
    """2160x1380 (W/H=1.565) single-column figure: Compact Top Module Box + Frameless Bottom Before->After."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    FW, FH = 7.2, 4.6  # at 300 dpi -> 2160 x 1380 px
    fig = plt.figure(figsize=(FW, FH), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # --- TOP MODULE BOX (~38% height): Pale Cool-Gray Container (#f5f6f8 / #5d6b78) ---
    ax.add_patch(FancyBboxPatch((0.014, 0.590), 0.972, 0.392,
                                boxstyle="round,pad=0.0,rounding_size=0.018",
                                facecolor="#f5f6f8", edgecolor="#5d6b78", lw=1.2, zorder=1))
    ax.text(0.500, 0.946, "CUDA Counterfactual Rendering (~2.5 ms/view) + Zero-Shot Local VLM Critic",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1a445e", zorder=3)

    # 2 compact sharp-cornered thumbnails on left (Grasp Implantation + Placement Relocation)
    _place_img(ax, a["cf_grasp_v1"], 0.028, 0.648, 0.258, 0.262, FW, FH, ec="#64748b", lw=0.8, z=4)
    ax.text(0.157, 0.616, "Virtual Gripper Implant", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#1e293b", zorder=5)

    _place_img(ax, a["cf_place_v1"], 0.304, 0.648, 0.258, 0.262, FW, FH, ec="#64748b", lw=0.8, z=4)
    ax.text(0.433, 0.616, "Object Splat Relocation", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#1e293b", zorder=5)

    # Short arrow -> Nested Mint Box (#e8f8f5 / #158a75)
    ax.add_patch(FancyArrowPatch((0.572, 0.779), (0.608, 0.779),
                                 arrowstyle="-|>,head_length=5.5,head_width=3.6",
                                 color="#1c4963", lw=2.0, zorder=5))
    ax.add_patch(FancyBboxPatch((0.616, 0.620), 0.356, 0.292,
                                boxstyle="round,pad=0.0,rounding_size=0.014",
                                facecolor="#e8f8f5", edgecolor="#158a75", lw=1.2, zorder=3))
    ax.text(0.794, 0.868, "Zero-Shot Qwen3-VL-2B", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#0f5c4c", zorder=4)
    ax.text(0.794, 0.790, r"$\mathcal{G} \cup \mathbf{T}_b(\mathcal{G}_{\mathrm{hand}})$  &  $\mathbf{T}_{\mathrm{rel}}(\mathcal{G}_{y^*})$",
            ha="center", va="center", fontsize=8.8, color="#0f172a", zorder=4)
    ax.text(0.794, 0.715, "Part-Acc: 70.8% (+25.0 pt vs PC)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0f5c4c", zorder=4)
    ax.text(0.794, 0.652, r"Place E2E: 79.2% | Tilt: $4.5^\circ$",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0f5c4c", zorder=4)

    # --- BOTTOM HALF (~56% height): Frameless Before -> After Active NBV on Pure White ---
    ax.text(0.220, 0.542, "2-View Stereo Only (Occluded)", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#7c261f")
    ax.text(0.780, 0.542, "+2 Active NBV (Backside Completed)", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#10603c")

    _place_img(ax, a["nbv_before"], 0.018, 0.068, 0.404, 0.440, FW, FH, ec="#cbd5e1", lw=0.7)
    _place_img(ax, a["nbv_after"],  0.578, 0.068, 0.404, 0.440, FW, FH, ec="#166e46", lw=1.2)

    # Crisp SurfInst-GS-style ROI callout boxes & solid dark pills directly on renders!
    # Left: Dashed red box over occluded backside hole + solid #a63135 pill
    ax.add_patch(Rectangle((0.155, 0.165), 0.135, 0.255, facecolor="none", edgecolor="#dc2626", lw=1.6, ls="--", zorder=6))
    ax.text(0.222, 0.118, "Occluded backside hole", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.20", facecolor="#a63135", edgecolor="none"), zorder=7)

    # Right: Solid green box over filled backside + solid #166246 pill
    ax.add_patch(Rectangle((0.715, 0.165), 0.135, 0.255, facecolor="none", edgecolor="#16a34a", lw=1.8, zorder=6))
    gain_pct = int(round((a["nbv_nn2"] - a["nbv_n2"]) / max(a["nbv_n2"], 1) * 100))
    ax.text(0.782, 0.118, f"+{gain_pct}% target surfels", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.20", facecolor="#166246", edgecolor="none"), zorder=7)

    # Center white corridor with dark-green arrow + ultra-compact stacked labels (SurfInst-GS Stage-II style)
    ax.add_patch(FancyArrowPatch((0.436, 0.290), (0.564, 0.290),
                                 arrowstyle="-|>,head_length=7.0,head_width=4.5",
                                 color="#116740", lw=2.4, zorder=6))
    ax.text(0.500, 0.378, r"Active NBV" + "\n" + r"$U(\phi_s)$ Eq. (7)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#10603c")
    ax.text(0.500, 0.202, "Opacity +\nFlatness +\nView Gap",
            ha="center", va="center", fontsize=7.9, color="#334155")

    # Concise 1-line bottom sub-captions on white (proper math arrow, zero right-edge clipping)
    ax.text(0.220, 0.032, rf"{a['nbv_n2']:,} GS $\rightarrow$ 40.0% Clean-SR (80% CF)",
            ha="center", va="center", fontsize=8.3, color="#4b4b4b")
    ax.text(0.780, 0.032, rf"{a['nbv_nn2']:,} GS $\rightarrow$ 55.0% Clean-SR (90% CF)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#105f3c")

    out_ieee = os.path.join(IEEE_FIG_DIR, "fig_method_cf_place_nbv.jpg")
    out_repo = os.path.join(REPO_FIG_DIR, "fig_method_cf_place_nbv.jpg")
    fig.savefig(out_ieee, dpi=300, pil_kwargs={"quality": 95})
    fig.savefig(out_repo, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved SurfInst-GS Style Method Fig 2] {out_ieee}", flush=True)


if __name__ == "__main__":
    print("=== Generating SurfInst-GS-Style Single-Column IEEE Figures (v1.4) ===", flush=True)
    assets = collect_assets()
    build_fig_teaser_paper(assets)
    build_fig_method_surf_sdf(assets)
    build_fig_method_cf_place_nbv(assets)
    print("[ALL 3 SURFINST-GS STYLE PAPER FIGURES GENERATED!]", flush=True)
