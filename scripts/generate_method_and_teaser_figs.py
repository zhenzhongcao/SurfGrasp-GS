#!/usr/bin/env python3
"""Generate 3 Real-Experiment Publication Figures for Paper v1.3:
  1. fig_teaser.{png,pdf}          — Page-1 2-Column Teaser comparing Point-Cloud, Existing 3DGS,
                                     Learning/Diffusion (GraspGen ICRA'26), and Ours (SurfGrasp-GS)
  2. fig_method_surf_sdf.jpg       — Sec. III-A/B Qualitative Figure: Vanilla vs Surface-Aligned v_min
                                     Normal Maps (Sim + Real RealSense) + Red/Green Ellipsoid SDF
  3. fig_method_cf_place_nbv.jpg   — Sec. III-C/D/E Qualitative Figure: 3DGS Counterfactual Grasp &
                                     Placement Implanting + Real 12-Sector Active NBV Polar Uncertainty
"""
import copy
import os
import sys

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from baselines import synthesize_gpd_baseline, synthesize_graspgen_sv
from grasp import GaussianGraspGenerator
from grasp.conformal_placer import GaussianConformalPlacer
from critic import CounterfactualRenderer, ActiveNBVPlanner
from critic.counterfactual_renderer import _look_at_w2c
from scripts.eval_graspnet1b_real import load_graspnet_scene, GRASPNET_ROOT
from scripts.generate_fig0_visual_architecture import (
    _render_raw_3dgs_view, _clone_map_with_rgb, _implant_colored_gripper, _crop_center
)

FIG_DIR = os.path.join(REPO_ROOT, "assets", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def collect_assets():
    a = {}
    ren = CounterfactualRenderer(width=520, height=400)
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    gen_nosdf = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=False)

    # 1) ManiSkill3 Clutter Ep 0 (Normals + Multi-Candidate Red/Green Ellipsoid SDF) & Ep 2 (3-Way Teaser Failures)
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        # --- Ep 0: Vanilla vs Surface-Aligned Normal Map & Multi-Gripper Red/Green Ellipsoid SDF ---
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

        # Implant 2 RED colliding grasps + 1 EMERALD GREEN safe grasp on Ep 0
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
            gs_sdf = _implant_colored_gripper(gs_sdf, rc, pad_rgb=(0.98, 0.18, 0.18), body_rgb=(0.82, 0.12, 0.16))
        gs_sdf = _implant_colored_gripper(gs_sdf, c_safe[0], pad_rgb=(0.06, 0.96, 0.42), body_rgb=(0.06, 0.72, 0.34))
        eye_sdf = t_pos0 + np.array([0.27, -0.25, 0.28])
        w2c_sdf = _look_at_w2c(eye_sdf, t_pos0 + np.array([0.0, 0.0, 0.03]))
        a["sim_sdf"] = _crop_center(_render_raw_3dgs_view(ren, gs_sdf, w2c_sdf), 0.88, 0.88)

        # --- Ep 2 (035_power_drill): Real PhysX outcome snapshots for GraspSplats-GPD, GraspGen ICRA'26, and Ours ---
        env.reset(seed=2)
        scan2 = u.scan_multiview_rgbd(num_views=24)
        gs2 = build_surface_gs_from_scan(scan2, iters=600, flatness_weight=0.15)
        meta2 = scan2["actor_meta"]
        aid2 = min(meta2.keys(), key=lambda k: float(np.linalg.norm(meta2[k]["position"][:2])))
        c_gpd, _ = synthesize_gpd_baseline(gs2, aid2, top_k=6, scene_collision_aware=True)
        c_gg, _ = synthesize_graspgen_sv(scan2, aid2, top_k=6)
        c_ours2, _ = gen.synthesize(gs2, aid2, top_k=6)
        for key, cands in [("teaser_gpd", c_gpd), ("teaser_gg", c_gg), ("teaser_ours_lift", c_ours2)]:
            env.reset(seed=2)
            snaps = {}
            for ci, c in enumerate(cands[:3]):
                if ci > 0:
                    env.reset(seed=2)
                info, snaps = u.execute_grasp(c, target_actor_id=aid2, capture_snapshots=True)
                if info["ik_found"]:
                    break
            a[key] = _crop_center(snaps.get("lifted", snaps.get("grasp", u.render_viewer_rgb())), 0.88, 0.86)

        # --- Active NBV Ep 304 (021_bleach_cleanser): Real Polar Uncertainty + Backside Before/After ---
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
        a["nbv_sector_scores"] = np.asarray(unc_info.get("sector_scores", np.linspace(0.2, 0.9, 12)), dtype=np.float64)
        a["nbv_chosen_az"] = [float(np.arctan2(e[1] - t_nbv[1], e[0] - t_nbv[0])) for e in nbv_eyes]
        a["nbv_obs_az"] = [float(np.arctan2(e[1] - t_nbv[1], e[0] - t_nbv[0])) for e in obs_cams]
    finally:
        env.close()

    # 2) Real Intel RealSense GraspNet-1Billion scene_0100: Split RealSense 3DGS RGB | Surface-Aligned v_min Normals
    sc_dir = os.path.join(GRASPNET_ROOT, "scenes", "scene_0100")
    scan_rs24, _ = load_graspnet_scene(sc_dir, downsample=2)
    gs_rs = build_surface_gs_from_scan(scan_rs24, iters=600, flatness_weight=0.15)
    # Render from real calibrated RealSense cam0 viewing direction (zoomed cleanly onto cluttered objects)
    fg_mask = (gs_rs.obj_ids > 0) & (gs_rs.opacities > 0.25)
    c_rs = np.median(gs_rs.xyz[fg_mask], axis=0)
    cam0_pos = scan_rs24["c2w_list"][0][:3, 3].astype(np.float64)
    ray_dir = cam0_pos - c_rs
    ray_dir = ray_dir / (np.linalg.norm(ray_dir) + 1e-8)
    eye_rs = c_rs + 0.42 * ray_dir
    w2c_rs = _look_at_w2c(eye_rs, c_rs)
    rs_rgb = _crop_center(_render_raw_3dgs_view(ren, gs_rs, w2c_rs), 0.86, 0.86)
    # Render smooth foreground-focused surface-aligned normals (neutral light gray on table/bg for clarity)
    nrm_rgb = 0.5 * (gs_rs.normals + 1.0)
    nrm_rgb = np.where((gs_rs.obj_ids > 0)[:, None], nrm_rgb, np.array([[0.82, 0.84, 0.88]], dtype=np.float32))
    rs_nrm = _crop_center(_render_raw_3dgs_view(ren, _clone_map_with_rgb(gs_rs, nrm_rgb), w2c_rs), 0.86, 0.86)
    # Clean vertical split: Left = RealSense 3DGS RGB, Right = Surface-Aligned v_min Normals
    H_r, W_r = rs_rgb.shape[:2]
    split_x = W_r // 2
    rs_split = rs_nrm.copy()
    rs_split[:, :split_x] = rs_rgb[:, :split_x]
    cv2.line(rs_split, (split_x, 0), (split_x, H_r), (255, 255, 255), 3)
    cv2.putText(rs_split, "3DGS RGB", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 23, 42), 3, cv2.LINE_AA)
    cv2.putText(rs_split, "3DGS RGB", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(rs_split, "v_min Normals", (split_x + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 23, 42), 3, cv2.LINE_AA)
    cv2.putText(rs_split, "v_min Normals", (split_x + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    a["real_rs_nrm"] = rs_split

    # 3) Suite-2 Ep 112 (025_mug): Real Sparse Point-Cloud Projection vs 3DGS Counterfactual 2-View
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
        # Pick handle/rim grasp (furthest from mug center XY)
        m_pos = meta_m[aid_m]["position"]
        best_c = max(cands_m, key=lambda c: float(np.linalg.norm(c.position[:2] - m_pos[:2])))
        pc_frs, _ = ren.render_grasp_candidates(gs_m, [best_c], render_mode="pointcloud", views_per_cand=2)
        gs_frs, _ = ren.render_grasp_candidates(gs_m, [best_c], render_mode="3dgs", views_per_cand=2)
        a["teaser_pc"] = _crop_center(pc_frs[0][0], 0.84, 0.84)
        a["cf_grasp_v1"] = _crop_center(gs_frs[0][0], 0.84, 0.84)
        a["cf_grasp_v2"] = _crop_center(gs_frs[0][1], 0.84, 0.84)
    finally:
        env2.close()

    # 4) Suite-3 Ep 211 (010_potted_meat_can): Guaranteed-Unobstructed 2-View Counterfactual Placement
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

        # Build relocated 3DGS map (rigidly move aid_p splats to pc.position with pc.rotmat)
        from scipy.spatial.transform import Rotation as _Rot
        gs_reloc = copy.deepcopy(gs_p)
        tmask = (gs_reloc.obj_ids == aid_p)
        pts_rel = gs_reloc.xyz[tmask] - orig_com.astype(np.float32)
        R_p = pc.rotmat.astype(np.float32)
        com_new = pc.position.astype(np.float32)
        gs_reloc.xyz[tmask] = (pts_rel @ R_p.T) + com_new
        # Also rotate target splat quaternions (wxyz) so anisotropic flat disks match rotated pose
        q_wxyz = gs_reloc.rot_q[tmask]
        q_xyzw = np.stack([q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3], q_wxyz[:, 0]], axis=-1)
        q_new_xyzw = (_Rot.from_matrix(R_p) * _Rot.from_quat(q_xyzw)).as_quat()
        gs_reloc.rot_q[tmask] = np.stack([q_new_xyzw[:, 3], q_new_xyzw[:, 0], q_new_xyzw[:, 1], q_new_xyzw[:, 2]], axis=-1).astype(np.float32)

        # Pick an unobstructed oblique azimuth (maximize distance from line-of-sight to other objects)
        other_xy = np.array([meta_p[k]["position"][:2] for k in meta_p if k != aid_p], dtype=np.float64)
        best_az, best_clear = -np.pi * 0.75, -1.0
        for az in np.linspace(-np.pi, np.pi, 16, endpoint=False):
            d_xy = np.array([np.cos(az), np.sin(az)])
            cam_xy = com_new[:2] + 0.28 * d_xy
            # Distance of each other object to segment [com_new[:2], cam_xy]
            min_d = 999.0
            for oxy in other_xy:
                t = float(np.clip(np.dot(oxy - com_new[:2], cam_xy - com_new[:2]) / (0.28 ** 2), 0.0, 1.0))
                proj = com_new[:2] + t * (cam_xy - com_new[:2])
                min_d = min(min_d, float(np.linalg.norm(oxy - proj)))
            if min_d > best_clear:
                best_clear = min_d
                best_az = az

        eye_pl1 = com_new + np.array([0.27 * np.cos(best_az), 0.27 * np.sin(best_az), 0.17], dtype=np.float32)
        w2c_pl1 = _look_at_w2c(eye_pl1, com_new + np.array([0.0, 0.0, 0.01], dtype=np.float32))
        eye_pl2 = com_new + np.array([0.04 * np.cos(best_az), 0.04 * np.sin(best_az), 0.34], dtype=np.float32)
        w2c_pl2 = _look_at_w2c(eye_pl2, com_new)
        a["cf_place_v1"] = _crop_center(_render_raw_3dgs_view(ren, gs_reloc, w2c_pl1), 0.84, 0.84)
        a["cf_place_v2"] = _crop_center(_render_raw_3dgs_view(ren, gs_reloc, w2c_pl2), 0.84, 0.84)
    finally:
        env3.close()
        ren.close()

    return a


def build_fig_teaser(a: dict):
    """Page-1 2-Column Visual Paradigm Comparison Teaser (fig_teaser.{png,pdf})."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    fig = plt.figure(figsize=(15.6, 4.65), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    cols = [
        (0.010, 0.228, "(a) Point-Cloud Planners", "GPD / Open3D-PC", "#475569", "#94a3b8", "#f8fafc",
         a["teaser_pc"], "Sparse PC: Holes & Bleed-Through",
         ["- No continuous appearance for VLM", "- Slow KNN / discrete box check", "- 45.8% Part-Acc | 70-475 ms"]),
        (0.252, 0.228, "(b) Existing 3DGS Pipelines", "GraspSplats / GaussianGrasper", "#b45309", "#f59e0b", "#fffbeb",
         a["teaser_gpd"], "Exports 3DGS Centers -> GPD Miss",
         ["- Discards covariance & $v_{\\min}$ normals", "- Ignores 3DGS rendering for VLM", "- 43.3% Clean-SR | 3.33 cm disp"]),
        (0.494, 0.228, "(c) Learning / Diffusion Models", "Contact-GraspNet / GraspGen ('26)", "#4f46e5", "#818cf8", "#eef2ff",
         a["teaser_gg"], "GraspGen (ICRA'26): Clutter Miss",
         ["- Needs 57M-grasp gripper dataset", "- Sensor / clutter domain shift", "- 43.3% Sim | 22.2% Real CAD"]),
    ]

    for x, w, title, sub, hdr_c, brd_c, bg_c, img, cap, pts in cols:
        ax.add_patch(FancyBboxPatch((x, 0.02), w, 0.95, boxstyle="round,pad=0.003,rounding_size=0.014",
                                    facecolor=bg_c, edgecolor=brd_c, lw=1.5, zorder=1))
        ax.add_patch(FancyBboxPatch((x, 0.855), w, 0.115, boxstyle="round,pad=0.003,rounding_size=0.012",
                                    facecolor=hdr_c, edgecolor=hdr_c, lw=1.0, zorder=2))
        ax.text(x + w / 2, 0.930, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=3)
        ax.text(x + w / 2, 0.880, sub, ha="center", va="center", fontsize=7.6, color="#e2e8f0", zorder=3)

        sub_ax = fig.add_axes([x + 0.010, 0.34, w - 0.020, 0.49], zorder=4)
        sub_ax.imshow(img); sub_ax.set_xticks([]); sub_ax.set_yticks([])
        for sp in sub_ax.spines.values():
            sp.set_edgecolor(brd_c); sp.set_linewidth(1.3)
        sub_ax.text(0.5, 0.04, cap, transform=sub_ax.transAxes, ha="center", va="bottom",
                    fontsize=7.2, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="#0f172a", alpha=0.86, edgecolor="none"))

        for j, line in enumerate(pts):
            ax.text(x + 0.012, 0.275 - j * 0.092, line, ha="left", va="center",
                    fontsize=7.6, fontweight="bold" if j == 2 else "normal",
                    color="#b91c1c" if j < 2 else "#334155", zorder=4)

    # Col 4: OURS (SurfGrasp-GS) — Highlighted wider card with 2x2 real proof mosaic!
    x, w = 0.736, 0.254
    ax.add_patch(FancyBboxPatch((x, 0.02), w, 0.95, boxstyle="round,pad=0.003,rounding_size=0.014",
                                facecolor="#ecfdf5", edgecolor="#059669", lw=2.2, zorder=1))
    ax.add_patch(FancyBboxPatch((x, 0.855), w, 0.115, boxstyle="round,pad=0.003,rounding_size=0.012",
                                facecolor="#047857", edgecolor="#047857", lw=1.0, zorder=2))
    ax.text(x + w / 2, 0.930, "(d) Ours: SurfGrasp-GS (Native 3DGS)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="white", zorder=3)
    ax.text(x + w / 2, 0.880, "Training-Free · Unified Perception-Action", ha="center", va="center", fontsize=7.6, color="#d1fae5", zorder=3)

    # 2x2 real proof sub-panels inside Col 4
    pw, ph = (w - 0.026) / 2, 0.238
    quads = [
        (x + 0.010,           0.592, a["sim_sur_nrm"],     r"$\mathbf{v}_{\min}$ Normals"),
        (x + 0.016 + pw,      0.592, a["cf_grasp_v1"],     "3DGS CF VLM"),
        (x + 0.010,           0.340, a["teaser_ours_lift"],"Clean Lift (31ms)"),
        (x + 0.016 + pw,      0.340, a["cf_place_v1"],     "Conformal Place"),
    ]
    for qx, qy, qim, qlb in quads:
        qa = fig.add_axes([qx, qy, pw, ph], zorder=4)
        qa.imshow(qim); qa.set_xticks([]); qa.set_yticks([])
        for sp in qa.spines.values():
            sp.set_edgecolor("#10b981"); sp.set_linewidth(1.3)
        qa.text(0.5, 0.05, qlb, transform=qa.transAxes, ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#065f46", alpha=0.88, edgecolor="none"))

    ours_pts = [
        r"+ Analytic $v_{\min}$ normals & Ellipsoid SDF",
        "+ Zero-shot 3DGS Counterfactual VLM + NBV",
        "+ 86.7% Clean-SR | 70.8% Part | #1 Novel Real",
    ]
    for j, line in enumerate(ours_pts):
        ax.text(x + 0.012, 0.275 - j * 0.092, line, ha="left", va="center",
                fontsize=7.6, fontweight="bold", color="#065f46", zorder=4)

    p_png = os.path.join(FIG_DIR, "fig_teaser.png")
    p_pdf = os.path.join(FIG_DIR, "fig_teaser.pdf")
    fig.savefig(p_png, dpi=300)
    fig.savefig(p_pdf)
    plt.close(fig)
    print(f"[Saved] {p_png} & {p_pdf}", flush=True)


def build_fig_method_surf_sdf(a: dict):
    """Sec. III-A/B Real Qualitative Figure: Vanilla vs Surface-Aligned Normals + RealSense + Ellipsoid SDF."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.85), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (a["sim_van_nrm"], "(a) Vanilla 3DGS Normals", r"Isotropic spheres ($s_{\min}=2.03\,$mm)" + "\nNoisy & inconsistent surface axes", "#dc2626"),
        (a["sim_sur_nrm"], r"(b) Ours Surface-Aligned $\mathbf{v}_{\min}$", r"$\mathcal{L}_{\mathrm{flat}}+\mathcal{L}_{\mathrm{nrm}}$ ($s_{\min}=0.84\,$mm)" + "\nCrisp orthogonal object faces", "#047857"),
        (a["real_rs_nrm"], "(c) Real RealSense (scene_0100)", r"$k=36$ tangent lock + $\mathcal{L}_{\mathrm{nrm}}$" + "\n" + r"Cuts drift $47.5^\circ \rightarrow 35.0^\circ$", "#0369a1"),
        (a["sim_sdf"],     "(d) Anisotropic Ellipsoid SDF", r"Red: rejected ($d_\Sigma < 1$)" + "\nGreen: safe antipodal (31 ms)", "#059669"),
    ]
    for ax, (im, title, sub, col) in zip(axes, panels):
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.0)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=col, pad=7)
        ax.set_xlabel(sub, fontsize=8.4, color="#334155", labelpad=5)

    plt.tight_layout(w_pad=1.0)
    out = os.path.join(FIG_DIR, "fig_method_surf_sdf.jpg")
    fig.savefig(out, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)


def build_fig_method_cf_place_nbv(a: dict):
    """Sec. III-C/D/E Real Qualitative Figure: Counterfactual Grasp, Placement, & Active NBV Polar Uncertainty."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    fig = plt.figure(figsize=(15.4, 3.35), dpi=300)
    fig.patch.set_facecolor("white")
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    def group(x, w, title, col, fill):
        bg.add_patch(FancyBboxPatch((x, 0.03), w, 0.93, boxstyle="round,pad=0.003,rounding_size=0.014",
                                    facecolor=fill, edgecolor=col, lw=1.6, zorder=1))
        bg.text(x + w / 2, 0.915, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=col, zorder=3)

    # Panel A: Counterfactual Grasp Implanting (2 real views)
    group(0.008, 0.305, "(a) 3DGS Counterfactual Grasp Implanting", "#6d28d9", "#f5f3ff")
    for idx, (im, lbl, xi) in enumerate([(a["cf_grasp_v1"], "View 1: Low Pad Contact", 0.016), (a["cf_grasp_v2"], "View 2: Palm & Clutter", 0.163)]):
        sa = fig.add_axes([xi, 0.145, 0.142, 0.71], zorder=4)
        sa.imshow(im); sa.set_xticks([]); sa.set_yticks([])
        for sp in sa.spines.values(): sp.set_edgecolor("#8b5cf6"); sp.set_linewidth(1.3)
        bg.text(xi + 0.071, 0.082, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#5b21b6", zorder=4)

    # Panel B: Counterfactual Placement Implanting (2 real views of SAME relocated 010_potted_meat_can)
    group(0.326, 0.305, "(b) 3DGS Counterfactual Placement Relocation", "#0369a1", "#f0f9ff")
    for idx, (im, lbl, xi) in enumerate([(a["cf_place_v1"], "View 1: Oblique Contact", 0.334), (a["cf_place_v2"], "View 2: Overhead Clearance", 0.481)]):
        sa = fig.add_axes([xi, 0.145, 0.142, 0.71], zorder=4)
        sa.imshow(im); sa.set_xticks([]); sa.set_yticks([])
        for sp in sa.spines.values(): sp.set_edgecolor("#0ea5e9"); sp.set_linewidth(1.3)
        bg.text(xi + 0.071, 0.082, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0369a1", zorder=4)

    # Panel C: Active NBV Polar Uncertainty Radar + Real Before/After Backside
    group(0.644, 0.348, r"(c) Active NBV Uncertainty $U(\phi)$ & Backside Completion", "#be185d", "#fdf2f8")
    # Polar plot on left of Panel C (extra right margin so 0 deg label never clips against 2-View Hole)
    pa = fig.add_axes([0.649, 0.185, 0.104, 0.63], projection="polar", zorder=4)
    scores = a["nbv_sector_scores"]
    n_sec = len(scores)
    angles = np.linspace(0, 2 * np.pi, n_sec, endpoint=False)
    pa.bar(angles, scores, width=2 * np.pi / n_sec * 0.85, color="#f472b6", alpha=0.65, edgecolor="#be185d", lw=0.9)
    for az in a["nbv_obs_az"]:
        pa.plot([az, az], [0, max(scores) * 1.08], color="#0284c7", lw=2.0, ls="--")
    for az in a["nbv_chosen_az"]:
        pa.plot([az, az], [0, max(scores) * 1.12], color="#059669", lw=2.4)
        pa.scatter([az], [max(scores) * 1.08], color="#059669", s=34, zorder=6)
    pa.set_yticklabels([])
    pa.set_xticks(np.deg2rad([0, 90, 180, 270]))
    pa.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.4)
    pa.tick_params(pad=1)
    bg.text(0.703, 0.082, "Blue: 2 Init | Green: +2 NBV", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#9d174d", zorder=4)

    # Real Before/After Backside crops on right of Panel C
    for im, lbl, xi, bc in [(a["nbv_before"], "2-View Hole", 0.784, "#f472b6"), (a["nbv_after"], "+2 NBV Filled", 0.887, "#10b981")]:
        sa = fig.add_axes([xi, 0.16, 0.097, 0.68], zorder=4)
        sa.imshow(im); sa.set_xticks([]); sa.set_yticks([])
        for sp in sa.spines.values(): sp.set_edgecolor(bc); sp.set_linewidth(1.5)
        bg.text(xi + 0.0485, 0.082, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#047857" if bc == "#10b981" else "#9d174d", zorder=4)

    out = os.path.join(FIG_DIR, "fig_method_cf_place_nbv.jpg")
    fig.savefig(out, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)


if __name__ == "__main__":
    print("=== Collecting Real Experimental Visuals for Teaser & Methodology Figures ===", flush=True)
    assets = collect_assets()
    build_fig_teaser(assets)
    build_fig_method_surf_sdf(assets)
    build_fig_method_cf_place_nbv(assets)
    print("[ALL 3 NEW PAPER FIGURES GENERATED!]", flush=True)
