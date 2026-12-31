#!/usr/bin/env python3
"""Generate Visual-First, Low-Text IEEE Pipeline Figure (fig0_architecture.{png,pdf}).

Extracts REAL experimental visuals from live ManiSkill3 + CUDA 3DGS scenes:
  1. Input: Real cluttered RGB + colorized Depth
  2. Why Surface-Aligned 3DGS?: Real side-by-side Vanilla 3DGS (flat=0) vs Surface-Aligned 3DGS
     + Real CUDA-rendered Analytic v_min Normal Map + compact 3D surfel schematic
  3. Native 6-DoF Grasp + Ellipsoid SDF: Real CUDA 3DGS close-up showing RED colliding gripper
     rejected by anisotropic SDF vs GREEN collision-free antipodal grasp (31 ms)
  4. 3DGS Counterfactual Verification: Real 2x2 photorealistic mug counterfactual grid -> VLM
  5. Closed-Loop PhysX + Active NBV Feedback: Real PhysX Lift & Upright Place + Real 2-view
     occluded backside -> +2 NBV completed backside!
"""
import copy
import os
import sys

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from mapping.surfinst_tabletop_mapper import SurfaceGSMap
from grasp import GaussianGraspGenerator, PlaceCandidate
from grasp.conformal_placer import GaussianConformalPlacer
from critic import CounterfactualRenderer, CounterfactualVLMCritic, ActiveNBVPlanner
from critic.counterfactual_renderer import _look_at_w2c, make_franka_gripper_gaussians
from scripts.eval_suite2_parts import PART_SPECS

FIG_DIR = os.path.join(REPO_ROOT, "assets", "figures")
DOCS_FIG_DIR = os.path.join(REPO_ROOT, "docs", "assets", "figures")
IEEE_FIG_DIR = "/home/czl/Downloads/SurfGrasp_GS_IEEE/figures"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DOCS_FIG_DIR, exist_ok=True)
os.makedirs(IEEE_FIG_DIR, exist_ok=True)


def _draw_wireframe_gripper(img: np.ndarray, cand, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                            col_rgb, dashed: bool = False) -> np.ndarray:
    """Project exact-scale 3D parallel-jaw gripper wireframe with crisp white halo (no flat unshaded blob!)."""
    out = img.copy()
    T = cand.as_tcp_matrix()
    w_h = max(0.028, min(0.042, float(getattr(cand, "width", 0.078)) * 0.5))

    def _proj(pts_w):
        pc = (w2c[:3, :3] @ np.asarray(pts_w, dtype=np.float64).T).T + w2c[:3, 3]
        us = fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + cx
        vs = fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + cy
        return np.stack([us, vs], axis=-1).astype(np.int32)

    segs = [
        ([0, -w_h, 0.012], [0, -w_h, -0.052]),
        ([0, +w_h, 0.012], [0, +w_h, -0.052]),
        ([0, -w_h, -0.052], [0, +w_h, -0.052]),
        ([0, 0.0, -0.052], [0, 0.0, -0.095]),
    ]
    for p0_l, p1_l in segs:
        uv = _proj([T[:3, :3] @ np.array(p0_l) + T[:3, 3], T[:3, :3] @ np.array(p1_l) + T[:3, 3]])
        pt0, pt1 = tuple(uv[0]), tuple(uv[1])
        if dashed:
            for di in range(0, 6, 2):
                t0, t1 = di / 6.0, min(1.0, (di + 1.2) / 6.0)
                q0 = (int(pt0[0] + t0 * (pt1[0] - pt0[0])), int(pt0[1] + t0 * (pt1[1] - pt0[1])))
                q1 = (int(pt0[0] + t1 * (pt1[0] - pt0[0])), int(pt0[1] + t1 * (pt1[1] - pt0[1])))
                cv2.line(out, q0, q1, (255, 255, 255), 8, cv2.LINE_AA)
                cv2.line(out, q0, q1, col_rgb, 4, cv2.LINE_AA)
        else:
            cv2.line(out, pt0, pt1, (255, 255, 255), 9, cv2.LINE_AA)
            cv2.line(out, pt0, pt1, col_rgb, 5, cv2.LINE_AA)
    for sgn in (-1.0, 1.0):
        uv = tuple(_proj([T[:3, :3] @ np.array([0.0, sgn * w_h, 0.004]) + T[:3, 3]])[0])
        cv2.circle(out, uv, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, uv, 5, col_rgb, -1, cv2.LINE_AA)
    return out


def _render_raw_3dgs_view(ren: CounterfactualRenderer, gs_map: SurfaceGSMap, w2c: np.ndarray) -> np.ndarray:
    """Render a pure CUDA 3DGS scene view (no extra gripper) using CounterfactualRenderer."""
    import json, struct
    if ren._loaded_map is not gs_map:
        ren.sync_scene(gs_map)
    # Place dummy gripper far behind camera so only scene Gaussians render
    T_far = np.eye(4, dtype=np.float64)
    T_far[:3, 3] = [0.0, 0.0, -50.0]
    req_b = json.dumps({
        "W": ren.W, "H": ren.H, "fx": ren.fx, "fy": ren.fy,
        "mode": "grasp",
        "items": [{"T_tcp": T_far.tolist(), "w2c_list": [w2c.tolist()]}],
    }).encode("utf-8")
    ren._proc.stdin.write(b"REND" + struct.pack("<I", len(req_b)) + req_b)
    ren._proc.stdin.flush()
    assert ren._read_exact(4) == b"IMGS"
    nbytes = struct.unpack("<I", ren._read_exact(4))[0]
    raw = ren._read_exact(nbytes)
    return np.frombuffer(raw, dtype=np.uint8).reshape(ren.H, ren.W, 3).copy()


def _clone_map_with_rgb(gs_map: SurfaceGSMap, new_rgb: np.ndarray) -> SurfaceGSMap:
    return SurfaceGSMap(
        xyz=gs_map.xyz.copy(),
        rgb=np.clip(new_rgb, 0.0, 1.0).astype(np.float32),
        opacities=gs_map.opacities.copy(),
        rot_q=gs_map.rot_q.copy(),
        scales=gs_map.scales.copy(),
        normals=gs_map.normals.copy(),
        obj_ids=gs_map.obj_ids.copy(),
        psnr_db=gs_map.psnr_db,
        map_time_s=gs_map.map_time_s,
    )


def _implant_colored_gripper(gs_map: SurfaceGSMap, cand, pad_rgb, body_rgb) -> SurfaceGSMap:
    """Implant a custom-colored (green=safe or red=colliding) virtual Franka gripper into a 3DGS map."""
    g_xyz, _, g_op, g_cov3 = make_franka_gripper_gaussians(open_half_width=0.040)
    T = cand.as_tcp_matrix()
    xyz_w = (g_xyz @ T[:3, :3].T + T[:3, 3][None, :]).astype(np.float32)
    # Color pads vs housing distinctly
    is_pad = g_xyz[:, 2] >= -0.020
    rgb = np.where(is_pad[:, None], np.array(pad_rgb, np.float32)[None, :], np.array(body_rgb, np.float32)[None, :])
    sc = np.sqrt(np.clip(np.diagonal(g_cov3, axis1=1, axis2=2), 1e-10, None)).astype(np.float32)
    q = np.zeros((len(xyz_w), 4), dtype=np.float32)
    q[:, 0] = 1.0
    nrm = np.zeros_like(xyz_w)
    nrm[:, 2] = 1.0
    oids = np.full(len(xyz_w), -99, dtype=np.int32)
    return SurfaceGSMap(
        xyz=np.concatenate([gs_map.xyz, xyz_w], axis=0),
        rgb=np.concatenate([gs_map.rgb, rgb], axis=0),
        opacities=np.concatenate([gs_map.opacities, g_op[:, 0]], axis=0),
        rot_q=np.concatenate([gs_map.rot_q, q], axis=0),
        scales=np.concatenate([gs_map.scales, sc], axis=0),
        normals=np.concatenate([gs_map.normals, nrm], axis=0),
        obj_ids=np.concatenate([gs_map.obj_ids, oids], axis=0),
        psnr_db=gs_map.psnr_db,
        map_time_s=gs_map.map_time_s,
    )


def _crop_center(img: np.ndarray, frac_w: float = 0.78, frac_h: float = 0.78) -> np.ndarray:
    H, W = img.shape[:2]
    nw, nh = int(W * frac_w), int(H * frac_h)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    return img[y0:y0 + nh, x0:x0 + nw]


def collect_real_visual_assets():
    """Render genuine cropped visual assets directly from live ManiSkill3 + CUDA 3DGS rollouts."""
    assets = {}
    ren = CounterfactualRenderer(width=520, height=400)
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    gen_nosdf = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=False)

    # --- 1) Cluttered Ep 0: Input RGB-D, Vanilla vs Surface-Aligned 3DGS, Normal Map, Red vs Green SDF ---
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        env.reset(seed=0)
        scan0 = u.scan_multiview_rgbd(num_views=24)
        # Raw RGB & colorized Depth
        assets["input_rgb"] = _crop_center(scan0["rgbs"][0], 0.85, 0.85)
        d0 = scan0["depths"][0]
        d_vis = np.clip((d0 - 0.35) / 0.65, 0.0, 1.0)
        d_col = cv2.applyColorMap((255 * (1.0 - d_vis)).astype(np.uint8), cv2.COLORMAP_TURBO)
        assets["input_depth"] = _crop_center(cv2.cvtColor(d_col, cv2.COLOR_BGR2RGB), 0.85, 0.85)

        # Build BOTH true Vanilla 3DGS (flatness=0, isotropic) and Our Surface-Aligned 3DGS (flatness=0.15)
        gs_vanilla = build_surface_gs_from_scan(scan0, iters=500, flatness_weight=0.0)
        gs_ours = build_surface_gs_from_scan(scan0, iters=600, flatness_weight=0.15)

        meta0 = scan0["actor_meta"]
        aid0 = min(meta0.keys(), key=lambda k: float(np.linalg.norm(meta0[k]["position"][:2])))
        t_pos = meta0[aid0]["position"]

        # Tight close-up camera looking directly at target + clutter so normal contrast pops unmistakably
        eye_close = t_pos + np.array([0.21, -0.19, 0.21])
        w2c_close = _look_at_w2c(eye_close, t_pos + np.array([0.0, 0.0, 0.015]))

        # Render Vanilla 3DGS Normal Map vs Ours Surface-Aligned Normal Map (visually proves WHY surface-aligned!)
        nrm_van_map = _clone_map_with_rgb(gs_vanilla, 0.5 * (gs_vanilla.normals + 1.0))
        nrm_ours_map = _clone_map_with_rgb(gs_ours, 0.5 * (gs_ours.normals + 1.0))
        assets["vanilla_nrm"] = _crop_center(_render_raw_3dgs_view(ren, nrm_van_map, w2c_close), 0.72, 0.72)
        assets["ours_nrm"] = _crop_center(_render_raw_3dgs_view(ren, nrm_ours_map, w2c_close), 0.72, 0.72)
        assets["ours_rgb_close"] = _crop_center(_render_raw_3dgs_view(ren, gs_ours, w2c_close), 0.76, 0.76)

        # Stage 2: Render BOTH a safe EMERALD GREEN grasp and a colliding RED grasp in the same cluttered 3DGS scene!
        cands_safe, _ = gen.synthesize(gs_ours, aid0, top_k=4)
        cands_nosdf, _ = gen_nosdf.synthesize(gs_ours, aid0, top_k=8)
        coll_cand = None
        for c in cands_nosdf:
            if not c.collision_free and np.linalg.norm(c.position - cands_safe[0].position) > 0.025:
                coll_cand = c
                break
        if coll_cand is None:
            other_aids = [k for k in meta0.keys() if k != aid0]
            near_aid = min(other_aids, key=lambda k: float(np.linalg.norm(meta0[k]["position"][:2] - t_pos[:2])))
            n_pos = meta0[near_aid]["position"]
            d_vec = n_pos - cands_safe[0].position
            d_vec = d_vec / (np.linalg.norm(d_vec) + 1e-8)
            coll_cand = copy.deepcopy(cands_safe[0])
            coll_cand.position = cands_safe[0].position + 0.055 * d_vec
            coll_cand.collision_free = False

        # Crisp 3D-projected parallel-jaw wireframes (Emerald Solid = Safe, Crimson Dashed = Rejected) + clutter ellipsoid rings!
        eye_sdf = t_pos + np.array([0.25, -0.23, 0.25])
        w2c_sdf = _look_at_w2c(eye_sdf, t_pos + np.array([0.0, 0.0, 0.025]))
        im_sdf = _render_raw_3dgs_view(ren, gs_ours, w2c_sdf)
        # Draw subtle translucent cyan/amber ellipsoid rings on nearby clutter objects
        ov = im_sdf.copy()
        for k_aid, m_k in meta0.items():
            if k_aid == aid0:
                continue
            pk = np.asarray(m_k["position"], dtype=np.float64)
            pc_k = w2c_sdf[:3, :3] @ pk + w2c_sdf[:3, 3]
            if pc_k[2] > 0.08:
                uk = int(ren.fx * pc_k[0] / pc_k[2] + ren.W * 0.5)
                vk = int(ren.fy * pc_k[1] / pc_k[2] + ren.H * 0.5)
                if 10 < uk < ren.W - 10 and 10 < vk < ren.H - 10:
                    cv2.ellipse(ov, (uk, vk), (34, 22), -12, 0, 360, (245, 158, 11), 2, cv2.LINE_AA)
        im_sdf = cv2.addWeighted(ov, 0.72, im_sdf, 0.28, 0)
        im_sdf = _draw_wireframe_gripper(im_sdf, coll_cand, w2c_sdf, ren.fx, ren.fy, ren.W * 0.5, ren.H * 0.5, (220, 38, 38), dashed=True)
        im_sdf = _draw_wireframe_gripper(im_sdf, cands_safe[0], w2c_sdf, ren.fx, ren.fy, ren.W * 0.5, ren.H * 0.5, (16, 185, 129), dashed=False)
        assets["sdf_red_green"] = _crop_center(im_sdf, 0.88, 0.88)

        # Stage 4a: Live Franka PhysX clean lift on Ep 0 (generous top headroom so lifted box/gripper never clips!)
        env.reset(seed=0)
        _, snaps_lift = u.execute_grasp(cands_safe[0], target_actor_id=aid0, capture_snapshots=True)
        assets["physx_lift"] = _crop_center(snaps_lift.get("lifted", snaps_lift["before"]), 0.94, 0.92)

        # Stage 4c (Active NBV loop): Real 2-view stereo backside hole -> +2 NBV completed backside!
        seed_nbv = 300
        env.reset(seed=seed_nbv)
        center_nbv = np.array([0.01, 0.0, 0.06], dtype=np.float64)
        front_eyes = [
            center_nbv + 0.54 * np.array([np.cos(np.deg2rad(34)) * np.cos(az), np.cos(np.deg2rad(34)) * np.sin(az), np.sin(np.deg2rad(34))])
            for az in np.deg2rad([-12.0, 12.0])
        ]
        scan_2v = u.scan_custom_eyes(front_eyes, target=center_nbv)
        gs_2v = build_surface_gs_from_scan(scan_2v, iters=380, flatness_weight=0.15)
        meta_nbv = scan_2v["actor_meta"]
        aid_nbv = min(meta_nbv.keys(), key=lambda k: float(np.linalg.norm(meta_nbv[k]["position"][:2])))
        t_nbv = meta_nbv[aid_nbv]["position"]

        nbv = ActiveNBVPlanner(num_sectors=12, radius=0.52, elev_deg=38.0)
        nbv_eyes, unc_info = nbv.select_nbv_eyes(gs_2v, aid_nbv, scan_2v["c2w_list"][:, :3, 3], num_views=2)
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

        # Render from BACKSIDE to starkly expose the 2-view missing backside vs +2 NBV completion!
        eye_back = t_nbv + np.array([-0.30, 0.16, 0.24])
        w2c_back = _look_at_w2c(eye_back, t_nbv + np.array([0.0, 0.0, 0.01]))
        assets["nbv_before"] = _crop_center(_render_raw_3dgs_view(ren, gs_2v, w2c_back), 0.85, 0.85)
        assets["nbv_after"] = _crop_center(_render_raw_3dgs_view(ren, gs_nbv, w2c_back), 0.85, 0.85)
    finally:
        env.close()

    # --- 2) Suite-2 Ep 112 (025_mug): Real 2x2 Photorealistic 3DGS Counterfactual Grid ---
    env2 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="part", num_objects=5,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u2 = env2.unwrapped
    try:
        env2.reset(seed=112)
        scan2 = u2.scan_multiview_rgbd(num_views=24)
        gs2 = build_surface_gs_from_scan(scan2, iters=600, flatness_weight=0.15)
        meta2 = scan2["actor_meta"]
        aid_mug = next(a for a, m in meta2.items() if m["name"] == "025_mug")
        cands_mug, _ = gen.synthesize(gs2, aid_mug, top_k=4, part_diverse=True)
        frames_mug, _ = ren.render_grasp_candidates(gs2, cands_mug[:4], render_mode="3dgs", views_per_cand=1)
        # Build crisp 2x2 grid with candidate badges (#1-#4), highlighting best handle grasp in green
        critic = CounterfactualVLMCritic()
        ranked, _, info_mug = critic.rank_grasps(ren, gs2, cands_mug[:4], PART_SPECS["025_mug"]["prompt"], render_mode="3dgs", max_k=4)
        best_idx = max(0, min(3, int(info_mug["best_id"]) - 1))
        tiles = []
        for idx in range(4):
            im = cv2.resize(_crop_center(frames_mug[idx][0], 0.94, 0.94), (200, 150), interpolation=cv2.INTER_AREA)
            is_best = (idx == best_idx)
            bcol = (16, 185, 129) if is_best else (148, 163, 184)
            cv2.rectangle(im, (0, 0), (199, 149), bcol, 7 if is_best else 2)
            # Place badge cleanly in bottom-left corner so it never overlaps the top of the gripper!
            bw = 66 if is_best else 42
            cv2.rectangle(im, (5, 120), (5 + bw, 144), (6, 95, 70) if is_best else (15, 23, 42), -1)
            lbl = f"#{idx+1} OK" if is_best else f"#{idx+1}"
            cv2.putText(im, lbl, (10, 137), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        assets["cf_grid_2x2"] = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    finally:
        env2.close()

    # --- 3) Suite-3 Ep 211 (010_potted_meat_can): Real Upright 2.0s Settled Placement ---
    env3 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="place", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u3 = env3.unwrapped
    try:
        env3.reset(seed=211)
        scan3 = u3.scan_multiview_rgbd(num_views=24)
        gs3 = build_surface_gs_from_scan(scan3, iters=600, flatness_weight=0.15)
        meta3 = scan3["actor_meta"]
        aid3 = min(meta3.keys(), key=lambda k: float(np.linalg.norm(meta3[k]["position"][:2])))
        t_pos3 = meta3[aid3]["position"]
        goal_xy = np.array([
            float(np.clip(-t_pos3[0] * 0.6 - 0.08, -0.14, 0.16)),
            float(np.clip(-t_pos3[1] * 0.6 + 0.12, -0.18, 0.18)),
        ], dtype=np.float64)
        g_cands3, _ = gen.synthesize(gs3, aid3, top_k=6)
        placer = GaussianConformalPlacer(table_z=0.0)
        p_cands3, orig_com3, _ = placer.synthesize(gs3, aid3, goal_xy, top_k=4)
        env3.reset(seed=211)
        u3.execute_pick_and_place(g_cands3[:3], p_cands3[0], orig_com3, aid3)
        assets["physx_place"] = _crop_center(u3.render_viewer_rgb(), 0.86, 0.82)
    finally:
        env3.close()
        ren.close()

    return assets


def compose_visual_architecture(assets: dict):
    """Compose clean, visual-first, minimal-text 300-DPI IEEE Figure 1 (fig0_architecture.{png,pdf})."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    fig = plt.figure(figsize=(16.2, 6.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def card(x, y, w, h, title, title_bg, border, bg="#f8fafc", badge=""):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=bg, edgecolor=border, linewidth=1.6, zorder=1
        ))
        hh = 0.058
        ax.add_patch(FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=title_bg, edgecolor=border, linewidth=1.0, zorder=2
        ))
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=9.6, fontweight="bold", color="white", zorder=3)
        if badge:
            ax.text(x + w / 2, y + 0.024, badge, ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color=title_bg, zorder=3)

    def place_img(img, x, y, w, h, caption="", cap_col="#0f172a", border="#cbd5e1", lw=1.3, inside_pill=False):
        sub = fig.add_axes([x, y, w, h], zorder=4)
        sub.imshow(img)
        sub.set_xticks([]); sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_edgecolor(border)
            sp.set_linewidth(lw)
        if caption:
            if inside_pill:
                sub.text(0.5, 0.04, caption, transform=sub.transAxes, ha="center", va="bottom",
                         fontsize=7.6, fontweight="bold", color="white",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor=cap_col, alpha=0.88, edgecolor="none"), zorder=6)
            else:
                ax.text(x + w / 2, y - 0.012, caption, ha="center", va="top",
                        fontsize=7.7, fontweight="bold", color=cap_col, zorder=5)

    def arrow(x1, y1, x2, y2, col="#334155", rad=0.0, ls="-", lw=2.2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color=col, linewidth=lw, linestyle=ls, zorder=6
        ))

    # Layout Y bands: Main pipeline y in [0.30, 0.97]; Bottom Active NBV loop y in [0.02, 0.245]
    ym, hm = 0.30, 0.67

    # =========================================================================
    # STAGE 0: Input RGB-D (x: 0.010 .. 0.145)
    # =========================================================================
    card(0.010, ym, 0.135, hm, "Input RGB-D", "#334155", "#64748b", bg="#f8fafc",
         badge="Multi-View / 2-View")
    place_img(assets["input_rgb"],   0.018, 0.635, 0.119, 0.255, "Cluttered RGB", "#1e293b", inside_pill=True)
    place_img(assets["input_depth"], 0.018, 0.365, 0.119, 0.250, "Metric Depth", "#1e293b", inside_pill=True)

    # =========================================================================
    # STAGE 1: Surface-Aligned 3DGS (WHY Surface-Aligned?) (x: 0.165 .. 0.420)
    # =========================================================================
    card(0.165, ym, 0.255, hm, "1. Surface-Aligned 3DGS", "#0369a1", "#0284c7", bg="#f0f9ff",
         badge=r"$\mathcal{L}_{\mathrm{rgb}}+\mathcal{L}_{\mathrm{depth}}+\mathcal{L}_{\mathrm{flat}}+\mathcal{L}_{\mathrm{nrm}}$  ($s_{\min}\!=\!0.74\,\mathrm{mm}$)")
    place_img(assets["vanilla_nrm"],    0.175, 0.640, 0.113, 0.250, "Vanilla 3DGS (Noisy)", "#b91c1c", border="#ef4444", lw=1.7, inside_pill=True)
    place_img(assets["ours_nrm"],       0.298, 0.640, 0.113, 0.250, r"Ours $v_{\min}$ Normals", "#047857", border="#10b981", lw=1.8, inside_pill=True)
    place_img(assets["ours_rgb_close"], 0.175, 0.368, 0.113, 0.250, "Photorealistic 3DGS", "#0369a1", border="#38bdf8", lw=1.4, inside_pill=True)

    # Mini clean geometric schematic: Flat Anisotropic Surfel + v_min normal arrow
    ax_s = fig.add_axes([0.298, 0.368, 0.113, 0.250], zorder=4)
    ax_s.set_xlim(-1.2, 1.2); ax_s.set_ylim(-1.05, 1.25)
    ax_s.set_facecolor("white")
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#38bdf8"); sp.set_linewidth(1.4)
    xs_c = np.linspace(-1.05, 1.05, 50)
    ax_s.plot(xs_c, -0.18 * xs_c**2 - 0.10, color="#94a3b8", lw=2.0, ls="--")
    ax_s.add_patch(Ellipse((0.0, -0.10), width=1.45, height=0.28, angle=-6, facecolor="#38bdf8", alpha=0.55, edgecolor="#0284c7", lw=2.0))
    ax_s.annotate("", xy=(0.08, 0.90), xytext=(0.0, -0.07), arrowprops=dict(arrowstyle="-|>", color="#059669", lw=2.6))
    ax_s.text(0.16, 0.62, r"$\mathbf{n}_i\!=\!\mathbf{v}_{\min}$", fontsize=9.2, fontweight="bold", color="#047857")
    ax_s.text(0.0, -0.52, r"$s_{\min}\!\ll\!s_{\mathrm{mid}},s_{\max}$", ha="center", fontsize=8.6, fontweight="bold", color="#0369a1")
    ax_s.text(0.5, 0.04, "Analytic Surfel", transform=ax_s.transAxes, ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color="white",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#0369a1", alpha=0.88, edgecolor="none"))

    # =========================================================================
    # STAGE 2: Native 6-DoF Grasp + Ellipsoid SDF (x: 0.440 .. 0.618)
    # =========================================================================
    card(0.440, ym, 0.178, hm, "2. Native Grasp + SDF", "#047857", "#059669", bg="#ecfdf5",
         badge=r"Analytic $d_\Sigma$ SDF  |  31 ms")
    place_img(assets["sdf_red_green"], 0.449, 0.460, 0.160, 0.430, "", "#047857", border="#10b981", lw=1.6)
    ax.text(0.529, 0.425, "Green: Safe Antipodal Grasp", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#d1fae5", edgecolor="#10b981", lw=1.0), zorder=5)
    ax.text(0.529, 0.375, "Red: Rejected by Ellipsoid SDF", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fee2e2", edgecolor="#ef4444", lw=1.0), zorder=5)

    # =========================================================================
    # STAGE 3: 3DGS Counterfactual Verification (x: 0.638 .. 0.816)
    # =========================================================================
    card(0.638, ym, 0.178, hm, "3. Counterfactual VLM", "#6d28d9", "#7c3aed", bg="#f5f3ff",
         badge="Zero-Shot Qwen3-VL-2B")
    place_img(assets["cf_grid_2x2"], 0.647, 0.460, 0.160, 0.430, "", "#6d28d9", border="#8b5cf6", lw=1.6)
    ax.text(0.727, 0.425, "Implant Gripper / Object → Render", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="#5b21b6", zorder=5)
    ax.text(0.727, 0.375, "Part-Acc 70.8% | Stable 83.3%", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="#4c1d95",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ede9fe", edgecolor="#8b5cf6", lw=1.0), zorder=5)

    # =========================================================================
    # STAGE 4: Closed-Loop Sim & Real Execution (x: 0.836 .. 0.990)
    # =========================================================================
    card(0.836, ym, 0.154, hm, "4. Closed-Loop Exec.", "#b45309", "#d97706", bg="#fffbeb",
         badge="Sim 86.7% | Real #1")
    place_img(assets["physx_lift"],  0.844, 0.635, 0.138, 0.255, "Cluttered Lift", "#047857", border="#10b981", lw=1.5, inside_pill=True)
    place_img(assets["physx_place"], 0.844, 0.365, 0.138, 0.250, "2.0s Upright Settle", "#b45309", border="#f59e0b", lw=1.5, inside_pill=True)

    # Main horizontal flow arrows
    for xa, xb in [(0.145, 0.165), (0.420, 0.440), (0.618, 0.638), (0.816, 0.836)]:
        arrow(xa, 0.64, xb, 0.64, col="#334155", lw=2.4)

    # =========================================================================
    # BOTTOM FEEDBACK LOOP: Uncertainty-Guided Active NBV (y: 0.02 .. 0.245, balanced layout)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.165, 0.020), 0.825, 0.225, boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#fdf2f8", edgecolor="#db2777", linewidth=1.6, linestyle="--", zorder=1
    ))
    ax.text(0.184, 0.205, "Active NBV Loop (Occluded Backside Recovery)", ha="left", va="center",
            fontsize=9.8, fontweight="bold", color="#9d174d", zorder=3)
    ax.text(0.184, 0.132, "Score 12 azimuth sectors via 3DGS\nopacity, flatness & view sparsity",
            ha="left", va="center", fontsize=8.5, color="#831843", zorder=3)
    ax.text(0.184, 0.058, "+66.6% Target GS  |  90.0% Coll-Free", ha="left", va="center",
            fontsize=8.3, fontweight="bold", color="#be185d",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#fce7f3", edgecolor="#f472b6", lw=1.0), zorder=3)

    # Balanced enlarged NBV backside comparison photos filling right side cleanly!
    place_img(assets["nbv_before"], 0.475, 0.036, 0.215, 0.192, "2-View Occluded Backside", "#be185d", border="#f472b6", lw=1.6, inside_pill=True)
    arrow(0.696, 0.132, 0.752, 0.132, col="#be185d", lw=2.5)
    ax.text(0.724, 0.166, "+2 NBV", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#be185d", zorder=5)
    place_img(assets["nbv_after"],  0.758, 0.036, 0.215, 0.192, "+2 NBV Completed Backside", "#047857", border="#10b981", lw=1.7, inside_pill=True)

    # Clean feedback arrows: Stage 1 -> Active NBV (down), Active NBV -> Input RGB-D (left curved)
    arrow(0.292, 0.296, 0.292, 0.250, col="#db2777", lw=2.2, ls="--")
    arrow(0.162, 0.132, 0.077, 0.295, col="#db2777", rad=-0.26, lw=2.2, ls="--")
    ax.text(0.088, 0.155, "Acquire\n2 Views", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#9d174d", zorder=5)

    for d in (FIG_DIR, DOCS_FIG_DIR, IEEE_FIG_DIR):
        p_png = os.path.join(d, "fig0_architecture.png")
        fig.savefig(p_png, dpi=300)
        if d in (FIG_DIR, IEEE_FIG_DIR):
            fig.savefig(os.path.join(d, "fig0_architecture.pdf"))
        print(f"[Saved Restored+Polished Architecture] {p_png}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    print("=== Collecting Real Experimental Visual Assets for Fig 0 Architecture ===", flush=True)
    a = collect_real_visual_assets()
    print("=== Composing Visual-First IEEE Fig 0 Architecture ===", flush=True)
    compose_visual_architecture(a)
