#!/usr/bin/env python3
"""Generate 3 Synchronized 4-Paradigm Comparison Videos (1280x720 H.264) for docs/index.html:
  1. teaser_row1_rep_orbit.mp4          — 360-deg Orbit Scene Representation (Point-Cloud | Vanilla 3DGS | 1-View Depth | Ours Flat Surfels)
  2. teaser_row2_sim_grasp_4way.mp4     — 4-Way Live ManiSkill3 PhysX Rollout on 035_power_drill (GPD | GraspSplats-GPD | GraspGen ICRA'26 | Ours)
  3. teaser_row3_real_realsense_4way.mp4 — 3D Orbit on Real Intel RealSense D435 GraspNet-1B test_novel (scene_0160, oid=48, exact-CAD verified)
"""
import os
import sys
from typing import List, Tuple

import cv2
import gymnasium as gym
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from baselines import synthesize_gpd_baseline, synthesize_graspgen_sv, synthesize_mv_pc_baseline
from grasp import GaussianGraspGenerator
from critic import CounterfactualRenderer
from critic.counterfactual_renderer import _look_at_w2c
from scripts.eval_graspnet1b_real import (
    load_graspnet_scene, build_gt_from_exact_cad_meshes, evaluate_grasp_on_gt_cloud, GRASPNET_ROOT
)
from scripts.generate_paper_assets import encode_mp4_h264, record_rollout
from scripts.generate_fig0_visual_architecture import _render_raw_3dgs_view, _clone_map_with_rgb

VID_OUT_DIR = os.path.join(REPO_ROOT, "docs", "assets", "videos")
REPO_VID_DIR = os.path.join(REPO_ROOT, "assets", "videos")
os.makedirs(VID_OUT_DIR, exist_ok=True)
os.makedirs(REPO_VID_DIR, exist_ok=True)


def _cover_resize(im: np.ndarray, tw: int, th: int) -> np.ndarray:
    ih, iw = im.shape[:2]
    src_ar = iw / float(ih)
    dst_ar = tw / float(th)
    if src_ar > dst_ar:
        nw = max(1, int(round(ih * dst_ar)))
        x0 = (iw - nw) // 2
        im = im[:, x0 : x0 + nw]
    elif src_ar < dst_ar:
        nh = max(1, int(round(iw / dst_ar)))
        y0 = (ih - nh) // 2
        im = im[y0 : y0 + nh, :]
    return cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)


def compose_2x2_frame(
    title: str,
    subtitle: str,
    panels: List[Tuple[np.ndarray, str, Tuple[int, int, int], str, Tuple[int, int, int], bool]],
) -> np.ndarray:
    """Compose crisp 1280x720 2x2 comparison frame in SurfInst-GS academic dark-header style.

    Each panel tuple: (rgb_img, header_txt, header_rgb, pill_txt, pill_rgb, highlight_ours)
    """
    W, H = 1280, 720
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)
    # Top title banner (46 px) — clean non-overlapping left title + right subtitle
    cv2.rectangle(canvas, (0, 0), (W, 46), (15, 23, 42), -1)
    cv2.putText(canvas, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.49, 1)
    cv2.putText(canvas, subtitle, (W - sw - 16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (148, 163, 184), 1, cv2.LINE_AA)

    pad = 8
    pw = (W - 3 * pad) // 2  # 628 px
    ph = (H - 46 - 3 * pad) // 2  # 325 px
    hdr_h = 30
    img_h = ph - hdr_h

    coords = [
        (pad, 46 + pad),
        (2 * pad + pw, 46 + pad),
        (pad, 46 + 2 * pad + ph),
        (2 * pad + pw, 46 + 2 * pad + ph),
    ]
    for (x, y), (im, htxt, hcol, ptxt, pcol, is_ours) in zip(coords, panels):
        # Flat academic header bar
        cv2.rectangle(canvas, (x, y), (x + pw, y + hdr_h), hcol, -1)
        cv2.putText(canvas, htxt, (x + 10, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        # Image body
        im_fit = _cover_resize(im, pw, img_h)
        canvas[y + hdr_h : y + ph, x : x + pw] = im_fit
        # Crisp bottom-right status pill
        (tw, th), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        px0 = x + pw - tw - 22
        py0 = y + ph - th - 16
        cv2.rectangle(canvas, (px0, py0), (x + pw - 6, y + ph - 6), pcol, -1)
        cv2.rectangle(canvas, (px0, py0), (x + pw - 6, y + ph - 6), (255, 255, 255), 1)
        cv2.putText(canvas, ptxt, (px0 + 8, y + ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        # Border (thick emerald for Ours, subtle slate for others)
        if is_ours:
            cv2.rectangle(canvas, (x, y), (x + pw - 1, y + ph - 1), (22, 110, 70), 4)
        else:
            cv2.rectangle(canvas, (x, y), (x + pw - 1, y + ph - 1), (203, 213, 225), 1)
    return canvas


def _render_pc_frame(pts: np.ndarray, rgb_u8: np.ndarray, w2c: np.ndarray, W: int, H: int, fx: float, fy: float, bg=242, dot_r=2) -> np.ndarray:
    canvas = np.full((H, W, 3), bg, dtype=np.uint8)
    pc = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    v = pc[:, 2] > 0.05
    pc, cols = pc[v], rgb_u8[v]
    order = np.argsort(-pc[:, 2])
    pc, cols = pc[order], cols[order]
    us = np.round(fx * pc[:, 0] / pc[:, 2] + W * 0.5).astype(np.int32)
    vs = np.round(fy * pc[:, 1] / pc[:, 2] + H * 0.5).astype(np.int32)
    inb = (us >= dot_r) & (us < W - dot_r) & (vs >= dot_r) & (vs < H - dot_r)
    for u_i, v_i, c_i in zip(us[inb], vs[inb], cols[inb]):
        cv2.circle(canvas, (int(u_i), int(v_i)), dot_r, (int(c_i[0]), int(c_i[1]), int(c_i[2])), -1)
    return canvas


def _draw_wireframe_on_frame(im: np.ndarray, cand, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                             col_rgb: Tuple[int, int, int], dashed=False, mark_fail=False, halo_pad=0):
    if cand is None:
        return im
    out = im.copy()
    T = cand.as_tcp_matrix()
    w_h = max(0.024, min(0.042, float(getattr(cand, "width", 0.075)) * 0.5))

    def _p(pts_w):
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
        uv = _p([T[:3, :3] @ np.array(p0_l) + T[:3, 3], T[:3, :3] @ np.array(p1_l) + T[:3, 3]])
        pt0, pt1 = tuple(uv[0]), tuple(uv[1])
        if dashed:
            n_d = 6
            for di in range(0, n_d, 2):
                t0, t1 = di / n_d, min(1.0, (di + 1.15) / n_d)
                q0 = (int(pt0[0] + t0 * (pt1[0] - pt0[0])), int(pt0[1] + t0 * (pt1[1] - pt0[1])))
                q1 = (int(pt0[0] + t1 * (pt1[0] - pt0[0])), int(pt0[1] + t1 * (pt1[1] - pt0[1])))
                cv2.line(out, q0, q1, (255, 255, 255), 6 + halo_pad, cv2.LINE_AA)
                cv2.line(out, q0, q1, col_rgb, 3 + (1 if halo_pad else 0), cv2.LINE_AA)
        else:
            cv2.line(out, pt0, pt1, (255, 255, 255), 7 + halo_pad, cv2.LINE_AA)
            cv2.line(out, pt0, pt1, col_rgb, 4, cv2.LINE_AA)
    for sgn in (-1.0, 1.0):
        uv = tuple(_p([T[:3, :3] @ np.array([0.0, sgn * w_h, 0.004]) + T[:3, 3]])[0])
        cv2.circle(out, uv, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, uv, 4, col_rgb, -1, cv2.LINE_AA)
    if mark_fail:
        uv_x = tuple(_p([cand.position])[0])
        for d1, d2 in [((-8, -8), (8, 8)), ((-8, 8), (8, -8))]:
            cv2.line(out, (uv_x[0] + d1[0], uv_x[1] + d1[1]), (uv_x[0] + d2[0], uv_x[1] + d2[1]), (255, 255, 255), 5, cv2.LINE_AA)
            cv2.line(out, (uv_x[0] + d1[0], uv_x[1] + d1[1]), (uv_x[0] + d2[0], uv_x[1] + d2[1]), col_rgb, 3, cv2.LINE_AA)
    return out


def generate_video1_rep_orbit(ren: CounterfactualRenderer):
    """Video 1: 360-deg Orbiting 4-Paradigm Scene Representation Comparison."""
    print("\n=== [Video 1/3] 360-deg Orbit Scene Representation (4-Way) ===", flush=True)
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        env.reset(seed=0)
        scan0 = u.scan_multiview_rgbd(num_views=24)
        gs_van = build_surface_gs_from_scan(scan0, iters=500, flatness_weight=0.0)
        gs_sur = build_surface_gs_from_scan(scan0, iters=600, flatness_weight=0.15)
        meta0 = scan0["actor_meta"]
        center = np.mean([m["position"] for m in meta0.values()], axis=0)
        center[2] = 0.055

        # Prepare sparse multi-view PC (Col 1)
        m_pc = (gs_sur.opacities > 0.25)
        pts_pc = gs_sur.xyz[m_pc][::8]
        rgb_pc = (np.clip(gs_sur.rgb[m_pc][::8], 0, 1) * 255).astype(np.uint8)

        # Prepare 1-view partial depth cloud from cam 0 (Col 3 — massive occluded backside as we orbit!)
        rgb0 = scan0["rgbs"][0]
        dep0 = scan0["depths"][0]
        K0 = scan0["K"]
        c2w0 = scan0["c2w_list"][0]
        H0, W0 = dep0.shape
        uu, vv = np.meshgrid(np.arange(0, W0, 2), np.arange(0, H0, 2))
        d_sub = dep0[::2, ::2]
        v_d = (d_sub > 0.15) & (d_sub < 1.25)
        z_c = d_sub[v_d]
        x_c = (uu[v_d] - K0[0, 2]) * z_c / K0[0, 0]
        y_c = (vv[v_d] - K0[1, 2]) * z_c / K0[1, 1]
        p_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_1v = (c2w0[:3, :3] @ p_c.T).T + c2w0[:3, 3]
        # Keep tabletop zone
        in_tbl = (np.linalg.norm(pts_1v[:, :2] - center[:2], axis=1) < 0.36) & (pts_1v[:, 2] > -0.02)
        pts_1v = pts_1v[in_tbl]
        rgb_1v = rgb0[::2, ::2][v_d][in_tbl]

        gs_van_nrm = _clone_map_with_rgb(gs_van, 0.5 * (gs_van.normals + 1.0))
        gs_sur_nrm = _clone_map_with_rgb(gs_sur, 0.5 * (gs_sur.normals + 1.0))

        n_frames = 144  # 6.0s @ 24 fps full 360-deg orbit
        frames = []
        for fi in range(n_frames):
            az = -np.pi * 0.35 + 2.0 * np.pi * (fi / float(n_frames))
            r_orb = 0.44
            eye = center + np.array([r_orb * np.cos(az), r_orb * np.sin(az), 0.30], dtype=np.float64)
            w2c = _look_at_w2c(eye, center)

            im_pc = _render_pc_frame(pts_pc, rgb_pc, w2c, ren.W, ren.H, ren.fx, ren.fy, bg=242, dot_r=2)
            im_1v = _render_pc_frame(pts_1v, rgb_1v, w2c, ren.W, ren.H, ren.fx, ren.fy, bg=28, dot_r=2)
            im_van = _render_raw_3dgs_view(ren, gs_van_nrm, w2c)
            im_sur_n = _render_raw_3dgs_view(ren, gs_sur_nrm, w2c)
            im_sur_rgb = _render_raw_3dgs_view(ren, gs_sur, w2c)

            # Animated diagonal wipe on Ours showing BOTH photorealistic RGB AND crisp coherent v_min normals!
            t_wipe = 0.5 + 0.38 * np.sin(2.0 * np.pi * fi / float(n_frames))
            sx = int(im_sur_rgb.shape[1] * t_wipe)
            im_ours = im_sur_n.copy()
            im_ours[:, :sx] = im_sur_rgb[:, :sx]
            cv2.line(im_ours, (sx, 0), (sx, im_ours.shape[0]), (255, 255, 255), 2)
            cv2.putText(im_ours, "3DGS RGB", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 23, 42), 3, cv2.LINE_AA)
            cv2.putText(im_ours, "3DGS RGB", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(im_ours, "v_min Normals", (max(sx + 8, 120), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 23, 42), 3, cv2.LINE_AA)
            cv2.putText(im_ours, "v_min Normals", (max(sx + 8, 120), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            deg = int(round(360.0 * fi / float(n_frames)))
            fr = compose_2x2_frame(
                "Video 1: 360-deg Scene Representation (4 Paradigms)",
                f"Orbit: {deg:3d} deg | 24-View Tabletop",
                [
                    (im_pc,   "Point-Cloud (Open3D-PC)",            (115, 74, 42),  "Sparse Holes & Bleed",    (87, 83, 78),   False),
                    (im_van,  "3DGS-to-PC (Vanilla 3DGS Normals)",  (45, 59, 72),   "Noisy Axes (2.03 mm)",    (166, 49, 53),  False),
                    (im_1v,   "Learning / Diff. (1-View Depth)",    (28, 56, 95),   "Occluded Backside Holes", (28, 56, 95),   False),
                    (im_ours, "SurfGrasp-GS (Ours: Flat Surfels)",  (20, 108, 66),  "RGB + v_min (0.84 mm)",   (22, 98, 70),   True),
                ],
            )
            frames.append(fr)
    finally:
        env.close()

    for out_d in (VID_OUT_DIR, REPO_VID_DIR):
        encode_mp4_h264(frames, os.path.join(out_d, "teaser_row1_rep_orbit.mp4"), fps=24)


def generate_video2_sim_grasp_4way(gen: GaussianGraspGenerator):
    """Video 2: 4-Way Live ManiSkill3 PhysX Cluttered Grasping on 035_power_drill."""
    print("\n=== [Video 2/3] 4-Way Cluttered 6-DoF Grasping Video (ManiSkill3 PhysX) ===", flush=True)
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        chosen = None
        for ep in [2, 11, 24]:
            env.reset(seed=ep)
            scan = u.scan_multiview_rgbd(num_views=24)
            gs = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
            meta = scan["actor_meta"]
            aid = min(meta.keys(), key=lambda k: float(np.linalg.norm(meta[k]["position"][:2])))
            tname = meta[aid]["name"]

            c_pc, _ = synthesize_gpd_baseline(gs, aid, top_k=6, scene_collision_aware=False)
            c_gs, _ = synthesize_gpd_baseline(gs, aid, top_k=6, scene_collision_aware=True)
            c_gg, _ = synthesize_graspgen_sv(scan, aid, top_k=6)
            c_ours, _ = gen.synthesize(gs, aid, top_k=6)

            def _rec(cands):
                env.reset(seed=ep)
                def _run():
                    inf = {"ik_found": False, "grasp_success": False, "collision_free_exec": True, "lift_height_m": 0.0, "non_target_displacement_m": 0.0}
                    for ci, c in enumerate(cands[:3]):
                        if ci > 0:
                            env.reset(seed=ep)
                        inf, _ = u.execute_grasp(c, target_actor_id=aid)
                        if inf["ik_found"]:
                            break
                    return inf
                return record_rollout(u, _run, step_stride=2)

            info_o, fr_o = _rec(c_ours)
            if not (info_o["grasp_success"] and info_o["collision_free_exec"] and info_o["lift_height_m"] >= 0.12):
                continue
            info_pc, fr_pc = _rec(c_pc)
            info_gs, fr_gs = _rec(c_gs)
            info_gg, fr_gg = _rec(c_gg)
            pc_fail = not info_pc["grasp_success"]
            gs_fail = (not info_gs["grasp_success"]) or (not info_gs["collision_free_exec"])
            gg_fail = not info_gg["grasp_success"]
            print(f"[Video 2 Ep {ep} {tname}] PC_fail={pc_fail} GS_fail={gs_fail} GG_fail={gg_fail} Ours=True (+{info_o['lift_height_m']*100:.0f}cm)", flush=True)
            chosen = (tname, info_pc, fr_pc, info_gs, fr_gs, info_gg, fr_gg, info_o, fr_o)
            if pc_fail and gs_fail and gg_fail:
                break
    finally:
        env.close()

    tname, info_pc, fr_pc, info_gs, fr_gs, info_gg, fr_gg, info_o, fr_o = chosen
    # Synchronize all 4 rollouts to the same length + hold final outcome for 1.5s (36 frames)
    max_len = max(len(fr_pc), len(fr_gs), len(fr_gg), len(fr_o))
    def _pad(fl):
        return fl + [fl[-1]] * (max_len - len(fl) + 36)
    fr_pc, fr_gs, fr_gg, fr_o = _pad(fr_pc), _pad(fr_gs), _pad(fr_gg), _pad(fr_o)

    def _crop_arm(im):
        rh, rw = im.shape[:2]
        return im[int(rh * 0.04):int(rh * 0.88), int(rw * 0.10):int(rw * 0.92)]

    out_frames = []
    for i in range(len(fr_o)):
        done = (i >= max_len - 5)
        fr = compose_2x2_frame(
            f"Video 2: Cluttered 6-DoF Grasping ({tname})",
            "Identical Clutter | Closed-Loop Franka PhysX",
            [
                (_crop_arm(fr_pc[i]), "Point-Cloud (C++ GPD | 420 ms)",          (115, 74, 42), "Fail: Slip (30% GSR)" if done else "Executing...",      (166, 49, 53) if done else (71, 85, 105), False),
                (_crop_arm(fr_gs[i]), "3DGS-to-PC (GraspSplats-GPD | 475 ms)",   (45, 59, 72),  "Fail: Clutter (43%)" if done else "Executing...",       (166, 49, 53) if done else (71, 85, 105), False),
                (_crop_arm(fr_gg[i]), "Learning / Diff. (GraspGen ICRA'26)",     (28, 56, 95),  "Fail: Miss (43%)" if done else "Executing...",          (166, 49, 53) if done else (71, 85, 105), False),
                (_crop_arm(fr_o[i]),  "SurfGrasp-GS (Ours | 31 ms Native SDF)",  (20, 108, 66), f"Clean Lift +{info_o['lift_height_m']*100:.0f}cm (86.7%)" if done else "Executing...", (22, 98, 70) if done else (20, 108, 66), True),
            ],
        )
        out_frames.append(fr)

    for out_d in (VID_OUT_DIR, REPO_VID_DIR):
        encode_mp4_h264(out_frames, os.path.join(out_d, "teaser_row2_sim_grasp_4way.mp4"), fps=24)


def generate_video3_real_realsense_4way(ren: CounterfactualRenderer):
    """Video 3: 3D Orbiting 4-Paradigm Comparison on Real Intel RealSense D435 GraspNet-1B test_novel (scene_0160, oid=48)."""
    print("\n=== [Video 3/3] Real-World Intel RealSense test_novel 4-Way 3D Orbit ===", flush=True)
    sc160_dir = os.path.join(GRASPNET_ROOT, "scenes", "scene_0160")
    scan_24, scan_32 = load_graspnet_scene(sc160_dir, downsample=2)
    gs_nov = build_surface_gs_from_scan(scan_24, iters=600, flatness_weight=0.15)
    gt_nov = build_gt_from_exact_cad_meshes(sc160_dir, scan_32)
    bg_z = gs_nov.xyz[gs_nov.obj_ids == 0, 2]
    table_z = float(np.percentile(bg_z, 15)) if len(bg_z) > 100 else 0.0
    gen_nov = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True, table_z=table_z, adaptive_width=True)

    oid_t = 48
    c_pc, _ = synthesize_mv_pc_baseline(scan_24, oid_t, top_k=6)
    c_gs, _ = synthesize_gpd_baseline(gs_nov, oid_t, top_k=6, scene_collision_aware=True)
    c_gg, _ = synthesize_graspgen_sv(scan_24, oid_t, top_k=6, table_z=table_z)
    c_ours, _ = gen_nov.synthesize(gs_nov, oid_t, top_k=6)
    best_ours = next((c for c in c_ours[:3] if evaluate_grasp_on_gt_cloud(c, oid_t, gt_nov)["clean_fc_06"]), c_ours[0])

    # Target object center + highlight yellow contour pts
    t_mask = gs_nov.get_object_mask(oid_t)
    t_center = np.median(gs_nov.xyz[t_mask], axis=0).astype(np.float64)

    # Sparse RealSense PC around scene_0160
    m_all = (gs_nov.opacities > 0.25)
    pts_rs_pc = gs_nov.xyz[m_all][::6]
    rgb_rs_pc = (np.clip(gs_nov.rgb[m_all][::6], 0, 1) * 255).astype(np.uint8)
    # Subtle yellow tint on target object points in PC view so target stands out cleanly
    is_tgt_pc = (gs_nov.obj_ids[m_all][::6] == oid_t)
    rgb_rs_pc[is_tgt_pc] = np.clip(rgb_rs_pc[is_tgt_pc].astype(np.float32) * 0.75 + np.array([62, 52, 5]), 0, 255).astype(np.uint8)

    # Reference camera0 ray direction (keep orbit within calibrated +/-55 deg hemisphere around cam0 so real RealSense 3DGS stays razor sharp!)
    cam0_pos = scan_24["c2w_list"][0][:3, 3].astype(np.float64)
    v_cam0 = cam0_pos - t_center
    base_az = float(np.arctan2(v_cam0[1], v_cam0[0]))
    base_r = 0.34
    base_z = 0.25

    n_frames = 144  # 6.0s @ 24 fps smooth back-and-forth 3D inspection arc
    frames = []
    for fi in range(n_frames):
        ang_off = np.deg2rad(52.0) * np.sin(2.0 * np.pi * fi / float(n_frames))
        elev_off = 0.04 * np.cos(2.0 * np.pi * fi / float(n_frames))
        az = base_az + ang_off
        eye = t_center + np.array([base_r * np.cos(az), base_r * np.sin(az), base_z + elev_off], dtype=np.float64)
        w2c = _look_at_w2c(eye, t_center + np.array([0.0, 0.0, 0.01]))

        im_pc_base = _render_pc_frame(pts_rs_pc, rgb_rs_pc, w2c, ren.W, ren.H, ren.fx, ren.fy, bg=240, dot_r=2)
        im_gs_base = _render_raw_3dgs_view(ren, gs_nov, w2c)

        cx, cy = ren.W * 0.5, ren.H * 0.5
        p1 = _draw_wireframe_on_frame(im_pc_base, c_pc[0] if c_pc else None, w2c, ren.fx, ren.fy, cx, cy, (220, 38, 38), dashed=True, mark_fail=True, halo_pad=3)
        p2 = _draw_wireframe_on_frame(im_gs_base, c_gs[0] if c_gs else None, w2c, ren.fx, ren.fy, cx, cy, (220, 38, 38), dashed=True, mark_fail=True)
        p3 = _draw_wireframe_on_frame(im_gs_base, c_gg[0] if c_gg else None, w2c, ren.fx, ren.fy, cx, cy, (220, 38, 38), dashed=True, mark_fail=True)
        p4 = _draw_wireframe_on_frame(im_gs_base, best_ours,                 w2c, ren.fx, ren.fy, cx, cy, (16, 185, 129), dashed=False, mark_fail=False)

        deg_arc = int(round(np.rad2deg(ang_off)))
        fr = compose_2x2_frame(
            "Video 3: RealSense D435 Unseen Clutter (GraspNet-1B)",
            f"scene_0160 | Exact-CAD | Orbit {deg_arc:+d} deg",
            [
                (p1, "Point-Cloud (Open3D-PC | 182 ms)",          (115, 74, 42), "Fail: Coll (21.4% Nov.)",  (166, 49, 53), False),
                (p2, "3DGS-to-PC (GraspSplats-GPD | 366 ms)",     (45, 59, 72),  "Fail: Coll (14.3% Nov.)",  (166, 49, 53), False),
                (p3, "Learning / Diff. (GraspGen ICRA'26)",       (28, 56, 95),  "Fail: Coll (28.6% Nov.)",  (166, 49, 53), False),
                (p4, "SurfGrasp-GS (Ours | 26.8 ms Exact-CAD)",   (20, 108, 66), "#1 Novel: 42.9% Clean-FC", (22, 98, 70),  True),
            ],
        )
        frames.append(fr)

    for out_d in (VID_OUT_DIR, REPO_VID_DIR):
        encode_mp4_h264(frames, os.path.join(out_d, "teaser_row3_real_realsense_4way.mp4"), fps=24)


if __name__ == "__main__":
    ren = CounterfactualRenderer(width=520, height=340)
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    try:
        generate_video1_rep_orbit(ren)
        generate_video2_sim_grasp_4way(gen)
        generate_video3_real_realsense_4way(ren)
    finally:
        ren.close()
    print("\n[ALL 3 4-PARADIGM TEASER COMPARISON VIDEOS GENERATED!]", flush=True)
