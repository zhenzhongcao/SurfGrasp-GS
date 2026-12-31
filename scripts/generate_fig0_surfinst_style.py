#!/usr/bin/env python3
"""Generate Original, Visual-First, Minimal-Text 4-Stage Pipeline Architecture (`fig0_architecture.{png,pdf}`)
for SurfGrasp-GS.

Design Principles (Distinct from SurfInst-GS's 3-col filmstrip layout, ~70% real cutouts, <30% text):
  - Pure #FFFFFF canvas (18.0 x 7.4 in, crisp wide 2.43:1 IEEE 2-col banner)
  - Clean 4-Stage Horizontal Left-to-Right Pipeline with fresh non-redundant real cutouts (Ep 5 + Ep 107 bowl):
      Stage 1: Surface-Aligned 3DGS (Tilted RGB-D stack -> Diagonal RGB | v_min normal cutout + L_flat+L_nrm+L_disk)
      Stage 2: Gaussian-Native 6-DoF Grasp (Real Ep 5 3DGS cutout + crisp 3D red/green wireframes & clutter ellipsoids)
      Stage 3: 3DGS Counterfactual VLM (Fresh bowl virtual-gripper cutout + object relocation cutout -> Qwen3-VL-2B)
      Stage 4: Closed-Loop Execution (Fresh Ep 5 Franka Panda Clean Lift + Conformal Upright Placement cutout)
  - Slim hairline bottom feedback loop under Stages 1-2 for Sparse-View Active NBV (+2 Backside Views).
"""
import copy
import json
import os
import struct
import sys

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from scipy.spatial.transform import Rotation as _Rot

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from grasp import GaussianGraspGenerator
from grasp.conformal_placer import GaussianConformalPlacer
from critic import CounterfactualRenderer, ActiveNBVPlanner
from critic.counterfactual_renderer import _look_at_w2c
from scripts.generate_fig0_visual_architecture import _render_raw_3dgs_view, _clone_map_with_rgb, _crop_center

FIG_DIR = os.path.join(REPO_ROOT, "assets", "figures")
DOCS_FIG_DIR = os.path.join(REPO_ROOT, "docs", "assets", "figures")
IEEE_FIG_DIR = "/home/czl/Downloads/SurfGrasp_GS_IEEE/figures"
for d in (FIG_DIR, DOCS_FIG_DIR, IEEE_FIG_DIR):
    os.makedirs(d, exist_ok=True)


def _place_cover(ax, img, x, y, w, h, fw, fh, ec="#cbd5e1", lw=1.0, z=4):
    ih, iw = img.shape[:2]
    src_ar = iw / float(ih)
    dst_ar = (w * fw) / (h * fh)
    if src_ar > dst_ar:
        nw = max(1, int(round(ih * dst_ar)))
        im = img[:, (iw - nw) // 2 : (iw - nw) // 2 + nw]
    elif src_ar < dst_ar:
        nh = max(1, int(round(iw / dst_ar)))
        im = img[(ih - nh) // 2 : (ih - nh) // 2 + nh, :]
    else:
        im = img
    ax.imshow(im, extent=[x, x + w, y, y + h], aspect="auto", zorder=z, interpolation="lanczos")
    if ec:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=z + 0.5))


def _rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#cbd5e1", lw=1.4, r=0.014, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _arr(ax, x1, y1, x2, y2, c="#334155", lw=2.2, ls="-", head=6.5, z=6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle=f"-|>,head_length={head},head_width={head*0.62}",
                                 color=c, lw=lw, ls=ls, zorder=z))


def collect_fresh_cutouts() -> dict:
    """Collect fresh, high-resolution experimental cutouts from unused scenes (Ep 5, Ep 107, Ep 215)."""
    a = {}
    ren = CounterfactualRenderer(width=640, height=440)
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    gen_nosdf = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=False)

    # 1) Fresh Cluttered Tabletop (Ep 5 — unused in any experiment figure!)
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    try:
        env.reset(seed=5)
        scan5 = u.scan_multiview_rgbd(num_views=24)
        gs5 = build_surface_gs_from_scan(scan5, iters=600, flatness_weight=0.15)
        meta5 = scan5["actor_meta"]
        aid5 = min(meta5.keys(), key=lambda k: float(np.linalg.norm(meta5[k]["position"][:2])))
        t_pos5 = meta5[aid5]["position"]
        center5 = np.mean([m["position"] for m in meta5.values()], axis=0); center5[2] = 0.045

        # Input stack cutouts (3 real RGB/depth views)
        a["in_rgb1"] = _crop_center(scan5["rgbs"][0], 0.85, 0.85)
        a["in_rgb2"] = _crop_center(scan5["rgbs"][8], 0.85, 0.85)
        dn = np.clip((scan5["depths"][0] - 0.30) / 0.55, 0.0, 1.0)
        a["in_dep"] = _crop_center(cv2.cvtColor(cv2.applyColorMap((255 * (1.0 - dn)).astype(np.uint8), cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB), 0.85, 0.85)

        # Stage 1: Crisp Diagonal Split Cutout (3DGS RGB | Smooth Analytic v_min Normals with L_disk!)
        eye1 = center5 + np.array([0.40, -0.32, 0.30])
        w2c1 = _look_at_w2c(eye1, center5)
        im_rgb = _render_raw_3dgs_view(ren, gs5, w2c1)
        im_nrm = _render_raw_3dgs_view(ren, _clone_map_with_rgb(gs5, 0.5 * (gs5.normals + 1.0)), w2c1)
        H1, W1 = im_rgb.shape[:2]
        yy, xx = np.mgrid[0:H1, 0:W1]
        s1_diag = im_rgb.copy()
        s1_diag[xx > (0.60 * W1 - 0.22 * W1 * yy / float(H1))] = im_nrm[xx > (0.60 * W1 - 0.22 * W1 * yy / float(H1))]
        cv2.line(s1_diag, (int(0.60 * W1), 0), (int(0.38 * W1), H1 - 1), (255, 255, 255), 4, cv2.LINE_AA)
        a["s1_diag"] = _crop_center(s1_diag, 0.90, 0.90)

        # Stage 2: Crisp 3DGS Cutout + Projected 3D Parallel-Jaw Wireframes & Clutter Ellipsoid Contours
        c_safe, _ = gen.synthesize(gs5, aid5, top_k=4)
        c_nosdf, _ = gen_nosdf.synthesize(gs5, aid5, top_k=10)
        red_c = [c for c in c_nosdf if not c.collision_free and np.linalg.norm(c.position - c_safe[0].position) > 0.025][:1]
        others5 = sorted([k for k in meta5.keys() if k != aid5], key=lambda k: float(np.linalg.norm(meta5[k]["position"][:2] - t_pos5[:2])))
        if not red_c and others5:
            dv = meta5[others5[0]]["position"] - c_safe[0].position
            dv /= (np.linalg.norm(dv) + 1e-8)
            rc = copy.deepcopy(c_safe[0]); rc.position = c_safe[0].position + 0.065 * dv
            red_c = [rc]

        eye2 = t_pos5 + np.array([0.28, -0.25, 0.30])
        w2c2 = _look_at_w2c(eye2, t_pos5 + np.array([0.0, 0.0, 0.02]))
        im_sdf = _render_raw_3dgs_view(ren, gs5, w2c2)

        def _p2(pts_w):
            pc = (w2c2[:3, :3] @ np.asarray(pts_w, dtype=np.float64).T).T + w2c2[:3, 3]
            us = ren.fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + ren.W * 0.5
            vs = ren.fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + ren.H * 0.5
            return np.stack([us, vs], axis=-1).astype(np.int32)

        ov = im_sdf.copy()
        for ok in others5[:2]:
            om = gs5.get_object_mask(ok)
            if om.sum() > 20:
                pts_o = gs5.xyz[om]; co = np.median(pts_o, axis=0)
                ro = np.percentile(np.linalg.norm(pts_o[:, :2] - co[:2], axis=1), 92) + 0.012
                ang = np.linspace(0, 2 * np.pi, 36)
                poly = _p2(np.stack([co[0] + ro * np.cos(ang), co[1] + ro * np.sin(ang), np.full_like(ang, co[2])], axis=-1))
                cv2.fillPoly(ov, [poly], (245, 158, 11))
                cv2.polylines(im_sdf, [poly], True, (245, 158, 11), 2, cv2.LINE_AA)
        im_sdf = cv2.addWeighted(ov, 0.22, im_sdf, 0.78, 0)

        def _wire(im, cand_obj, col_rgb, dashed=False):
            T = cand_obj.as_tcp_matrix(); wh = 0.042
            for p0l, p1l in [([0, -wh, 0.012], [0, -wh, -0.052]), ([0, wh, 0.012], [0, wh, -0.052]),
                             ([0, -wh, -0.052], [0, wh, -0.052]), ([0, 0, -0.052], [0, 0, -0.100])]:
                uv = _p2([T[:3, :3] @ np.array(p0l) + T[:3, 3], T[:3, :3] @ np.array(p1l) + T[:3, 3]])
                pt0, pt1 = tuple(uv[0]), tuple(uv[1])
                if dashed:
                    for di in range(0, 7, 2):
                        t0, t1 = di / 7.0, min(1.0, (di + 1.15) / 7.0)
                        q0 = (int(pt0[0] + t0 * (pt1[0] - pt0[0])), int(pt0[1] + t0 * (pt1[1] - pt0[1])))
                        q1 = (int(pt0[0] + t1 * (pt1[0] - pt0[0])), int(pt0[1] + t1 * (pt1[1] - pt0[1])))
                        cv2.line(im, q0, q1, (255, 255, 255), 7, cv2.LINE_AA)
                        cv2.line(im, q0, q1, col_rgb, 4, cv2.LINE_AA)
                else:
                    cv2.line(im, pt0, pt1, (255, 255, 255), 8, cv2.LINE_AA)
                    cv2.line(im, pt0, pt1, col_rgb, 5, cv2.LINE_AA)
            for sgn in (-1.0, 1.0):
                uv = tuple(_p2([T[:3, :3] @ np.array([0, sgn * wh, 0.004]) + T[:3, 3]])[0])
                cv2.circle(im, uv, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(im, uv, 5, col_rgb, -1, cv2.LINE_AA)

        for rc in red_c:
            _wire(im_sdf, rc, (220, 38, 38), dashed=True)
            ux = tuple(_p2([rc.position])[0])
            for d1, d2 in [((-9, -9), (9, 9)), ((-9, 9), (9, -9))]:
                cv2.line(im_sdf, (ux[0] + d1[0], ux[1] + d1[1]), (ux[0] + d2[0], ux[1] + d2[1]), (255, 255, 255), 5, cv2.LINE_AA)
                cv2.line(im_sdf, (ux[0] + d1[0], ux[1] + d1[1]), (ux[0] + d2[0], ux[1] + d2[1]), (220, 38, 38), 3, cv2.LINE_AA)
        _wire(im_sdf, c_safe[0], (16, 185, 129), dashed=False)
        a["s2_sdf"] = _crop_center(im_sdf, 0.84, 0.84)

        # Stage 4 Top: Fresh Ep 5 Live Franka Panda Clean Lift!
        env.reset(seed=5)
        snaps5 = {}
        for ci, c in enumerate(c_safe[:3]):
            if ci > 0:
                env.reset(seed=5)
            inf5, snaps5 = u.execute_grasp(c, target_actor_id=aid5, capture_snapshots=True)
            if inf5["ik_found"] and inf5["grasp_success"]:
                break
        raw_l = snaps5.get("lifted", u.render_viewer_rgb())
        rh, rw = raw_l.shape[:2]
        a["s4_lift"] = raw_l[int(rh * 0.05):int(rh * 0.88), int(rw * 0.14):int(rw * 0.90)]

        # Bottom Active NBV mini cutout (Ep 5 2-view -> +2 NBV!)
        env.reset(seed=5)
        f_eyes = [center5 + 0.54 * np.array([np.cos(np.deg2rad(34)) * np.cos(az), np.cos(np.deg2rad(34)) * np.sin(az), np.sin(np.deg2rad(34))]) for az in np.deg2rad([-12.0, 12.0])]
        sc_2v = u.scan_custom_eyes(f_eyes, target=center5)
        gs_2v = build_surface_gs_from_scan(sc_2v, iters=380, flatness_weight=0.15)
        nbv = ActiveNBVPlanner(num_sectors=12, radius=0.52, elev_deg=38.0)
        nbv_e, unc = nbv.select_nbv_eyes(gs_2v, aid5, sc_2v["c2w_list"][:, :3, 3], num_views=2)
        sc_a = u.scan_custom_eyes(nbv_e, target=unc["center"])
        sc_4v = {k: np.concatenate([sc_2v[k], sc_a[k]], axis=0) if k in ("rgbs", "depths", "seg_ids", "c2w_list") else sc_2v[k] for k in sc_2v}
        gs_4v = build_surface_gs_from_scan(sc_4v, iters=450, flatness_weight=0.15)
        w2c_nb = _look_at_w2c(t_pos5 + np.array([-0.30, 0.18, 0.24]), t_pos5 + np.array([0.0, 0.0, 0.01]))
        a["nbv_2v"] = _crop_center(_render_raw_3dgs_view(ren, gs_2v, w2c_nb), 0.80, 0.80)
        a["nbv_4v"] = _crop_center(_render_raw_3dgs_view(ren, gs_4v, w2c_nb), 0.80, 0.80)
    finally:
        env.close()

    # 2) Stage 3 Top: Fresh Unused Bowl (seed=107, 024_bowl) Virtual Gripper Implantation (pulled-back clean view!)
    env2 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="part", num_objects=5,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u2 = env2.unwrapped
    try:
        env2.reset(seed=107)
        scan_b = u2.scan_multiview_rgbd(num_views=24)
        gs_b = build_surface_gs_from_scan(scan_b, iters=600, flatness_weight=0.15)
        meta_b = scan_b["actor_meta"]
        aid_b = next(k for k, m in meta_b.items() if m["name"] == "024_bowl")
        b_pos = meta_b[aid_b]["position"]
        cb, _ = gen.synthesize(gs_b, aid_b, top_k=4, part_diverse=True)
        rim_c = max(cb, key=lambda c: float(np.linalg.norm(c.position[:2] - b_pos[:2])))
        eye_b = b_pos + np.array([0.42, -0.34, 0.22])
        w2c_b = _look_at_w2c(eye_b, b_pos + np.array([0.0, 0.0, 0.03]))
        ren.sync_scene(gs_b)
        req_b = json.dumps({
            "W": ren.W, "H": ren.H, "fx": ren.fx, "fy": ren.fy, "mode": "grasp",
            "items": [{"T_tcp": rim_c.as_tcp_matrix().tolist(), "w2c_list": [w2c_b.tolist()]}],
        }).encode("utf-8")
        ren._proc.stdin.write(b"REND" + struct.pack("<I", len(req_b)) + req_b); ren._proc.stdin.flush()
        assert ren._read_exact(4) == b"IMGS"
        nb = struct.unpack("<I", ren._read_exact(4))[0]
        a["s3_cf_grasp"] = _crop_center(np.frombuffer(ren._read_exact(nb), dtype=np.uint8).reshape(ren.H, ren.W, 3).copy(), 0.80, 0.80)
    finally:
        env2.close()

    # 3) Stage 3 Bottom + Stage 4 Bottom: Fresh Unused Placement Scene (seed=215)
    env3 = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="place", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u3 = env3.unwrapped
    try:
        env3.reset(seed=215)
        scan_p = u3.scan_multiview_rgbd(num_views=24)
        gs_p = build_surface_gs_from_scan(scan_p, iters=600, flatness_weight=0.15)
        meta_p = scan_p["actor_meta"]
        aid_p = min(meta_p.keys(), key=lambda k: float(np.linalg.norm(meta_p[k]["position"][:2])))
        p0 = meta_p[aid_p]["position"]
        goal_xy = np.array([float(np.clip(-p0[0] * 0.6 + 0.09, -0.14, 0.16)), float(np.clip(-p0[1] * 0.6 - 0.11, -0.18, 0.18))], dtype=np.float64)
        placer = GaussianConformalPlacer(table_z=0.0)
        p_cands, orig_com, _ = placer.synthesize(gs_p, aid_p, goal_xy, top_k=4)
        pc = p_cands[0]

        # Relocated 3DGS counterfactual preview
        gs_rel = copy.deepcopy(gs_p)
        tm = (gs_rel.obj_ids == aid_p)
        R_p = pc.rotmat.astype(np.float32)
        com_new = pc.position.astype(np.float32)
        gs_rel.xyz[tm] = ((gs_rel.xyz[tm] - orig_com.astype(np.float32)) @ R_p.T) + com_new
        qw = gs_rel.rot_q[tm]
        q_new = (_Rot.from_matrix(R_p) * _Rot.from_quat(np.stack([qw[:, 1], qw[:, 2], qw[:, 3], qw[:, 0]], -1))).as_quat()
        gs_rel.rot_q[tm] = np.stack([q_new[:, 3], q_new[:, 0], q_new[:, 1], q_new[:, 2]], -1).astype(np.float32)
        other_xy = np.array([meta_p[k]["position"][:2] for k in meta_p if k != aid_p], dtype=np.float64)
        best_az = max(np.linspace(-np.pi, np.pi, 16, endpoint=False), key=lambda az: min(
            float(np.linalg.norm(oxy - (com_new[:2] + float(np.clip(np.dot(oxy - com_new[:2], 0.28 * np.array([np.cos(az), np.sin(az)])) / (0.28 ** 2), 0.0, 1.0)) * 0.28 * np.array([np.cos(az), np.sin(az)]))))
            for oxy in other_xy
        ))
        w2c_pl = _look_at_w2c(com_new + np.array([0.29 * np.cos(best_az), 0.29 * np.sin(best_az), 0.18], np.float32), com_new + np.array([0, 0, 0.01], np.float32))
        a["s3_cf_place"] = _crop_center(_render_raw_3dgs_view(ren, gs_rel, w2c_pl), 0.82, 0.82)

        # Stage 4 Bottom: Live PhysX Conformal Release & Settle!
        g_cands3, _ = gen.synthesize(gs_p, aid_p, top_k=4)
        env3.reset(seed=215)
        u3.execute_pick_and_place(g_cands3[:3], pc, orig_com, aid_p)
        raw_p = u3.render_viewer_rgb()
        rh, rw = raw_p.shape[:2]
        a["s4_place"] = raw_p[int(rh * 0.14):int(rh * 0.90), int(rw * 0.14):int(rw * 0.90)]
    finally:
        env3.close()
        ren.close()

    return a


def build_architecture(a: dict):
    """Original 4-Stage Visual-First Horizontal Pipeline (~70% real cutouts, minimal text)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    FW, FH = 18.0, 7.2  # Sleek 2.50:1 horizontal banner (distinct from SurfInst-GS's tall 1.8:1 3-col!)
    fig = plt.figure(figsize=(FW, FH), dpi=220, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # 4 Clean Horizontal Stage Containers (pure #FFFFFF interior, muted thin borders, top floating title!)
    stages = [
        (0.010, 0.228, "1. Surface-Aligned 3DGS",        "#1e3a8a"),
        (0.260, 0.232, "2. Gaussian-Native Grasp",       "#0f613c"),
        (0.514, 0.236, "3. 3DGS Counterfactual VLM",     "#5b21b6"),
        (0.772, 0.218, "4. Closed-Loop Execution",       "#92400e"),
    ]
    for sx, sw, stitle, scol in stages:
        _rbox(ax, sx, 0.205, sw, 0.725, fc="#FFFFFF", ec=scol, lw=1.7, r=0.016, z=1)
        ax.text(sx + sw / 2, 0.958, stitle, ha="center", va="center",
                fontsize=12.4, fontweight="bold", color=scol, zorder=5)

    # Bold clean horizontal flow arrows between stages
    _arr(ax, 0.240, 0.58, 0.258, 0.58, "#1e3a8a", lw=2.8, head=7.5)
    _arr(ax, 0.494, 0.58, 0.512, 0.58, "#0f613c", lw=2.8, head=7.5)
    _arr(ax, 0.752, 0.58, 0.770, 0.58, "#5b21b6", lw=2.8, head=7.5)

    # === STAGE 1: Real RGB-D Stack -> Diagonal Split 3DGS RGB | v_min Cutout ===
    # Top mini stacked RGB-D frames (clean visual input, zero filmstrip clone!)
    _place_cover(ax, a["in_rgb1"], 0.022, 0.720, 0.068, 0.175, FW, FH, ec="#475569", lw=1.0, z=4)
    _place_cover(ax, a["in_rgb2"], 0.095, 0.720, 0.064, 0.175, FW, FH, ec="#475569", lw=1.0, z=4)
    _place_cover(ax, a["in_dep"],  0.164, 0.720, 0.062, 0.175, FW, FH, ec="#475569", lw=1.0, z=4)
    ax.text(0.124, 0.692, "RGB-D Views ($V{=}24$ or $2$)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#334155")
    _arr(ax, 0.124, 0.674, 0.124, 0.630, "#1e3a8a", lw=2.0, head=5.5)

    # Large crisp Diagonal Split Cutout (3DGS RGB | Smooth v_min Normals)
    _place_cover(ax, a["s1_diag"], 0.022, 0.285, 0.204, 0.340, FW, FH, ec="#1e3a8a", lw=1.2, z=4)
    ax.text(0.056, 0.594, "3DGS RGB", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="#1e3a8a", alpha=0.88, edgecolor="none"), zorder=6)
    ax.text(0.182, 0.318, r"$\mathbf{v}_{\min}$ Normals", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="#0f613c", alpha=0.88, edgecolor="none"), zorder=6)
    ax.text(0.124, 0.242, r"$\mathcal{L}_{\mathrm{flat}} + \mathcal{L}_{\mathrm{nrm}}$  (~3 s)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1e3a8a")

    # === STAGE 2: Large Real Tabletop Cutout + 3D Wireframes & Ellipsoid SDF ===
    _place_cover(ax, a["s2_sdf"], 0.272, 0.355, 0.208, 0.540, FW, FH, ec="#0f613c", lw=1.3, z=4)
    ax.text(0.326, 0.864, "Red: Hit", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="#a63135", alpha=0.92, edgecolor="none"), zorder=6)
    ax.text(0.426, 0.864, "Green: Safe", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="#166246", alpha=0.92, edgecolor="none"), zorder=6)
    # Only 2 super-clean lines below image!
    ax.text(0.376, 0.312, r"Analytic $\mathbf{v}_{\min}$ Force-Closure + Ellipsoid SDF",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0f613c")
    ax.text(0.376, 0.246, r"$r_{a} = \sigma\sqrt{\mathbf{e}_a^\top \boldsymbol{\Sigma}_k \mathbf{e}_a}$  |  31 ms GPU",
            ha="center", va="center", fontsize=10.0, color="#1e293b")

    # === STAGE 3: Two Real Counterfactual Cutouts (Grasp & Place) -> Qwen3-VL-2B ===
    _place_cover(ax, a["s3_cf_grasp"], 0.526, 0.592, 0.146, 0.305, FW, FH, ec="#6d28d9", lw=1.2, z=4)
    ax.text(0.599, 0.616, "Gripper Implant", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#4c1d95", alpha=0.88, edgecolor="none"), zorder=6)

    _place_cover(ax, a["s3_cf_place"], 0.526, 0.270, 0.146, 0.305, FW, FH, ec="#0369a1", lw=1.2, z=4)
    ax.text(0.599, 0.294, "Object Relocate", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#0369a1", alpha=0.88, edgecolor="none"), zorder=6)

    # Compact VLM node on right of Stage 3
    _arr(ax, 0.674, 0.745, 0.692, 0.625, "#6d28d9", lw=1.9, head=5.0)
    _arr(ax, 0.674, 0.422, 0.692, 0.540, "#0369a1", lw=1.9, head=5.0)
    _rbox(ax, 0.692, 0.465, 0.050, 0.235, fc="#f5f3ff", ec="#6d28d9", lw=1.5, r=0.010, z=4)
    ax.text(0.717, 0.612, "Qwen3\nVL-2B", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#4c1d95", zorder=5)
    ax.text(0.717, 0.515, r"$\mathbf{T}^*, \mathbf{P}^*$", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f613c", zorder=5)
    ax.text(0.632, 0.236, "CUDA Render (2.5 ms/v) · Zero-Shot", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#5b21b6")

    # === STAGE 4: Two Real Franka PhysX Cutouts (Clean Lift + Conformal Place) ===
    _place_cover(ax, a["s4_lift"],  0.784, 0.592, 0.194, 0.305, FW, FH, ec="#0f613c", lw=1.2, z=4)
    ax.text(0.881, 0.616, "6-DoF Clean Lift", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#166246", alpha=0.90, edgecolor="none"), zorder=6)

    _place_cover(ax, a["s4_place"], 0.784, 0.270, 0.194, 0.305, FW, FH, ec="#92400e", lw=1.2, z=4)
    ax.text(0.881, 0.294, "Conformal Place", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#92400e", alpha=0.90, edgecolor="none"), zorder=6)
    ax.text(0.881, 0.236, r"$z_{\mathrm{bot}}{+}4\,$mm  |  $2.2\,$cm Release Gate", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#78350f")

    # === SLIM BOTTOM ACTIVE NBV FEEDBACK LOOP (Clean & Minimal under Stages 1–2!) ===
    _rbox(ax, 0.085, 0.025, 0.405, 0.145, fc="#f8fafc", ec="#64748b", lw=1.3, r=0.014, ls="--", z=2)
    # Dashed loop arrows connecting Stage 1 <-> NBV Bar
    ax.plot([0.350, 0.350], [0.205, 0.170], color="#0f613c", lw=1.8, ls="--", zorder=5)
    ax.plot([0.055, 0.055, 0.085], [0.205, 0.098, 0.098], color="#0f613c", lw=1.8, ls="--", zorder=5)
    _arr(ax, 0.055, 0.165, 0.055, 0.205, "#0f613c", lw=1.8, head=5.5)

    # Compact visual pair inside NBV strip: 2-View Hole -> +2 NBV Filled + 1 short label!
    _place_cover(ax, a["nbv_2v"], 0.098, 0.042, 0.072, 0.112, FW, FH, ec="#a63135", lw=1.1, z=4)
    _arr(ax, 0.174, 0.098, 0.194, 0.098, "#0f613c", lw=2.0, head=5.2)
    _place_cover(ax, a["nbv_4v"], 0.198, 0.042, 0.072, 0.112, FW, FH, ec="#166246", lw=1.2, z=4)
    ax.text(0.380, 0.122, "Active NBV Loop (Sparse $V{=}2$)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f613c")
    ax.text(0.380, 0.068, r"12-Sector $U(\phi_s)$ $\rightarrow$ +2 Backside Views", ha="center", va="center", fontsize=9.0, color="#334155")

    # Right bottom clean legend strip (4 concise symbols)
    ax.text(0.745, 0.098, "Training-Free  ·  Zero Point-Cloud Conversion  ·  Unified Perception-Action on 3DGS",
            ha="center", va="center", fontsize=10.2, fontweight="bold", fontstyle="italic", color="#475569")

    for d in (FIG_DIR, DOCS_FIG_DIR, IEEE_FIG_DIR):
        p_png = os.path.join(d, "fig0_architecture.png")
        fig.savefig(p_png, dpi=220)
        if d in (FIG_DIR, IEEE_FIG_DIR):
            fig.savefig(os.path.join(d, "fig0_architecture.pdf"))
        print(f"[Saved Visual-First 4-Stage Architecture] {p_png}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    print("=== Building Original Visual-First 4-Stage Architecture (fig0_architecture) ===", flush=True)
    assets = collect_fresh_cutouts()
    build_architecture(assets)
    print("[ARCHITECTURE DIAGRAM DONE!]", flush=True)
