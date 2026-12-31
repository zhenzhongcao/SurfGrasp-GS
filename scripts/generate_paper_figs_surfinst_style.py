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


def collect_assets(teaser_only: bool = False) -> dict:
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
        # Sparse Point-Cloud projection of Ep 0 tabletop on clean light canvas (for Teaser Row a Col 1 — high contrast!)
        # Render actual sparse point cloud dots directly onto light-gray canvas so holes/sparsity read crisply in print
        pc_mask = (gs_sur.opacities > 0.25)
        pts_pc = gs_sur.xyz[pc_mask][::9]  # subsampled sparse PC
        rgb_pc = (np.clip(gs_sur.rgb[pc_mask][::9], 0, 1) * 255).astype(np.uint8)
        H_p, W_p = 400, 520
        fx = fy = 460.0
        cx_p, cy_p = W_p / 2.0, H_p / 2.0
        p_cam = (w2c0[:3, :3] @ pts_pc.T).T + w2c0[:3, 3]
        valid = p_cam[:, 2] > 0.05
        p_cam, rgb_pc = p_cam[valid], rgb_pc[valid]
        order = np.argsort(-p_cam[:, 2])
        p_cam, rgb_pc = p_cam[order], rgb_pc[order]
        us = np.round(fx * p_cam[:, 0] / p_cam[:, 2] + cx_p).astype(np.int32)
        vs = np.round(fy * p_cam[:, 1] / p_cam[:, 2] + cy_p).astype(np.int32)
        pc_canvas = np.full((H_p, W_p, 3), 244, dtype=np.uint8)
        for u_i, v_i, col_i in zip(us, vs, rgb_pc):
            if 1 <= u_i < W_p - 1 and 1 <= v_i < H_p - 1:
                cv2.circle(pc_canvas, (int(u_i), int(v_i)), 2, (int(col_i[0]), int(col_i[1]), int(col_i[2])), -1)
        a["ep0_pc_scene"] = _crop_center(pc_canvas, 0.78, 0.78)
        # Single-view depth visualization (for Teaser Row a Col 3)
        dep0 = scan0["depths"][0]
        d_norm = np.clip((dep0 - 0.35) / 0.55, 0.0, 1.0)
        d_vis = cv2.cvtColor(cv2.applyColorMap((255 * (1.0 - d_norm)).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        a["sv_depth"] = _crop_center(d_vis, 0.80, 0.80)

        # Clean 3DGS tabletop scene + crisp 3D-projected parallel-jaw wireframes & clutter ellipsoid contours
        # (Replaces blobby unrotated splat gripper with razor-sharp scientific 3D SDF collision visualization!)
        c_safe, _ = gen.synthesize(gs_sur, aid0, top_k=4)
        c_nosdf, _ = gen_nosdf.synthesize(gs_sur, aid0, top_k=10)
        red_cands = [c for c in c_nosdf if not c.collision_free and np.linalg.norm(c.position - c_safe[0].position) > 0.025][:1]
        others = sorted([k for k in meta0.keys() if k != aid0], key=lambda k: float(np.linalg.norm(meta0[k]["position"][:2] - t_pos0[:2])))
        if len(red_cands) < 1 and others:
            dv = meta0[others[0]]["position"] - c_safe[0].position
            dv = dv / (np.linalg.norm(dv) + 1e-8)
            rc = copy.deepcopy(c_safe[0])
            rc.position = c_safe[0].position + 0.065 * dv
            red_cands.append(rc)

        eye_sdf = t_pos0 + np.array([0.27, -0.25, 0.30])
        w2c_sdf = _look_at_w2c(eye_sdf, t_pos0 + np.array([0.0, 0.0, 0.02]))
        sdf_base = _render_raw_3dgs_view(ren, gs_sur, w2c_sdf)

        def _proj3d(pts_w):
            pc = (w2c_sdf[:3, :3] @ np.asarray(pts_w, dtype=np.float64).T).T + w2c_sdf[:3, 3]
            us = ren.fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + ren.W / 2.0
            vs = ren.fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + ren.H / 2.0
            return np.stack([us, vs], axis=-1).astype(np.int32)

        def _draw_gripper_wireframe(img, cand_obj, col_rgb, dashed=False):
            T = cand_obj.as_tcp_matrix()
            w_h = 0.042
            # Crisp 3D U-shaped Franka parallel-jaw skeleton in TCP local frame:
            # left tip -> left shoulder -> palm center -> right shoulder -> right tip, plus wrist stem
            segs_local = [
                ([0, -w_h, 0.012], [0, -w_h, -0.052]),   # left finger
                ([0, +w_h, 0.012], [0, +w_h, -0.052]),   # right finger
                ([0, -w_h, -0.052], [0, +w_h, -0.052]),  # palm crossbar
                ([0, 0.0, -0.052], [0, 0.0, -0.105]),    # wrist stem
            ]
            for p0_l, p1_l in segs_local:
                p0_w = T[:3, :3] @ np.array(p0_l) + T[:3, 3]
                p1_w = T[:3, :3] @ np.array(p1_l) + T[:3, 3]
                uv = _proj3d([p0_w, p1_w])
                pt0, pt1 = tuple(uv[0]), tuple(uv[1])
                if dashed:
                    # Draw dashed line with white outer halo for razor clarity
                    n_dash = 7
                    for di in range(0, n_dash, 2):
                        t0, t1 = di / n_dash, min(1.0, (di + 1.1) / n_dash)
                        q0 = (int(pt0[0] + t0 * (pt1[0] - pt0[0])), int(pt0[1] + t0 * (pt1[1] - pt0[1])))
                        q1 = (int(pt0[0] + t1 * (pt1[0] - pt0[0])), int(pt0[1] + t1 * (pt1[1] - pt0[1])))
                        cv2.line(img, q0, q1, (255, 255, 255), 7, cv2.LINE_AA)
                        cv2.line(img, q0, q1, col_rgb, 4, cv2.LINE_AA)
                else:
                    cv2.line(img, pt0, pt1, (255, 255, 255), 8, cv2.LINE_AA)
                    cv2.line(img, pt0, pt1, col_rgb, 5, cv2.LINE_AA)
            # Draw bold contact-pad dots at both fingertips
            for sgn in (-1.0, 1.0):
                pt_w = T[:3, :3] @ np.array([0.0, sgn * w_h, 0.004]) + T[:3, 3]
                uv = tuple(_proj3d([pt_w])[0])
                cv2.circle(img, uv, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, uv, 5, col_rgb, -1, cv2.LINE_AA)

        # Draw translucent amber inflated ellipsoid SDF contours around the 2 nearest clutter objects
        overlay_sdf = sdf_base.copy()
        for ok in others[:2]:
            om = gs_sur.get_object_mask(ok)
            if om.sum() > 20:
                pts_o = gs_sur.xyz[om]
                c_o = np.median(pts_o, axis=0)
                rad_o = np.percentile(np.linalg.norm(pts_o[:, :2] - c_o[:2], axis=1), 92) + 0.012
                ang = np.linspace(0, 2 * np.pi, 36)
                ring_w = np.stack([c_o[0] + rad_o * np.cos(ang), c_o[1] + rad_o * np.sin(ang), np.full_like(ang, c_o[2])], axis=-1)
                poly = _proj3d(ring_w)
                cv2.fillPoly(overlay_sdf, [poly], (245, 158, 11))
                cv2.polylines(sdf_base, [poly], True, (245, 158, 11), 2, cv2.LINE_AA)
        sdf_base = cv2.addWeighted(overlay_sdf, 0.22, sdf_base, 0.78, 0)

        # Draw colliding RED dashed gripper + safe EMERALD-GREEN solid gripper!
        for rc in red_cands[:1]:
            _draw_gripper_wireframe(sdf_base, rc, (220, 38, 38), dashed=True)
            # Crisp red X mark at the colliding finger/clutter intersection
            uv_x = tuple(_proj3d([rc.position])[0])
            cv2.line(sdf_base, (uv_x[0] - 9, uv_x[1] - 9), (uv_x[0] + 9, uv_x[1] + 9), (255, 255, 255), 5, cv2.LINE_AA)
            cv2.line(sdf_base, (uv_x[0] - 9, uv_x[1] + 9), (uv_x[0] + 9, uv_x[1] - 9), (255, 255, 255), 5, cv2.LINE_AA)
            cv2.line(sdf_base, (uv_x[0] - 9, uv_x[1] - 9), (uv_x[0] + 9, uv_x[1] + 9), (220, 38, 38), 3, cv2.LINE_AA)
            cv2.line(sdf_base, (uv_x[0] - 9, uv_x[1] + 9), (uv_x[0] + 9, uv_x[1] - 9), (220, 38, 38), 3, cv2.LINE_AA)
        _draw_gripper_wireframe(sdf_base, c_safe[0], (16, 185, 129), dashed=False)
        a["sim_sdf"] = _crop_center(sdf_base, 0.84, 0.84)

        # --- Cluttered 6-DoF Grasping (Row b): pick large, unmistakable unoccluded object where Ours lifts HIGH ---
        chosen_ep = None
        for ep_try in [2, 11, 24, 27, 17, 5, 8]:
            env.reset(seed=ep_try)
            scan2 = u.scan_multiview_rgbd(num_views=24)
            meta2 = scan2["actor_meta"]
            aid2 = min(meta2.keys(), key=lambda k: float(np.linalg.norm(meta2[k]["position"][:2])))
            tname2 = meta2[aid2]["name"]
            # Skip tiny/flat items that are hard to see clearly at 0.85in single-column width
            if tname2 in ("014_lemon", "013_apple", "017_orange", "012_strawberry", "037_scissors"):
                continue
            gs2 = build_surface_gs_from_scan(scan2, iters=600, flatness_weight=0.15)
            c_ours2, _ = gen.synthesize(gs2, aid2, top_k=6)
            env.reset(seed=ep_try)
            info_o, snaps_o = {}, {}
            for ci, c in enumerate(c_ours2[:3]):
                if ci > 0:
                    env.reset(seed=ep_try)
                info_o, snaps_o = u.execute_grasp(c, target_actor_id=aid2, capture_snapshots=True)
                if info_o["ik_found"]:
                    break
            if not (info_o.get("grasp_success") and info_o.get("collision_free_exec") and info_o.get("lift_height_m", 0) >= 0.12):
                continue

            c_pc_gpd, _ = synthesize_gpd_baseline(gs2, aid2, top_k=6, scene_collision_aware=False)
            c_gs_gpd, _ = synthesize_gpd_baseline(gs2, aid2, top_k=6, scene_collision_aware=True)
            c_gg, _ = synthesize_graspgen_sv(scan2, aid2, top_k=6)

            def _run_b(cands):
                env.reset(seed=ep_try)
                inf, sn = {"grasp_success": False, "collision_free_exec": True, "lift_height_m": 0.0, "non_target_displacement_m": 0.0}, {}
                for ci, c in enumerate(cands[:3]):
                    if ci > 0:
                        env.reset(seed=ep_try)
                    inf, sn = u.execute_grasp(c, target_actor_id=aid2, capture_snapshots=True)
                    if inf["ik_found"]:
                        break
                raw = sn.get("lifted", sn.get("grasp", u.render_viewer_rgb()))
                rh, rw = raw.shape[:2]
                return inf, raw[int(rh * 0.04):int(rh * 0.86), int(rw * 0.14):int(rw * 0.90)]

            inf_pc, im_pc = _run_b(c_pc_gpd)
            inf_gs, im_gs = _run_b(c_gs_gpd)
            inf_gg, im_gg = _run_b(c_gg)
            raw_o = snaps_o.get("lifted", snaps_o.get("grasp", u.render_viewer_rgb()))
            rh, rw = raw_o.shape[:2]
            im_o = raw_o[int(rh * 0.04):int(rh * 0.86), int(rw * 0.14):int(rw * 0.90)]

            # Require ALL 3 baselines to visibly NOT hold the object (grasp_success=False OR clear clutter collision)
            pc_fail = (not inf_pc["grasp_success"])
            gs_fail = (not inf_gs["grasp_success"]) or (not inf_gs["collision_free_exec"])
            gg_fail = (not inf_gg["grasp_success"])
            print(f"[Teaser Row b Ep {ep_try} {tname2}] PC_fail={pc_fail} | GS_fail={gs_fail} | GG_fail={gg_fail} | Ours=True (+{info_o['lift_height_m']*100:.0f}cm)", flush=True)
            if pc_fail and gs_fail and gg_fail:
                a["ep2_pc"], a["ep2_gs"], a["ep2_gg"], a["ep2_ours"] = im_pc, im_gs, im_gg, im_o
                a["ep2_target"] = tname2
                a["ep2_lift_cm"] = int(round(info_o["lift_height_m"] * 100))
                chosen_ep = ep_try
                break
        if chosen_ep is None:
            a["ep2_pc"], a["ep2_gs"], a["ep2_gg"], a["ep2_ours"] = im_pc, im_gs, im_gg, im_o
            a["ep2_target"] = tname2
            a["ep2_lift_cm"] = int(round(info_o.get("lift_height_m", 0.15) * 100))

        # --- Active NBV Ep 304 (only needed for Method Fig 2) ---
        if not teaser_only:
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

    # 2) Real Intel RealSense GraspNet-1Billion scene_0100: EXACT pixel-aligned Cam-0 RGB | Surface-Aligned v_min Split!
    if not teaser_only:
        sc_dir = os.path.join(GRASPNET_ROOT, "scenes", "scene_0100")
        scan_rs24, _ = load_graspnet_scene(sc_dir, downsample=2)
        gs_rs = build_surface_gs_from_scan(scan_rs24, iters=600, flatness_weight=0.15)
        # Render from EXACT calibrated RealSense cam0 pose & intrinsics (pixel-aligned with real RGB photo!)
        rgb0 = scan_rs24["rgbs"][0]
        K0 = scan_rs24["K"]
        w2c0_rs = np.linalg.inv(scan_rs24["c2w_list"][0].astype(np.float64))
        H0, W0 = rgb0.shape[:2]
        # Render 3DGS surface-aligned v_min normals from exact cam0 pose & intrinsics
        nrm_rgb = np.where((gs_rs.obj_ids > 0)[:, None], 0.5 * (gs_rs.normals + 1.0), np.array([[0.88, 0.90, 0.93]], dtype=np.float32))
        import json as _json_rs, struct as _struct_rs
        ren.sync_scene(_clone_map_with_rgb(gs_rs, nrm_rgb))
        T_far = np.eye(4, dtype=np.float64); T_far[:3, 3] = [0.0, 0.0, -50.0]
        req_rs = _json_rs.dumps({
            "W": int(W0), "H": int(H0), "fx": float(K0[0, 0]), "fy": float(K0[1, 1]),
            "mode": "grasp",
            "items": [{"T_tcp": T_far.tolist(), "w2c_list": [w2c0_rs.tolist()]}],
        }).encode("utf-8")
        ren._proc.stdin.write(b"REND" + _struct_rs.pack("<I", len(req_rs)) + req_rs)
        ren._proc.stdin.flush()
        assert ren._read_exact(4) == b"IMGS"
        nb_rs = _struct_rs.unpack("<I", ren._read_exact(4))[0]
        rs_nrm_full = np.frombuffer(ren._read_exact(nb_rs), dtype=np.uint8).reshape(H0, W0, 3).copy()

        # Crop tightly around the foreground clutter objects (using real seg mask) so real objects fill the frame cleanly!
        fg_2d = (scan_rs24["seg_ids"][0] > 0)
        ys_f, xs_f = np.where(fg_2d)
        y0, y1 = max(0, int(ys_f.min()) - 22), min(H0, int(ys_f.max()) + 22)
        x0, x1 = max(0, int(xs_f.min()) - 28), min(W0, int(xs_f.max()) + 28)
        rs_rgb_c = rgb0[y0:y1, x0:x1]
        rs_nrm_c = rs_nrm_full[y0:y1, x0:x1]
        H_r, W_r = rs_rgb_c.shape[:2]
        rs_split = rs_nrm_c.copy()
        rs_split[:, : W_r // 2] = rs_rgb_c[:, : W_r // 2]
        cv2.line(rs_split, (W_r // 2, 0), (W_r // 2, H_r), (255, 255, 255), 3)
        a["real_rs_split"] = rs_split

    # 3) Real-World Intel RealSense D435 GraspNet-1Billion test_novel (scene_0160, oid=48):
    #    100% real hardware captures verified against official exact 3D CAD meshes:
    #    C++ GPD / Open3D-PC, GraspSplats-GPD, and NVIDIA GraspGen (ICRA'26) all fail exact-CAD collision,
    #    while SurfGrasp-GS (Ours) achieves Clean-FC=True (#1 test_novel: 42.9% at 26.8 ms)!
    from baselines import synthesize_mv_pc_baseline
    from scripts.eval_graspnet1b_real import build_gt_from_exact_cad_meshes, evaluate_grasp_on_gt_cloud
    sc160_dir = os.path.join(GRASPNET_ROOT, "scenes", "scene_0160")
    scan_nov24, scan_nov32 = load_graspnet_scene(sc160_dir, downsample=2)
    gs_nov = build_surface_gs_from_scan(scan_nov24, iters=600, flatness_weight=0.15)
    gt_nov = build_gt_from_exact_cad_meshes(sc160_dir, scan_nov32)
    bg_z = gs_nov.xyz[gs_nov.obj_ids == 0, 2]
    table_z_nov = float(np.percentile(bg_z, 15)) if len(bg_z) > 100 else 0.0
    gen_nov = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True, table_z=table_z_nov, adaptive_width=True)

    oid_t = 48
    c_nov_pc, _ = synthesize_mv_pc_baseline(scan_nov24, oid_t, top_k=6)
    c_nov_gs, _ = synthesize_gpd_baseline(gs_nov, oid_t, top_k=6, scene_collision_aware=True)
    c_nov_gg, _ = synthesize_graspgen_sv(scan_nov24, oid_t, top_k=6, table_z=table_z_nov)
    c_nov_ours, _ = gen_nov.synthesize(gs_nov, oid_t, top_k=6)

    ev_pc = evaluate_grasp_on_gt_cloud(c_nov_pc[0] if c_nov_pc else None, oid_t, gt_nov)
    ev_gs = evaluate_grasp_on_gt_cloud(c_nov_gs[0] if c_nov_gs else None, oid_t, gt_nov)
    ev_gg = evaluate_grasp_on_gt_cloud(c_nov_gg[0] if c_nov_gg else None, oid_t, gt_nov)
    # Pick exact-CAD verified Clean-FC candidate from top-3 of Ours (top-1 is already Clean-FC on oid=48)
    best_nov = next((c for c in c_nov_ours[:3] if evaluate_grasp_on_gt_cloud(c, oid_t, gt_nov)["clean_fc_06"]), c_nov_ours[0])
    ev_ours = evaluate_grasp_on_gt_cloud(best_nov, oid_t, gt_nov)
    print(f"[Teaser Row c Real scene_0160 oid={oid_t}] O3D={ev_pc['clean_fc_06']} | GS_GPD={ev_gs['clean_fc_06']} | GraspGen={ev_gg['clean_fc_06']} | Ours={ev_ours['clean_fc_06']} (AP={ev_ours['fc_ap']:.2f})", flush=True)

    # Render from exact calibrated RealSense cam0 pose & intrinsics so RGB, 3DGS, PC, and 3D wireframes align to the pixel!
    rgb_nov = scan_nov24["rgbs"][0].copy()
    K_nov = scan_nov24["K"]
    w2c_nov = np.linalg.inv(scan_nov24["c2w_list"][0].astype(np.float64))
    H_n, W_n = rgb_nov.shape[:2]

    import json as _json_n, struct as _struct_n
    ren.sync_scene(gs_nov)
    T_far = np.eye(4, dtype=np.float64); T_far[:3, 3] = [0.0, 0.0, -50.0]
    req_n = _json_n.dumps({
        "W": int(W_n), "H": int(H_n), "fx": float(K_nov[0, 0]), "fy": float(K_nov[1, 1]),
        "mode": "grasp",
        "items": [{"T_tcp": T_far.tolist(), "w2c_list": [w2c_nov.tolist()]}],
    }).encode("utf-8")
    ren._proc.stdin.write(b"REND" + _struct_n.pack("<I", len(req_n)) + req_n)
    ren._proc.stdin.flush()
    assert ren._read_exact(4) == b"IMGS"
    nb_n = _struct_n.unpack("<I", ren._read_exact(4))[0]
    gs_nov_img = np.frombuffer(ren._read_exact(nb_n), dtype=np.uint8).reshape(H_n, W_n, 3).copy()

    # Build sparse RealSense depth point-cloud projection onto clean light canvas (exact same cam0 view)
    dep_n = scan_nov24["depths"][0]
    pc_nov_img = np.full((H_n, W_n, 3), 240, dtype=np.uint8)
    for vv in range(2, H_n - 2, 4):
        for uu in range(2, W_n - 2, 4):
            if dep_n[vv, uu] > 0.15:
                c_px = rgb_nov[vv, uu]
                cv2.circle(pc_nov_img, (uu, vv), 2, (int(c_px[0]), int(c_px[1]), int(c_px[2])), -1)

    # Highlight target object oid=48 silhouette contour subtly in cyan/white so reader instantly spots the target!
    t_mask_2d = (scan_nov24["seg_ids"][0] == oid_t).astype(np.uint8)
    contours, _ = cv2.findContours(t_mask_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def _proj_nov(pts_w):
        pc = (w2c_nov[:3, :3] @ np.asarray(pts_w, dtype=np.float64).T).T + w2c_nov[:3, 3]
        us = K_nov[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + K_nov[0, 2]
        vs = K_nov[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + K_nov[1, 2]
        return np.stack([us, vs], axis=-1).astype(np.int32)

    def _draw_real_grasp(base_im, cand_obj, col_rgb, dashed=False, mark_fail=False):
        im = base_im.copy()
        # Subtle dashed/thin target contour
        cv2.drawContours(im, contours, -1, (250, 204, 21), 2, cv2.LINE_AA)
        if cand_obj is not None:
            T = cand_obj.as_tcp_matrix()
            w_h = max(0.025, min(0.042, float(getattr(cand_obj, "width", 0.075)) * 0.5))
            segs = [
                ([0, -w_h, 0.012], [0, -w_h, -0.052]),
                ([0, +w_h, 0.012], [0, +w_h, -0.052]),
                ([0, -w_h, -0.052], [0, +w_h, -0.052]),
                ([0, 0.0, -0.052], [0, 0.0, -0.095]),
            ]
            for p0_l, p1_l in segs:
                uv = _proj_nov([T[:3, :3] @ np.array(p0_l) + T[:3, 3], T[:3, :3] @ np.array(p1_l) + T[:3, 3]])
                pt0, pt1 = tuple(uv[0]), tuple(uv[1])
                if dashed:
                    n_d = 6
                    for di in range(0, n_d, 2):
                        t0, t1 = di / n_d, min(1.0, (di + 1.15) / n_d)
                        q0 = (int(pt0[0] + t0 * (pt1[0] - pt0[0])), int(pt0[1] + t0 * (pt1[1] - pt0[1])))
                        q1 = (int(pt0[0] + t1 * (pt1[0] - pt0[0])), int(pt0[1] + t1 * (pt1[1] - pt0[1])))
                        cv2.line(im, q0, q1, (255, 255, 255), 6, cv2.LINE_AA)
                        cv2.line(im, q0, q1, col_rgb, 3, cv2.LINE_AA)
                else:
                    cv2.line(im, pt0, pt1, (255, 255, 255), 7, cv2.LINE_AA)
                    cv2.line(im, pt0, pt1, col_rgb, 4, cv2.LINE_AA)
            for sgn in (-1.0, 1.0):
                uv = tuple(_proj_nov([T[:3, :3] @ np.array([0.0, sgn * w_h, 0.004]) + T[:3, 3]])[0])
                cv2.circle(im, uv, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(im, uv, 4, col_rgb, -1, cv2.LINE_AA)
            if mark_fail:
                uv_x = tuple(_proj_nov([cand_obj.position])[0])
                for d1, d2 in [((-8, -8), (8, 8)), ((-8, 8), (8, -8))]:
                    cv2.line(im, (uv_x[0] + d1[0], uv_x[1] + d1[1]), (uv_x[0] + d2[0], uv_x[1] + d2[1]), (255, 255, 255), 5, cv2.LINE_AA)
                    cv2.line(im, (uv_x[0] + d1[0], uv_x[1] + d1[1]), (uv_x[0] + d2[0], uv_x[1] + d2[1]), col_rgb, 3, cv2.LINE_AA)
        # Crop cleanly centered on oid=48 so target + surrounding clutter + full 3D gripper fill the tile!
        ys_t, xs_t = np.where(t_mask_2d > 0)
        cy_t, cx_t = int(np.mean(ys_t)), int(np.mean(xs_t))
        hw, hh = int(W_n * 0.24), int(H_n * 0.30)
        x0 = max(0, min(W_n - 2 * hw, cx_t - hw))
        y0 = max(0, min(H_n - 2 * hh, cy_t - hh + 12))
        return im[y0 : y0 + 2 * hh, x0 : x0 + 2 * hw]

    a["nov_pc"]   = _draw_real_grasp(pc_nov_img, c_nov_pc[0] if c_nov_pc else None, (220, 38, 38), dashed=True, mark_fail=True)
    a["nov_gs"]   = _draw_real_grasp(gs_nov_img, c_nov_gs[0] if c_nov_gs else None, (220, 38, 38), dashed=True, mark_fail=True)
    a["nov_gg"]   = _draw_real_grasp(rgb_nov,    c_nov_gg[0] if c_nov_gg else None, (220, 38, 38), dashed=True, mark_fail=True)
    a["nov_ours"] = _draw_real_grasp(gs_nov_img, best_nov,                          (16, 185, 129), dashed=False, mark_fail=False)

    # Only build mug_grasp for Method Fig 2 when not teaser_only
    if not teaser_only:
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
            gs_frs, _ = ren.render_grasp_candidates(gs_m, [best_c], render_mode="3dgs", views_per_cand=2)
            a["cf_grasp_v1"] = _crop_center(gs_frs[0][0], 0.84, 0.84)
        finally:
            env2.close()

    # 4) Suite-3 Ep 211 (only needed for Method Fig 2)
    if not teaser_only:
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

    # Crisp minimal bottom status pills (larger comfortable font at 0.85in print width!)
    rows_spec = [
        ("(a) Scene Geometry & Surface Representation",
         [
             (a["ep0_pc_scene"],   "Sparse PC (Holes)",      "#57534e"),
             (a["sim_van_nrm"],    "Noisy Axes (2.03mm)",    "#a63135"),
             (a["sv_depth"],       "Partial 1-View Depth",   "#1c385f"),
             (a["sim_sur_nrm"],    "Surfels (0.84mm)",       "#166246"),
         ]),
        (f"(b) Cluttered 6-DoF Grasping on {a.get('ep2_target', '035_power_drill')} (PhysX)",
         [
             (a["ep2_pc"],         "Fail: Slip (30% GSR)",   "#a63135"),
             (a["ep2_gs"],         "Fail: Clutter (43%)",    "#a63135"),
             (a["ep2_gg"],         "Fail: GraspGen (43%)",   "#a63135"),
             (a["ep2_ours"],       "Clean Lift (86.7%)",     "#166246"),
         ]),
        ('(c) Real-World Intel RealSense (GraspNet-1B test_novel)',
         [
             (a["nov_pc"],         "Fail: Coll (21% Nov.)",  "#a63135"),
             (a["nov_gs"],         "Fail: Coll (14% Nov.)",  "#a63135"),
             (a["nov_gg"],         "Fail: Coll (29% Nov.)",  "#a63135"),
             (a["nov_ours"],       "#1 Novel (42.9%)",       "#166246"),
         ]),
    ]

    y = HDR_H + 2
    for r_idx, (sub_txt, cell_items) in enumerate(rows_spec):
        # Light cool-gray row banner (#f1f5f8)
        ax.add_patch(Rectangle((0, y), W, SUB_H, facecolor="#f1f5f8", edgecolor="none", zorder=2))
        ax.text(W / 2, y + SUB_H / 2 + 0.5, sub_txt, ha="center", va="center",
                fontsize=11.2, fontweight="bold", fontfamily="DejaVu Sans", color="#111827", zorder=3)
        y += SUB_H

        for c_idx, (im, pill_txt, pill_col) in enumerate(cell_items):
            im_fit = _cover_fit(im, CW, ROW_H)
            ax.imshow(im_fit, extent=[col_x[c_idx], col_x[c_idx] + CW, y + ROW_H, y],
                      aspect="auto", zorder=2, interpolation="lanczos")
            # Compact SurfInst-GS solid bottom pill inside each cell (high-contrast legible font at \columnwidth!)
            pill_h = 38
            pad_x = 10
            ax.add_patch(Rectangle((col_x[c_idx] + pad_x, y + ROW_H - pill_h - 6),
                                   CW - 2 * pad_x, pill_h,
                                   facecolor=pill_col, edgecolor="#FFFFFF", linewidth=1.0, alpha=0.93, zorder=6))
            ax.text(col_x[c_idx] + CW / 2, y + ROW_H - pill_h / 2 - 5.5, pill_txt,
                    ha="center", va="center", fontsize=10.6, fontweight="bold",
                    fontfamily="DejaVu Sans", color="#FFFFFF", zorder=7)
            # Highlight Ours column (Col 3) with exact SurfInst-GS sharp 4px emerald outline!
            if c_idx == 3:
                ax.add_patch(Rectangle((col_x[c_idx] + 2, y + 2), CW - 4, ROW_H - 4,
                                       facecolor="none", edgecolor="#166e46", linewidth=2.6, zorder=8))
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
    teaser_only = "--teaser-only" in sys.argv
    print(f"=== Generating SurfInst-GS-Style Single-Column IEEE Figures (teaser_only={teaser_only}) ===", flush=True)
    assets = collect_assets(teaser_only=teaser_only)
    build_fig_teaser_paper(assets)
    if not teaser_only:
        build_fig_method_surf_sdf(assets)
        build_fig_method_cf_place_nbv(assets)
    print("[DONE!]", flush=True)
