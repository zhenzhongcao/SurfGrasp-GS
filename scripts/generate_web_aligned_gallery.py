#!/usr/bin/env python3
"""Generate height-matched 3-row NBV & 4-row Suite-2 qualitative gallery strips for docs/index.html.

Ensures pixel-exact 2x2 grid symmetry on the project webpage:
  - Top row:    Suite-1 (fig3_suite1_clutter_strip.jpg, 990x1696, 3x4)
              | Active NBV (fig7_nbv_web3row.jpg,      990x1696, 3x4)
  - Bottom row: Suite-2 (fig4_suite2_web4row.jpg,      1232x1576, 4x4)
              | Suite-3 (fig5_suite3_pick_place.jpg,   1232x1576, 4x4)
"""
import os
import sys

import cv2
import gymnasium as gym
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from grasp import GaussianGraspGenerator
from critic import CounterfactualRenderer, CounterfactualVLMCritic, ActiveNBVPlanner
from critic.counterfactual_renderer import _look_at_w2c
from scripts.eval_suite2_parts import PART_SPECS, check_part_accuracy
from scripts.generate_paper_assets import draw_badge, make_header_bar, record_rollout
from scripts.generate_fig0_visual_architecture import _render_raw_3dgs_view, _crop_center

DOCS_FIG_DIR = os.path.join(REPO_ROOT, "docs", "assets", "figures")
os.makedirs(DOCS_FIG_DIR, exist_ok=True)


def build_nbv_3row(gen: GaussianGraspGenerator, ren: CounterfactualRenderer):
    """Build 3-row Active NBV strip matching exact 990x1696 pixel dimensions of Suite-1 fig3."""
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    nbv = ActiveNBVPlanner(num_sectors=12, radius=0.52, elev_deg=38.0)
    center = np.array([0.01, 0.0, 0.06], dtype=np.float64)
    front_eyes = [
        center + 0.54 * np.array([np.cos(np.deg2rad(34)) * np.cos(az), np.cos(np.deg2rad(34)) * np.sin(az), np.sin(np.deg2rad(34))])
        for az in np.deg2rad([-12.0, 12.0])
    ]

    def _merge(s1, s2):
        return {
            "rgbs": np.concatenate([s1["rgbs"], s2["rgbs"]], axis=0),
            "depths": np.concatenate([s1["depths"], s2["depths"]], axis=0),
            "seg_ids": np.concatenate([s1["seg_ids"], s2["seg_ids"]], axis=0),
            "K": s1["K"],
            "c2w_list": np.concatenate([s1["c2w_list"], s2["c2w_list"]], axis=0),
            "actor_meta": s1["actor_meta"],
        }

    rows = []
    seen_objs = set()
    try:
        for ep in [0, 4, 2, 6, 8, 12, 1, 3, 5, 7, 9, 10, 11]:
            if len(rows) >= 3:
                break
            seed = 300 + ep
            rng = np.random.default_rng(seed)
            env.reset(seed=seed)
            scan_2v = u.scan_custom_eyes(front_eyes, target=center)
            meta = scan_2v["actor_meta"]
            aid = min(meta.keys(), key=lambda k: float(np.linalg.norm(meta[k]["position"][:2])))
            t_name = meta[aid]["name"]
            if t_name in seen_objs:
                continue
            t_pos = meta[aid]["position"]
            gs_2v = build_surface_gs_from_scan(scan_2v, iters=380, flatness_weight=0.15)
            n2 = int(gs_2v.get_object_mask(aid).sum())

            rand_azs = rng.uniform(-np.pi, np.pi, size=2)
            rand_eyes = [center + 0.54 * np.array([np.cos(np.deg2rad(38))*np.cos(az), np.cos(np.deg2rad(38))*np.sin(az), np.sin(np.deg2rad(38))]) for az in rand_azs]
            gs_r2 = build_surface_gs_from_scan(_merge(scan_2v, u.scan_custom_eyes(rand_eyes, target=center)), iters=450, flatness_weight=0.15)
            nr2 = int(gs_r2.get_object_mask(aid).sum())

            obs_cams = scan_2v["c2w_list"][:, :3, 3]
            nbv_eyes, unc_info = nbv.select_nbv_eyes(gs_2v, aid, obs_cams, num_views=2)
            gs_n2 = build_surface_gs_from_scan(_merge(scan_2v, u.scan_custom_eyes(nbv_eyes, target=unc_info["center"])), iters=450, flatness_weight=0.15)
            nn2 = int(gs_n2.get_object_mask(aid).sum())

            def _exec(gm):
                cands, _ = gen.synthesize(gm, aid, top_k=6)
                info = {"ik_found": False, "grasp_success": False, "collision_free_exec": True, "lift_height_m": 0.0, "non_target_displacement_m": 0.0}
                for ci, c in enumerate(cands[:3]):
                    if ci > 0:
                        np.random.seed(seed); env.reset(seed=seed)
                    info, _ = u.execute_grasp(c, target_actor_id=aid)
                    if info["ik_found"]:
                        break
                return info

            np.random.seed(seed); env.reset(seed=seed)
            info_2v, _ = record_rollout(u, lambda: _exec(gs_2v), step_stride=4)
            np.random.seed(seed); env.reset(seed=seed)
            info_n2, fr_n2 = record_rollout(u, lambda: _exec(gs_n2), step_stride=4)

            ok_2v = bool(info_2v["grasp_success"] and info_2v["collision_free_exec"])
            ok_n2 = bool(info_n2["grasp_success"] and info_n2["collision_free_exec"])
            print(f"[Web NBV Ep {ep} {t_name}] 2v={n2}(ok={ok_2v}) | nbv={nn2}(ok={ok_n2})", flush=True)
            if not (ok_n2 and nn2 > n2 * 1.25):
                continue
            seen_objs.add(t_name)

            # Exact cell size 420x290 + 2px border + 36px header => 330px/row x 3 = 990x1696 (matches fig3!)
            eye_back = t_pos + np.array([-0.32, 0.16, 0.24])
            w2c_back = _look_at_w2c(eye_back, t_pos + np.array([0.0, 0.0, 0.01]))
            im_2v = cv2.resize(_crop_center(_render_raw_3dgs_view(ren, gs_2v, w2c_back), 0.88, 0.88), (420, 290))
            im_r2 = cv2.resize(_crop_center(_render_raw_3dgs_view(ren, gs_r2, w2c_back), 0.88, 0.88), (420, 290))
            im_n2 = cv2.resize(_crop_center(_render_raw_3dgs_view(ren, gs_n2, w2c_back), 0.88, 0.88), (420, 290))
            im_lift = cv2.resize(fr_n2[-1], (420, 290))

            c1 = draw_badge(im_2v, f"1. 2-View Backside ({n2:,} GS)", (8, 8), fg=(248, 113, 113), font_scale=0.50)
            c2 = draw_badge(im_r2, f"2. +2 Random ({nr2:,} GS)", (8, 8), fg=(251, 191, 36), font_scale=0.50)
            c3 = draw_badge(im_n2, f"3. +2 Active NBV ({nn2:,} GS)", (8, 8), fg=(52, 211, 153), font_scale=0.50)
            c4 = draw_badge(im_lift, f"4. Clean Lift (+{info_n2['lift_height_m']*100:.0f} cm)", (8, 8), fg=(56, 189, 248), font_scale=0.50)
            rb = np.hstack([cv2.copyMakeBorder(x, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(226, 232, 240)) for x in (c1, c2, c3, c4)])
            rh = make_header_bar(
                rb.shape[1],
                f"Active NBV Occlusion Recovery | {t_name} | Target GS: {n2:,} -> {nn2:,} (+{(nn2-n2)/max(n2,1)*100:.0f}%)",
                f"2-View Clean={ok_2v} -> NBV Clean={ok_n2}", h=36, accent=(236, 72, 153),
            )
            rows.append(np.vstack([rh, rb]))
    finally:
        env.close()

    out = os.path.join(DOCS_FIG_DIR, "fig7_nbv_web3row.jpg")
    img = np.vstack(rows)
    cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[Saved] {out} shape={img.shape}", flush=True)


def build_suite2_4row(gen: GaussianGraspGenerator, ren: CounterfactualRenderer, critic: CounterfactualVLMCritic):
    """Build 4-row Suite-2 strip matching exact 1232x1576 pixel dimensions of Suite-3 fig5."""
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="part", num_objects=5,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    u = env.unwrapped
    rows = []
    seen = set()
    # Target 4 distinct functional YCB objects (with fallback episodes so we always produce 4 clean rows)
    candidates = [
        (12, "025_mug"), (21, "048_hammer"), (0, "024_bowl"), (7, "024_bowl"), (14, "024_bowl"),
        (20, "035_power_drill"), (2, "035_power_drill"), (9, "035_power_drill"), (15, "035_power_drill"),
        (5, "037_scissors"), (11, "037_scissors"), (18, "024_bowl"), (23, "025_mug"), (4, "048_hammer"),
    ]
    try:
        for allow_dup in (False, True):
            for ep, pref in candidates:
                if len(rows) >= 4:
                    break
                if (not allow_dup) and (pref in seen):
                    continue
                if (ep, pref) in seen:
                    continue
                seed = 100 + ep
                env.reset(seed=seed)
                scan = u.scan_multiview_rgbd(num_views=24)
                meta = scan["actor_meta"]
                aid = next((a for a, m in meta.items() if m["name"] == pref), None)
                if aid is None:
                    continue
                gs_map = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
                spec = PART_SPECS[pref]
                cands_base, _ = gen.synthesize(gs_map, aid, top_k=6, part_diverse=True)
                c_gs, grid_gs, info_gs = critic.rank_grasps(ren, gs_map, cands_base, spec["prompt"], render_mode="3dgs", max_k=4)
                pa_gs, _ = check_part_accuracy(pref, c_gs[0].position, meta[aid])

                np.random.seed(seed); env.reset(seed=seed)
                info, snaps = u.execute_grasp(c_gs[0], target_actor_id=aid, capture_snapshots=True)
                print(f"[Web Suite-2 Ep {ep} {pref}] best=#{info_gs['best_id']} PA={pa_gs} GSR={info['grasp_success']} lift={info['lift_height_m']*100:.1f}cm", flush=True)
                if not (pa_gs and info["grasp_success"]):
                    continue
                seen.add(pref)
                seen.add((ep, pref))

                # Exact cell size 390x270 + 2px border + 34px header => 308px/row x 4 = 1232x1576 (matches fig5!)
                c_grid = cv2.resize(grid_gs[34:, :], (390, 270), interpolation=cv2.INTER_AREA)
                c_pre = cv2.resize(snaps.get("pre_grasp", snaps["before"]), (390, 270), interpolation=cv2.INTER_AREA)
                c_gr = cv2.resize(snaps.get("grasp", snaps["before"]), (390, 270), interpolation=cv2.INTER_AREA)
                c_up = cv2.resize(snaps.get("lifted", snaps["before"]), (390, 270), interpolation=cv2.INTER_AREA)

                b1 = draw_badge(c_grid, f"1. 3DGS CF Critic -> #{info_gs['best_id']}", (8, 8), fg=(52, 211, 153), font_scale=0.47)
                b2 = draw_badge(c_pre, "2. Approach Part", (8, 8), font_scale=0.47)
                b3 = draw_badge(c_gr, f"3. Pinch {spec['part_name']}", (8, 8), font_scale=0.47)
                b4 = draw_badge(c_up, f"4. Clean Lift (+{info['lift_height_m']*100:.0f} cm)", (8, 8), fg=(56, 189, 248), font_scale=0.47)
                rb = np.hstack([cv2.copyMakeBorder(x, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(226, 232, 240)) for x in (b1, b2, b3, b4)])
                rh = make_header_bar(
                    rb.shape[1],
                    f"Suite-2 Task-Oriented Grasp: {pref} ({spec['part_name']}) | Part-Acc: True | GSR: True (+{info['lift_height_m']*100:.0f} cm)",
                    "Zero-Shot Qwen3-VL-2B on 3DGS", h=34, accent=(168, 85, 247),
                )
                rows.append(np.vstack([rh, rb]))
    finally:
        env.close()

    out = os.path.join(DOCS_FIG_DIR, "fig4_suite2_web4row.jpg")
    img = np.vstack(rows)
    cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[Saved] {out} shape={img.shape}", flush=True)


if __name__ == "__main__":
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    ren = CounterfactualRenderer(width=360, height=270)
    critic = CounterfactualVLMCritic()
    try:
        build_nbv_3row(gen, ren)
        build_suite2_4row(gen, ren, critic)
    finally:
        ren.close()
    print("[WEB-ALIGNED 3-ROW NBV & 4-ROW SUITE-2 GALLERY STRIPS READY!]", flush=True)
