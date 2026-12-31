#!/usr/bin/env python3
"""Generate Compact Single-Column 4-Scene Real-World Comparison Figure (fig6_graspnet1b_real.jpg).

Layout (fits cleanly in ONE IEEE single column `\\columnwidth`, replacing the oversized 2-col figure*):
  - 4 official Intel RealSense D435 scenes across all 3 splits:
      Row 1: scene_0100 (test_seen,    10 real objects)
      Row 2: scene_0101 (test_seen,    10 real objects)
      Row 3: scene_0130 (test_similar, 10 real objects)
      Row 4: scene_0160 (test_novel,    7 unseen objects)
  - 3 crisp columns:
      Col 1: RealSense D435 RGB
      Col 2: NVIDIA GraspGen (ICRA'26) — All-Object Exact-CAD (Green=Pass, Red=Fail)
      Col 3: SurfGrasp-GS (Ours)       — All-Object Exact-CAD (Green=Pass, Red=Fail)
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mapping import build_surface_gs_from_scan
from baselines import synthesize_graspgen_sv
from grasp import GaussianGraspGenerator
from critic import CounterfactualRenderer
from critic.counterfactual_renderer import _look_at_w2c
from scripts.eval_graspnet1b_real import (
    GRASPNET_ROOT, load_graspnet_scene, build_gt_from_exact_cad_meshes, evaluate_grasp_on_gt_cloud
)
from scripts.generate_fig0_visual_architecture import _render_raw_3dgs_view
from scripts.generate_teaser_4way_videos import _draw_wireframe_on_frame

OUT_PATHS = [
    os.path.join(REPO_ROOT, "assets", "figures", "fig6_graspnet1b_real.jpg"),
    os.path.join(REPO_ROOT, "docs", "assets", "figures", "fig6_graspnet1b_real.jpg"),
    "/home/czl/Downloads/SurfGrasp_GS_IEEE/figures/fig6_graspnet1b_real.jpg",
]


def _draw_all_grasps(base_im, item_list, w2c, fx, fy, cx, cy):
    im = base_im.copy()
    for cand, ok in item_list:
        if (not ok) and cand is not None:
            im = _draw_wireframe_on_frame(im, cand, w2c, fx, fy, cx, cy, (220, 38, 38), dashed=True, mark_fail=False, halo_pad=1)
    for cand, ok in item_list:
        if ok and cand is not None:
            im = _draw_wireframe_on_frame(im, cand, w2c, fx, fy, cx, cy, (16, 185, 129), dashed=False, mark_fail=False, halo_pad=1)
    return im


def main():
    scene_specs = [
        ("scene_0100", "SEEN"),
        ("scene_0101", "SEEN"),
        ("scene_0130", "SIMILAR"),
        ("scene_0160", "NOVEL"),
    ]
    ren = CounterfactualRenderer(width=520, height=360)
    rows_data = []
    try:
        for sc_name, sp_tag in scene_specs:
            sc_dir = os.path.join(GRASPNET_ROOT, "scenes", sc_name)
            scan_24, scan_32 = load_graspnet_scene(sc_dir, downsample=2)
            gt = build_gt_from_exact_cad_meshes(sc_dir, scan_32)
            table_z = gt["table_z"]
            gs = build_surface_gs_from_scan(scan_24, iters=600, flatness_weight=0.15)
            gen = GaussianGraspGenerator(table_z=table_z, use_surface_normals=True, use_ellipsoid_sdf=True, adaptive_width=True)
            oids = sorted([int(o) for o in gt["objects"].keys() if int(gs.get_object_mask(int(o), min_opacity=0.22).sum()) >= 80])

            # Evaluate Ours first (deterministic), then GraspGen
            res_ours, res_gg = [], []
            for oid in oids:
                c_ou, _ = gen.synthesize(gs, oid, top_k=6)
                ev_ou = evaluate_grasp_on_gt_cloud(c_ou[0] if c_ou else None, oid, gt)
                res_ours.append((c_ou[0] if c_ou else None, bool(ev_ou["clean_fc_06"])))
            for oid in oids:
                c_gg, _ = synthesize_graspgen_sv(scan_24, oid, top_k=6, table_z=table_z)
                ev_gg = evaluate_grasp_on_gt_cloud(c_gg[0] if c_gg else None, oid, gt)
                res_gg.append((c_gg[0] if c_gg else None, bool(ev_gg["clean_fc_06"])))

            n_obj = len(oids)
            n_ou = sum(1 for _, ok in res_ours if ok)
            n_gg = sum(1 for _, ok in res_gg if ok)
            print(f"[Fig6 {sc_name} ({sp_tag})] GraspGen={n_gg}/{n_obj} | Ours={n_ou}/{n_obj} | PSNR={gs.psnr_db:.2f} dB", flush=True)

            # Frame ALL objects cleanly in a balanced elevated 3/4 view
            all_cad = np.concatenate([gt["objects"][o]["xyz"] for o in oids], axis=0)
            s_center = 0.5 * (all_cad.min(axis=0) + all_cad.max(axis=0))
            cam0_pos = scan_24["c2w_list"][0][:3, 3].astype(np.float64)
            v0 = cam0_pos - s_center
            az0 = float(np.arctan2(v0[1], v0[0]))
            eye = s_center + np.array([0.66 * np.cos(az0), 0.66 * np.sin(az0), 0.48], dtype=np.float64)
            w2c = _look_at_w2c(eye, s_center + np.array([0.0, 0.0, 0.01]))

            im_base = _render_raw_3dgs_view(ren, gs, w2c)
            im_gg = _draw_all_grasps(im_base, res_gg, w2c, ren.fx, ren.fy, ren.W * 0.5, ren.H * 0.5)
            im_ou = _draw_all_grasps(im_base, res_ours, w2c, ren.fx, ren.fy, ren.W * 0.5, ren.H * 0.5)

            # Center-crop raw RealSense RGB to match 520x360 aspect cleanly
            rgb0 = scan_24["rgbs"][0]
            rh, rw = rgb0.shape[:2]
            ch, cw = int(rh * 0.86), int(rw * 0.86)
            y0, x0 = (rh - ch) // 2, (rw - cw) // 2
            im_rgb = cv2.resize(rgb0[y0:y0 + ch, x0:x0 + cw], (520, 360), interpolation=cv2.INTER_AREA)

            rows_data.append({
                "sc": sc_name, "sp": sp_tag, "n_obj": n_obj,
                "n_gg": n_gg, "n_ou": n_ou, "psnr": gs.psnr_db,
                "rgb": im_rgb, "gg": im_gg, "ou": im_ou,
            })
    finally:
        ren.close()

    # Compose crisp single-column 4x3 figure (width=7.2in -> 3.5in in IEEE column, 220 dpi = 1584x1560 px)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(7.2, 7.1), dpi=220, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Column Headers (3 crisp colored pills)
    cols = [
        (0.012, 0.316, "RealSense D435 RGB",       "#334155"),
        (0.342, 0.316, "GraspGen (ICRA'26)",       "#1e3a8a"),
        (0.672, 0.316, "SurfGrasp-GS (Ours)",      "#0f613c"),
    ]
    for cx, cw, ctitle, ccol in cols:
        ax.add_patch(FancyBboxPatch(
            (cx, 0.946), cw, 0.044, boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=ccol, edgecolor="none", zorder=3
        ))
        ax.text(cx + cw / 2, 0.968, ctitle, ha="center", va="center",
                fontsize=10.4, fontweight="bold", color="#FFFFFF", zorder=4)

    # 4 Rows (y spans 0.045 .. 0.935)
    row_h = 0.212
    row_gap = 0.013
    top_y = 0.934
    for r_idx, rd in enumerate(rows_data):
        ry = top_y - (r_idx + 1) * row_h - r_idx * row_gap
        imgs = [rd["rgb"], rd["gg"], rd["ou"]]
        borders = ["#94a3b8", "#94a3b8", "#059669"]
        lws = [1.0, 1.1, 2.0]
        pills = [
            (f"{rd['sc']} [{rd['sp']}]", "#0f172a"),
            (f"Pass: {rd['n_gg']}/{rd['n_obj']}", "#b91c1c"),
            (f"Pass: {rd['n_ou']}/{rd['n_obj']}", "#047857"),
        ]
        for c_idx, (cx, cw, _, _) in enumerate(cols):
            sub = fig.add_axes([cx, ry, cw, row_h], zorder=2)
            sub.imshow(imgs[c_idx])
            sub.set_xticks([]); sub.set_yticks([])
            for sp in sub.spines.values():
                sp.set_edgecolor(borders[c_idx])
                sp.set_linewidth(lws[c_idx])
            txt, bgc = pills[c_idx]
            sub.text(
                0.97 if c_idx > 0 else 0.03, 0.04, txt,
                transform=sub.transAxes,
                ha="right" if c_idx > 0 else "left", va="bottom",
                fontsize=8.6, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=bgc, alpha=0.90, edgecolor="none"),
                zorder=6,
            )

    # Compact bottom legend bar
    ax.text(
        0.50, 0.018,
        "Exact-CAD Verification Across All Objects:   Emerald Solid = Clean-FC Pass   |   Crimson Dashed = Fail",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#334155",
    )

    for out_p in OUT_PATHS:
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        fig.savefig(out_p, dpi=220, pil_kwargs={"quality": 95})
        print(f"[Saved Single-Col 4-Scene Fig6] {out_p}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
