#!/usr/bin/env python3
"""Generate 4K Vector-Sharp SurfInst-GS-Style System Architecture Diagram (`fig0_architecture.{png,pdf}`)
for SurfGrasp-GS.

Matches SurfInst-GS's exact OpenGS-Fusion-inspired visual language:
  - Pure #FFFFFF white canvas (18.0 x 9.6 in @ 200 dpi -> 3600x1920 crisp PNG + vector PDF)
  - Thin rounded borders, italic serif section headers, hollow directional arrows, dark-blue RGB-D filmstrip
  - Centerpiece Hero: Brand-new panoramic DIAGONAL SPLIT (Ep 3, unused in any experiment figure!)
    showing Surface-Aligned 3DGS RGB (top-left) | Analytic v_min Normal Field (bottom-right) with
    3D blue camera orbit trajectory + single green camera frustum
  - Clean 3D volumetric Gaussian ellipsoid schematics & vector geometric illustrations in Stages II & III
    (ZERO recycled experiment strips!).
"""
import math
import os
import sys

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from critic import CounterfactualRenderer
from critic.counterfactual_renderer import _look_at_w2c
from scripts.generate_fig0_visual_architecture import _render_raw_3dgs_view, _clone_map_with_rgb

FIG_DIR = os.path.join(REPO_ROOT, "assets", "figures")
DOCS_FIG_DIR = os.path.join(REPO_ROOT, "docs", "assets", "figures")
IEEE_FIG_DIR = "/home/czl/Downloads/SurfGrasp_GS_IEEE/figures"
for d in (FIG_DIR, DOCS_FIG_DIR, IEEE_FIG_DIR):
    os.makedirs(d, exist_ok=True)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#111827", lw=1.6, r=0.015, ls="-", z=2, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha))


def pill(ax, x, y, w, h, txt, fc="#FFFFFF", ec="#1E293B", tc="#0F172A", fs=9.5, bold=False, lw=1.2, r=0.009, z=6):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, z=z)
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", fontfamily="serif", color=tc, zorder=z + 0.5)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.8, ls="-", head=5.5, z=6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle=f"-|>,head_length={head},head_width={head*0.62}",
                                 color=color, lw=lw, ls=ls, zorder=z))


def block_arrow(ax, x1, y1, x2, y2, ec="#334155", fc="#FFFFFF", z=6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="Simple,tail_width=4.0,head_width=9.5,head_length=7.0",
                                 facecolor=fc, edgecolor=ec, lw=1.3, zorder=z))


def draw_3d_gaussian_blob(ax, cx, cy, rx, ry, angle_deg, rgb, z=4.5):
    """Exact SurfInst-GS soft volumetric shaded 3D Gaussian ellipsoid primitive."""
    r, g, b = rgb
    for scale, alpha in [(1.15, 0.14), (1.0, 0.28), (0.86, 0.58), (0.72, 0.88)]:
        ax.add_patch(Ellipse((cx, cy), rx * scale, ry * scale, angle=angle_deg,
                             facecolor=(r, g, b), edgecolor="none", alpha=alpha, zorder=z))
    ax.add_patch(Ellipse((cx, cy), rx * 0.88, ry * 0.88, angle=angle_deg,
                         facecolor="none", edgecolor=(r * 0.55, g * 0.55, b * 0.55), lw=0.8, zorder=z + 0.1))
    hr, hg, hb = min(1.0, r + 0.35), min(1.0, g + 0.35), min(1.0, b + 0.35)
    rad = math.radians(angle_deg)
    hx = cx - 0.12 * rx * math.cos(rad) - 0.14 * ry * math.sin(rad)
    hy = cy - 0.12 * rx * math.sin(rad) + 0.14 * ry * math.cos(rad)
    ax.add_patch(Ellipse((hx, hy), rx * 0.36, ry * 0.28, angle=angle_deg,
                         facecolor=(hr, hg, hb), edgecolor="none", alpha=0.65, zorder=z + 0.2))


def place_img(ax, img, x, y, w, h, fw=18.0, fh=9.6, ec=None, lw=0.9, z=4):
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


def _make_rgbd_diag_tile(rgb: np.ndarray, dep: np.ndarray) -> np.ndarray:
    """Create SurfInst-GS filmstrip diagonal RGB | clean muted slate-depth frame."""
    H, W = rgb.shape[:2]
    dn = np.clip((dep - 0.30) / 0.55, 0.0, 1.0)
    d_gray = (255 * (1.0 - dn)).astype(np.uint8)
    d_vis = cv2.cvtColor(cv2.applyColorMap(d_gray, cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB)
    yy, xx = np.mgrid[0:H, 0:W]
    mask_d = (xx / float(W) + yy / float(H)) > 1.0
    out = rgb.copy()
    out[mask_d] = d_vis[mask_d]
    cv2.line(out, (W - 1, 0), (0, H - 1), (255, 255, 255), 3, cv2.LINE_AA)
    return out


def collect_fresh_hero_assets():
    """Render fresh non-redundant panoramic hero & filmstrip frames from Ep 3 (unused in any experiment figure!)."""
    env = gym.make(
        "SurfGraspTabletop-v0", num_envs=1, suite="clutter", num_objects=6,
        obs_mode="rgb+depth+segmentation", render_mode="rgb_array",
        control_mode="pd_joint_pos", sim_backend="cpu",
    )
    ren = CounterfactualRenderer(width=960, height=580)
    u = env.unwrapped
    try:
        env.reset(seed=3)
        scan = u.scan_multiview_rgbd(num_views=24)
        gs = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
        meta = scan["actor_meta"]
        center = np.mean([m["position"] for m in meta.values()], axis=0)
        center[2] = 0.05

        # 2 fresh diagonal RGB|Depth filmstrip tiles + tiny rendered RGB/Depth thumbnails
        f1 = _make_rgbd_diag_tile(scan["rgbs"][0], scan["depths"][0])
        f2 = _make_rgbd_diag_tile(scan["rgbs"][7], scan["depths"][7])
        r_rgb = scan["rgbs"][3]
        dn3 = np.clip((scan["depths"][3] - 0.30) / 0.55, 0.0, 1.0)
        r_dep = cv2.cvtColor(cv2.applyColorMap((255 * (1.0 - dn3)).astype(np.uint8), cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB)

        # Panoramic diagonal split hero: pulled back slightly for crisp full-tabletop framing
        eye_h = center + np.array([0.54, -0.40, 0.38], dtype=np.float64)
        w2c_h = _look_at_w2c(eye_h, center)
        hero_rgb = _render_raw_3dgs_view(ren, gs, w2c_h)
        hero_nrm = _render_raw_3dgs_view(ren, _clone_map_with_rgb(gs, 0.5 * (gs.normals + 1.0)), w2c_h)

        H, W = hero_rgb.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        x_line = 0.62 * W - 0.24 * W * (yy / float(H))
        comp = hero_rgb.copy()
        comp[xx > x_line] = hero_nrm[xx > x_line]
        cv2.line(comp, (int(0.62 * W), 0), (int(0.38 * W), H - 1), (255, 255, 255), 4, cv2.LINE_AA)

        # Project circular blue 3D camera orbit + single crisp green camera frustum cleanly INSIDE frame!
        def _proj(pts_w):
            pc = (w2c_h[:3, :3] @ np.asarray(pts_w, dtype=np.float64).T).T + w2c_h[:3, 3]
            us = ren.fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + W * 0.5
            vs = ren.fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + H * 0.5
            return np.stack([us, vs, pc[:, 2]], axis=-1)

        ang = np.linspace(0, 2 * np.pi, 64)
        ring = np.stack([center[0] + 0.28 * np.cos(ang), center[1] + 0.28 * np.sin(ang), np.full_like(ang, center[2] + 0.17)], axis=-1)
        uvz = _proj(ring)
        for i in range(len(uvz) - 1):
            if uvz[i, 2] > 0.08 and uvz[i + 1, 2] > 0.08:
                p0, p1 = (int(uvz[i, 0]), int(uvz[i, 1])), (int(uvz[i + 1, 0]), int(uvz[i + 1, 1]))
                cv2.line(comp, p0, p1, (37, 99, 235), 3, cv2.LINE_AA)
        # Pick ring index guaranteed well inside upper-left/mid-left of hero frame (never clipped at edge!)
        best_ri = 32
        for ri in range(len(ring)):
            u_r, v_r, z_r = uvz[ri]
            if z_r > 0.15 and 0.18 * W < u_r < 0.44 * W and 0.16 * H < v_r < 0.48 * H:
                best_ri = ri
                break
        cam_p = ring[best_ri]
        fwd = (center - cam_p); fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0, 0, 1.0])); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        fc_c = cam_p + 0.055 * fwd
        corners = [
            fc_c + 0.032 * right + 0.022 * up,
            fc_c - 0.032 * right + 0.022 * up,
            fc_c - 0.032 * right - 0.022 * up,
            fc_c + 0.032 * right - 0.022 * up,
        ]
        u_cam = _proj([cam_p])[0][:2].astype(np.int32)
        u_cor = _proj(corners)[:, :2].astype(np.int32)
        for c_pt in u_cor:
            cv2.line(comp, tuple(u_cam), tuple(c_pt), (22, 163, 74), 3, cv2.LINE_AA)
        cv2.polylines(comp, [u_cor], True, (22, 163, 74), 3, cv2.LINE_AA)
    finally:
        ren.close()
        env.close()

    return {"f1": f1, "f2": f2, "r_rgb": r_rgb, "r_dep": r_dep, "hero": comp}


def build_architecture(a: dict):
    plt.rcParams.update({"mathtext.fontset": "stix"})
    FW, FH = 18.0, 9.6
    fig = plt.figure(figsize=(FW, FH), dpi=200, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0); ax.axis("off")

    # =========================================================================
    # 1. LEFT COLUMN (x: 0.016 .. 0.232) — Input Filmstrip + Active NBV Loop
    # =========================================================================
    ax.text(0.124, 0.946, "Input RGB-D Views (V=24 or V=2)", ha="center", va="center",
            fontsize=11.8, fontweight="bold", fontstyle="italic", fontfamily="serif", color="#0F172A")
    # Dark-blue perforated filmstrip (exact SurfInst-GS signature!)
    ax.add_patch(Rectangle((0.018, 0.775), 0.212, 0.145, facecolor="#1E3A5F", edgecolor="#0F172A", lw=1.2, zorder=2))
    for px in np.linspace(0.023, 0.220, 15):
        ax.add_patch(Rectangle((px, 0.903), 0.008, 0.011, facecolor="#FFFFFF", edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((px, 0.781), 0.008, 0.011, facecolor="#FFFFFF", edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((0.020, 0.798), 0.208, 0.098, facecolor="#FFFFFF", edgecolor="none", zorder=3))
    ax.text(0.032, 0.847, "...", ha="center", va="center", fontsize=15, fontweight="bold", color="#0F172A", zorder=4)
    place_img(ax, a["f1"], 0.045, 0.801, 0.075, 0.092, FW, FH, ec="#1E293B", lw=0.8, z=4)
    ax.text(0.130, 0.847, "...", ha="center", va="center", fontsize=15, fontweight="bold", color="#0F172A", zorder=4)
    place_img(ax, a["f2"], 0.142, 0.801, 0.075, 0.092, FW, FH, ec="#1E293B", lw=0.8, z=4)

    # Bottom Box: Active NBV Perception (Optional Sparse-View Loop)
    rbox(ax, 0.018, 0.035, 0.212, 0.655, fc="#FFFFFF", ec="#111827", lw=1.8, r=0.018, z=1)
    ax.text(0.124, 0.690, "  Active NBV Perception  ", ha="center", va="center",
            fontsize=12.4, fontweight="bold", fontstyle="italic", fontfamily="serif", color="#0F172A",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.5), zorder=6)

    pill(ax, 0.032, 0.602, 0.184, 0.048, "Sparse Trigger ($U_{\\max} > \\gamma$)", fc="#FFFDF5", ec="#1E293B", fs=10.0, bold=True)
    block_arrow(ax, 0.124, 0.598, 0.124, 0.564, ec="#334155")

    # Dashed sub-box: 12-Sector Polar Uncertainty Radar (pure crisp vector!)
    rbox(ax, 0.031, 0.268, 0.186, 0.278, fc="#FFFFFF", ec="#64748B", lw=1.3, r=0.008, ls="--", z=2)
    ax.text(0.124, 0.546, "  12-Sector Uncertainty $U(\\phi_s)$  ", ha="center", va="center",
            fontsize=9.6, fontweight="bold", fontfamily="serif", color="#0F172A",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2), zorder=5)

    pa = fig.add_axes([0.052, 0.314, 0.144, 0.204], projection="polar", zorder=5)
    sec_ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    sec_val = np.array([0.22, 0.24, 0.42, 0.66, 0.84, 0.94, 0.90, 0.78, 0.60, 0.40, 0.26, 0.20])
    pa.bar(sec_ang, sec_val, width=2 * np.pi / 12 * 0.82, color="#93C5FD", alpha=0.72, edgecolor="#1D4ED8", lw=0.8)
    for az_o in np.deg2rad([-12, 12]):
        pa.plot([az_o, az_o], [0, 1.05], color="#334155", lw=1.8, ls="--")
    for az_n in np.deg2rad([150, 220]):
        pa.plot([az_n, az_n], [0, 1.08], color="#047857", lw=2.3)
        pa.scatter([az_n], [1.04], color="#047857", s=28, zorder=6)
    pa.set_yticklabels([])
    pa.set_xticks(np.deg2rad([0, 90, 180, 270]))
    pa.set_xticklabels(["0°", "90°", "180°", ""], fontsize=7.6)
    pa.tick_params(pad=1)
    ax.text(0.124, 0.282, "Dashed: 2 Init  |  Green: +2 NBV", ha="center", va="center",
            fontsize=8.2, fontweight="bold", fontfamily="serif", color="#065F46", zorder=6)

    block_arrow(ax, 0.124, 0.264, 0.124, 0.232, ec="#334155")
    pill(ax, 0.032, 0.156, 0.184, 0.072,
         "$U(\\phi_s) = 0.50\\,G_{\\mathrm{view}}$\n$+\\,0.30\\,S_{\\mathrm{sparse}} + 0.20\\,\\bar{u}_{\\mathrm{gs}}$",
         fc="#F8FAFC", ec="#1D4ED8", tc="#1E3A8A", fs=8.8, bold=True)
    block_arrow(ax, 0.124, 0.152, 0.124, 0.120, ec="#047857")
    pill(ax, 0.032, 0.052, 0.184, 0.064,
         "$70^\\circ$ NMS View Selection\nCapture +2 Backside Views",
         fc="#ECFDF5", ec="#047857", tc="#065F46", fs=9.2, bold=True)

    # Feedback arrow from NBV box back up to Input Filmstrip & forward into Center Mapping
    ax.plot([0.018, 0.008, 0.008, 0.018], [0.084, 0.084, 0.847, 0.847], color="#047857", lw=2.0, ls="--", zorder=6)
    arrow(ax, 0.008, 0.847, 0.018, 0.847, color="#047857", lw=2.0, head=5.5)
    # Feed RGB-D Filmstrip -> Center Mapping
    ax.plot([0.180, 0.180, 0.242, 0.242, 0.256], [0.775, 0.735, 0.735, 0.212, 0.212], color="#786320", lw=2.0, zorder=6)
    arrow(ax, 0.246, 0.212, 0.256, 0.212, color="#786320", lw=2.0, head=5.5)
    # Feed Mapping uncertainty -> NBV Trigger
    ax.plot([0.256, 0.242, 0.242, 0.230], [0.626, 0.626, 0.626, 0.626], color="#334155", lw=1.8, ls="--", zorder=6)
    arrow(ax, 0.256, 0.626, 0.230, 0.626, color="#334155", lw=1.8, ls="--", head=5.5)

    # =========================================================================
    # 2. CENTER COLUMN (x: 0.256 .. 0.706) — INNOVATION I (Blue Accent)
    # =========================================================================
    rbox(ax, 0.256, 0.035, 0.450, 0.900, fc="#FFFFFF", ec="#1D4ED8", lw=2.0, r=0.020, z=1)
    pill(ax, 0.278, 0.914, 0.406, 0.042,
         "(I)  Normal-Consistent Surface-Aligned 3DGS Mapping (~3 s)",
         fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A", fs=11.0, bold=True, lw=1.5, r=0.010, z=7)

    # 2a. Top Loss Strip
    pill(ax, 0.274, 0.858, 0.130, 0.044, "RGB + Depth Loss", fc="#F1F5F9", ec="#64748B", fs=9.4, lw=1.1)
    pill(ax, 0.274, 0.798, 0.130, 0.044, "$\\mathcal{L}_{\\mathrm{flat}} + \\mathcal{L}_{\\mathrm{nrm}}$ Reg.", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", fs=9.4, bold=True, lw=1.2)
    arrow(ax, 0.274, 0.880, 0.232, 0.880, color="#334155", lw=1.3, ls="--", head=5.0)
    arrow(ax, 0.274, 0.820, 0.232, 0.820, color="#334155", lw=1.3, ls="--", head=5.0)
    arrow(ax, 0.404, 0.880, 0.417, 0.880, color="#334155", lw=1.3, ls="--", head=5.0)
    arrow(ax, 0.404, 0.820, 0.417, 0.820, color="#334155", lw=1.3, ls="--", head=5.0)

    rbox(ax, 0.418, 0.792, 0.156, 0.114, fc="#FFFFFF", ec="#64748B", lw=1.3, r=0.006, ls="--", z=2)
    place_img(ax, a["r_rgb"], 0.423, 0.798, 0.072, 0.102, FW, FH, ec="#94A3B8", lw=0.6, z=4)
    place_img(ax, a["r_dep"], 0.499, 0.798, 0.070, 0.102, FW, FH, ec="#94A3B8", lw=0.6, z=4)

    block_arrow(ax, 0.598, 0.849, 0.576, 0.849, ec="#334155")
    pill(ax, 0.600, 0.805, 0.092, 0.088, "3DGS\nRasterizer", fc="#FFFFFF", ec="#1E293B", fs=10.4, bold=True, lw=1.4)
    block_arrow(ax, 0.646, 0.766, 0.646, 0.800, ec="#334155")

    # 2b. CENTERPIECE HERO: Brand-new Diagonal Split (Ep 3) — 3DGS RGB | Analytic v_min Normal Field
    hx, hy, hw, hh = 0.274, 0.285, 0.414, 0.472
    place_img(ax, a["hero"], hx, hy, hw, hh, FW, FH, ec="#CBD5E1", lw=1.0, z=4)
    pill(ax, hx + 0.012, hy + hh - 0.050, 0.172, 0.038, "Surface-Aligned 3DGS", fc="#FFFFFF", ec="#1D4ED8", tc="#1E3A8A", fs=9.5, bold=True, lw=1.4, z=7)
    pill(ax, hx + hw - 0.178, hy + 0.012, 0.166, 0.038, "Analytic $\\mathbf{v}_{\\min}$ Field", fc="#FFFFFF", ec="#7C3AED", tc="#5B21B6", fs=9.5, bold=True, lw=1.4, z=7)

    # 2c. Bottom Micro-Schematic (exact SurfInst-GS 3D Surfel Cube + Shaded 3D Blobs + Legend)
    pill(ax, 0.270, 0.192, 0.122, 0.048, "$k{=}36$ Tangent PCA", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", fs=9.4, bold=True, lw=1.5)
    block_arrow(ax, 0.331, 0.189, 0.331, 0.161, ec="#2563EB")
    pill(ax, 0.270, 0.112, 0.122, 0.046, "Canonical $\\mathcal{L}_{\\mathrm{flat}}, \\mathcal{L}_{\\mathrm{nrm}}$", fc="#FEF2F2", ec="#DC2626", tc="#991B1B", fs=9.2, bold=True, lw=1.5)
    block_arrow(ax, 0.331, 0.109, 0.331, 0.088, ec="#DC2626")
    pill(ax, 0.270, 0.048, 0.122, 0.038, "Flatness Conf. $\\omega_i$", fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6", fs=9.2, bold=True, lw=1.4)

    # Blue chevron into 3D Surfel Cube
    ax.add_patch(Polygon([(0.397, 0.205), (0.406, 0.205), (0.419, 0.140), (0.406, 0.075), (0.397, 0.075), (0.410, 0.140)],
                         facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.4, zorder=5))

    # Volumetric 3D Cube showing flat aligned surfels + outward analytic v_min arrows
    cx, cy, cs = 0.425, 0.064, 0.090
    dx, dy = 0.024, 0.034
    ax.add_patch(Polygon([(cx + dx, cy + dy), (cx + cs + dx, cy + dy), (cx + cs + dx, cy + cs + dy), (cx + dx, cy + cs + dy)], facecolor="#F8FAFC", edgecolor="none", alpha=0.95, zorder=2.5))
    ax.add_patch(Polygon([(cx, cy), (cx + cs, cy), (cx + cs + dx, cy + dy), (cx + dx, cy + dy)], facecolor="#E2E8F0", edgecolor="none", alpha=0.70, zorder=2.6))
    ax.add_patch(Polygon([(cx, cy), (cx + dx, cy + dy), (cx + dx, cy + cs + dy), (cx, cy + cs)], facecolor="#EFF6FF", edgecolor="none", alpha=0.55, zorder=2.6))
    ax.plot([cx + dx, cx + dx], [cy + dy, cy + cs + dy], color="#94A3B8", lw=1.0, ls="--", zorder=3)
    ax.plot([cx + dx, cx + cs + dx], [cy + dy, cy + dy], color="#94A3B8", lw=1.0, ls="--", zorder=3)
    ax.plot([cx, cx + dx], [cy, cy + dy], color="#94A3B8", lw=1.0, ls="--", zorder=3)

    # Surface patch inside cube + 3 flat surfel discs + analytic v_min normal arrows!
    ax.add_patch(Polygon([(cx + 0.008, cy + 0.026), (cx + cs - 0.006, cy + 0.026),
                          (cx + cs + dx - 0.012, cy + 0.026 + dy), (cx + dx + 0.004, cy + 0.026 + dy)],
                         facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.0, alpha=0.55, zorder=3.5))
    for sx_b, sy_b, col_b in [
        (cx + 0.032, cy + 0.042, (0.06, 0.72, 0.50)),
        (cx + 0.064, cy + 0.046, (0.18, 0.45, 0.94)),
        (cx + 0.086, cy + 0.060, (0.06, 0.72, 0.50)),
    ]:
        draw_3d_gaussian_blob(ax, sx_b, sy_b, 0.034, 0.012, 6, col_b, z=4.2)
        arrow(ax, sx_b, sy_b + 0.005, sx_b, sy_b + 0.048, color="#0F172A", lw=1.5, head=4.6, z=5.5)
    ax.text(cx + 0.062, cy + 0.106, "$\\mathbf{v}_{\\min}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A", zorder=6)

    ax.add_patch(Rectangle((cx, cy), cs, cs, facecolor="none", edgecolor="#1E293B", lw=1.4, zorder=5.2))
    for p0, p1 in [((cx, cy + cs), (cx + dx, cy + cs + dy)), ((cx + cs, cy + cs), (cx + cs + dx, cy + cs + dy)),
                   ((cx + cs, cy), (cx + cs + dx, cy + dy)), ((cx + dx, cy + cs + dy), (cx + cs + dx, cy + cs + dy)),
                   ((cx + cs + dx, cy + dy), (cx + cs + dx, cy + cs + dy))]:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#1E293B", lw=1.4, zorder=5.2)

    ax.add_patch(Ellipse((0.460, 0.295), 0.016, 0.028, facecolor="none", edgecolor="#1E3A8A", lw=1.6, zorder=7))
    arrow(ax, 0.465, 0.281, 0.475, 0.242, color="#1E3A8A", lw=1.6, head=5.5, z=7)
    ax.plot([0.425, 0.525], [0.238, 0.238], color="#1E3A8A", lw=1.6, zorder=7)
    ax.text(0.478, 0.046, "0.74-0.81 mm Flatness", ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily="serif", color="#065F46")

    # Right Dashed Legend Box (exact SurfInst-GS volumetric icons!)
    rbox(ax, 0.562, 0.054, 0.132, 0.184, fc="#FFFFFF", ec="#334155", lw=1.4, r=0.012, ls="--", z=2)
    # 1) Camera Frustum
    fx0, fy0 = 0.571, 0.205
    pts_f = [(fx0 + 0.016, fy0 + 0.014), (fx0 + 0.022, fy0 + 0.008), (fx0 + 0.022, fy0 - 0.011), (fx0 + 0.016, fy0 - 0.006)]
    ax.add_patch(Polygon([(fx0, fy0), pts_f[0], pts_f[1]], facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.0, alpha=0.8, zorder=5))
    ax.add_patch(Polygon([(fx0, fy0), pts_f[1], pts_f[2]], facecolor="#BBF7D0", edgecolor="#16A34A", lw=1.0, alpha=0.8, zorder=5))
    ax.add_patch(Polygon(pts_f, facecolor="#86EFAC", edgecolor="#15803D", lw=1.1, alpha=0.55, zorder=5.2))
    ax.text(0.600, 0.205, "Camera View", ha="left", va="center", fontsize=9.0, fontfamily="serif", color="#0F172A", zorder=5)
    # 2) Flat Surfel
    draw_3d_gaussian_blob(ax, 0.582, 0.145, 0.018, 0.008, 12, (0.06, 0.72, 0.50), z=5.0)
    arrow(ax, 0.582, 0.147, 0.582, 0.172, color="#0F172A", lw=1.2, head=3.8, z=5.5)
    ax.text(0.600, 0.150, "Flat Surfel $\\mathbf{v}_{\\min}$", ha="left", va="center", fontsize=9.0, fontfamily="serif", color="#0F172A", zorder=5)
    # 3) Aniso. Cov. Ellipsoid
    draw_3d_gaussian_blob(ax, 0.582, 0.092, 0.020, 0.013, -24, (0.92, 0.28, 0.24), z=5.0)
    ax.text(0.600, 0.092, "Clutter Cov. $\\boldsymbol{\\Sigma}_k$", ha="left", va="center", fontsize=9.0, fontfamily="serif", color="#0F172A", zorder=5)

    # =========================================================================
    # 3. RIGHT COLUMN (x: 0.726 .. 0.984) — INNOVATIONS II & III (Pure Vector!)
    # =========================================================================
    block_arrow(ax, 0.706, 0.710, 0.726, 0.710, ec="#047857")
    block_arrow(ax, 0.706, 0.290, 0.726, 0.290, ec="#B45309")

    # 3a. TOP RIGHT: (II) Gaussian-Native 6-DoF Grasping (31 ms)
    rbox(ax, 0.726, 0.508, 0.258, 0.427, fc="#FFFFFF", ec="#047857", lw=2.0, r=0.018, z=1)
    pill(ax, 0.738, 0.914, 0.234, 0.042, "(II)  Gaussian-Native Grasping (31 ms)",
         fc="#ECFDF5", ec="#047857", tc="#064E3B", fs=10.6, bold=True, lw=1.5, r=0.010, z=7)

    pill(ax, 0.738, 0.854, 0.112, 0.042, "Antipodal $\\mathbf{v}_{\\min}$ Pairs", fc="#FFFFFF", ec="#059669", tc="#065F46", fs=8.7, bold=True)
    block_arrow(ax, 0.851, 0.875, 0.867, 0.875, ec="#059669")
    pill(ax, 0.868, 0.854, 0.104, 0.042, "Pad Force-Closure", fc="#FFFFFF", ec="#059669", tc="#065F46", fs=8.7, bold=True)

    # Pure Vector Geometric Schematic Box 1: Antipodal Surfels (Left) | Anisotropic Ellipsoid SDF (Right)
    rbox(ax, 0.738, 0.592, 0.114, 0.244, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.010, ls="--", z=2)
    ax.text(0.795, 0.818, "Outermost Pad FC", ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily="serif", color="#065F46", zorder=5)
    # Target object cross-section + opposing flat surfels + antipodal normal arrows + parallel jaw pads
    rbox(ax, 0.770, 0.668, 0.050, 0.095, fc="#DBEAFE", ec="#2563EB", lw=1.3, r=0.012, z=3)
    draw_3d_gaussian_blob(ax, 0.770, 0.715, 0.008, 0.036, 0, (0.06, 0.72, 0.50), z=4)
    draw_3d_gaussian_blob(ax, 0.820, 0.715, 0.008, 0.036, 0, (0.06, 0.72, 0.50), z=4)
    arrow(ax, 0.770, 0.715, 0.746, 0.715, color="#047857", lw=1.6, head=4.5, z=5)
    arrow(ax, 0.820, 0.715, 0.844, 0.715, color="#047857", lw=1.6, head=4.5, z=5)
    # Green jaw pads closing inward
    ax.add_patch(Rectangle((0.752, 0.692), 0.008, 0.046, facecolor="#10B981", edgecolor="#065F46", lw=1.0, zorder=5))
    ax.add_patch(Rectangle((0.830, 0.692), 0.008, 0.046, facecolor="#10B981", edgecolor="#065F46", lw=1.0, zorder=5))
    ax.text(0.795, 0.630, "$\\langle \\mathbf{v}_{\\min,i}, -\\mathbf{u}_{ij} \\rangle$\nAdaptive Jaw Width", ha="center", va="center", fontsize=8.0, fontfamily="serif", color="#334155", zorder=5)

    rbox(ax, 0.858, 0.592, 0.114, 0.244, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.010, ls="--", z=2)
    ax.text(0.915, 0.818, "Ellipsoid-Gripper SDF", ha="center", va="center", fontsize=8.8, fontweight="bold", fontfamily="serif", color="#991B1B", zorder=5)
    # Target object (center) + inflated red/amber clutter ellipsoid on left + red colliding jaw vs green safe jaw!
    ax.add_patch(Circle((0.918, 0.715), 0.018, facecolor="#BFDBFE", edgecolor="#2563EB", lw=1.2, zorder=3))
    draw_3d_gaussian_blob(ax, 0.878, 0.725, 0.026, 0.046, 18, (0.94, 0.32, 0.24), z=4)
    # Red dashed colliding jaw intersecting left clutter ellipsoid
    ax.plot([0.880, 0.880, 0.946, 0.946], [0.742, 0.768, 0.768, 0.742], color="#DC2626", lw=2.0, ls="--", zorder=5)
    ax.text(0.880, 0.735, "x", ha="center", va="center", fontsize=11, fontweight="bold", color="#FFFFFF", zorder=6)
    # Green solid safe jaw orthogonal (top-bottom clear of left clutter!)
    ax.plot([0.900, 0.900, 0.936, 0.936], [0.688, 0.665, 0.665, 0.688], color="#047857", lw=2.4, zorder=5)
    ax.text(0.915, 0.630, "$r_a = \\sigma\\sqrt{\\mathbf{e}_a^\\top \\boldsymbol{\\Sigma}_k \\mathbf{e}_a}$\n$C_{\\mathrm{coll}}(b)$ Reject Hit",
            ha="center", va="center", fontsize=8.5, fontfamily="serif", color="#0F172A", zorder=5)

    pill(ax, 0.738, 0.524, 0.234, 0.052,
         "Zero PC Export · GPU Vectorized Top-K Grasps",
         fc="#ECFDF5", ec="#059669", tc="#065F46", fs=8.8, bold=True)

    # 3b. BOTTOM RIGHT: (III) Counterfactual VLM & Conformal Place
    rbox(ax, 0.726, 0.035, 0.258, 0.440, fc="#FFFFFF", ec="#B45309", lw=2.0, r=0.018, z=1)
    pill(ax, 0.738, 0.454, 0.234, 0.042, "(III)  Counterfactual VLM & Placement",
         fc="#FFFBEB", ec="#B45309", tc="#78350F", fs=10.6, bold=True, lw=1.5, r=0.010, z=7)

    pill(ax, 0.738, 0.394, 0.146, 0.042, "CUDA CF Render (2.5 ms)", fc="#FFFBEB", ec="#D97706", tc="#78350F", fs=8.6, bold=True)
    block_arrow(ax, 0.885, 0.415, 0.900, 0.415, ec="#B45309")
    pill(ax, 0.901, 0.394, 0.071, 0.042, "Qwen3-VL", fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6", fs=8.6, bold=True)

    # Sub-schematic A (Row 1): Counterfactual Virtual Gripper Implantation (Pure Vector!)
    rbox(ax, 0.738, 0.236, 0.234, 0.142, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.010, ls="--", z=2)
    ax.text(0.855, 0.360, "Virtual Gripper Implantation ($\\mathcal{G} \\cup \\mathbf{T}_b(\\mathcal{G}_{\\mathrm{hand}})$)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily="serif", color="#5B21B6", zorder=5)
    # 2x2 numbered candidate grid icon (pure crisp vector!)
    gx0, gy0 = 0.750, 0.250
    for r_i in range(2):
        for c_i in range(2):
            bx = gx0 + c_i * 0.044
            by = gy0 + (1 - r_i) * 0.046
            cid = r_i * 2 + c_i + 1
            win = (cid == 3)
            rbox(ax, bx, by, 0.040, 0.042, fc="#ECFDF5" if win else "#FFFFFF",
                 ec="#059669" if win else "#64748B", lw=1.5 if win else 0.9, r=0.004, z=4)
            # Tiny shaded object + gripper glyph inside each tile
            ax.add_patch(Circle((bx + 0.020, by + 0.015), 0.007, facecolor="#FCA5A5" if not win else "#34D399", edgecolor="#334155", lw=0.6, zorder=5))
            ax.plot([bx + 0.013, bx + 0.013, bx + 0.027, bx + 0.027], [by + 0.022, by + 0.032, by + 0.032, by + 0.022],
                    color="#047857" if win else "#475569", lw=1.4, zorder=5)
            ax.text(bx + 0.008, by + 0.034, f"#{cid}", fontsize=6.5, fontweight="bold", color="#065F46" if win else "#334155", zorder=6)
    arrow(ax, 0.842, 0.295, 0.866, 0.295, color="#7C3AED", lw=1.8, head=5.0)
    pill(ax, 0.868, 0.256, 0.094, 0.078, "Zero-Shot VLM\nPart Selection\nGrasp $\\mathbf{T}^*$",
         fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6", fs=8.2, bold=True)

    # Sub-schematic B (Row 2): Surface-Conformal 6-DoF Placement (Pure Vector!)
    rbox(ax, 0.738, 0.052, 0.234, 0.168, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.010, ls="--", z=2)
    ax.text(0.855, 0.202, "Surface-Conformal 6-DoF Placement ($\\mathbf{T}_{\\mathrm{rel}}(\\mathcal{G}_{y^*})$)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily="serif", color="#92400E", zorder=5)
    # Table plane + relocated object flush at z_bot + 4mm + 2.2cm finger clearance gate next to clutter!
    ax.plot([0.748, 0.858], [0.088, 0.088], color="#334155", lw=2.2, zorder=4)
    rbox(ax, 0.768, 0.092, 0.038, 0.068, fc="#D1FAE5", ec="#059669", lw=1.4, r=0.005, z=5)
    ax.text(0.787, 0.126, "$y^*$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#065F46", zorder=6)
    # Open finger brackets clearing neighbor by >= 2.2 cm
    ax.plot([0.760, 0.760], [0.098, 0.155], color="#0EA5E9", lw=2.0, zorder=5)
    ax.plot([0.814, 0.814], [0.098, 0.155], color="#0EA5E9", lw=2.0, zorder=5)
    draw_3d_gaussian_blob(ax, 0.842, 0.118, 0.022, 0.052, 0, (0.85, 0.48, 0.18), z=4)
    ax.text(0.803, 0.068, "$z_{\\mathrm{bot}}{+}4$mm | $\\geq 2.2$cm Gate", ha="center", va="center", fontsize=8.4, fontfamily="serif", color="#334155", zorder=5)
    arrow(ax, 0.856, 0.126, 0.870, 0.126, color="#B45309", lw=1.8, head=4.8)
    pill(ax, 0.871, 0.072, 0.091, 0.104, "2-View CF\nPlace $\\mathbf{P}^*$\nClosed-Loop\nExecution",
         fc="#FFFBEB", ec="#D97706", tc="#78350F", fs=8.0, bold=True)

    for d in (FIG_DIR, DOCS_FIG_DIR, IEEE_FIG_DIR):
        p_png = os.path.join(d, "fig0_architecture.png")
        fig.savefig(p_png, dpi=200)
        if d in (FIG_DIR, IEEE_FIG_DIR):
            fig.savefig(os.path.join(d, "fig0_architecture.pdf"))
        print(f"[Saved SurfInst-GS Style Architecture] {p_png}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    print("=== Building SurfInst-GS-Style 4K Architecture Diagram (fig0_architecture) ===", flush=True)
    assets = collect_fresh_hero_assets()
    build_architecture(assets)
    print("[ARCHITECTURE DIAGRAM DONE!]", flush=True)
