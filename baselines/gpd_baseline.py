"""Fair Point-Cloud Baselines: (1) Target-PC GPD and (2) Scene-Aware GraspSplats-GPD."""
import os
import subprocess
import tempfile
import time
from typing import List, Tuple
import numpy as np
import open3d as o3d

from grasp.pose_types import GraspCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap

GPD_BIN = os.environ.get("SURFINST_GPD_BIN", "/home/czl/Code/GraspSplats/gpd/build/detect_grasps")
GPD_CFG = os.environ.get("SURFINST_GPD_CFG", "/home/czl/Code/GraspSplats/grasp_cfg/gpd_params_local.cfg")


def _canonicalize_franka_frame(app: np.ndarray, bino: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure right-handed Franka TCP frame (+Z=approach, +Y=closing axis) with minimal wrist twist."""
    z = app / (np.linalg.norm(app) + 1e-9)
    y = bino - np.dot(bino, z) * z
    if np.linalg.norm(y) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        y = np.cross(z, ref)
    y /= (np.linalg.norm(y) + 1e-9)
    # Parallel jaw is 180-deg symmetric around approach: choose sign so +X points forward (+X world) like ready pose!
    x = np.cross(y, z)
    if x[0] < 0.0:
        y = -y
        x = -x
    x /= (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)
    return z, y, x


def _parse_gpd_stdout(stdout: str, center_offset: np.ndarray) -> List[dict]:
    """Parse compiled GraspSplats GPD stdout ('FINAL RESULTS FOR PYTHON:' block)."""
    marker = "FINAL RESULTS FOR PYTHON:\n"
    idx = stdout.find(marker)
    if idx == -1:
        return []
    parsed = []
    for blk in stdout[idx + len(marker):].strip().split("position:")[1:]:
        lines = blk.strip().split("\n")
        if len(lines) < 5:
            continue
        try:
            pos = np.array(list(map(float, lines[0].strip().split())), dtype=np.float64) + center_offset
            app = np.array(list(map(float, lines[1].split(":")[1].strip().split())), dtype=np.float64)
            bino = np.array(list(map(float, lines[2].split(":")[1].strip().split())), dtype=np.float64)
            axi = np.array(list(map(float, lines[3].split(":")[1].strip().split())), dtype=np.float64)
            score = float(lines[4].split(":")[1].strip())
        except Exception:
            continue
        app /= (np.linalg.norm(app) + 1e-9)
        bino /= (np.linalg.norm(bino) + 1e-9)
        axi /= (np.linalg.norm(axi) + 1e-9)
        parsed.append({"position": pos, "approach": app, "binormal": bino, "axis": axi, "score": score})
    return parsed


def synthesize_gpd_baseline(
    gs_map: SurfaceGSMap,
    target_obj_id: int,
    top_k: int = 8,
    min_opacity: float = 0.20,
    table_z: float = 0.0,
    scene_collision_aware: bool = False,
) -> Tuple[List[GraspCandidate], float]:
    """Run C++ GPD baseline on sampled 3DGS point cloud.

    Args:
      scene_collision_aware=False: Target-PC GPD (passes isolated target cloud to GPD).
      scene_collision_aware=True:  GraspSplats-style Scene-PC GPD (passes full local clutter + table
                                   point cloud into GPD so GPD filters colliding grasps, then selects
                                   grasps centered on the target object).
    """
    t0 = time.time()
    method_tag = "graspsplats_gpd" if scene_collision_aware else "gpd_target_pc"
    mask_t = gs_map.get_object_mask(target_obj_id, min_opacity=min_opacity)
    pts_t = gs_map.xyz[mask_t]
    if len(pts_t) < 20:
        return [], (time.time() - t0) * 1000.0

    c_med = np.median(pts_t, axis=0)
    dists = np.linalg.norm(pts_t - c_med[None, :], axis=1)
    pts_clean = pts_t[dists < max(float(np.percentile(dists, 96)), 0.10)]
    center = pts_clean.mean(axis=0)

    if scene_collision_aware:
        # Include local cluttered scene + table within 0.24m of target (GraspSplats protocol)
        scene_m = (gs_map.opacities >= min_opacity) & (np.linalg.norm(gs_map.xyz - center[None, :], axis=1) < 0.24)
        pts_in = gs_map.xyz[scene_m]
    else:
        pts_in = pts_clean

    if len(pts_in) > 6500:
        pts_in = pts_in[np.linspace(0, len(pts_in) - 1, 6500, dtype=int)]

    candidates: List[GraspCandidate] = []
    if os.path.isfile(GPD_BIN) and os.path.isfile(GPD_CFG):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector((pts_in - center[None, :]).astype(np.float64))
        with tempfile.TemporaryDirectory(prefix="gpd_bl_") as tmp:
            pcd_path = os.path.join(tmp, "scene.pcd")
            o3d.io.write_point_cloud(pcd_path, pcd)
            try:
                gpd_cwd = os.path.dirname(os.path.dirname(os.path.dirname(GPD_BIN)))
                proc = subprocess.run([GPD_BIN, GPD_CFG, pcd_path], cwd=gpd_cwd, capture_output=True, text=True, timeout=15)
                raw = _parse_gpd_stdout(proc.stdout, center_offset=center)
            except Exception:
                raw = []

        # Target AABB + proximity check (essential when running GPD on full scene cloud!)
        tmin = pts_clean.min(axis=0) - 0.025
        tmax = pts_clean.max(axis=0) + 0.025
        for g in raw:
            app = g["approach"]
            # Require upper-hemisphere approach (robot approaches from above/front-above)
            if app[2] > -0.25:
                continue
            # GPD 'position' is bottom-center of fingers; Franka TCP pad center is ~0.028m along +approach
            tcp_pos = g["position"] + 0.028 * app
            if tcp_pos[2] < table_z + 0.014:
                continue
            if np.any(tcp_pos < tmin) or np.any(tcp_pos > tmax):
                continue
            # Ensure grasp center actually lies near target surface points (< 3.5 cm)
            if float(np.linalg.norm(pts_clean - tcp_pos[None, :], axis=1).min()) > 0.035:
                continue
            z_c, y_c, x_c = _canonicalize_franka_frame(app, g["binormal"])
            dist_com = float(np.linalg.norm(tcp_pos - center))
            rank_sc = float(g["score"]) * 0.002 + 1.2 * float(-z_c[2]) - 4.0 * dist_com
            candidates.append(
                GraspCandidate(
                    position=tcp_pos,
                    approach=z_c,
                    binormal=y_c,
                    axis=x_c,
                    width=0.08,
                    score=rank_sc,
                    geom_score=float(g["score"]),
                    method=method_tag,
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    diverse: List[GraspCandidate] = []
    for c in candidates:
        if all(np.linalg.norm(c.position - d.position) > 0.015 or np.dot(c.approach, d.approach) < 0.92 for d in diverse):
            diverse.append(c)
        if len(diverse) >= top_k:
            break

    # Deterministic top-down PCA fallback if GPD produces 0 valid grasps on thin/flat items
    if not diverse:
        xy = pts_clean[:, :2] - center[:2]
        cov = np.cov(xy.T) if len(xy) >= 4 else np.eye(2)
        _, eigvecs = np.linalg.eigh(cov)
        minor_xy = eigvecs[:, 0]
        z_c, y_c, x_c = _canonicalize_franka_frame(
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            np.array([minor_xy[0], minor_xy[1], 0.0], dtype=np.float64),
        )
        tcp_pos = np.array([
            center[0], center[1],
            max(table_z + 0.018, float(np.percentile(pts_clean[:, 2], 55))),
        ], dtype=np.float64)
        diverse.append(
            GraspCandidate(
                position=tcp_pos, approach=z_c, binormal=y_c, axis=x_c,
                width=0.08, score=-1.0, geom_score=-1.0, method=f"{method_tag}_fallback",
            )
        )

    return diverse, (time.time() - t0) * 1000.0
