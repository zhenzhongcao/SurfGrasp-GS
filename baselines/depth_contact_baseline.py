"""Strong External Point-Cloud / Depth Baselines for Fair Apples-to-Apples Table I Comparison:
  1. Single-View RGB-D Antipodal Contact Baseline (`synthesize_single_view_rgbd_baseline`):
     Backprojects a single front RGB-D frame, estimates Open3D KNN normals, and synthesizes
     antipodal grasps with point-cloud gripper collision checks (no backside geometry).
  2. Multi-View Open3D Point-Cloud Antipodal Baseline (`synthesize_mv_pc_baseline`):
     Uses the EXACT same 24 calibrated RGB-D frames fused into an Open3D voxel point cloud
     with standard KNN normal estimation + point-box collision checks (NO 3DGS surface
     flatness L_flat, NO opacity confidence weighting, NO anisotropic ellipsoid SDF).
"""
import time
from typing import List, Tuple
import numpy as np
import open3d as o3d
import torch

from grasp.pose_types import GraspCandidate
from baselines.gpd_baseline import _canonicalize_franka_frame


def _backproject_views(scan: dict, view_indices: List[int], target_obj_id: int, voxel_size: float = 0.003):
    """Backproject selected RGB-D views into Open3D target + scene point clouds with KNN normals."""
    K = scan["K"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = scan["depths"].shape[1:3]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    u_dir = (xs - cx) / fx
    v_dir = (ys - cy) / fy

    t_pts_l, o_pts_l = [], []
    cam_centers = []
    for vi in view_indices:
        d = scan["depths"][vi]
        seg = scan["seg_ids"][vi]
        valid = (d > 0.08) & (d < 1.50)
        if not np.any(valid):
            continue
        z = d[valid]
        pc = np.stack([u_dir[valid] * z, v_dir[valid] * z, z], axis=1)
        c2w = scan["c2w_list"][vi]
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3][None, :]
        cam_centers.append(c2w[:3, 3])
        s_v = seg[valid]
        in_ws = (
            (pw[:, 0] > -0.45) & (pw[:, 0] < 0.45)
            & (pw[:, 1] > -0.45) & (pw[:, 1] < 0.45)
            & (pw[:, 2] > 0.003) & (pw[:, 2] < 0.45)
        )
        m_t = in_ws & (s_v == int(target_obj_id))
        m_o = in_ws & (s_v != int(target_obj_id)) & (pw[:, 2] > 0.008)
        if np.any(m_t):
            t_pts_l.append(pw[m_t])
        if np.any(m_o):
            o_pts_l.append(pw[m_o])

    if not t_pts_l:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)

    t_all = np.concatenate(t_pts_l, axis=0).astype(np.float64)
    pcd_t = o3d.geometry.PointCloud()
    pcd_t.points = o3d.utility.Vector3dVector(t_all)
    pcd_t = pcd_t.voxel_down_sample(voxel_size)
    if len(pcd_t.points) < 12:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    pcd_t.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=24))
    mean_cam = np.mean(cam_centers, axis=0)
    pcd_t.orient_normals_towards_camera_location(mean_cam)
    t_pts = np.asarray(pcd_t.points, dtype=np.float32)
    t_nrm = np.asarray(pcd_t.normals, dtype=np.float32)

    if o_pts_l:
        o_all = np.concatenate(o_pts_l, axis=0).astype(np.float64)
        pcd_o = o3d.geometry.PointCloud()
        pcd_o.points = o3d.utility.Vector3dVector(o_all)
        pcd_o = pcd_o.voxel_down_sample(0.005)
        o_pts = np.asarray(pcd_o.points, dtype=np.float32)
    else:
        o_pts = np.zeros((0, 3), np.float32)
    return t_pts, t_nrm, o_pts


@torch.no_grad()
def _antipodal_on_pointcloud(
    t_pts_np: np.ndarray,
    t_nrm_np: np.ndarray,
    o_pts_np: np.ndarray,
    method_name: str,
    top_k: int = 8,
    table_z: float = 0.0,
) -> List[GraspCandidate]:
    """Standard point-cloud antipodal contact grasp planner (Open3D KNN normals + raw point collision)."""
    if len(t_pts_np) < 16:
        return []
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_xyz = torch.tensor(t_pts_np, dtype=torch.float32, device=dev)
    t_nrm = torch.tensor(t_nrm_np, dtype=torch.float32, device=dev)
    com = torch.median(t_xyz, dim=0).values

    M = min(360, len(t_xyz))
    idx = torch.linspace(0, len(t_xyz) - 1, M, device=dev).long()
    s_xyz, s_nrm = t_xyz[idx], t_nrm[idx]

    diff = s_xyz[None, :, :] - s_xyz[:, None, :]
    dist = torch.linalg.norm(diff, dim=-1)
    u_ij = diff / (dist[:, :, None] + 1e-8)
    tri = torch.triu(torch.ones((M, M), dtype=torch.bool, device=dev), diagonal=1)
    cos_i = (s_nrm[:, None, :] * (-u_ij)).sum(dim=-1)
    cos_j = (s_nrm[None, :, :] * (+u_ij)).sum(dim=-1)
    anti = torch.minimum(cos_i, cos_j)
    mid = 0.5 * (s_xyz[:, None, :] + s_xyz[None, :, :])
    mask = tri & (dist >= 0.008) & (dist <= 0.076) & (anti >= 0.35) & (mid[:, :, 2] >= table_z + 0.008)

    if not mask.any():
        # Single-view depth often sees only one side -> fallback to PCA principal top-down grasp
        xy = t_pts_np[:, :2] - com.cpu().numpy()[:2]
        cov = np.cov(xy.T) if len(xy) >= 4 else np.eye(2)
        _, evecs = np.linalg.eigh(cov)
        bino = np.array([evecs[0, 0], evecs[1, 0], 0.0], dtype=np.float64)
        z_c, y_c, x_c = _canonicalize_franka_frame(np.array([0.0, 0.0, -1.0]), bino)
        c_np = com.cpu().numpy().astype(np.float64)
        c_np[2] = max(table_z + 0.016, float(np.percentile(t_pts_np[:, 2], 55)))
        return [GraspCandidate(position=c_np, approach=z_c, binormal=y_c, axis=x_c, width=0.08, score=-1.0, method=f"{method_name}_pca")]

    pi, pj = torch.where(mask)
    p_mid, p_u, p_w, p_anti = mid[pi, pj], u_ij[pi, pj], dist[pi, pj], anti[pi, pj]
    d_c = torch.linalg.norm(p_mid - com[None, :], dim=-1)
    keep_n = min(140, len(p_anti))
    top_p = torch.topk(2.0 * p_anti - 8.0 * d_c, k=keep_n).indices
    base_pos, base_bino, base_w, base_anti = p_mid[top_p], p_u[top_p], p_w[top_p], p_anti[top_p]

    # Expand 5 downward tilt angles
    down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).expand(len(base_pos), 3)
    z0 = down - (down * base_bino).sum(dim=-1, keepdim=True) * base_bino
    z0_n = torch.linalg.norm(z0, dim=-1, keepdim=True)
    ok_z = z0_n[:, 0] > 0.25
    base_pos, base_bino, base_w, base_anti, z0, z0_n = (
        base_pos[ok_z], base_bino[ok_z], base_w[ok_z], base_anti[ok_z], z0[ok_z], z0_n[ok_z]
    )
    if len(base_pos) == 0:
        return []
    z0 = z0 / z0_n
    x0 = torch.linalg.cross(base_bino, z0, dim=-1)
    x0 = x0 / (torch.linalg.norm(x0, dim=-1, keepdim=True) + 1e-8)

    tilts = torch.tensor([0.0, -0.35, 0.35, -0.70, 0.70], dtype=torch.float32, device=dev)
    ct, st = torch.cos(tilts)[None, :, None], torch.sin(tilts)[None, :, None]
    app_all = (ct * z0[:, None, :] + st * x0[:, None, :]).reshape(-1, 3)
    bino_all = base_bino[:, None, :].expand(-1, len(tilts), -1).reshape(-1, 3)
    pos_all = base_pos[:, None, :].expand(-1, len(tilts), -1).reshape(-1, 3)
    w_all = base_w[:, None].expand(-1, len(tilts)).reshape(-1)
    anti_all = base_anti[:, None].expand(-1, len(tilts)).reshape(-1)
    ka = app_all[:, 2] <= -0.45
    app_all, bino_all, pos_all, w_all, anti_all = app_all[ka], bino_all[ka], pos_all[ka], w_all[ka], anti_all[ka]
    if len(pos_all) == 0:
        return []

    x_all = torch.linalg.cross(bino_all, app_all, dim=-1)
    x_all = x_all / (torch.linalg.norm(x_all, dim=-1, keepdim=True) + 1e-8)
    flip = torch.where(x_all[:, 0:1] < 0.0, -1.0, 1.0)
    x_all = x_all * flip
    bino_all = torch.linalg.cross(app_all, x_all, dim=-1)
    bino_all = bino_all / (torch.linalg.norm(bino_all, dim=-1, keepdim=True) + 1e-8)
    R_g = torch.stack([x_all, bino_all, app_all], dim=-1)
    B = len(pos_all)

    # Raw point-cloud collision check (ZERO covariance ellipsoid inflation, standard point-in-box check)
    coll = torch.zeros(B, dtype=torch.float32, device=dev)
    if len(o_pts_np) > 0:
        o_sub = o_pts_np[np.linalg.norm(o_pts_np - com.cpu().numpy()[None, :], axis=1) < 0.26]
        if len(o_sub) > 4000:
            o_sub = o_sub[np.linspace(0, len(o_sub) - 1, 4000, dtype=int)]
        if len(o_sub) > 0:
            o_t = torch.tensor(o_sub, dtype=torch.float32, device=dev)
            for b0 in range(0, B, 128):
                b1 = min(B, b0 + 128)
                q = torch.einsum("cki,cij->ckj", o_t[None, :, :] - pos_all[b0:b1, None, :], R_g[b0:b1])
                qx, qy, qz = q[:, :, 0], q[:, :, 1], q[:, :, 2]
                in_f = (torch.abs(qx) <= 0.012) & (qz >= -0.045) & (qz <= 0.014) & (torch.abs(qy) >= 0.039) & (torch.abs(qy) <= 0.060)
                in_p = (torch.abs(qx) <= 0.032) & (torch.abs(qy) <= 0.100) & (qz >= -0.105) & (qz <= -0.042)
                coll[b0:b1] = (in_f | in_p).float().sum(dim=-1)

    # Self-collision check on raw points
    t_sub = t_xyz[:: max(1, len(t_xyz) // 800)]
    self_hit = torch.zeros(B, dtype=torch.float32, device=dev)
    for b0 in range(0, B, 128):
        b1 = min(B, b0 + 128)
        qt = torch.einsum("cki,cij->ckj", t_sub[None, :, :] - pos_all[b0:b1, None, :], R_g[b0:b1])
        qtx, qty, qtz = qt[:, :, 0], qt[:, :, 1], qt[:, :, 2]
        sf = (torch.abs(qtx) <= 0.012) & (qtz >= -0.090) & (qtz <= 0.012) & (torch.abs(qty) >= 0.038) & (torch.abs(qty) <= 0.062)
        sp = (torch.abs(qtx) <= 0.030) & (torch.abs(qty) <= 0.095) & (qtz >= -0.098) & (qtz <= -0.042)
        self_hit[b0:b1] = (sf | sp).float().sum(dim=-1)

    d_com = torch.linalg.norm(pos_all - com[None, :], dim=-1)
    min_tz = torch.minimum((pos_all + 0.010 * app_all + 0.042 * bino_all)[:, 2], (pos_all + 0.010 * app_all - 0.042 * bino_all)[:, 2])
    t_pen = torch.clamp((table_z - 0.001) - min_tz, min=0.0) * 600.0
    score = 2.0 * anti_all + 1.5 * (-app_all[:, 2]) - 9.0 * d_com - 2.5 * torch.log1p(coll) - 3.0 * torch.log1p(self_hit) - t_pen

    order = torch.argsort(score, descending=True).cpu().numpy()
    pos_np, app_np, bino_np, x_np, w_np, sc_np = pos_all.cpu().numpy(), app_all.cpu().numpy(), bino_all.cpu().numpy(), x_all.cpu().numpy(), w_all.cpu().numpy(), score.cpu().numpy()
    diverse = []
    for i in order:
        p_i, a_i = pos_np[i].astype(np.float64), app_np[i].astype(np.float64)
        if all(np.linalg.norm(p_i - d.position) > 0.018 or float(np.dot(a_i, d.approach)) < 0.92 for d in diverse):
            diverse.append(
                GraspCandidate(
                    position=p_i, approach=a_i,
                    binormal=bino_np[i].astype(np.float64), axis=x_np[i].astype(np.float64),
                    width=float(np.clip(w_np[i] + 0.016, 0.02, 0.08)), score=float(sc_np[i]), geom_score=float(sc_np[i]), method=method_name,
                )
            )
        if len(diverse) >= top_k:
            break
    return diverse


def synthesize_single_view_rgbd_baseline(scan: dict, target_obj_id: int, top_k: int = 8) -> Tuple[List[GraspCandidate], float]:
    """Single-view front RGB-D depth-map contact-antipodal grasp baseline."""
    t0 = time.time()
    t_pts, t_nrm, o_pts = _backproject_views(scan, view_indices=[0], target_obj_id=target_obj_id, voxel_size=0.003)
    cands = _antipodal_on_pointcloud(t_pts, t_nrm, o_pts, method_name="rgbd_single_view", top_k=top_k)
    return cands, (time.time() - t0) * 1000.0


def synthesize_mv_pc_baseline(scan: dict, target_obj_id: int, top_k: int = 8) -> Tuple[List[GraspCandidate], float]:
    """Multi-view Open3D point-cloud + KNN-normal antipodal baseline on exact same 24 RGB-D views."""
    t0 = time.time()
    n_v = len(scan["rgbs"])
    t_pts, t_nrm, o_pts = _backproject_views(scan, view_indices=list(range(n_v)), target_obj_id=target_obj_id, voxel_size=0.003)
    cands = _antipodal_on_pointcloud(t_pts, t_nrm, o_pts, method_name="mv_pc_o3d_normals", top_k=top_k)
    return cands, (time.time() - t0) * 1000.0
