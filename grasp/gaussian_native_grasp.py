"""Core Innovation #1: Surface-Aligned Gaussian-Native 6-DoF Grasp Synthesis.

Operates DIRECTLY on SurfInst-GS surface-aligned 3D Gaussians {(mu_i, R_i, s_i, alpha_i)}
in vectorized PyTorch on GPU (< 50 ms) with ZERO point-cloud conversion or voxelization:
  1. Analytic Surface Normals (min-scale principal axis v_min) + Flatness & Opacity Weighting
  2. Vectorized Antipodal Force-Closure Scoring + Thin-Object Horizontal-Rim Coverage
  3. Analytical Anisotropic Gaussian Ellipsoid-Gripper Collision SDF (Fingers + Palm + Wrist + Pre-Grasp Sweep)
  4. Pinched Mass-Enclosure Verification & Center-of-Mass Torque Stability Scoring
"""
import time
from typing import List, Tuple
import numpy as np
import torch

from grasp.pose_types import GraspCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap


def _quat_wxyz_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


class GaussianGraspGenerator:
    """Pure-GPU Surface-Aligned Gaussian-Native 6-DoF Parallel-Jaw Grasp Synthesizer."""

    def __init__(
        self,
        max_width: float = 0.076,
        min_width: float = 0.008,
        min_opacity: float = 0.22,
        ellipsoid_sigma: float = 1.75,
        table_z: float = 0.0,
        use_surface_normals: bool = True,
        use_ellipsoid_sdf: bool = True,
        adaptive_width: bool = False,
        device: str = "cuda",
    ):
        self.max_width = float(max_width)
        self.min_width = float(min_width)
        self.min_opacity = float(min_opacity)
        self.ellipsoid_sigma = float(ellipsoid_sigma)
        self.table_z = float(table_z)
        self.use_surface_normals = bool(use_surface_normals)
        self.use_ellipsoid_sdf = bool(use_ellipsoid_sdf)
        self.adaptive_width = bool(adaptive_width)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def synthesize(
        self,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        top_k: int = 8,
        robot_base_xy: Tuple[float, float] = (-0.615, 0.0),
        part_diverse: bool = False,
    ) -> Tuple[List[GraspCandidate], float]:
        t0 = time.time()
        dev = self.device

        mask_t = gs_map.get_object_mask(target_obj_id, min_opacity=self.min_opacity)
        if int(mask_t.sum()) < 16:
            return [], (time.time() - t0) * 1000.0

        t_xyz = torch.tensor(gs_map.xyz[mask_t], dtype=torch.float32, device=dev)
        t_nrm = torch.tensor(gs_map.normals[mask_t], dtype=torch.float32, device=dev)
        t_scl = torch.tensor(gs_map.scales[mask_t], dtype=torch.float32, device=dev)
        t_op = torch.tensor(gs_map.opacities[mask_t], dtype=torch.float32, device=dev)

        com = torch.median(t_xyz, dim=0).values
        d_com = torch.linalg.norm(t_xyz - com[None, :], dim=-1)
        r96 = float(torch.quantile(d_com, 0.96).item())
        inlier = d_com <= max(r96, 0.09)
        t_xyz, t_nrm, t_scl, t_op = t_xyz[inlier], t_nrm[inlier], t_scl[inlier], t_op[inlier]
        z_min_obj = max(self.table_z, float(torch.quantile(t_xyz[:, 2], 0.02).item()))
        z_max_obj = max(z_min_obj + 0.008, float(torch.quantile(t_xyz[:, 2], 0.98).item()))
        obj_h = max(0.008, z_max_obj - z_min_obj)
        # True geometric CoM: median XY, true mid-height Z above table
        com = torch.median(t_xyz, dim=0).values
        com[2] = z_min_obj + 0.50 * obj_h

        # Flatness confidence: 1 - s_min / s_mid in [0, 1] (high on true flat/curved surfaces, low on spherical blobs!)
        s_sorted, _ = torch.sort(t_scl, dim=-1)
        flatness = torch.clamp(1.0 - s_sorted[:, 0] / (s_sorted[:, 1] + 1e-6), 0.0, 1.0)
        surf_conf = t_op * (0.45 + 0.55 * flatness)

        # Subsample M surface Gaussians & compute local 1.2cm patch-averaged analytic surface normals
        # (eliminates single-Gaussian normal jitter on curved bottles/fruits while preserving sharp flat faces!)
        M = min(420, len(t_xyz))
        if len(t_xyz) > M:
            stride_idx = torch.linspace(0, len(t_xyz) - 1, M, device=dev).long()
            s_xyz, s_nrm, s_conf = t_xyz[stride_idx], t_nrm[stride_idx], surf_conf[stride_idx]
        else:
            s_xyz, s_nrm, s_conf = t_xyz, t_nrm, surf_conf

        if self.use_surface_normals and len(s_xyz) >= 8:
            sub_step = max(1, len(t_xyz) // 1200)
            d_patch = torch.cdist(s_xyz, t_xyz[::sub_step])
            # Weight local patch smoothing by flatness*opacity (rejects spherical depth-noise blobs on real sensors!)
            w_patch = (d_patch < 0.014).float() * surf_conf[::sub_step][None, :]
            n_patch = w_patch @ t_nrm[::sub_step]
            n_norm = torch.linalg.norm(n_patch, dim=-1, keepdim=True)
            s_nrm = torch.where(n_norm > 1e-4, n_patch / (n_norm + 1e-8), s_nrm)

        # ------------------------------------------------------------------
        # Stage 1: Vectorized Antipodal Contact-Pair Synthesis on GPU
        # ------------------------------------------------------------------
        diff = s_xyz[None, :, :] - s_xyz[:, None, :]  # (M, M, 3) vector i -> j
        dist = torch.linalg.norm(diff, dim=-1)        # (M, M)
        u_ij = diff / (dist[:, :, None] + 1e-8)       # closing axis from i to j

        # Valid parallel-jaw width + upper-triangle to avoid duplicate (i,j)/(j,i)
        tri = torch.triu(torch.ones((M, M), dtype=torch.bool, device=dev), diagonal=1)
        valid_w = tri & (dist >= self.min_width) & (dist <= self.max_width)

        if self.use_surface_normals:
            # Outward normals n_i should point along -u_ij (away from interior), n_j along +u_ij
            cos_i = (s_nrm[:, None, :] * (-u_ij)).sum(dim=-1)
            cos_j = (s_nrm[None, :, :] * (+u_ij)).sum(dim=-1)
            # Also reward parallel opposing surfaces (flatness alignment)
            antipodal = torch.minimum(cos_i, cos_j)
            pair_mask = valid_w & (antipodal >= 0.42)
        else:
            antipodal = torch.full((M, M), 0.5, dtype=torch.float32, device=dev)
            pair_mask = valid_w

        # Midpoint & score of antipodal pairs
        mid_all = 0.5 * (s_xyz[:, None, :] + s_xyz[None, :, :])
        pair_mask = pair_mask & (mid_all[:, :, 2] >= self.table_z + 0.007)

        cand_pos_l, cand_bino_l, cand_w_l, cand_anti_l = [], [], [], []
        if pair_mask.any():
            pi, pj = torch.where(pair_mask)
            p_mid = mid_all[pi, pj]
            p_u = u_ij[pi, pj]
            p_w = dist[pi, pj]
            p_anti = antipodal[pi, pj]
            p_conf = torch.sqrt(s_conf[pi] * s_conf[pj])
            # Prefer pairs centered on the object CoM (or keep broader spatial reach in part_diverse / dense adaptive clutter!)
            d_c = torch.linalg.norm(p_mid - com[None, :], dim=-1)
            com_w = 1.5 if part_diverse else (3.0 if self.adaptive_width else 10.0)
            pair_rank = 2.4 * p_anti + 1.0 * p_conf - com_w * d_c - 0.6 * (p_w / self.max_width)
            keep_n = min(300 if (part_diverse or self.adaptive_width) else 180, len(pair_rank))
            top_p = torch.topk(pair_rank, k=keep_n).indices
            cand_pos_l.append(p_mid[top_p])
            cand_bino_l.append(p_u[top_p])
            cand_w_l.append(p_w[top_p])
            cand_anti_l.append(p_anti[top_p])

        # Part-Diverse Radial Rim/Handle Sampler (captures thin mug handles, bowl rims, drill grips, tool shafts!)
        # CRITICAL: For tall hollow containers (mugs, bowls, pitchers), pinch the TOP RIM (z_max - 1.4 cm)
        # so the inner finger dips cleanly into the open cavity and the palm clears the rim with ZERO collision!
        if part_diverse:
            rel_xy = t_xyz[:, :2] - com[None, :2]
            rad_xy = torch.linalg.norm(rel_xy, dim=-1)
            az_xy = torch.atan2(rel_xy[:, 1], rel_xy[:, 0])
            rim_pos, rim_bino, rim_w, rim_anti = [], [], [], []
            for sec_az in np.linspace(-np.pi, np.pi, 12, endpoint=False):
                d_az = torch.abs(torch.atan2(torch.sin(az_xy - sec_az), torch.cos(az_xy - sec_az)))
                sec_m = d_az < (np.pi / 9.0)
                if int(sec_m.sum()) < 8:
                    continue
                s_pts = t_xyz[sec_m]
                s_rad = rad_xy[sec_m]
                r_th = float(torch.quantile(s_rad, 0.68).item())
                outer = s_pts[s_rad >= r_th]
                if len(outer) < 5:
                    continue
                oc = outer.mean(dim=0)
                oz_hi = float(torch.quantile(outer[:, 2], 0.94).item())
                oz_mid = float(torch.quantile(outer[:, 2], 0.55).item())
                u_rad = torch.tensor([float(np.cos(sec_az)), float(np.sin(sec_az)), 0.0], dtype=torch.float32, device=dev)
                u_tan = torch.tensor([-float(np.sin(sec_az)), float(np.cos(sec_az)), 0.0], dtype=torch.float32, device=dev)
                # Candidate A: Top-Rim Radial Pinch (for mugs, bowls, pitchers — pinches outer wall firmly from above!)
                proj_r = ((outer - oc[None, :]) * u_rad[None, :]).sum(dim=-1)
                w_rad = float(torch.quantile(proj_r, 0.95).item() - torch.quantile(proj_r, 0.05).item())
                if 0.003 <= w_rad <= 0.052:
                    # Center radially on the outer wall midpoint (92nd pct) and dip 2.3cm below rim so rubber pads grip firmly!
                    r_outer = float(torch.quantile(s_rad, 0.92).item())
                    xy_rim = com[:2] + r_outer * u_rad[:2]
                    z_rim = max(self.table_z + 0.014, oz_hi - 0.023) if obj_h > 0.045 else max(self.table_z + 0.011, oz_mid)
                    rim_pos.append(torch.tensor([float(xy_rim[0]), float(xy_rim[1]), z_rim], dtype=torch.float32, device=dev))
                    rim_bino.append(u_rad)
                    rim_w.append(max(w_rad, 0.010))
                    rim_anti.append(0.84)
                # Candidate B: Tangential Handle / Shaft Pinch (for mug handles, hammer/drill/scissors shafts!)
                proj_t = ((outer - oc[None, :]) * u_tan[None, :]).sum(dim=-1)
                w_tan = float(torch.quantile(proj_t, 0.95).item() - torch.quantile(proj_t, 0.05).item())
                if 0.003 <= w_tan <= self.max_width:
                    z_h = max(self.table_z + 0.012, min(oz_mid, oz_hi - 0.020)) if obj_h > 0.035 else max(self.table_z + 0.011, oz_mid)
                    rim_pos.append(torch.tensor([float(oc[0]), float(oc[1]), z_h], dtype=torch.float32, device=dev))
                    rim_bino.append(u_tan)
                    rim_w.append(max(w_tan, 0.010))
                    rim_anti.append(0.80)
            if rim_pos:
                cand_pos_l.append(torch.stack(rim_pos, dim=0))
                cand_bino_l.append(torch.stack(rim_bino, dim=0))
                cand_w_l.append(torch.tensor(rim_w, dtype=torch.float32, device=dev))
                cand_anti_l.append(torch.tensor(rim_anti, dtype=torch.float32, device=dev))

        # Multi-station horizontal-slice supplement (guarantees recall on ultra-flat/thin items;
        # in adaptive_width dense clutter, assign an honest neutral prior 0.50 so pad_anti evaluates all poses fairly!)
        if True:
            xy_c = t_xyz[:, :2] - com[None, :2]
            cov2 = (xy_c.T @ xy_c) / max(len(xy_c), 1)
            eigvals, eigvecs = torch.linalg.eigh(cov2)
            minor_axis = eigvecs[:, 0]
            major_axis = eigvecs[:, 1]
            proj_maj = (xy_c * major_axis[None, :]).sum(dim=-1)
            p_lo, p_hi = float(torch.quantile(proj_maj, 0.12).item()), float(torch.quantile(proj_maj, 0.88).item())
            stations = torch.linspace(p_lo, p_hi, 7, device=dev) if (p_hi - p_lo) > 0.025 else torch.tensor([0.0], device=dev)
            sup_pos, sup_bino, sup_w, sup_anti = [], [], [], []
            for st_val in stations:
                band = torch.abs(proj_maj - st_val) < 0.020
                if int(band.sum()) < 6:
                    continue
                b_pts = t_xyz[band]
                c_band = b_pts.mean(dim=0)
                for ang in (0.0, 0.35, -0.35, 1.5708):
                    ca, sa = float(np.cos(ang)), float(np.sin(ang))
                    ax_2 = torch.tensor([ca * float(minor_axis[0]) - sa * float(minor_axis[1]),
                                         sa * float(minor_axis[0]) + ca * float(minor_axis[1])], dtype=torch.float32, device=dev)
                    proj_ax = ((b_pts[:, :2] - c_band[None, :2]) * ax_2[None, :]).sum(dim=-1)
                    w_loc = float(torch.quantile(proj_ax, 0.96).item() - torch.quantile(proj_ax, 0.04).item())
                    if 0.004 <= w_loc <= self.max_width:
                        mid_ax = 0.5 * (float(torch.quantile(proj_ax, 0.96).item()) + float(torch.quantile(proj_ax, 0.04).item()))
                        xy_g = c_band[:2] + mid_ax * ax_2
                        z_fracs = (0.35, 0.58) if obj_h > 0.045 else (0.45, 0.62)
                        for zf in z_fracs:
                            z_g = max(self.table_z + 0.011, z_min_obj + zf * obj_h)
                            if obj_h > 0.045:
                                z_g = min(z_g, z_max_obj - 0.014)
                            p_g = torch.tensor([float(xy_g[0]), float(xy_g[1]), z_g], dtype=torch.float32, device=dev)
                            b_g = torch.tensor([float(ax_2[0]), float(ax_2[1]), 0.0], dtype=torch.float32, device=dev)
                            b_g = b_g / (torch.linalg.norm(b_g) + 1e-8)
                            sup_pos.append(p_g)
                            sup_bino.append(b_g)
                            sup_w.append(max(w_loc, 0.010))
                            sup_anti.append(0.50 if self.adaptive_width else (0.75 if self.use_surface_normals else 0.50))
            if sup_pos:
                cand_pos_l.append(torch.stack(sup_pos, dim=0))
                cand_bino_l.append(torch.stack(sup_bino, dim=0))
                cand_w_l.append(torch.tensor(sup_w, dtype=torch.float32, device=dev))
                cand_anti_l.append(torch.tensor(sup_anti, dtype=torch.float32, device=dev))

        if not cand_pos_l:
            return [], (time.time() - t0) * 1000.0

        base_pos = torch.cat(cand_pos_l, dim=0)    # (P, 3)
        base_bino = torch.cat(cand_bino_l, dim=0)  # (P, 3)
        base_w = torch.cat(cand_w_l, dim=0)        # (P,)
        base_anti = torch.cat(cand_anti_l, dim=0)  # (P,)
        P = len(base_pos)

        # ------------------------------------------------------------------
        # Stage 2: Expand Approach Angles in Plane Orthogonal to Closing Axis
        # ------------------------------------------------------------------
        # For each pair with closing axis y = base_bino, build reference downward vector z0 in y-perp plane
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).expand(P, 3)
        z0 = down - (down * base_bino).sum(dim=-1, keepdim=True) * base_bino
        z0_n = torch.linalg.norm(z0, dim=-1, keepdim=True)
        valid_z0 = z0_n[:, 0] > 0.25
        base_pos, base_bino, base_w, base_anti, z0, z0_n = (
            base_pos[valid_z0], base_bino[valid_z0], base_w[valid_z0],
            base_anti[valid_z0], z0[valid_z0], z0_n[valid_z0],
        )
        if len(base_pos) == 0:
            return [], (time.time() - t0) * 1000.0
        z0 = z0 / z0_n
        x0 = torch.linalg.cross(base_bino, z0, dim=-1)
        x0 = x0 / (torch.linalg.norm(x0, dim=-1, keepdim=True) + 1e-8)

        # Sample 7 tilt angles around downward z0: [0, ±18°, ±36°, ±52°]
        tilts = torch.tensor([0.0, -0.32, 0.32, -0.62, 0.62, -0.90, 0.90], dtype=torch.float32, device=dev)
        A = len(tilts)
        ct = torch.cos(tilts)[None, :, None]  # (1, A, 1)
        st = torch.sin(tilts)[None, :, None]
        app_all = (ct * z0[:, None, :] + st * x0[:, None, :]).reshape(-1, 3)      # (B, 3)
        bino_all = base_bino[:, None, :].expand(-1, A, -1).reshape(-1, 3)         # (B, 3)
        pos_all = base_pos[:, None, :].expand(-1, A, -1).reshape(-1, 3)           # (B, 3)
        w_all = base_w[:, None].expand(-1, A).reshape(-1)                         # (B,)
        anti_all = base_anti[:, None].expand(-1, A).reshape(-1)                   # (B,)

        # Keep approaches pointing sufficiently downward (avoid hitting table or awkward upward poses)
        keep_app = app_all[:, 2] <= -0.45
        app_all, bino_all, pos_all, w_all, anti_all = (
            app_all[keep_app], bino_all[keep_app], pos_all[keep_app], w_all[keep_app], anti_all[keep_app]
        )
        if len(pos_all) == 0:
            return [], (time.time() - t0) * 1000.0

        # Canonicalize Franka TCP frame (+X forward toward +X world to avoid wrist joint limits!)
        x_all = torch.linalg.cross(bino_all, app_all, dim=-1)
        x_all = x_all / (torch.linalg.norm(x_all, dim=-1, keepdim=True) + 1e-8)
        flip_s = torch.where(x_all[:, 0:1] < 0.0, -1.0, 1.0)
        x_all = x_all * flip_s
        bino_all = bino_all * flip_s
        bino_all = torch.linalg.cross(app_all, x_all, dim=-1)
        bino_all = bino_all / (torch.linalg.norm(bino_all, dim=-1, keepdim=True) + 1e-8)
        # Rotation matrices R_g: columns = [x_tcp, y_tcp, z_tcp] -> shape (B, 3, 3)
        R_g = torch.stack([x_all, bino_all, app_all], dim=-1)
        B = len(pos_all)

        # ------------------------------------------------------------------
        # Stage 3: Analytical Anisotropic Gaussian Ellipsoid-Gripper Collision SDF
        # ------------------------------------------------------------------
        # Filter non-table clutter Gaussians BEFORE subsampling so tabletop points never starve neighbor geometry!
        all_xyz_np = gs_map.xyz
        d_scene = np.linalg.norm(all_xyz_np - com.cpu().numpy()[None, :], axis=1)
        obs_m = (
            (gs_map.obj_ids != int(target_obj_id))
            & (gs_map.opacities >= self.min_opacity)
            & (d_scene < 0.28)
            & (all_xyz_np[:, 2] > self.table_z + 0.005)
        )
        obs_pts_np = all_xyz_np[obs_m]
        obs_op_np = gs_map.opacities[obs_m]
        obs_q_np = gs_map.rot_q[obs_m]
        obs_s_np = gs_map.scales[obs_m]
        if len(obs_pts_np) > 5500:
            idx_o = np.linspace(0, len(obs_pts_np) - 1, 5500, dtype=int)
            obs_pts_np, obs_op_np, obs_q_np, obs_s_np = obs_pts_np[idx_o], obs_op_np[idx_o], obs_q_np[idx_o], obs_s_np[idx_o]

        coll_pen = torch.zeros(B, dtype=torch.float32, device=dev)
        table_pen = torch.zeros(B, dtype=torch.float32, device=dev)

        # Exact fingertip-bottom world z clearance above table (Franka TCP pad bottom extends +0.010m along +Z_tcp)
        tip_z_l = (pos_all + 0.010 * app_all + 0.042 * bino_all)[:, 2]
        tip_z_r = (pos_all + 0.010 * app_all - 0.042 * bino_all)[:, 2]
        min_tip_z = torch.minimum(tip_z_l, tip_z_r)
        # Allow fingertips to graze down to table_z - 0.002m (matching planner table box top at -0.002m)
        table_pen = torch.clamp((self.table_z - 0.002) - min_tip_z, min=0.0) * 800.0

        # Also check palm housing z clearance above table
        palm_z = (pos_all - 0.055 * app_all)[:, 2]
        table_pen = table_pen + torch.clamp((self.table_z + 0.036) - palm_z, min=0.0) * 250.0

        # Adaptive vs fully-open Franka finger envelopes:
        #   - Fixed fully-open (ManiSkill3 Panda): |y| in [0.039, 0.062]
        #   - Adaptive pre-open (dense real-world clutter): |y| in [half_open, half_open + 0.016]
        if self.adaptive_width:
            open_inner_y = torch.clamp(0.5 * w_all + 0.008, min=0.012, max=0.040)[:, None]  # (B, 1)
            open_outer_y = open_inner_y + 0.016
        else:
            open_inner_y = torch.full((B, 1), 0.039, dtype=torch.float32, device=dev)
            open_outer_y = torch.full((B, 1), 0.062, dtype=torch.float32, device=dev)

        if self.use_ellipsoid_sdf and len(obs_pts_np) > 0:
            o_xyz = torch.tensor(obs_pts_np, dtype=torch.float32, device=dev)
            o_op = torch.tensor(obs_op_np, dtype=torch.float32, device=dev)
            o_R = _quat_wxyz_to_rotmat_torch(torch.tensor(obs_q_np, dtype=torch.float32, device=dev))
            o_s2 = torch.tensor(obs_s_np, dtype=torch.float32, device=dev) ** 2
            o_cov = (o_R * o_s2[:, None, :]) @ o_R.transpose(1, 2)

            sig = self.ellipsoid_sigma
            for b0 in range(0, B, 128):
                b1 = min(B, b0 + 128)
                Rg = R_g[b0:b1]
                pg = pos_all[b0:b1]
                oi_y = open_inner_y[b0:b1]
                oo_y = open_outer_y[b0:b1]
                rel = o_xyz[None, :, :] - pg[:, None, :]
                q = torch.einsum("cki,cij->ckj", rel, Rg)
                # Exact support-function ellipsoid radius along grasp axes [x, y, z]
                var_axes = torch.einsum("cia,kij,cja->cka", Rg, o_cov, Rg)
                rad = torch.clamp(sig * torch.sqrt(torch.clamp(var_axes, min=1e-10)), max=0.015)

                qx, qy, qz = q[:, :, 0], q[:, :, 1], q[:, :, 2]
                rx, ry, rz = rad[:, :, 0], rad[:, :, 1], rad[:, :, 2]
                non_table = (o_xyz[:, 2] > self.table_z + 0.008)[None, :]

                # 1) Open Left & Right Finger Bodies + Pre-Grasp Descent Sweep (z in [-0.145, +0.015])
                in_fx = torch.abs(qx) <= (0.014 + rx)
                in_fz = (qz >= -0.145 - rz) & (qz <= 0.015 + rz)
                in_f_open = in_fx & in_fz & (torch.abs(qy) >= (oi_y - ry)) & (torch.abs(qy) <= (oo_y + ry))

                # 2) Franka Palm / Hand Housing + Pre-Grasp Sweep (z in [-0.175, -0.042], |x| <= 0.036, |y| <= 0.106)
                in_palm = (
                    (qz >= -0.175 - rz) & (qz <= -0.042 + rz)
                    & (torch.abs(qx) <= 0.036 + rx)
                    & (torch.abs(qy) <= 0.106 + ry)
                )
                # 3) Clutter trapped INSIDE open jaw gap (would accidentally pinch/push neighbor!)
                in_jaw_clutter = (
                    (qz >= -0.040 - rz) & (qz <= 0.014 + rz)
                    & (torch.abs(qx) <= 0.014 + rx)
                    & (torch.abs(qy) <= (oi_y + ry))
                )

                hit_any = non_table & (in_f_open | in_palm | in_jaw_clutter)
                coll_pen[b0:b1] = (hit_any.float() * o_op[None, :]).sum(dim=-1)

        # ------------------------------------------------------------------
        # Stage 4: Unified Outermost Pad-Contact Force-Closure + True Cross-Section Width + Open-Finger Clearance
        # ------------------------------------------------------------------
        t_sub_idx = np.linspace(0, len(t_xyz) - 1, min(len(t_xyz), 1200), dtype=int)
        t_sub = t_xyz[t_sub_idx]
        t_sub_op = t_op[t_sub_idx]
        t_sub_nrm = t_nrm[t_sub_idx]
        t_sub_conf = surf_conf[t_sub_idx]
        t_sub_cov = None
        if self.use_ellipsoid_sdf:
            t_q_all = torch.tensor(gs_map.rot_q[mask_t], dtype=torch.float32, device=dev)[inlier][t_sub_idx]
            t_R_sub = _quat_wxyz_to_rotmat_torch(t_q_all)
            t_s2_sub = t_scl[t_sub_idx] ** 2
            t_sub_cov = (t_R_sub * t_s2_sub[:, None, :]) @ t_R_sub.transpose(1, 2)

        enclose_mass = torch.zeros(B, dtype=torch.float32, device=dev)
        self_finger_hit = torch.zeros(B, dtype=torch.float32, device=dev)
        self_palm_hit = torch.zeros(B, dtype=torch.float32, device=dev)
        sym_balance = torch.zeros(B, dtype=torch.float32, device=dev)
        pad_anti = torch.zeros(B, dtype=torch.float32, device=dev)
        eff_w = w_all.clone()

        for b0 in range(0, B, 128):
            b1 = min(B, b0 + 128)
            Rg = R_g[b0:b1]          # (C, 3, 3), cols = [x_tcp, y_tcp, z_tcp]
            pg = pos_all[b0:b1]
            rel_t = t_sub[None, :, :] - pg[:, None, :]
            qt = torch.einsum("cki,cij->ckj", rel_t, Rg)
            qtx, qty, qtz = qt[:, :, 0], qt[:, :, 1], qt[:, :, 2]

            # 1) Target Gaussians strictly pinched between the TRUE Franka rubber finger-pad zone (qtz in [-0.014, +0.009])
            pinched = (
                (torch.abs(qtx) <= 0.014)
                & (torch.abs(qty) <= 0.037)
                & (qtz >= -0.014) & (qtz <= 0.009)
            )
            pinch_w = pinched.float() * t_sub_op[None, :]
            enclose_mass[b0:b1] = pinch_w.sum(dim=-1)
            mean_y = (pinch_w * qty).sum(dim=-1) / (enclose_mass[b0:b1] + 1e-5)
            sym_balance[b0:b1] = torch.abs(mean_y)

            # Compute true object cross-section width inside finger corridor so adaptive opening never self-collides!
            y_for_min = torch.where(pinched, qty, torch.full_like(qty, 1e3))
            y_for_max = torch.where(pinched, qty, torch.full_like(qty, -1e3))
            y_lo = y_for_min.min(dim=-1, keepdim=True).values
            y_hi = y_for_max.max(dim=-1, keepdim=True).values
            span_y = torch.clamp(y_hi[:, 0] - y_lo[:, 0], min=0.0, max=0.08)
            if self.adaptive_width:
                # Tight finger corridor width (pad zone [-0.025, +0.012]) so flat objects don't over-widen into clutter
                in_corr = (torch.abs(qtx) <= 0.013) & (torch.abs(qty) <= 0.040) & (qtz >= -0.025) & (qtz <= 0.012)
                yc_lo = torch.where(in_corr, qty, torch.full_like(qty, 1e3)).min(dim=-1).values
                yc_hi = torch.where(in_corr, qty, torch.full_like(qty, -1e3)).max(dim=-1).values
                corr_span = torch.where(in_corr.any(dim=-1), torch.clamp(yc_hi - yc_lo, min=0.008, max=0.074), w_all[b0:b1])
                eff_w[b0:b1] = torch.maximum(w_all[b0:b1], corr_span)

            # 2) Unified Outermost Pad-Contact Analytic Force-Closure Score (flatness-confidence-weighted)
            if self.use_surface_normals:
                ny_loc = torch.einsum("kj,cj->ck", t_sub_nrm, Rg[:, :, 1])
                span_ok = span_y >= 0.008
                left_mask = pinched & (qty <= (y_lo + 0.009))
                right_mask = pinched & (qty >= (y_hi - 0.009))
                has_both = span_ok & (left_mask.sum(dim=-1) >= 2) & (right_mask.sum(dim=-1) >= 2)
                if self.adaptive_width:
                    # Flatness-confidence-weighted patch normal average (eliminates extreme-value noise bias on real sensors!)
                    wl = left_mask.float() * t_sub_conf[None, :]
                    wr = right_mask.float() * t_sub_conf[None, :]
                    wl_wall = wl * ((-ny_loc) > 0.25).float()
                    wr_wall = wr * ((+ny_loc) > 0.25).float()
                    wl_use = torch.where(wl_wall.sum(dim=-1, keepdim=True) > 0.5, wl_wall, wl)
                    wr_use = torch.where(wr_wall.sum(dim=-1, keepdim=True) > 0.5, wr_wall, wr)
                    c_left = (wl_use * (-ny_loc)).sum(dim=-1) / (wl_use.sum(dim=-1) + 1e-6)
                    c_right = (wr_use * (+ny_loc)).sum(dim=-1) / (wr_use.sum(dim=-1) + 1e-6)
                else:
                    l_align = torch.where(left_mask, -ny_loc, torch.full_like(ny_loc, -1.0))
                    r_align = torch.where(right_mask, +ny_loc, torch.full_like(ny_loc, -1.0))
                    c_left = torch.topk(l_align, k=min(4, l_align.shape[1]), dim=-1).values.mean(dim=-1)
                    c_right = torch.topk(r_align, k=min(4, r_align.shape[1]), dim=-1).values.mean(dim=-1)
                pad_anti[b0:b1] = torch.where(has_both, torch.clamp(torch.minimum(c_left, c_right), 0.0, 1.0), torch.zeros_like(c_left))

            # 3) Target colliding into open solid finger bodies & palm (using target anisotropic ellipsoid radii!)
            if t_sub_cov is not None and self.adaptive_width:
                t_var = torch.einsum("cia,kij,cja->cka", Rg, t_sub_cov, Rg)
                t_rad_p = torch.clamp(self.ellipsoid_sigma * torch.sqrt(torch.clamp(t_var, min=1e-10)), max=0.012)
                p_self = (
                    (qtz >= -0.105 - t_rad_p[:, :, 2]) & (qtz <= -0.046 + t_rad_p[:, :, 2])
                    & (torch.abs(qtx) <= 0.030 + t_rad_p[:, :, 0])
                    & (torch.abs(qty) <= 0.060 + t_rad_p[:, :, 1])
                )
            else:
                if not self.adaptive_width:
                    oi_self = open_inner_y[b0:b1] + 0.0005
                    oo_self = open_outer_y[b0:b1] + 0.002
                    f_self = (
                        (torch.abs(qtx) <= 0.013)
                        & (qtz >= -0.105) & (qtz <= 0.010)
                        & (torch.abs(qty) >= oi_self) & (torch.abs(qty) <= oo_self)
                    )
                    self_finger_hit[b0:b1] = (f_self.float() * t_sub_op[None, :]).sum(dim=-1)
                p_self = (
                    (qtz >= -0.110) & (qtz <= -0.042)
                    & (torch.abs(qtx) <= 0.032)
                    & (torch.abs(qty) <= 0.098)
                )
            self_palm_hit[b0:b1] = (p_self.float() * t_sub_op[None, :]).sum(dim=-1)

        # In adaptive-width dense-clutter mode: sweep 4 candidate jaw openings in [tight_half, 3.9cm]
        # using both clutter & target anisotropic ellipsoid SDFs to minimize collisions with zero manual heuristics!
        out_width = torch.clamp(eff_w + 0.016, 0.02, 0.08)
        if self.adaptive_width:
            tight_half = torch.clamp(0.5 * eff_w + 0.010, min=0.014, max=0.039)
            cand_halves = [
                tight_half,
                torch.clamp(tight_half + 0.006, max=0.039),
                torch.clamp(tight_half + 0.014, max=0.039),
                torch.full_like(tight_half, 0.039),
            ]
            K_w = len(cand_halves)
            coll_w_arr = torch.zeros((K_w, B), dtype=torch.float32, device=dev)
            self_w_arr = torch.zeros((K_w, B), dtype=torch.float32, device=dev)
            for b0 in range(0, B, 128):
                b1 = min(B, b0 + 128)
                Rg = R_g[b0:b1]
                pg = pos_all[b0:b1]
                rel_t = t_sub[None, :, :] - pg[:, None, :]
                qt = torch.einsum("cki,cij->ckj", rel_t, Rg)
                qtx, qty, qtz = qt[:, :, 0], qt[:, :, 1], qt[:, :, 2]
                if t_sub_cov is not None:
                    t_var = torch.einsum("cia,kij,cja->cka", Rg, t_sub_cov, Rg)
                    t_rad = torch.clamp(1.25 * torch.sqrt(torch.clamp(t_var, min=1e-10)), max=0.008)
                    trx, try_, trz = t_rad[:, :, 0], t_rad[:, :, 1], t_rad[:, :, 2]
                else:
                    trx = try_ = trz = 0.0
                for ki, ch in enumerate(cand_halves):
                    oi = ch[b0:b1, None]
                    oo = oi + 0.013
                    fs = (
                        (torch.abs(qtx) <= (0.011 + trx))
                        & (qtz >= -0.054 - trz) & (qtz <= 0.011 + trz)
                        & (torch.abs(qty) >= (oi - try_)) & (torch.abs(qty) <= (oo + try_))
                    )
                    self_w_arr[ki, b0:b1] = (fs.float() * t_sub_op[None, :]).sum(dim=-1)

                if self.use_ellipsoid_sdf and len(obs_pts_np) > 0:
                    rel = o_xyz[None, :, :] - pg[:, None, :]
                    q = torch.einsum("cki,cij->ckj", rel, Rg)
                    var_axes = torch.einsum("cia,kij,cja->cka", Rg, o_cov, Rg)
                    rad = torch.clamp(sig * torch.sqrt(torch.clamp(var_axes, min=1e-10)), max=0.015)
                    qx, qy, qz = q[:, :, 0], q[:, :, 1], q[:, :, 2]
                    rx, ry, rz = rad[:, :, 0], rad[:, :, 1], rad[:, :, 2]
                    non_table = (o_xyz[:, 2] > self.table_z + 0.005)[None, :]
                    for ki, ch in enumerate(cand_halves):
                        oi = ch[b0:b1, None]
                        oo = oi + 0.014
                        in_f = (torch.abs(qx) <= (0.012 + rx)) & (qz >= -0.056 - rz) & (qz <= 0.013 + rz) & (torch.abs(qy) >= (oi - ry)) & (torch.abs(qy) <= (oo + ry))
                        in_p = (qz >= -0.098 - rz) & (qz <= -0.050 + rz) & (torch.abs(qx) <= 0.027 + rx) & (torch.abs(qy) <= torch.maximum(oo + 0.004, torch.full_like(oo, 0.052)) + ry)
                        in_j = (qz >= -0.032 - rz) & (qz <= 0.011 + rz) & (torch.abs(qx) <= 0.012 + rx) & (torch.abs(qy) <= (oi + ry))
                        coll_w_arr[ki, b0:b1] = (non_table & (in_f | in_p | in_j)).float().mul(o_op[None, :]).sum(dim=-1)

            margin_bonus = torch.linspace(0.0, -0.25, K_w, device=dev)[:, None]
            best_ki = torch.argmin(coll_w_arr + 1.5 * self_w_arr + margin_bonus, dim=0)
            b_idx = torch.arange(B, device=dev)
            coll_pen = coll_w_arr[best_ki, b_idx]
            self_finger_hit = self_w_arr[best_ki, b_idx]
            chosen_half = torch.stack(cand_halves, dim=0)[best_ki, b_idx]
            out_width = torch.clamp(2.0 * chosen_half, 0.024, 0.080)
            # Re-evaluate true adaptive fingertip table clearance at chosen_half
            tip_z_l = (pos_all + 0.010 * app_all + chosen_half[:, None] * bino_all)[:, 2]
            tip_z_r = (pos_all + 0.010 * app_all - chosen_half[:, None] * bino_all)[:, 2]
            table_pen = torch.clamp((self.table_z - 0.002) - torch.minimum(tip_z_l, tip_z_r), min=0.0) * 800.0
            table_pen = table_pen + torch.clamp((self.table_z + 0.032) - palm_z, min=0.0) * 250.0

        enclose_sat = torch.clamp(enclose_mass / 18.0, 0.0, 1.0)
        d_com_xy = torch.linalg.norm(pos_all[:, :2] - com[None, :2], dim=-1)
        d_com_z = torch.abs(pos_all[:, 2] - com[2])
        rob_xy = torch.tensor(robot_base_xy, dtype=torch.float32, device=dev)
        from_rob = pos_all[:, :2] - rob_xy[None, :]
        from_rob = from_rob / (torch.linalg.norm(from_rob, dim=-1, keepdim=True) + 1e-8)
        reach_align = (app_all[:, :2] * from_rob).sum(dim=-1)

        if self.adaptive_width:
            is_coll_free = (coll_pen < 0.8) & (self_finger_hit < 0.6) & (self_palm_hit < 0.6) & (table_pen < 0.5)
        else:
            is_coll_free = (coll_pen < 4.5) & (self_finger_hit < 2.5) & (self_palm_hit < 2.5) & (table_pen < 0.5)
        com_xy_w = 2.0 if part_diverse else (5.0 if self.adaptive_width else 16.0)
        com_z_w = 1.5 if part_diverse else (6.0 if self.adaptive_width else 12.0)
        coll_w = 5.5 if self.adaptive_width else 3.4
        cf_bonus = 22.0 if self.adaptive_width else 10.0
        anti_w = (6.5 * pad_anti + 1.5 * anti_all) if self.adaptive_width else (2.6 * pad_anti + 1.2 * anti_all)
        anti_term = anti_w if self.use_surface_normals else torch.zeros_like(pad_anti)
        coll_lin = (0.25 * coll_pen) if self.adaptive_width else 0.0
        total_score = (
            anti_term
            + 3.6 * enclose_sat
            + 2.8 * (-app_all[:, 2])
            + 0.30 * reach_align
            - com_xy_w * d_com_xy
            - com_z_w * d_com_z
            - 20.0 * sym_balance
            - coll_w * torch.log1p(coll_pen)
            - coll_lin
            - 4.5 * torch.log1p(self_finger_hit)
            - 4.0 * torch.log1p(self_palm_hit)
            - table_pen
            + cf_bonus * is_coll_free.float()
        )
        total_score = torch.where(enclose_mass > 1.5, total_score, total_score - 30.0)
        if part_diverse and obj_h <= 0.065:
            # Low-profile functional tools (hammer, scissors, drill, fork) require near-vertical approach for reliable IK
            total_score = total_score + 6.0 * (-app_all[:, 2]) - torch.where((-app_all[:, 2]) < 0.88, 12.0, 0.0)

        order = torch.argsort(total_score, descending=True).cpu().numpy()
        pos_np = pos_all.cpu().numpy()
        app_np = app_all.cpu().numpy()
        bino_np = bino_all.cpu().numpy()
        x_np = x_all.cpu().numpy()
        w_np = out_width.cpu().numpy()
        sc_np = total_score.cpu().numpy()
        cf_np = is_coll_free.cpu().numpy()
        coll_np = coll_pen.cpu().numpy()
        anti_np = anti_all.cpu().numpy()
        enc_np = enclose_mass.cpu().numpy()

        diverse: List[GraspCandidate] = []
        method_name = "gaussian_native" if (self.use_surface_normals and self.use_ellipsoid_sdf) else "gaussian_ablation"
        min_sep = 0.042 if part_diverse else 0.018
        for idx in order:
            p_i = pos_np[idx].astype(np.float64)
            a_i = app_np[idx].astype(np.float64)
            if part_diverse:
                # Strictly separate candidate grasp locations so VLM Critic sees distinct parts (handle, rim, body)!
                is_far = all(np.linalg.norm(p_i - d.position) >= min_sep for d in diverse)
            else:
                is_far = all(np.linalg.norm(p_i - d.position) > min_sep or float(np.dot(a_i, d.approach)) < 0.92 for d in diverse)
            if is_far:
                diverse.append(
                    GraspCandidate(
                        position=p_i,
                        approach=a_i,
                        binormal=bino_np[idx].astype(np.float64),
                        axis=x_np[idx].astype(np.float64),
                        width=float(np.clip(w_np[idx], 0.02, 0.08)),
                        score=float(sc_np[idx]),
                        geom_score=float(sc_np[idx]),
                        collision_free=bool(cf_np[idx]),
                        method=method_name,
                        meta={
                            "antipodal": float(anti_np[idx]),
                            "coll_pen": float(coll_np[idx]),
                            "enclose_mass": float(enc_np[idx]),
                            "raw_width_m": float(w_np[idx]),
                        },
                    )
                )
            if len(diverse) >= top_k:
                break

        return diverse, (time.time() - t0) * 1000.0
