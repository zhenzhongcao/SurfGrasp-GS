"""Counterfactual 3DGS & Point-Cloud Multi-View Renderer for Grasp/Place Verification.

Core Innovation #2 visual engine:
  - Implants an exact-scale virtual Franka Panda gripper (or placed ObjectSplatState) directly into
    the live SurfInst-GS scene and renders close-up unobstructed virtual views at ~2.5 ms/view!
  - Also includes a strictly matched Point-Cloud Z-Buffer Renderer ('pointcloud' mode) for the
    controlled ablation: Point-Cloud Critic vs. 3DGS Counterfactual Critic.
"""
import atexit
import json
import os
import struct
import subprocess
import tempfile
import time
from typing import List, Tuple
import cv2
import numpy as np

from grasp.pose_types import GraspCandidate, PlaceCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap

GSICP_PY = os.environ.get("GSICP_PY", "/home/czl/miniconda3/envs/gsicpslam/bin/python")
CF_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cf_render_worker.py")


def _sample_box_surface(center, half_ext, step: float = 0.0045):
    """Sample clean surface points on the 6 faces of an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = half_ext
    xs = np.linspace(cx - hx, cx + hx, max(2, int(round(2 * hx / step)) + 1))
    ys = np.linspace(cy - hy, cy + hy, max(2, int(round(2 * hy / step)) + 1))
    zs = np.linspace(cz - hz, cz + hz, max(2, int(round(2 * hz / step)) + 1))
    pts = []
    for sgn in (-1.0, 1.0):
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        pts.append(np.stack([np.full_like(yy, cx + sgn * hx), yy, zz], axis=-1).reshape(-1, 3))
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        pts.append(np.stack([xx, np.full_like(xx, cy + sgn * hy), zz], axis=-1).reshape(-1, 3))
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        pts.append(np.stack([xx, yy, np.full_like(xx, cz + sgn * hz)], axis=-1).reshape(-1, 3))
    return np.concatenate(pts, axis=0).astype(np.float32)


def make_franka_gripper_gaussians(open_half_width: float = 0.042):
    """Create crisp, high-contrast virtual Franka Panda gripper Gaussians in TCP local frame.

    Color coding for VLM clarity:
      - Bright cyan/emerald finger pads (clearly marks exact contact surfaces!)
      - Crisp slate-white palm & wrist housing (clearly reveals collisions!)
      - Bright gold TCP target marker bar between pads
    """
    pts_l, rgb_l, sc_l = [], [], []

    # 1) Palm housing: z in [-0.095, -0.042], |x| <= 0.024, |y| <= 0.095
    p_palm = _sample_box_surface((0.0, 0.0, -0.068), (0.022, 0.092, 0.024), step=0.0065)
    pts_l.append(p_palm)
    rgb_l.append(np.tile(np.array([[0.86, 0.89, 0.94]], dtype=np.float32), (len(p_palm), 1)))
    sc_l.append(np.full(len(p_palm), 0.0038, dtype=np.float32))

    # 2) Wrist cylinder stem: z in [-0.135, -0.095]
    p_wrist = _sample_box_surface((0.0, 0.0, -0.115), (0.024, 0.024, 0.020), step=0.007)
    pts_l.append(p_wrist)
    rgb_l.append(np.tile(np.array([[0.42, 0.47, 0.56]], dtype=np.float32), (len(p_wrist), 1)))
    sc_l.append(np.full(len(p_wrist), 0.0040, dtype=np.float32))

    # 3) Left & Right Fingers (vibrant cyan/teal so VLM sees finger-to-part contact unmistakably!)
    for sgn in (-1.0, 1.0):
        # Upper finger bracket
        p_fb = _sample_box_surface((0.0, sgn * (open_half_width + 0.008), -0.028), (0.009, 0.007, 0.016), step=0.0042)
        pts_l.append(p_fb)
        rgb_l.append(np.tile(np.array([[0.12, 0.82, 0.92]], dtype=np.float32), (len(p_fb), 1)))
        sc_l.append(np.full(len(p_fb), 0.0026, dtype=np.float32))
        # Lower finger contact pad (z in [-0.014, +0.014] — bright neon emerald!)
        p_pad = _sample_box_surface((0.0, sgn * (open_half_width + 0.005), 0.000), (0.009, 0.0045, 0.013), step=0.0036)
        pts_l.append(p_pad)
        rgb_l.append(np.tile(np.array([[0.05, 0.96, 0.48]], dtype=np.float32), (len(p_pad), 1)))
        sc_l.append(np.full(len(p_pad), 0.0022, dtype=np.float32))

    xyz = np.concatenate(pts_l, axis=0)
    rgb = np.concatenate(rgb_l, axis=0)
    sc = np.concatenate(sc_l, axis=0)
    op = np.full((len(xyz), 1), 0.97, dtype=np.float32)
    cov3 = np.zeros((len(xyz), 3, 3), dtype=np.float32)
    cov3[:, 0, 0] = sc * sc
    cov3[:, 1, 1] = sc * sc
    cov3[:, 2, 2] = sc * sc
    return xyz, rgb, op, cov3


def _look_at_w2c(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV 4x4 world-to-camera matrix (+X right, +Y down, +Z forward)."""
    fwd = target - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_hint))) > 0.96:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right /= (np.linalg.norm(right) + 1e-9)
    cam_down = np.cross(fwd, right)
    cam_down /= (np.linalg.norm(cam_down) + 1e-9)
    R = np.stack([right, cam_down, fwd], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -(R @ eye)
    return w2c


def compute_grasp_closeup_views(cand: GraspCandidate, dist: float = 0.34) -> List[np.ndarray]:
    """Compute 2 complementary unobstructed close-up OpenCV w2c views inspecting a candidate grasp."""
    T = cand.as_tcp_matrix()
    p = T[:3, 3]
    x_ax = T[:3, 0]
    v1_dir = x_ax.copy(); v1_dir[2] = 0.0
    if np.linalg.norm(v1_dir) < 0.2:
        v1_dir = np.array([1.0, 0.0, 0.0])
    v1_dir /= (np.linalg.norm(v1_dir) + 1e-9)
    if v1_dir[0] < -0.2:
        v1_dir = -v1_dir
    v2_dir = 0.45 * v1_dir + 0.89 * np.array([-v1_dir[1], v1_dir[0], 0.0])
    v2_dir /= (np.linalg.norm(v2_dir) + 1e-9)

    # View 1: Low front-3/4 pad view (unobstructed view of finger pads + target part/handle!)
    eye1 = p + dist * (0.90 * v1_dir + np.array([0.0, 0.0, 0.44]))
    eye1[2] = max(eye1[2], 0.13)
    # View 2: Elevated orthogonal 3/4 view (clearly reveals palm/wrist & surrounding clutter!)
    eye2 = p + (dist * 1.10) * (0.76 * v2_dir + np.array([0.0, 0.0, 0.65]))
    eye2[2] = max(eye2[2], 0.18)
    look = p + np.array([0.0, 0.0, -0.015])
    return [_look_at_w2c(eye1, look), _look_at_w2c(eye2, look)]


def _render_pointcloud_view(
    xyz: np.ndarray, rgb: np.ndarray, w2c: np.ndarray, W: int, H: int, fx: float, fy: float, pt_rad: int = 1
) -> np.ndarray:
    """Controlled ablation baseline: sparse point-cloud Z-buffered projection (no 3DGS splatting)."""
    R, t = w2c[:3, :3], w2c[:3, 3]
    pc = xyz @ R.T + t[None, :]
    z = pc[:, 2]
    m = z > 0.04
    if not np.any(m):
        return np.full((H, W, 3), 22, dtype=np.uint8)
    pc, z, col = pc[m], z[m], rgb[m]
    u = np.round(fx * pc[:, 0] / z + 0.5 * W).astype(np.int32)
    v = np.round(fy * pc[:, 1] / z + 0.5 * H).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, col = u[inb], v[inb], z[inb], (np.clip(col[inb], 0.0, 1.0) * 255.0).astype(np.uint8)
    # Painter's algorithm (far -> near)
    order = np.argsort(-z)
    img = np.full((H, W, 3), 22, dtype=np.uint8)
    u, v, col = u[order], v[order], col[order]
    if pt_rad <= 0:
        img[v, u] = col
    else:
        for dy in range(-pt_rad, pt_rad + 1):
            vv = np.clip(v + dy, 0, H - 1)
            for dx in range(-pt_rad, pt_rad + 1):
                uu = np.clip(u + dx, 0, W - 1)
                img[vv, uu] = col
    return img


class CounterfactualRenderer:
    """High-speed resident 3DGS Counterfactual Renderer (with matched point-cloud ablation mode)."""

    def __init__(self, width: int = 320, height: int = 240, fov_deg: float = 48.0):
        self.W = int(width)
        self.H = int(height)
        self.fx = float(0.5 * self.W / np.tan(np.deg2rad(fov_deg * 0.5)))
        self.fy = self.fx
        self._proc = None
        self._grip_xyz, self._grip_rgb, self._grip_op, self._grip_cov3 = make_franka_gripper_gaussians()
        self._loaded_map: SurfaceGSMap = None
        atexit.register(self.close)

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("CF render worker closed")
            buf.extend(chunk)
        return bytes(buf)

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [GSICP_PY, CF_WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        rdy = self._read_exact(4)
        assert rdy == b"RDY!", f"Unexpected CF worker handshake: {rdy!r}"
        # Upload gripper Gaussians once
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            gpath = tf.name
        try:
            np.savez(gpath, xyz=self._grip_xyz, rgb=self._grip_rgb, op=self._grip_op, cov3=self._grip_cov3)
            pb = gpath.encode("utf-8")
            self._proc.stdin.write(b"GRIP" + struct.pack("<I", len(pb)) + pb)
            self._proc.stdin.flush()
            assert self._read_exact(4) == b"OKOK"
        finally:
            if os.path.exists(gpath):
                os.remove(gpath)

    def sync_scene(self, gs_map: SurfaceGSMap):
        self._loaded_map = gs_map
        self._ensure_started()
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            spath = tf.name
        try:
            np.savez(
                spath,
                xyz=gs_map.xyz, rgb=gs_map.rgb, opacities=gs_map.opacities,
                rot_q=gs_map.rot_q, scales=gs_map.scales, obj_ids=gs_map.obj_ids,
            )
            pb = spath.encode("utf-8")
            self._proc.stdin.write(b"LOAD" + struct.pack("<I", len(pb)) + pb)
            self._proc.stdin.flush()
            assert self._read_exact(4) == b"OKOK"
        finally:
            if os.path.exists(spath):
                os.remove(spath)

    def render_grasp_candidates(
        self,
        gs_map: SurfaceGSMap,
        candidates: List[GraspCandidate],
        render_mode: str = "3dgs",
        views_per_cand: int = 2,
    ) -> Tuple[List[List[np.ndarray]], float]:
        """Render close-up counterfactual views for all candidate grasps.

        Returns:
          (frames_per_cand, elapsed_ms) where frames_per_cand[k] is a list of uint8 RGB images.
        """
        t0 = time.time()
        if not candidates:
            return [], 0.0

        if render_mode == "pointcloud":
            # Controlled ablation: project raw point cloud centers + gripper points (no 3DGS rasterization)
            keep = gs_map.opacities > 0.25
            s_xyz = gs_map.xyz[keep]
            s_rgb = gs_map.rgb[keep]
            # Simulate standard point-cloud sparsity (~18k points)
            if len(s_xyz) > 18000:
                idx = np.linspace(0, len(s_xyz) - 1, 18000, dtype=int)
                s_xyz, s_rgb = s_xyz[idx], s_rgb[idx]
            out = []
            for cand in candidates:
                T = cand.as_tcp_matrix()
                gx = (self._grip_xyz @ T[:3, :3].T + T[:3, 3][None, :]).astype(np.float32)
                xyz_all = np.concatenate([s_xyz, gx], axis=0)
                rgb_all = np.concatenate([s_rgb, self._grip_rgb], axis=0)
                w2cs = compute_grasp_closeup_views(cand)[:views_per_cand]
                out.append([_render_pointcloud_view(xyz_all, rgb_all, w2c, self.W, self.H, self.fx, self.fy, pt_rad=0) for w2c in w2cs])
            return out, (time.time() - t0) * 1000.0

        if self._loaded_map is not gs_map:
            self.sync_scene(gs_map)

        items = []
        for cand in candidates:
            w2cs = compute_grasp_closeup_views(cand)[:views_per_cand]
            items.append({
                "T_tcp": cand.as_tcp_matrix().tolist(),
                "w2c_list": [w.tolist() for w in w2cs],
            })
        req_b = json.dumps({"W": self.W, "H": self.H, "fx": self.fx, "fy": self.fy, "mode": "grasp", "items": items}).encode("utf-8")
        self._proc.stdin.write(b"REND" + struct.pack("<I", len(req_b)) + req_b)
        self._proc.stdin.flush()
        assert self._read_exact(4) == b"IMGS"
        nbytes = struct.unpack("<I", self._read_exact(4))[0]
        raw = self._read_exact(nbytes)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(len(candidates), views_per_cand, self.H, self.W, 3).copy()
        return [[arr[k, v] for v in range(views_per_cand)] for k in range(len(candidates))], (time.time() - t0) * 1000.0

    def render_place_candidates(
        self,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        orig_com: np.ndarray,
        place_candidates: List[PlaceCandidate],
        render_mode: str = "3dgs",
        views_per_cand: int = 2,
    ) -> Tuple[List[List[np.ndarray]], float]:
        """Render 2 complementary counterfactual post-placement close-ups (oblique + top-down) per candidate."""
        t0 = time.time()
        if not place_candidates:
            return [], 0.0

        def _rel_T(pc: PlaceCandidate) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = pc.rotmat
            T[:3, 3] = pc.position - pc.rotmat @ orig_com
            return T

        def _place_w2cs(pc: PlaceCandidate) -> List[np.ndarray]:
            # View 1: Oblique side close-up (verifies upright flush contact on wooden table)
            eye1 = pc.position + np.array([0.23, 0.19, 0.17])
            # View 2: High overhead view (verifies clean XY footprint clearance from all surrounding clutter!)
            eye2 = pc.position + np.array([0.05, 0.02, 0.36])
            return [_look_at_w2c(eye1, pc.position), _look_at_w2c(eye2, pc.position)][:views_per_cand]

        if render_mode == "pointcloud":
            keep = gs_map.opacities > 0.25
            s_xyz, s_rgb, s_oid = gs_map.xyz[keep], gs_map.rgb[keep], gs_map.obj_ids[keep]
            m_obj = s_oid == int(target_obj_id)
            m_bg = ~m_obj
            out = []
            for pc in place_candidates:
                T_r = _rel_T(pc)
                ox = (s_xyz[m_obj] @ T_r[:3, :3].T + T_r[:3, 3][None, :]).astype(np.float32)
                xyz_all = np.concatenate([s_xyz[m_bg], ox], axis=0)
                rgb_all = np.concatenate([s_rgb[m_bg], s_rgb[m_obj]], axis=0)
                w2cs = _place_w2cs(pc)
                out.append([_render_pointcloud_view(xyz_all, rgb_all, w2c, self.W, self.H, self.fx, self.fy, pt_rad=0) for w2c in w2cs])
            return out, (time.time() - t0) * 1000.0

        if self._loaded_map is not gs_map:
            self.sync_scene(gs_map)

        items = []
        for pc in place_candidates:
            w2cs = _place_w2cs(pc)
            items.append({
                "move_oid": int(target_obj_id),
                "T_rel": _rel_T(pc).tolist(),
                "w2c_list": [w.tolist() for w in w2cs],
            })
        req_b = json.dumps({"W": self.W, "H": self.H, "fx": self.fx, "fy": self.fy, "mode": "place", "items": items}).encode("utf-8")
        self._proc.stdin.write(b"REND" + struct.pack("<I", len(req_b)) + req_b)
        self._proc.stdin.flush()
        assert self._read_exact(4) == b"IMGS"
        nbytes = struct.unpack("<I", self._read_exact(4))[0]
        raw = self._read_exact(nbytes)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(len(place_candidates), views_per_cand, self.H, self.W, 3).copy()
        return [[arr[k, v] for v in range(views_per_cand)] for k in range(len(place_candidates))], (time.time() - t0) * 1000.0

    def compose_candidate_grid(
        self,
        frames_per_cand: List[List[np.ndarray]],
        title: str = "Counterfactual Grasp Candidates",
    ) -> np.ndarray:
        """Pack K candidates (each 1 or 2 close-up views side-by-side) into a crisp numbered grid for VLM Critic."""
        K = len(frames_per_cand)
        cards = []
        for k, vlist in enumerate(frames_per_cand):
            strip = np.hstack(vlist) if len(vlist) > 1 else vlist[0].copy()
            # Add high-contrast candidate badge "#1", "#2", ...
            cv2.rectangle(strip, (6, 6), (92, 42), (15, 23, 42), -1)
            cv2.rectangle(strip, (6, 6), (92, 42), (56, 189, 248), 2)
            cv2.putText(strip, f"#{k + 1}", (22, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (250, 204, 21), 2, cv2.LINE_AA)
            # Subtle white border between cards
            card = cv2.copyMakeBorder(strip, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(240, 244, 248))
            cards.append(card)

        cols = 2 if K > 2 else K
        rows_n = (K + cols - 1) // cols
        ch, cw = cards[0].shape[:2]
        grid_rows = []
        for r in range(rows_n):
            row_cards = []
            for c in range(cols):
                idx = r * cols + c
                row_cards.append(cards[idx] if idx < K else np.full((ch, cw, 3), 24, dtype=np.uint8))
            grid_rows.append(np.hstack(row_cards))
        body = np.vstack(grid_rows)
        hdr = np.full((34, body.shape[1], 3), 15, dtype=np.uint8)
        cv2.putText(hdr, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (241, 245, 249), 2, cv2.LINE_AA)
        return np.vstack([hdr, body])

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.write(b"QUIT")
                self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
        self._proc = None
