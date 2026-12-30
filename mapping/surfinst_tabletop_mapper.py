"""Host-side Surface-Aligned Tabletop 3DGS Mapper wrapping the gsicpslam CUDA worker."""
from dataclasses import dataclass
import os
import subprocess
import tempfile
import numpy as np

GSICP_PY = os.environ.get("GSICP_PY", "/home/czl/miniconda3/envs/gsicpslam/bin/python")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tabletop_gs_worker.py")


@dataclass
class SurfaceGSMap:
    """Surface-aligned 3DGS tabletop scene with analytic normals v_min and instance IDs."""
    xyz: np.ndarray        # (N, 3) world centers [m]
    rot_q: np.ndarray      # (N, 4) wxyz unit quaternions
    scales: np.ndarray     # (N, 3) principal scales [m]
    opacities: np.ndarray  # (N,) in [0, 1]
    rgb: np.ndarray        # (N, 3) in [0, 1]
    normals: np.ndarray    # (N, 3) analytic outward unit normals (min-scale axis)
    obj_ids: np.ndarray    # (N,) int32 instance IDs (matching SAPIEN actor IDs)
    psnr_db: float
    map_time_s: float

    def get_object_mask(self, obj_id: int, min_opacity: float = 0.20) -> np.ndarray:
        return (self.obj_ids == int(obj_id)) & (self.opacities >= float(min_opacity))

    def get_object_points(self, obj_id: int, min_opacity: float = 0.20) -> np.ndarray:
        return self.xyz[self.get_object_mask(obj_id, min_opacity)]


def build_surface_gs_from_scan(
    scan: dict,
    iters: int = 240,
    flatness_weight: float = 0.15,
) -> SurfaceGSMap:
    """Run exact SurfInst-GS surface-aligned 3DGS optimization on a ManiSkill3 RGB-D scan."""
    with tempfile.TemporaryDirectory(prefix="surfgrasp_map_") as tmp:
        in_npz = os.path.join(tmp, "scan.npz")
        out_npz = os.path.join(tmp, "gs_map.npz")
        np.savez(
            in_npz,
            rgbs=scan["rgbs"],
            depths=scan["depths"],
            seg_ids=scan["seg_ids"],
            K=scan["K"],
            c2w_list=scan["c2w_list"],
        )
        cmd = [
            GSICP_PY,
            WORKER_SCRIPT,
            "--in_npz", in_npz,
            "--out_npz", out_npz,
            "--iters", str(int(iters)),
            "--flatness_weight", str(float(flatness_weight)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if proc.stdout.strip():
            print(proc.stdout.strip(), flush=True)
        res = np.load(out_npz)
        return SurfaceGSMap(
            xyz=res["xyz"],
            rot_q=res["rot_q"],
            scales=res["scales"],
            opacities=res["opacities"],
            rgb=res["rgb"],
            normals=res["normals"],
            obj_ids=res["obj_ids"],
            psnr_db=float(res["psnr_db"]),
            map_time_s=float(res["map_time_s"]),
        )
