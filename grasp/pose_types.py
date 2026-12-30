"""Standard SE(3) grasp/place pose & evaluation result data structures (ROS 2 compatible)."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class GraspCandidate:
    """Unified 6-DoF parallel-jaw grasp pose in world coordinates.

    Frame convention (matches Franka Panda TCP / ROS 2 MoveIt):
      - position: (3,) grasp center between fingertips [m]
      - approach: (3,) unit vector pointing from wrist toward fingertips (+Z_tcp)
      - binormal: (3,) unit vector along finger closing axis (+Y_tcp)
      - axis:     (3,) unit vector completing right-handed frame (+X_tcp = binormal x approach)
    """
    position: np.ndarray
    approach: np.ndarray
    binormal: np.ndarray
    axis: np.ndarray
    width: float = 0.08
    score: float = 0.0
    geom_score: float = 0.0
    critic_score: float = 0.0
    collision_free: bool = True
    method: str = "unknown"
    meta: Dict = field(default_factory=dict)

    def as_tcp_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous transform T_world_tcp where cols=[+X_tcp, +Y_tcp, +Z_tcp]."""
        z = self.approach / (np.linalg.norm(self.approach) + 1e-9)
        y = self.binormal - np.dot(self.binormal, z) * z
        y = y / (np.linalg.norm(y) + 1e-9)
        x = np.cross(y, z)
        x = x / (np.linalg.norm(x) + 1e-9)
        y = np.cross(z, x)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x
        T[:3, 1] = y
        T[:3, 2] = z
        T[:3, 3] = self.position.astype(np.float64)
        return T


@dataclass
class PlaceCandidate:
    """Unified 6-DoF placement pose (target object rigid transform in world frame)."""
    position: np.ndarray
    rotmat: np.ndarray
    score: float = 0.0
    clearance_m: float = 0.0
    tilt_deg: float = 0.0
    method: str = "unknown"


@dataclass
class EpisodeResult:
    """Closed-loop physics evaluation record for one tabletop episode."""
    episode_id: int
    suite: str
    method: str
    target_name: str
    target_actor_id: int
    num_objects: int
    # Perception / mapping metrics
    map_time_s: float = 0.0
    map_psnr_db: float = 0.0
    num_gaussians: int = 0
    # Grasp planning metrics
    plan_time_ms: float = 0.0
    num_candidates: int = 0
    ik_found: bool = False
    # Physics execution metrics
    grasp_success: bool = False
    lift_height_m: float = 0.0
    non_target_displacement_m: float = 0.0
    collision_free_exec: bool = True
    # Placement metrics (Suite-3)
    place_stable: Optional[bool] = None
    place_tilt_deg: Optional[float] = None
    notes: str = ""
