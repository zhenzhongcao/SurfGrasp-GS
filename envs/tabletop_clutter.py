"""ManiSkill3 Cluttered YCB Tabletop Environment + Multi-View RGB-D Scanner + Franka Physics Executor."""
from typing import Dict, List, Optional, Tuple
import os
import numpy as np
import sapien
import torch
from scipy.spatial.transform import Rotation

from mani_skill import ASSET_DIR
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils.randomization.pose import random_quaternions
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.io_utils import load_json
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

from grasp.pose_types import GraspCandidate, EpisodeResult


# Curated YCB pools for the 3 benchmark suites (all graspable by Franka Panda 8cm parallel jaw)
SUITE_POOLS = {
    "clutter": [
        "003_cracker_box",
        "004_sugar_box",
        "005_tomato_soup_can",
        "006_mustard_bottle",
        "007_tuna_fish_can",
        "008_pudding_box",
        "009_gelatin_box",
        "010_potted_meat_can",
        "011_banana",
        "013_apple",
        "014_lemon",
        "017_orange",
        "021_bleach_cleanser",
        "024_bowl",
        "025_mug",
        "026_sponge",
        "035_power_drill",
        "037_scissors",
        "040_large_marker",
        "052_extra_large_clamp",
        "061_foam_brick",
        "065-a_cups",
        "065-d_cups",
        "077_rubiks_cube",
    ],
    "part": [
        "025_mug",
        "024_bowl",
        "019_pitcher_base",
        "035_power_drill",
        "037_scissors",
        "030_fork",
        "031_spoon",
        "032_knife",
        "048_hammer",
        "051_large_clamp",
    ],
    "place": [
        "005_tomato_soup_can",
        "006_mustard_bottle",
        "008_pudding_box",
        "010_potted_meat_can",
        "025_mug",
        "026_sponge",
        "061_foam_brick",
        "065-a_cups",
        "077_rubiks_cube",
    ],
}

# OpenGL-to-OpenCV camera frame flip (SAPIEN cam2world_gl -> OpenCV c2w: +X right, +Y down, +Z forward)
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


@register_env("SurfGraspTabletop-v0", max_episode_steps=500, asset_download_ids=["ycb"])
class SurfGraspTabletopEnv(BaseEnv):
    """Multi-object cluttered YCB tabletop benchmark with Franka Panda 7-DoF arm."""

    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    def __init__(
        self,
        *args,
        suite: str = "clutter",
        num_objects: int = 6,
        robot_uids: str = "panda",
        num_envs: int = 1,
        reconfiguration_freq: int = 1,
        **kwargs,
    ):
        assert num_envs == 1, "SurfGraspTabletop-v0 is designed for single-scene 3DGS closed-loop evaluation."
        self.suite = suite
        self.num_objects = int(num_objects)
        ycb_info = load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json")
        avail = set(ycb_info.keys())
        pool = [m for m in SUITE_POOLS.get(suite, SUITE_POOLS["clutter"]) if m in avail]
        self.model_pool = pool if len(pool) >= self.num_objects else sorted(list(avail))
        self.clutter_actors = []
        self.clutter_names: List[str] = []
        self.clutter_z0: List[float] = []
        self._scan_cam = None
        self._view_cam = None
        super().__init__(
            *args,
            robot_uids=robot_uids,
            num_envs=1,
            reconfiguration_freq=reconfiguration_freq,
            **kwargs,
        )

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.42, 0.35, 0.48], target=[0.0, 0.0, 0.06])
        return [CameraConfig("base_camera", pose, 480, 360, np.deg2rad(58.0), 0.02, 5.0)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.52, 0.42, 0.48], target=[0.0, 0.0, 0.08])
        return CameraConfig("render_camera", pose, 640, 480, np.deg2rad(55.0), 0.02, 5.0)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0.0, 0.0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=0.0)
        self.table_scene.build()

        rng = self._episode_rng
        chosen = list(rng.choice(self.model_pool, size=self.num_objects, replace=False))
        self.clutter_actors = []
        self.clutter_names = []
        for idx, model_id in enumerate(chosen):
            builder = actors.get_actor_builder(self.scene, id=f"ycb:{model_id}")
            builder.initial_pose = sapien.Pose(p=[0.0, 0.0, 0.0])
            actor = builder.build(name=f"obj_{idx}_{model_id}")
            self.clutter_actors.append(actor)
            self.clutter_names.append(str(model_id))

    def _after_reconfigure(self, options: dict):
        self.clutter_z0 = []
        self.clutter_rad = []
        for actor in self.clutter_actors:
            mesh = actor.get_first_collision_mesh(to_world_frame=False)
            bounds = mesh.bounding_box.bounds
            self.clutter_z0.append(float(-bounds[0, 2]) + 0.005)
            ext = bounds[1, :2] - bounds[0, :2]
            self.clutter_rad.append(float(0.5 * np.linalg.norm(ext)))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            rng = self._episode_rng
            placed_xy = []
            placed_r = []
            for idx, actor in enumerate(self.clutter_actors):
                r_i = max(0.045, self.clutter_rad[idx])
                best_xy = np.array([0.0, 0.0], dtype=np.float32)
                for _ in range(120):
                    # Tight cluttered tabletop region in front of Franka Panda
                    xy = np.array([rng.uniform(-0.14, 0.16), rng.uniform(-0.20, 0.20)], dtype=np.float32)
                    ok = True
                    for pxy, pr in zip(placed_xy, placed_r):
                        if np.linalg.norm(xy - pxy) < (r_i + pr) * 0.78 + 0.015:
                            ok = False
                            break
                    if ok:
                        best_xy = xy
                        break
                placed_xy.append(best_xy)
                placed_r.append(r_i)
                q = random_quaternions(1, lock_x=True, lock_y=True)
                p = torch.tensor([[best_xy[0], best_xy[1], self.clutter_z0[idx]]], dtype=torch.float32)
                actor.set_pose(Pose.create_from_pq(p=p, q=q))

            # Park Franka arm at clean collision-free ready pose above tabletop (zero link5/finger contact)
            q_ready = np.array([0.0, -0.20, 0.0, -1.95, 0.0, 1.75, np.pi / 4, 0.04, 0.04], dtype=np.float32)
            self.agent.reset(q_ready)
            # Let objects settle completely under gravity (eliminates residual rolling on round fruits/tools)
            for _ in range(55):
                self.scene.step()

    def _get_obs_extra(self, info: Dict):
        return {}

    def evaluate(self):
        return {"success": torch.zeros(1, dtype=torch.bool, device=self.device)}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info)

    # ------------------------------------------------------------------
    # Multi-View Calibrated RGB-D Scanning & Snapshot Helpers
    # ------------------------------------------------------------------
    def render_viewer_rgb(self) -> np.ndarray:
        """Render clean PBR overview snapshot using ManiSkill3's built-in render_camera."""
        img = self.render_rgb_array()
        if torch.is_tensor(img):
            img = img[0].cpu().numpy()
        elif isinstance(img, np.ndarray) and img.ndim == 4:
            img = img[0]
        return np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)

    def get_actor_metadata(self) -> Dict[int, Dict]:
        """Return actor_id -> {name, idx, position, bounds_min, bounds_max} for all clutter objects."""
        meta = {}
        for idx, (actor, name) in enumerate(zip(self.clutter_actors, self.clutter_names)):
            aid = int(actor._objs[0].per_scene_id)
            pos = actor.pose.p[0].cpu().numpy().astype(np.float64)
            q_wxyz = actor.pose.q[0].cpu().numpy().astype(np.float64)
            mesh = actor.get_first_collision_mesh()
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            R = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
            vw = verts @ R.T + pos[None, :]
            meta[aid] = {
                "idx": idx,
                "name": name,
                "actor": actor,
                "position": pos,
                "wxyz": q_wxyz,
                "bounds_min": vw.min(axis=0),
                "bounds_max": vw.max(axis=0),
            }
        return meta

    def scan_multiview_rgbd(
        self,
        num_views: int = 24,
        radius: float = 0.54,
        center: Tuple[float, float, float] = (0.01, 0.0, 0.06),
        hide_robot_during_scan: bool = True,
    ) -> Dict:
        """Capture calibrated multi-view RGB-D + instance segmentation over tabletop hemisphere."""
        sub = self.scene.sub_scenes[0]
        saved_qpos = self.agent.robot.get_qpos()[0].cpu().numpy().copy()
        saved_root = self.agent.robot.get_pose()

        if hide_robot_during_scan:
            # Temporarily move robot base far back during tabletop scan (simulating clean wrist/overhead scan)
            self.agent.robot.set_pose(Pose.create_from_pq(p=torch.tensor([[-2.5, 0.0, 0.0]]), q=saved_root.q))

        n_low = max(8, (num_views * 2) // 3)
        n_high = max(4, num_views - n_low)
        center_np = np.asarray(center, dtype=np.float64)
        eyes = []
        for i in range(n_low):
            az = 2.0 * np.pi * i / n_low
            el = np.deg2rad(34.0)
            eyes.append(center_np + radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
        for i in range(n_high):
            az = 2.0 * np.pi * (i + 0.5) / n_high
            el = np.deg2rad(60.0)
            eyes.append(center_np + radius * 0.94 * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))

        bc = self._sensors["base_camera"]
        rgbs, depths, segs, c2w_cv_list = [], [], [], []
        K = None

        for eye in eyes:
            p_gl = sapien_utils.look_at(eye=eye.tolist(), target=center_np.tolist())
            p_vec = p_gl.p[0].cpu().numpy() if torch.is_tensor(p_gl.p) else np.asarray(p_gl.p).reshape(-1)
            q_vec = p_gl.q[0].cpu().numpy() if torch.is_tensor(p_gl.q) else np.asarray(p_gl.q).reshape(-1)
            bc.camera.set_local_pose(sapien.Pose(p=p_vec, q=q_vec))
            self.scene.update_render()
            bc.capture()
            obs_c = bc.get_obs(rgb=True, depth=True, segmentation=True)
            params = bc.get_params()

            rgb = obs_c["rgb"][0].cpu().numpy().astype(np.uint8)
            depth_mm = obs_c["depth"][0, :, :, 0].cpu().numpy().astype(np.float32)
            depth = np.where((depth_mm > 50.0) & (depth_mm < 3000.0), depth_mm / 1000.0, 0.0).astype(np.float32)
            actor_seg = obs_c["segmentation"][0, :, :, 0].cpu().numpy().astype(np.int32)

            if K is None:
                K = params["intrinsic_cv"][0].cpu().numpy().astype(np.float32)
            ext_cv = params["extrinsic_cv"][0].cpu().numpy().astype(np.float64)  # (3, 4) world -> OpenCV cam
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :4] = ext_cv
            c2w_cv = np.linalg.inv(w2c).astype(np.float32)

            rgbs.append(rgb)
            depths.append(depth)
            segs.append(actor_seg)
            c2w_cv_list.append(c2w_cv)

        if hide_robot_during_scan:
            self.agent.robot.set_pose(saved_root)
            self.agent.reset(saved_qpos)
            sub.update_render()

        return {
            "rgbs": np.stack(rgbs, axis=0),
            "depths": np.stack(depths, axis=0),
            "seg_ids": np.stack(segs, axis=0),
            "K": K,
            "c2w_list": np.stack(c2w_cv_list, axis=0),
            "actor_meta": self.get_actor_metadata(),
        }

    def scan_custom_eyes(
        self,
        eyes: List[np.ndarray],
        target: Tuple[float, float, float] = (0.01, 0.0, 0.06),
        hide_robot_during_scan: bool = True,
    ) -> Dict:
        """Capture calibrated RGB-D + instance segmentation from arbitrary camera eye positions (used by Active NBV)."""
        saved_qpos = self.agent.robot.get_qpos()[0].cpu().numpy().copy()
        saved_root = self.agent.robot.get_pose()
        if hide_robot_during_scan:
            self.agent.robot.set_pose(Pose.create_from_pq(p=torch.tensor([[-2.5, 0.0, 0.0]]), q=saved_root.q))

        center_np = np.asarray(target, dtype=np.float64)
        bc = self._sensors["base_camera"]
        rgbs, depths, segs, c2w_cv_list = [], [], [], []
        K = None
        for eye in eyes:
            p_gl = sapien_utils.look_at(eye=np.asarray(eye, dtype=np.float64).tolist(), target=center_np.tolist())
            p_vec = p_gl.p[0].cpu().numpy() if torch.is_tensor(p_gl.p) else np.asarray(p_gl.p).reshape(-1)
            q_vec = p_gl.q[0].cpu().numpy() if torch.is_tensor(p_gl.q) else np.asarray(p_gl.q).reshape(-1)
            bc.camera.set_local_pose(sapien.Pose(p=p_vec, q=q_vec))
            self.scene.update_render()
            bc.capture()
            obs_c = bc.get_obs(rgb=True, depth=True, segmentation=True)
            params = bc.get_params()

            rgb = obs_c["rgb"][0].cpu().numpy().astype(np.uint8)
            depth_mm = obs_c["depth"][0, :, :, 0].cpu().numpy().astype(np.float32)
            depth = np.where((depth_mm > 50.0) & (depth_mm < 3000.0), depth_mm / 1000.0, 0.0).astype(np.float32)
            actor_seg = obs_c["segmentation"][0, :, :, 0].cpu().numpy().astype(np.int32)
            if K is None:
                K = params["intrinsic_cv"][0].cpu().numpy().astype(np.float32)
            ext_cv = params["extrinsic_cv"][0].cpu().numpy().astype(np.float64)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :4] = ext_cv
            c2w_cv = np.linalg.inv(w2c).astype(np.float32)
            rgbs.append(rgb); depths.append(depth); segs.append(actor_seg); c2w_cv_list.append(c2w_cv)

        if hide_robot_during_scan:
            self.agent.robot.set_pose(saved_root)
            self.agent.reset(saved_qpos)
            self.scene.update_render()

        return {
            "rgbs": np.stack(rgbs, axis=0),
            "depths": np.stack(depths, axis=0),
            "seg_ids": np.stack(segs, axis=0),
            "K": K,
            "c2w_list": np.stack(c2w_cv_list, axis=0),
            "actor_meta": self.get_actor_metadata(),
        }

    def execute_pick_and_place(
        self,
        grasp_candidates: List[GraspCandidate],
        place_candidate,
        orig_com: np.ndarray,
        target_actor_id: int,
        pre_grasp_dist: float = 0.11,
        lift_height: float = 0.17,
    ) -> Dict:
        """Full closed-loop PhysX Pick -> Transport -> Conformal Lower -> Release -> 2.0s Gravity Settle."""
        meta_before = self.get_actor_metadata()
        target_z0 = float(meta_before[target_actor_id]["position"][2])
        target_q0 = meta_before[target_actor_id]["wxyz"].copy()
        R_obj0 = Rotation.from_quat([target_q0[1], target_q0[2], target_q0[3], target_q0[0]]).as_matrix()

        planner = PandaArmMotionPlanningSolver(
            self,
            debug=False,
            vis=False,
            base_pose=self.agent.robot.pose,
            visualize_target_grasp_pose=False,
            print_env_info=False,
            joint_vel_limits=0.85,
            joint_acc_limits=0.85,
        )
        planner.add_box_collision(extents=np.array([1.2, 1.4, 0.04]), pose=sapien.Pose(p=[0.0, 0.0, -0.022]))

        def _mat_to_pose(T: np.ndarray) -> sapien.Pose:
            q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
            return sapien.Pose(p=T[:3, 3].tolist(), q=[q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

        pick_ok = False
        placed_ok = False
        try:
            chosen_T_grasp = None
            for cand in grasp_candidates:
                T_g = cand.as_tcp_matrix()
                app = T_g[:3, 2]
                T_pre = T_g.copy()
                T_pre[:3, 3] = T_g[:3, 3] - pre_grasp_dist * app
                T_pre[2, 3] = max(T_pre[2, 3], 0.12)
                planner.open_gripper()
                r1 = planner.move_to_pose_with_RRTConnect(_mat_to_pose(T_pre))
                if r1 == -1:
                    continue
                r2 = planner.move_to_pose_with_screw(_mat_to_pose(T_g))
                if r2 == -1:
                    r2 = planner.move_to_pose_with_RRTConnect(_mat_to_pose(T_g))
                if r2 == -1:
                    continue
                planner.close_gripper(t=22)
                T_lift = T_g.copy()
                T_lift[2, 3] += lift_height
                planner.move_to_pose_with_screw(_mat_to_pose(T_lift))
                chosen_T_grasp = T_g
                break

            meta_mid = self.get_actor_metadata()
            lift_dz = float(meta_mid[target_actor_id]["position"][2]) - target_z0
            pick_ok = bool(lift_dz >= 0.07)

            if pick_ok and chosen_T_grasp is not None:
                # Compute target TCP pose corresponding to rigid object move: orig_com -> place_candidate.position
                T_rel = np.eye(4, dtype=np.float64)
                T_rel[:3, :3] = place_candidate.rotmat
                T_rel[:3, 3] = place_candidate.position - place_candidate.rotmat @ orig_com
                T_place_tcp = T_rel @ chosen_T_grasp

                T_hover = T_place_tcp.copy()
                T_hover[2, 3] = max(T_place_tcp[2, 3] + 0.14, 0.20)
                r_tr = planner.move_to_pose_with_RRTConnect(_mat_to_pose(T_hover))
                if r_tr == -1:
                    r_tr = planner.move_to_pose_with_screw(_mat_to_pose(T_hover))
                if r_tr != -1:
                    r_dn = planner.move_to_pose_with_screw(_mat_to_pose(T_place_tcp))
                    if r_dn == -1:
                        r_dn = planner.move_to_pose_with_RRTConnect(_mat_to_pose(T_place_tcp))
                    planner.open_gripper(t=15)
                    planner.move_to_pose_with_screw(_mat_to_pose(T_hover))
                    placed_ok = True
                    # 2.0-second real PhysX gravity settle (80 substeps) to verify true physical stability!
                    for _ in range(80):
                        self.scene.step()
        finally:
            planner.close()

        meta_after = self.get_actor_metadata()
        p_after = meta_after[target_actor_id]["position"]
        q_after = meta_after[target_actor_id]["wxyz"]
        R_obj1 = Rotation.from_quat([q_after[1], q_after[2], q_after[3], q_after[0]]).as_matrix()
        # Tilt angle between object's original up-axis (world +Z mapped through relative rotation) and world +Z
        z_axis_after = (R_obj1 @ R_obj0.T) @ np.array([0.0, 0.0, 1.0])
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(z_axis_after[2], -1.0, 1.0))))
        moved_xy = float(np.linalg.norm(p_after[:2] - meta_before[target_actor_id]["position"][:2]))
        on_table = bool(p_after[2] > 0.002 and abs(p_after[2] - target_z0) < 0.045)
        place_stable = bool(pick_ok and placed_ok and on_table and (tilt_deg < 22.0) and (moved_xy > 0.05))

        max_other_disp = 0.0
        for aid, m0 in meta_before.items():
            if aid == target_actor_id:
                continue
            disp = float(np.linalg.norm(meta_after[aid]["position"] - m0["position"]))
            max_other_disp = max(max_other_disp, disp)

        return {
            "pick_success": pick_ok,
            "place_stable": place_stable,
            "place_tilt_deg": tilt_deg,
            "non_target_displacement_m": max_other_disp,
            "collision_free_exec": bool(max_other_disp < 0.04),
        }

    # ------------------------------------------------------------------
    # Closed-Loop Franka Panda Physics Grasp Execution
    # ------------------------------------------------------------------
    def execute_grasp(
        self,
        candidate: GraspCandidate,
        target_actor_id: int,
        pre_grasp_dist: float = 0.11,
        lift_height: float = 0.18,
        capture_snapshots: bool = False,
    ) -> Tuple[Dict, Dict[str, np.ndarray]]:
        """Execute a 6-DoF grasp using ManiSkill3's mplib Panda motion planner in full physics."""
        meta_before = self.get_actor_metadata()
        assert target_actor_id in meta_before, f"Unknown target_actor_id={target_actor_id}"
        target_z0 = float(meta_before[target_actor_id]["position"][2])
        snaps: Dict[str, np.ndarray] = {}
        if capture_snapshots:
            snaps["before"] = self.render_viewer_rgb()

        planner = PandaArmMotionPlanningSolver(
            self,
            debug=False,
            vis=False,
            base_pose=self.agent.robot.pose,
            visualize_target_grasp_pose=False,
            print_env_info=False,
            joint_vel_limits=0.85,
            joint_acc_limits=0.85,
        )
        # Add table collision safety slab so RRT never drives wrist through the table
        planner.add_box_collision(extents=np.array([1.2, 1.4, 0.04]), pose=sapien.Pose(p=[0.0, 0.0, -0.022]))

        T_grasp = candidate.as_tcp_matrix()
        # Franka TCP z-axis is approach (+Z toward fingertips); pre-grasp backs off along -approach
        approach = T_grasp[:3, 2]
        T_pre = T_grasp.copy()
        T_pre[:3, 3] = T_grasp[:3, 3] - pre_grasp_dist * approach
        T_pre[2, 3] = max(T_pre[2, 3], 0.12)

        def _mat_to_pose(T: np.ndarray) -> sapien.Pose:
            q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
            return sapien.Pose(p=T[:3, 3].tolist(), q=[q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

        p_pre = _mat_to_pose(T_pre)
        p_grasp = _mat_to_pose(T_grasp)
        T_lift = T_grasp.copy()
        T_lift[2, 3] = T_grasp[2, 3] + lift_height
        p_lift = _mat_to_pose(T_lift)

        ik_found = False
        notes = ""
        try:
            planner.open_gripper()
            res_pre = planner.move_to_pose_with_RRTConnect(p_pre)
            if res_pre == -1:
                res_pre = planner.move_to_pose_with_screw(p_pre)
            if res_pre == -1:
                notes = "pre_grasp_plan_failed"
            else:
                ik_found = True
                if capture_snapshots:
                    snaps["pre_grasp"] = self.render_viewer_rgb()
                res_reach = planner.move_to_pose_with_screw(p_grasp)
                if res_reach == -1:
                    res_reach = planner.move_to_pose_with_RRTConnect(p_grasp)
                if res_reach == -1:
                    notes = "reach_plan_failed"
                else:
                    if capture_snapshots:
                        snaps["grasp"] = self.render_viewer_rgb()
                    planner.close_gripper(t=22)
                    planner.move_to_pose_with_screw(p_lift)
                    # Hold under gravity to verify firm force-closure (no slip-out!)
                    planner.close_gripper(t=20)
                    if capture_snapshots:
                        snaps["lifted"] = self.render_viewer_rgb()
        finally:
            planner.close()

        meta_after = self.get_actor_metadata()
        target_z1 = float(meta_after[target_actor_id]["position"][2])
        lift_dz = target_z1 - target_z0
        grasp_success = bool(lift_dz >= 0.08)

        max_other_disp = 0.0
        for aid, m0 in meta_before.items():
            if aid == target_actor_id:
                continue
            disp = float(np.linalg.norm(meta_after[aid]["position"] - m0["position"]))
            max_other_disp = max(max_other_disp, disp)

        return {
            "ik_found": ik_found,
            "grasp_success": grasp_success,
            "lift_height_m": lift_dz,
            "non_target_displacement_m": max_other_disp,
            "collision_free_exec": bool(max_other_disp < 0.04),
            "notes": notes,
        }, snaps
