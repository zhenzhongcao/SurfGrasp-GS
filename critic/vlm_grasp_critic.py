"""Core Innovation #2 & #3:
  - CounterfactualVLMCritic: Zero-shot visual verification of candidate 6-DoF grasps & placements
    using local Qwen3-VL-2B-Instruct over multi-view counterfactual 3DGS close-up grids.
  - ActiveNBVPlanner: Uncertainty-guided Next-Best-View planner that detects unseen/low-confidence
    object backsides from 3DGS opacity/flatness/azimuth coverage and selects optimal extra views.
"""
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image as PILImage

from grasp.pose_types import GraspCandidate, PlaceCandidate
from mapping.surfinst_tabletop_mapper import SurfaceGSMap
from critic.counterfactual_renderer import CounterfactualRenderer

VLM_DIR = os.environ.get("SURFINST_VLM_DIR", "/home/czl/Code/data/models/Qwen3-VL-2B-Instruct")


class CounterfactualVLMCritic:
    """Zero-shot VLM Critic comparing K counterfactual 3DGS (or Point-Cloud) close-ups in 1 pass (~350 ms)."""

    def __init__(self, model_dir: str = VLM_DIR, device: str = "cuda"):
        self.model_dir = model_dir
        self.device = device
        self.model = None
        self.processor = None

    def _ensure_loaded(self):
        if self.model is not None:
            return
        t0 = time.time()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_dir,
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to(self.device).eval()
        print(f"[CF-Critic] Loaded Qwen3-VL-2B in {time.time() - t0:.2f}s", flush=True)

    @torch.no_grad()
    def _query_grid(self, grid_rgb: np.ndarray, prompt: str, k_max: int) -> Tuple[int, str, float]:
        self._ensure_loaded()
        t0 = time.time()
        pil_img = PILImage.fromarray(grid_rgb)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[pil_img], return_tensors="pt").to(self.model.device)
        gen_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        out_txt = self.processor.batch_decode(
            gen_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0].strip()
        dt_ms = (time.time() - t0) * 1000.0

        # Parse JSON or first valid candidate number 1..k_max
        best_idx = 0
        try:
            m = re.search(r"\{.*?\}", out_txt, re.S)
            if m:
                obj = json.loads(m.group(0))
                bid = int(obj.get("best_id", 1))
                if 1 <= bid <= k_max:
                    best_idx = bid - 1
                    return best_idx, out_txt, dt_ms
        except Exception:
            pass
        m_num = re.search(r"#?\s*([1-9])", out_txt)
        if m_num:
            bid = int(m_num.group(1))
            if 1 <= bid <= k_max:
                best_idx = bid - 1
        return best_idx, out_txt, dt_ms

    def rank_grasps(
        self,
        renderer: CounterfactualRenderer,
        gs_map: SurfaceGSMap,
        candidates: List[GraspCandidate],
        task_instruction: str,
        render_mode: str = "3dgs",
        max_k: int = 4,
    ) -> Tuple[List[GraspCandidate], np.ndarray, Dict]:
        """Render top-K grasp candidates and rerank via Qwen3-VL counterfactual visual inspection."""
        if not candidates:
            return [], None, {"render_ms": 0.0, "vlm_ms": 0.0, "best_id": 0, "raw": ""}
        pool = list(candidates[:max_k])
        frames, render_ms = renderer.render_grasp_candidates(gs_map, pool, render_mode=render_mode, views_per_cand=2)
        grid = renderer.compose_candidate_grid(
            frames,
            title=f"Counterfactual Grasp ({render_mode.upper()}): {task_instruction[:58]}",
        )
        prompt = (
            f"You are inspecting {len(pool)} candidate robot grasps (#1 to #{len(pool)}) shown side-by-side.\n"
            f"In each numbered panel, a white robot hand with BRIGHT GREEN/CYAN finger pads is positioned to grasp the object.\n"
            f"Task requirement: {task_instruction}\n"
            f"Inspect where the BRIGHT GREEN finger pads actually pinch the object:\n"
            f"1. The green pads must cleanly pinch the EXACT requested part/solid body (NOT empty hollow air or missing the part).\n"
            f"2. The white palm and cyan fingers must NOT collide with neighboring objects or sink into the table.\n"
            f"Choose the single best candidate number (1 to {len(pool)}). "
            f'Reply ONLY with JSON: {{"best_id": <int>, "reason": "<short reason>"}}'
        )
        best_idx, raw_txt, vlm_ms = self._query_grid(grid, prompt, k_max=len(pool))
        # Promote VLM-selected candidate to front while preserving geometric fallback order
        reranked = [pool[best_idx]] + [c for i, c in enumerate(pool) if i != best_idx] + list(candidates[max_k:])
        reranked[0].critic_score = 1.0
        return reranked, grid, {
            "render_ms": render_ms,
            "vlm_ms": vlm_ms,
            "best_id": best_idx + 1,
            "raw": raw_txt,
        }

    def rank_grasps_2d_overlay(
        self,
        rgb_img: np.ndarray,
        K: np.ndarray,
        c2w: np.ndarray,
        candidates: List[GraspCandidate],
        task_instruction: str,
        max_k: int = 4,
    ) -> Tuple[List[GraspCandidate], np.ndarray, Dict]:
        """PIVOT / MOKA-style 2D Visual-Prompt Baseline: project candidate 6-DoF grasps as numbered 2D markers
        onto the observed front RGB frame (NO 3DGS counterfactual gripper rendering)."""
        import cv2
        t0 = time.time()
        if not candidates:
            return [], None, {"render_ms": 0.0, "vlm_ms": 0.0, "best_id": 0, "raw": ""}
        pool = list(candidates[:max_k])
        w2c = np.linalg.inv(c2w.astype(np.float64))
        R, t = w2c[:3, :3], w2c[:3, 3]
        H, W = rgb_img.shape[:2]
        canvas = rgb_img.copy()

        def _proj(pt3: np.ndarray):
            pc = R @ pt3 + t
            if pc[2] <= 0.05:
                return None
            uv = K @ pc
            return (int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2])))

        colors = [(239, 68, 68), (34, 197, 94), (59, 130, 246), (234, 179, 8)]
        pts_2d = []
        for k, cand in enumerate(pool):
            col = colors[k % len(colors)]
            p_c = _proj(cand.position)
            p_l = _proj(cand.position + 0.036 * cand.binormal)
            p_r = _proj(cand.position - 0.036 * cand.binormal)
            p_a = _proj(cand.position - 0.065 * cand.approach)
            if p_c is not None:
                pts_2d.append(p_c)
                if p_l is not None and p_r is not None:
                    cv2.line(canvas, p_l, p_r, col, 3, cv2.LINE_AA)
                    cv2.circle(canvas, p_l, 4, col, -1)
                    cv2.circle(canvas, p_r, 4, col, -1)
                if p_a is not None:
                    cv2.arrowedLine(canvas, p_a, p_c, col, 2, cv2.LINE_AA, tipLength=0.25)
                # Numbered circle badge (#1..#K)
                tx, ty = int(np.clip(p_c[0] + 10, 14, W - 36)), int(np.clip(p_c[1] - 10, 22, H - 10))
                cv2.circle(canvas, (tx, ty), 14, (15, 23, 42), -1)
                cv2.circle(canvas, (tx, ty), 14, col, 2)
                cv2.putText(canvas, f"{k + 1}", (tx - 6, ty + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

        # Crop tightly around the projected grasps for fair resolution with close-up counterfactual grids
        if pts_2d:
            xs = [p[0] for p in pts_2d]
            ys = [p[1] for p in pts_2d]
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            rad = max(130, int(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.4))
            x0, x1 = max(0, cx - rad), min(W, cx + rad)
            y0, y1 = max(0, cy - rad), min(H, cy + rad)
            crop = cv2.resize(canvas[y0:y1, x0:x1], (480, 480), interpolation=cv2.INTER_CUBIC)
        else:
            crop = cv2.resize(canvas, (480, 480), interpolation=cv2.INTER_AREA)

        render_ms = (time.time() - t0) * 1000.0
        prompt = (
            f"You are inspecting {len(pool)} candidate robot grasps numbered 1 to {len(pool)} overlaid as 2D colored arrows "
            f"and jaw-width bars on an RGB camera image.\n"
            f"Task requirement: {task_instruction}\n"
            f"Choose the single best candidate number (1 to {len(pool)}) whose marked jaw bar lands cleanly on the requested part.\n"
            f'Reply ONLY with JSON: {{"best_id": <int>, "reason": "<short reason>"}}'
        )
        best_idx, raw_txt, vlm_ms = self._query_grid(crop, prompt, k_max=len(pool))
        reranked = [pool[best_idx]] + [c for i, c in enumerate(pool) if i != best_idx] + list(candidates[max_k:])
        return reranked, crop, {
            "render_ms": render_ms,
            "vlm_ms": vlm_ms,
            "best_id": best_idx + 1,
            "raw": raw_txt,
        }

    def rank_placements(
        self,
        renderer: CounterfactualRenderer,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        orig_com: np.ndarray,
        place_candidates: List[PlaceCandidate],
        object_name: str,
        render_mode: str = "3dgs",
        max_k: int = 4,
    ) -> Tuple[List[PlaceCandidate], np.ndarray, Dict]:
        """Render top-K imagined placement poses and pick the most stable, collision-free one."""
        if not place_candidates:
            return [], None, {"render_ms": 0.0, "vlm_ms": 0.0, "best_id": 0, "raw": ""}
        pool = list(place_candidates[:max_k])
        # Only let the visual critic rerank candidates with verified 3D finger-release clearance (>= 2.2 cm)
        # so the VLM selects the visually cleanest/most stable open spot without knocking neighbors on release!
        safe_pool = [c for c in pool if c.clearance_m >= 0.022]
        if len(safe_pool) == 1:
            # Only 1 candidate has sufficient finger-release clearance — keep it directly
            return pool, None, {"render_ms": 0.0, "vlm_ms": 0.0, "best_id": 1, "raw": "single_safe_candidate"}
        if len(safe_pool) >= 2:
            pool = safe_pool
        imgs, render_ms = renderer.render_place_candidates(
            gs_map, target_obj_id, orig_com, pool, render_mode=render_mode, views_per_cand=2
        )
        grid = renderer.compose_candidate_grid(
            imgs,
            title=f"Counterfactual Placement ({render_mode.upper()}): {object_name}",
        )
        prompt = (
            f"You are inspecting {len(pool)} imagined placement poses (#1 to #{len(pool)}) for '{object_name}' on a wooden table.\n"
            f"Each numbered panel shows TWO views of the same placement: LEFT = side oblique view, RIGHT = top-down overhead view.\n"
            f"Choose the single candidate where '{object_name}' sits MOST STABLY and FLUSH on completely OPEN wooden table space "
            f"(upright, NOT touching/overlapping ANY neighboring object in the top-down view, NOT hanging off the table edge).\n"
            f'Reply ONLY with JSON: {{"best_id": <int>, "reason": "<short reason>"}}'
        )
        best_idx, raw_txt, vlm_ms = self._query_grid(grid, prompt, k_max=len(pool))
        reranked = [pool[best_idx]] + [c for i, c in enumerate(pool) if i != best_idx] + list(place_candidates[max_k:])
        return reranked, grid, {
            "render_ms": render_ms,
            "vlm_ms": vlm_ms,
            "best_id": best_idx + 1,
            "raw": raw_txt,
        }


class ActiveNBVPlanner:
    """Core Innovation #3: Uncertainty-Guided Active Next-Best-View Planner on 3DGS.

    Quantifies per-sector surface observation coverage and Gaussian opacity/flatness uncertainty
    around the target object, then selects collision-free NBV viewpoints targeting the most
    uncertain / occluded backside azimuth sectors.
    """

    def __init__(self, num_sectors: int = 12, radius: float = 0.50, elev_deg: float = 38.0):
        self.num_sectors = int(num_sectors)
        self.radius = float(radius)
        self.elev_rad = float(np.deg2rad(elev_deg))

    def compute_target_uncertainty(
        self,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        observed_cam_positions: np.ndarray,
    ) -> Dict:
        """Compute sector-wise uncertainty score & overall backside coverage deficit."""
        mask = gs_map.get_object_mask(target_obj_id, min_opacity=0.12)
        pts = gs_map.xyz[mask]
        if len(pts) < 10:
            return {"mean_uncertainty": 1.0, "sector_scores": np.ones(self.num_sectors), "center": np.zeros(3)}

        center = np.median(pts, axis=0)
        nrm = gs_map.normals[mask]
        op = gs_map.opacities[mask]
        scl = np.sort(gs_map.scales[mask], axis=-1)
        flatness = np.clip(1.0 - scl[:, 0] / (scl[:, 1] + 1e-6), 0.0, 1.0)
        # Per-Gaussian uncertainty: low opacity or poorly flattened (blobby) Gaussian
        g_unc = 0.55 * (1.0 - op) + 0.45 * (1.0 - flatness)

        # Evaluate S azimuth sectors around the target object
        sector_az = np.linspace(0.0, 2.0 * np.pi, self.num_sectors, endpoint=False)
        sector_scores = np.zeros(self.num_sectors, dtype=np.float64)
        cam_xy = observed_cam_positions[:, :2] - center[None, :2]
        cam_az = np.arctan2(cam_xy[:, 1], cam_xy[:, 0])

        rel = pts - center[None, :]
        pt_az = np.arctan2(rel[:, 1], rel[:, 0])

        for si, az in enumerate(sector_az):
            # 1) Angular distance to nearest already-captured camera (higher => unseen backside!)
            d_cam = np.abs(np.arctan2(np.sin(az - cam_az), np.cos(az - cam_az))).min()
            view_gap = float(np.clip(d_cam / np.pi, 0.0, 1.0))

            # 2) Surface Gaussian density & uncertainty facing this azimuth sector
            d_pt = np.abs(np.arctan2(np.sin(pt_az - az), np.cos(pt_az - az)))
            in_sec = d_pt < (np.pi / self.num_sectors * 1.4)
            n_sec = int(in_sec.sum())
            expected_n = max(15.0, len(pts) / float(self.num_sectors))
            sparsity = float(np.clip(1.0 - n_sec / expected_n, 0.0, 1.0))
            local_unc = float(g_unc[in_sec].mean()) if n_sec > 0 else 1.0

            # Combined information gain score for observing sector `si`
            sector_scores[si] = 0.50 * view_gap + 0.30 * sparsity + 0.20 * local_unc

        return {
            "mean_uncertainty": float(sector_scores.max()),
            "sector_az": sector_az,
            "sector_scores": sector_scores,
            "center": center,
        }

    def select_viewgap_eyes(
        self,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        observed_cam_positions: np.ndarray,
        num_views: int = 2,
    ) -> Tuple[List[np.ndarray], Dict]:
        """Pure geometric Max-Angular-Gap NBV baseline (ignores 3DGS opacity, flatness, and surface sparsity)."""
        mask = gs_map.get_object_mask(target_obj_id, min_opacity=0.12)
        pts = gs_map.xyz[mask]
        center = np.median(pts, axis=0) if len(pts) >= 10 else np.zeros(3)
        azs = np.linspace(0.0, 2.0 * np.pi, self.num_sectors, endpoint=False)
        cam_xy = observed_cam_positions[:, :2] - center[None, :2]
        cam_azs = list(np.arctan2(cam_xy[:, 1], cam_xy[:, 0]))
        chosen_eyes = []
        for _ in range(num_views):
            gaps = [
                float(np.abs(np.arctan2(np.sin(az - np.array(cam_azs)), np.cos(az - np.array(cam_azs)))).min())
                for az in azs
            ]
            best_i = int(np.argmax(gaps))
            az = float(azs[best_i])
            cam_azs.append(az)
            eye = center + self.radius * np.array([
                np.cos(self.elev_rad) * np.cos(az),
                np.cos(self.elev_rad) * np.sin(az),
                np.sin(self.elev_rad),
            ], dtype=np.float64)
            eye[2] = max(eye[2], 0.26)
            chosen_eyes.append(eye)
        return chosen_eyes, {"center": center}

    def select_nbv_eyes(
        self,
        gs_map: SurfaceGSMap,
        target_obj_id: int,
        observed_cam_positions: np.ndarray,
        num_views: int = 2,
    ) -> Tuple[List[np.ndarray], Dict]:
        """Select `num_views` maximally informative, angularly diverse NBV camera eye positions."""
        info = self.compute_target_uncertainty(gs_map, target_obj_id, observed_cam_positions)
        scores = info["sector_scores"].copy()
        azs = info["sector_az"]
        center = info["center"]
        chosen_eyes = []
        for _ in range(num_views):
            best_i = int(np.argmax(scores))
            az = float(azs[best_i])
            eye = center + self.radius * np.array([
                np.cos(self.elev_rad) * np.cos(az),
                np.cos(self.elev_rad) * np.sin(az),
                np.sin(self.elev_rad),
            ], dtype=np.float64)
            eye[2] = max(eye[2], 0.26)
            chosen_eyes.append(eye)
            # Suppress neighboring sectors within 70 deg so the 2nd NBV covers a distinct backside angle!
            ang_d = np.abs(np.arctan2(np.sin(azs - az), np.cos(azs - az)))
            scores[ang_d < np.deg2rad(70.0)] = -1.0
        return chosen_eyes, info
