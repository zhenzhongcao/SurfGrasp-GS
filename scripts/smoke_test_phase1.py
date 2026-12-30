#!/usr/bin/env python3
"""Phase 1 End-to-End Closed-Loop Physics Smoke Test for SurfGrasp-GS.

Verifies the complete pipeline on cluttered YCB tabletop episodes in ManiSkill3:
  1. Spawn N cluttered YCB objects under real PhysX gravity on Franka tabletop
  2. Capture 24 calibrated multi-view RGB-D + instance scans via SAPIEN Vulkan
  3. Build SurfInst-GS surface-aligned 3DGS map (L_rgb + L_depth + L_flat) in ~3s
  4. Synthesize 6-DoF grasp via C++ GPD baseline on the 3DGS map
  5. Execute full 7-DoF Franka Panda motion plan & physics lift verification
  6. Save 4-stage visual verification strip to outputs/phase1_smoke_test.jpg
"""
import argparse
import os
import sys
import cv2
import gymnasium as gym
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs  # registers SurfGraspTabletop-v0
from mapping import build_surface_gs_from_scan
from baselines import synthesize_gpd_baseline
from grasp import EpisodeResult


def run_smoke_test(num_episodes: int = 3, num_objects: int = 6, suite: str = "clutter"):
    env = gym.make(
        "SurfGraspTabletop-v0",
        num_envs=1,
        suite=suite,
        num_objects=num_objects,
        obs_mode="rgb+depth+segmentation",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
    )
    u = env.unwrapped
    results = []
    saved_strip = False

    try:
        for ep in range(num_episodes):
            print(f"\n==================== Episode {ep + 1}/{num_episodes} (seed={ep}, suite={suite}) ====================")
            env.reset(seed=ep)
            scan = u.scan_multiview_rgbd(num_views=24)
            gs_map = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)

            # Pick the most central graspable object as target for deterministic testing
            meta = scan["actor_meta"]
            best_aid = min(meta.keys(), key=lambda aid: float(np.linalg.norm(meta[aid]["position"][:2])))
            t_name = meta[best_aid]["name"]
            n_t_gs = int(gs_map.get_object_mask(best_aid).sum())
            print(f"[Target] actor_id={best_aid} ({t_name}) | target_gaussians={n_t_gs:,} | pos={np.round(meta[best_aid]['position'], 3)}")

            cands, plan_ms = synthesize_gpd_baseline(gs_map, best_aid, top_k=8)
            print(f"[GPD Baseline] {len(cands)} candidates in {plan_ms:.1f} ms | top1 method={cands[0].method} score={cands[0].score:.2f}")

            # Try up to top-3 candidates if IK fails on top-1 (standard robotic execution loop)
            exec_info = None
            snaps = {}
            for ci, cand in enumerate(cands[:3]):
                exec_info, snaps = u.execute_grasp(cand, target_actor_id=best_aid, capture_snapshots=(not saved_strip))
                if exec_info["ik_found"]:
                    print(f"[Physics] Executed cand #{ci + 1}: success={exec_info['grasp_success']} | lift={exec_info['lift_height_m']:.3f}m | other_disp={exec_info['non_target_displacement_m']:.3f}m | coll_free={exec_info['collision_free_exec']}")
                    break
                else:
                    print(f"[Physics] Cand #{ci + 1} IK/plan failed ({exec_info['notes']}), trying next...")

            if not saved_strip and snaps:
                order = [k for k in ("before", "pre_grasp", "grasp", "lifted") if k in snaps]
                panels = []
                for k in order:
                    im = snaps[k].copy()
                    cv2.rectangle(im, (10, 10), (240, 44), (15, 23, 42), -1)
                    lbl = f"{k.upper()} | {t_name}"
                    cv2.putText(im, lbl[:28], (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (56, 232, 180), 2, cv2.LINE_AA)
                    panels.append(im)
                strip = np.hstack(panels)
                out_jpg = os.path.join(REPO_ROOT, "outputs", "phase1_smoke_test.jpg")
                cv2.imwrite(out_jpg, cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                print(f"[Visual] Saved physics execution strip -> {out_jpg}")
                saved_strip = True

            res = EpisodeResult(
                episode_id=ep,
                suite=suite,
                method="gpd_baseline",
                target_name=t_name,
                target_actor_id=best_aid,
                num_objects=num_objects,
                map_time_s=gs_map.map_time_s,
                map_psnr_db=gs_map.psnr_db,
                num_gaussians=len(gs_map.xyz),
                plan_time_ms=plan_ms,
                num_candidates=len(cands),
                ik_found=bool(exec_info["ik_found"]) if exec_info else False,
                grasp_success=bool(exec_info["grasp_success"]) if exec_info else False,
                lift_height_m=float(exec_info["lift_height_m"]) if exec_info else 0.0,
                non_target_displacement_m=float(exec_info["non_target_displacement_m"]) if exec_info else 0.0,
                collision_free_exec=bool(exec_info["collision_free_exec"]) if exec_info else False,
                notes=exec_info["notes"] if exec_info else "no_cand",
            )
            results.append(res)
    finally:
        env.close()

    gsr = 100.0 * sum(r.grasp_success for r in results) / max(len(results), 1)
    cfr = 100.0 * sum(r.collision_free_exec for r in results) / max(len(results), 1)
    mean_psnr = float(np.mean([r.map_psnr_db for r in results]))
    mean_map_t = float(np.mean([r.map_time_s for r in results]))
    print("\n==================== PHASE 1 SMOKE TEST SUMMARY ====================")
    print(f"Episodes: {len(results)} | Mean 3DGS PSNR: {mean_psnr:.2f} dB ({mean_map_t:.2f}s/scene)")
    print(f"GPD Baseline GSR: {gsr:.1f}% | Collision-Free Rate: {cfr:.1f}%")
    for r in results:
        print(f"  Ep {r.episode_id}: {r.target_name:22s} | GSR={str(r.grasp_success):5s} | lift={r.lift_height_m:+.3f}m | disp={r.non_target_displacement_m:.3f}m | PSNR={r.map_psnr_db:.1f}dB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--num_objects", type=int, default=6)
    p.add_argument("--suite", default="clutter")
    args = p.parse_args()
    run_smoke_test(num_episodes=args.episodes, num_objects=args.num_objects, suite=args.suite)
