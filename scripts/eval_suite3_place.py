#!/usr/bin/env python3
"""Suite-3: Physical Pick-and-Place & 2-Second Gravity Stability Benchmark.

Evaluates end-to-end pick-and-place in full PhysX simulation on cluttered YCB tabletops,
comparing:
  1. naive_drop      : Drop directly at goal_xy with fixed +5 cm height (no clutter SDF / bottom-rim fit)
  2. geom_conformal  : Ours — Surface-Conformal Bottom-Rim + Clutter Clearance Placer
  3. ours_cf_place   : Ours + 3DGS Counterfactual Placement Critic (Qwen3-VL-2B)

Metrics (measured after 2.0 s / 80 steps of real PhysX gravity settling!):
  - Pick-SR (%)        : Successfully lifted target
  - Place-Stable (%)   : Target rests upright/flat on table (tilt < 22 deg, z stable) without toppling
  - Coll-Free (%)      : Neighboring clutter displacement < 4 cm
  - End-to-End SR (%)  : Pick-SR AND Place-Stable AND Coll-Free
"""
import argparse
import json
import os
import sys
import time
import cv2
import gymnasium as gym
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from grasp import GaussianGraspGenerator, PlaceCandidate
from grasp.conformal_placer import GaussianConformalPlacer
from critic import CounterfactualRenderer, CounterfactualVLMCritic


def run_suite3(num_episodes: int = 12, num_objects: int = 6):
    env = gym.make(
        "SurfGraspTabletop-v0",
        num_envs=1,
        suite="place",
        num_objects=num_objects,
        obs_mode="rgb+depth+segmentation",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
    )
    u = env.unwrapped
    grasp_gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    placer = GaussianConformalPlacer(table_z=0.0)
    ren = CounterfactualRenderer(width=320, height=240)
    critic = CounterfactualVLMCritic()

    methods = ["naive_drop", "geom_conformal", "pc_place_critic", "ours_cf_place"]
    records = {m: [] for m in methods}
    t_all = time.time()

    try:
        for ep in range(num_episodes):
            seed = 200 + ep
            env.reset(seed=seed)
            scan = u.scan_multiview_rgbd(num_views=24)
            gs_map = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
            meta = scan["actor_meta"]

            # Target object: central graspable YCB object; goal_xy: opposite tabletop quadrant (partially cluttered!)
            target_aid = min(meta.keys(), key=lambda aid: float(np.linalg.norm(meta[aid]["position"][:2])))
            t_name = meta[target_aid]["name"]
            t_pos0 = meta[target_aid]["position"]
            # Target placement zone: deliberately choose a spot 16 cm shifted in XY (often near a clutter neighbor!)
            goal_xy = np.array([
                float(np.clip(-t_pos0[0] * 0.6 + 0.08 * (1 if ep % 2 == 0 else -1), -0.14, 0.16)),
                float(np.clip(-t_pos0[1] * 0.6 + 0.12 * (1 if (ep // 2) % 2 == 0 else -1), -0.18, 0.18)),
            ], dtype=np.float64)

            grasp_cands, _ = grasp_gen.synthesize(gs_map, target_aid, top_k=6)
            place_cands, orig_com, p_ms = placer.synthesize(gs_map, target_aid, goal_xy, top_k=4)
            if not grasp_cands or not place_cands:
                continue

            # Naive baseline: drop straight at goal_xy with naive +4.5 cm drop height & no clutter clearance
            naive_cand = PlaceCandidate(
                position=np.array([goal_xy[0], goal_xy[1], float(orig_com[2]) + 0.055], dtype=np.float64),
                rotmat=np.eye(3, dtype=np.float64),
                score=0.0,
                method="naive_drop",
            )
            pc_place_cands, _, _ = critic.rank_placements(
                ren, gs_map, target_aid, orig_com, place_cands, t_name, render_mode="pointcloud", max_k=4
            )
            cf_place_cands, grid_pl, info_pl = critic.rank_placements(
                ren, gs_map, target_aid, orig_com, place_cands, t_name, render_mode="3dgs", max_k=4
            )
            if ep == 0 and grid_pl is not None:
                cv2.imwrite(
                    os.path.join(REPO_ROOT, "outputs", "suite3_cf_place_ep0.jpg"),
                    cv2.cvtColor(grid_pl, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )

            print(f"\n[Suite-3 Ep {ep:02d}/{num_episodes:02d}] target={t_name} -> goal_xy={np.round(goal_xy, 2)}", flush=True)
            method_place = {
                "naive_drop": naive_cand,
                "geom_conformal": place_cands[0],
                "pc_place_critic": pc_place_cands[0],
                "ours_cf_place": cf_place_cands[0],
            }

            for m in methods:
                # Seed RNG identically per episode so all 3 placement methods start from the exact same pick rollout
                np.random.seed(seed)
                env.reset(seed=seed)
                pc = method_place[m]
                res_exec = u.execute_pick_and_place(
                    grasp_cands[:3],
                    place_candidate=pc,
                    orig_com=orig_com,
                    target_actor_id=target_aid,
                )
                e2e = bool(res_exec["pick_success"] and res_exec["place_stable"] and res_exec["collision_free_exec"])
                records[m].append({
                    "ep": ep, "target": t_name,
                    "pick_sr": bool(res_exec["pick_success"]),
                    "place_stable": bool(res_exec["place_stable"]),
                    "coll_free": bool(res_exec["collision_free_exec"]),
                    "e2e_sr": e2e,
                    "tilt_deg": float(res_exec["place_tilt_deg"]),
                    "other_disp_m": float(res_exec["non_target_displacement_m"]),
                })
                print(
                    f"  {m:15s} | Pick={str(res_exec['pick_success']):5s} | Stable={str(res_exec['place_stable']):5s} "
                    f"| CF={str(res_exec['collision_free_exec']):5s} | E2E={str(e2e):5s} | tilt={res_exec['place_tilt_deg']:4.1f}deg | disp={res_exec['non_target_displacement_m']*100:.1f}cm",
                    flush=True,
                )
    finally:
        ren.close()
        env.close()

    print("\n" + "=" * 92)
    print(f"SUITE-3 PHYSICAL PICK-AND-PLACE BENCHMARK ({num_episodes} episodes, 2.0s gravity settle, {time.time() - t_all:.1f}s)")
    print("=" * 92)
    print(f"{'Method':<16s} | {'Pick (%)':>8s} | {'Stable (%)':>10s} | {'Coll-Free (%)':>13s} | {'E2E-SR (%)':>10s} | {'Tilt (deg)':>10s} | {'Disp (cm)':>9s}")
    print("-" * 92)
    summary = {}
    for m in methods:
        rs = records[m]
        n = max(len(rs), 1)
        pk = 100.0 * sum(r["pick_sr"] for r in rs) / n
        st = 100.0 * sum(r["place_stable"] for r in rs) / n
        cf = 100.0 * sum(r["coll_free"] for r in rs) / n
        e2 = 100.0 * sum(r["e2e_sr"] for r in rs) / n
        tl = float(np.mean([r["tilt_deg"] for r in rs]))
        dp = 100.0 * float(np.mean([r["other_disp_m"] for r in rs]))
        summary[m] = {"pick_sr": pk, "place_stable": st, "coll_free": cf, "e2e_sr": e2, "tilt_deg": tl, "disp_cm": dp}
        print(f"{m:<16s} | {pk:7.1f}% | {st:9.1f}% | {cf:12.1f}% | {e2:9.1f}% | {tl:9.1f}  | {dp:8.2f}")
    print("=" * 92)

    out_json = os.path.join(REPO_ROOT, "outputs", f"suite3_place_{num_episodes}ep.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--num_objects", type=int, default=6)
    args = p.parse_args()
    run_suite3(num_episodes=args.episodes, num_objects=args.num_objects)
