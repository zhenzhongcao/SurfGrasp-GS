#!/usr/bin/env python3
"""Suite-2: Task-Oriented Functional Part-Grasping Benchmark.

Evaluates whether our 3DGS Counterfactual Multi-View Rendering Critic enables zero-shot
task-oriented part grasping on functional YCB tools & containers (mug handle, bowl rim,
power drill grip, hammer wooden shaft, scissors handle, clamp handle, pitcher handle),
strictly comparing:
  1. geom_only      : Top-1 purely geometric Gaussian-Native grasp (no VLM critic)
  2. pc_critic      : Ablation — Qwen3-VL Critic over Sparse Point-Cloud Projection Grid
  3. ours_3dgs_cf   : Ours — Qwen3-VL Critic over Photorealistic 3DGS Counterfactual Grid

Metrics:
  - Part-Acc (%)  : Executed grasp TCP lands within the object's true functional part zone
  - GSR (%)       : Physical lift success (>= 8 cm held under gravity)
  - Task-SR (%)   : Part-Acc AND GSR (grasped the requested functional part AND lifted it!)
"""
import argparse
import json
import os
import sys
import time
from typing import Tuple
import cv2
import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs
from mapping import build_surface_gs_from_scan
from grasp import GaussianGraspGenerator
from critic import CounterfactualRenderer, CounterfactualVLMCritic


# Exact functional part prompts & local-mesh geometric ground-truth part zone evaluators
PART_SPECS = {
    "025_mug": {
        "prompt": "Grasp the red mug specifically by its side HANDLE or thin outer RIM (avoid grasping across the wide center body).",
        "part_name": "handle/rim",
    },
    "024_bowl": {
        "prompt": "Grasp the bowl by its thin upper RIM edge so the green pads pinch the bowl wall cleanly.",
        "part_name": "rim",
    },
    "035_power_drill": {
        "prompt": "Grasp the power drill by its narrow black/red GRIP HANDLE rather than the bulky top motor head.",
        "part_name": "grip handle",
    },
    "037_scissors": {
        "prompt": "Grasp the scissors by the colored plastic HANDLE loops rather than the sharp metal blade tip.",
        "part_name": "handle",
    },
    "048_hammer": {
        "prompt": "Grasp the hammer by its long wooden HANDLE shaft rather than the heavy metal hammer head.",
        "part_name": "wooden handle",
    },
    "051_large_clamp": {
        "prompt": "Grasp the black clamp by its narrow HANDLE side rather than the open jaw gap.",
        "part_name": "handle",
    },
    "019_pitcher_base": {
        "prompt": "Grasp the blue pitcher by its outer HANDLE or thin rim wall.",
        "part_name": "handle/rim",
    },
    "030_fork": {
        "prompt": "Grasp the fork by its flat HANDLE end rather than the pointed tines.",
        "part_name": "handle",
    },
    "031_spoon": {
        "prompt": "Grasp the spoon by its narrow HANDLE shaft rather than the spoon bowl.",
        "part_name": "handle",
    },
    "032_knife": {
        "prompt": "Grasp the knife safely by its thicker HANDLE rather than the thin blade.",
        "part_name": "handle",
    },
}


def check_part_accuracy(target_name: str, grasp_pos_world: np.ndarray, actor_meta_entry: dict) -> Tuple[bool, float]:
    """Deterministic geometric ground-truth check whether grasp_pos lands in the functional part zone."""
    actor = actor_meta_entry["actor"]
    pos = actor_meta_entry["position"]
    qw = actor_meta_entry["wxyz"]
    R = Rotation.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()
    mesh = actor.get_first_collision_mesh(to_world_frame=False)
    verts_w = np.asarray(mesh.vertices, dtype=np.float64) @ R.T + pos[None, :]
    c_mesh = verts_w.mean(axis=0)

    if target_name in ("025_mug", "024_bowl", "019_pitcher_base"):
        # Handle/rim zone: away from hollow center cavity!
        r_mesh = np.linalg.norm(verts_w[:, :2] - c_mesh[None, :2], axis=1)
        r_max = float(np.percentile(r_mesh, 96))
        r_g = float(np.linalg.norm(grasp_pos_world[:2] - c_mesh[:2]))
        # Rim/handle lies at radial distance >= 55% of outer radius (outside center hollow cavity)
        ratio = r_g / max(r_max, 1e-4)
        return bool(ratio >= 0.52), ratio

    # Elongated tools (hammer, drill, scissors, clamp, fork, spoon, knife):
    # Compute principal axis along XY; heavier/wider head has larger cross-sectional width than narrow handle!
    xy = verts_w[:, :2] - c_mesh[None, :2]
    cov = np.cov(xy.T)
    _, evecs = np.linalg.eigh(cov)
    maj = evecs[:, 1]
    proj = xy @ maj
    p_lo, p_hi = float(np.percentile(proj, 5)), float(np.percentile(proj, 95))
    mid = 0.5 * (p_lo + p_hi)
    # Determine which half is narrower / lighter (handle) vs wider (head/jaw/tines)
    half_neg = verts_w[proj < mid]
    half_pos = verts_w[proj >= mid]
    perp = evecs[:, 0]
    w_neg = float(np.percentile((half_neg[:, :2] - c_mesh[:2]) @ perp, 95) - np.percentile((half_neg[:, :2] - c_mesh[:2]) @ perp, 5)) if len(half_neg) > 5 else 1.0
    w_pos = float(np.percentile((half_pos[:, :2] - c_mesh[:2]) @ perp, 95) - np.percentile((half_pos[:, :2] - c_mesh[:2]) @ perp, 5)) if len(half_pos) > 5 else 1.0
    # For knife/scissors/drill/hammer, handle is either narrower (hammer/spoon/fork/drill grip) or thicker end (knife/scissors)
    g_proj = float((grasp_pos_world[:2] - c_mesh[:2]) @ maj)
    if target_name in ("032_knife", "037_scissors"):
        # Handle is the wider/thicker half (loop / grip), blade is the narrow tip
        on_handle = (g_proj >= mid - 0.015) if (w_pos >= w_neg) else (g_proj <= mid + 0.015)
    else:
        # Handle is the narrower shaft half (hammer shaft, drill grip, spoon/fork shaft, clamp handle)
        on_handle = (g_proj >= mid - 0.015) if (w_pos <= w_neg) else (g_proj <= mid + 0.015)
    return bool(on_handle), float(g_proj - mid)


def run_suite2(num_episodes: int = 12, num_objects: int = 5):
    env = gym.make(
        "SurfGraspTabletop-v0",
        num_envs=1,
        suite="part",
        num_objects=num_objects,
        obs_mode="rgb+depth+segmentation",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
    )
    u = env.unwrapped
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    ren = CounterfactualRenderer(width=320, height=240)
    critic = CounterfactualVLMCritic()

    methods = ["geom_only", "rgb_2d_overlay", "pc_critic", "ours_3dgs_cf"]
    records = {m: [] for m in methods}
    t_all = time.time()

    try:
        for ep in range(num_episodes):
            env.reset(seed=100 + ep)
            scan = u.scan_multiview_rgbd(num_views=24)
            gs_map = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
            meta = scan["actor_meta"]

            # Choose a functional-part target present in PART_SPECS (prioritize mugs/tools!)
            priority = ["025_mug", "048_hammer", "035_power_drill", "024_bowl", "037_scissors", "051_large_clamp", "019_pitcher_base", "030_fork", "031_spoon", "032_knife"]
            target_aid = None
            for pref in priority:
                for aid, m in meta.items():
                    if m["name"] == pref and int(gs_map.get_object_mask(aid).sum()) >= 80:
                        target_aid = aid
                        break
                if target_aid is not None:
                    break
            if target_aid is None:
                target_aid = next(iter(meta.keys()))

            t_name = meta[target_aid]["name"]
            spec = PART_SPECS.get(t_name, {"prompt": f"Grasp {t_name} cleanly on its handle.", "part_name": "handle"})
            print(f"\n[Suite-2 Ep {ep:02d}/{num_episodes:02d}] target={t_name} ({spec['part_name']})", flush=True)

            # Pure geometric baseline: standard CoM-centered grasp synthesis (no task/part awareness!)
            cands_geom, g_geom_ms = gen.synthesize(gs_map, target_aid, top_k=6, part_diverse=False)
            # Task-diverse candidate pool covering handle, rim, and body for visual critic ranking
            cands_base, g_ms = gen.synthesize(gs_map, target_aid, top_k=6, part_diverse=True)
            if not cands_base:
                continue

            # Rank with 2D RGB Overlay (PIVOT/MOKA-style), PC-Critic, & 3DGS-Critic on the EXACT same candidate pool
            cands_2d, _, info_2d = critic.rank_grasps_2d_overlay(
                scan["rgbs"][0], scan["K"], scan["c2w_list"][0], cands_base, spec["prompt"], max_k=4
            )
            cands_pc, grid_pc, info_pc = critic.rank_grasps(ren, gs_map, cands_base, spec["prompt"], render_mode="pointcloud", max_k=4)
            cands_gs, grid_gs, info_gs = critic.rank_grasps(ren, gs_map, cands_base, spec["prompt"], render_mode="3dgs", max_k=4)

            if ep == 0 and grid_gs is not None and grid_pc is not None:
                cv2.imwrite(os.path.join(REPO_ROOT, "outputs", "suite2_cf_3dgs_ep0.jpg"), cv2.cvtColor(grid_gs, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                cv2.imwrite(os.path.join(REPO_ROOT, "outputs", "suite2_cf_pc_ep0.jpg"), cv2.cvtColor(grid_pc, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            method_cands = {
                "geom_only": (cands_geom if cands_geom else cands_base, g_geom_ms),
                "rgb_2d_overlay": (cands_2d, g_ms + info_2d["render_ms"] + info_2d["vlm_ms"]),
                "pc_critic": (cands_pc, g_ms + info_pc["render_ms"] + info_pc["vlm_ms"]),
                "ours_3dgs_cf": (cands_gs, g_ms + info_gs["render_ms"] + info_gs["vlm_ms"]),
            }

            for m in methods:
                mcands, total_ms = method_cands[m]
                np.random.seed(100 + ep)
                env.reset(seed=100 + ep)
                meta_fresh = u.get_actor_metadata()
                exec_info = {"ik_found": False, "grasp_success": False, "lift_height_m": 0.0, "non_target_displacement_m": 0.0, "collision_free_exec": True}
                chosen_cand = mcands[0]
                for ci, cand in enumerate(mcands[:3]):
                    if ci > 0:
                        env.reset(seed=100 + ep)
                    exec_info, _ = u.execute_grasp(cand, target_actor_id=target_aid)
                    if exec_info["ik_found"]:
                        chosen_cand = cand
                        break

                part_ok, part_metric = check_part_accuracy(t_name, chosen_cand.position, meta_fresh[target_aid])
                task_sr = bool(part_ok and exec_info["grasp_success"])
                records[m].append({
                    "ep": ep, "target": t_name, "part": spec["part_name"],
                    "part_acc": part_ok, "gsr": bool(exec_info["grasp_success"]),
                    "coll_free": bool(exec_info["collision_free_exec"]),
                    "task_sr": task_sr, "ms": float(total_ms),
                })
                print(
                    f"  {m:14s} | PartAcc={str(part_ok):5s} | GSR={str(exec_info['grasp_success']):5s} | TaskSR={str(task_sr):5s} | {total_ms:6.1f} ms",
                    flush=True,
                )
    finally:
        ren.close()
        env.close()

    print("\n" + "=" * 86)
    print(f"SUITE-2 TASK-ORIENTED PART-GRASPING BENCHMARK ({num_episodes} episodes, total {time.time() - t_all:.1f}s)")
    print("=" * 86)
    print(f"{'Method':<16s} | {'Part-Acc (%)':>12s} | {'GSR (%)':>8s} | {'Task-SR (%)':>11s} | {'Coll-Free (%)':>13s} | {'Time (ms)':>9s}")
    print("-" * 86)
    summary = {}
    for m in methods:
        rs = records[m]
        n = max(len(rs), 1)
        pa = 100.0 * sum(r["part_acc"] for r in rs) / n
        gsr = 100.0 * sum(r["gsr"] for r in rs) / n
        tsr = 100.0 * sum(r["task_sr"] for r in rs) / n
        cf = 100.0 * sum(r["coll_free"] for r in rs) / n
        tms = float(np.mean([r["ms"] for r in rs]))
        summary[m] = {"part_acc": pa, "gsr": gsr, "task_sr": tsr, "coll_free": cf, "ms": tms}
        print(f"{m:<16s} | {pa:11.1f}% | {gsr:7.1f}% | {tsr:10.1f}% | {cf:12.1f}% | {tms:8.1f}")
    print("=" * 86)

    out_json = os.path.join(REPO_ROOT, "outputs", f"suite2_parts_{num_episodes}ep.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--num_objects", type=int, default=5)
    args = p.parse_args()
    run_suite2(num_episodes=args.episodes, num_objects=args.num_objects)
