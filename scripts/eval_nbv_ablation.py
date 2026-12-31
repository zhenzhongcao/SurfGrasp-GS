#!/usr/bin/env python3
"""Core Innovation #3 Ablation: Uncertainty-Guided Active Next-Best-View (NBV) on Occluded Tabletops.

Realistic single-side partial observation scenario:
  - Initial scan captures ONLY 4 front-side RGB-D views (azimuth in [-45°, +45°]), leaving
    every object's backside completely occluded/unseen.
  - Compares 3 view-budget policies on IDENTICAL 12 cluttered YCB episodes:
      1. front_4_only   : 4 front views only (partial backside missing)
      2. front_4_rand2  : 4 front views + 2 random hemisphere views
      3. front_4_nbv2   : 4 front views + 2 Active NBV views (selected via 3DGS opacity/flatness/coverage uncertainty)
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
from grasp import GaussianGraspGenerator
from critic import ActiveNBVPlanner


def _merge_scans(s1: dict, s2: dict) -> dict:
    return {
        "rgbs": np.concatenate([s1["rgbs"], s2["rgbs"]], axis=0),
        "depths": np.concatenate([s1["depths"], s2["depths"]], axis=0),
        "seg_ids": np.concatenate([s1["seg_ids"], s2["seg_ids"]], axis=0),
        "K": s1["K"],
        "c2w_list": np.concatenate([s1["c2w_list"], s2["c2w_list"]], axis=0),
        "actor_meta": s1["actor_meta"],
    }


def run_nbv_ablation(num_episodes: int = 12, num_objects: int = 6):
    env = gym.make(
        "SurfGraspTabletop-v0",
        num_envs=1,
        suite="clutter",
        num_objects=num_objects,
        obs_mode="rgb+depth+segmentation",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
    )
    u = env.unwrapped
    gen = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    nbv = ActiveNBVPlanner(num_sectors=12, radius=0.52, elev_deg=38.0)

    methods = ["front_2_only", "front_2_rand2", "front_2_viewgap2", "front_2_nbv2"]
    records = {m: [] for m in methods}
    t_all = time.time()

    center = np.array([0.01, 0.0, 0.06], dtype=np.float64)
    # Harsh realistic 2-view front stereo observation (azimuth -12 deg, +12 deg -> >260 deg backside unseen!)
    front_eyes = [
        center + 0.54 * np.array([np.cos(np.deg2rad(34)) * np.cos(az), np.cos(np.deg2rad(34)) * np.sin(az), np.sin(np.deg2rad(34))])
        for az in np.deg2rad([-12.0, 12.0])
    ]

    try:
        for ep in range(num_episodes):
            seed = 300 + ep
            rng = np.random.default_rng(seed)
            env.reset(seed=seed)
            scan_4 = u.scan_custom_eyes(front_eyes, target=center)
            gs_4 = build_surface_gs_from_scan(scan_4, iters=380, flatness_weight=0.15)
            meta = scan_4["actor_meta"]
            target_aid = min(meta.keys(), key=lambda aid: float(np.linalg.norm(meta[aid]["position"][:2])))
            t_name = meta[target_aid]["name"]
            n_gs_4 = int(gs_4.get_object_mask(target_aid).sum())

            # +2 Random views
            rand_azs = rng.uniform(-np.pi, np.pi, size=2)
            rand_eyes = [
                center + 0.54 * np.array([np.cos(np.deg2rad(38)) * np.cos(az), np.cos(np.deg2rad(38)) * np.sin(az), np.sin(np.deg2rad(38))])
                for az in rand_azs
            ]
            scan_r2 = _merge_scans(scan_4, u.scan_custom_eyes(rand_eyes, target=center))
            gs_r2 = build_surface_gs_from_scan(scan_r2, iters=450, flatness_weight=0.15)
            n_gs_r2 = int(gs_r2.get_object_mask(target_aid).sum())

            # +2 Pure Geometric Max-View-Gap NBV views (ignores 3DGS opacity/flatness/sparsity)
            obs_cams = scan_4["c2w_list"][:, :3, 3]
            vg_eyes, vg_info = nbv.select_viewgap_eyes(gs_4, target_aid, obs_cams, num_views=2)
            scan_vg = _merge_scans(scan_4, u.scan_custom_eyes(vg_eyes, target=vg_info["center"]))
            gs_vg = build_surface_gs_from_scan(scan_vg, iters=450, flatness_weight=0.15)
            n_gs_vg = int(gs_vg.get_object_mask(target_aid).sum())

            # +2 Active NBV views selected from 3DGS opacity/flatness/coverage uncertainty!
            nbv_eyes, unc_info = nbv.select_nbv_eyes(gs_4, target_aid, obs_cams, num_views=2)
            scan_n2 = _merge_scans(scan_4, u.scan_custom_eyes(nbv_eyes, target=unc_info["center"]))
            gs_n2 = build_surface_gs_from_scan(scan_n2, iters=450, flatness_weight=0.15)
            n_gs_n2 = int(gs_n2.get_object_mask(target_aid).sum())

            print(
                f"\n[NBV Ep {ep:02d}/{num_episodes:02d}] target={t_name:20s} | target_gs: 2v={n_gs_4} -> rand2={n_gs_r2} -> vg2={n_gs_vg} -> nbv2={n_gs_n2} (init_unc={unc_info['mean_uncertainty']:.2f})",
                flush=True,
            )

            maps = {
                "front_2_only": (gs_4, n_gs_4),
                "front_2_rand2": (gs_r2, n_gs_r2),
                "front_2_viewgap2": (gs_vg, n_gs_vg),
                "front_2_nbv2": (gs_n2, n_gs_n2),
            }
            for m in methods:
                gm, n_tgs = maps[m]
                cands, _ = gen.synthesize(gm, target_aid, top_k=6)
                env.reset(seed=seed)
                exec_info = {"ik_found": False, "grasp_success": False, "collision_free_exec": True, "non_target_displacement_m": 0.0}
                for ci, cand in enumerate(cands[:3]):
                    if ci > 0:
                        env.reset(seed=seed)
                    exec_info, _ = u.execute_grasp(cand, target_actor_id=target_aid)
                    if exec_info["ik_found"]:
                        break
                clean_sr = bool(exec_info["grasp_success"] and exec_info["collision_free_exec"])
                records[m].append({
                    "ep": ep, "target": t_name, "target_gs": n_tgs,
                    "gsr": bool(exec_info["grasp_success"]),
                    "coll_free": bool(exec_info["collision_free_exec"]),
                    "clean_sr": clean_sr,
                })
                print(f"  {m:15s} | GSR={str(exec_info['grasp_success']):5s} | CF={str(exec_info['collision_free_exec']):5s} | Clean={str(clean_sr):5s} | target_gs={n_tgs}", flush=True)
    finally:
        env.close()

    print("\n" + "=" * 84)
    print(f"ACTIVE NBV PARTIAL-VIEW ABLATION ({num_episodes} occluded episodes, {time.time() - t_all:.1f}s)")
    print("=" * 84)
    print(f"{'View Policy':<16s} | {'Mean Target GS':>14s} | {'GSR (%)':>8s} | {'Coll-Free (%)':>13s} | {'Clean-SR (%)':>12s}")
    print("-" * 84)
    summary = {}
    for m in methods:
        rs = records[m]
        n = max(len(rs), 1)
        mgs = float(np.mean([r["target_gs"] for r in rs]))
        gsr = 100.0 * sum(r["gsr"] for r in rs) / n
        cf = 100.0 * sum(r["coll_free"] for r in rs) / n
        csr = 100.0 * sum(r["clean_sr"] for r in rs) / n
        summary[m] = {"mean_target_gs": mgs, "gsr": gsr, "coll_free": cf, "clean_sr": csr}
        print(f"{m:<16s} | {mgs:14.0f} | {gsr:7.1f}% | {cf:12.1f}% | {csr:11.1f}%")
    print("=" * 84)

    out_json = os.path.join(REPO_ROOT, "outputs", f"nbv_ablation_{num_episodes}ep.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--num_objects", type=int, default=6)
    args = p.parse_args()
    run_nbv_ablation(num_episodes=args.episodes, num_objects=args.num_objects)
