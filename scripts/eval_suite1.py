#!/usr/bin/env python3
"""Suite-1 Cluttered YCB Tabletop Closed-Loop Physics Benchmark.

Evaluates baselines and our Surface-Aligned Gaussian-Native 6-DoF Grasp Generator
on IDENTICAL scenes (same seed, same 6-object YCB clutter, same SurfInst-GS 3DGS map):
  1. gpd_target_pc   : Compiled C++ GPD on isolated target point cloud
  2. graspsplats_gpd : Scene-aware C++ GPD (GraspSplats protocol: full local scene cloud)
  3. ours_no_sdf     : Ablation — Gaussian-Native w/o Analytical Ellipsoid Collision SDF
  4. ours_no_normals : Ablation — Gaussian-Native w/o Analytic Surface Normals (v_min)
  5. ours_full       : Ours Full — Surface-Aligned Normals + Ellipsoid SDF + Mass Enclosure

Metrics:
  - GSR (%)         : Grasp Success Rate (target lifted >= 8 cm & held under gravity)
  - Coll-Free (%)   : Non-target clutter displacement < 4 cm
  - Clean-SR (%)    : GSR AND Coll-Free (simultaneously lifted cleanly without knocking clutter!)
  - Plan (ms)       : Grasp synthesis runtime per episode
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

import envs  # registers SurfGraspTabletop-v0
from mapping import build_surface_gs_from_scan
from baselines import (
    synthesize_gpd_baseline,
    synthesize_single_view_rgbd_baseline,
    synthesize_mv_pc_baseline,
    synthesize_contact_graspnet_sv,
    synthesize_contact_graspnet_gs,
    synthesize_graspgen_sv,
    synthesize_graspgen_gs,
)
from grasp import GaussianGraspGenerator


def run_benchmark(
    num_episodes: int = 30,
    num_objects: int = 6,
    suite: str = "clutter",
    methods=None,
    save_visual_ep: int = 0,
    out_json: str = "",
    merge_into: str = "",
):
    if methods is None:
        methods = [
            "rgbd_single_view",
            "gpd_target_pc",
            "graspsplats_gpd",
            "contact_graspnet_sv",
            "contact_graspnet_gs",
            "graspgen_sv",
            "graspgen_gs",
            "mv_pc_o3d_normals",
            "ours_no_sdf",
            "ours_no_normals",
            "ours_full",
        ]

    gen_full = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=True)
    gen_no_sdf = GaussianGraspGenerator(use_surface_normals=True, use_ellipsoid_sdf=False)
    gen_no_nrm = GaussianGraspGenerator(use_surface_normals=False, use_ellipsoid_sdf=True)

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

    records = {m: [] for m in methods}
    map_psnrs, map_times = [], []
    vis_panels = {}

    t_all = time.time()
    try:
        for ep in range(num_episodes):
            # Build SurfInst-GS map ONCE per episode seed so every method sees the EXACT same 3DGS map!
            env.reset(seed=ep)
            scan = u.scan_multiview_rgbd(num_views=24)
            gs_map = build_surface_gs_from_scan(scan, iters=600, flatness_weight=0.15)
            map_psnrs.append(gs_map.psnr_db)
            map_times.append(gs_map.map_time_s)

            meta = scan["actor_meta"]
            # Choose deterministic target object (most central graspable object in clutter)
            target_aid = min(meta.keys(), key=lambda aid: float(np.linalg.norm(meta[aid]["position"][:2])))
            target_name = meta[target_aid]["name"]
            n_t = int(gs_map.get_object_mask(target_aid).sum())
            print(f"\n[Ep {ep:02d}/{num_episodes:02d}] target=#{target_aid} {target_name:20s} ({n_t:,} gs, PSNR={gs_map.psnr_db:.1f}dB)", flush=True)

            for m in methods:
                # Plan grasps on the exact same 24-view RGB-D scan / SurfaceGSMap
                if m == "rgbd_single_view":
                    cands, plan_ms = synthesize_single_view_rgbd_baseline(scan, target_aid, top_k=8)
                elif m == "mv_pc_o3d_normals":
                    cands, plan_ms = synthesize_mv_pc_baseline(scan, target_aid, top_k=8)
                elif m == "gpd_target_pc":
                    cands, plan_ms = synthesize_gpd_baseline(gs_map, target_aid, top_k=8, scene_collision_aware=False)
                elif m == "graspsplats_gpd":
                    cands, plan_ms = synthesize_gpd_baseline(gs_map, target_aid, top_k=8, scene_collision_aware=True)
                elif m == "contact_graspnet_sv":
                    cands, plan_ms = synthesize_contact_graspnet_sv(scan, target_aid, top_k=8)
                elif m == "contact_graspnet_gs":
                    cands, plan_ms = synthesize_contact_graspnet_gs(gs_map, scan, target_aid, top_k=8)
                elif m == "graspgen_sv":
                    cands, plan_ms = synthesize_graspgen_sv(scan, target_aid, top_k=8)
                elif m == "graspgen_gs":
                    cands, plan_ms = synthesize_graspgen_gs(gs_map, scan, target_aid, top_k=8)
                elif m == "ours_no_sdf":
                    cands, plan_ms = gen_no_sdf.synthesize(gs_map, target_aid, top_k=8)
                elif m == "ours_no_normals":
                    cands, plan_ms = gen_no_nrm.synthesize(gs_map, target_aid, top_k=8)
                elif m == "ours_full":
                    cands, plan_ms = gen_full.synthesize(gs_map, target_aid, top_k=8)
                else:
                    raise ValueError(f"Unknown method: {m}")

                # Execute on fresh identical physics state (reset same seed)
                env.reset(seed=ep)
                exec_info = {
                    "ik_found": False, "grasp_success": False,
                    "lift_height_m": 0.0, "non_target_displacement_m": 0.0,
                    "collision_free_exec": True, "notes": "no_cands",
                }
                snaps = {}
                want_vis = (ep == save_visual_ep) and (m in ("graspsplats_gpd", "ours_full"))
                for ci, cand in enumerate(cands[:3]):
                    # Reset before retrying a second candidate if first IK failed mid-motion
                    if ci > 0:
                        env.reset(seed=ep)
                    exec_info, snaps = u.execute_grasp(cand, target_actor_id=target_aid, capture_snapshots=want_vis)
                    if exec_info["ik_found"]:
                        break

                if want_vis and snaps:
                    vis_panels[m] = (target_name, exec_info, snaps)

                clean_sr = bool(exec_info["grasp_success"] and exec_info["collision_free_exec"])
                rec = {
                    "ep": ep,
                    "target": target_name,
                    "plan_ms": float(plan_ms),
                    "n_cands": len(cands),
                    "ik_found": bool(exec_info["ik_found"]),
                    "gsr": bool(exec_info["grasp_success"]),
                    "coll_free": bool(exec_info["collision_free_exec"]),
                    "clean_sr": clean_sr,
                    "lift_m": float(exec_info["lift_height_m"]),
                    "other_disp_m": float(exec_info["non_target_displacement_m"]),
                }
                records[m].append(rec)
                print(
                    f"  {m:16s} | GSR={str(rec['gsr']):5s} | CF={str(rec['coll_free']):5s} | Clean={str(clean_sr):5s} "
                    f"| lift={rec['lift_m']:+.3f}m | disp={rec['other_disp_m']:.3f}m | {plan_ms:5.1f} ms",
                    flush=True,
                )
    finally:
        env.close()

    # Save visual comparison strip if captured
    if vis_panels:
        rows = []
        for m in ("graspsplats_gpd", "ours_full"):
            if m not in vis_panels:
                continue
            t_name, einfo, snaps = vis_panels[m]
            imgs = []
            for k in ("before", "pre_grasp", "grasp", "lifted"):
                if k in snaps:
                    im = snaps[k].copy()
                    cv2.rectangle(im, (8, 8), (330, 42), (15, 23, 42), -1)
                    lbl = f"{m} | {k.upper()} | SR={einfo['grasp_success']}"
                    col = (52, 211, 153) if m == "ours_full" else (251, 191, 36)
                    cv2.putText(im, lbl[:34], (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
                    imgs.append(im)
            if imgs:
                rows.append(np.hstack(imgs))
        if rows:
            # Pad rows to same width if one ended early
            max_w = max(r.shape[1] for r in rows)
            padded = []
            for r in rows:
                if r.shape[1] < max_w:
                    pad = np.full((r.shape[0], max_w - r.shape[1], 3), 20, dtype=np.uint8)
                    r = np.hstack([r, pad])
                padded.append(r)
            out_img = os.path.join(REPO_ROOT, "outputs", f"suite1_compare_ep{save_visual_ep}.jpg")
            cv2.imwrite(out_img, cv2.cvtColor(np.vstack(padded), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            print(f"\n[Visual] Saved comparison strip -> {out_img}")

    # Print Table I Summary
    print("\n" + "=" * 92)
    print(f"SUITE-1 CLUTTERED YCB BENCHMARK ({num_episodes} episodes, {num_objects} objs/scene, total {time.time() - t_all:.1f}s)")
    print(f"SurfInst-GS Tabletop Map: mean PSNR = {np.mean(map_psnrs):.2f} dB | mean time = {np.mean(map_times):.2f} s/scene")
    print("=" * 92)
    print(f"{'Method':<18s} | {'GSR (%)':>8s} | {'Coll-Free (%)':>13s} | {'Clean-SR (%)':>12s} | {'Mean Disp (cm)':>14s} | {'Plan (ms)':>9s}")
    print("-" * 92)
    summary = {}
    for m in methods:
        rs = records[m]
        n = max(len(rs), 1)
        gsr = 100.0 * sum(r["gsr"] for r in rs) / n
        cf = 100.0 * sum(r["coll_free"] for r in rs) / n
        csr = 100.0 * sum(r["clean_sr"] for r in rs) / n
        disp_cm = 100.0 * float(np.mean([r["other_disp_m"] for r in rs]))
        pms = float(np.mean([r["plan_ms"] for r in rs]))
        summary[m] = {"gsr": gsr, "coll_free": cf, "clean_sr": csr, "disp_cm": disp_cm, "plan_ms": pms}
        print(f"{m:<18s} | {gsr:7.1f}% | {cf:12.1f}% | {csr:11.1f}% | {disp_cm:13.2f}  | {pms:8.1f}")
    print("=" * 92)

    out_path = out_json or os.path.join(REPO_ROOT, "outputs", f"suite1_{num_episodes}ep.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "suite": suite,
        "num_episodes": num_episodes,
        "num_objects": num_objects,
        "mean_psnr_db": float(np.mean(map_psnrs)),
        "mean_map_time_s": float(np.mean(map_times)),
        "summary": summary,
        "records": records,
    }
    if merge_into and os.path.exists(merge_into):
        with open(merge_into, "r", encoding="utf-8") as f:
            base = json.load(f)
        base.setdefault("summary", {}).update(summary)
        base.setdefault("records", {}).update(records)
        with open(merge_into, "w", encoding="utf-8") as f:
            json.dump(base, f, indent=2)
        print(f"[Merged] {list(summary.keys())} -> {merge_into}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--num_objects", type=int, default=6)
    p.add_argument("--suite", default="clutter")
    p.add_argument("--vis_ep", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--merge_into", default="")
    args = p.parse_args()
    run_benchmark(
        num_episodes=args.episodes,
        num_objects=args.num_objects,
        suite=args.suite,
        methods=args.methods,
        save_visual_ep=args.vis_ep,
        out_json=args.out,
        merge_into=args.merge_into,
    )
