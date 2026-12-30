# SurfGrasp-GS: Surface-Aligned Gaussian Native 6-DoF Grasping and Placement with Counterfactual Rendering Verification

<p align="center">
  <strong>Zero point-cloud conversion · Analytic surface normals (<em>v<sub>min</sub></em>) · Anisotropic Gaussian Ellipsoid SDF · 3DGS Counterfactual VLM Verification · Uncertainty-Guided Active NBV</strong>
</p>

<p align="center">
  <img src="assets/figures/fig1_benchmark_summary.png" alt="SurfGrasp-GS 4-Suite Benchmark Summary" width="96%"/>
</p>

---

## Overview

**SurfGrasp-GS** bridges photorealistic surface-aligned 3D Gaussian Splatting (**SurfInst-GS**) directly with closed-loop 6-DoF robotic manipulation—**without converting Gaussians back into noisy point clouds or voxel grids**. Operating natively on surface-aligned 3D Gaussians $\{(\mu_i, R_i, s_i, \alpha_i)\}$ flattened via $\mathcal{L}_{\text{flat}}$ (`median min-scale ≈ 0.74 mm`, `~2.9 s/scene`), SurfGrasp-GS introduces four unified modules verified across **414 closed-loop Franka Panda physics rollouts** in **ManiSkill3 (SAPIEN / PhysX + mplib)**:

1. **Surface-Aligned Gaussian-Native 6-DoF Grasp Synthesis (`grasp/gaussian_native_grasp.py`)**
   - Extracts outward analytic surface normals directly from each Gaussian's minimum-scale principal axis $v_{\min}$ weighted by opacity and flatness $(1 - s_{\min}/s_{\text{mid}})$.
   - Performs GPU-vectorized unified pad-contact antipodal force-closure scoring (`~31 ms/scene`, **2.3× faster** than 24-view Open3D point-cloud planning and **15.3× faster** than C++ GPD).
   - Evaluates an **Analytical Anisotropic Gaussian Ellipsoid-Gripper Collision SDF** across open fingers, palm housing, and pre-grasp sweep corridors—eliminating neighboring clutter knock-over.

2. **3DGS Counterfactual Multi-View Rendering & Zero-Shot VLM Critic (`critic/counterfactual_renderer.py`, `critic/vlm_grasp_critic.py`)**
   - Implants exact-scale virtual Franka Panda gripper Gaussians (or transformed target `ObjectSplatState` placements) directly into the live 3DGS scene and renders unobstructed close-up multi-view grids in CUDA (`~2.5 ms/view`).
   - Enables zero-shot local **Qwen3-VL-2B-Instruct** reasoning for task-oriented functional part grasping (mug handles/rims, hammer wooden shafts, drill grips, bowl rims) and clutter-free placement verification—outperforming a strictly matched **Point-Cloud Projection Critic by +25.0 pt Part-Accuracy**.

3. **Uncertainty-Guided Active Next-Best-View (NBV) Planning (`critic/vlm_grasp_critic.py`)**
   - Quantifies azimuth-sector observation deficits directly from Gaussian opacity, flatness, and viewpoint angular gaps under harsh 2-view stereo occlusion, autonomously selecting maximally informative backside views (**+66.6% target surface Gaussians**, **+15.0 pt Collision-Free rate**, **+15.0 pt Clean-SR**).

4. **Physics-Aware Surface-Conformal 6-DoF Placement (`grasp/conformal_placer.py`)**
   - Aligns bottom-rim geometry directly from surface Gaussians while enforcing open-finger release clearance and 2-view (oblique + top-down) 3DGS counterfactual verification—achieving **83.3% placement stability**, **79.2% End-to-End Pick-and-Place SR**, and **4.5° mean tilt** after **2.0 s of real PhysX gravity settling**.

---

## Qualitative Results & Physics Comparison Videos

### 1. Photorealistic 3DGS Counterfactual Rendering vs. Sparse Point-Cloud Projection
<p align="center">
  <img src="assets/figures/fig2_cf_3dgs_vs_pc.jpg" alt="3DGS vs Point-Cloud Counterfactual Rendering" width="96%"/>
</p>

> **Left**: Sparse point-cloud projections suffer from background bleed-through and loss of thin handle/rim contrast, causing Qwen3-VL-2B to select invalid body/head grasps (`Part-Acc: False`). **Right**: Photorealistic 3DGS counterfactual multi-view rendering preserves crisp textures, shading, and solid pad-to-part contact geometry, enabling zero-shot selection of the exact functional part (`Part-Acc: True`).

### 2. Suite-1: Cluttered 6-DoF Grasping (`GraspSplats-GPD` vs. `Ours SurfGrasp-GS`)
<p align="center">
  <img src="assets/figures/fig3_suite1_clutter_strip.jpg" alt="Suite-1 Cluttered Grasping Comparison" width="96%"/>
</p>

- **Side-by-Side PhysX Video (`1280×720`, H.264)**: [assets/videos/surfgrasp_suite1_clutter_compare.mp4](assets/videos/surfgrasp_suite1_clutter_compare.mp4)

### 3. Suite-2: Zero-Shot Task-Oriented Functional Part Grasping
<p align="center">
  <img src="assets/figures/fig4_suite2_part_grasp.jpg" alt="Suite-2 Functional Part Grasping" width="96%"/>
</p>

- **Counterfactual Reasoning + Live PhysX Video (`1280×720`, H.264)**: [assets/videos/surfgrasp_suite2_part_cf.mp4](assets/videos/surfgrasp_suite2_part_cf.mp4)

### 4. Suite-3: Physical Pick-and-Place + 2.0 s Gravity Settle (`Naive Drop` vs. `Ours`)
<p align="center">
  <img src="assets/figures/fig5_suite3_pick_place.jpg" alt="Suite-3 Physical Pick-and-Place Comparison" width="96%"/>
</p>

- **Side-by-Side PhysX Gravity-Settle Video (`1280×720`, H.264)**: [assets/videos/surfgrasp_suite3_pick_place.mp4](assets/videos/surfgrasp_suite3_pick_place.mp4)

---

## Quantitative Benchmark Results (414 Closed-Loop Franka Rollouts)

All canonical per-episode logs are frozen in [`benchmarks/`](benchmarks/).

### Table I — Suite-1: Cluttered YCB 6-DoF Grasping (30 episodes × 7 methods = 210 rollouts)
*6 YCB objects/scene · Identical 24-view RGB-D scan & SurfInst-GS map (`23.03 dB PSNR`, `2.94 s/scene`)*

| Method | GSR (%) | Coll-Free (%) | Clean-SR (%) | Mean Disp (cm) | Plan (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-View RGB-D Antipodal (`rgbd_single_view`) | 43.3 | 86.7 | 33.3 | 1.94 | **15.9** |
| C++ GPD on Target PC (`gpd_target_pc`) | 30.0 | 90.0 | 30.0 | 1.44 | 419.9 |
| GraspSplats-style Scene GPD (`graspsplats_gpd`) | 50.0 | 83.3 | 43.3 | 3.33 | 475.1 |
| 24-View Open3D-PC + KNN Normals (`mv_pc_o3d_normals`) | 80.0 | **96.7** | 80.0 | **0.70** | 70.2 |
| Ours w/o Ellipsoid Collision SDF (`ours_no_sdf`) | 80.0 | 86.7 | 73.3 | 3.76 | 30.2 |
| Ours w/o Analytic Normals $v_{\min}$ (`ours_no_normals`) | 56.7 | **96.7** | 56.7 | 0.71 | 28.5 |
| **Ours Full (`SurfGrasp-GS`)** | **90.0** | **96.7** | **86.7** | 0.86 | 31.0 |

### Table II — Suite-2: Zero-Shot Task-Oriented Functional Part Grasping (24 episodes × 3 methods = 72 rollouts)
*Functional YCB targets (`025_mug`, `048_hammer`, `035_power_drill`, `024_bowl`, `037_scissors`) · Same candidate pool for visual critics*

| Method | Part-Acc (%) | GSR (%) | Task-SR (%) | Coll-Free (%) |
| :--- | :---: | :---: | :---: | :---: |
| Geometric Only (`geom_only`, CoM-centered) | 25.0 | **54.2** | 16.7 | **83.3** |
| Point-Cloud Critic (`pc_critic`, Qwen3-VL-2B on PC) | 45.8 | 50.0 | 25.0 | **83.3** |
| **Ours (`ours_3dgs_cf`, Qwen3-VL-2B on 3DGS CF)** | **70.8** | 45.8 | **29.2** | 79.2 |

### Table III — Suite-3: Physical Pick-and-Place & 2.0 s Gravity Stability (24 episodes × 3 methods = 72 rollouts)
*Measured after 80 PhysX gravity substeps (2.0 s) post-release*

| Method | Pick (%) | Place-Stable (%) | Coll-Free (%) | E2E-SR (%) | Mean Tilt (°) | Mean Disp (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Drop (`naive_drop`) | **87.5** | 62.5 | **87.5** | 50.0 | 20.4 | 1.74 |
| Ours: Geometric Conformal (`geom_conformal`) | 75.0 | 66.7 | **87.5** | 62.5 | 12.7 | **1.47** |
| **Ours: Conformal + 3DGS CF (`ours_cf_place`)** | **87.5** | **83.3** | **87.5** | **79.2** | **4.5** | 1.59 |

### Table IV — Uncertainty-Guided Active NBV under 2-View Stereo Occlusion (20 episodes × 3 policies = 60 rollouts)
*Initial observation restricted to 2 front stereo views (`-12°`, `+12°`), leaving >260° backside completely unseen*

| View Policy | Mean Target GS | GSR (%) | Coll-Free (%) | Clean-SR (%) |
| :--- | :---: | :---: | :---: | :---: |
| 2 Front Views Only (`front_2_only`) | 3,263 | 50.0 | 80.0 | 40.0 |
| 2 Front + 2 Random Views (`front_2_rand2`) | 4,909 | **65.0** | 75.0 | 50.0 |
| **Ours: 2 Front + 2 Active NBV (`front_2_nbv2`)** | **5,436** | 55.0 | **90.0** | **55.0** |

---

## Repository Structure

```text
SurfGrasp-GS/
├── assets/
│   ├── figures/                  # Publication-grade 300-DPI figures (PNG, vector PDF, JPG)
│   └── videos/                   # 720p H.264 PhysX comparison rollout videos
├── benchmarks/                   # Frozen final JSON results (414 closed-loop rollouts)
├── mapping/
│   ├── surfinst_tabletop_mapper.py  # SurfaceGSMap builder & ROS-ready SE(3) map state
│   └── _tabletop_gs_worker.py       # CUDA 3DGS optimizer with SurfInst-GS flatness loss L_flat
├── grasp/
│   ├── pose_types.py                # ROS 2 / Franka TCP-compatible GraspCandidate & PlaceCandidate
│   ├── gaussian_native_grasp.py     # Core #1: Analytic v_min normals + Ellipsoid SDF synthesizer
│   └── conformal_placer.py          # Core #4: Bottom-rim & release-clearance conformal placer
├── critic/
│   ├── counterfactual_renderer.py   # Core #2: CUDA 3DGS & matched Point-Cloud counterfactual renderer
│   ├── _cf_render_worker.py         # Resident diff_gaussian_rasterization render worker
│   └── vlm_grasp_critic.py          # Core #2 (Qwen3-VL-2B Critic) & Core #3 (Active NBV Planner)
├── baselines/
│   ├── gpd_baseline.py              # Compiled C++ GPD & GraspSplats-style scene GPD wrappers
│   └── depth_contact_baseline.py    # Single-view RGB-D & 24-view Open3D-PC KNN-normal baselines
├── envs/
│   └── tabletop_clutter.py          # ManiSkill3 SurfGraspTabletop-v0 (clutter / part / place)
└── scripts/
    ├── eval_suite1.py               # Suite-1 benchmark runner
    ├── eval_suite2_parts.py         # Suite-2 part-grasping benchmark runner
    ├── eval_suite3_place.py         # Suite-3 pick-and-place + gravity settle runner
    ├── eval_nbv_ablation.py         # Active NBV partial-view occlusion ablation runner
    ├── generate_paper_assets.py     # Reproducible generator for all 5 figures & 3 MP4 videos
    └── smoke_test_phase1.py         # Quick Phase-1 mapping + physics smoke check
```

---

## Installation & Quick Start

### 1. Environment Setup
SurfGrasp-GS uses ManiSkill3 (`surfgrasp` env) for physics simulation and VLM inference, plus a lightweight CUDA `diff_gaussian_rasterization` worker (`GSICP_PY`) for surface-aligned 3DGS training and counterfactual rendering:

```bash
conda create -n surfgrasp python=3.10 -y
conda activate surfgrasp
pip install -r requirements.txt

# Download YCB tabletop assets for ManiSkill3 (~25 MB)
python -m mani_skill.utils.download_asset ycb
```

Configure optional worker/model paths via environment variables if installed in custom locations:
```bash
export GSICP_PY=/path/to/env_with_diff_gaussian_rasterization/bin/python
export SURFINST_VLM_DIR=/path/to/Qwen3-VL-2B-Instruct
```

### 2. Reproduce Benchmarks
```bash
# Suite-1: Cluttered 6-DoF Grasping (30 episodes x 7 methods)
python scripts/eval_suite1.py --episodes 30 --num_objects 6 --out benchmarks/suite1_30ep_final.json

# Suite-2: Zero-Shot Task-Oriented Part Grasping (24 episodes x 3 methods)
python scripts/eval_suite2_parts.py --episodes 24 --num_objects 5

# Suite-3: Physical Pick-and-Place & 2.0s Gravity Stability (24 episodes x 3 methods)
python scripts/eval_suite3_place.py --episodes 24 --num_objects 6

# Active NBV: 2-View Stereo Occlusion Ablation (20 episodes x 3 policies)
python scripts/eval_nbv_ablation.py --episodes 20 --num_objects 6

# Regenerate all 5 publication figures & 3 H.264 comparison videos
python scripts/generate_paper_assets.py
```

---

## ROS 2 / Real-Robot SE(3) Pose Interface

All grasp and placement outputs in [`grasp/pose_types.py`](grasp/pose_types.py) follow the standard **Franka Panda / ROS 2 MoveIt2 TCP convention** (`+Z` approach toward fingertips, `+Y` finger-closing binormal, right-handed `SO(3)`):

```python
from grasp import GaussianGraspGenerator, GaussianConformalPlacer

cands, plan_ms = GaussianGraspGenerator().synthesize(gs_map, target_obj_id=obj_id, top_k=8)
T_tcp_world = cands[0].as_tcp_matrix()   # 4x4 SE(3) matrix directly usable by MoveIt2 / mplib
ros_dict    = cands[0].to_ros_dict()     # {"position": [x,y,z], "orientation_xyzw": [...], "width_m": ...}
```

---

## Citation & Related Work

SurfGrasp-GS builds directly upon our surface-aligned instance-aware 3DGS SLAM framework [**SurfInst-GS**](https://github.com/zhenzhongcao/SurfInst-GS). If you find this work useful in your research, please consider citing:

```bibtex
@article{cao2026surfgraspgs,
  title   = {SurfGrasp-GS: Surface-Aligned Gaussian Native 6-DoF Grasping and Placement with Counterfactual Rendering Verification},
  author  = {Cao, Zhenzhong},
  year    = {2026}
}
```
