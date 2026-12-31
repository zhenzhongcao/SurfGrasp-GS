# SurfGrasp-GS: Surface-Aligned Gaussian Native 6-DoF Grasping and Placement with Counterfactual Rendering Verification

<p align="center">
  <a href="https://zhenzhongcao.github.io/SurfGrasp-GS/"><strong>Project Page</strong></a> ·
  <a href="docs/assets/SurfGrasp-GS_Paper.pdf"><strong>Paper (IEEE PDF)</strong></a> ·
  <a href="https://drive.google.com/drive/folders/1avQxgWMTOCKY1cPxXlfRBC8KD-_-3SBF?usp=drive_link"><strong>Data &amp; Checkpoints (Google Drive)</strong></a> ·
  <a href="#qualitative-results--physics-comparison-videos"><strong>Videos</strong></a> ·
  <a href="#citation--related-work"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <strong>Training-free · Zero point-cloud conversion · Analytic surface normals (<em>v<sub>min</sub></em>) + Normal-Consistency <em>L<sub>nrm</sub></em> · Anisotropic Gaussian Ellipsoid SDF · 3DGS Counterfactual VLM Critic · Uncertainty-Guided Active NBV</strong>
</p>

<p align="center">
  <img src="assets/figures/fig0_architecture.png" alt="SurfGrasp-GS Visual Pipeline Architecture" width="98%"/>
</p>

---

## Overview

**SurfGrasp-GS** bridges photorealistic surface-aligned 3D Gaussian Splatting (**SurfInst-GS**) directly with closed-loop 6-DoF robotic manipulation—**without degrading 3D Gaussians back into noisy point clouds or voxel grids, and without requiring grasp-dataset training**. Operating natively on surface-aligned 3D Gaussians $\{(\mu_i, R_i, s_i, \alpha_i)\}$ trained with canonical surfel flatness $\mathcal{L}_{\text{flat}}$ and normal-consistency regularization $\mathcal{L}_{\text{nrm}}$ (`median min-scale ≈ 0.74–0.81 mm`, `~2.9–4.1 s/scene`), SurfGrasp-GS unifies four modules validated across **602 closed-loop ManiSkill3 Franka Panda physics rollouts** and **486 exact-CAD real-world Intel RealSense D435 evaluations on GraspNet-1Billion** (**1,088 evaluations total**):

1. **Surface-Aligned Gaussian-Native 6-DoF Grasp Synthesis (`grasp/gaussian_native_grasp.py`)**
   - Extracts outward analytic surface normals directly from each surfel's canonical minimum-scale axis $v_{\min}$ weighted by opacity $\times$ flatness $(1 - s_{\min}/s_{\text{mid}})$, curbing real-sensor photometric normal drift (`47.5° → 35.0°`).
   - Performs GPU-vectorized flatness-weighted outermost pad-contact antipodal force-closure scoring (`~31.0–58.6 ms/scene`, **2.9×–5.5× faster** than 24-view Open3D point-cloud planning, faster than NVIDIA GraspGen [ICRA'26], **7.5×–14× faster** than Contact-GraspNet, and **17× faster** than C++ GPD).
   - Evaluates a bidirectional (clutter + target) **Analytical Anisotropic Gaussian Ellipsoid-Gripper Collision SDF** across open fingers, palm housing, and descent sweep corridors with 4-level clutter-adaptive jaw sweep.

2. **3DGS Counterfactual Multi-View Rendering & Zero-Shot VLM Critic (`critic/counterfactual_renderer.py`, `critic/vlm_grasp_critic.py`)**
   - Implants exact-scale virtual Franka Panda gripper Gaussians (or transformed target `ObjectSplatState` placements) directly into the live 3DGS scene and renders unobstructed close-up multi-view grids in CUDA (`~2.5 ms/view`).
   - Enables zero-shot local **Qwen3-VL-2B-Instruct** reasoning for task-oriented functional part grasping and clutter-free placement verification—outperforming both a strictly matched **Point-Cloud Critic (+25.0 pt Part-Acc)** and a **PIVOT/MOKA-style 2D RGB Visual-Prompt Critic (+8.3 pt Part-Acc)**.

3. **Uncertainty-Guided Active Next-Best-View (NBV) Planning (`critic/vlm_grasp_critic.py`)**
   - Quantifies azimuth-sector observation deficits directly from 3DGS opacity, flatness, and viewpoint gaps under harsh 2-view stereo occlusion, outperforming both random views and pure geometric max-view-gap NBV (**+66.6% target Gaussians**, **90.0% Collision-Free [+10.0 pt vs View-Gap]**, **55.0% Clean-SR [+10.0 pt vs View-Gap]**).

4. **Physics-Aware Surface-Conformal 6-DoF Placement (`grasp/conformal_placer.py`)**
   - Aligns bottom-rim geometry directly from surface Gaussians with 2.2 cm open-finger release clearance and 2-view (oblique + top-down) 3DGS counterfactual verification—achieving **83.3% placement stability**, **79.2% End-to-End Pick-and-Place SR**, and **4.5° mean tilt** after **2.0 s of real PhysX gravity settling** (**+16.7 pt E2E-SR** and **3.3× more upright** than a Point-Cloud Placement Critic).

---

## Qualitative Results & Physics Comparison Videos

<p align="center">
  <img src="assets/figures/fig1_benchmark_summary.png" alt="SurfGrasp-GS 602-Rollout Benchmark Summary" width="98%"/>
</p>

### 1. 3-Column Visual Verification Ablation (`2D RGB PIVOT/MOKA` | `Point-Cloud Projection` | `Ours 3DGS Counterfactual`)
<p align="center">
  <img src="assets/figures/fig2_cf_3dgs_vs_pc.jpg" alt="3-Column Visual Verification Ablation" width="98%"/>
</p>

### 2. Suite-1: 3-Way Cluttered 6-DoF Grasping (`GraspSplats-GPD` vs. `NVIDIA GraspGen ICRA'26` vs. `Ours SurfGrasp-GS`)
<p align="center">
  <img src="assets/figures/fig3_suite1_clutter_strip.jpg" alt="Suite-1 3-Way Cluttered Grasping Comparison" width="98%"/>
</p>

- **Side-by-Side PhysX Comparison Video (3 episodes, `1280×720` H.264)**: [assets/videos/surfgrasp_suite1_clutter_compare.mp4](assets/videos/surfgrasp_suite1_clutter_compare.mp4)

### 3. Suite-2: Zero-Shot Task-Oriented Functional Part Grasping
<p align="center">
  <img src="assets/figures/fig4_suite2_part_grasp.jpg" alt="Suite-2 Functional Part Grasping" width="98%"/>
</p>

- **Counterfactual Reasoning + Live PhysX Video (`1280×720` H.264)**: [assets/videos/surfgrasp_suite2_part_cf.mp4](assets/videos/surfgrasp_suite2_part_cf.mp4)

### 4. Suite-3: Physical Pick-and-Place + 2.0 s Gravity Settle (`Naive Drop` vs. `Ours + 3DGS CF Placement`)
<p align="center">
  <img src="assets/figures/fig5_suite3_pick_place.jpg" alt="Suite-3 Physical Pick-and-Place Comparison" width="98%"/>
</p>

- **Side-by-Side PhysX Gravity-Settle Video (`1280×720` H.264)**: [assets/videos/surfgrasp_suite3_pick_place.mp4](assets/videos/surfgrasp_suite3_pick_place.mp4)

### 5. Active NBV Backside Occlusion Recovery (`2-View Stereo` → `+2 Random` → `+2 Ours Active NBV`)
<p align="center">
  <img src="assets/figures/fig7_nbv_ablation.jpg" alt="Active NBV Backside Occlusion Recovery" width="98%"/>
</p>

- **Active NBV Backside Completion + Live PhysX Video (`1280×720` H.264)**: [assets/videos/surfgrasp_nbv_occlusion.mp4](assets/videos/surfgrasp_nbv_occlusion.mp4)

### 6. Real-World Exact-CAD GraspNet-1Billion (Intel RealSense D435 — `test_seen` / `test_similar` / `test_novel`)
<p align="center">
  <img src="assets/figures/fig6_graspnet1b_real.jpg" alt="Real-World Exact-CAD GraspNet-1Billion Qualitative Results" width="98%"/>
</p>

---

## Quantitative Benchmark Results (1,088 Total Evaluations)

All canonical per-episode and per-object JSON logs are frozen in [`benchmarks/`](benchmarks/). Full datasets, exact-CAD subset, and baseline checkpoints are hosted on [**Google Drive**](https://drive.google.com/drive/folders/1avQxgWMTOCKY1cPxXlfRBC8KD-_-3SBF?usp=drive_link).

### Table I — Suite-1: Cluttered YCB 6-DoF Grasping (30 episodes × 11 methods = 330 PhysX rollouts)
*6 YCB objects/scene · Identical 24-view RGB-D scan & SurfInst-GS map (`23.03 dB PSNR`, `2.94 s/scene`)*

| Method | Category | GSR (%) | Coll-Free (%) | Clean-SR (%) | Mean Disp (cm) | Plan (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Single-View RGB-D Antipodal (`rgbd_single_view`) | Depth PC | 43.3 | 86.7 | 33.3 | 1.94 | **15.9** |
| Official C++ GPD [ten Pas *et al.*] (`gpd_target_pc`) | Geometry PC | 30.0 | 90.0 | 30.0 | 1.44 | 419.9 |
| GraspSplats-protocol Scene GPD [Ji *et al.*, CoRL'24] (`graspsplats_gpd`) | 3DGS → GPD | 50.0 | 83.3 | 43.3 | 3.33 | 475.1 |
| Contact-GraspNet [Sundermeyer *et al.*, ICRA'21] (`contact_graspnet_sv`) | Neural (SV) | 23.3 | 93.3 | 23.3 | 1.90 | 311.7 |
| Contact-GraspNet on 3DGS PC (GaussianGrasper paradigm) (`contact_graspnet_gs`) | 3DGS → Neural | 50.0 | 90.0 | 46.7 | 1.47 | 297.4 |
| NVIDIA GraspGen [Murali *et al.*, ICRA'26] (`graspgen_sv`, + GPU coll-filter) | Diffusion (SV) | 43.3 | 90.0 | 43.3 | 2.27 | 72.5 |
| NVIDIA GraspGen on 3DGS PC (`graspgen_gs`, + GPU coll-filter) | 3DGS → Diffusion | 33.3 | 90.0 | 30.0 | 1.71 | 69.0 |
| 24-View Open3D-PC + KNN Normals (`mv_pc_o3d_normals`) | Multi-View PC | 80.0 | **96.7** | 80.0 | **0.70** | 70.2 |
| Ours w/o Ellipsoid Collision SDF (`ours_no_sdf`) | Ablation | 80.0 | 86.7 | 73.3 | 3.76 | 30.2 |
| Ours w/o Analytic Normals $v_{\min}$ (`ours_no_normals`) | Ablation | 56.7 | **96.7** | 56.7 | 0.71 | 28.5 |
| **Ours Full (`SurfGrasp-GS`)** | **Native 3DGS** | **90.0** | **96.7** | **86.7** | 0.86 | 31.0 |

### Table II — Suite-2: Zero-Shot Task-Oriented Functional Part Grasping (24 episodes × 4 methods = 96 PhysX rollouts)
*Functional YCB targets (`025_mug`, `048_hammer`, `035_power_drill`, `024_bowl`, `037_scissors`) · Identical candidate pool & `Qwen3-VL-2B`*

| Method | Part-Acc (%) | GSR (%) | Task-SR (%) | Coll-Free (%) |
| :--- | :---: | :---: | :---: | :---: |
| Geometric Only (`geom_only`, CoM-centered) | 25.0 | **54.2** | 16.7 | **83.3** |
| Point-Cloud Critic (`pc_critic`, Qwen3-VL on PC projection) | 45.8 | 50.0 | 25.0 | **83.3** |
| 2D RGB Visual Prompt (`rgb_2d_overlay`, PIVOT/MOKA paradigm) | 62.5 | 41.7 | 25.0 | 79.2 |
| **Ours (`ours_3dgs_cf`, Qwen3-VL on 3DGS CF grid)** | **70.8** | 45.8 | **29.2** | 79.2 |

### Table III — Suite-3: Physical Pick-and-Place & 2.0 s Gravity Stability (24 episodes × 4 methods = 96 PhysX rollouts)
*Measured after 80 PhysX gravity substeps (2.0 s) post-release*

| Method | Pick (%) | Place-Stable (%) | Coll-Free (%) | E2E-SR (%) | Mean Tilt (°) | Mean Disp (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Drop (`naive_drop`) | **87.5** | 62.5 | **87.5** | 50.0 | 20.4 | 1.74 |
| Ours: Geometric Conformal (`geom_conformal`) | 75.0 | 66.7 | **87.5** | 62.5 | 12.7 | **1.47** |
| Point-Cloud Place Critic (`pc_place_critic`) | 83.3 | 70.8 | 83.3 | 62.5 | 15.1 | 2.60 |
| **Ours: Conformal + 3DGS CF (`ours_cf_place`)** | **87.5** | **83.3** | **87.5** | **79.2** | **4.5** | 1.59 |

### Table IV — Uncertainty-Guided Active NBV under 2-View Stereo Occlusion (20 episodes × 4 policies = 80 PhysX rollouts)
*Initial observation restricted to 2 front stereo views (`-12°`, `+12°`), leaving >260° backside unseen*

| View Policy | Mean Target GS | GSR (%) | Coll-Free (%) | Clean-SR (%) |
| :--- | :---: | :---: | :---: | :---: |
| 2 Front Views Only (`front_2_only`) | 3,263 | 50.0 | 80.0 | 40.0 |
| 2 Front + 2 Max-View-Gap (`front_2_viewgap2`, pure geometry) | **5,497** | 60.0 | 80.0 | 45.0 |
| 2 Front + 2 Random Views (`front_2_rand2`) | 4,909 | **65.0** | 75.0 | 50.0 |
| **Ours: 2 Front + 2 Active NBV (`front_2_nbv2`)** | 5,436 | 55.0 | **90.0** | **55.0** |

### Table V — Real-World Exact-CAD GraspNet-1Billion Benchmark (6 Official RealSense Test Scenes, 54 Real Objects × 9 Methods = 486 Evals)
*Real Intel RealSense D435 captures across `test_seen` (`scene_0100, 0101`), `test_similar` (`scene_0130, 0131`), and `test_novel` (`scene_0160, 0161`), verified objectively against **official exact 3D CAD meshes** (`models/*/nontextured_simplified.ply`) at **exact 6D XML poses** (`annotations/0000.xml`)*

| Method | Coll-Free (%) | FC@0.6 (%) | Clean-FC (%) | FC-AP (%) | Top-3 Clean (%) | `test_novel` (CF / AP) | Plan (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Contact-GraspNet SV [ICRA'21] | 11.1 | 18.5 | 1.9 | 3.0 | 7.4 | 7.1 / 10.0 | 465.2 |
| Contact-GraspNet 3DGS | 9.3 | 22.2 | 5.6 | 4.1 | 9.3 | 21.4 / 14.3 | 442.4 |
| Official C++ GPD [IJRR'17] | 18.5 | 42.6 | 7.4 | 6.7 | 20.4 | 14.3 / 15.7 | 1005.3 |
| GraspSplats-protocol Scene GPD [CoRL'24] | 33.3 | 29.6 | 14.8 | 16.7 | 25.9 | 21.4 / 24.3 | 375.9 |
| NVIDIA GraspGen SV [ICRA'26] | 59.3 | 48.1 | 24.1 | 20.4 | 29.6 | 28.6 / 24.3 | 71.0 |
| NVIDIA GraspGen 3DGS [ICRA'26] | 68.5 | 48.1 | 29.6 | 24.8 | 38.9 | 21.4 / 22.9 | 67.8 |
| Single-View RGB-D Antipodal | 48.1 | 38.9 | 29.6 | 25.9 | 44.4 | 21.4 / 21.4 | **17.7** |
| 24-View Open3D-PC + KNN Normals | 57.4 | 40.7 | 37.0 | 33.3 | 57.4 | 21.4 / 24.3 | 169.9 |
| **Ours (`SurfGrasp-GS`)** | **75.9** | **64.8** | **50.0** | **42.2** | **64.8** | **35.7 / 35.7** | 58.6 |

---

## Reproducibility: Datasets, Checkpoints & Quick Start

All frozen evaluation data, the 6-scene RealSense + Exact-CAD GraspNet-1Billion subset (~365 MB instead of 65 GB), baseline checkpoints (NVIDIA GraspGen ICRA'26 Franka-Panda & Contact-GraspNet ICRA'21), and paper figures/videos are available on [**Google Drive**](https://drive.google.com/drive/folders/1avQxgWMTOCKY1cPxXlfRBC8KD-_-3SBF?usp=drive_link):

| Archive on Google Drive | Contents | Size |
| :--- | :--- | :---: |
| `01_benchmarks_all_1088_evals.tar.gz` | All JSON benchmark logs (Suites 1–3, NBV, Exact-CAD GraspNet-1B) | ~60 KB |
| `02_paper_figures_videos_pdf_v1.2.tar.gz` | All 300-DPI figures, 4 H.264 comparison MP4s, and IEEE PDF | ~17 MB |
| `03_graspnet1b_6scenes_realsense_cad.tar.gz` | 6 official RealSense test scenes + 27 exact CAD `.ply` meshes & XML poses | ~365 MB |
| `04_baseline_checkpoints_graspgen_cgn.tar.gz` | NVIDIA GraspGen (ICRA'26) Franka-Panda & Contact-GraspNet checkpoints | ~865 MB |

```bash
conda create -n surfgrasp python=3.10 -y
conda activate surfgrasp
pip install -r requirements.txt
python -m mani_skill.utils.download_asset ycb

# Optional environment variables for CUDA 3DGS worker, local VLM, baselines, and GraspNet-1Billion
export GSICP_PY=/path/to/env_with_diff_gaussian_rasterization/bin/python
export SURFINST_VLM_DIR=/path/to/Qwen3-VL-2B-Instruct
export CGN_PYTORCH_DIR=/path/to/contact_graspnet_pytorch
export GRASPGEN_DIR=/path/to/GraspGen
export GRASPGEN_FRANKA_CFG=/path/to/GraspGenModels/checkpoints/graspgen_franka_panda.yml
export GRASPNET_1B_ROOT=/path/to/GraspNet-1Billion

# Run benchmarks
python scripts/eval_suite1.py --episodes 30 --num_objects 6 --out benchmarks/suite1_30ep_final.json
python scripts/eval_suite2_parts.py --episodes 24 --num_objects 5
python scripts/eval_suite3_place.py --episodes 24 --num_objects 6
python scripts/eval_nbv_ablation.py --episodes 20 --num_objects 6
python scripts/eval_graspnet1b_real.py --gt_mode cad
python scripts/generate_fig0_visual_architecture.py
python scripts/generate_v12_expanded_assets.py
```

---

## Citation & Related Work

SurfGrasp-GS builds directly upon our surface-aligned instance-aware 3DGS SLAM framework [**SurfInst-GS**](https://github.com/zhenzhongcao/SurfInst-GS).

```bibtex
@article{cao2026surfgraspgs,
  title   = {SurfGrasp-GS: Surface-Aligned Gaussian Native 6-DoF Grasping and Placement with Counterfactual Rendering Verification},
  author  = {Cao, Zhenzhong and Zhao, Chenyang and Song, Yinuo and Liu, Jingtai},
  journal = {IEEE Transactions / Robotics Manuscript},
  year    = {2026},
  url     = {https://github.com/zhenzhongcao/SurfGrasp-GS}
}
```
