# HydroCast

**Low-Cost Monocular River Surface Velocimetry (LSPIV + 533 KB FP32 ONNX) with PHABSIM Microhabitat Application**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-HydroNet%20v7-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20533%20KB%20FP32-005CED.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20App-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md)

**HydroCast (v7.1)** combines **Classical Computer Vision (DIS / SSIMS-Flow 2026 glare suppression / FB-gated adaptive striding)**, **Exact-`K` & 3D-DLT Oblique Perspective Orthorectification**, **Pretrained Deep Learning (`NeuFlow v2` + `eWaSR-Lite` + nadir water segmentation)**, and a custom **4-Channel Edge-Ready Residual Flow Refiner (`HydroNet v7`, `127,491` params / `532.8 KB` FP32 ONNX, 0 fused BN nodes, trained with the ablation-winning `A_EPE_Static` loss)** to convert monocular river video into 2D hydrodynamic velocity fields ($\text{m/s}$), **eddy pockets** ($\omega$), **current seams** ($|\nabla |\mathbf{v}||$), and multiplicative **PHABSIM Hydraulic Habitat Suitability Index (HSI)** cast targets.

---

## Visual Overview

| Synthetic Boulder Stream (Exact GT Benchmark) | Real River (Geul River — Zenodo 15002591 Ortho) |
| :---: | :---: |
| ![Boulder Eddy Demo](docs/assets/demo_boulder_eddy.gif) | ![Real River Demo](docs/assets/demo_real_river.gif) |

| Deep Water Segmentation (`eWaSR-Lite`) + `NeuFlow v2` | `HydroNet` (PINN U-Net) Training & Continuity Residual |
| :---: | :---: |
| ![DL Segmentation and Flow](docs/assets/dl_segmentation_and_flow.png) | ![HydroNet Training](docs/assets/hydronet_training_curve.png) |

| Classical CV vs. NeuFlow v2 vs. HydroNet Pareto Frontier | 4-Layer Fluid Physics Decomposition |
| :---: | :---: |
| ![DL vs Classical Pareto](docs/assets/dl_vs_classical_pareto.png) | ![Physics Layers](docs/assets/physics_layers.png) |

| 3D-FFT Wind-Wave Separation (`IWaVE`-Style) | Signal Guard, Stumpf Depth & Stillwater Fallback |
| :---: | :---: |
| ![Wind Dispersion Separation](docs/assets/wind_dispersion_separation.png) | ![Stillwater and Confidence](docs/assets/stillwater_and_confidence.png) |

| Zero-Shot OOD Benchmark: `HydroNet v2` vs. Multi-Domain 360° `HydroNet v3` | True Bodart `.dat` GT & v6.0 Native-Res PINN Benchmark |
| :---: | :---: |
| ![OOD v2 vs v3 Comparison](docs/assets/ood_v2_vs_v3_comparison.png) | ![v6 Final Comparison](docs/assets/v6_final_comparison.png) |

| Pareto Frontier (Size vs. Speed MAPE ± 95% Bootstrap CI) | Real Wild Fish Field Validation (Zenodo `22873133` & `4666547`) |
| :---: | :---: |
| ![Pareto CI Benchmark](docs/assets/pareto_ci_benchmark.png) | ![Fish Field Validation](docs/assets/fish_field_validation.png) |

---

## Highlights & Benchmark Results

### 1. Unified Paradigm Comparison on Glare-Corrupted River Benchmark (`results/dl_benchmark_summary.csv`)

| Pipeline | Paradigm | CPU Speed | Velocity MAE | Eddy F1 | Seam F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `dis_fast (Classical)` | Classical CV | **235.0 FPS** | `0.2505 m/s` | `0.419` | `0.362` |
| `dis_fast + GlareFilter` | Classical CV + Telea/CLAHE | `36.9 FPS` | `0.2109 m/s` | `0.490` | **`0.468`** |
| `dis_medium + GlareFilter` | Classical CV + Telea/CLAHE | `34.5 FPS` | `0.1803 m/s` | `0.508` | `0.355` |
| `farneback + GlareFilter` | Classical CV + Telea/CLAHE | `21.1 FPS` | `0.5488 m/s` | `0.423` | `0.290` |
| `neuflow_v2 (DL ONNX)` | Pretrained Deep Optical Flow (`40.2 MB`) | `1.1 FPS` | **`0.1401 m/s`** | **`0.624`** | `0.415` |
| **`dis_fast + HydroNet (PINN-ONNX)`** | **Custom Physics-Informed U-Net (`1.05 MB`)** | **`121.7 FPS`** | **`0.1515 m/s`** | **`0.559`** | `0.360` |

- **110× Faster Edge Alternative to `NeuFlow v2`:** `dis_fast + HydroNet (PINN-ONNX)` runs at **121.7 FPS** on CPU (vs. `1.1 FPS` for `NeuFlow v2`), cuts raw `dis_fast` velocity error by **39.5%** (`0.2505 → 0.1515 m/s`), and outperforms `dis_medium + GlareFilter` in both speed (`3.5×` faster) and accuracy.

### 2. Custom ML & Physics-Informed `HydroNet` Training (`results/ml_hydronet_summary.json`)

Trained on **60 train / 15 val / 20 test** seed-disjoint randomized boulder-flow scenes (`256×160`):
- **`HydroNet` (266,283 params, exported to `edge_model/hydronet.onnx` — `1,048.0 KB`):**
  - Composite **Physics-Informed Loss**: Velocity L1 + 2D Incompressibility Continuity ($\|\partial \hat{u}/\partial x + \partial \hat{v}/\partial y\|_1$) + Vorticity matching + HSI MSE.
  - Reduces held-out 20-scene test EPE from **`0.4401 m/s` → `0.3054 m/s`** (`-30.6%`).
- **Classical ML HSI Baseline (`HistGradientBoostingRegressor`):**
  - Trained on hydraulic features (`u, v, speed, |vorticity|, shear, dist_to_obstacle`), achieving **Test HSI MAE = `7.96 / 100`** and **$R^2 = 0.6787$** in `1.35s`.

### 3. Clean Synthetic Benchmark & Real Public River Evaluations

- **Clean Synthetic River-Boulder (`results/benchmark_summary.csv`):** `dis_medium` reaches **126.76 FPS**, **MAE = `0.0360 m/s`** *(95% CI: 0.0329–0.0388)*, **Eddy F1 = `0.8844`**, **Seam F1 = `0.8901`**, **Top-10% HSI Precision = `99.01%`**.
- **Public Real Rivers (`results/real_river_metrics.json`):**
  - `geul_hommerich_ortho` (Zenodo `15002591`): `0.901 m/s` mean (`1.429 m/s` p95), `17.56%` eddy, `5.28%` seam at `52.41 FPS`.
  - `geul_control` (`localdevices/pyorc`): `0.052 m/s` mean, `13.17%` eddy at `22.53 FPS`.
  - `ngwerere_20191103` (`localdevices/pyorc`): `0.069 m/s` mean, `4.44%` eddy, `4.72%` seam at `44.70 FPS`.

### 4. Mitigating the 3 Hard Physical Limits (`results/wind_separation_benchmark.csv`)

1. **Opposing Wind Waves (`wave_dispersion.py`):** 3D-FFT dispersion fitting separates non-dispersive bulk advection ($\omega = \mathbf{k}\cdot\mathbf{U}$) from dispersive gravity-capillary wind waves ($\omega = \mathbf{k}\cdot\mathbf{U} \pm \sqrt{(g + \frac{\sigma}{\rho}k^2)k\tanh(kh)}$):
   - Under moderate-to-strong opposing wind waves (`amp = 25, 50` against a `+1.00 m/s` current), standard optical flow (`dis_medium`, `farneback`, `fft_lspiv`) suffers **`0.503–0.874 m/s`** error, whereas **`3dfft_dispersion` recovers `+1.000 m/s` (`0.000 m/s` error)**. Under extreme storm waves (`amp = 80`), error rises to `0.600 m/s` (still outperforming `dis_medium`'s `0.804 m/s`).
2. **Shallow Relative Bathymetry (`stillwater_bathymetry.py`):** Stumpf (2003) log-band ratio (`ln(nR_B) / ln(nR_G)`) maps relative depth & drop-off gradients in clear shallow water and flags dark shadows (`shadow_pct`) that mimic deep pools.
3. **Mirror-Flat Stillwater & Confidence Guard (`stillwater_bathymetry.py`):** Forward–Backward optical flow consistency + texture gradient automatically flags low-texture/stillwater frames (`is_stillwater`) and switches to **Stillwater Structure HSI** (bank/wood cover + weed-line edge + shade + depth drop-off).

### 5. Unbiased Zero-Shot Out-of-Distribution (OOD) Validation (`results/ood_benchmark_summary.csv`)

To eliminate single-domain directional bias, **HydroNet v3** replaces BatchNorm with **GroupNorm**, operates in pixel/frame space, and trains across 3 domains (`360°-rotated Synthetic` + `NeuFlow v2` FB-consistent Real Rivers + `Bodart 01..05`). Evaluated **zero-shot** on unseen rotated flows, held-out `Bodart 06..08` (`Zenodo 6956608`), and held-out `geul_control.mp4` (against `NeuFlow v2 + RAFT` consensus):

| OOD Benchmark | `dis_fast` (Raw) | `dis_medium` | `HydroNet v2` (Old) | `HydroNet v3-Tiny` (`486 KB`) | `HydroNet v3-Base` (`1.44 MB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rotated 90° Downward** *(m/s)* | `0.2337` | **`0.2126`** | `1.2580` *(fails)* | `0.2657` *(-78.9% vs v2)* | `0.2704` |
| **Rotated 180° R→L** *(m/s)* | `0.2414` | **`0.2355`** | `1.5061` *(fails)* | `0.2773` *(-81.6% vs v2)* | `0.3250` |
| **Bodart `06_drone01`** *(px)* | `0.2376` | **`0.1681`** | `0.2794` | `0.1791` *(-24.6% vs raw)* | `0.1950` |
| **Bodart `07_oblique00`** *(px)* | `0.2672` | **`0.1566`** | `0.6012` | `0.3066` | `0.2125` *(-20.5% vs raw)* |
| **Bodart `08_oblique01`** *(px)* | `0.3195` | `0.2391` | `0.3195` | **`0.2377`** *(-25.6% vs raw)* | `0.2887` |
| **Real `geul_control.mp4`** *(px)* | `0.3932` | `0.3437` | **`0.2333`** | `0.3822` | `0.4194` |

### 6. Exact-`K` Bodart `.dat` Ground-Truth, RTX 4060 GPU `HydroNet v7` & Statistical Rigor (`results/statistical_rigor_benchmark.json`)

Trained **HydroNet v7 (`v7.1-A_EPE_Static`)** (`127,491` params, 4-ch external input `[u, v, g0, g1]` -> in-graph 10-ch physics/Sobel/2D-Haar DWT stem -> `BN+ReLU6` dilated depthwise-separable U-Net, **40 epochs on NVIDIA GeForce RTX 4060 Laptop GPU** using the ablation-winning `A_EPE_Static` loss across **460 Train / 78 Val** camera-disjoint samples: **220 Exact-`K` Bodart GT pairs** from `01_bridge00, 02_bridge01, 05_drone00, 06_drone01` + **200 divergence-free randomized synthetic scenes with static banks** + **40 real-river pairs** from `geul_hommerich_ortho` & `ngwerere_20191103`; Val = unseen side-bank cameras `03_side00, 04_side01` + 30 synthetic; Locked Test = `07_oblique00, 08_oblique01`, `geul_control.mp4`, and `Bandini 2021`, explicitly excluding `bodart_article_cases`). Exported after 8-way D4 isotropic BN calibration to **`edge_model/hydronet_v7.onnx` (`532.8 KB`, `0` BN nodes, PyTorch↔ONNX max abs diff `4.8e-7`)**.

**Held-Out Exact-`K` Bodart `07+08` (`8,474` GT points across `32` spatial `2m×2m` blocks, equal `max_pairs=12`):**

| Model | Paradigm | Size (KB) | Vector EPE (`m/s`, 95% Block CI) | Speed MAPE (%, 95% Block CI) | Bank Leakage (`px`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `dis_fast` | Classical CV | `0.0` | `0.2648` *(0.2220–0.3130)* | `12.42%` *(8.82–16.60%)* | `0.2308` |
| `dis_medium` | Classical CV | `0.0` | **`0.2156`** *(0.1833–0.2534)* | `11.61%` *(8.38–15.56%)* | `0.2293` |
| **`DIS-Med + HydroNet v7 FP32`** | **Edge-ONNX (v7)** | **`532.8`** | `0.2163` *(0.1860–0.2504)* | **`11.25%`** *(**8.48–14.42%**)* | **`0.1517`** |
| `neuflow_v2` | DL ONNX (`40.2 MB`) | `41,213.1` | `0.2179` *(0.1788–0.2606)* | `12.79%` *(9.27–16.66%)* | `0.2712` |

- **Honest Summary on Exact-`K` Bodart `07+08`:** Paired 2m×2m spatial block-bootstrap delta EPE (`HydroNet v7 − dis_medium`) is `+0.0007 m/s` *(95% CI: `-0.0297` to `+0.0302` — statistically tied with `dis_medium` and slightly ahead of `40.2 MB` `neuflow_v2`'s `0.2179 m/s`)*, while **`HydroNet v7` achieves the lowest Speed MAPE (`11.25%` vs `11.61%` `dis_medium` and `12.79%` `neuflow_v2`) and cuts static bank leakage by `-33.8%` (`0.1517 px` vs `0.2293 px` `dis_medium` and `0.2712 px` `neuflow_v2`)** at **77× smaller model size** than `neuflow_v2`.
- **Clean Divergence-Free Rotated Glare OOD (zero streak shortcut, genuine MAE & MAPE):**
  - **Rotated 90° Glare:** `dis_medium` = `0.0666 m/s` (`4.56%` MAPE) → **`HydroNet v7` = `0.0496 m/s` (`3.28%` MAPE, `-25.6%` MAE)**.
  - **Rotated 180° Glare:** `dis_medium` = `0.0676 m/s` (`4.61%` MAPE) → **`HydroNet v7` = `0.0494 m/s` (`2.90%` MAPE, `-26.8%` MAE)**.
- **Exact-`K` & 3D-DLT Perspective Calibration (`core/hydrocast/bodart_gt.py`, `perspective.py`):** Auto-discovers `ref_blender_*.dat` for exact analytical projection (`||H_i2w @ H_w2i - I|| < 1e-11`), falls back to Hartley-normalized 3D DLT + LM refinement (zero double RANSAC), and guards negative homogeneous scale & 2D vorticity orientation (`det(J) < 0` Y-flip).
- **Multiplicative PHABSIM HSI (`core/hydrocast/habitat_score.py`):** Applies USGS surface-to-depth-averaged velocity conversion (`alpha = 0.85`), multiplicative limiting-factor gating (`SI_v^(1-w_d) * SI_d^w_d` = strictly `0` when either factor is `0`), physical saturation scales, and cross-reach comparable absolute `[0, 100]` scores.

**Final Hybrid Architecture Decision (Both Offline + Online):**
- **Offline Edge Mode (`web_app/app.py` / `hydrocast_app/`):** Uses **`DIS-Medium + HydroNet v7 FP32` (`532.7 KB`, 4-ch input, 0 BN nodes)** + Exact-`K`/3D-DLT Orthorectification + `3D-FFT` wind separation + `Stillwater HSI`.
- **Online Cloud Mode (`api/server.py`):** Hardened HTTP API (25 MB limit, `BoundedSemaphore(2)` concurrency guard, strict base64 validation, `allow_nan=False`, OWASP security headers, optional `HYDROCAST_API_KEY`, singleton `ModelSessionPool`) running **`NeuFlow v2` / `RAFT` / `eWaSR-Lite` + nadir guard / `HydroNet v7`**.

### 7. Controlled 3-Seed Ablation, Cross-Country ADCP, Bathymetry & Wild Fish Validation

1. **Controlled 3-Seed Factorial Ablation on `cache_v7_npz` (`results/pinn_ablation_controlled.json`, seeds `[42, 137, 2026]`, 20 epochs, `batch_size=16`, GPU D4 aug, Exact-`K` Bodart `07/08`):**

| Arm (20 epochs, 3 seeds) | Norm / Act | Val EPE (`px`) | Bodart `07/08` EPE (`m/s`) | Bodart MAPE (%) | Bank MAE (`px`) | Rot90 Glare (`m/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_EPE_Static` | `BN+ReLU6` | `0.4195 ± 0.0134` | **`0.2637 ± 0.0030`** | **`10.73 ± 0.50%`** | **`0.2406 ± 0.0030`** | **`0.0537 ± 0.0053`** |
| `B_+SupGrad` (`λ_grad=0.20`) | `BN+ReLU6` | `0.4139 ± 0.0061` | `0.3039 ± 0.0483` | `14.75 ± 4.20%` | `0.2540 ± 0.0139` | `0.0693 ± 0.0227` |
| `C_+Div2D` (`+ λ_div=0.02`) | `BN+ReLU6` | `0.4227 ± 0.0086` | `0.3551 ± 0.0075` | `17.23 ± 2.77%` | `0.2584 ± 0.0091` | `0.0713 ± 0.0016` |
| `D_Full_v7_BN_ReLU6` *(20 ep)* | `BN+ReLU6` | `0.4355 ± 0.0042` | `0.4216 ± 0.0199` | `16.41 ± 3.32%` | `0.2474 ± 0.0058` | `0.1082 ± 0.0349` |
| `E_Full_v7_GN_SiLU` *(20 ep)* | `GN+SiLU` | **`0.4129 ± 0.0124`** | `0.4302 ± 0.1249` | `18.82 ± 5.93%` | `0.2486 ± 0.0162` | `0.0564 ± 0.0023` |

   - **Negative/Diagnostic Findings Reported Transparently:**
     1. Adding 2D pixel-space divergence (`C_+Div2D`, `λ_div=0.02`) **degrades** oblique Bodart EPE (`0.3039 → 0.3551 m/s`) because perspective-projected 2D pixel flow is not divergence-free; therefore `λ_div=0.0` in production `HydroNet v7`.
     2. Under controlled 3-seed ablation, `A_EPE_Static` outperformed the multi-term `D_Full_v7` loss (`0.2637` vs `0.4216 m/s`), so production `HydroNet v7` (`21_train_hydronet_v7_gpu.py`, 40 epochs) was retrained with `A_EPE_Static`, improving held-out Bodart EPE from `0.2330 → 0.2163 m/s` and cutting static bank leakage from `0.2114 → 0.1517 px`.
     3. `BN+ReLU6` with D4 calibration matches `GN+SiLU` on Bodart EPE (`0.4216` vs `0.4302 m/s`) with **6× lower across-seed variance** (`±0.0199` vs `±0.1249`) and fuses to `0` BN nodes in ONNX.

2. **Zero-Shot Cross-Country ADCP / OTT MFpro Validation (`Bandini et al. 2021`, Zenodo `5149856`, `results/bandini_adcp_validation.json`):**
   - Fixed with SHA-256 + distance-array duplicate guard (`Ätran/MFpro.mat` detected as a misplaced copy of `Kilan/MFpro.mat` and excluded from the 4-river in-situ MAE, evaluated separately vs `PIV.mat` `46.6 m`), `Krokån` `vel_0_2` reference, nadir water mask + perpendicular cross-section width, FB-gated adaptive stride, and equal `max_pairs=12`:
   - **4-River Valid In-Situ ADCP/MFpro MAE:** `DIS-Medium` = `0.3967 m/s` → **`HydroNet v7` = `0.3604 m/s`** (wins on `Kilan` `0.0795` vs `0.2596` and `Krokån` `0.6883` vs `0.7924`; trails on `Guden_GamleSkibelundvej` `0.3100` vs `0.2006` and `Guden_Svostrupvej` `0.3639` vs `0.3342`).
   - **Excluded Duplicate-GT Site (`Ätran`, evaluated vs `PIV.mat = 0.4034 m/s`, `46.6 m`):** `DIS-Medium` = `0.5758 m/s` *(err `0.1724`)* → **`HydroNet v7` = `0.4646 m/s` *(err `0.0612 m/s`)***.

3. **Quantitative Bathymetry Check for Turbid-Water Manning Depth (`stillwater_bathymetry.py` & `results/bandini_depth_validation.json`):**
   - Smooth-channel Manning depth is damped (`rel_vel ** 0.65`, shrinkage `0.35`) and **automatically disabled in riffle-pool regimes (`vel_cv > 0.45` → `constant_anchor_riffle_guard`)** where fast shallow riffles invert Manning's velocity-depth sign (`Krokån`: $\rho = -0.386$).

4. **Wild Fish Microhabitat Field Cross-Check with Trivial Null Baselines (`results/fish_field_validation.json`):**
   - **Van Driessche et al. (2026) — Zenodo `22873133` (`13` Walloon streams, `3,590` fish, float velocity `α = 0.85`):** Multiplicative PHABSIM HSI vs total fish gives $\rho = +0.4341$ ($p = 0.1383$, not significant; vs trout $\rho = -0.1788, p = 0.5589$). While HSI significantly beats `+depth` ($\Delta\rho = +0.5989$, 95% CI `[+0.0111, +1.0981]`), it **does not beat the trivial `-velocity` baseline** ($\rho = +0.8022, p = 0.001$; $\Delta\rho = -0.3681$, 95% CI `[-0.8549, -0.0335]`).
   - **Hagmayer et al. (2021) — Zenodo `4666547` (`n = 1,406` quadrats, mid-depth velocity `α = 1.0`):** Top-25% HSI quadrats show **`77.27%`** fish occurrence *(95% CI: 72.44–81.53%)* vs **`63.35%`** *(95% CI: 57.95–68.18%)* in bottom-25% (Mann-Whitney $p = 5.4 \times 10^{-5}$, $\rho = +0.1370$). Again, HSI significantly beats `+depth` ($\Delta\rho = +0.3689$, 95% CI `[+0.3028, +0.4349]`), but **does not beat the trivial `-velocity` baseline** ($\rho = +0.3626$; $\Delta\rho = -0.2256$, 95% CI `[-0.2754, -0.1746]`).
   - *Scientific boundary:* Reach-averaged and 1D transect surveys lack 2D boulder-wake / current-seam microhabitat features; paired camera-to-angling CPUE fieldwork remains untested.

### 8. Honest Physical & Engineering Boundaries
- **Turbid / Deep Water (> 3–5 m):** Stumpf RGB bathymetry cannot penetrate suspended sediment; in turbid/shadowed mode, HydroCast falls back to 3D-FFT surface-wave dispersion + Manning velocity inversion + boulder scour pools, which provides *relative* depth cues rather than absolute sonar-grade depth in dead-flat muddy water.
- **Biological Validation Scope:** While PHABSIM velocity × depth suitability shows statistically significant positive separation on 1,406 Hagmayer microhabitat quadrats ($p = 5.4 \times 10^{-5}$) and a non-significant positive rank correlation on 13 Walloon electrofished streams ($\rho = +0.4341, p = 0.1383$), it does not outperform the trivial `-velocity` baseline on either dataset, and **paired angling CPUE** at exact camera-predicted cast points remains untested.
- **Diverse Real-River Weather Data:** Real-river stress testing (`results/adverse_river_benchmark.csv`) evaluates held-out `geul_control.mp4` under physically simulated rain, turbidity, and low-light/night noise; `core/experiments/00e_download_diverse_rivers.py` provides resumable download for the 421.6 MB Zenodo `21047541` real-river archive (night/snow/low-light/glare).
- **Flutter Mobile App (`hydrocast_app/`):** Now bundles `assets/models/hydronet_v7.onnx` (`532.7 KB` FP32, 4-channel input) with real `onnxruntime` Dart inference (`lib/services/onnx_flow_service.dart`), but APK compilation and `flutter test` require installing Flutter SDK (`>= 3.3.0`), which is not installed on this development host.
- **Extreme Storm Waves / Glass-Flat Unseeded Water:** When wind waves completely overpower surface tracers (`amp = 80`), even 3D-FFT dispersion degrades (`0.600 m/s` error); on zero-texture mirror water, `HydroCast` flags low confidence and switches to Stillwater Structure HSI.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Monocular River Video"] --> P["Oblique Perspective Orthorectification (4-Pt GCP / Tilt / GRP)"]
    P --> B["eWaSR-Lite ONNX Water/Obstacle Seg (or Temporal Mask)"]
    B --> C["Surface Velocimetry (DIS-Medium / NeuFlow v2 ONNX)"]
    C --> D["HydroNet v7 FP32 ONNX Refinement (532.7 KB, 4-ch, 0 BN)"]
    D --> E["2D Fluid Physics (Speed |v|, Vorticity ω, Shear) & PHABSIM HSI (0–100)"]
    E --> F["Streamlit Web App, Cloud API & Flutter Mobile App"]
```

---

## Quickstart (Cross-Platform & Windows-Safe)

```bash
python -m pip install -r requirements.txt
python core/experiments/00_download_data.py
python core/experiments/00b_download_dl_models.py        # NeuFlow v2 + eWaSR-Lite ONNX
python core/experiments/00e_download_diverse_rivers.py   # Optional: Zenodo 21047541 (421 MB, resumable)
python core/experiments/21_train_hydronet_v7_gpu.py          # Build clean cache_v7_npz, train HydroNet v7 -> edge_model/hydronet_v7.onnx
python core/experiments/17_statistical_rigor_benchmark.py    # Exact-K Bodart 07/08 block-bootstrap CIs + Rotated Glare OOD
python -m pytest -v
python -m streamlit run web_app/app.py
```

See [hydrocast_app/README.md](hydrocast_app/README.md) for the Flutter mobile scaffold and [docs/technical_overview.md](docs/technical_overview.md) for equations.

---

## License & Third-Party Notices

- **Source Code & `edge_model/hydronet.onnx`:** Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 `Nguyen Thanh Nam` (`@nguyenthanhnam14112-wq`).
- **Pretrained Models (downloaded locally, excluded from Git):** `NeuFlow v2` (`ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow`, Apache-2.0) and `eWaSR-Lite` (`huyhau0504-cmd/ewasr-lite`).
- **Public River Datasets (excluded from Git):** Zenodo Record `15002591` (CC-BY-4.0) and `localdevices/pyorc`.
