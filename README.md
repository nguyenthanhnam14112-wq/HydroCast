# HydroCast

**Photometric-Wavelet Edge Optical River Velocimetry (`532.8 KB` FP32 ONNX) with Calibrated Observability Gating & PHABSIM Microhabitat Mapping**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20533%20KB%20FP32-005CED.svg)](https://onnxruntime.ai/)
[![PyTorch-Free Inference](https://img.shields.io/badge/Inference-Zero%20PyTorch-10B981.svg)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20Scaffold-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md) · [Research Direction](docs/RESEARCH_DIRECTION.md) · [Technical Overview](docs/technical_overview.md)

**HydroCast (v7.3)** is a PyTorch-free edge optical river velocimetry system combining **Exact-`K` & 3D-DLT Oblique Perspective Orthorectification**, **Classical CV (`DIS` + Percentile Highlight Inpainting & CLAHE + water-masked FB-gated adaptive striding)**, a **`532.8 KB` 4-channel FP32 ONNX Residual Refiner (`HydroNet v7`, `127,491` params, `0` fused BN nodes, in-graph 10-ch Sobel + 2D-Haar DWT stem, `55.48 ms` / `18.02 FPS` standalone CPU at `272×480`)**, and **calibrated zero-GT observability gates (Temporal Consistency QC + `HydroNet conf_map`)** — with a downstream **PHABSIM Hydraulic Habitat Suitability Index (HSI)** and 12-step RK2 upstream cast-entry application.

---

## Highlights & Primary Benchmark Results (`v7.3`)

### 1. Held-Out Exact-`K` Bodart `07+08` (`8,474` GT points, `32` spatial `2m×2m` blocks, `max_pairs=12`)

| Model | Paradigm | Size (KB) | Vector EPE (`m/s`, 95% Block CI) | Speed MAPE (%, 95% Block CI) | Bank Leakage (`px`) | End-to-End CPU FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dis_fast` | Classical CV | `0.0` | `0.2648` *(0.2220–0.3130)* | `12.42%` *(8.82–16.60%)* | `0.2308` | **`60.94`** |
| `dis_medium` | Classical CV | `0.0` | **`0.2156`** *(0.1833–0.2534)* | `11.61%` *(8.38–15.56%)* | `0.2293` | `50.94` |
| **`DIS-Med + HydroNet v7 FP32`** | **Edge-ONNX (`v7.1-A_EPE_Static`)** | **`532.8`** | `0.2163` *(0.1860–0.2504)* | **`11.25%`** *(**8.48–14.42%**)* | **`0.1517`** | `7.71` |
| `neuflow_v2` | Pretrained DL ONNX (`40.2 MB`) | `41,213.1` | `0.2179` *(0.1788–0.2606)* | `12.79%` *(9.27–16.66%)* | `0.2712` | `1.11` |

- **77× Smaller & 7× Faster than `NeuFlow v2`:** Paired 2m×2m spatial block-bootstrap delta EPE (`HydroNet v7 − dis_medium`) is `+0.0007 m/s` *(95% CI: `-0.0297` to `+0.0302` — statistically tied with `dis_medium` and slightly ahead of `40.2 MB` `neuflow_v2` at `0.2179 m/s`)*, while **`HydroNet v7` achieves the lowest Speed MAPE (`11.25%`) and cuts static bank leakage by `-33.8%` (`0.1517 px` vs `0.2293 px`)**.
- **Shared-Simulation Caveat:** All 8 Bodart scenes (`01..08`, Bodart et al., 2022) render the same Blender fluid simulation from 8 camera poses (camera-pose-disjoint, not river-disjoint).
- **Locked Synthetic Test (`20` scenes) & In-Distribution D4 Rotation-Equivariance (`results/statistical_rigor_benchmark.json`):**
  - **`syn_locked_test` (`20` unseen randomized boulder scenes):** `HydroNet v7` cuts water EPE by **`-26.4%`** (`0.5496 → 0.4045 px`) and static bank leakage by **`-53.7%`** (`0.1883 → 0.0872 px`).
  - **In-Distribution D4 Rotation-Equivariance + Glare Check (NOT OOD):** Rotated 90° Vector EPE drops **`-25.6%`** (`0.0666 → 0.0496 m/s`); Rotated 180° drops **`-26.8%`** (`0.0676 → 0.0494 m/s`).

### 2. Zero-GT Uncertainty Sparsification (AUSE, AURG) & ECE Calibration (`results/uncertainty_sparsification_ause.json`)

Evaluated on `8,474` held-out Exact-`K` Bodart `07+08` points (`0%–99%` removal, bilinear sampling; Ilg et al. 2018; Poggi et al. 2020; Kim & Huang 2026; Hao et al. 2026):

| Observability Gate | Pooled AUSE (↓) | AURG (↑) | 10-Bin ECE (↓) | ΔAUSE vs Random *(95% Block CI)* | EPE@50% Kept (`m/s`) | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HydroNet v7 + Temporal Consistency QC`** | **`0.2675`** | **`+0.1716`** | `0.4422` | **`-0.1716`** *([-0.2626, -0.0844])* | **`0.1729`** *(-20.0%)* | **`+0.4024`** |
| **`HydroNet v7 Combined (conf * QC)`** | `0.2975` | `+0.1416` | **`0.0909`** | `-0.1416` *([-0.2404, -0.0327])* | `0.1757` *(-18.7%)* | `+0.3449` |
| **`HydroNet v7 conf_map`** | `0.2946` | `+0.1445` | `0.1167` | `-0.1445` *([-0.2341, -0.0443])* | `0.1813` *(-16.2%)* | `+0.2934` |
| `RAW dis_medium + Temporal QC (0 KB)` | `0.3740` | `+0.0837` | `0.3784` | `-0.0837` *([-0.2029, +0.0413], n.s.)* | `0.1927` *(-10.6%)* | `+0.1625` |
| `Random baseline` | `0.4391` | `0.0000` | `0.2452` | `0.0000` | `0.2145` *(-0.8%)* | `+0.0151` |

- **Why `HydroNet v7` adds net value over `0 KB dis_medium`:** `HydroNet v7 + Temporal Consistency QC` cuts AUSE by **`-28.5%`** and doubles AURG (`+0.1716` vs `+0.0837`, statistically significant vs non-significant for raw `dis_medium + QC`), while `Combined (conf * QC)` reduces 10-bin Expected Calibration Error (`ECE`) from `0.4422` to **`0.0909`**.

### 3. Real Fixed-Camera Adverse-Weather OOD (`Zenodo 21047541` + `geul_control`, `14` Clips — `results/diverse_real_rivers_ood.json`)

Evaluated strictly zero-shot on all **13 real fixed-camera monitoring clips** from **Khan & Young (2026, Zenodo `21047541`: Daylight, Night, Low-Light, Snow, Sun-Glare)** + held-out `geul_control.mp4`:

| Model | Static Bank Leakage (`px`, ↓) | Temporal QC Pass (%) | Consensus EPE vs `NeuFlow v2` (`px`, ↓) | Mean CPU FPS (↑) |
| :--- | :---: | :---: | :---: | :---: |
| `dis_medium` (`0 KB`) | `0.0236` | `15.4%` | `0.2459` | **`24.80`** |
| **`DIS-Med + HydroNet v7` (`532.8 KB`)** | **`0.0188`** | **`18.2%`** *(0.0% at Night)* | **`0.2109`** *(-14.2%)* | `5.63` *(8.7× vs NeuFlow)* |
| `neuflow_v2` (`40.2 MB`) | `0.0303` | — | `0.0000` *(ref)* | `0.65` |

---

## System Architecture

```mermaid
flowchart LR
    A["Monocular River Video"] --> B["Oblique Orthorectification (Exact-K / 3D-DLT / 4-Pt / Tilt)"]
    B --> C["Water Mask & UAV Stabilization (LAB Seed-Grown Nadir or eWaSR-Lite)"]
    C --> D["Masked Adaptive Stride & Optical Flow (DIS / NeuFlow v2 / RAFT)"]
    D --> E["HydroNet v7 FP32 ONNX (532.8 KB, 4-ch, 0 BN, Zero PyTorch)"]
    E --> F["Temporal Consistency QC + Conf Gate (AUSE=0.268, ECE=0.091)"]
    F --> G["Fluid Physics (Speed, Vorticity, Shear, 3D-FFT Wind Sep) & PHABSIM HSI"]
    G --> H["Streamlit Web App, Hardened Cloud API & Flutter Companion Scaffold"]
```

---

## Visual Overview

| Zero-GT Uncertainty Sparsification (AUSE / AURG / ECE) | Real Fixed-Camera Adverse-Weather OOD (`Zenodo 21047541`, 14 Clips) |
| :---: | :---: |
| ![AUSE Uncertainty Sparsification](docs/assets/uncertainty_sparsification_ause.png) | ![Diverse Real Rivers OOD](docs/assets/diverse_real_rivers_ood.png) |

| Pareto Frontier (Size vs. Speed MAPE ± 95% Block CI) | Wild Fish Field Validation (`Zenodo 22873133` & `4666547`) |
| :---: | :---: |
| ![Pareto CI Benchmark](docs/assets/pareto_ci_benchmark.png) | ![Fish Field Validation](docs/assets/fish_field_validation.png) |

| Synthetic Boulder Stream (Exact GT Benchmark) | Real River (Geul River — Zenodo `15002591` Ortho) |
| :---: | :---: |
| ![Boulder Eddy Demo](docs/assets/demo_boulder_eddy.gif) | ![Real River Demo](docs/assets/demo_real_river.gif) |

---

## Ablation, Multi-Country UAV, Bathymetry & Ecological Audit

1. **Leak-Free 6-Arm Validation-Only Ablation (`results/pinn_ablation_controlled.json`, seeds `[42, 137, 2026]`, 20 epochs, random water-biased 256×256 crop + per-sample D4, evaluated strictly on Validation `03_side00 + 04_side01` — ZERO locked test `07/08` leakage):**

| Arm (20 ep, 3 seeds) | Norm / Act | Val `px` EPE | Val `03+04` EPE (`m/s`) | Val `03+04` MAPE (%) | Val Bank (`px`) | Rot90 Glare (`m/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_EPE_Static` | `BN+ReLU6` | `0.4024 ± 0.0050` | `0.4719 ± 0.0970` | `23.67 ± 6.13%` | `0.0834` | `0.0575` |
| `B_+SupGrad` (`λ_grad=0.20`) | `BN+ReLU6` | `0.4016 ± 0.0032` | `0.3663 ± 0.0642` | `18.05 ± 3.63%` | `0.0789` | `0.0611` |
| **`C_+Div2D`** (`+ λ_div=0.02`) | `BN+ReLU6` | `0.4068 ± 0.0050` | **`0.3589 ± 0.0303`** | **`17.58 ± 1.27%`** | `0.0807` | `0.0594` |
| `D_Full_v7_BN_ReLU6` | `BN+ReLU6` | `0.4137 ± 0.0107` | `0.4031 ± 0.1205` | `19.13 ± 6.20%` | `0.0793` | **`0.0530`** |
| `E_Full_v7_GN_SiLU` | `GN+SiLU` | **`0.3977 ± 0.0124`** | `0.4221 ± 0.0658` | `16.89 ± 2.35%` | **`0.0549`** | `0.0537` |
| `F_A_EPE_Static_GN_SiLU` | `GN+SiLU` | `0.3997 ± 0.0156` | `0.4472 ± 0.2135` | `21.36 ± 11.78%` | `0.0694` | `0.0585` |

   - *Honest diagnostic note:* Under unconfounded random cropping on side-bank validation cameras `03+04`, `B_+SupGrad` and `C_+Div2D` reduce 20-epoch validation error and cut across-seed variance by 3× vs `A_EPE_Static`. Under `A_EPE_Static`, `BN+ReLU6` cuts across-seed variance by **2.2×** vs `GN+SiLU` (`±0.0970` vs `±0.2135`) and fuses to `0` BN nodes in ONNX. Shipped `hydronet_v7.onnx` remains the 40-epoch `A_EPE_Static` checkpoint to avoid post-hoc test-set re-selection.

2. **Zero-Shot Nordic UAV / ADCP / MFpro Validation (`Bandini et al., 2022`, `results/bandini_adcp_validation.json`):**
   - SHA-256 guard excludes `Ätran/MFpro.mat` (misplaced copy of `Kilan/MFpro.mat`, consistent with Bandini et al., 2022; evaluated vs `PIV.mat = 0.4034 m/s`: `DIS-Med = 0.4156` err `0.0122`, `HydroNet v7 = 0.4236` err `0.0202 m/s`); `Krokån` patches `vel_surf == 0` dropouts with `vel_0_2` (`0.3132` vs `PIV.mat 0.3178`); `Kilan` excludes 13 dry mid-channel island zeros (`0.5161` vs `PIV.mat 0.5055`).
   - LAB seed-grown nadir water mask + UAV stabilization + 3s clips cut 4-river MAE by ~40%: **`DIS-Medium = 0.2308 m/s`** vs **`HydroNet v7 = 0.2490 m/s`** (`v7` wins on `Krokån` `0.0868` vs `0.1602` and `Kilan` `0.2907` vs `0.3015`, but trails on slow-glare `Guden_GamleSkibelundvej` `0.2119` vs `0.0822` and low-contrast `Guden_Svostrupvej` `0.4064` vs `0.3794`, which Temporal QC automatically flags at `0.6%` pass rate).

3. **Riffle-Guarded Bathymetry Validation (`results/bandini_depth_validation.json`):**
   - Evaluating `compute_riffle_guarded_manning_depth_1d` (`vel_cv > 0.45` guard) across all 5 Bandini rivers cuts relative cross-section depth MAE from `0.378 m → 0.240 m` vs `0.275 m` constant mean depth *(caveat: evaluates relative profile given known reach-mean `anchor_m`, not blind absolute depth)*.

4. **Cleaned Ecological Guild-Transfer & Site-Disjoint CV (`results/fish_field_validation.json`):**
   - **Walloon (`13` streams, `3,549` fish after excluding `41` non-fish Signal Crayfish, `α = 0.85`):** PHABSIM gives $\rho = +0.4341$ ($p = 0.1383$) vs total fish — beating `+depth` ($\Delta\rho = +0.5989$) but trailing `-velocity` ($\rho = +0.8022$) because `43.9%` of fish are slow-pool `Minnow` (`1,559`, $\rho(-\text{vel}) = +0.6602$), whereas rheophilic `Brown trout + Bullhead` (`576`) prefer faster riffles ($\rho(-\text{vel}) = -0.2582$).
   - **Hagmayer (`1,406` quadrats, `10` sites, 6 Poeciliidae species, `α = 1.0`, cleaned non-NaN quadrat-level):** Removing watershed-absence `NaN`s and 6× pseudoreplication recovers strong species velocity signals (`brachi` `occ=0.4406, ρ(-v)=+0.6777`; `gilli` `occ=0.3164, ρ(-v)=+0.5096`; `turru` `occ=0.5122, ρ(-v)=+0.3312`). Under 5-fold site-disjoint `GroupKFold` CV, `empirical_2d_vel_depth` reaches **OOF ROC-AUC = `0.7263`** ($\rho = +0.3297$) vs `0.7163` ($\rho = +0.3153$) for `-velocity`, while out-of-guild adult Largemouth Bass PHABSIM drops to `0.5940`.

5. **Honest Physical & Engineering Boundaries:**
   - **Turbid / Deep Water (> 3–5 m):** Stumpf RGB bathymetry cannot penetrate suspended sediment; HydroCast falls back to 3D-FFT surface-wave dispersion + riffle-guarded Manning inversion.
   - **Paired Live Angling Validation:** Camera-to-CPUE fieldwork remains untested; HSI ranks relative hydraulic microhabitat suitability, not guaranteed catch.
   - **Flutter Companion Scaffold (`hydrocast_app/`):** Bundles `assets/models/hydronet_v7.onnx` (`532.8 KB`) with `OnnxFlowService` / `HydroCastService.analyzeOfflineTensor` and passes `flutter test` on CI (`habitat_profile_test.dart` + `hydrocast_service_test.dart`); `lib/main.dart` currently previews sample streams until live camera frame-pair optical flow is wired in Dart.

---

## Repository Structure & Quickstart

```text
HydroCast/
├── core/
│   ├── hydrocast/         # PyTorch-free ONNX runtime, perspective, 3D-FFT, PHABSIM & Temporal QC
│   └── experiments/       # Reproducible benchmarks (16..23) & RTX 4060 GPU training
├── edge_model/            # Production hydronet_v7.onnx (532.8 KB) + legacy checkpoints
├── web_app/               # Streamlit Cloud-ready UI (zero PyTorch, adaptive stride & QC gating)
├── api/                   # Hardened Hybrid Cloud HTTP API (/health, /analyze)
├── hydrocast_app/         # Flutter companion scaffold & ONNX tensor runtime (hydronet_v7.onnx)
├── results/               # Benchmark JSON/CSV outputs
├── docs/                  # RESEARCH_DIRECTION.md, technical_overview.md, assets/
├── requirements.txt       # Lightweight web/API/ONNX inference deps (NO PyTorch)
├── requirements-train.txt # Full training & pytest suite deps (adds torch, onnx, pytest)
└── CITATION.cff           # Academic citation metadata
```

### 1. Lightweight Web App / API Runtime (Zero PyTorch — Streamlit Cloud Ready)

```bash
python -m pip install -r requirements.txt
python -m streamlit run web_app/app.py
```

### 2. Full Benchmarks, Training & Unit Tests

```bash
python -m pip install -r requirements-train.txt
python core/experiments/00_download_data.py
python core/experiments/00e_download_diverse_rivers.py      # Zenodo 21047541 (13 real river clips)
python core/experiments/17_statistical_rigor_benchmark.py    # Exact-K Bodart 07/08 + syn_locked_test
python core/experiments/22_uncertainty_sparsification_ause.py  # Zero-GT AUSE / AURG / ECE
python core/experiments/23_diverse_real_rivers_ood.py        # 14-clip real fixed-camera OOD
python -m pytest -v -W error::UserWarning
```

---

<details>
<summary>Legacy Development Archive (v1–v6)</summary>

- **v1/v2 (`edge_model/hydronet.onnx`, `1.05 MB`):** Early synthetic boulder-flow U-Net (`0.1515 m/s` on glare-corrupted synthetic scenes at `121.7 FPS`).
- **v3 (`hydronet_v3.onnx` / `hydronet_v3_tiny.onnx`):** First GroupNorm multi-domain model addressing 90°/180° rotation failure.
- **v4/v5 (`hydronet_v4*.onnx`, `hydronet_v5*.onnx`):** 6-channel canonical `256×160` models (later superseded because aspect squashing blurred fine surface ripples).
- **v6 (`hydronet_v6.onnx`):** Native-resolution 8-channel GroupNorm+SiLU refiner (superseded by `v7.3` in-graph 10-ch photometric/Haar stem + `BN+ReLU6` 0-BN ONNX fusion + Temporal Consistency QC).

</details>

---

## License & Third-Party Notices

- **Source Code:** Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 `Nguyen Thanh Nam` (`@nguyenthanhnam14112-wq`).
- **Pretrained Models (downloaded locally, excluded from Git):** `NeuFlow v2` (`ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow`, Apache-2.0) and `eWaSR-Lite` (`huyhau0504-cmd/ewasr-lite`).
- **Public Datasets (excluded from Git):** Bodart et al. (`Zenodo 6956608`), Bandini et al. (`Zenodo 5149856`), Khan & Young (`Zenodo 21047541`), Geul (`Zenodo 15002591`, CC-BY-4.0), `localdevices/pyorc`, Van Driessche et al. (`Zenodo 22873133`), and Hagmayer et al. (`Zenodo 4666547`).
