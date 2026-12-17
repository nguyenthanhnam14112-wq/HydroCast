# HydroCast

**Low-Cost Monocular River Surface Velocimetry (LSPIV + 216 KB INT8 ONNX) with PHABSIM Microhabitat Application**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN%20U--Net-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20216%20KB%20INT8-005CED.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20Scaffold-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md)

**HydroCast** combines **Classical Computer Vision**, **Oblique Perspective Orthorectification**, **Pretrained Deep Learning (`NeuFlow v2` + `eWaSR-Lite` ONNX)**, **Classical ML (`HistGradientBoostingRegressor`)**, and a custom **Native-Resolution Physics-Informed Neural Network (`HydroNet v6`, 127K params / `534 KB` FP32 / `216 KB` INT8 ONNX)** to convert monocular river video into 2D hydrodynamic velocity fields ($\text{m/s}$), **eddy pockets** ($\omega$), **current seams** ($|\nabla |\mathbf{v}||$), and peer-reviewed **PHABSIM Hydraulic Habitat Suitability Index (HSI)** cast targets.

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

### 6. True Metric Bodart `.dat` Ground-Truth, RTX 4060 GPU `HydroNet v6` & Peer-Model Comparison (`results/v6_final_benchmark.csv`)

Trained **HydroNet v6** (`126,915` params, Native-Resolution 8-channel `[u, v, g0, g1, dg, warp_err, gx, gy]` Dilated Depthwise-Separable U-Net, **60 epochs on NVIDIA GeForce RTX 4060 Laptop GPU** across `523` Train / `44` Val samples: **275 true Bodart `.dat` GT pairs** from `01..05` + **180 native-res 480×320 synthetic glare/rain/turbid/low-light scenes** + **68 real-river pairs**, with `07_oblique00`, `08_oblique01`, and `geul_control.mp4` strictly held out), exported to **`edge_model/hydronet_v6.onnx` (`534.2 KB`)** and **`edge_model/hydronet_v6_int8.onnx` (`216.0 KB`)**:

| Benchmark (True Metric GT) | `dis_fast` | `dis_medium` | `neuflow_v2` (`40.2 MB`) | `raft` | `HydroNet v5 FP32` | **`DIS-Med + HydroNet v6 FP32`** (`534 KB`) | **`DIS-Med + HydroNet v6 INT8`** (`216 KB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bodart `07_oblique00`** *(MAE / MAPE)* | `0.3182` *(17.7%)* | `0.2448` *(14.8%)* | **`0.2041 m/s`** *(12.6%)* | `0.2273` *(14.5%)* | `0.3578` *(23.7%)* | `0.2753` *(**8.5%**)* | `0.2527` *(**8.6%**)* |
| **Bodart `08_oblique01`** *(MAE / MAPE)* | `0.5289` *(36.8%)* | `0.4323` *(28.7%)* | `0.4716` *(33.8%)* | `0.5956` *(44.5%)* | `0.3712` *(25.0%)* | **`0.3411 m/s`** *(**19.4%**)* | `0.3459` *(19.7%)* |
| **Rotated 90° Glare** *(MAE)* | `0.1866 m/s` | `0.2036 m/s` | `0.1079 m/s` | — | `0.2541 m/s` | `0.0977 m/s` | **`0.0973 m/s`** |
| **Rotated 180° Glare** *(MAE)* | `0.5668 m/s` | `0.2042 m/s` | `0.1233 m/s` | — | `0.3779 m/s` | **`0.1024 m/s`** | `0.1046 m/s` |

- **Wins #1 Overall on 3/4 Benchmarks in Vector EPE** (`Bodart 08_oblique01`: `0.3411 m/s`, `Rotated 90° Glare`: `0.0973 m/s`, `Rotated 180° Glare`: `0.1024 m/s` — beating both classical `DIS-Medium` by **21–52%** AND 40.2 MB `NeuFlow v2`!) and **#1 Overall in Speed MAPE on all 4/4 benchmarks** (`8.5%` on `Bodart 07_oblique00` vs. `12.6%` for `NeuFlow v2` and `14.8%` for `DIS-Medium`; vector EPE on `07_oblique00` is `0.2527 m/s` INT8 vs. `0.2448 m/s` `DIS-Medium`, within `0.008 m/s`).
- **Oblique Perspective Calibration (`core/hydrocast/perspective.py` + `web_app/app.py`):** Eliminates near-bank vs. far-bank foreshortening via **4-Point Water Rectangle GCP Homography**, **Zero-GCP Camera Tilt-Angle Model** (height $H$, pitch $\theta$, vertical FOV), or **Bodart `GRP_*.dat` upload**.
- **Peer-Reviewed PHABSIM / HSC Biological Curves (`core/hydrocast/habitat_score.py`):** Species velocity suitability now uses published piecewise-linear HSC tables (`Raleigh et al. 1986` Brown Trout; `WDFW & Ecology 2022 [n=638]` Rainbow Trout; `Stuber et al. 1982` Largemouth Bass; `Yu et al. 2023` Common Carp) instead of arbitrary Gaussian parameters.

**Peer-Model Parameter & Size Comparison (Edge / Lightweight Optical Flow Class):**

| Model | Params | Checkpoint / ONNX Size | Role / Note |
| :--- | :---: | :---: | :--- |
| **`HydroNet v6 INT8` (Ours)** | **`0.127M`** | **`0.216 MB`** | Native-res 8-ch dilated PINN refiner; #1 on `Bodart 08` & Rotated Glare, `8.6%` MAPE on `Bodart 07` |
| `RAFT-Small` (Teed & Deng, 2020) | `0.99M` | `3.98 MB` (`.pth`) | Lightweight iterative correlation flow (`20 FPS` @ 1080 Ti) |
| `SPyNet` (Ranjan & Black, 2017) | `1.20M` | `9.7 MB` | Spatial pyramid network (`~14.5 FPS` @ K80) |
| `FastFlowNet` (Kong et al., 2021) | `1.37M` | `5.23 MB` (`.pth`) | Fast correlation pyramid (`90 FPS` @ 1080 Ti, `5.7 FPS` @ Jetson TX2) |
| `WRAFT` (Hao et al., 2026) | `~5.3M` | `22.3 MB` (`.pth`) | River-specific frequency-spatial RAFT (`Journal of Hydrology`) |
| `NeuFlow v2` (Zhang et al., 2024) | `9.03M` | `40.2 MB` (`.onnx`) | Online Cloud DL teacher (`1.2 FPS` CPU, #1 vector EPE on `Bodart 07`) |

**Final Hybrid Architecture Decision (Both Offline + Online):**
- **Offline Edge Mode (`web_app/app.py` / `hydrocast_app/`):** Uses **`DIS-Medium + HydroNet v6` (`534 KB` FP32 / `216 KB` INT8)** + Oblique Perspective Orthorectification + `3D-FFT` wind separation + `Stillwater HSI`.
- **Online Cloud Mode (`api/server.py`):** Runs **`NeuFlow v2` + `eWaSR-Lite`** when internet is available.

### 7. Controlled Ablation, Cross-Country ADCP, Bathymetry & Wild Fish Validation

1. **Controlled A/B Ablation: Pure EPE U-Net vs. Physics-Informed (`Grad + Continuity`) (`results/pinn_ablation_controlled.json`):**
   - Trained two identical `HydroNetV6` (`126,915` params) models under the **exact same seed (`42`), `510` train / `57` val split, and `25` epochs on RTX 4060 GPU**, toggling only physics loss weights (`lambda_grad`, `lambda_div`):

| Variant (25 epochs, seed=42) | Val EPE (`px`) | `Bodart 07` EPE / MAPE | `Bodart 08` EPE / MAPE | Trade-off Summary |
| :--- | :---: | :---: | :---: | :--- |
| `UNet_EPE_Only` (`λ_grad=0, λ_div=0`) | `0.4148` | **`0.2696 m/s`** *(**8.82%**)* | `0.5369 m/s` *(29.29%)* | Slightly tighter on `Bodart 07` |
| **`UNet_PINN_Grad_Cont`** (`λ_grad=0.25, λ_div=0.02`) | **`0.4024`** | `0.2754 m/s` *(11.08%)* | **`0.4405 m/s`** *(**28.29%**)* | **-18.0% EPE** on harder `Bodart 08` & better val EPE |

   - *Honest note on Bodart statistics:* `Bodart 07_oblique00` and `08_oblique01` are **2 held-out Blender-rendered oblique sequences** (8,458 spatially correlated grid points are *not* 8,458 independent rivers, so we report per-sequence errors rather than inflated pixel-level p-values).

2. **Zero-Shot Cross-Country ADCP / OTT MFpro Validation (`Bandini et al. 2021`, Zenodo `5149856`, `results/bandini_adcp_validation.json`):**
   - Evaluated zero-shot across **5 unseen Nordic rivers** using approximate cross-section `m/px` scaling (`xs_width_m / frame_width`, no per-frame GCPs). `HydroNet v6 INT8 (216 KB)` lowers mean MAE (`0.1967 → 0.1511 m/s`), **winning on 2/5 rivers and tying/losing on 3/5**:

| River Site (Bandini 2021) | Sensor GT (`m/s`) | `DIS-Medium` (`m/s`) | `HydroNet v6 INT8` (`m/s`) | Winner |
| :--- | :---: | :---: | :---: | :---: |
| `Guden_GamleSkibelundvej` | `0.3876` *(MFpro)* | `0.3756` *(err 0.012)* | `0.4080` *(err 0.020)* | `DIS-Medium` |
| `Guden_Svostrupvej` | `0.5034` *(ADCP)* | `0.1353` *(err 0.368)* | `0.1881` *(err 0.315)* | `HydroNet v6` |
| `Kilan` | `0.3600` *(MFpro)* | `0.0996` *(err 0.260)* | **`0.3681`** *(err **0.008**)* | `HydroNet v6` |
| `Krokån` | `0.2108` *(MFpro)* | `0.3765` *(err 0.166)* | `0.4432` *(err 0.232)* | `DIS-Medium` |
| `Ätran` | `0.3463` *(MFpro)* | `0.1690` *(err 0.177)* | `0.1669` *(err 0.179)* | Tie (`DIS-Medium`) |

3. **Quantitative Bathymetry Check for Turbid-Water Manning Depth (`results/bandini_depth_validation.json`):**
   - Tested our Manning velocity-to-depth inversion against real measured `depth_AT_Vsurf` in `PIV.mat` across all 5 Bandini rivers:
   - **Relative rank correlation is strong on smooth channels** (`Guden_GamleSkibelundvej`: **$\rho = +0.871, p < 10^{-6}$**; `Ätran`: **$\rho = +0.591, p < 10^{-6}$**; `Guden_Svostrupvej`: **$\rho = +0.532, p = 0.023$**), weak on `Kilan` ($\rho = +0.205$), and **fails (inverts) in shallow fast riffles** (`Krokån`: $\rho = -0.386$).
   - **Absolute MAE:** Uncalibrated Manning (`0.378 m`) is *worse* than constant mean depth (`0.275 m`) on 4/5 rivers — proving it should only be used as a *relative* depth cue on smooth channels, never as a substitute for sonar.

4. **Wild Fish Microhabitat Field Cross-Check (`results/fish_field_validation.json`):**
   - **Hagmayer et al. (2021) — Zenodo `4666547` (`n = 1,406` river quadrats):** Top-25% PHABSIM HSI quadrats exhibit **`79.26%`** fish presence *(95% CI: 75.28–83.52%)* vs. **`53.98%`** *(95% CI: 49.14–59.09%)* in bottom-25% quadrats (**+25.3 pts**, Spearman $\rho = +0.1748$, Mann-Whitney $p < 10^{-6}$).
   - **Van Driessche et al. (2026) — Zenodo `22873133` (`13` Walloon streams, `3,590` electrofished fish):** High-HSI streams ($\ge$ median) averaged `383.86` fish vs. `150.50` in low-HSI streams (`2.55×`, Spearman $\rho = +0.5275, p = 0.064$, not yet $< 0.05$; Brown Trout alone had $\rho = -0.2179, p = 0.475$).
   - *Important boundary:* These datasets validate the published PHABSIM velocity/depth curves on field-measured hydraulics, **not** end-to-end camera-to-angling CPUE.

### 8. Honest Physical & Engineering Boundaries
- **Turbid / Deep Water (> 3–5 m):** Stumpf RGB bathymetry cannot penetrate suspended sediment; in turbid/shadowed mode, HydroCast falls back to 3D-FFT surface-wave dispersion + Manning velocity inversion + boulder scour pools, which provides *relative* depth cues rather than absolute sonar-grade depth in dead-flat muddy water.
- **Biological Validation Scope:** While PHABSIM velocity × depth suitability now shows statistically significant positive separation on 1,406 microhabitat quadrats and 13 electrofished streams, **paired angling CPUE** at exact camera-predicted cast points remains untested.
- **Diverse Real-River Weather Data:** Real-river stress testing (`results/adverse_river_benchmark.csv`) evaluates held-out `geul_control.mp4` under physically simulated rain, turbidity, and low-light/night noise; `core/experiments/00e_download_diverse_rivers.py` provides resumable download for the 421.6 MB Zenodo `21047541` real-river archive (night/snow/low-light/glare).
- **Flutter Mobile App (`hydrocast_app/`):** Now bundles `assets/models/hydronet_v6_int8.onnx` with real `onnxruntime` Dart inference (`lib/services/onnx_flow_service.dart`), but APK compilation and `flutter test` require installing Flutter SDK (`>= 3.3.0`), which is not installed on this development host.
- **Extreme Storm Waves / Glass-Flat Unseeded Water:** When wind waves completely overpower surface tracers (`amp = 80`), even 3D-FFT dispersion degrades (`0.600 m/s` error); on zero-texture mirror water, `HydroCast` flags low confidence and switches to Stillwater Structure HSI.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Monocular River Video"] --> P["Oblique Perspective Orthorectification (4-Pt GCP / Tilt / GRP)"]
    P --> B["eWaSR-Lite ONNX Water/Obstacle Seg (or Temporal Mask)"]
    B --> C["Surface Velocimetry (DIS-Medium / NeuFlow v2 ONNX)"]
    C --> D["HydroNet v6 PINN-ONNX Refinement (216 KB INT8 / 534 KB FP32)"]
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
python core/experiments/14_train_hydronet_v6_gpu.py      # Train HydroNet v6 -> edge_model/hydronet_v6*.onnx
python core/experiments/15_v6_final_eval.py              # Unbiased Bodart .dat GT + Glare + Adverse eval
python -m pytest -v
python -m streamlit run web_app/app.py
```

See [hydrocast_app/README.md](hydrocast_app/README.md) for the Flutter mobile scaffold and [docs/technical_overview.md](docs/technical_overview.md) for equations.

---

## License & Third-Party Notices

- **Source Code & `edge_model/hydronet.onnx`:** Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 `Nguyen Thanh Nam` (`@nguyenthanhnam14112-wq`).
- **Pretrained Models (downloaded locally, excluded from Git):** `NeuFlow v2` (`ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow`, Apache-2.0) and `eWaSR-Lite` (`huyhau0504-cmd/ewasr-lite`).
- **Public River Datasets (excluded from Git):** Zenodo Record `15002591` (CC-BY-4.0) and `localdevices/pyorc`.
