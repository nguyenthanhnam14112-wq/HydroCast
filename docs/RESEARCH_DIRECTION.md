# HydroCast Research Direction & Publication Roadmap

## 1. Reframed Research Thesis

**Primary Scientific Contribution:**
Sub-600 KB **photometric-wavelet edge optical river velocimetry** (`HydroNet v7`, `532.8 KB` FP32 ONNX, `127,491` params, `0` fused BN nodes, zero PyTorch runtime) paired with **calibrated, zero-GT observability gating** (Temporal Directional/Magnitude Consistency QC inspired by Hao et al., 2026 + `HydroNet conf_map`) and **exact analytical `K` / 3D-DLT perspective orthorectification**.

> **Terminology & Scope Discipline:** Production `HydroNet v7` (`v7.1-A_EPE_Static`) is trained with `lambda_div = 0.0` (Charbonnier EPE + static bank zero-flow penalty + confidence calibration) and an in-graph Sobel/2D-Haar photometric stem. We therefore avoid calling it a "PINN" and instead frame it accurately as a **photometric-wavelet edge flow refiner**.

**Downstream Engineering Application:**
Converting calibrated 2D surface velocity fields ($\text{m/s}$), eddy vorticity, and current-seam shear into **PHABSIM hydraulic microhabitat suitability (HSI)** maps and 12-step RK2 upstream cast-entry trajectories via a PyTorch-free Streamlit web app, hardened HTTP API, and Flutter companion scaffold.

---

## 2. Six Quantitative Findings & Honest Negative Results (`v7.3`)

1. **Exact-`K` Oblique River Velocimetry (`results/statistical_rigor_benchmark.json`):**
   - On held-out Bodart `07_oblique00 + 08_oblique01` (`8,474` GT points across `32` spatial `2m×2m` blocks, `max_pairs=12`), `DIS-Med + HydroNet v7` (`532.8 KB`) achieves **EPE = `0.2163 m/s`** *(statistically tied with `dis_medium` `0.2156 m/s`, delta `+0.0007 m/s`, CI `[-0.0297, +0.0302]`; slightly ahead of `40.2 MB` `neuflow_v2` `0.2179 m/s`)*, **lowest Speed MAPE (`11.25%`)**, and **lowest static bank leakage (`0.1517 px`, `-33.8%` vs `dis_medium`)** at **77× smaller weights** and **7× faster CPU speed** (`7.71` vs `1.11 FPS`) than `neuflow_v2`.
   - **Shared-simulation caveat:** All 8 Bodart scenes (`01..08`, Bodart et al., 2022) render the same Blender CFD simulation from 8 camera poses, so the split is **camera-pose-disjoint** rather than river-disjoint.
   - **CPU speed tradeoff:** `HydroNet v7` runs at `7.71 FPS` end-to-end (`55.48 ms` / `18.02 FPS` standalone ONNX at `272×480`) vs `50.94 FPS` for `dis_medium`. Its net value lies in **observability calibration, static bank suppression, and real-river consensus** (findings #2 and #3 below).
   - **Locked Synthetic Test (`20` scenes) & D4 Rotation-Equivariance Check:** On `syn_locked_test` (`20` scenes), `HydroNet v7` cuts water EPE by **`-26.4%`** (`0.5496 → 0.4045 px`) and bank leakage by **`-53.7%`** (`0.1883 → 0.0872 px`). On in-distribution 90°/180° rotated synthetic glare clips (explicitly NOT OOD), Vector EPE drops by **`-25.6%`** and **`-26.8%`**.

2. **Zero-GT Uncertainty Sparsification (AUSE, AURG) & ECE Calibration (`results/uncertainty_sparsification_ause.json`):**
   - Evaluated via Ilg et al. (2018), Poggi et al. (2020), and Kim & Huang (2026) (`0%–99%` removal, bilinear sampling on `8,474` Bodart GT points):
   - **`HydroNet v7 + Temporal Consistency QC`** achieves **AUSE = `0.2675`**, **AURG = `+0.1716`** *(95% block CI vs Random `[-0.2626, -0.0844]`; `-20.0%` EPE at 50% kept; $\rho = +0.4024$)* — decisively outperforming the 0 KB classical baseline **`RAW dis_medium + Temporal Consistency QC`** (**AUSE = `0.3740`**, **AURG = `+0.0837`**, non-significant CI `[-0.2029, +0.0413]`).
   - Addressing Kim & Huang (2026)'s scale-invariance critique of AUSE, **`Combined (conf * QC)`** cuts 10-bin Expected Calibration Error (`ECE`) from `0.4422` down to **`0.0909`** (comparable to Stone & Peterson 2026 IROS `0.03–0.06` on Sintel).

3. **Real Fixed-Camera Adverse-Weather OOD Benchmark (`results/diverse_real_rivers_ood.json`):**
   - Zero-shot evaluation across all **13 real fixed-camera monitoring clips** from **Khan & Young (2026, Zenodo `21047541`)** (Daylight, Night, Low-Light, Snow, Sun-Glare) + held-out `geul_control.mp4` (`14` clips total):
   - `HydroNet v7` achieves the **lowest static bank leakage (`0.0188 px`** vs `0.0236` `dis_medium` and `0.0303` `neuflow_v2`), **higher Temporal QC pass rate (`18.2%` vs `15.4%`)** while properly abstaining at Night (`0.0%` QC), **`-14.2%` closer consensus EPE to `NeuFlow v2`** (`0.2109` vs `0.2459 px`), and **`8.7×` faster CPU speed** (`5.63` vs `0.65 FPS`).

4. **Leak-Free 6-Arm Validation-Only Ablation (`results/pinn_ablation_controlled.json`):**
   - Evaluated strictly on validation cameras `03_side00 + 04_side01` across 3 seeds `[42, 137, 2026]` with unconfounded random water-biased crops + per-sample D4 (zero locked test `07/08` leakage):
   - On 20-epoch side-bank validation, adding supervised gradient matching (`B_+SupGrad`: `0.3663 ± 0.0642 m/s`) and mild 2D divergence (`C_+Div2D`: `0.3589 ± 0.0303 m/s`) reduced validation EPE and cut across-seed variance by **3×** compared to `A_EPE_Static` (`0.4719 ± 0.0970 m/s`). Under `A_EPE_Static`, `BN+ReLU6` achieved **2.2× lower variance** than `GN+SiLU` (`±0.0970` vs `±0.2135 m/s`) and fused to `0` BN nodes in ONNX. Future `v8` training should explore 40-epoch `B_+SupGrad` / `C_+Div2D` checkpoints selected purely on `03+04`.

5. **Multi-Sensor Nordic UAV & Bathymetry Audit (`Bandini et al., 2022`, `results/bandini_adcp_validation.json`, `results/bandini_depth_validation.json`):**
   - SHA-256 audit flags `Ätran/MFpro.mat` as a duplicate of `Kilan/MFpro.mat` (consistent with Bandini et al., 2022 noting Ätran has no in-situ GT); `Krokån` patches `vel_surf == 0` probe dropouts with `vel_0_2` (`0.3132` vs `PIV.mat 0.3178`); `Kilan` excludes 13 dry mid-channel island zeros (`0.5161` vs `PIV.mat 0.5055`).
   - LAB seed-grown nadir water segmentation + UAV stabilization + 3s clips cut 4-river MAE by ~40% (`DIS-Med = 0.2308 m/s`, `HydroNet v7 = 0.2490 m/s`; `Krokån` `v7 = 0.0868 m/s`, `Ätran` `v7 = 0.0202 m/s` vs PIVlab), while honestly exposing v7's degradation on slow-glare `Guden_GamleSkibelundvej` (`0.2119` vs `0.0822 m/s`) and low-contrast `Guden_Svostrupvej` (`0.6%` QC pass rate).
   - Riffle-guarded damped Manning depth (`stillwater_bathymetry.py`, `vel_cv > 0.45` guard) cuts 5-river relative profile MAE from `0.378 m → 0.240 m` (beating constant mean depth `0.275 m`, given known reach-mean `anchor_m`).

6. **Ecological Guild-Transfer & Site-Disjoint CV (`results/fish_field_validation.json`):**
   - **Walloon (`13` streams, `3,549` fish after excluding `41` non-fish Signal Crayfish, $\alpha = 0.85$):** `43.9%` of individuals are slow-pool `Minnow` (`1,559`, $\rho(-\text{vel}) = +0.6602$), whereas rheophilic `Brown trout + Bullhead` (`576`) prefer faster shallow riffles ($\rho(-\text{vel}) = -0.2582$).
   - **Hagmayer (`1,406` quadrats, `10` sites, 6 Poeciliidae species, $\alpha = 1.0$, cleaned non-NaN quadrat-level):** Removing watershed-absence `NaN`s and 6× pseudoreplication reveals strong species-level velocity signals (e.g., `brachi` `occ=0.4406, ρ(-v)=+0.6777`; `gilli` `occ=0.3164, ρ(-v)=+0.5096`). Under 5-fold site-disjoint `GroupKFold` CV, `empirical_2d_vel_depth` reaches **OOF ROC-AUC = `0.7263`** vs `0.7163` for `-velocity`, whereas out-of-guild adult Largemouth Bass PHABSIM drops to `0.5940`.

---

## 3. Roadmap & Key References

### Desk-Side Milestones
- [x] PyTorch-free ONNX runtime (`requirements.txt` vs `requirements-train.txt`, verified in CI).
- [x] Temporal Consistency QC + water-masked adaptive stride wired across library, API, and web UI.
- [x] Zero-GT AUSE, AURG, and 10-bin ECE calibration benchmarked against 0 KB `dis_medium + QC`.
- [x] Leak-free 6-arm validation-only ablation (`03_side00 + 04_side01`, zero test leakage).
- [x] Real fixed-camera adverse-weather OOD benchmark on **Zenodo `21047541`** (`13` clips + `geul_control`).
- [x] Cleaned ecological guild-transfer & site-disjoint `GroupKFold` CV study.

### External Fieldwork Milestones (Required for Journal-Grade Ecological Claims)
- [ ] **Paired ADCP/LSPIV Field Campaign:** Co-locate oblique smartphone video (4-point surveyed homography) with ADCP / ADV transects across turbid tropical/Vietnamese rivers.
- [ ] **Paired Camera-to-CPUE Angling Validation:** Blind paired trials testing whether `HSI >= 85` targets yield higher catch-per-unit-effort (CPUE) than `HSI <= 50` controls.

### Key Verified References
- Bodart et al. (2022), *Water Resources Research* 58, `10.1029/2022WR032251` (Zenodo `6956608`); Bodart et al. (2024), *WRR*, `10.1029/2023WR034740`.
- Bandini et al. (2022), *Remote Sensing* 14(5), 1277, `10.3390/rs14051277` (Zenodo `5149856`).
- Ljubičić et al. (2024), *Environmental Modelling & Software* 173, 105938, `10.1016/j.envsoft.2023.105938` (`SSIMS-Flow`).
- Hao et al. (2026), *Journal of Hydrology*, `10.1016/j.jhydrol.2026.136025` (Confidence-based river velocimetry QC).
- Khan & Young (2026), Zenodo `10.5281/zenodo.21047541` & SSRN `10.2139/ssrn.6431270`.
- Ilg et al. (2018), *ECCV*; Poggi et al. (2020), *CVPR*; Kim & Huang (2026), `arXiv:2611.19188`; Stone & Peterson (2026), *IEEE/RSJ IROS* (`RAFT-U`).
