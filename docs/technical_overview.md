# HydroCast v7.3 Technical Overview

## 1. System Scope & Core Pipeline

HydroCast converts monocular river video (fixed shore cameras, bridges, or nadir/oblique UAVs) into metric 2D surface velocity fields $(u, v)$ in $\text{m/s}$, calibrated observability/uncertainty maps, hydrodynamic shear/vorticity features, and PHABSIM microhabitat suitability rankings. Runtime inference (`core/hydrocast/hydronet_infer.py`, `web_app/app.py`, `api/server.py`) is **100% PyTorch-free**, relying solely on NumPy, OpenCV, SciPy, and ONNX Runtime.

---

## 2. Geometry, Stabilization, & Preprocessing

1. **Perspective Orthorectification (`bodart_gt.py`, `perspective.py`)**:
   - **Exact Analytical `K`:** When Blender `ref_blender_*.dat` metadata is present, collapses the 4×4 projection matrix onto the water plane $Z = z_w$ to build exact $3 \times 3$ homographies ($\|\mathbf{H}_{i2w}\mathbf{H}_{w2i} - \mathbf{I}\| < 10^{-11}$).
   - **Hartley-Normalized 3D DLT + LM Refinement:** For 3D Ground Control Points (`GRP_*.dat`), solves normalized 3D DLT refined by Levenberg–Marquardt minimization of 2D reprojection error (never double-RANSAC), falling back to single deterministic 2D DLT for coplanar points.
   - **Orientation & Sign Guards:** Corrects negative homogeneous scale ($\text{median}(w) < 0$) and preserves physical 2D vorticity orientation ($\det(\mathbf{J}) < 0$ Y-axis guard).
2. **Nadir Water Segmentation (`dl_models.py`)**:
   - **Seed-Grown Channel Mask (`segment_nadir_water`):** Combines Excess Green vegetation exclusion ($\text{ExG} = 2G - R - B$) with temporal motion variance to locate the turbulent core seed, then expands via CIE-LAB color similarity ($\Delta E_{\text{LAB}} \le \max(32.0, 2.8\,\text{MAD})$) to retain slow margins while preserving dry vegetated or bright mid-channel islands.
   - **Oblique Deep Segmentation (`eWaSR-Lite` + Nadir Guard):** Detects maritime horizon collapse on nadir UAV frames and switches automatically to `segment_nadir_water`.
3. **Glare Suppression & Stabilization (`preprocess.py`)**:
   - **Percentile Highlight Inpainting + CLAHE (`suppress_glare`):** Masks specular sun-glint highlights ($\ge 97.5\text{th}$ percentile and $\ge 215$) and inpaints via Telea diffusion before local CLAHE contrast normalization, with a flat-water guard for mirror-calm scenes.
   - **Single-Hop Anchor Stabilization (`stabilize_sequence`):** Tracks sparse Lucas–Kanade features masked to static terrestrial banks (`static_mask`) to suppress UAV hover drift and handheld shake.

---

## 3. Surface Velocimetry, Adaptive Stride, & Photometric-Wavelet `HydroNet v7`

1. **FB-Gated Adaptive Frame Stride (`optical_flow.py`)**:
   - Evaluates candidate strides $s \in \{1, 2, 4, 8\}$ over `water_mask`, selecting the smallest $s$ whose median water displacement lands in $[0.75, 5.0]\text{ px}$ while keeping forward–backward consistency ratio $\le 0.35$.
   - Uses non-overlapping frame pairs $(i, i+s)$ whenever clip length permits, preventing overlapping-window autocorrelation bias in temporal QC.
2. **Photometric-Wavelet Edge Refiner (`hydronet_v7.py`, `edge_model/hydronet_v7.onnx`)**:
   - **External Interface:** `[1, 4, H, W]` FP32 `[u_init_px, v_init_px, g0_norm, g1_norm]` ($H, W \bmod 8 = 0$).
   - **Zero-Param In-Graph 10-Channel Stem:** Computes dynamic-shape-safe bilinear backward warp (`torch.cumsum` + `F.grid_sample`), photometric alignment residual $g_1(\mathbf{x}+\mathbf{u}) - g_0(\mathbf{x})$, fixed Sobel spatial gradients $(g_x, g_y)$, and L2-normalized 2D Haar DWT (`LH`, `HL`, `HH`) alignment error + local wavelet texture energy.
   - **Backbone (`127,491` params, `532.8 KB` FP32):** Depthwise-separable encoder/decoder with parallel dilated bottleneck ($d = 1, 2, 4$) and `BN+ReLU6` calibrated via 8-way D4 isotropic statistics, fusing to **`0` BatchNorm nodes** in ONNX (`max_abs_diff = 4.8e-7`).
   - **Training Loss (`A_EPE_Static`):** Charbonnier EPE on water + `0.50` static bank zero-flow penalty + `0.15` calibrated confidence loss (`lambda_div = 0.0`, since 2D pixel-space divergence penalty degrades oblique perspective accuracy).

---

## 4. Calibrated Zero-GT Observability Gating (`optical_flow.py`, Exp 22)

- **Temporal Consistency QC (`compute_temporal_qc_weights`, inspired by Hao et al., 2026):** Computes per-pixel circular directional standard deviation $\sigma_\theta$ and speed coefficient of variation $\text{CV}_{|\mathbf{v}|}$ across time steps, forming soft reliability weights $w_{\text{QC}} = \exp(-\frac{1}{2}(\sigma_\theta / 0.30)^2) \exp(-\frac{1}{2}(\text{CV} / 0.25)^2)$.
- **Complementary Calibration:** `HydroNet v7 + Temporal Consistency QC` achieves **AUSE = `0.2675`** (`AURG = +0.1716`, 95% block CI `[-0.2626, -0.0844]` vs Random) vs `0.3740` for `RAW dis_medium + QC`, while `Combined (conf * QC)` cuts 10-bin Expected Calibration Error (`ECE`) from `0.4422` down to **`0.0909`**.

---

## 5. Wind-Wave Separation, Bathymetry, & PHABSIM Microhabitat Mapping

1. **3D-FFT Gravity-Capillary Wave Separation (`wave_dispersion.py`)**:
   - Fits the linear dispersion relation $\omega = \mathbf{k}\cdot\mathbf{U} \pm \sqrt{(g + \frac{\sigma}{\rho}k^2)k\tanh(kh)}$ in 3D spatiotemporal spectra to separate bulk river advection $\mathbf{U}$ from opposing wind waves and estimate shallow wave-dispersion depth when spectral SNR passes observability gates.
2. **Clear-Shallow Stumpf & Riffle-Guarded Manning Depth (`stillwater_bathymetry.py`)**:
   - Uses Stumpf (2003) log-band ratio in clear shallow water; in turbid reaches, uses damped Manning inversion ($\text{rel\_vel}^{0.65}$, shrinkage `0.35`) with an automatic **riffle-pool guard** ($\text{CV}_{|\mathbf{v}|} > 0.45 \to$ constant anchor) to prevent depth sign inversion.
3. **Multiplicative PHABSIM HSI & 12-Step RK2 Cast Tracing (`habitat_score.py`)**:
   - Converts surface speed to depth-averaged speed via USGS $\alpha = 0.85$, evaluates species-specific PHABSIM suitability $\text{SI}_v^{1-w_d}\text{SI}_d^{w_d}$ multiplied by bounded physical shear/vorticity/shelter cues (`[0, 100]` cross-reach comparable), and traces upstream cast-entry points via 12-step RK2 integration with obstacle collision stopping.
