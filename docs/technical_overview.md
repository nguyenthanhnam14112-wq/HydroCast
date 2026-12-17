# HydroCast Technical Overview

## 1. Physical Motivation: Why Fish Hold in Eddies & Current Seams
In riverine hydraulics, hydrodynamic drag scales quadratically with flow speed ($F_d \propto v^2$). Fish minimize metabolic energy expenditure by holding station inside low-velocity recirculation zones (**eddies**) tucked behind submerged boulders, bridge pilings, or bank indentations. Simultaneously, high-velocity main-channel currents act as a drift conveyor carrying invertebrates and baitfish. The sharp velocity-gradient boundary separating fast conveyor flow from calm resting water is the **current seam** (shear layer).

## 2. Surface Velocimetry Pipeline
1. **Preprocessing (`preprocess.py`)**:
   - Optional handheld stabilization via sparse Lucas-Kanade feature tracking + RANSAC partial affine warping (`stabilize_frame_pair`).
   - **Specular Sun-Glare Suppression (`suppress_glare`)**: Masks saturated highlights ($\ge 97.5\text{th}$ percentile, $\ge 215$), inpaints them with Telea diffusion, and applies CLAHE contrast enhancement to recover surface ripple texture.
   - **Obstacle Detection (`detect_static_obstacles`)**: Identifies boulders and banks via low temporal pixel standard deviation.
2. **Dense Velocity Estimation (`optical_flow.py`)**:
   - Compares `DIS-Fast`, `DIS-Medium`, `Farneback`, and a custom NumPy **FFT-LSPIV** (2D FFT normalized cross-correlation with parabolic sub-pixel peak fitting).
   - Converts pixel displacements $(\Delta x, \Delta y)$ into physical velocity $(u, v)$ in $\text{m/s}$ using camera FPS and spatial scale ($\text{meters/pixel}$).

## 3. 2D Fluid Dynamics Features (`fluid_physics.py`)
From the smoothed velocity field $(u, v)$:
- **Flow Speed:** $|\mathbf{v}| = \sqrt{u^2 + v^2}$
- **Vertical Vorticity (Eddy detector):** $\omega = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$
- **Spatial Shear Rate (Current Seam detector):** $S = \sqrt{\left(\frac{\partial |\mathbf{v}|}{\partial x}\right)^2 + \left(\frac{\partial |\mathbf{v}|}{\partial y}\right)^2}$

## 4. Hydraulic Habitat Suitability Index (HSI) & Cast Targeting (`habitat_score.py`)
Each pixel is scored on $[0, 100]$ by combining:
- Gaussian resting-speed suitability around species-specific ideal holding velocity $v_{\text{ideal}}$,
- Proximity to high-shear current seams (food conveyor access),
- Recirculation shelter (moderate vorticity in calm pockets),
- Distance-transform shelter from static boulder edges.

Non-maximum suppression extracts Top-$K$ cast targets $(x_t, y_t)$, and upstream back-tracing along $(u, v)$ over lure drift time $t_{\text{drift}}$ yields the recommended cast entry point $(x_c, y_c)$.
