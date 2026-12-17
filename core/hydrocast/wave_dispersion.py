"""3D-FFT Dispersion Relation Velocimetry (inspired by Dolcetti et al. 2022 / IWaVE).

Separates non-dispersive bulk advection (w = k . U) from dispersive wind-driven
gravity-capillary waves (w = k . U +/- sqrt((g + sigma/rho * k^2) * k * tanh(kh))).
"""

from __future__ import annotations

import cv2
import numpy as np

GRAVITY = 9.81
SIGMA_RHO = 7.28e-5  # Water surface tension / density (m^3 / s^2)


def estimate_current_3dfft(
    frames: list[np.ndarray],
    fps: float = 20.0,
    meters_per_pixel: float = 0.04,
    u_range: tuple[float, float] = (-2.0, 2.0),
    v_range: tuple[float, float] = (-1.5, 1.5),
    grid_n: int = 33,
    depth_m: float = 1.0,
) -> dict[str, object]:
    """Estimate wind-invariant bulk surface current (u_ms, v_ms) via 3D-FFT dispersion fitting."""
    if len(frames) < 8:
        raise ValueError("3D-FFT dispersion fitting requires at least 8 frames.")

    grays = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        grays.append(g.astype(np.float32))
    vol = np.stack(grays, axis=0)  # (T, H, W)
    T, H, W = vol.shape

    # Remove static background (riverbed/rocks) via temporal mean subtraction
    vol = vol - np.mean(vol, axis=0, keepdims=True)
    vol = vol - np.mean(vol, axis=(1, 2), keepdims=True)

    omega = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(T, d=1.0 / fps))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(H, d=meters_per_pixel))
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(W, d=meters_per_pixel))

    if float(np.std(vol)) < 1e-4:
        return {
            "u_ms": 0.0,
            "v_ms": 0.0,
            "quality_score": 0.0,
            "wind_wave_energy_ratio": 0.0,
            "omega_axis": omega,
            "kx_axis": kx,
            "spectrum_2d": np.zeros((T, W), dtype=np.float32),
        }

    # 3D Hann window to suppress spectral leakage
    wt = np.hanning(T).astype(np.float32)[:, None, None]
    wh = np.hanning(H).astype(np.float32)[None, :, None]
    ww = np.hanning(W).astype(np.float32)[None, None, :]
    vol_w = vol * (wt * wh * ww)

    # 3D FFT power spectrum: in np.fft.fftn, I(x - U t) maps to omega + k . U = 0
    spec = np.fft.fftshift(np.fft.fftn(vol_w))
    power = np.abs(spec) ** 2

    om_g, ky_g, kx_g = np.meshgrid(omega, ky, kx, indexing="ij")
    k_mag = np.hypot(kx_g, ky_g)

    # Mask DC and ultra-low wavenumbers to focus on resolvable surface patterns
    k_min = 2.0 * np.pi / (min(H, W) * meters_per_pixel * 0.45)
    k_max = 0.65 * np.pi / meters_per_pixel
    valid_mask = (k_mag >= k_min) & (k_mag <= k_max) & (np.abs(om_g) > 2.0 * np.pi / (T / fps) * 0.8)

    if not np.any(valid_mask) or float(np.max(power[valid_mask])) < 1e-9:
        ky_zero = int(np.argmin(np.abs(ky)))
        return {
            "u_ms": 0.0,
            "v_ms": 0.0,
            "quality_score": 0.0,
            "wind_wave_energy_ratio": 0.0,
            "omega_axis": omega,
            "kx_axis": kx,
            "spectrum_2d": np.log1p(power[:, ky_zero, :]),
        }

    # Extract only valid spectral bins into flat 1D vectors for fast vectorized search
    p_vec = power[valid_mask]
    p_vec = np.log1p(p_vec / (np.median(p_vec) + 1e-9))
    om_v = om_g[valid_mask]
    kx_v = kx_g[valid_mask]
    ky_v = ky_g[valid_mask]
    km_v = k_mag[valid_mask]

    # Intrinsic gravity-capillary wave frequency omega_i(k)
    om_i = np.sqrt((GRAVITY + SIGMA_RHO * (km_v ** 2)) * km_v * np.tanh(km_v * max(depth_m, 0.05)))

    dw = 2.0 * np.pi * (fps / T)
    sigma_w = 1.15 * dw

    def _score_uv(u_cand: float, v_cand: float) -> tuple[float, float]:
        # In np.fft.fftn, I(x - U t) => omega_adv = -(kx * U + ky * V)
        om_adv = -(kx_v * u_cand + ky_v * v_cand)
        w_adv = np.exp(-0.5 * ((om_v - om_adv) / sigma_w) ** 2)
        w_gw_p = np.exp(-0.5 * ((om_v - (om_adv + om_i)) / sigma_w) ** 2)
        w_gw_m = np.exp(-0.5 * ((om_v - (om_adv - om_i)) / sigma_w) ** 2)

        e_adv = float(np.sum(p_vec * w_adv))
        e_gw = float(np.sum(p_vec * np.maximum(w_gw_p, w_gw_m)))
        # Combine non-dispersive advective branch + dispersive wave branch
        return e_adv + 0.65 * e_gw, e_gw / max(e_adv + e_gw, 1e-6)

    # Coarse grid search
    us = np.linspace(u_range[0], u_range[1], grid_n)
    vs = np.linspace(v_range[0], v_range[1], max(9, grid_n // 2))
    best_score = -1.0
    best_u, best_v, best_wave_ratio = 0.0, 0.0, 0.0
    all_scores = []

    for uc in us:
        for vc in vs:
            sc, wr = _score_uv(float(uc), float(vc))
            all_scores.append(sc)
            if sc > best_score:
                best_score = sc
                best_u, best_v, best_wave_ratio = float(uc), float(vc), wr

    # Fine local refinement around coarse peak
    du_step = (u_range[1] - u_range[0]) / max(grid_n - 1, 1)
    dv_step = (v_range[1] - v_range[0]) / max(len(vs) - 1, 1)
    for uc in np.linspace(best_u - du_step, best_u + du_step, 11):
        for vc in np.linspace(best_v - dv_step, best_v + dv_step, 9):
            sc, wr = _score_uv(float(uc), float(vc))
            if sc > best_score:
                best_score = sc
                best_u, best_v, best_wave_ratio = float(uc), float(vc), wr

    med_score = float(np.median(all_scores)) + 1e-6
    quality = float(np.clip(best_score / med_score, 0.0, 20.0))

    # 2D slice at ky ~ 0 for visualization (omega vs kx)
    ky_zero = int(np.argmin(np.abs(ky)))
    slice_2d = np.log1p(power[:, ky_zero, :])

    return {
        "u_ms": round(best_u, 4),
        "v_ms": round(best_v, 4),
        "quality_score": round(quality, 3),
        "wind_wave_energy_ratio": round(best_wave_ratio, 3),
        "omega_axis": omega,
        "kx_axis": kx,
        "spectrum_2d": slice_2d,
    }


def generate_wind_corrupted_stream(
    width: int = 160,
    height: int = 160,
    num_frames: int = 48,
    fps: float = 20.0,
    meters_per_pixel: float = 0.04,
    true_u_ms: float = 1.0,
    wind_wave_amp: float = 55.0,
    wind_dir: int = -1,
    depth_m: float = 1.0,
    seed: int = 42,
) -> dict[str, object]:
    """Generate stream video with passive tracers at true_u_ms + opposing dispersive wind waves."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x_m = xx * meters_per_pixel
    y_m = yy * meters_per_pixel

    # Passive foam/turbulence texture advecting at true_u_ms
    base_tex = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    base_tex = cv2.GaussianBlur(base_tex, (0, 0), 1.4)
    base_tex = (base_tex - np.mean(base_tex)) / (np.std(base_tex) + 1e-6) * 18.0

    # Wind wave packet components following exact gravity-capillary dispersion
    wave_modes = []
    for _ in range(14):
        wl = float(rng.uniform(0.32, 1.40))  # wavelengths 0.32m - 1.40m
        k = 2.0 * np.pi / wl
        angle = float(rng.uniform(-0.35, 0.35))
        kx = wind_dir * k * np.cos(angle)
        ky = k * np.sin(angle)
        omega_i = float(np.sqrt((GRAVITY + SIGMA_RHO * k * k) * k * np.tanh(k * depth_m)))
        # Total observed wave frequency = k . U + omega_i (propagating against current when wind_dir=-1)
        omega_obs = kx * true_u_ms + omega_i
        phase = float(rng.uniform(0, 2.0 * np.pi))
        amp = float(rng.uniform(0.5, 1.2))
        wave_modes.append((kx, ky, omega_obs, phase, amp))

    frames: list[np.ndarray] = []
    dt = 1.0 / fps
    shift_px_per_frame = (true_u_ms * dt) / meters_per_pixel

    for t_idx in range(num_frames):
        t_s = t_idx * dt
        # Sub-pixel cyclic shift of passive advected river texture
        dx_tot = (t_idx * shift_px_per_frame) % width
        M = np.float32([[1, 0, dx_tot], [0, 1, 0]])
        adv_layer = cv2.warpAffine(base_tex, M, (width, height), borderMode=cv2.BORDER_WRAP)

        # Superimpose dispersive wind waves
        wave_layer = np.zeros((height, width), dtype=np.float32)
        if wind_wave_amp > 0:
            for kx, ky, om_obs, ph, amp in wave_modes:
                wave_layer += amp * np.cos(kx * x_m + ky * y_m - om_obs * t_s + ph)
            wave_layer = (wave_layer / (np.std(wave_layer) + 1e-6)) * wind_wave_amp

        img = np.clip(120.0 + adv_layer + wave_layer, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))

    return {
        "frames": frames,
        "true_u_ms": true_u_ms,
        "true_v_ms": 0.0,
        "fps": fps,
        "meters_per_pixel": meters_per_pixel,
        "wind_wave_amp": wind_wave_amp,
    }


def estimate_depth_wave_dispersion(
    frames: list[np.ndarray],
    u_ms: float,
    v_ms: float,
    fps: float = 20.0,
    meters_per_pixel: float = 0.04,
    depth_candidates: list[float] | None = None,
) -> dict[str, object]:
    """Invert water depth h from surface gravity-capillary wave dispersion (cBathy-inspired).

    Works even in turbid/muddy water as long as resolvable surface waves exist, because
    dispersion omega = -k.U +/- sqrt((g + sigma/rho*k^2)*k*tanh(k*h)) depends on depth h.
    """
    if len(frames) < 8:
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "note": "At least 8 frames are required for 3D-FFT wave dispersion depth.",
        }

    if depth_candidates is None:
        depth_candidates = [0.15, 0.25, 0.40, 0.60, 0.85, 1.15, 1.50, 2.00, 2.80]

    grays = [
        (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f).astype(np.float32)
        for f in frames[:32]
    ]
    vol = np.stack(grays, axis=0)
    T, H, W = vol.shape
    vol = vol - np.mean(vol, axis=0, keepdims=True)
    vol = vol - np.mean(vol, axis=(1, 2), keepdims=True)

    wt = np.hanning(T).astype(np.float32)[:, None, None]
    wh = np.hanning(H).astype(np.float32)[None, :, None]
    ww = np.hanning(W).astype(np.float32)[None, None, :]
    spec = np.fft.fftshift(np.fft.fftn(vol * (wt * wh * ww)))
    power = np.abs(spec) ** 2

    omega = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(T, d=1.0 / fps))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(H, d=meters_per_pixel))
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(W, d=meters_per_pixel))
    om_g, ky_g, kx_g = np.meshgrid(omega, ky, kx, indexing="ij")
    k_mag = np.hypot(kx_g, ky_g)

    k_min = 2.0 * np.pi / (min(H, W) * meters_per_pixel * 0.45)
    k_max = 0.65 * np.pi / meters_per_pixel
    valid = (k_mag >= k_min) & (k_mag <= k_max) & (np.abs(om_g) > 2.0 * np.pi / (T / fps) * 0.8)
    if not np.any(valid):
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "note": "Insufficient spatial/temporal frequency bandwidth for wave depth.",
        }

    p_vec = np.log1p(power[valid] / (np.median(power[valid]) + 1e-9))
    om_v = om_g[valid]
    kx_v = kx_g[valid]
    ky_v = ky_g[valid]
    km_v = k_mag[valid]

    om_adv = -(kx_v * float(u_ms) + ky_v * float(v_ms))
    sigma_w = 1.15 * (2.0 * np.pi * (fps / T))

    energies: list[float] = []
    for h_cand in depth_candidates:
        om_i = np.sqrt((GRAVITY + SIGMA_RHO * (km_v ** 2)) * km_v * np.tanh(km_v * max(h_cand, 0.05)))
        w_p = np.exp(-0.5 * ((om_v - (om_adv + om_i)) / sigma_w) ** 2)
        w_m = np.exp(-0.5 * ((om_v - (om_adv - om_i)) / sigma_w) ** 2)
        e_gw = float(np.sum(p_vec * np.maximum(w_p, w_m)))
        energies.append(e_gw)

    best_idx = int(np.argmax(energies))
    best_e = energies[best_idx]
    min_e = float(np.min(energies))
    contrast = (best_e - min_e) / max(best_e, 1e-6)
    reliable = bool(contrast >= 0.08 and best_e > 1.0)
    est_h = float(depth_candidates[best_idx])

    return {
        "est_depth_m": round(est_h, 2),
        "depth_confidence": round(float(np.clip(contrast, 0.0, 1.0)), 3),
        "reliable": reliable,
        "note": (
            f"Surface wave dispersion depth (3D-FFT cBathy): ~{est_h:.2f} m (confidence={contrast:.2f})."
            if reliable
            else "Surface waves too weak or uniform shallow flow; anchoring to user mean depth."
        ),
    }
