"""3D-FFT Dispersion Relation Velocimetry & Wave-Dispersion Depth Inversion (Dolcetti 2022 / cBathy).

Separates non-dispersive bulk advection (w = -k . U) from dispersive wind-driven
gravity-capillary waves (w = -k . U +/- sqrt((g + sigma/rho * k^2) * k * tanh(kh))).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize, minimize_scalar

GRAVITY = 9.81
SIGMA_RHO = 7.28e-5  # Water surface tension / density (m^3 / s^2)


def estimate_current_3dfft(
    frames: list[np.ndarray],
    fps: float = 20.0,
    meters_per_pixel: float = 0.04,
    u_range: tuple[float, float] = (-2.0, 2.0),
    v_range: tuple[float, float] = (-1.5, 1.5),
    grid_n: int = 33,
    depth_m: float | None = 1.0,
    meters_per_pixel_y: float | None = None,
) -> dict[str, object]:
    """Estimate wind-invariant bulk surface current (u_ms, v_ms) via 3D-FFT dispersion fitting."""
    if len(frames) < 8:
        raise ValueError("3D-FFT dispersion fitting requires at least 8 frames.")

    mpp_x = float(meters_per_pixel)
    mpp_y = float(meters_per_pixel_y) if meters_per_pixel_y is not None else mpp_x

    grays = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        grays.append(g.astype(np.float32))
    vol = np.stack(grays, axis=0)  # (T, H, W)
    T, H, W = vol.shape

    vol = vol - np.mean(vol, axis=0, keepdims=True)
    vol = vol - np.mean(vol, axis=(1, 2), keepdims=True)

    omega = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(T, d=1.0 / fps))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(H, d=mpp_y))
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(W, d=mpp_x))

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

    wt = np.hanning(T).astype(np.float32)[:, None, None]
    wh = np.hanning(H).astype(np.float32)[None, :, None]
    ww = np.hanning(W).astype(np.float32)[None, None, :]
    vol_w = vol * (wt * wh * ww)

    spec = np.fft.fftshift(np.fft.fftn(vol_w))
    power = np.abs(spec) ** 2

    om_g, ky_g, kx_g = np.meshgrid(omega, ky, kx, indexing="ij")
    k_mag = np.hypot(kx_g, ky_g)

    span_min = min(H * mpp_y, W * mpp_x)
    mpp_max = max(mpp_x, mpp_y)
    k_min = 2.0 * np.pi / (span_min * 0.45)
    k_max = 0.65 * np.pi / mpp_max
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

    p_vec = power[valid_mask]
    p_vec = np.log1p(p_vec / (np.median(p_vec) + 1e-9))
    om_v = om_g[valid_mask]
    kx_v = kx_g[valid_mask]
    ky_v = ky_g[valid_mask]
    km_v = k_mag[valid_mask]

    dw = 2.0 * np.pi * (fps / T)
    sigma_w = 1.15 * dw

    depth_list = [float(depth_m)] if depth_m is not None else [0.35, 0.90, 2.20]

    best_score = -1.0
    best_u, best_v, best_wave_ratio = 0.0, 0.0, 0.0
    best_depth_used = depth_list[0]
    all_scores: list[float] = []

    us = np.linspace(u_range[0], u_range[1], grid_n)
    vs = np.linspace(v_range[0], v_range[1], max(9, grid_n // 2))

    for d_cand in depth_list:
        om_i = np.sqrt((GRAVITY + SIGMA_RHO * (km_v ** 2)) * km_v * np.tanh(km_v * max(d_cand, 0.05)))

        def _score_uv(u_cand: float, v_cand: float) -> tuple[float, float]:
            om_adv = -(kx_v * u_cand + ky_v * v_cand)
            w_adv = np.exp(-0.5 * ((om_v - om_adv) / sigma_w) ** 2)
            w_gw_p = np.exp(-0.5 * ((om_v - (om_adv + om_i)) / sigma_w) ** 2)
            w_gw_m = np.exp(-0.5 * ((om_v - (om_adv - om_i)) / sigma_w) ** 2)
            e_adv = float(np.sum(p_vec * w_adv))
            e_gw = float(np.sum(p_vec * np.maximum(w_gw_p, w_gw_m)))
            return e_adv + 0.65 * e_gw, e_gw / max(e_adv + e_gw, 1e-6)

        local_best = -1.0
        local_u, local_v, local_wr = 0.0, 0.0, 0.0
        for uc in us:
            for vc in vs:
                sc, wr = _score_uv(float(uc), float(vc))
                all_scores.append(sc)
                if sc > local_best:
                    local_best = sc
                    local_u, local_v, local_wr = float(uc), float(vc), wr

        # Continuous sub-grid Nelder-Mead refinement around coarse peak
        def _neg_obj(xy: np.ndarray) -> float:
            u_c = float(np.clip(xy[0], u_range[0], u_range[1]))
            v_c = float(np.clip(xy[1], v_range[0], v_range[1]))
            return -_score_uv(u_c, v_c)[0]

        res = minimize(
            _neg_obj,
            x0=np.array([local_u, local_v], dtype=np.float64),
            method="Nelder-Mead",
            options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 60},
        )
        ru = float(np.clip(res.x[0], u_range[0], u_range[1]))
        rv = float(np.clip(res.x[1], v_range[0], v_range[1]))
        rsc, rwr = _score_uv(ru, rv)
        if rsc > local_best:
            local_best, local_u, local_v, local_wr = rsc, ru, rv, rwr

        if local_best > best_score:
            best_score = local_best
            best_u, best_v, best_wave_ratio = local_u, local_v, local_wr
            best_depth_used = d_cand

    med_score = float(np.median(all_scores)) + 1e-6
    quality = float(np.clip(best_score / med_score, 0.0, 20.0))

    ky_zero = int(np.argmin(np.abs(ky)))
    slice_2d = np.log1p(power[:, ky_zero, :])

    return {
        "u_ms": round(best_u, 4),
        "v_ms": round(best_v, 4),
        "quality_score": round(quality, 3),
        "wind_wave_energy_ratio": round(best_wave_ratio, 3),
        "depth_used_m": round(best_depth_used, 2),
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
    wavelength_range_m: tuple[float, float] = (0.32, 1.40),
) -> dict[str, object]:
    """Generate stream video with passive tracers at true_u_ms + opposing dispersive wind waves."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x_m = xx * meters_per_pixel
    y_m = yy * meters_per_pixel

    base_tex = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    base_tex = cv2.GaussianBlur(base_tex, (0, 0), 1.4)
    base_tex = (base_tex - np.mean(base_tex)) / (np.std(base_tex) + 1e-6) * 18.0

    wl_lo, wl_hi = float(wavelength_range_m[0]), float(wavelength_range_m[1])
    wave_modes = []
    for _ in range(14):
        wl = float(rng.uniform(wl_lo, wl_hi))
        k = 2.0 * np.pi / wl
        angle = float(rng.uniform(-0.35, 0.35))
        kx = wind_dir * k * np.cos(angle)
        ky = k * np.sin(angle)
        omega_i = float(np.sqrt((GRAVITY + SIGMA_RHO * k * k) * k * np.tanh(k * depth_m)))
        omega_obs = kx * true_u_ms + omega_i
        phase = float(rng.uniform(0, 2.0 * np.pi))
        amp = float(rng.uniform(0.5, 1.2))
        wave_modes.append((kx, ky, omega_obs, phase, amp))

    frames: list[np.ndarray] = []
    dt = 1.0 / fps
    shift_px_per_frame = (true_u_ms * dt) / meters_per_pixel

    for t_idx in range(num_frames):
        t_s = t_idx * dt
        dx_tot = (t_idx * shift_px_per_frame) % width
        M = np.float32([[1, 0, dx_tot], [0, 1, 0]])
        adv_layer = cv2.warpAffine(base_tex, M, (width, height), borderMode=cv2.BORDER_WRAP)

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
        "depth_m": depth_m,
    }


def estimate_depth_wave_dispersion(
    frames: list[np.ndarray],
    u_ms: float,
    v_ms: float,
    fps: float = 20.0,
    meters_per_pixel: float = 0.04,
    depth_candidates: list[float] | None = None,
    max_frames: int = 128,
    meters_per_pixel_y: float | None = None,
) -> dict[str, object]:
    """Invert water depth h from surface gravity-capillary wave dispersion (cBathy-inspired).

    Uses full temporal duration up to ``max_frames`` (default 128), enforces an observability
    gate (duration >= 2.0 s and intermediate-water modes kh <= 2.5), applies 4x temporal
    zero-padding, and performs SNR-weighted ridge inversion with bounded scalar refinement.
    """
    n_use = min(len(frames), max(8, int(max_frames)))
    duration_s = float(n_use) / max(float(fps), 1e-3)
    if n_use < 8 or duration_s < 2.0:
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "reason": "insufficient_duration",
            "note": (
                f"Clip duration ({duration_s:.2f} s) < 2.0 s observability gate; "
                "cannot resolve intermediate-water wave dispersion."
            ),
        }

    if depth_candidates is None:
        depth_candidates = [0.15, 0.25, 0.40, 0.60, 0.85, 1.15, 1.50, 2.00, 2.80]

    grays = [
        (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f).astype(np.float32)
        for f in frames[:n_use]
    ]
    vol = np.stack(grays, axis=0)
    T, H, W = vol.shape
    vol = vol - np.mean(vol, axis=0, keepdims=True)
    vol = vol - np.mean(vol, axis=(1, 2), keepdims=True)

    if float(np.std(vol)) < 1e-4:
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "reason": "flat_signal",
            "note": "No temporal surface wave modulation detected.",
        }

    wt = np.hanning(T).astype(np.float32)[:, None, None]
    wh = np.hanning(H).astype(np.float32)[None, :, None]
    ww = np.hanning(W).astype(np.float32)[None, None, :]
    vol_w = vol * (wt * wh * ww)

    # 4x temporal zero-padding for fine frequency resolution
    T_pad = 4 * T
    spec = np.fft.fftshift(np.fft.fftn(vol_w, s=(T_pad, H, W), axes=(0, 1, 2)))
    power = np.abs(spec) ** 2

    mpp_x = float(meters_per_pixel)
    mpp_y = float(meters_per_pixel_y) if meters_per_pixel_y is not None else mpp_x
    omega = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(T_pad, d=1.0 / fps))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(H, d=mpp_y))
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(W, d=mpp_x))
    ky_2d, kx_2d = np.meshgrid(ky, kx, indexing="ij")
    k_2d = np.hypot(kx_2d, ky_2d)

    # Fixed intermediate-water wavenumber band (independent of candidate h)
    k_min = 2.0 * np.pi / (min(H * mpp_y, W * mpp_x) * 0.90)
    k_max = min(0.65 * np.pi / max(mpp_x, mpp_y), 2.5 / 0.25)
    valid_k = (k_2d >= k_min) & (k_2d <= k_max)

    if not np.any(valid_k):
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "reason": "no_intermediate_water_band",
            "note": "No resolvable intermediate-water wavenumbers (kh <= 2.5) within FOV.",
        }

    dw_nat = 2.0 * np.pi / duration_s
    om_min = 0.8 * dw_nat
    om_adv_2d = -(kx_2d * float(u_ms) + ky_2d * float(v_ms))

    # Suppress non-dispersive advective ridge along omega axis for each (ky, kx)
    om_diff = omega[:, None, None] - om_adv_2d[None, :, :]
    adv_sup = 1.0 - np.exp(-0.5 * (om_diff / (1.35 * dw_nat)) ** 2)
    om_ok = (np.abs(omega) > om_min)[:, None, None]
    p_disp = power * adv_sup * om_ok * valid_k[None, :, :]

    # Per-(ky, kx) temporal peak extraction with sub-bin parabolic interpolation (cBathy ridge)
    peak_t = np.argmax(p_disp, axis=0)  # (H, W)
    peak_p = np.take_along_axis(p_disp, peak_t[None, :, :], axis=0)[0]
    med_p = float(np.median(peak_p[valid_k])) + 1e-9
    snr_2d = peak_p / med_p
    snr_max = float(np.max(snr_2d[valid_k]))
    if snr_max < 15.0:
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "reason": "low_spectral_snr",
            "note": f"Weak wave spectral SNR ({snr_max:.1f} < 15.0); anchoring to user mean depth.",
        }

    # Select high-SNR wave modes (above 5% of max peak power & SNR >= 15)
    sel = valid_k & (snr_2d >= 15.0) & (peak_p >= 0.02 * float(np.max(peak_p)))
    ys, xs = np.nonzero(sel)
    if ys.size < 4:
        return {
            "est_depth_m": 1.0,
            "depth_confidence": 0.0,
            "reliable": False,
            "reason": "no_dispersive_peaks",
            "note": "Too few high-SNR dispersive wave modes for depth inversion.",
        }

    d_om = float(omega[1] - omega[0]) if T_pad > 1 else dw_nat
    om_peaks = np.empty(ys.size, dtype=np.float64)
    for idx_m, (iy, ix) in enumerate(zip(ys, xs)):
        it = int(peak_t[iy, ix])
        om0 = float(omega[it])
        if 0 < it < T_pad - 1:
            y_l = float(p_disp[it - 1, iy, ix])
            y_c = float(p_disp[it, iy, ix])
            y_r = float(p_disp[it + 1, iy, ix])
            denom = 2.0 * (y_l - 2.0 * y_c + y_r)
            if abs(denom) > 1e-9:
                delta = float(np.clip((y_l - y_r) / denom, -0.5, 0.5))
                om0 += delta * d_om
        om_peaks[idx_m] = om0

    w_pk = np.sqrt(peak_p[ys, xs]).astype(np.float64)
    km_pk = k_2d[ys, xs].astype(np.float64)
    om_intr_obs = np.abs(om_peaks - om_adv_2d[ys, xs])
    sigma_w = 0.50 * dw_nat

    def _ridge_score(h_val: float) -> float:
        h_c = max(float(h_val), 0.05)
        om_i = np.sqrt((GRAVITY + SIGMA_RHO * (km_pk ** 2)) * km_pk * np.tanh(km_pk * h_c))
        match = np.exp(-0.5 * ((om_intr_obs - om_i) / sigma_w) ** 2)
        return float(np.sum(w_pk * match)) / max(float(np.sum(w_pk)), 1e-6)

    energies = [_ridge_score(h_c) for h_c in depth_candidates]
    best_idx = int(np.argmax(energies))
    h_init = float(depth_candidates[best_idx])

    lo_b = max(0.08, h_init * 0.50)
    hi_b = min(4.0, h_init * 1.75)
    opt = minimize_scalar(lambda h: -_ridge_score(h), bounds=(lo_b, hi_b), method="bounded")
    est_h = float(opt.x) if opt.success else h_init
    best_e = max(float(-opt.fun) if opt.success else energies[best_idx], energies[best_idx])
    min_e = float(np.min(energies))
    contrast = (best_e - min_e) / max(best_e, 1e-6)

    # Weighted median k check for deep-water saturation (kh > 2.6)
    order_k = np.argsort(km_pk)
    cdf_w = np.cumsum(w_pk[order_k]) / max(float(np.sum(w_pk)), 1e-6)
    median_k = float(km_pk[order_k[int(np.searchsorted(cdf_w, 0.5))]])
    eff_kh = median_k * est_h
    if eff_kh > 2.6:
        return {
            "est_depth_m": round(est_h, 2),
            "depth_confidence": round(float(np.clip(contrast, 0.0, 1.0)), 3),
            "reliable": False,
            "reason": "deep_water_saturation",
            "note": f"Dominant waves are in deep-water regime (kh={eff_kh:.2f} > 2.6); depth unobservable.",
        }

    reliable = bool(contrast >= 0.08 and best_e >= 0.35)
    return {
        "est_depth_m": round(est_h, 2),
        "depth_confidence": round(float(np.clip(contrast, 0.0, 1.0)), 3),
        "reliable": reliable,
        "reason": "ok" if reliable else "low_dispersion_contrast",
        "note": (
            f"Surface wave dispersion depth (3D-FFT cBathy, T={duration_s:.1f}s): ~{est_h:.2f} m (confidence={contrast:.2f})."
            if reliable
            else "Surface waves too weak or uniform; anchoring to user mean depth."
        ),
    }
