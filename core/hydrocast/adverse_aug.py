"""Physics-based adverse river imaging degradations (Rain, Turbid Sediment, Low-Light/Night, Handheld Shake)."""

from __future__ import annotations

import cv2
import numpy as np


def apply_rain_streaks(
    frame: np.ndarray,
    rng: np.random.Generator,
    density: float = 0.0025,
    streak_len: int = 12,
    angle_deg: float = -12.0,
) -> np.ndarray:
    """Overlay slanted translucent rain streaks onto a BGR frame."""
    out = frame.astype(np.float32).copy()
    h, w = out.shape[:2]
    n_drops = max(10, int(h * w * density))
    rad = np.deg2rad(angle_deg)
    dx = int(round(streak_len * np.sin(rad)))
    dy = int(round(streak_len * np.cos(rad)))

    layer = np.zeros((h, w), dtype=np.float32)
    xs = rng.integers(0, w, size=n_drops)
    ys = rng.integers(0, h, size=n_drops)
    for x, y in zip(xs, ys):
        cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)), float(rng.uniform(0.35, 0.75)), 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (3, 3), 0.7)
    out = np.clip(out * (1.0 - 0.35 * layer[..., None]) + 235.0 * (0.45 * layer[..., None]), 0.0, 255.0)
    return out.astype(np.uint8)


def apply_turbid_sediment(
    frame: np.ndarray,
    rng: np.random.Generator,
    strength: float = 0.55,
) -> np.ndarray:
    """Simulate muddy/silty floodwater: warm brown sediment tint + lowered local ripple contrast."""
    out = frame.astype(np.float32)
    # Brownish-ochre BGR sediment veil
    tint = np.array([58.0, 92.0, 118.0], dtype=np.float32) * float(rng.uniform(0.85, 1.15))
    alpha = float(np.clip(strength, 0.15, 0.80))
    out = out * (1.0 - alpha) + tint[None, None, :] * alpha
    # Mild optical scattering blur
    out = cv2.GaussianBlur(out, (3, 3), 0.8)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_low_light_night(
    frame: np.ndarray,
    rng: np.random.Generator,
    gamma: float = 2.4,
    gain: float = 0.35,
    noise_std: float = 8.5,
) -> np.ndarray:
    """Simulate dusk/night river footage with darkened gamma, reduced gain, and Poisson-Gaussian sensor noise."""
    norm = np.clip(frame.astype(np.float32) / 255.0, 0.0, 1.0)
    dark = (norm ** gamma) * gain * 255.0
    noise = rng.normal(0.0, noise_std, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)


def apply_handheld_shake_pair(
    f0: np.ndarray,
    f1: np.ndarray,
    rng: np.random.Generator,
    max_shift_px: float = 2.5,
    max_rot_deg: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a realistic handheld camera translation+rotation perturbation to f1.

    Returns (f0, f1_shaken, M_affine_2x3) where M maps f1 -> f1_shaken.
    """
    h, w = f1.shape[:2]
    tx = float(rng.uniform(-max_shift_px, max_shift_px))
    ty = float(rng.uniform(-max_shift_px, max_shift_px))
    ang = float(rng.uniform(-max_rot_deg, max_rot_deg))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    f1_sh = cv2.warpAffine(f1, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return f0, f1_sh, M


def augment_adverse_pair(
    f0: np.ndarray,
    f1: np.ndarray,
    rng: np.random.Generator,
    mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Randomly apply one realistic adverse river imaging degradation to a frame pair."""
    if mode is None:
        mode = str(rng.choice(["rain", "turbid", "low_light", "clean"]))
    if mode == "rain":
        return apply_rain_streaks(f0, rng), apply_rain_streaks(f1, rng), "rain"
    if mode == "turbid":
        s = float(rng.uniform(0.35, 0.65))
        return apply_turbid_sediment(f0, rng, strength=s), apply_turbid_sediment(f1, rng, strength=s), "turbid"
    if mode == "low_light":
        g = float(rng.uniform(1.8, 2.6))
        gain = float(rng.uniform(0.30, 0.55))
        return (
            apply_low_light_night(f0, rng, gamma=g, gain=gain, noise_std=6.0),
            apply_low_light_night(f1, rng, gamma=g, gain=gain, noise_std=6.0),
            "low_light",
        )
    return f0, f1, "clean"
