"""Hydraulic Habitat Suitability Index (HSI) and upstream cast-point recommendations.

Velocity suitability curves are parameterized from published PHABSIM / USGS Habitat
Suitability Index (HSI) literature (piecewise-linear curves from electrofishing and
snorkeling microhabitat observations):
  - Brown Trout (Salmo trutta): Raleigh, Zuckerman & Nelson (1986), USFWS Biol. Rep. 82(10.124), Fig. 5
    + continuous metric curve from Padoan et al. (2025), Scientific Reports 15:16688
  - Rainbow Trout (Oncorhynchus mykiss): WDFW & WA Dept. of Ecology (2022), Pub. 04-11-007, Fig. 11a (n=638)
  - Largemouth Bass / Ambush Predator (Micropterus salmoides): Stuber et al. (1982), USFWS FWS/OBS-82/10.16
  - Common Carp (Cyprinus carpio): Yu et al. (2023), Water 15(15):2751 (adapted from Yang et al. 2010)

IMPORTANT SCIENTIFIC DISCLAIMER:
  HydroCast HSI is a *literature-calibrated hydraulic microhabitat proxy* (velocity,
  current-seam shear, eddy shelter, and boulder wake proximity). It has NOT yet been
  validated against paired live fish-catch fieldwork (e.g., CPUE at HSI=95 vs. HSI=60).
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


HSI_BIOLOGICAL_VALIDATION_STATUS: dict[str, str] = {
    "status": "literature_calibrated_proxy_unverified_field_cpue",
    "basis": (
        "Peer-reviewed PHABSIM / HSC velocity suitability breakpoint tables "
        "(Raleigh et al. 1986; WDFW & Ecology 2022 [n=638]; Stuber et al. 1982; "
        "Yu et al. 2023 / Yang et al. 2010) + 2D hydraulic seam/eddy/shelter indices"
    ),
    "limitation": (
        "Not validated with paired live fish-catch (CPUE) or sonar ground-truth data. "
        "Scores (0-100) rank relative hydraulic microhabitat suitability, not guaranteed fish presence."
    ),
}


FT_TO_M = 0.3048


@dataclass(frozen=True)
class SpeciesProfile:
    key: str
    name: str
    ideal_speed_ms: float
    speed_sigma_ms: float
    seam_weight: float
    eddy_weight: float
    shelter_weight: float
    description: str
    phabsim_vel_knots_ms: tuple[float, ...]
    phabsim_si_values: tuple[float, ...]
    phabsim_depth_knots_m: tuple[float, ...]
    phabsim_depth_si_values: tuple[float, ...]
    citation: str


SPECIES_PROFILES: dict[str, SpeciesProfile] = {
    "stream_trout": SpeciesProfile(
        key="stream_trout",
        name="Brown Trout (Raleigh 1986 HSC)",
        ideal_speed_ms=0.1524,
        speed_sigma_ms=0.20,
        seam_weight=0.35,
        eddy_weight=0.25,
        shelter_weight=0.15,
        description="Adult Brown Trout (Salmo trutta) holding in 0.05-0.45 m/s cushions beside fast food-bearing seams.",
        # Raleigh, Zuckerman & Nelson (1986), USFWS Biol. Rep. 82(10.124), Fig. 5 (ft/s * 0.3048 -> m/s)
        phabsim_vel_knots_ms=tuple(round(v * FT_TO_M, 5) for v in (0.0, 0.1, 0.5, 1.0, 1.5, 2.4, 3.1, 5.0, 6.0, 100.0)),
        phabsim_si_values=(0.21, 0.70, 1.00, 0.69, 0.50, 0.20, 0.03, 0.03, 0.00, 0.00),
        phabsim_depth_knots_m=(0.00, 0.12, 0.35, 0.60, 1.20, 2.20, 4.00),
        phabsim_depth_si_values=(0.00, 0.18, 0.68, 1.00, 1.00, 0.75, 0.45),
        citation="Raleigh, Zuckerman & Nelson (1986), USFWS Biol. Rep. 82(10.124), Fig. 5 — Adult Brown Trout HSC",
    ),
    "rainbow_trout": SpeciesProfile(
        key="rainbow_trout",
        name="Rainbow Trout (WDFW 2022 HSC, n=638)",
        ideal_speed_ms=0.3048,
        speed_sigma_ms=0.18,
        seam_weight=0.35,
        eddy_weight=0.25,
        shelter_weight=0.15,
        description="Adult Rainbow Trout (Oncorhynchus mykiss) rearing in 0.20-0.47 m/s riffle/run seams.",
        # WDFW & WA Dept. of Ecology (2022), Pub. 04-11-007, Fig. 11a (15 studies, n=638 fish, ft/s * 0.3048 -> m/s)
        phabsim_vel_knots_ms=tuple(round(v * FT_TO_M, 5) for v in (0.00, 0.35, 0.95, 1.05, 1.15, 1.45, 1.55, 5.00, 99.0)),
        phabsim_si_values=(0.30, 0.66, 1.00, 1.00, 0.96, 0.57, 0.52, 0.00, 0.00),
        phabsim_depth_knots_m=(0.00, 0.12, 0.30, 0.55, 1.20, 2.20, 4.00),
        phabsim_depth_si_values=(0.00, 0.22, 0.72, 1.00, 1.00, 0.70, 0.40),
        citation="WDFW & WA Dept. of Ecology (2022), Pub. 04-11-007, Fig. 11a (15 studies, n=638) — Rainbow Trout HSC",
    ),
    "snakehead_bass": SpeciesProfile(
        key="snakehead_bass",
        name="Snakehead / Largemouth Bass (Stuber 1982 HSC)",
        ideal_speed_ms=0.06,
        speed_sigma_ms=0.14,
        seam_weight=0.20,
        eddy_weight=0.35,
        shelter_weight=0.25,
        description="Ambush predator favoring calm eddies (0.05-0.25 m/s) tucked behind boulders.",
        # Stuber et al. (1982) adult Largemouth Bass riverine velocity SI curve
        phabsim_vel_knots_ms=(0.00, 0.06, 0.15, 0.25, 0.40, 0.60, 0.85),
        phabsim_si_values=(0.80, 1.00, 0.95, 0.65, 0.25, 0.05, 0.00),
        phabsim_depth_knots_m=(0.00, 0.15, 0.40, 0.75, 1.60, 3.00, 5.00),
        phabsim_depth_si_values=(0.00, 0.25, 0.75, 1.00, 1.00, 0.80, 0.55),
        citation="Stuber et al. (1982), USFWS FWS/OBS-82/10.16 — Largemouth Bass PHABSIM",
    ),
    "river_carp": SpeciesProfile(
        key="river_carp",
        name="Common Carp (Yu et al. 2023 HSC)",
        ideal_speed_ms=0.40,
        speed_sigma_ms=0.20,
        seam_weight=0.30,
        eddy_weight=0.20,
        shelter_weight=0.20,
        description="Common Carp (Cyprinus carpio) preferring steady 0.20-0.60 m/s riverine flow.",
        # Yu et al. (2023), Water 15(15):2751, DOI 10.3390/w15152751 (adapted from Yang et al. 2010, m/s)
        phabsim_vel_knots_ms=(0.0, 0.1, 0.2, 0.6, 1.1, 10.0),
        phabsim_si_values=(0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
        phabsim_depth_knots_m=(0.00, 0.20, 0.50, 0.90, 2.20, 4.00, 6.00),
        phabsim_depth_si_values=(0.00, 0.15, 0.65, 1.00, 1.00, 0.85, 0.60),
        citation="Yu et al. (2023), Water 15(15):2751, DOI 10.3390/w15152751 — Common Carp HSC",
    ),
}


def compute_phabsim_velocity_si(speed_ms: np.ndarray, profile: SpeciesProfile) -> np.ndarray:
    """Evaluate empirical piecewise-linear PHABSIM velocity suitability index in [0, 1]."""
    knots = np.asarray(profile.phabsim_vel_knots_ms, dtype=np.float32)
    vals = np.asarray(profile.phabsim_si_values, dtype=np.float32)
    spd = np.clip(speed_ms.astype(np.float32), 0.0, float(knots[-1]))
    return np.interp(spd, knots, vals).astype(np.float32)


def compute_phabsim_depth_si(depth_m: np.ndarray, profile: SpeciesProfile) -> np.ndarray:
    """Evaluate empirical piecewise-linear PHABSIM depth suitability index in [0, 1]."""
    knots = np.asarray(profile.phabsim_depth_knots_m, dtype=np.float32)
    vals = np.asarray(profile.phabsim_depth_si_values, dtype=np.float32)
    dep = np.clip(depth_m.astype(np.float32), 0.0, float(knots[-1]))
    return np.interp(dep, knots, vals).astype(np.float32)


def compute_padoan2025_brown_trout_si(speed_ms: np.ndarray) -> np.ndarray:
    """Evaluate Padoan et al. (2025) continuous adult Brown Trout velocity HSC in [0, 1].

    Reference: Padoan et al. (2025), Scientific Reports 15:16688, DOI 10.1038/s41598-025-00216-x
    (U in cm/s, R^2 = 0.924):
      HSI_U_A(U) = 0.1 + 0.9 * (e/1.421)^1.421 * ((U+12.08)/25.71)^1.421 * exp(-(U+12.08)/25.71)
    """
    u_cms = np.maximum(np.asarray(speed_ms, dtype=np.float64) * 100.0, 0.0)
    z = (u_cms + 12.08) / 25.71
    k = 1.421
    si = 0.1 + 0.9 * ((np.e / k) ** k) * (z ** k) * np.exp(-z)
    return np.clip(si, 0.0, 1.0).astype(np.float32)


def compute_habitat_suitability(
    speed_ms: np.ndarray,
    vorticity_s1: np.ndarray,
    shear_s1: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    species: str = "stream_trout",
    depth_map_m: np.ndarray | None = None,
    depth_weight: float = 0.0,
) -> np.ndarray:
    """Compute PHABSIM-calibrated Hydraulic Habitat Suitability Index (HSI) on a 0-100 scale."""
    prof = SPECIES_PROFILES.get(species, SPECIES_PROFILES["stream_trout"])
    obs = obstacle_mask.astype(bool) if obstacle_mask is not None else np.zeros_like(speed_ms, dtype=bool)
    valid = ~obs

    # 1. Empirical PHABSIM piecewise-linear resting velocity suitability
    speed_score = compute_phabsim_velocity_si(speed_ms, prof)

    # 2. Current-seam proximity (smoothed normalized shear)
    shear_scale = float(np.percentile(shear_s1[valid], 95)) if np.any(valid) else 1.0
    shear_norm = np.clip(shear_s1 / max(shear_scale, 1e-4), 0.0, 1.0)
    seam_prox = cv2.GaussianBlur(shear_norm.astype(np.float32), (0, 0), 7.0)
    seam_prox = np.clip(seam_prox / max(float(np.max(seam_prox)), 1e-4), 0.0, 1.0)

    # 3. Eddy / recirculation shelter (moderate vorticity + calm resting flow)
    vort_abs = np.abs(vorticity_s1)
    vort_scale = float(np.percentile(vort_abs[valid], 95)) if np.any(valid) else 1.0
    eddy_score = np.clip(vort_abs / max(vort_scale, 1e-4), 0.0, 1.0) * speed_score

    # 4. Multi-scale obstacle wake shelter (scales halo and weight by boulder equivalent radius)
    if np.any(obs):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(obs.astype(np.uint8), connectivity=8)
        shelter_score = np.zeros_like(speed_ms, dtype=np.float32)
        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < 9.0:
                continue
            r_eq = float(np.sqrt(area / np.pi))
            comp_mask = (labels == lbl).astype(np.uint8)
            dist = cv2.distanceTransform(1 - comp_mask, cv2.DIST_L2, 5)
            # Large boulders (>=18 px radius) cast broader shelter halos; small rocks cast tighter pockets
            halo_center = float(np.clip(0.70 * r_eq, 6.0, 22.0))
            halo_sigma = float(np.clip(0.55 * r_eq, 5.0, 18.0))
            amp = float(np.clip(r_eq / 18.0, 0.35, 1.0))
            comp_shelter = amp * np.exp(-0.5 * ((dist - halo_center) / halo_sigma) ** 2)
            shelter_score = np.maximum(shelter_score, comp_shelter.astype(np.float32))
    else:
        shelter_score = np.zeros_like(speed_ms, dtype=np.float32)

    base_weight = max(0.05, 1.0 - prof.seam_weight - prof.eddy_weight - prof.shelter_weight)
    hydraulic_raw = (
        base_weight * speed_score
        + prof.seam_weight * seam_prox
        + prof.eddy_weight * eddy_score
        + prof.shelter_weight * shelter_score
    )
    if depth_map_m is not None and depth_weight > 0.0:
        dw = float(np.clip(depth_weight, 0.0, 0.5))
        depth_score = compute_phabsim_depth_si(depth_map_m, prof)
        raw = (1.0 - dw) * hydraulic_raw + dw * depth_score
    else:
        raw = hydraulic_raw
    raw = np.where(valid, raw, 0.0)
    # Suppress border artifacts (outer 8 px)
    h, w = raw.shape
    if h > 20 and w > 20:
        raw[:8, :] = 0.0
        raw[-8:, :] = 0.0
        raw[:, :8] = 0.0
        raw[:, -8:] = 0.0

    max_val = float(np.max(raw))
    if max_val > 1e-6:
        hsi = 100.0 * (raw / max_val)
    else:
        hsi = np.zeros_like(raw)
    return np.clip(hsi, 0.0, 100.0).astype(np.float32)


def extract_cast_recommendations(
    hsi: np.ndarray,
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    top_k: int = 3,
    min_separation_px: int = 42,
    drift_time_s: float = 1.5,
    meters_per_pixel: float = 0.01,
    depth_map_m: np.ndarray | None = None,
) -> list[dict[str, float | int]]:
    """Select Top-K cast target zones via NMS and trace upstream entry coordinates."""
    work = hsi.copy()
    if obstacle_mask is not None:
        work[obstacle_mask] = 0.0
        if float(np.mean(obstacle_mask)) > 0.20:
            min_separation_px = max(26, int(round(min_separation_px * 0.75)))

    h, w = work.shape
    speed = np.hypot(u_ms, v_ms)
    spots: list[dict[str, float | int]] = []

    for rank in range(1, top_k + 1):
        idx = int(np.argmax(work))
        y, x = divmod(idx, w)
        score = float(work[y, x])
        if score < 15.0:
            break

        # Back-trace upstream along local velocity vector so lure drifts into the target pocket
        ux = float(u_ms[y, x])
        vy = float(v_ms[y, x])
        px_per_m = 1.0 / max(meters_per_pixel, 1e-6)
        cast_x = int(np.clip(round(x - ux * drift_time_s * px_per_m), 4, w - 5))
        cast_y = int(np.clip(round(y - vy * drift_time_s * px_per_m), 4, h - 5))

        spot: dict[str, float | int] = {
            "rank": rank,
            "target_x": int(x),
            "target_y": int(y),
            "cast_x": cast_x,
            "cast_y": cast_y,
            "hsi_score": round(score, 1),
            "local_speed_ms": round(float(speed[y, x]), 3),
        }
        if depth_map_m is not None:
            spot["est_depth_m"] = round(float(depth_map_m[y, x]), 2)
        spots.append(spot)

        # Suppress neighborhood for next peak
        yy, xx = np.ogrid[:h, :w]
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= min_separation_px ** 2
        work[mask] = 0.0

    return spots
