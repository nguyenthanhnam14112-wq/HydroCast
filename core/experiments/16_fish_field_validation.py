"""Validate HydroCast multiplicative PHABSIM suitability against wild fish datasets + trivial null baselines:
1. Van Driessche et al. (2026) — Zenodo 22873133: Electric fishing in 13 Walloon streams (3,590 fish).
   Float surface velocity is converted to depth-averaged velocity via USGS alpha=0.85.
2. Hagmayer, Furness & Pollux (2021) — Zenodo 4666547: Microhabitat quadrat surveys with depth & mid-depth velocity (alpha=1.0).

Explicitly compares multiplicative PHABSIM HSI against trivial single-feature baselines (-velocity, +depth)
with paired bootstrap 95% CIs on delta-Spearman rho so biological claims remain scientifically honest.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.habitat_score import (
    SPECIES_PROFILES,
    compute_phabsim_depth_si,
    compute_phabsim_velocity_si,
)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    means = [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def paired_bootstrap_delta_rho(
    score_a: np.ndarray,
    score_b: np.ndarray,
    target: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI on Spearman rho(score_a, target) - Spearman rho(score_b, target)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    n = len(y)
    rho_a = float(spearmanr(a, y)[0])
    rho_b = float(spearmanr(b, y)[0])
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra = float(spearmanr(a[idx], y[idx])[0])
        rb = float(spearmanr(b[idx], y[idx])[0])
        if np.isfinite(ra) and np.isfinite(rb):
            deltas.append(ra - rb)
    if not deltas:
        return {"delta_rho": round(rho_a - rho_b, 4), "ci95_lo": 0.0, "ci95_hi": 0.0}
    return {
        "delta_rho": round(rho_a - rho_b, 4),
        "ci95_lo": round(float(np.percentile(deltas, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(deltas, 97.5)), 4),
    }


def multiplicative_hsi(vel_ms: np.ndarray, depth_m: np.ndarray, prof, alpha: float = 0.85, w_d: float = 0.35) -> np.ndarray:
    v_si = compute_phabsim_velocity_si(vel_ms * float(alpha), prof)
    d_si = compute_phabsim_depth_si(depth_m, prof)
    both = (v_si > 0.0) & (d_si > 0.0)
    core = np.where(both, (np.maximum(v_si, 1e-6) ** (1.0 - w_d)) * (np.maximum(d_si, 1e-6) ** w_d), 0.0)
    return (100.0 * core).astype(np.float32)


def evaluate_walloon_2025() -> dict[str, object]:
    sites = pd.read_csv(ROOT / "data" / "fish_walloon_22873133" / "SITES.csv", sep=None, engine="python", encoding="latin1")
    fish = pd.read_csv(ROOT / "data" / "fish_walloon_22873133" / "FISH.csv", sep=None, engine="python", encoding="latin1")

    t_cols = [c for c in sites.columns if c.startswith("T") and c.endswith("_sec")]
    d_cols = [c for c in sites.columns if c.startswith("Depth") and c.endswith("_cm")]

    sites["mean_t_sec"] = sites[t_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    sites["d_len_m"] = pd.to_numeric(sites["D_length_m"], errors="coerce")
    sites["vel_ms"] = sites["d_len_m"] / sites["mean_t_sec"]
    sites["depth_m"] = sites[d_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1) / 100.0

    stream_hyd = sites.groupby("Location", as_index=False).agg(
        vel_ms=("vel_ms", "mean"),
        depth_m=("depth_m", "mean"),
        width_m=("Width_m", "mean"),
    )

    fish["count"] = pd.to_numeric(fish["For_ind"], errors="coerce").fillna(1.0)
    is_crayfish = fish["Species_Eng"].astype(str).str.contains("crayfish", case=False, na=False)
    n_crayfish = int(fish.loc[is_crayfish, "count"].sum())
    fish = fish.loc[~is_crayfish].copy()
    fish["is_trout"] = fish["Species_Eng"].astype(str).str.contains("trout", case=False, na=False)
    stream_fish = fish.groupby("Location", as_index=False).agg(
        total_fish=("count", "sum"),
        trout_count=("count", lambda s: float(s[fish.loc[s.index, "is_trout"]].sum())),
        species_richness=("Species_Eng", "nunique"),
    )

    merged = pd.merge(stream_hyd, stream_fish, on="Location", how="inner").dropna(subset=["vel_ms", "depth_m"])
    prof = SPECIES_PROFILES["stream_trout"]
    vel_arr = merged["vel_ms"].to_numpy(dtype=np.float32)
    dep_arr = merged["depth_m"].to_numpy(dtype=np.float32)
    tot_arr = merged["total_fish"].to_numpy(dtype=np.float64)
    tr_arr = merged["trout_count"].to_numpy(dtype=np.float64)

    # Walloon uses float surface velocity -> USGS alpha = 0.85
    hsi = multiplicative_hsi(vel_arr, dep_arr, prof, alpha=0.85, w_d=0.35)
    merged["hsi"] = hsi

    rho_tot, p_tot = spearmanr(hsi, tot_arr)
    rho_tr, p_tr = spearmanr(hsi, tr_arr)
    rho_neg_v, p_neg_v = spearmanr(-vel_arr, tot_arr)
    rho_pos_d, p_pos_d = spearmanr(dep_arr, tot_arr)

    med_hsi = float(np.median(hsi))
    hi = merged[merged["hsi"] >= med_hsi]["total_fish"].to_numpy(dtype=np.float64)
    lo = merged[merged["hsi"] < med_hsi]["total_fish"].to_numpy(dtype=np.float64)
    _, p_mw = mannwhitneyu(hi, lo, alternative="two-sided") if (len(hi) > 0 and len(lo) > 0) else (0.0, 1.0)

    def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
        r, _ = spearmanr(x, y)
        return round(float(r), 4) if np.isfinite(r) else 0.0

    # Guild & per-species breakdown (explains why total_fish is dominated by slow-pool Minnow)
    fish["sp_lower"] = fish["Species_Eng"].astype(str).str.strip().str.lower()
    rheo = (
        fish[fish["sp_lower"].isin(["brown trout", "bullhead"])]
        .groupby("Location", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "rheo_count"})
    )
    minnow = (
        fish[fish["sp_lower"] == "minnow"]
        .groupby("Location", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "minnow_count"})
    )
    m_guild = (
        merged[["Location", "vel_ms", "depth_m", "hsi"]]
        .merge(rheo, on="Location", how="left")
        .merge(minnow, on="Location", how="left")
        .fillna({"rheo_count": 0.0, "minnow_count": 0.0})
    )
    top_species_rows = []
    for sp_name in ["Brown trout", "Minnow", "Bullhead", "Gudgeon", "Chub", "Stone loach"]:
        sp_df = (
            fish[fish["sp_lower"] == sp_name.lower()]
            .groupby("Location", as_index=False)["count"]
            .sum()
            .rename(columns={"count": "sp_count"})
        )
        ms = merged[["Location", "vel_ms", "depth_m", "hsi"]].merge(sp_df, on="Location", how="left").fillna({"sp_count": 0.0})
        yc = ms["sp_count"].to_numpy(dtype=np.float64)
        top_species_rows.append(
            {
                "species": sp_name,
                "total_individuals": int(np.sum(yc)),
                "rho_neg_vel": _safe_rho(-ms["vel_ms"].to_numpy(dtype=np.float64), yc),
                "rho_pos_depth": _safe_rho(ms["depth_m"].to_numpy(dtype=np.float64), yc),
                "rho_trout_hsi": _safe_rho(ms["hsi"].to_numpy(dtype=np.float64), yc),
            }
        )

    guild_breakdown = {
        "rheophilic_guild_trout_bullhead": {
            "total_individuals": int(m_guild["rheo_count"].sum()),
            "rho_neg_vel": _safe_rho(-m_guild["vel_ms"].to_numpy(dtype=np.float64), m_guild["rheo_count"].to_numpy(dtype=np.float64)),
            "rho_pos_depth": _safe_rho(m_guild["depth_m"].to_numpy(dtype=np.float64), m_guild["rheo_count"].to_numpy(dtype=np.float64)),
            "rho_trout_hsi": _safe_rho(m_guild["hsi"].to_numpy(dtype=np.float64), m_guild["rheo_count"].to_numpy(dtype=np.float64)),
        },
        "pool_cyprinid_minnow": {
            "total_individuals": int(m_guild["minnow_count"].sum()),
            "rho_neg_vel": _safe_rho(-m_guild["vel_ms"].to_numpy(dtype=np.float64), m_guild["minnow_count"].to_numpy(dtype=np.float64)),
            "rho_pos_depth": _safe_rho(m_guild["depth_m"].to_numpy(dtype=np.float64), m_guild["minnow_count"].to_numpy(dtype=np.float64)),
            "rho_trout_hsi": _safe_rho(m_guild["hsi"].to_numpy(dtype=np.float64), m_guild["minnow_count"].to_numpy(dtype=np.float64)),
        },
        "top_species": top_species_rows,
    }

    return {
        "dataset": "Van Driessche et al. (2026) — Zenodo 22873133 (Walloon Streams, Belgium)",
        "velocity_alpha": 0.85,
        "n_streams": int(len(merged)),
        "total_fish_individuals": int(merged["total_fish"].sum()),
        "excluded_non_fish_invertebrates": {"Signal Crayfish": n_crayfish},
        "spearman_hsi_vs_total_fish": {"rho": round(float(rho_tot), 4), "p_value": round(float(p_tot), 4)},
        "spearman_hsi_vs_trout": {"rho": round(float(rho_tr), 4), "p_value": round(float(p_tr), 4)},
        "null_baselines_vs_total_fish": {
            "neg_velocity": {"rho": round(float(rho_neg_v), 4), "p_value": round(float(p_neg_v), 4)},
            "pos_depth": {"rho": round(float(rho_pos_d), 4), "p_value": round(float(p_pos_d), 4)},
        },
        "paired_bootstrap_delta_rho": {
            "hsi_minus_neg_velocity": paired_bootstrap_delta_rho(hsi, -vel_arr, tot_arr),
            "hsi_minus_pos_depth": paired_bootstrap_delta_rho(hsi, dep_arr, tot_arr),
        },
        "guild_breakdown": guild_breakdown,
        "high_hsi_mean_fish": round(float(np.mean(hi)), 2),
        "high_hsi_ci95": bootstrap_ci(hi),
        "low_hsi_mean_fish": round(float(np.mean(lo)), 2),
        "low_hsi_ci95": bootstrap_ci(lo),
        "mann_whitney_p": round(float(p_mw), 4),
        "streams": merged[["Location", "vel_ms", "depth_m", "hsi", "total_fish", "trout_count"]].round(3).to_dict(orient="records"),
    }


def evaluate_hagmayer_2021() -> dict[str, object]:
    df = pd.read_csv(
        ROOT / "data" / "fish_hagmayer_4666547" / "DryadData" / "transect_data.csv",
        sep=None,
        engine="python",
        encoding="latin1",
    )
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    df["velocity"] = pd.to_numeric(df["velocity"], errors="coerce")
    df["occurance"] = pd.to_numeric(df["occurance"], errors="coerce")
    df = df.dropna(subset=["depth", "velocity", "occurance"]).copy()

    quads = df.groupby("quadrat", as_index=False).agg(
        site=("site", "first"),
        depth_m=("depth", "mean"),
        vel_ms=("velocity", "mean"),
        fish_present=("occurance", "max"),
        fish_sum=("occurance", "sum"),
    )

    prof = SPECIES_PROFILES["snakehead_bass"]
    vel_arr = quads["vel_ms"].to_numpy(dtype=np.float32)
    dep_arr = quads["depth_m"].to_numpy(dtype=np.float32)
    occ_arr = quads["fish_present"].to_numpy(dtype=np.float64)

    # Hagmayer measured mid-depth current-meter velocity directly -> alpha = 1.0
    hsi = multiplicative_hsi(vel_arr, dep_arr, prof, alpha=1.0, w_d=0.35)
    quads["hsi"] = hsi

    rho_occ, p_occ = spearmanr(hsi, occ_arr)
    rho_neg_v, p_neg_v = spearmanr(-vel_arr, occ_arr)
    rho_pos_d, p_pos_d = spearmanr(dep_arr, occ_arr)

    q75 = float(np.percentile(hsi, 75))
    q25 = float(np.percentile(hsi, 25))
    hi = quads[quads["hsi"] >= q75]["fish_present"].to_numpy(dtype=np.float64)
    lo = quads[quads["hsi"] <= q25]["fish_present"].to_numpy(dtype=np.float64)
    _, p_mw = mannwhitneyu(hi, lo, alternative="two-sided") if (len(hi) > 0 and len(lo) > 0) else (0.0, 1.0)

    def _safe_rho_h(x: np.ndarray, y: np.ndarray) -> float:
        r, _ = spearmanr(x, y)
        return round(float(r), 4) if np.isfinite(r) else 0.0

    # Per-species correlations across all 6 Costa Rican Poeciliidae species (quadrat-level, no 6x pseudoreplication)
    sp_quads = df.groupby(["quadrat", "species"], as_index=False).agg(
        depth=("depth", "mean"),
        velocity=("velocity", "mean"),
        occurance=("occurance", "max"),
    )
    per_species_corrs = []
    for sp_code, sp_df in sp_quads.groupby("species"):
        v_s = sp_df["velocity"].to_numpy(dtype=np.float32)
        d_s = sp_df["depth"].to_numpy(dtype=np.float32)
        y_s = sp_df["occurance"].to_numpy(dtype=np.float64)
        hsi_s = multiplicative_hsi(v_s, d_s, prof, alpha=1.0, w_d=0.35)
        per_species_corrs.append(
            {
                "species": str(sp_code),
                "n_quadrats": int(len(sp_df)),
                "occurrence_rate": round(float(np.mean(y_s)), 4),
                "rho_neg_vel": _safe_rho_h(-v_s, y_s),
                "rho_pos_depth": _safe_rho_h(d_s, y_s),
                "rho_out_of_guild_bass_hsi": _safe_rho_h(hsi_s, y_s),
            }
        )

    # Site-disjoint cross-validation (GroupKFold by stream site)
    groups = quads["site"].astype(str).to_numpy()
    n_sites = int(len(np.unique(groups)))
    n_splits = min(5, n_sites)
    site_disjoint_cv: dict[str, object] = {"n_sites": n_sites, "n_splits": n_splits}
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        X_1d = (-vel_arr)[:, None].astype(np.float64)
        X_2d = np.column_stack(
            [vel_arr, vel_arr ** 2, dep_arr, dep_arr ** 2, vel_arr * dep_arr]
        ).astype(np.float64)

        oof_1d = np.zeros(len(quads), dtype=np.float64)
        oof_2d = np.zeros(len(quads), dtype=np.float64)
        for tr_idx, te_idx in gkf.split(X_2d, occ_arr, groups):
            m1 = LogisticRegression(max_iter=500)
            m1.fit(X_1d[tr_idx], occ_arr[tr_idx])
            oof_1d[te_idx] = m1.predict_proba(X_1d[te_idx])[:, 1]

            m2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            m2.fit(X_2d[tr_idx], occ_arr[tr_idx])
            oof_2d[te_idx] = m2.predict_proba(X_2d[te_idx])[:, 1]

        site_disjoint_cv["models"] = {
            "neg_velocity_only": {
                "oof_roc_auc": round(float(roc_auc_score(occ_arr, oof_1d)), 4),
                "oof_spearman_rho": _safe_rho_h(oof_1d, occ_arr),
            },
            "empirical_2d_vel_depth": {
                "oof_roc_auc": round(float(roc_auc_score(occ_arr, oof_2d)), 4),
                "oof_spearman_rho": _safe_rho_h(oof_2d, occ_arr),
            },
            "out_of_guild_phabsim_bass": {
                "oof_roc_auc": round(float(roc_auc_score(occ_arr, hsi)), 4),
                "oof_spearman_rho": _safe_rho_h(hsi, occ_arr),
            },
        }

    return {
        "dataset": "Hagmayer, Furness & Pollux (2021) — Zenodo 4666547 (Microhabitat Transects)",
        "velocity_alpha": 1.0,
        "n_quadrats": int(len(quads)),
        "spearman_hsi_vs_occurrence": {"rho": round(float(rho_occ), 4), "p_value": round(float(p_occ), 6)},
        "null_baselines_vs_occurrence": {
            "neg_velocity": {"rho": round(float(rho_neg_v), 4), "p_value": round(float(p_neg_v), 6)},
            "pos_depth": {"rho": round(float(rho_pos_d), 4), "p_value": round(float(p_pos_d), 6)},
        },
        "paired_bootstrap_delta_rho": {
            "hsi_minus_neg_velocity": paired_bootstrap_delta_rho(hsi, -vel_arr, occ_arr),
            "hsi_minus_pos_depth": paired_bootstrap_delta_rho(hsi, dep_arr, occ_arr),
        },
        "per_species_correlations": per_species_corrs,
        "site_disjoint_cv": site_disjoint_cv,
        "top_quartile_occ_rate": round(float(np.mean(hi)), 4),
        "top_quartile_ci95": bootstrap_ci(hi),
        "bottom_quartile_occ_rate": round(float(np.mean(lo)), 4),
        "bottom_quartile_ci95": bootstrap_ci(lo),
        "mann_whitney_p": round(float(p_mw), 6),
        "quadrats_sample": quads.sample(min(400, len(quads)), random_state=42)[["vel_ms", "depth_m", "hsi", "fish_present"]].to_dict(orient="records"),
    }


def make_chart(walloon: dict, hagmayer: dict, out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    for ax in axes:
        ax.set_facecolor("#151a24")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    w_df = pd.DataFrame(walloon["streams"])
    axes[0].scatter(w_df["hsi"], w_df["total_fish"], s=85, color="#38bdf8", edgecolor="white", linewidth=0.9, zorder=3)
    for _, r in w_df.iterrows():
        axes[0].annotate(r["Location"], (r["hsi"], r["total_fish"]), xytext=(5, 4), textcoords="offset points", color="#94a3b8", fontsize=7.5)
    axes[0].set_title(
        f"Walloon 2025 Electrofishing (n={walloon['n_streams']} streams, alpha=0.85)\n"
        f"HSI rho={walloon['spearman_hsi_vs_total_fish']['rho']:+.3f} vs -Vel rho={walloon['null_baselines_vs_total_fish']['neg_velocity']['rho']:+.3f}",
        color="white",
        fontsize=10,
    )
    axes[0].set_xlabel("HydroCast Multiplicative PHABSIM HSI (0-100)", color="#cbd5e1")
    axes[0].set_ylabel("Measured Total Fish Count", color="#cbd5e1")
    axes[0].grid(alpha=0.2, color="#475569")

    labels = ["Bottom 25% HSI\n(Poor Hydraulics)", "Top 25% HSI\n(Optimal Hydraulics)"]
    means = [hagmayer["bottom_quartile_occ_rate"] * 100.0, hagmayer["top_quartile_occ_rate"] * 100.0]
    ci_lo = [
        means[0] - hagmayer["bottom_quartile_ci95"][0] * 100.0,
        means[1] - hagmayer["top_quartile_ci95"][0] * 100.0,
    ]
    ci_hi = [
        hagmayer["bottom_quartile_ci95"][1] * 100.0 - means[0],
        hagmayer["top_quartile_ci95"][1] * 100.0 - means[1],
    ]
    bars = axes[1].bar(labels, means, color=["#64748b", "#22d3ee"], width=0.52, edgecolor="white", linewidth=0.8)
    axes[1].errorbar(labels, means, yerr=[ci_lo, ci_hi], fmt="none", ecolor="#facc15", elinewidth=2, capsize=6)
    for b, m in zip(bars, means):
        axes[1].text(b.get_x() + b.get_width() / 2.0, m + 2.2, f"{m:.1f}%", ha="center", color="white", fontweight="bold", fontsize=10)
    axes[1].set_ylim(0, max(means) + 16)
    axes[1].set_title(
        f"Hagmayer 2021 Transects (n={hagmayer['n_quadrats']}, alpha=1.0)\n"
        f"HSI rho={hagmayer['spearman_hsi_vs_occurrence']['rho']:+.3f} vs -Vel rho={hagmayer['null_baselines_vs_occurrence']['neg_velocity']['rho']:+.3f}",
        color="white",
        fontsize=10,
    )
    axes[1].set_ylabel("Fish Occurrence Rate (% ± 95% CI)", color="#cbd5e1")
    axes[1].grid(axis="y", alpha=0.2, color="#475569")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    walloon = evaluate_walloon_2025()
    hagmayer = evaluate_hagmayer_2021()
    out = {"walloon_2025": walloon, "hagmayer_2021": {k: v for k, v in hagmayer.items() if k != "quadrats_sample"}}
    out_json = ROOT / "results" / "fish_field_validation.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    make_chart(walloon, hagmayer, ROOT / "docs" / "assets" / "fish_field_validation.png")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
