#!/usr/bin/env python3
"""BHOOMI v1.2 — Atmospheric Correction (DOS1 vs Linear Norm) & SAR γ⁰ Terrain-Flattening QA.

Quantifies two core remote-sensing preprocessing invariants across the real 1,053-chip,
5-city Indian ISRO archive (LISS-3 + EOS-04 C-band SAR + CartoDEM 30 m):
  1. Optical cross-biome radiometric harmonization:
     - Raw scaled DN / TOA proxy
     - Empirical Dark-Object Subtraction (DOS1 / Rayleigh path-radiance proxy, per-city p1)
     - Robust ``p5–p95`` linear gain/offset normalization (matching reference city)
     Measured via cross-biome **Wasserstein-1 distance** & **NDVI class separability**
     (Cohen's d between Tree/Crop and Built-up/Barren).
  2. SAR Radiometric Terrain Correction (RTC) sensitivity:
     - First-order ``Δ = σ⁰_dB - γ⁰_dB = 10 log10(cos θ_slope)`` approximation using
       real ``CartoDEM 30 m`` slope (flat Indo-Gangetic Patna vs. undulating Bengaluru /
       Vizianagaram). Explicitly documents that exact RTC requires orbit look-vector
       metadata for local projected illumination area.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Atmospheric correction & SAR gamma0 RTC QA")
    p.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    p.add_argument("--ref-city", type=str, default="bengaluru")
    p.add_argument("--out-json", type=Path, default=Path("outputs/reports/atm_corr_rtc_qa.json"))
    p.add_argument("--out-fig", type=Path, default=Path("outputs/figures/32_atm_corr_rtc_qa.png"))
    return p.parse_args()


def apply_dos1(opt_dn: np.ndarray, dark_offsets: np.ndarray) -> np.ndarray:
    """Subtract per-band dark-object (Rayleigh/haze) offset and clip >= 0."""
    return np.maximum(opt_dn.astype(np.float32) - dark_offsets[:, None, None], 0.0)


def apply_robust_linear_norm(
    arr: np.ndarray, src_p5: np.ndarray, src_p95: np.ndarray, ref_p5: np.ndarray, ref_p95: np.ndarray
) -> np.ndarray:
    """Match robust p5–p95 quantiles per band from source city to reference city."""
    span_s = np.maximum(src_p95 - src_p5, 1e-6)[:, None, None]
    span_r = (ref_p95 - ref_p5)[:, None, None]
    out = (arr.astype(np.float32) - src_p5[:, None, None]) * (span_r / span_s) + ref_p5[:, None, None]
    return np.maximum(out, 0.0)


def gamma0_slope_delta_db(slope_deg: np.ndarray, min_cos: float = 0.05) -> np.ndarray:
    """First-order terrain-flattening delta ``σ⁰_dB - γ⁰_dB = 10 log10(cos slope)`` (dB)."""
    theta = np.deg2rad(np.clip(np.asarray(slope_deg, dtype=np.float32), 0.0, 87.0))
    cos_t = np.maximum(np.cos(theta), float(min_cos))
    return (10.0 * np.log10(cos_t)).astype(np.float32)


def _ndvi(opt_chw: np.ndarray) -> np.ndarray:
    r, nir = opt_chw[1], opt_chw[2]
    return (nir - r) / np.maximum(nir + r, 1e-6)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 10 or b.size < 10:
        return 0.0
    pooled = np.sqrt(0.5 * (np.var(a) + np.var(b)))
    return float((np.mean(a) - np.mean(b)) / max(pooled, 1e-6))


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent

    # Subsample per chip for fast exact distribution statistics across all 1,053 chips
    city_opt: dict[str, list[np.ndarray]] = {}
    city_lulc: dict[str, list[np.ndarray]] = {}
    city_slope: dict[str, list[np.ndarray]] = {}

    for c in manifest["chips"]:
        city = c["city"]
        with np.load(npz_root / c["npz_path"]) as z:
            v = z["valid_mask"][::8, ::8] > 0
            opt = z["opt_dn"][:, ::8, ::8].astype(np.float32) / 1000.0
            lulc = z["lulc_mask"][::8, ::8]
            slope = np.nan_to_num(z["slope_deg"][::8, ::8].astype(np.float32), nan=0.0)
        city_opt.setdefault(city, []).append(opt[:, v])
        city_lulc.setdefault(city, []).append(lulc[v])
        city_slope.setdefault(city, []).append(slope[v])

    cities = sorted(city_opt.keys())
    opt_all = {c: np.concatenate(city_opt[c], axis=1) for c in cities}
    lulc_all = {c: np.concatenate(city_lulc[c], axis=0) for c in cities}
    slope_all = {c: np.concatenate(city_slope[c], axis=0) for c in cities}

    ref_city = args.ref_city if args.ref_city in cities else cities[0]
    ref_raw = opt_all[ref_city]
    ref_p1 = np.percentile(ref_raw, 1.0, axis=1).astype(np.float32)
    ref_p5 = np.percentile(ref_raw, 5.0, axis=1).astype(np.float32)
    ref_p95 = np.percentile(ref_raw, 95.0, axis=1).astype(np.float32)
    ref_dos = apply_dos1(ref_raw[:, :, None], ref_p1)[:, :, 0]

    # Atmospheric / Radiometric normalization comparison per city
    atm_results: dict[str, Any] = {}
    rtc_results: dict[str, Any] = {}
    bands = ("G", "R", "NIR", "SWIR")

    for c in cities:
        raw = opt_all[c]
        p1 = np.percentile(raw, 1.0, axis=1).astype(np.float32)
        p5 = np.percentile(raw, 5.0, axis=1).astype(np.float32)
        p95 = np.percentile(raw, 95.0, axis=1).astype(np.float32)

        dos = apply_dos1(raw[:, :, None], p1)[:, :, 0]
        lin = apply_robust_linear_norm(raw[:, :, None], p5, p95, ref_p5, ref_p95)[:, :, 0]

        w1_raw = float(np.mean([wasserstein_distance(raw[b], ref_raw[b]) for b in range(4)]))
        w1_dos = float(np.mean([wasserstein_distance(dos[b], ref_dos[b]) for b in range(4)]))
        w1_lin = float(np.mean([wasserstein_distance(lin[b], ref_raw[b]) for b in range(4)]))

        veg = (lulc_all[c] == 1) | (lulc_all[c] == 3)
        nonveg = (lulc_all[c] == 2) | (lulc_all[c] == 4)
        d_raw = _cohens_d(_ndvi(raw)[veg], _ndvi(raw)[nonveg])
        d_dos = _cohens_d(_ndvi(dos)[veg], _ndvi(dos)[nonveg])
        d_lin = _cohens_d(_ndvi(lin)[veg], _ndvi(lin)[nonveg])

        atm_results[c] = {
            "dark_offset_p1": {b: round(float(p1[i]), 4) for i, b in enumerate(bands)},
            "mean_wasserstein_vs_ref": {
                "raw_toa_proxy": round(w1_raw, 4),
                "dos1_rayleigh_proxy": round(w1_dos, 4),
                "robust_p5_p95_linear": round(w1_lin, 4),
            },
            "ndvi_veg_vs_nonveg_cohens_d": {
                "raw_toa_proxy": round(d_raw, 3),
                "dos1_rayleigh_proxy": round(d_dos, 3),
                "robust_p5_p95_linear": round(d_lin, 3),
            },
        }

        sl = slope_all[c]
        delta_db = gamma0_slope_delta_db(sl)
        rtc_results[c] = {
            "slope_deg_mean": round(float(np.mean(sl)), 2),
            "slope_deg_p95": round(float(np.percentile(sl, 95)), 2),
            "frac_steep_gt10deg": round(float(np.mean(sl > 10.0)), 4),
            "abs_rtc_delta_db_mean": round(float(np.mean(np.abs(delta_db))), 3),
            "abs_rtc_delta_db_p95": round(float(np.percentile(np.abs(delta_db), 95)), 3),
        }

    report = {
        "schema_version": "1.2",
        "reference_city": ref_city,
        "optical_atm_correction_ablation": atm_results,
        "sar_gamma0_rtc_sensitivity": rtc_results,
        "operational_pipeline_reference": {
            "Sen2Cor": "ESA Sentinel-2 L2A (libRadtran LUTs, AOT + water vapor + SCL cloud/shadow mask)",
            "LaSRC": "NASA/USGS HLS Landsat/Sentinel-2 BOA reflectance (internal aerosol inversion + BRDF)",
            "Py6S_6S": "Physics radiative transfer emulator for custom sensors (e.g., LISS-3/LISS-4, KaleidEO)",
            "cloud_shadow_mask": "s2cloudless / QA60 / SCL classes {3, 8, 9, 10} before SSL pre-training ingestion",
            "exact_rtc_caveat": (
                "Exact γ⁰ RTC (Small 2011) requires satellite orbit/look-vector metadata for projected pixel "
                "illuminated area; this QA uses CartoDEM 30 m slope_deg as a first-order magnitude audit."
            ),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.1), constrained_layout=True)
    other_cities = [c for c in cities if c != ref_city]
    x = np.arange(len(other_cities))
    w = 0.26

    axes[0].bar(x - w, [atm_results[c]["mean_wasserstein_vs_ref"]["raw_toa_proxy"] for c in other_cities], w, label="Raw DN/TOA", color="#6c757d")
    axes[0].bar(x, [atm_results[c]["mean_wasserstein_vs_ref"]["dos1_rayleigh_proxy"] for c in other_cities], w, label="DOS1 (Rayleigh)", color="#0096c7")
    axes[0].bar(x + w, [atm_results[c]["mean_wasserstein_vs_ref"]["robust_p5_p95_linear"] for c in other_cities], w, label="p5–p95 Linear", color="#023e8a")
    axes[0].set_xticks(x, [c.title()[:6] for c in other_cities], fontsize=8.5)
    axes[0].set_ylabel("Mean Wasserstein-1 Shift ↓")
    axes[0].set_title(f"Cross-Biome Shift vs {ref_city.title()}", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    xa = np.arange(len(cities))
    axes[1].bar(xa - w, [atm_results[c]["ndvi_veg_vs_nonveg_cohens_d"]["raw_toa_proxy"] for c in cities], w, label="Raw", color="#6c757d")
    axes[1].bar(xa, [atm_results[c]["ndvi_veg_vs_nonveg_cohens_d"]["dos1_rayleigh_proxy"] for c in cities], w, label="DOS1", color="#0096c7")
    axes[1].bar(xa + w, [atm_results[c]["ndvi_veg_vs_nonveg_cohens_d"]["robust_p5_p95_linear"] for c in cities], w, label="p5–p95", color="#023e8a")
    axes[1].set_xticks(xa, [c.title()[:6] for c in cities], fontsize=8.5)
    axes[1].set_ylabel("NDVI Cohen's d ↑")
    axes[1].set_title("Veg vs. Non-Veg Separability", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(xa - 0.18, [rtc_results[c]["abs_rtc_delta_db_mean"] for c in cities], 0.36, label="Mean |Δσ⁰-γ⁰|", color="#2a9d8f")
    axes[2].bar(xa + 0.18, [rtc_results[c]["abs_rtc_delta_db_p95"] for c in cities], 0.36, label="p95 |Δσ⁰-γ⁰|", color="#e76f51")
    axes[2].set_xticks(xa, [c.title()[:6] for c in cities], fontsize=8.5)
    axes[2].set_ylabel("Backscatter Correction (dB)")
    axes[2].set_title("CartoDEM 30 m SAR γ⁰ RTC Magnitude", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "BHOOMI v1.2 — Optical Atmospheric/Radiometric Harmonization & SAR γ⁰ Terrain-Flattening QA",
        fontsize=11.5,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=160)
    plt.close(fig)

    print(json.dumps({"atm": atm_results, "rtc": rtc_results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())