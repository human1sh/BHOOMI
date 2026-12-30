#!/usr/bin/env python3
"""BHOOMI v1.2 — Disaster Mapping (Inundation / Water Extent) 5-Fold LOCO Benchmark.

Evaluates 4 physics-to-ML inundation detectors across the 1,053-chip, 5-city Indian
ISRO archive (ResourceSat-2A LISS-3 + EOS-04 C-band SAR + CartoDEM 30 m) under
strict Leave-One-City-Out (LOCO >= 135.1 km) splits in BOTH clear-sky and 100%
monsoon cloud-blackout regimes:
  1. ``mndwi_opt``          — Optical MNDWI > 0 physical baseline (fails under cloud blackout)
  2. ``eos04_sar_thresh``   — All-weather EOS-04 specular SAR backscatter threshold (fit on train)
  3. ``sar_dem_logreg``     — All-weather EOS-04 + CartoDEM slope logistic probe (no optical input)
  4. ``multimodal_logreg``  — Optical + EOS-04 + CartoDEM probe with cloud-gated SAR fallback

*Honesty note:* No labeled post-flood disaster event pair is bundled in v1.2; this
benchmark uses real ESA WorldCover water/wetland targets + simulated 100% optical
monsoon cloud blackout as an Earth-Bench inundation transfer probe.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.change_detect import evaluate_binary_inundation_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-fold LOCO inundation / disaster-mapping probe")
    p.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    p.add_argument("--out-json", type=Path, default=Path("outputs/reports/flood_disaster_bench.json"))
    p.add_argument("--out-fig", type=Path, default=Path("outputs/figures/30_flood_disaster_bench.png"))
    p.add_argument("--sample-per-chip", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _compute_mndwi(opt_dn: np.ndarray) -> np.ndarray:
    g = opt_dn[0].astype(np.float32)
    swir = opt_dn[3].astype(np.float32)
    return (g - swir) / np.maximum(g + swir, 1e-6)


def _compute_ndvi(opt_dn: np.ndarray) -> np.ndarray:
    r = opt_dn[1].astype(np.float32)
    nir = opt_dn[2].astype(np.float32)
    return (nir - r) / np.maximum(nir + r, 1e-6)


def _extract_features(npz: Any) -> dict[str, np.ndarray]:
    opt = npz["opt_dn"].astype(np.float32) / 1000.0
    sar = np.clip(npz["sar_db"].astype(np.float32), -35.0, 10.0)
    dem = np.nan_to_num(npz["dem_m"].astype(np.float32), nan=0.0)
    slope = np.nan_to_num(npz["slope_deg"].astype(np.float32), nan=0.0)
    mndwi = _compute_mndwi(opt)
    ndvi = _compute_ndvi(opt)
    hh_minus_hv = sar[0] - sar[1]
    sar_dem = np.stack([sar[0], sar[1], hh_minus_hv, dem, slope], axis=-1)
    opt_sar_dem = np.stack(
        [opt[0], opt[1], opt[2], opt[3], mndwi, ndvi, sar[0], sar[1], hh_minus_hv, dem, slope], axis=-1
    )
    valid = (npz["valid_mask"] > 0) & np.all(np.isfinite(sar_dem), axis=-1) & np.all(np.isfinite(opt_sar_dem), axis=-1)
    # Use WorldCover class 5 (water/wetland) when available, else water_mask
    y = (npz["lulc_mask"] == 5).astype(np.int64) if "lulc_mask" in npz.files else (npz["water_mask"] > 0).astype(np.int64)
    return {"sar_dem": sar_dem, "opt_sar_dem": opt_sar_dem, "mndwi": mndwi, "hh": sar[0], "valid": valid, "y": y}


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, p))


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent
    chips = manifest["chips"]

    # Cache per-chip subsampled pixel arrays once (fast, exact, low memory)
    chip_data: list[dict[str, Any]] = []
    for c in chips:
        with np.load(npz_root / c["npz_path"]) as z:
            d = _extract_features(z)
        idx_y, idx_x = np.where(d["valid"])
        if idx_y.size == 0:
            continue
        k = min(args.sample_per_chip, idx_y.size)
        # Keep all water pixels up to k//2 so minority class is well-represented for metrics & training
        w_mask = d["y"][idx_y, idx_x] == 1
        w_idx = np.where(w_mask)[0]
        bg_idx = np.where(~w_mask)[0]
        if w_idx.size > 0 and bg_idx.size > 0:
            take_w = min(w_idx.size, k // 2)
            take_bg = min(bg_idx.size, k - take_w)
            sel = np.concatenate([rng.choice(w_idx, take_w, replace=False), rng.choice(bg_idx, take_bg, replace=False)])
        else:
            sel = rng.choice(idx_y.size, k, replace=False)
        ry, rx = idx_y[sel], idx_x[sel]
        chip_data.append(
            {
                "city": c["city"],
                "sar_dem": d["sar_dem"][ry, rx],
                "opt_sar_dem": d["opt_sar_dem"][ry, rx],
                "mndwi": d["mndwi"][ry, rx],
                "hh": d["hh"][ry, rx],
                "y": d["y"][ry, rx],
                # Full-scene arrays for exact city evaluation on unbiased pixel distribution
                "eval_stride": slice(None, None, 4),
                "full_sar_dem": d["sar_dem"][::4, ::4][d["valid"][::4, ::4]],
                "full_opt_sar_dem": d["opt_sar_dem"][::4, ::4][d["valid"][::4, ::4]],
                "full_mndwi": d["mndwi"][::4, ::4][d["valid"][::4, ::4]],
                "full_hh": d["hh"][::4, ::4][d["valid"][::4, ::4]],
                "full_y": d["y"][::4, ::4][d["valid"][::4, ::4]],
            }
        )

    cities = sorted({d["city"] for d in chip_data})
    models = ["mndwi_opt", "eos04_sar_thresh", "sar_dem_logreg", "multimodal_logreg"]
    per_city: dict[str, dict[str, Any]] = {}

    for test_city in cities:
        tr = [d for d in chip_data if d["city"] != test_city]
        te = [d for d in chip_data if d["city"] == test_city]

        X_tr_sd = np.concatenate([d["sar_dem"] for d in tr], axis=0)
        X_tr_osd = np.concatenate([d["opt_sar_dem"] for d in tr], axis=0)
        hh_tr = np.concatenate([d["hh"] for d in tr], axis=0)
        y_tr = np.concatenate([d["y"] for d in tr], axis=0)

        X_te_sd = np.concatenate([d["full_sar_dem"] for d in te], axis=0)
        X_te_osd = np.concatenate([d["full_opt_sar_dem"] for d in te], axis=0)
        mndwi_te = np.concatenate([d["full_mndwi"] for d in te], axis=0)
        hh_te = np.concatenate([d["full_hh"] for d in te], axis=0)
        y_te = np.concatenate([d["full_y"] for d in te], axis=0)

        # Effective pixel size accounts for 4x evaluation subsampling
        eff_px_m = 24.0 * 4.0

        # 1. Optical MNDWI baseline
        p_mndwi = 1.0 / (1.0 + np.exp(-6.0 * mndwi_te))
        m_mndwi_clear = evaluate_binary_inundation_metrics(p_mndwi, y_te, threshold=0.5, pixel_size_m=eff_px_m)
        m_mndwi_clear["auc"] = _safe_auc(y_te, p_mndwi)
        m_mndwi_cloud = evaluate_binary_inundation_metrics(np.zeros_like(p_mndwi), y_te, threshold=0.5, pixel_size_m=eff_px_m)
        m_mndwi_cloud["auc"] = 0.5

        # 2. EOS-04 SAR threshold fit on train cities (maximize F1 over quantile grid)
        best_thr, best_f1 = -18.0, -1.0
        for thr in np.linspace(-24.0, -12.0, 25):
            pred = (hh_tr <= thr).astype(np.int64)
            tp = int(np.sum((pred == 1) & (y_tr == 1)))
            fp = int(np.sum((pred == 1) & (y_tr == 0)))
            fn = int(np.sum((pred == 0) & (y_tr == 1)))
            f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        p_sar = 1.0 / (1.0 + np.exp(0.7 * (hh_te - best_thr)))
        m_sar = evaluate_binary_inundation_metrics(p_sar, y_te, threshold=0.5, pixel_size_m=eff_px_m)
        m_sar["auc"] = _safe_auc(y_te, p_sar)
        m_sar["fitted_hh_thresh_db"] = round(best_thr, 2)

        # 3. All-weather EOS-04 + CartoDEM LogisticRegression (balanced)
        sc_sd = StandardScaler()
        clf_sd = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
        clf_sd.fit(sc_sd.fit_transform(X_tr_sd), y_tr)
        p_sd = clf_sd.predict_proba(sc_sd.transform(X_te_sd))[:, 1]
        m_sd = evaluate_binary_inundation_metrics(p_sd, y_te, threshold=0.5, pixel_size_m=eff_px_m)
        m_sd["auc"] = _safe_auc(y_te, p_sd)

        # 4. Multimodal Optical + EOS-04 + CartoDEM (clear-sky) -> falls back to sar_dem_logreg under 100% cloud blackout
        sc_osd = StandardScaler()
        clf_osd = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
        clf_osd.fit(sc_osd.fit_transform(X_tr_osd), y_tr)
        p_osd = clf_osd.predict_proba(sc_osd.transform(X_te_osd))[:, 1]
        m_osd_clear = evaluate_binary_inundation_metrics(p_osd, y_te, threshold=0.5, pixel_size_m=eff_px_m)
        m_osd_clear["auc"] = _safe_auc(y_te, p_osd)

        per_city[test_city] = {
            "mndwi_opt": {"clear": m_mndwi_clear, "cloud_100pct": m_mndwi_cloud},
            "eos04_sar_thresh": {"clear": m_sar, "cloud_100pct": m_sar},
            "sar_dem_logreg": {"clear": m_sd, "cloud_100pct": m_sd},
            "multimodal_logreg": {"clear": m_osd_clear, "cloud_100pct": m_sd},
        }

    # Aggregate means across 5 LOCO cities
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for model in models:
        summary[model] = {}
        for regime in ("clear", "cloud_100pct"):
            summary[model][regime] = {}
            for k in ("iou", "f1", "precision", "recall", "fa_per_km2", "ece", "auc"):
                vals = [per_city[c][model][regime][k] for c in cities if per_city[c][model][regime][k] is not None]
                summary[model][regime][k] = round(float(np.mean(vals)), 4) if vals else 0.0

    report = {
        "schema_version": "1.2",
        "task": "disaster_mapping_inundation_proxy",
        "protocol": "5-fold Leave-One-City-Out (LOCO >= 135.1 km)",
        "honesty_note": (
            "Uses real ISRO LISS-3 + EOS-04 + CartoDEM 30 m chips against ESA WorldCover water/wetland targets "
            "(class 5) plus 100% optical monsoon cloud-blackout fallback. No labeled post-flood disaster event pair "
            "is bundled in v1.2."
        ),
        "num_chips": len(chip_data),
        "cities": cities,
        "summary_mean": summary,
        "per_city": per_city,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 3-panel plot: Clear vs 100% Cloud IoU, AUC, and Per-City Cloud-Blackout IoU
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    short_names = ["MNDWI\n(Optical)", "EOS-04\nSAR Thresh", "EOS-04 +\nCartoDEM LR", "Cloud-Gated\nMultimodal"]
    x = np.arange(len(models))
    w = 0.36

    iou_clr = [summary[m]["clear"]["iou"] for m in models]
    iou_cld = [summary[m]["cloud_100pct"]["iou"] for m in models]
    axes[0].bar(x - w / 2, iou_clr, w, label="Clear Sky", color="#023e8a")
    axes[0].bar(x + w / 2, iou_cld, w, label="100% Cloud Blackout", color="#e76f51")
    axes[0].set_xticks(x, short_names, fontsize=8.5)
    axes[0].set_ylabel("Mean LOCO Water/Inundation IoU ↑")
    axes[0].set_title("Clear vs. Monsoon Blackout IoU", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    auc_clr = [summary[m]["clear"]["auc"] for m in models]
    auc_cld = [summary[m]["cloud_100pct"]["auc"] for m in models]
    axes[1].bar(x - w / 2, auc_clr, w, label="Clear Sky", color="#0096c7")
    axes[1].bar(x + w / 2, auc_cld, w, label="100% Cloud Blackout", color="#f4a261")
    axes[1].set_xticks(x, short_names, fontsize=8.5)
    axes[1].set_ylim(0.4, 1.02)
    axes[1].set_ylabel("Mean LOCO ROC-AUC ↑")
    axes[1].set_title("Ranking Separability (ROC-AUC)", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    cx = np.arange(len(cities))
    c_sar = [per_city[c]["eos04_sar_thresh"]["cloud_100pct"]["iou"] for c in cities]
    c_sd = [per_city[c]["sar_dem_logreg"]["cloud_100pct"]["iou"] for c in cities]
    axes[2].bar(cx - 0.18, c_sar, 0.36, label="EOS-04 Thresh", color="#6c757d")
    axes[2].bar(cx + 0.18, c_sd, 0.36, label="Cloud-Gated SAR+DEM", color="#2a9d8f")
    axes[2].set_xticks(cx, [c.title()[:6] for c in cities], fontsize=8.5)
    axes[2].set_ylabel("100% Cloud IoU ↑")
    axes[2].set_title("Per-City All-Weather Inundation IoU", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "BHOOMI v1.2 — Inundation / Disaster-Mapping Probe (5-Fold LOCO ≥ 135.1 km, WorldCover Water Proxy)",
        fontsize=12,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=160)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())