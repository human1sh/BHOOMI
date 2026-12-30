#!/usr/bin/env python3
"""BHOOMI v1.2 — Cropland Vegetation Productivity (Yield-Proxy) 5-Fold LOCO Regression.

Benchmarks cross-biome regression predicting chip-level cropland greenness (mean
LISS-3 NDVI over WorldCover class 3 pixels — a standard remote-sensing proxy for
crop vigor when harvest tonnage is unavailable) using all-weather features ONLY:
  1. ``mean_baseline``     — Predicts training-fold mean (sanity floor)
  2. ``sar_ridge``         — EOS-04 C-band SAR stats (HH/HV/ratio/RVI proxy) + Ridge
  3. ``sar_dem_ridge``     — EOS-04 + CartoDEM terrain stats + Ridge
  4. ``sar_dem_hgbr``      — EOS-04 + CartoDEM + HistGradientBoostingRegressor

*Honesty note:* Target is chip-level **cropland NDVI greenness proxy** (no ground-truth
crop-cutting / yield tonnage dataset is bundled in v1.2). Strictly zero optical bands
are used as input features, testing whether radar + terrain generalize to unseen biomes.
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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-fold LOCO cropland vigor / yield-proxy regression")
    p.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    p.add_argument("--min-crop-frac", type=float, default=0.10)
    p.add_argument("--out-json", type=Path, default=Path("outputs/reports/phenology_yield_proxy_eval.json"))
    p.add_argument("--out-fig", type=Path, default=Path("outputs/figures/31_phenology_yield_proxy.png"))
    return p.parse_args()


def _stats(arr: np.ndarray) -> list[float]:
    return [
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.percentile(arr, 10)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 90)),
    ]


def _extract_chip_record(npz: Any, city: str, chip_id: str, min_crop_frac: float) -> dict[str, Any] | None:
    valid = npz["valid_mask"] > 0
    crop = valid & (npz["lulc_mask"] == 3)
    valid_n = int(np.sum(valid))
    crop_n = int(np.sum(crop))
    if valid_n == 0 or (crop_n / valid_n) < float(min_crop_frac):
        return None

    opt = npz["opt_dn"].astype(np.float32)
    r, nir = opt[1], opt[2]
    ndvi = (nir - r) / np.maximum(nir + r, 1e-6)
    target = float(np.clip(np.mean(ndvi[crop]), -0.5, 1.0))

    sar = np.clip(npz["sar_db"].astype(np.float32), -35.0, 10.0)
    hh = sar[0][valid]
    hv = sar[1][valid]
    hh_lin = 10.0 ** (hh / 10.0)
    hv_lin = 10.0 ** (hv / 10.0)
    rvi = 4.0 * hv_lin / np.maximum(hh_lin + hv_lin, 1e-9)  # dual-pol Radar Vegetation Index proxy
    diff_db = hh - hv

    dem = np.nan_to_num(npz["dem_m"].astype(np.float32)[valid], nan=0.0)
    slope = np.nan_to_num(npz["slope_deg"].astype(np.float32)[valid], nan=0.0)

    sar_feats = _stats(hh) + _stats(hv) + _stats(diff_db) + _stats(rvi) + [float(crop_n / valid_n)]
    dem_feats = _stats(dem) + _stats(slope)
    return {
        "chip_id": chip_id,
        "city": city,
        "crop_frac": float(crop_n / valid_n),
        "target_ndvi": target,
        "sar": np.asarray(sar_feats, dtype=np.float32),
        "sar_dem": np.asarray(sar_feats + dem_feats, dtype=np.float32),
    }


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if y_true.size >= 2 and np.std(y_true) > 1e-8 else 0.0
    rho = float(spearmanr(y_true, y_pred).statistic) if np.std(y_pred) > 1e-8 else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4), "spearman_rho": round(rho, 4)}


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent

    records: list[dict[str, Any]] = []
    for c in manifest["chips"]:
        with np.load(npz_root / c["npz_path"]) as z:
            rec = _extract_chip_record(z, c["city"], c["chip_id"], args.min_crop_frac)
        if rec is not None:
            records.append(rec)

    cities = sorted({r["city"] for r in records})
    model_names = ["mean_baseline", "sar_ridge", "sar_dem_ridge", "sar_dem_hgbr"]
    per_city: dict[str, dict[str, dict[str, float]]] = {}
    oof_y: list[float] = []
    oof_preds: dict[str, list[float]] = {m: [] for m in model_names}
    oof_city: list[str] = []

    for test_city in cities:
        tr = [r for r in records if r["city"] != test_city]
        te = [r for r in records if r["city"] == test_city]
        y_tr = np.asarray([r["target_ndvi"] for r in tr], dtype=np.float32)
        y_te = np.asarray([r["target_ndvi"] for r in te], dtype=np.float32)
        X_tr_s = np.stack([r["sar"] for r in tr], axis=0)
        X_te_s = np.stack([r["sar"] for r in te], axis=0)
        X_tr_sd = np.stack([r["sar_dem"] for r in tr], axis=0)
        X_te_sd = np.stack([r["sar_dem"] for r in te], axis=0)

        preds = {
            "mean_baseline": np.full_like(y_te, float(np.mean(y_tr))),
            "sar_ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr_s, y_tr).predict(X_te_s),
            "sar_dem_ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr_sd, y_tr).predict(X_te_sd),
            "sar_dem_hgbr": HistGradientBoostingRegressor(
                max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=42
            )
            .fit(X_tr_sd, y_tr)
            .predict(X_te_sd),
        }

        per_city[test_city] = {m: _reg_metrics(y_te, preds[m]) for m in model_names}
        oof_y.extend(y_te.tolist())
        oof_city.extend([test_city] * len(te))
        for m in model_names:
            oof_preds[m].extend(preds[m].tolist())

    oof_y_arr = np.asarray(oof_y, dtype=np.float64)
    oof_summary = {m: _reg_metrics(oof_y_arr, np.asarray(oof_preds[m], dtype=np.float64)) for m in model_names}

    report = {
        "schema_version": "1.2",
        "task": "cropland_ndvi_yield_proxy_regression",
        "protocol": "5-fold Leave-One-City-Out (LOCO >= 135.1 km), strictly radar+terrain inputs (zero optical leakage)",
        "honesty_note": (
            "Predicts real chip-level cropland mean NDVI (WorldCover class 3) as a vegetation vigor / yield proxy "
            "using EOS-04 C-band SAR (including dual-pol RVI proxy) and CartoDEM 30 m only. No ground-truth harvest "
            "tonnage is bundled in v1.2."
        ),
        "num_cropland_chips": len(records),
        "min_crop_frac": float(args.min_crop_frac),
        "cities": cities,
        "oof_summary": oof_summary,
        "per_city": per_city,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 2-panel figure: OOF MAE/RMSE comparison + Scatter for best all-weather model
    best_m = min(("sar_ridge", "sar_dem_ridge", "sar_dem_hgbr"), key=lambda m: oof_summary[m]["mae"])
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)

    labels = ["Mean\nBaseline", "EOS-04\nRidge", "EOS-04+DEM\nRidge", "EOS-04+DEM\nHistGBR"]
    maes = [oof_summary[m]["mae"] for m in model_names]
    rmses = [oof_summary[m]["rmse"] for m in model_names]
    x = np.arange(len(model_names))
    axes[0].bar(x - 0.18, maes, 0.36, label="MAE ↓", color="#023e8a")
    axes[0].bar(x + 0.18, rmses, 0.36, label="RMSE ↓", color="#0096c7")
    axes[0].set_xticks(x, labels, fontsize=8.5)
    axes[0].set_ylabel("NDVI Proxy Error")
    axes[0].set_title("5-Fold LOCO OOF Regression Error", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    p_best = np.asarray(oof_preds[best_m], dtype=np.float64)
    city_colors = {"anantapur": "#e76f51", "bengaluru": "#2a9d8f", "jaipur": "#e9c46a", "patna": "#264653", "vizianagaram": "#0096c7"}
    for c in cities:
        mask = np.asarray([cc == c for cc in oof_city])
        axes[1].scatter(oof_y_arr[mask], p_best[mask], s=14, alpha=0.65, label=c.title(), color=city_colors.get(c, "#666"))
    lo = min(float(np.min(oof_y_arr)), float(np.min(p_best))) - 0.03
    hi = max(float(np.max(oof_y_arr)), float(np.max(p_best))) + 0.03
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.6)
    axes[1].set_xlabel("True Cropland Mean NDVI (LISS-3)")
    axes[1].set_ylabel(f"Predicted NDVI ({best_m})")
    axes[1].set_title(
        f"OOF Predictions — {best_m} (ρ={oof_summary[best_m]['spearman_rho']:.3f}, R²={oof_summary[best_m]['r2']:.3f})",
        fontweight="bold",
    )
    axes[1].legend(fontsize=7.5, markerscale=1.4)
    axes[1].grid(alpha=0.25)

    fig.suptitle(
        f"BHOOMI v1.2 — All-Weather Cropland Vigor / Yield-Proxy Regression ({len(records)} Chips, Zero Optical Input)",
        fontsize=11.5,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=160)
    plt.close(fig)

    print(json.dumps(oof_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())