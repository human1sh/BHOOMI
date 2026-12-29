#!/usr/bin/env python3
"""Cross-city zero-shot Lens-style patch retrieval benchmark over all 1,053 BHOOMI chips.

Supports two embedding backends:
  - ``spectral_sar_dem`` (offline CPU baseline: physical band, index, SAR, DEM moments)
  - ``dofa`` (pretrained ``DOFA_ViT_base_e100.pth`` pooled ViT patch tokens on GPU/CPU)

Evaluates strict **cross-city** Recall@1 and Recall@5 (every query excludes its own
city) on dominant ESA WorldCover macro-LULC class, comparing raw float32 cosine vs.
SVD positional-bias-stripped ``int8`` byte-quantized retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import MACRO_LULC_NAMES  # noqa: E402
from src.data.sar_opt_align import EOS04_DOFA_WAVELENGTH_TOKEN, LISS3_WAVELENGTHS_UM  # noqa: E402
from src.models.change_detect import extract_dofa_patch_features  # noqa: E402
from src.models.dofa_geofm import DOFASegmenter  # noqa: E402
from src.models.patch_retrieval import ByteQuantizedPatchIndex  # noqa: E402

CLASS_NAMES = [MACRO_LULC_NAMES[k] for k in range(1, 6)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cross-city Lens-style patch retrieval")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "spectral_sar_dem", "dofa"])
    parser.add_argument("--dofa-ckpt", type=Path, default=None, help="Path to DOFA_ViT_base_e100.pth")
    parser.add_argument("--dofa-preset", type=str, default="vit_base", choices=["vit_base", "tiny"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--strip-top-k", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/patch_retrieval_eval.json"))
    parser.add_argument("--out-fig", type=Path, default=Path("outputs/figures/27_patch_retrieval_grid.png"))
    return parser.parse_args()


def _spectral_sar_dem_embedding(z: Any) -> np.ndarray:
    """Compact physical descriptor: per-channel quantiles + spectral indices + SAR/DEM stats."""
    opt = z["opt_dn"].astype(np.float32) / 1000.0
    sar = (z["sar_db"].astype(np.float32) + 28.0) / 28.0
    dem = z["dem_m"].astype(np.float32) / 1000.0
    slope = z["slope_deg"].astype(np.float32) / 45.0
    valid = z["valid_mask"] > 0

    g, r, nir, swir = opt[0], opt[1], opt[2], opt[3]
    eps = 1e-5
    ndvi = (nir - r) / np.maximum(nir + r, eps)
    ndwi = (g - nir) / np.maximum(g + nir, eps)
    mndwi = (g - swir) / np.maximum(g + swir, eps)
    ndbi = (swir - nir) / np.maximum(swir + nir, eps)
    sar_diff = sar[0] - sar[1]

    channels = [g, r, nir, swir, sar[0], sar[1], sar_diff, ndvi, ndwi, mndwi, ndbi, dem, slope]
    feats: list[float] = []
    for arr in channels:
        v = arr[valid & np.isfinite(arr)]
        if v.size == 0:
            feats.extend([0.0, 0.0, 0.0, 0.0])
        else:
            p10, p50, p90 = np.percentile(v, [10, 50, 90])
            feats.extend([float(p10), float(p50), float(p90), float(np.std(v))])
    # Add coarse 2x2 spatial mean for texture/layout invariance check
    for arr in (nir, swir, sar[0], ndvi):
        h, w = arr.shape
        mh, mw = h // 2, w // 2
        for rr in (0, mh):
            for cc in (0, mw):
                sub = arr[rr : rr + mh, cc : cc + mw]
                vm = valid[rr : rr + mh, cc : cc + mw] & np.isfinite(sub)
                feats.append(float(np.mean(sub[vm])) if np.any(vm) else 0.0)
    return np.asarray(feats, dtype=np.float32)


def _dominant_class(lulc_mask: np.ndarray, valid_mask: np.ndarray) -> tuple[int, str, float]:
    m = (valid_mask > 0) & (lulc_mask >= 1) & (lulc_mask <= 5)
    if not np.any(m):
        return -1, "unknown", 0.0
    counts = np.bincount(lulc_mask[m], minlength=6)[1:6]
    idx = int(np.argmax(counts))
    return idx, CLASS_NAMES[idx], float(counts[idx] / max(int(counts.sum()), 1))


def _evaluate_index(embs: np.ndarray, ids: list[str], meta: list[dict[str, Any]], strip_k: int) -> dict[str, Any]:
    index = ByteQuantizedPatchIndex(strip_top_k=strip_k).fit(embs, ids, metadata=meta)
    r1_hits = 0
    r5_hits = 0
    water_r5_hits = 0
    water_queries = 0
    t_list: list[float] = []

    for i in range(len(ids)):
        q_city = meta[i]["city"]
        q_cls = meta[i]["dominant_class"]
        t0 = time.perf_counter()
        hits = index.query(embs[i], top_k=5, exclude_cities=[q_city])
        t_list.append((time.perf_counter() - t0) * 1000.0)

        hit_classes = [h["metadata"]["dominant_class"] for h in hits]
        if hit_classes and hit_classes[0] == q_cls:
            r1_hits += 1
        if q_cls in hit_classes:
            r5_hits += 1
        # Water-rich retrieval check (chips with >= 3% water/wetland)
        if meta[i]["wc_water_fraction"] >= 0.05:
            water_queries += 1
            if any(h["metadata"]["wc_water_fraction"] >= 0.05 for h in hits):
                water_r5_hits += 1

    n = len(ids)
    return {
        "strip_top_k": strip_k,
        "cross_city_recall_at_1": round(r1_hits / max(n, 1), 4),
        "cross_city_recall_at_5": round(r5_hits / max(n, 1), 4),
        "water_rich_recall_at_5": round(water_r5_hits / max(water_queries, 1), 4) if water_queries else None,
        "water_queries": water_queries,
        "median_query_ms": round(float(np.median(t_list)), 3),
        "memory": index.memory_savings(),
    }


def _chip_rgb(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as z:
        opt = z["opt_dn"].astype(np.float32)
        valid = z["valid_mask"] > 0
    rgb = np.stack([opt[2], opt[1], opt[0]], axis=-1)  # NIR-R-G false color
    vals = rgb[valid]
    if vals.size > 0:
        lo, hi = np.percentile(vals, [2, 98])
        rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    rgb[~valid] = 0.0
    return rgb


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent
    chips = manifest["chips"]

    backend = args.backend
    if backend == "auto":
        backend = "dofa" if (args.dofa_ckpt is not None and args.dofa_ckpt.exists()) else "spectral_sar_dem"

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dofa_model: DOFASegmenter | None = None
    weights_loaded = False
    if backend == "dofa":
        dofa_model = DOFASegmenter(preset=args.dofa_preset, adaptation="frozen_probe", use_dem_gate=False)
        if args.dofa_ckpt is not None and args.dofa_ckpt.exists():
            info = dofa_model.load_official_dofa_checkpoint(args.dofa_ckpt)
            weights_loaded = info["loaded_keys"] > 0
        dofa_model = dofa_model.to(device).eval()

    embs: list[np.ndarray] = []
    ids: list[str] = []
    meta: list[dict[str, Any]] = []
    t_ext0 = time.perf_counter()

    for chip in chips:
        p = npz_root / chip["npz_path"]
        with np.load(p) as z:
            dom_idx, dom_name, dom_frac = _dominant_class(z["lulc_mask"], z["valid_mask"])
            vm = z["valid_mask"] > 0
            wc_water_frac = float(np.mean((z["lulc_mask"] == 5)[vm])) if np.any(vm) else 0.0
            if backend == "dofa" and dofa_model is not None:
                opt = np.nan_to_num(np.clip(z["opt_dn"].astype(np.float32) / 1000.0, 0.0, 2.0), nan=0.0, posinf=2.0, neginf=0.0)
                sar = np.nan_to_num(np.clip((z["sar_db"].astype(np.float32) + 28.0) / 28.0, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
                x_s = np.concatenate([opt, sar], axis=0)
                wv = list(LISS3_WAVELENGTHS_UM) + [EOS04_DOFA_WAVELENGTH_TOKEN, EOS04_DOFA_WAVELENGTH_TOKEN]
                fmap = extract_dofa_patch_features(dofa_model, x_s, wv, device=device)
                vec = np.nan_to_num(fmap.mean(dim=(1, 2)).numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                vec = _spectral_sar_dem_embedding(z)
        embs.append(vec)
        ids.append(chip["chip_id"])
        meta.append(
            {
                "city": chip["city"],
                "dominant_class": dom_name,
                "dominant_class_idx": dom_idx,
                "dominant_frac": round(dom_frac, 4),
                "wc_water_fraction": round(wc_water_frac, 4),
                "mndwi_water_fraction": float(chip.get("water_fraction", 0.0)),
                "npz_path": str(p),
            }
        )

    extract_sec = round(time.perf_counter() - t_ext0, 2)
    emb_arr = np.stack(embs, axis=0)
    # Standardize feature scales for classical descriptor before cosine indexing
    if backend == "spectral_sar_dem":
        mu = emb_arr.mean(axis=0, keepdims=True)
        sd = np.maximum(emb_arr.std(axis=0, keepdims=True), 1e-6)
        emb_arr = (emb_arr - mu) / sd

    res_raw = _evaluate_index(emb_arr, ids, meta, strip_k=0)
    res_debiased = _evaluate_index(emb_arr, ids, meta, strip_k=args.strip_top_k)

    best_k = (
        args.strip_top_k
        if res_debiased["cross_city_recall_at_5"] >= res_raw["cross_city_recall_at_5"]
        else 0
    )
    best_res = res_debiased if best_k == args.strip_top_k else res_raw

    # Save visual cross-city query grid for 3 contrasting queries (real WorldCover water, builtup, tree)
    index = ByteQuantizedPatchIndex(strip_top_k=best_k).fit(emb_arr, ids, metadata=meta)
    picks: list[int] = []
    # 1. Highest WorldCover water_wetland chip (avoids MNDWI cloud-as-water false positives)
    picks.append(max(range(len(meta)), key=lambda i: meta[i]["wc_water_fraction"]))
    # 2. Highest dominant_frac builtup chip (or shrub fallback)
    bu = [i for i, m in enumerate(meta) if m["dominant_class"] == "builtup"]
    picks.append(max(bu, key=lambda i: meta[i]["dominant_frac"]) if bu else 0)
    # 3. High-tree chip
    tr = [i for i, m in enumerate(meta) if m["dominant_class"] == "tree"]
    picks.append(max(tr, key=lambda i: meta[i]["dominant_frac"]) if tr else 0)

    fig, axes = plt.subplots(len(picks), 5, figsize=(13.5, 2.75 * len(picks)), constrained_layout=True)
    for row_i, q_idx in enumerate(picks):
        q_meta = meta[q_idx]
        hits = index.query(emb_arr[q_idx], top_k=4, exclude_cities=[q_meta["city"]])
        axes[row_i, 0].imshow(_chip_rgb(Path(q_meta["npz_path"])))
        axes[row_i, 0].set_title(
            f"QUERY ({q_meta['city']})\n{q_meta['dominant_class']} · wc_w={q_meta['wc_water_fraction']:.0%}",
            fontsize=8.5,
            fontweight="bold",
        )
        for col_j, hit in enumerate(hits, start=1):
            hm = hit["metadata"]
            match = hm["dominant_class"] == q_meta["dominant_class"]
            axes[row_i, col_j].imshow(_chip_rgb(Path(hm["npz_path"])))
            axes[row_i, col_j].set_title(
                f"#{col_j} {hm['city']} (cos={hit['score']:.2f})\n{hm['dominant_class']} · w={hm['wc_water_fraction']:.0%} {'✓' if match else '·'}",
                fontsize=7.8,
                color="#1b7f37" if match else "#333333",
            )
    for ax in axes.ravel():
        ax.axis("off")

    label = f"DOFA {args.dofa_preset} (pretrained={weights_loaded})" if backend == "dofa" else "Physical Spectral+SAR+DEM"
    fig.suptitle(
        f"BHOOMI Cross-City Retrieval (int8, strip_k={best_k}, exclude-city) — {label} | R@1={best_res['cross_city_recall_at_1']:.1%}, R@5={best_res['cross_city_recall_at_5']:.1%}, Water R@5={best_res['water_rich_recall_at_5']:.1%}",
        fontsize=10.5,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=150)
    plt.close(fig)

    report = {
        "schema_version": "1.0",
        "backend": backend,
        "weights_loaded": weights_loaded,
        "dofa_preset": args.dofa_preset if backend == "dofa" else None,
        "n_chips": len(ids),
        "embedding_dim": int(emb_arr.shape[1]),
        "extract_sec": extract_sec,
        "raw_int8": res_raw,
        "bias_stripped_int8": res_debiased,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
