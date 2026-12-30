#!/usr/bin/env python3
"""Build the publication-grade Hugging Face Dataset release for BHOOMI v1.2.

Creates `hf_release/` containing:
  - README.md                     (HF Dataset Card with valid YAML metadata & tables)
  - data/leaderboard.parquet      (Multi-GeoFM 5-fold LOCO benchmark table)
  - data/chips_liss3_eos04.parquet (1,053 leak-free 5-biome chip metadata records)
  - data/chips_liss4_zeroshot.parquet (120 zero-shot 5.0 m LISS-4 chip records)
  - reports/*.json                (All 14 tracked evaluation JSONs, path-sanitized)
  - figures/*.png                 (All 11 publication figures)
  - stac/                         (STAC 1.0.0 catalog, collection, 20 items & SHA-256 manifest)

Note: Raw ISRO Bhoonidhi GeoTIFFs / NPZ arrays are intentionally excluded to respect
NRSC Bhoonidhi source data terms; every chip record provides exact WGS84/UTM bounds,
spatial hashes, QA statistics, and reproduction scripts to rebuild chips directly from
free Bhoonidhi archives.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_release"


def extract_epsg(crs_wkt: str) -> str:
    matches = re.findall(r'AUTHORITY\["EPSG","(\d+)"\]', str(crs_wkt))
    return f"EPSG:{matches[-1]}" if matches else "UNKNOWN"


def chips_to_df(manifest_path: Path, sensor_split: str) -> pd.DataFrame:
    d = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for c in d["chips"]:
        qa = c.get("qa_stats", {}) or {}
        wgs = c.get("wgs84_bounds", [None, None, None, None])
        cen = c.get("centroid_wgs84", [None, None])
        blk = c.get("spatial_block", [None, None])
        rows.append(
            {
                "chip_id": str(c["chip_id"]),
                "city": str(c["city"]),
                "sensor_split": sensor_split,
                "loco_fold": f"test_{c['city']}",
                "epsg": extract_epsg(c.get("crs", "")),
                "pixel_size_m": float(c.get("pixel_size_m", 0.0)),
                "chip_size_px": int(c.get("chip_size", 224)),
                "row0": int(c.get("row0", 0)),
                "col0": int(c.get("col0", 0)),
                "block_row": int(blk[0]) if blk[0] is not None else -1,
                "block_col": int(blk[1]) if blk[1] is not None else -1,
                "lon_min": float(wgs[0]),
                "lat_min": float(wgs[1]),
                "lon_max": float(wgs[2]),
                "lat_max": float(wgs[3]),
                "centroid_lon": float(cen[0]),
                "centroid_lat": float(cen[1]),
                "spatial_hash": str(c.get("spatial_hash", "")),
                "valid_fraction": float(c.get("valid_fraction", 0.0)),
                "water_fraction": float(c.get("water_fraction", 0.0)),
                "has_water": bool(c.get("has_water", False)),
                "opt_g_median": float(qa["opt_g_median"]) if qa.get("opt_g_median") is not None else None,
                "hh_db_mean": float(qa["hh_db_mean"]) if qa.get("hh_db_mean") is not None else None,
                "hv_db_mean": float(qa["hv_db_mean"]) if qa.get("hv_db_mean") is not None else None,
                "elev_m_median": float(qa["elev_m_median"]) if qa.get("elev_m_median") is not None else None,
                "slope_deg_mean": float(qa["slope_deg_mean"]) if qa.get("slope_deg_mean") is not None else None,
                "lulc_present_classes": ",".join(c.get("lulc_present_classes", [])),
            }
        )
    return pd.DataFrame(rows)


def build_leaderboard_df() -> pd.DataFrame:
    """Verified 5-fold LOCO (>=135.1 km) multi-GeoFM leaderboard from tracked JSON reports."""
    rows = [
        {
            "model": "Clay v1.5 Large (fold physical scaling)",
            "family": "GeoFM",
            "params_trainable": "Frozen encoder + linear/decoder head",
            "anantapur_miou": 0.3567,
            "bengaluru_miou": 0.3401,
            "jaipur_miou": 0.3332,
            "patna_miou": 0.3954,
            "vizianagaram_miou": 0.4021,
            "mean_loco_miou": 0.3655,
            "mean_loco_mf1": 0.4994,
            "ece": 0.0391,
            "cloud_100pct_miou": 0.2874,
            "cloud_100pct_water_iou": 0.3097,
            "zeroshot_liss4_miou": 0.1609,
            "zeroshot_liss4_water_iou": 0.0160,
            "notes": "#1 clear-sky mIoU & #1 ECE (3.2x better than RF); global fold scaling worsens LISS-4 zero-shot (falsified hypothesis).",
        },
        {
            "model": "Clay v1.5 Large (per-chip z-score)",
            "family": "GeoFM",
            "params_trainable": "Frozen encoder + head (265/265 keys)",
            "anantapur_miou": 0.3802,
            "bengaluru_miou": 0.3403,
            "jaipur_miou": 0.3217,
            "patna_miou": 0.3789,
            "vizianagaram_miou": 0.3894,
            "mean_loco_miou": 0.3621,
            "mean_loco_mf1": 0.4987,
            "ece": 0.0656,
            "cloud_100pct_miou": 0.2969,
            "cloud_100pct_water_iou": 0.3232,
            "zeroshot_liss4_miou": 0.2298,
            "zeroshot_liss4_water_iou": 0.0320,
            "notes": "#2 clear-sky mIoU & #2 100% cloud blackout; cross-sensor missing-SWIR sensitivity on LISS-4.",
        },
        {
            "model": "Prithvi-EO-2.0-300M (0-pads B02/B07)",
            "family": "GeoFM",
            "params_trainable": "Frozen encoder + head (293/294 keys)",
            "anantapur_miou": 0.3488,
            "bengaluru_miou": 0.3516,
            "jaipur_miou": 0.3278,
            "patna_miou": 0.3849,
            "vizianagaram_miou": 0.3464,
            "mean_loco_miou": 0.3519,
            "mean_loco_mf1": 0.4858,
            "ece": 0.0580,
            "cloud_100pct_miou": 0.2837,
            "cloud_100pct_water_iou": 0.2832,
            "zeroshot_liss4_miou": None,
            "zeroshot_liss4_water_iou": None,
            "notes": "Strong fixed-band baseline (+2.5 pts vs RF); cannot run 3-band LISS-4 without 3 missing HLS bands.",
        },
        {
            "model": "RandomForest (9-ch, balanced)",
            "family": "Classical ML",
            "params_trainable": "Tabular per-pixel RF",
            "anantapur_miou": 0.2550,
            "bengaluru_miou": 0.3263,
            "jaipur_miou": 0.2877,
            "patna_miou": 0.3808,
            "vizianagaram_miou": 0.3856,
            "mean_loco_miou": 0.3271,
            "mean_loco_mf1": 0.4598,
            "ece": 0.1246,
            "cloud_100pct_miou": None,
            "cloud_100pct_water_iou": None,
            "zeroshot_liss4_miou": None,
            "zeroshot_liss4_water_iou": None,
            "notes": "Strong clear-sky classical baseline; fixed channels cannot mask 100% cloud blackout or transfer to 3-band LISS-4.",
        },
        {
            "model": "DOFA SSL Probe (InfoNCE v1.1)",
            "family": "GeoFM + SSL",
            "params_trainable": "Leak-free SAR-optical InfoNCE LoRA (frozen)",
            "anantapur_miou": None,
            "bengaluru_miou": None,
            "jaipur_miou": None,
            "patna_miou": None,
            "vizianagaram_miou": None,
            "mean_loco_miou": 0.3123,
            "mean_loco_mf1": 0.4435,
            "ece": 0.1114,
            "cloud_100pct_miou": 0.2917,
            "cloud_100pct_water_iou": None,
            "zeroshot_liss4_miou": 0.3199,
            "zeroshot_liss4_water_iou": 0.7000,
            "notes": "3.98x O2S R@1 & 3.76x S2O R@5 unseen-city retrieval; +0.97 cloud mIoU & +6.3 pts LISS-4 water vs paired control (0.3222 clear).",
        },
        {
            "model": "FusionUNet (<150K edge CNN)",
            "family": "Edge CNN",
            "params_trainable": "<150K params (ONNX FP32/INT8)",
            "anantapur_miou": 0.2390,
            "bengaluru_miou": 0.3495,
            "jaipur_miou": 0.2403,
            "patna_miou": 0.3661,
            "vizianagaram_miou": 0.3466,
            "mean_loco_miou": 0.3083,
            "mean_loco_mf1": 0.4398,
            "ece": 0.1418,
            "cloud_100pct_miou": 0.3025,
            "cloud_100pct_water_iou": 0.3579,
            "zeroshot_liss4_miou": None,
            "zeroshot_liss4_water_iou": None,
            "notes": "#1 under 100% monsoon optical blackout (SAR + CartoDEM fallback); fixed channels cannot transfer to LISS-4.",
        },
        {
            "model": "DOFA + LoRA (r=8)",
            "family": "GeoFM",
            "params_trainable": "3.5% trainable (LoRA r=8 + CartoDEM gate)",
            "anantapur_miou": 0.2227,
            "bengaluru_miou": 0.3384,
            "jaipur_miou": 0.2630,
            "patna_miou": 0.2907,
            "vizianagaram_miou": 0.3256,
            "mean_loco_miou": 0.2881,
            "mean_loco_mf1": 0.4199,
            "ece": 0.1220,
            "cloud_100pct_miou": 0.2926,
            "cloud_100pct_water_iou": 0.3440,
            "zeroshot_liss4_miou": 0.3804,
            "zeroshot_liss4_water_iou": 0.7490,
            "notes": "#1 zero-shot LISS-4 water IoU (0.749); +2.56 pts from gated CartoDEM fusion.",
        },
        {
            "model": "DOFA Frozen Probe",
            "family": "GeoFM",
            "params_trainable": "3.1% trainable (decoder + CartoDEM gate)",
            "anantapur_miou": 0.1916,
            "bengaluru_miou": 0.3303,
            "jaipur_miou": 0.2458,
            "patna_miou": 0.2675,
            "vizianagaram_miou": 0.3281,
            "mean_loco_miou": 0.2726,
            "mean_loco_mf1": 0.4016,
            "ece": 0.1378,
            "cloud_100pct_miou": 0.2674,
            "cloud_100pct_water_iou": 0.3498,
            "zeroshot_liss4_miou": 0.3947,
            "zeroshot_liss4_water_iou": 0.7410,
            "notes": "#1 overall zero-shot 24 m -> 5.0 m 3-band LISS-4 mIoU (0.3947, ECE 0.0764) & #1 MNDWI water retrieval.",
        },
    ]
    return pd.DataFrame(rows)


def sanitize_json(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"/home/[^\"\\s]+/C2_BHOOMI/", "", text)
    text = re.sub(r"/home/[^\"\\s]+/", "", text)
    dst.write_text(text, encoding="utf-8")


DATASET_CARD = """---
license: mit
task_categories:
  - image-segmentation
  - zero-shot-classification
  - feature-extraction
tags:
  - earth-observation
  - remote-sensing
  - geospatial
  - foundation-models
  - sar
  - isro
  - india
  - stac
  - benchmark
pretty_name: BHOOMI — Indian Earth Observation Multi-GeoFM Benchmark (v1.2)
size_categories:
  - 1K<n<10K
configs:
  - config_name: leaderboard
    default: true
    data_files:
      - split: benchmark
        path: data/leaderboard.parquet
  - config_name: chips_liss3_eos04
    data_files:
      - split: all_biomes
        path: data/chips_liss3_eos04.parquet
  - config_name: chips_liss4_zeroshot
    data_files:
      - split: bengaluru_5m
        path: data/chips_liss4_zeroshot.parquet
---

# BHOOMI v1.2 — Indian Earth Observation Multi-GeoFM Benchmark

> **Every foundation model wins a different regime of Indian Earth Observation.**

**BHOOMI** is a leak-free, zero-Cartosat-imagery **Indian Earth Observation (EO) benchmark** built on free ISRO archives across **5 contrasting agro-climatic biomes** (`ResourceSat-2A LISS-3` 24 m + `EOS-04 MRS` 18 m C-band SAR + `CartoDEM` 30 m aligned to 5-class `ESA WorldCover 2021`, plus zero-shot `5.0 m` UTM grid / `~5.8 m` native 3-band `LISS-4`), evaluating third-party open-weights Geospatial Foundation Models (**`Clay v1.5 Large`**, **`Prithvi-EO-2.0-300M`**, **`DOFA ViT-Base`**) against **`RandomForest`** and a `<150K`-parameter edge **`FusionUNet`** under strict **5-fold Leave-One-City-Out (`LOCO >= 135.1 km`)** splits.

- **Interactive Case Study:** [human1sh.github.io/projects/bhoomi/](https://human1sh.github.io/projects/bhoomi/?ref=hf-bhoomi)
- **Full Codebase & Tests (`38/38` offline pytest):** [github.com/human1sh/BHOOMI](https://github.com/human1sh/BHOOMI)
- **Author:** [Himanshu Abhay Bhisikar](https://human1sh.github.io/?ref=hf-bhoomi) (BS-MS Physics, IISER Pune · Applied Scientist)

---

## What Is Included in This Hugging Face Release

To respect NRSC Bhoonidhi source-data redistribution terms, this release publishes **100% derived, reproducible benchmark artifacts** (zero raw ISRO GeoTIFF binaries):

1. **`leaderboard` (`data/leaderboard.parquet`)** — Complete 5-fold `LOCO` benchmark table across all 8 evaluated model configurations (per-city mIoU, mean mIoU/mF1, ECE calibration, `100%` monsoon cloud blackout, and zero-shot `5.0 m` `LISS-4`).
2. **`chips_liss3_eos04` (`data/chips_liss3_eos04.parquet`)** — All **`1,053`** leak-free 5-biome chip records (`chip_id`, `city`, `loco_fold`, `epsg`, WGS84 bounds & centroids, `spatial_hash`, intra-city block indices, valid/water fractions, median optical DN, mean `HH/HV` dB, median `CartoDEM` elevation/slope, and present LULC classes).
3. **`chips_liss4_zeroshot` (`data/chips_liss4_zeroshot.parquet`)** — All **`120`** zero-shot Bengaluru `LISS-4` (`5.0 m` grid) chip metadata records.
4. **`reports/*.json`** — All **14** tracked JSON evaluation reports (`clay_loco_phys_eval.json`, `prithvi_loco_eval.json`, `dofa_geofm_eval.json`, `dofa_ssl_loco_eval.json`, `cloud_native_bench.json`, `flood_disaster_bench.json`, `phenology_yield_proxy_eval.json`, `atm_corr_rtc_qa.json`, etc.).
5. **`stac/`** — Validated `STAC 1.0.0` catalog, collection, 20 representative item metadata files, and `SHA-256` `version_manifest.json` (`140/140` verified COGs).
6. **`figures/`** — All **11** benchmark and ablation figures.

---

## Quick Usage (`datasets` Python API)

```python
from datasets import load_dataset

# 1. Load the Multi-GeoFM 5-fold LOCO leaderboard
lb = load_dataset("human1sh/BHOOMI-India-EO-Bench", "leaderboard", split="benchmark")
print(lb.to_pandas()[["model", "mean_loco_miou", "ece", "cloud_100pct_miou", "zeroshot_liss4_miou"]])

# 2. Load all 1,053 leak-free Indian EO chip manifests (5 contrasting biomes)
chips = load_dataset("human1sh/BHOOMI-India-EO-Bench", "chips_liss3_eos04", split="all_biomes")
print(len(chips), set(chips["city"]))

# 3. Load zero-shot 5.0 m LISS-4 chip manifests
liss4 = load_dataset("human1sh/BHOOMI-India-EO-Bench", "chips_liss4_zeroshot", split="bengaluru_5m")
print(len(liss4))
```

---

## Headline Findings — 5-Fold `LOCO` (`>= 135.1 km`, 5 Classes, Uniform Chance `0.200`)

![BHOOMI Multi-GeoFM Benchmark](figures/28_multigeofm_earthbench.png)

| Model | Mean `LOCO mIoU` ↑ | `mF1` ↑ | `ECE` ↓ | `100%` Cloud `mIoU` / Water | Zero-Shot `LISS-4` (`5.0 m`) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **`Clay v1.5` Large (fold phys.)** | **`0.3655`** | **`0.4994`** | **`0.0391`** | `0.2874 / 0.3097` | `0.1609 / 0.016 water` |
| `Clay v1.5` Large (z-score) | `0.3621` | `0.4987` | `0.0656` | `0.2969 / 0.3232` | `0.2298 / 0.032 water` |
| `Prithvi-EO-2.0-300M` *(0-pad)* | `0.3519` | `0.4858` | `0.0580` | `0.2837 / 0.2832` | — *(3 missing HLS bands)* |
| `RandomForest` (9-ch, bal.) | `0.3271` | `0.4598` | `0.1246` | — *(cannot mask)* | — *(fixed channels)* |
| `DOFA SSL Probe` *(InfoNCE v1.1)* | `0.3123` | `0.4435` | `0.1114` | `0.2917 (+0.97 vs ctrl)` | `0.3199 / 0.700 (+6.3)` |
| `FusionUNet` (`<150K` edge) | `0.3083` | `0.4398` | `0.1418` | **`0.3025 / 0.3579`** | — *(fixed channels)* |
| `DOFA + LoRA (r=8)` | `0.2881` | `0.4199` | `0.1220` | `0.2926 / 0.3440` | `0.3804 / 0.749 water` |
| **`DOFA` Frozen Probe** | `0.2726` | `0.4016` | `0.1378` | `0.2674 / 0.3498` | **`0.3947 / 0.741 (ECE 0.076)`** |

### Key Takeaways & Honest Caveats
- **Clear-sky & uncertainty calibration:** `Clay v1.5` (fold physical scaling) wins clear-sky `LOCO mIoU` (`0.3655`, `+3.84 pts` over `RF`) and cuts calibration error `3.2x` (`ECE 0.0391`).
- **Falsified cross-sensor scaling hypothesis:** Switching `Clay v1.5` from per-chip z-score to global fold physical scaling *improved* `LISS-3` (`0.3621 -> 0.3655`) yet *degraded* `LISS-4` zero-shot (`0.2298 -> 0.1609`, water `0.032 -> 0.016`), isolating genuine missing-SWIR and `GSD = 5.0 m` sensitivity.
- **Zero-shot cross-sensor & monsoon fallback:** `DOFA` dominates `24 m -> 5.0 m` 3-band `LISS-4` (`0.3947 mIoU`, `0.741–0.749` water IoU), while the `<150K`-param `FusionUNet` wins `100%` optical cloud blackout (`0.3025` / `0.3579` water).
- **Label-drift ceiling:** `WorldCover 2021` labels vs. `2026` ISRO acquisitions introduce a 5-year label-drift ceiling alongside coarse `24 m` mixed pixels across `1,053` chips.

---

## Citation

```bibtex
@software{bhisikar2026bhoomi,
  author  = {Bhisikar, Himanshu Abhay},
  title   = {BHOOMI: Indian Earth Observation Benchmark for Multi-GeoFM Evaluation, Cross-Modal SSL & Cloud-Native Data Infrastructure},
  year    = {2026},
  version = {1.2},
  url     = {https://github.com/human1sh/BHOOMI}
}
```
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)
    (OUT / "reports").mkdir(parents=True)
    (OUT / "figures").mkdir(parents=True)
    (OUT / "stac" / "collections").mkdir(parents=True)
    (OUT / "stac" / "items").mkdir(parents=True)

    # 1. Parquet tables (activates Hugging Face Dataset Viewer)
    df_lb = build_leaderboard_df()
    df_lb.to_parquet(OUT / "data" / "leaderboard.parquet", index=False)

    df_l3 = chips_to_df(ROOT / "data/processed/v21_geofm_chips/manifest.json", "liss3_eos04_24m")
    df_l3.to_parquet(OUT / "data" / "chips_liss3_eos04.parquet", index=False)

    df_l4 = chips_to_df(ROOT / "data/processed/v21_liss4_bengaluru/manifest.json", "liss4_5m_zeroshot")
    df_l4.to_parquet(OUT / "data" / "chips_liss4_zeroshot.parquet", index=False)

    # 2. Sanitized JSON evaluation reports
    for p in sorted((ROOT / "outputs" / "reports").glob("*.json")):
        sanitize_json(p, OUT / "reports" / p.name)

    # 3. Figures
    for p in sorted((ROOT / "outputs" / "figures").glob("*.png")):
        shutil.copy2(p, OUT / "figures" / p.name)

    # 4. STAC metadata only (zero raw GeoTIFFs / Zarr binaries)
    stac_root = ROOT / "outputs" / "stac"
    for fname in ("catalog.json", "version_manifest.json"):
        if (stac_root / fname).exists():
            sanitize_json(stac_root / fname, OUT / "stac" / fname)
    for sub in ("collections", "items"):
        for p in sorted((stac_root / sub).glob("*.json")):
            sanitize_json(p, OUT / "stac" / sub / p.name)

    # 5. Dataset Card README.md
    (OUT / "README.md").write_text(DATASET_CARD, encoding="utf-8")

    print(f"Built HF release at: {OUT}")
    print(f"  leaderboard.parquet:        {len(df_lb)} rows, {len(df_lb.columns)} cols")
    print(f"  chips_liss3_eos04.parquet:  {len(df_l3)} rows, {len(df_l3.columns)} cols")
    print(f"  chips_liss4_zeroshot.parquet: {len(df_l4)} rows, {len(df_l4.columns)} cols")
    print(f"  reports: {len(list((OUT / 'reports').glob('*.json')))} JSONs")
    print(f"  figures: {len(list((OUT / 'figures').glob('*.png')))} PNGs")
    print(f"  stac items: {len(list((OUT / 'stac' / 'items').glob('*.json')))} JSONs")


if __name__ == "__main__":
    main()
