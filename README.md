# BHOOMI v1.0 — Indian EO Benchmark for Multi-GeoFM Evaluation & Cloud-Native Data Infrastructure

[![CI](https://github.com/human1sh/BHOOMI/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/BHOOMI/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![STAC 1.0.0](https://img.shields.io/badge/STAC-1.0.0%20%2B%20COG%20%2B%20Zarr-023e8a.svg)](outputs/stac/catalog.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**BHOOMI** is a pure, zero-Cartosat-imagery **Indian EO benchmark & cloud-native data infrastructure** built on free ISRO archives across **5 contrasting Indian biomes** (`ResourceSat-2A LISS-3` 24 m + `LISS-4` on a `5.0 m` UTM product grid / `~5.8 m` native GSD + `EOS-04 MRS` 18 m C-band SAR + `CartoDEM` 30 m aligned to `ESA WorldCover 2021`). It evaluates **third-party open-weights GeoFMs** (`Clay v1.5`, `Prithvi-EO-2.0-300M`, `DOFA+LoRA`) under strict **5-fold Leave-One-City-Out (`LOCO ≥ 135.1 km`)** splits, alongside a validated **`STAC 1.0.0` + `COG` + `Zarr v3` + lazy `Xarray`/`Dask`** layer, radiometrically normalized bi-temporal change detection (*SpotDiff*-style), and `int8` cross-city patch retrieval (*Lens*-style). *Note: “sovereign” refers to the free ISRO data and benchmark infrastructure, not model provenance. Self-supervised pretraining (`MAE`/`DINO`) and VLM evaluation are **not** part of `v1.0`.*

- **Preprint Outline:** [docs/PAPER_OUTLINE_IGARSS.md](docs/PAPER_OUTLINE_IGARSS.md) (`arXiv` / `IGARSS 2027`)
- **Colab T4 Flagship Notebook:** [notebooks/bhoomi_v1_flagship_colab_t4.ipynb](notebooks/bhoomi_v1_flagship_colab_t4.ipynb) *(pretrained `DOFA` retrieval + seasonal CD + optional `Prithvi-EO-2.0` row)*

---

## 1. Leak-Free 5-Biome Indian Dataset & Sensor-Physics QA

Non-overlapping `224×224` UTM chips with `3×3` intra-city spatial blocks, nested `10% ⊆ 50% ⊆ 100%` subsets, and 8 automated leakage assertions (`min_intercity_km = 135.1 km`, `leakage_verified = true`). Source: [outputs/reports/vistar_v21_dataset_qa.json](outputs/reports/vistar_v21_dataset_qa.json).

| Biome / City (CRS) | Chips | Tree | Shrub/Barren | Cropland | Built-Up | Water/Wetland |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Anantapur** (`EPSG:32644`, semi-arid Deccan) | `220` | `4.7%` | `30.6%` | `60.9%` | `2.1%` | `1.7%` |
| **Bengaluru** (`EPSG:32643`, Southern metro) | `189` | `31.7%` | `35.4%` | `27.6%` | `4.6%` | `0.7%` |
| **Jaipur** (`EPSG:32643`, arid Rajasthan) | `336` | `2.0%` | `21.1%` | `71.4%` | `4.7%` | `0.8%` |
| **Patna** (`EPSG:32645`, Indo-Gangetic plain) | `169` | `9.3%` | `3.9%` | `78.3%` | `4.4%` | `4.1%` |
| **Vizianagaram** (`EPSG:32644`, humid coastal) | `139` | `34.2%` | `10.4%` | `51.6%` | `2.4%` | `1.4%` |
| **Bengaluru `LISS-4`** (`5.0 m` grid, `~5.8 m` native, 3-band zero-shot) | `120` | `21.7%` | `37.8%` | `36.7%` | `2.5%` | `1.3%` |

**QA catches:** fixed physical DN scaling + train-fold-only z-scoring; `EOS-04` `K_dB = 67.14` (`14` saturated corner-reflector chips rejected); `CartoDEM` coastal voids masked (`-498 m` Vizianagaram) while preserving Patna's `-12 m` EGM96 terrain; `LISS-4` cloud-screened to `RAF09FEB2025` (`0.03%` cloud); Anantapur MNDWI cloud-as-water false positives caught during retrieval audit (fixed by evaluating against WorldCover water labels).

---

## 2. Verified 5-Fold `LOCO` Multi-GeoFM Benchmark ("Mini India Earth-Bench")

Same strict 5-fold `LOCO ≥ 135 km` splits, `BalancedCEDiceLoss`, gated `CartoDEM` fusion, and `100%` monsoon cloud-blackout sweep across classical, edge, and **3 GeoFMs** ([dofa_geofm_eval.json](outputs/reports/dofa_geofm_eval.json), [prithvi_loco_eval.json](outputs/reports/prithvi_loco_eval.json), [clay_loco_eval.json](outputs/reports/clay_loco_eval.json)):

| Model | Anantapur | Bengaluru | Jaipur | Patna | Vizianagaram | **Mean `mIoU`↑** | **Mean `mF1`↑** | **`ECE`↓** | `100%` Cloud `mIoU` / Water |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RandomForest` (9-ch, bal.) | `0.2550` | `0.3263` | `0.2877` | `0.3808` | `0.3856` | `0.3271` | `0.4598` | `0.1246` | — *(cannot mask)* |
| `FusionUNet` (`<150K` edge) | `0.2390` | `0.3495` | `0.2403` | `0.3661` | `0.3466` | `0.3083` | `0.4398` | `0.1418` | **`0.3025` / `0.3579`** |
| `DOFA` Frozen Probe | `0.1916` | `0.3303` | `0.2458` | `0.2675` | `0.3281` | `0.2726` | `0.4016` | `0.1378` | `0.2674` / `0.3498` |
| `DOFA + LoRA r=8` | `0.2227` | `0.3384` | `0.2630` | `0.2907` | `0.3256` | `0.2881` | `0.4199` | `0.1220` | `0.2926` / `0.3440` |
| `Prithvi-EO-2.0-300M` *(0-pad†)* | `0.3488` | **`0.3516`** | **`0.3278`** | **`0.3849`** | `0.3464` | `0.3519` | `0.4858` | **`0.0580`** | `0.2837` / `0.2832` |
| **`Clay v1.5` Large** *(265/265)* | **`0.3802`** | `0.3403` | `0.3217` | `0.3789` | **`0.3894`** | **`0.3621`** | **`0.4987`** | `0.0656` | `0.2969` / `0.3232` |

![BHOOMI Mini India Earth-Bench — 3 GeoFMs vs Classical & Edge](outputs/figures/28_multigeofm_earthbench.png)

*†`Prithvi-EO-2.0-300M` (`293/294` keys loaded) zero-pads missing HLS `B02_Blue`/`B07_SWIR2`.* **Headline finding — every model wins a different regime:**
- **Clear-sky `24 m` accuracy:** **`Clay v1.5` Large `#1`** (`0.3621 mIoU / 0.4987 mF1`, **`+3.50 pts` vs `RF`**); **`Prithvi-EO-2.0` `#2`** (`0.3519`, **`+2.48 pts` vs `RF`**).
- **Uncertainty calibration:** **`Prithvi-EO-2.0` `#1`** (`ECE 0.0580`, **`2.1×` better** than `RF` `0.1246`), `Clay v1.5` `#2` (`0.0656`).
- **100% monsoon cloud blackout (`m_opt == 0`):** **`FusionUNet` `#1`** (`0.3025` / `0.3579` water IoU), **`Clay v1.5` `#2`** (`0.2969` / `0.3232`), **`DOFA + LoRA` `#3`** (`0.2926` / `0.3440`).
- **Zero-shot `24 m → 5.0 m` grid (`~5.8 m` native) 3-band `LISS-4` (no SWIR):** **`DOFA` dominates** (`DOFA Probe 0.3947 / water 0.741 / ECE 0.0764`; `DOFA + LoRA 0.3804 / water 0.749`) vs **`Clay v1.5` (`0.2298 / water 0.032 / ECE 0.1834`)** — fixed-channel `RF`/`FusionUNet` cannot run and `Prithvi` lacks 3 HLS bands.
- **Modality ablation (`DOFA + LoRA`):** `liss3_only 0.2694` · `eos04_only 0.2636` · `liss3_eos04 0.2625` · **`liss3_eos04_dem 0.2881`** (`+2.56 pts` from gated `CartoDEM`).

| 5-City LOCO mIoU & Calibration ECE | Label Efficiency & Monsoon Cloud Sweep |
| :---: | :---: |
| ![LOCO & ECE](outputs/figures/22_dofa_loco_lulc.png) | ![Cloud & Label Ablations](outputs/figures/23_dofa_cloud_and_label_ablation.png) |

![Qualitative 24 m Clear vs Cloud & 5 m LISS-4 Zero-Shot](outputs/figures/24_dofa_qualitative_and_liss4.png)

---

## 3. Cloud-Native EO Layer (`STAC 1.0.0` + `COG` + `Zarr v3` + `Xarray`/`Dask`)

Verified **`max_abs_err = 0.0`** parity across all 7 assets (`140/140` valid COGs, `lazy_dask_verified = true`, [stac_parity_report.json](outputs/reports/stac_parity_report.json)) and honest storage Pareto benchmark ([cloud_native_bench.json](outputs/reports/cloud_native_bench.json)):

| Format (20 chips, 7 assets) | Disk | Full Read | Single `112×112` Window | Best For |
| :--- | ---: | ---: | ---: | :--- |
| **`NPZ`** *(monolithic)* | `9.14 MB` | **`110.2 chips/s`** | `3.86 ms` *(full chip only)* | Local bulk training |
| **`Zarr v3`** *(chunked cube)* | `10.69 MB` | `14.7 chips/s` | **`16.88 ms`** *(chunked)* | Cloud/HPC ML slicing (`3.7×` faster than COG) |
| **`STAC 1.0 + COG + Dask`** | `12.57 MB` | `3.9 chips/s` | `54.26 ms` *(range-ready)* | Catalog discovery & HTTP range reads |

![Cloud-Native Storage Benchmark](outputs/figures/26_cloud_native_bench.png)

---

## 4. Cross-City Patch Retrieval (*Lens*-Style) & Bi-Temporal Change Detection (*SpotDiff*-Style)

- **Cross-City `int8` Patch Retrieval (`1,053` chips, exclude-city):**
  - **Pretrained `DOFA ViT-Base` (`768-D`, `3.98×` smaller)** ([patch_retrieval_dofa_eval.json](outputs/reports/patch_retrieval_dofa_eval.json)): `R@1 = 57.3%`, `R@5 = 85.1%`, **WorldCover water `R@5 = 85.0%`** (`60` queries, #1 water retrieval!) at `4.3 ms/query` CPU (`strip_k=1`: `57.1% / 84.6% / 71.7%`).
  - **Physical 68-D `spectral_sar_dem` (`3.78×` smaller)** ([patch_retrieval_eval.json](outputs/reports/patch_retrieval_eval.json)): **`R@1 = 75.7%`**, **`R@5 = 92.7%`**, water `R@5 = 81.7%` (`85.0%` w/ `strip_k=1`) at **`0.23 ms/query` CPU** — beating zero-shot `DOFA` on broad land-cover retrieval while `DOFA` wins minority water!
- **Bi-Temporal `SpotDiff` Change Detection** ([bitemporal_dofa_cd_report.json](outputs/reports/bitemporal_dofa_cd_report.json)): Cross-orbit Vizianagaram `LISS-3` (`2026-12-09` p104 → `2026-12-14` p105, `EPSG:32644↔32645`, `99.6%` valid) with robust `p5–p95` linear radiometric normalization cuts cross-pass `|ΔNDVI|` **`3×` (`0.149 → 0.050`)**, `|ΔMNDWI|` **`0.175 → 0.134`**, and untrained-`tiny` `SpotDiff` diff **`15×` (`0.0044 → 0.0003`, identity max `5e-8`)**. *Pretrained `vit_base` seasonal pair runs via the Colab notebook.*

| Cross-City Patch Retrieval (Exclude-City, `1,053` Chips) | Radiometrically Normalized Bi-Temporal `LISS-3` Pair |
| :---: | :---: |
| ![Cross-City Patch Retrieval Grid](outputs/figures/27_patch_retrieval_grid.png) | ![Bi-Temporal SpotDiff CD](outputs/figures/25_bitemporal_dofa_cd.png) |

---

## 5. Limitations & Next Research Milestones

- **Scope (`v1.0`):** Multi-GeoFM *evaluation benchmark & cloud-native EO infrastructure* using third-party open-weights models (`Clay v1.5`, `Prithvi-EO-2.0-300M`, `DOFA ViT-Base`). Self-supervised pretraining (`MAE`/`DINO`) and VLM evaluation are **not** included in `v1.0`.
- **Cross-season & cross-sensor robustness:** Evaluate fixed physical scaling for `Clay v1.5` on 3-band `LISS-4` (currently `0.032` water IoU under per-chip z-scoring), and run `SpotDiff` on a pre- vs. post-monsoon `LISS-3 + EOS-04` pair with pretrained `DOFA_ViT_base`.
- **Self-supervised adaptation:** Test spatially controlled SSL adaptation under the same `LOCO ≥ 135.1 km` splits (zero inter-city leakage).
- **VLM semantic interpretation:** Evaluate any future vision-language interpretation separately from pixel-level segmentation metrics.

---

## 6. Quickstart & Repo Map

```text
C2_BHOOMI/
├── src/data/          # geofm_dataset.py, sar_opt_align.py, bhoonidhi.py, stac_loader.py
├── src/models/        # dofa_geofm.py, fusion_seg_net.py, change_detect.py, patch_retrieval.py
├── src/eval/          # geofm_metrics.py
├── scripts/           # export_stac_cog.py, bench_cloud_native.py, run_patch_retrieval.py, run_bitemporal_cd.py, ...
├── notebooks/         # bhoomi_v1_flagship_colab_t4.ipynb, vistar_v21_dofa_colab_t4.ipynb
├── tests/             # Offline CPU unit tests (zero raw satellite archives required)
├── docs/              # PAPER_OUTLINE_IGARSS.md
└── outputs/           # reports/*.json, figures/22..27_*.png, stac/catalog.json (COGs/Zarr gitignored)
```

```bash
pytest -q                                                                  # Offline CPU suite
python scripts/export_stac_cog.py --per-city 4 --export-zarr               # STAC/COG/Zarr export + parity check
python scripts/bench_cloud_native.py                                       # Disk/throughput/latency benchmark
python scripts/run_patch_retrieval.py --backend spectral_sar_dem           # 1,053-chip cross-city retrieval
python scripts/run_bitemporal_cd.py --crop-size 256 --dofa-preset tiny     # Bi-temporal SpotDiff check
```

Released under the [MIT License](LICENSE). Cite via [CITATION.cff](CITATION.cff).
