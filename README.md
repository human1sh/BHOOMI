# BHOOMI v1.2 — Indian EO Benchmark for Multi-GeoFM Evaluation, Cross-Modal SSL & Cloud-Native Data Infrastructure

[![CI](https://github.com/human1sh/BHOOMI/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/BHOOMI/actions/workflows/ci.yml)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BHOOMI--India--EO--Bench-ffd21e.svg)](https://huggingface.co/datasets/human1sh/BHOOMI-India-EO-Bench)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![STAC 1.0.0](https://img.shields.io/badge/STAC-1.0.0%20%2B%20COG%20%2B%20Zarr-023e8a.svg)](outputs/stac/catalog.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**BHOOMI** is a pure, zero-Cartosat-imagery **Indian EO benchmark & cloud-native data infrastructure** built on free ISRO archives across **5 contrasting Indian biomes** (`ResourceSat-2A LISS-3` 24 m + `LISS-4` on a `5.0 m` UTM product grid / `~5.8 m` native GSD + `EOS-04 MRS` 18 m C-band SAR + `CartoDEM` 30 m aligned to `ESA WorldCover 2021`). It evaluates **third-party open-weights GeoFMs** (`Clay v1.5`, `Prithvi-EO-2.0-300M`, `DOFA+LoRA`) under strict **5-fold Leave-One-City-Out (`LOCO ≥ 135.1 km`)** splits, includes a **leak-free `DOFA` SAR–optical contrastive InfoNCE SSL adaptation** experiment, a validated **`STAC 1.0.0` + `COG` + `Zarr v3` + lazy `Xarray`/`Dask`** layer, radiometrically normalized bi-temporal change detection (*SpotDiff*-style), and `int8` cross-city patch retrieval (*Lens*-style). *Note: “sovereign” refers to the free ISRO data and benchmark infrastructure, not model provenance. VLM evaluation is **not** part of `v1.1`.*

- **Hugging Face Benchmark Dataset:** [human1sh/BHOOMI-India-EO-Bench](https://huggingface.co/datasets/human1sh/BHOOMI-India-EO-Bench) *(Parquet leaderboard + 1,053 LISS-3/EOS-04 & 120 LISS-4 zero-shot chip manifests + STAC 1.0.0 catalog + verified reports, loadable via `datasets.load_dataset`)*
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

Same strict 5-fold `LOCO ≥ 135 km` splits across **5 imbalanced LULC classes** (`Tree`, `Shrub/Barren`, `Cropland`, `Built-Up`, `Water/Wetland`; uniform chance `0.200` with a 5-year `WorldCover 2021 → 2026` label-drift ceiling), `BalancedCEDiceLoss`, gated `CartoDEM` fusion, and `100%` monsoon cloud-blackout sweep across classical, edge, and **3 GeoFMs** ([dofa_geofm_eval.json](outputs/reports/dofa_geofm_eval.json), [prithvi_loco_eval.json](outputs/reports/prithvi_loco_eval.json), [clay_loco_eval.json](outputs/reports/clay_loco_eval.json)):

| Model | Anantapur | Bengaluru | Jaipur | Patna | Vizianagaram | **Mean `mIoU`↑** | **Mean `mF1`↑** | **`ECE`↓** | `100%` Cloud `mIoU` / Water |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RandomForest` (9-ch, bal.) | `0.2550` | `0.3263` | `0.2877` | `0.3808` | `0.3856` | `0.3271` | `0.4598` | `0.1246` | — *(cannot mask)* |
| `FusionUNet` (`<150K` edge) | `0.2390` | `0.3495` | `0.2403` | `0.3661` | `0.3466` | `0.3083` | `0.4398` | `0.1418` | **`0.3025` / `0.3579`** |
| `DOFA` Frozen Probe | `0.1916` | `0.3303` | `0.2458` | `0.2675` | `0.3281` | `0.2726` | `0.4016` | `0.1378` | `0.2674` / `0.3498` |
| `DOFA + LoRA r=8` | `0.2227` | `0.3384` | `0.2630` | `0.2907` | `0.3256` | `0.2881` | `0.4199` | `0.1220` | `0.2926` / `0.3440` |
| `Prithvi-EO-2.0-300M` *(0-pad†)* | `0.3488` | **`0.3516`** | **`0.3278`** | **`0.3849`** | `0.3464` | `0.3519` | `0.4858` | **`0.0580`** | `0.2837` / `0.2832` |
| `Clay v1.5` Large *(per-chip z)* | `0.3802` | `0.3403` | `0.3217` | `0.3789` | `0.3894` | `0.3621` | `0.4987` | `0.0656` | `0.2969` / `0.3232` |
| **`Clay v1.5` Large** *(fold phys.††)* | `0.3567` | `0.3401` | **`0.3332`** | **`0.3954`** | **`0.4021`** | **`0.3655`** | **`0.4994`** | **`0.0391`** | `0.2874` / `0.3097` |

![BHOOMI Mini India Earth-Bench — 3 GeoFMs vs Classical & Edge](outputs/figures/28_multigeofm_earthbench.png)

*†`Prithvi-EO-2.0-300M` (`293/294` keys loaded) zero-pads missing HLS `B02_Blue`/`B07_SWIR2`. ††`Clay v1.5` (`265/265` keys) with leak-free global physical scaling from `test_bengaluru`'s 4 training cities ([clay_loco_phys_eval.json](outputs/reports/clay_loco_phys_eval.json)).* **Headline finding — every model wins a different regime:**
- **Clear-sky `24 m` accuracy:** **`Clay v1.5` (fold phys.) `#1`** (`0.3655 mIoU / 0.4994 mF1`, `pixel_acc 0.6863`, **`+3.84 pts` vs `RF`**); `Clay` z-score `#2` (`0.3621`); `Prithvi-EO-2.0` `#3` (`0.3519`).
- **Uncertainty calibration:** **`Clay v1.5` (fold phys.) `#1`** (`ECE 0.0391`, **`3.2×` better** than `RF` `0.1246`, beating `Prithvi`'s `0.0580` by 33%!), `test_anantapur` hits **`ECE 0.0096`**.
- **100% monsoon cloud blackout (`m_opt == 0`):** **`FusionUNet` `#1`** (`0.3025` / `0.3579` water IoU), `Clay v1.5` z-score `#2` (`0.2969` / `0.3232`), `DOFA + LoRA` `#3` (`0.2926` / `0.3440`).
- **Zero-shot `24 m → 5.0 m` grid (`~5.8 m` native) 3-band `LISS-4` (no SWIR):** **`DOFA` dominates** (`DOFA Probe 0.3947 / water 0.741 / ECE 0.0764`; `DOFA + LoRA 0.3804 / water 0.749`). **Falsified hypothesis on `Clay`:** switching `Clay` from per-chip z-score (`0.2298 / water 0.032 / ECE 0.183`) to global fold physical scaling made `LISS-4` *worse* (`0.1609 / water 0.016 / ECE 0.285`), proving Clay's drop is genuine cross-sensor / missing-SWIR / `GSD=5.0` shift sensitivity rather than per-chip normalization.
- **Paired 5-fold statistical audit ([stat_significance_audit.json](outputs/reports/stat_significance_audit.json)):** `Clay v1.5` (fold phys.) significantly outperforms `DOFA+LoRA` (`+7.74 pts`, 5/5 folds, $p=0.025$) and `FusionUNet` calibration (`-0.103 ECE`, 5/5 folds, $p=0.025$), beats `RF` on 5/5 folds (`+3.85 pts`, 95% paired bootstrap CI `[+1.47, +7.30]`), and honestly notes that `Clay` vs. `Prithvi-EO-2.0` (`+1.36 pts`, 4/5 folds, $t=1.22, p=0.29$) sits within single-seed fold variance.
- **Modality ablation (`DOFA + LoRA`):** `liss3_only 0.2694` · `eos04_only 0.2636` · `liss3_eos04 0.2625` · **`liss3_eos04_dem 0.2881`** (`+2.56 pts` from gated `CartoDEM`).

| 5-City LOCO mIoU & Calibration ECE | Label Efficiency & Monsoon Cloud Sweep |
| :---: | :---: |
| ![LOCO & ECE](outputs/figures/22_dofa_loco_lulc.png) | ![Cloud & Label Ablations](outputs/figures/23_dofa_cloud_and_label_ablation.png) |

![Qualitative 24 m Clear vs Cloud & 5 m LISS-4 Zero-Shot](outputs/figures/24_dofa_qualitative_and_liss4.png)

---

## 2b. `v1.1` Leak-Free SAR–Optical Contrastive SSL Adaptation (`DOFA` InfoNCE)

Strictly per 5-fold `LOCO ≥ 135.1 km` split (zero test-city pixels and zero LULC labels during SSL), we adapted `DOFA` attention LoRA weights via symmetric CLIP/InfoNCE loss aligning unlabeled `LISS-3` (`4-band`) ↔ `EOS-04 MRS` (`2-band C-band SAR`) pairs (`12` SSL epochs, `16` FT epochs, `69.1 min` on T4; [dofa_ssl_loco_eval.json](outputs/reports/dofa_ssl_loco_eval.json)):

- **Unseen-city cross-modal retrieval (5/5 folds up):** `O2S R@1` **`0.022 → 0.087` (`3.98×`)** · `O2S R@5` **`0.085 → 0.189` (`2.22×`)** · `S2O R@5` **`0.054 → 0.202` (`3.76×`; Jaipur `8.3×`)**.
- **Controlled 3-way downstream comparison (identical splits, epochs & seed):**

| Variant | Clear `mIoU` | `mF1` | `ECE` (pre) | `100%` Cloud `mIoU` | `LISS-4` `mIoU` / Water |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dofa_frozen_probe` *(baseline)* | **`0.3222`** | **`0.4552`** | **`0.0738`** | `0.2820` | **`0.3273`** / `0.637` |
| `dofa_ssl_probe` *(SSL LoRA frozen)* | `0.3123` | `0.4435` | `0.1114` | **`0.2917` (`+0.97`)** | `0.3199` / **`0.700` (`+6.3`)** |
| `dofa_ssl_lora` *(SSL LoRA unfrozen)* | `0.2827` | `0.4097` | `0.1169` | `0.2299` | `0.3246` / `0.500` |

![BHOOMI v1.1 — Clay Scaling & DOFA SAR-Optical SSL](outputs/figures/29_v11_clay_norm_and_dofa_ssl.png)

*Honest tradeoff:* global chip-level InfoNCE strongly improves cross-modal alignment (`2.2–4.0×` retrieval), `100%`-cloud robustness (`+0.97 pts`, 4/5 folds up), and zero-shot `LISS-4` water IoU (`+6.3 pts`), while slightly softening dense clear-sky pixel boundaries (`-0.99 pts`) and increasing `ECE` (`0.074 → 0.111`). Unfreezing SSL LoRA at `5e-4` overfit Patna cloud (`0.122`).

---

## 3. Cloud-Native EO Layer (`STAC 1.0.0` + `COG` + `Zarr v3` + `Xarray`/`Dask`)

Verified **`max_abs_err = 0.0`** parity across all 7 assets (`140/140` valid COGs, `lazy_dask_verified = true`, [stac_parity_report.json](outputs/reports/stac_parity_report.json)) and honest storage Pareto benchmark ([cloud_native_bench.json](outputs/reports/cloud_native_bench.json)):

| Format (20 chips, 7 assets) | Disk | Full Read | Single `112×112` Window | Best For |
| :--- | ---: | ---: | ---: | :--- |
| **`NPZ`** *(monolithic)* | `9.14 MB` | **`213.7 chips/s`** | `1.86 ms` *(full chip only)* | Local bulk training |
| **`Zarr v3`** *(chunked cube)* | `10.69 MB` | `18.0 chips/s` | **`16.05 ms`** *(chunked)* | Cloud/HPC ML slicing (`2.5×` faster than COG) |
| **`STAC 1.0 + COG + Dask`** | `12.57 MB` | `4.5 chips/s` | `40.47 ms` *(range-ready)* | Catalog discovery & HTTP range reads |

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

## 4b. `v1.2` Cloud-Native Data Engineering (Local Benchmarks), Disaster/Yield Probes & RS Physics QA

Measured on the same real `1,053`-chip, `5`-fold `LOCO ≥ 135.1 km` ISRO archive (`pytest -q`: **41/41 passed** offline):

- **Cloud-Native `v1.2` ([cloud_native_bench.json](outputs/reports/cloud_native_bench.json)):** `Zarr v3` chunk sweep (`1×4×56×56` `258.4 ms` → **`1×4×224×224` `39.2 ms` full / `11.4 ms` `112×112` window**, `3.40 MB`; `4×4×112×112` **`32.8 ms` full**); local **`dask.distributed`** (2 workers) **`11.68 chips/s`**; sharded PyTorch **`STACShardIterableDataset`** **`12.11 chips/s`**; **SHA-256 dataset manifest** (`outputs/stac/version_manifest.json`, version `7b67a36a5546fa8d`, `140/140` assets verified).
- **Inundation / Disaster-Mapping Probe ([flood_disaster_bench.json](outputs/reports/flood_disaster_bench.json)):** *WorldCover class-5 water/wetland proxy + `100%` cloud blackout* — `MNDWI` drops `AUC 0.857 → 0.500` (`IoU 0.000`); `EOS-04` thresh holds **`IoU 0.196 / AUC 0.882`**; cloud-gated `multimodal_logreg` hits **`AUC 0.931`** clear / **`0.904`** (`EOS-04 + CartoDEM`) blackout.
- **All-Weather Cropland Vigor / Yield-Proxy Regression ([phenology_yield_proxy_eval.json](outputs/reports/phenology_yield_proxy_eval.json)):** *`1,021` cropland chips, strictly zero optical input (`EOS-04` RVI/HH/HV + `CartoDEM` → mean cropland NDVI proxy)* — **`sar_dem_ridge` `#1`** (`MAE 0.0470`, **`R² 0.6108`**, **`ρ = 0.8002`**), beating `HistGBR` (`R² 0.6022`, `ρ = 0.7840`) and `mean_baseline` (`R² -0.2635`).
- **Atmospheric Correction & SAR `γ⁰` RTC QA ([atm_corr_rtc_qa.json](outputs/reports/atm_corr_rtc_qa.json)):** `DOS1` lowers cross-biome Wasserstein-1 shift (`0.042 → 0.023` Anantapur, `0.031 → 0.016` Patna, `0.022 → 0.009` Vizianagaram) and improves `NDVI` Cohen's *d* in 4/5 biomes (whereas `p5–p95` helps Jaipur/Patna but drops Anantapur `0.29 → 0.13`). `CartoDEM 30 m` `γ⁰` RTC delta: flat Patna/Jaipur `0.003 dB` p95 vs. Anantapur `0.190` / Bengaluru `0.169` / Vizianagaram `0.154 dB` p95.
- **Optional GEE Exporter:** [scripts/fetch_gee_s1s2_cog.py](scripts/fetch_gee_s1s2_cog.py) (`--dry-run` verified; emits BHOOMI-compatible `STAC 1.0.0` schema for `S2_SR_HARMONIZED` + `SCL`, `S1_GRD`, and `GLO-30` DEM).

---

## 5. Limitations & Next Research Milestones

- **Scope (`v1.2`):** Multi-GeoFM *evaluation benchmark, leak-free SAR–optical contrastive SSL adaptation, & cloud-native EO infrastructure (benchmarked locally on 1,053 chips)* using third-party open-weights models (`Clay v1.5`, `Prithvi-EO-2.0-300M`, `DOFA ViT-Base`). **VLM evaluation** and dense patch-level SSL (`MAE`/`DINO`) are **not** included yet.
- **Causal `Clay v1.5` 2×2 `LISS-4` ablation (ready for Colab T4):** Run `scripts/run_clay_liss4_ablation.py` on Bengaluru to causally decompose `Clay`'s `LISS-4` drop into exact telescoping terms ($\Delta_{\text{SWIR}} + \Delta_{\text{sensor}} + \Delta_{\text{GSD}}$).
- **Cross-season `SpotDiff` pair:** Run `scripts/run_bitemporal_cd.py` on a real pre- vs. post-monsoon `LISS-3 + EOS-04` pair with pretrained `DOFA_ViT_base` (replacing the 5-day Dec revisit `tiny` check).
- **Dense SSL & LR warmup:** Replace global chip-pooled InfoNCE with patch-level/dense SAR–optical contrastive objectives and lower unfrozen LoRA LR to close the `-0.99 pt` clear-sky gap and stabilize `dofa_ssl_lora`.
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
python scripts/run_stat_audit.py                                           # Paired 5-fold LOCO significance & bootstrap CI audit
python scripts/export_stac_cog.py --per-city 4 --export-zarr               # STAC/COG/Zarr export + parity check
python scripts/bench_cloud_native.py                                       # Disk/throughput/latency benchmark
python scripts/run_patch_retrieval.py --backend spectral_sar_dem           # 1,053-chip cross-city retrieval
python scripts/run_bitemporal_cd.py --crop-size 256 --dofa-preset tiny     # Bi-temporal SpotDiff check
```

Released under the [MIT License](LICENSE). Cite via [CITATION.cff](CITATION.cff).
