# Preprint Outline — IGARSS 2027 / arXiv (`cs.CV` + `eess.IV`)

**Working Title:** *Sovereign Multi-Sensor Geospatial Foundation Models over India: Zero-Shot Cross-Resolution Transfer, Monsoon Cloud Continuity, and Honest Classical Baselines on Free ISRO Data*

**Target Length:** 4 pages (IEEE IGARSS conference format) + Supplementary Material (or 6–8 page arXiv preprint).

---

## 1. Abstract (~150 words)
- **Gap:** Global GeoFM benchmarks disproportionately evaluate on Sentinel-1/2 over Europe/North America, leaving sovereign free Indian Earth Observation archives (`ResourceSat-2A LISS-3`/`LISS-4`, `EOS-04` C-band SAR, `CartoDEM`) under-tested under strict geographic separation and monsoon optical blackouts.
- **Contribution:** We release **BHOOMI**, a leak-free, cloud-native (`STAC 1.0.0`, `COG`, `Zarr v3`) 5-biome Indian benchmark (`1,053` co-registered `24 m` multi-sensor chips + `120` `5.0 m` 3-band `LISS-4` chips) and benchmark pure-PyTorch `DOFA + LoRA` against an edge `FusionUNet` and tabular `RandomForest` under 5-fold Leave-One-City-Out (`LOCO`, `min_intercity_km = 135.1 km`).
- **Headline findings:** (i) Zero-shot cross-sensor `24 m → 5.0 m` 3-band `LISS-4` transfer (`DOFA Probe mIoU 0.3947`, `ECE 0.0764`; `DOFA + LoRA 0.3804`, water `IoU 0.749`) where fixed-channel models cannot execute; (ii) `100%` optical cloud-blackout continuity (`0.293–0.302` LULC `mIoU`, `0.344–0.358` occluded water `IoU`); (iii) honest tabular dominance on clear-sky `24 m` optical bands (`RF 0.3271` vs `FusionUNet 0.3083` vs `DOFA + LoRA 0.2881`).

## 2. Introduction
- Motivation: Free sovereign Indian EO archives (NRSC Bhoonidhi) for MGNREGA / Mission Amrit Sarovar, crop/water monitoring, and cloud-resilient monsoon analytics.
- Contributions (4 crisp bullets):
  1. Leak-free 5-biome free ISRO dataset with sensor-physics QA (`K_dB = 67.14`, DEM coastal-void masking, EGM96 ellipsoidal terrain retention, corner-reflector rejection).
  2. Portable `STAC 1.0.0` + `COG` + `Zarr v3` packaging with lazy `Xarray`/`Dask` loader and zero-error parity verification.
  3. Rigorous 5-fold `LOCO` evaluation with bootstrap 95% CIs, pre/post temperature-scaled `ECE`/Brier calibration, and honest classical vs. GeoFM ablations.
  4. Training-free bi-temporal `SpotDiff`-style feature-difference change detection and positional-bias-stripped `int8` patch retrieval (`Lens`-style).

## 3. Dataset & Sensor-Physics QA (`Table 1` ← `outputs/reports/vistar_v21_dataset_qa.json`)
- **Cities (5 contrasting agro-climatic zones):** Anantapur (`220`), Bengaluru (`189`), Jaipur (`336`), Patna (`169`), Vizianagaram (`139`) + zero-shot Bengaluru `LISS-4` (`120`, `5.0 m`, 3-band `RAF09FEB2025`, `0.03%` cloud).
- **Sensors & Physical Metadata:** `LISS-3` (`0.555, 0.650, 0.815, 1.625 µm`), `EOS-04 MRS` (`5.405 GHz` C-band, `HH/HV` dB, DOFA token `3.75`), `CartoDEM` (`30 m` elev + slope), `ESA WorldCover 2021` (`10 m` → 5 macro-classes).
- **Leakage Protocol:** Non-overlapping `224×224` UTM chips, `3×3` intra-city spatial blocks, nested `10% ⊆ 50% ⊆ 100%` subsets, 8 automated leakage assertions (`leakage_verified = true`, `min_intercity_km = 135.1 km`).
- **Cloud-Native Layer:** `export_stac_cog.py` + `stac_loader.py`, verified `max_abs_err = 0.0` across 20 representative chips (`140/140` valid COGs, `lazy_dask_verified = true`).

## 4. Methods
- Pure-PyTorch `DOFASegmenter` (`DOFA_ViT_base_e100.pth` key parity, multi-layer ViT taps `[2, 5, 8, 11]`, LoRA `r=8, α=16` on `qkv`/`proj`, learned sigmoid-gated `CartoDEM` fusion, `3.1%–3.5%` trainable params).
- `v2.2` training protocol: `BalancedCEDiceLoss`, train-fold-only z-score normalization, symmetric modality dropout, dynamic 2/4/6-ch wavelength training, D4 + multi-scale crop augmentation, FP16 AMP.
- Baselines: `RandomForest` (9-ch, `balanced_subsample`) and `<150K`-param edge `FusionUNet` (9-ch).
- Downstream zero-shot extensions: multi-scale sliding-window cosine feature-diff CD (`change_detect.py`) and SVD-debiased `int8` patch retrieval (`patch_retrieval.py`).

## 5. Experiments & Results
| Artifact | Paper Element | Key Numbers to Report |
| :--- | :--- | :--- |
| `outputs/reports/dofa_geofm_eval.json` + `prithvi_loco_eval.json` + `clay_loco_eval.json` | **Table 2 & Fig. 6 (`28_multigeofm_earthbench.png`):** 5-fold `LOCO` across 3 GeoFMs + classical/edge | **`Clay v1.5 0.3621 (ECE 0.0656)`**, **`Prithvi-EO-2.0 0.3519 (ECE 0.0580)`**, `RF 0.3271`, `FusionUNet 0.3083 (cloud #1: 0.3025 / 0.3579)`, `DOFA+LoRA 0.2881`, `DOFA Probe 0.2726 (LISS-4 #1: 0.3947 / 0.741 water vs Clay 0.2298 / 0.032)` |
| `outputs/figures/22_dofa_loco_lulc.png` | **Figure 1:** Per-city `LOCO` mIoU (95% CI) & ECE | Bengaluru water collapse in `RF` (`0.071`) vs neural (`0.348–0.426`) |
| `outputs/figures/23_dofa_cloud_and_label_ablation.png` | **Figure 2:** Label efficiency & 0–100% cloud sweep | `100%` blackout water IoU `0.344–0.358`; `liss3_only` `0.0535 → 0.2694` via symmetric dropout |
| `outputs/figures/24_dofa_qualitative_and_liss4.png` | **Figure 3:** Clear vs. cloud & `5.0 m` `LISS-4` zero-shot | `DOFA Probe 0.3947 (ECE 0.0764)`, `DOFA+LoRA 0.3804 (water 0.749)` |
| `outputs/reports/dofa_geofm_eval.json` | **Table 3:** Modality ablation (`DOFA+LoRA`) | `liss3 0.2694`, `eos04 0.2636`, `liss3+eos04 0.2625`, `+CartoDEM 0.2881` |
| `outputs/reports/cloud_native_bench.json` | **Table 4 / Fig. 4:** Storage Pareto benchmark | `NPZ 110.2 chips/s (9.1 MB)` vs `Zarr v3 16.9 ms/chunk (10.7 MB)` vs `STAC+COG+Dask 54.3 ms (12.6 MB)`, `max_abs_err=0.0` |
| `outputs/reports/patch_retrieval_eval.json` + `patch_retrieval_dofa_eval.json` | **Table 5 / Fig. 5:** Cross-city `int8` retrieval (`1,053` chips) | Physical `R@1 75.7% / R@5 92.7% / Water R@5 81.7%` (`3.78×`, `0.23 ms`) vs **pretrained `DOFA ViT-Base` `R@1 57.3% / R@5 85.1% / Water R@5 85.0%` (`3.98×`, `4.3 ms`)** |
| `outputs/reports/bitemporal_dofa_cd_report.json` | **Fig. 6:** Radiometric-normalized `t₁ → t₂` CD check | `p5–p95` gain/offset cuts cross-orbit `|ΔNDVI|` `3×` (`0.149 → 0.050`), identity max `5e-8` |

## 6. Discussion, Honest Limitations & Future Work
- Why tabular `RF` stays competitive on clear-sky `24 m` optical (`1,053` chips, pixel-aligned WorldCover labels).
- Label shift (`WorldCover 2021` vs. `2026` imagery) and inverse-frequency class-weight trade-off on arid Anantapur.
- **Pre-submission optional additions:** (1) `Prithvi-EO-2.0` row on Colab T4, (2) pretrained `DOFA_ViT_base_e100.pth` pre- vs. post-monsoon bi-temporal CD benchmark pair, (3) 1,053-chip `DOFA` embedding index release for `Lens`-style retrieval.
