#!/usr/bin/env python3
"""Render flagship 4-panel Mini India Earth-Bench figure strictly from tracked JSON reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
OUT_FIG = ROOT / "outputs" / "figures" / "28_multigeofm_earthbench.png"


def main() -> int:
    dofa = json.loads((REPORTS / "dofa_geofm_eval.json").read_text(encoding="utf-8"))
    prithvi = json.loads((REPORTS / "prithvi_loco_eval.json").read_text(encoding="utf-8"))
    clay = json.loads((REPORTS / "clay_loco_eval.json").read_text(encoding="utf-8"))

    labels = ["DOFA\nProbe", "DOFA\nLoRA", "FusionUNet\n(<150K)", "RandomForest\n(9-ch)", "Prithvi-EO\n2.0-300M", "Clay v1.5\nLarge"]
    colors = ["#8ecae6", "#219ebc", "#adb5bd", "#6c757d", "#fb8500", "#023e8a"]

    clear_miou = [
        dofa["loco_results"]["dofa_probe"]["summary"]["miou_mean"],
        dofa["loco_results"]["dofa_lora"]["summary"]["miou_mean"],
        dofa["loco_results"]["unet"]["summary"]["miou_mean"],
        dofa["loco_results"]["rf"]["summary"]["miou_mean"],
        prithvi["summary"]["miou_mean"],
        clay["summary"]["miou_mean"],
    ]
    ece_pre = [
        dofa["loco_results"]["dofa_probe"]["summary"]["ece_pre_mean"],
        dofa["loco_results"]["dofa_lora"]["summary"]["ece_pre_mean"],
        dofa["loco_results"]["unet"]["summary"]["ece_pre_mean"],
        dofa["loco_results"]["rf"]["summary"]["ece_pre_mean"],
        prithvi["summary"]["ece_pre_mean"],
        clay["summary"]["ece_pre_mean"],
    ]

    cloud_labels = ["DOFA\nProbe", "DOFA\nLoRA", "FusionUNet\n(<150K)", "Prithvi-EO\n2.0-300M", "Clay v1.5\nLarge"]
    cloud_colors = ["#8ecae6", "#219ebc", "#adb5bd", "#fb8500", "#023e8a"]
    cloud_water = [
        dofa["cloud_sweep"]["100%"]["dofa_probe"]["worldcover_water_occluded_iou_mean"],
        dofa["cloud_sweep"]["100%"]["dofa_lora"]["worldcover_water_occluded_iou_mean"],
        dofa["cloud_sweep"]["100%"]["unet"]["worldcover_water_occluded_iou_mean"],
        prithvi["summary"]["cloud_100_wc_water_iou_mean"],
        clay["summary"]["cloud_100_wc_water_iou_mean"],
    ]

    l4_labels = ["DOFA\nProbe", "DOFA\nLoRA", "Clay v1.5\nLarge"]
    l4_colors = ["#8ecae6", "#219ebc", "#023e8a"]
    l4_miou = [
        dofa["liss4_zeroshot"]["dofa_probe"]["miou"],
        dofa["liss4_zeroshot"]["dofa_lora"]["miou"],
        clay["liss4_zeroshot"]["miou"],
    ]
    l4_water = [
        dofa["liss4_zeroshot"]["dofa_probe"]["per_class"]["water_wetland"]["iou"],
        dofa["liss4_zeroshot"]["dofa_lora"]["per_class"]["water_wetland"]["iou"],
        clay["liss4_zeroshot"]["per_class"]["water_wetland"]["iou"],
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)

    # Panel A: Clear-sky 5-fold LOCO mIoU
    b0 = axes[0, 0].bar(labels, clear_miou, color=colors, width=0.62)
    axes[0, 0].set_title("A. 5-Fold LOCO Clear-Sky mIoU (1,053 chips, ≥135 km gap)", fontweight="bold")
    axes[0, 0].set_ylabel("Mean IoU (higher = better)")
    axes[0, 0].set_ylim(0, 0.44)
    axes[0, 0].grid(axis="y", alpha=0.25)
    for bar, v in zip(b0, clear_miou):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Calibration ECE
    b1 = axes[0, 1].bar(labels, ece_pre, color=colors, width=0.62)
    axes[0, 1].set_title("B. Uncertainty Calibration — ECE (lower = better)", fontweight="bold")
    axes[0, 1].set_ylabel("Expected Calibration Error")
    axes[0, 1].set_ylim(0, 0.18)
    axes[0, 1].grid(axis="y", alpha=0.25)
    for bar, v in zip(b1, ece_pre):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel C: 100% Monsoon Cloud Blackout Water IoU
    b2 = axes[1, 0].bar(cloud_labels, cloud_water, color=cloud_colors, width=0.58)
    axes[1, 0].set_title("C. 100% Monsoon Cloud Blackout — Occluded Water IoU", fontweight="bold")
    axes[1, 0].set_ylabel("WorldCover Water IoU (m_opt = 0)")
    axes[1, 0].set_ylim(0, 0.44)
    axes[1, 0].grid(axis="y", alpha=0.25)
    for bar, v in zip(b2, cloud_water):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel D: Zero-Shot 5.0 m 3-band LISS-4 (no SWIR)
    x = np.arange(len(l4_labels))
    w = 0.34
    r1 = axes[1, 1].bar(x - w / 2, l4_miou, width=w, color=l4_colors, edgecolor="#222", linewidth=0.5, label="LULC mIoU")
    r2 = axes[1, 1].bar(x + w / 2, l4_water, width=w, color=l4_colors, alpha=0.55, hatch="//", edgecolor="#222", linewidth=0.5, label="Water IoU")
    axes[1, 1].set_xticks(x, l4_labels)
    axes[1, 1].set_title("D. Zero-Shot 24 m → 5.0 m 3-Band LISS-4 (120 chips, No SWIR)", fontweight="bold")
    axes[1, 1].set_ylabel("IoU Score")
    axes[1, 1].set_ylim(0, 0.88)
    axes[1, 1].grid(axis="y", alpha=0.25)
    axes[1, 1].legend(loc="upper right", frameon=True)
    for bar, v in zip(r1, l4_miou):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, v in zip(r2, l4_water):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "BHOOMI v1.0 — Mini India Earth-Bench: Every Model Wins a Different Sensor-Physics Regime",
        fontsize=13.5,
        fontweight="bold",
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
