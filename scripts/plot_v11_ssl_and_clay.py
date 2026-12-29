#!/usr/bin/env python3
"""Generate BHOOMI v1.1 3-panel hero figure:
  (A) Clay v1.5 normalization ablation (per-chip z-score vs. leak-free physical scaling)
  (B) DOFA SAR-optical InfoNCE SSL unseen-city cross-modal retrieval (O2S R@1, R@5, S2O R@5)
  (C) DOFA controlled 3-way downstream comparison (clear mIoU, 100%-cloud, LISS-4 water)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
OUT_PNG = ROOT / "outputs" / "figures" / "29_v11_clay_norm_and_dofa_ssl.png"


def main() -> int:
    clay_z = json.loads((REPORTS / "clay_loco_eval.json").read_text(encoding="utf-8"))
    clay_p = json.loads((REPORTS / "clay_loco_phys_eval.json").read_text(encoding="utf-8"))
    ssl = json.loads((REPORTS / "dofa_ssl_loco_eval.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9",
        "grid.color": "#21262d",
        "font.size": 10.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=180)
    fig.suptitle(
        "BHOOMI v1.1 — Clay v1.5 Physical Scaling Ablation & Leak-Free DOFA SAR–Optical InfoNCE SSL (5-Fold LOCO ≥ 135 km)",
        fontsize=13, fontweight="bold", y=0.98, color="#f4f2ec",
    )

    # Panel A: Clay v1.5 per-chip z-score vs bengaluru_fold_physical
    ax = axes[0]
    labels_a = ["Clear\nmIoU ↑", "Clear\nECE ↓", "100% Cloud\nmIoU ↑", "LISS-4\nmIoU ↑", "LISS-4\nWater ↑"]
    cz_s = clay_z["summary"]
    cp_s = clay_p["summary"]
    vals_z = [
        cz_s["miou_mean"],
        cz_s["ece_pre_mean"],
        cz_s["cloud_100_lulc_miou_mean"],
        cz_s["liss4_zeroshot_miou"],
        cz_s["liss4_zeroshot_water_iou"],
    ]
    vals_p = [
        cp_s["miou_mean"],
        cp_s["ece_pre_mean"],
        cp_s["cloud_100_lulc_miou_mean"],
        cp_s["liss4_zeroshot_miou"],
        cp_s["liss4_zeroshot_water_iou"],
    ]
    x = np.arange(len(labels_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, vals_z, w, color="#6e7681", label="Per-chip z-score (v1.0)")
    b2 = ax.bar(x + w / 2, vals_p, w, color="#d4953a", label="Fold physical scale (v1.1)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.010, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.set_ylim(0, 0.45)
    ax.grid(axis="y", alpha=0.55)
    ax.set_title("A. Clay v1.5 Scaling: #1 ECE, Not LISS-4 Fix", fontsize=11, fontweight="bold", color="#f5c36a", pad=10)
    ax.legend(loc="upper right", fontsize=8.3, facecolor="#0d1117", edgecolor="#30363d")

    # Panel B: Unseen-city cross-modal retrieval (Pre vs Post SSL InfoNCE)
    ax = axes[1]
    fold_order = ["test_anantapur", "test_bengaluru", "test_jaipur", "test_patna", "test_vizianagaram"]
    short_f = ["Anant.", "Beng.", "Jaipur", "Patna", "Vizian."]
    pre_r5 = [ssl["folds"][f]["retrieval_pre"]["o2s_r5"] for f in fold_order]
    post_r5 = [ssl["folds"][f]["retrieval_post"]["o2s_r5"] for f in fold_order]
    pre_s2o = [ssl["folds"][f]["retrieval_pre"]["s2o_r5"] for f in fold_order]
    post_s2o = [ssl["folds"][f]["retrieval_post"]["s2o_r5"] for f in fold_order]
    x = np.arange(len(fold_order))
    b1 = ax.bar(x - w / 2, pre_r5, w, color="#484f58", label="Pre-SSL O2S R@5")
    b2 = ax.bar(x + w / 2, post_r5, w, color="#7dd3fc", label="Post-SSL O2S R@5 (2.22×)")
    ax.plot(x, post_s2o, "o-", color="#4ade80", linewidth=1.8, markersize=5.5, label="Post-SSL S2O R@5 (3.76×)")
    ax.plot(x, pre_s2o, "o--", color="#8b949e", linewidth=1.1, markersize=4.0, label="Pre-SSL S2O R@5")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h - 0.010, f"{h:.2f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0d1117")
    ax.set_xticks(x)
    ax.set_xticklabels(short_f, fontsize=9.5)
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("Unseen-city Recall@5")
    ax.grid(axis="y", alpha=0.55)
    ax.set_title("B. Unseen-City SAR↔Optical Retrieval (5/5 ↑)", fontsize=11, fontweight="bold", color="#7dd3fc", pad=10)
    ax.legend(loc="upper left", fontsize=7.8, facecolor="#0d1117", edgecolor="#30363d")

    # Panel C: Controlled 3-way DOFA downstream comparison
    ax = axes[2]
    m_keys = ["dofa_frozen_probe", "dofa_ssl_probe", "dofa_ssl_lora"]
    m_names = ["Frozen\nProbe", "SSL Probe\n(LoRA frz.)", "SSL+LoRA\n(unfrz.)"]
    m_d = ssl["summary"]["models"]
    clear_v = [m_d[k]["miou_mean"] for k in m_keys]
    cloud_v = [m_d[k]["cloud_100_miou_mean"] for k in m_keys]
    l4w_v = [m_d[k]["liss4_zeroshot_water_iou"] for k in m_keys]
    x = np.arange(len(m_keys))
    w3 = 0.25
    c1 = ax.bar(x - w3, clear_v, w3, color="#f5c36a", label="Clear LOCO mIoU")
    c2 = ax.bar(x, cloud_v, w3, color="#7dd3fc", label="100% Cloud mIoU")
    c3 = ax.bar(x + w3, l4w_v, w3, color="#4ade80", label="LISS-4 Water IoU")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, fontsize=9.2)
    ax.set_ylim(0, 0.84)
    ax.grid(axis="y", alpha=0.55)
    ax.set_title("C. DOFA SSL Downstream Tradeoff", fontsize=11, fontweight="bold", color="#4ade80", pad=10)
    ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180, facecolor=fig.get_facecolor())
    print(f"Saved {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
