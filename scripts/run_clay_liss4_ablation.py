#!/usr/bin/env python3
"""Causal 2x2 Ablation for Clay v1.5 Zero-Shot LISS-4 Transfer on Bengaluru.

Following v1.1's falsification of the per-chip z-score hypothesis (where switching Clay v1.5
to leak-free fold physical scaling improved 24 m LISS-3 ECE to 0.0391 but lowered 5.0 m
3-band LISS-4 mIoU from 0.2298 -> 0.1609), this script causally decomposes the drop into
three telescoping physical factors on held-out Bengaluru chips using the SAME trained
test_bengaluru ClayGatedProbe (zero retraining between cells):

  Cell (1,1): LISS-3 4-band (G, R, NIR, SWIR) @ 24.0 m [189 Bengaluru chips]
  Cell (1,2): LISS-3 3-band (G, R, NIR; SWIR dropped) @ 24.0 m [189 chips] -> Delta_SWIR (exact same chips)
  Cell (2,1): LISS-4 3-band area-downsampled to 24.0 m (gsd=24.0) [120 chips] -> Delta_sensor_footprint (sensor + chip subset)
  Cell (2,2): LISS-4 3-band native 5.0 m (gsd=5.0) [120 chips] -> Delta_GSD (exact same chips)

Exact telescoping identity:
  Delta_total = mIoU(2,2) - mIoU(1,1) = Delta_SWIR + Delta_sensor_footprint + Delta_GSD.

Intended to run on a Colab T4 (~3-5 min) with `weights/clay/v1.5/clay-v1.5.ckpt`.
Pure tensor/decomposition helpers are offline unit-tested on CPU in `tests/test_stat_and_ablation.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_clay_loco import (  # noqa: E402
    LULC_CLASS_NAMES,
    NUM_CLASSES,
    ClayGatedProbe,
    _build_clay_meta,
    _compute_band_stats,
    _extract_clay_cache,
    _load_clay_encoder,
    _normalize_optical_chip,
    _pack_aux_and_targets,
)
from src.data.sar_opt_align import LISS3_WAVELENGTHS_UM, LISS4_WAVELENGTHS_UM  # noqa: E402
from src.eval.geofm_metrics import compute_ece_and_brier, compute_multiclass_metrics  # noqa: E402
from src.models.dofa_geofm import BalancedCEDiceLoss, compute_class_weights  # noqa: E402


def drop_swir_band(opt_4ch: np.ndarray) -> np.ndarray:
    """Drop SWIR channel (index 3) from 4-band LISS-3 (G, R, NIR, SWIR) -> 3-band (G, R, NIR)."""
    arr = np.asarray(opt_4ch, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Expected (C>=3, H, W) optical array, got {arr.shape}")
    return arr[:3].copy()


def downsample_liss4_to_24m(
    opt_3ch: np.ndarray,
    valid_mask: np.ndarray | None = None,
    src_gsd_m: float = 5.0,
    dst_gsd_m: float = 24.0,
) -> np.ndarray:
    """Area-average 5.0 m LISS-4 to 24.0 m effective MTF and project back onto chip pixel grid."""
    arr = np.asarray(opt_3ch, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got {arr.shape}")
    _, h, w = arr.shape
    factor = max(float(dst_gsd_m) / max(float(src_gsd_m), 1e-6), 1.0)
    low_h = max(1, int(round(h / factor)))
    low_w = max(1, int(round(w / factor)))

    t = torch.from_numpy(np.nan_to_num(arr, nan=0.0)).unsqueeze(0)
    coarse = F.interpolate(t, size=(low_h, low_w), mode="area")
    up = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)[0].numpy().astype(np.float32)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        up = np.where(vm[None, :, :], up, 0.0).astype(np.float32)
    return up


def build_2x2_decomposition(cell_metrics: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Compute exact telescoping causal attribution across the 4 Bengaluru ablation cells."""
    req = ("liss3_4b_24m", "liss3_3b_24m", "liss4_3b_24m", "liss4_3b_5m")
    for k in req:
        if k not in cell_metrics:
            raise KeyError(f"Missing required ablation cell: {k}")

    m11 = float(cell_metrics["liss3_4b_24m"]["miou"])
    m12 = float(cell_metrics["liss3_3b_24m"]["miou"])
    m21 = float(cell_metrics["liss4_3b_24m"]["miou"])
    m22 = float(cell_metrics["liss4_3b_5m"]["miou"])

    d_swir = m12 - m11
    d_sensor = m21 - m12
    d_gsd = m22 - m21
    d_total = m22 - m11
    return {
        "delta_swir_miou": round(d_swir, 6),
        "delta_sensor_and_footprint_miou": round(d_sensor, 6),
        "delta_gsd_24m_to_5m_miou": round(d_gsd, 6),
        "delta_total_miou": round(d_total, 6),
        "telescoping_residual": round((d_swir + d_sensor + d_gsd) - d_total, 9),
    }


@torch.no_grad()
def _extract_custom_clay_cache(
    encoder: torch.nn.Module,
    chips_meta: list[dict[str, Any]],
    npz_root: Path,
    wavelengths_um: list[float],
    gsd_m: float,
    device: str,
    pool_to: int,
    norm_mode: str,
    band_mean: np.ndarray | None,
    band_std: np.ndarray | None,
    drop_swir: bool = False,
    downsample_to_24m: bool = False,
    batch_size: int = 8,
) -> torch.Tensor:
    xs, times, lls = [], [], []
    for c in chips_meta:
        with np.load(npz_root / c["npz_path"]) as rec:
            vm = rec["valid_mask"] > 0
            opt = rec["opt_dn"].astype(np.float32)
            if drop_swir:
                opt = drop_swir_band(opt)
            if downsample_to_24m:
                opt = downsample_liss4_to_24m(opt, valid_mask=vm, src_gsd_m=5.0, dst_gsd_m=24.0)
            x = _normalize_optical_chip(opt, vm, norm_mode=norm_mode, band_mean=band_mean, band_std=band_std)
        lon, lat = c.get("centroid_wgs84", [77.5, 13.0])
        t4, ll4 = _build_clay_meta(float(lat), float(lon), gsd_m)
        xs.append(x)
        times.append(t4)
        lls.append(ll4)

    waves_t = torch.tensor(wavelengths_um, dtype=torch.float32, device=device)
    gsd_t = torch.tensor(float(gsd_m), dtype=torch.float32, device=device)
    feats_out: list[torch.Tensor] = []
    for start in range(0, len(xs), batch_size):
        xb = torch.from_numpy(np.stack(xs[start : start + batch_size], axis=0)).to(device)
        tb = torch.tensor(times[start : start + batch_size], dtype=torch.float32, device=device)
        lb = torch.tensor(lls[start : start + batch_size], dtype=torch.float32, device=device)
        dc = {"pixels": xb, "time": tb, "latlon": lb, "gsd": gsd_t, "waves": waves_t}
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            enc_out = encoder(dc)
            tokens = enc_out[0] if isinstance(enc_out, (tuple, list)) else enc_out
        patch_tok = tokens[:, 1:, :]
        b, n_p, dim = patch_tok.shape
        side = int(round(n_p**0.5))
        fmap = patch_tok.transpose(1, 2).reshape(b, dim, side, side).float()
        if pool_to > 0 and side != pool_to:
            fmap = F.adaptive_avg_pool2d(fmap, (pool_to, pool_to))
        feats_out.append(fmap.half().cpu())
    return torch.cat(feats_out, dim=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Clay v1.5 Bengaluru 2x2 LISS-4 causal ablation")
    p.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    p.add_argument("--liss4-manifest", type=Path, default=Path("data/processed/v21_liss4_bengaluru/manifest.json"))
    p.add_argument("--clay-ckpt", type=Path, default=Path("weights/clay/v1.5/clay-v1.5.ckpt"))
    p.add_argument("--norm-mode", choices=("per_chip_zscore", "bengaluru_fold_physical"), default="bengaluru_fold_physical")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--pool-to", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=Path("outputs/reports/clay_liss4_2x2_ablation.json"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.parent
    chips = manifest["chips"]
    id_to_idx = {c["chip_id"]: i for i, c in enumerate(chips)}
    fold = manifest["folds"]["test_bengaluru"]
    tr_idx = [id_to_idx[cid] for cid in fold["train_ids"]]
    va_idx = [id_to_idx[cid] for cid in fold["val_ids"]]
    te_idx = [id_to_idx[cid] for cid in fold["test_ids"]]
    te_chips = [chips[i] for i in te_idx]

    l4_manifest = json.loads(args.liss4_manifest.read_text(encoding="utf-8"))
    l4_root = args.liss4_manifest.parent
    l4_chips = l4_manifest["chips"]

    band_mean = band_std = None
    if args.norm_mode == "bengaluru_fold_physical":
        band_mean, band_std = _compute_band_stats([chips[i] for i in tr_idx], npz_root, n_bands=4)

    encoder, enc_info = _load_clay_encoder(args.clay_ckpt, device=device)

    # Extract standard LISS-3 4-band @ 24 m cache for training + Cell (1,1)
    feat_all = _extract_clay_cache(
        encoder, chips, npz_root, list(LISS3_WAVELENGTHS_UM), 24.0, device,
        pool_to=args.pool_to, norm_mode=args.norm_mode, band_mean=band_mean, band_std=band_std,
    )
    feat_zero = _extract_clay_cache(
        encoder, [chips[0]], npz_root, list(LISS3_WAVELENGTHS_UM), 24.0, device,
        pool_to=args.pool_to, zero_optical=True, norm_mode=args.norm_mode, band_mean=band_mean, band_std=band_std,
    )[0]

    # Extract the 3 causal ablation feature sets on Bengaluru
    feat_l3_3b_24m = _extract_custom_clay_cache(
        encoder, te_chips, npz_root, list(LISS4_WAVELENGTHS_UM), 24.0, device,
        args.pool_to, args.norm_mode, band_mean, band_std, drop_swir=True, downsample_to_24m=False,
    )
    feat_l4_3b_24m = _extract_custom_clay_cache(
        encoder, l4_chips, l4_root, list(LISS4_WAVELENGTHS_UM), 24.0, device,
        args.pool_to, args.norm_mode, band_mean, band_std, drop_swir=False, downsample_to_24m=True,
    )
    feat_l4_3b_5m = _extract_custom_clay_cache(
        encoder, l4_chips, l4_root, list(LISS4_WAVELENGTHS_UM), 5.0, device,
        args.pool_to, args.norm_mode, band_mean, band_std, drop_swir=False, downsample_to_24m=False,
    )
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    aux_all, tgt_all, _, _ = _pack_aux_and_targets(chips, npz_root)
    l4_aux, l4_tgt, _, _ = _pack_aux_and_targets(l4_chips, l4_root, is_liss4=True)

    # Train identical test_bengaluru ClayGatedProbe once
    cw = compute_class_weights(tgt_all[tr_idx], num_classes=NUM_CLASSES)
    criterion = BalancedCEDiceLoss(class_weights=cw).to(device)
    probe = ClayGatedProbe(embed_dim=enc_info["embed_dim"], num_classes=NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_dl = DataLoader(
        TensorDataset(feat_all[tr_idx].float(), torch.from_numpy(aux_all[tr_idx]), torch.from_numpy(tgt_all[tr_idx])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    best_val, best_sd = -1.0, None
    for ep in range(args.epochs):
        probe.train()
        for fb, ab, yb in tr_dl:
            fb, ab, yb = fb.to(device), ab.to(device), yb.to(device)
            drop = torch.rand(fb.shape[0], device=device) < 0.30
            if drop.any():
                fb, ab = fb.clone(), ab.clone()
                fb[drop] = feat_zero.to(device=device, dtype=fb.dtype)
                ab[drop, 4:5] = 0.0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                loss = criterion(probe(fb, ab), yb)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 3 == 0 or ep == args.epochs - 1:
            probe.eval()
            vp = [probe(feat_all[va_idx[s : s + args.batch_size]].float().to(device), torch.from_numpy(aux_all[va_idx[s : s + args.batch_size]]).to(device)).argmax(dim=1).cpu().numpy() for s in range(0, len(va_idx), args.batch_size)]
            vm = compute_multiclass_metrics(np.concatenate(vp), tgt_all[va_idx], num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
            if vm["miou"] > best_val:
                best_val = vm["miou"]
                best_sd = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
    if best_sd is not None:
        probe.load_state_dict(best_sd)
    probe.eval()

    def _eval_cell(feats: torch.Tensor, aux: np.ndarray, tgt: np.ndarray) -> dict[str, Any]:
        with torch.no_grad():
            logits = np.concatenate(
                [probe(feats[s : s + args.batch_size].float().to(device), torch.from_numpy(aux[s : s + args.batch_size]).to(device)).cpu().numpy() for s in range(0, len(feats), args.batch_size)],
                axis=0,
            )
        preds = logits.argmax(axis=1)
        m = compute_multiclass_metrics(preds, tgt, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
        nhwk = np.moveaxis(logits, 1, -1)
        cal = compute_ece_and_brier(torch.softmax(torch.from_numpy(nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy(), tgt[:, ::4, ::4])
        return {
            "miou": round(float(m["miou"]), 6),
            "mf1": round(float(m["mf1"]), 6),
            "water_iou": round(float(m["per_class"]["water_wetland"]["iou"]), 6),
            "ece": round(float(cal["ece"]), 6),
            "n_chips": int(len(feats)),
        }

    cells = {
        "liss3_4b_24m": _eval_cell(feat_all[te_idx], aux_all[te_idx], tgt_all[te_idx]),
        "liss3_3b_24m": _eval_cell(feat_l3_3b_24m, aux_all[te_idx], tgt_all[te_idx]),
        "liss4_3b_24m": _eval_cell(feat_l4_3b_24m, l4_aux, l4_tgt),
        "liss4_3b_5m": _eval_cell(feat_l4_3b_5m, l4_aux, l4_tgt),
    }
    decomp = build_2x2_decomposition(cells)
    report = {
        "schema_version": "1.2",
        "experiment": "clay_v1_5_bengaluru_2x2_liss4_causal_ablation",
        "norm_mode": args.norm_mode,
        "encoder_info": enc_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "cells": cells,
        "causal_decomposition": decomp,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
