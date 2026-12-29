#!/usr/bin/env python3
"""BHOOMI Multi-GeoFM Benchmark: Prithvi-EO-2.0-300M Frozen Probe on 5-Fold LOCO.

Maps free ISRO ResourceSat-2A LISS-3 [G, R, NIR, SWIR1] into Prithvi-EO-2.0's fixed
6-band HLS slot layout [B02(Blue)=0, B03(G), B04(R), B05(NIR), B06(SWIR1), B07(SWIR2)=0]
(explicitly zero-padding missing Blue & SWIR2 bands and recording that sensor mismatch
in the JSON report), fuses EOS-04 SAR + CartoDEM via the same gated multi-scale head
structure and BalancedCEDiceLoss used for DOFA v2.2, and evaluates all 5 strict LOCO
folds plus 100% monsoon cloud blackout (m_opt == 0).

Caches frozen Prithvi-EO-2.0 ViT-L/16 features in FP16 once per chip (~420 MB for 1,053
chips) so all 5 folds train in ~2 minutes on a Colab T4 GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import MACRO_LULC_NAMES, load_chip_npz  # noqa: E402
from src.eval.geofm_metrics import (  # noqa: E402
    bootstrap_chip_ci,
    compute_ece_and_brier,
    compute_multiclass_metrics,
    compute_occluded_water_metrics,
    fit_temperature_scaling,
)
from src.models.dofa_geofm import BalancedCEDiceLoss, GatedTerrainEncoder, _DecoderStage, compute_class_weights  # noqa: E402

LULC_CLASS_NAMES = [MACRO_LULC_NAMES[k] for k in range(1, 6)]
NUM_CLASSES = 5
WATER_CLASS_IDX = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Prithvi-EO-2.0-300M frozen-probe 5-fold LOCO")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    parser.add_argument("--prithvi-dir", type=Path, default=Path("weights/prithvi"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/prithvi_loco_eval.json"))
    return parser.parse_args()


def _load_prithvi_encoder(prithvi_dir: Path, device: str) -> tuple[nn.Module, dict[str, Any]]:
    cfg_path = prithvi_dir / "config.json"
    py_path = prithvi_dir / "prithvi_mae.py"
    pt_path = prithvi_dir / "Prithvi_EO_V2_300M.pt"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    pcfg = cfg["pretrained_cfg"]

    spec = importlib.util.spec_from_file_location("prithvi_mae", str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    encoder = mod.PrithviViT(
        img_size=int(pcfg["img_size"]),
        patch_size=tuple(pcfg["patch_size"]),
        num_frames=1,
        in_chans=int(pcfg["in_chans"]),
        embed_dim=int(pcfg["embed_dim"]),
        depth=int(pcfg["depth"]),
        num_heads=int(pcfg["num_heads"]),
        mlp_ratio=float(pcfg.get("mlp_ratio", 4.0)),
        coords_encoding=[],
    )
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    # Strip MAE prefix if checkpoint contains full encoder+decoder weights
    enc_sd: dict[str, torch.Tensor] = {}
    model_keys = set(encoder.state_dict().keys())
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k[len("encoder.") :] if k.startswith("encoder.") else k
        if nk in model_keys and v.shape == encoder.state_dict()[nk].shape:
            enc_sd[nk] = v
    res = encoder.load_state_dict(enc_sd, strict=False)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder = encoder.to(device)
    info = {
        "architecture": cfg.get("architecture"),
        "embed_dim": int(pcfg["embed_dim"]),
        "depth": int(pcfg["depth"]),
        "loaded_keys": len(enc_sd),
        "missing_keys": len(res.missing_keys),
        "missing_hls_bands": ["B02_Blue", "B07_SWIR2"],
    }
    return encoder, info


def _liss3_to_prithvi6(opt_dn: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Map LISS-3 [G, R, NIR, SWIR1] -> 6-ch HLS [0, G, R, NIR, SWIR1, 0], scaled physically."""
    h, w = valid_mask.shape
    out = np.zeros((6, h, w), dtype=np.float32)
    vm = valid_mask > 0
    # Scale DN ~[0..1000] roughly into reflectance units then robust z-score per chip channel-masked
    # Using fixed physical offset/scale avoids per-chip distribution shift.
    for dst_idx, src_idx in ((1, 0), (2, 1), (3, 2), (4, 3)):
        band = np.where(vm, opt_dn[src_idx].astype(np.float32) / 500.0, 0.0)
        out[dst_idx] = np.clip(band, 0.0, 4.0)
    return out


@torch.no_grad()
def _extract_prithvi_feature_cache(
    encoder: nn.Module,
    chips_meta: list[dict[str, Any]],
    npz_root: Path,
    device: str,
    zero_optical: bool = False,
    batch_size: int = 16,
) -> torch.Tensor:
    """Extract frozen final-layer Prithvi ViT patch maps (N, D, 14, 14) in FP16."""
    xs = []
    for c in chips_meta:
        with np.load(npz_root / c["npz_path"]) as rec:
            vm = rec["valid_mask"]
            if zero_optical:
                x6 = np.zeros((6, vm.shape[0], vm.shape[1]), dtype=np.float32)
            else:
                x6 = _liss3_to_prithvi6(np.nan_to_num(rec["opt_dn"], nan=0.0), vm)
        xs.append(x6)

    feats_out: list[torch.Tensor] = []
    for start in range(0, len(xs), batch_size):
        batch = torch.from_numpy(np.stack(xs[start : start + batch_size], axis=0)).to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            tokens = encoder.forward_features(batch)[-1]  # (B, 1+196, 1024)
        patch_tok = tokens[:, 1:, :]
        b, n_p, dim = patch_tok.shape
        side = int(round(n_p ** 0.5))
        fmap = patch_tok.transpose(1, 2).reshape(b, dim, side, side).to(dtype=torch.float16).cpu()
        feats_out.append(fmap)
    return torch.cat(feats_out, dim=0)


class PrithviGatedProbe(nn.Module):
    """Frozen Prithvi-EO-2.0 feature decoder with SAR + CartoDEM + cloud-mask gated fusion."""

    def __init__(self, embed_dim: int = 1024, num_classes: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        # 5 auxiliary channels: [HH_dB, HV_dB, dem_elev, dem_slope, m_opt]
        self.aux_encoder = GatedTerrainEncoder(in_channels=5, embed_dim=256, base_channels=base_channels)
        dec_c = [base_channels * 4, base_channels * 4, base_channels * 2, base_channels]
        self.dec8 = _DecoderStage(256, base_channels * 4, dec_c[0])
        self.dec4 = _DecoderStage(dec_c[0], base_channels * 4, dec_c[1])
        self.dec2 = _DecoderStage(dec_c[1], base_channels * 2, dec_c[2])
        self.dec1 = _DecoderStage(dec_c[2], base_channels, dec_c[3])
        self.head = nn.Conv2d(dec_c[3], num_classes, kernel_size=1)

    def forward(self, feat: torch.Tensor, aux_5ch: torch.Tensor) -> torch.Tensor:
        h, w = aux_5ch.shape[-2:]
        p = self.proj(feat)
        aux_f = self.aux_encoder(aux_5ch, p.shape[-2:])
        t_patch, p_gate = aux_f["patch"]
        z = p + p_gate * t_patch
        d8 = self.dec8(z, (h // 8, w // 8), aux_f["s8"])
        d4 = self.dec4(d8, (h // 4, w // 4), aux_f["s4"])
        d2 = self.dec2(d4, (h // 2, w // 2), aux_f["s2"])
        d1 = self.dec1(d2, (h, w), aux_f["s1"])
        return self.head(d1)


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    t0 = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent
    chips = manifest["chips"]
    id_to_idx = {c["chip_id"]: i for i, c in enumerate(chips)}

    print(f"Loading Prithvi-EO-2.0-300M on {device}...")
    encoder, enc_info = _load_prithvi_encoder(args.prithvi_dir, device)
    print("Encoder info:", json.dumps(enc_info))

    print(f"Caching frozen Prithvi features for {len(chips)} chips...")
    feat_clear = _extract_prithvi_feature_cache(encoder, chips, npz_root, device, zero_optical=False)
    feat_zero = _extract_prithvi_feature_cache(encoder, chips[:1], npz_root, device, zero_optical=True)[0]
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    # Preload lightweight aux [HH, HV, dem, slope, m_opt], targets, and water masks
    aux_list, tgt_list, water_list, valid_list = [], [], [], []
    for c in chips:
        with np.load(npz_root / c["npz_path"]) as rec:
            vm_u8 = rec["valid_mask"].astype(np.uint8)
            vm = (vm_u8 > 0).astype(np.float32)
            sar = np.nan_to_num(np.clip((rec["sar_db"].astype(np.float32) + 28.0) / 28.0, 0.0, 1.0), nan=0.0)
            dem = np.nan_to_num(rec["dem_m"].astype(np.float32) / 1000.0, nan=0.0)
            slp = np.nan_to_num(rec["slope_deg"].astype(np.float32) / 45.0, nan=0.0)
            aux_list.append(np.stack([sar[0], sar[1], dem, slp, vm], axis=0))
            t = rec["lulc_mask"].astype(np.int64) - 1
            t = np.where((vm_u8 > 0) & (t >= 0) & (t < NUM_CLASSES), t, -1)
            tgt_list.append(t)
            water_list.append(rec["water_mask"].astype(np.uint8))
            valid_list.append(vm_u8)

    aux_all = np.stack(aux_list, axis=0).astype(np.float32)
    tgt_all = np.stack(tgt_list, axis=0).astype(np.int64)
    water_all = np.stack(water_list, axis=0).astype(np.uint8)
    valid_all = np.stack(valid_list, axis=0).astype(np.uint8)

    fold_results: dict[str, Any] = {}
    cloud_mious, cloud_wc_water, cloud_mndwi_water = [], [], []

    for fold_name, fold in manifest["folds"].items():
        tr_idx = [id_to_idx[cid] for cid in fold["train_ids"]]
        va_idx = [id_to_idx[cid] for cid in fold["val_ids"]]
        te_idx = [id_to_idx[cid] for cid in fold["test_ids"]]

        cw = compute_class_weights(tgt_all[tr_idx], num_classes=NUM_CLASSES)
        criterion = BalancedCEDiceLoss(class_weights=cw).to(device)
        probe = PrithviGatedProbe(embed_dim=enc_info["embed_dim"], num_classes=NUM_CLASSES).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        tr_ds = TensorDataset(
            feat_clear[tr_idx].float(),
            torch.from_numpy(aux_all[tr_idx]),
            torch.from_numpy(tgt_all[tr_idx]),
        )
        tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

        best_val_miou = -1.0
        best_sd = None
        for ep in range(args.epochs):
            probe.train()
            for fb, ab, yb in tr_dl:
                fb, ab, yb = fb.to(device), ab.to(device), yb.to(device)
                # Symmetric 30% optical cloud blackout (match DOFA v2.2 robustness protocol)
                drop = torch.rand(fb.shape[0], device=device) < 0.30
                if drop.any():
                    fb = fb.clone()
                    ab = ab.clone()
                    fb[drop] = feat_zero.to(device=device, dtype=fb.dtype)
                    ab[drop, 4:5] = 0.0
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                    logits = probe(fb, ab)
                    loss = criterion(logits, yb)
                loss.backward()
                opt.step()
            sched.step()

            if (ep + 1) % 3 == 0 or ep == args.epochs - 1:
                probe.eval()
                vp, vt = [], []
                with torch.no_grad():
                    for s in range(0, len(va_idx), args.batch_size):
                        ii = va_idx[s : s + args.batch_size]
                        lg = probe(feat_clear[ii].float().to(device), torch.from_numpy(aux_all[ii]).to(device))
                        vp.append(lg.argmax(dim=1).cpu().numpy())
                        vt.append(tgt_all[ii])
                vm_res = compute_multiclass_metrics(
                    np.concatenate(vp), np.concatenate(vt), num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES
                )
                if vm_res["miou"] > best_val_miou:
                    best_val_miou = vm_res["miou"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        if best_sd is not None:
            probe.load_state_dict(best_sd)
        probe.eval()

        # Val calibration temperature (subsampled for fast NLL optimization; channel-last NHWK)
        with torch.no_grad():
            vl_list = []
            for s in range(0, len(va_idx), args.batch_size):
                ii = va_idx[s : s + args.batch_size]
                vl_list.append(probe(feat_clear[ii].float().to(device), torch.from_numpy(aux_all[ii]).to(device)).cpu().numpy())
            val_logits = np.moveaxis(np.concatenate(vl_list, axis=0), 1, -1)  # (N, H, W, K)
        temp = float(fit_temperature_scaling(val_logits[:, ::4, ::4, :], tgt_all[va_idx][:, ::4, ::4]))

        # Clear-sky test eval
        tl_list, cl_list = [], []
        with torch.no_grad():
            for s in range(0, len(te_idx), args.batch_size):
                ii = te_idx[s : s + args.batch_size]
                tl_list.append(probe(feat_clear[ii].float().to(device), torch.from_numpy(aux_all[ii]).to(device)).cpu().numpy())
                zf = feat_zero.unsqueeze(0).expand(len(ii), -1, -1, -1).float().to(device)
                za = torch.from_numpy(aux_all[ii]).clone().to(device)
                za[:, 4:5] = 0.0
                cl_list.append(probe(zf, za).cpu().numpy())
        te_logits_nchw = np.concatenate(tl_list, axis=0)
        te_preds = te_logits_nchw.argmax(axis=1)
        te_tgts = tgt_all[te_idx]
        m = compute_multiclass_metrics(te_preds, te_tgts, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
        te_logits_nhwk = np.moveaxis(te_logits_nchw, 1, -1)
        te_probs_pre = torch.softmax(torch.from_numpy(te_logits_nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy()
        te_probs_post = torch.softmax(
            torch.from_numpy(te_logits_nhwk[:, ::4, ::4, :] / max(temp, 1e-4)).float(), dim=-1
        ).numpy()
        cal_pre = compute_ece_and_brier(te_probs_pre, te_tgts[:, ::4, ::4])
        cal_post = compute_ece_and_brier(te_probs_post, te_tgts[:, ::4, ::4])
        chip_mious = [
            compute_multiclass_metrics(te_preds[j], te_tgts[j], num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)["miou"]
            for j in range(len(te_idx))
        ]
        ci = bootstrap_chip_ci(chip_mious)
        fold_results[fold_name] = {
            **m,
            "temperature": round(temp, 4),
            "calibration_pre": cal_pre,
            "calibration_post": cal_post,
            "miou_bootstrap_ci": ci,
            "n_test_chips": len(te_idx),
        }

        # 100% cloud blackout eval
        cl_logits = np.concatenate(cl_list, axis=0)
        cl_preds = cl_logits.argmax(axis=1)
        cm = compute_multiclass_metrics(cl_preds, te_tgts, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
        cloud_mious.append(cm["miou"])
        wc_gt = (te_tgts == WATER_CLASS_IDX).astype(np.uint8)
        m_occ = np.zeros_like(valid_all[te_idx], dtype=np.uint8)
        occ_wc = compute_occluded_water_metrics(
            (cl_preds == WATER_CLASS_IDX).astype(np.uint8), wc_gt, valid_all[te_idx], m_occ
        )
        occ_mndwi = compute_occluded_water_metrics(
            (cl_preds == WATER_CLASS_IDX).astype(np.uint8), water_all[te_idx], valid_all[te_idx], m_occ
        )
        if occ_wc["occluded_only"]["iou"] is not None:
            cloud_wc_water.append(occ_wc["occluded_only"]["iou"])
        if occ_mndwi["occluded_only"]["iou"] is not None:
            cloud_mndwi_water.append(occ_mndwi["occluded_only"]["iou"])

        print(
            f"  [{fold_name}] clear mIoU={m['miou']:.4f} | mF1={m['mf1']:.4f} | ECE={cal_pre['ece']:.4f} | 100%-cloud mIoU={cm['miou']:.4f}"
        )

    summary = {
        "miou_mean": round(float(np.mean([v["miou"] for v in fold_results.values()])), 6),
        "mf1_mean": round(float(np.mean([v["mf1"] for v in fold_results.values()])), 6),
        "pixel_accuracy_mean": round(float(np.mean([v["pixel_accuracy"] for v in fold_results.values()])), 6),
        "ece_pre_mean": round(float(np.mean([v["calibration_pre"]["ece"] for v in fold_results.values()])), 6),
        "ece_post_mean": round(float(np.mean([v["calibration_post"]["ece"] for v in fold_results.values()])), 6),
        "cloud_100_lulc_miou_mean": round(float(np.mean(cloud_mious)), 6),
        "cloud_100_wc_water_iou_mean": round(float(np.mean(cloud_wc_water)), 6) if cloud_wc_water else None,
        "cloud_100_mndwi_water_iou_mean": round(float(np.mean(cloud_mndwi_water)), 6) if cloud_mndwi_water else None,
    }
    report = {
        "schema_version": "1.0",
        "model": "prithvi_eo_2_0_300m_frozen_probe",
        "encoder_info": enc_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "folds": fold_results,
        "summary": summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== PRITHVI SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
