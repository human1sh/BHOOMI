#!/usr/bin/env python3
"""BHOOMI Multi-GeoFM Benchmark: Clay v1.5 Frozen Probe on 5-Fold LOCO + Zero-Shot 5m LISS-4.

Uses Clay v1.5's native sensor-agnostic dynamic wavelength + GSD + lat/lon + time
encoder (``made-with-clay/Clay``, ``v1.5/clay-v1.5.ckpt``) on:
  - 5-fold strict LOCO over 1,053 free ISRO ResourceSat-2A LISS-3 (24 m, 4 bands)
    + EOS-04 C-band SAR + CartoDEM chips (exact same splits & BalancedCEDiceLoss
    as DOFA v2.2 and Prithvi-EO-2.0-300M)
  - 100% monsoon cloud blackout (m_opt == 0)
  - Zero-shot cross-sensor 24 m 4-band -> 5.0 m 3-band Bengaluru LISS-4 (NO SWIR,
    NO zero-padding — exact gsd=5.0 & physical wavelengths passed natively to Clay!)

Caches frozen Clay ViT-L/8 patch maps in FP16 once per chip for fast 5-fold probing on T4.
"""

from __future__ import annotations

import argparse
import json
import math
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

from src.data.geofm_dataset import MACRO_LULC_NAMES, load_chip_npz, load_liss4_chip_npz  # noqa: E402
from src.data.sar_opt_align import LISS3_WAVELENGTHS_UM, LISS4_WAVELENGTHS_UM  # noqa: E402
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
    parser = argparse.ArgumentParser(description="Run Clay v1.5 frozen-probe 5-fold LOCO + LISS-4 zero-shot")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    parser.add_argument("--liss4-manifest", type=Path, default=Path("data/processed/v21_liss4_bengaluru/manifest.json"))
    parser.add_argument("--clay-ckpt", type=Path, default=Path("weights/clay/v1.5/clay-v1.5.ckpt"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-to", type=int, default=14, help="Pool ViT-L/8 28x28 grid to 14x14 for compact RAM cache")
    parser.add_argument(
        "--norm-mode",
        choices=("per_chip_zscore", "fixed_physical", "bengaluru_fold_physical"),
        default="fixed_physical",
        help="Optical normalization mode: original per-chip z-score vs fixed global physical scale vs Bengaluru train-fold stats (leak-free for Bengaluru LISS-3 & LISS-4).",
    )
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/clay_loco_eval.json"))
    return parser.parse_args()


# Fixed physical reflectance-like stats for 8-bit ISRO LISS-3/4 [G, R, NIR, SWIR]
# Derived from LISS-3 physical DN scale (opt / 255.0); preserves dark water vs bright soil across sensors.
FIXED_LISS3_MEAN = np.array([0.3924, 0.3262, 0.6407, 0.4704], dtype=np.float32)
FIXED_LISS3_STD = np.array([0.0973, 0.1137, 0.1686, 0.1896], dtype=np.float32)


def _compute_band_stats(chips_meta: list[dict[str, Any]], npz_root: Path, n_bands: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free global per-band mean/std over valid pixels (scaled by 1/255)."""
    sums = np.zeros(n_bands, dtype=np.float64)
    sq_sums = np.zeros(n_bands, dtype=np.float64)
    counts = np.zeros(n_bands, dtype=np.float64)
    for c in chips_meta:
        with np.load(npz_root / c["npz_path"]) as rec:
            vm = rec["valid_mask"] > 0
            if not np.any(vm):
                continue
            opt = np.clip(np.nan_to_num(rec["opt_dn"].astype(np.float64), nan=0.0) / 255.0, 0.0, 1.0)
            for b in range(n_bands):
                vals = opt[b][vm]
                sums[b] += vals.sum()
                sq_sums[b] += (vals * vals).sum()
                counts[b] += vals.size
    mu = (sums / np.maximum(counts, 1.0)).astype(np.float32)
    var = np.maximum(sq_sums / np.maximum(counts, 1.0) - mu.astype(np.float64) ** 2, 1e-6)
    sd = np.maximum(np.sqrt(var).astype(np.float32), 0.03)
    return mu, sd


def _normalize_optical_chip(
    opt_dn: np.ndarray,
    vm: np.ndarray,
    norm_mode: str,
    band_mean: np.ndarray | None = None,
    band_std: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize an optical chip (C, H, W) under the selected normalization mode."""
    opt = np.nan_to_num(opt_dn.astype(np.float32), nan=0.0)
    n_b = opt.shape[0]
    if norm_mode == "per_chip_zscore":
        x = np.where(vm[None, :, :], np.clip(opt / 1000.0, 0.0, 3.0), 0.0).astype(np.float32)
        mu = np.array([x[b][vm].mean() if np.any(vm) else 0.0 for b in range(n_b)], dtype=np.float32)[:, None, None]
        sd = np.array([max(float(x[b][vm].std()), 0.05) if np.any(vm) else 1.0 for b in range(n_b)], dtype=np.float32)[:, None, None]
        return np.where(vm[None, :, :], np.clip((x - mu) / sd, -4.0, 4.0), 0.0).astype(np.float32)
    # Physical scaling modes preserve absolute dark-water vs bright-land reflectance contrast across chips & sensors
    x = np.clip(opt / 255.0, 0.0, 1.0)
    if norm_mode == "fixed_physical":
        mu = FIXED_LISS3_MEAN[:n_b, None, None]
        sd = FIXED_LISS3_STD[:n_b, None, None]
    elif norm_mode == "bengaluru_fold_physical":
        if band_mean is None or band_std is None:
            raise ValueError("band_mean and band_std are required for norm_mode='bengaluru_fold_physical'")
        mu = band_mean[:n_b, None, None]
        sd = band_std[:n_b, None, None]
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    return np.where(vm[None, :, :], np.clip((x - mu) / sd, -4.0, 4.0), 0.0).astype(np.float32)


def _ensure_clay_metadata_yaml(path: Path = Path("/tmp/clay_meta.yaml")) -> Path:
    if not path.exists():
        path.write_text("dummy:\n  gsd: 10\n", encoding="utf-8")
    return path


def _load_clay_encoder(ckpt_path: Path, device: str) -> tuple[nn.Module, dict[str, Any]]:
    import claymodel.module as cmod
    from claymodel.module import ClayMAEModule

    pkg_meta = Path(cmod.__file__).resolve().parent.parent / "configs" / "metadata.yaml"
    meta_path = pkg_meta if pkg_meta.exists() else _ensure_clay_metadata_yaml()

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = raw.get("hyper_parameters", {}) if isinstance(raw, dict) else {}
    model_size = hp.get("model_size", "large")
    patch_size = int(hp.get("patch_size", 8))

    module = ClayMAEModule(
        model_size=model_size,
        mask_ratio=0.0,
        shuffle=False,
        patch_size=patch_size,
        metadata_path=str(meta_path),
    )
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    # Load strictly the encoder weights without needing SAM teacher weights
    enc_sd = {
        k[len("model.encoder.") :]: v
        for k, v in sd.items()
        if isinstance(v, torch.Tensor) and k.startswith("model.encoder.")
    }
    if not enc_sd:
        # Fallback: direct ClayMAEModule state dict load
        res = module.load_state_dict(sd, strict=False)
        enc = module.model.encoder
        loaded, missing = len(sd), len(res.missing_keys)
    else:
        enc = module.model.encoder
        res = enc.load_state_dict(enc_sd, strict=False)
        loaded, missing = len(enc_sd), len(res.missing_keys)

    enc.mask_ratio = 0.0
    enc.shuffle = False
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    enc = enc.to(device)

    # Probe exact expected time/latlon embedding dimension from encoder
    dim = int(getattr(enc, "dim", 1024))
    info = {
        "model_size": model_size,
        "patch_size": patch_size,
        "embed_dim": dim,
        "loaded_keys": loaded,
        "missing_keys": missing,
    }
    return enc, info


def _build_clay_meta(lat: float, lon: float, gsd_m: float, week: int = 50, hour: int = 5) -> tuple[list[float], list[float]]:
    # Clay v1.5 accepts normalized [sin, cos] pairs: 4-dim time & 4-dim latlon
    w_rad = 2.0 * math.pi * week / 52.0
    h_rad = 2.0 * math.pi * hour / 24.0
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    time_4 = [math.sin(w_rad), math.cos(w_rad), math.sin(h_rad), math.cos(h_rad)]
    ll_4 = [math.sin(lat_rad), math.cos(lat_rad), math.sin(lon_rad), math.cos(lon_rad)]
    return time_4, ll_4


@torch.no_grad()
def _extract_clay_cache(
    encoder: nn.Module,
    chips_meta: list[dict[str, Any]],
    npz_root: Path,
    wavelengths_um: list[float],
    gsd_m: float,
    device: str,
    pool_to: int = 14,
    batch_size: int = 8,
    zero_optical: bool = False,
    is_liss4: bool = False,
    norm_mode: str = "fixed_physical",
    band_mean: np.ndarray | None = None,
    band_std: np.ndarray | None = None,
) -> torch.Tensor:
    xs, times, lls = [], [], []
    for c in chips_meta:
        with np.load(npz_root / c["npz_path"]) as rec:
            vm = rec["valid_mask"] > 0
            if zero_optical:
                x = np.zeros((len(wavelengths_um), vm.shape[0], vm.shape[1]), dtype=np.float32)
            else:
                x = _normalize_optical_chip(
                    rec["opt_dn"], vm, norm_mode=norm_mode, band_mean=band_mean, band_std=band_std
                )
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
        side = int(round(n_p ** 0.5))
        fmap = patch_tok.transpose(1, 2).reshape(b, dim, side, side).float()
        if side != pool_to:
            fmap = F.interpolate(fmap, size=(pool_to, pool_to), mode="bilinear", align_corners=False)
        feats_out.append(fmap.to(dtype=torch.float16).cpu())
    return torch.cat(feats_out, dim=0)


class ClayGatedProbe(nn.Module):
    """Frozen Clay v1.5 feature decoder with SAR + CartoDEM + cloud-mask gated fusion."""

    def __init__(self, embed_dim: int = 1024, num_classes: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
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


def _pack_aux_and_targets(chips_meta: list[dict[str, Any]], npz_root: Path, is_liss4: bool = False):
    aux_list, tgt_list, water_list, valid_list = [], [], [], []
    for c in chips_meta:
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
            valid_list.append(vm_u8)
            water_list.append(rec["water_mask"].astype(np.uint8) if "water_mask" in rec.files else (t == WATER_CLASS_IDX).astype(np.uint8))
    return (
        np.stack(aux_list, axis=0).astype(np.float32),
        np.stack(tgt_list, axis=0).astype(np.int64),
        np.stack(water_list, axis=0).astype(np.uint8),
        np.stack(valid_list, axis=0).astype(np.uint8),
    )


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

    print(f"Loading Clay v1.5 encoder on {device}...")
    encoder, enc_info = _load_clay_encoder(args.clay_ckpt, device)
    print("Encoder info:", json.dumps(enc_info))

    band_mean: np.ndarray | None = None
    band_std: np.ndarray | None = None
    norm_stats_meta: dict[str, Any] = {"mode": args.norm_mode}
    if args.norm_mode == "bengaluru_fold_physical":
        tr_ids = set(manifest["folds"]["test_bengaluru"]["train_ids"])
        tr_chips = [c for c in chips if c["chip_id"] in tr_ids]
        band_mean, band_std = _compute_band_stats(tr_chips, npz_root, n_bands=4)
        norm_stats_meta["mean_01"] = [round(float(v), 5) for v in band_mean]
        norm_stats_meta["std_01"] = [round(float(v), 5) for v in band_std]
        norm_stats_meta["source"] = "test_bengaluru train_ids only (4 cities, zero Bengaluru pixels)"
    elif args.norm_mode == "fixed_physical":
        norm_stats_meta["mean_01"] = [round(float(v), 5) for v in FIXED_LISS3_MEAN]
        norm_stats_meta["std_01"] = [round(float(v), 5) for v in FIXED_LISS3_STD]
    print("Normalization:", json.dumps(norm_stats_meta))

    print(f"Caching frozen Clay v1.5 features for {len(chips)} LISS-3 chips (24 m, 4-band, norm={args.norm_mode})...")
    feat_clear = _extract_clay_cache(
        encoder,
        chips,
        npz_root,
        list(LISS3_WAVELENGTHS_UM),
        gsd_m=24.0,
        device=device,
        pool_to=args.pool_to,
        norm_mode=args.norm_mode,
        band_mean=band_mean,
        band_std=band_std,
    )
    feat_zero = _extract_clay_cache(
        encoder,
        chips[:1],
        npz_root,
        list(LISS3_WAVELENGTHS_UM),
        gsd_m=24.0,
        device=device,
        pool_to=args.pool_to,
        zero_optical=True,
        norm_mode=args.norm_mode,
        band_mean=band_mean,
        band_std=band_std,
    )[0]

    has_liss4 = args.liss4_manifest.exists()
    l4_feat, l4_aux, l4_tgt, l4_valid = None, None, None, None
    if has_liss4:
        l4_m = json.loads(args.liss4_manifest.read_text(encoding="utf-8"))
        l4_root = args.liss4_manifest.resolve().parent
        print(f"Caching frozen Clay v1.5 features for {len(l4_m['chips'])} LISS-4 chips (5.0 m grid, 3-band, norm={args.norm_mode})...")
        l4_feat = _extract_clay_cache(
            encoder,
            l4_m["chips"],
            l4_root,
            list(LISS4_WAVELENGTHS_UM),
            gsd_m=5.0,
            device=device,
            pool_to=args.pool_to,
            is_liss4=True,
            norm_mode=args.norm_mode,
            band_mean=band_mean,
            band_std=band_std,
        )
        l4_aux, l4_tgt, _, l4_valid = _pack_aux_and_targets(l4_m["chips"], l4_root, is_liss4=True)

    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    aux_all, tgt_all, water_all, valid_all = _pack_aux_and_targets(chips, npz_root)

    fold_results: dict[str, Any] = {}
    cloud_mious, cloud_wc_water, cloud_mndwi_water = [], [], []
    liss4_zeroshot: dict[str, Any] | None = None

    for fold_name, fold in manifest["folds"].items():
        tr_idx = [id_to_idx[cid] for cid in fold["train_ids"]]
        va_idx = [id_to_idx[cid] for cid in fold["val_ids"]]
        te_idx = [id_to_idx[cid] for cid in fold["test_ids"]]

        cw = compute_class_weights(tgt_all[tr_idx], num_classes=NUM_CLASSES)
        criterion = BalancedCEDiceLoss(class_weights=cw).to(device)
        probe = ClayGatedProbe(embed_dim=enc_info["embed_dim"], num_classes=NUM_CLASSES).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        tr_dl = DataLoader(
            TensorDataset(feat_clear[tr_idx].float(), torch.from_numpy(aux_all[tr_idx]), torch.from_numpy(tgt_all[tr_idx])),
            batch_size=args.batch_size,
            shuffle=True,
        )
        best_val_miou, best_sd = -1.0, None
        for ep in range(args.epochs):
            probe.train()
            for fb, ab, yb in tr_dl:
                fb, ab, yb = fb.to(device), ab.to(device), yb.to(device)
                drop = torch.rand(fb.shape[0], device=device) < 0.30
                if drop.any():
                    fb = fb.clone()
                    ab = ab.clone()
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
                vp, vt = [], []
                with torch.no_grad():
                    for s in range(0, len(va_idx), args.batch_size):
                        ii = va_idx[s : s + args.batch_size]
                        vp.append(probe(feat_clear[ii].float().to(device), torch.from_numpy(aux_all[ii]).to(device)).argmax(dim=1).cpu().numpy())
                        vt.append(tgt_all[ii])
                vm_res = compute_multiclass_metrics(np.concatenate(vp), np.concatenate(vt), num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
                if vm_res["miou"] > best_val_miou:
                    best_val_miou = vm_res["miou"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        if best_sd is not None:
            probe.load_state_dict(best_sd)
        probe.eval()

        with torch.no_grad():
            vl_list = [
                probe(feat_clear[va_idx[s : s + args.batch_size]].float().to(device), torch.from_numpy(aux_all[va_idx[s : s + args.batch_size]]).to(device)).cpu().numpy()
                for s in range(0, len(va_idx), args.batch_size)
            ]
            val_logits = np.moveaxis(np.concatenate(vl_list, axis=0), 1, -1)
        temp = float(fit_temperature_scaling(val_logits[:, ::4, ::4, :], tgt_all[va_idx][:, ::4, ::4]))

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
        te_nhwk = np.moveaxis(te_logits_nchw, 1, -1)
        cal_pre = compute_ece_and_brier(torch.softmax(torch.from_numpy(te_nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy(), te_tgts[:, ::4, ::4])
        cal_post = compute_ece_and_brier(torch.softmax(torch.from_numpy(te_nhwk[:, ::4, ::4, :] / max(temp, 1e-4)).float(), dim=-1).numpy(), te_tgts[:, ::4, ::4])
        ci = bootstrap_chip_ci([compute_multiclass_metrics(te_preds[j], te_tgts[j], num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)["miou"] for j in range(len(te_idx))])
        fold_results[fold_name] = {**m, "temperature": round(temp, 4), "calibration_pre": cal_pre, "calibration_post": cal_post, "miou_bootstrap_ci": ci, "n_test_chips": len(te_idx)}

        cl_preds = np.concatenate(cl_list, axis=0).argmax(axis=1)
        cm = compute_multiclass_metrics(cl_preds, te_tgts, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
        cloud_mious.append(cm["miou"])
        m_occ = np.zeros_like(valid_all[te_idx], dtype=np.uint8)
        occ_wc = compute_occluded_water_metrics((cl_preds == WATER_CLASS_IDX).astype(np.uint8), (te_tgts == WATER_CLASS_IDX).astype(np.uint8), valid_all[te_idx], m_occ)
        occ_mndwi = compute_occluded_water_metrics((cl_preds == WATER_CLASS_IDX).astype(np.uint8), water_all[te_idx], valid_all[te_idx], m_occ)
        if occ_wc["occluded_only"]["iou"] is not None:
            cloud_wc_water.append(occ_wc["occluded_only"]["iou"])
        if occ_mndwi["occluded_only"]["iou"] is not None:
            cloud_mndwi_water.append(occ_mndwi["occluded_only"]["iou"])

        # Zero-shot cross-sensor 24 m -> 5.0 m 3-band Bengaluru LISS-4 using the test_bengaluru fold probe
        if fold_name == "test_bengaluru" and l4_feat is not None and l4_aux is not None and l4_tgt is not None:
            with torch.no_grad():
                l4_logits = np.concatenate(
                    [probe(l4_feat[s : s + args.batch_size].float().to(device), torch.from_numpy(l4_aux[s : s + args.batch_size]).to(device)).cpu().numpy() for s in range(0, len(l4_feat), args.batch_size)],
                    axis=0,
                )
            l4_preds = l4_logits.argmax(axis=1)
            l4_m_res = compute_multiclass_metrics(l4_preds, l4_tgt, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
            l4_nhwk = np.moveaxis(l4_logits, 1, -1)
            l4_cal = compute_ece_and_brier(torch.softmax(torch.from_numpy(l4_nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy(), l4_tgt[:, ::4, ::4])
            liss4_zeroshot = {**l4_m_res, "calibration_pre": l4_cal, "n_test_chips": int(len(l4_feat)), "gsd_m": 5.0, "wavelengths_um": list(LISS4_WAVELENGTHS_UM)}

        print(f"  [{fold_name}] clear mIoU={m['miou']:.4f} | mF1={m['mf1']:.4f} | ECE={cal_pre['ece']:.4f} | 100%-cloud={cm['miou']:.4f}")

    summary = {
        "miou_mean": round(float(np.mean([v["miou"] for v in fold_results.values()])), 6),
        "mf1_mean": round(float(np.mean([v["mf1"] for v in fold_results.values()])), 6),
        "pixel_accuracy_mean": round(float(np.mean([v["pixel_accuracy"] for v in fold_results.values()])), 6),
        "ece_pre_mean": round(float(np.mean([v["calibration_pre"]["ece"] for v in fold_results.values()])), 6),
        "ece_post_mean": round(float(np.mean([v["calibration_post"]["ece"] for v in fold_results.values()])), 6),
        "cloud_100_lulc_miou_mean": round(float(np.mean(cloud_mious)), 6),
        "cloud_100_wc_water_iou_mean": round(float(np.mean(cloud_wc_water)), 6) if cloud_wc_water else None,
        "cloud_100_mndwi_water_iou_mean": round(float(np.mean(cloud_mndwi_water)), 6) if cloud_mndwi_water else None,
        "liss4_zeroshot_miou": liss4_zeroshot["miou"] if liss4_zeroshot else None,
        "liss4_zeroshot_water_iou": liss4_zeroshot["per_class"]["water_wetland"]["iou"] if liss4_zeroshot else None,
    }
    report = {
        "schema_version": "1.1",
        "model": "clay_v1_5_frozen_probe",
        "normalization": norm_stats_meta,
        "encoder_info": enc_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "folds": fold_results,
        "liss4_zeroshot": liss4_zeroshot,
        "summary": summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== CLAY V1.5 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
