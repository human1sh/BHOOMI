#!/usr/bin/env python3
"""BHOOMI v1.1: Leak-Free SAR-Optical Contrastive SSL Adaptation on DOFA (5-Fold LOCO).

For each strict geographic LOCO fold (>= 135.1 km inter-city gap):
  1. Unlabeled SSL Stage (4 train cities ONLY — ZERO test-city pixels, ZERO labels):
     Adapts DOFA attention LoRA weights via symmetric CLIP/InfoNCE loss aligning
     LISS-3 (4-band optical) <-> EOS-04 MRS (2-band C-band SAR) embeddings.
  2. Held-out cross-modal retrieval diagnostic (before vs. after SSL on test city).
  3. Controlled 3-way downstream LULC evaluation on identical splits & loss budget:
       - dofa_frozen_probe : pretrained DOFA backbone frozen, fresh decoder
       - dofa_ssl_probe    : SSL-adapted LoRA frozen, fresh decoder (pure SSL test)
       - dofa_ssl_lora     : SSL-adapted LoRA unfrozen + fine-tuned with decoder
  4. Evaluates clear-sky LOCO, 100% monsoon cloud blackout (m_opt == 0),
     calibration ECE (pre/post temp scaling), and zero-shot 5.0 m-grid 3-band LISS-4.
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import MACRO_LULC_NAMES, load_chip_npz, load_liss4_chip_npz  # noqa: E402
from src.eval.geofm_metrics import (  # noqa: E402
    bootstrap_chip_ci,
    compute_ece_and_brier,
    compute_multiclass_metrics,
    compute_occluded_water_metrics,
    fit_temperature_scaling,
)
from src.models.dofa_geofm import (  # noqa: E402
    BalancedCEDiceLoss,
    DOFASegmenter,
    EOS04_ONLY_WAVELENGTHS,
    LISS3_EOS04_WAVELENGTHS,
    LISS3_ONLY_WAVELENGTHS,
    LISS4_EOS04_WAVELENGTHS,
    compute_class_weights,
)
from src.models.dofa_ssl import (  # noqa: E402
    CrossModalProjectionHead,
    compute_cross_modal_retrieval,
    encode_dofa_pooled,
    extract_lora_state,
    load_lora_state,
    paired_ssl_augment,
    symmetric_infonce_loss,
)

LULC_CLASS_NAMES = [MACRO_LULC_NAMES[k] for k in range(1, 6)]
NUM_CLASSES = 5
WATER_CLASS_IDX = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leak-free DOFA SAR-optical InfoNCE SSL + 5-fold LOCO eval")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    parser.add_argument("--liss4-manifest", type=Path, default=Path("data/processed/v21_liss4_bengaluru/manifest.json"))
    parser.add_argument("--dofa-ckpt", type=Path, default=None, help="Path to DOFA_ViT_base_e100.pth")
    parser.add_argument("--dofa-preset", type=str, default="vit_base", choices=("tiny", "vit_base"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--ssl-epochs", type=int, default=12)
    parser.add_argument("--ssl-batch-size", type=int, default=32)
    parser.add_argument("--ssl-lr", type=float, default=3e-4)
    parser.add_argument("--ft-epochs", type=int, default=16)
    parser.add_argument("--ft-batch-size", type=int, default=16)
    parser.add_argument("--ft-lr", type=float, default=5e-4)
    parser.add_argument("--cloud-drop-prob", type=float, default=0.30)
    parser.add_argument("--folds", type=str, default="", help="Optional comma-separated fold names (default: all)")
    parser.add_argument("--max-chips-per-split", type=int, default=0, help="Debug/smoke cap per split (0 = no cap)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/dofa_ssl_loco_eval.json"))
    return parser.parse_args()


def _build_dofa(
    preset: str,
    adaptation: str,
    lora_r: int,
    ckpt_path: Path | None,
    device: str,
) -> tuple[DOFASegmenter, dict[str, Any] | None]:
    model = DOFASegmenter(preset=preset, adaptation=adaptation, use_dem_gate=True, num_classes=NUM_CLASSES, lora_r=lora_r)
    info = None
    if ckpt_path is not None and ckpt_path.exists():
        info = model.load_official_dofa_checkpoint(ckpt_path)
    return model.to(device), info


def _load_chips_arrays(chips: list[dict[str, Any]], npz_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ws, vs = [], [], [], []
    for c in chips:
        s = load_chip_npz(npz_root / c["npz_path"])
        t = s["lulc_mask"].astype(np.int64) - 1
        vm = s["valid_mask"].astype(np.uint8)
        t = np.where((vm > 0) & (t >= 0) & (t < NUM_CLASSES), t, -1)
        xs.append(np.nan_to_num(s["tensor"], nan=0.0))
        ys.append(t)
        ws.append(s["water_mask"].astype(np.uint8))
        vs.append(vm)
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(ys, axis=0).astype(np.int64),
        np.stack(ws, axis=0).astype(np.uint8),
        np.stack(vs, axis=0).astype(np.uint8),
    )


@torch.no_grad()
def _extract_paired_embeddings(
    model: DOFASegmenter,
    x_all: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zo_list, zs_list = [], []
    for s in range(0, len(x_all), batch_size):
        xb = torch.from_numpy(x_all[s : s + batch_size]).to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            eo = encode_dofa_pooled(model, xb[:, 0:4], LISS3_ONLY_WAVELENGTHS)
            es = encode_dofa_pooled(model, xb[:, 4:6], EOS04_ONLY_WAVELENGTHS)
        zo_list.append(eo.float().cpu().numpy())
        zs_list.append(es.float().cpu().numpy())
    return np.concatenate(zo_list, axis=0), np.concatenate(zs_list, axis=0)


def _run_ssl_stage(
    model: DOFASegmenter,
    x_train: np.ndarray,
    proj_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float]]]:
    """Unlabeled SAR-optical symmetric InfoNCE adaptation on train-city chips ONLY."""
    # Freeze everything except backbone LoRA parameters + projection heads
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params = []
    for name, p in model.blocks.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            p.requires_grad_(True)
            lora_params.append(p)
    if not lora_params:
        raise RuntimeError("No LoRA parameters found for SSL adaptation")

    proj_opt = CrossModalProjectionHead(model.embed_dim, proj_dim=proj_dim).to(device)
    proj_sar = CrossModalProjectionHead(model.embed_dim, proj_dim=proj_dim).to(device)
    params = lora_params + list(proj_opt.parameters()) + list(proj_sar.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    eff_bs = max(2, min(batch_size, len(x_train)))
    dl = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=eff_bs, shuffle=True, drop_last=(len(x_train) > eff_bs))

    history: list[dict[str, float]] = []
    for ep in range(epochs):
        model.train()
        proj_opt.train()
        proj_sar.train()
        losses, o2s_accs, s2o_accs, pos_c = [], [], [], []
        for (xb,) in dl:
            if xb.shape[0] < 2:
                continue
            xo, xs = paired_ssl_augment(xb[:, 0:4].to(device), xb[:, 4:6].to(device))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                eo = encode_dofa_pooled(model, xo, LISS3_ONLY_WAVELENGTHS)
                es = encode_dofa_pooled(model, xs, EOS04_ONLY_WAVELENGTHS)
                zo = proj_opt(eo)
                zs = proj_sar(es)
                scale = 0.5 * (proj_opt.logit_scale() + proj_sar.logit_scale())
                loss, diag = symmetric_infonce_loss(zo, zs, scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
            o2s_accs.append(diag["acc_o2s"])
            s2o_accs.append(diag["acc_s2o"])
            pos_c.append(diag["pos_cos"])
        sched.step()
        history.append(
            {
                "epoch": ep + 1,
                "loss": round(float(np.mean(losses)), 5) if losses else 0.0,
                "acc_o2s": round(float(np.mean(o2s_accs)), 5) if o2s_accs else 0.0,
                "acc_s2o": round(float(np.mean(s2o_accs)), 5) if s2o_accs else 0.0,
                "pos_cos": round(float(np.mean(pos_c)), 5) if pos_c else 0.0,
            }
        )
    return extract_lora_state(model), history


def _train_and_eval_variant(
    variant: str,
    preset: str,
    lora_r: int,
    ckpt_path: Path | None,
    ssl_lora_state: dict[str, torch.Tensor] | None,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    w_te: np.ndarray,
    v_te: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    cloud_drop_prob: float,
    device: str,
    l4_pack: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    adaptation = "lora" if (ssl_lora_state is not None or variant == "dofa_ssl_lora") else "frozen_probe"
    model, _ = _build_dofa(preset, adaptation=adaptation, lora_r=lora_r, ckpt_path=ckpt_path, device=device)
    if ssl_lora_state is not None:
        load_lora_state(model, ssl_lora_state)

    # Pure SSL probe keeps the SSL-adapted LoRA adapters frozen; ssl_lora fine-tunes them
    if variant == "dofa_ssl_probe":
        for name, p in model.blocks.named_parameters():
            if "lora_a" in name or "lora_b" in name:
                p.requires_grad_(False)

    cw = compute_class_weights(y_tr, num_classes=NUM_CLASSES)
    criterion = BalancedCEDiceLoss(class_weights=cw).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)

    best_miou, best_sd = -1.0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            drop = torch.rand(xb.shape[0], device=device) < cloud_drop_prob
            if drop.any():
                xb = xb.clone()
                xb[drop, 0:4] = 0.0
                xb[drop, 6:7] = 0.0
            aux = xb[:, [7, 8, 6], :, :]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                logits = model(xb[:, 0:6], LISS3_EOS04_WAVELENGTHS, aux_dem_mask=aux)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        sched.step()
        if (ep + 1) % max(1, min(4, epochs)) == 0 or ep == epochs - 1:
            model.eval()
            vp = []
            with torch.no_grad():
                for s in range(0, len(x_va), batch_size):
                    xb = torch.from_numpy(x_va[s : s + batch_size]).to(device)
                    vp.append(model(xb[:, 0:6], LISS3_EOS04_WAVELENGTHS, aux_dem_mask=xb[:, [7, 8, 6]]).argmax(dim=1).cpu().numpy())
            vm = compute_multiclass_metrics(np.concatenate(vp), y_va, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
            if vm["miou"] > best_miou:
                best_miou = vm["miou"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    @torch.no_grad()
    def _infer(x_arr: np.ndarray, force_cloud: bool = False) -> np.ndarray:
        outs = []
        for s in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(x_arr[s : s + batch_size]).to(device)
            if force_cloud:
                xb = xb.clone()
                xb[:, 0:4] = 0.0
                xb[:, 6:7] = 0.0
            outs.append(model(xb[:, 0:6], LISS3_EOS04_WAVELENGTHS, aux_dem_mask=xb[:, [7, 8, 6]]).cpu().numpy())
        return np.concatenate(outs, axis=0)

    va_logits = np.moveaxis(_infer(x_va), 1, -1)
    temp = float(fit_temperature_scaling(va_logits[:, ::4, ::4, :], y_va[:, ::4, ::4]))
    te_logits = _infer(x_te)
    te_preds = te_logits.argmax(axis=1)
    m = compute_multiclass_metrics(te_preds, y_te, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
    te_nhwk = np.moveaxis(te_logits, 1, -1)
    cal_pre = compute_ece_and_brier(torch.softmax(torch.from_numpy(te_nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy(), y_te[:, ::4, ::4])
    cal_post = compute_ece_and_brier(torch.softmax(torch.from_numpy(te_nhwk[:, ::4, ::4, :] / max(temp, 1e-4)).float(), dim=-1).numpy(), y_te[:, ::4, ::4])
    ci = bootstrap_chip_ci([compute_multiclass_metrics(te_preds[j], y_te[j], num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)["miou"] for j in range(len(y_te))])

    cl_preds = _infer(x_te, force_cloud=True).argmax(axis=1)
    cm = compute_multiclass_metrics(cl_preds, y_te, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
    m_occ = np.zeros_like(v_te, dtype=np.uint8)
    occ_wc = compute_occluded_water_metrics((cl_preds == WATER_CLASS_IDX).astype(np.uint8), (y_te == WATER_CLASS_IDX).astype(np.uint8), v_te, m_occ)
    occ_mndwi = compute_occluded_water_metrics((cl_preds == WATER_CLASS_IDX).astype(np.uint8), w_te, v_te, m_occ)

    out: dict[str, Any] = {
        **m,
        "temperature": round(temp, 4),
        "calibration_pre": cal_pre,
        "calibration_post": cal_post,
        "miou_bootstrap_ci": ci,
        "cloud_100": {
            "miou": cm["miou"],
            "wc_water_iou": occ_wc["occluded_only"]["iou"],
            "mndwi_water_iou": occ_mndwi["occluded_only"]["iou"],
        },
        "trainable_summary": model.trainable_parameter_summary(),
    }
    if l4_pack is not None:
        lx, ly = l4_pack
        l4_outs = []
        with torch.no_grad():
            for s in range(0, len(lx), batch_size):
                xb = torch.from_numpy(lx[s : s + batch_size]).to(device)
                l4_outs.append(model(xb[:, 0:5], LISS4_EOS04_WAVELENGTHS, aux_dem_mask=xb[:, [6, 7, 5]]).cpu().numpy())
        l4_logits = np.concatenate(l4_outs, axis=0)
        l4_preds = l4_logits.argmax(axis=1)
        l4_m = compute_multiclass_metrics(l4_preds, ly, num_classes=NUM_CLASSES, class_names=LULC_CLASS_NAMES)
        l4_nhwk = np.moveaxis(l4_logits, 1, -1)
        l4_cal = compute_ece_and_brier(torch.softmax(torch.from_numpy(l4_nhwk[:, ::4, ::4, :]).float(), dim=-1).numpy(), ly[:, ::4, ::4])
        out["liss4_zeroshot"] = {
            **l4_m,
            "calibration_pre": l4_cal,
            "n_test_chips": int(len(lx)),
            "grid_m": 5.0,
            "native_gsd_note": "~5.8 m native LISS-4 GSD on 5.0 m Bhoonidhi UTM product grid",
        }
    return out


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

    print(f"Loading {len(chips)} LISS-3 + EOS-04 + DEM chips...")
    x_all, y_all, w_all, v_all = _load_chips_arrays(chips, npz_root)

    l4_pack: tuple[np.ndarray, np.ndarray] | None = None
    if args.liss4_manifest.exists():
        l4_m = json.loads(args.liss4_manifest.read_text(encoding="utf-8"))
        l4_root = args.liss4_manifest.resolve().parent
        lxs, lys = [], []
        for c in l4_m["chips"]:
            s = load_liss4_chip_npz(l4_root / c["npz_path"])
            t = s["lulc_mask"].astype(np.int64) - 1
            vm = s["valid_mask"].astype(np.uint8)
            t = np.where((vm > 0) & (t >= 0) & (t < NUM_CLASSES), t, -1)
            lxs.append(np.nan_to_num(s["tensor"], nan=0.0))
            lys.append(t)
        l4_pack = (np.stack(lxs, axis=0).astype(np.float32), np.stack(lys, axis=0).astype(np.int64))
        print(f"Loaded {len(lxs)} Bengaluru LISS-4 zero-shot chips (5.0 m UTM grid / ~5.8 m native GSD).")

    req_folds = {f.strip() for f in args.folds.split(",") if f.strip()}
    fold_names = [f for f in manifest["folds"].keys() if (not req_folds or f in req_folds)]
    variants = ("dofa_frozen_probe", "dofa_ssl_probe", "dofa_ssl_lora")

    folds_out: dict[str, Any] = {}
    ckpt_info_saved: dict[str, Any] | None = None

    for fold_name in fold_names:
        fold = manifest["folds"][fold_name]
        cap = args.max_chips_per_split
        tr_idx = [id_to_idx[cid] for cid in fold["train_ids"]][: cap or None]
        va_idx = [id_to_idx[cid] for cid in fold["val_ids"]][: cap or None]
        te_idx = [id_to_idx[cid] for cid in fold["test_ids"]][: cap or None]

        # 1. Pretrained cross-modal retrieval baseline on held-out test city
        ssl_model, ckpt_info = _build_dofa(args.dofa_preset, adaptation="lora", lora_r=args.lora_r, ckpt_path=args.dofa_ckpt, device=device)
        ckpt_info_saved = ckpt_info
        zo_pre, zs_pre = _extract_paired_embeddings(ssl_model, x_all[te_idx], args.ssl_batch_size, device)
        ret_pre = compute_cross_modal_retrieval(zo_pre, zs_pre, cities=[chips[i]["city"] for i in te_idx])

        # 2. Unlabeled SAR-optical InfoNCE SSL adaptation (train cities ONLY)
        ssl_lora_state, ssl_hist = _run_ssl_stage(
            ssl_model,
            x_all[tr_idx],
            proj_dim=args.proj_dim,
            epochs=args.ssl_epochs,
            batch_size=args.ssl_batch_size,
            lr=args.ssl_lr,
            device=device,
        )
        zo_post, zs_post = _extract_paired_embeddings(ssl_model, x_all[te_idx], args.ssl_batch_size, device)
        ret_post = compute_cross_modal_retrieval(zo_post, zs_post, cities=[chips[i]["city"] for i in te_idx])
        del ssl_model
        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[{fold_name}] SSL InfoNCE loss {ssl_hist[0]['loss']:.3f}->{ssl_hist[-1]['loss']:.3f} | "
            f"test O2S R@5 {ret_pre['o2s_r5']:.3f}->{ret_post['o2s_r5']:.3f} | "
            f"pos_cos {ret_pre['pos_cos_mean']:.3f}->{ret_post['pos_cos_mean']:.3f}"
        )

        # 3. Controlled downstream 3-way evaluation
        fold_vars: dict[str, Any] = {}
        l4_this = l4_pack if fold_name == "test_bengaluru" else None
        for v in variants:
            res = _train_and_eval_variant(
                variant=v,
                preset=args.dofa_preset,
                lora_r=args.lora_r,
                ckpt_path=args.dofa_ckpt,
                ssl_lora_state=(None if v == "dofa_frozen_probe" else ssl_lora_state),
                x_tr=x_all[tr_idx],
                y_tr=y_all[tr_idx],
                x_va=x_all[va_idx],
                y_va=y_all[va_idx],
                x_te=x_all[te_idx],
                y_te=y_all[te_idx],
                w_te=w_all[te_idx],
                v_te=v_all[te_idx],
                epochs=args.ft_epochs,
                batch_size=args.ft_batch_size,
                lr=args.ft_lr,
                cloud_drop_prob=args.cloud_drop_prob,
                device=device,
                l4_pack=l4_this,
            )
            fold_vars[v] = res
            l4_s = f" | LISS-4={res['liss4_zeroshot']['miou']:.4f} (w={res['liss4_zeroshot']['per_class']['water_wetland']['iou']:.3f})" if "liss4_zeroshot" in res else ""
            print(f"  [{v}] mIoU={res['miou']:.4f} | mF1={res['mf1']:.4f} | ECE={res['calibration_pre']['ece']:.4f} | cloud={res['cloud_100']['miou']:.4f}{l4_s}")

        folds_out[fold_name] = {
            "ssl_history": ssl_hist,
            "retrieval_pre": ret_pre,
            "retrieval_post": ret_post,
            "variants": fold_vars,
        }

    # Aggregate 5-fold summary across variants
    summary: dict[str, Any] = {"models": {}, "cross_modal_retrieval_test": {}}
    for v in variants:
        vs = [folds_out[f]["variants"][v] for f in fold_names]
        wc_vals = [x["cloud_100"]["wc_water_iou"] for x in vs if x["cloud_100"]["wc_water_iou"] is not None]
        l4_v = next((x["liss4_zeroshot"] for x in vs if "liss4_zeroshot" in x), None)
        summary["models"][v] = {
            "miou_mean": round(float(np.mean([x["miou"] for x in vs])), 6),
            "mf1_mean": round(float(np.mean([x["mf1"] for x in vs])), 6),
            "ece_pre_mean": round(float(np.mean([x["calibration_pre"]["ece"] for x in vs])), 6),
            "ece_post_mean": round(float(np.mean([x["calibration_post"]["ece"] for x in vs])), 6),
            "cloud_100_miou_mean": round(float(np.mean([x["cloud_100"]["miou"] for x in vs])), 6),
            "cloud_100_wc_water_iou_mean": round(float(np.mean(wc_vals)), 6) if wc_vals else None,
            "liss4_zeroshot_miou": l4_v["miou"] if l4_v else None,
            "liss4_zeroshot_water_iou": l4_v["per_class"]["water_wetland"]["iou"] if l4_v else None,
            "liss4_zeroshot_ece": l4_v["calibration_pre"]["ece"] if l4_v else None,
        }

    summary["cross_modal_retrieval_test"] = {
        "pre_o2s_r1_mean": round(float(np.mean([folds_out[f]["retrieval_pre"]["o2s_r1"] for f in fold_names])), 6),
        "post_o2s_r1_mean": round(float(np.mean([folds_out[f]["retrieval_post"]["o2s_r1"] for f in fold_names])), 6),
        "pre_o2s_r5_mean": round(float(np.mean([folds_out[f]["retrieval_pre"]["o2s_r5"] for f in fold_names])), 6),
        "post_o2s_r5_mean": round(float(np.mean([folds_out[f]["retrieval_post"]["o2s_r5"] for f in fold_names])), 6),
        "pre_s2o_r5_mean": round(float(np.mean([folds_out[f]["retrieval_pre"]["s2o_r5"] for f in fold_names])), 6),
        "post_s2o_r5_mean": round(float(np.mean([folds_out[f]["retrieval_post"]["s2o_r5"] for f in fold_names])), 6),
        "pre_pos_cos_mean": round(float(np.mean([folds_out[f]["retrieval_pre"]["pos_cos_mean"] for f in fold_names])), 6),
        "post_pos_cos_mean": round(float(np.mean([folds_out[f]["retrieval_post"]["pos_cos_mean"] for f in fold_names])), 6),
    }

    report = {
        "schema_version": "1.1",
        "experiment": "dofa_sar_optical_contrastive_ssl_loco",
        "dofa_preset": args.dofa_preset,
        "weights_loaded": bool(ckpt_info_saved is not None),
        "ckpt_info": ckpt_info_saved,
        "ssl_config": {
            "lora_r": args.lora_r,
            "proj_dim": args.proj_dim,
            "ssl_epochs": args.ssl_epochs,
            "ssl_batch_size": args.ssl_batch_size,
            "ssl_lr": args.ssl_lr,
            "ft_epochs": args.ft_epochs,
            "ft_batch_size": args.ft_batch_size,
            "ft_lr": args.ft_lr,
            "cloud_drop_prob": args.cloud_drop_prob,
            "leakage_guard": "SSL InfoNCE trains strictly on fold train_ids (zero val/test pixels, zero LULC labels)",
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "folds": folds_out,
        "summary": summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== DOFA SAR-OPTICAL SSL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
