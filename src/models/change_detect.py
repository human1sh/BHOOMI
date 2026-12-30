"""Training-free bi-temporal DOFA feature-difference & EOS-04 SAR delta detector.

Implements a lightweight SpotDiff-style multi-scale sliding-window detector:
  1. Extracts normalized dense ViT patch tokens from ``DOFASegmenter`` (frozen).
  2. Computes cosine feature distance ``1 - cos(f_t1, f_t2)`` per window scale,
     bilinearly upsampling patch maps back to pixel resolution and averaging
     overlapping window predictions to suppress seam artifacts.
  3. Optionally fuses calibrated C-band ``EOS-04`` backscatter delta (``|Δσ⁰_dB|``)
     and optical spectral index delta (``|ΔMNDWI|``, ``|ΔNDVI|``) weighted by the
     joint clear-sky mask ``m_opt`` so cloud-occluded pixels gracefully fall back
     to SAR change cues.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.models.dofa_geofm import DOFASegmenter, _interpolate_pos_embed


@torch.no_grad()
def extract_dofa_patch_features(
    model: DOFASegmenter,
    x_chw: np.ndarray | torch.Tensor,
    wavelengths: Sequence[float],
    device: str | torch.device = "cpu",
    tap_layer: int | None = None,
) -> torch.Tensor:
    """Extract L2-normalized dense ViT patch features ``(C, H_p, W_p)`` from ``DOFASegmenter``."""
    model.eval()
    if isinstance(x_chw, np.ndarray):
        x_t = torch.from_numpy(np.asarray(x_chw, dtype=np.float32)).unsqueeze(0)
    else:
        x_t = x_chw.unsqueeze(0) if x_chw.ndim == 3 else x_chw
    x_t = x_t.to(device=device, dtype=torch.float32)

    b = x_t.shape[0]
    tokens, patch_hw = model.patch_embed(x_t, wavelengths)
    pe_patch = _interpolate_pos_embed(
        model.pos_embed[:, 1:, :], model.default_grid_hw, patch_hw
    ).to(dtype=tokens.dtype)
    z = tokens + pe_patch
    cls_tok = (model.cls_token + model.pos_embed[:, :1, :]).to(dtype=tokens.dtype).expand(b, -1, -1)
    z = torch.cat([cls_tok, z], dim=1)

    stop_idx = (model.depth - 1) if tap_layer is None else max(0, min(int(tap_layer), model.depth - 1))
    for idx, blk in enumerate(model.blocks):
        z = blk(z)
        if idx == stop_idx:
            break

    patch_tok = model.norm(z[:, 1:, :]) if stop_idx == model.depth - 1 else z[:, 1:, :]
    feat = patch_tok.transpose(1, 2).reshape(b, model.embed_dim, patch_hw[0], patch_hw[1])
    feat = F.normalize(feat, dim=1, eps=1e-6)
    return feat[0].detach().cpu() if b == 1 else feat.detach().cpu()


def _window_starts(length: int, win: int, stride: int) -> list[int]:
    if length <= win:
        return [0]
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return starts


@torch.no_grad()
def multiscale_dofa_feature_diff(
    model: DOFASegmenter,
    opt_t1: np.ndarray,
    opt_t2: np.ndarray,
    wavelengths: Sequence[float],
    window_sizes: Sequence[int] = (64, 128),
    stride_ratio: float = 0.5,
    device: str | torch.device = "cpu",
    tap_layer: int | None = None,
) -> np.ndarray:
    """Compute multi-scale sliding-window cosine feature distance upsampled to ``(H, W)``."""
    x1 = np.asarray(opt_t1, dtype=np.float32)
    x2 = np.asarray(opt_t2, dtype=np.float32)
    if x1.shape != x2.shape or x1.ndim != 3:
        raise ValueError(f"Expected matching (C, H, W) arrays, got {x1.shape} vs {x2.shape}")
    _, h, w = x1.shape
    ps = int(model.patch_size)

    scale_maps: list[np.ndarray] = []
    for raw_win in window_sizes:
        win = max(ps, min(int(raw_win), min(h, w)))
        win = max(ps, (win // ps) * ps)
        stride = max(ps, int(round(win * float(stride_ratio))))

        acc = np.zeros((h, w), dtype=np.float64)
        cnt = np.zeros((h, w), dtype=np.float64)

        for r0 in _window_starts(h, win, stride):
            for c0 in _window_starts(w, win, stride):
                r1, c1 = min(h, r0 + win), min(w, c0 + win)
                sub1 = x1[:, r0:r1, c0:c1]
                sub2 = x2[:, r0:r1, c0:c1]
                f1 = extract_dofa_patch_features(model, sub1, wavelengths, device=device, tap_layer=tap_layer)
                f2 = extract_dofa_patch_features(model, sub2, wavelengths, device=device, tap_layer=tap_layer)
                cos_sim = (f1 * f2).sum(dim=0, keepdim=True).unsqueeze(0)
                dist = (1.0 - cos_sim).clamp(0.0, 2.0) * 0.5  # normalized to [0, 1]
                up = F.interpolate(dist, size=(r1 - r0, c1 - c0), mode="bilinear", align_corners=False)
                acc[r0:r1, c0:c1] += up[0, 0].numpy().astype(np.float64)
                cnt[r0:r1, c0:c1] += 1.0

        scale_maps.append((acc / np.maximum(cnt, 1e-6)).astype(np.float32))

    return np.mean(np.stack(scale_maps, axis=0), axis=0).astype(np.float32)


def compute_sar_backscatter_delta(
    sar_t1_db: np.ndarray,
    sar_t2_db: np.ndarray,
    valid_mask: np.ndarray | None = None,
    saturate_db: float = 12.0,
) -> dict[str, np.ndarray]:
    """Compute normalized C-band EOS-04 backscatter delta magnitude ``[0, 1]`` and signed ΔHH/ΔHV."""
    s1 = np.asarray(sar_t1_db, dtype=np.float32)
    s2 = np.asarray(sar_t2_db, dtype=np.float32)
    if s1.shape != s2.shape or s1.ndim != 3:
        raise ValueError(f"Expected matching (P, H, W) SAR dB arrays, got {s1.shape} vs {s2.shape}")

    diff = s2 - s1
    finite = np.all(np.isfinite(s1) & np.isfinite(s2), axis=0)
    mask = finite if valid_mask is None else (finite & np.asarray(valid_mask, dtype=bool))
    abs_mean = np.mean(np.abs(diff), axis=0)
    score = np.clip(abs_mean / max(float(saturate_db), 1e-6), 0.0, 1.0)
    score = np.where(mask, score, 0.0).astype(np.float32)
    return {
        "sar_delta_score": score,
        "sar_delta_db_mean": np.where(mask, np.mean(diff, axis=0), np.nan).astype(np.float32),
    }


def fuse_bitemporal_change_scores(
    opt_feat_diff: np.ndarray,
    sar_delta_score: np.ndarray | None = None,
    m_opt_joint: np.ndarray | None = None,
    opt_weight: float = 0.65,
    change_thresh: float = 0.25,
) -> dict[str, Any]:
    """Fuse optical DOFA feature distance with optional EOS-04 SAR delta using cloud gating."""
    opt_s = np.clip(np.asarray(opt_feat_diff, dtype=np.float32), 0.0, 1.0)
    h, w = opt_s.shape
    if m_opt_joint is None:
        m_opt = np.isfinite(opt_s).astype(np.float32)
    else:
        m_opt = np.asarray(m_opt_joint, dtype=np.float32)

    if sar_delta_score is None:
        fused = np.where(m_opt > 0.5, opt_s, 0.0).astype(np.float32)
    else:
        sar_s = np.clip(np.asarray(sar_delta_score, dtype=np.float32), 0.0, 1.0)
        w_opt = float(opt_weight) * (m_opt > 0.5).astype(np.float32)
        w_sar = np.where(m_opt > 0.5, 1.0 - float(opt_weight), 1.0).astype(np.float32)
        fused = ((w_opt * np.nan_to_num(opt_s, nan=0.0)) + (w_sar * np.nan_to_num(sar_s, nan=0.0))) / np.maximum(
            w_opt + w_sar, 1e-6
        )
        fused = fused.astype(np.float32)

    change_mask = (fused >= float(change_thresh)).astype(np.uint8)
    return {
        "fused_score": fused,
        "change_mask": change_mask,
        "change_fraction": float(np.mean(change_mask)),
        "score_mean": float(np.mean(fused)),
        "score_p95": float(np.percentile(fused, 95.0)),
    }


def evaluate_binary_inundation_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray | None = None,
    threshold: float = 0.5,
    pixel_size_m: float = 24.0,
    n_ece_bins: int = 10,
) -> dict[str, float]:
    """Compute binary inundation / flood-mapping metrics including IoU, F1, FA/km², and ECE."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = (np.asarray(targets, dtype=np.int64).ravel() > 0).astype(np.int64)
    if valid_mask is None:
        mask = np.isfinite(p)
    else:
        mask = np.asarray(valid_mask, dtype=bool).ravel() & np.isfinite(p)

    p = np.clip(p[mask], 0.0, 1.0)
    y = y[mask]
    if p.size == 0:
        return {"iou": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "fa_per_km2": 0.0, "ece": 0.0}

    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    iou = tp / max(tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    area_km2 = max(p.size * (float(pixel_size_m) ** 2) / 1e6, 1e-9)
    fa_per_km2 = fp / area_km2

    # Binary Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, int(n_ece_bins) + 1)
    ece = 0.0
    for i in range(int(n_ece_bins)):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == int(n_ece_bins) - 1 else p < hi)
        if np.any(in_bin):
            ece += (float(np.sum(in_bin)) / p.size) * abs(float(np.mean(y[in_bin])) - float(np.mean(p[in_bin])))

    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "fa_per_km2": float(fa_per_km2),
        "ece": float(ece),
        "pos_pixels": int(np.sum(y)),
        "valid_pixels": int(p.size),
    }
