"""SAR-Optical Cross-Modal Contrastive SSL Adaptation Helpers for DOFA.

Aligns unlabeled co-registered ISRO ResourceSat-2A LISS-3 (4-band optical) and
EOS-04 MRS (2-band C-band SAR) embeddings via symmetric CLIP/InfoNCE loss using
DOFA's dynamic wavelength patch embedding. Designed to run strictly per-fold on
LOCO training cities only (zero test-city pixels, zero LULC labels during SSL).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dofa_geofm import DOFASegmenter, _interpolate_pos_embed


def encode_dofa_pooled(
    model: DOFASegmenter,
    x_sensor: torch.Tensor,
    wavelengths: Sequence[float],
) -> torch.Tensor:
    """Return mean-pooled normalized patch embeddings (B, embed_dim) from DOFASegmenter."""
    b = x_sensor.shape[0]
    tokens, patch_hw = model.patch_embed(x_sensor, wavelengths)
    pe_patch = _interpolate_pos_embed(
        model.pos_embed[:, 1:, :], model.default_grid_hw, patch_hw
    ).to(dtype=tokens.dtype)
    x = tokens + pe_patch
    cls_tok = (model.cls_token + model.pos_embed[:, :1, :]).to(dtype=tokens.dtype).expand(b, -1, -1)
    x = torch.cat([cls_tok, x], dim=1)
    for blk in model.blocks:
        x = blk(x)
    x_norm = model.norm(x[:, 1:, :])
    return x_norm.mean(dim=1)


class CrossModalProjectionHead(nn.Module):
    """2-layer MLP projection head + learnable log-temperature for InfoNCE."""

    def __init__(self, embed_dim: int, proj_dim: int = 256, init_temp: float = 0.07) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(feat), dim=-1)

    def logit_scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(min=1.0, max=50.0)


def symmetric_infonce_loss(
    z_opt: torch.Tensor,
    z_sar: torch.Tensor,
    logit_scale: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute bidirectional CLIP/InfoNCE loss between L2-normalized optical & SAR pairs."""
    if z_opt.shape != z_sar.shape:
        raise ValueError(f"Mismatched embedding shapes: {tuple(z_opt.shape)} vs {tuple(z_sar.shape)}")
    if z_opt.shape[0] < 2:
        raise ValueError("InfoNCE requires batch size >= 2")

    z_o = F.normalize(z_opt.float(), dim=-1)
    z_s = F.normalize(z_sar.float(), dim=-1)
    scale = logit_scale.float().clamp(min=1.0, max=50.0)
    logits = scale * (z_o @ z_s.T)
    labels = torch.arange(z_o.shape[0], device=logits.device)

    loss_o2s = F.cross_entropy(logits, labels)
    loss_s2o = F.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_o2s + loss_s2o)

    with torch.no_grad():
        sim = z_o @ z_s.T
        pos = sim.diag().mean().item()
        eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
        neg = sim[~eye].mean().item()
        acc_o2s = (logits.argmax(dim=1) == labels).float().mean().item()
        acc_s2o = (logits.T.argmax(dim=1) == labels).float().mean().item()

    return loss, {
        "pos_cos": round(float(pos), 5),
        "neg_cos": round(float(neg), 5),
        "acc_o2s": round(float(acc_o2s), 5),
        "acc_s2o": round(float(acc_s2o), 5),
    }


def paired_ssl_augment(
    x_opt: torch.Tensor,
    x_sar: torch.Tensor,
    jitter_std: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared geometric flips/rotations + independent slight radiometric jitter."""
    if torch.rand(1).item() < 0.5:
        x_opt = torch.flip(x_opt, dims=[-1])
        x_sar = torch.flip(x_sar, dims=[-1])
    if torch.rand(1).item() < 0.5:
        x_opt = torch.flip(x_opt, dims=[-2])
        x_sar = torch.flip(x_sar, dims=[-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x_opt = torch.rot90(x_opt, k=k, dims=[-2, -1])
        x_sar = torch.rot90(x_sar, k=k, dims=[-2, -1])
    if jitter_std > 0:
        # Independent per-modality gain & noise prevent trivial brightness shortcutting
        opt_gain = 1.0 + (torch.rand((x_opt.shape[0], x_opt.shape[1], 1, 1), device=x_opt.device) - 0.5) * 0.12
        sar_gain = 1.0 + (torch.rand((x_sar.shape[0], x_sar.shape[1], 1, 1), device=x_sar.device) - 0.5) * 0.12
        x_opt = x_opt * opt_gain + torch.randn_like(x_opt) * jitter_std
        x_sar = x_sar * sar_gain + torch.randn_like(x_sar) * jitter_std
    return x_opt, x_sar


def extract_lora_state(model: DOFASegmenter) -> dict[str, torch.Tensor]:
    """Extract only LoRA adapter parameters from backbone attention blocks."""
    state: dict[str, torch.Tensor] = {}
    for name, param in model.blocks.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            state[name] = param.detach().cpu().clone()
    return state


def load_lora_state(model: DOFASegmenter, lora_state: dict[str, torch.Tensor]) -> int:
    """Copy saved LoRA adapter parameters into a matching DOFASegmenter."""
    named = dict(model.blocks.named_parameters())
    loaded = 0
    with torch.no_grad():
        for name, tensor in lora_state.items():
            if name not in named:
                raise KeyError(f"Missing LoRA parameter '{name}' in target model")
            named[name].copy_(tensor.to(device=named[name].device, dtype=named[name].dtype))
            loaded += 1
    return loaded


def compute_cross_modal_retrieval(
    z_opt: np.ndarray,
    z_sar: np.ndarray,
    cities: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate optical->SAR and SAR->optical Recall@1 / Recall@5 on paired chips."""
    if z_opt.shape != z_sar.shape or z_opt.ndim != 2:
        raise ValueError(f"Expected matching 2D matrices, got {z_opt.shape} and {z_sar.shape}")
    n = z_opt.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 chips for cross-modal retrieval")

    zo = z_opt.astype(np.float32)
    zs = z_sar.astype(np.float32)
    zo = zo / np.maximum(np.linalg.norm(zo, axis=1, keepdims=True), 1e-8)
    zs = zs / np.maximum(np.linalg.norm(zs, axis=1, keepdims=True), 1e-8)
    sim = zo @ zs.T

    def _recalls(mat: np.ndarray) -> tuple[float, float, float]:
        order = np.argsort(-mat, axis=1)
        gt = np.arange(mat.shape[0])[:, None]
        k5 = min(5, mat.shape[1])
        r1 = float(np.mean(order[:, :1] == gt))
        r5 = float(np.mean(np.any(order[:, :k5] == gt, axis=1)))
        # Mean cosine similarity between paired positive chips
        pos_mean = float(np.mean(np.diag(mat)))
        return r1, r5, pos_mean

    o2s_r1, o2s_r5, pos_cos = _recalls(sim)
    s2o_r1, s2o_r5, _ = _recalls(sim.T)
    res: dict[str, Any] = {
        "n_pairs": int(n),
        "o2s_r1": round(o2s_r1, 6),
        "o2s_r5": round(o2s_r5, 6),
        "s2o_r1": round(s2o_r1, 6),
        "s2o_r5": round(s2o_r5, 6),
        "pos_cos_mean": round(pos_cos, 6),
    }
    if cities is not None:
        res["cities"] = sorted({str(c) for c in cities})
    return res
