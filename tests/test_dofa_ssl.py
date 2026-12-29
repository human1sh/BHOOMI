"""Offline CPU unit tests for BHOOMI v1.1 upgrades (DOFA SSL & Clay norm modes)."""

from __future__ import annotations

import numpy as np
import torch

from scripts.run_clay_loco import _normalize_optical_chip
from src.models.dofa_geofm import DOFASegmenter, EOS04_ONLY_WAVELENGTHS, LISS3_ONLY_WAVELENGTHS
from src.models.dofa_ssl import (
    CrossModalProjectionHead,
    compute_cross_modal_retrieval,
    encode_dofa_pooled,
    extract_lora_state,
    load_lora_state,
    paired_ssl_augment,
    symmetric_infonce_loss,
)


def test_symmetric_infonce_gradient_and_identity() -> None:
    torch.manual_seed(0)
    z_opt = torch.randn(6, 32, requires_grad=True)
    z_sar = torch.randn(6, 32, requires_grad=True)
    scale = torch.tensor(10.0)
    loss, diag = symmetric_infonce_loss(z_opt, z_sar, scale)
    assert torch.isfinite(loss)
    loss.backward()
    assert z_opt.grad is not None and z_sar.grad is not None
    assert 0.0 <= diag["acc_o2s"] <= 1.0
    assert 0.0 <= diag["acc_s2o"] <= 1.0

    # Perfect identity pairs should achieve near-zero loss and 100% accuracy
    z_id = torch.eye(6)
    loss_id, diag_id = symmetric_infonce_loss(z_id, z_id, torch.tensor(15.0))
    assert float(loss_id.item()) < 0.01
    assert diag_id["acc_o2s"] == 1.0
    assert diag_id["acc_s2o"] == 1.0
    assert abs(diag_id["pos_cos"] - 1.0) < 1e-5


def test_dofa_ssl_lora_roundtrip_and_isolation() -> None:
    torch.manual_seed(1)
    m_src = DOFASegmenter(preset="tiny", adaptation="lora", num_classes=5, lora_r=4)
    m_dst = DOFASegmenter(preset="tiny", adaptation="lora", num_classes=5, lora_r=4)
    # Perturb only LoRA weights in src
    with torch.no_grad():
        for name, p in m_src.blocks.named_parameters():
            if "lora_a" in name or "lora_b" in name:
                p.add_(0.25)

    state = extract_lora_state(m_src)
    assert state, "Expected non-empty LoRA state"
    assert all(("lora_a" in k or "lora_b" in k) for k in state.keys())
    loaded = load_lora_state(m_dst, state)
    assert loaded == len(state)
    dst_state = extract_lora_state(m_dst)
    for k in state:
        assert torch.allclose(state[k], dst_state[k])

    # Confirm forward encoding + projection head works on optical & SAR tokens
    xo = torch.randn(3, 4, 64, 64)
    xs = torch.randn(3, 2, 64, 64)
    xo_aug, xs_aug = paired_ssl_augment(xo, xs)
    assert xo_aug.shape == xo.shape and xs_aug.shape == xs.shape
    eo = encode_dofa_pooled(m_dst, xo_aug, LISS3_ONLY_WAVELENGTHS)
    es = encode_dofa_pooled(m_dst, xs_aug, EOS04_ONLY_WAVELENGTHS)
    assert eo.shape == (3, m_dst.embed_dim) and es.shape == (3, m_dst.embed_dim)
    head = CrossModalProjectionHead(m_dst.embed_dim, proj_dim=32)
    loss, _ = symmetric_infonce_loss(head(eo), head(es), head.logit_scale())
    assert torch.isfinite(loss)


def test_cross_modal_retrieval_metrics() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(size=(8, 16)).astype(np.float32)
    res = compute_cross_modal_retrieval(z, z, cities=["bengaluru"])
    assert res["n_pairs"] == 8
    assert res["o2s_r1"] == 1.0
    assert res["s2o_r1"] == 1.0
    assert res["o2s_r5"] == 1.0
    assert abs(res["pos_cos_mean"] - 1.0) < 1e-5


def test_clay_fixed_physical_preserves_dark_vs_bright_contrast() -> None:
    vm = np.ones((16, 16), dtype=bool)
    dark_water = np.full((3, 16, 16), 40.0, dtype=np.float32)
    bright_soil = np.full((3, 16, 16), 190.0, dtype=np.float32)

    # Under per-chip z-score, uniform dark and bright chips collapse to the exact same zero tensor!
    dw_z = _normalize_optical_chip(dark_water, vm, norm_mode="per_chip_zscore")
    bs_z = _normalize_optical_chip(bright_soil, vm, norm_mode="per_chip_zscore")
    assert np.allclose(dw_z, bs_z, atol=1e-5)

    # Under fixed physical scaling, dark water stays strongly separated from bright soil.
    dw_p = _normalize_optical_chip(dark_water, vm, norm_mode="fixed_physical")
    bs_p = _normalize_optical_chip(bright_soil, vm, norm_mode="fixed_physical")
    assert float(dw_p.mean()) < -1.0
    assert float(bs_p.mean()) > 1.0
    assert float((bs_p - dw_p).mean()) > 3.0

    # Fold-physical mode accepts custom train-fold stats cleanly (3-band LISS-4 slices first 3)
    mu = np.array([0.4, 0.35, 0.65, 0.45], dtype=np.float32)
    sd = np.array([0.1, 0.1, 0.15, 0.18], dtype=np.float32)
    dw_fp = _normalize_optical_chip(dark_water, vm, norm_mode="bengaluru_fold_physical", band_mean=mu, band_std=sd)
    assert dw_fp.shape == (3, 16, 16)
    assert np.isfinite(dw_fp).all()
