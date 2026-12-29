"""Offline unit tests for SpotDiff-style DOFA change detection & Lens-style patch retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.change_detect import (
    compute_sar_backscatter_delta,
    extract_dofa_patch_features,
    fuse_bitemporal_change_scores,
    multiscale_dofa_feature_diff,
)
from src.models.dofa_geofm import DOFASegmenter, LISS3_ONLY_WAVELENGTHS
from src.models.patch_retrieval import ByteQuantizedPatchIndex


def test_dofa_multiscale_diff_identity_and_step_change() -> None:
    rng = np.random.default_rng(42)
    model = DOFASegmenter(preset="tiny", adaptation="frozen_probe", use_dem_gate=False, img_size=64)
    opt_t1 = rng.uniform(0.1, 0.5, size=(4, 96, 96)).astype(np.float32)

    feat = extract_dofa_patch_features(model, opt_t1[:, :64, :64], LISS3_ONLY_WAVELENGTHS)
    assert feat.shape == (model.embed_dim, 4, 4)

    self_diff = multiscale_dofa_feature_diff(
        model, opt_t1, opt_t1, LISS3_ONLY_WAVELENGTHS, window_sizes=(64,), stride_ratio=0.5
    )
    assert self_diff.shape == (96, 96)
    assert float(np.max(self_diff)) < 1e-5

    opt_t2 = opt_t1.copy()
    opt_t2[:, 16:48, 16:48] += 1.2
    step_diff = multiscale_dofa_feature_diff(
        model, opt_t1, opt_t2, LISS3_ONLY_WAVELENGTHS, window_sizes=(64,), stride_ratio=0.5
    )
    changed_mean = float(np.mean(step_diff[20:44, 20:44]))
    unchanged_corner = float(np.mean(step_diff[72:96, 72:96]))
    assert changed_mean > unchanged_corner + 0.01


def test_sar_delta_and_cloud_gated_fusion() -> None:
    sar_t1 = np.full((2, 32, 32), -10.0, dtype=np.float32)
    sar_t2 = sar_t1.copy()
    sar_t2[:, 8:24, 8:24] = -22.0  # 12 dB drop (flooded / water expansion)

    res_sar = compute_sar_backscatter_delta(sar_t1, sar_t2, saturate_db=12.0)
    assert np.allclose(res_sar["sar_delta_score"][8:24, 8:24], 1.0, atol=1e-5)
    assert np.allclose(res_sar["sar_delta_score"][:8, :8], 0.0, atol=1e-5)

    # Under 100% cloud cover (m_opt == 0), fusion must fall back strictly to SAR delta
    opt_diff = np.zeros((32, 32), dtype=np.float32)
    m_opt = np.zeros((32, 32), dtype=np.float32)
    fused = fuse_bitemporal_change_scores(opt_diff, res_sar["sar_delta_score"], m_opt_joint=m_opt, change_thresh=0.5)
    assert np.allclose(fused["fused_score"], res_sar["sar_delta_score"], atol=1e-5)
    assert fused["change_fraction"] == pytest.approx(0.25, abs=1e-5)


def test_byte_quantized_patch_retrieval_strips_bias_and_compresses() -> None:
    rng = np.random.default_rng(123)
    dim = 64
    # Create 3 distinct semantic clusters + a strong shared positional bias direction
    bias_dir = rng.normal(size=(dim,)).astype(np.float32)
    bias_dir /= np.linalg.norm(bias_dir)
    centers = rng.normal(size=(3, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    embs = []
    ids = []
    meta = []
    cities = ["anantapur", "bengaluru", "jaipur", "patna", "vizianagaram"]
    for cid in range(3):
        for i in range(6):
            vec = 3.0 * bias_dir + 0.8 * centers[cid] + 0.05 * rng.normal(size=(dim,)).astype(np.float32)
            embs.append(vec)
            ids.append(f"c{cid}_i{i}")
            meta.append({"cluster": cid, "city": cities[i % len(cities)]})
    emb_arr = np.stack(embs, axis=0)

    index = ByteQuantizedPatchIndex(strip_top_k=1).fit(emb_arr, ids, metadata=meta)
    mem = index.memory_savings()
    assert mem["compression_ratio"] > 3.5

    # Query with cluster-0 vector, excluding its own city -> top matches must come from cluster 0
    hits = index.query(emb_arr[0], top_k=4, exclude_cities=[meta[0]["city"]])
    assert len(hits) == 4
    assert all(h["city"] != meta[0]["city"] for h in hits)
    assert all(h["metadata"]["cluster"] == 0 for h in hits)
    # Cosine scores remain monotonic and well-bounded
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
