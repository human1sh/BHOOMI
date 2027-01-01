"""Offline CPU unit tests for paired 5-fold statistical audit and Clay 2x2 LISS-4 ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.run_clay_liss4_ablation import (
    build_2x2_decomposition,
    downsample_liss4_to_24m,
    drop_swir_band,
)
from scripts.run_stat_audit import paired_fold_comparison, run_audit

ROOT = Path(__file__).resolve().parents[1]


def test_paired_fold_comparison_math() -> None:
    a = [0.3567, 0.3401, 0.3332, 0.3954, 0.4021]
    b = [0.3488, 0.3516, 0.3278, 0.3849, 0.3464]
    res = paired_fold_comparison(a, b, higher_is_better=True, n_boot=2000, seed=42)
    assert res["n_folds"] == 5
    assert res["wins_a_of_n"] == "4/5"
    assert abs(res["mean_diff_a_minus_b"] - 0.0136) < 1e-4
    assert abs(res["t_stat"] - 1.2094) < 0.02
    assert res["significant_p05"] is False

    # ECE comparison where lower is better
    ece_clay = [0.0096, 0.0476, 0.0236, 0.0588, 0.0557]
    ece_rf = [0.1275, 0.0504, 0.2040, 0.2045, 0.0368]
    res_e = paired_fold_comparison(ece_clay, ece_rf, higher_is_better=False, n_boot=2000, seed=42)
    assert res_e["mean_diff_a_minus_b"] < 0.0
    assert res_e["wins_a_of_n"] == "4/5"


def test_run_audit_on_live_bhoomi_reports() -> None:
    rep = run_audit(ROOT / "outputs" / "reports", out_json=None)
    assert rep["paired_miou_tests"]["clay_fold_phys_vs_rf"]["wins_a_of_n"] == "5/5"
    assert rep["paired_miou_tests"]["clay_fold_phys_vs_dofa_lora"]["wins_a_of_n"] == "5/5"
    assert rep["paired_ece_tests"]["clay_fold_phys_vs_unet"]["wins_a_of_n"] == "5/5"


def test_clay_2x2_ablation_helpers_and_telescoping() -> None:
    opt4 = np.arange(4 * 48 * 48, dtype=np.float32).reshape(4, 48, 48)
    opt3 = drop_swir_band(opt4)
    assert opt3.shape == (3, 48, 48)
    assert np.array_equal(opt3, opt4[:3])

    # High-frequency checkerboard at 5 m must be heavily smoothed by 24 m area downsampling
    yy, xx = np.indices((48, 48))
    checker = ((xx + yy) % 2).astype(np.float32)
    l4 = np.stack([checker, checker * 2.0, np.ones_like(checker)], axis=0)
    vm = np.ones((48, 48), dtype=bool)
    vm[0, 0] = False
    ds = downsample_liss4_to_24m(l4, valid_mask=vm, src_gsd_m=5.0, dst_gsd_m=24.0)
    assert ds.shape == (3, 48, 48)
    assert ds[:, 0, 0].sum() == 0.0
    assert float(ds[0, 10:38, 10:38].std()) < 0.05  # checkerboard averaged out to ~0.5
    assert abs(float(ds[2, 10:38, 10:38].mean()) - 1.0) < 1e-4

    decomp = build_2x2_decomposition(
        {
            "liss3_4b_24m": {"miou": 0.3401},
            "liss3_3b_24m": {"miou": 0.2901},
            "liss4_3b_24m": {"miou": 0.2301},
            "liss4_3b_5m": {"miou": 0.1609},
        }
    )
    assert abs(decomp["delta_swir_miou"] - (-0.05)) < 1e-6
    assert abs(decomp["delta_sensor_and_footprint_miou"] - (-0.06)) < 1e-6
    assert abs(decomp["delta_gsd_24m_to_5m_miou"] - (-0.0692)) < 1e-6
    assert abs(decomp["telescoping_residual"]) < 1e-8
