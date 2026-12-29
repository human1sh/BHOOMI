"""Offline unit tests for STAC 1.0.0 + COG + Zarr v3 + lazy Xarray/Dask loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from rasterio.crs import CRS

from scripts.export_stac_cog import export_stac_cog
from src.data.stac_loader import (
    check_cog_structure,
    list_stac_items,
    load_stac_batch_for_dofa,
    open_item_lazy,
    open_zarr_lazy,
    validate_stac_catalog,
    verify_stac_npz_parity,
)
from src.models.dofa_geofm import DOFASegmenter


def _make_synthetic_dataset(root: Path, n_per_city: int = 2, chip_size: int = 64) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    chips_dir = root / "chips"
    chips = []
    cities = {
        "anantapur": (32644, [120000.0, 1650000.0], [77.45, 14.90, 77.47, 14.92]),
        "bengaluru": (32643, [720000.0, 1430000.0], [77.05, 12.92, 77.07, 12.94]),
    }
    for city, (epsg, (x0, y0), bbox) in cities.items():
        cdir = chips_dir / city
        cdir.mkdir(parents=True, exist_ok=True)
        wkt = CRS.from_epsg(epsg).to_wkt()
        for i in range(n_per_city):
            cid = f"{city}_r{i * chip_size:05d}_c00000"
            npz_rel = f"{city}/{cid}.npz"
            opt_dn = rng.integers(50, 1800, size=(4, chip_size, chip_size), dtype=np.uint16)
            sar_db = rng.uniform(-22.0, -2.0, size=(2, chip_size, chip_size)).astype(np.float16)
            dem_m = rng.uniform(200.0, 700.0, size=(chip_size, chip_size)).astype(np.float16)
            slope_deg = rng.uniform(0.0, 12.0, size=(chip_size, chip_size)).astype(np.float16)
            valid = np.ones((chip_size, chip_size), dtype=np.uint8)
            valid[:2, :2] = 0
            lulc = rng.integers(1, 6, size=(chip_size, chip_size), dtype=np.uint8)
            water = (lulc == 5).astype(np.uint8)
            np.savez(
                chips_dir / npz_rel,
                opt_dn=opt_dn,
                sar_db=sar_db,
                dem_m=dem_m,
                slope_deg=slope_deg,
                valid_mask=valid,
                lulc_mask=lulc,
                water_mask=water,
            )
            utm_b = [x0 + i * chip_size * 24.0, y0, x0 + (i + 1) * chip_size * 24.0, y0 + chip_size * 24.0]
            chips.append(
                {
                    "chip_id": cid,
                    "city": city,
                    "row0": i * chip_size,
                    "col0": 0,
                    "chip_size": chip_size,
                    "crs": wkt,
                    "pixel_size_m": 24.0,
                    "utm_bounds": utm_b,
                    "wgs84_bounds": bbox,
                    "spatial_hash": f"hash{city[:2]}{i}",
                    "spatial_block": [0, i],
                    "valid_fraction": float(np.mean(valid > 0)),
                    "water_fraction": float(np.mean(water > 0)),
                    "npz_path": npz_rel,
                }
            )

    folds = {
        "test_anantapur": {
            "test_city": "anantapur",
            "train_cities": ["bengaluru"],
            "train_ids": [c["chip_id"] for c in chips if c["city"] == "bengaluru"][:1],
            "val_ids": [c["chip_id"] for c in chips if c["city"] == "bengaluru"][1:],
            "test_ids": [c["chip_id"] for c in chips if c["city"] == "anantapur"],
        }
    }
    manifest = {
        "schema_version": "2.1",
        "data_mode": "SYNTHETIC_UNIT_TEST",
        "wavelength_metadata": {
            "liss3_wavelengths_um": [0.555, 0.65, 0.815, 1.625],
            "eos04_freq_ghz": 5.405,
            "eos04_dofa_wavelength_token": 3.75,
            "channel_names": ["G", "R", "NIR", "SWIR", "HH_dB", "HV_dB", "m_opt", "dem_elev", "dem_slope"],
        },
        "chips": chips,
        "folds": folds,
    }
    manifest_path = chips_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return chips_dir, manifest_path


def test_export_stac_cog_zarr_and_parity(tmp_path: Path) -> None:
    _, manifest_path = _make_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "stac"
    report = export_stac_cog(
        manifest_path=manifest_path,
        out_dir=out_dir,
        per_city=0,
        tile_size=32,
        export_zarr=True,
        parity_report=tmp_path / "parity.json",
    )

    assert report["exported_chips"] == 4
    assert report["stac_validation"]["valid"] is True
    assert report["stac_validation"]["cog_assets_checked"] == 4 * 7
    assert report["stac_validation"]["cog_assets_valid"] == 4 * 7
    assert report["npz_parity"]["parity_ok"] is True
    assert report["npz_parity"]["lazy_dask_verified"] is True
    assert all(v == 0.0 for v in report["npz_parity"]["max_abs_err"].values())

    cat_path = out_dir / "catalog.json"
    items_test = list_stac_items(cat_path, loco_fold="test_anantapur", split="test")
    assert len(items_test) == 2
    assert {it["properties"]["bhoomi:city"] for it in items_test} == {"anantapur"}

    # Verify COG structure directly
    opt_cog = out_dir / "cogs" / "anantapur" / items_test[0]["id"] / "optical.tif"
    info = check_cog_structure(opt_cog)
    assert info["is_cog"] is True
    assert info["count"] == 4

    # Verify lazy Dask Xarray dataset + Zarr v3 round-trip
    ds = open_item_lazy(Path(items_test[0]["_item_path"]), chunks={"band": -1, "y": 32, "x": 32})
    assert hasattr(ds["optical"].data, "dask")
    assert ds["optical"].shape == (4, 64, 64)
    ds.close()

    zds = open_zarr_lazy(out_dir / "store.zarr")
    assert zds["optical"].shape == (4, 4, 64, 64)
    assert zds["lulc_mask"].shape == (4, 64, 64)
    zds.close()


def test_stac_batch_feeds_dofa_segmenter(tmp_path: Path) -> None:
    _, manifest_path = _make_synthetic_dataset(tmp_path, n_per_city=1, chip_size=64)
    out_dir = tmp_path / "stac"
    export_stac_cog(manifest_path=manifest_path, out_dir=out_dir, per_city=0, tile_size=32)

    items = list_stac_items(out_dir / "catalog.json")
    batch = load_stac_batch_for_dofa([Path(it["_item_path"]) for it in items])
    assert batch["x"].shape == (2, 6, 64, 64)
    assert batch["targets"].shape == (2, 64, 64)
    assert batch["wavelengths_um"] == pytest.approx([0.555, 0.65, 0.815, 1.625, 3.75, 3.75])

    aux = torch.cat([batch["dem"], batch["m_opt"]], dim=1)
    model = DOFASegmenter(preset="tiny", adaptation="frozen_probe", use_dem_gate=True, num_classes=5, img_size=64)
    model.eval()
    with torch.no_grad():
        logits = model(batch["x"], batch["wavelengths_um"], aux_dem_mask=aux)
    assert logits.shape == (2, 5, 64, 64)
    assert torch.isfinite(logits).all()


def test_validate_stac_catches_invalid_catalog(tmp_path: Path) -> None:
    bad = tmp_path / "catalog.json"
    bad.write_text(json.dumps({"type": "Wrong", "stac_version": "0.9.0"}), encoding="utf-8")
    res = validate_stac_catalog(bad)
    assert res["valid"] is False
    assert len(res["errors"]) >= 2
