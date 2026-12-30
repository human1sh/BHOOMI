"""Offline CPU unit tests for BHOOMI v1.2 gap-closing primitives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from torch.utils.data import DataLoader

from scripts.fetch_gee_s1s2_cog import build_gee_stac_item
from scripts.run_atm_corr_ablation import apply_dos1, apply_robust_linear_norm, gamma0_slope_delta_db
from src.data.stac_loader import (
    STAC_VERSION,
    build_dataset_manifest,
    make_stac_shard_dataset,
    verify_dataset_manifest,
)
from src.models.change_detect import evaluate_binary_inundation_metrics


def _write_mini_stac(root: Path, n_items: int = 3) -> tuple[Path, list[Path]]:
    cogs = root / "cogs"
    items_dir = root / "items"
    cogs.mkdir(parents=True, exist_ok=True)
    items_dir.mkdir(parents=True, exist_ok=True)
    transform = from_origin(100000.0, 1500000.0, 24.0, 24.0)
    item_paths: list[Path] = []
    links = []
    for i in range(n_items):
        cid = f"city_chip_{i}"
        d = cogs / cid
        d.mkdir(parents=True, exist_ok=True)
        for name, count, dtype, val in (
            ("optical", 4, "uint16", 500 + i * 10),
            ("sar", 2, "float32", -12.0),
            ("dem", 1, "float32", 300.0),
            ("slope", 1, "float32", 2.0),
            ("valid_mask", 1, "uint8", 1),
            ("lulc_mask", 1, "uint8", 3),
        ):
            arr = np.full((count, 32, 32), val, dtype=dtype)
            with rasterio.open(
                d / f"{name}.tif",
                "w",
                driver="GTiff",
                height=32,
                width=32,
                count=count,
                dtype=dtype,
                crs="EPSG:32643",
                transform=transform,
                tiled=True,
                blockxsize=32,
                blockysize=32,
            ) as dst:
                dst.write(arr)
        ip = items_dir / f"{cid}.json"
        item = {
            "type": "Feature",
            "stac_version": STAC_VERSION,
            "id": cid,
            "bbox": [77.0, 12.0, 77.1, 12.1],
            "geometry": {"type": "Polygon", "coordinates": [[[77, 12], [77.1, 12], [77.1, 12.1], [77, 12.1], [77, 12]]]},
            "properties": {"datetime": "2026-01-01T00:00:00Z", "bhoomi:city": "bengaluru"},
            "links": [],
            "assets": {
                k: {"href": f"../cogs/{cid}/{k}.tif", "type": "image/tiff"}
                for k in ("optical", "sar", "dem", "slope", "valid_mask", "lulc_mask")
            },
        }
        ip.write_text(json.dumps(item), encoding="utf-8")
        item_paths.append(ip)
        links.append({"rel": "item", "href": f"items/{cid}.json"})

    cat_path = root / "catalog.json"
    cat = {
        "type": "Catalog",
        "stac_version": STAC_VERSION,
        "id": "mini-bhoomi",
        "description": "Mini test catalog",
        "links": links,
    }
    cat_path.write_text(json.dumps(cat), encoding="utf-8")
    return cat_path, item_paths


def test_manifest_sha256_and_tamper_detection(tmp_path: Path) -> None:
    cat_path, _ = _write_mini_stac(tmp_path, n_items=2)
    mp = tmp_path / "version_manifest.json"
    manifest = build_dataset_manifest(cat_path, out_path=mp)
    assert manifest["num_items"] == 2
    assert len(manifest["version_id"]) == 16

    ok = verify_dataset_manifest(mp)
    assert ok["valid"] is True
    assert ok["checked_assets"] == 12

    # Tamper with one asset -> verify detects mismatch
    tampered = tmp_path / "cogs" / "city_chip_0" / "valid_mask.tif"
    data = bytearray(tampered.read_bytes())
    data[-1] ^= 0xFF
    tampered.write_bytes(bytes(data))
    bad = verify_dataset_manifest(mp)
    assert bad["valid"] is False
    assert any("city_chip_0.valid_mask" in e for e in bad["errors"])


def test_stac_shard_iterable_dataset(tmp_path: Path) -> None:
    _, item_paths = _write_mini_stac(tmp_path, n_items=3)
    ds = make_stac_shard_dataset(item_paths, shuffle=True, seed=7)
    ds.set_epoch(1)
    loader = DataLoader(ds, batch_size=2, num_workers=0)
    batches = list(loader)
    assert len(batches) == 2
    seen = [cid for b in batches for cid in b["id"]]
    assert sorted(seen) == ["city_chip_0", "city_chip_1", "city_chip_2"]
    assert batches[0]["x"].shape[1:] == (6, 32, 32)
    assert batches[0]["dem"].shape[1:] == (2, 32, 32)


def test_binary_inundation_metrics() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.2, 0.05, 0.1], dtype=np.float32)
    m = evaluate_binary_inundation_metrics(p, y, threshold=0.5, pixel_size_m=24.0)
    assert np.isclose(m["iou"], 3.0 / 4.0)
    assert np.isclose(m["f1"], 6.0 / 7.0)
    assert m["fa_per_km2"] > 0.0
    assert 0.0 <= m["ece"] <= 1.0


def test_atm_corr_and_gamma0_rtc() -> None:
    raw = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    dos = apply_dos1(raw, np.array([0.5], dtype=np.float32))
    assert np.allclose(dos, np.array([[[0.5, 1.5], [2.5, 3.5]]]))

    normed = apply_robust_linear_norm(
        raw, np.array([1.0]), np.array([4.0]), np.array([0.0]), np.array([1.0])
    )
    assert np.isclose(normed.min(), 0.0) and np.isclose(normed.max(), 1.0)

    assert np.isclose(gamma0_slope_delta_db(np.array([0.0]))[0], 0.0, atol=1e-6)
    assert gamma0_slope_delta_db(np.array([30.0]))[0] < -0.5


def test_gee_dry_run_stac_item_schema() -> None:
    item = build_gee_stac_item("bengaluru", [77.4, 12.8, 77.7, 13.1], "2026-01-01", "2026-03-31")
    assert item["stac_version"] == STAC_VERSION
    assert item["type"] == "Feature"
    assert set(item["assets"].keys()) == {"optical", "sar", "dem"}
    assert item["properties"]["bhoomi:source"] == "google_earth_engine"