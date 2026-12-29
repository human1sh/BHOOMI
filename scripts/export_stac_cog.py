#!/usr/bin/env python3
"""Export BHOOMI chips into Cloud-Optimized GeoTIFFs (COG), Zarr v3, and STAC 1.0.0.

Reads an existing ``manifest.json`` (default ``data/processed/v21_geofm_chips/manifest.json``),
writes tiled/compressed COGs with internal overviews, creates a self-contained STAC 1.0.0
catalog/collection/items encoding wavelengths, CRS, city, LOCO folds, and cloud/valid stats,
optionally exports a stacked Zarr v3 store, and verifies lazy Xarray/Dask parity.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import xarray as xr
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stac_loader import validate_stac_catalog, verify_stac_npz_parity  # noqa: E402

CITY_ACQUISITION_DATE: dict[str, str] = {
    "anantapur": "2026-12-13T05:30:00Z",
    "bengaluru": "2026-12-13T05:30:00Z",
    "jaipur": "2026-12-12T05:30:00Z",
    "patna": "2026-12-14T05:30:00Z",
    "vizianagaram": "2026-12-09T05:30:00Z",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export BHOOMI benchmark chips to COG + Zarr + STAC 1.0.0")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/v21_geofm_chips/manifest.json"),
        help="Input chip manifest.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/stac"),
        help="Output STAC catalog root directory",
    )
    parser.add_argument(
        "--per-city",
        type=int,
        default=4,
        help="Number of representative chips to export per city (0 = all chips)",
    )
    parser.add_argument("--tile-size", type=int, default=128, help="COG internal tile block size")
    parser.add_argument("--export-zarr", action="store_true", help="Also export stacked Zarr v3 store")
    parser.add_argument(
        "--parity-report",
        type=Path,
        default=Path("outputs/reports/stac_parity_report.json"),
        help="Output JSON validation + parity report path",
    )
    return parser.parse_args()


def _write_cog(
    out_path: Path,
    arr: np.ndarray,
    crs_wkt: str,
    utm_bounds: list[float],
    tile_size: int = 128,
    categorical: bool = False,
) -> None:
    """Write a 2D or (C, H, W) array as a valid tiled, deflated COG with overviews."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = arr[None, :, :] if arr.ndim == 2 else arr
    count, height, width = data.shape
    transform = from_bounds(*utm_bounds, width=width, height=height)
    block = int(min(tile_size, 256))
    # Rasterio GTiff tile dimensions must be multiples of 16
    block = max(16, (block // 16) * 16)
    resamp = Resampling.nearest if categorical else Resampling.average

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(data.dtype),
        "crs": crs_wkt,
        "transform": transform,
        "tiled": True,
        "blockxsize": block,
        "blockysize": block,
        "compress": "DEFLATE",
        "predictor": 2 if np.issubdtype(data.dtype, np.integer) else 3,
    }
    tmp_path = out_path.with_suffix(".tmp.tif")
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(data)
        if max(height, width) >= 64:
            dst.build_overviews([2, 4], resamp)
            dst.update_tags(ns="rio_overview", resampling=resamp.name)

    with rasterio.open(tmp_path) as src:
        cog_profile = profile.copy()
        cog_profile["driver"] = "COG"
        cog_profile.pop("tiled", None)
        cog_profile.pop("blockxsize", None)
        cog_profile.pop("blockysize", None)
        cog_profile["BLOCKSIZE"] = block
        cog_profile["COMPRESS"] = "DEFLATE"
        cog_profile["OVERVIEWS"] = "IGNORE_EXISTING"
        cog_profile["OVERVIEW_RESAMPLING"] = "NEAREST" if categorical else "AVERAGE"
        try:
            with rasterio.open(out_path, "w", **cog_profile) as dst:
                dst.write(src.read())
        except Exception:
            # Fallback to COPY_SRC_OVERVIEWS GTiff if GDAL lacks COG driver
            fb = profile.copy()
            fb["copy_src_overviews"] = True
            with rasterio.open(out_path, "w", **fb) as dst:
                dst.write(src.read())
                if max(height, width) >= 64:
                    dst.build_overviews([2, 4], resamp)
    tmp_path.unlink(missing_ok=True)


def _select_chips(manifest: dict[str, Any], per_city: int) -> list[dict[str, Any]]:
    chips = manifest.get("chips", [])
    if per_city <= 0:
        return list(chips)
    by_city: dict[str, list[dict[str, Any]]] = {}
    for c in chips:
        by_city.setdefault(c["city"], []).append(c)

    selected: list[dict[str, Any]] = []
    for city in sorted(by_city):
        city_chips = sorted(by_city[city], key=lambda x: (-float(x.get("water_fraction", 0.0)), x["chip_id"]))
        # Spread selection deterministically across the city to cover both water-rich and general terrain
        if len(city_chips) <= per_city:
            selected.extend(city_chips)
        else:
            step = max(1, len(city_chips) // per_city)
            picks = [city_chips[i * step] for i in range(per_city)]
            selected.extend(picks)
    return selected


def _build_fold_lookup(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for fold_name, fold_info in manifest.get("folds", {}).items():
        for split_name, key in (("train", "train_ids"), ("val", "val_ids"), ("test", "test_ids")):
            for cid in fold_info.get(key, []):
                lookup.setdefault(cid, {})[fold_name] = split_name
    return lookup


def _bbox_to_polygon(bbox: list[float]) -> dict[str, Any]:
    w, s, e, n = (float(v) for v in bbox)
    return {
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
    }


def export_stac_cog(
    manifest_path: Path,
    out_dir: Path,
    per_city: int = 4,
    tile_size: int = 128,
    export_zarr: bool = False,
    parity_report: Path | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz_root = manifest_path.parent
    out_dir = Path(out_dir).resolve()
    cogs_dir = out_dir / "cogs"
    items_dir = out_dir / "items"
    cols_dir = out_dir / "collections"
    for d in (cogs_dir, items_dir, cols_dir):
        d.mkdir(parents=True, exist_ok=True)

    selected = _select_chips(manifest, per_city=per_city)
    fold_lookup = _build_fold_lookup(manifest)
    wv_meta = manifest.get("wavelength_metadata", {})
    opt_wv = list(wv_meta.get("liss3_wavelengths_um", [0.555, 0.650, 0.815, 1.625]))
    sar_token = float(wv_meta.get("eos04_dofa_wavelength_token", 3.75))
    sar_freq = float(wv_meta.get("eos04_freq_ghz", 5.405))
    opt_band_names = list(wv_meta.get("channel_names", ["G", "R", "NIR", "SWIR"]))[: len(opt_wv)]
    col_id = "bhoomi-isro-multisensor-v21"

    item_links: list[dict[str, Any]] = []
    all_bboxes: list[list[float]] = []
    zarr_records: dict[str, list[np.ndarray]] = {
        "optical": [],
        "sar": [],
        "dem": [],
        "slope": [],
        "valid_mask": [],
        "lulc_mask": [],
    }
    zarr_ids: list[str] = []
    zarr_cities: list[str] = []

    for chip in selected:
        cid = chip["chip_id"]
        city = chip["city"]
        crs_wkt = chip["crs"]
        epsg = CRS.from_wkt(crs_wkt).to_epsg()
        utm_bounds = [float(x) for x in chip["utm_bounds"]]
        wgs84_bbox = [float(x) for x in chip["wgs84_bounds"]]
        all_bboxes.append(wgs84_bbox)
        chip_size = int(chip["chip_size"])
        transform = from_bounds(*utm_bounds, width=chip_size, height=chip_size)
        chip_cog_dir = cogs_dir / city / cid

        assets: dict[str, dict[str, Any]] = {}
        with np.load(npz_root / chip["npz_path"]) as z:
            opt = z["opt_dn"].astype(np.uint16)
            sar = z["sar_db"].astype(np.float32)
            dem = z["dem_m"].astype(np.float32)
            slope = z["slope_deg"].astype(np.float32)
            valid = z["valid_mask"].astype(np.uint8)
            lulc = z["lulc_mask"].astype(np.uint8)
            has_water_mask = "water_mask" in z.files
            water = z["water_mask"].astype(np.uint8) if has_water_mask else None

        _write_cog(chip_cog_dir / "optical.tif", opt, crs_wkt, utm_bounds, tile_size, categorical=False)
        _write_cog(chip_cog_dir / "sar.tif", sar, crs_wkt, utm_bounds, tile_size, categorical=False)
        _write_cog(chip_cog_dir / "dem.tif", dem, crs_wkt, utm_bounds, tile_size, categorical=False)
        _write_cog(chip_cog_dir / "slope.tif", slope, crs_wkt, utm_bounds, tile_size, categorical=False)
        _write_cog(chip_cog_dir / "valid_mask.tif", valid, crs_wkt, utm_bounds, tile_size, categorical=True)
        _write_cog(chip_cog_dir / "lulc_mask.tif", lulc, crs_wkt, utm_bounds, tile_size, categorical=True)
        if water is not None:
            _write_cog(chip_cog_dir / "water_mask.tif", water, crs_wkt, utm_bounds, tile_size, categorical=True)

        rel_prefix = f"../cogs/{city}/{cid}"
        assets["optical"] = {
            "href": f"{rel_prefix}/optical.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data", "optical"],
            "title": "ResourceSat-2A LISS-3 (G, R, NIR, SWIR) DN",
            "eo:bands": [
                {"name": name, "center_wavelength": float(wv)}
                for name, wv in zip(opt_band_names, opt_wv)
            ],
        }
        assets["sar"] = {
            "href": f"{rel_prefix}/sar.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data", "sar"],
            "title": "EOS-04 MRS C-band SAR (HH, HV) sigma0 dB",
            "sar:polarizations": ["HH", "HV"],
        }
        assets["dem"] = {
            "href": f"{rel_prefix}/dem.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data", "elevation"],
            "title": "CartoDEM 30m elevation (m, EGM96)",
        }
        assets["slope"] = {
            "href": f"{rel_prefix}/slope.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data", "terrain"],
            "title": "CartoDEM derived slope (degrees)",
        }
        assets["valid_mask"] = {
            "href": f"{rel_prefix}/valid_mask.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["metadata", "mask"],
            "title": "Joint 3-sensor clear/valid pixel mask",
        }
        assets["lulc_mask"] = {
            "href": f"{rel_prefix}/lulc_mask.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["labels"],
            "title": "ESA WorldCover 2021 5-class macro-LULC",
        }
        if water is not None:
            assets["water_mask"] = {
                "href": f"{rel_prefix}/water_mask.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["labels", "water"],
                "title": "MNDWI/NDVI reference water mask",
            }

        valid_frac = float(chip.get("valid_fraction", float(np.mean(valid > 0))))
        item = {
            "type": "Feature",
            "stac_version": "1.0.0",
            "stac_extensions": [
                "https://stac-extensions.github.io/eo/v1.1.0/schema.json",
                "https://stac-extensions.github.io/projection/v1.1.0/schema.json",
                "https://stac-extensions.github.io/sar/v1.0.0/schema.json",
            ],
            "id": cid,
            "collection": col_id,
            "geometry": _bbox_to_polygon(wgs84_bbox),
            "bbox": wgs84_bbox,
            "properties": {
                "datetime": CITY_ACQUISITION_DATE.get(city, "2026-12-13T05:30:00Z"),
                "gsd": float(chip.get("pixel_size_m", 24.0)),
                "proj:epsg": int(epsg) if epsg is not None else None,
                "proj:shape": [chip_size, chip_size],
                "proj:transform": list(transform)[:6],
                "sar:frequency_band": "C",
                "sar:center_frequency": sar_freq,
                "eo:cloud_cover": round(max(0.0, (1.0 - valid_frac) * 100.0), 3),
                "bhoomi:city": city,
                "bhoomi:data_mode": manifest.get("data_mode"),
                "bhoomi:valid_fraction": valid_frac,
                "bhoomi:cloud_fraction": round(max(0.0, 1.0 - valid_frac), 6),
                "bhoomi:water_fraction": float(chip.get("water_fraction", 0.0)),
                "bhoomi:spatial_hash": chip.get("spatial_hash"),
                "bhoomi:spatial_block": chip.get("spatial_block"),
                "bhoomi:optical_wavelengths_um": opt_wv,
                "bhoomi:sar_dofa_wavelength_token": sar_token,
                "bhoomi:loco_fold_splits": fold_lookup.get(cid, {}),
            },
            "links": [
                {"rel": "root", "href": "../catalog.json", "type": "application/json"},
                {"rel": "parent", "href": f"../collections/{col_id}.json", "type": "application/json"},
                {"rel": "collection", "href": f"../collections/{col_id}.json", "type": "application/json"},
                {"rel": "self", "href": f"./{cid}.json", "type": "application/geo+json"},
            ],
            "assets": assets,
        }
        item_path = items_dir / f"{cid}.json"
        item_path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")
        item_links.append({"rel": "item", "href": f"../items/{cid}.json", "type": "application/geo+json", "title": cid})

        if export_zarr:
            zarr_records["optical"].append(opt)
            zarr_records["sar"].append(sar)
            zarr_records["dem"].append(dem)
            zarr_records["slope"].append(slope)
            zarr_records["valid_mask"].append(valid)
            zarr_records["lulc_mask"].append(lulc)
            zarr_ids.append(cid)
            zarr_cities.append(city)

    union_bbox = [
        min(b[0] for b in all_bboxes),
        min(b[1] for b in all_bboxes),
        max(b[2] for b in all_bboxes),
        max(b[3] for b in all_bboxes),
    ]
    collection = {
        "type": "Collection",
        "stac_version": "1.0.0",
        "id": col_id,
        "title": "BHOOMI Sovereign Free ISRO Multi-Sensor GeoFM Benchmark Subset",
        "description": (
            "Co-registered ResourceSat-2A LISS-3 (24 m, 4-band), EOS-04 MRS C-band SAR (HH/HV dB), "
            "CartoDEM (30 m elevation/slope), and ESA WorldCover 2021 5-class macro-LULC chips "
            "packaged as Cloud-Optimized GeoTIFFs (COGs) with strict 5-fold LOCO metadata."
        ),
        "license": "MIT",
        "extent": {
            "spatial": {"bbox": [union_bbox]},
            "temporal": {"interval": [["2026-12-09T00:00:00Z", "2026-12-14T23:59:59Z"]]},
        },
        "summaries": {
            "gsd": [24.0],
            "sar:frequency_band": ["C"],
            "bhoomi:cities": sorted({c["city"] for c in selected}),
            "bhoomi:optical_wavelengths_um": opt_wv,
            "bhoomi:sar_dofa_wavelength_token": [sar_token],
            "bhoomi:total_source_chips": len(manifest.get("chips", [])),
            "bhoomi:exported_subset_chips": len(selected),
        },
        "links": [
            {"rel": "root", "href": "../catalog.json", "type": "application/json"},
            {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
            {"rel": "self", "href": f"./{col_id}.json", "type": "application/json"},
            *item_links,
        ],
    }
    col_path = cols_dir / f"{col_id}.json"
    col_path.write_text(json.dumps(collection, indent=2) + "\n", encoding="utf-8")

    catalog = {
        "type": "Catalog",
        "stac_version": "1.0.0",
        "id": "bhoomi-eo-catalog",
        "title": "BHOOMI Cloud-Native ISRO EO Catalog",
        "description": "Portable STAC 1.0.0 catalog for the BHOOMI 5-city multi-sensor GeoFM benchmark.",
        "links": [
            {"rel": "root", "href": "./catalog.json", "type": "application/json"},
            {"rel": "self", "href": "./catalog.json", "type": "application/json"},
            {
                "rel": "child",
                "href": f"./collections/{col_id}.json",
                "type": "application/json",
                "title": collection["title"],
            },
        ],
    }
    cat_path = out_dir / "catalog.json"
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    zarr_info: dict[str, Any] | None = None
    if export_zarr and zarr_ids:
        zarr_path = out_dir / "store.zarr"
        if zarr_path.exists():
            shutil.rmtree(zarr_path)
        ds = xr.Dataset(
            {
                "optical": (("chip", "opt_band", "y", "x"), np.stack(zarr_records["optical"], axis=0)),
                "sar": (("chip", "sar_pol", "y", "x"), np.stack(zarr_records["sar"], axis=0)),
                "dem": (("chip", "y", "x"), np.stack(zarr_records["dem"], axis=0)),
                "slope": (("chip", "y", "x"), np.stack(zarr_records["slope"], axis=0)),
                "valid_mask": (("chip", "y", "x"), np.stack(zarr_records["valid_mask"], axis=0)),
                "lulc_mask": (("chip", "y", "x"), np.stack(zarr_records["lulc_mask"], axis=0)),
            },
            coords={
                "chip": zarr_ids,
                "city": ("chip", zarr_cities),
                "opt_band": opt_band_names,
                "opt_wavelength_um": ("opt_band", opt_wv),
                "sar_pol": ["HH", "HV"],
            },
            attrs={
                "title": "BHOOMI portable multi-sensor chip cube",
                "source_manifest": str(manifest_path.name),
                "sar_dofa_wavelength_token": sar_token,
            },
        )
        ds.chunk({"chip": 4, "y": 112, "x": 112}).to_zarr(zarr_path, mode="w", zarr_format=3)
        zarr_info = {"path": str(zarr_path.relative_to(ROOT)) if zarr_path.is_relative_to(ROOT) else str(zarr_path), "chips": len(zarr_ids), "zarr_format": 3}

    validation = validate_stac_catalog(cat_path, check_assets=True)
    parity = verify_stac_npz_parity(cat_path, manifest_path)
    report = {
        "schema_version": "1.0",
        "catalog_path": str(cat_path.relative_to(ROOT)) if cat_path.is_relative_to(ROOT) else str(cat_path),
        "exported_chips": len(selected),
        "per_city": per_city,
        "tile_size": tile_size,
        "zarr": zarr_info,
        "stac_validation": validation,
        "npz_parity": parity,
    }
    if parity_report is not None:
        rp = Path(parity_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    args = parse_args()
    report = export_stac_cog(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        per_city=args.per_city,
        tile_size=args.tile_size,
        export_zarr=args.export_zarr,
        parity_report=args.parity_report,
    )
    print(json.dumps(report, indent=2))
    ok = report["stac_validation"]["valid"] and report["npz_parity"]["parity_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
