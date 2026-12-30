#!/usr/bin/env python3
"""Optional Google Earth Engine (GEE) Sentinel-1/2 + DEM -> STAC 1.0 / COG exporter.

Demonstrates cloud-masked BOA Sentinel-2 (``COPERNICUS/S2_SR_HARMONIZED`` filtered via
SCL cloud/shadow classes), Sentinel-1 GRD (``COPERNICUS/S1_GRD``, VV/VH), and
Copernicus GLO-30 DEM compositing exported into BHOOMI's STAC 1.0.0 item schema.

Supports ``--dry-run`` offline without ``earthengine-api`` credentials so CI and
reviewers can validate the emitted STAC item metadata end-to-end.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STAC_VERSION = "1.0.0"

# SCL classes to mask out (no_data, saturated, dark_area, cloud_shadow, cloud_med, cloud_high, cirrus)
S2_SCL_MASK_CLASSES = (0, 1, 2, 3, 8, 9, 10)
S2_BANDS = ("B3", "B4", "B8", "B11")  # G, R, NIR, SWIR1 — mirrors LISS-3 wavelength order
S2_WAVELENGTHS_UM = (0.560, 0.665, 0.842, 1.610)
S1_BANDS = ("VV", "VH")


def build_gee_stac_item(
    city: str,
    bbox_wgs84: list[float],
    start_date: str,
    end_date: str,
    cloud_thresh: float = 20.0,
    gsd_m: float = 10.0,
    export_uri: str | None = None,
) -> dict[str, Any]:
    """Construct a BHOOMI-compatible STAC 1.0.0 item describing a GEE S1/S2/DEM composite."""
    if len(bbox_wgs84) != 4 or bbox_wgs84[2] <= bbox_wgs84[0] or bbox_wgs84[3] <= bbox_wgs84[1]:
        raise ValueError(f"Invalid WGS84 bbox [minx, miny, maxx, maxy]: {bbox_wgs84}")
    x0, y0, x1, y1 = [float(v) for v in bbox_wgs84]
    item_id = f"gee_{city}_{start_date}_{end_date}"
    base_uri = export_uri or f"gs://bhoomi-gee-exports/{city}/{item_id}"
    return {
        "type": "Feature",
        "stac_version": STAC_VERSION,
        "id": item_id,
        "bbox": [x0, y0, x1, y1],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
        },
        "properties": {
            "datetime": f"{start_date}T00:00:00Z",
            "start_datetime": f"{start_date}T00:00:00Z",
            "end_datetime": f"{end_date}T23:59:59Z",
            "gsd": float(gsd_m),
            "platform": "sentinel-2+sentinel-1+cop-dem",
            "bhoomi:city": city,
            "bhoomi:source": "google_earth_engine",
            "bhoomi:optical_collection": "COPERNICUS/S2_SR_HARMONIZED",
            "bhoomi:sar_collection": "COPERNICUS/S1_GRD",
            "bhoomi:dem_collection": "COPERNICUS/DEM/GLO30",
            "bhoomi:optical_wavelengths_um": list(S2_WAVELENGTHS_UM),
            "bhoomi:scl_masked_classes": list(S2_SCL_MASK_CLASSES),
            "eo:cloud_cover": float(cloud_thresh),
            "created": datetime.now(timezone.utc).isoformat(),
        },
        "links": [],
        "assets": {
            "optical": {
                "href": f"{base_uri}_s2_boa_cog.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["data", "reflectance"],
                "bands": list(S2_BANDS),
            },
            "sar": {
                "href": f"{base_uri}_s1_grd_cog.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["data", "backscatter"],
                "bands": list(S1_BANDS),
            },
            "dem": {
                "href": f"{base_uri}_glo30_dem_cog.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["data", "elevation"],
            },
        },
    }


def _export_with_ee(
    city: str, bbox: list[float], start: str, end: str, cloud_thresh: float, bucket: str, scale: int
) -> None:
    try:
        import ee  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "earthengine-api is not installed. Run with --dry-run offline, or install via "
            "`pip install earthengine-api` and authenticate with `earthengine authenticate`."
        ) from exc

    ee.Initialize()
    geom = ee.Geometry.Rectangle(bbox)

    def _mask_s2_scl(img):
        scl = img.select("SCL")
        valid = ee.Image.constant(1)
        for cls in S2_SCL_MASK_CLASSES:
            valid = valid.And(scl.neq(cls))
        return img.select(list(S2_BANDS)).updateMask(valid).divide(10000.0)

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geom)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_thresh))
        .map(_mask_s2_scl)
        .median()
        .clip(geom)
    )
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(list(S1_BANDS))
        .median()
        .clip(geom)
    )
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(geom).select("DEM").mosaic().clip(geom)

    prefix = f"bhoomi/{city}/gee_{city}_{start}_{end}"
    for name, img in (("s2_boa_cog", s2.toFloat()), ("s1_grd_cog", s1.toFloat()), ("glo30_dem_cog", dem.toFloat())):
        task = ee.batch.Export.image.toCloudStorage(
            image=img,
            description=f"{city}_{name}",
            bucket=bucket,
            fileNamePrefix=f"{prefix}_{name}",
            region=geom,
            scale=scale,
            fileFormat="GeoTIFF",
            formatOptions={"cloudOptimized": True},
        )
        task.start()
        print(f"Started GEE export task: {city}_{name} -> gs://{bucket}/{prefix}_{name}.tif")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optional GEE S1/S2/DEM -> STAC/COG exporter")
    p.add_argument("--city", type=str, default="bengaluru")
    p.add_argument("--bbox", type=float, nargs=4, default=[77.45, 12.85, 77.75, 13.10], metavar=("MINX", "MINY", "MAXX", "MAXY"))
    p.add_argument("--start", type=str, default="2026-01-01")
    p.add_argument("--end", type=str, default="2026-03-31")
    p.add_argument("--cloud-thresh", type=float, default=20.0)
    p.add_argument("--scale", type=int, default=10)
    p.add_argument("--bucket", type=str, default="bhoomi-gee-exports")
    p.add_argument("--out-item", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="Emit STAC 1.0.0 item JSON offline without GEE auth")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    item = build_gee_stac_item(
        city=args.city,
        bbox_wgs84=args.bbox,
        start_date=args.start,
        end_date=args.end,
        cloud_thresh=args.cloud_thresh,
        gsd_m=float(args.scale),
        export_uri=f"gs://{args.bucket}/bhoomi/{args.city}/gee_{args.city}_{args.start}_{args.end}",
    )
    if args.out_item is not None:
        args.out_item.parent.mkdir(parents=True, exist_ok=True)
        args.out_item.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        print(json.dumps(item, indent=2))
        return 0

    _export_with_ee(args.city, args.bbox, args.start, args.end, args.cloud_thresh, args.bucket, args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())