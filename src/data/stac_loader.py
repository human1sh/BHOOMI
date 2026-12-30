"""Cloud-native STAC 1.0 + COG + Zarr lazy Xarray/Dask loader for BHOOMI.

Zero ``pystac`` dependency required — reads and validates pure STAC 1.0.0 JSON
catalogs, opens Cloud-Optimized GeoTIFF assets lazily via ``rioxarray`` + ``dask``,
supports Zarr v3 stores via ``xarray.open_zarr``, and verifies exact numerical
parity against ``src.data.geofm_dataset.load_chip_npz``.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
import rioxarray  # noqa: F401
import xarray as xr

STAC_VERSION = "1.0.0"

ASSET_SPECS: dict[str, tuple[str, str]] = {
    "optical": ("opt_dn", "uint16"),
    "sar": ("sar_db", "float32"),
    "dem": ("dem_m", "float32"),
    "slope": ("slope_deg", "float32"),
    "valid_mask": ("valid_mask", "uint8"),
    "lulc_mask": ("lulc_mask", "uint8"),
    "water_mask": ("water_mask", "uint8"),
}

_REQUIRED_ITEM_FIELDS = ("type", "stac_version", "id", "geometry", "bbox", "properties", "links", "assets")
_REQUIRED_CATALOG_FIELDS = ("type", "stac_version", "id", "description", "links")


def check_cog_structure(tif_path: Path) -> dict[str, Any]:
    """Inspect a GeoTIFF to verify Cloud-Optimized GeoTIFF (COG) layout properties."""
    path = Path(tif_path)
    with rasterio.open(path) as ds:
        block_shapes = ds.block_shapes
        is_tiled = all(
            (bs[0] < ds.height or ds.height <= 256) and (bs[1] < ds.width or ds.width <= 256) and bs[0] == bs[1]
            for bs in block_shapes
        )
        overviews = ds.overviews(1) if ds.count >= 1 else []
        compression = ds.compression.value if ds.compression is not None else None
        tags = ds.tags(ns="IMAGE_STRUCTURE")
        layout = tags.get("LAYOUT", "")
        is_cog = (
            ds.driver == "GTiff"
            and is_tiled
            and (layout == "COG" or len(overviews) > 0 or max(ds.height, ds.width) <= 256)
        )
        return {
            "path": str(path),
            "is_cog": bool(is_cog),
            "layout_tag": layout,
            "compression": compression,
            "is_tiled": bool(is_tiled),
            "block_shapes": [list(bs) for bs in block_shapes],
            "overviews": list(overviews),
            "count": int(ds.count),
            "shape": [int(ds.height), int(ds.width)],
            "dtype": str(ds.dtypes[0]),
            "crs": str(ds.crs) if ds.crs else None,
        }


def _resolve_link_hrefs(doc: dict[str, Any], doc_path: Path, rel: str) -> list[Path]:
    out: list[Path] = []
    for link in doc.get("links", []):
        if link.get("rel") == rel and "href" in link:
            href = link["href"]
            if not str(href).startswith(("http://", "https://")):
                out.append((doc_path.parent / href).resolve())
    return out


def validate_stac_catalog(catalog_path: Path, check_assets: bool = True) -> dict[str, Any]:
    """Validate a STAC 1.0.0 Catalog, linked Collections, Items, and optional COG assets."""
    cat_path = Path(catalog_path).resolve()
    errors: list[str] = []
    if not cat_path.exists():
        return {"valid": False, "errors": [f"Catalog not found: {cat_path}"], "num_collections": 0, "num_items": 0}

    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    for field in _REQUIRED_CATALOG_FIELDS:
        if field not in cat:
            errors.append(f"Catalog missing required field: {field}")
    if cat.get("type") != "Catalog":
        errors.append(f"Expected type='Catalog', got {cat.get('type')!r}")
    if cat.get("stac_version") != STAC_VERSION:
        errors.append(f"Expected stac_version='{STAC_VERSION}', got {cat.get('stac_version')!r}")

    collection_paths = _resolve_link_hrefs(cat, cat_path, "child")
    item_paths = _resolve_link_hrefs(cat, cat_path, "item")
    for col_path in collection_paths:
        if not col_path.exists():
            errors.append(f"Missing collection file: {col_path}")
            continue
        col = json.loads(col_path.read_text(encoding="utf-8"))
        if col.get("type") != "Collection":
            errors.append(f"Collection {col_path.name} has invalid type={col.get('type')!r}")
        if col.get("stac_version") != STAC_VERSION:
            errors.append(f"Collection {col_path.name} has stac_version={col.get('stac_version')!r}")
        for key in ("extent", "license", "description", "id"):
            if key not in col:
                errors.append(f"Collection {col_path.name} missing required field: {key}")
        item_paths.extend(_resolve_link_hrefs(col, col_path, "item"))

    seen_items: list[Path] = []
    seen_set: set[Path] = set()
    for p in item_paths:
        if p not in seen_set:
            seen_set.add(p)
            seen_items.append(p)

    cog_checked = 0
    cog_valid = 0
    cities: set[str] = set()
    for ip in seen_items:
        if not ip.exists():
            errors.append(f"Missing item file: {ip}")
            continue
        item = json.loads(ip.read_text(encoding="utf-8"))
        for field in _REQUIRED_ITEM_FIELDS:
            if field not in item:
                errors.append(f"Item {ip.name} missing required field: {field}")
        if item.get("type") != "Feature":
            errors.append(f"Item {ip.name} has invalid type={item.get('type')!r}")
        if item.get("stac_version") != STAC_VERSION:
            errors.append(f"Item {ip.name} has stac_version={item.get('stac_version')!r}")
        bbox = item.get("bbox", [])
        if not (isinstance(bbox, list) and len(bbox) == 4 and bbox[2] >= bbox[0] and bbox[3] >= bbox[1]):
            errors.append(f"Item {ip.name} has invalid bbox: {bbox}")
        geom = item.get("geometry", {})
        if geom.get("type") != "Polygon" or not geom.get("coordinates"):
            errors.append(f"Item {ip.name} has invalid GeoJSON Polygon geometry")
        props = item.get("properties", {})
        if "datetime" not in props:
            errors.append(f"Item {ip.name} missing properties.datetime")
        if "bhoomi:city" in props:
            cities.add(str(props["bhoomi:city"]))

        if check_assets:
            for asset_name, asset in item.get("assets", {}).items():
                href = asset.get("href", "")
                if not href or str(href).startswith(("http://", "https://")):
                    continue
                ap = (ip.parent / href).resolve()
                if not ap.exists():
                    errors.append(f"Item {ip.name} asset '{asset_name}' missing: {ap}")
                    continue
                if ap.suffix.lower() in {".tif", ".tiff"}:
                    info = check_cog_structure(ap)
                    cog_checked += 1
                    if info["is_cog"]:
                        cog_valid += 1
                    else:
                        errors.append(f"Item {ip.name} asset '{asset_name}' is not a valid COG: {info}")

    return {
        "valid": len(errors) == 0,
        "stac_version": STAC_VERSION,
        "num_collections": len(collection_paths),
        "num_items": len(seen_items),
        "cities": sorted(cities),
        "cog_assets_checked": cog_checked,
        "cog_assets_valid": cog_valid,
        "errors": errors,
    }


def list_stac_items(
    catalog_path: Path,
    cities: Sequence[str] | None = None,
    loco_fold: str | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Discover and filter STAC items without reading raster pixels."""
    cat_path = Path(catalog_path).resolve()
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    item_paths = _resolve_link_hrefs(cat, cat_path, "item")
    for col_path in _resolve_link_hrefs(cat, cat_path, "child"):
        if col_path.exists():
            col = json.loads(col_path.read_text(encoding="utf-8"))
            item_paths.extend(_resolve_link_hrefs(col, col_path, "item"))

    allowed_cities = set(cities) if cities is not None else None
    results: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for ip in item_paths:
        if ip in seen or not ip.exists():
            continue
        seen.add(ip)
        item = json.loads(ip.read_text(encoding="utf-8"))
        props = item.get("properties", {})
        if allowed_cities is not None and props.get("bhoomi:city") not in allowed_cities:
            continue
        if loco_fold is not None and split is not None:
            fold_map = props.get("bhoomi:loco_fold_splits", {})
            if fold_map.get(loco_fold) != split:
                continue
        entry = dict(item)
        entry["_item_path"] = str(ip)
        results.append(entry)
    return results


def open_item_lazy(
    item_path: Path,
    chunks: dict[str, int] | None = None,
    assets: Sequence[str] | None = None,
) -> xr.Dataset:
    """Open a STAC item's COG assets lazily as a Dask-backed ``xarray.Dataset``."""
    ip = Path(item_path).resolve()
    item = json.loads(ip.read_text(encoding="utf-8"))
    chunk_spec = chunks if chunks is not None else {"band": -1, "y": 128, "x": 128}
    selected = list(assets) if assets is not None else list(item.get("assets", {}).keys())

    data_vars: dict[str, xr.DataArray] = {}
    for asset_name in selected:
        asset = item.get("assets", {}).get(asset_name)
        if asset is None:
            continue
        ap = (ip.parent / asset["href"]).resolve()
        if ap.suffix.lower() not in {".tif", ".tiff"}:
            continue
        da = rioxarray.open_rasterio(ap, chunks=chunk_spec, masked=False)
        if da.sizes.get("band", 0) == 1:
            da = da.squeeze("band", drop=True)
            data_vars[asset_name] = da
        else:
            band_dim = f"{asset_name}_band"
            data_vars[asset_name] = da.rename({"band": band_dim})

    ds = xr.Dataset(data_vars)
    props = item.get("properties", {})
    ds.attrs.update(
        {
            "item_id": item["id"],
            "city": props.get("bhoomi:city"),
            "pixel_size_m": props.get("gsd"),
            "cloud_fraction": props.get("bhoomi:cloud_fraction"),
            "valid_fraction": props.get("bhoomi:valid_fraction"),
            "water_fraction": props.get("bhoomi:water_fraction"),
            "optical_wavelengths_um": props.get("bhoomi:optical_wavelengths_um", []),
            "sar_wavelength_token": props.get("bhoomi:sar_dofa_wavelength_token", 3.75),
            "loco_fold_splits": props.get("bhoomi:loco_fold_splits", {}),
            "crs": props.get("proj:epsg"),
            "stac_item_path": str(ip),
        }
    )
    return ds


def open_zarr_lazy(zarr_path: Path) -> xr.Dataset:
    """Open an exported BHOOMI Zarr v3 store lazily as a Dask-backed ``xarray.Dataset``."""
    return xr.open_zarr(Path(zarr_path).resolve(), chunks={})


def item_to_tensor_dict(item_path: Path) -> dict[str, Any]:
    """Read a STAC item through the lazy Xarray/Dask path into ``load_chip_npz`` schema."""
    ds = open_item_lazy(item_path)
    out: dict[str, Any] = {
        "item_id": ds.attrs.get("item_id"),
        "city": ds.attrs.get("city"),
        "wavelengths_um": list(ds.attrs.get("optical_wavelengths_um", []))
        + [float(ds.attrs.get("sar_wavelength_token", 3.75))] * 2,
    }
    for asset_name, (npz_key, target_dtype) in ASSET_SPECS.items():
        if asset_name in ds.data_vars:
            arr = ds[asset_name].compute().to_numpy()
            out[npz_key] = arr.astype(target_dtype, copy=False)
    ds.close()
    return out


def verify_stac_npz_parity(
    catalog_path: Path,
    manifest_path: Path,
    max_items: int | None = None,
    atol_float: float = 1e-5,
) -> dict[str, Any]:
    """Assert exact numerical parity between lazy STAC/COG/Dask reads and source NPZ chips."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    npz_root = Path(manifest_path).resolve().parent
    chip_map = {c["chip_id"]: npz_root / c["npz_path"] for c in manifest.get("chips", [])}

    items = list_stac_items(catalog_path)
    if max_items is not None:
        items = items[: int(max_items)]

    max_abs_err: dict[str, float] = {}
    checked = 0
    mismatches: list[str] = []
    is_dask_lazy_verified = False

    for item in items:
        cid = item["id"]
        npz_path = chip_map.get(cid)
        if npz_path is None or not npz_path.exists():
            mismatches.append(f"{cid}: missing source npz")
            continue
        ip = Path(item["_item_path"])
        ds = open_item_lazy(ip)
        if not is_dask_lazy_verified and "optical" in ds.data_vars:
            is_dask_lazy_verified = hasattr(ds["optical"].data, "dask")
        ds.close()

        stac_data = item_to_tensor_dict(ip)
        with np.load(npz_path) as ref:
            for asset_name, (npz_key, _) in ASSET_SPECS.items():
                if npz_key not in ref.files or npz_key not in stac_data:
                    continue
                a = np.asarray(stac_data[npz_key], dtype=np.float64)
                b = np.asarray(ref[npz_key], dtype=np.float64)
                if a.shape != b.shape:
                    mismatches.append(f"{cid}.{npz_key}: shape {a.shape} != {b.shape}")
                    continue
                err = float(np.max(np.abs(a - b))) if np.all(np.isfinite(a) == np.isfinite(b)) else float("inf")
                max_abs_err[npz_key] = max(max_abs_err.get(npz_key, 0.0), err)
                tol = 0.0 if npz_key in {"opt_dn", "valid_mask", "lulc_mask", "water_mask"} else float(atol_float)
                if not np.isfinite(err) or err > tol:
                    mismatches.append(f"{cid}.{npz_key}: max_abs_err={err} > tol={tol}")
        checked += 1

    return {
        "parity_ok": len(mismatches) == 0 and checked > 0,
        "lazy_dask_verified": bool(is_dask_lazy_verified),
        "items_checked": checked,
        "max_abs_err": {k: float(v) for k, v in sorted(max_abs_err.items())},
        "mismatches": mismatches,
    }


def load_stac_batch_for_dofa(
    item_paths: Sequence[Path],
    opt_scale: float = 1000.0,
) -> dict[str, Any]:
    """Load STAC items via lazy Xarray/Dask into normalized tensors compatible with ``DOFASegmenter``."""
    import torch

    xs: list[np.ndarray] = []
    dems: list[np.ndarray] = []
    m_opts: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    wavelengths: list[float] | None = None
    ids: list[str] = []

    for ip in item_paths:
        rec = item_to_tensor_dict(ip)
        opt = np.clip(rec["opt_dn"].astype(np.float32) / float(opt_scale), 0.0, 2.0)
        sar = np.clip((rec["sar_db"].astype(np.float32) + 28.0) / 28.0, 0.0, 1.0)
        valid = (rec["valid_mask"] > 0).astype(np.float32)
        dem = np.nan_to_num(rec["dem_m"].astype(np.float32), nan=0.0)
        slope = np.nan_to_num(rec["slope_deg"].astype(np.float32), nan=0.0)
        lulc = rec.get("lulc_mask")
        tgt = (lulc.astype(np.int64) - 1) if lulc is not None else np.full(valid.shape, -1, dtype=np.int64)
        tgt = np.where((rec["valid_mask"] > 0) & (tgt >= 0), tgt, -1)

        xs.append(np.concatenate([opt, sar], axis=0))
        dems.append(np.stack([dem, slope], axis=0))
        m_opts.append(valid[None, :, :])
        targets.append(tgt)
        ids.append(str(rec["item_id"]))
        if wavelengths is None:
            wavelengths = list(rec["wavelengths_um"])

    return {
        "ids": ids,
        "x": torch.from_numpy(np.stack(xs, axis=0)).float(),
        "dem": torch.from_numpy(np.stack(dems, axis=0)).float(),
        "m_opt": torch.from_numpy(np.stack(m_opts, axis=0)).float(),
        "targets": torch.from_numpy(np.stack(targets, axis=0)).long(),
        "wavelengths_um": wavelengths or [],
    }


# ---------------------------------------------------------------------------
# v1.2 Cloud-Scale Primitives: SHA-256 Manifest, Sharded IterableDataset,
# and Local dask.distributed Execution
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_dataset_manifest(
    catalog_path: Path,
    out_path: Path | None = None,
    schema_tag: str = "bhoomi-stac-v1.2",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 content-hash manifest for reproducible EO dataset versioning."""
    cat_path = Path(catalog_path).resolve()
    cat_root = cat_path.parent
    items = list_stac_items(cat_path)
    items.sort(key=lambda d: str(d.get("id", "")))

    entries: list[dict[str, Any]] = []
    agg = hashlib.sha256()
    cat_sha = _sha256_file(cat_path)
    agg.update(f"catalog:{cat_sha}\n".encode("utf-8"))

    for item in items:
        ip = Path(item["_item_path"]).resolve()
        item_sha = _sha256_file(ip)
        asset_hashes: dict[str, str] = {}
        for name in sorted(item.get("assets", {}).keys()):
            href = item["assets"][name].get("href", "")
            if not href or str(href).startswith(("http://", "https://")):
                continue
            ap = (ip.parent / href).resolve()
            if ap.exists() and ap.is_file():
                ah = _sha256_file(ap)
                rel = str(ap.relative_to(cat_root)) if ap.is_relative_to(cat_root) else str(ap)
                asset_hashes[name] = ah
                agg.update(f"{item['id']}:{name}:{ah}\n".encode("utf-8"))
        entries.append(
            {
                "id": item["id"],
                "city": item.get("properties", {}).get("bhoomi:city"),
                "item_rel": str(ip.relative_to(cat_root)) if ip.is_relative_to(cat_root) else str(ip),
                "item_sha256": item_sha,
                "assets_sha256": asset_hashes,
            }
        )

    manifest: dict[str, Any] = {
        "schema_tag": schema_tag,
        "version_id": agg.hexdigest()[:16],
        "dataset_sha256": agg.hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_file": cat_path.name,
        "catalog_sha256": cat_sha,
        "num_items": len(entries),
        "items": entries,
    }
    if extra_meta:
        manifest["metadata"] = extra_meta

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_dataset_manifest(manifest_path: Path) -> dict[str, Any]:
    """Verify SHA-256 content integrity of a STAC dataset version manifest."""
    mp = Path(manifest_path).resolve()
    cat_root = mp.parent
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    errors: list[str] = []

    cat_path = cat_root / manifest["catalog_file"]
    if not cat_path.exists():
        return {"valid": False, "version_id": manifest.get("version_id"), "errors": [f"Missing catalog: {cat_path}"]}
    cat_sha = _sha256_file(cat_path)
    if cat_sha != manifest.get("catalog_sha256"):
        errors.append("catalog.json SHA-256 mismatch")

    agg = hashlib.sha256()
    agg.update(f"catalog:{cat_sha}\n".encode("utf-8"))
    checked_assets = 0

    for entry in manifest.get("items", []):
        ip = cat_root / entry["item_rel"]
        if not ip.exists():
            errors.append(f"Missing item file: {entry['item_rel']}")
            continue
        if _sha256_file(ip) != entry.get("item_sha256"):
            errors.append(f"Item SHA-256 mismatch: {entry['id']}")
        item = json.loads(ip.read_text(encoding="utf-8"))
        for name, expected_sha in sorted(entry.get("assets_sha256", {}).items()):
            href = item.get("assets", {}).get(name, {}).get("href", "")
            ap = (ip.parent / href).resolve()
            if not ap.exists():
                errors.append(f"Missing asset {entry['id']}.{name}: {ap}")
                continue
            actual_sha = _sha256_file(ap)
            checked_assets += 1
            if actual_sha != expected_sha:
                errors.append(f"Asset SHA-256 mismatch: {entry['id']}.{name}")
            agg.update(f"{entry['id']}:{name}:{actual_sha}\n".encode("utf-8"))

    if agg.hexdigest() != manifest.get("dataset_sha256"):
        errors.append("Aggregate dataset_sha256 mismatch")

    return {
        "valid": len(errors) == 0,
        "version_id": manifest.get("version_id"),
        "num_items": len(manifest.get("items", [])),
        "checked_assets": checked_assets,
        "errors": errors,
    }


def _make_stac_shard_dataset_class() -> type:
    import torch
    from torch.utils.data import IterableDataset, get_worker_info

    class STACShardIterableDataset(IterableDataset):
        """Sharded lazy STAC/COG/Dask -> PyTorch tensor stream (WebDataset-style)."""

        def __init__(
            self,
            item_paths: Sequence[Path],
            opt_scale: float = 1000.0,
            shuffle: bool = False,
            seed: int = 42,
            chunks: dict[str, int] | None = None,
        ) -> None:
            super().__init__()
            self.item_paths = [Path(p) for p in item_paths]
            self.opt_scale = float(opt_scale)
            self.shuffle = bool(shuffle)
            self.seed = int(seed)
            self.chunks = chunks
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def _shard_paths(self) -> list[Path]:
            paths = list(self.item_paths)
            if self.shuffle:
                rng = np.random.default_rng(self.seed + self.epoch)
                order = rng.permutation(len(paths))
                paths = [paths[int(i)] for i in order]
            info = get_worker_info()
            if info is None:
                return paths
            per_worker = int(math.ceil(len(paths) / float(info.num_workers)))
            start = info.id * per_worker
            end = min(start + per_worker, len(paths))
            return paths[start:end]

        def __iter__(self):
            for ip in self._shard_paths():
                ds = open_item_lazy(ip, chunks=self.chunks)
                try:
                    opt_raw = ds["optical"].compute().to_numpy().astype(np.float32)
                    sar_raw = ds["sar"].compute().to_numpy().astype(np.float32)
                    dem = np.nan_to_num(ds["dem"].compute().to_numpy().astype(np.float32), nan=0.0)
                    slope = np.nan_to_num(ds["slope"].compute().to_numpy().astype(np.float32), nan=0.0)
                    valid = (ds["valid_mask"].compute().to_numpy() > 0).astype(np.float32)
                    lulc = ds["lulc_mask"].compute().to_numpy() if "lulc_mask" in ds.data_vars else None
                    item_id = str(ds.attrs.get("item_id", ip.stem))
                finally:
                    ds.close()

                opt = np.clip(opt_raw / self.opt_scale, 0.0, 2.0)
                sar = np.clip((sar_raw + 28.0) / 28.0, 0.0, 1.0)
                tgt = (lulc.astype(np.int64) - 1) if lulc is not None else np.full(valid.shape, -1, dtype=np.int64)
                tgt = np.where((valid > 0.5) & (tgt >= 0), tgt, -1)

                yield {
                    "id": item_id,
                    "x": torch.from_numpy(np.concatenate([opt, sar], axis=0)).float(),
                    "dem": torch.from_numpy(np.stack([dem, slope], axis=0)).float(),
                    "m_opt": torch.from_numpy(valid[None, :, :]).float(),
                    "target": torch.from_numpy(tgt).long(),
                }

    return STACShardIterableDataset


def make_stac_shard_dataset(
    item_paths: Sequence[Path],
    opt_scale: float = 1000.0,
    shuffle: bool = False,
    seed: int = 42,
    chunks: dict[str, int] | None = None,
):
    """Instantiate a sharded lazy STAC/COG/Dask PyTorch ``IterableDataset``."""
    cls = _make_stac_shard_dataset_class()
    return cls(item_paths=item_paths, opt_scale=opt_scale, shuffle=shuffle, seed=seed, chunks=chunks)


def run_dask_distributed_read(
    item_paths: Sequence[Path],
    n_workers: int = 2,
    threads_per_worker: int = 1,
    assets: Sequence[str] = ("optical", "sar", "dem"),
) -> dict[str, Any]:
    """Execute parallel lazy COG reads on a local ``dask.distributed`` cluster."""
    import time

    from dask import delayed
    from dask.distributed import Client, LocalCluster

    @delayed
    def _read_checksum(ip_str: str) -> tuple[int, float]:
        ds = open_item_lazy(Path(ip_str), assets=assets)
        try:
            total_px = 0
            mean_sum = 0.0
            for a in assets:
                if a in ds.data_vars:
                    arr = ds[a].compute().to_numpy()
                    total_px += int(arr.size)
                    mean_sum += float(np.nanmean(arr))
            return total_px, mean_sum
        finally:
            ds.close()

    tasks = [_read_checksum(str(Path(p).resolve())) for p in item_paths]
    t0 = time.perf_counter()
    with LocalCluster(
        n_workers=int(n_workers),
        threads_per_worker=int(threads_per_worker),
        processes=False,
        dashboard_address=None,
    ) as cluster, Client(cluster) as client:
        t_exec0 = time.perf_counter()
        results = client.compute(tasks, sync=True)
        exec_sec = time.perf_counter() - t_exec0
    total_sec = time.perf_counter() - t0

    total_px = sum(r[0] for r in results)
    n_items = len(results)
    return {
        "n_items": n_items,
        "n_workers": int(n_workers),
        "threads_per_worker": int(threads_per_worker),
        "assets": list(assets),
        "total_elements": int(total_px),
        "cluster_exec_sec": round(exec_sec, 4),
        "total_with_startup_sec": round(total_sec, 4),
        "chips_per_sec_exec": round(n_items / max(exec_sec, 1e-6), 2),
    }
