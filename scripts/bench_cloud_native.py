#!/usr/bin/env python3
"""Benchmark BHOOMI cloud-native EO storage formats: NPZ vs STAC+COG+Dask vs Zarr v3.

Measures exact disk footprint, full-cube load time, single-chip random-access latency,
and peak Python heap allocation (``tracemalloc``) across the same 20-chip portable subset.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stac_loader import (  # noqa: E402
    build_dataset_manifest,
    item_to_tensor_dict,
    list_stac_items,
    make_stac_shard_dataset,
    open_item_lazy,
    open_zarr_lazy,
    run_dask_distributed_read,
    verify_dataset_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark NPZ vs STAC/COG/Dask vs Zarr v3")
    parser.add_argument("--catalog", type=Path, default=Path("outputs/stac/catalog.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v21_geofm_chips/manifest.json"))
    parser.add_argument("--zarr", type=Path, default=Path("outputs/stac/store.zarr"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/cloud_native_bench.json"))
    parser.add_argument("--out-fig", type=Path, default=Path("outputs/figures/26_cloud_native_bench.png"))
    return parser.parse_args()


def _dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _measure_full_and_single(fn_full: Any, fn_single: Any, n_chips: int) -> dict[str, float]:
    # Warm-up metadata path briefly then measure
    tracemalloc.start()
    t0 = time.perf_counter()
    fn_full()
    dt_full = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies = []
    for _ in range(5):
        t1 = time.perf_counter()
        fn_single()
        latencies.append((time.perf_counter() - t1) * 1000.0)

    return {
        "full_read_sec": round(dt_full, 4),
        "chips_per_sec": round(n_chips / max(dt_full, 1e-6), 2),
        "single_chip_ms_median": round(float(np.median(latencies)), 2),
        "peak_python_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
    }


def main() -> int:
    args = parse_args()
    items = list_stac_items(args.catalog)
    n_chips = len(items)
    if n_chips == 0:
        raise RuntimeError(f"No STAC items found in {args.catalog}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz_root = args.manifest.resolve().parent
    chip_map = {c["chip_id"]: npz_root / c["npz_path"] for c in manifest["chips"]}
    npz_paths = [chip_map[it["id"]] for it in items]
    item_paths = [Path(it["_item_path"]) for it in items]

    # Disk footprint (strictly the same 20 chips)
    npz_bytes = sum(p.stat().st_size for p in npz_paths)
    cog_dirs = [args.catalog.resolve().parent / "cogs" / it["properties"]["bhoomi:city"] / it["id"] for it in items]
    cog_bytes = sum(_dir_bytes(d) for d in cog_dirs)
    zarr_bytes = _dir_bytes(args.zarr)

    # 1. Source NPZ
    def _npz_full() -> int:
        s = 0
        for p in npz_paths:
            with np.load(p) as z:
                s += int(z["opt_dn"].shape[0] + z["sar_db"].shape[0] + z["lulc_mask"].shape[0])
        return s

    def _npz_single() -> np.ndarray:
        with np.load(npz_paths[0]) as z:
            return z["opt_dn"][:]

    # 2. Lazy STAC + COG + Xarray/Dask
    def _stac_meta_only() -> int:
        cnt = 0
        for ip in item_paths:
            ds = open_item_lazy(ip)
            cnt += len(ds.data_vars)
            ds.close()
        return cnt

    def _stac_full() -> int:
        s = 0
        for ip in item_paths:
            rec = item_to_tensor_dict(ip)
            s += int(rec["opt_dn"].shape[0] + rec["sar_db"].shape[0] + rec["lulc_mask"].shape[0])
        return s

    def _stac_single_window() -> np.ndarray:
        ds = open_item_lazy(item_paths[0], chunks={"band": -1, "y": 112, "x": 112})
        sub = ds["optical"].isel(y=slice(0, 112), x=slice(0, 112)).compute().to_numpy()
        ds.close()
        return sub

    # 3. Zarr v3 cube (open lazy once per call)
    def _zarr_full() -> int:
        ds = open_zarr_lazy(args.zarr)
        total = int(ds["optical"].compute().shape[0] + ds["sar"].compute().shape[0] + ds["lulc_mask"].compute().shape[0])
        ds.close()
        return total

    def _zarr_single_window() -> np.ndarray:
        ds = open_zarr_lazy(args.zarr)
        sub = ds["optical"].isel(chip=0, y=slice(0, 112), x=slice(0, 112)).compute().to_numpy()
        ds.close()
        return sub

    m_npz = _measure_full_and_single(_npz_full, _npz_single, n_chips)
    t_meta0 = time.perf_counter()
    _stac_meta_only()
    stac_meta_ms = round((time.perf_counter() - t_meta0) * 1000.0, 2)
    m_stac = _measure_full_and_single(_stac_full, _stac_single_window, n_chips)
    m_stac["lazy_catalog_open_20_ms"] = stac_meta_ms
    m_zarr = _measure_full_and_single(_zarr_full, _zarr_single_window, n_chips)

    report = {
        "schema_version": "1.2",
        "subset_chips": n_chips,
        "formats": {
            "npz": {"disk_mb": round(npz_bytes / (1024.0 * 1024.0), 2), **m_npz},
            "stac_cog_dask": {"disk_mb": round(cog_bytes / (1024.0 * 1024.0), 2), **m_stac},
            "zarr_v3": {"disk_mb": round(zarr_bytes / (1024.0 * 1024.0), 2), **m_zarr},
        },
        "notes": {
            "stac_single_chip_op": "lazy 112x112 optical tile read via rioxarray/dask (partial HTTP range-ready)",
            "zarr_single_chip_op": "lazy 112x112 optical chunk read via xarray.open_zarr",
            "npz_single_chip_op": "full 224x224 optical array read (NPZ cannot do partial spatial windowing)",
        },
    }

    # --- v1.2: Zarr v3 (chip, band, y, x) chunk-size sweep ---
    base_zarr = open_zarr_lazy(args.zarr)
    opt_cube = base_zarr["optical"].compute()
    base_zarr.close()
    chunk_configs = [
        ("1x4x56x56", {"chip": 1, "opt_band": 4, "y": 56, "x": 56}),
        ("1x4x112x112", {"chip": 1, "opt_band": 4, "y": 112, "x": 112}),
        ("1x4x224x224", {"chip": 1, "opt_band": 4, "y": 224, "x": 224}),
        ("4x4x112x112", {"chip": 4, "opt_band": 4, "y": 112, "x": 112}),
    ]
    chunk_sweep: list[dict[str, Any]] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="bhoomi_chunk_sweep_"))
    try:
        for label, chunks in chunk_configs:
            zp = tmp_root / f"opt_{label}.zarr"
            ds_tmp = xr.Dataset({"optical": opt_cube.drop_encoding().chunk(chunks)})
            for cname in list(ds_tmp.coords):
                ds_tmp.coords[cname].encoding.clear()
            ds_tmp.to_zarr(zp, mode="w", zarr_format=3)
            size_mb = round(_dir_bytes(zp) / (1024.0 * 1024.0), 3)

            t_f0 = time.perf_counter()
            ds_r = xr.open_zarr(zp, chunks={})
            _ = ds_r["optical"].compute().shape
            ds_r.close()
            full_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)

            win_lats = []
            for ci in (0, min(5, n_chips - 1), min(10, n_chips - 1), min(15, n_chips - 1), n_chips - 1):
                t_w0 = time.perf_counter()
                ds_r = xr.open_zarr(zp, chunks={})
                _ = ds_r["optical"].isel(chip=ci, y=slice(56, 168), x=slice(56, 168)).compute().to_numpy()
                ds_r.close()
                win_lats.append((time.perf_counter() - t_w0) * 1000.0)

            chunk_sweep.append(
                {
                    "chunks": label,
                    "disk_mb": size_mb,
                    "full_read_ms": full_ms,
                    "random_112x112_ms_median": round(float(np.median(win_lats)), 2),
                }
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    report["zarr_v3_chunk_sweep"] = chunk_sweep

    # --- v1.2: Local dask.distributed parallel read benchmark ---
    report["dask_distributed"] = run_dask_distributed_read(
        item_paths, n_workers=2, threads_per_worker=1, assets=("optical", "sar", "dem")
    )

    # --- v1.2: Sharded PyTorch IterableDataset streaming benchmark ---
    import torch
    from torch.utils.data import DataLoader

    shard_ds = make_stac_shard_dataset(item_paths, shuffle=True, seed=42)
    loader = DataLoader(shard_ds, batch_size=4, num_workers=0)
    t_dl0 = time.perf_counter()
    batches = 0
    seen_ids: list[str] = []
    for batch in loader:
        batches += 1
        seen_ids.extend(batch["id"])
    dl_sec = time.perf_counter() - t_dl0
    report["pytorch_iterable_loader"] = {
        "batch_size": 4,
        "num_batches": batches,
        "num_items": len(seen_ids),
        "elapsed_sec": round(dl_sec, 4),
        "chips_per_sec": round(len(seen_ids) / max(dl_sec, 1e-6), 2),
    }

    # --- v1.2: Content-hash SHA-256 dataset versioning manifest ---
    manifest_out = args.catalog.resolve().parent / "version_manifest.json"
    ver_manifest = build_dataset_manifest(
        args.catalog,
        out_path=manifest_out,
        extra_meta={"subset_chips": n_chips, "source_schema": "2.1"},
    )
    ver_check = verify_dataset_manifest(manifest_out)
    report["dataset_versioning"] = {
        "manifest_path": str(manifest_out.relative_to(ROOT)) if manifest_out.is_relative_to(ROOT) else str(manifest_out),
        "version_id": ver_manifest["version_id"],
        "dataset_sha256_prefix": ver_manifest["dataset_sha256"][:24],
        "verified": bool(ver_check["valid"]),
        "checked_assets": int(ver_check["checked_assets"]),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 4-panel chart
    labels = ["NPZ\n(monolithic)", "STAC + COG\n+ Dask", "Zarr v3\n(chunked cube)"]
    keys = ["npz", "stac_cog_dask", "zarr_v3"]
    colors = ["#6c757d", "#023e8a", "#0096c7"]

    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.0), constrained_layout=True)
    disk_vals = [report["formats"][k]["disk_mb"] for k in keys]
    thr_vals = [report["formats"][k]["chips_per_sec"] for k in keys]
    lat_vals = [report["formats"][k]["single_chip_ms_median"] for k in keys]

    for ax, vals, title, ylabel in (
        (axes[0], disk_vals, "Disk Footprint (20 chips)", "MB (lower = smaller)"),
        (axes[1], thr_vals, "Full-Subset Throughput", "chips / sec (higher = faster)"),
        (axes[2], lat_vals, "Single Tile / Chip Latency", "ms median (lower = faster)"),
    ):
        bars = ax.bar(labels, vals, color=colors, width=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    cs_labels = [c["chunks"].replace("x", "×") for c in chunk_sweep]
    cs_lats = [c["random_112x112_ms_median"] for c in chunk_sweep]
    bars_cs = axes[3].bar(cs_labels, cs_lats, color="#2a9d8f", width=0.6)
    axes[3].set_title("Zarr v3 Chunk Sweep (112×112)", fontsize=11, fontweight="bold")
    axes[3].set_ylabel("ms median (lower = faster)")
    axes[3].tick_params(axis="x", labelsize=8, rotation=12)
    axes[3].grid(axis="y", alpha=0.25)
    for b, v in zip(bars_cs, cs_lats):
        axes[3].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle(
        f"BHOOMI v1.2 Cloud-Native Storage, Chunk Sweep & Streaming Benchmark — {n_chips} Multi-Sensor Chips "
        f"(manifest {ver_manifest['version_id']}, dask.distributed {report['dask_distributed']['chips_per_sec_exec']:.1f} chips/s)",
        fontsize=11.5,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=160)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
