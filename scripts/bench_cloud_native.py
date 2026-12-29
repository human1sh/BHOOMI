#!/usr/bin/env python3
"""Benchmark BHOOMI cloud-native EO storage formats: NPZ vs STAC+COG+Dask vs Zarr v3.

Measures exact disk footprint, full-cube load time, single-chip random-access latency,
and peak Python heap allocation (``tracemalloc``) across the same 20-chip portable subset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stac_loader import item_to_tensor_dict, list_stac_items, open_item_lazy, open_zarr_lazy  # noqa: E402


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
        "schema_version": "1.0",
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

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 3-panel chart
    labels = ["NPZ\n(monolithic)", "STAC + COG\n+ Dask", "Zarr v3\n(chunked cube)"]
    keys = ["npz", "stac_cog_dask", "zarr_v3"]
    colors = ["#6c757d", "#023e8a", "#0096c7"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)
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

    fig.suptitle(
        f"BHOOMI Cloud-Native Storage Benchmark — {n_chips} Multi-Sensor Chips (7 Assets, 224×224 px)",
        fontsize=12,
        fontweight="bold",
    )
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=160)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
