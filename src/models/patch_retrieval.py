"""Lens-style zero-shot EO patch retrieval with positional-bias stripping & int8 lookup.

Given a collection of dense/pooled ``DOFA`` chip embeddings ``E ∈ R^{N × D}``:
  1. Centers embeddings and optionally fits an orthogonal projector removing the
     top-``k`` dominant global/positional bias directions via SVD (``P = I - U_k U_k^T``).
  2. L2-normalizes and symmetrically byte-quantizes embeddings to ``int8`` for
     compact storage (4× smaller than ``float32``) and fast cosine retrieval.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, float(eps))


class ByteQuantizedPatchIndex:
    """Compact zero-shot cosine retrieval index with optional positional-bias stripping."""

    def __init__(self, strip_top_k: int = 1) -> None:
        if strip_top_k < 0:
            raise ValueError(f"strip_top_k must be >= 0, got {strip_top_k}")
        self.strip_top_k = int(strip_top_k)
        self.ids: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self.mean_vec: np.ndarray | None = None
        self.bias_basis: np.ndarray | None = None  # (k, D)
        self.emb_int8: np.ndarray | None = None  # (N, D)
        self.scales: np.ndarray | None = None  # (N,)

    def _project(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.mean_vec is not None:
            arr = arr - self.mean_vec
        if self.bias_basis is not None and self.bias_basis.shape[0] > 0:
            # Orthogonal projection: x <- x - (x U^T) U
            arr = arr - (arr @ self.bias_basis.T) @ self.bias_basis
        return _l2_normalize(arr)

    def fit(
        self,
        embeddings: np.ndarray,
        ids: Sequence[str],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> "ByteQuantizedPatchIndex":
        emb = np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if emb.ndim != 2 or emb.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D embeddings (N, D), got {emb.shape}")
        if len(ids) != emb.shape[0]:
            raise ValueError(f"Mismatch: {len(ids)} ids for {emb.shape[0]} embeddings")
        if metadata is not None and len(metadata) != emb.shape[0]:
            raise ValueError(f"Mismatch: {len(metadata)} metadata entries for {emb.shape[0]} embeddings")

        self.ids = [str(i) for i in ids]
        self.metadata = [dict(m) for m in metadata] if metadata is not None else [{} for _ in ids]
        unit = _l2_normalize(emb)
        self.mean_vec = unit.mean(axis=0, keepdims=True)
        centered = unit - self.mean_vec

        k = min(self.strip_top_k, max(0, min(centered.shape) - 1))
        if k > 0:
            try:
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                self.bias_basis = vt[:k].astype(np.float32)
            except np.linalg.LinAlgError:
                _, _, vt = np.linalg.svd(centered.astype(np.float64), full_matrices=False)
                self.bias_basis = vt[:k].astype(np.float32)
        else:
            self.bias_basis = None

        proj = np.nan_to_num(self._project(unit), nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = np.max(np.abs(proj), axis=1)
        scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
        self.emb_int8 = np.clip(np.round(proj / scales[:, None]), -127, 127).astype(np.int8)
        self.scales = scales
        return self

    def dequantize(self) -> np.ndarray:
        if self.emb_int8 is None or self.scales is None:
            raise RuntimeError("Index has not been fitted yet.")
        return self.emb_int8.astype(np.float32) * self.scales[:, None]

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        exclude_cities: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.emb_int8 is None or self.scales is None:
            raise RuntimeError("Index has not been fitted yet.")
        q = _l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))
        q_proj = self._project(q)[0]
        db = _l2_normalize(self.dequantize())
        scores = db @ q_proj

        excluded = set(exclude_cities) if exclude_cities else set()
        order = np.argsort(-scores)
        results: list[dict[str, Any]] = []
        for idx in order:
            meta = self.metadata[int(idx)]
            if excluded and meta.get("city") in excluded:
                continue
            results.append(
                {
                    "id": self.ids[int(idx)],
                    "score": float(scores[int(idx)]),
                    "city": meta.get("city"),
                    "metadata": meta,
                }
            )
            if len(results) >= int(top_k):
                break
        return results

    def memory_savings(self) -> dict[str, int | float]:
        if self.emb_int8 is None or self.scales is None:
            return {"float32_bytes": 0, "int8_bytes": 0, "compression_ratio": 0.0}
        fp32_bytes = int(self.emb_int8.size * 4)
        i8_bytes = int(self.emb_int8.nbytes + self.scales.nbytes)
        return {
            "float32_bytes": fp32_bytes,
            "int8_bytes": i8_bytes,
            "compression_ratio": round(fp32_bytes / max(i8_bytes, 1), 3),
        }
