# SPDX-License-Identifier: Apache-2.0
"""
Vision feature cache with memory LRU and SSD persistence.

Caches the output of vision_tower + projector (image features projected
into language model space) keyed by (model_name, image_hash). This avoids
re-running the vision encoder when the same image appears with different
text contexts across multi-turn conversations.

Two-tier caching:
- In-memory LRU (OrderedDict): fast lookup for recently seen images
- SSD persistence (safetensors): survives engine restarts

Uses the same safetensors serialization infrastructure as PagedSSDCacheManager
for consistency and bfloat16 support.
"""

import errno
import hashlib
import json
import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx

from .paged_ssd_cache import (
    _extract_tensor_bytes,
    _fsync_parent_dir,
    _load_safetensors_with_nocache_gate,
    _read_safetensors_metadata_only,
    _unique_tmp_path,
    _write_safetensors_no_mx,
)

logger = logging.getLogger(__name__)

# Hex chars for subdirectory bucketing
_SUBDIR_CHARS = "0123456789abcdef"


def _composite_key(model_name: str, image_hash: str) -> str:
    """Build a composite cache key from model name and image hash."""
    return f"{model_name}:{image_hash}"


def _composite_hash(model_name: str, image_hash: str) -> str:
    """Compute a SHA256 hex digest for SSD file naming.

    Using a hash avoids filesystem issues with long model paths
    and ensures uniform directory distribution.
    """
    return hashlib.sha256(
        f"{model_name}:{image_hash}".encode()
    ).hexdigest()


@dataclass
class VisionFeatureSSDEntry:
    """Metadata for a cached vision feature stored on SSD."""

    image_hash: str
    model_name: str
    file_path: Path
    file_size: int
    created_at: float
    last_access: float
    num_tensors: int = 1  # 1 for single image, N for multi-image list
    grid: Optional[List[int]] = None  # Per-image patch grid [t, h, w].


class VisionFeatureSSDCache:
    """Two-tier vision feature cache: in-memory LRU + SSD persistence.

    Args:
        cache_dir: SSD storage directory. None for memory-only mode.
        max_size_bytes: Maximum SSD cache size in bytes (default 10GB).
        max_memory_entries: Maximum in-memory LRU entries (default 20).
        max_memory_bytes: Maximum in-memory LRU size in bytes (default 1GB).
        numerics: The model's numerics revision. Features stored under another
            revision never match.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_size_bytes: int = 10 * 1024**3,
        max_memory_entries: int = 20,
        max_memory_bytes: int = 1024**3,
        numerics: str | None = None,
        min_rms: float | None = None,
    ):
        self._cache_dir = cache_dir
        self._numerics = numerics
        self._min_rms = min_rms
        self._max_size_bytes = max_size_bytes
        self._max_memory_entries = max_memory_entries
        self._max_memory_bytes = max_memory_bytes

        # In-memory LRU cache: composite_key -> mx.array (or list[mx.array])
        self._memory_cache: OrderedDict[str, Any] = OrderedDict()
        self._memory_bytes = 0
        self._memory_entry_bytes: Dict[str, int] = {}
        # Lets a cache hit rebuild placeholder tokens without the processor.
        self._memory_grid: Dict[str, List[int]] = {}
        # Maps composite_key -> (features_ref, verified_min_rms); -1.0 means finite-only.
        self._memory_validated_ref: dict[str, tuple[Any, float]] = {}
        self._memory_lock = threading.Lock()

        # SSD index: composite_key -> VisionFeatureSSDEntry
        self._ssd_index: OrderedDict[str, VisionFeatureSSDEntry] = OrderedDict()
        self._ssd_lock = threading.RLock()
        self._ssd_total_size: int = 0

        # Background writer
        self._write_queue: queue.Queue = queue.Queue(maxsize=32)
        self._writer_shutdown = threading.Event()
        self._pending_write_keys: set = set()
        # Stores pure-Python pre-extracted write payloads only (zero MLX refs on writer thread).
        self._pending_overwrite_requests: dict[
            str,
            tuple[
                str,
                str,
                tuple[dict[str, tuple[bytes, str, list[int]]], dict[str, str], int, int],
                list[int] | None,
                bool,
            ],
        ] = {}
        # Tracks the grid of each currently in-flight write so coalesced grid=None overwrites preserve it.
        self._pending_write_grids: dict[str, list[int]] = {}
        self._pending_lock = threading.Lock()

        # Stats
        self._stats: Dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "ssd_loads": 0,
            "errors": 0,
        }

        # Initialize SSD directory and scan existing files
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._scan_existing_files()

        # Start background writer thread
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="vision-cache-writer"
        )
        self._writer_thread.start()

    def get(
        self,
        image_hash: str,
        model_name: str,
        *,
        numerics: str | None = None,
        expected_shape: tuple[int | None, ...] | None = None,
        expected_dtype: Any | None = None,
        min_rms: float | None = None,
    ) -> Any | None:
        """Look up cached vision features.

        Checks memory LRU first, then SSD. Returns None on miss or if features
        fail finite/non-zero RMS/shape/dtype validation.

        Args:
            image_hash: SHA256 hash from compute_image_hash().
            model_name: Model path for cache isolation.
            numerics: Optional per-call numerics tag (e.g. ``gpu_bf16`` vs
                ``ane_fp16_m2_v1``) for backend isolation.
            expected_shape: Optional per-tensor shape spec (``None`` wildcards).
            expected_dtype: Optional expected MLX dtype.
            min_rms: Optional minimum per-token RMS norm (tightens cache default only).

        Returns:
            Cached mx.array features, or None on miss.
        """
        if min_rms is None:
            eff_min_rms = self._min_rms
        elif self._min_rms is None:
            eff_min_rms = float(min_rms)
        else:
            eff_min_rms = max(float(self._min_rms), float(min_rms))
        model_name = self._model_key(model_name, numerics=numerics)
        key = _composite_key(model_name, image_hash)

        # Check memory LRU (zero GPU .item() syncs when already validated at >= eff_min_rms;
        # release _memory_lock before running _validate_features so GPU .item() sync never blocks peers!)
        need_base_validate = False
        need_stricter_validate = False
        candidate: Any | None = None
        meta: tuple[Any, float] | None = None
        with self._memory_lock:
            if key in self._memory_cache:
                candidate = self._memory_cache[key]
                meta = self._memory_validated_ref.get(key)
                base_ok = (
                    meta is not None
                    and meta[0] is candidate
                    and (self._min_rms is None or meta[1] >= float(self._min_rms))
                )
                need_base_validate = not base_ok
                need_stricter_validate = eff_min_rms is not None and (
                    (
                        need_base_validate
                        and (
                            self._min_rms is None
                            or float(eff_min_rms) > float(self._min_rms)
                        )
                    )
                    or (
                        not need_base_validate
                        and (meta is None or meta[1] < float(eff_min_rms))
                    )
                )
                if not need_base_validate and not need_stricter_validate:
                    if not self._matches_shape_dtype(
                        candidate,
                        expected_shape=expected_shape,
                        expected_dtype=expected_dtype,
                    ):
                        self._stats["misses"] += 1
                        return None
                    self._memory_cache.move_to_end(key)
                    self._stats["hits"] += 1
                    return candidate

        if candidate is not None:
            base_valid = True
            if need_base_validate:
                base_valid = self._validate_features(candidate, min_rms=self._min_rms)
            stricter_valid = True
            if base_valid and need_stricter_validate:
                stricter_valid = self._validate_features(candidate, min_rms=eff_min_rms)
            with self._memory_lock:
                if not base_valid:
                    if self._memory_cache.get(key) is candidate:
                        self._memory_cache.pop(key, None)
                        self._memory_bytes -= self._memory_entry_bytes.pop(key, 0)
                        self._memory_grid.pop(key, None)
                        self._memory_validated_ref.pop(key, None)
                    candidate = None
                else:
                    if self._memory_cache.get(key) is candidate:
                        prev_meta = self._memory_validated_ref.get(key)
                        prev_floor = (
                            prev_meta[1]
                            if (prev_meta is not None and prev_meta[0] is candidate)
                            else -1.0
                        )
                        if need_base_validate:
                            base_floor = (
                                float(self._min_rms)
                                if self._min_rms is not None
                                else -1.0
                            )
                            prev_floor = max(prev_floor, base_floor)
                            self._memory_validated_ref[key] = (candidate, prev_floor)
                        if need_stricter_validate and stricter_valid and eff_min_rms is not None:
                            self._memory_validated_ref[key] = (
                                candidate,
                                max(prev_floor, float(eff_min_rms)),
                            )
                    if not stricter_valid:
                        # Caller-specific stricter min_rms miss: preserve valid cached entry.
                        self._stats["misses"] += 1
                        return None
                    if not self._matches_shape_dtype(
                        candidate,
                        expected_shape=expected_shape,
                        expected_dtype=expected_dtype,
                    ):
                        self._stats["misses"] += 1
                        return None
                    if self._memory_cache.get(key) is candidate:
                        self._memory_cache.move_to_end(key)
                    self._stats["hits"] += 1
                    return candidate

        # Check SSD
        if self._cache_dir is not None:
            features = self._load_from_ssd(
                key,
                min_rms=eff_min_rms,
                expected_shape=expected_shape,
                expected_dtype=expected_dtype,
            )
            if features is not None:
                # Promote to memory cache
                with self._ssd_lock:
                    entry = self._ssd_index.get(key)
                    grid = entry.grid if entry is not None else None
                with self._memory_lock:
                    resident = self._memory_put(key, features)
                    if resident:
                        base_floor = (
                            float(self._min_rms)
                            if self._min_rms is not None
                            else -1.0
                        )
                        eff_floor = (
                            float(eff_min_rms) if eff_min_rms is not None else -1.0
                        )
                        self._memory_validated_ref[key] = (
                            features,
                            max(base_floor, eff_floor),
                        )
                        if grid is not None:
                            self._memory_grid[key] = grid
                self._stats["hits"] += 1
                self._stats["ssd_loads"] += 1
                return features

        self._stats["misses"] += 1
        return None

    def put(
        self,
        image_hash: str,
        model_name: str,
        features: Any,
        grid: list[int] | None = None,
        *,
        numerics: str | None = None,
        expected_shape: tuple[int | None, ...] | None = None,
        expected_dtype: Any | None = None,
        min_rms: float | None = None,
        force_overwrite: bool = False,
    ) -> None:
        """Store vision features in the cache.

        Must be called after mx.eval(features) on the MLX executor thread.

        Args:
            image_hash: SHA256 hash from compute_image_hash().
            model_name: Model path for cache isolation.
            features: Evaluated mx.array (or list of mx.array for multi-image).
            grid: Optional per-image patch grid ``[t, h, w]``.
            numerics: Optional per-call numerics tag isolating dual backends.
            expected_shape: Optional per-tensor shape spec (``None`` wildcards).
            expected_dtype: Optional expected MLX dtype.
            min_rms: Optional minimum per-token RMS norm (tightens cache default only).
            force_overwrite: When True, overwrite existing SSD entry atomically.
        """
        if min_rms is None:
            eff_min_rms = self._min_rms
        elif self._min_rms is None:
            eff_min_rms = float(min_rms)
        else:
            eff_min_rms = max(float(self._min_rms), float(min_rms))
        if not self._validate_features(
            features,
            min_rms=eff_min_rms,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype,
        ):
            logger.warning(
                "Refusing to cache invalid/non-finite/collapsed vision features for %s (%s)",
                model_name,
                image_hash[:16],
            )
            return

        model_name = self._model_key(model_name, numerics=numerics)
        key = _composite_key(model_name, image_hash)

        # Store in memory LRU
        with self._memory_lock:
            resident = self._memory_put(key, features)
            if resident:
                floor = float(eff_min_rms) if eff_min_rms is not None else -1.0
                self._memory_validated_ref[key] = (features, floor)
                if grid is not None:
                    self._memory_grid[key] = list(grid)

        # Enqueue SSD write
        if self._cache_dir is not None:
            self._enqueue_ssd_write(
                key,
                image_hash,
                model_name,
                features,
                grid,
                force_overwrite=force_overwrite,
            )

        self._stats["saves"] += 1

    def get_grid(
        self,
        image_hash: str,
        model_name: str,
        *,
        numerics: str | None = None,
    ) -> list[int] | None:
        """Return the cached patch grid ``[t, h, w]``, or None if not stored."""
        key = _composite_key(
            self._model_key(model_name, numerics=numerics), image_hash
        )
        with self._memory_lock:
            grid = self._memory_grid.get(key)
        if grid is not None:
            return grid
        if self._cache_dir is not None:
            with self._ssd_lock:
                entry = self._ssd_index.get(key)
                return entry.grid if entry is not None else None
        return None

    def _model_key(self, model_name: str, numerics: str | None = None) -> str:
        # Stored in SSD metadata too, so the revision survives a restart scan.
        base_num = self._numerics or None
        if not numerics:
            effective = base_num
        elif base_num is None or numerics == base_num:
            effective = numerics
        else:
            effective = f"{base_num}|{numerics}"
        if not effective:
            return model_name
        return f"{model_name}#numerics={effective}"

    def close(self) -> None:
        """Shut down the background writer and flush pending writes."""
        with self._memory_lock:
            self._memory_cache.clear()
            self._memory_grid.clear()
            self._memory_entry_bytes.clear()
            self._memory_validated_ref.clear()
            self._memory_bytes = 0
        with self._pending_lock:
            self._writer_shutdown.set()
            self._pending_overwrite_requests.clear()
            self._pending_write_grids.clear()
        # Send sentinel to unblock the writer
        try:
            self._write_queue.put_nowait(None)
        except queue.Full:
            pass
        self._writer_thread.join(timeout=10.0)
        logger.debug(
            "Vision feature cache closed: %s",
            {k: v for k, v in self._stats.items() if v > 0},
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of cache statistics."""
        return dict(self._stats)

    # ── Memory LRU helpers ──────────────────────────────────────────

    def _memory_put(self, key: str, features: Any) -> bool:
        """Insert into memory LRU, evicting oldest if over limits.

        Returns False when an entry larger than the budget evicts itself.

        Caller must hold _memory_lock.
        """
        nbytes = self._features_bytes(features)
        if key in self._memory_cache:
            self._memory_cache.move_to_end(key)
            self._memory_bytes += nbytes - self._memory_entry_bytes.get(key, 0)
        else:
            self._memory_bytes += nbytes
        self._memory_cache[key] = features
        self._memory_entry_bytes[key] = nbytes

        # Evict oldest if over either limit, including after a replace.
        while self._memory_cache and (
            self._memory_bytes > self._max_memory_bytes
            or len(self._memory_cache) > self._max_memory_entries
        ):
            evicted_key, _ = self._memory_cache.popitem(last=False)
            self._memory_bytes -= self._memory_entry_bytes.pop(evicted_key, 0)
            self._memory_grid.pop(evicted_key, None)
            self._memory_validated_ref.pop(evicted_key, None)
        return key in self._memory_cache

    @staticmethod
    def _features_bytes(features: Any) -> int:
        """Accounted bytes of a cached feature tensor (or tensor list)."""
        if isinstance(features, (list, tuple)):
            return sum(int(f.nbytes) for f in features)
        return int(features.nbytes)

    @staticmethod
    def _features_finite(features: mx.array | list[mx.array]) -> bool:
        tensors = features if isinstance(features, (list, tuple)) else [features]
        if not tensors:
            return False
        return bool(mx.stack([mx.isfinite(t).all() for t in tensors]).all().item())

    @staticmethod
    def _matches_shape_dtype(
        features: Any,
        *,
        expected_shape: tuple[int | None, ...] | None = None,
        expected_dtype: Any | None = None,
    ) -> bool:
        """Pure-metadata shape/dtype check (zero GPU syncs, never unlinks valid files)."""
        tensors = list(features) if isinstance(features, (list, tuple)) else [features]
        if not tensors:
            return False
        for t in tensors:
            if expected_dtype is not None and t.dtype != expected_dtype:
                return False
            if expected_shape is not None:
                if len(t.shape) != len(expected_shape):
                    return False
                for actual_d, exp_d in zip(t.shape, expected_shape):
                    if exp_d is not None and int(actual_d) != int(exp_d):
                        return False
        return True

    @staticmethod
    def _validate_features(
        features: Any,
        *,
        min_rms: float | None = None,
        expected_shape: tuple[int | None, ...] | None = None,
        expected_dtype: Any | None = None,
    ) -> bool:
        """Validate finiteness, optional shape/dtype, and optional per-token RMS norm.

        Rejects finite 0.0-collapsed vision features whenever ``min_rms`` is set.
        """
        tensors = list(features) if isinstance(features, (list, tuple)) else [features]
        if not tensors:
            return False
        if not VisionFeatureSSDCache._matches_shape_dtype(
            tensors, expected_shape=expected_shape, expected_dtype=expected_dtype
        ):
            return False
        if not VisionFeatureSSDCache._features_finite(tensors):
            return False
        for t in tensors:
            if min_rms is not None:
                if t.size == 0:
                    return False
                t32 = t.astype(mx.float32)
                rms = mx.sqrt(mx.mean(t32 * t32, axis=-1))
                if bool(mx.any(rms < float(min_rms)).item()):
                    return False
        return True

    # ── SSD persistence ─────────────────────────────────────────────

    def _file_path_for_key(self, key: str) -> Path:
        """Compute SSD file path from composite key."""
        h = hashlib.sha256(key.encode()).hexdigest()
        subdir = h[0]
        if self._cache_dir is None:
            raise RuntimeError("SSD cache directory is not configured")
        return self._cache_dir / subdir / f"{h}.safetensors"

    @staticmethod
    def _prepare_ssd_write_payload(
        image_hash: str,
        model_name: str,
        features: Any,
        new_grid: list[int] | None,
    ) -> tuple[dict[str, tuple[bytes, str, list[int]]], dict[str, str], int, int]:
        """Extract raw tensor bytes and metadata on the caller (Metal-safe) thread."""
        tensors_raw: dict[str, tuple[bytes, str, list[int]]] = {}
        num_tensors = 1

        if isinstance(features, list):
            num_tensors = len(features)
            for i, feat in enumerate(features):
                tensors_raw[f"feature_{i}"] = _extract_tensor_bytes(feat)
        else:
            tensors_raw["feature"] = _extract_tensor_bytes(features)

        metadata = {
            "image_hash": image_hash,
            "model_name": model_name,
            "num_tensors": str(num_tensors),
            "created_at": str(time.time()),
        }
        if new_grid is not None:
            metadata["grid_thw"] = json.dumps(new_grid)

        estimated_size = sum(len(raw) for raw, _, _ in tensors_raw.values())
        return tensors_raw, metadata, num_tensors, estimated_size

    def _enqueue_ssd_write(
        self,
        key: str,
        image_hash: str,
        model_name: str,
        features: Any,
        grid: list[int] | None = None,
        *,
        force_overwrite: bool = False,
    ) -> None:
        """Extract tensor bytes on the caller (Metal-safe) thread and enqueue SSD write."""
        new_grid = list(grid) if grid is not None else None
        prepared: (
            tuple[dict[str, tuple[bytes, str, list[int]]], dict[str, str], int, int]
            | None
        ) = None
        with self._pending_lock:
            already_pending = key in self._pending_write_keys
            if not already_pending:
                self._pending_write_keys.add(key)
                if new_grid is not None:
                    self._pending_write_grids[key] = list(new_grid)
                else:
                    self._pending_write_grids.pop(key, None)

        if already_pending:
            # Non-overwrite duplicate of an in-flight write needs no extra extraction.
            if not force_overwrite and new_grid is None:
                return
            try:
                prepared = self._prepare_ssd_write_payload(
                    image_hash, model_name, features, new_grid
                )
            except Exception as e:
                logger.debug("Failed to prepare coalesced vision feature write: %s", e)
                return
            if prepared[3] > self._max_size_bytes:
                logger.debug(
                    "Vision cache entry (%d B) exceeds max SSD budget (%d B); skipping",
                    prepared[3],
                    self._max_size_bytes,
                )
                return
            with self._pending_lock:
                if key in self._pending_write_keys:
                    # Coalesce pure-Python payload only — zero MLX calls on writer thread.
                    prev = self._pending_overwrite_requests.get(key)
                    prev_grid = (
                        prev[3]
                        if prev is not None
                        else self._pending_write_grids.get(key)
                    )
                    merged_grid = (
                        list(new_grid)
                        if new_grid is not None
                        else (list(prev_grid) if prev_grid is not None else None)
                    )
                    merged_force = force_overwrite or (
                        bool(prev[4]) if prev is not None else False
                    )
                    self._pending_overwrite_requests[key] = (
                        image_hash,
                        model_name,
                        prepared,
                        merged_grid,
                        merged_force,
                    )
                    return
                self._pending_write_keys.add(key)
                if new_grid is not None:
                    self._pending_write_grids[key] = list(new_grid)
                else:
                    self._pending_write_grids.pop(key, None)
        else:
            # Fast-skip unchanged existing entries before extracting bytes.
            skip_existing = False
            with self._ssd_lock:
                existing = self._ssd_index.get(key)
                if existing is not None:
                    needs_grid_upgrade = (
                        new_grid is not None and existing.grid != new_grid
                    )
                    file_missing = not existing.file_path.exists()
                    if (
                        not force_overwrite
                        and not needs_grid_upgrade
                        and not file_missing
                    ):
                        existing.last_access = time.time()
                        self._ssd_index.move_to_end(key)
                        skip_existing = True
            if skip_existing:
                retry_req = None
                with self._pending_lock:
                    self._pending_write_keys.discard(key)
                    self._pending_write_grids.pop(key, None)
                    popped = self._pending_overwrite_requests.pop(key, None)
                    if popped is not None and not self._writer_shutdown.is_set():
                        self._pending_write_keys.add(key)
                        if popped[3] is not None:
                            self._pending_write_grids[key] = list(popped[3])
                        retry_req = popped
                if retry_req is not None and not self._writer_shutdown.is_set():
                    r_hash, r_model, r_prep, r_grid, r_force = retry_req
                    self._submit_prepared_ssd_write(
                        key,
                        r_hash,
                        r_model,
                        r_prep,
                        new_grid=r_grid,
                        force_overwrite=r_force,
                    )
                return
            try:
                prepared = self._prepare_ssd_write_payload(
                    image_hash, model_name, features, new_grid
                )
            except Exception as e:
                logger.debug("Failed to prepare vision feature for SSD write: %s", e)
                with self._pending_lock:
                    self._pending_write_keys.discard(key)
                    self._pending_write_grids.pop(key, None)
                    self._pending_overwrite_requests.pop(key, None)
                return

        self._submit_prepared_ssd_write(
            key,
            image_hash,
            model_name,
            prepared,
            new_grid=new_grid,
            force_overwrite=force_overwrite,
        )

    def _submit_prepared_ssd_write(
        self,
        key: str,
        image_hash: str,
        model_name: str,
        prepared: tuple[
            dict[str, tuple[bytes, str, list[int]]], dict[str, str], int, int
        ],
        *,
        new_grid: list[int] | None = None,
        force_overwrite: bool = False,
    ) -> None:
        """Pure-Python SSD enqueue (zero MLX calls; safe on writer thread retries)."""
        cur: (
            tuple[
                str,
                str,
                tuple[
                    dict[str, tuple[bytes, str, list[int]]],
                    dict[str, str],
                    int,
                    int,
                ],
                list[int] | None,
                bool,
            ]
            | None
        ) = (image_hash, model_name, prepared, new_grid, force_overwrite)
        while cur is not None:
            c_hash, c_model, c_prep, c_grid, c_force = cur
            cur = None
            is_overwrite = False
            prev_entry: VisionFeatureSSDEntry | None = None
            with self._ssd_lock:
                existing = self._ssd_index.get(key)
                if existing is not None:
                    needs_grid_upgrade = (
                        c_grid is not None and existing.grid != c_grid
                    )
                    file_missing = not existing.file_path.exists()
                    if (
                        not c_force
                        and not needs_grid_upgrade
                        and not file_missing
                    ):
                        existing.last_access = time.time()
                        self._ssd_index.move_to_end(key)
                        with self._pending_lock:
                            self._pending_write_keys.discard(key)
                            self._pending_write_grids.pop(key, None)
                            popped = self._pending_overwrite_requests.pop(key, None)
                            if (
                                popped is not None
                                and not self._writer_shutdown.is_set()
                            ):
                                self._pending_write_keys.add(key)
                                if popped[3] is not None:
                                    self._pending_write_grids[key] = list(popped[3])
                                cur = popped
                        continue
                    is_overwrite = existing.file_path.exists()
                    prev_entry = existing
                    if c_grid is None and existing.grid is not None:
                        c_grid = list(existing.grid)

            try:
                tensors_raw, metadata, num_tensors, estimated_size = c_prep
                if c_grid is not None and not metadata.get("grid_thw"):
                    metadata = {**metadata, "grid_thw": json.dumps(c_grid)}
                file_path = self._file_path_for_key(key)
                if estimated_size > self._max_size_bytes:
                    logger.debug(
                        "Vision cache entry (%d B) exceeds max SSD budget (%d B); skipping",
                        estimated_size,
                        self._max_size_bytes,
                    )
                    popped = None
                    with self._pending_lock:
                        self._pending_write_keys.discard(key)
                        self._pending_write_grids.pop(key, None)
                        cand = self._pending_overwrite_requests.pop(key, None)
                        if cand is not None and not self._writer_shutdown.is_set():
                            self._pending_write_keys.add(key)
                            if cand[3] is not None:
                                self._pending_write_grids[key] = list(cand[3])
                            popped = cand
                    if popped is not None:
                        cur = popped
                        continue
                    return

                now = time.time()
                entry = VisionFeatureSSDEntry(
                    image_hash=c_hash,
                    model_name=c_model,
                    file_path=file_path,
                    file_size=estimated_size,
                    created_at=now,
                    last_access=now,
                    num_tensors=num_tensors,
                    grid=c_grid,
                )
                if not is_overwrite:
                    with self._ssd_lock:
                        if key in self._ssd_index:
                            self._ssd_total_size -= self._ssd_index[key].file_size
                        self._ssd_index[key] = entry
                        self._ssd_index.move_to_end(key)
                        self._ssd_total_size += estimated_size
                        self._evict_ssd_if_needed(exclude_key=key)

                # Enqueue write (for overwrites, _ssd_index swaps entry post-rename!)
                try:
                    self._write_queue.put_nowait(
                        (
                            key,
                            tensors_raw,
                            metadata,
                            file_path,
                            is_overwrite,
                            prev_entry,
                            entry,
                        )
                    )
                except queue.Full:
                    logger.debug(
                        "Vision cache write queue full, dropping write for %s",
                        key[:32],
                    )
                    if not is_overwrite:
                        with self._ssd_lock:
                            if key in self._ssd_index:
                                self._ssd_total_size -= self._ssd_index[key].file_size
                                del self._ssd_index[key]
                    with self._pending_lock:
                        self._pending_write_keys.discard(key)
                        self._pending_write_grids.pop(key, None)
                        self._pending_overwrite_requests.pop(key, None)

            except Exception as e:
                logger.debug("Failed to enqueue vision feature SSD write: %s", e)
                with self._pending_lock:
                    self._pending_write_keys.discard(key)
                    self._pending_write_grids.pop(key, None)
                    self._pending_overwrite_requests.pop(key, None)

    def _evict_ssd_if_needed(self, *, exclude_key: str | None = None) -> None:
        """Evict oldest SSD entries until total size is under limit.

        Caller must hold _ssd_lock.
        """
        while self._ssd_total_size > self._max_size_bytes and self._ssd_index:
            oldest_key = next(iter(self._ssd_index))
            if oldest_key == exclude_key:
                if len(self._ssd_index) <= 1:
                    break
                # Keep the entry currently being written; evict the next-oldest key.
                victim_key = next(k for k in self._ssd_index if k != exclude_key)
                oldest = self._ssd_index.pop(victim_key)
            else:
                _, oldest = self._ssd_index.popitem(last=False)
            self._ssd_total_size -= oldest.file_size
            # Delete file in background (non-blocking)
            try:
                if oldest.file_path.exists():
                    oldest.file_path.unlink()
            except Exception as e:
                logger.warning(
                    "Failed to remove evicted vision cache file %s: %s",
                    oldest.file_path,
                    e,
                )

    def _load_from_ssd(
        self,
        key: str,
        *,
        min_rms: float | None = None,
        expected_shape: tuple[int | None, ...] | None = None,
        expected_dtype: Any | None = None,
    ) -> Any | None:
        """Load cached features from SSD.

        Args:
            key: Composite cache key.
            min_rms: Optional minimum per-token RMS norm.
            expected_shape: Optional per-tensor shape spec.
            expected_dtype: Optional expected dtype.

        Returns:
            mx.array (or list[mx.array]) if found and valid, None otherwise.
        """
        with self._ssd_lock:
            entry = self._ssd_index.get(key)
            if entry is None:
                return None
            file_path = entry.file_path
            num_tensors = entry.num_tensors

        try:
            if not file_path.exists():
                # File was deleted externally
                with self._ssd_lock:
                    if key in self._ssd_index:
                        self._ssd_total_size -= self._ssd_index[key].file_size
                        del self._ssd_index[key]
                return None

            # NP-11 (RT1-D1-27): mx.view + raw uint8 FP8/E8M0 + F_NOCACHE strictly >= 2 MiB
            arrays = _load_safetensors_with_nocache_gate(file_path, return_metadata=False)

            if num_tensors == 1 and "feature" in arrays:
                features = arrays["feature"]
            else:
                features = []
                for i in range(num_tensors):
                    tensor_key = f"feature_{i}"
                    if tensor_key in arrays:
                        features.append(arrays[tensor_key])
                    else:
                        logger.warning(
                            "Missing tensor %s in %s", tensor_key, file_path
                        )
                        return None

            # Corruption check (finite + baseline cache min_rms): failures unlink the corrupt file.
            if not self._validate_features(features, min_rms=self._min_rms):
                raise ValueError(
                    "cached vision features failed finite/norm validation"
                )
            # Caller-specific min_rms / shape / dtype checks: mismatch returns None WITHOUT unlinking.
            if (
                min_rms is not None
                and (self._min_rms is None or float(min_rms) > float(self._min_rms))
                and not self._validate_features(features, min_rms=min_rms)
            ):
                return None
            if not self._matches_shape_dtype(
                features,
                expected_shape=expected_shape,
                expected_dtype=expected_dtype,
            ):
                logger.debug(
                    "Cached vision features in %s did not match expected shape/dtype",
                    file_path,
                )
                return None

            # Update access time
            with self._ssd_lock:
                if key in self._ssd_index:
                    self._ssd_index[key].last_access = time.time()
                    self._ssd_index.move_to_end(key)

            return features

        except Exception as e:
            logger.warning("Failed to load vision features from %s: %s", file_path, e)
            self._stats["errors"] += 1
            # Remove corrupted entry
            with self._ssd_lock:
                if key in self._ssd_index:
                    self._ssd_total_size -= self._ssd_index[key].file_size
                    del self._ssd_index[key]
            try:
                if file_path.exists():
                    file_path.unlink()
            except Exception as e:
                logger.warning(
                    "Failed to remove unusable vision cache file %s: %s",
                    file_path,
                    e,
                )
            return None

    def _scan_existing_files(self) -> None:
        """Scan SSD cache directory for existing files and rebuild index."""
        if self._cache_dir is None:
            return

        scanned = 0
        indexed = 0
        errors = 0

        for subdir_char in _SUBDIR_CHARS:
            subdir_path = self._cache_dir / subdir_char
            if not subdir_path.exists():
                continue

            for file_path in subdir_path.glob("*.safetensors"):
                scanned += 1
                try:
                    # NP-11 (RT1-D1-27): Header-only struct.unpack("<Q")+json.loads (zero tensor payload I/O!)
                    metadata = _read_safetensors_metadata_only(file_path)
                    image_hash = metadata.get("image_hash", "")
                    model_name = metadata.get("model_name", "")
                    num_tensors = int(metadata.get("num_tensors", "1"))

                    if not image_hash or not model_name:
                        errors += 1
                        continue

                    key = _composite_key(model_name, image_hash)
                    file_stat = file_path.stat()

                    grid = None
                    grid_raw = metadata.get("grid_thw")
                    if grid_raw:
                        try:
                            parsed = json.loads(grid_raw)
                            if (
                                isinstance(parsed, list)
                                and len(parsed) == 3
                                and all(isinstance(v, int) and not isinstance(v, bool) for v in parsed)
                            ):
                                grid = parsed
                        except (ValueError, TypeError):
                            grid = None

                    entry = VisionFeatureSSDEntry(
                        image_hash=image_hash,
                        model_name=model_name,
                        file_path=file_path,
                        file_size=file_stat.st_size,
                        created_at=file_stat.st_ctime,
                        last_access=file_stat.st_mtime,
                        num_tensors=num_tensors,
                        grid=grid,
                    )
                    self._ssd_index[key] = entry
                    self._ssd_total_size += file_stat.st_size
                    indexed += 1

                except Exception as e:
                    logger.debug("Failed to read vision cache file %s: %s", file_path, e)
                    errors += 1

        if scanned > 0:
            logger.info(
                "Vision feature SSD cache scan: scanned=%d, indexed=%d, errors=%d, "
                "total_size=%.1fMB",
                scanned, indexed, errors, self._ssd_total_size / (1024 * 1024),
            )

    # ── Background writer ───────────────────────────────────────────

    def _writer_loop(self) -> None:
        """Background writer thread. Writes safetensors files using pure Python I/O."""
        while True:
            try:
                item = self._write_queue.get(timeout=1.0)
            except queue.Empty:
                if self._writer_shutdown.is_set():
                    break
                continue

            if item is None:  # Sentinel for shutdown
                break

            key, tensors_raw, metadata, file_path, is_overwrite, _prev_entry, new_entry = item
            temp_path = None
            retry_req = None

            try:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = _unique_tmp_path(file_path)
                actual_size = _write_safetensors_no_mx(
                    str(temp_path), tensors_raw, metadata
                )

                # Atomic rename
                os.rename(str(temp_path), str(file_path))
                _fsync_parent_dir(file_path)

                # Swap index entry atomically post-rename; unlink orphan if evicted mid-write.
                evicted_mid_write = False
                with self._ssd_lock:
                    existing = self._ssd_index.get(key)
                    if existing is None:
                        evicted_mid_write = True
                    else:
                        old_size = existing.file_size
                        new_entry.file_size = actual_size
                        self._ssd_total_size += actual_size - old_size
                        self._ssd_index[key] = new_entry
                        self._ssd_index.move_to_end(key)
                        self._evict_ssd_if_needed(exclude_key=key)
                if evicted_mid_write:
                    try:
                        if file_path.exists():
                            file_path.unlink()
                    except Exception as unlink_err:
                        logger.warning(
                            "Failed to clean up evicted vision cache file %s: %s",
                            file_path,
                            unlink_err,
                        )

            except Exception as e:
                if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):
                    logger.warning("Vision cache disk full: %s", e)
                else:
                    logger.warning("Vision cache background write failed: %s", e)
                self._stats["errors"] += 1
                # On overwrite failure, leave prev_entry untouched in _ssd_index & on disk.
                if not is_overwrite:
                    with self._ssd_lock:
                        if key in self._ssd_index:
                            self._ssd_total_size -= self._ssd_index[key].file_size
                            del self._ssd_index[key]
                cleanup_paths = (temp_path,) if is_overwrite else (temp_path, file_path)
                for p in cleanup_paths:
                    try:
                        if p is not None and p.exists():
                            p.unlink()
                    except Exception as e:
                        logger.warning(
                            "Failed to clean up vision cache file %s: %s", p, e
                        )
            finally:
                with self._pending_lock:
                    self._pending_write_keys.discard(key)
                    self._pending_write_grids.pop(key, None)
                    popped = self._pending_overwrite_requests.pop(key, None)
                    if popped is not None and not self._writer_shutdown.is_set():
                        self._pending_write_keys.add(key)
                        if popped[3] is not None:
                            self._pending_write_grids[key] = list(popped[3])
                        retry_req = popped
                if retry_req is not None and not self._writer_shutdown.is_set():
                    r_hash, r_model, r_prep, r_grid, r_force = retry_req
                    self._submit_prepared_ssd_write(
                        key,
                        r_hash,
                        r_model,
                        r_prep,
                        new_grid=r_grid,
                        force_overwrite=r_force,
                    )
