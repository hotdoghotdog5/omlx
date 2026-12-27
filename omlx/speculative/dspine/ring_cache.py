# SPDX-License-Identifier: Apache-2.0
"""Atomic LRU SSD sidecar persistence for DSpine context rings (OPT-206).

Persists the valid active slots of a DSpine drafter's per-layer K/V context
ring under ``<paged_ssd_cache_dir>/dspine_rings/`` using safetensors + JSON
metadata (zero pickle, zero secrets, atomic rename, bounded disk cap, safe
degradation on missing or corrupt files).
"""

from __future__ import annotations

import array
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

logger = logging.getLogger(__name__)

_DEFAULT_MAX_GB = 4.0
_BLOCK_STEP = 256


def ring_cache_enabled() -> bool:
    return os.environ.get("OMLX_DSPINE_RING_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def ring_cache_max_bytes() -> int:
    raw = os.environ.get("OMLX_DSPINE_RING_CACHE_MAX_GB", "").strip()
    try:
        gb = float(raw) if raw else _DEFAULT_MAX_GB
    except ValueError:
        gb = _DEFAULT_MAX_GB
    return max(64 * 1024 * 1024, int(gb * (1024**3)))


def prefix_hash(checkpoint_key: str, tokens: Sequence[int], length: int) -> str:
    """Deterministic SHA-256 hash of ``(checkpoint_key, tokens[:length])``."""
    h = hashlib.sha256()
    h.update(checkpoint_key.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(str(int(length)).encode("ascii"))
    h.update(b"\x00")
    if length > 0:
        arr = array.array("I", (int(t) & 0xFFFFFFFF for t in tokens[:length]))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class _EntryMeta:
    entry_id: str
    checkpoint_key: str
    fed: int
    n_layers: int
    active_len: int
    size_bytes: int
    mtime: float
    prefix_hashes: dict[str, int]  # hash_hex -> prefix_length


class DSpineRingSidecarStore:
    """Atomic, bounded-size LRU disk store for DSpine context rings."""

    def __init__(self, root_dir: str | Path, max_bytes: int | None = None):
        self.root = Path(root_dir)
        self.max_bytes = int(max_bytes if max_bytes is not None else ring_cache_max_bytes())
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _EntryMeta] = OrderedDict()
        self._hash_to_entry: dict[str, str] = {}
        self._total_bytes = 0
        self._ready = False
        self._init_dir()

    def _init_dir(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._scan_existing()
            self._ready = True
        except OSError as exc:
            logger.warning("DSpine ring sidecar store disabled (%s): %s", self.root, exc)
            self._ready = False

    def _meta_path(self, entry_id: str) -> Path:
        return self.root / f"{entry_id}.meta.json"

    def _data_path(self, entry_id: str) -> Path:
        return self.root / f"{entry_id}.safetensors"

    def _scan_existing(self) -> None:
        found: list[_EntryMeta] = []
        for meta_file in self.root.glob("*.meta.json"):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                entry_id = str(raw["entry_id"])
                data_file = self._data_path(entry_id)
                if not data_file.is_file():
                    meta_file.unlink(missing_ok=True)
                    continue
                size_bytes = int(data_file.stat().st_size)
                meta = _EntryMeta(
                    entry_id=entry_id,
                    checkpoint_key=str(raw["checkpoint_key"]),
                    fed=int(raw["fed"]),
                    n_layers=int(raw["n_layers"]),
                    active_len=int(raw["active_len"]),
                    size_bytes=size_bytes,
                    mtime=float(raw.get("mtime") or data_file.stat().st_mtime),
                    prefix_hashes={
                        str(k): int(v) for k, v in (raw.get("prefix_hashes") or {}).items()
                    },
                )
                found.append(meta)
            except Exception:
                try:
                    meta_file.unlink(missing_ok=True)
                except OSError:
                    pass
        found.sort(key=lambda m: m.mtime)
        for meta in found:
            self._register_locked(meta)
        self._evict_locked()

    def _register_locked(self, meta: _EntryMeta) -> None:
        old = self._entries.pop(meta.entry_id, None)
        if old is not None:
            self._total_bytes -= old.size_bytes
            for h in old.prefix_hashes:
                if self._hash_to_entry.get(h) == old.entry_id:
                    self._hash_to_entry.pop(h, None)
        self._entries[meta.entry_id] = meta
        self._total_bytes += meta.size_bytes
        for h in meta.prefix_hashes:
            self._hash_to_entry[h] = meta.entry_id

    def _remove_locked(self, entry_id: str) -> None:
        meta = self._entries.pop(entry_id, None)
        if meta is not None:
            self._total_bytes -= meta.size_bytes
            for h in meta.prefix_hashes:
                if self._hash_to_entry.get(h) == entry_id:
                    self._hash_to_entry.pop(h, None)
        for p in (self._data_path(entry_id), self._meta_path(entry_id)):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _evict_locked(self) -> None:
        while self._total_bytes > self.max_bytes and len(self._entries) > 1:
            oldest_id, _ = next(iter(self._entries.items()))
            self._remove_locked(oldest_id)

    def has_prefix(
        self,
        checkpoint_key: str,
        prompt_tokens: Sequence[int],
        cached: int,
        capacity: int,
    ) -> bool:
        if not self._ready or not ring_cache_enabled() or cached <= 0:
            return False
        h = prefix_hash(checkpoint_key, prompt_tokens, cached)
        with self._lock:
            entry_id = self._hash_to_entry.get(h)
            if entry_id is None:
                return False
            meta = self._entries.get(entry_id)
            if meta is None or meta.checkpoint_key != checkpoint_key:
                return False
            delta = meta.fed - int(cached)
            if delta < 0 or delta >= int(capacity):
                return False
            return self._data_path(entry_id).is_file()

    def put(
        self,
        checkpoint_key: str,
        tokens: Sequence[int],
        rings: list,
        fed: int,
        *,
        capacity: int,
        prompt_len: int | None = None,
    ) -> str | None:
        if not self._ready or not ring_cache_enabled():
            return None
        fed = int(fed)
        if fed <= 0 or not rings or len(tokens) < fed:
            return None

        pos_arr = rings[0][2]  # [1, cap] int32
        mx.eval(pos_arr)
        pos_list = pos_arr[0].tolist()
        valid_indices = [idx for idx, p in enumerate(pos_list) if 0 <= int(p) < fed]
        if not valid_indices:
            return None

        idx_arr = mx.array(valid_indices, dtype=mx.int32)
        tensors: dict[str, mx.array] = {}
        tensors["pos"] = mx.contiguous(pos_arr[:, idx_arr].astype(mx.int32))
        for li, (k, v, _p) in enumerate(rings):
            tensors[f"k_{li}"] = mx.contiguous(k[:, :, idx_arr, :])
            tensors[f"v_{li}"] = mx.contiguous(v[:, :, idx_arr, :])
        mx.eval(*tensors.values())

        # Collect prefix hashes for exact fed, prompt end boundaries, and 256-tok blocks.
        min_pos = max(1, fed - int(capacity) + 1, min(int(pos_list[idx]) for idx in valid_indices) + 1)
        cand_lens: set[int] = {fed}
        if prompt_len is not None:
            for p_off in (0, 1, 2):
                pl = int(prompt_len) - p_off
                if min_pos <= pl <= fed:
                    cand_lens.add(pl)
        first_blk = ((min_pos + _BLOCK_STEP - 1) // _BLOCK_STEP) * _BLOCK_STEP
        for blk in range(first_blk, fed + 1, _BLOCK_STEP):
            cand_lens.add(blk)

        prefix_hashes: dict[str, int] = {}
        for pl in sorted(cand_lens):
            prefix_hashes[prefix_hash(checkpoint_key, tokens, pl)] = pl

        entry_id = prefix_hash(checkpoint_key, tokens, fed)[:32]
        tmp_tag = f"{os.getpid()}.{threading.get_ident()}"
        tmp_data = self.root / f".tmp.{entry_id}.{tmp_tag}.safetensors"
        tmp_meta = self.root / f".tmp.{entry_id}.{tmp_tag}.meta.json"
        final_data = self._data_path(entry_id)
        final_meta = self._meta_path(entry_id)

        try:
            mx.save_safetensors(str(tmp_data), tensors)
            os.replace(tmp_data, final_data)
            size_bytes = int(final_data.stat().st_size)
            now = time.time()
            meta = _EntryMeta(
                entry_id=entry_id,
                checkpoint_key=checkpoint_key,
                fed=fed,
                n_layers=len(rings),
                active_len=len(valid_indices),
                size_bytes=size_bytes,
                mtime=now,
                prefix_hashes=prefix_hashes,
            )
            meta_payload = {
                "entry_id": meta.entry_id,
                "checkpoint_key": meta.checkpoint_key,
                "fed": meta.fed,
                "n_layers": meta.n_layers,
                "active_len": meta.active_len,
                "size_bytes": meta.size_bytes,
                "mtime": meta.mtime,
                "prefix_hashes": meta.prefix_hashes,
            }
            tmp_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
            os.replace(tmp_meta, final_meta)
            with self._lock:
                self._register_locked(meta)
                self._evict_locked()
            return entry_id
        except Exception as exc:
            logger.warning("DSpine ring sidecar save failed (%s): %s", entry_id, exc)
            for p in (tmp_data, tmp_meta):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            return None

    def get(
        self,
        checkpoint_key: str,
        prompt_tokens: Sequence[int],
        cached: int,
        *,
        n_layers: int,
        capacity: int,
    ) -> tuple[list, int] | None:
        if not self._ready or not ring_cache_enabled() or cached <= 0:
            return None
        cached = int(cached)
        h = prefix_hash(checkpoint_key, prompt_tokens, cached)
        with self._lock:
            entry_id = self._hash_to_entry.get(h)
            if entry_id is None:
                return None
            meta = self._entries.get(entry_id)
            if meta is None or meta.checkpoint_key != checkpoint_key or meta.n_layers != n_layers:
                return None
            delta = meta.fed - cached
            if delta < 0 or delta >= int(capacity):
                return None
            data_path = self._data_path(entry_id)

        try:
            loaded = mx.load(str(data_path))
            pos_compact = loaded["pos"].astype(mx.int32)  # [1, active_len]
            if delta > 0:
                pos_compact = mx.where(
                    pos_compact < cached, pos_compact, mx.array(-1, mx.int32)
                )
            # Scatter compacted valid slots back into their canonical ring positions
            # (modulo capacity) inside a ring sized to either capacity or the
            # compact active bucket if it hasn't wrapped yet.
            n_kv = int(loaded["k_0"].shape[1])
            head_dim = int(loaded["k_0"].shape[3])
            dtype = loaded["k_0"].dtype
            ring_cap = int(capacity)
            pos_full = mx.full((1, ring_cap), -1, dtype=mx.int32)
            # Slots live at pos % capacity for valid positions.
            pos_vals = pos_compact[0].tolist()
            valid_src = [i for i, p in enumerate(pos_vals) if int(p) >= 0]
            if not valid_src:
                return None
            src_idx = mx.array(valid_src, dtype=mx.int32)
            dst_idx = mx.array([int(pos_vals[i]) % ring_cap for i in valid_src], dtype=mx.int32)
            pos_full[:, dst_idx] = pos_compact[:, src_idx]
            rings: list[tuple[mx.array, mx.array, mx.array]] = []
            for li in range(n_layers):
                k_src = loaded[f"k_{li}"]
                v_src = loaded[f"v_{li}"]
                k_full = mx.zeros((1, n_kv, ring_cap, head_dim), dtype=dtype)
                v_full = mx.zeros((1, n_kv, ring_cap, head_dim), dtype=dtype)
                k_full[:, :, dst_idx, :] = k_src[:, :, src_idx, :]
                v_full[:, :, dst_idx, :] = v_src[:, :, src_idx, :]
                rings.append((k_full, v_full, pos_full))
            mx.eval(pos_full, *(k for k, _, _ in rings), *(v for _, v, _ in rings))
        except Exception as exc:
            logger.warning("DSpine ring sidecar load failed (%s), evicting: %s", entry_id, exc)
            with self._lock:
                self._remove_locked(entry_id)
            return None

        with self._lock:
            if entry_id in self._entries:
                self._entries.move_to_end(entry_id)
                self._entries[entry_id].mtime = time.time()
        return rings, len(valid_src)
