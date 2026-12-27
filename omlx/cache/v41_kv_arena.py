# SPDX-License-Identifier: Apache-2.0
"""Python bridge to the native C++20/nanobind 3.1.0 V41KvArena engine (UP7-P8).

Provides:
- Dynamic loader for ``_v41_kv_arena_ext`` built under ``build/`` or
  ``omlx/native/v41_kv_arena/`` (Linux CPU CI safe when the ``.so`` is absent).
- Canonical ``HashVersion=2`` / SafeKV namespace header digest helpers.
- ``V41ArenaConfig`` with ``opt_in_arena_deferred_fsync=False`` strictly by default
  (Track B opt-in only; Track A mandates ``F_FULLFSYNC``).
- ``ArenaBridge`` integrating ``PagedSSDCacheManager`` with:
  - ``prefetch_candidates() -> []`` bypassing ``Scheduler.warm_files()`` (0 UBC leak).
  - ``vllm#53298`` ``REPAIRING_PREFIX`` + ``min(confirmed_pos, kept_tokens)`` rewind.
  - Separated ``pm_split_swa`` ``SWA_SNAPSHOT`` plane + ``33,432 B`` ``N->N-1`` undo.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_LAYER_RATIOS: tuple[int, int, int, int] = (2, 2, 2, 1)
DEFAULT_SEG_CAPACITY_BYTES = 128 * 1024 * 1024
DEFAULT_BLOCK_SIZE = 8192
CACHE_SCHEMA_VER_V6 = 6
HASH_VERSION_V2 = 2
DEFAULT_DWPD_REFILL_BPS = 11_574_074
DEFAULT_DWPD_BURST_BYTES = 64 * 1024 * 1024 * 1024
DEFAULT_PHYSICAL_WA_FACTOR = 1.9541

REPAIR_STATE_NORMAL = 0
REPAIR_STATE_REPAIRING_PREFIX = 1

_EXT_CACHE: ModuleType | None = None
_EXT_LOCK = threading.Lock()
_ZERO_HASH = b"\x00" * 32


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_native_v41_kv_arena(*, force_reload: bool = False) -> ModuleType | None:
    """Load ``_v41_kv_arena_ext`` if compiled on disk, else return ``None``."""
    global _EXT_CACHE
    with _EXT_LOCK:
        if _EXT_CACHE is not None and not force_reload:
            return _EXT_CACHE
        root = _repo_root()
        candidates: list[Path] = []
        for search_dir in (root / "build", root / "omlx" / "native" / "v41_kv_arena"):
            if search_dir.is_dir():
                candidates.extend(sorted(search_dir.glob("_v41_kv_arena_ext*.so")))
        for so_path in candidates:
            spec = importlib.util.spec_from_file_location("_v41_kv_arena_ext", so_path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT_CACHE = mod
            return mod
        return None


def is_native_arena_available() -> bool:
    """Return True iff the native C++20/nanobind ``_v41_kv_arena_ext`` is loadable."""
    return load_native_v41_kv_arena() is not None


def _digest_256(value: bytes | str) -> bytes:
    if isinstance(value, bytes):
        if len(value) == 32:
            return value
        return hashlib.sha256(value).digest()
    if not value:
        return _ZERO_HASH
    return hashlib.sha256(value.encode("utf-8")).digest()


@dataclass(frozen=True)
class V41ArenaConfig:
    """Configuration for ``V41KvArena``."""

    dir_path: Path
    segment_capacity_bytes: int = DEFAULT_SEG_CAPACITY_BYTES
    block_size: int = DEFAULT_BLOCK_SIZE
    cache_schema_ver: int = CACHE_SCHEMA_VER_V6
    hash_version: int = HASH_VERSION_V2
    quant_mode: int = 0
    numerics_flags: int = 0
    layer_ratios: tuple[int, int, int, int] = DEFAULT_LAYER_RATIOS
    weight_sha256: bytes = field(default_factory=lambda: _ZERO_HASH)
    quant_mode_sha256: bytes = field(default_factory=lambda: _ZERO_HASH)
    tenant_id_sha256: bytes = field(default_factory=lambda: _ZERO_HASH)
    lora_sig_sha256: bytes = field(default_factory=lambda: _ZERO_HASH)
    cache_layout_sha256: bytes = field(default_factory=lambda: _ZERO_HASH)
    preallocate: bool = True
    # Track B opt-in (--opt-in-arena-deferred-fsync). Strictly False by default.
    opt_in_arena_deferred_fsync: bool = False
    read_pool_threads: int = 8
    group_commit_max_bytes: int = 64 * 1024 * 1024
    group_commit_max_age_ms: int = 75
    group_commit_max_tasks: int = 8
    dwpd_refill_bps: int = DEFAULT_DWPD_REFILL_BPS
    dwpd_burst_bytes: int = DEFAULT_DWPD_BURST_BYTES
    physical_wa_factor: float = DEFAULT_PHYSICAL_WA_FACTOR

    @classmethod
    def from_namespace(
        cls,
        dir_path: Path | str,
        *,
        weight_fingerprint: bytes | str = "",
        quant_mode_fingerprint: bytes | str = "",
        tenant_id: bytes | str = "",
        lora_sig: bytes | str = "",
        cache_layout: bytes | str = "",
        block_size: int = DEFAULT_BLOCK_SIZE,
        quant_mode: int = 0,
        numerics_flags: int = 0,
        opt_in_arena_deferred_fsync: bool = False,
        segment_capacity_bytes: int = DEFAULT_SEG_CAPACITY_BYTES,
    ) -> V41ArenaConfig:
        """Build a normalized config with 256-bit SHA-256 namespace digests."""
        return cls(
            dir_path=Path(dir_path),
            segment_capacity_bytes=segment_capacity_bytes,
            block_size=block_size,
            quant_mode=quant_mode,
            numerics_flags=numerics_flags,
            weight_sha256=_digest_256(weight_fingerprint),
            quant_mode_sha256=_digest_256(quant_mode_fingerprint),
            tenant_id_sha256=_digest_256(tenant_id),
            lora_sig_sha256=_digest_256(lora_sig),
            cache_layout_sha256=_digest_256(cache_layout),
            opt_in_arena_deferred_fsync=bool(opt_in_arena_deferred_fsync),
        )


@dataclass(frozen=True)
class ArenaRewindDecision:
    """Coordinated ``vllm#53298`` rewind outcome."""

    state: int
    confirmed_pos: int
    kept_tokens: int
    rewind_target_tokens: int
    failed_block_hash: bytes
    last_valid_verified_block: int
    has_valid_verified_block: bool = False
    valid_prefix_blocks: int = 0


_ARENA_BLOCK_MAGIC = b"V41ABLK1"


def pack_arena_block_envelope(
    tensors_raw: dict[str, tuple[bytes, str, list[int]]],
    metadata: dict[str, Any],
) -> bytes:
    """Pack raw tensor bytes and JSON metadata into a self-contained arena payload."""
    offset = 0
    tensor_index: dict[str, list[Any]] = {}
    chunks: list[bytes] = []
    for name, (raw, dtype_str, shape) in tensors_raw.items():
        tensor_index[name] = [offset, len(raw), dtype_str, list(shape)]
        chunks.append(raw)
        offset += len(raw)
    header_obj = {"metadata": metadata, "tensors": tensor_index}
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return b"".join(
        [_ARENA_BLOCK_MAGIC, struct.pack("<Q", len(header_bytes)), header_bytes, *chunks]
    )


def unpack_arena_block_envelope(
    payload: bytes,
) -> tuple[dict[str, tuple[bytes, str, list[int]]], dict[str, Any]] | None:
    """Unpack an arena block envelope produced by ``pack_arena_block_envelope()``."""
    if len(payload) < 16 or payload[:8] != _ARENA_BLOCK_MAGIC:
        return None
    (hdr_len,) = struct.unpack("<Q", payload[8:16])
    data_start = 16 + hdr_len
    if data_start > len(payload):
        return None
    header_obj = json.loads(payload[16:data_start].decode("utf-8"))
    metadata = dict(header_obj.get("metadata", {}))
    tensor_index = header_obj.get("tensors", {})
    tensors_raw: dict[str, tuple[bytes, str, list[int]]] = {}
    for name, spec in tensor_index.items():
        off, length, dtype_str, shape = spec
        end = data_start + int(off) + int(length)
        if int(off) < 0 or int(length) < 0 or end > len(payload):
            return None
        tensors_raw[name] = (
            payload[data_start + int(off) : end],
            str(dtype_str),
            [int(x) for x in shape],
        )
    return tensors_raw, metadata


class ArenaBridge:
    """Bridge wiring native ``V41KvArena`` into ``PagedSSDCacheManager``."""

    def __init__(
        self,
        config: V41ArenaConfig,
        *,
        require_native: bool = False,
    ) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._ext = load_native_v41_kv_arena()
        self._arena: Any | None = None
        self._active_repairs: dict[str, ArenaRewindDecision] = {}
        self._quarantined_hashes: set[bytes] = set()
        self._total_rewinds = 0

        if self._ext is not None:
            self._arena = self._ext.V41KvArena(
                dir_path=str(config.dir_path),
                segment_capacity_bytes=config.segment_capacity_bytes,
                block_size=config.block_size,
                cache_schema_ver=config.cache_schema_ver,
                hash_version=config.hash_version,
                quant_mode=config.quant_mode,
                numerics_flags=config.numerics_flags,
                weight_sha256=config.weight_sha256,
                quant_mode_sha256=config.quant_mode_sha256,
                tenant_id_sha256=config.tenant_id_sha256,
                lora_sig_sha256=config.lora_sig_sha256,
                cache_layout_sha256=config.cache_layout_sha256,
                preallocate=config.preallocate,
                opt_in_deferred_fsync=config.opt_in_arena_deferred_fsync,
                read_pool_threads=config.read_pool_threads,
                group_commit_max_bytes=config.group_commit_max_bytes,
                group_commit_max_age_ms=config.group_commit_max_age_ms,
                group_commit_max_tasks=config.group_commit_max_tasks,
                dwpd_refill_bps=config.dwpd_refill_bps,
                dwpd_burst_bytes=config.dwpd_burst_bytes,
                physical_wa_factor=config.physical_wa_factor,
            )
        elif require_native:
            raise RuntimeError(
                "V41KvArena native extension _v41_kv_arena_ext is not built; "
                "run omlx/native/v41_kv_arena/build_ext.py"
            )

    @property
    def is_native_loaded(self) -> bool:
        return self._arena is not None

    @property
    def opt_in_deferred_fsync(self) -> bool:
        return self.config.opt_in_arena_deferred_fsync

    def prefetch_candidates(self, block_hashes: list[bytes]) -> list[tuple[Path, int]]:
        """Always return ``[]`` in arena mode so ``Scheduler.warm_files()`` is bypassed (0 UBC)."""
        _ = block_hashes
        return []

    def coordinate_rewind(
        self,
        request_id: str,
        confirmed_pos: int,
        kept_tokens: int,
        failed_block_hash: bytes,
        last_valid_verified_block: int = 0,
        has_valid_verified_block: bool = False,
        valid_prefix_blocks: int = 0,
    ) -> ArenaRewindDecision:
        """Enter ``REPAIRING_PREFIX`` and rewind to ``min(confirmed_pos, kept_tokens)``."""
        norm_hash = _digest_256(failed_block_hash)
        c_pos = max(0, int(confirmed_pos))
        k_tok = max(0, int(kept_tokens))
        hv = bool(has_valid_verified_block)
        vp = max(0, int(valid_prefix_blocks))
        if self._arena is not None:
            raw = self._arena.repair_coordinator().enter_repairing_prefix(
                request_id,
                c_pos,
                k_tok,
                norm_hash,
                max(0, int(last_valid_verified_block)),
                hv,
                vp,
            )
            dec = ArenaRewindDecision(
                state=int(raw["state"]),
                confirmed_pos=int(raw["confirmed_pos"]),
                kept_tokens=int(raw["kept_tokens"]),
                rewind_target_tokens=int(raw["rewind_target_tokens"]),
                failed_block_hash=bytes(raw["failed_block_hash"]),
                last_valid_verified_block=int(raw["last_valid_verified_block"]),
                has_valid_verified_block=bool(raw.get("has_valid_verified_block", False)),
                valid_prefix_blocks=int(raw.get("valid_prefix_blocks", 0)),
            )
        else:
            dec = ArenaRewindDecision(
                state=REPAIR_STATE_REPAIRING_PREFIX,
                confirmed_pos=c_pos,
                kept_tokens=k_tok,
                rewind_target_tokens=min(c_pos, k_tok),
                failed_block_hash=norm_hash,
                last_valid_verified_block=max(0, int(last_valid_verified_block)) if hv else 0,
                has_valid_verified_block=hv,
                valid_prefix_blocks=vp,
            )
        with self._lock:
            self._active_repairs[request_id] = dec
            self._quarantined_hashes.add(norm_hash)
            self._total_rewinds += 1
        return dec

    def complete_repair(self, request_id: str) -> bool:
        """Transition ``request_id`` back from ``REPAIRING_PREFIX`` to ``NORMAL``."""
        removed_native = False
        if self._arena is not None:
            removed_native = bool(
                self._arena.repair_coordinator().complete_repair(request_id)
            )
        with self._lock:
            removed_py = self._active_repairs.pop(request_id, None) is not None
        return removed_native or removed_py

    def is_quarantined(self, block_hash: bytes) -> bool:
        norm_hash = _digest_256(block_hash)
        if self._arena is not None and self._arena.repair_coordinator().is_quarantined(
            norm_hash
        ):
            return True
        with self._lock:
            return norm_hash in self._quarantined_hashes

    def put_extent(
        self,
        block_hash: bytes,
        plane_kind: int,
        data: bytes,
        *,
        local_rows: int = 0,
        cum_token_offset: int = 0,
        flags: int = 0,
        win_start_and_engram: int = 0,
        tenant_override: bytes | None = None,
    ) -> bool:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        norm_hash = _digest_256(block_hash)
        t_ov = _digest_256(tenant_override) if tenant_override is not None else None
        return bool(
            self._arena.put_extent(
                norm_hash,
                int(plane_kind),
                data,
                int(local_rows),
                int(cum_token_offset),
                int(flags),
                int(win_start_and_engram),
                t_ov,
            )
        )

    def put_swa_snapshot(
        self,
        block_hash: bytes,
        *,
        token_count: int,
        win_len: int,
        win_ring: bytes,
        partials: bytes = b"",
        engram_hist: list[int] | tuple[int, int, int] | None = None,
        vlm_image_mask: bool = False,
    ) -> bool:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        return bool(
            self._arena.put_swa_snapshot(
                _digest_256(block_hash),
                int(token_count),
                int(win_len),
                win_ring,
                partials,
                list(engram_hist) if engram_hist is not None else None,
                bool(vlm_image_mask),
            )
        )

    def get_swa_snapshot(self, block_hash: bytes) -> dict[str, Any]:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        return dict(self._arena.get_swa_snapshot(_digest_256(block_hash)))

    def put_undo_nm1(
        self,
        block_hash: bytes,
        *,
        source_token_count: int,
        target_token_count: int,
        engram_hist_nm1: list[int] | tuple[int, int, int],
        evicted_row: bytes = b"",
        odd_partials: bytes = b"",
    ) -> bool:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        return bool(
            self._arena.put_undo_nm1(
                _digest_256(block_hash),
                int(source_token_count),
                int(target_token_count),
                list(engram_hist_nm1),
                evicted_row,
                odd_partials,
            )
        )

    def get_undo_nm1(self, block_hash: bytes) -> dict[str, Any]:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        return dict(self._arena.get_undo_nm1(_digest_256(block_hash)))

    def has_extent(self, block_hash: bytes, plane_kind: int = 0) -> bool:
        if self._arena is None:
            return False
        return bool(self._arena.has_extent(_digest_256(block_hash), int(plane_kind)))

    def get_extent(
        self,
        block_hash: bytes,
        plane_kind: int = 0,
        *,
        request_id: str = "",
        confirmed_pos: int = 0,
        kept_tokens: int = 0,
    ) -> dict[str, Any]:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        return dict(
            self._arena.get_extent(
                _digest_256(block_hash),
                int(plane_kind),
                request_id,
                int(confirmed_pos),
                int(kept_tokens),
            )
        )

    def get_extents_pipelined(
        self,
        keys: list[tuple[bytes, int]],
        *,
        request_id: str = "",
        confirmed_pos: int = 0,
        kept_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        if self._arena is None:
            raise RuntimeError("V41KvArena native extension not loaded")
        norm_keys = [(_digest_256(h), int(pk)) for h, pk in keys]
        return [
            dict(item)
            for item in self._arena.get_extents_pipelined(
                norm_keys,
                request_id,
                int(confirmed_pos),
                int(kept_tokens),
            )
        ]

    def preload_blocks(self, block_hashes: list[bytes], plane_kind: int = 0) -> int:
        """Pipelined 8T F_NOCACHE + CRC32CX verification pass over ``block_hashes``."""
        if self._arena is None or not block_hashes:
            return 0
        present = [
            (h, plane_kind) for h in block_hashes if self.has_extent(h, plane_kind)
        ]
        if not present:
            return 0
        results = self.get_extents_pipelined(present)
        return sum(1 for r in results if r.get("ok"))

    def flush(self) -> dict[str, Any]:
        if self._arena is None:
            return {"ok": True, "error": ""}
        return dict(self._arena.flush())

    def evict_tenant(self, tenant_id: bytes | str) -> int:
        if self._arena is None:
            return 0
        return int(self._arena.evict_tenant(_digest_256(tenant_id)))

    def stats(self) -> dict[str, Any]:
        if self._arena is not None:
            out = dict(self._arena.stats())
            out["native_loaded"] = True
            return out
        with self._lock:
            return {
                "native_loaded": False,
                "open": True,
                "opt_in_deferred_fsync": self.config.opt_in_arena_deferred_fsync,
                "total_rewinds": self._total_rewinds,
                "active_repairs": len(self._active_repairs),
                "quarantined_blocks": len(self._quarantined_hashes),
            }

    def close(self) -> None:
        if self._arena is not None:
            self._arena.close()
