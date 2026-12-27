# SPDX-License-Identifier: MIT
"""Production Python bridge for Pillar 2: Canonical BatchedV41StatePool & W0-P2-NAX-BK64 Decode Attention.

Loads the compiled C++20/ObjC++ Metal 4.1 library (`libomlx_v41_p2_statepool.dylib`) backed
by the single-source-of-truth `v41_metal41_abi.h` and live-compiled `p2_decode_attn_bk64.metal`
(`MTLLanguageVersion4_1`, `MTLMathModeSafe`).

Binding Spec: PILLARS_LOCKED_20261219T161420Z_deepseek-v41-1214-lossless_v3.md (Pillar 2).
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

# Canonical v3 Pillar 2 / v41_metal41_abi.h constants
NUM_LAYERS = 40
NUM_HEADS = 64
HEAD_DIM = 512
MAX_BATCH = 256
MAX_PREFILL_CHUNK = 8192
PAGE_ROWS = 128
MAX_PAGES_PER_SEQ = 16384
WIN_SIZE = 128
WIN_ROW_BYTES = 528
COMP_ROW_BYTES = 288
IDX_ROW_BYTES = 68
IDX_TOPK = 512
NUM_KV_SRC_LAYERS = 4
NUM_RATIO2_SRC_LAYERS = 3
ENGRAM_HISTORY_DEPTH = 3
STATE_POOL_CAP_BYTES = 778_462_822  # 0.725 GiB


class LayerKvStage(IntEnum):
    """Strict within-layer ordering on KV-source layers {L2, L8, L14, L20}:
    Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn.
    """

    IDLE = 0
    COMP_DONE = 1
    UPDK_DONE = 2
    IDX_DONE = 3
    POOL_DONE = 4
    ATTN_DONE = 5


class DecodeAttnRegime(IntEnum):
    """Live-proven W0-P2-NAX-BK64 regime-adaptive decode attention dispatch modes."""

    AUTO = 0
    REG_ALU_SK = 1      # B=1..4: 8.22 KiB, 512 TGs @ B=1 SK=8, 1-pass decode-once + fp32 merge
    BK16_HG4_SWA = 2    # L0..L1 / C_LEN==0 @ B<=8: BK=16, HG=4 (32 TGs @ B=1)
    NAX_H64_BK64 = 3    # B=8 (SK=10) & B=16..48 (B=32 SK=4): 64H shared-KV NAX
    BK128_VEC_SK1 = 4   # B=64: 8-SG, BK=128, vectorized bfloat4 TG stores, 1-dispatch SK=1
    A1_BK64_SK1 = 5     # B=128..256: 12.64 KiB, 2 TGs/core, 1-dispatch SK=1 online softmax
    NAX_H64_BK16_16SG = 6   # UP6-P9 opt-in A/B: BK=16, hg=1, 16-SG (512 thr), 27,564 B in-place 4x->1x decode-once
    B1_SHORT_T2_SCALAR = 7  # UP2-P6: B=1 pos<=127 named-scalar pk0..3 T=2 kernel
    B1_HTG4_SK_FUSED = 8    # UP2-P6: B=1 ctx>=512 H_TG=4, SK in {5,8,10}
    NAX_VARIANT_B = 9       # UP2-P6: B=8..32 NAX Variant B (<16,16,32> QK + <16,32,16> PV)


class MultiSeqMetaC(ctypes.Structure):
    """Exact ctypes layout of canonical MultiSeqMeta (v41_metal41_abi.h, 36,736 B)."""

    _fields_ = [
        ("num_seqs", ctypes.c_uint32),
        ("total_tokens", ctypes.c_uint32),
        ("chunk_cap", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq_id", ctypes.c_uint16 * MAX_PREFILL_CHUNK),
        ("tok_in_seq", ctypes.c_uint16 * MAX_PREFILL_CHUNK),
        ("slot_id", ctypes.c_uint16 * MAX_BATCH),
        ("seq_offset", ctypes.c_uint32 * MAX_BATCH),
        ("seq_len", ctypes.c_uint32 * MAX_BATCH),
        ("seq_start_pos", ctypes.c_int32 * MAX_BATCH),
        ("emit_logit_mask", ctypes.c_uint8 * MAX_BATCH),
        ("_pad_ms", ctypes.c_uint8 * 112),
    ]


assert ctypes.sizeof(MultiSeqMetaC) == 36736, f"MultiSeqMetaC size mismatch: {ctypes.sizeof(MultiSeqMetaC)}"


@dataclass(frozen=True)
class StatePoolMetrics:
    state_pool_set_bytes: int
    kv_pool_bytes: int
    idx_pool_bytes: int
    scratch_set_bytes: int
    active_slots: int
    allocated_kv_pages: int
    cow_clones: int


@dataclass(frozen=True)
class DecodeAttnPsoInfo:
    reg_alu_sk_tgmem_bytes: int
    bk16_hg4_tgmem_bytes: int
    nax_h64_tgmem_bytes: int
    bk128_vec_tgmem_bytes: int
    a1_bk64_tgmem_bytes: int
    merge_tgmem_bytes: int
    compiled_msl41_safe: bool


@dataclass(frozen=True)
class CowForkReceipt:
    shared_pages: int
    cloned_trailing_pages: int
    restored_odd_partials: bool


@dataclass(frozen=True)
class Bench40LReceipt:
    gpu_40l_med_ms: float
    gpu_40l_min_ms: float
    gpu_per_layer_us: float
    regime_l0: DecodeAttnRegime
    regime_l2: DecodeAttnRegime


def layer_compress_ratio(layer_idx: int) -> int:
    if layer_idx < 2:
        return 0
    if layer_idx < 20:
        return 2
    return 1


def layer_kv_src_idx(layer_idx: int) -> int:
    if layer_idx < 2:
        return 0xFF
    if layer_idx < 8:
        return 0
    if layer_idx < 14:
        return 1
    if layer_idx < 20:
        return 2
    return 3


def compute_c_len(pos: int, ratio: int) -> int:
    """Exact v3 Pillar 2 formula: C_LEN = (ratio == 0) ? 0 : min(512, (pos + 1) // ratio)."""
    if ratio == 0 or pos < 0:
        return 0
    return min(IDX_TOPK, (pos + 1) // ratio)


def compute_win_len(pos: int) -> int:
    if pos < 0:
        return 0
    return min(pos + 1, WIN_SIZE)


def compute_win_slot(pos: int, j: int) -> int:
    wlen = compute_win_len(pos)
    return (pos + 1 - wlen + j) & (WIN_SIZE - 1)


def _native_root() -> Path:
    return Path(__file__).resolve().parents[2] / "native" / "deepseek_v41_metal41"


def _dylib_path() -> Path:
    return _native_root() / "statepool" / "build" / "libomlx_v41_p2_statepool.dylib"


def ensure_native_dylib(force_rebuild: bool = False) -> Path:
    """Compile `build/libomlx_v41_p2_statepool.dylib` with `-std=c++20 -Wall -Wextra -Werror` if missing or stale."""
    root = _native_root()
    sp_dir = root / "statepool"
    dylib = _dylib_path()
    dylib.parent.mkdir(parents=True, exist_ok=True)
    deps = [
        root / "include" / "v41_metal41_abi.h",
        root / "include" / "v41_turbo_kv_codec.h",
        sp_dir / "admission_limit.hpp",
        sp_dir / "state_pool.h",
        sp_dir / "state_pool.mm",
        sp_dir / "decode_attn_dispatch.h",
        sp_dir / "decode_attn_dispatch.mm",
    ]
    needs_build = force_rebuild or not dylib.exists()
    if not needs_build:
        d_mtime = dylib.stat().st_mtime
        needs_build = any(p.stat().st_mtime > d_mtime for p in deps if p.exists())
    if needs_build:
        cmd = [
            "clang++",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            str(sp_dir / "state_pool.mm"),
            str(sp_dir / "decode_attn_dispatch.mm"),
            "-o",
            str(dylib),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile libomlx_v41_p2_statepool.dylib (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
    return dylib


_LIB_LOCK = threading.RLock()
_LIB: Optional[ctypes.CDLL] = None
_LOADED_LIB: Optional[ctypes.CDLL] = None


def _bind_abi(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_size_t = ctypes.c_size_t
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint8 = ctypes.c_uint8
    c_uint16 = ctypes.c_uint16
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_double = ctypes.c_double
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_f32 = ctypes.POINTER(ctypes.c_float)
    p_f64 = ctypes.POINTER(ctypes.c_double)

    lib.v41_p2_create.argtypes = [c_char_p, c_uint32, c_uint32, c_char_p, c_size_t]
    lib.v41_p2_create.restype = c_void_p

    lib.v41_p2_create_ex.argtypes = [c_char_p, c_uint32, c_uint32, c_uint32, c_uint32, c_char_p, c_size_t]
    lib.v41_p2_create_ex.restype = c_void_p

    lib.v41_p2_destroy.argtypes = [c_void_p]
    lib.v41_p2_destroy.restype = None

    lib.v41_p2_get_slab_residency_counts.argtypes = [c_void_p, p_u32, p_u32]
    lib.v41_p2_get_slab_residency_counts.restype = c_int

    lib.v41_p2_verify_shared_runtime_injection.argtypes = [c_char_p, c_char_p, c_size_t]
    lib.v41_p2_verify_shared_runtime_injection.restype = c_int

    lib.v41_p2_get_metrics.argtypes = [c_void_p, p_u64, p_u64, p_u64, p_u64, p_u32, p_u32, p_u32]
    lib.v41_p2_get_metrics.restype = c_int

    lib.v41_p2_get_pso_info.argtypes = [c_void_p, p_u32, p_u32, p_u32, p_u32, p_u32, p_u32, p_u32]
    lib.v41_p2_get_pso_info.restype = c_int

    lib.v41_p2_max_slots.argtypes = [c_void_p]
    lib.v41_p2_max_slots.restype = c_uint32

    lib.v41_p2_resize_max_slots.argtypes = [c_void_p, c_uint32, c_char_p, c_size_t]
    lib.v41_p2_resize_max_slots.restype = c_int

    lib.v41_p2_allocate_slot.argtypes = [c_void_p]
    lib.v41_p2_allocate_slot.restype = c_int32

    lib.v41_p2_free_slot.argtypes = [c_void_p, c_uint16]
    lib.v41_p2_free_slot.restype = c_int

    lib.v41_p2_reset_slot.argtypes = [c_void_p, c_uint16]
    lib.v41_p2_reset_slot.restype = c_int

    lib.v41_p2_alloc_kv_page.argtypes = [c_void_p]
    lib.v41_p2_alloc_kv_page.restype = c_int32

    lib.v41_p2_kv_page_refcount.argtypes = [c_void_p, c_int32]
    lib.v41_p2_kv_page_refcount.restype = c_uint32

    lib.v41_p2_set_page_table_entry.argtypes = [c_void_p, c_uint32, c_uint16, c_uint32, c_int32]
    lib.v41_p2_set_page_table_entry.restype = c_int

    lib.v41_p2_get_page_table_entry.argtypes = [c_void_p, c_uint32, c_uint16, c_uint32]
    lib.v41_p2_get_page_table_entry.restype = c_int32

    lib.v41_p2_fork_slot_cow.argtypes = [
        c_void_p, c_uint16, c_uint16, c_uint32, p_u32, p_u32, p_u32, c_char_p, c_size_t
    ]
    lib.v41_p2_fork_slot_cow.restype = c_int

    lib.v41_p2_slot_pos_ptr.argtypes = [c_void_p]
    lib.v41_p2_slot_pos_ptr.restype = p_i32

    lib.v41_p2_engram_hist_ptr.argtypes = [c_void_p]
    lib.v41_p2_engram_hist_ptr.restype = p_i64

    lib.v41_p2_win_ring_ptr.argtypes = [c_void_p]
    lib.v41_p2_win_ring_ptr.restype = p_u8

    lib.v41_p2_page_table_ptr.argtypes = [c_void_p]
    lib.v41_p2_page_table_ptr.restype = p_i32

    lib.v41_p2_partial_kv_ptr.argtypes = [c_void_p]
    lib.v41_p2_partial_kv_ptr.restype = p_f32

    lib.v41_p2_partial_gate_ptr.argtypes = [c_void_p]
    lib.v41_p2_partial_gate_ptr.restype = p_f32

    lib.v41_p2_topk_idx_ptr.argtypes = [c_void_p]
    lib.v41_p2_topk_idx_ptr.restype = p_i32

    lib.v41_p2_kv_page_ptr.argtypes = [c_void_p, c_int32]
    lib.v41_p2_kv_page_ptr.restype = p_u8

    lib.v41_p2_idx_page_ptr.argtypes = [c_void_p, c_int32]
    lib.v41_p2_idx_page_ptr.restype = p_u8

    lib.v41_p2_reset_layer_stages.argtypes = [c_void_p]
    lib.v41_p2_reset_layer_stages.restype = None

    lib.v41_p2_begin_layer_stage.argtypes = [c_void_p, c_uint32, c_uint8, c_char_p, c_size_t]
    lib.v41_p2_begin_layer_stage.restype = c_int

    lib.v41_p2_run_decode_attn.argtypes = [
        c_void_p, p_u16, p_f32, p_f32, p_f32, p_u16,
        c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
        p_u16, c_char_p, c_size_t,
    ]
    lib.v41_p2_run_decode_attn.restype = c_int

    lib.v41_p2_run_prefill_win_ring_guarded.argtypes = [
        c_void_p, p_u8, ctypes.POINTER(MultiSeqMetaC), c_uint32, c_char_p, c_size_t
    ]
    lib.v41_p2_run_prefill_win_ring_guarded.restype = c_int

    lib.v41_p2_run_decode_win_ring_write.argtypes = [
        c_void_p, p_u8, p_u16, c_uint32, c_uint32, c_char_p, c_size_t
    ]
    lib.v41_p2_run_decode_win_ring_write.restype = c_int

    lib.v41_p2_run_compressor_ratio2.argtypes = [
        c_void_p, p_f32, p_f32, p_u16, c_uint32, c_uint32, p_f32, c_char_p, c_size_t
    ]
    lib.v41_p2_run_compressor_ratio2.restype = c_int

    lib.v41_p2_run_engram_hist_update.argtypes = [
        c_void_p, p_i64, p_u16, c_uint32, c_char_p, c_size_t
    ]
    lib.v41_p2_run_engram_hist_update.restype = c_int

    lib.v41_p2_benchmark_40l.argtypes = [
        c_void_p, p_u16, p_f32, p_f32, p_f32, p_u16,
        c_uint32, c_uint32, c_int, c_int, c_uint32, c_uint32,
        p_f64, p_f64, p_f64, p_u32, p_u32, c_char_p, c_size_t,
    ]
    lib.v41_p2_benchmark_40l.restype = c_int


def _load_lib() -> ctypes.CDLL:
    global _LIB, _LOADED_LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if _LOADED_LIB is not None:
            _LIB = _LOADED_LIB
            return _LIB
        dylib = ensure_native_dylib()
        lib = ctypes.CDLL(str(dylib))
        _bind_abi(lib)
        _LIB = lib
        _LOADED_LIB = lib
        return lib


class V41StatePoolBridge:
    """Live Metal 4.1 BatchedV41StatePool & W0-P2-NAX-BK64 Decode Attention controller."""

    def __init__(
        self,
        n_kv_pages_cap: int = 16384,
        n_idx_pages_cap: int = 16384,
        kv_slab_shift: int = 17,
        idx_slab_shift: int = 18,
    ) -> None:
        self._lib = _load_lib()
        self._handle: Optional[int] = None
        err_buf = ctypes.create_string_buffer(4096)
        shader_dir = str(_native_root()).encode("utf-8")
        h = self._lib.v41_p2_create_ex(
            shader_dir,
            int(n_kv_pages_cap),
            int(n_idx_pages_cap),
            int(kv_slab_shift),
            int(idx_slab_shift),
            err_buf,
            len(err_buf),
        )
        if not h:
            raise RuntimeError(f"v41_p2_create_ex failed: {err_buf.value.decode('utf-8', errors='replace')}")
        self._handle = h
        self._max_slots = 0
        self._rebind_views()

    def _rebind_views(self) -> int:
        """Bind all 7 zero-copy NumPy views using the live native allocated `max_slots` stride."""
        h = self._require_handle()
        ms = int(self._lib.v41_p2_max_slots(h))
        if ms <= 0 or ms > MAX_BATCH:
            raise RuntimeError(
                f"v41_p2_max_slots returned invalid slot capacity {ms} (expected 1..{MAX_BATCH})"
            )
        # Zero-copy NumPy views over Apple Silicon unified shared Metal buffers sized to live `ms`
        # Construct all 7 views before mutating instance attributes so rebinding stays atomic.
        slot_pos = np.ctypeslib.as_array(self._lib.v41_p2_slot_pos_ptr(h), shape=(ms,))
        engram_hist = np.ctypeslib.as_array(
            self._lib.v41_p2_engram_hist_ptr(h), shape=(ms, ENGRAM_HISTORY_DEPTH)
        )
        win_ring = np.ctypeslib.as_array(
            self._lib.v41_p2_win_ring_ptr(h), shape=(NUM_LAYERS, ms, WIN_SIZE, WIN_ROW_BYTES)
        )
        page_table = np.ctypeslib.as_array(
            self._lib.v41_p2_page_table_ptr(h), shape=(NUM_KV_SRC_LAYERS, ms, MAX_PAGES_PER_SEQ)
        )
        partial_kv_fp32 = np.ctypeslib.as_array(
            self._lib.v41_p2_partial_kv_ptr(h), shape=(ms, NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)
        )
        partial_gate_fp32 = np.ctypeslib.as_array(
            self._lib.v41_p2_partial_gate_ptr(h), shape=(ms, NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)
        )
        topk_idx = np.ctypeslib.as_array(self._lib.v41_p2_topk_idx_ptr(h), shape=(ms, IDX_TOPK))
        self.slot_pos = slot_pos
        self.engram_hist = engram_hist
        self.win_ring = win_ring
        self.page_table = page_table
        self.partial_kv_fp32 = partial_kv_fp32
        self.partial_gate_fp32 = partial_gate_fp32
        self.topk_idx = topk_idx
        self._max_slots = ms
        return ms

    def _sync_views_if_resized(self) -> int:
        h = self._require_handle()
        live_ms = int(self._lib.v41_p2_max_slots(h))
        if live_ms != self._max_slots:
            return self._rebind_views()
        return live_ms

    @property
    def max_slots(self) -> int:
        """Live allocated StatePool slot capacity (32 default, resizeable up to MAX_BATCH=256)."""
        return self._sync_views_if_resized()

    def resize_max_slots(self, target_slots: int) -> int:
        """Resize native StatePool backing buffers and atomically rebind all 7 zero-copy views."""
        target = int(target_slots)
        if target <= 0 or target > MAX_BATCH:
            raise ValueError(f"target_slots must be in 1..{MAX_BATCH}, got {target}")
        h = self._require_handle()
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_resize_max_slots(h, target, err_buf, len(err_buf))
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_resize_max_slots({target}) failed: "
                f"{err_buf.value.decode('utf-8', errors='replace')}"
            )
        return self._rebind_views()

    def ensure_capacity(self, min_slots: int) -> int:
        """Lazily grow native StatePool capacity (e.g., 32 -> 256) and rebind all 7 views."""
        needed = int(min_slots)
        if needed <= 0 or needed > MAX_BATCH:
            raise ValueError(f"min_slots must be in 1..{MAX_BATCH}, got {needed}")
        cur = self._sync_views_if_resized()
        if needed <= cur:
            return cur
        target = MAX_BATCH if needed > 32 else 32
        return self.resize_max_slots(max(target, needed))

    def close(self) -> None:
        h = self._handle
        self._handle = None
        self.slot_pos = None
        self.engram_hist = None
        self.win_ring = None
        self.page_table = None
        self.partial_kv_fp32 = None
        self.partial_gate_fp32 = None
        self.topk_idx = None
        self._max_slots = 0
        if h is not None:
            self._lib.v41_p2_destroy(h)

    def __enter__(self) -> "V41StatePoolBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_handle(self) -> int:
        if self._handle is None:
            raise RuntimeError("V41StatePoolBridge is closed")
        return self._handle

    def metrics(self) -> StatePoolMetrics:
        h = self._require_handle()
        sp, kv, idx, scr = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        act, pages, cows = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        rc = self._lib.v41_p2_get_metrics(
            h, ctypes.byref(sp), ctypes.byref(kv), ctypes.byref(idx), ctypes.byref(scr),
            ctypes.byref(act), ctypes.byref(pages), ctypes.byref(cows)
        )
        if rc != 0:
            raise RuntimeError("v41_p2_get_metrics failed")
        return StatePoolMetrics(
            state_pool_set_bytes=sp.value,
            kv_pool_bytes=kv.value,
            idx_pool_bytes=idx.value,
            scratch_set_bytes=scr.value,
            active_slots=act.value,
            allocated_kv_pages=pages.value,
            cow_clones=cows.value,
        )

    def slab_residency_counts(self) -> tuple[int, int]:
        """Return (n_kv_residency_sets, n_idx_residency_sets) — strictly 1 MTLResidencySet per slab (#4211)."""
        h = self._require_handle()
        kv_s, idx_s = ctypes.c_uint32(), ctypes.c_uint32()
        rc = self._lib.v41_p2_get_slab_residency_counts(h, ctypes.byref(kv_s), ctypes.byref(idx_s))
        if rc != 0:
            raise RuntimeError("v41_p2_get_slab_residency_counts failed")
        return kv_s.value, idx_s.value

    @staticmethod
    def verify_shared_runtime_injection() -> None:
        """Verify DecodeAttnDispatcher::init_with_shared_runtime on live external MTLDevice/MTL4CommandQueue/MTL4Compiler."""
        lib = _load_lib()
        err_buf = ctypes.create_string_buffer(4096)
        shader_dir = str(_native_root()).encode("utf-8")
        rc = lib.v41_p2_verify_shared_runtime_injection(shader_dir, err_buf, len(err_buf))
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_verify_shared_runtime_injection failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )

    def pso_info(self) -> DecodeAttnPsoInfo:
        h = self._require_handle()
        r_alu, r_bk16, r_h64, r_bk128, r_a1, r_mrg, safe = (
            ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32(),
            ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        )
        rc = self._lib.v41_p2_get_pso_info(
            h, ctypes.byref(r_alu), ctypes.byref(r_bk16), ctypes.byref(r_h64),
            ctypes.byref(r_bk128), ctypes.byref(r_a1), ctypes.byref(r_mrg), ctypes.byref(safe)
        )
        if rc != 0:
            raise RuntimeError("v41_p2_get_pso_info failed")
        return DecodeAttnPsoInfo(
            reg_alu_sk_tgmem_bytes=r_alu.value,
            bk16_hg4_tgmem_bytes=r_bk16.value,
            nax_h64_tgmem_bytes=r_h64.value,
            bk128_vec_tgmem_bytes=r_bk128.value,
            a1_bk64_tgmem_bytes=r_a1.value,
            merge_tgmem_bytes=r_mrg.value,
            compiled_msl41_safe=bool(safe.value),
        )

    # --- Slot & COW Page Pool Lifecycle ---
    def allocate_slot(self) -> int:
        ms = self._sync_views_if_resized()
        slot = int(self._lib.v41_p2_allocate_slot(self._require_handle()))
        if slot < 0:
            raise RuntimeError(f"BatchedV41StatePool out of slots (max_slots={ms}, MAX_BATCH={MAX_BATCH})")
        return slot

    def free_slot(self, slot_id: int) -> None:
        if self._lib.v41_p2_free_slot(self._require_handle(), int(slot_id)) != 0:
            raise ValueError(f"Failed to free slot {slot_id}")

    def reset_slot(self, slot_id: int) -> None:
        if self._lib.v41_p2_reset_slot(self._require_handle(), int(slot_id)) != 0:
            raise ValueError(f"Failed to reset slot {slot_id}")

    def alloc_kv_page(self) -> int:
        p = int(self._lib.v41_p2_alloc_kv_page(self._require_handle()))
        if p < 0:
            raise RuntimeError("Out of physical KV pages in StatePool")
        return p

    def kv_page_refcount(self, phys_page: int) -> int:
        return int(self._lib.v41_p2_kv_page_refcount(self._require_handle(), int(phys_page)))

    def set_page_table_entry(self, kv_src_idx: int, slot_id: int, logical_page: int, phys_page: int) -> None:
        rc = self._lib.v41_p2_set_page_table_entry(
            self._require_handle(), int(kv_src_idx), int(slot_id), int(logical_page), int(phys_page)
        )
        if rc != 0:
            raise ValueError(f"Invalid page_table entry ({kv_src_idx}, {slot_id}, {logical_page}) -> {phys_page}")

    def get_page_table_entry(self, kv_src_idx: int, slot_id: int, logical_page: int) -> int:
        return int(
            self._lib.v41_p2_get_page_table_entry(
                self._require_handle(), int(kv_src_idx), int(slot_id), int(logical_page)
            )
        )

    def kv_page_view(self, phys_page: int) -> np.ndarray:
        ptr = self._lib.v41_p2_kv_page_ptr(self._require_handle(), int(phys_page))
        if not ptr:
            raise ValueError(f"Invalid phys_page {phys_page}")
        return np.ctypeslib.as_array(ptr, shape=(PAGE_ROWS, COMP_ROW_BYTES))

    def idx_page_view(self, phys_page: int) -> np.ndarray:
        ptr = self._lib.v41_p2_idx_page_ptr(self._require_handle(), int(phys_page))
        if not ptr:
            raise ValueError(f"Invalid idx phys_page {phys_page}")
        return np.ctypeslib.as_array(ptr, shape=(PAGE_ROWS, IDX_ROW_BYTES))

    def fork_slot_cow(self, src_slot: int, dst_slot: int, seq_len: int) -> CowForkReceipt:
        h = self._require_handle()
        shared, cloned, odd = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_fork_slot_cow(
            h, int(src_slot), int(dst_slot), int(seq_len),
            ctypes.byref(shared), ctypes.byref(cloned), ctypes.byref(odd),
            err_buf, len(err_buf)
        )
        if rc != 0:
            raise RuntimeError(f"fork_slot_cow failed: {err_buf.value.decode('utf-8', errors='replace')}")
        return CowForkReceipt(
            shared_pages=shared.value,
            cloned_trailing_pages=cloned.value,
            restored_odd_partials=bool(odd.value),
        )

    # --- Strict Stage-Order Enforcement: Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn ---
    def reset_layer_stages(self) -> None:
        self._lib.v41_p2_reset_layer_stages(self._require_handle())

    def begin_layer_stage(self, layer_idx: int, next_stage: LayerKvStage) -> None:
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_begin_layer_stage(
            self._require_handle(), int(layer_idx), int(next_stage), err_buf, len(err_buf)
        )
        if rc != 0:
            raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))

    # --- GPU Kernel Execution ---
    def decode_attention(
        self,
        q_bf16_u16: np.ndarray,
        attn_sink_f32: np.ndarray,
        rope_cos_f32: np.ndarray,
        rope_sin_f32: np.ndarray,
        layer_idx: int,
        active_slots: Optional[Sequence[int]] = None,
        do_epilogue: bool = True,
        override_regime: DecodeAttnRegime = DecodeAttnRegime.AUTO,
        override_sk: int = 0,
    ) -> np.ndarray:
        """Run live Metal 4.1 W0-P2-NAX-BK64 decode attention (ROPE_Q = 0).

        Args:
            q_bf16_u16: Contiguous uint16 BF16 bits of shape (B, 64, 512) (already Q-RoPE'd by Pillar 4).
            attn_sink_f32: float32[64] per-head attention sinks.
            rope_cos_f32: float32[B, 32] cos table for conjugate-RoPE(448..511).
            rope_sin_f32: float32[B, 32] sin table for conjugate-RoPE(448..511).
            layer_idx: Layer index in [0..39].
            active_slots: Optional batch -> StatePool slot mapping [B]. Defaults to [0..B-1].
            do_epilogue: Fuse conjugate-RoPE(448..511) + group-32 E4M3FN act_quant.
            override_regime: Optional explicit regime override for A/B testing.
            override_sk: Optional explicit Split-K override for A/B testing.

        Returns:
            uint16 BF16 bit array of shape (B, 64, 512).
        """
        q_arr = np.ascontiguousarray(q_bf16_u16, dtype=np.uint16)
        B = int(q_arr.shape[0])
        if q_arr.shape != (B, NUM_HEADS, HEAD_DIM):
            raise ValueError(f"Expected Q shape (B, 64, 512), got {q_arr.shape}")
        sink_arr = np.ascontiguousarray(attn_sink_f32, dtype=np.float32)
        cos_arr = np.ascontiguousarray(rope_cos_f32, dtype=np.float32)
        sin_arr = np.ascontiguousarray(rope_sin_f32, dtype=np.float32)
        if sink_arr.shape != (NUM_HEADS,) or cos_arr.shape != (B, 32) or sin_arr.shape != (B, 32):
            raise ValueError("Invalid sink/rope_cos/rope_sin shapes")

        slots_ptr = None
        slots_arr = None
        if active_slots is not None:
            slots_arr = np.ascontiguousarray(active_slots, dtype=np.uint16)
            if slots_arr.shape != (B,):
                raise ValueError(f"active_slots shape {slots_arr.shape} != ({B},)")
            slots_ptr = slots_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))

        out = np.empty((B, NUM_HEADS, HEAD_DIM), dtype=np.uint16)
        err_buf = ctypes.create_string_buffer(2048)
        rc = self._lib.v41_p2_run_decode_attn(
            self._require_handle(),
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            sink_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sin_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            slots_ptr,
            B,
            int(layer_idx),
            1 if do_epilogue else 0,
            int(override_regime),
            int(override_sk),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p2_run_decode_attn failed: {err_buf.value.decode('utf-8', errors='replace')}")
        return out

    def prefill_write_win_ring_guarded(
        self,
        packed_u8: np.ndarray,
        seq_lens: Sequence[int],
        seq_start_pos: Sequence[int],
        slot_ids: Sequence[int],
        layer_idx: int,
        emit_logit_mask: Optional[Sequence[int]] = None,
    ) -> None:
        """Parallel prefill circular win_ring write with mandatory `if (local_t + 128u >= seq_len)` race guard."""
        packed = np.ascontiguousarray(packed_u8, dtype=np.uint8)
        total_tokens = int(packed.shape[0])
        if packed.shape != (total_tokens, WIN_ROW_BYTES):
            raise ValueError(f"Expected packed shape (M, 528), got {packed.shape}")
        if total_tokens > MAX_PREFILL_CHUNK:
            raise ValueError(f"total_tokens {total_tokens} exceeds MAX_PREFILL_CHUNK={MAX_PREFILL_CHUNK}")

        num_seqs = len(seq_lens)
        if sum(seq_lens) != total_tokens:
            raise ValueError("sum(seq_lens) must equal packed.shape[0]")

        meta = MultiSeqMetaC()
        meta.num_seqs = num_seqs
        meta.total_tokens = total_tokens
        meta.chunk_cap = MAX_PREFILL_CHUNK
        meta.flags = 0

        off = 0
        for s in range(num_seqs):
            slen = int(seq_lens[s])
            meta.slot_id[s] = int(slot_ids[s])
            meta.seq_offset[s] = off
            meta.seq_len[s] = slen
            meta.seq_start_pos[s] = int(seq_start_pos[s])
            meta.emit_logit_mask[s] = int(emit_logit_mask[s]) if emit_logit_mask is not None else 1
            for lt in range(slen):
                meta.seq_id[off + lt] = s
                meta.tok_in_seq[off + lt] = lt
            off += slen

        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_run_prefill_win_ring_guarded(
            self._require_handle(),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(meta),
            int(layer_idx),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_run_prefill_win_ring_guarded failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )

    def decode_write_win_ring(
        self,
        packed_u8: np.ndarray,
        layer_idx: int,
        active_slots: Optional[Sequence[int]] = None,
    ) -> None:
        packed = np.ascontiguousarray(packed_u8, dtype=np.uint8)
        B = int(packed.shape[0])
        if packed.shape != (B, WIN_ROW_BYTES):
            raise ValueError(f"Expected packed shape (B, 528), got {packed.shape}")
        ms = self._sync_views_if_resized()
        slots_ptr = None
        slots_arr = None
        if active_slots is not None:
            slots_arr = np.ascontiguousarray(active_slots, dtype=np.uint16)
            if slots_arr.shape != (B,):
                raise ValueError(f"active_slots shape {slots_arr.shape} != ({B},)")
            if B > 0 and int(slots_arr.max()) >= ms:
                raise ValueError(f"active_slots max {int(slots_arr.max())} >= max_slots {ms}")
            slots_ptr = slots_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        elif B > ms:
            raise ValueError(f"Batch size {B} exceeds max_slots {ms}")
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_run_decode_win_ring_write(
            self._require_handle(),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            slots_ptr,
            B,
            int(layer_idx),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_run_decode_win_ring_write failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )

    def compressor_ratio2_fp32(
        self,
        kv_in_f32: np.ndarray,
        gate_in_f32: np.ndarray,
        ratio2_idx: int,
        active_slots: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Exact FP32 ratio=2 Compressor decode step using StatePool Slots 4/5 (6.0 MiB pair)."""
        kv = np.ascontiguousarray(kv_in_f32, dtype=np.float32)
        gate = np.ascontiguousarray(gate_in_f32, dtype=np.float32)
        B = int(kv.shape[0])
        if kv.shape != (B, HEAD_DIM) or gate.shape != (B, HEAD_DIM):
            raise ValueError("Expected kv_in and gate_in shapes (B, 512)")
        ms = self._sync_views_if_resized()
        slots_ptr = None
        slots_arr = None
        if active_slots is not None:
            slots_arr = np.ascontiguousarray(active_slots, dtype=np.uint16)
            if slots_arr.shape != (B,):
                raise ValueError(f"active_slots shape {slots_arr.shape} != ({B},)")
            if B > 0 and int(slots_arr.max()) >= ms:
                raise ValueError(f"active_slots max {int(slots_arr.max())} >= max_slots {ms}")
            slots_ptr = slots_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        elif B > ms:
            raise ValueError(f"Batch size {B} exceeds max_slots {ms}")
        out = np.empty((B, HEAD_DIM), dtype=np.float32)
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_run_compressor_ratio2(
            self._require_handle(),
            kv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            slots_ptr,
            B,
            int(ratio2_idx),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_run_compressor_ratio2 failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )
        return out

    def update_engram_hist_l0(
        self,
        new_token_ids_i64: Sequence[int],
        active_slots: Optional[Sequence[int]] = None,
    ) -> None:
        toks = np.ascontiguousarray(new_token_ids_i64, dtype=np.int64)
        B = int(toks.shape[0])
        ms = self._sync_views_if_resized()
        slots_ptr = None
        slots_arr = None
        if active_slots is not None:
            slots_arr = np.ascontiguousarray(active_slots, dtype=np.uint16)
            if slots_arr.shape != (B,):
                raise ValueError(f"active_slots shape {slots_arr.shape} != ({B},)")
            if B > 0 and int(slots_arr.max()) >= ms:
                raise ValueError(f"active_slots max {int(slots_arr.max())} >= max_slots {ms}")
            slots_ptr = slots_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        elif B > ms:
            raise ValueError(f"Batch size {B} exceeds max_slots {ms}")
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.v41_p2_run_engram_hist_update(
            self._require_handle(),
            toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            slots_ptr,
            B,
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(
                f"v41_p2_run_engram_hist_update failed: {err_buf.value.decode('utf-8', errors='replace')}"
            )

    def benchmark_40l(
        self,
        q_bf16_u16: np.ndarray,
        attn_sink_f32: np.ndarray,
        rope_cos_f32: np.ndarray,
        rope_sin_f32: np.ndarray,
        active_slots: Optional[Sequence[int]] = None,
        do_epilogue: bool = True,
        warmup_iters: int = 3,
        bench_iters: int = 15,
        override_regime: DecodeAttnRegime = DecodeAttnRegime.AUTO,
        override_sk: int = 0,
    ) -> Bench40LReceipt:
        q_arr = np.ascontiguousarray(q_bf16_u16, dtype=np.uint16)
        B = int(q_arr.shape[0])
        if q_arr.shape != (B, NUM_HEADS, HEAD_DIM):
            raise ValueError(f"Expected Q shape (B, 64, 512), got {q_arr.shape}")
        sink_arr = np.ascontiguousarray(attn_sink_f32, dtype=np.float32)
        cos_arr = np.ascontiguousarray(rope_cos_f32, dtype=np.float32)
        sin_arr = np.ascontiguousarray(rope_sin_f32, dtype=np.float32)
        if sink_arr.shape != (NUM_HEADS,) or cos_arr.shape != (B, 32) or sin_arr.shape != (B, 32):
            raise ValueError("Invalid sink/rope_cos/rope_sin shapes")
        ms = self._sync_views_if_resized()
        slots_ptr = None
        slots_arr = None
        if active_slots is not None:
            slots_arr = np.ascontiguousarray(active_slots, dtype=np.uint16)
            if slots_arr.shape != (B,):
                raise ValueError(f"active_slots shape {slots_arr.shape} != ({B},)")
            if B > 0 and int(slots_arr.max()) >= ms:
                raise ValueError(f"active_slots max {int(slots_arr.max())} >= max_slots {ms}")
            slots_ptr = slots_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        elif B > ms:
            raise ValueError(f"Batch size {B} exceeds max_slots {ms}")

        med_ms, min_ms, per_l = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        reg_l0, reg_l2 = ctypes.c_uint32(), ctypes.c_uint32()
        err_buf = ctypes.create_string_buffer(2048)
        rc = self._lib.v41_p2_benchmark_40l(
            self._require_handle(),
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            sink_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sin_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            slots_ptr,
            B,
            1 if do_epilogue else 0,
            int(warmup_iters),
            int(bench_iters),
            int(override_regime),
            int(override_sk),
            ctypes.byref(med_ms),
            ctypes.byref(min_ms),
            ctypes.byref(per_l),
            ctypes.byref(reg_l0),
            ctypes.byref(reg_l2),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p2_benchmark_40l failed: {err_buf.value.decode('utf-8', errors='replace')}")
        return Bench40LReceipt(
            gpu_40l_med_ms=med_ms.value,
            gpu_40l_min_ms=min_ms.value,
            gpu_per_layer_us=per_l.value,
            regime_l0=DecodeAttnRegime(reg_l0.value),
            regime_l2=DecodeAttnRegime(reg_l2.value),
        )

    # --- Production oMLX DeepseekV41Cache / MLX Integration Helpers ---
    def import_from_deepseek_v41_caches(self, layer_caches: Sequence[Any], slot_id: int) -> int:
        """Import a 40-layer DeepseekV41Cache list (Slots 0..6) into StatePool slot `slot_id`.

        Handles exact circular win_ring placement, layer-major page_table population for
        KV-source layers {L2, L8, L14, L20}, FP32 partial_kv/gate (Slots 4/5) odd-token
        import, and Layer-0 Slot 6 engram_hist (-1 sentinel).
        Returns the imported sequence length (`offset`).
        """
        if len(layer_caches) != NUM_LAYERS:
            raise ValueError(f"Expected {NUM_LAYERS} layer caches, got {len(layer_caches)}")
        self._sync_views_if_resized()
        self.reset_slot(slot_id)

        def _to_np(x: Any, dtype: Any) -> Optional[np.ndarray]:
            if x is None:
                return None
            return np.asarray(x, dtype=dtype)

        off0 = layer_caches[0][0]
        seq_len = int(np.asarray(off0).reshape(-1)[0]) if off0 is not None else 0
        pos = seq_len - 1
        self.slot_pos[slot_id] = pos

        # Slot 6: Layer-0 engram_hist[3] int64 (-1 sentinel)
        # UP3-P1 (F-PRE-2): avoid triggering _sync_from_native() for empty native-resident caches.
        c0_obj = layer_caches[0]
        if seq_len == 0 and (
            getattr(c0_obj, "_v41_native_slot_id", None) is not None
            or bool(getattr(c0_obj, "_v41_native_slot_ids", None))
        ):
            self.engram_hist[slot_id, :] = -1
        else:
            eh_raw = _to_np(c0_obj[6], np.int64)
            if eh_raw is not None and eh_raw.size >= ENGRAM_HISTORY_DEPTH:
                self.engram_hist[slot_id, :] = eh_raw.reshape(-1)[-ENGRAM_HISTORY_DEPTH:]
            else:
                self.engram_hist[slot_id, :] = -1

        kv_sources = {2: 0, 8: 1, 14: 2, 20: 3}
        r2_sources = {2: 0, 8: 1, 14: 2}

        for layer_idx in range(NUM_LAYERS):
            c_layer = layer_caches[layer_idx]
            # Slot 1: window KV -> circular win_ring[layer][slot][(pos+1-wlen+j) & 127]
            win_np = _to_np(c_layer[1], np.uint8)
            if win_np is not None and seq_len > 0:
                win_2d = win_np.reshape(-1, WIN_ROW_BYTES)
                wlen = min(compute_win_len(pos), int(win_2d.shape[0]))
                for j in range(wlen):
                    rslot = compute_win_slot(pos, j)
                    self.win_ring[layer_idx, slot_id, rslot, :] = win_2d[win_2d.shape[0] - wlen + j]

            # Slots 2 & 3: pooled KV (288 B) and index K (68 B) on KV-source layers
            if layer_idx in kv_sources:
                src_idx = kv_sources[layer_idx]
                pool_np = _to_np(c_layer[2], np.uint8)
                idx_np = _to_np(c_layer[3], np.uint8)
                n_rows = 0 if pool_np is None else int(pool_np.reshape(-1, COMP_ROW_BYTES).shape[0])
                if n_rows > 0:
                    pool_2d = pool_np.reshape(n_rows, COMP_ROW_BYTES)
                    idx_2d = idx_np.reshape(-1, IDX_ROW_BYTES) if idx_np is not None else None
                    n_pages = (n_rows + PAGE_ROWS - 1) // PAGE_ROWS
                    for lp in range(n_pages):
                        phys = self.alloc_kv_page()
                        self.set_page_table_entry(src_idx, slot_id, lp, phys)
                        r0 = lp * PAGE_ROWS
                        r1 = min(r0 + PAGE_ROWS, n_rows)
                        self.kv_page_view(phys)[: r1 - r0, :] = pool_2d[r0:r1, :]
                        if idx_2d is not None and idx_2d.shape[0] >= r1:
                            self.idx_page_view(phys)[: r1 - r0, :] = idx_2d[r0:r1, :]

            # Slots 4 & 5: FP32 partial_kv / partial_gate on ratio=2 source layers
            if layer_idx in r2_sources:
                r2_idx = r2_sources[layer_idx]
                pkv = _to_np(c_layer[4], np.float32)
                pgt = _to_np(c_layer[5], np.float32)
                if pkv is not None and pkv.size > 0:
                    pkv_2d = pkv.reshape(-1, HEAD_DIM)
                    n_p = min(1, int(pkv_2d.shape[0]))
                    self.partial_kv_fp32[slot_id, r2_idx, :n_p, :] = pkv_2d[:n_p, :]
                if pgt is not None and pgt.size > 0:
                    pgt_2d = pgt.reshape(-1, HEAD_DIM)
                    n_p = min(1, int(pgt_2d.shape[0]))
                    self.partial_gate_fp32[slot_id, r2_idx, :n_p, :] = pgt_2d[:n_p, :]

        return seq_len

    def export_slot_snapshot(self, slot_id: int) -> dict[str, Any]:
        """Export exact chronological Slot 0..6 snapshot from `slot_id` (prefix-cache / parity compatible)."""
        self._sync_views_if_resized()
        pos = int(self.slot_pos[slot_id])
        seq_len = pos + 1 if pos >= 0 else 0
        wlen = compute_win_len(pos)

        windows = np.zeros((NUM_LAYERS, wlen, WIN_ROW_BYTES), dtype=np.uint8)
        for l_idx in range(NUM_LAYERS):
            for j in range(wlen):
                windows[l_idx, j, :] = self.win_ring[l_idx, slot_id, compute_win_slot(pos, j), :]

        pooled_by_src: list[np.ndarray] = []
        idx_by_src: list[np.ndarray] = []
        ratios = (2, 2, 2, 1)
        for src_idx, ratio in enumerate(ratios):
            n_rows = seq_len // ratio
            p_arr = np.zeros((n_rows, COMP_ROW_BYTES), dtype=np.uint8)
            i_arr = np.zeros((n_rows, IDX_ROW_BYTES), dtype=np.uint8)
            n_pages = (n_rows + PAGE_ROWS - 1) // PAGE_ROWS
            for lp in range(n_pages):
                phys = self.get_page_table_entry(src_idx, slot_id, lp)
                if phys < 0:
                    continue
                r0 = lp * PAGE_ROWS
                r1 = min(r0 + PAGE_ROWS, n_rows)
                p_arr[r0:r1, :] = self.kv_page_view(phys)[: r1 - r0, :]
                i_arr[r0:r1, :] = self.idx_page_view(phys)[: r1 - r0, :]
            pooled_by_src.append(p_arr)
            idx_by_src.append(i_arr)

        rem = seq_len & 1
        return {
            "seq_len": seq_len,
            "slot_pos": pos,
            "engram_hist": self.engram_hist[slot_id].copy(),
            "windows": windows,
            "pooled_by_src": pooled_by_src,
            "idx_by_src": idx_by_src,
            "partial_kv_fp32": self.partial_kv_fp32[slot_id, :, :rem, :].copy(),
            "partial_gate_fp32": self.partial_gate_fp32[slot_id, :, :rem, :].copy(),
        }

    def batched_decode_attention_mlx(
        self,
        q_mlx: Any,
        attn_sink_mlx: Any,
        rope_cos_mlx: Any,
        rope_sin_mlx: Any,
        layer_idx: int,
        active_slots: Optional[Sequence[int]] = None,
        do_epilogue: bool = True,
        override_regime: DecodeAttnRegime = DecodeAttnRegime.AUTO,
        override_sk: int = 0,
    ) -> Any:
        """Production MLX array entry point compatible with `decode_fused.batched_attention`."""
        import mlx.core as mx

        q_bf = q_mlx if q_mlx.dtype == mx.bfloat16 else q_mlx.astype(mx.bfloat16)
        B = int(q_bf.shape[0])
        q_u16 = np.asarray(q_bf.reshape(B, NUM_HEADS, HEAD_DIM).view(mx.uint16))
        sink_f32 = np.asarray(attn_sink_mlx.astype(mx.float32)).reshape(NUM_HEADS)
        cos_f32 = np.asarray(rope_cos_mlx.astype(mx.float32)).reshape(B, 32)
        sin_f32 = np.asarray(rope_sin_mlx.astype(mx.float32)).reshape(B, 32)

        out_u16 = self.decode_attention(
            q_u16, sink_f32, cos_f32, sin_f32, layer_idx,
            active_slots=active_slots,
            do_epilogue=do_epilogue,
            override_regime=override_regime,
            override_sk=override_sk,
        )
        return mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16)


_DEFAULT_BRIDGE: Optional[V41StatePoolBridge] = None


def get_default_statepool_bridge(n_kv_pages_cap: int = 16384, n_idx_pages_cap: int = 16384) -> V41StatePoolBridge:
    global _DEFAULT_BRIDGE
    with _LIB_LOCK:
        if _DEFAULT_BRIDGE is None:
            _DEFAULT_BRIDGE = V41StatePoolBridge(
                n_kv_pages_cap=n_kv_pages_cap, n_idx_pages_cap=n_idx_pages_cap
            )
        return _DEFAULT_BRIDGE


def release_default_statepool_bridge() -> None:
    global _DEFAULT_BRIDGE
    with _LIB_LOCK:
        if _DEFAULT_BRIDGE is not None:
            _DEFAULT_BRIDGE.close()
            _DEFAULT_BRIDGE = None
