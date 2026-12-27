# SPDX-License-Identifier: MIT
"""Token-normalized Engram lookup with request-local lookback."""

from __future__ import annotations

import ctypes
import functools
import math
import os
from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .gemv import mxfp8_gemv_each
from .head import _get_native_p7
from .quantization import QuantizedProjection, quantize_activation
from .storage import DECODE_ROWS, DiskEngramEmbedding, dedupe_tuple_ids

# Canonical v3 Pillar 7 Engram constants (matching v41_metal41_abi.h)
ENGRAM_MODE_ECF4_BITPACK_RAM = 0
ENGRAM_MODE_ECF8_OPT_RAM = 1
ENGRAM_MODE_HYBRID_SSD = 2
ENGRAM_TOTAL_RESIDENCY_SETS = 7
ENGRAM_SCALE_BASE_LO = 119
ENGRAM_SCALE_BASE_HI = 120
HYBRID_ENGRAM_KV_TRIGGER_GIB = 42.0
HYBRID_ENGRAM_KV_REVERT_GIB = 36.0


def engram_ssd_offload_env_enabled() -> bool:
    """Return True when explicit SSD offload opt-out is set via OMLX_V41_ENGRAM_SSD_OFFLOAD=1."""
    raw = os.environ.get("OMLX_V41_ENGRAM_SSD_OFFLOAD", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def engram_ram_promote_enabled() -> bool:
    """PREFERENCES_LOCKED_v12/v13: RAM ECF4 is the canonical default serving mode.

    Returns True by default; returns False when explicit SSD opt-out is requested via
    `OMLX_V41_ENGRAM_SSD_OFFLOAD=1` or `OMLX_V41_ENGRAM_RAM_PROMOTE=0`.
    """
    if engram_ssd_offload_env_enabled():
        return False
    raw = os.environ.get("OMLX_V41_ENGRAM_RAM_PROMOTE", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def default_engram_mode() -> int:
    """Default Engram residency mode: RAM ECF4 (`ENGRAM_MODE_ECF4_BITPACK_RAM`) unless SSD opt-out requested."""
    return ENGRAM_MODE_ECF4_BITPACK_RAM if engram_ram_promote_enabled() else ENGRAM_MODE_HYBRID_SSD


def fast_engram_enabled() -> bool:
    """Enable single-read MXFP8 wkv QMM (count >= 9) and 1-pass Metal gate_add (default ON)."""
    raw = os.environ.get("OMLX_V41_FAST_ENGRAM", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


_ENGRAM_GATE_ADD_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint row_hc = threadgroup_position_in_grid.y;
const uint row = row_hc / uint(HC);
const uint hc  = row_hc % uint(HC);
const float eps = eps_buf[0];
const float inv_dim = 1.0f / float(DIM);
const float rsqrt_dim = rsqrt(float(DIM));

const device bfloat* hp = h + ulong(row_hc) * ulong(DIM);
const device bfloat* kp = kv + ulong(row) * ulong((HC + 1) * DIM) + ulong(hc) * ulong(DIM);
const device bfloat* vp = kv + ulong(row) * ulong((HC + 1) * DIM) + ulong(HC * DIM);
const device T_W* qwp = qw + ulong(hc) * ulong(DIM);
const device T_W* kwp = kw + ulong(hc) * ulong(DIM);
device bfloat* op = out + ulong(row_hc) * ulong(DIM);

constexpr int ELEMS = DIM / 1024;
float xr[ELEMS];
float s_xx = 0.0f, s_kk = 0.0f, s_dot = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < ELEMS; ++i) {
    const uint d = uint(i) * 1024u + tid;
    const float xv = float(hp[d]);
    const float kv_v = float(kp[d]);
    const float wv = float(qwp[d]) * float(kwp[d]);
    xr[i] = xv;
    s_xx = fma(xv, xv, s_xx);
    s_kk = fma(kv_v, kv_v, s_kk);
    s_dot = fma(xv * wv, kv_v, s_dot);
}
threadgroup float tg_xx[32], tg_kk[32], tg_dot[32];
const float sx = simd_sum(s_xx), sk = simd_sum(s_kk), sd = simd_sum(s_dot);
if (lane == 0u) { tg_xx[sg] = sx; tg_kk[sg] = sk; tg_dot[sg] = sd; }
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float tg_gate;
if (sg == 0u) {
    const float xx = simd_sum(tg_xx[lane]);
    const float kk = simd_sum(tg_kk[lane]);
    const float dd = simd_sum(tg_dot[lane]);
    if (lane == 0u) {
        const float inv = rsqrt(xx * inv_dim + eps) * rsqrt(kk * inv_dim + eps);
        const float dot = dd * inv * rsqrt_dim;
        float g;
        if (dot == 0.0f) {
            g = 1.0f / (1.0f + exp(-0.001f));
        } else {
            const float mag = sqrt(max(abs(dot), 1e-6f));
            const float signed_mag = (dot > 0.0f) ? mag : -mag;
            g = 1.0f / (1.0f + exp(-signed_mag));
        }
        tg_gate = g;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float gate = tg_gate;
#pragma clang loop unroll(full)
for (int i = 0; i < ELEMS; ++i) {
    const uint d = uint(i) * 1024u + tid;
    op[d] = bfloat(fma(gate, float(vp[d]), xr[i]));
}
"""


@functools.cache
def _engram_gate_add_kernel():
    return mx.fast.metal_kernel(
        name="v41_engram_gate_add",
        input_names=["h", "kv", "qw", "kw", "eps_buf"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_ENGRAM_GATE_ADD_SRC,
    )


_ENGRAM_GATE_ADD_MASKED_SRC = _ENGRAM_GATE_ADD_SRC.replace(
    "        tg_gate = g;",
    "        tg_gate = (img_mask[row] != 0) ? 0.0f : g;",
)


@functools.cache
def _engram_gate_add_masked_kernel():
    return mx.fast.metal_kernel(
        name="v41_engram_gate_add_masked",
        input_names=["h", "kv", "qw", "kw", "eps_buf", "img_mask"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_ENGRAM_GATE_ADD_MASKED_SRC,
    )


def _bind_p7_engram_api(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_p7_engram_bound", False):
        return
    lib.v41_p7_engram_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.v41_p7_engram_create.restype = ctypes.c_void_p
    lib.v41_p7_engram_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_engram_destroy.restype = None
    lib.v41_p7_engram_footprint_bytes.argtypes = [ctypes.c_void_p]
    lib.v41_p7_engram_footprint_bytes.restype = ctypes.c_uint64
    lib.v41_p7_engram_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_engram_gather.restype = ctypes.c_int
    lib.v41_p7_engram_ngram_hash_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.v41_p7_engram_ngram_hash_decode.restype = ctypes.c_int
    lib.v41_p7_engram_gate_add.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_engram_gate_add.restype = ctypes.c_int
    lib._p7_engram_bound = True


class ECF4EngramEmbedding(nn.Module):
    """Engram embedding supporting RAM-resident 4-Stream Bit-Packed ECF4 default
    (`ENGRAM_MODE_ECF4_BITPACK_RAM`) and explicit SSD opt-out (`ENGRAM_MODE_HYBRID_SSD`).

    Per PREFERENCES_LOCKED_v12/v13 & BASELINE_LOCKED_option3b §2:
      - Default mode is `ENGRAM_MODE_ECF4_BITPACK_RAM` (7-set bit-packed ECF4 in RAM).
      - Explicit SSD opt-out (`mode=ENGRAM_MODE_HYBRID_SSD`, `engram_ssd_offload=True`, or
        `OMLX_V41_ENGRAM_SSD_OFFLOAD=1`) serves lookups via disk streaming without packing
        158 GiB into GPU RAM (`_handle = None`, `footprint_bytes = 0`).
      - Call `demote_to_disk_stream()` on KV pressure spill or `promote_to_ram()` to re-pin.
    """

    def __init__(
        self,
        w_fp8: np.ndarray | None = None,
        s8_ue8m0: np.ndarray | None = None,
        *,
        table_idx: int = 0,
        mode: int = ENGRAM_MODE_ECF4_BITPACK_RAM,
        scale_lo: int = ENGRAM_SCALE_BASE_LO,
        scale_hi: int = ENGRAM_SCALE_BASE_HI,
        disk_embedding: Any = None,
    ):
        super().__init__()
        self.table_idx = int(table_idx)
        self.mode = int(mode)
        self.scale_lo = int(scale_lo)
        self.scale_hi = int(scale_hi)
        self._disk_embedding = disk_embedding
        self._lib = None
        self._ctx = None
        self._handle = None
        self.footprint_bytes = 0
        self.last_gpu_ms = 0.0

        if self.mode == ENGRAM_MODE_HYBRID_SSD:
            # Strict DEV-02 rule: HYBRID_SSD MUST use a disk reader (DiskEngramEmbedding /
            # DiskStreamEngramReader) and NEVER silently hold raw Engram tables in RAM!
            if disk_embedding is None:
                raise ValueError(
                    "ENGRAM_MODE_HYBRID_SSD requires disk_embedding "
                    "(DiskEngramEmbedding / DiskStreamEngramReader); refusing to hold raw tables in RAM"
                )
            self.num_rows = int(getattr(disk_embedding, "num_embeddings", 0))
            if self.num_rows <= 0 and w_fp8 is not None:
                self.num_rows = int(np.asarray(w_fp8).shape[0])
        elif self.mode in (ENGRAM_MODE_ECF4_BITPACK_RAM, ENGRAM_MODE_ECF8_OPT_RAM):
            if w_fp8 is None or s8_ue8m0 is None:
                raise ValueError("RAM ECF4/ECF8 mode requires raw (w_fp8, s8_ue8m0) arrays")
            w = np.ascontiguousarray(w_fp8, dtype=np.uint8)
            s = np.ascontiguousarray(s8_ue8m0, dtype=np.uint8)
            if w.ndim != 2 or w.shape[1] != 256 or s.shape != (w.shape[0], 8):
                raise ValueError(
                    f"ECF4EngramEmbedding expects w[N,256] & s[N,8], got {w.shape}, {s.shape}"
                )
            self.num_rows = int(w.shape[0])
            self._pack_ram_handle(w, s, self.mode)
        else:
            raise ValueError(f"Unsupported Engram mode: {self.mode}")

    def _pack_ram_handle(self, w: np.ndarray, s: np.ndarray, codec_mode: int) -> None:
        lib, ctx = _get_native_p7()
        _bind_p7_engram_api(lib)
        self._lib = lib
        self._ctx = ctx
        handle = lib.v41_p7_engram_create(
            ctx,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.num_rows,
            int(codec_mode),
            self.scale_lo,
            self.scale_hi,
        )
        if not handle:
            raise RuntimeError("v41_p7_engram_create failed")
        if self._handle is not None:
            self._lib.v41_p7_engram_destroy(self._handle)
        self._handle = handle
        self.footprint_bytes = int(lib.v41_p7_engram_footprint_bytes(self._handle))

    def promote_to_ram(
        self,
        w_fp8: np.ndarray | None = None,
        s8_ue8m0: np.ndarray | None = None,
        *,
        codec_mode: int = ENGRAM_MODE_ECF4_BITPACK_RAM,
    ) -> int:
        """Explicitly promote from disk-streamed HYBRID_SSD to RAM-resident ECF4_BitPack."""
        if codec_mode not in (ENGRAM_MODE_ECF4_BITPACK_RAM, ENGRAM_MODE_ECF8_OPT_RAM):
            raise ValueError(f"promote_to_ram requires RAM codec mode, got {codec_mode}")
        if w_fp8 is None or s8_ue8m0 is None:
            raise RuntimeError("promote_to_ram requires raw (w_fp8, s8_ue8m0) tensors")
        w = np.ascontiguousarray(w_fp8, dtype=np.uint8)
        s = np.ascontiguousarray(s8_ue8m0, dtype=np.uint8)
        self.num_rows = int(w.shape[0])
        self._pack_ram_handle(w, s, codec_mode)
        self.mode = int(codec_mode)
        return self.footprint_bytes

    def demote_to_disk_stream(self) -> None:
        """Release RAM-resident ECF4 Metal buffers and revert to disk-streamed HYBRID_SSD."""
        if getattr(self, "_handle", None) and self._lib is not None:
            self._lib.v41_p7_engram_destroy(self._handle)
            self._handle = None
        self.footprint_bytes = 0
        self.mode = ENGRAM_MODE_HYBRID_SSD

    def __call__(self, ids) -> mx.array:
        if self._handle is None:
            if self._disk_embedding is not None:
                return self._disk_embedding(ids)
            raise RuntimeError(
                "ECF4EngramEmbedding in HYBRID_SSD mode has no disk_embedding attached "
                "(refusing silent raw-RAM table fallback)"
            )
        ids_np = np.ascontiguousarray(np.asarray(ids, dtype=np.uint32))
        orig_shape = ids_np.shape
        flat_ids = ids_np.reshape(-1)
        n_tot = int(flat_ids.size)
        out_u16 = np.empty((n_tot, 256), dtype=np.uint16)
        gpu_ms = ctypes.c_double(0.0)
        rc = self._lib.v41_p7_engram_gather(
            self._ctx,
            self._handle,
            flat_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_tot,
            self.table_idx,
            out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p7_engram_gather failed with rc={rc}")
        self.last_gpu_ms = float(gpu_ms.value)
        return mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16).reshape(*orig_shape, 256)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._lib is not None:
            self._lib.v41_p7_engram_destroy(self._handle)
            self._handle = None
        if self._disk_embedding is not None and hasattr(self._disk_embedding, "close"):
            self._disk_embedding.close()

    def __del__(self):
        self.close()


class GpuNgramHash:
    """GPU NgramHash wrapper matching `NgramHash.__call__` bit-for-bit on Metal 4.1.

    Uses the 517 KiB uint32 `token_map`, OOB/negative token clamping, `image_mask` -1 -> pad_id
    lookback blocking, and Layer-0 Slot 6 `engram_hist[256, 3]` int64 read & update.
    """

    def __init__(self, cpu_hasher: "NgramHash"):
        self.cpu_hasher = cpu_hasher
        self.token_map_u32 = np.ascontiguousarray(cpu_hasher.token_map, dtype=np.uint32)
        self.pad_id = int(cpu_hasher.pad_id)
        self.vocab_size = int(self.token_map_u32.size)
        self.mults_i64 = [
            np.ascontiguousarray(cpu_hasher.multipliers[t], dtype=np.int64)
            for t in range(len(cpu_hasher.multipliers))
        ]
        self.primes_u64 = [
            np.ascontiguousarray(cpu_hasher.primes[t].reshape(-1), dtype=np.uint64)
            for t in range(len(cpu_hasher.primes))
        ]
        self.offsets_u64 = [
            np.ascontiguousarray(cpu_hasher.offsets[t].reshape(-1), dtype=np.uint64)
            for t in range(len(cpu_hasher.offsets))
        ]
        self.table_rows = [int(n) for n in cpu_hasher.config.engram_num_embeddings]
        lib, ctx = _get_native_p7()
        _bind_p7_engram_api(lib)
        self._lib = lib
        self._ctx = ctx

    def hash_decode(
        self,
        input_ids: np.ndarray,
        active_slots: np.ndarray,
        engram_hist: np.ndarray,
        table_idx: int = 0,
        *,
        image_mask: np.ndarray | None = None,
        update_history: bool = True,
    ) -> np.ndarray:
        ids_i32 = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).reshape(-1))
        slots_u16 = np.ascontiguousarray(np.asarray(active_slots, dtype=np.uint16).reshape(-1))
        b_n = int(ids_i32.size)
        if engram_hist.shape != (256, 3) or engram_hist.dtype != np.int64 or not engram_hist.flags.c_contiguous:
            raise ValueError("engram_hist must be C-contiguous int64[256, 3] (Layer-0 Slot 6)")
        has_img = 1 if image_mask is not None else 0
        img_u8 = (
            np.ascontiguousarray(np.asarray(image_mask, dtype=np.uint8).reshape(-1))
            if has_img
            else np.zeros((b_n,), dtype=np.uint8)
        )
        out = np.empty((b_n, 24), dtype=np.uint32)
        rc = self._lib.v41_p7_engram_ngram_hash_decode(
            self._ctx,
            ids_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            slots_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            engram_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            img_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            has_img,
            self.token_map_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.vocab_size,
            self.pad_id,
            self.mults_i64[table_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.primes_u64[table_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.offsets_u64[table_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            b_n,
            self.table_rows[table_idx],
            1 if update_history else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p7_engram_ngram_hash_decode failed with rc={rc}")
        return out


class HybridEngramPolicy:
    """RAM ECF4 default + Un-map-Before-Grow SSD spill & explicit SSD opt-out controller.

    Per PREFERENCES_LOCKED_v12/v13 & BASELINE_LOCKED_option3b §2, starts in 7-set RAM ECF4
    (`ENGRAM_MODE_ECF4_BITPACK_RAM`, `start_in_ram=None` -> `engram_ram_promote_enabled()`)
    by default. When in RAM mode and KV > 42 GiB, enforces Un-map-Before-Grow (detach 6 Engram
    sets 7->1 BEFORE growing KV 3->9) and invokes the wired `on_transition_to_hybrid_ssd`
    callback (connected to Pillar 1's `ResidencyArena::transition_to_hybrid_ssd`). Explicit SSD
    opt-out (`start_in_ram=False` / `OMLX_V41_ENGRAM_SSD_OFFLOAD=1`) starts in
    `ENGRAM_MODE_HYBRID_SSD` (1 pinned set, 9 KV sets available) and supports bottleneck-gated
    promotion via `maybe_promote_to_ram()`.
    """

    def __init__(
        self,
        *,
        on_transition_to_hybrid_ssd: Optional[Callable[[], None]] = None,
        on_promote_to_ram: Optional[Callable[[], None]] = None,
        start_in_ram: bool | None = None,
    ):
        if start_in_ram is None:
            start_in_ram = engram_ram_promote_enabled()
        self.on_transition_to_hybrid_ssd = on_transition_to_hybrid_ssd
        self.on_promote_to_ram = on_promote_to_ram
        self.ram_promoted_on_bottleneck = bool(start_in_ram)
        if start_in_ram:
            self.mode = ENGRAM_MODE_ECF4_BITPACK_RAM
            self.unmap_before_grow_state = 0
            self.active_engram_sets = ENGRAM_TOTAL_RESIDENCY_SETS
            self.active_kv_sets = 3
        else:
            # Explicit SSD opt-out (`start_in_ram=False` / `OMLX_V41_ENGRAM_SSD_OFFLOAD=1`)
            self.mode = ENGRAM_MODE_HYBRID_SSD
            self.unmap_before_grow_state = 2
            self.active_engram_sets = 1
            self.active_kv_sets = 9
        self.transition_log: list[str] = []

    def set_hybrid_transition_callback(self, cb: Optional[Callable[[], None]]) -> None:
        self.on_transition_to_hybrid_ssd = cb

    def set_ram_promotion_callback(self, cb: Optional[Callable[[], None]]) -> None:
        self.on_promote_to_ram = cb

    def maybe_promote_to_ram(
        self,
        disk_engram_ms: float,
        bottleneck_threshold_ms: float,
        active_kv_gib: float,
    ) -> bool:
        """Promote disk-streamed Engram to 7-set ECF4 RAM ONLY if disk streaming is a bottleneck."""
        if self.unmap_before_grow_state != 2:
            return False
        if not (disk_engram_ms > bottleneck_threshold_ms) or active_kv_gib > HYBRID_ENGRAM_KV_REVERT_GIB:
            return False
        # Step 1: shrink KV sets (9 -> 3) BEFORE attaching 6 Engram sets
        self.active_kv_sets = 3
        self.transition_log.append("shrink_kv_to_3_sets")
        if self.on_promote_to_ram is not None:
            self.on_promote_to_ram()
        # Step 2: attach 6 ECF4 Engram sets (1 -> 7)
        self.active_engram_sets = ENGRAM_TOTAL_RESIDENCY_SETS
        self.unmap_before_grow_state = 0
        self.mode = ENGRAM_MODE_ECF4_BITPACK_RAM
        self.ram_promoted_on_bottleneck = True
        self.transition_log.append("promote_engram_ecf4_ram_7_sets")
        return True

    def transition_to_hybrid_ssd(self) -> bool:
        if self.unmap_before_grow_state == 2:
            return False
        prev_state = self.unmap_before_grow_state
        prev_engram_sets = self.active_engram_sets
        prev_kv_sets = self.active_kv_sets
        prev_mode = self.mode
        prev_log_len = len(self.transition_log)

        # Step 1: detach 6 Engram sets BEFORE growing KV sets (prevents #33 SIGABRT!)
        self.unmap_before_grow_state = 1
        self.active_engram_sets = 1
        self.transition_log.append("detach_engram_6_sets")
        if self.on_transition_to_hybrid_ssd is not None:
            ok = True
            try:
                res = self.on_transition_to_hybrid_ssd()
                if res is False:
                    ok = False
            except Exception:
                ok = False
            if not ok:
                # Atomic rollback (never stuck at state=1!)
                self.unmap_before_grow_state = prev_state
                self.active_engram_sets = prev_engram_sets
                self.active_kv_sets = prev_kv_sets
                self.mode = prev_mode
                del self.transition_log[prev_log_len:]
                return False
        # Step 2: now safe to grow KV sets 3 -> 9
        self.active_kv_sets = 9
        self.unmap_before_grow_state = 2
        self.mode = ENGRAM_MODE_HYBRID_SSD
        self.transition_log.append("grow_kv_to_9_sets")
        return True

    def update(self, active_kv_gib: float) -> bool:
        if self.unmap_before_grow_state == 0 and active_kv_gib > HYBRID_ENGRAM_KV_TRIGGER_GIB:
            return self.transition_to_hybrid_ssd()
        if (
            self.unmap_before_grow_state == 2
            and self.ram_promoted_on_bottleneck
            and active_kv_gib <= HYBRID_ENGRAM_KV_REVERT_GIB
        ):
            self.active_kv_sets = 3
            self.transition_log.append("shrink_kv_to_3_sets")
            if self.on_promote_to_ram is not None:
                self.on_promote_to_ram()
            self.active_engram_sets = ENGRAM_TOTAL_RESIDENCY_SETS
            self.unmap_before_grow_state = 0
            self.mode = ENGRAM_MODE_ECF4_BITPACK_RAM
            self.transition_log.append("reattach_engram_6_sets")
            return True
        return False


@functools.cache
def _engram_eps_buf(eps: float) -> mx.array:
    a = mx.array([float(eps)], dtype=mx.float32)
    mx.eval(a)
    return a


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash the same way.
    Returns the lookup plus the size of the compressed vocab -- and that size matters beyond bounds
    checking, because every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # a private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a partial UTF-8 byte token: nothing to normalize, so key it by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def _prime(n):
    return n >= 2 and all(n % d for d in range(2, math.isqrt(n) + 1))


class NgramHash:
    """CPU int64 hashing matches the official NumPy RNG, not Qwen's SplitMix64.

    Only the last n-1 compressed token ids live in the request cache. Image
    positions stop lookback; they are not removed from the token timeline.
    """

    def __init__(self, config, token_map):
        self.config = config
        self.token_map = np.asarray(token_map, dtype=np.int64)
        vocab = int(self.token_map.max()) + 1
        if vocab != config.engram_compressed_vocab_size:
            raise ValueError(f"Engram compressed vocabulary mismatch: {vocab}")
        self.pad_id = int(self.token_map[config.engram_pad_id])
        primes, multipliers, seen = [], [], set()
        for layer_id in config.engram_layer_ids:
            groups = []
            for _ in range(config.engram_max_ngram_size - 1):
                current, group = config.engram_vocab_size - 1, []
                for _ in range(config.engram_n_heads):
                    current += 1
                    while not _prime(current) or current in seen:
                        current += 1
                    seen.add(current)
                    group.append(current)
                groups.append(group)
            primes.append(groups)
            rng = np.random.default_rng(10007 * layer_id)
            bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
            multipliers.append(
                rng.integers(0, bound, config.engram_max_ngram_size, dtype=np.int64) * 2
                + 1
            )
        self.primes = np.array(primes, dtype=np.int64)
        self.multipliers = np.array(multipliers, dtype=np.int64)
        flat = self.primes.reshape(len(primes), -1)
        self.offsets = np.cumsum(
            np.concatenate(
                [np.zeros((len(primes), 1), dtype=np.int64), flat[:, :-1]], -1
            ),
            -1,
        )
        if list(flat.sum(-1)) != list(config.engram_num_embeddings):
            raise ValueError("Engram table rows do not match the official prime layout")

    def __call__(self, ids, history=None, image_mask=None):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.min() < 0 or ids.max() >= len(self.token_map):
            raise ValueError("Token id outside Engram tokenizer vocabulary")
        tokens = self.token_map[ids]
        if image_mask is not None:
            tokens = np.where(np.asarray(image_mask), -1, tokens)
        depth = self.config.engram_max_ngram_size - 1
        if history is None:
            history = np.full((len(ids), depth), -1, dtype=np.int64)
        joined = np.concatenate([np.asarray(history), tokens], axis=1)
        positions = np.arange(tokens.shape[1]) + depth
        blocked = np.zeros_like(tokens, dtype=bool)
        lookback = []
        for shift in range(depth + 1):
            source = joined[:, positions - shift]
            blocked |= source == -1
            lookback.append(np.where(blocked, self.pad_id, source))
        product = np.stack(lookback, -1)[:, :, None, :] * self.multipliers
        rolling, hashes = product[..., 0], []
        for shift in range(1, depth + 1):
            rolling = np.bitwise_xor(rolling, product[..., shift])
            hashes.append(rolling[..., None] % self.primes[:, shift - 1])
        return np.concatenate(hashes, -1) + self.offsets, joined[:, -depth:]

    def advance_history(self, ids, history=None, image_mask=None):
        """Compute only the updated Engram history tail without running N-gram hashing."""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.min() < 0 or ids.max() >= len(self.token_map):
            raise ValueError("Token id outside Engram tokenizer vocabulary")
        tokens = self.token_map[ids]
        if image_mask is not None:
            tokens = np.where(np.asarray(image_mask), -1, tokens)
        depth = self.config.engram_max_ngram_size - 1
        if history is None:
            history = np.full((len(ids), depth), -1, dtype=np.int64)
        joined = np.concatenate([np.asarray(history, dtype=np.int64), tokens], axis=1)
        return joined[:, -depth:]

    def hash_tree(self, ids, tree_parents, history=None):
        """Exact branch-aware N-gram Engram hashes for a B=1 tree of T nodes.

        `ids`: `[1, T]` token IDs in topological order (root at index 0, `tree_parents[0] == -1`).
        Matches running `__call__` along each node's ancestor path bit-for-bit.
        """
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("hash_tree requires B=1 input_ids [1, T]")
        if ids.min() < 0 or ids.max() >= len(self.token_map):
            raise ValueError("Token id outside Engram tokenizer vocabulary")
        tokens = self.token_map[ids[0]]  # [T]
        t_n = len(tokens)
        depth = self.config.engram_max_ngram_size - 1
        if history is None:
            hist = np.full((depth,), -1, dtype=np.int64)
        else:
            hist = np.asarray(history, dtype=np.int64).reshape(-1)[-depth:]
            if len(hist) < depth:
                hist = np.concatenate([np.full((depth - len(hist),), -1, dtype=np.int64), hist])
        # For each tree node j and shift 0..depth, walk tree_parents back to root, then into hist
        raw_lb = np.empty((depth + 1, t_n), dtype=np.int64)
        for j in range(t_n):
            cur = j
            hist_pos = depth - 1
            for shift in range(depth + 1):
                if cur >= 0:
                    raw_lb[shift, j] = tokens[cur]
                    cur = int(tree_parents[cur])
                elif hist_pos >= 0:
                    raw_lb[shift, j] = hist[hist_pos]
                    hist_pos -= 1
                else:
                    raw_lb[shift, j] = -1
        blocked = np.zeros((1, t_n), dtype=bool)
        lookback = []
        for shift in range(depth + 1):
            source = raw_lb[shift : shift + 1, :]
            blocked |= source == -1
            lookback.append(np.where(blocked, self.pad_id, source))
        product = np.stack(lookback, -1)[:, :, None, :] * self.multipliers
        rolling, hashes = product[..., 0], []
        for shift in range(1, depth + 1):
            rolling = np.bitwise_xor(rolling, product[..., shift])
            hashes.append(rolling[..., None] % self.primes[:, shift - 1])
        return np.concatenate(hashes, -1) + self.offsets


# Inputs of up to this many rows (batched decode, MTP verify) are projected row by row.
def _project_each(p, flat):
    """p applied to each row of flat ([count, k]) on its own, with one weight read for all
    rows (mxfp8_gemv_each), or None if p is not an MXFP8 projection."""
    if not (isinstance(p, QuantizedProjection) and p.mode == "mxfp8" and p.group_size == 32):
        return None
    x = quantize_activation(flat) if p.quantize_input else flat
    parts = [mxfp8_gemv_each(x[i : i + 8], p.weight, p.scales) for i in range(0, x.shape[0], 8)]
    if any(part is None for part in parts):
        return None
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, 0)


class Engram(nn.Module):
    def __init__(self, config, table_index):
        super().__init__()
        self.embed = nn.Embedding(
            config.engram_num_embeddings[table_index], config.engram_head_dim
        )
        self.wkv = nn.Linear(
            (config.engram_max_ngram_size - 1)
            * config.engram_n_heads
            * config.engram_head_dim,
            config.dim * (config.hc_mult + 1),
            bias=False,
        )
        self.q_weight = mx.ones((config.hc_mult, config.dim))
        self.k_weight = mx.ones((config.hc_mult, config.dim))
        self._config = config

    def __call__(self, h, ids, image_mask=None):
        c = self._config
        ids_np = np.asarray(ids, dtype=np.int64)
        ids_host, inverse = dedupe_tuple_ids(ids_np)
        emb_in = (
            ids_host
            if isinstance(self.embed, (DiskEngramEmbedding, ECF4EngramEmbedding))
            else mx.array(ids_host)
        )
        rows = self.embed(emb_in).flatten(-2)
        row_shape = rows.shape[:-1]
        count = math.prod(row_shape) if row_shape else 1
        requests = ids_np.shape[0] if ids_np.ndim >= 2 else 1
        use_fast = fast_engram_enabled() and mx.default_device() != mx.cpu
        if (
            use_fast
            and 9 <= count <= 16
            and isinstance(self.wkv, QuantizedProjection)
            and self.wkv.mode == "mxfp8"
            and self.wkv.group_size == 32
            and rows.dtype == mx.bfloat16
            and int(self.wkv.weight.shape[0]) % 32 == 0
            and int(rows.shape[-1]) % 256 == 0
        ):
            from .moe_expert_tiled import engram_wkv_mxfp8_nax

            flat_x = rows.reshape(count, -1)
            x_q = quantize_activation(flat_x) if self.wkv.quantize_input else flat_x
            kv = engram_wkv_mxfp8_nax(x_q, self.wkv.weight, self.wkv.scales, ks=2, sg_n=1)
            kv = kv.reshape(*row_shape, -1)
        elif (1 < count <= 8) or (not use_fast and requests > 1 and count <= DECODE_ROWS):
            # Decode-sized inputs (one token for each of B requests, or an MTP verify block
            # of one request): project each row on its own, exactly as a single-token
            # decode does. A multi-row quantized_matmul runs a different MLX kernel whose
            # fp32 sums round differently (the reference leaves GEMM order free, but a
            # token's output would then depend on its batch or on speculation).
            kv = _project_each(self.wkv, rows.reshape(count, -1))
            if kv is None:
                flat = rows.reshape(count, 1, -1)
                kv = mx.concatenate([self.wkv(flat[r : r + 1]) for r in range(count)])
            kv = kv.reshape(*row_shape, -1)
        else:
            kv = self.wkv(rows)
        if inverse is not None:
            kv = kv[mx.array(inverse, dtype=mx.int32)]
        if (
            use_fast
            and h.dtype == mx.bfloat16
            and kv.dtype == mx.bfloat16
            and c.dim % 1024 == 0
            and self.q_weight.dtype == self.k_weight.dtype
            and self.q_weight.dtype in (mx.bfloat16, mx.float32)
        ):
            n_rows = int(h.size // (c.hc_mult * c.dim))
            if image_mask is None:
                return _engram_gate_add_kernel()(
                    inputs=[
                        mx.contiguous(h),
                        mx.contiguous(kv),
                        mx.contiguous(self.q_weight),
                        mx.contiguous(self.k_weight),
                        _engram_eps_buf(c.norm_eps),
                    ],
                    template=[("HC", c.hc_mult), ("DIM", c.dim), ("T_W", self.q_weight.dtype)],
                    grid=(1024, n_rows * c.hc_mult, 1),
                    threadgroup=(1024, 1, 1),
                    output_shapes=[h.shape],
                    output_dtypes=[mx.bfloat16],
                )[0]
            mask_u8 = mx.contiguous(mx.array(image_mask, dtype=mx.uint8).reshape(n_rows))
            return _engram_gate_add_masked_kernel()(
                inputs=[
                    mx.contiguous(h),
                    mx.contiguous(kv),
                    mx.contiguous(self.q_weight),
                    mx.contiguous(self.k_weight),
                    _engram_eps_buf(c.norm_eps),
                    mask_u8,
                ],
                template=[("HC", c.hc_mult), ("DIM", c.dim), ("T_W", self.q_weight.dtype)],
                grid=(1024, n_rows * c.hc_mult, 1),
                threadgroup=(1024, 1, 1),
                output_shapes=[h.shape],
                output_dtypes=[mx.bfloat16],
            )[0]
        key, value = mx.split(kv, [c.dim * c.hc_mult], axis=-1)
        key = key.astype(mx.float32).reshape(*h.shape)
        x = h.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x * x, -1) + c.norm_eps) * mx.rsqrt(
            mx.mean(key * key, -1) + c.norm_eps
        )
        # Reference: weight = q_weight.float() * k_weight.float(); dot = (h * weight * key).sum(-1)
        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        dot = mx.sum(x * weight * key, -1) * inv * c.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        # copysign(+sqrt, 0) is positive in the official reference.
        gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
        if image_mask is not None:
            gate = mx.where(image_mask[..., None], 0, gate)
        return (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(
            h.dtype
        )
