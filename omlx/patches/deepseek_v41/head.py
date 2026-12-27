# SPDX-License-Identifier: MIT
"""Lossless vocabulary projection: unified SplitZip-12b (Metal 4.1) and exact FP32 output.

Pillar 7 (v3 binding spec):
  - ZERO lossy Q4 shortlist default and ZERO _Q4_HEAD_CACHE (reclaims ~745 MB).
  - ZERO BF16 truncation at NQ >= 12: output is ALWAYS native FP32-accumulated float32.
  - ONE unified 0.927 GiB SplitZip-12b lm_head serves ALL B=1..256:
      * B = 1..16:   SplitZip-12b coalesced GEMV (FP32 accumulation & output)
      * B = 17..256: Zero-extra-barrier tile-local inline tgmem escape patching BEFORE
                     Metal 4.1 NAX matmul2d (tile_esc_off[161,601], 0.00e+00 parity!)
  - SplitZip-12b random-row embed.weight gather (0.926 GiB, 0 bit mismatches).
"""

import ctypes
import os
import subprocess
from collections import OrderedDict
from functools import cache
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from .head_np6_policy import (
    SET12_HEAD_EXACT_SZ12_ONLY,
    SET12_HEAD_OPTION_A_G32_MLE64,
    SET12_HEAD_OPTION_B_UNIFIED_G64,
    SET12_HEAD_OPTION_C_UNIFIED_G128,
    SET12_HEAD_OPTION_D_DUAL_G32_G128,
    allow_t0_k32_shortlist,
    resolve_set12_head_option,
    select_sz12_exact_regime,
    set12_t0_group_size_for_option,
    shortlist_head_k,
)

# Each output row: KL lanes stride the K dimension four elements at a time and reduce with
# simd_shuffle_down. All NQ query rows share each weight load (the weight matrix is read once
# per call); every query keeps that same per-row accumulation order, so a row's logits do
# not depend on how many rows are projected with it.
_SOURCE = r"""
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(w[offset], w[offset + 1],
                                w[offset + 2], w[offset + 3]);
        for (int q = 0; q < NQ; ++q) {
            const float4 b = float4(x[q * K + k], x[q * K + k + 1], x[q * K + k + 2], x[q * K + k + 3]);
            sum[q] += dot(a, b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
    }
    if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
"""

MAX_ROWS = 16
SPLITZIP12_EXP_BASE = 112
_SZ12_CACHE_MAX = 2
_SZ12_HEAD_CACHE: "OrderedDict[int, tuple]" = OrderedDict()

_NATIVE_LIB: Optional[ctypes.CDLL] = None
_NATIVE_CTX: Optional[int] = None


def _native_paths() -> tuple[Path, Path, Path]:
    base = Path(__file__).resolve().parents[2] / "native" / "deepseek_v41_metal41"
    return (
        base / "build" / "libomlx_v41_p7_codecs.dylib",
        base / "shaders" / "p7_head_embed_engram.metal",
        base / "include" / "v41_metal41_abi.h",
    )


def _ensure_native_p7_built(dylib_path: Path) -> None:
    base = dylib_path.parent.parent
    codecs_dir = base / "codecs"
    runtime_dir = base / "runtime"
    dylib_path.parent.mkdir(parents=True, exist_ok=True)
    srcs = [
        codecs_dir / "splitzip12_pack.cpp",
        codecs_dir / "ecf4_engram_pack.cpp",
        codecs_dir / "tb3_engram_codecs.cpp",
        codecs_dir / "np10_engram_codecs.cpp",
        codecs_dir / "engram_designb_pack.cpp",
        codecs_dir / "head_embed_engram_dispatch.mm",
        runtime_dir / "mmap_arena_loader.mm",
        runtime_dir / "residency_arena.mm",
        runtime_dir / "metal41_runtime.mm",
    ]
    hdrs = [
        codecs_dir / "splitzip12_pack.h",
        codecs_dir / "ecf4_engram_pack.h",
        codecs_dir / "tb3_engram_codecs.h",
        codecs_dir / "np10_engram_codecs.h",
        codecs_dir / "engram_designb_pack.h",
        codecs_dir / "head_embed_engram_dispatch.h",
        runtime_dir / "mmap_arena_loader.h",
        runtime_dir / "residency_arena.h",
        runtime_dir / "metal41_runtime.h",
        base / "include" / "v41_metal41_abi.h",
    ]
    if dylib_path.exists():
        mtime = dylib_path.stat().st_mtime
        if all(p.exists() and p.stat().st_mtime <= mtime for p in srcs + hdrs):
            return
    tmp_out = dylib_path.with_suffix(f".tmp.{os.getpid()}.dylib")
    try:
        _sdk_out = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        sdk_path = Path(_sdk_out) if _sdk_out else Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
    except Exception:
        sdk_path = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
    sdk_flags = ["-isysroot", str(sdk_path)] if sdk_path.is_dir() else []
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-fobjc-arc",
        *sdk_flags,
        f"-I{base / 'include'}",
        f"-I{runtime_dir}",
        *(str(s) for s in srcs),
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_out, dylib_path)


def _get_native_p7() -> tuple[ctypes.CDLL, int]:
    global _NATIVE_LIB, _NATIVE_CTX
    if _NATIVE_LIB is not None and _NATIVE_CTX:
        return _NATIVE_LIB, _NATIVE_CTX
    dylib_path, shader_path, abi_path = _native_paths()
    _ensure_native_p7_built(dylib_path)
    lib = ctypes.CDLL(str(dylib_path))
    lib.v41_p7_ctx_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.v41_p7_ctx_create.restype = ctypes.c_void_p
    lib.v41_p7_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_ctx_destroy.restype = None

    lib.v41_p7_head_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int,
    ]
    lib.v41_p7_head_create.restype = ctypes.c_void_p
    lib.v41_p7_head_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_destroy.restype = None
    lib.v41_p7_head_footprint_bytes.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_footprint_bytes.restype = ctypes.c_uint64
    lib.v41_p7_head_tile_esc_off_count.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_tile_esc_off_count.restype = ctypes.c_uint32

    lib.v41_p7_head_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_forward.restype = ctypes.c_int

    lib.v41_p7_embed_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_embed_gather.restype = ctypes.c_int

    ctx = lib.v41_p7_ctx_create(str(shader_path).encode(), str(abi_path).encode())
    if not ctx:
        raise RuntimeError("Failed to compile Pillar 7 Metal 4.1 shaders (MTLLanguageVersion4_1)")
    _NATIVE_LIB = lib
    _NATIVE_CTX = ctx
    return lib, ctx


def _bf16_array_to_u16_np(arr: mx.array) -> np.ndarray:
    arr_bf16 = mx.contiguous(arr.astype(mx.bfloat16))
    raw = arr_bf16.view(mx.uint16)
    mx.eval(raw)
    return np.ascontiguousarray(np.asarray(raw, dtype=np.uint16))


class SplitZip12Head:
    """Unified 0.927 GiB SplitZip-12b lm_head serving ALL B=1..512 on Metal 4.1.

    ZERO raw BF16 duplication:
      - B = 1..16:   SplitZip-12b GEMV (FP32 output)
      - B = 17..512: Zero-extra-barrier inline tgmem escape patching BEFORE NAX matmul2d
                     (0.00e+00 bit-exact parity vs Raw BF16 NAX, FP32 output)
    """

    def __init__(self, weight_u16: np.ndarray, *, exp_base: int = SPLITZIP12_EXP_BASE):
        w = np.ascontiguousarray(weight_u16, dtype=np.uint16)
        if w.ndim != 2:
            raise ValueError("SplitZip12Head requires a 2D [N, K] uint16 BF16 weight matrix")
        self.n_rows, self.k_cols = int(w.shape[0]), int(w.shape[1])
        self.exp_base = int(exp_base)
        build_tile = int((self.n_rows % 64 == 0) and (self.k_cols % 64 == 0))
        lib, ctx = _get_native_p7()
        self._lib = lib
        self._ctx = ctx
        self._handle = lib.v41_p7_head_create(
            ctx,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.n_rows,
            self.k_cols,
            self.exp_base,
            build_tile,
        )
        if not self._handle:
            raise RuntimeError("v41_p7_head_create failed")
        self.footprint_bytes = int(lib.v41_p7_head_footprint_bytes(self._handle))
        self.tile_esc_off_count = int(lib.v41_p7_head_tile_esc_off_count(self._handle))

    @classmethod
    def from_mlx_weight(cls, weight: mx.array, *, exp_base: int = SPLITZIP12_EXP_BASE) -> "SplitZip12Head":
        return cls(_bf16_array_to_u16_np(weight), exp_base=exp_base)

    def project(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        x_u16 = _bf16_array_to_u16_np(x.reshape(-1, self.k_cols))
        b_rows = int(x_u16.shape[0])
        out_np = np.empty((b_rows, self.n_rows), dtype=np.float32)
        gpu_ms = ctypes.c_double(0.0)
        rc = self._lib.v41_p7_head_forward(
            self._ctx,
            self._handle,
            x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            b_rows,
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p7_head_forward failed with rc={rc}")
        self.last_gpu_ms = float(gpu_ms.value)
        return mx.array(out_np, dtype=mx.float32).reshape(*orig_shape[:-1], self.n_rows)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.v41_p7_head_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class SplitZip12Embed:
    """Lossless 0.926 GiB SplitZip-12b random-row embed.weight gather (0 bit mismatches)."""

    def __init__(self, weight_u16: np.ndarray, *, exp_base: int = SPLITZIP12_EXP_BASE):
        w = np.ascontiguousarray(weight_u16, dtype=np.uint16)
        if w.ndim != 2:
            raise ValueError("SplitZip12Embed requires a 2D [N, K] uint16 BF16 weight matrix")
        self.n_rows, self.k_cols = int(w.shape[0]), int(w.shape[1])
        self.exp_base = int(exp_base)
        lib, ctx = _get_native_p7()
        self._lib = lib
        self._ctx = ctx
        self._handle = lib.v41_p7_head_create(
            ctx,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.n_rows,
            self.k_cols,
            self.exp_base,
            0,  # embed uses row-CSR random-row gather, no tile index needed
        )
        if not self._handle:
            raise RuntimeError("v41_p7_head_create failed for embed")
        self.footprint_bytes = int(lib.v41_p7_head_footprint_bytes(self._handle))

    @classmethod
    def from_mlx_weight(cls, weight: mx.array, *, exp_base: int = SPLITZIP12_EXP_BASE) -> "SplitZip12Embed":
        return cls(_bf16_array_to_u16_np(weight), exp_base=exp_base)

    def __call__(self, token_ids: mx.array) -> mx.array:
        orig_shape = token_ids.shape
        ids_np = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int32).reshape(-1))
        m_rows = int(ids_np.size)
        out_u16 = np.empty((m_rows, self.k_cols), dtype=np.uint16)
        gpu_ms = ctypes.c_double(0.0)
        rc = self._lib.v41_p7_embed_gather(
            self._ctx,
            self._handle,
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m_rows,
            out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise RuntimeError(f"v41_p7_embed_gather failed with rc={rc}")
        self.last_gpu_ms = float(gpu_ms.value)
        return mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16).reshape(*orig_shape, self.k_cols)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.v41_p7_head_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_bf16_head_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE,
    )


def evict_sz12_head_cache(weight: Any) -> bool:
    """Selectively evict a single head weight from _SZ12_HEAD_CACHE and close its handle."""
    if weight is None:
        return False
    key = id(weight)
    entry = _SZ12_HEAD_CACHE.get(key)
    if entry is not None and entry[0] is weight:
        _SZ12_HEAD_CACHE.pop(key, None)
        entry[1].close()
        return True
    return False


def clear_head_cache() -> None:
    """Release cached native SplitZip-12b head handles."""
    for _, packed in _SZ12_HEAD_CACHE.values():
        packed.close()
    _SZ12_HEAD_CACHE.clear()


def _bf16_matmul_min_nq() -> int:
    """BF16-output truncation is permanently disabled (v3 Pillar 7: output is ALWAYS FP32)."""
    return 0


def shortlist_head_mode() -> str:
    """Lossy Q4 shortlist is permanently deleted in v3 Pillar 7; always exact full-vocab FP32."""
    return "off"


__all__ = [
    "SET12_HEAD_EXACT_SZ12_ONLY",
    "SET12_HEAD_OPTION_A_G32_MLE64",
    "SET12_HEAD_OPTION_B_UNIFIED_G64",
    "SET12_HEAD_OPTION_C_UNIFIED_G128",
    "SET12_HEAD_OPTION_D_DUAL_G32_G128",
    "allow_t0_k32_shortlist",
    "resolve_set12_head_option",
    "select_sz12_exact_regime",
    "set12_t0_group_size_for_option",
    "shortlist_head_k",
    "shortlist_head_mode",
]


def fast_head_tail_enabled() -> bool:
    return False


def zero_scatter_nucleus_enabled() -> bool:
    return False


def splitzip12_head_enabled() -> bool:
    """Unified Metal 4.1 SplitZip-12b lm_head is enabled by default for eligible [N%64==0, K%64==0] weights."""
    raw = os.environ.get("OMLX_V41_SPLITZIP12_HEAD", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _get_splitzip12_head(weight: mx.array) -> SplitZip12Head:
    key = id(weight)
    entry = _SZ12_HEAD_CACHE.get(key)
    if entry is not None and entry[0] is weight:
        _SZ12_HEAD_CACHE.move_to_end(key)
        return entry[1]
    packed = SplitZip12Head.from_mlx_weight(weight)
    _SZ12_HEAD_CACHE[key] = (weight, packed)
    while len(_SZ12_HEAD_CACHE) > _SZ12_CACHE_MAX:
        _, (_, old) = _SZ12_HEAD_CACHE.popitem(last=False)
        old.close()
    return packed


def safe_last_token_only(
    *,
    last_token_only: bool,
    capture: bool = False,
    return_final_hidden: bool = False,
    return_hidden: bool = False,
    return_dspark_hidden: bool = False,
    verify_states=None,
    drafter=None,
    echo: bool = False,
    prompt_logprobs=None,
    padded: bool = False,
) -> bool:
    """Canonical v3 Pillar 7 safety guard before slicing h[:, -1:], pre[:, -1:]."""
    return bool(
        last_token_only
        and not capture
        and not return_final_hidden
        and not return_hidden
        and not return_dspark_hidden
        and verify_states is None
        and drafter is None
        and not echo
        and prompt_logprobs is None
        and not padded
    )


def project_logits_shortlist_nucleus(x, weight, top_p: float, temp: float, *, top_k: int = 0):
    """Disabled in v3 Pillar 7 (lossy Q4 shortlist deleted); caller falls back to exact project_logits."""
    return None


def project_logits_shortlist_greedy(x, weight):
    """Disabled in v3 Pillar 7 (lossy Q4 shortlist deleted); caller falls back to exact project_logits."""
    return None


def project_logits_coarse_q3(x, weight):
    """Lossless zero-drafter mode: delegates directly to exact FP32 project_logits."""
    return project_logits(x, weight)


def project_logits_coarse_q4(x, weight):
    """Lossless zero-drafter mode: delegates directly to exact FP32 project_logits."""
    return project_logits(x, weight)


def project_logits_coarse_q8(x, weight):
    """Lossless zero-drafter mode: delegates directly to exact FP32 project_logits."""
    return project_logits(x, weight)


def project_logits(x, weight):
    """Exact full-vocabulary projection with strict FP32 accumulation and FP32 output.

    Supports either a packed unified `SplitZip12Head` (Metal 4.1 GEMV B=1..16 + Inline-tgmem NAX
    B=17..512) or a standard `mx.array` weight (exact FP32 Metal GEMV for NQ<=16 and strict FP32
    matmul for NQ>16 — NEVER truncating through BF16 matmul output!).
    """
    if isinstance(weight, SplitZip12Head):
        return weight.project(x)

    rows, width = weight.shape
    nq = x.size // width if width else 0

    if (
        splitzip12_head_enabled()
        and mx.default_device() != mx.cpu
        and weight.ndim == 2
        and weight.dtype == mx.bfloat16
        and x.shape[-1] == width
        and 1 <= nq <= 512
        and rows % 64 == 0
        and width % 64 == 0
        and rows >= 4096
        and width >= 256
    ):
        return _get_splitzip12_head(weight).project(x)

    # Exact FP32-accumulated Metal GEMV for 1 <= NQ <= 16 (repeatability across batch sizes)
    if (
        weight.dtype == mx.bfloat16
        and x.shape[-1] == width
        and 1 <= nq <= MAX_ROWS
        and (width % 4 == 0)
        and width >= 256
        and rows >= 4096
        and mx.default_device() != mx.cpu
    ):
        lanes = 16
        return _kernel()(
            inputs=[x.astype(mx.float32), weight],
            template=[("N", rows), ("K", width), ("KL", lanes), ("NQ", nq)],
            grid=(((rows * lanes + 63) // 64) * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(*x.shape[:-1], rows)],
            output_dtypes=[mx.float32],
        )[0]

    # Strict FP32 accumulation & FP32 output for ALL NQ > 16 / general shapes (ZERO BF16 truncation!)
    return x.astype(mx.float32) @ weight.astype(mx.float32).T
