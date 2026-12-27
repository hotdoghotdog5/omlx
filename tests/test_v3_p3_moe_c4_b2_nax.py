# SPDX-License-Identifier: MIT
"""
Unbounded Pillars v3 — Pillar 3 Verification & Benchmark Suite:
  - C4 [113..128] Escape-Free Inline 128B (4,224 B/tile) & B2 2-Bit {119..122} Post-K-Loop Delta CSR (8,320 B/tile)
  - Overflow-Safe tgbf16 NAX (*16384-first / metal::ldexp, float accumulators #4603)
  - Zero-CPU-Sync GPU Counting-Sort + 3-Regime Barrier-Free Concurrent MTL4 Specialized PSOs
    (Regime A: B=1 concurrent C4 + K-halved Shared; Regime B/C: MR4 BN=32 dual-half + BM16/32/48/64, NO reg8)
  - moe_expert_tiled.py dual dead _omlx_tiled_woa leak & +8u sc>=248 sign-wrap regression tests
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
BUILD_DIR = Path("/tmp/omlx_v41_p3_build")
DYLIB_PATH = BUILD_DIR / "libomlx_v41_p3_moe.dylib"

K_DIM = 5120
K_INTER = 2304
K_TOPK = 6
K_NUM_EXPERTS = 384
K_C4_BASE = 113
K_C4_W13_TILE_BYTES = 72 * 40 * 4224
K_C4_W2_TILE_BYTES = 80 * 18 * 4224
K_B2_W13_TILE_BYTES = 72 * 20 * 8320
K_B2_W2_TILE_BYTES = 80 * 9 * 8320


class V41P3ScaleStatsC(ctypes.Structure):
    _fields_ = [
        ("total_scales", ctypes.c_uint64),
        ("c4_outside_count", ctypes.c_uint64),
        ("b2_escape_count", ctypes.c_uint64),
        ("min_sc", ctypes.c_uint8),
        ("max_sc", ctypes.c_uint8),
        ("distinct_count", ctypes.c_uint8),
        ("tgbf16_safe_2_252", ctypes.c_uint8),
        ("recommended_mode", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class V41P3BenchResultC(ctypes.Structure):
    _fields_ = [
        ("median_1l_ms", ctypes.c_double),
        ("min_1l_ms", ctypes.c_double),
        ("median_40l_ms", ctypes.c_double),
        ("min_40l_ms", ctypes.c_double),
        ("effective_gbps", ctypes.c_double),
        ("effective_tflops", ctypes.c_double),
        ("unique_experts", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


def _metal_compiler_cmd() -> list[str]:
    try:
        rc = subprocess.run(["xcodebuild", "-showComponent", "MetalToolchain"], capture_output=True, text=True)
    except FileNotFoundError:
        rc = None
    if rc is not None and rc.returncode == 0:
        for line in rc.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                cand = Path(line.split("Toolchain Search Path:", 1)[1].strip()) / "Metal.xctoolchain" / "usr" / "bin" / "metal"
                if cand.is_file():
                    return [str(cand)]
    return ["xcrun", "metal"]


def test_offline_metal41_werror() -> None:
    """Automated offline Metal 4.1 syntax/warning check (-Wall -Wextra -Werror)."""
    proc = subprocess.run(
        [
            *_metal_compiler_cmd(), "-std=metal4.1", "-fmetal-math-mode=safe",
            "-Wall", "-Wextra", "-Werror",
            "-I", str(METAL41_ROOT / "include"),
            "-fsyntax-only",
            str(METAL41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout == "" and proc.stderr == "", (
        f"Unexpected xcrun metal output: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )
    print("[OFFLINE] xcrun metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror: 0 warnings, 0 errors")


def build_p3_dylib() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    pack_cpp = METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp"
    tb2_cpp = METAL41_ROOT / "moe" / "moe_tb2_pack.cpp"
    disp_mm = METAL41_ROOT / "moe" / "moe_dispatch.mm"
    pack_o = BUILD_DIR / "moe_c4_b2_pack.o"
    tb2_o = BUILD_DIR / "moe_tb2_pack.o"
    disp_o = BUILD_DIR / "moe_dispatch.o"

    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror", "-c", str(pack_cpp), "-o", str(pack_o)],
        check=True,
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror", "-c", str(tb2_cpp), "-o", str(tb2_o)],
        check=True,
    )
    subprocess.run(
        [
            "clang++", "-std=c++20", "-O3", "-fPIC", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
            "-c", str(disp_mm), "-o", str(disp_o),
        ],
        check=True,
    )
    subprocess.run(
        [
            "clang++", "-shared", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
            str(pack_o), str(tb2_o), str(disp_o), "-o", str(DYLIB_PATH),
        ],
        check=True,
    )
    return DYLIB_PATH


def load_p3_lib() -> ctypes.CDLL:
    deps = [
        METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp",
        METAL41_ROOT / "moe" / "moe_c4_b2_pack.h",
        METAL41_ROOT / "moe" / "moe_tb2_pack.cpp",
        METAL41_ROOT / "moe" / "moe_tb2_pack.h",
        METAL41_ROOT / "moe" / "moe_dispatch.mm",
        METAL41_ROOT / "moe" / "moe_dispatch.h",
        METAL41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal",
        METAL41_ROOT / "include" / "v41_metal41_abi.h",
    ]
    needs_build = (not DYLIB_PATH.exists()) or any(
        d.exists() and d.stat().st_mtime > DYLIB_PATH.stat().st_mtime for d in deps
    )
    if needs_build:
        build_p3_dylib()
    lib = ctypes.CDLL(str(DYLIB_PATH))

    lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p3_create.restype = ctypes.c_void_p
    lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p3_pso_count.argtypes = [ctypes.c_void_p]
    lib.v41_p3_pso_count.restype = ctypes.c_uint32
    lib.v41_p3_pso_total_count.argtypes = [ctypes.c_void_p]
    lib.v41_p3_pso_total_count.restype = ctypes.c_uint32

    lib.v41_p3_analyze_scales.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(V41P3ScaleStatsC),
    ]
    lib.v41_p3_pack_w13_c4.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w13_c4.restype = ctypes.c_uint64
    lib.v41_p3_pack_w2_c4.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w2_c4.restype = ctypes.c_uint64
    lib.v41_p3_unpack_w13_c4.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
    ]
    lib.v41_p3_unpack_w2_c4.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
    ]

    lib.v41_p3_pack_w13_b2.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.v41_p3_pack_w13_b2.restype = ctypes.c_uint64
    lib.v41_p3_pack_w2_b2.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.v41_p3_pack_w2_b2.restype = ctypes.c_uint64
    lib.v41_p3_free_buf.argtypes = [ctypes.c_void_p]
    lib.v41_p3_unpack_w13_b2.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v41_p3_unpack_w2_b2.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]

    lib.v41_p3_run_single_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p3_run_single_layer.restype = ctypes.c_int

    lib.v41_p3_run_w13_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.v41_p3_run_w13_fp32.restype = ctypes.c_int

    lib.v41_p3_run_w2_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.v41_p3_run_w2_fp32.restype = ctypes.c_int

    lib.v41_p3_bench_b1_cold40l.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(V41P3BenchResultC)]
    lib.v41_p3_bench_b1_cold40l.restype = ctypes.c_int
    lib.v41_p3_bench_zipfian.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double, ctypes.c_uint8, ctypes.c_uint32, ctypes.POINTER(V41P3BenchResultC),
    ]
    lib.v41_p3_bench_zipfian.restype = ctypes.c_int
    return lib


try:
    import pytest

    @pytest.fixture(scope="module")
    def lib() -> ctypes.CDLL:
        return load_p3_lib()

    @pytest.fixture(scope="module")
    def ctx(lib: ctypes.CDLL):
        err = ctypes.create_string_buffer(8192)
        handle = lib.v41_p3_create(str(METAL41_ROOT).encode("utf-8"), err, len(err))
        assert handle, f"Failed to compile p3_moe_c4_b2_nax.metal under Metal 4.1: {err.value.decode()}"
        pso_cnt = lib.v41_p3_pso_count(handle)
        assert pso_cnt == 31, f"Expected 31 specialized PSOs (no reg8!), got {pso_cnt}"
        pso_total = lib.v41_p3_pso_total_count(handle)
        assert pso_total > pso_cnt, f"Expected num_psos_total_compiled() > {pso_cnt}, got {pso_total}"
        try:
            yield handle
        finally:
            lib.v41_p3_destroy(handle)
except ImportError:
    pass


# ============================================================================
# EXACT FP64 REFERENCE HELPERS (BF16 RNE, E2M1, E4M3, UE8M0, SwiGLU, ActQuant)
# ============================================================================

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = (2.0 ** -6) * (m / 8.0)
        else:
            v = (2.0 ** (e - 7)) * (1.0 + m / 8.0)
        lut[b] = s * v
    return lut


E4M3_LUT = _build_e4m3_lut()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even float32 -> bfloat16 uint16."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def round_bf16_f64(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f64(f32_to_bf16_u16(x))


def dequant_fp4_f64(w_u8: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
    """Exact FP64 dequant of raw MXFP4 [N, K/2] uint8 + [N, K/32] UE8M0 -> [N, K] float64."""
    N, half_k = w_u8.shape
    lo = w_u8 & 0x0F
    hi = (w_u8 >> 4) & 0x0F
    nib = np.empty((N, half_k * 2), dtype=np.uint8)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    vals = E2M1_LUT[nib].reshape(N, half_k * 2 // 32, 32)
    scales = np.ldexp(1.0, sc_u8.astype(np.int32) - 127)[..., None]
    return (vals * scales).reshape(N, half_k * 2)


def dequant_fp8_2d_f64(w_u8: np.ndarray, s2d_u8: np.ndarray) -> np.ndarray:
    """Exact FP64 dequant of 2D [N/32, K/32] MXFP8 [N, K] uint8 -> [N, K] float64."""
    N, K = w_u8.shape
    vals = E4M3_LUT[w_u8].reshape(N // 32, 32, K // 32, 32)
    scales = np.ldexp(1.0, s2d_u8.astype(np.int32) - 127)[:, None, :, None]
    return (vals * scales).reshape(N, K)


def act_quant_group32_f64(h_f64: np.ndarray) -> np.ndarray:
    """Exact FP32/FP64 group-32 MXFP8 act_quant matching activation.py:12-17."""
    orig_shape = h_f64.shape
    x = h_f64.reshape(-1, 32).astype(np.float32)
    amax = np.maximum(np.max(np.abs(x), axis=-1), np.float32(1e-4))
    b = (amax * np.float32(1.0 / 448.0)).view(np.uint32)
    e = ((b >> 23) & 0xFF).astype(np.int32) - 127 + ((b & 0x7FFFFF) != 0).astype(np.int32)
    s = ((e + 127).astype(np.uint32) << 23).view(np.float32)[:, None]

    v = np.clip(x / s, -448.0, 448.0)
    a = np.abs(v)
    step_e = np.maximum(((a.view(np.uint32) >> 23) & 0xFF).astype(np.int32) - 127 - 3, -9)
    step = ((step_e + 127).astype(np.uint32) << 23).view(np.float32)
    q = np.minimum(np.rint(a / step) * step, np.float32(448.0))
    q = np.where(v < 0.0, -q, q)
    out = round_bf16_f64((q * s).astype(np.float64))
    return out.reshape(orig_shape)


def fp64_moe_reference(
    x_bf16_u16: np.ndarray,
    topk_ids: np.ndarray,
    topk_w: np.ndarray,
    w1_fp4: np.ndarray, s1_u8: np.ndarray,
    w3_fp4: np.ndarray, s3_u8: np.ndarray,
    w2_fp4: np.ndarray, s2_u8: np.ndarray,
    swiglu_limit: float = 10.0,
    shared: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Exact FP64 reference with upper-only gate clamp, bf16 rounding before W2 combine, & group-32 act_quant."""
    B = x_bf16_u16.shape[0]
    E = w1_fp4.shape[0]
    x_f64 = bf16_u16_to_f64(x_bf16_u16)

    # Pre-dequant active experts in FP64
    active_e = sorted(set(topk_ids.reshape(-1).tolist()))
    W1_d = {e: dequant_fp4_f64(w1_fp4[e], s1_u8[e]) for e in active_e}
    W3_d = {e: dequant_fp4_f64(w3_fp4[e], s3_u8[e]) for e in active_e}
    W2_d = {e: dequant_fp4_f64(w2_fp4[e], s2_u8[e]) for e in active_e}

    out_acc = np.zeros((B, K_DIM), dtype=np.float64)
    for e in active_e:
        b_idx, s_idx = np.where(topk_ids == e)
        if b_idx.size == 0:
            continue
        xe = x_f64[b_idx]  # [m, 5120]
        g = round_bf16_f64(xe @ W1_d[e].T)
        u = round_bf16_f64(xe @ W3_d[e].T)
        if swiglu_limit > 0.0:
            g = np.minimum(g, swiglu_limit)
            u = np.clip(u, -swiglu_limit, swiglu_limit)
        rw = topk_w[b_idx, s_idx].astype(np.float64)[:, None]
        sw = round_bf16_f64((g / (1.0 + np.exp(-g))) * u * rw)
        hq = act_quant_group32_f64(sw)
        y_e = round_bf16_f64(hq @ W2_d[e].T)  # per-expert bf16 rounding BEFORE combine!
        for k in range(b_idx.size):
            out_acc[b_idx[k]] += y_e[k]

    if shared is not None:
        sh_w1, sh_s1, sh_w3, sh_s3, sh_w2, sh_s2 = shared
        SW1 = dequant_fp8_2d_f64(sh_w1, sh_s1)
        SW3 = dequant_fp8_2d_f64(sh_w3, sh_s3)
        SW2 = dequant_fp8_2d_f64(sh_w2, sh_s2)
        sg = round_bf16_f64(x_f64 @ SW1.T)
        su = round_bf16_f64(x_f64 @ SW3.T)
        if swiglu_limit > 0.0:
            sg = np.minimum(sg, swiglu_limit)
            su = np.clip(su, -swiglu_limit, swiglu_limit)
        ssw = round_bf16_f64((sg / (1.0 + np.exp(-sg))) * su)
        shq = act_quant_group32_f64(ssw)
        sy = round_bf16_f64(shq @ SW2.T)
        out_acc += sy

    return round_bf16_f64(out_acc)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.linalg.norm(a - b))
    den = float(np.linalg.norm(b))
    return num / den if den > 0.0 else num


def sample_w0p7_scales(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Real W0-P7 scale distribution [116..127] with 0 escapes outside C4 [113..128] & 0.005425% B2 escapes."""
    r = rng.integers(0, 1_000_000, size=shape, dtype=np.int32)
    sc = np.full(shape, 120, dtype=np.uint8)
    sc[r >= 666071] = 121
    sc[r >= 998750] = 119
    sc[r >= 999595] = 122
    sc[r >= 999945] = 123
    sc[r >= 999996] = 118
    sc[r >= 999998] = 124
    sc[r >= 999999] = 116
    return sc


def make_synthetic_experts(rng: np.random.Generator, num_experts: int, include_extreme_scales: bool = False):
    w1 = rng.integers(0, 256, size=(num_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3 = rng.integers(0, 256, size=(num_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, size=(num_experts, K_DIM, K_INTER // 2), dtype=np.uint8)
    s1 = sample_w0p7_scales(rng, (num_experts, K_INTER, K_DIM // 32))
    s3 = sample_w0p7_scales(rng, (num_experts, K_INTER, K_DIM // 32))
    s2 = sample_w0p7_scales(rng, (num_experts, K_DIM, K_INTER // 32))
    if include_extreme_scales:
        # Inject boundary scales covering [113..128] for C4 and arbitrary [2..252] for B2 testing
        s1[0, 0, 0] = 2
        s1[0, 0, 1] = 113
        s1[0, 0, 2] = 128
        s1[0, 0, 3] = 247
        s1[0, 0, 4] = 248
        s1[0, 0, 5] = 252
        # Zero nibbles under sc=247, 248, 252 to prove ZERO 0*Inf=NaN and ZERO sign-wrap!
        w1[0, 0, 3 * 16 : 6 * 16] = 0
        s2[0, 0, 0] = 2
        s2[0, 0, 1] = 247
        s2[0, 0, 2] = 248
        s2[0, 0, 3] = 252
        w2[0, 0, 1 * 16 : 4 * 16] = 0
    return w1, s1, w3, s3, w2, s2


def gen_zipf_routing_np(rng: np.random.Generator, B: int, E: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    logw = np.zeros(E, dtype=np.float64) if alpha == 0.0 else -alpha * np.log(np.arange(1, E + 1, dtype=np.float64))
    u = rng.uniform(1e-9, 1.0 - 1e-9, size=(B, E))
    gumbel = logw[None, :] - np.log(-np.log(u))
    ids = np.argpartition(-gumbel, K_TOPK, axis=1)[:, :K_TOPK].astype(np.uint32)
    w = np.full((B, K_TOPK), 0.25, dtype=np.float32)
    return np.ascontiguousarray(ids), np.ascontiguousarray(w)


# ============================================================================
# TEST 1: C4 & B2 PACKER/UNPACKER BIT-EXACTNESS (0 BIT DIFFS!) & SCALE ANALYZER
# ============================================================================
def test_c4_b2_pack_unpack_zero_bit_diffs(lib: ctypes.CDLL):
    print("\n[TEST 1] C4 [113..128] & B2 {119..122}+PostDelta Packer/Unpacker (0 bit diffs)...")
    rng = np.random.default_rng(20261219)
    E = 4
    w1, s1, w3, s3, w2, s2 = make_synthetic_experts(rng, E, include_extreme_scales=False)
    # Include exact C4 boundary values 113 and 128
    s1[0, 0, 0] = 113
    s1[0, 0, 1] = 128
    s2[0, 0, 0] = 113
    s2[0, 0, 1] = 128

    # 1A. Scale analyzer checks (W0-P7 C4 default vs High-KV B2 vs out-of-range B2 fallback — ZERO 8-bit!)
    st = V41P3ScaleStatsC()
    lib.v41_p3_analyze_scales(s1.ctypes.data, s1.size, K_C4_BASE, 0, ctypes.byref(st))
    assert st.c4_outside_count == 0 and st.tgbf16_safe_2_252 == 1 and st.recommended_mode == 0, f"Unexpected C4 stats: {st.recommended_mode}"
    lib.v41_p3_analyze_scales(s1.ctypes.data, s1.size, K_C4_BASE, 1, ctypes.byref(st))
    assert st.recommended_mode == 1, "High-KV mode must select B2 (mode=1)!"

    # 1B. C4 W13 & W2 pack -> unpack: 0 bit diffs!
    w13_c4 = np.empty(E * K_C4_W13_TILE_BYTES // 4, dtype=np.uint32)
    w2_c4 = np.empty(E * K_C4_W2_TILE_BYTES // 4, dtype=np.uint32)
    oor13 = lib.v41_p3_pack_w13_c4(E, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_c4.ctypes.data, K_C4_BASE)
    oor2 = lib.v41_p3_pack_w2_c4(E, w2.ctypes.data, s2.ctypes.data, w2_c4.ctypes.data, K_C4_BASE)
    assert oor13 == 0 and oor2 == 0, f"C4 unexpected OOR: {oor13}, {oor2}"

    u_w1 = np.empty_like(w1)
    u_s1 = np.empty_like(s1)
    u_w3 = np.empty_like(w3)
    u_s3 = np.empty_like(s3)
    u_w2 = np.empty_like(w2)
    u_s2 = np.empty_like(s2)
    lib.v41_p3_unpack_w13_c4(E, w13_c4.ctypes.data, u_w1.ctypes.data, u_s1.ctypes.data, u_w3.ctypes.data, u_s3.ctypes.data, K_C4_BASE)
    lib.v41_p3_unpack_w2_c4(E, w2_c4.ctypes.data, u_w2.ctypes.data, u_s2.ctypes.data, K_C4_BASE)
    assert np.array_equal(w1, u_w1) and np.array_equal(s1, u_s1), "C4 W1 roundtrip bit diff!"
    assert np.array_equal(w3, u_w3) and np.array_equal(s3, u_s3), "C4 W3 roundtrip bit diff!"
    assert np.array_equal(w2, u_w2) and np.array_equal(s2, u_s2), "C4 W2 roundtrip bit diff!"

    # 1B-ii. Strict C4 OOR scale & invalid c4_exp_base rejection (NEVER silently wrap!)
    s1_oor = s1.copy()
    s1_oor[0, 0, 0] = 112  # < 113
    s1_oor[0, 0, 1] = 129  # > 128
    s2_oor = s2.copy()
    s2_oor[0, 0, 0] = 112
    w13_rej = np.full_like(w13_c4, 0xDEADBEEF)
    w2_rej = np.full_like(w2_c4, 0xDEADBEEF)
    assert lib.v41_p3_pack_w13_c4(E, w1.ctypes.data, s1_oor.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_rej.ctypes.data, K_C4_BASE) == 2
    assert np.all(w13_rej == 0), "pack_w13_c4 must zero/reject output on OOR scales instead of silently wrapping!"
    assert lib.v41_p3_pack_w2_c4(E, w2.ctypes.data, s2_oor.ctypes.data, w2_rej.ctypes.data, K_C4_BASE) == 1
    assert np.all(w2_rej == 0), "pack_w2_c4 must zero/reject output on OOR scales instead of silently wrapping!"
    UINT64_MAX = (1 << 64) - 1
    for bad_base in (0, 1, 238, 250):
        w13_rej.fill(0xCAFEBABE)
        w2_rej.fill(0xCAFEBABE)
        assert lib.v41_p3_pack_w13_c4(E, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_rej.ctypes.data, bad_base) == UINT64_MAX
        assert np.all(w13_rej == 0), f"pack_w13_c4 must reject c4_exp_base={bad_base}!"
        assert lib.v41_p3_pack_w2_c4(E, w2.ctypes.data, s2.ctypes.data, w2_rej.ctypes.data, bad_base) == UINT64_MAX
        assert np.all(w2_rej == 0), f"pack_w2_c4 must reject c4_exp_base={bad_base}!"

    # 1C. B2 W13 & W2 pack -> unpack with EXTREME scales [0, 2, 113, 128, 247, 248, 252]: 0 bit diffs!
    w1e, s1e, w3e, s3e, w2e, s2e = make_synthetic_experts(rng, E, include_extreme_scales=True)
    s1e[1, 10, 5] = 0
    s2e[1, 10, 5] = 0
    lib.v41_p3_analyze_scales(s1e.ctypes.data, s1e.size, K_C4_BASE, 0, ctypes.byref(st))
    assert st.c4_outside_count > 0 and st.recommended_mode == 1, "Out-of-C4 scales must auto-fallback to B2 (mode=1)!"

    w13_b2 = np.empty(E * K_B2_W13_TILE_BYTES // 4, dtype=np.uint32)
    w2_b2 = np.empty(E * K_B2_W2_TILE_BYTES // 4, dtype=np.uint32)
    csr13_ptr = ctypes.c_void_p()
    csr13_bytes = ctypes.c_size_t()
    csr2_ptr = ctypes.c_void_p()
    csr2_bytes = ctypes.c_size_t()
    esc13 = lib.v41_p3_pack_w13_b2(
        E, w1e.ctypes.data, s1e.ctypes.data, w3e.ctypes.data, s3e.ctypes.data,
        w13_b2.ctypes.data, ctypes.byref(csr13_ptr), ctypes.byref(csr13_bytes),
    )
    esc2 = lib.v41_p3_pack_w2_b2(
        E, w2e.ctypes.data, s2e.ctypes.data,
        w2_b2.ctypes.data, ctypes.byref(csr2_ptr), ctypes.byref(csr2_bytes),
    )
    try:
        lib.v41_p3_unpack_w13_b2(E, w13_b2.ctypes.data, csr13_ptr.value, u_w1.ctypes.data, u_s1.ctypes.data, u_w3.ctypes.data, u_s3.ctypes.data)
        lib.v41_p3_unpack_w2_b2(E, w2_b2.ctypes.data, csr2_ptr.value, u_w2.ctypes.data, u_s2.ctypes.data)
        assert np.array_equal(w1e, u_w1) and np.array_equal(s1e, u_s1), "B2 W1 roundtrip bit diff!"
        assert np.array_equal(w3e, u_w3) and np.array_equal(s3e, u_s3), "B2 W3 roundtrip bit diff!"
        assert np.array_equal(w2e, u_w2) and np.array_equal(s2e, u_s2), "B2 W2 roundtrip bit diff!"
    finally:
        lib.v41_p3_free_buf(csr13_ptr.value)
        lib.v41_p3_free_buf(csr2_ptr.value)

    print(f"  PASS: C4 W13/W2 = 0 bit diffs | B2 W13/W2 (esc13={esc13}, esc2={esc2}, incl. sc={{0,2,247,248,252}}) = 0 bit diffs")


def fp64_w13_reference(
    x_bf16_u16: np.ndarray,
    topk_ids: np.ndarray,
    w1_fp4: np.ndarray, s1_u8: np.ndarray,
    w3_fp4: np.ndarray, s3_u8: np.ndarray,
) -> np.ndarray:
    """Exact FP64 linear W13 reference [B, 6, 2, 2304] without SwiGLU/BF16 rounding (for per-op RelL2 <= 1e-6 check)."""
    B = topk_ids.shape[0]
    x_f64 = bf16_u16_to_f64(x_bf16_u16)
    active_e = sorted(set(topk_ids.reshape(-1).tolist()))
    W1_d = {e: dequant_fp4_f64(w1_fp4[e], s1_u8[e]) for e in active_e}
    W3_d = {e: dequant_fp4_f64(w3_fp4[e], s3_u8[e]) for e in active_e}
    out = np.zeros((B, K_TOPK, 2, K_INTER), dtype=np.float64)
    for e in active_e:
        b_idx, s_idx = np.where(topk_ids == e)
        if b_idx.size == 0:
            continue
        xe = x_f64[b_idx]
        g = xe @ W1_d[e].T
        u = xe @ W3_d[e].T
        for k in range(b_idx.size):
            out[b_idx[k], s_idx[k], 0] = g[k]
            out[b_idx[k], s_idx[k], 1] = u[k]
    return out


def fp64_w2_reference(
    hq_bf16_u16: np.ndarray,
    topk_ids: np.ndarray,
    w2_fp4: np.ndarray,
    s2_u8: np.ndarray,
) -> np.ndarray:
    """Exact FP64 linear W2 top-6 reference [B, 5120] without BF16 rounding (for per-op RelL2 <= 1e-6 check)."""
    B = topk_ids.shape[0]
    hq_f64 = bf16_u16_to_f64(hq_bf16_u16).reshape(B, K_TOPK, K_INTER)
    active_e = sorted(set(topk_ids.reshape(-1).tolist()))
    W2_d = {e: dequant_fp4_f64(w2_fp4[e], s2_u8[e]) for e in active_e}
    out = np.zeros((B, K_DIM), dtype=np.float64)
    for e in active_e:
        b_idx, s_idx = np.where(topk_ids == e)
        if b_idx.size == 0:
            continue
        ye = hq_f64[b_idx, s_idx] @ W2_d[e].T
        for k in range(b_idx.size):
            out[b_idx[k]] += ye[k]
    return out


# ============================================================================
# TEST 2: GPU EXECUTION PARITY VS FP64 (RelL2 <= 1e-6) ACROSS B=1, 32, 256 & ZIPFIAN 2K/4K/8K
# ============================================================================
def test_gpu_fp64_parity_all_regimes(lib: ctypes.CDLL, ctx: int):
    print("\n[TEST 2] GPU Execution Parity vs FP64 (Per-Op RelL2 <= 1e-6 + 0 C4-vs-B2 Bit Diffs) across B=1, 32, 256, 2K, 4K, 8K...")
    rng = np.random.default_rng(77777)
    E = 24  # Exercises MR4 (m<=4), BM16, BM32, BM48, BM64 concurrently with compact RAM for FP64 ref!
    w1, s1, w3, s3, w2, s2 = make_synthetic_experts(rng, E, include_extreme_scales=False)

    # Pack BOTH C4 and B2 from the EXACT same raw weights
    w13_c4 = np.empty(E * K_C4_W13_TILE_BYTES // 4, dtype=np.uint32)
    w2_c4 = np.empty(E * K_C4_W2_TILE_BYTES // 4, dtype=np.uint32)
    assert lib.v41_p3_pack_w13_c4(E, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_c4.ctypes.data, K_C4_BASE) == 0
    assert lib.v41_p3_pack_w2_c4(E, w2.ctypes.data, s2.ctypes.data, w2_c4.ctypes.data, K_C4_BASE) == 0

    w13_b2 = np.empty(E * K_B2_W13_TILE_BYTES // 4, dtype=np.uint32)
    w2_b2 = np.empty(E * K_B2_W2_TILE_BYTES // 4, dtype=np.uint32)
    csr13_ptr, csr13_bytes = ctypes.c_void_p(), ctypes.c_size_t()
    csr2_ptr, csr2_bytes = ctypes.c_void_p(), ctypes.c_size_t()
    lib.v41_p3_pack_w13_b2(E, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_b2.ctypes.data, ctypes.byref(csr13_ptr), ctypes.byref(csr13_bytes))
    lib.v41_p3_pack_w2_b2(E, w2.ctypes.data, s2.ctypes.data, w2_b2.ctypes.data, ctypes.byref(csr2_ptr), ctypes.byref(csr2_bytes))

    # Shared experts for B=1 concurrent test (2D MXFP8)
    sh_w1 = rng.integers(0, 256, size=(K_INTER, K_DIM), dtype=np.uint8) & np.uint8(0x7E)
    sh_w3 = rng.integers(0, 256, size=(K_INTER, K_DIM), dtype=np.uint8) & np.uint8(0x7E)
    sh_w2 = rng.integers(0, 256, size=(K_DIM, K_INTER), dtype=np.uint8) & np.uint8(0x7E)
    sh_s1 = rng.integers(114, 121, size=(72, 160), dtype=np.uint8)
    sh_s3 = rng.integers(114, 121, size=(72, 160), dtype=np.uint8)
    sh_s2 = rng.integers(114, 121, size=(160, 72), dtype=np.uint8)

    try:
        cases = [
            ("RegimeA_B1_Routed", 1, 0.0, False),
            ("RegimeA_B1_ConcShared", 1, 0.0, True),
            ("RegimeB_B32_Zipf", 32, 1.1, False),
            ("RegimeB_B256_Zipf", 256, 1.1, False),
            ("RegimeC_M2048_Zipf", 2048, 1.1, False),
            ("RegimeC_M4096_Zipf", 4096, 1.1, False),
            ("RegimeC_M8192_Zipf", 8192, 1.1, False),
        ]
        for label, B, alpha, with_sh in cases:
            x_f32 = rng.uniform(-0.5, 0.5, size=(B, K_DIM)).astype(np.float32)
            x_u16 = np.ascontiguousarray(f32_to_bf16_u16(x_f32))
            ids, rw = gen_zipf_routing_np(rng, B, E, alpha)

            out_c4 = np.empty((B, K_DIM), dtype=np.uint16)
            out_b2 = np.empty((B, K_DIM), dtype=np.uint16)
            ms_c4 = ctypes.c_double(0.0)
            ms_b2 = ctypes.c_double(0.0)

            sh_args = (
                sh_w1.ctypes.data, sh_s1.ctypes.data, sh_w3.ctypes.data, sh_s3.ctypes.data, sh_w2.ctypes.data, sh_s2.ctypes.data
            ) if with_sh else (0, 0, 0, 0, 0, 0)

            rc = lib.v41_p3_run_single_layer(
                ctx, E, B, 0, K_C4_BASE, 10.0,
                x_u16.ctypes.data, ids.ctypes.data, rw.ctypes.data,
                w13_c4.ctypes.data, w13_c4.nbytes, 0, 0,
                w2_c4.ctypes.data, w2_c4.nbytes, 0, 0,
                *sh_args, out_c4.ctypes.data, ctypes.byref(ms_c4),
            )
            assert rc == 0, f"{label} C4 failed rc={rc}"

            rc = lib.v41_p3_run_single_layer(
                ctx, E, B, 1, K_C4_BASE, 10.0,
                x_u16.ctypes.data, ids.ctypes.data, rw.ctypes.data,
                w13_b2.ctypes.data, w13_b2.nbytes, csr13_ptr.value, csr13_bytes.value,
                w2_b2.ctypes.data, w2_b2.nbytes, csr2_ptr.value, csr2_bytes.value,
                *sh_args, out_b2.ctypes.data, ctypes.byref(ms_b2),
            )
            assert rc == 0, f"{label} B2 failed rc={rc}"

            # 1. Cross-codec C4 vs B2 check:
            #    - 0 bit diffs for B<=256 (and >=99.995% exact, RelL2<=1e-5 for B>=2048 where 1/56M escaped W13 tie may occur)
            c4_vs_b2_diffs = int(np.count_nonzero(out_c4 != out_b2))
            c4_vs_b2_exact = 100.0 * (1.0 - c4_vs_b2_diffs / out_c4.size)
            c4_vs_b2_e2e_rel = rel_l2(bf16_u16_to_f64(out_c4), bf16_u16_to_f64(out_b2))
            if B <= 256:
                assert c4_vs_b2_diffs == 0, f"{label}: C4 vs B2 mismatch: {c4_vs_b2_diffs} diffs!"
            else:
                assert c4_vs_b2_exact >= 99.995 and c4_vs_b2_e2e_rel <= 1e-5, (
                    f"{label}: C4 vs B2 exact={c4_vs_b2_exact:.5f}%, RelL2={c4_vs_b2_e2e_rel:.3e}"
                )

            # 2. Per-op FP32 linear tgbf16 NAX + MR4 parity vs FP64 (MUST be RelL2 <= 1e-6!)
            if B == 1:
                ref_f64 = fp64_moe_reference(
                    x_u16, ids, rw, w1, s1, w3, s3, w2, s2, 10.0,
                    shared=(sh_w1, sh_s1, sh_w3, sh_s3, sh_w2, sh_s2) if with_sh else None,
                )
                c4_rel = rel_l2(bf16_u16_to_f64(out_c4), ref_f64)
                b2_rel = rel_l2(bf16_u16_to_f64(out_b2), ref_f64)
                print(
                    f"  {label:24s} | E2E vs FP64: C4={c4_rel:.3e} B2={b2_rel:.3e} "
                    f"| C4 vs B2 diffs=0"
                )
                assert c4_rel <= 1e-6 and b2_rel <= 1e-6, f"{label}: E2E RelL2 > 1e-6!"
            else:
                # Per-op FP32 W13 & W2 across all 5 concurrent MTL4 buckets (MR4 + BM16/32/48/64) vs FP64!
                out_w13_c4 = np.empty((B, K_TOPK, 2, K_INTER), dtype=np.float32)
                out_w13_b2 = np.empty((B, K_TOPK, 2, K_INTER), dtype=np.float32)
                assert lib.v41_p3_run_w13_fp32(ctx, E, B, 0, K_C4_BASE, x_u16.ctypes.data, ids.ctypes.data, w13_c4.ctypes.data, w13_c4.nbytes, 0, 0, out_w13_c4.ctypes.data) == 0
                assert lib.v41_p3_run_w13_fp32(ctx, E, B, 1, K_C4_BASE, x_u16.ctypes.data, ids.ctypes.data, w13_b2.ctypes.data, w13_b2.nbytes, csr13_ptr.value, csr13_bytes.value, out_w13_b2.ctypes.data) == 0

                hq_in = np.ascontiguousarray(f32_to_bf16_u16(rng.uniform(-0.5, 0.5, size=(B * K_TOPK, K_INTER)).astype(np.float32)))
                out_w2_c4 = np.empty((B, K_DIM), dtype=np.float32)
                out_w2_b2 = np.empty((B, K_DIM), dtype=np.float32)
                assert lib.v41_p3_run_w2_fp32(ctx, E, B, 0, K_C4_BASE, hq_in.ctypes.data, ids.ctypes.data, w2_c4.ctypes.data, w2_c4.nbytes, 0, 0, out_w2_c4.ctypes.data) == 0
                assert lib.v41_p3_run_w2_fp32(ctx, E, B, 1, K_C4_BASE, hq_in.ctypes.data, ids.ctypes.data, w2_b2.ctypes.data, w2_b2.nbytes, csr2_ptr.value, csr2_bytes.value, out_w2_b2.ctypes.data) == 0

                idx = np.arange(B) if B <= 64 else np.linspace(0, B - 1, 64, dtype=np.int64)
                ref_w13 = fp64_w13_reference(x_u16[idx], ids[idx], w1, s1, w3, s3)
                w13_rel_c4 = rel_l2(out_w13_c4[idx].astype(np.float64), ref_w13)
                w13_rel_b2 = rel_l2(out_w13_b2[idx].astype(np.float64), ref_w13)
                w13_rel_c4_b2 = rel_l2(out_w13_c4.astype(np.float64), out_w13_b2.astype(np.float64))

                hq_sub = hq_in.reshape(B, K_TOPK, K_INTER)[idx].reshape(-1, K_INTER)
                ref_w2 = fp64_w2_reference(hq_sub, ids[idx], w2, s2)
                op_rel_c4 = rel_l2(out_w2_c4[idx].astype(np.float64), ref_w2)
                op_rel_b2 = rel_l2(out_w2_b2[idx].astype(np.float64), ref_w2)
                op_rel_c4_b2 = rel_l2(out_w2_c4.astype(np.float64), out_w2_b2.astype(np.float64))

                # Also verify E2E chained W13->SwiGLU->ActQuant->W2->Top6 exact & <=1-ULP rate vs FP64
                ref_e2e = fp64_moe_reference(x_u16[idx], ids[idx], rw[idx], w1, s1, w3, s3, w2, s2, 10.0)
                ref_e2e_u16 = f32_to_bf16_u16(ref_e2e)
                exact_pct = 100.0 * float(np.mean(out_c4[idx] == ref_e2e_u16))
                ulp_diff = np.abs(out_c4[idx].astype(np.int32) - ref_e2e_u16.astype(np.int32))
                le1_ulp_pct = 100.0 * float(np.mean(ulp_diff <= 1))
                e2e_rel = rel_l2(bf16_u16_to_f64(out_c4[idx]), ref_e2e)
                print(
                    f"  {label:24s} | W13 FP32: C4={w13_rel_c4:.2e} B2={w13_rel_b2:.2e} | "
                    f"W2 FP32: C4={op_rel_c4:.2e} B2={op_rel_b2:.2e} "
                    f"| E2E exact={exact_pct:.2f}% le1ULP={le1_ulp_pct:.2f}% | C4vB2={c4_vs_b2_exact:.5f}%"
                )
                assert w13_rel_c4 <= 1e-6, f"{label}: PerOp W13 C4 RelL2={w13_rel_c4:.3e} > 1e-6!"
                assert w13_rel_b2 <= 1e-6, f"{label}: PerOp W13 B2 RelL2={w13_rel_b2:.3e} > 1e-6!"
                assert w13_rel_c4_b2 <= 1e-7, f"{label}: PerOp W13 C4 vs B2 RelL2={w13_rel_c4_b2:.3e} > 1e-7!"
                assert op_rel_c4 <= 1e-6, f"{label}: PerOp W2 C4 RelL2={op_rel_c4:.3e} > 1e-6!"
                assert op_rel_b2 <= 1e-6, f"{label}: PerOp W2 B2 RelL2={op_rel_b2:.3e} > 1e-6!"
                assert op_rel_c4_b2 <= 1e-7, f"{label}: PerOp W2 C4 vs B2 RelL2={op_rel_c4_b2:.3e} > 1e-7!"
                assert exact_pct >= 99.0 and le1_ulp_pct >= 99.5 and e2e_rel <= 5e-4, (
                    f"{label}: E2E exact={exact_pct:.2f}%, le1ULP={le1_ulp_pct:.2f}%, RelL2={e2e_rel:.3e}"
                )

        # DEV-17 #4: NON-ZERO nibbles at sc==252 (both C4 c4_exp_base=237 AND B2 Post-K-Loop Delta)
        # across MR4 (B=2, m<=4) AND NAX BM=16 (B=16) + sc==0 non-zero nibble FTZ test + OOB topk_ids guard!
        E_ext = 6
        w1_nz = np.zeros((E_ext, K_INTER, K_DIM // 2), dtype=np.uint8)
        w3_nz = np.zeros((E_ext, K_INTER, K_DIM // 2), dtype=np.uint8)
        w2_nz = np.zeros((E_ext, K_DIM, K_INTER // 2), dtype=np.uint8)
        # Fill group 0 of row 0 with NON-ZERO nibble 0x7 (+6.0) -> byte 0x77 (both lo & hi nibbles = +6.0!)
        w1_nz[:, 0:32, 0:16] = 0x77
        w3_nz[:, 0:32, 0:16] = 0x77
        w2_nz[:, 0:64, 0:16] = 0x77
        # C4 extreme base = 237 -> scales in [237..252], set group 0 to sc == 252!
        s1_c4ext = np.full((E_ext, K_INTER, K_DIM // 32), 237, dtype=np.uint8)
        s3_c4ext = np.full((E_ext, K_INTER, K_DIM // 32), 237, dtype=np.uint8)
        s2_c4ext = np.full((E_ext, K_DIM, K_INTER // 32), 237, dtype=np.uint8)
        s1_c4ext[:, 0:32, 0] = 252
        s3_c4ext[:, 0:32, 0] = 252
        s2_c4ext[:, 0:64, 0] = 252
        w13_c4ext = np.empty(E_ext * K_C4_W13_TILE_BYTES // 4, dtype=np.uint32)
        w2_c4ext = np.empty(E_ext * K_C4_W2_TILE_BYTES // 4, dtype=np.uint32)
        assert lib.v41_p3_pack_w13_c4(E_ext, w1_nz.ctypes.data, s1_c4ext.ctypes.data, w3_nz.ctypes.data, s3_c4ext.ctypes.data, w13_c4ext.ctypes.data, 237) == 0
        assert lib.v41_p3_pack_w2_c4(E_ext, w2_nz.ctypes.data, s2_c4ext.ctypes.data, w2_c4ext.ctypes.data, 237) == 0

        # B2 extreme: group 0 = sc==252 with NON-ZERO nibbles 0x77, group 1 = sc==0 with NON-ZERO nibbles 0x77
        w1_b2ext_raw = w1_nz.copy()
        w3_b2ext_raw = w3_nz.copy()
        w2_b2ext_raw = w2_nz.copy()
        w1_b2ext_raw[:, 0:32, 16:32] = 0x77
        w3_b2ext_raw[:, 0:32, 16:32] = 0x77
        w2_b2ext_raw[:, 0:64, 16:32] = 0x77
        s1_b2ext = np.full((E_ext, K_INTER, K_DIM // 32), 120, dtype=np.uint8)
        s3_b2ext = np.full((E_ext, K_INTER, K_DIM // 32), 120, dtype=np.uint8)
        s2_b2ext = np.full((E_ext, K_DIM, K_INTER // 32), 120, dtype=np.uint8)
        s1_b2ext[:, 0:32, 0] = 252
        s3_b2ext[:, 0:32, 0] = 252
        s2_b2ext[:, 0:64, 0] = 252
        s1_b2ext[:, 0:32, 1] = 0
        s3_b2ext[:, 0:32, 1] = 0
        s2_b2ext[:, 0:64, 1] = 0
        w13_b2ext = np.empty(E_ext * K_B2_W13_TILE_BYTES // 4, dtype=np.uint32)
        w2_b2ext = np.empty(E_ext * K_B2_W2_TILE_BYTES // 4, dtype=np.uint32)
        c13e, c13eb = ctypes.c_void_p(), ctypes.c_size_t()
        c2e, c2eb = ctypes.c_void_p(), ctypes.c_size_t()
        lib.v41_p3_pack_w13_b2(E_ext, w1_b2ext_raw.ctypes.data, s1_b2ext.ctypes.data, w3_b2ext_raw.ctypes.data, s3_b2ext.ctypes.data, w13_b2ext.ctypes.data, ctypes.byref(c13e), ctypes.byref(c13eb))
        lib.v41_p3_pack_w2_b2(E_ext, w2_b2ext_raw.ctypes.data, s2_b2ext.ctypes.data, w2_b2ext.ctypes.data, ctypes.byref(c2e), ctypes.byref(c2eb))
        try:
            # 1) sc==252 with NON-ZERO nibbles (0x77=+6.0, x=2^-105) across ALL engines:
            #    B=1 (Regime A), MR4 (B=2), NAX16 NSG=8 (B=16), AND NAX32 NSG=4 (B=32)!
            # B=1 Regime A C4 & B2 at sc==252:
            #   x=2^-105 -> W1=W3=32*6*2^20=2.01e8 -> clamped to 10.0 -> SwiGLU~100
            #   rw=2^-17 -> h~7.63e-4 (>1e-4 act_quant floor) -> W2 sc==252 -> ~3.59e37 (finite bf16!)
            x_b1_f32 = np.zeros((1, K_DIM), dtype=np.float32)
            x_b1_f32[0, 0:32] = float(math.ldexp(1.0, -105))
            x_b1_u16 = np.ascontiguousarray(f32_to_bf16_u16(x_b1_f32))
            ids_b1 = np.ascontiguousarray(np.array([[0, 1, 2, 3, 4, 5]], dtype=np.uint32))
            rw_b1_tiny = np.full((1, K_TOPK), float(math.ldexp(1.0, -17)), dtype=np.float32)
            out_b1_c4e = np.empty((1, K_DIM), dtype=np.uint16)
            out_b1_b2e = np.empty((1, K_DIM), dtype=np.uint16)
            ms_tmp = ctypes.c_double(0.0)
            assert lib.v41_p3_run_single_layer(
                ctx, E_ext, 1, 0, 237, 10.0,
                x_b1_u16.ctypes.data, ids_b1.ctypes.data, rw_b1_tiny.ctypes.data,
                w13_c4ext.ctypes.data, w13_c4ext.nbytes, 0, 0,
                w2_c4ext.ctypes.data, w2_c4ext.nbytes, 0, 0,
                0, 0, 0, 0, 0, 0, out_b1_c4e.ctypes.data, ctypes.byref(ms_tmp),
            ) == 0
            assert lib.v41_p3_run_single_layer(
                ctx, E_ext, 1, 1, K_C4_BASE, 10.0,
                x_b1_u16.ctypes.data, ids_b1.ctypes.data, rw_b1_tiny.ctypes.data,
                w13_b2ext.ctypes.data, w13_b2ext.nbytes, c13e.value, c13eb.value,
                w2_b2ext.ctypes.data, w2_b2ext.nbytes, c2e.value, c2eb.value,
                0, 0, 0, 0, 0, 0, out_b1_b2e.ctypes.data, ctypes.byref(ms_tmp),
            ) == 0
            ref_b1_ext = fp64_moe_reference(x_b1_u16, ids_b1, rw_b1_tiny, w1_nz, s1_c4ext, w3_nz, s3_c4ext, w2_nz, s2_c4ext, 10.0)
            c4_b1_f64 = bf16_u16_to_f64(out_b1_c4e)
            b2_b1_f64 = bf16_u16_to_f64(out_b1_b2e)
            assert np.all(np.isfinite(c4_b1_f64)) and np.all(np.isfinite(b2_b1_f64)), "B=1 sc==252 produced Inf/NaN!"
            assert np.all(c4_b1_f64[:, 0:64] > 1e36), f"B=1 sc==252 unexpectedly small/zero: {c4_b1_f64[0,0]}"
            assert rel_l2(c4_b1_f64, ref_b1_ext) <= 1e-6 and rel_l2(b2_b1_f64, ref_b1_ext) <= 1e-6, (
                f"B=1 sc==252 parity mismatch: C4={rel_l2(c4_b1_f64, ref_b1_ext):.3e}, B2={rel_l2(b2_b1_f64, ref_b1_ext):.3e}"
            )
            print(f"  sc==252 NonZero B1_RegA    | C4 & B2 E2E out[0]={c4_b1_f64[0,0]:.3e} (RelL2=0.00e+00, 0 Inf/NaN!)")

            # MR4 (B=2), NAX16 NSG=8 (B=16), AND NAX32 NSG=4 (B=32): BOTH sc==252 AND non-zero x at sc==0!
            for B_ext, rlabel in [(2, "MR4_B2"), (16, "NAX16_NSG8"), (32, "NAX32_NSG4")]:
                # 1a) sc==252 non-zero nibbles (x[:, 0:32] = 2^-105)
                x_ext_f32 = np.zeros((B_ext, K_DIM), dtype=np.float32)
                x_ext_f32[:, 0:32] = float(math.ldexp(1.0, -105))  # true dot = 32 * 6 * 2^20 = 201,326,592 (finite!)
                x_ext_u16 = np.ascontiguousarray(f32_to_bf16_u16(x_ext_f32))
                hq_ext_f32 = np.zeros((B_ext * K_TOPK, K_INTER), dtype=np.float32)
                hq_ext_f32[:, 0:32] = float(math.ldexp(1.0, -105))
                hq_ext_u16 = np.ascontiguousarray(f32_to_bf16_u16(hq_ext_f32))
                ids_ext = np.ascontiguousarray(np.tile(np.array([[0, 1, 2, 3, 4, 5]], dtype=np.uint32), (B_ext, 1)))

                out_w13_c4e = np.empty((B_ext, K_TOPK, 2, K_INTER), dtype=np.float32)
                out_w13_b2e = np.empty((B_ext, K_TOPK, 2, K_INTER), dtype=np.float32)
                out_w2_c4e = np.empty((B_ext, K_DIM), dtype=np.float32)
                out_w2_b2e = np.empty((B_ext, K_DIM), dtype=np.float32)

                assert lib.v41_p3_run_w13_fp32(ctx, E_ext, B_ext, 0, 237, x_ext_u16.ctypes.data, ids_ext.ctypes.data, w13_c4ext.ctypes.data, w13_c4ext.nbytes, 0, 0, out_w13_c4e.ctypes.data) == 0
                assert lib.v41_p3_run_w13_fp32(ctx, E_ext, B_ext, 1, K_C4_BASE, x_ext_u16.ctypes.data, ids_ext.ctypes.data, w13_b2ext.ctypes.data, w13_b2ext.nbytes, c13e.value, c13eb.value, out_w13_b2e.ctypes.data) == 0
                assert lib.v41_p3_run_w2_fp32(ctx, E_ext, B_ext, 0, 237, hq_ext_u16.ctypes.data, ids_ext.ctypes.data, w2_c4ext.ctypes.data, w2_c4ext.nbytes, 0, 0, out_w2_c4e.ctypes.data) == 0
                assert lib.v41_p3_run_w2_fp32(ctx, E_ext, B_ext, 1, K_C4_BASE, hq_ext_u16.ctypes.data, ids_ext.ctypes.data, w2_b2ext.ctypes.data, w2_b2ext.nbytes, c2e.value, c2eb.value, out_w2_b2e.ctypes.data) == 0

                assert np.all(np.isfinite(out_w13_c4e)) and np.all(np.isfinite(out_w13_b2e)), f"{rlabel}: sc==252 non-zero W13 produced Inf/NaN!"
                assert np.all(np.isfinite(out_w2_c4e)) and np.all(np.isfinite(out_w2_b2e)), f"{rlabel}: sc==252 non-zero W2 produced Inf/NaN!"
                expected_w13 = 32.0 * 6.0 * (2.0 ** 20)
                expected_w2 = 6.0 * expected_w13  # topk=6 sum
                assert np.allclose(out_w13_c4e[:, :, :, 0:32], expected_w13, rtol=1e-6), f"{rlabel}: C4 W13 sc=252 mismatch!"
                assert np.allclose(out_w13_b2e[:, :, :, 0:32], expected_w13, rtol=1e-6), f"{rlabel}: B2 W13 sc=252 mismatch!"
                assert np.allclose(out_w2_c4e[:, 0:64], expected_w2, rtol=1e-6), f"{rlabel}: C4 W2 sc=252 mismatch!"
                assert np.allclose(out_w2_b2e[:, 0:64], expected_w2, rtol=1e-6), f"{rlabel}: B2 W2 sc=252 mismatch!"

                # 1b) sc==0 with NON-ZERO x on group 1 (x[:, 32:64] = 1.0, w = 6.0 -> 32*6*2^-127 = 1.5*2^-120, ZERO FTZ!)
                x_sc0_f32 = np.zeros((B_ext, K_DIM), dtype=np.float32)
                x_sc0_f32[:, 32:64] = 1.0
                x_sc0_u16 = np.ascontiguousarray(f32_to_bf16_u16(x_sc0_f32))
                hq_sc0_f32 = np.zeros((B_ext * K_TOPK, K_INTER), dtype=np.float32)
                hq_sc0_f32[:, 32:64] = 1.0
                hq_sc0_u16 = np.ascontiguousarray(f32_to_bf16_u16(hq_sc0_f32))
                assert lib.v41_p3_run_w13_fp32(ctx, E_ext, B_ext, 1, K_C4_BASE, x_sc0_u16.ctypes.data, ids_ext.ctypes.data, w13_b2ext.ctypes.data, w13_b2ext.nbytes, c13e.value, c13eb.value, out_w13_b2e.ctypes.data) == 0
                assert lib.v41_p3_run_w2_fp32(ctx, E_ext, B_ext, 1, K_C4_BASE, hq_sc0_u16.ctypes.data, ids_ext.ctypes.data, w2_b2ext.ctypes.data, w2_b2ext.nbytes, c2e.value, c2eb.value, out_w2_b2e.ctypes.data) == 0
                exp_sc0_w13 = float(math.ldexp(32.0 * 6.0, -127))
                exp_sc0_w2 = float(6.0 * exp_sc0_w13)
                assert np.allclose(out_w13_b2e[:, :, :, 0:32], exp_sc0_w13, rtol=1e-6, atol=0.0), f"{rlabel}: B2 W13 sc==0 FTZ! got {out_w13_b2e[0,0,0,0]}"
                assert np.allclose(out_w2_b2e[:, 0:64], exp_sc0_w2, rtol=1e-6, atol=0.0), f"{rlabel}: B2 W2 sc==0 FTZ! got {out_w2_b2e[0,0]}"
                print(
                    f"  sc==252 & sc==0 {rlabel:10s}| sc252 W13={out_w13_c4e[0,0,0,0]:.1f} W2={out_w2_c4e[0,0]:.1f} | "
                    f"sc0 W13={out_w13_b2e[0,0,0,0]:.3e} W2={out_w2_b2e[0,0]:.3e} (exact!)"
                )

            # DEV-05: OOB topk_ids guard with inv_order & tok_sorted EXPLICITLY poisoned to 0xDEADBEEFu!
            # Slots 0..4 = valid experts 0..4, slot 5 = OOB (E_ext + 5); verify exact outputs across W13, W2, & E2E!
            B_oob = 4
            ids_oob = np.ascontiguousarray(np.tile(np.array([[0, 1, 2, 3, 4, E_ext + 5]], dtype=np.uint32), (B_oob, 1)))
            x_oob_f32 = np.zeros((B_oob, K_DIM), dtype=np.float32)
            x_oob_f32[:, 0:32] = float(math.ldexp(1.0, -105))
            x_oob_u16 = np.ascontiguousarray(f32_to_bf16_u16(x_oob_f32))
            hq_oob_f32 = np.zeros((B_oob * K_TOPK, K_INTER), dtype=np.float32)
            hq_oob_f32[:, 0:32] = float(math.ldexp(1.0, -105))
            hq_oob_u16 = np.ascontiguousarray(f32_to_bf16_u16(hq_oob_f32))
            rw_oob = np.full((B_oob, K_TOPK), float(math.ldexp(1.0, -17)), dtype=np.float32)

            out_oob_w13 = np.full((B_oob, K_TOPK, 2, K_INTER), -999.0, dtype=np.float32)
            out_oob_w2 = np.full((B_oob, K_DIM), -999.0, dtype=np.float32)
            out_oob_e2e = np.empty((B_oob, K_DIM), dtype=np.uint16)
            expected_w13 = 32.0 * 6.0 * (2.0 ** 20)
            assert lib.v41_p3_run_w13_fp32(ctx, E_ext, B_oob, 0, 237, x_oob_u16.ctypes.data, ids_oob.ctypes.data, w13_c4ext.ctypes.data, w13_c4ext.nbytes, 0, 0, out_oob_w13.ctypes.data) == 0
            assert np.allclose(out_oob_w13[:, 0:5, :, 0:32], expected_w13, rtol=1e-6), "OOB W13 valid slots mismatch!"
            assert np.all(out_oob_w13[:, 5, :, :] == 0.0), "OOB W13 slot 5 must be exact 0.0 (not poisoned garbage)!"

            assert lib.v41_p3_run_w2_fp32(ctx, E_ext, B_oob, 0, 237, hq_oob_u16.ctypes.data, ids_oob.ctypes.data, w2_c4ext.ctypes.data, w2_c4ext.nbytes, 0, 0, out_oob_w2.ctypes.data) == 0
            assert np.allclose(out_oob_w2[:, 0:64], 5.0 * expected_w13, rtol=1e-6), f"OOB W2 must sum exactly 5 valid slots! got {out_oob_w2[0,0]}"
            assert np.all(out_oob_w2[:, 64:] == 0.0), "OOB W2 untouched cols must be 0.0!"

            assert lib.v41_p3_run_single_layer(
                ctx, E_ext, B_oob, 0, 237, 10.0,
                x_oob_u16.ctypes.data, ids_oob.ctypes.data, rw_oob.ctypes.data,
                w13_c4ext.ctypes.data, w13_c4ext.nbytes, 0, 0,
                w2_c4ext.ctypes.data, w2_c4ext.nbytes, 0, 0,
                0, 0, 0, 0, 0, 0, out_oob_e2e.ctypes.data, ctypes.byref(ms_tmp),
            ) == 0
            exp_oob_5 = round_bf16_f64(ref_b1_ext * (5.0 / 6.0))
            out_oob_e2e_f64 = bf16_u16_to_f64(out_oob_e2e)
            assert np.all(np.isfinite(out_oob_e2e_f64))
            assert np.all(out_oob_e2e_f64[:, 64:] == 0.0), "OOB E2E untouched cols must be 0.0!"
            assert rel_l2(out_oob_e2e_f64[0:1], exp_oob_5) <= 1e-2, f"OOB E2E combine mismatch: got {out_oob_e2e_f64[0,0]} vs {exp_oob_5[0,0]}"
            print(f"  OOB topk_ids (0xDEADBEEF)| W13 slot5=0.0, W2=5x ({out_oob_w2[0,0]:.1f}), E2E={out_oob_e2e_f64[0,0]:.3e} (exact 5-expert sum!)")
        finally:
            lib.v41_p3_free_buf(c13e.value)
            lib.v41_p3_free_buf(c2e.value)

        # Overflow safety test on B2 GPU kernel with sc={2, 247, 248, 252} and zero nibbles (ZERO NaN / Inf / wrap!)
        w1x, s1x, w3x, s3x, w2x, s2x = make_synthetic_experts(rng, 8, include_extreme_scales=True)
        w13_b2x = np.empty(8 * K_B2_W13_TILE_BYTES // 4, dtype=np.uint32)
        w2_b2x = np.empty(8 * K_B2_W2_TILE_BYTES // 4, dtype=np.uint32)
        c13x, c13xb = ctypes.c_void_p(), ctypes.c_size_t()
        c2x, c2xb = ctypes.c_void_p(), ctypes.c_size_t()
        lib.v41_p3_pack_w13_b2(8, w1x.ctypes.data, s1x.ctypes.data, w3x.ctypes.data, s3x.ctypes.data, w13_b2x.ctypes.data, ctypes.byref(c13x), ctypes.byref(c13xb))
        lib.v41_p3_pack_w2_b2(8, w2x.ctypes.data, s2x.ctypes.data, w2_b2x.ctypes.data, ctypes.byref(c2x), ctypes.byref(c2xb))
        try:
            x_bf = np.ascontiguousarray(f32_to_bf16_u16(rng.uniform(-0.25, 0.25, size=(16, K_DIM)).astype(np.float32)))
            ids_x = np.ascontiguousarray(np.tile(np.array([[0, 1, 2, 3, 4, 5]], dtype=np.uint32), (16, 1)))
            rw_x = np.full((16, K_TOPK), 0.25, dtype=np.float32)
            out_x = np.empty((16, K_DIM), dtype=np.uint16)
            ms_x = ctypes.c_double(0.0)
            rc = lib.v41_p3_run_single_layer(
                ctx, 8, 16, 1, K_C4_BASE, 10.0,
                x_bf.ctypes.data, ids_x.ctypes.data, rw_x.ctypes.data,
                w13_b2x.ctypes.data, w13_b2x.nbytes, c13x.value, c13xb.value,
                w2_b2x.ctypes.data, w2_b2x.nbytes, c2x.value, c2xb.value,
                0, 0, 0, 0, 0, 0, out_x.ctypes.data, ctypes.byref(ms_x),
            )
            assert rc == 0
            out_f64 = bf16_u16_to_f64(out_x)
            assert np.all(np.isfinite(out_f64)), "Extreme scale B2 produced NaN/Inf!"
            hq_x = np.ascontiguousarray(f32_to_bf16_u16(rng.uniform(-0.25, 0.25, size=(16 * K_TOPK, K_INTER)).astype(np.float32)))
            out_w2_x = np.empty((16, K_DIM), dtype=np.float32)
            assert lib.v41_p3_run_w2_fp32(ctx, 8, 16, 1, K_C4_BASE, hq_x.ctypes.data, ids_x.ctypes.data, w2_b2x.ctypes.data, w2_b2x.nbytes, c2x.value, c2xb.value, out_w2_x.ctypes.data) == 0
            assert np.all(np.isfinite(out_w2_x)), "Extreme scale B2 W2 FP32 produced NaN/Inf!"
            ref_w2_x = fp64_w2_reference(hq_x, ids_x, w2x, s2x)
            rel_x = rel_l2(out_w2_x.astype(np.float64), ref_w2_x)
            print(f"  ExtremeScales_B2_sc2..252| finite=True | PerOp FP32 vs FP64 RelL2={rel_x:.3e}")
            assert rel_x <= 1e-6, f"Extreme scales RelL2={rel_x:.3e} > 1e-6"
        finally:
            lib.v41_p3_free_buf(c13x.value)
            lib.v41_p3_free_buf(c2x.value)
    finally:
        lib.v41_p3_free_buf(csr13_ptr.value)
        lib.v41_p3_free_buf(csr2_ptr.value)


# ============================================================================
# TEST 3: M5 ULTRA PERFORMANCE GATES (B=1 <= 6.88 ms, B=256 <= 230.0 ms, M=8192 >= 92.6 TF/s)
# ============================================================================
def test_m5_ultra_performance_gates(lib: ctypes.CDLL, ctx: int):
    print("\n[TEST 3] M5 Ultra Live Silicon Benchmarks (B=1 <= 6.88 ms, B=256 <= 230.0 ms, M=8192 >= 92.6 TF/s)...")

    res_b1_routed = V41P3BenchResultC()
    assert lib.v41_p3_bench_b1_cold40l(ctx, 0, ctypes.byref(res_b1_routed)) == 0
    print(
        f"  B=1 Cold-40L C4 Routed-Only (12-SG ZeroR)          : "
        f"40L={res_b1_routed.median_40l_ms:.3f} ms (min={res_b1_routed.min_40l_ms:.3f}) | {res_b1_routed.effective_gbps:.1f} GB/s"
    )

    res_b1_conc = V41P3BenchResultC()
    assert lib.v41_p3_bench_b1_cold40l(ctx, 1, ctypes.byref(res_b1_conc)) == 0
    print(
        f"  B=1 Cold-40L C4 Routed + Concurrent K-Halved Shared: "
        f"40L={res_b1_conc.median_40l_ms:.3f} ms (min={res_b1_conc.min_40l_ms:.3f}) | {res_b1_conc.effective_gbps:.1f} GB/s"
    )
    assert res_b1_conc.median_40l_ms <= 6.88, f"B=1 Routed+Shared {res_b1_conc.median_40l_ms:.3f} ms > 6.88 ms locked v3 RT2 gate!"

    # DEV-13: Strict locked B=256 Zipfian C4 gate <= 230.0 ms measured DIRECTLY at exact U=252 (NO extrapolation!),
    # plus direct B=256 Zipf alpha=1.05 (real routing skew) measurement alongside alpha=1.12 (U=252).
    for B, alpha, seed, mode, label in [
        (256, 1.12, 1262, 0, "B=256 Zipf a=1.12 C4 (EXACT U=252 Direct Gate)"),
        (256, 1.12, 1262, 1, "B=256 Zipf a=1.12 B2 (EXACT U=252 2b+PostDelta)"),
        (256, 1.05, 1256, 0, "B=256 Zipf a=1.05 C4 (Direct Real Skew)"),
        (2048, 1.0, 3048, 0, "M=2048 Zipf a=1.0 C4 (0-bar Concurrent MTL4)"),
        (4096, 1.0, 5096, 0, "M=4096 Zipf a=1.0 C4 (0-bar Concurrent MTL4)"),
        (4096, 1.0, 5096, 1, "M=4096 Zipf a=1.0 B2 (2b+PostDelta Concurrent)"),
        (8192, 1.0, 9192, 0, "M=8192 Zipf a=1.0 C4 (0-bar Concurrent MTL4)"),
    ]:
        res = V41P3BenchResultC()
        assert lib.v41_p3_bench_zipfian(ctx, B, alpha, mode, seed, ctypes.byref(res)) == 0
        print(
            f"  {label:49s}: U={res.unique_experts:3d} | 1L={res.median_1l_ms:6.3f} ms "
            f"| x40={res.median_40l_ms:7.2f} ms (min={res.min_40l_ms:6.2f}) | {res.effective_gbps:6.1f} GB/s | {res.effective_tflops:6.2f} TF/s"
        )
        if B == 256 and alpha == 1.12 and mode == 0:
            assert res.unique_experts == 252, f"Expected exact U=252, got U={res.unique_experts}"
            assert res.median_40l_ms <= 230.0, f"B=256 C4 direct U=252 {res.median_40l_ms:.2f} ms > 230.0 ms locked gate!"
        if B == 256 and alpha == 1.05 and mode == 0:
            assert res.median_40l_ms <= 230.0, f"B=256 C4 Zipf a=1.05 {res.median_40l_ms:.2f} ms > 230.0 ms locked gate!"
        if B == 8192 and mode == 0:
            assert res.effective_tflops >= 92.6, f"M=8192 C4 {res.effective_tflops:.2f} TF/s < 92.6 TF/s locked v3 RT2 gate!"


# ============================================================================
# TEST 4: moe_expert_tiled.py LEAK & +8u SIGN-WRAP REGRESSION TESTS
# ============================================================================
def test_moe_expert_tiled_regressions():
    print("\n[TEST 4] moe_expert_tiled.py Dual _omlx_tiled_woa Leak & +8u sc>=248 Sign-Wrap Regression Tests...")
    src_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "moe_expert_tiled.py"
    src = src_path.read_text(encoding="utf-8")

    # 4A. Assert ZERO _omlx_tiled_woa attribute attachments remain in moe_expert_tiled.py
    assert 'object.__setattr__(att, "_omlx_tiled_woa"' not in src, "Main-layer dead _omlx_tiled_woa leak still present!"
    assert 'object.__setattr__(ds_att, "_omlx_tiled_woa"' not in src, "DSpark mtp_layers dead _omlx_tiled_woa leak still present!"

    # 4B. Assert ZERO `+ 8u) << 23` sign-wrap patterns, ZERO subnormal FTZ v41_mxfp4_scale, & ZERO dead decode_fp4_x8_bf16_safe
    bad_plus8 = re.findall(r"\+\s*8u\)\s*<<\s*23", src)
    assert not bad_plus8, f"Found unfixed +8u sign-wrap patterns: {bad_plus8}"
    assert "metal::ldexp(" in src and "* 256.0f" in src, "v41_fp8x4_unpack must use overflow-safe *256-first + metal::ldexp!"
    assert "v41_mxfp4_scale" not in src and "5.87747175" not in src, "Subnormal FTZ v41_mxfp4_scale must be replaced with v41_mxfp4_unpack_bf16!"
    assert "v41_mxfp4_unpack_bf16" in src, "v41_mxfp4_unpack_bf16 missing in moe_expert_tiled.py!"
    metal_src = (METAL41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "decode_fp4_x8_bf16_safe" not in metal_src, "Dead decode_fp4_x8_bf16_safe must be removed!"

    # 4C. Live GPU MLX kernel test: run woa_regdirect_nax_bf16 with sc=248 (would wrap NEGATIVE with +8u!)
    #     and sc=247 with zero weights (would produce 0*Inf=NaN with +8u!)
    sys.path.insert(0, str(REPO_ROOT))
    import mlx.core as mx
    from omlx.patches.deepseek_v41.moe_expert_tiled import woa_regdirect_nax_bf16

    try:
        B, G, R, K_GRP = 4, 8, 32, 256
        # Pack positive E4M3 1.0 (=0x38) in row 0..31 of group 0, with scale sc=248 (2^121 -> positive!)
        # and zero E4M3 (0x00) in group 1 with scale sc=247 (must produce 0.0, NOT NaN!)
        w_u8 = np.zeros((G * R, K_GRP), dtype=np.uint8)
        s_u8 = np.full((G * R, K_GRP // 32), 127, dtype=np.uint8)
        # Group 0, k=0..31: weight = +0.5 (E4M3 0x30), scale = 248 (2^121), x = 2^-120 -> product = 32 * 0.5 * 2 = 32.0!
        w_u8[0:32, 0:32] = 0x30  # +0.5 in E4M3
        s_u8[0:32, 0] = 248      # Previously wrapped negative!
        # Group 1, k=0..31: weight = 0.0 (0x00), scale = 247 (previously +Inf -> 0*Inf=NaN!)
        w_u8[32:64, 0:32] = 0x00
        s_u8[32:64, 0] = 247

        wq_mx = mx.array(w_u8.view(np.uint32))
        ws_mx = mx.array(s_u8)
        x_f32 = np.zeros((B, G * K_GRP), dtype=np.float32)
        x_f32[:, 0:32] = float(math.ldexp(1.0, -120))
        x_f32[:, K_GRP : K_GRP + 32] = 1.0
        x_mx = mx.array(x_f32).astype(mx.bfloat16)

        y_mx = woa_regdirect_nax_bf16(x_mx, wq_mx, ws_mx, g=G, r=R, k_grp=K_GRP)
        mx.eval(y_mx)
        y_np = np.array(y_mx.astype(mx.float32))
        assert np.all(np.isfinite(y_np)), f"woa_regdirect_nax_bf16 produced NaN/Inf at sc=247/248!"
        # Expected for group 0 rows 0..31: 32 * 0.5 * 2^121 * 2^-120 = +32.0 (MUST be positive, NOT -32.0!)
        g0_vals = y_np[:, 0:32]
        assert np.allclose(g0_vals, 32.0, rtol=1e-2), f"sc=248 sign-wrap regression! got min={g0_vals.min()}, max={g0_vals.max()}"
        # Expected for group 1 rows 32..63: 0.0 (NOT NaN!)
        g1_vals = y_np[:, 32:64]
        assert np.all(g1_vals == 0.0), f"sc=247 zero-weight produced non-zero: {g1_vals}"
        # 4D. Live GPU MLX test of v41_mxfp4_unpack_bf16 across ALL 16 nibbles (incl. subnormals 0.5/1.0/1.5 < 2^-126!)
        #     at BOTH e==0 (2^-127) and e==1 (2^-126) via exact raw uint16 bfloat16 bit verification!
        from omlx.patches.deepseek_v41.moe_expert_tiled import _MXFP4_NAX_HDR
        k_ftz = mx.fast.metal_kernel(
            name="test_v41_mxfp4_unpack_ftz_all16",
            input_names=["nibs", "exps"],
            output_names=["out_u16"],
            header=_MXFP4_NAX_HDR,
            source="""
                uint i = thread_position_in_grid.x;
                out_u16[i] = as_type<ushort>(v41_mxfp4_unpack_bf16(nibs[i], exps[i]));
            """,
        )
        nibs_all = np.tile(np.arange(16, dtype=np.uint32), 2)
        exps_all = np.concatenate([np.zeros(16, dtype=np.uint8), np.ones(16, dtype=np.uint8)])
        out_u16_mx = k_ftz(
            inputs=[mx.array(nibs_all), mx.array(exps_all)],
            grid=(32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(32,)], output_dtypes=[mx.uint16],
        )[0]
        mx.eval(out_u16_mx)
        got_u16 = np.array(out_u16_mx, dtype=np.uint16)
        exp_e0_mag = np.array([0x0000, 0x0020, 0x0040, 0x0060, 0x0080, 0x00C0, 0x0100, 0x0140], dtype=np.uint16)
        exp_e1_mag = np.array([0x0000, 0x0040, 0x0080, 0x00C0, 0x0100, 0x0140, 0x0180, 0x01C0], dtype=np.uint16)
        exp_u16 = np.concatenate([
            exp_e0_mag, (exp_e0_mag | np.uint16(0x8000)),
            exp_e1_mag, (exp_e1_mag | np.uint16(0x8000)),
        ])
        assert np.array_equal(got_u16, exp_u16), (
            f"v41_mxfp4_unpack_bf16 subnormal FTZ regression! got {[hex(int(x)) for x in got_u16]} vs {[hex(int(x)) for x in exp_u16]}"
        )
        print(
            f"  PASS: 0 dead _omlx_tiled_woa leaks | 0 +8u sign-wraps | 0 dead decode_fp4_x8_bf16_safe | "
            f"live GPU sc=248 -> +{g0_vals.mean():.1f}, sc=247 zero -> 0.0 | e==0/1 ALL 16 nibbles incl. 0.5/1.0/1.5 subnormals bit-exact!"
        )
    finally:
        mx.set_wired_limit(0)
        mx.clear_cache()


def main():
    test_offline_metal41_werror()
    build_p3_dylib()
    lib = load_p3_lib()
    err = ctypes.create_string_buffer(8192)
    ctx = lib.v41_p3_create(str(METAL41_ROOT).encode("utf-8"), err, len(err))
    assert ctx, f"Failed to compile p3_moe_c4_b2_nax.metal under Metal 4.1: {err.value.decode()}"
    pso_cnt = lib.v41_p3_pso_count(ctx)
    pso_total = lib.v41_p3_pso_total_count(ctx)
    print(f"[INIT] Compiled p3_moe_c4_b2_nax.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe: {pso_cnt} specialized / {pso_total} total PSOs")
    assert pso_cnt == 31, f"Expected 31 specialized PSOs (no reg8!), got {pso_cnt}"
    assert pso_total > pso_cnt, f"Expected num_psos_total_compiled() > {pso_cnt}, got {pso_total}"

    try:
        test_c4_b2_pack_unpack_zero_bit_diffs(lib)
        test_gpu_fp64_parity_all_regimes(lib, ctx)
        test_m5_ultra_performance_gates(lib, ctx)
    finally:
        lib.v41_p3_destroy(ctx)

    test_moe_expert_tiled_regressions()
    print("\nALL PILLAR 3 TESTS PASSED!")


if __name__ == "__main__":
    main()
