# SPDX-License-Identifier: MIT
"""UP2-P8 GPU Verification Suite (FIFO Mac Studio execution ONLY!).

Verifies live on M5 Ultra (Metal 4.1, MTLLanguageVersion4_1 + MTLMathModeSafe):
1. v41_p5_compile_verify compiles all 51 P5 PSOs (incl. dbuf32, postcand_soa_4tg, walkfirst, ovf_indirect).
2. p5_v3_verify_hq_dbuf32_k32 exact parity vs CPU oracle across:
   - L2 (!do_blocks) & L20 (do_blocks + force_latest=0xFF80u)
   - R=6 and R=10 (multi-chunk R_CHUNK <= 8 tiling!)
   - Split-SoA paged pool with hi[4] slab (slab_id=5), active_slots[b], sp_max_batch=32
   - sc_u8 == 0 FTZ-safe FP4x4 decode
   - Ragged seq_offsets/seq_lens + walkfirst fast path
3. p5_v3_walkfirst_reg16k_scalar_noalloca exact parity for vis<=512 (w/ 0x007Fu NaN), vis=4096 (heavy ties),
   vis=16384, and vis>16384 explicit ovf_out=1 + ovf_any=1.
4. p5_v3_verify_postcand_soa_4tg valid Split-SoA blocks + cb=-1 + cb=OOB emitting 0x007Fu.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADER_PATH = str(NATIVE_DIR / "shaders" / "p5_indexer_w0p1v2.metal")
IDX_H = NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.h"
IDX_MM = NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.mm"
ABI_H = NATIVE_DIR / "include" / "v41_metal41_abi.h"

IDX_HEADS = 32
IDX_HEAD_DIM = 128
IDX_ROW_BYTES = 68
IDX_TOPK = 512
CAND_TOPK_BLOCKS = 2048


def _load_p5_lib() -> ctypes.CDLL:
    import subprocess

    cache_dir = Path.home() / ".cache" / "omlx_v41_metal41"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dylib = cache_dir / "libomlx_v41_p5_indexer_up2_p08.dylib"
    needs_build = (not dylib.exists()) or any(
        p.stat().st_mtime > dylib.stat().st_mtime for p in (IDX_MM, IDX_H, ABI_H)
    )
    if needs_build:
        subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fobjc-arc",
                "-O3",
                "-shared",
                "-fPIC",
                f"-I{NATIVE_DIR / 'include'}",
                str(IDX_MM),
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-o",
                str(dylib),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(dylib))
    lib.v41_p5_compile_verify.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p5_compile_verify.restype = ctypes.c_int32
    lib.v41_p5_gpu_verify_dbuf32_soa.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_dbuf32_soa.restype = ctypes.c_int32
    lib.v41_p5_gpu_verify_walkfirst_noalloca.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_walkfirst_noalloca.restype = ctypes.c_int32
    lib.v41_p5_gpu_verify_postcand_soa_4tg.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_postcand_soa_4tg.restype = ctypes.c_int32
    return lib


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def _bf16_ordered_exact_np(bf_u16: np.ndarray) -> np.ndarray:
    bits = bf_u16.astype(np.uint16)
    mag = bits & np.uint16(0x7FFF)
    out = np.where((bits & np.uint16(0x8000)) != 0, (~bits).astype(np.uint16), (bits ^ np.uint16(0x8000)).astype(np.uint16))
    out = np.where(mag == 0, np.uint16(0x8000), out)
    out = np.where(mag > np.uint16(0x7F80), np.uint16(0x007F), out)
    return out.astype(np.uint16)


def _decode_keys_f32(keys_68: np.ndarray) -> np.ndarray:
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    n = keys_68.shape[0]
    fp4 = keys_68[:, :64]
    lo = lut[fp4 & 0xF]
    hi = lut[(fp4 >> 4) & 0xF]
    vals = np.stack([lo, hi], axis=-1).reshape(n, 128)
    sc_u8 = keys_68[:, 64:68].astype(np.uint32)
    sc_bits = np.where(sc_u8 == 0, 0x00400000, sc_u8 << 23).astype(np.uint32)
    sc_f32 = sc_bits.view(np.float32)
    sc_f32 = np.where(sc_u8 == 0xFF, np.nan, sc_f32)
    sc_exp = np.repeat(sc_f32, 32, axis=1)
    return _bf16_u16_to_f32(_f32_to_bf16_u16(vals * sc_exp))


def _score_query_cpu(q_u16: np.ndarray, w_f32: np.ndarray, k_f32: np.ndarray) -> np.ndarray:
    q_f32 = _bf16_u16_to_f32(q_u16)
    dots = np.matmul(q_f32, k_f32.T)  # [32, P]
    dots_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(dots))
    rel = np.where(dots_bf < 0.0, 0.0, dots_bf)
    weighted = _bf16_u16_to_f32(_f32_to_bf16_u16(rel * w_f32[:, None]))
    total = np.sum(weighted, axis=0)
    return _bf16_ordered_exact_np(_f32_to_bf16_u16(total))


def _topk_chron_cpu(scores_u16: np.ndarray, k_val: int = IDX_TOPK) -> np.ndarray:
    vis = len(scores_u16)
    valid = [i for i in range(vis) if int(scores_u16[i]) > 0x007F]
    valid.sort(key=lambda i: (-int(scores_u16[i]), i))
    top = sorted(valid[:k_val])
    lead = k_val - len(top)
    return np.array(([-1] * lead) + top, dtype=np.int32)


def test_p5_all_55_psos_compile_live():
    lib = _load_p5_lib()
    err = ctypes.create_string_buffer(4096)
    cnt = lib.v41_p5_compile_verify(SHADER_PATH.encode(), err, len(err))
    assert cnt >= 55, f"Expected >= 55 PSOs, got {cnt}: {err.value.decode()}"


@pytest.mark.parametrize(
    "layer_idx,R,use_hi_slab,use_wf",
    [(2, 6, 0, 0), (2, 9, 1, 1), (2, 10, 1, 1), (20, 6, 1, 0)],
)
def test_p5_v3_dbuf32_soa_parity(layer_idx: int, R: int, use_hi_slab: int, use_wf: int):
    lib = _load_p5_lib()
    rng = np.random.default_rng(42 + layer_idx + R)
    B = 2
    P_stride = 1024
    total_q = B * R
    q_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(total_q, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32))
    w_f32 = (0.25 + np.abs(rng.normal(0.0, 0.3, size=(total_q, IDX_HEADS)))).astype(np.float32)
    keys = np.zeros((B, P_stride, IDX_ROW_BYTES), dtype=np.uint8)
    keys[:, :, :64] = rng.integers(0, 256, size=(B, P_stride, 64), dtype=np.uint8)
    keys[:, :, 64:68] = rng.integers(123, 128, size=(B, P_stride, 4), dtype=np.uint8)
    # Include sc_u8 == 0 FTZ-hazard rows!
    keys[:, 0:4, 64:68] = 0
    vis = np.array([P_stride - 37 * (q % 5) for q in range(total_q)], dtype=np.int32)
    slots = np.array([3, 17], dtype=np.uint16)

    out_idx = np.full((total_q, IDX_TOPK), -99, dtype=np.int32)
    out_blk = np.full((total_q, CAND_TOPK_BLOCKS), -99, dtype=np.int32)
    ovf = np.full((total_q,), 99, dtype=np.uint32)
    err = ctypes.create_string_buffer(4096)

    rc = lib.v41_p5_gpu_verify_dbuf32_soa(
        SHADER_PATH.encode(),
        q_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        None,
        None,
        slots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        B,
        total_q,
        R,
        R,
        P_stride,
        0 if layer_idx == 2 else 3,
        layer_idx,
        32,
        use_hi_slab,
        use_wf,
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ovf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        err,
        len(err),
    )
    assert rc == 0, err.value.decode()
    if use_wf:
        assert np.all(ovf == 0)

    k_f32_b = [_decode_keys_f32(keys[b]) for b in range(B)]
    for b in range(B):
        for r in range(R):
            qg = b * R + r
            sc = _score_query_cpu(q_u16[qg], w_f32[qg], k_f32_b[b][: int(vis[qg])])
            ref = _topk_chron_cpu(sc)
            assert np.array_equal(out_idx[qg], ref), f"Mismatch at b={b}, r={r}, layer={layer_idx}"


def test_p5_v3_dbuf32_soa_ragged_r9_walkfirst():
    """Tests ragged seq_offsets/seq_lens + R=9 (r_len==1 second chunk, tpg=64!) + walkfirst."""
    lib = _load_p5_lib()
    rng = np.random.default_rng(909)
    B = 2
    seq_lens = np.array([3, 9], dtype=np.uint32)
    seq_offs = np.array([0, 3], dtype=np.uint32)
    R_max = int(seq_lens.max())
    total_q = int(seq_lens.sum())
    P_stride = 1024
    q_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(total_q, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32))
    w_f32 = (0.25 + np.abs(rng.normal(0.0, 0.3, size=(total_q, IDX_HEADS)))).astype(np.float32)
    keys = np.zeros((B, P_stride, IDX_ROW_BYTES), dtype=np.uint8)
    keys[:, :, :64] = rng.integers(0, 256, size=(B, P_stride, 64), dtype=np.uint8)
    keys[:, :, 64:68] = rng.integers(123, 128, size=(B, P_stride, 4), dtype=np.uint8)
    keys[:, 0:4, 64:68] = 0  # FTZ-hazard rows
    vis = np.array([P_stride - 41 * q for q in range(total_q)], dtype=np.int32)
    slots = np.array([5, 29], dtype=np.uint16)

    out_idx = np.full((total_q, IDX_TOPK), -99, dtype=np.int32)
    out_blk = np.full((total_q, CAND_TOPK_BLOCKS), -99, dtype=np.int32)
    ovf = np.full((total_q,), 99, dtype=np.uint32)
    err = ctypes.create_string_buffer(4096)

    rc = lib.v41_p5_gpu_verify_dbuf32_soa(
        SHADER_PATH.encode(),
        q_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        seq_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        seq_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        slots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        B,
        total_q,
        0,
        R_max,
        P_stride,
        0,
        2,
        32,
        1,
        1,
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ovf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        err,
        len(err),
    )
    assert rc == 0, err.value.decode()
    assert np.all(ovf == 0)

    k_f32_b = [_decode_keys_f32(keys[b]) for b in range(B)]
    for b in range(B):
        off = int(seq_offs[b])
        rb = int(seq_lens[b])
        for r in range(rb):
            qg = off + r
            sc = _score_query_cpu(q_u16[qg], w_f32[qg], k_f32_b[b][: int(vis[qg])])
            ref = _topk_chron_cpu(sc)
            assert np.array_equal(out_idx[qg], ref), f"Ragged R=9 mismatch at b={b}, r={r}, qg={qg}"


def test_p5_v3_walkfirst_noalloca_edges():
    lib = _load_p5_lib()
    rng = np.random.default_rng(2026)
    P_stride = 16416
    # Includes vis=200 (lead > 312 -> stresses FIXABLE-3 disjoint [0..lead-1] / [lead..K-1] write!)
    vis = np.array([200, 512, 4096, 16384, 16416], dtype=np.int32)
    scores = rng.choice(np.array([0x007F, 0x8000, 0x9123, 0xB400, 0xC000], dtype=np.uint16), size=(5, P_stride))
    scores[0, 5] = 0x007F
    scores[0, 199] = 0x007F
    scores[1, 10] = 0x007F
    scores[1, 511] = 0x007F
    out_idx = np.full((5, IDX_TOPK), -99, dtype=np.int32)
    ovf = np.zeros((5,), dtype=np.uint32)
    ovf_any = ctypes.c_uint32(0)
    err = ctypes.create_string_buffer(4096)

    rc = lib.v41_p5_gpu_verify_walkfirst_noalloca(
        SHADER_PATH.encode(),
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        5,
        P_stride,
        16384,
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ovf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.byref(ovf_any),
        err,
        len(err),
    )
    assert rc == 0, err.value.decode()
    assert list(ovf) == [0, 0, 0, 0, 1]
    assert ovf_any.value == 1
    for q in range(4):
        ref = _topk_chron_cpu(scores[q, : int(vis[q])])
        assert np.array_equal(out_idx[q], ref), f"walkfirst mismatch at q={q}, vis={vis[q]}"


def test_p5_v3_postcand_soa_4tg_bounds():
    lib = _load_p5_lib()
    rng = np.random.default_rng(77)
    B = 1
    R = 2
    P_max = 1024
    n_blks = 64
    q_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(R, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32))
    w_f32 = np.ones((R, IDX_HEADS), dtype=np.float32)
    keys = np.zeros((B, P_max, IDX_ROW_BYTES), dtype=np.uint8)
    keys[:, :, :64] = rng.integers(0, 256, size=(B, P_max, 64), dtype=np.uint8)
    keys[:, :, 64:68] = 125
    cblks = np.arange(n_blks, dtype=np.int32).reshape(1, n_blks)
    cblks[0, 0] = -1
    cblks[0, 1] = 999999  # OOB block -> must emit 0x007Fu!
    vis = np.array([P_max, P_max], dtype=np.int32)
    out_sc = np.zeros((R, n_blks * 8), dtype=np.uint16)
    out_idx = np.full((R, IDX_TOPK), -99, dtype=np.int32)
    err = ctypes.create_string_buffer(4096)

    rc = lib.v41_p5_gpu_verify_postcand_soa_4tg(
        SHADER_PATH.encode(),
        q_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cblks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B,
        R,
        R,
        n_blks,
        P_max,
        3,
        1,
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        err,
        len(err),
    )
    assert rc == 0, err.value.decode()
    assert np.all(out_sc[:, :16] == 0x007F), "Negative/OOB candidate blocks must emit 0x007Fu!"
    assert np.all(out_idx[:, :16] == -1), "Invalid blocks must sort to leading -1!"
