# SPDX-License-Identifier: MIT
"""UP2-P8 Pure-CPU Unit & Contract Tests (Linux-portable, ZERO GPU execution).

Verifies:
1. Canonical internal Split-SoA 64B+4B layout constants, offsets, and zero SSD format bump.
2. Live wiring across state_pool.mm, exec.mm, p1_barriers_common.metal, p2_decode_attn_bk64.metal,
   p5_indexer_w0p1v2.metal (all 8/8 P5 kernels + 4 new v3 kernels), and indexer_w0p1v2_dispatch.{h,mm}.
3. Exact CPU bit-identity for AoS <-> Split-SoA transpose, FTZ-safe FP4x4 decode across all 256
   E8M0 scales x 16 FP4 nibbles, hybrid Option B/A routing, 1-pass prefix-sum tie-breaking walkfirst
   oracle (including vis <= 512 NaN compaction & vis > 16384 ovf_out), and postcand cblks bounds.
4. Unconditional C++20 static_assert compile check against v41_metal41_abi.h (zero Metal dependency).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE_DIR / "include" / "v41_metal41_abi.h"
STATE_POOL_MM = NATIVE_DIR / "statepool" / "state_pool.mm"
DECODE_DISPATCH_H = NATIVE_DIR / "statepool" / "decode_attn_dispatch.h"
P1_METAL = NATIVE_DIR / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_DIR / "shaders" / "p2_decode_attn_bk64.metal"
P5_METAL = NATIVE_DIR / "shaders" / "p5_indexer_w0p1v2.metal"
IDX_H = NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.h"
IDX_MM = NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.mm"
EXEC_MM = NATIVE_DIR / "runtime" / "v41_integrated_model_exec.mm"
FWD_IMPL_H = NATIVE_DIR / "runtime" / "v41_integrated_forward_impl.h"
FWD_MM = NATIVE_DIR / "runtime" / "v41_integrated_forward.mm"
SSD_CACHE_PY = REPO_ROOT / "omlx" / "cache" / "paged_ssd_cache.py"

PAGE_ROWS = 128
FP4_BYTES = 64
SCALE_BYTES = 4
ROW_BYTES = 68
SOA_FP4_OFF = 0
SOA_SCALE_OFF = PAGE_ROWS * FP4_BYTES  # 8192
PAGE_BYTES = PAGE_ROWS * ROW_BYTES  # 8704
WALKFIRST_MAX_VIS = 16384
HYBRID_STREAM_MIN_CTX = 262144
VERIFY_SCORES_MAX_BYTES = 128 * 1024 * 1024
IDX_TOPK = 512


def _fp4_e2m1_to_f32(nib: int) -> float:
    sign = -1.0 if (nib & 8) else 1.0
    mag = nib & 7
    table = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    return sign * table[mag]


def _e8m0_to_f32(sc_u8: int) -> float:
    if sc_u8 == 0xFF:
        return math.nan
    if sc_u8 == 0:
        return struct.unpack("<f", struct.pack("<I", 0x00400000))[0]
    return struct.unpack("<f", struct.pack("<I", sc_u8 << 23))[0]


def _to_f32(x: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _ftz_safe_fp4_scaled(nib: int, sc_u8: int) -> float:
    f = _fp4_e2m1_to_f32(nib)
    if sc_u8 <= 240:
        # Normal FP32 2^(sc_u8 - 113): sc_u8 == 0 -> 0x07000000 (2^-113), never flushed under FTZ!
        sc_fused = struct.unpack("<f", struct.pack("<I", (sc_u8 + 14) << 23))[0]
        return _to_f32(f * sc_fused)
    return _to_f32(_to_f32(f * 16384.0) * _e8m0_to_f32(sc_u8))


def _pack_page_aos_to_soa(aos_rows: bytes, n_rows: int) -> bytearray:
    page = bytearray(PAGE_BYTES)
    for r in range(n_rows):
        row = aos_rows[r * ROW_BYTES : (r + 1) * ROW_BYTES]
        page[SOA_FP4_OFF + r * FP4_BYTES : SOA_FP4_OFF + (r + 1) * FP4_BYTES] = row[:FP4_BYTES]
        page[SOA_SCALE_OFF + r * SCALE_BYTES : SOA_SCALE_OFF + (r + 1) * SCALE_BYTES] = row[FP4_BYTES:]
    return page


def _unpack_row_soa_to_aos(page: bytes | bytearray, row_idx: int) -> bytes:
    fp4 = bytes(page[SOA_FP4_OFF + row_idx * FP4_BYTES : SOA_FP4_OFF + (row_idx + 1) * FP4_BYTES])
    sc = bytes(page[SOA_SCALE_OFF + row_idx * SCALE_BYTES : SOA_SCALE_OFF + (row_idx + 1) * SCALE_BYTES])
    return fp4 + sc


def _select_hybrid_policy(total_q: int, p_stride: int, r_max: int, do_blocks: bool = False) -> str:
    scores_bytes = total_q * p_stride * 2
    if p_stride >= HYBRID_STREAM_MIN_CTX or scores_bytes > VERIFY_SCORES_MAX_BYTES:
        return "option_a_streaming"
    if (not do_blocks) and r_max >= 2 and p_stride <= WALKFIRST_MAX_VIS:
        return "option_b_walkfirst"
    return "option_b_chunked"


def _walkfirst_model_exact(scores_u16: list[int], vis: int, k_val: int = IDX_TOPK, cap: int = WALKFIRST_MAX_VIS):
    """Exact algorithmic mirror of p5_v3_walkfirst_reg16k_scalar_noalloca."""
    if vis <= k_val:
        valid = [i for i in range(max(vis, 0)) if scores_u16[i] > 0x007F]
        lead = k_val - len(valid)
        return ([-1] * lead) + valid, 0
    if vis > cap:
        return None, 1

    # 8-shard hi-8 histogram
    hist = [[0] * 256 for _ in range(8)]
    for tid in range(512):
        shard = tid & 7
        base = tid * 32
        for j in range(32):
            idx = base + j
            if idx < vis:
                hist[shard][scores_u16[idx] >> 8] += 1
    tot_hi = [sum(hist[s][b] for s in range(8)) for b in range(256)]
    acc = 0
    th = 0
    rem = k_val
    for b in range(255, -1, -1):
        if acc + tot_hi[b] >= k_val:
            th = b
            rem = k_val - acc
            break
        acc += tot_hi[b]

    # 8-shard lo-8 histogram
    hist_lo = [[0] * 256 for _ in range(8)]
    for tid in range(512):
        shard = tid & 7
        base = tid * 32
        for j in range(32):
            idx = base + j
            if idx < vis and (scores_u16[idx] >> 8) == th:
                hist_lo[shard][scores_u16[idx] & 0xFF] += 1
    tot_lo = [sum(hist_lo[s][b] for s in range(8)) for b in range(256)]
    acc = 0
    tl = 0
    for b in range(255, -1, -1):
        if acc + tot_lo[b] >= rem:
            tl = b
            break
        acc += tot_lo[b]

    tau = (th << 8) | tl
    out = [-1] * k_val
    emit_cnt = 0
    for idx in range(vis):
        k = scores_u16[idx]
        if k > tau and k > 0x007F:
            if emit_cnt < k_val:
                out[emit_cnt] = idx
            emit_cnt += 1

    # 1-pass prefix-sum tie emit (contiguous [tid*32 .. tid*32+31])
    if tau > 0x007F and emit_cnt < k_val:
        eq_counts = [
            sum(1 for j in range(32) if (tid * 32 + j) < vis and scores_u16[tid * 32 + j] == tau)
            for tid in range(512)
        ]
        run = emit_cnt
        for tid in range(512):
            dst = run
            run += eq_counts[tid]
            if eq_counts[tid] > 0 and dst < k_val:
                base = tid * 32
                for j in range(32):
                    idx = base + j
                    if idx < vis and scores_u16[idx] == tau:
                        if dst < k_val:
                            out[dst] = idx
                        dst += 1

    out.sort()
    return out, 0


def test_abi_constants_and_zero_ssd_format_bump():
    abi = ABI_H.read_text()
    for token in (
        "kIdxFp4Bytes              = 64u;",
        "kIdxScaleBytes            = 4u;",
        "kIdxSoaFp4Off             = 0u;",
        "kIdxSoaScaleOff           = kPageRows * kIdxFp4Bytes;",
        "kIdxPageBytes             = kPageRows * kIdxRowBytes;",
        "kIdxMaxSlabs              = 8u;",
        "kP5WalkfirstMaxVis        = 16384u;",
        "kP5HybridChunkMaxCtx      = 131072u;",
        "kP5HybridStreamMinCtx     = 262144u;",
        "v41_idx_pack_rows_aos_to_soa",
        "v41_idx_unpack_row_soa_to_aos",
    ):
        assert token in abi, f"Missing ABI contract token: {token}"

    # ZERO SSD format bump!
    if SSD_CACHE_PY.exists():
        ssd_txt = SSD_CACHE_PY.read_text()
        assert '_CACHE_FORMAT_VERSION = "3"' in ssd_txt or "'3'" in ssd_txt


def test_split_soa_all_sites_wired():
    sp = STATE_POOL_MM.read_text()
    assert "kIdxSoaFp4Off" in sp and "kIdxSoaScaleOff" in sp
    assert "kIdxFp4Bytes" in sp and "kIdxScaleBytes" in sp

    ex = EXEC_MM.read_text()
    assert "v41_idx_unpack_row_soa_to_aos" in ex
    assert "v41_idx_pack_rows_aos_to_soa" in ex
    assert ex.count("idx_page_slab_ptrs_hi[i]") >= 3
    assert ex.count("ap3.max_batch = sp_abi.max_batch;") >= 3
    assert "encode_verify_indexer_dbuf32" in ex
    assert "encode_verify_postcand_soa_4tg" in ex
    assert "P5HybridMode::kOptionAStreaming" in ex
    assert "P5HybridMode::kOptionBWalkfirst" in ex
    assert "ring.push_raw(&zero_ovf_any, 4u, 16u)" in ex

    p1 = P1_METAL.read_text()
    assert "max_slabs = (a.row_bytes == kIdxRowBytes) ? kIdxMaxSlabs : 16u;" in p1
    assert "sp->max_batch" in p1
    assert "kIdxSoaFp4Off" in p1 and "kIdxSoaScaleOff" in p1
    assert "p1_p5_fp4x4_scaled_ftz_safe" in p1
    assert "p1_score_idx_key_soa" in p1

    p2 = P2_METAL.read_text()
    assert "max_slabs = (a.row_bytes == kIdxRowBytes) ? kIdxMaxSlabs : 16u;" in p2
    assert "sp->max_batch" in p2
    assert p2.count("kIdxSoaScaleOff") >= 2
    assert "kIdxMaxSlabs" in p2

    dec_h = DECODE_DISPATCH_H.read_text()
    assert "uint32_t max_batch;" in dec_h
    assert "sizeof(V41PageAppendArgs) == 256" in dec_h

    fwd_h = FWD_IMPL_H.read_text()
    assert "uint32_t max_batch;" in fwd_h

    fwd_mm = FWD_MM.read_text()
    assert "Linear non-paged AoS layout" in fwd_mm

    idx_mm = IDX_MM.read_text()
    assert idx_mm.count("v41_idx_pack_rows_aos_to_soa") >= 5
    for kernel in (
        "p5_v3_verify_hq_dbuf32_k32",
        "p5_v3_verify_postcand_soa_4tg",
        "p5_v3_walkfirst_reg16k_scalar_noalloca",
        "p5_write_ovf_indirect_args",
    ):
        assert kernel in idx_mm, f"Dispatcher missing PSO wiring for {kernel}"


def test_p5_metal_contracts_and_no_old_ftz_helper():
    p5 = P5_METAL.read_text()
    # Zero remaining calls to non-FTZ-safe p5_fp4x4_scaled(
    assert not re.search(r"\bp5_fp4x4_scaled\(", p5), "Non-FTZ-safe p5_fp4x4_scaled must be replaced!"
    # Zero remaining calls to old single-pointer p5_key_ptr(
    assert not re.search(r"\bp5_key_ptr\(", p5), "Old single-pointer p5_key_ptr must be replaced by p5_key_ptrs!"
    # R==1 DEC_K32 has 0 B key TGMem (only hist[8][256] = 8192 B)
    assert "sizeof(tg) == (DEC_K32 ? 8192u : 12800u)" in p5
    # R>=2 crown jewel P5V3DbufTg exact 16,384 B
    assert "sizeof(P5V3DbufTg) == 16384u" in p5
    # Explicit scalar walkfirst p0..p15 & 8-shard hist[8][256]
    assert "uint32_t p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15;" in p5
    assert "threadgroup atomic_uint hist[8][256];" in p5
    assert "simd_vote::vote_t(simd_ballot(is_valid))" in p5
    assert "ovf_out[q_row] = 1u;" in p5
    # Ensure RT1's broken 8x-decode shader is NOT present
    assert "rt1_p5_verify_hq_soa_shuffle_k32" not in p5


def test_autofix_regressions_v3_audit():
    p5 = P5_METAL.read_text()
    idx_h = (NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.h").read_text()
    idx_mm = IDX_MM.read_text()
    ex = EXEC_MM.read_text()

    # FIXABLE-1: Device barrier between ind1 and ind2 p5_write_ovf_indirect_args dispatches
    ind1_pos = idx_mm.index("ind1_off")
    pass3_pos = idx_mm.index("pso_write_ovf_indirect_", ind1_pos)
    ind2_dispatch = idx_mm.index("ind2_off", pass3_pos)
    between = idx_mm[pass3_pos:ind2_dispatch]
    assert "barrierAfterEncoderStages:MTLStageDispatch" in between
    assert "MTL4VisibilityOptionDevice" in between

    # FIXABLE-2: p5_v3_verify_hq_dbuf32_k32 binds actual tpg [[threads_per_threadgroup]]
    fn_start = p5.index("kernel void p5_v3_verify_hq_dbuf32_k32(")
    fn_body = p5[fn_start : fn_start + 1800]
    assert "[[threads_per_threadgroup]]" in fn_body
    assert "max(prm.r_chunk_len, 1u) * 32u" not in fn_body

    # FIXABLE-3: Disjoint writes in walkfirst vis <= K path (zero cross-SG race when lead > 0)
    wf_start = p5.index("kernel void p5_v3_walkfirst_reg16k_scalar_noalloca(")
    wf_end = p5.index("kernel void p5_write_ovf_indirect_args(")
    wf_body = p5[wf_start:wf_end]
    assert "if (tid < lead)" in wf_body
    assert "\n        out_tk[tid] = -1;\n" not in wf_body

    # FIXABLE-4: Option A transactional_verify honors vis_per_req_addr across Pass 1A, 1B, and 2
    assert "pso_p2_stream_vis_[2][2][2]" in idx_h
    assert "uint64_t vis_per_req_addr;" in idx_h
    assert "psa.vis_per_req_addr = vis_q_gpu;" in ex
    p1_tau_start = p5.index("kernel void p5_prefill_pass1_tau(")
    p1_tau_body = p5[p1_tau_start : p1_tau_start + 3000]
    assert p1_tau_body.index("(prm.flags & 4u) != 0u") < p1_tau_body.index("} else if ((prm.flags & 2u) != 0u")
    enc_src_start = idx_mm.index("void Metal41P5IndexerDispatcher::encode_prefill_source(")
    enc_src_end = idx_mm.index("void Metal41P5IndexerDispatcher::encode_decode(")
    enc_src = idx_mm[enc_src_start:enc_src_end]
    assert "const bool has_vis = (a.vis_per_req_addr != 0ULL);" in enc_src
    assert enc_src.count("setAddress:vis_safe_addr") == 4
    assert "has_vis ? pso_p2_stream_vis_[db][pg][ms] : pso_p2_stream_[db][pg][ms]" in enc_src

    # SENSIBLE_DEVIATION-1: postcand grid (n_tgs_q, R_max, B) with GPU param struct ABI unchanged (48 B)
    pc_start = p5.index("kernel void p5_v3_verify_postcand_soa_4tg(")
    pc_body = p5[pc_start : pc_start + 1800]
    assert "const uint q_loc      = tgid.y;" in pc_body
    assert "if (q_loc >= R_b) return;" in pc_body
    assert "const uint q_glob        = seq_off + q_loc;" in pc_body
    assert "vpca.R_max = verify_R_max;" in ex
    assert "MTLSizeMake(n_tgs_q, r_grid, a.B)" in idx_mm
    pc_params_start = idx_h.index("struct alignas(16) P5V3PostCandSoa4tgParams {")
    pc_params_end = idx_h.index("static_assert(sizeof(P5V3PostCandSoa4tgParams) == 48", pc_params_start)
    assert "R_max" not in idx_h[pc_params_start:pc_params_end]
    pv_params_start = idx_h.index("struct alignas(16) P5VerifyPostCandParams {")
    pv_params_end = idx_h.index("static_assert(sizeof(P5VerifyPostCandParams) == 48", pv_params_start)
    assert "R_max" not in idx_h[pv_params_start:pv_params_end]


def test_split_soa_roundtrip_and_cow_partial_copy():
    rng = random.Random(20261225)
    aos = bytes(rng.randrange(256) for _ in range(PAGE_ROWS * ROW_BYTES))
    soa = _pack_page_aos_to_soa(aos, PAGE_ROWS)
    assert len(soa) == PAGE_BYTES
    for r in range(PAGE_ROWS):
        assert _unpack_row_soa_to_aos(soa, r) == aos[r * ROW_BYTES : (r + 1) * ROW_BYTES]

    # Simulate state_pool.mm COW partial dual-copy of `valid_rows=37`
    valid_rows = 37
    dst = bytearray(PAGE_BYTES)
    dst[SOA_FP4_OFF : SOA_FP4_OFF + valid_rows * FP4_BYTES] = soa[SOA_FP4_OFF : SOA_FP4_OFF + valid_rows * FP4_BYTES]
    dst[SOA_SCALE_OFF : SOA_SCALE_OFF + valid_rows * SCALE_BYTES] = soa[SOA_SCALE_OFF : SOA_SCALE_OFF + valid_rows * SCALE_BYTES]
    for r in range(valid_rows):
        assert _unpack_row_soa_to_aos(dst, r) == aos[r * ROW_BYTES : (r + 1) * ROW_BYTES]
    assert all(b == 0 for b in dst[SOA_FP4_OFF + valid_rows * FP4_BYTES : SOA_SCALE_OFF])
    assert all(b == 0 for b in dst[SOA_SCALE_OFF + valid_rows * SCALE_BYTES : PAGE_BYTES])


def test_ftz_safe_fp4_decode_all_4096_pairs():
    for sc_u8 in range(256):
        sc_ref = _e8m0_to_f32(sc_u8)
        for nib in range(16):
            f_ref = _fp4_e2m1_to_f32(nib)
            got = _ftz_safe_fp4_scaled(nib, sc_u8)
            exp = _to_f32(_to_f32(f_ref * 16384.0) * sc_ref)
            if sc_u8 == 0xFF:
                assert math.isnan(got)
            elif math.isnan(exp):
                assert math.isnan(got)
            elif math.isinf(exp):
                assert math.isinf(got) and (math.copysign(1.0, got) == math.copysign(1.0, exp))
            else:
                # Exact IEEE-754 bit equality (2^14 * 2^(sc-127) = 2^(sc-113) is exact power-of-2 scale!)
                assert struct.pack("<f", got) == struct.pack("<f", exp), (
                    f"Mismatch at sc_u8={sc_u8}, nib={nib}: got={got!r}, exp={exp!r}"
                )
            if sc_u8 == 0 and (nib & 7) != 0:
                # Ensure result is strictly normal FP32 (>= 2^-126), never flushed under GPU FTZ!
                assert abs(got) >= math.ldexp(1.0, -126)


def test_hybrid_policy_routing():
    assert _select_hybrid_policy(32 * 6, 4096, 6, do_blocks=False) == "option_b_walkfirst"
    assert _select_hybrid_policy(32 * 6, 16384, 6, do_blocks=False) == "option_b_walkfirst"
    assert _select_hybrid_policy(32 * 6, 16384, 6, do_blocks=True) == "option_b_chunked"
    assert _select_hybrid_policy(32 * 6, 65536, 6, do_blocks=False) == "option_b_chunked"
    assert _select_hybrid_policy(32 * 6, 131072, 6, do_blocks=False) == "option_b_chunked"
    # Exceeds 128 MiB scores_u16 (1024 * 131072 * 2 = 256 MiB) -> Option A streaming!
    assert _select_hybrid_policy(1024, 131072, 8, do_blocks=False) == "option_a_streaming"
    # ctx >= 256K..1M -> Option A streaming!
    assert _select_hybrid_policy(32 * 6, 262144, 6, do_blocks=False) == "option_a_streaming"
    assert _select_hybrid_policy(32 * 8, 1048576, 8, do_blocks=True) == "option_a_streaming"
    # R == 1 does not trigger R>=2 walkfirst verify path
    assert _select_hybrid_policy(32, 8192, 1, do_blocks=False) == "option_b_chunked"


@pytest.mark.parametrize("vis", [0, 17, 512, 1024, 4096, 16384])
def test_walkfirst_exact_tie_and_nan_parity(vis: int):
    rng = random.Random(1000 + vis)
    scores = [rng.choice([0x007F, 0x8000, 0x9123, 0x9123, 0xB400, 0xB400, 0xC000]) for _ in range(max(vis, 1))]
    if vis == 512:
        scores[0] = 0x007F
        scores[200] = 0x007F
        scores[511] = 0x007F
    got, ovf = _walkfirst_model_exact(scores, vis)
    assert ovf == 0
    valid = [(scores[i], i) for i in range(vis) if scores[i] > 0x007F]
    valid.sort(key=lambda t: (-t[0], t[1]))
    top = sorted(idx for _, idx in valid[:IDX_TOPK])
    exp = ([-1] * (IDX_TOPK - len(top))) + top
    assert got == exp


def test_walkfirst_overflow_flag():
    scores = [0x9000] * 16385
    got, ovf = _walkfirst_model_exact(scores, 16385)
    assert got is None and ovf == 1


def test_host_cpp20_abi_static_asserts():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ on PATH for ABI static_assert check"
    code = r"""
#include "v41_metal41_abi.h"
#include <cassert>
static_assert(kIdxFp4Bytes == 64u);
static_assert(kIdxScaleBytes == 4u);
static_assert(kIdxSoaFp4Off == 0u);
static_assert(kIdxSoaScaleOff == 8192u);
static_assert(kIdxPageBytes == 8704u);
static_assert(kIdxMaxSlabs == 8u);
static_assert(kP5WalkfirstMaxVis == 16384u);
static_assert(kP5HybridChunkMaxCtx == 131072u);
static_assert(kP5HybridStreamMinCtx == 262144u);
int main() {
    uint8_t aos[kPageRows * kIdxRowBytes];
    uint8_t soa[kIdxPageBytes] = {};
    for (uint32_t i = 0; i < sizeof(aos); ++i) aos[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    v41_idx_pack_rows_aos_to_soa(soa, 0u, aos, kPageRows);
    for (uint32_t r = 0; r < kPageRows; ++r) {
        uint8_t out[kIdxRowBytes];
        v41_idx_unpack_row_soa_to_aos(out, soa, r);
        for (uint32_t j = 0; j < kIdxRowBytes; ++j) {
            assert(out[j] == aos[r * kIdxRowBytes + j]);
        }
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "check_abi.cpp"
        exe = Path(td) / "check_abi"
        src.write_text(code)
        subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_DIR / 'include'}", str(src), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)
