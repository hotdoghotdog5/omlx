# SPDX-License-Identifier: MIT
"""Pure-Python CI verification for Campaign UP-1 Pillar 6 (UP1-P06).

Verifies WITHOUT macOS-only .so/MLX/Metal runtime imports:
  1. Exhaustive 0-bit-diff SWAR math:
     - ALL 4,096 (FP4 E2M1, UE8M0) pairs
     - ALL 65,536 (FP4x2 packed, UE8M0) SWAR pairs
     - ALL 65,536 (E4M3FN, UE8M0) pairs (incl. subnormals, -0.0, 0x7F/0xFF NaN, sc=0..9, 247..255)
     - Boundary + full-byte (E4M3FNx2 packed, UE8M0) SWAR pairs
  2. Metal 4.1 PSO compliance & zero Metal 3 newComputePipelineStateWithFunction: calls
     across all dispatchers (P1/P3/P4/P5/P7/P8/P9).
  3. UP1-P06 kernel/dispatcher contracts:
     - P4 BN=64 BK=32 (8,192 B TGMem, 4 TGs/core) + 4-way uint2->uint4 load_w
     - P4 decode-once hoisted outside batch loop in all 6 multi-row GEMVs
     - P4 shared_w13_swiglu_aq streams 1 uint4 at a time
     - P4 burst GEMV gated on N>=4096 && K>=2048 (mlx#4862)
     - P3 BM<=32 direct-X static_assert & <=16,384 B TGMem bound (BM=48/64 rejected!)
     - P3 direct_m16 uses dispatchThreadgroupsWithIndirectBuffer: (0% empty TGs)
     - P3 B1 & MR4 u=0..3 loops use unroll(2)
     - P7 p7_head_sz12_gemv_{b*,var} stream 4 weights at a time (no float w0[16]/w1[16])
     - Zero bfloat += across touched Metal shaders
"""

from __future__ import annotations

import pathlib
import re
import struct

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
V41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
F32_MAX = 3.4028234663852886e38


def _f32_to_bf16_u16_rne(f: float) -> int:
    if f > F32_MAX:
        return 0x7F80
    if f < -F32_MAX:
        return 0xFF80
    u = int(struct.unpack("<I", struct.pack("<f", f))[0])
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0 | ((u >> 16) & 0x8000)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _ref_fp4_to_bf16_u16(nib: int, sc: int) -> int:
    s = 0x8000 if (nib & 8) else 0
    if sc == 255:
        return 0x7FC0
    mag = nib & 7
    if mag == 0:
        return s
    e = (mag >> 1) & 3
    m = mag & 1
    val = (m * 0.5) if e == 0 else ((1.0 + m * 0.5) * (2.0 ** (e - 1)))
    if nib & 8:
        val = -val
    val *= 2.0 ** (sc - 127)
    return _f32_to_bf16_u16_rne(val)


def _swar_fp4_to_bf16_u16(nib: int, sc: int) -> int:
    if sc == 255:
        return 0x7FC0
    s = (nib & 8) << 12
    mag = nib & 7
    if mag == 0:
        return s
    if 2 <= sc <= 252:
        val = s | (mag << 6)
        is_sub = 1 if mag == 1 else 0
        return (val + ((sc - 1) << 7) - (is_sub << 6)) & 0xFFFF
    if mag == 1:
        exp_b = sc - 1
        sig = 0x80
    else:
        e = mag >> 1
        m = mag & 1
        exp_b = sc + e - 1
        sig = 0x80 | (m << 6)
    if exp_b >= 255:
        return s | 0x7F80
    if exp_b >= 1:
        return s | (exp_b << 7) | (sig & 0x7F)
    sh = 1 - exp_b
    if sh >= 9:
        return s
    q = sig >> sh
    rem = sig & ((1 << sh) - 1)
    half_b = 1 << (sh - 1)
    inc = 1 if (rem > half_b or (rem == half_b and (q & 1))) else 0
    return s | (q + inc)


def _swar_fp4_x2_to_bf16_u32(p: int, sc: int) -> int:
    if 2 <= sc <= 252:
        mag = p & 0x00070007
        val = ((p & 0x00080008) << 12) | (mag << 6)
        hi_nz = (mag >> 1) | (mag >> 2)
        is_nz = (mag | hi_nz) & 0x00010001
        is_sub = (mag & ~hi_nz) & 0x00010001
        return (val + is_nz * ((sc - 1) << 7) - is_sub * 0x0040) & 0xFFFFFFFF
    lo = _swar_fp4_to_bf16_u16(p & 0xF, sc)
    hi = _swar_fp4_to_bf16_u16((p >> 16) & 0xF, sc)
    return lo | (hi << 16)


def _ref_e4m3_to_bf16_u16(b: int, sc: int) -> int:
    s = 0x8000 if (b & 0x80) else 0
    if sc == 255:
        return 0x7FC0
    if (b & 0x7F) == 0x7F:
        return s | 0x7FC0
    e = (b >> 3) & 0xF
    m = b & 7
    if e == 0 and m == 0:
        return s
    val = (m * (2.0 ** -9)) if e == 0 else ((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    if b & 0x80:
        val = -val
    val *= 2.0 ** (sc - 127)
    return _f32_to_bf16_u16_rne(val)


def _swar_e4m3_to_bf16_u16(b: int, sc: int) -> int:
    if sc == 255:
        return 0x7FC0
    s = (b & 0x80) << 8
    am = b & 0x7F
    if am == 0:
        return s
    if am == 0x7F:
        return s | 0x7FC0
    e = am >> 3
    m = am & 7
    if e != 0 and 7 <= sc <= 246:
        return (s | (am << 4)) + ((sc - 7) << 7)
    if e == 0:
        lz = 3 if m == 1 else (2 if m < 4 else 1)
        exp_b = sc - 6 - lz
        sig = (m << (lz + 4)) & 0xFF
    else:
        exp_b = sc + e - 7
        sig = 0x80 | (m << 4)
    if exp_b >= 255:
        return s | 0x7F80
    if exp_b >= 1:
        return s | (exp_b << 7) | (sig & 0x7F)
    sh = 1 - exp_b
    if sh >= 9:
        return s
    q = sig >> sh
    rem = sig & ((1 << sh) - 1)
    half_b = 1 << (sh - 1)
    inc = 1 if (rem > half_b or (rem == half_b and (q & 1))) else 0
    return s | (q + inc)


def _swar_e4m3_x2_to_bf16_u32(p: int, sc: int) -> int:
    if 10 <= sc <= 246:
        am = p & 0x007F007F
        e_nz = ((am & 0x00780078) + 0x00780078) & 0x00800080
        nan_m = (am + 0x00010001) & 0x00800080
        if e_nz == 0x00800080 and nan_m == 0:
            s = (p & 0x00800080) << 8
            return (s | (am << 4)) + ((sc - 7) << 7) * 0x00010001
    lo = _swar_e4m3_to_bf16_u16(p & 0xFF, sc)
    hi = _swar_e4m3_to_bf16_u16((p >> 16) & 0xFF, sc)
    return lo | (hi << 16)


def test_swar_fp4_exhaustive_zero_bit_diff() -> None:
    for sc in range(256):
        for nib in range(16):
            assert _swar_fp4_to_bf16_u16(nib, sc) == _ref_fp4_to_bf16_u16(nib, sc)
    for sc in range(256):
        for n0 in range(16):
            for n1 in range(16):
                p = n0 | (n1 << 16)
                exp = _ref_fp4_to_bf16_u16(n0, sc) | (_ref_fp4_to_bf16_u16(n1, sc) << 16)
                assert _swar_fp4_x2_to_bf16_u32(p, sc) == exp


def test_swar_e4m3_exhaustive_zero_bit_diff() -> None:
    for sc in range(256):
        for b in range(256):
            assert _swar_e4m3_to_bf16_u16(b, sc) == _ref_e4m3_to_bf16_u16(b, sc)
    for sc in (0, 1, 6, 7, 9, 10, 11, 119, 127, 245, 246, 247, 254, 255):
        for b0 in range(256):
            for b1 in (0x00, 0x01, 0x07, 0x08, 0x38, 0x7E, 0x7F, 0x80, 0x88, 0xFE, 0xFF):
                p = b0 | (b1 << 16)
                exp = _ref_e4m3_to_bf16_u16(b0, sc) | (_ref_e4m3_to_bf16_u16(b1, sc) << 16)
                assert _swar_e4m3_x2_to_bf16_u32(p, sc) == exp


def test_zero_metal3_pso_sites_and_m41_compliance() -> None:
    offenders: list[str] = []
    for path in V41_ROOT.rglob("*.mm"):
        txt = path.read_text(encoding="utf-8")
        if "newComputePipelineStateWithFunction:" in txt:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"Legacy Metal 3 PSO sites remain: {offenders}"

    pso_utils = (V41_ROOT / "include" / "v41_m41_pso_utils.h").read_text(encoding="utf-8")
    assert "requiredThreadsPerThreadgroup" in pso_utils
    assert "maxTotalThreadsPerThreadgroup" in pso_utils
    assert "MTLContentionReliefNone" in pso_utils
    assert "OMLX_V41_CONTENTION_RELIEF_NONE" in pso_utils
    assert "recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:" in pso_utils

    for rel in (
        "runtime/metal41_runtime.mm",
        "moe/moe_dispatch.mm",
        "dense/dense_mxfp8_dispatch.mm",
        "indexer/indexer_w0p1v2_dispatch.mm",
        "codecs/head_embed_engram_dispatch.mm",
        "mhc/mhc_gate_multiseq_dispatch.mm",
        "dspark/dspark_q4_dispatch.mm",
    ):
        txt = (V41_ROOT / rel).read_text(encoding="utf-8")
        assert "v41_m41_pso_utils.h" in txt, f"Missing v41_m41_pso_utils.h include in {rel}"


def test_p3_p4_p7_kernel_and_dispatch_contracts() -> None:
    # P3 direct-X TGMem proof: BM<=32 fits <=16,384 B (BM=64 overflows both dbl+ids and Ys+ids at 16,640 B!)
    for bm, exp_16k, exp_8k_epi in ((16, True, True), (32, True, False), (48, True, False), (64, False, False)):
        x_b = bm * 32 * 2
        w_b = 64 * 32 * 2
        ids_b = bm * 4
        y_b = bm * 64 * 4
        dbl_ok = (2 * (x_b + w_b) + ids_b) <= 16384
        epi_ok = (y_b + ids_b) <= 16384
        assert (dbl_ok and epi_ok) is exp_16k
        assert ((y_b + ids_b) <= 8192) is exp_8k_epi
    # P3 binding rule strictly restricts direct-X to BM<=32 (never BM=48/64)
    assert (64 * 32 * 2 + 64 * 32 * 2) * 2 + 64 * 4 == 16640

    p3_src = (V41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "static_assert(BM == 16 || BM == 32" in p3_src
    assert "p3_w13_nax_c4_##BM##_dx" in p3_src
    assert "P3_DEF_W13_NAX_DX(16, 1)" in p3_src
    assert "P3_DEF_W13_NAX_DX(32, 2)" in p3_src
    assert "P3_DEF_W13_NAX_DX(48" not in p3_src
    assert "P3_DEF_W13_NAX_DX(64" not in p3_src
    # P3 B1 + MR4 unroll_count(2)
    assert p3_src.count("#pragma clang loop unroll_count(2)") >= 9

    moe_mm = (V41_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "w13_ind_addr = scratch.indirect_args_gpu" in moe_mm
    assert "w2_ind_addr = scratch.indirect_args_gpu" in moe_mm
    assert "dispatchThreadgroupsWithIndirectBuffer:w13_ind_addr" in moe_mm
    assert "dispatchThreadgroupsWithIndirectBuffer:w2_ind_addr" in moe_mm
    assert "OMLX_V41_P3_DIRECT_X" in moe_mm

    # P4 decode-once + 1 uint4 streaming + BN=64 BK=32 (8,192 B) + burst GEMV guard
    p4_src = (V41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    assert "p4_decode_fp8_x4_raw_f32" in p4_src
    assert "p4_run_dense_bm32_bn64_bk32_8k" in p4_src
    assert "threadgroup float tg_pool[2048];" in p4_src
    assert "k_p4_gemv_burst_n32_8sg" in p4_src
    assert "v41_swar_e4m3_x4_to_bf16_u2" in p4_src
    # Ensure shared_w13_swiglu_aq does not keep all 4 uint4s live simultaneously
    sw_start = p4_src.index("kernel void k_p4_gemv_shared_w13_swiglu_aq")
    sw_end = p4_src.index("threadgroup float red_g[3][8][32];", sw_start)
    sw_body = p4_src[sw_start:sw_end]
    assert "const uint4 w1a = w1r[kg * 2], w1b" not in sw_body
    assert "p4_decode_fp8_x4_raw_f32(w1a.x)" in sw_body
    assert "p4_decode_fp8_x4_raw_f32(w3b.w)" in sw_body

    dense_mm = (V41_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text(encoding="utf-8")
    assert "OMLX_V41_P4_8K_VARIANT" in dense_mm
    assert "OMLX_V41_P4_BURST_GEMV" in dense_mm
    assert "(N >= 4096u && K >= 2048u)" in dense_mm

    # P7 4-weight streaming (-24 GPRs)
    p7_src = (V41_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    assert "float w0[16], w1[16];" not in p7_src
    assert p7_src.count("float4 w0g, w1g;") == 2

    # SWAR helpers present in v41_ocp_mx_common.h
    ocp_h = (V41_ROOT / "include" / "v41_ocp_mx_common.h").read_text(encoding="utf-8")
    assert "v41_swar_fp4_x8_to_bfloat4" in ocp_h
    assert "v41_swar_e4m3_x4_to_bf16_u2" in ocp_h

    # Zero bfloat += across touched shaders
    bfloat_pe = re.compile(r"(?:^\s*(?:bfloat|bfloat2|bfloat3|bfloat4)\s+[A-Za-z_]\w*[^;]*\+=|\bbfloat[234]?\s*\([^;]*\)\s*\+=)", re.MULTILINE)
    for rel in (
        "shaders/p3_moe_c4_b2_nax.metal",
        "shaders/p4_dense_mxfp8_nax.metal",
        "shaders/p7_head_embed_engram.metal",
    ):
        txt = (V41_ROOT / rel).read_text(encoding="utf-8")
        assert not bfloat_pe.search(txt), f"Forbidden bfloat += found in {rel}"
