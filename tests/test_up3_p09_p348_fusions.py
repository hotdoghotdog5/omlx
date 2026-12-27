# SPDX-License-Identifier: MIT
"""Pure-Python CPU unit tests for Campaign UP-3 Pillar UP3-P09 (P3/P4/P8 fusions & stride ABI).

Zero MLX, zero macOS .so, zero GPU dependencies — executes cleanly with `pytest --noconftest`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _read(rel: str, strip_comments: bool = True) -> str:
    txt = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
    if not strip_comments:
        return txt
    return "\n".join(line.split("//", 1)[0] for line in txt.splitlines())


def test_p4_unrolled_decode_chunk_rope_and_woa_stride_abi() -> None:
    p4 = _read("shaders/p4_dense_mxfp8_nax.metal")
    # RT2-D3-21: ps[8] array removed from p4_decode_fp8_32_to_tg
    m = re.search(
        r"static inline void p4_decode_fp8_32_to_tg\(.*?\n\}\n",
        p4,
        flags=re.DOTALL,
    )
    assert m is not None, "p4_decode_fp8_32_to_tg not found"
    body = m.group(0)
    assert "const uint ps[8]" not in body
    assert "ps[" not in body
    assert "dst_u4[0] = pack_pair(v0.x, v0.y);" in body
    assert "dst_u4[3] = pack_pair(v1.z, v1.w);" in body

    # RT2-D3-14: kRopeModeChunkTable=2u wired across all 4 call sites + precompute kernel
    assert "if (rope_mode == kRopeModeChunkTable)" in p4
    assert "kernel void k_p4_precompute_chunk_rope_tables(" in p4
    assert p4.count("p4_load_rope_cs_row(") >= 5  # 1 def + 4 call sites
    assert "p4_load_rope_cs(" not in p4
    assert p4.count("as_type<uint>(bfloat2(bfloat(") >= 2

    # RT2-D3-12: p4_run_woa_nax honors P.swizzle_g, 0-defaulted uint64_t strides, uint2 epi
    woa_m = re.search(
        r"static inline void p4_run_woa_nax\(.*?\n\}\n\n#define P4_DEF_WOA_NAX",
        p4,
        flags=re.DOTALL,
    )
    assert woa_m is not None
    woa = woa_m.group(0)
    assert "P.swizzle_g);" in woa
    assert "uint64_t grp_stride = (P.a_grp_stride_elems != 0ull) ? P.a_grp_stride_elems : 4096ull;" in woa
    assert "uint64_t row_stride = (P.a_row_stride_elems != 0ull) ? P.a_row_stride_elems : 32768ull;" in woa
    assert "*reinterpret_cast<device uint2*>(yrow) = uint2(p0, p0_hi);" in woa
    assert "*reinterpret_cast<device uint2*>(yrow + 32u) = uint2(p1, p1_hi);" in woa

    # Zero edits to P4DenseGemvArgs or k_p4_gemv_woa_raw_b1
    d_hdr = _read("dense/dense_mxfp8_dispatch.h")
    assert "sizeof(P4DenseGemvArgs) == 128" in d_hdr
    assert "sizeof(P4ChunkRopePrecomputeArgs) == 48" in d_hdr
    assert "k_p4_gemv_woa_raw_b1" in p4


def test_p3_csort_32tg_v2_and_peel48_16_bucket_bound() -> None:
    csort = _read("shaders/p3_csort_32tg_v2.metal")
    moe_h = _read("moe/moe_dispatch.h")
    moe_mm = _read("moe/moe_dispatch.mm")

    # Single source of truth for P3Csort32TgArgs (no duplicate struct in shader)
    assert '#include "../moe/moe_c4_b2_pack.h"' in csort
    assert "struct alignas(16) P3Csort32TgArgs" not in csort
    assert "kernel void p3_csort_hist_32tg_u16_v2(" in csort
    assert "kernel void p3_csort_scan_bucket_scatter_32tg_u16_v2_peel64(" in csort
    assert "kernel void p3_csort_scan_bucket_scatter_32tg_u16_v2_peel48_16(" in csort
    assert "inv_order[i] = ~0u;" in csort
    assert "kP3FlagForceNaxNoMr4" in csort
    assert "mem_device" not in csort

    assert "tg_counts_u16_gpu" in moe_h
    assert "overflow_flag_gpu" in moe_h
    assert "p3_csort_32tg_v2.metal" in moe_mm
    assert "kP3FlagCsort32Tg" in moe_mm
    assert "MTLSizeMake(20u, M_slots, 1u)" in moe_mm

    # Mathematical bound check: PEEL_49_TO_48_16 caps bucket 4 (BM64) <= 1536 even at M=16384!
    def max_tiles_b4(routes: int, num_experts: int, peel48: bool) -> int:
        # Worst case for BM64 tile count: maximize floor(c / 64) (+ 1 if rem > 48 and not peel48)
        if not peel48:
            # Distribute 49 per expert until exhausted, then fill 64s
            return (routes - min(num_experts, routes)) // 64 + min(num_experts, routes)
        # Under PEEL_49_TO_48_16, a BM64 tile requires >= 64 routes!
        return routes // 64

    assert max_tiles_b4(4096 * 6, 384, peel48=False) <= 762
    assert max_tiles_b4(8192 * 6, 384, peel48=False) <= 1146
    assert max_tiles_b4(16384 * 6, 384, peel48=False) <= 1914
    assert max_tiles_b4(16384 * 6, 384, peel48=True) == 1536


def test_p6_csa2_and_p1_woa_bf16_stride_abi() -> None:
    p6 = _read("shaders/p6_csa2_w0p2v3.metal")
    assert p6.count("const ulong g_stride = (out_grp_stride_elems != 0u) ? ulong(out_grp_stride_elems) : ulong(kP6OGroupStride);") == 2
    assert p6.count("const ulong r_stride = (out_row_stride_elems != 0u) ? ulong(out_row_stride_elems) : (ulong(H) * ulong(kHeadDim));") == 2
    assert "prm.out_grp_stride_elems, prm.out_row_stride_elems" in p6

    p1 = _read("shaders/p1_barriers_common.metal")
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    assert "static_assert(sizeof(V41WoABf16Args) == 48" in p1
    assert "static_assert(sizeof(V41WoABf16ArgsHost) == 48" in impl_h
    assert "kPrefillAttnGroupedGrpElems = kP6OGroupStridePadded4160" in impl_h

    # Alignment check: 4160 BF16 elems = 8320 B (128 B aligned for 8/8 groups, 512/1 bijection @ 64KiB_128B!)
    assert (4160 * 2) % 128 == 0
    assert (4128 * 2) % 128 == 64
    assert (4160 * 2) % 64 == 0
    assert math.gcd(4160 * 2, 65536) == 128
    assert 65536 // math.gcd(4160 * 2, 65536) == 512


def test_p8_pa1_slim_pa2_pa3a_and_gate_split() -> None:
    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    mhc_h = _read("mhc/mhc_gate_multiseq_dispatch.h")
    mhc_mm = _read("mhc/mhc_gate_multiseq_dispatch.mm")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")

    # P-A1-slim: exact 16,384 B (4096 uints) static TGMem for 2 TGs/core, zero atomics
    assert "sizeof(PA1Params) == 48" in mhc_h
    assert "kernel void k_pa1_slim_union_16k_20bin(" in p8
    assert "kernel void k_pa1_slim_80bin_16k(" in p8
    assert "kernel void p8_mhc_k2_prefill_nbins(" in p8
    assert p8.count("threadgroup uint tg_raw[4096];") == 2
    assert "encode_pa1_slim_20bin_mtl4" in mhc_mm
    assert "encode_pa1_slim_80bin_mtl4" in mhc_mm
    assert "encode_mhc_k2_prefill_nbins_mtl4" in mhc_mm

    # P-A2: 6 (BD, RM) shapes compiled + post_only on capture_layer_tap_idx[l + 1] >= 0
    assert "{512, 64}, {256, 64}, {256, 32}, {32, 32}, {128, 32}" in mhc_mm
    assert "p8_mhc_k1_decode_b1" in mhc_mm
    assert "next_is_capture = (!is_last_layer && capture_layer_tap_idx[l + 1u] >= 0);" in exec_mm

    # P-A3a: exact u16 per-TG overflow bound replaces <= 65536u
    assert "params.num_routes <= 65536u" not in mhc_mm
    assert mhc_mm.count("((params.num_routes + 31u) >> 5u) <= 65535u") == 2

    # Gate stage A/B split wired at BOTH prefill and DSpark verify (zero monolithic wrapper calls)
    assert "encode_gate_fp32_mtl4(" not in exec_mm
    assert exec_mm.count("encode_gate_stage_a_mtl4(") >= 3
    assert exec_mm.count("encode_gate_stage_b_mtl4(") >= 3


def test_p7_engram_canonicalizer_act_quant_delete_and_rope_tbl() -> None:
    p7 = _read("shaders/p7_head_embed_engram.metal")
    codecs_mm = _read("codecs/head_embed_engram_dispatch.mm")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    step_mm = _read("runtime/step_dispatcher.mm")
    impl_h = _read("runtime/v41_integrated_forward_impl.h")

    # All 3 ECF4 gather kernels canonicalize -0.0 (w8 == 0x80u) -> bfloat(0.0f)
    assert p7.count("(w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);") == 6

    # Load-time es in [116, 123] fail-closed assert
    assert "es < 116u || es > 123u" in codecs_mm
    assert "es < 116u || es > 123u" in exec_mm

    # engram_rows_aq deleted from scratch struct, exec.mm, and step_dispatcher.mm
    assert "engram_rows_aq" not in impl_h
    assert "engram_rows_aq" not in exec_mm
    assert "engram_rows_aq" not in step_mm

    # Chunk RoPE table (2/4 MiB FP32) + 24 KiB moe_tg_counts_u16 + 16 B moe_ovf_flag wired
    assert "ns.wqb_rope_chunk_tbl = mk(size_t(4u) * size_t(cap_m) * 32u * 4u);" in exec_mm
    assert "ns.moe_tg_counts_u16 = mk(size_t(384u) * 32u * 2u);" in exec_mm
    assert "ns.moe_ovf_flag = mk(16u);" in exec_mm
    assert "kRopeModeChunkTable" in exec_mm
    assert "encode_precompute_chunk_rope_tables(" in exec_mm
    assert "attn_grouped_is_padded" in exec_mm
    assert "wqb_rope_chunk_tbl" in step_mm
    assert "moe_tg_counts_u16" in step_mm
    assert "moe_ovf_flag" in step_mm

    # Size sanity: 4K -> 2 MiB, 8K -> 4 MiB
    assert 4 * 4096 * 32 * 4 == 2 * 1024 * 1024
    assert 4 * 8192 * 32 * 4 == 4 * 1024 * 1024


def test_p8_pa1_subnormal_and_edge_scale_decode_exact_and_audit_fixes() -> None:
    import struct

    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    p4 = _read("shaders/p4_dense_mxfp8_nax.metal")
    step_mm = _read("runtime/step_dispatcher.mm")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    codecs_mm = _read("codecs/head_embed_engram_dispatch.mm")

    # BLOCKER #1 source checks: half2 2^-8 decode + edge-scale + NaN handling (no broken 1/512 branch!)
    m = re.search(
        r"static inline void p8_pa1_decode_fp8_32_to_tg\(.*?\n\}\n",
        p8,
        flags=re.DOTALL,
    )
    assert m is not None
    dec_body = m.group(0)
    assert "1.0f / 512.0f" not in dec_body
    assert "as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))" in dec_body
    assert "sc_u8 >= 10u && sc_u8 <= 246u && nan_any == 0u" in dec_body
    assert "p8_pa1_decode_fp8_x4_edge(" in dec_body
    assert "p8_pa1_scale_low_to_bf16_u16_exact(" in p8
    assert "v41_e4m3fn_to_f32(" in p8
    assert "v41_ue8m0_to_f32(" in p8
    assert "ushort(0x7FC0u)" in p8

    # FIXABLE #2, #3, #4 + clean guard checks (incl. R2 sticky moe_ovf_flag + pre-loop clear)
    csort = _read("shaders/p3_csort_32tg_v2.metal")
    assert "if (bad != 0u) {" in csort
    assert "atomic_store_explicit(ovf, 1u, memory_order_relaxed);" in csort
    assert "atomic_store_explicit(ovf, bad," not in csort
    assert "atomic_store_explicit(ovf, 0u," not in csort
    assert "[enc4 fillBuffer:sc.moe_ovf_flag" in exec_mm
    ovf_clr_idx = exec_mm.index("[enc4 fillBuffer:sc.moe_ovf_flag")
    assert "kOvfFlagClearBytes = 16u" in exec_mm[ovf_clr_idx - 120 : ovf_clr_idx]
    assert "kMaxBlitChunkBytes" in exec_mm[ovf_clr_idx : ovf_clr_idx + 200]
    assert ovf_clr_idx < exec_mm.index("mscr.overflow_flag_gpu =")
    assert exec_mm.index("encode_precompute_chunk_rope_tables(") < ovf_clr_idx
    assert exec_mm.index("emit_blit_dispatch_barrier(enc4);", ovf_clr_idx) < exec_mm.index("mscr.overflow_flag_gpu =")
    assert "M * uint64_t(kOGroups) * kP6OGroupStridePadded4160 * 2ULL" in step_mm
    assert "is_prefill && sc.moe_ovf_flag != nil" in exec_mm
    assert "UP3-P9 P3 csort overflow flag raised during prefill" in exec_mm
    assert codecs_mm.count("es < 116u || es > 123u") == 2
    assert p4.count("(P.rope_mode == kRopeModeChunkTable)") >= 2

    # Bit-exact IEEE-754 RNE reference vs simulated p8_pa1_decode_fp8_32_to_tg
    def f32_to_bf16_rne_u16(x: float) -> int:
        try:
            u = int(struct.unpack("<I", struct.pack("<f", x))[0])
        except OverflowError:
            return 0xFF80 if math.copysign(1.0, x) < 0 else 0x7F80
        if (u & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        rounding_bias = 0x7FFF + ((u >> 16) & 1)
        return (u + rounding_bias) >> 16

    def e4m3fn_exact(b: int) -> float | None:
        if (b & 0x7F) == 0x7F:
            return None
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            return math.copysign(man * (2.0 ** -9), sgn)
        return math.copysign((1.0 + man / 8.0) * (2.0 ** (exp - 7)), sgn)

    def scale_low_to_bf16_u16_exact(f_2m8: float, sc: int) -> int:
        f_hi = math.ldexp(f_2m8, sc - 95)
        u = int(struct.unpack("<I", struct.pack("<f", f_hi))[0])
        sign16 = (u >> 16) & 0x8000
        if (u & 0x7FFFFFFF) == 0:
            return sign16
        exp = ((u >> 23) & 0xFF) - 24
        if exp >= 1:
            return sign16 | (exp << 7) | ((u >> 16) & 0x7F)
        shift = 1 - exp
        if shift >= 9:
            return sign16
        sig8 = 0x80 | ((u >> 16) & 0x7F)
        q = sig8 >> shift
        rem = sig8 & ((1 << shift) - 1)
        half_bit = 1 << (shift - 1)
        inc = 1 if (rem > half_bit or (rem == half_bit and (q & 1) != 0)) else 0
        return sign16 | (q + inc)

    def sim_p8_pa1_decode_u16(b: int, sc: int) -> int:
        if sc == 255 or (b & 0x7F) == 0x7F:
            return 0x7FC0
        # Exact half2 bit-shift decodes to true E4M3FN * 2^-8 for BOTH normals & subnormals
        h_bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
        f_2m8 = struct.unpack("<e", struct.pack("<H", h_bits))[0]
        if 10 <= sc <= 246:
            return f32_to_bf16_rne_u16(f_2m8 * math.ldexp(1.0, sc - 119))
        if sc < 10:
            return scale_low_to_bf16_u16_exact(f_2m8, sc)
        ev = e4m3fn_exact(b)
        assert ev is not None
        return f32_to_bf16_rne_u16(math.ldexp(ev, sc - 127))

    def ref_bf16_u16(b: int, sc: int) -> int:
        if sc == 255 or (b & 0x7F) == 0x7F:
            return 0x7FC0
        ev = e4m3fn_exact(b)
        assert ev is not None
        # Compute exact FP32 value (including subnormals & +-Inf overflow) without Python OverflowError
        e_eff = sc - 127
        if ev == 0.0:
            return 0x8000 if (b & 0x80) else 0x0000
        try:
            val = math.ldexp(ev, e_eff)
        except OverflowError:
            return 0xFF80 if (b & 0x80) else 0x7F80
        # Round IEEE-754 value directly to BF16 RNE (handles subnormals down to 2^-133!)
        sgn16 = 0x8000 if (b & 0x80) else 0x0000
        aval = abs(val)
        if aval >= math.ldexp(1.0, -126):
            return f32_to_bf16_rne_u16(val)
        # BF16 subnormal rounding (min subnormal = 2^-133)
        scaled = aval * (2.0 ** 133)
        q = int(math.floor(scaled))
        frac = scaled - q
        if frac > 0.5 or (frac == 0.5 and (q & 1) == 1):
            q += 1
        return sgn16 | q

    # Check ALL 256 E4M3FN bytes across edge & normal scales
    test_scales = (0, 1, 2, 8, 9, 10, 11, 119, 127, 245, 246, 247, 248, 254, 255)
    for sc in test_scales:
        for b in range(256):
            got = sim_p8_pa1_decode_u16(b, sc)
            exp = ref_bf16_u16(b, sc)
            assert got == exp, f"mismatch at b=0x{b:02X} sc={sc}: got=0x{got:04X} exp=0x{exp:04X}"

    # Explicitly confirm the old buggy formula was 256x too large on E4M3FN subnormals (e.g. b=0x01, sc=127)
    old_buggy = (1 / 512.0) * math.ldexp(1.0, 127 + 8 - 127)
    true_val = e4m3fn_exact(0x01)
    assert true_val is not None and old_buggy == 256.0 * true_val
    assert sim_p8_pa1_decode_u16(0x01, 127) == f32_to_bf16_rne_u16(true_val)
