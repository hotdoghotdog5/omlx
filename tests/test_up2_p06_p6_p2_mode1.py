# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable unit & contract tests for UP2-P6 + UP2-TB3.

Zero GPU, zero macOS-only imports, zero skip marks.
Covers:
  - Part A: kVerifyPoolRows=262144u, verify_scratch_k/m sizing, triple-slotted
    arg_ring (3 x 5,592,320 B) & DsparkQ4Dispatcher::mk_params_ring_buf (3 x 32 KiB),
    hoisted P6BatchedSeqEntry[B] + 1-dispatch v41_p1_prefill_gather_kv_batched,
    uint4 528/288 B vs uint32_t 68 B, and unpack_win || wq_b overlap gate.
  - Part B: B=1..32 R=1 regime routing, exhaustive B*SK<=128 invariant,
    P2NaxVariantBTg=8,704 B, legal <16,16,32>/<16,32,16> dual-coop,
    H_TG=4 128 B-padded head_done[hg*32], FTZ-safe FP4x4 & ce==127/NaN guards.
  - Part C: kVerifyUnpackIdentityRange (odd start_pos, direct-bind sc.idx_topk,
    zero early-break), consumer-layer bypass propagation, real NAX MODE1 64H
    Option D (12,816 B) & Option C (12,424 B), and strict 6-gate BQ_R=2 admission.
  - UP2-TB3: strictly OFF by default, MTLMathModeSafe metal::exp2 only,
    ZERO MTLMathModeFast / fast::exp2, rejected when ced_exact_invariance=True.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE_ROOT / "include" / "v41_metal41_abi.h"
OCP_H = NATIVE_ROOT / "include" / "v41_ocp_mx_common.h"
DSPARK_H = NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.h"
DSPARK_MM = NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm"
P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
DA_H = NATIVE_ROOT / "statepool" / "decode_attn_dispatch.h"
DA_MM = NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm"
FWD_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
FWD_IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure-CPU Python mirror of C++ helpers for exhaustive edge-case checks
# ---------------------------------------------------------------------------

def _select_regime(B: int, ratio: int, max_pos: int, override_sk: int = 0) -> tuple[str, int, int]:
    c_len = 0 if (ratio == 0 or max_pos < 0) else min(512, (max_pos + 1) // ratio)
    if c_len == 0 and B <= 8:
        sk = min(8, max(1, (80 + 4 * B - 1) // (4 * B)))
        if max_pos < 16:
            sk = 1
        return ("kBk16Hg4Swa", sk, 4)
    if B == 1:
        if max_pos <= 127:
            return ("kB1ShortT2Scalar", 1 if max_pos <= 63 else 2, 64)
        if max_pos >= 512:
            sk = override_sk if override_sk in (5, 8, 10) else 10
            return ("kB1Htg4SkFused", sk, 16)
        return ("kRegAluSk", 5, 64)
    if B <= 4:
        return ("kRegAluSk", 4 if B == 2 else 2, 64)
    if 8 <= B <= 16:
        sk = 5 if B <= 8 else (3 if B <= 12 else 2)
        return ("kNaxVariantB", sk, 4)
    if 24 <= B <= 32:
        return ("kNaxVariantB", 1, 4)
    if B <= 48:
        return ("kNaxH64Bk64", max(2, min(10, 128 // B)), 1)
    if B <= 96:
        return ("kBk128VecSk1", 1, 2)
    return ("kA1Bk64Sk1", 1, 2)


def _can_enable_bqr2(
    opt_in_bqr2: bool,
    ced_exact: bool,
    M: int,
    R_b: int,
    est_u_pair: int,
    same_branch: bool,
) -> bool:
    if not opt_in_bqr2 or ced_exact or not same_branch:
        return False
    if M < 160 or R_b < 2:
        return False
    if M == 192 and est_u_pair > 558:
        return False
    return est_u_pair <= 640


def _f32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _fp4_mag_val(nib: int) -> float:
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
           -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    return lut[nib & 0xF]


def _ue8m0_to_f32(sc_u8: int) -> float:
    if sc_u8 == 0xFF:
        return float("nan")
    if sc_u8 == 0:
        return _f32_from_bits(0x00400000)
    return _f32_from_bits(sc_u8 << 23)


def _fp4_ftz_safe_val(nib: int, sc_u8: int) -> float:
    v = _fp4_mag_val(nib)
    if sc_u8 <= 240:
        sc_fused = _f32_from_bits((sc_u8 + 14) << 23)
        return v * sc_fused
    return (v * 16384.0) * _ue8m0_to_f32(sc_u8)


def _scale_down_pow2_exact(a: float, ce: int) -> float:
    if ce == 127:
        return (a * math.ldexp(1.0, -64)) * math.ldexp(1.0, -63)
    return a * _f32_from_bits((127 - ce) << 23)


# ---------------------------------------------------------------------------
# Part A: Batched P6 + Triple-Slotted Rings + uint4 Gather + Overlap Gate
# ---------------------------------------------------------------------------

def test_part_a_abi_and_ring_constants() -> None:
    abi = _read(ABI_H)
    assert "kVerifyPoolRows           = 262144u;" in abi
    assert "kVerifyScratchMinRows     = 131072u;" in abi
    assert "kArgRingTotalBytes        = (16ULL << 20);" in abi
    assert "kArgRingSlotBytes         = 5592320ULL;" in abi
    assert "kDsparkMkParamsSlotCap    = 128u;" in abi
    assert "kDsparkMkParamsEntryBytes = 256ULL;" in abi
    assert "kDsparkMkParamsSlotBytes" in abi
    assert "kDsparkMkParamsTotalBytes" in abi
    assert 5592320 % 128 == 0
    assert 3 * 5592320 <= (16 << 20)
    assert 128 * 256 == 32768
    assert 3 * 32768 == 98304

    assert "V41_STATIC_ASSERT((kWinRowBytes % 16u) == 0u" in abi
    assert "V41_STATIC_ASSERT((kCompRowBytes % 16u) == 0u" in abi
    assert "V41_STATIC_ASSERT((kIdxRowBytes % 16u) != 0u && (kIdxRowBytes % 4u) == 0u" in abi
    assert "struct V41_ALIGNAS(16) P6BatchedSeqEntry" in abi
    assert "V41_STATIC_ASSERT(sizeof(P6BatchedSeqEntry) == 48" in abi
    assert "V41_STATIC_ASSERT(alignof(P6BatchedSeqEntry) == 16" in abi


def test_part_a_triple_slotted_rings_and_scratch_sizing() -> None:
    dspark_h = _read(DSPARK_H)
    dspark_mm = _read(DSPARK_MM)
    exec_mm = _read(EXEC_MM)
    impl_h = _read(FWD_IMPL_H)

    assert "void reset_markov_params_cursor(uint32_t cb_slot = 0u);" in dspark_h
    assert "uint32_t mk_params_cursor[kNumDescriptorSlots] = {0u, 0u, 0u};" in dspark_mm
    assert "const uint64_t mk_params_bytes = kDsparkMkParamsTotalBytes;" in dspark_mm
    assert "impl_->mk_params_active_slot = slot;" in dspark_mm
    assert "impl_->mk_params_cursor[slot] = 0u;" in dspark_mm
    assert "const uint64_t slot_byte_off = uint64_t(active_slot) * Impl::kMkParamsSlotBytes;" in dspark_mm

    assert "uint64_t      arg_ring_slot_cap = kArgRingSlotBytes;" in impl_h
    assert "uint32_t      arg_ring_slot = 0u;" in impl_h
    assert "ns.verify_total_pool_rows = kVerifyPoolRows;" in exec_mm
    assert "const uint32_t verify_scratch_rows = std::max<uint32_t>(kVerifyScratchMinRows, kVerifyStageCapM * kIdxTopK);" in exec_mm
    assert "ns.verify_scratch_k = mk(2u * size_t(verify_scratch_rows) * sizeof(int32_t));" in exec_mm
    assert "ns.verify_scratch_m = mk(2u * size_t(verify_scratch_rows) * sizeof(uint64_t));" in exec_mm
    assert "impl_->dspark.reset_markov_params_cursor(ch.slot);" in exec_mm
    assert "sc.arg_ring_slot = ch.slot;" in exec_mm

    # Every ArgRingBump slicing uses kArgRingSlotBytes; DSpark computes slot from cycle_id BEFORE begin_strict_1cb_cycle
    assert exec_mm.count("kArgRingSlotBytes") >= 4
    assert exec_mm.count("cycle_id % kNumDescriptorSlots") == 1
    assert exec_mm.count("sc.arg_ring_slot % kNumDescriptorSlots") == 3


def test_part_a_batched_p6_gather_uint4_and_overlap_gate() -> None:
    p1 = _read(P1_METAL)
    fwd_mm = _read(FWD_MM)
    exec_mm = _read(EXEC_MM)

    assert "kernel void v41_p1_prefill_gather_kv_batched(" in p1
    assert "constexpr uint32_t kWinU4 = kWinRowBytes >> 4;" in p1
    assert "constexpr uint32_t kCompU4 = kCompRowBytes >> 4;" in p1
    assert "constexpr uint32_t kIdxU32 = kIdxRowBytes >> 2;" in p1
    assert 'mk_pso("v41_p1_prefill_gather_kv_batched")' in fwd_mm
    assert "impl_->p1_glue_pso_count != 26u" in fwd_mm

    assert "std::vector<P6BatchedSeqEntry> p6_batched_entries;" in exec_mm
    assert "impl_->pso_prefill_gather_kv_batched" in exec_mm
    assert "(fu_ov.win_new_ptr == sc.win_packed.gpuAddress)" in exec_mm
    assert "((fu_ov.flags & kVerifyUnpackWinStage40L) == 0u)" in exec_mm
    assert "(fu_ov.flags == kVerifyUnpackWin)" in exec_mm


# ---------------------------------------------------------------------------
# Part B: B=1..32 R=1 P2 NAX Variant B & Scalar Kernels
# ---------------------------------------------------------------------------

def test_part_b_regime_routing_and_splitk_bounds() -> None:
    # Exhaustive B*SK <= 128 across ALL B in [1..256] x ratios x positions
    for B in range(1, 257):
        for r in (0, 1, 2):
            for pos in (0, 17, 63, 127, 511, 512, 65536, 1048576):
                reg, sk, hg = _select_regime(B, r, pos)
                assert sk >= 1 and hg >= 1
                if sk > 1:
                    assert B * sk <= 128, f"DEV-04 violated: B={B} r={r} pos={pos} -> {reg} sk={sk}"

    assert _select_regime(1, 2, 63) == ("kB1ShortT2Scalar", 1, 64)
    assert _select_regime(1, 2, 127) == ("kB1ShortT2Scalar", 2, 64)
    assert _select_regime(1, 2, 512) == ("kB1Htg4SkFused", 10, 16)
    assert _select_regime(1, 2, 65536, override_sk=5)[1] == 5
    assert _select_regime(1, 2, 65536, override_sk=8)[1] == 8
    assert _select_regime(8, 2, 65536) == ("kNaxVariantB", 5, 4)
    assert _select_regime(12, 2, 65536) == ("kNaxVariantB", 3, 4)
    assert _select_regime(16, 2, 65536) == ("kNaxVariantB", 2, 4)
    assert _select_regime(24, 2, 65536) == ("kNaxVariantB", 1, 4)
    assert _select_regime(32, 2, 65536) == ("kNaxVariantB", 1, 4)


def test_part_b_kernel_contracts_and_sdk_legality() -> None:
    p2 = _read(P2_METAL)
    da_mm = _read(DA_MM)

    for k in (
        "v41_p2_b1_short_t2_scalar",
        "v41_p2_b1_htg4_sk_fused",
        "v41_p2_nax_variant_b",
        "v41_p2_mode1_64h_option_d_bk64",
        "v41_p2_mode1_64h_option_c_bk16_d256",
        "v41_p2_mode1_bqr2_pair_union",
    ):
        assert f"kernel void {k}(" in p2
        assert f'@"{k}"' in da_mm

    # 128 B-padded head_done[hg * 32u] in H_TG=4 (16 * 32 * 4 = 2048 B <= 4096 B tail!)
    assert "&head_done[hg * 32u]" in p2
    assert 16 * 32 * 4 <= 4096

    # Variant B TGMem <= 9.6 KiB (includes 16 B per-key validity mask -> 8,720 B)
    assert "static_assert(sizeof(P2NaxVariantBTg) == 8720u && sizeof(P2NaxVariantBTg) <= 9830u" in p2
    assert 16 * 256 * 2 + 16 * 16 * 2 + 16 == 8720

    # Named scalars pk0..pk3 in B=1 short kernel
    assert "const uint pk0 = p0.x, pk1 = p0.y, pk2 = p0.z, pk3 = p0.w;" in p2

    # FIXABLE-1: ALL 288 B pooled KV decodes MUST use E4M3FN (p2_fp4x4_scaled_e4m3_bf), NOT UE8M0!
    assert "static inline vec<bfloat, 4> p2_fp4x4_scaled_e4m3_bf(" in p2
    assert p2.count("p2_fp4x4_scaled_e4m3_bf(") >= 10
    up2_section = p2[p2.index("v41_p2_b1_short_t2_scalar"):]
    assert "p2_fp4x4_scaled_ftz_safe(" not in up2_section

    # FIXABLE-2: Variant B PV loop MUST iterate backwards (1 -> 0) to preserve K[256..511]!
    varb_section = p2[p2.index("kernel void v41_p2_nax_variant_b("):p2.index("struct Mode1OptionDTg")]
    assert "for (int half_i = 1; half_i >= 0; --half_i)" in varb_section
    assert "for (uint half_i = 0u; half_i < 2u; ++half_i)" in varb_section  # QK only (1x)
    assert varb_section.count("for (uint half_i = 0u; half_i < 2u; ++half_i)") == 1

    # FIXABLE-6: 128 B-padded head_done[h * 32u] + 8,192 B tail + abort zeroing
    assert "&head_done[h * 32u]" in p2
    assert "&head_done[h]" not in p2
    assert "sz_part_ml + 8192u" in _read(REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.mm")
    assert "128ULL * 64ULL * 4ULL + 8192ULL" in _read(REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "step_dispatcher.mm")

    # Ensure ALL new UP2-P6 dual-coop matmul2d descriptors satisfy MacOSX27.3.sdk:9508 (m==32||n==32||k==32)
    up2_tail = p2[p2.index("v41_p2_b1_short_t2_scalar"):]
    descs = re.findall(r"matmul2d_descriptor\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", up2_tail)
    assert len(descs) >= 6
    for m, n, k in descs:
        mi, ni, ki = int(m), int(n), int(k)
        assert mi == 32 or ni == 32 or ki == 32, f"SDK :9508 illegal dual-coop <{mi},{ni},{ki}>"


def test_part_b_ftz_safe_fp4_and_ocp_ce127_nan_guards() -> None:
    # sc_u8 == 0 MUST NOT flush nonzero FP4 values to 0.0 under FTZ!
    for nib in range(1, 16):
        if nib == 8:
            continue
        val = _fp4_ftz_safe_val(nib, 0)
        assert val != 0.0 and math.isfinite(val)
        assert abs(val) >= math.ldexp(0.5, -113)

    # sc_u8 in [1..240] matches exact FP4 * 2^(sc_u8 - 127) * 16384
    for sc in (1, 10, 127, 240):
        for nib in (1, 7, 9, 15):
            got = _fp4_ftz_safe_val(nib, sc)
            exp = (_fp4_mag_val(nib) * 16384.0) * _ue8m0_to_f32(sc)
            assert got == exp

    # sc_u8 in [241..254] finite deferred; 255 -> NaN
    assert math.isfinite(_fp4_ftz_safe_val(7, 241))
    assert math.isnan(_fp4_ftz_safe_val(1, 255))

    # v41_ocp_mx_common.h ce==127 2-normal-factor split + isnan guard
    ocp = _read(OCP_H)
    assert "(a * 0x1p-64f) * 0x1p-63f" in ocp
    assert "if (metal::isnan(a)) return uint8_t(sign_bit | 0x7Fu);" in ocp
    assert math.isclose(_scale_down_pow2_exact(1.0, 127), math.ldexp(1.0, -127), rel_tol=0.0)


# ---------------------------------------------------------------------------
# Part C: Identity-Range Bypass, Real NAX MODE1 64H, & Opt-In BQ_R=2
# ---------------------------------------------------------------------------

def test_part_c_identity_range_bypass_and_odd_start_pos() -> None:
    da_h = _read(DA_H)
    p2 = _read(P2_METAL)
    exec_mm = _read(EXEC_MM)

    assert "kVerifyUnpackIdentityRange = (1u << 4)" in da_h
    assert "const bool identity_range = (a.flags & kVerifyUnpackIdentityRange) != 0u;" in p2
    assert "raw_idx = int32_t(ui);" in p2
    assert "use_identity_range ? sc.idx_topk.gpuAddress : sc.verify_topk_u32.gpuAddress" in exec_mm
    assert "if (topo.is_index_source[l] != 0u && last_kv_src_c_len_max > 0u && !b1_can_bypass_idx) {\n                last_can_bypass_indexer = false;" in exec_mm

    # HARD BAN: zero early-break on V3_SHORT!
    assert "if (t*BK >= W+vis_c_len) break;" not in p2
    assert "if (t * BK >= W + vis_c_len) break;" not in p2

    # Odd start_pos=129, ratio=2 -> committed_pooled=64; raw_idx={64,65,66,67} -> r_cand={0,2,4,6}
    start_pos, ratio = 129, 2
    committed = start_pos // ratio
    assert committed == 64
    r_cands = []
    for raw_idx in range(64, 68):
        abs_p = raw_idx * 2 + 1
        r_cands.append(abs_p - start_pos)
    assert r_cands == [0, 2, 4, 6]


def test_part_c_mode1_tgmem_and_bqr2_gates() -> None:
    p2 = _read(P2_METAL)
    fwd_h = _read(FWD_H)
    exec_mm = _read(EXEC_MM)

    # Exact TGMem proofs
    assert "static_assert(sizeof(Mode1OptionDTg) == 12816u && sizeof(Mode1OptionDTg) <= 16384u" in p2
    assert 8192 + 4096 + 512 + 16 == 12816
    assert "static_assert(sizeof(Mode1OptionCTg) == 12424u && sizeof(Mode1OptionCTg) <= 16384u" in p2
    assert 8192 + 4096 + 128 + 8 == 12424

    # Default off, ced_exact_invariance default true
    assert "uint32_t mode1_variant = 0u;" in fwd_h
    assert "bool     ced_exact_invariance = true;" in fwd_h
    assert "bool     opt_in_bqr2 = false;" in fwd_h
    assert "MODE1 Option C (BK=16, D=256) requires ced_exact_invariance == false" in exec_mm
    assert "encode_mode1_64h_attn(" in exec_mm

    # FIXABLE-3: MODE1 Option D & C fused conjugate inv-RoPE(448..511) + group-32 E4M3FN act_quant epilogue
    da_h = _read(DA_H)
    assert "V41_DEV_CONST_PTR(float)    inline_rope_ptr;" in da_h
    assert "uint32_t do_epilogue;" in da_h
    assert "uint32_t use_10k_rope;" in da_h
    assert "m1a.inline_rope_ptr = inline_rope_addr;" in exec_mm
    assert "m1a.do_epilogue = 1u;" in exec_mm
    assert "p2_mode1_get_inv_rope_cs(" in p2
    m1d_src = p2[p2.index("kernel void v41_p2_mode1_64h_option_d_bk64("):p2.index("kernel void v41_p2_mode1_64h_option_c_bk16_d256(")]
    m1c_src = p2[p2.index("kernel void v41_p2_mode1_64h_option_c_bk16_d256("):p2.index("kernel void v41_p2_mode1_bqr2_pair_union(")]
    assert "v41_round_e4m3_act_quant(" in m1d_src and "p2_mode1_get_inv_rope_cs(" in m1d_src
    assert "v41_round_e4m3_act_quant(" in m1c_src and "p2_mode1_get_inv_rope_cs(" in m1c_src

    # FIXABLE-4: Fail closed on opt_in_bqr2 (zero est_u_pair=0 bypass!)
    assert "refusing est_u_pair=0 bypass" in exec_mm
    assert "can_enable_mode1_bqr2(\n                        req.opt_in_bqr2, req.ced_exact_invariance, M, verify_R_max, 0u" not in exec_mm

    # FIXABLE-6: arg_ring_slot_signal wait/record (fail-closed!) + deferred head_done reset after q4 idle
    assert "sc.arg_ring_slot_signal[ar_slot]" in exec_mm
    assert "sc.arg_ring_slot_signal[dspark_ar_slot]" in exec_mm
    assert "const BOOL ar_ok = [ev_ar waitUntilSignaledValue:wait_val timeoutMS:30000];" in exec_mm
    assert "impl_->splitk_head_done_dirty = true;" in exec_mm
    assert "impl_->runtime->wait_for_queue4_idle(30000ULL, &idle_err)" in exec_mm
    assert "impl_->p2_pool.reset_splitk_head_done_tail();" in exec_mm

    # Round-3 FIXABLE-1/2: q4-idle + arg_ring wait strictly BEFORE begin_strict_1cb_cycle,
    # and cleanup_on_error must NOT call reset_splitk_head_done_tail()!
    dspark_begin = exec_mm.index("impl_->dspark.begin_strict_1cb_cycle(cycle_id, ch, err)")
    dspark_guard_start = exec_mm.index("const uint32_t dspark_ar_slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);")
    dspark_pre = exec_mm[dspark_guard_start:dspark_begin]
    assert "if (impl_->splitk_head_done_dirty)" in dspark_pre
    assert "wait_for_queue4_idle(30000ULL, &idle_err)" in dspark_pre
    assert "sc.arg_ring_slot_signal[dspark_ar_slot]" in dspark_pre
    assert "const BOOL ar_ok = [ev_ar waitUntilSignaledValue:wait_val timeoutMS:30000];" in dspark_pre
    cleanup_start = exec_mm.index("auto cleanup_on_error = [&]() {")
    cleanup_end = exec_mm.index("const uint64_t ar_off = uint64_t(dspark_ar_slot) * kArgRingSlotBytes;", cleanup_start)
    assert "reset_splitk_head_done_tail" not in exec_mm[cleanup_start:cleanup_end]

    # Round-2 FIXABLE-1/2/3: validity masking (0ULL -> -INFINITY) + SWA-128 prior_start eviction
    assert "tg.valid[col] != 0u" in p2
    assert "((tg.meta[rk >> 5] >> (rk & 31u)) & 1u) != 0u" in p2
    assert "((tg.meta[0] >> col) & 1u) != 0u" in p2
    assert m1d_src.count("ok = (kg >= prior_start);") == 1
    assert m1c_src.count("ok = (kg >= prior_start);") == 1
    assert "prior_rows + depth_r - (kWinSize - 1u)" in m1d_src
    assert "prior_rows + depth_r - (kWinSize - 1u)" in m1c_src

    # Strict 6-gate BQ_R=2 checks
    assert not _can_enable_bqr2(False, False, 192, 6, 400, True)
    assert not _can_enable_bqr2(True, True, 192, 6, 400, True)
    assert not _can_enable_bqr2(True, False, 128, 6, 400, True)
    assert not _can_enable_bqr2(True, False, 192, 1, 400, True)
    assert not _can_enable_bqr2(True, False, 192, 6, 559, True)
    assert not _can_enable_bqr2(True, False, 192, 6, 500, False)
    assert _can_enable_bqr2(True, False, 192, 6, 558, True)
    assert not _can_enable_bqr2(True, False, 256, 8, 641, True)
    assert _can_enable_bqr2(True, False, 256, 8, 640, True)


# ---------------------------------------------------------------------------
# UP2-TB3: Strictly Opt-In MTLMathModeSafe metal::exp2 Only
# ---------------------------------------------------------------------------

def test_up2_tb3_safe_exp2_policy() -> None:
    p2 = _read(P2_METAL)
    da_mm = _read(DA_MM)
    da_h = _read(DA_H)

    def _strip_comments(src: str) -> str:
        return "\n".join(line.split("//", 1)[0] for line in src.splitlines())

    assert "#define V41_P2_OPT_IN_FAST_EXP2 0" in p2
    assert "return metal::exp2(x * 1.4426950408889634f);" in p2
    assert "fast::exp2" not in _strip_comments(p2)
    assert "MTLMathModeFast" not in _strip_comments(da_mm)
    assert "MTLMathModeFast" not in _strip_comments(da_h)
    assert "opts.mathMode = MTLMathModeSafe;" in da_mm
    assert "bool opt_in_p2_fast_exp2 = false" in da_h
    assert "UP2-TB3 violation: --opt-in-p2-fast-exp2 requires ced_exact_invariance == false" in da_mm
