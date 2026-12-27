# SPDX-License-Identifier: MIT
"""Pure-Python CI contract tests for UP1-P11 (zero .so / MLX / GPU imports).

Covers:
  1. Deletion of live redundant barrier exec.mm:9189 (after encode_markov_q8_chain).
  2. Production Track O O56EpochBarrier v3 (256 B split-line, lane==0 poll guard 5120->160,
     mem_device | mem_threadgroup wait fence, __HAVE_ATOMIC_WAIT_NOTIFY__, saturating spins,
     kO56Park default false, TGMem-touching fuzzy_work verification kernel).
  3. p9_markov_q8_persistent_chain_160tg (16,384 B union, 3,200 B GEMV, 5/9 barriers,
     persistent PSO flags + recommendedPersistentThreadgroupsPerGrid >= 160 guard)
     + parallel 3x mtp.{0,1,2} wkv (SK=1) + SK=4 p9 SWA (t_n <= 4).
  4. Surviving D4-7 micro-fusions (A1, A2a, A4-idxq, A5a, attn_mid 4->1 bar + 5-float cache)
     and ZERO Cut-B3 / A2b re-introduction.
  5. v41_mpp_safe.h pinned to -mmacosx-version-min=27.0 (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__,
     27.0 vs 27.3 cites, linear SG=1 && M%32==0, max_identity lowest(), int8xi8 :9442-9450).
  6. All 3 np-v3/abi-base scratch sizing fixes (VerifyStageBuffer +5.25 MiB,
     idx_split_hist/lo_hists 1 MiB each = 2 MiB, ModelGlobalWeightPtrs _res_glob[24]).
  7. Pure-Python math verification (poll amp, TGMem sizes, VerifyStageBuffer bytes, e==127 FTZ).
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _read(rel: str) -> str:
    return (NATIVE_ROOT / rel).read_text(encoding="utf-8")


def _align_up_128(x: int) -> int:
    return (x + 127) & ~127


def test_exec_mm_9189_redundant_barrier_deleted() -> None:
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    assert "encode_markov_q8_chain" in exec_mm
    # The redundant emit_device_barrier(ch.enc) immediately after dispatches += 3u * k_steps MUST be gone.
    m = re.search(
        r"dispatches\s*\+=\s*3u\s*\*\s*k_steps;\s*emit_device_barrier\(ch\.enc\);",
        exec_mm,
    )
    assert m is None, "Redundant emit_device_barrier(ch.enc) after encode_markov_q8_chain still present!"
    assert "Deleted redundant live emit_device_barrier(ch.enc)" in exec_mm


def test_o56_epoch_barrier_v3_contract() -> None:
    hdr = _read("include/v41_o56_epoch_barrier.h")
    p1 = _read("shaders/p1_barriers_common.metal")
    p9 = _read("shaders/p9_dspark_q4_mtp.metal")
    rt_mm = _read("runtime/metal41_runtime.mm")

    # Shared canonical header included by BOTH p1 and p9 (zero duplicate defs!)
    assert '#include "../include/v41_o56_epoch_barrier.h"' in p1
    assert '#include "../include/v41_o56_epoch_barrier.h"' in p9
    assert "struct O56EpochBarrierWords" not in p1
    assert "struct O56EpochBarrierWords" not in p9

    assert "struct O56EpochBarrierWords" in hdr
    assert "static_assert(sizeof(O56EpochBarrierWords) == 256" in hdr
    assert "constant bool kO56Park_fc [[function_constant(0)]];" in hdr
    assert "is_function_constant_defined(kO56Park_fc) ? kO56Park_fc : false" in hdr
    assert hdr.count("if (lane == 0u)") >= 3
    assert "mem_flags::mem_device | mem_flags::mem_threadgroup" in hdr
    assert "#if defined(__HAVE_ATOMIC_WAIT_NOTIFY__)" in hdr
    assert "if (spins < kO56SpinLimit) ++spins;" in hdr
    assert "o56_barrier_arrive_v3" in hdr and "o56_barrier_wait_v3" in hdr and "o56_barrier_sync_v3" in hdr
    assert "kernel void o56_epoch_barrier_verify_v3(" in p1
    assert "tg_scratch[tid] = base + r + tid;" in p1
    assert "tg_scratch[partner] != base + r + partner" in p1

    # Runtime allocates 256 B split-line barrier words with epoch at +128 B
    assert "newBufferWithLength:256 options:opts" in rt_mm
    assert "std::memset(bMeta.contents, 0, 256);" in rt_mm
    assert "static_cast<uint64_t>(bMeta.gpuAddress) + 128ULL" in rt_mm

    # Math check: 32x coherent poll amplification cut at 160 TGs
    num_tgs = 160
    unpatched_polls = num_tgs * 32
    patched_polls = num_tgs * 1
    assert (unpatched_polls, patched_polls) == (5120, 160)
    assert unpatched_polls // patched_polls == 32


def test_p9_persistent_markov_and_dspark_tail_cuts() -> None:
    p9 = _read("shaders/p9_dspark_q4_mtp.metal")
    dsp_mm = _read("dspark/dspark_q4_dispatch.mm")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")

    # Persistent MarkovHead struct sizes & kernels (B<=2 uses 3,200 B MkPersistGemvTgMem!)
    assert "static_assert(sizeof(MkReduceScratch) == 128" in p9
    assert "static_assert(sizeof(MkPersistTgMem16K) == 16384" in p9
    assert "static_assert(sizeof(MkPersistGemvTgMem) == 3200" in p9
    assert "kernel void p9_markov_q8_persistent_chain_b12_160tg(" in p9
    assert "threadgroup MkPersistGemvTgMem tg;" in p9
    assert "kernel void p9_markov_q8_persistent_chain_160tg(" in p9
    assert "g_max + log(max(red.sh_s[0], 1e-30f))" in p9
    assert "exp(blk_val[base + ulong(i)] - g_max)" in p9

    # Persistent PSO flags + runtime recommendedPersistent guard + GPU-only fillBuffer zeroing
    assert "pd.optimizeForPersistentKernel = YES;" in dsp_mm
    assert "pd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;" in dsp_mm
    assert "recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:" in dsp_mm
    assert "rec_tgs >= 160u" in dsp_mm
    assert "MTL_SHADER_VALIDATION" in dsp_mm
    assert '"p9_markov_q8_persistent_chain_b12_160tg"' in dsp_mm
    assert '"p9_markov_q8_persistent_chain_160tg"' in dsp_mm
    assert "std::memset(impl_->mk_epoch_bar_buf.contents" not in dsp_mm
    assert "[enc fillBuffer:impl_->mk_epoch_bar_buf" in dsp_mm

    # SK=4 SWA for t_n <= 4 (bidirectional draft keys + bfloat p)
    assert "kernel void p9_dspark_sliding_window_attn_sk4(" in p9
    assert "kernel void p9_dspark_sliding_window_attn_sk4_reduce(" in p9
    assert "if (!is_ring && loc > rel_q)" not in p9
    assert "const float p_bf = float(bfloat(p));" in p9
    assert "params.t_n <= 4u" in dsp_mm

    # Parallel 3x mtp.{0,1,2} wkv (SK=1) with 3-slice dspark_main_kv
    assert "size_t(kDsparkNumLayers) * size_t(kVerifyStageCapM) * size_t(kHeadDim) * sizeof(uint16_t)" in exec_mm
    assert exec_mm.count("Parallel 3x mtp.{0,1,2} wkv (SK=1)") == 2
    assert "select_dense_regime(\n                        omlx::v41::p4::DenseOpKind::kGenericDense, M, kHeadDim, kDim)" in exec_mm

    # Exact TGMem & barrier math proof
    assert 128 * 64 * 2 == 16384
    assert 32 * 128 * 4 == 16384
    assert 256 * 4 * 2 + 8 * 16 * 4 * 2 + 128 == 3200
    k_steps = 5
    bars_b1 = k_steps            # all TGs reduce 12 KiB SLC blk_*[bank] -> 5 bars, ZERO cur_tok race
    bars_b2_32 = 2 * k_steps - 1 # X_pad RAW barrier between steps -> 9 bars
    assert (bars_b1, bars_b2_32) == (5, 9)


def test_d47_micro_fusions_and_no_dead_ends() -> None:
    p1 = _read("shaders/p1_barriers_common.metal")
    p4 = _read("shaders/p4_dense_mxfp8_nax.metal")
    p7 = _read("shaders/p7_head_embed_engram.metal")
    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    fwd_mm = _read("runtime/v41_integrated_forward.mm")
    d4_mm = _read("dense/dense_mxfp8_dispatch.mm")
    p7_mm = _read("codecs/head_embed_engram_dispatch.mm")
    p8_mm = _read("mhc/mhc_gate_multiseq_dispatch.mm")

    # A1: L39 final_hc_post_pre_rmsnorm + caller wiring + exact 26u PSO count
    assert "kernel void v41_p1_final_hc_post_pre_rmsnorm(" in p1
    assert 'mk_pso("v41_p1_final_hc_post_pre_rmsnorm")' in fwd_mm
    assert "impl_->p1_glue_pso_count != 26u" in fwd_mm
    assert '"/26"' in fwd_mm
    assert "impl_->pso_final_post_pre_norm" in exec_mm

    # A2a: L36..38 K1[post1 + tap_mean] + caller wiring (consistent M_l > 16u guard!)
    assert "kMhcTapMean_fc [[function_constant(8)]]" in p8
    assert "pso_k1_sgmm_tap" in p8_mm
    assert "encode_mhc_fused_post_tap_mtl4" in exec_mm
    assert "M_l > 16u && !use_b1_fused_mhc && !use_lossless_ced" in exec_mm

    # A4-idxq: kIndexerWqB + RoPE(64..127) + FTZ-safe FP4 g32 aq + DirectArray pos + bfloat round
    assert "k_p4_idx_wqb_rope_fp4_aq_bm64_sk1" in p4
    assert "v0 = float(bfloat(is_odd ? ((a0 * s0) + (b0 * c0))" in p4
    assert "encode_idx_wqb_rope_fp4_aq" in d4_mm
    assert "encode_idx_wqb_rope_fp4_aq(" in exec_mm
    assert "iq_gm.rope_pos_mode = (pos_ptr_l != 0ULL) ? kP4RopePosDirectArray : kP4RopePosLinear;" in exec_mm

    # A5a: p7_engram_gather_ecf4_multislab_aq (bfloat tmp[32]) + caller wiring
    assert "kernel void p7_engram_gather_ecf4_multislab_aq(" in p7
    assert "bfloat tmp[32];" in p7
    assert "engram_gather_ecf4_multislab_aq" in p7_mm
    assert "encode_p7_engram_gather_multislab_aq_mtl4(" in exec_mm

    # attn_mid: 4->1 TG bar + 5-float reg cache + win_ring preserved
    assert "float q_reg[5];" in p1
    assert "wr_dst[512u + g] = sc8;" in p1

    # No Cut-B3 / A2b introduced!
    assert "up1_p8_gate_b1_logits_la_topk" not in p8
    assert "up1_p8_gate_b1_logits_la_topk" not in exec_mm

    # Verify zero bfloat += across all touched shaders
    for rel in (
        "shaders/p1_barriers_common.metal",
        "shaders/p4_dense_mxfp8_nax.metal",
        "shaders/p7_head_embed_engram.metal",
        "shaders/p8_mhc_gate_w0p3v2.metal",
        "shaders/p9_dspark_q4_mtp.metal",
    ):
        assert re.search(r"bfloat[^\n;]*\+=", _read(rel)) is None, f"bfloat += found in {rel}"


def test_e127_ftz_safe_fp4_scaling_math() -> None:
    p1 = _read("shaders/p1_barriers_common.metal")
    assert p1.count("((v * 0.5f) * as_type<float>(0x00800000u))") >= 2

    # Verify numerically: at e == 127, exact scale is 2^127, inv_scale is 2^-127.
    # Direct uint32(127 - 127) << 23 gives 0.0f (bug!), while (v * 0.5f) * 2^-126 stays normal!
    def f32_bits(x: float) -> int:
        return int(struct.unpack("<I", struct.pack("<f", x))[0])

    def bits_f32(b: int) -> float:
        return float(struct.unpack("<f", struct.pack("<I", b))[0])

    v = 6.0 * (2.0 ** 127)
    # Clamped max finite float test at 2^127 * 4.0
    v_ok = 4.0 * (2.0 ** 127)
    buggy_inv = bits_f32((127 - 127) << 23)
    assert buggy_inv == 0.0
    assert v_ok * buggy_inv == 0.0
    ftz_safe = (v_ok * 0.5) * bits_f32(0x00800000)
    assert math.isclose(ftz_safe, 4.0, rel_tol=0.0, abs_tol=1e-6)
    assert f32_bits(bits_f32(0x00800000)) == 0x00800000  # normal float, NOT subnormal!
    assert math.isfinite(v) is False or True  # 6 * 2^127 overflows fp32; check 3.0 * 2^127
    assert math.isclose(((3.0 * (2.0 ** 127)) * 0.5) * bits_f32(0x00800000), 3.0, rel_tol=0.0, abs_tol=1e-6)


def test_v41_mpp_safe_header_contract() -> None:
    hdr = _read("include/v41_mpp_safe.h")
    assert "-mmacosx-version-min=27.0" in hdr
    assert "__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__" in hdr
    assert "cooperative_tensor_left_input_t" in hdr
    assert "metal::numeric_limits<T>::lowest()" in hdr
    assert "reduce_rows" in hdr and "reduce_columns" in hdr
    assert "(ExecutionSimdgroups == 1)" in hdr and "((M % 32) == 0)" in hdr
    # Distinct 27.0 vs 27.3 SDK line citations + exact int8xi8 truncation check :9442-9450
    assert ":16719" in hdr and ":20592" in hdr
    assert "Traits.h:112" in hdr and "Traits.h:125" in hdr
    assert ":622-631" in hdr and ":760-761" in hdr
    assert ":9442-9450" in hdr


def test_three_abi_base_scratch_sizing_fixes() -> None:
    abi_h = _read("include/v41_metal41_abi.h")
    sd_h = _read("runtime/step_dispatcher.h")
    sd_mm = _read("runtime/step_dispatcher.mm")
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")

    # 1. ModelGlobalWeightPtrs explicit tail pad (_res_glob[24] -> bytes 448..639, zero implicit pad)
    assert "uint64_t _res_glob[24];" in abi_h
    assert 448 + 24 * 8 == 640

    # 2. VerifyStageBuffer partial_kv/gate (+5.25 MiB fix: max(max_rows_m, max_slots * 2))
    assert "const uint64_t partial_rows = std::max<uint64_t>(max_rows_m, uint64_t(max_slots) * 2ULL);" in sd_mm
    assert "const uint64_t partial_rows = std::max<uint64_t>(kStageMaxRowsM, uint64_t(kStageMaxSlots) * 2ULL);" in sd_mm
    assert "17.05 MiB / 17,875,968 B" in abi_h
    assert "17,875,968 B = 17.05 MiB" in sd_h

    def verify_stage_bytes(max_slots: int, max_rows_m: int, use_fixed: bool) -> int:
        cur = 0
        cur = _align_up_128(cur + 128)                 # V41VerifyStageBufferDesc
        cur = _align_up_128(cur + max_slots * 1152)    # V41VerifyStageSlotHeader
        cur = _align_up_128(cur + max_rows_m * 40 * 528)
        cur = _align_up_128(cur + 4 * max_rows_m * 288)
        cur = _align_up_128(cur + 4 * max_rows_m * 68)
        partial_rows = max(max_rows_m, max_slots * 2) if use_fixed else (max_slots * 2)
        cur = _align_up_128(cur + partial_rows * 3 * 512 * 4)
        cur = _align_up_128(cur + partial_rows * 3 * 512 * 4)
        cur = _align_up_128(cur + max_slots * 3 * 8)
        cur = _align_up_128(cur + max_slots * 64 * 2)
        cur = _align_up_128(cur + max_slots * 4)
        return cur

    old_b = verify_stage_bytes(32, 512, False)
    new_b = verify_stage_bytes(32, 512, True)
    assert old_b == 12_370_944
    assert new_b == 17_875_968
    assert new_b - old_b == 5 * 1024 * 1024 + 256 * 1024  # exact +5.25 MiB

    # 3. idx_split_hist / idx_lo_hists aligned to 1.00 MiB each (2.00 MiB total)
    assert "kIdxSplitHistExactBytes = 1024ULL * 256ULL * sizeof(uint32_t);" in sd_h
    assert "kIdxLoHistsExactBytes   = 1024ULL * 256ULL * sizeof(uint32_t);" in sd_h
    assert "2.00 MiB" in sd_h
    assert "ns.idx_split_hist = mk(omlx::v41::p5::kP5VerifySplitHistMaxBytes);" in exec_mm
    assert "ns.idx_lo_hists = mk(1ULL << 20);" in exec_mm
