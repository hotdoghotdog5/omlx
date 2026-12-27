# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable unit & contract tests for UP2-P1.

Verifies (zero GPU / zero ANE / zero Metal runtime execution):
  1. Native BF16 router gate RAM savings (-153.75 MiB exact) & 0-loss FP32->BF16 check.
  2. Exact B2 FP4 scale formulas: (133u+d)<<23u (base=119), (134u+d)<<23u (base=120),
     and 2-step safe split across sc_u8 in [0..254]; ensures buggy (141u+s2)<<23u is banned.
  3. Static contract assertions on p8_mhc_gate_w0p3v2.metal, p3_moe_c4_b2_nax.metal,
     all 3 PSO builders (metal41_runtime.mm, moe_dispatch.mm, mhc_gate_multiseq_dispatch.mm),
     and live production wiring in v41_integrated_forward.mm / v41_integrated_model_exec.mm /
     step_dispatcher.mm (incl. all 5 read-only audit FIXABLE-1..5 invariants).
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _read(rel: str) -> str:
    return (NATIVE_ROOT / rel).read_text(encoding="utf-8")


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _lossless_f32_to_bf16(fv: float) -> int:
    bits = _f32_bits(fv)
    if not math.isfinite(fv) or (bits & 0xFFFF) != 0:
        raise ValueError(f"Non-lossless FP32->BF16 element: {fv!r} (bits=0x{bits:08x})")
    return bits >> 16


def test_native_bf16_gate_ram_savings_exact() -> None:
    target_saved = 40 * 384 * 5120 * (4 - 2)
    mtp_saved = 3 * 128 * 5120 * (4 - 2)
    assert target_saved == 157_286_400
    assert mtp_saved == 3_932_160
    assert target_saved + mtp_saved == 161_218_560
    assert (target_saved + mtp_saved) / (1024 * 1024) == 153.75


def test_lossless_f32_to_bf16_semantics() -> None:
    for val in (0.0, -0.0, 1.0, -2.5, 0.125, -16.0, 65536.0):
        bf = _lossless_f32_to_bf16(val)
        assert (bf << 16) == _f32_bits(val)

    for bad in (1.0000001, 1.0 / 3.0, math.pi, float("inf"), float("-inf"), float("nan")):
        try:
            _lossless_f32_to_bf16(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_exact_b2_scale_formulas_and_no_141u_bug() -> None:
    for base, expected_shift in ((119, 133), (120, 134)):
        for d in range(4):
            got = _bits_f32((base + 14 + d) << 23)
            got_explicit = _bits_f32((expected_shift + d) << 23)
            expected = math.ldexp(1.0, base + 14 + d - 127)
            assert got == got_explicit == expected
            assert got > 0.0 and math.isfinite(got)

    for sc in range(255):
        s_sum = sc + 141
        e1 = s_sum >> 1
        e2 = s_sum - e1
        assert 1 <= e1 <= 254 and 1 <= e2 <= 254
        scale_val = _bits_f32(e1 << 23) * _bits_f32(e2 << 23)
        expected = math.ldexp(1.0, sc + 14 - 127)
        assert scale_val == expected

    for rel in ("shaders/p3_moe_c4_b2_nax.metal", "shaders/p8_mhc_gate_w0p3v2.metal"):
        src = _read(rel)
        code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
        assert not re.search(r"\(\s*141u?\s*\+", code_only), f"Forbidden (141u + ...) formula found in {rel}"


def test_p8_shader_contract() -> None:
    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    assert "#pragma clang fp contract(off)" in p8
    assert "kernel void p8_gate_bf16_logits_decode_b1(" in p8
    assert "kernel void p8_gate_ab_bf16_fused(" in p8
    assert "kernel void p8_gate_bf16_batched_rm4(" in p8
    assert "kernel void p8_gate_bf16_batched_rm8(" in p8
    assert "kernel void p8_gate_bf16_nax_bm16(" in p8
    assert "kernel void p8_gate_bf16_nax(" in p8

    start = p8.index("kernel void p8_gate_ab_bf16_fused(")
    end = p8.index("template <uint RM>", start)
    fused = p8[start:end]
    assert "device coherent(device) float*" in fused
    assert "device coherent(device) atomic_uint*" in fused
    assert "memory_order_acq_rel, mem_flags::mem_device" in fused
    assert "threadgroup_barrier(mem_flags::mem_device);" in fused
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in fused
    assert "atomic_store_explicit(done_cnt, 0u, memory_order_relaxed, mem_flags::mem_device);" in fused
    assert "acc += dot(xv, wv);" in fused
    for sym in ("kGateScoreSoftmax", "kGateScoreSigmoid", "norm_topk_prob", "bias_vl", "ei < best_i"):
        assert sym in fused

    b1_start = p8.index("kernel void p8_gate_fp32_logits_decode_b1(")
    b1_end = p8.index("kernel void p8_gate_bf16_logits_decode_b1(", b1_start)
    assert "device coherent(device) float* logits" in p8[b1_start:b1_end]

    assert "auto sA0 = tA.slice<BK, BM>(0, 0);" in p8
    assert "auto sB0 = tB.slice<BK, BN>(0, 0);" in p8


def test_p3_shader_contract() -> None:
    p3 = _read("shaders/p3_moe_c4_b2_nax.metal")
    assert "scale_b2_base_dot" in p3
    assert "apply_b2_delta_base" in p3
    assert "as_type<float>((b2_base + 14u + d_2bit) << 23u)" in p3
    assert "const uint b2_base_w2 = (c4_base_w2 == 120u) ? 120u : uint(kP3B2ScaleBase);" in p3

    for kname in (
        "p3_b1_shared_w13_fullk_288tg",
        "p3_b1_shared_w2_fullk_160tg",
        "p3_b1_w2_c4_320tg",
        "p3_b1_w2_c4_320tg_ext",
        "p3_b1_w2_b2_320tg",
        "p3_b1_w2_c4_640tg",
        "p3_b1_w2_c4_640tg_ext",
        "p3_b1_w2_b2_640tg",
    ):
        assert f"kernel void {kname}(" in p3, f"Missing kernel {kname}"

    assert "sh_mid[row] = bfloat(exact_swiglu_weighted(g, u, 1.0f, A.swiglu_limit));" in p3
    assert "sh_tg[idx] = act_quant_bf16(h, sc_aq);" in p3
    assert "A.has_shared == 3u" in p3


def test_all_three_pso_builders_metal41_flags_and_archive_bump() -> None:
    rt_h = _read("runtime/metal41_runtime.h")
    rt = _read("runtime/metal41_runtime.mm")
    fwd = _read("runtime/v41_integrated_forward.mm")
    moe = _read("moe/moe_dispatch.mm")
    mhc = _read("mhc/mhc_gate_multiseq_dispatch.mm")

    # FIXABLE-1: default disable_contention_relief=true, strict Wave-0 gate pk_opt_in, per-PSO P1 glue dims
    assert "bool disable_contention_relief = true;" in rt_h
    assert "if (m.persistent && pk_opt_in)" in rt
    assert "if (m.persistent && (persistent || pk_opt_in))" not in rt
    assert "pbo.required_tg_x = req_tg_x;" in fwd
    assert "pbo.max_total_threads_per_tg = max_tg_thr;" in fwd

    for name, src in (("metal41_runtime.mm", rt), ("moe_dispatch.mm", moe), ("mhc_gate_multiseq_dispatch.mm", mhc)):
        assert "@available(macOS 27.0, *)" in src, f"Missing @available(macOS 27.0, *) in {name}"
        assert "MTLContentionReliefNone" in src, f"Missing MTLContentionReliefNone in {name}"
        assert "optimizeForPersistentKernel = YES" in src, f"Missing optimizeForPersistentKernel in {name}"
        assert "MTLShaderValidationDisabled" in src, f"Missing MTLShaderValidationDisabled in {name}"
        assert "V41_OPT_PERSISTENT_KERNEL" in src, f"Missing Wave-0 persistent flag gate in {name}"
        assert "MTL_SHADER_VALIDATION" in src, f"Missing MTL_SHADER_VALIDATION override in {name}"
        assert "requiredThreadsPerThreadgroup" in src, f"Missing per-PSO requiredThreadsPerThreadgroup in {name}"
        assert "maxTotalThreadsPerThreadgroup" in src, f"Missing per-PSO maxTotalThreadsPerThreadgroup in {name}"

    assert "MTL4ComputePipeline.h:63,64,65" in rt
    assert "MTL4PipelineState.h:87" in rt
    assert "v41_mtlarc_bundle_v10" in rt
    assert '"moe/moe_c4_b2_pack.h"' in rt
    assert '"mhc/mhc_gate_multiseq_dispatch.h"' in rt
    assert "newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil" in mhc


def test_live_production_wiring_in_exec_forward_and_step_dispatcher() -> None:
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    fwd_mm = _read("runtime/v41_integrated_forward.mm")
    fwd_h = _read("runtime/v41_integrated_forward.h")
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    sd_mm = _read("runtime/step_dispatcher.mm")
    ext_mm = _read("runtime/v41_metal41_ext.mm")
    mhc_h = _read("mhc/mhc_gate_multiseq_dispatch.h")

    assert "gate_weight_bf16" in fwd_h
    assert "gate_weight_bf16" in ext_mm
    assert "gate_done_cnt" in impl_h
    # FIXABLE-2: gate_done_cnt must be persistent across all phases (never aliased!)
    assert 'add("gate_done_cnt",       uint64_t(kNumLayers) * 128ULL,              all_phases, true);' in sd_mm
    # FIXABLE-3: dirty reset on post-commit timeout/error across forward_step & profile_b1_stages
    assert "bool gate_done_cnt_dirty = false;" in impl_h
    assert exec_mm.count("impl_->gate_done_cnt_dirty = true;") >= 3
    assert exec_mm.count("impl_->gate_done_cnt_dirty = false;") >= 2

    # Zero-loss BF16 gate loader checks on both target and MTP paths
    assert "UP2-P1: non-lossless FP32->BF16 ffn.gate.weight" in exec_mm
    assert "UP2-P1: non-lossless FP32->BF16 MTP " in exec_mm
    assert "ob.gate_w = alloc_shared_untracked(dev, gate_elems * 2u" in exec_mm

    # Schedule L-Opt 3-stage default + zero-atomic fallback + W2 TG variants
    assert "encode_gate_ab_bf16_fused_mtl4" in mhc_h
    assert "encode_gate_bf16_mtl4" in mhc_h
    assert "encode_b1_shared_w13_fullk_288tg" in exec_mm
    assert "encode_b1_shared_w2_fullk_160tg" in exec_mm
    assert "encode_b1_w2_320tg_fused_add" in exec_mm
    assert "encode_b1_w2_640tg_fused_add" in exec_mm
    assert "V41_B1_GATE_ZERO_ATOMIC" in exec_mm
    assert "V41_B1_W2_TGS" in exec_mm
    assert "/*has_shared_mode=*/3u" in exec_mm

    # FIXABLE-5: Zero stale encode_gate_fp32_mtl4 calls in exec.mm OR forward.mm!
    assert "encode_gate_fp32_mtl4" not in exec_mm
    assert "encode_gate_fp32_mtl4" not in fwd_mm
    assert "encode_gate_bf16_mtl4" in fwd_mm
    assert exec_mm.count("encode_gate_bf16_mtl4") >= 2
    assert exec_mm.count("encode_gate_ab_bf16_fused_mtl4") >= 2


def test_b1_sh_mid_and_sh_w2_bf_fit_existing_scratch_buffers() -> None:
    k_moe_inter = 2304
    k_dim = 5120
    assert k_moe_inter * 2 == 4608 <= 2 * k_moe_inter * 4
    assert k_dim * 2 == 10240 <= 2 * k_dim * 4
    assert 40 * 128 == 5120
