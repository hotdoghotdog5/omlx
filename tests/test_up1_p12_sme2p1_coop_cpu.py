# SPDX-License-Identifier: MIT
"""Pure-Python CI verification tests for UP1-P12 (SME2p1 Dual-Kernel + 21/41-CB Coop Protocol).

Gate 4 CI Hygiene:
  - ZERO macOS-only .so / MLX / Metal imports
  - ZERO test skip markers
  - Verifies exact UP-1 v3 mathematical laws, CB plan invariants, and source-level safety contracts.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SME_H = NATIVE_ROOT / "runtime" / "v41_sme2p1_moe_engine.h"
SME_CPP = NATIVE_ROOT / "runtime" / "v41_sme2p1_moe_engine.cpp"
SCHED_H = NATIVE_ROOT / "runtime" / "v41_coop_metal41_scheduler.h"
SCHED_MM = NATIVE_ROOT / "runtime" / "v41_coop_metal41_scheduler.mm"
P3_METAL = NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal"
P3_DISP_MM = NATIVE_ROOT / "moe" / "moe_dispatch.mm"
MODEL_EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
PROBE_MM = NATIVE_ROOT / "probes" / "probe_coop_metal41_spec.mm"
BUILD_EXT_PY = NATIVE_ROOT / "runtime" / "build_ext.py"


def _expected_fmopa_sqnr_db(k_chunk: int) -> float:
    u = 2.0 ** (-11)
    return 10.0 * math.log10(6.0 / (u * u * k_chunk))


def _compute_pow2_shift(amax: float, k_chunk: int, w_max: float) -> int:
    if not math.isfinite(amax) or amax <= 0.0:
        return 0
    cap = 49152.0 / (k_chunk * w_max)
    if amax <= cap:
        return 0
    return int(math.ceil(math.log2(amax / cap)))


def test_fmopa_zah_true_1step_sqnr_matches_v3():
    # Corrects the +11.2 dB bug in Stage 1 analyze_smopa_sqnr_kld_and_models.py:145-147
    assert abs(_expected_fmopa_sqnr_db(256) - 49.93) < 0.02
    assert abs(_expected_fmopa_sqnr_db(512) - 46.92) < 0.02
    assert abs(_expected_fmopa_sqnr_db(1024) - 43.90) < 0.02


def test_c4_113_128_and_b2_exact_ieee_fp16_representable():
    # E2M1 positive magnitudes
    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    f16_min_normal = 2.0 ** (-14)
    f16_max_normal = 65504.0
    # C4 [113..128]: true scale = 2^(sc - 127) -> min non-zero 0.5 * 2^-14 = 2^-15 (exact FP16 subnormal),
    # max 6.0 * 2^1 = 12.0 (exact FP16 normal). Shifting by s_w=16 puts ALL non-zero values >= 2^-11 normal!
    for sc in range(113, 129):
        for v in e2m1:
            if v == 0.0:
                continue
            shifted = v * (2.0 ** (sc - 127 + 4))  # s_w = 2^4 = 16
            assert f16_min_normal <= shifted <= f16_max_normal
    # B2 {119..122} shifted by 2^-3 stays within [0.0625, 6.0] (100% normal FP16)
    for s in range(4):
        for v in e2m1:
            if v == 0.0:
                continue
            shifted = v * (2.0 ** (s - 3))
            assert 0.0625 <= shifted <= 6.0


def test_overflow_proof_pow2_shift_bounds_fp16_product():
    for kc in (256, 512, 1024):
        for w_max in (0.75, 6.0, 12.0):
            for amax in (1.0, 10.0, 100.0, 1000.0, 10000.0):
                e = _compute_pow2_shift(amax, kc, w_max)
                scaled_max = amax * (2.0 ** (-e))
                assert kc * scaled_max * w_max <= 49152.0001
                assert kc * scaled_max * w_max < 65504.0


def test_smstart_smstop_mandatory_v0_v31_clobbers_and_sme2p1():
    src = SME_CPP.read_text()
    # Every asm block containing smstart or smstop MUST carry full v0..v31 clobbers
    blocks = re.findall(r"__asm__\s+volatile\((.*?)\);", src, flags=re.DOTALL)
    sm_blocks = [b for b in blocks if ("smstart" in b or "smstop" in b)]
    assert len(sm_blocks) >= 6, f"Expected >=6 smstart/smstop asm blocks, found {len(sm_blocks)}"
    for idx, blk in enumerate(sm_blocks):
        assert ".arch_extension sme2p1" in blk, f"Block {idx} missing .arch_extension sme2p1"
        for reg in range(32):
            assert f'"v{reg}"' in blk, f"Block {idx} missing mandatory clobber v{reg}"
    # movaz must use w12..w15
    movaz_regs = re.findall(r"movaz\s+\{[^}]+\},\s+za\d+h?\.[hs]\[(w\d+),", src)
    assert len(movaz_regs) >= 4
    assert all(r in {"w12", "w13", "w14", "w15"} for r in movaz_regs)


def test_dispatch_apply_cluster_dlsym_has_no_leading_underscore():
    src = SME_CPP.read_text()
    assert 'dlsym(RTLD_DEFAULT, "dispatch_apply_cluster")' in src
    assert 'dlsym(RTLD_DEFAULT, "_dispatch_apply_cluster")' not in src


def test_no_unreachable_8sigma_2pct_trigger_and_uses_l1_mad_proxy():
    src_h = SME_H.read_text()
    src_c = SME_CPP.read_text()
    assert "kSmeDefaultOutlierMult = 10.0f" in src_h
    assert "kSmeSmopaFallbackRho   = 0.004f" in src_h
    assert "compute_l1_mad_outlier_rho" in src_c
    # Confirm we never use the dead 8.0 * sqrt() variance-inflation trigger
    assert "8.0f * std::sqrt" not in src_c
    assert "8.0f * float(std::sqrt" not in src_c


def test_coop_p3_metal_doorbell_and_zero_bfloat_plus_eq():
    metal_src = P3_METAL.read_text()
    assert "struct alignas(128) P3CoopDoorbellLine" in metal_src
    assert "kernel void p3_moe_ring_doorbell" in metal_src
    assert "kernel void p3_moe_count_and_bucket_build_coop" in metal_src
    # Extract our appended UP1-P12 section and confirm ZERO `bfloat +=`
    marker = metal_src.index("UP1-P12: COOPERATIVE CPU(SME2p1)+GPU(NAX)")
    p12_section = metal_src[marker:]
    assert not re.search(r"\bbfloat\d*\s+[^;]*\+\s*=", p12_section)
    assert "memory_order_release" in p12_section


def test_21_and_41_cb_uma_protocol_barriers_and_no_barrier_after_doorbell():
    disp_src = P3_DISP_MM.read_text()
    sched_src = SCHED_MM.read_text()
    exec_src = MODEL_EXEC_MM.read_text()

    # Split scatter -> barrier(Device | ResourceAlias) -> 1-TG ring_doorbell
    assert "MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias" in disp_src
    ring_pos = disp_src.index("setComputePipelineState:pso_ring_doorbell_")
    after_ring = disp_src[ring_pos:ring_pos + 600]
    assert "barrierAfter" not in after_ring
    assert "encode_dispatch_barrier" not in after_ring

    # Trailing barrierAfterStages(Dispatch|Blit, beforeQueueStages: Dispatch|Blit, Device) before ser_ev
    for name, src in (("scheduler", sched_src), ("model_exec", exec_src)):
        assert "barrierAfterStages:(MTLStageDispatch | MTLStageBlit)" in src, name
        assert "beforeQueueStages:(MTLStageDispatch | MTLStageBlit)" in src, name
        assert "visibilityOptions:MTL4VisibilityOptionDevice" in src, name
    assert "signalEvent:" in sched_src and "waitForEvent:" in sched_src
    assert "impl_->coop_scheduler.commit_preencoded_plan(" in exec_src

    # Verify CB plan invariant constants
    assert "wait_cpu_done_before = false" in SME_CPP.read_text()
    assert "barrier_after_doorbell = false" in SME_CPP.read_text()
    assert "trailing_barrier_before_ser_ev = true" in SME_CPP.read_text()
    assert "dmb ish" in SME_CPP.read_text()
    assert "dmb sy" in SME_CPP.read_text()


def test_real_metal41_w07_probe_replaced_metal3_stub():
    src = PROBE_MM.read_text()
    assert "MTLLanguageVersion4_1" in src
    assert "MTLMathModeSafe" in src
    assert "MTL4Compiler" in src
    assert "MTLResidencySet" in src
    assert "MTLResourceHazardTrackingModeUntracked" in src
    assert "AppleT6050dCLPC" in src
    assert "kDirectBf16YBytes" in src
    assert "w07_ring_doorbell" in src
    assert "on_cpu_after_doorbell" in src
    # No stale Metal-3 compile flag or 42 MiB stub
    assert "-mcpu=apple-m4" not in src
    assert "42u * 1024u * 1024u" not in src


def test_build_ext_wires_p12_sources():
    src = BUILD_EXT_PY.read_text()
    assert '"v41_sme2p1_moe_engine.cpp"' in src
    assert '"v41_coop_metal41_scheduler.mm"' in src


def test_audit_fixes_regression_guards():
    exec_src = MODEL_EXEC_MM.read_text()
    sme_src = SME_CPP.read_text()
    sched_src = SCHED_MM.read_text()
    metal_src = P3_METAL.read_text()
    probe_rt2 = NATIVE_ROOT / "probes" / "probe_rt2_d3_fmopa_vs_smopa.cpp"
    w07_test = REPO_ROOT / "tests" / "test_up1_p12_w0_7_coop_gpu.py"

    # Finding 1: host .contents pointers ONLY (never gpuAddress cast to host pointer)
    assert "reinterpret_cast<const uint32_t*>(lwp_c.w13_moe_tiles)" not in exec_src
    assert "reinterpret_cast<const uint32_t*>(lwp_c.w2_moe_tiles)" not in exec_src
    assert "ob_c.w13_tiles.contents" in exec_src
    assert "ob_c.w2_tiles.contents" in exec_src

    # Finding 2: authoritative cpu_mask + ecounts[e] >= 16u shared between GPU & CPU
    assert "ecounts[e] >= 16u" in exec_src
    assert "select_cpu_experts(" in exec_src
    assert "const bool is_cpu = (req_cpu && c >= 16u);" in metal_src
    assert "mem_flags::mem_device" in metal_src

    # Finding 3 & 4: real SME2p1 kernels, hoisted LUTI4+fmul (128/128 blocks), non-zero strides, standalone probe
    assert "sme2_luti4_fmul_decode_b2_tile_f16" in sme_src
    assert "run_gemm_fmopa_zah_pc" in sme_src
    assert "run_gemm_smopa_b2_pc" in sme_src
    assert probe_rt2.is_file()

    # Finding 5: B2 escape weight clipping guard in dot_smopa_in_l1d_omega
    assert "kMaxInt8Norm" in sme_src
    assert "row_has_b2_escape_over_122" in sme_src

    # Finding 6: routed through CoopMetal41Scheduler with QOS_CLASS_USER_INTERACTIVE
    assert "impl_->coop_scheduler.begin_preencoded_plan(" in exec_src
    assert "impl_->coop_scheduler.commit_preencoded_plan(" in exec_src
    assert "QOS_CLASS_USER_INTERACTIVE" in sched_src

    # Finding 7: non-silent CLPC assert + --dmb-sy + --cpu-budget + --mode=gate2-kld
    w07_src = w07_test.read_text()
    assert 'assert data["clpc_found"] is True' in w07_src
    assert "--dmb-sy" in w07_src
    assert "--cpu-budget=" in w07_src
    assert "--mode=gate2-kld" in w07_src

    # Finding 8: SIGILL + sigsetjmp guard on probe_smstart_canary
    canary_start = sme_src.index("bool probe_smstart_canary()")
    canary_body = sme_src[canary_start:canary_start + 1400]
    assert "sigaction(SIGILL" in canary_body
    assert "sigsetjmp(g_sigill_jmp" in canary_body

    # Round 2 guards: !use_lossless_ced gate, abort_preencoded_plan on ring.overflowed,
    # 0xFF escape sentinel, apples-to-apples LUTI4 transpose in bench, FP64 ref + 14S2 CSR in gate2-kld
    assert "!use_lossless_ced" in exec_src[exec_src.index("use_p12_coop"):exec_src.index("use_p12_coop") + 260]
    ovf_end = exec_src.index("during single-CB encoding (aborted before GPU commit)")
    ovf_start = exec_src.rindex("if (ring.overflowed)", 0, ovf_end)
    assert "abort_preencoded_plan();" in exec_src[ovf_start:ovf_end]
    assert "row_all[gkg] != 0xFFu" in sme_src
    assert "transpose_decoded_64x256_to_f16_panels(\n                            dec16k," in sme_src
    probe_src = PROBE_MM.read_text()
    assert r'\"fp64_exact\"' in probe_src
    assert r'\"b2_sparse_dir_tested\": true' in probe_src
