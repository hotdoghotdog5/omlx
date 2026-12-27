# SPDX-License-Identifier: MIT
"""Pure-CPU verification of PR-ABI-1: Canonical Next-Pillars v3 Shared ABI Base.

Strictly Phase A (ZERO Metal GPU / ANE / MLX execution):
  1. Verifies Python EXPECTED_ABI_CONSTANTS in metal41_engine.py (NP-1..NP-10).
  2. Compiles and runs a standalone C++20 -Wall -Wextra -Werror ABI verifier checking
     every struct size/align/offsetof, constant value, and all 256 (w13, w2) combinations
     of v41_pack_moe_scale_mode / v41_unpack_moe_scale_mode_w13 / v41_unpack_moe_scale_mode_w2.
  3. Verifies static wiring in modified ObjC++ dispatchers & Metal 4.1 shaders:
     (Note: native _v41_metal41_ext.abi_info() parity lives in GPU-marked
     tests/test_o3b_wt1c_dspark_q4_mtp.py so this suite has zero Linux skips.)
     - moe_dispatch.mm: encode_batched_with_shared_w2, encode_w2_fp32_verify
     - v41_integrated_model_exec.mm: ensure_forward_scratch_impl,
       load_dspark_mtp_from_safetensors, dspark_append_context,
       step_speculative_verify_and_draft
     - p3_moe_c4_b2_nax.metal: p3_moe_count_and_bucket_build, p3_moe_direct_m16_build
     - p9_dspark_q4_mtp.metal: p9_dspark_verify_reject_sample
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41 import metal41_engine

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def test_python_expected_abi_constants_v3_complete() -> None:
    exp = metal41_engine.EXPECTED_ABI_CONSTANTS

    # NP-6: DraftHead MXFP4 g32 full-vocab enum = 3 (enum 2 reserved)
    assert exp["kDraftHeadMxfp4G32FullVocab"] == 3

    # NP-9: 64-slot V41CycleReadout (8,704 B) decoupled from kDraftMaxNeural = 5
    assert exp["kP9DsparkMaxReadoutB"] == 32
    assert exp["kP9DsparkMaxEmitPerRow"] == 64
    assert exp["kVerifyMaxTreeNodes"] == 64
    assert exp["kDraftMaxNeural"] == 5
    assert exp["kP9ReadoutFlagEmptyMask"] == 4
    assert exp["kP9InvalidTokenSentinel"] == -1
    assert exp["sizeof_V41CycleReadout"] == 8704

    # NP-8 x NP-1: 3-slot dspark_conf_logits ring contract outside V41CycleReadout
    assert exp["kDsparkConfLogitsRingSlots"] == 3
    assert exp["kDsparkConfLogitsSlotBytes"] == 1024
    assert exp["sizeof_DsparkWeightPtrs"] == 512

    # PR-ABI-2 (UP2-P2): 10-bucket MoE indirect dispatch + W2_persist triple + packed tiles_pool[1536]
    assert exp["kP3NumBuckets"] == 10
    assert exp["kP3W2IndBase"] == 10
    assert exp["kP3W2PersistIndSlot"] == 20
    assert exp["kP3NumIndirectSlots"] == 21
    assert exp["kP3BucketOffByteOff"] == 256
    assert exp["kP3BucketOffCount"] == 16
    assert exp["kP3IndAllocBytes"] == 320
    assert exp["kP3PackedTilesPoolCap"] == 1536
    assert exp["kP3FlagForceNaxNoMr4"] == 8
    assert exp["kP3FlagHqActiveMask"] == 16
    assert exp["kP3FlagDisableMr1Mr2"] == 32
    assert exp["kP3FlagEnablePersistMixedC8"] == 64
    assert exp["kP3FlagEnablePersist"] == 128
    assert exp["kP3FlagAtomicW2Combine"] == (1 << 30)
    assert exp["sizeof_P3MoeDispatchArgs"] == 256
    assert exp["sizeof_P3B1DispatchArgs"] == 256

    # NP-3: Verify stage/meta cap M = 512 + 128 MiB idx_scores cap
    assert exp["kVerifyMetaCapM"] == 512
    assert exp["kVerifyStageCapM"] == 512
    assert exp["kP5VerifyScoresMaxBytes"] == 128 * 1024 * 1024

    # NP-1: reserve_ahead_tokens @ offset 40 in V41VerifyCommitArgs + 3x8192 freed ring
    assert exp["kFreedPagesRingSlots"] == 3
    assert exp["kFreedPagesRingCap"] == 8192
    assert exp["sizeof_V41VerifyCommitArgs"] == 128

    # NP-10: L39 W2 B2 base=120, 24/32 residency map
    assert exp["kL39W2B2Base"] == 120
    assert exp["kV3ResidencyActiveSets"] == 24
    assert exp["kV3ResidencySpareSets"] == 8
    assert exp["kLazyKvSet0Slabs"] == 3
    assert exp["kLazyKvSet1Slabs"] == 2
    assert exp["kIdxStateMergedSetId"] == 22
    assert exp["kRuntimeScratchSetId"] == 24


def test_cpp20_abi_headers_and_moe_scale_mode_helpers() -> None:
    """Compile and run pure-CPU C++20 -Wall -Wextra -Werror verifier against canonical headers."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++20 compiler available on PATH")
    assert cxx is not None

    cpp_src = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"
#include "dspark/dspark_pack.h"
#include "statepool/decode_attn_dispatch.h"
#include "indexer/indexer_w0p1v2_dispatch.h"

static_assert(kDraftHeadMxfp4G32FullVocab == 3u, "NP-6 enum must be 3u");
static_assert(kP9DsparkMaxEmitPerRow == 64u && kVerifyMaxTreeNodes == 64u, "NP-9 64u");
static_assert(kDraftMaxNeural == 5u, "NP-9 kDraftMaxNeural == 5u");
static_assert(kP9ReadoutFlagEmptyMask == 4u && kP9InvalidTokenSentinel == -1, "NP-9 sentinel");
static_assert(sizeof(V41CycleReadout) == 8704u && alignof(V41CycleReadout) == 128u, "NP-9 readout size");
static_assert(offsetof(V41CycleReadout, emitted_tokens) == 128u, "emitted_tokens off");
static_assert(offsetof(V41CycleReadout, conf_logits) == 8320u, "conf_logits off");
static_assert(offsetof(V41CycleReadout, slot_pos_after) == 8448u, "slot_pos_after off");
static_assert(offsetof(V41CycleReadout, active_slots) == 8576u, "active_slots off");
static_assert(offsetof(V41CycleReadout, dspark_ring_head) == 8640u, "dspark_ring_head off");
static_assert(kDsparkConfLogitsRingSlots == 3u && kDsparkConfLogitsSlotBytes == 1024u, "NP-8x1 ring");
static_assert(sizeof(DsparkWeightPtrs) == 512u && offsetof(DsparkWeightPtrs, conf_logits_ring_ptr) == 160u, "NP-8x1 ptr");
static_assert(kP3NumBuckets == 10u && kP3W2IndBase == 10u && kP3W2PersistIndSlot == 20u && kP3NumIndirectSlots == 21u, "PR-ABI-2 buckets");
static_assert(kP3BucketOffByteOff == 256u && kP3IndAllocBytes == 320u && kP3PackedTilesPoolCap == 1536u, "PR-ABI-2 layout");
static_assert(kP3FlagForceNaxNoMr4 == 8u && kP3FlagHqActiveMask == 16u && kP3FlagDisableMr1Mr2 == 32u && kP3FlagEnablePersistMixedC8 == 64u && kP3FlagEnablePersist == 128u, "L3-right flags 3..7");
static_assert(kP3FlagAtomicW2Combine == (1u << 30), "TB-4 relocated flag");
static_assert(sizeof(P3MoeGateBFusedArgs) == 64u && alignof(P3MoeGateBFusedArgs) == 16u, "PR-ABI-2 fused GateB args");
static_assert(sizeof(P3MoeDispatchArgs) == 256u && offsetof(P3MoeDispatchArgs, flags) == 184u, "NP-4/UP6-P3 args");
static_assert(sizeof(P3B1DispatchArgs) == 256u && offsetof(P3B1DispatchArgs, scale_mode_w13) == 172u && offsetof(P3B1DispatchArgs, scale_mode_w2) == 176u, "UP6-P3 B1 args");
static_assert(offsetof(LayerWeightPtrs, moe_scale_mode_w2) == 453u && sizeof(LayerWeightPtrs) == 512u, "PR-ABI-UP6 moe_scale_mode_w2");
static_assert(kVerifyStageCapM == 512u, "NP-3 cap M");
static_assert(kP5VerifyScoresMaxBytes == (128ULL << 20), "NP-3 scores max bytes");
static_assert(omlx::v41::p5::kP5VerifyScoresMaxBytes == kP5VerifyScoresMaxBytes, "indexer alias");
static_assert(kFreedPagesRingSlots == 3u && kFreedPagesRingCap == 8192u, "NP-1 freed ring");
static_assert(sizeof(V41VerifyCommitArgs) == 128u && offsetof(V41VerifyCommitArgs, reserve_ahead_tokens) == 40u, "NP-1 reserve_ahead");
static_assert(kL39W2B2Base == 120u && kL39W2LayerIdx == 39u, "NP-10 L39 W2 B2 base");
static_assert(kV3ResidencyActiveSets == 24u && kV3ResidencySpareSets == 8u, "NP-10 24/32");
static_assert(kLazyKvSet0Slabs == 3u && kLazyKvSet1Slabs == 2u, "NP-10 lazy kv slabs");
static_assert(kIdxStateMergedSetId == 22u && kRuntimeScratchSetId == 24u, "NP-10 set ids");

int main() {
    // Exhaustive roundtrip across all 256 (w13, w2) nibble pairs for NP-10 helpers.
    for (uint32_t w13 = 0u; w13 < 16u; ++w13) {
        for (uint32_t w2 = 0u; w2 < 16u; ++w2) {
            const uint32_t packed = v41_pack_moe_scale_mode(w13, w2);
            const uint32_t got_w13 = v41_unpack_moe_scale_mode_w13(packed);
            const uint32_t got_w2 = v41_unpack_moe_scale_mode_w2(packed);
            assert(got_w13 == w13);
            if (w2 != 0u) {
                assert(got_w2 == w2);
            } else {
                assert(got_w2 == w13);
            }
        }
    }
    // Concrete L39 split check: W13 = C4 (1u), W2 = B2 (2u) -> packed 0x21
    const uint32_t l39 = v41_pack_moe_scale_mode(1u, kMoeScaleB2RegBmM2O1);
    assert(l39 == 0x21u);
    assert(v41_unpack_moe_scale_mode_w13(l39) == 1u);
    assert(v41_unpack_moe_scale_mode_w2(l39) == 2u);
    std::printf("PASS_PR_ABI_1_CPP20 sizeof_ro=%zu packed_l39=0x%x\n", sizeof(V41CycleReadout), l39);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="pr_abi_1_cpp_") as td:
        src_path = Path(td) / "verify_pr_abi_1.cpp"
        bin_path = Path(td) / "verify_pr_abi_1"
        src_path.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_PR_ABI_1_CPP20 sizeof_ro=8704 packed_l39=0x21" in r.stdout


def test_modified_native_dispatchers_and_shaders_wired_to_v3_abi() -> None:
    """Verify modified ObjC++ dispatchers & Metal 4.1 shaders use canonical v3 ABI symbols (0 hardcoded legacy counts)."""
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "encode_batched_with_shared_w2" in moe_mm
    assert "encode_w2_fp32_verify" in moe_mm
    assert "kP3W2IndBase + uint32_t(b)" in moe_mm
    assert "uint32_t(5 + b)" not in moe_mm

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    for sym in (
        "ensure_forward_scratch_impl",
        "run_forward_step_locked",
        "load_dspark_mtp_from_safetensors",
        "dspark_append_context",
        "step_speculative_verify_and_draft",
        "set_conf_logits_ring_ptr",
    ):
        assert sym in exec_mm
    assert "kDraftHeadMxfp4G32FullVocab" in exec_mm
    assert "kDraftMaxNeural" in exec_mm
    assert "kDsparkConfLogitsRingSlots" in exec_mm

    # Invariant: transactional verify staging/merge/unpack uses kVerifyStageCapM (512u),
    # while save_verify_state keeps M > kVerifyCaptureCapM (256u) matching verify_raw_kv/verify_raw_gate.
    assert "transactional_verify=true requires M <= 512" in exec_mm
    assert "if (M > kVerifyCaptureCapM)" in exec_mm
    assert "sv.dst_row_cap = kVerifyStageCapM;" in exec_mm
    assert "sv.dst_row_cap = kVerifyCaptureCapM;" not in exec_mm
    assert "uint64_t(kv_src) * uint64_t(kVerifyStageCapM) * uint64_t(kCompRowBytes)" in exec_mm
    assert "uint64_t(kv_src) * uint64_t(kVerifyStageCapM) * uint64_t(kIdxRowBytes)" in exec_mm
    assert "uint64_t(kv_src) * uint64_t(kVerifyCaptureCapM) * uint64_t(kCompRowBytes)" not in exec_mm
    assert "uint64_t(kv_src) * uint64_t(kVerifyCaptureCapM) * uint64_t(kIdxRowBytes)" not in exec_mm

    # Invariant: single contiguous 3,072 B dspark_conf_logits_ring (NP-8 RT1-D5-05 / SD-01:
    # Step 2 buffer(10) retired to conf_logits_unused + dummy_addr; multi-depth [B,K] read from ring[cycle_slot]).
    assert "dspark_conf_logits_ring = mk(size_t(kDsparkConfLogitsRingSlots) * size_t(kDsparkConfLogitsSlotBytes))" in exec_mm
    assert "cur_conf_logits_addr" in exec_mm
    assert "dummy_addr, // NP-8: buffer(10) conf_logits_unused" in exec_mm
    assert "prev_conf_logits_addr" not in exec_mm
    dspark_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8")
    assert "void DsparkQ4Dispatcher::set_conf_logits_ring_ptr(uint64_t gpu_addr)" in dspark_mm
    assert "impl_->weights.conf_logits_ring_ptr = gpu_addr;" in dspark_mm
    assert "conf_logits_unused_addr" in dspark_mm

    p3_metal = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "kernel void p3_moe_count_and_bucket_build" in p3_metal
    assert "kernel void p3_moe_direct_m16_build" in p3_metal
    assert "kP3NumIndirectSlots * kP3IndirectStrideU32" in p3_metal
    assert "kP3W2IndBase + b" in p3_metal
    assert "(5u + b) * 3u" not in p3_metal

    p5_metal = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    assert "p5_key_ptr(" in p5_metal
    assert "const uint32_t ms_pt = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;" in p5_metal
    assert "(ulong(kv_src_idx) * ulong(ms_pt) + ulong(slot_id))" in p5_metal
    assert "ulong(kMaxBatch)" not in p5_metal
    assert "ulong(mb)" not in p5_metal

    p1_metal = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    assert "sp->max_batch > 0u && sp->max_batch <= kMaxBatch && slot_id < sp->max_batch" in p1_metal

    p9_metal = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    assert "kernel void p9_dspark_verify_reject_sample" in p9_metal
    assert "conf_logits_unused" in p9_metal
    assert "conf_logits_step0[" not in p9_metal
    assert "sh_emitted[kP9DsparkMaxEmitPerRow]" in p9_metal
    assert "sh_emitted[8]" not in p9_metal

    # Invariant: step_dispatcher.mm reserves 3 x 8192 SPSC freed_pages_ring (verified via static_assert)
    # and v41_metal41_abi.h does not retain stale ~12.4 MiB wording.
    abi_h = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    assert "uint64_t(kFreedPagesRingSlots) * (sizeof(V41GpuFreedPagesRingHeader) + uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry)) == 197760ULL" in abi_h
    assert "~12.4 MiB" not in abi_h
    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8")
    assert "uint64_t(kFreedPagesRingSlots) * sizeof(V41GpuFreedPagesRingHeader)" in sd_mm
    assert "uint64_t(kFreedPagesRingSlots) * uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry)" in sd_mm
    assert "for (uint32_t s = 0; s < kFreedPagesRingSlots; ++s)" in sd_mm
    sd_h = (NATIVE_ROOT / "runtime" / "step_dispatcher.h").read_text(encoding="utf-8")
    assert "explicit StepDispatcher(" in sd_h
    assert "compute_verify_stage_buffer_bytes(32, 512)" in sd_h
    assert "V41FreedPageEntry[8192]" in sd_h


def test_audit_real_code_r7_r20_r21_coverage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exercise AST int evaluator, R7 multi-header ABI-Lean sync, R20 bfloat +=, and R21 verify stage stride."""
    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "formal.audit_real_code", audit)
    spec.loader.exec_module(audit)

    # 0. Exhaustive AST evaluator branch coverage (unary, binary, unsupported ops/nodes)
    env = {"kA": 16, "kB": 3}
    assert audit._safe_eval_int_expr("+kA", env) == 16
    assert audit._safe_eval_int_expr("-kB", env) == -3
    assert audit._safe_eval_int_expr("~0", env) == -1
    assert audit._safe_eval_int_expr("(kA + 4) - 2", env) == 18
    assert audit._safe_eval_int_expr("(kA * 2) // 4", env) == 8
    assert audit._safe_eval_int_expr("(1 << kB) | (kA >> 2)", env) == 12
    assert audit._safe_eval_int_expr("2 ** kB", env) == 8
    for bad_expr in ("not 1", "kA ^ 1", "'str'", "f(1)", "2 ** -1"):
        with pytest.raises(ValueError):
            audit._safe_eval_int_expr(bad_expr, env)

    # 1. Clean repo passes R7, R16, R20, and R21 with 0 findings
    assert audit.check_r7_abi_lean_sync(REPO_ROOT) == []
    assert audit.check_r16_shader_bounds_guards(REPO_ROOT) == []
    assert audit.check_r20_no_metal_bfloat_plus_eq(REPO_ROOT) == []
    assert audit.check_r21_verify_stage_stride_match(REPO_ROOT) == []

    # 2. Missing headers/files return empty safely
    assert audit.check_r7_abi_lean_sync(tmp_path) == []
    assert audit.check_r21_verify_stage_stride_match(tmp_path) == []

    # 3. Synthetic R7: multi-header + expression + drift + bad expr fallback
    inc_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "include"
    moe_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "moe"
    lean_dir = tmp_path / "formal" / "lean" / "V41Formal"
    inc_dir.mkdir(parents=True)
    moe_dir.mkdir(parents=True)
    lean_dir.mkdir(parents=True)
    (inc_dir / "v41_metal41_abi.h").write_text(
        "V41_CONSTEXPR uint32_t kBase = 4u;\n"
        "V41_CONSTEXPR uint32_t kDerived = 2u * kBase;\n"
        "V41_CONSTEXPR uint32_t kBadExpr = kUnknownSym + 1u;\n",
        encoding="utf-8",
    )
    (moe_dir / "moe_c4_b2_pack.h").write_text(
        "V41_CONSTEXPR uint32_t kBuckets = 7u;\n",
        encoding="utf-8",
    )
    (lean_dir / "Test.lean").write_text(
        "def kBase : Nat := 4\n"
        "def kDerived : Nat := 2 * kBase\n"
        "def kBuckets : Nat := 5\n"
        "def kBadLean : Nat := kMissing + 1\n",
        encoding="utf-8",
    )
    r7_findings = audit.check_r7_abi_lean_sync(tmp_path)
    assert len(r7_findings) == 1
    assert r7_findings[0].rule == "R7_ABI_LEAN_CONSTANT_SYNC"
    assert "kBuckets" in r7_findings[0].message

    # 4. Synthetic R20: catches scalar, pointer/array, multi-line params, multiple += per line, and RHS bfloat += while allowing float +=
    sh_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "shaders"
    sh_dir.mkdir(parents=True)
    (sh_dir / "bad_bf.metal").write_text(
        "kernel void k_bad(\n"
        "    device bfloat* param_out [[buffer(0)]],\n"
        "    bfloat param_val [[buffer(1)]],\n"
        "    uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    bfloat acc = param_out[tid];\n"
        "    threadgroup bfloat sh[8];\n"
        "    float ok = 0.0f;\n"
        "    ok += float(acc);\n"
        "    acc += bfloat(1.0f);\n"
        "    param_out[tid] += acc;\n"
        "    ok += 1.0f; param_out[tid] += param_val;\n"
        "    param_val += 1.0f;\n"
        "    sh[tid] += acc;\n"
        "    ok += bfloat(2.0f);\n"
        "}\n",
        encoding="utf-8",
    )
    r20_findings = audit.check_r20_no_metal_bfloat_plus_eq(tmp_path)
    assert len(r20_findings) == 6
    assert all(f.rule == "R20_NO_METAL_BFLOAT_PLUS_EQ" for f in r20_findings)

    # 5. Synthetic R21: catches stale kVerifyCaptureCapM across .mm/.h/.metal files
    rt_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "runtime"
    rt_dir.mkdir(parents=True)
    (rt_dir / "v41_integrated_model_exec.mm").write_text(
        "if (M > kVerifyCaptureCapM) return;\n"
        "\n\n\n\n\n\n"
        "if (req.transactional_verify && M <= kVerifyCaptureCapM) {\n"
        "    sv.dst_row_cap = kVerifyCaptureCapM;\n"
        "}\n",
        encoding="utf-8",
    )
    (rt_dir / "helper.h").write_text(
        "inline constexpr uint32_t kVerifyCaptureCapM = 256u;\n"
        "inline uint64_t bad_off(uint32_t kv) {\n"
        "    return uint64_t(kv) * uint64_t(kVerifyCaptureCapM) * uint64_t(kIdxRowBytes);\n"
        "}\n",
        encoding="utf-8",
    )
    r21_findings = audit.check_r21_verify_stage_stride_match(tmp_path)
    assert len(r21_findings) == 3
    assert all(f.rule == "R21_VERIFY_STAGE_STRIDE_MATCH" for f in r21_findings)

    # 6. Synthetic R16: catches divergent legacy ulong(kMaxBatch) stride AND missing slab_id >= 8u guard (no ternary >= 4u false-pass!)
    (sh_dir / "p5_indexer_w0p1v2.metal").write_text(
        "inline const device uchar* p5_key_ptr(int pos) {\n"
        "    if (pos < 0 || page_idx >= kMaxPagesPerSeq || phys_page < 0 || n_idx_pages_cap == 0u || idx_slab_shift >= 32u) return nullptr;\n"
        "    if (sp->max_batch == 0u || sp->max_batch > kMaxBatch || slot_id >= sp->max_batch) return nullptr;\n"
        "    const uint64_t a = (slab_id >= 4u) ? sp->hi[slab_id - 4u] : sp->lo[slab_id];\n"
        "    const ulong pt_off = ulong(kv_src_idx) * ulong(kMaxBatch);\n"
        "}\n"
        "kernel void p5_index_select_rows_bf16_512() {\n"
        "    if (prm.n_blks > kCandTopKBlocks) return;\n"
        "}\n",
        encoding="utf-8",
    )
    r16_findings = audit.check_r16_shader_bounds_guards(tmp_path)
    assert len(r16_findings) == 2
    assert all(f.rule == "R16_SHADER_BOUNDS_GUARDS" for f in r16_findings)
    assert any("slab_id >= 8u" in f.message for f in r16_findings)
    assert any("ulong(ms_pt)" in f.message for f in r16_findings)


def test_v41_p1_verify_merge_staged_idx_sentinel_and_stride_contract() -> None:
    """Pure-CPU contract & reference parity test for NP-10 atomic max_slots page_table stride + sentinel clear."""
    # Invariant (NP-10): page_table allocation & indexing use sp->max_batch (safe-clamped to [1..kMaxBatch])
    # atomically across state_pool.mm, p1, p2, and p5 (never legacy ulong(kMaxBatch)),
    # and invalid state-pool metadata clears 0xFFFFFFFFu sentinels to 0u before candidate merge.
    clamp_expr = "const uint32_t ms_pt = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;"

    # 1. state_pool.mm allocates page_table using runtime ms / target_slots and offsets via max_slots_locked().
    sp_src = (NATIVE_ROOT / "statepool" / "state_pool.mm").read_text(encoding="utf-8")
    assert "static_cast<uint64_t>(kNumKvSrcLayers) * ms * kMaxPagesPerSeq * sizeof(int32_t)" in sp_src
    assert "static_cast<uint64_t>(kNumKvSrcLayers) * target_slots * kMaxPagesPerSeq * sizeof(int32_t)" in sp_src
    assert "page_table_offset(kv_src_idx, slot_id, logical_page, max_slots_locked())" in sp_src
    assert "page_table_offset(src, s, 0u, cur_ms)" in sp_src
    assert "static_cast<uint64_t>(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq" not in sp_src

    # 2. p1_barriers_common.metal (v41_p1_verify_merge_staged_idx): safe ms_pt clamp + sentinel clearing.
    p1_src = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    marker = "kernel void v41_p1_verify_merge_staged_idx("
    assert marker in p1_src
    body = p1_src.split(marker, 1)[1].split("\n}\n", 1)[0]

    pt_expr = "pt[(ulong(a.kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx)]"
    guard_expr = (
        "need_sp_loop && a.kv_src_idx < kNumKvSrcLayers && sp->page_table_ptr != 0ULL && "
        "sp->idx_slab_shift < 32u && sp->max_batch > 0u && sp->max_batch <= kMaxBatch && slot_id < sp->max_batch"
    )
    assert clamp_expr in body
    assert pt_expr in body
    assert "ulong(kMaxBatch)" not in body
    assert "ulong(kMaxBatch)" not in p1_src
    assert guard_expr in " ".join(body.split())
    assert "} else if (need_sp_loop) {" in body
    fallback_block = body.split("} else if (need_sp_loop) {", 1)[1].split("\n    }", 1)[0]
    assert "for (uint i = tid; i < 512u; i += 256u)" in fallback_block
    assert "if (tg_top_sc[i] == 0xFFFFFFFFu) tg_top_sc[i] = 0u;" in fallback_block
    assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in fallback_block

    # 3. p2_decode_attn_bk64.metal: every page_table stride uses clamped a.max_batch / sp->max_batch.
    p2_src = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    assert "(size_t)kMaxBatch) * (size_t)kMaxPagesPerSeq" not in p2_src
    assert "ulong(kMaxBatch)" not in p2_src
    for expected in (
        "((size_t)a.kv_src_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kMaxPagesPerSeq",
        "((size_t)a.kv_src_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kMaxPagesPerSeq",
        "((size_t)a.kv_src_idx * (size_t)mb_pa + (size_t)slot_id) * (size_t)kMaxPagesPerSeq",
        "((size_t)a.kv_src_idx * (size_t)mb_fu2 + (size_t)slot_id) * (size_t)kMaxPagesPerSeq",
        "((size_t)ks * (size_t)mb_c + (size_t)slot_id) * (size_t)kMaxPagesPerSeq",
        "((size_t)ks * (size_t)mb_rel + (size_t)slot_rel) * (size_t)kMaxPagesPerSeq",
    ):
        assert expected in p2_src

    # 4. p5_indexer_w0p1v2.metal (p5_key_ptr): atomic ms_pt stride clamped from sp->max_batch.
    p5_src = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    p5_marker = "inline const device uchar* p5_key_ptr("
    assert p5_marker in p5_src
    p5_body = p5_src.split(p5_marker, 1)[1].split("\n}\n", 1)[0]
    assert clamp_expr in p5_body
    assert "const ulong pt_off = (ulong(kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx);" in p5_body
    assert "ulong(kMaxBatch)" not in p5_src

    # Reference simulation of the merge-input score initialization and sentinel clear state machine.
    k_max_pages = 16384
    sentinel = 0xFFFFFFFF

    def pt_offset(kv_src: int, slot_id: int, page_idx: int, max_batch: int) -> int:
        return (kv_src * max_batch + slot_id) * k_max_pages + page_idx

    def init_top_scores(
        topk: list[int],
        c_len_prior: int,
        scores_u16: list[int] | None,
        sp_valid: bool,
        sp_scores: dict[int, int],
    ) -> list[int]:
        tg_top_sc = [0] * len(topk)
        need_sp_loop = False
        for i, idx in enumerate(topk):
            if idx < 0 or idx >= c_len_prior:
                tg_top_sc[i] = 0
            elif scores_u16 is not None and idx < len(scores_u16):
                tg_top_sc[i] = scores_u16[idx] + 1
            else:
                tg_top_sc[i] = sentinel
                need_sp_loop = True
        if need_sp_loop and sp_valid:
            for i, idx in enumerate(topk):
                if tg_top_sc[i] == sentinel:
                    tg_top_sc[i] = (sp_scores[idx] + 1) if idx in sp_scores else 0
        elif need_sp_loop:
            for i in range(len(tg_top_sc)):
                if tg_top_sc[i] == sentinel:
                    tg_top_sc[i] = 0
        return tg_top_sc

    # Case 1: invalid state_pool metadata with post-cand scores_u16=None clears every sentinel to 0u.
    cleared = init_top_scores([-1, 0, 5, 10], c_len_prior=8, scores_u16=None, sp_valid=False, sp_scores={0: 7, 5: 9})
    assert cleared == [0, 0, 0, 0]
    assert sentinel not in cleared

    # Case 2: valid state_pool metadata resolves out-of-stride idx>=len(scores_u16) via +1 scoring.
    resolved = init_top_scores([-1, 0, 5, 10], c_len_prior=8, scores_u16=[3, 4], sp_valid=True, sp_scores={5: 9})
    assert resolved == [0, 4, 10, 0]

    # Case 3: layer-major page_table stride matches sp->max_batch for both default 32 and grown 256.
    for mb in (32, 256):
        assert pt_offset(1, 0, 0, mb) - pt_offset(0, 0, 0, mb) == mb * k_max_pages
        assert pt_offset(3, mb - 1, 16383, mb) == 4 * mb * k_max_pages - 1


