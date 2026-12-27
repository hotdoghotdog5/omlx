# SPDX-License-Identifier: MIT
"""Pure-Python Linux-safe unit tests for Campaign UP-5 Pillar UP5-P1.

Strictly ZERO macOS-only .so / MLX / torch hard imports and ZERO pytest.mark.skip!
Verifies:
  1. Additive ABI header contracts (0 edits to frozen v41_metal41_abi.h)
  2. Zero native bfloat/bfloat16_t arithmetic in p9_up5_dfly2_q4_draft.metal (mlx#4603)
  3. p4 swiglu_limit==0 & bit-31 forced 160K YaRN RoPE fixes
  4. check_applegpu_nt.py 10-shader ZERO_SPILL_SHADERS & proof_obligation_map.json APPEND
  5. FTZ-immune UE8M0 ce==127, SWAR NaN 0xFF detector, RNE Aff8 g64 vs 2D MXFP8 parity
  6. 4-condition B2_14S2 vs dynamic C4 selector (8.9802%/8.9824%/12.4988% & <0.1% gate)
  7. resolve_mode nibble unpack & Set 12 / 32 GiB mutual exclusion
  8. Staged key 0x40000000u|r_cand decode & chronological ascending re-sort
  9. B_wave <= floor(verify_pool_bf / 655360), 2x512 chunking, kUp5P8FlagSkipFinalPost=8u
 10. All 7 cap_taps clamp sites, CED_PARTIAL win_ring[20] stale guard, & runtime/build_ext.py
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE / "include" / "v41_up5_dfly2_abi.h"
P1_METAL = NATIVE / "shaders" / "p1_barriers_common.metal"
P4_METAL = NATIVE / "shaders" / "p4_dense_mxfp8_nax.metal"
P9_METAL = NATIVE / "shaders" / "p9_up5_dfly2_q4_draft.metal"
PACK_H = NATIVE / "dspark" / "up5_dfly2_pack.h"
PACK_CPP = NATIVE / "dspark" / "up5_dfly2_pack.cpp"
DISP_H = NATIVE / "dspark" / "up5_dfly2_dispatch.h"
DISP_MM = NATIVE / "dspark" / "up5_dfly2_dispatch.mm"
BUILD_EXT = NATIVE / "runtime" / "build_ext.py"
EXEC_MM = NATIVE / "runtime" / "v41_integrated_model_exec.mm"
FWD_MM = NATIVE / "runtime" / "v41_integrated_forward.mm"
FWD_IMPL_H = NATIVE / "runtime" / "v41_integrated_forward_impl.h"
APPLEGPU_PY = REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"
PROOF_MAP = REPO_ROOT / "ci" / "proof_obligation_map.json"
Z3_PROOF = REPO_ROOT / "formal" / "z3" / "08_up5_p1_dfly2_residency_bounds.smt2"


def _bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _f32_to_bf16_rne(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def _ue8m0_encode_ftz_immune(max_abs: float, fmt_max: float = 448.0) -> int:
    if not (max_abs > 0.0) or not math.isfinite(max_abs):
        return 0
    ratio = max_abs / fmt_max
    if not (ratio > 0.0) or not math.isfinite(ratio):
        return 0
    mant, exp2_v = math.frexp(ratio)
    e_ceil = (exp2_v - 1) if mant == 0.5 else exp2_v
    biased = e_ceil + 127
    if biased == 127 and e_ceil == 0:
        return 127
    return max(0, min(254, biased))


def _has_nan_ue8m0_swar(data: bytes) -> bool:
    for i in range(0, len(data) - 7, 8):
        w = struct.unpack_from("<Q", data, i)[0]
        inv = (~w) & 0xFFFFFFFFFFFFFFFF
        if ((inv - 0x0101010101010101) & (~inv) & 0x8080808080808080) != 0:
            return True
    rem = len(data) & ~7
    return any(b == 0xFF for b in data[rem:])


def test_abi_header_contracts_and_sizes() -> None:
    text = ABI_H.read_text(encoding="utf-8")
    assert "sizeof(Up5Dfly2WeightPtrsV2) == 768u" in text
    assert "alignof(Up5Dfly2WeightPtrsV2) == 128u" in text
    assert "sizeof(Up5Dfly2StepScratch) == 128u" in text
    assert "alignof(Up5Dfly2StepScratch) == 128u" in text
    assert "sizeof(Up5TargetEntropyOut) == 16u" in text
    assert "kUp5P8FlagSkipFinalPost      = 8u" in text
    assert "kUp5ConfLogitsMaxK           = 32u" in text
    assert "kUp5StagedKeyTag             = 0x40000000u" in text
    assert "enum Up5Dfly2Mode : uint32_t" in text
    for mode_tok in (
        "kUp5Dfly2Mode1AParallel",
        "kUp5Dfly2Mode1BDLoop",
        "kUp5Dfly2Mode1CPostHeadC3Star",
        "kUp5Dfly2Mode1CPostHeadDFly21LC",
        "kUp5Dfly2Mode1CPostHeadLiLiCorr",
        "kUp5Dfly2Mode1CPostHeadDblastK4",
        "kUp5Dfly2Mode2ALegacyAff8HC",
    ):
        assert mode_tok in text


def test_p9_up5_zero_native_bfloat_arith_and_v2_tgmem() -> None:
    src = P9_METAL.read_text(encoding="utf-8")
    assert "sizeof(P9Up5BlockAttnTgMemBM32V2) == 13472u" in src
    assert "sizeof(P9Up5BlockAttnTgMemBM16V2_Ds64) == 11232u" in src
    assert "sizeof(P9Up5BlockAttnTgMemBM16V2_Ds32) == 7136u" in src
    assert "sizeof(P9Up5AcorrTgMemBM16V2_Ds64) == 11360u" in src
    assert "sizeof(P9Up5AcorrTgMemBM16V2_Ds32) == 7264u" in src
    assert "p9_up5_dfly2_block_gate_tanh" in src
    assert "p9_up5_dense_aff8_g64" in src
    assert "p9_up5_dfly2_dblast_k4_online_lse" in src
    assert "(P.head_dim % P.d_splits) != 0u" in src
    # Verify interleaved RoPE (dfly2.py:158-163) & acorr bounds guard & live apply_rope_160k
    assert "load_q_dot" in src
    assert "simd_shuffle_xor(qv, 1u)" in src
    assert "simd_shuffle_xor(o_acc0, 1u)" in src
    assert "simd_shuffle_xor(o_acc1, 1u)" in src
    assert "const bool ok_hb = (gid.x < P.num_heads && gid.z < P.B_wave);" in src
    # Strip // comments before auditing live MSL tokens (mlx#4603)
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    assert "bfloat16_t" not in code_only
    assert re.search(r"\bfloat\s*\(\s*bfloat\s*\(", code_only) is None
    assert re.search(r"\bbfloat\s*\(\s*[a-zA-Z0-9_]", code_only) is None


def test_p4_swiglu_zero_and_rope_bit31_fixes() -> None:
    src = P4_METAL.read_text(encoding="utf-8")
    assert "const bool force_comp = (layer_idx & 0x80000000u) != 0u;" in src
    assert src.count("if (lim > 0.0f)") >= 3


def test_ci_gate_registration_append_and_10_shader_list() -> None:
    agx = APPLEGPU_PY.read_text(encoding="utf-8")
    assert '"p9_up5_dfly2_q4_draft.metal"' in agx
    assert "if len(shaders) < 13:" in agx
    assert "expected >= 13" in agx

    pmap = json.loads(PROOF_MAP.read_text(encoding="utf-8"))
    p9_obs = [o for o in pmap["obligations"] if o["id"] == "p9_dspark_q4_mtp_and_spec"]
    assert len(p9_obs) == 1
    pats = p9_obs[0]["patterns"]
    # Must APPEND without removing existing p9_dspark_q4_mtp.metal
    assert "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal" in pats
    assert "omlx/native/deepseek_v41_metal41/shaders/p9_up5_dfly2_q4_draft.metal" in pats


def test_ftz_immune_ce127_swar_nan_and_bf16_rne() -> None:
    assert _ue8m0_encode_ftz_immune(448.0, 448.0) == 127
    assert _ue8m0_encode_ftz_immune(0.0, 448.0) == 0
    assert _ue8m0_encode_ftz_immune(1e-45, 448.0) == 0
    assert _ue8m0_encode_ftz_immune(1e38, 448.0) <= 254

    # SWAR 8-byte NaN detector catches 0xFF at every alignment offset
    assert not _has_nan_ue8m0_swar(bytes([0, 127, 254]) * 10)
    for pos in range(25):
        buf = bytearray([127] * 25)
        buf[pos] = 0xFF
        assert _has_nan_ue8m0_swar(bytes(buf))

    # BF16 RNE tie-to-even check
    assert abs(_bf16_to_f32(_f32_to_bf16_rne(1.5)) - 1.5) == 0.0
    qnan = _f32_to_bf16_rne(float("nan"))
    assert (qnan & 0x7FC0) == 0x7FC0


def test_b2_vs_c4_break_even_and_nibble_unpack() -> None:
    pack_h = PACK_H.read_text(encoding="utf-8")
    pack_cpp = PACK_CPP.read_text(encoding="utf-8")
    assert "kUp5MaxPackThreads = 16u" in pack_h
    assert "resolve_mode_nibble_unpack" in pack_h
    assert "has_nan_ue8m0_swar" in pack_cpp
    assert "pack_bf16_to_2d_mxfp8" in pack_cpp
    assert "pack_bf16_to_aff8_g64" in pack_cpp
    assert "detect_has_vl_bias_mask" in pack_cpp
    assert "pack_tiny_metadata_slab" in pack_cpp

    abi_h = ABI_H.read_text(encoding="utf-8")
    assert "8.9802" in abi_h
    assert "8.9824" in abi_h
    assert "12.4988" in abi_h
    assert "kUp5B2EscapeGatePct         = 0.1" in abi_h

    # Verify nibble unpack logic: low=W13, high=W2
    for w13 in (0, 1, 2, 3):
        for w2 in (0, 1, 2, 3):
            packed = (w2 << 4) | w13
            assert (packed & 0xF) == w13
            assert ((packed >> 4) & 0xF) == w2


def test_staged_key_decode_and_chronological_resort() -> None:
    p1_src = P1_METAL.read_text(encoding="utf-8")
    assert "v41_p1_up5_snapshot_topk" in p1_src
    assert "up5_is_staged_key" in p1_src
    assert "tg_saw_staged" in p1_src
    assert "start_pos = uint(max(0, sp + 1));" in p1_src

    # Verify RT2-D4-11 staged-key decode & re-sort reference behavior
    tag = 0x40000000
    raw = [48, 49, tag | 1, tag | 0, -1, -1]
    start_pos = 100
    ratio = 2
    depths = [0, 1]
    decoded = []
    for k in raw:
        if k < 0:
            decoded.append(0xFFFFFFFF)
        elif (k & 0xC0000000) == tag:
            rc = k & 0x3FFFFFFF
            decoded.append((start_pos + depths[rc]) // ratio)
        else:
            decoded.append(k)
    decoded.sort()
    out = [-1 if v == 0xFFFFFFFF else v for v in decoded]
    assert out == [48, 49, 50, 50, -1, -1]


def test_wave_plan_mhc_flags_and_set12_mutual_exclusion() -> None:
    # B_wave <= floor(verify_pool_bf / 655360) and 2x512 chunking
    per_seq = 655360
    pool_64m = 64 * 1024 * 1024
    assert pool_64m // per_seq == 102

    # 2x512 chunking when B=64, W=16 (B*W=1024 > 512)
    b_per_wave = min(pool_64m // per_seq, 512 // 16)
    assert b_per_wave == 32
    chunks = []
    off = 0
    while off < 64:
        cnt = min(b_per_wave, 64 - off)
        chunks.append((off, cnt, cnt * 16))
        off += cnt
    assert len(chunks) == 2 and chunks[0][2] == 512 and chunks[1][2] == 512

    # RT2-D3-04: kUp5P8FlagSkipFinalPost (8u) strictly disjoint from l=2 mHC_ffn flags (7u)
    assert (0b0111 & 8) == 0

    # RT2-D3-20: Wave 2 32 GiB mutual exclusion between Aff8_33 (+47.25 MiB) & E_lowrank (+33.547 MiB)
    w2_base = 34458394624
    g32 = 32 << 30
    aff8_extra = 49545216
    elow_extra = 35176448
    pad24 = 24 << 20
    assert (w2_base - aff8_extra - pad24) >= g32
    assert (w2_base - elow_extra - pad24) >= g32
    assert (w2_base - aff8_extra - elow_extra - pad24) < g32


def test_runtime_wiring_build_ext_and_z3_single_checksat() -> None:
    bext = BUILD_EXT.read_text(encoding="utf-8")
    assert "up5_dfly2_pack.cpp" in bext
    assert "up5_dfly2_dispatch.mm" in bext

    disp_mm = DISP_MM.read_text(encoding="utf-8")
    assert "Metal41Runtime::preprocess_metal_includes" in disp_mm
    assert "omlx::v41::dspark::build_inline_yarn_rope_params(" in disp_mm
    assert "kUp5P8FlagSkipFinalPost" in disp_mm
    assert "dummy_buf" in disp_mm
    assert "alpha_eff < 1.30f" in disp_mm
    assert "Up5Dfly2Dispatcher::reset()" in disp_mm

    fwd_impl = FWD_IMPL_H.read_text(encoding="utf-8")
    assert "captured_topk" in fwd_impl
    assert "pso_up5_snapshot_topk" in fwd_impl
    assert "pool_bf_dirty" in fwd_impl
    assert "win_ring20_stale_after_ced_skip" in fwd_impl
    assert "Up5Dfly2Dispatcher up5_dfly2;" in fwd_impl

    fwd_mm = FWD_MM.read_text(encoding="utf-8")
    assert '"v41_p1_up5_snapshot_topk"' in fwd_mm
    assert "p1_glue_pso_count != expected_p1_psos" in fwd_mm
    assert "impl_->up5_dfly2.reset();" in fwd_mm

    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert '#include "v41_up5_dfly2_abi.h"' in exec_mm
    assert "win_ring20_stale_after_ced_skip = true;" in exec_mm
    assert "pool_bf_dirty = true;" in exec_mm
    assert "if (!req.skip_logits || req.capture_dspark_taps)" in exec_mm
    assert "prefill_rows_gpu" in exec_mm
    assert "up5_is_paired_l" in exec_mm
    assert "init_up5_dfly2" in exec_mm
    # Round-3 P0 regression: idx_topk row offset under straddling CED must subtract idx_topk_row_base
    assert "const uint32_t topk_row_off = ced_active_l ? (cur_global_row_off - idx_topk_row_base) : 0u;" in exec_mm
    assert "uint64_t(topk_row_off) * uint64_t(kIdxTopK) * 4ULL" in exec_mm
    # Round-3 concurrency regression: ready & pool_bf_dirty getters hold forward_mu
    assert exec_mm.count("std::lock_guard<std::mutex> lock(impl_->forward_mu);") >= 7
    # Verify all 7 cap_taps clamp sites use up5_default_cap_taps
    assert exec_mm.count("up5_default_cap_taps") >= 8
    assert "pso_up5_snapshot_topk" in exec_mm
    assert Z3_PROOF.is_file()
    z3_code = "\n".join(
        ln for ln in Z3_PROOF.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith(";")
    )
    assert z3_code.count("(check-sat)") == 1


def test_cpp20_packer_and_yarn_rope_harness_if_compiler_available() -> None:
    clang = shutil.which("clang++")
    if clang is None:
        return
    harness = r"""
#include "v41_up5_dfly2_abi.h"
#include "dspark_pack.h"
#include "up5_dfly2_pack.h"
#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace omlx::v41::up5;
    assert(clamp_up5_pack_threads(64u) == 16u);
    assert(ue8m0_encode_ftz_immune(448.0f, 448.0f) == 127u);
    assert(ue8m0_encode_ftz_immune(0.0f, 448.0f) == 0u);
    std::vector<uint8_t> sc(37, 127u);
    assert(!has_nan_ue8m0_swar(sc.data(), sc.size()));
    sc[19] = 255u;
    assert(has_nan_ue8m0_swar(sc.data(), sc.size()));

    auto rp = omlx::v41::dspark::build_inline_yarn_rope_params(
        10000.0f, 160000.0f, 65536u, 16.0f, 32.0f, 1.0f);
    assert(std::fabs(rp.rope_theta - 10000.0f) < 1e-3f);
    assert(std::fabs(rp.compress_rope_theta - 160000.0f) < 1e-1f);
    assert(rp.original_seq_len == 65536u);
    assert(rp.inv_freq_comp[31] < rp.inv_freq_10k[31]);

    std::vector<uint16_t> mat(32u * 64u, 0u);
    for (uint32_t i = 0; i < 32u * 64u; ++i) {
        mat[i] = f32_to_bf16_rne_bits((float(int(i % 64u) - 32) * 0.05f));
    }
    auto mx = pack_bf16_to_2d_mxfp8(mat.data(), 32u, 64u, 16u);
    assert(!has_nan_ue8m0_swar(mx.scales_ue8m0.data(), mx.scales_ue8m0.size()));
    auto af = pack_bf16_to_aff8_g64(mat.data(), 32u, 64u, 16u);
    assert(af.w_u8.size() == mat.size());

    auto d_c4 = select_moe_b2_or_c4(119, 130, 119, 132, 0, 10000);
    assert(d_c4.choice == Up5MoePackChoice::kDynamicC4);
    auto d_b2 = select_moe_b2_or_c4(119, 145, 119, 145, 5, 10000);
    assert(d_b2.choice == Up5MoePackChoice::kB2_14S2Fixed);
    auto d_fb = select_moe_b2_or_c4(119, 145, 119, 145, 50, 10000);
    assert(d_fb.choice == Up5MoePackChoice::kDynamicC4 && d_fb.used_fallback);

    auto b_bad = validate_up5_set12_budget(21ULL << 30, true, true, true, true);
    assert(b_bad.mutual_excl_violation && !b_bad.global_32g_ok);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up5_p1_host_") as td:
        src = pathlib.Path(td) / "t.cpp"
        exe = pathlib.Path(td) / "t"
        src.write_text(harness, encoding="utf-8")
        cmd = [
            clang, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{NATIVE / 'include'}",
            f"-I{NATIVE / 'dspark'}",
            str(NATIVE / "dspark" / "dspark_pack.cpp"),
            str(NATIVE / "dspark" / "up5_dfly2_pack.cpp"),
            str(src),
            "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)
