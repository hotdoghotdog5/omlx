"""Pure-CPU, zero-MLX, zero-GPU verification suite for Pillar NP-4:
  - Cold-SLC Dense MXFP8 dispatch table (BM=48, BM=128 NSG=8 RF/LF, BM=16 SK=4, n4_4sg_b4, wq_b b4/b6,
    BM=64 SK=2 @ M=64/128, M=96 wo_a BM=48, M=256 wo_a BM=128 ban, ced_exact_invariance BM=64 SK=1)
  - Zero-barrier O3B-P2 pipelined SharedW2 (Phase A: Part || W13, Phase B: reduce || W2)
  - Unified 7-bucket MoE indirect ABI (BM16_fast gated <=4 C4 / <=6 B2, MR1 decoupling B>=16,
    direct_m16 v2 M_slots<=96 & unique_topk_per_tok, ind[0..41] full zero, kP3FlagForceNaxNoMr4)
  - Transactional fast_r1_decode (33,436 B/slot snapshot, S1-M8 c_b==0 rollback, 0-dispatch c_b==1)
  - DSpark MTP t_n==1 Schedule L (has_shared=2u, topk=3, NE=128, skipping standalone kSharedW13SwiGLU)
  (Cryptex Metal 4.1 -Wall -Wextra -Werror compile check lives in tests/test_np4_gpu_fifo.py.)
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _find_cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        pytest.skip("No C++20 compiler found")
    assert cxx is not None
    return cxx


def _extract_braced_function(src: str, sig_marker: str) -> str:
    idx = src.find(sig_marker)
    assert idx >= 0, f"Missing function marker: {sig_marker}"
    if sig_marker.endswith("{"):
        brace_start = idx + len(sig_marker) - 1
    else:
        brace_start = src.find("{", idx)
    assert brace_start >= 0, f"Missing opening brace for: {sig_marker}"
    depth = 0
    pos = brace_start
    n = len(src)
    while pos < n:
        ch = src[pos]
        if ch == "/" and pos + 1 < n and src[pos + 1] == "/":
            nl = src.find("\n", pos + 2)
            pos = n if nl < 0 else nl + 1
            continue
        if ch == "/" and pos + 1 < n and src[pos + 1] == "*":
            end = src.find("*/", pos + 2)
            assert end >= 0, f"Unterminated block comment for: {sig_marker}"
            pos = end + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            pos += 1
            while pos < n:
                c = src[pos]
                if c == "\\":
                    pos += 2
                    continue
                if c == quote:
                    pos += 1
                    break
                pos += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
        pos += 1
    raise AssertionError(f"Unbalanced braces for: {sig_marker}")


def test_extract_braced_function_ignores_comments_and_literals() -> None:
    """Ensure _extract_braced_function skips braces inside comments, strings, and char literals."""
    sample = (
        "void target() {\n"
        "    // lone closing brace in line comment: }\n"
        "    /* block comment with braces: { } } */\n"
        '    const char* s = "quoted } \\"} { \\\\}";\n'
        "    const char c1 = '}';\n"
        "    const char c2 = '\\'';\n"
        "    const char c3 = '{';\n"
        "    if (true) { (void)s; (void)c1; (void)c2; (void)c3; }\n"
        "}\n"
        "void after() { int x = 1; (void)x; }\n"
    )
    out = _extract_braced_function(sample, "void target() {")
    assert "if (true)" in out
    assert "void after()" not in out
    assert out.endswith("}")

    with_init_list = (
        "for (uint32_t M : {2u, 4u}) {\n"
        '    const char* t = "}";\n'
        "    (void)M; (void)t;\n"
        "}\n"
        "void trailing() {}\n"
    )
    loop_out = _extract_braced_function(with_init_list, "for (uint32_t M : {2u, 4u}) {")
    assert "(void)M; (void)t;" in loop_out
    assert "void trailing()" not in loop_out

    with pytest.raises(AssertionError, match="Unbalanced braces"):
        _extract_braced_function('void broken() { const char* s = "}";\n', "void broken() {")


def test_np4_select_dense_regime_matrix_cpp20() -> None:
    """Extract live select_dense_regime / select_shared_w2_* from dense_mxfp8_dispatch.mm and exhaustively verify."""
    cxx = _find_cxx()
    hdr = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text(encoding="utf-8")
    mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text(encoding="utf-8")

    # Extract enum + struct + constants directly from live header/source (zero mirrored logic!)
    op_enum = re.search(r"enum class DenseOpKind\s*:\s*uint32_t\s*\{.*?\};", hdr, re.S)
    reg_enum = re.search(r"enum class DenseRegime\s*:\s*uint32_t\s*\{.*?\};", hdr, re.S)
    plan_struct = re.search(r"struct DenseRegimePlan\s*\{.*?\};", hdr, re.S)
    assert op_enum and reg_enum and plan_struct

    swz_vals: dict[str, str] = {}
    for sname in ("kP4SwizzleNone", "kP4SwizzleG4", "kP4SwizzleG8"):
        sm = re.search(rf"\b{sname}\s*=\s*([0-9]+u?)\b", hdr)
        assert sm is not None, f"Missing {sname} in dense_mxfp8_dispatch.h"
        swz_vals[sname] = sm.group(1) if sm.group(1).endswith("u") else f"{sm.group(1)}u"

    fn_select = _extract_braced_function(mm, "DenseRegimePlan select_dense_regime(")
    fn_conc = _extract_braced_function(mm, "DenseRegimePlan select_shared_w2_concurrent_regime(")
    fn_pipe = _extract_braced_function(mm, "DenseRegimePlan select_shared_w2_pipelined_regime(")

    cpp_src = f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include "include/v41_metal41_abi.h"

namespace omlx::v41::p4 {{
constexpr uint32_t kP4SwizzleNone = {swz_vals["kP4SwizzleNone"]};
constexpr uint32_t kP4SwizzleG4   = {swz_vals["kP4SwizzleG4"]};
constexpr uint32_t kP4SwizzleG8   = {swz_vals["kP4SwizzleG8"]};
{op_enum.group(0)}
{reg_enum.group(0)}
{plan_struct.group(0)}
DenseRegimePlan select_dense_regime(DenseOpKind op, uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance = false);
DenseRegimePlan select_shared_w2_pipelined_regime(uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance = false);
{fn_select}
{fn_conc}
{fn_pipe}
}} // namespace omlx::v41::p4

int main() {{
    using namespace omlx::v41::p4;
    struct OpShape {{ DenseOpKind op; uint32_t N; uint32_t K; const char* name; }};
    const OpShape ops[] = {{
        {{DenseOpKind::kWqAWkv,          1792u, 5120u, "wq_a_wkv"}},
        {{DenseOpKind::kWqBRope,         32768u, 1280u, "wq_b"}},
        {{DenseOpKind::kWoAActQuant,     8192u, 4096u, "wo_a"}},
        {{DenseOpKind::kWoB,             5120u, 8192u, "wo_b"}},
        {{DenseOpKind::kSharedW13,       4608u, 5120u, "sh_w13"}},
        {{DenseOpKind::kSharedW13SwiGLU, 2304u, 5120u, "sh_w13_sw"}},
        {{DenseOpKind::kSharedW2,        5120u, 2304u, "sh_w2"}},
        {{DenseOpKind::kIndexerWqB,      4096u, 1280u, "idx_wqb"}},
        {{DenseOpKind::kEngramWkv,       25600u, 6144u, "engram_wkv"}},
    }};

    // 1. M=1 tuned B=1 suite intact (live_2pass_woa_aq_wob, no fused woa_aq!)
    assert(select_dense_regime(DenseOpKind::kWoAActQuant, 1u, 8192u, 4096u).regime == DenseRegime::kDecodeGemvB1to3);
    assert(select_dense_regime(DenseOpKind::kWoAActQuant, 1u, 8192u, 4096u).rows_per_tg == 4u);
    assert(select_dense_regime(DenseOpKind::kWoB, 1u, 5120u, 8192u).rows_per_tg == 4u);
    assert(select_dense_regime(DenseOpKind::kSharedW2, 1u, 5120u, 2304u).tg_threads == 1024u);

    // 2. M=2..4 cold-SLC winners (all ops incl. M=2..3 GEMV vs M=4 BM=16 SK=4)
    for (uint32_t M = 2u; M <= 4u; ++M) {{
        auto p_wqa = select_dense_regime(DenseOpKind::kWqAWkv, M, 1792u, 5120u);
        assert(p_wqa.regime == DenseRegime::kDecodeGemvB1to3 && p_wqa.use_n4_4sg_b4 && p_wqa.tg_threads == 128u);
        auto p_wqb = select_dense_regime(DenseOpKind::kWqBRope, M, 32768u, 1280u);
        assert(p_wqb.regime == DenseRegime::kDecodeGemvB1to3 && p_wqb.use_n32_hybrid && p_wqb.tg_threads == 256u);
        auto p_sh2 = select_dense_regime(DenseOpKind::kSharedW2, M, 5120u, 2304u);
        assert(p_sh2.regime == DenseRegime::kDecodeGemvB1to3 && p_sh2.use_n32_hybrid && p_sh2.tg_threads == 256u);
        auto p_wob = select_dense_regime(DenseOpKind::kWoB, M, 5120u, 8192u);
        assert(p_wob.regime == DenseRegime::kComputeNaxB4to256 && p_wob.bm == 16u && p_wob.sk == 4u);
        // Unaligned N=32 safety fallback on kWoB
        auto p_unaligned = select_dense_regime(DenseOpKind::kWoB, M, 32u, 512u);
        assert(p_unaligned.regime == DenseRegime::kDecodeGemvB1to3);

        auto p_woa = select_dense_regime(DenseOpKind::kWoAActQuant, M, 8192u, 4096u);
        auto p_sh13_sw = select_dense_regime(DenseOpKind::kSharedW13SwiGLU, M, 2304u, 5120u);
        auto p_sh13 = select_dense_regime(DenseOpKind::kSharedW13, M, 4608u, 5120u);
        auto p_idx = select_dense_regime(DenseOpKind::kIndexerWqB, M, 4096u, 1280u);
        auto p_eng = select_dense_regime(DenseOpKind::kEngramWkv, M, 25600u, 6144u);
        if (M <= 3u) {{
            assert(p_woa.regime == DenseRegime::kDecodeGemvB1to3 && p_woa.rows_per_tg == 32u && p_woa.tg_threads == 256u);
            assert(p_sh13_sw.regime == DenseRegime::kDecodeGemvB1to3 && p_sh13_sw.rows_per_tg == 32u && p_sh13_sw.tg_threads == 256u);
            assert(p_sh13.regime == DenseRegime::kDecodeGemvB1to3 && p_sh13.rows_per_tg == 4u && p_sh13.tg_threads == 128u);
            assert(p_idx.regime == DenseRegime::kDecodeGemvB1to3 && p_idx.rows_per_tg == 4u && p_idx.tg_threads == 128u);
            assert(p_eng.regime == DenseRegime::kDecodeGemvB1to3 && p_eng.rows_per_tg == 4u && p_eng.tg_threads == 128u);
        }} else {{
            assert(p_woa.regime == DenseRegime::kComputeNaxB4to256 && p_woa.bm == 16u && p_woa.sk == 4u && p_woa.swizzle_g == kP4SwizzleNone);
            assert(p_sh13_sw.regime == DenseRegime::kComputeNaxB4to256 && p_sh13_sw.bm == 16u && p_sh13_sw.sk == 4u && p_sh13_sw.rows_per_tg == 32u);
            assert(p_sh13.regime == DenseRegime::kComputeNaxB4to256 && p_sh13.bm == 16u && p_sh13.sk == 4u && p_sh13.rows_per_tg == 64u);
            assert(p_idx.regime == DenseRegime::kComputeNaxB4to256 && p_idx.bm == 16u && p_idx.sk == 4u && p_idx.rows_per_tg == 64u);
            assert(p_eng.regime == DenseRegime::kComputeNaxB4to256 && p_eng.bm == 16u && p_eng.sk == 4u && p_eng.rows_per_tg == 64u);
        }}
    }}

    // 3. M=5..6: b6 STRICTLY wq_b; ALL other ops BM=16 SK=4!
    for (uint32_t M = 5u; M <= 6u; ++M) {{
        for (const auto& s : ops) {{
            auto p = select_dense_regime(s.op, M, s.N, s.K);
            if (s.op == DenseOpKind::kWqBRope) {{
                assert(p.regime == DenseRegime::kDecodeGemvB1to3 && p.use_n32_hybrid);
            }} else {{
                assert(p.regime == DenseRegime::kComputeNaxB4to256 && p.bm == 16u && p.sk == 4u);
            }}
        }}
    }}

    // 4. M=7..16: ALL ops BM=16 SK=4!
    for (uint32_t M = 7u; M <= 16u; ++M) {{
        for (const auto& s : ops) {{
            auto p = select_dense_regime(s.op, M, s.N, s.K);
            assert(p.regime == DenseRegime::kComputeNaxB4to256 && p.bm == 16u && p.sk == 4u);
        }}
    }}

    const OpShape six_real_ops[] = {{
        {{DenseOpKind::kWoB,             5120u, 8192u, "wo_b"}},
        {{DenseOpKind::kWoAActQuant,     8192u, 4096u, "wo_a"}},
        {{DenseOpKind::kSharedW13,       4608u, 5120u, "sh_w13"}},
        {{DenseOpKind::kSharedW13SwiGLU, 2304u, 5120u, "sh_w13_sw"}},
        {{DenseOpKind::kSharedW2,        5120u, 2304u, "sh_w2"}},
        {{DenseOpKind::kIndexerWqB,      4096u, 1280u, "idx_wqb"}},
    }};

    // 5. M=64 & M=128: BM=64 SK=2 (NEVER 64/1!) using real per-op N/K dimensions
    for (uint32_t M : {{64u, 128u}}) {{
        for (const auto& s : six_real_ops) {{
            auto p = select_dense_regime(s.op, M, s.N, s.K);
            assert(p.bm == 64u && p.sk == 2u);
        }}
    }}

    // 5b. M in [161..207] (incl. M=192): BM=64 SK=1 saturates 3 full waves (wo_b 64/2, idx_wqb 32/2, wq_a+wkv 32/4)
    for (uint32_t M : {{161u, 192u, 207u}}) {{
        assert(select_dense_regime(DenseOpKind::kWqAWkv, M, 1792u, 5120u).bm == 32u);
        assert(select_dense_regime(DenseOpKind::kWqAWkv, M, 1792u, 5120u).sk == 4u);
        assert(select_dense_regime(DenseOpKind::kWoB, M, 5120u, 8192u).bm == 64u);
        assert(select_dense_regime(DenseOpKind::kWoB, M, 5120u, 8192u).sk == 2u);
        assert(select_dense_regime(DenseOpKind::kIndexerWqB, M, 4096u, 1280u).bm == 32u);
        assert(select_dense_regime(DenseOpKind::kIndexerWqB, M, 4096u, 1280u).sk == 2u);
        const OpShape m192_sk1_ops[] = {{
            {{DenseOpKind::kWoAActQuant,     8192u, 4096u, "wo_a"}},
            {{DenseOpKind::kSharedW13,       4608u, 5120u, "sh_w13"}},
            {{DenseOpKind::kSharedW13SwiGLU, 2304u, 5120u, "sh_w13_sw"}},
            {{DenseOpKind::kSharedW2,        5120u, 2304u, "sh_w2"}},
        }};
        for (const auto& s : m192_sk1_ops) {{
            auto p = select_dense_regime(s.op, M, s.N, s.K);
            assert(p.bm == 64u && p.sk == 1u);
        }}
    }}

    // 5c. M in [137..160] (incl. M=144): zero-pad BM=48 SK=2 RF across all 6 ops with real N/K!
    for (uint32_t M : {{137u, 144u, 160u}}) {{
        for (const auto& s : six_real_ops) {{
            auto p = select_dense_regime(s.op, M, s.N, s.K);
            assert(p.bm == 48u && p.sk == 2u && !p.load_first && p.tg_threads == 128u);
        }}
    }}

    // 6. M=96: bm32_sk2 on wo_b/sh_w13/sh_w2; BM=48 SK=2 RF on wo_a (real per-op N/K)
    assert(select_dense_regime(DenseOpKind::kWoAActQuant, 96u, 8192u, 4096u).bm == 48u);
    assert(select_dense_regime(DenseOpKind::kWoAActQuant, 96u, 8192u, 4096u).sk == 2u);
    assert(!select_dense_regime(DenseOpKind::kWoAActQuant, 96u, 8192u, 4096u).load_first);
    const OpShape m96_bm32_ops[] = {{
        {{DenseOpKind::kWoB,             5120u, 8192u, "wo_b"}},
        {{DenseOpKind::kSharedW13,       4608u, 5120u, "sh_w13"}},
        {{DenseOpKind::kSharedW13SwiGLU, 2304u, 5120u, "sh_w13_sw"}},
        {{DenseOpKind::kSharedW2,        5120u, 2304u, "sh_w2"}},
    }};
    for (const auto& s : m96_bm32_ops) {{
        auto p = select_dense_regime(s.op, 96u, s.N, s.K);
        assert(p.bm == 32u && p.sk == 2u);
    }}

    // 7. M=144: zero-pad BM=48 SK=2 RF across all real shapes!
    {{
        const OpShape m144_ops[] = {{
            {{DenseOpKind::kWoAActQuant,     8192u, 4096u, "wo_a"}},
            {{DenseOpKind::kWoB,             5120u, 8192u, "wo_b"}},
            {{DenseOpKind::kSharedW13,       4608u, 5120u, "sh_w13"}},
            {{DenseOpKind::kSharedW13SwiGLU, 2304u, 5120u, "sh_w13_sw"}},
            {{DenseOpKind::kSharedW2,        5120u, 2304u, "sh_w2"}},
        }};
        for (const auto& s : m144_ops) {{
            auto p = select_dense_regime(s.op, 144u, s.N, s.K);
            assert(p.bm == 48u && p.sk == 2u && !p.load_first && p.tg_threads == 128u);
        }}
    }}

    // 8. M in [208..320] (incl. M=256): BM=128 NSG=8 SK=2 on wo_b (rf), sh_w13 (lf), sh_w2 (lf);
    //    FORBID BM=128 on strided wo_a (must stay bm64_sk2_rf)!
    for (uint32_t M : {{208u, 256u, 320u}}) {{
        auto pwob = select_dense_regime(DenseOpKind::kWoB, M, 5120u, 8192u);
        assert(pwob.bm == 128u && pwob.sk == 2u && pwob.tg_threads == 256u && !pwob.load_first);
        auto psh13 = select_dense_regime(DenseOpKind::kSharedW13SwiGLU, M, 2304u, 5120u);
        assert(psh13.bm == 128u && psh13.sk == 2u && psh13.tg_threads == 256u && psh13.load_first);
        auto psh2 = select_dense_regime(DenseOpKind::kSharedW2, M, 5120u, 2304u);
        assert(psh2.bm == 128u && psh2.sk == 2u && psh2.tg_threads == 256u && psh2.load_first);
        auto pwoa = select_dense_regime(DenseOpKind::kWoAActQuant, M, 8192u, 4096u);
        assert(pwoa.bm == 64u && pwoa.sk == 2u && pwoa.tg_threads == 128u && !pwoa.load_first);
    }}

    // 9. p4_splitk 64 MiB runtime check (incl. vocab-scale kGenericDense N=129280) + ced_exact_invariance=true
    constexpr uint64_t kCap64M = 64ULL << 20;
    for (uint32_t M : {{1u, 2u, 4u, 6u, 7u, 16u, 32u, 48u, 64u, 96u, 128u, 144u, 192u, 208u, 256u, 320u, 512u, 4096u, 8192u}}) {{
        for (const auto& s : ops) {{
            auto pi = select_dense_regime(s.op, M, s.N, s.K, true);
            const DenseRegime exp_reg = (M >= 512u) ? DenseRegime::kPrefillNaxM512Plus : DenseRegime::kComputeNaxB4to256;
            const uint32_t exp_rpt = (s.op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
            assert(pi.regime == exp_reg && pi.bm == 64u && pi.sk == 1u && !pi.load_first);
            assert(pi.rows_per_tg == exp_rpt && pi.tg_threads == 128u);
            assert(pi.swizzle_g == ((s.op == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone : kP4SwizzleG8));

            auto p = select_dense_regime(s.op, M, s.N, s.K, false);
            if (p.sk > 1u) {{
                const uint64_t p_cols = (s.op == DenseOpKind::kSharedW13SwiGLU) ? (uint64_t(s.N) * 2ULL) : uint64_t(s.N);
                assert(uint64_t(p.sk) * M * p_cols * 4ULL <= kCap64M);
            }}
        }}
        auto pg = select_dense_regime(DenseOpKind::kGenericDense, M, 129280u, 5120u, false);
        if (pg.sk > 1u) {{
            assert(uint64_t(pg.sk) * M * 129280ULL * 4ULL <= kCap64M);
        }}
        auto pipe = select_shared_w2_pipelined_regime(M, 5120u, 2304u, false);
        auto dir = select_dense_regime(DenseOpKind::kSharedW2, M, 5120u, 2304u, false);
        assert(pipe.bm == dir.bm && pipe.sk == dir.sk && pipe.load_first == dir.load_first && pipe.tg_threads == dir.tg_threads);
        auto leg = select_shared_w2_concurrent_regime(M, 5120u, 2304u);
        assert(leg.sk == 1u);
    }}
    // Explicit ced_exact_invariance=true regime checks for M=32, 48, 64, 192, 512, 4096
    for (uint32_t M : {{32u, 48u, 64u, 192u, 512u, 4096u}}) {{
        auto pi_wob = select_dense_regime(DenseOpKind::kWoB, M, 5120u, 8192u, true);
        auto pi_woa = select_dense_regime(DenseOpKind::kWoAActQuant, M, 8192u, 4096u, true);
        const DenseRegime exp_reg = (M >= 512u) ? DenseRegime::kPrefillNaxM512Plus : DenseRegime::kComputeNaxB4to256;
        assert(pi_wob.regime == exp_reg && pi_wob.bm == 64u && pi_wob.sk == 1u && !pi_wob.load_first && pi_wob.swizzle_g == kP4SwizzleG8);
        assert(pi_woa.regime == exp_reg && pi_woa.bm == 64u && pi_woa.sk == 1u && !pi_woa.load_first && pi_woa.swizzle_g == kP4SwizzleNone);
    }}
    // Explicit M>=49 default SK=1 + 64 MiB cap_splitk crossover checks
    for (uint32_t M : {{64u, 128u, 144u, 192u, 256u}}) {{
        assert(select_dense_regime(DenseOpKind::kEngramWkv, M, 25600u, 6144u).sk == 1u);
        assert(select_dense_regime(DenseOpKind::kGenericDense, M, 129280u, 5120u).sk == 1u);
    }}
    assert(select_dense_regime(DenseOpKind::kGenericDense, 16u, 500000u, 5120u).sk == 1u);
    assert(select_dense_regime(DenseOpKind::kGenericDense, 16u, 262208u, 5120u).sk == 1u);
    assert(select_dense_regime(DenseOpKind::kSharedW13SwiGLU, 16u, 131136u, 5120u).sk == 1u);
    assert(select_dense_regime(DenseOpKind::kWoB, 256u, 50000u, 8192u).sk == 1u);
    assert(select_dense_regime(DenseOpKind::kWoB, 256u, 50000u, 8192u).bm == 64u);
    assert(!select_dense_regime(DenseOpKind::kWoB, 256u, 50000u, 8192u).load_first);

    std::printf("PASS_NP4_DENSE_REGIME_MATRIX\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="np4_dense_mat_") as td:
        src_p = Path(td) / "verify_np4_dense.cpp"
        bin_p = Path(td) / "verify_np4_dense"
        src_p.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_NP4_DENSE_REGIME_MATRIX" in r.stdout


def test_np4_7bucket_moe_and_fast_r1_rollback_sim_cpp20() -> None:
    """Extract & compile REAL NP-4 production logic from p3_moe_c4_b2_nax.metal, moe_dispatch.mm, impl.h, and exec.mm."""
    cxx = _find_cxx()
    p3_src = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    impl_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    # Extract REAL p3_moe_count_and_bucket_build flags, classification, gating & indirect blocks from Metal shader
    p3_fn = _extract_braced_function(p3_src, "kernel void p3_moe_count_and_bucket_build(")
    m_flags = re.search(
        r"const bool force_nax_no_mr4\s*=[\s\S]*?const uint fast_thresh\s*=[^;]+;",
        p3_fn,
    )
    assert m_flags is not None, "Failed to extract real flags/fast_thresh block from p3_moe_count_and_bucket_build"
    p3_flags_block = m_flags.group(0)

    m_cls = re.search(
        r"uint nb\[6\] = \{0u, 0u, 0u, 0u, 0u, 0u\};[\s\S]*?^\s{4}\}",
        p3_fn,
        re.MULTILINE,
    )
    assert m_cls is not None, "Failed to extract real tile classification block from p3_moe_count_and_bucket_build"
    p3_cls_block = m_cls.group(0)

    m_gate = re.search(
        r"const bool decouple_mr1\s*=[\s\S]*?const uint bm16_bucket\s*=[^;]+;",
        p3_fn,
    )
    assert m_gate is not None, "Failed to extract real decouple_mr1/use_bm16_fast block from p3_moe_count_and_bucket_build"
    p3_gate_block = m_gate.group(0)

    m_ind = re.search(
        r"if \(tid == 0u\) \{[\s\S]*?\n    \}",
        p3_fn,
    )
    assert m_ind is not None, "Failed to extract real indirect args block from p3_moe_count_and_bucket_build"
    p3_ind_block = m_ind.group(0).replace("device uint*", "uint32_t*")

    # Extract REAL use_direct_m16 guard line from moe_dispatch.mm
    m_dir = re.search(r"const bool use_direct_m16\s*=[^;]+;", moe_mm)
    assert m_dir is not None, "Failed to extract real use_direct_m16 guard from moe_dispatch.mm"
    dir_guard_line = m_dir.group(0)

    # Extract REAL FastR1RollbackSlot struct from v41_integrated_forward_impl.h
    snap_struct = _extract_braced_function(impl_h, "struct FastR1RollbackSlot {") + ";"

    # Extract REAL allocated_lps detection, snapshot capture & c_b==0 rollback blocks from v41_integrated_model_exec.mm
    step_fn = _extract_braced_function(exec_mm, "IntegratedForwardEngine::step_verify_tree_batch(")
    m_alloc_lps = re.search(r"if \(new_pos >= 0\) \{[\s\S]*?\n                \}", step_fn)
    assert m_alloc_lps is not None, "Failed to extract real allocated_lps loop from step_verify_tree_batch"
    alloc_lps_block = m_alloc_lps.group(0)

    m_cap = re.search(
        r"const int64_t\* eh = ehist \+ size_t\(sl\)[\s\S]*?std::memcpy\(snap\.old_win_ring_row\.data\(\)[\s\S]*?\n                \}",
        step_fn,
    )
    assert m_cap is not None, "Failed to extract real FastR1RollbackSlot capture block from step_verify_tree_batch"
    cap_block = m_cap.group(0)

    commit_fn = _extract_braced_function(exec_mm, "IntegratedForwardEngine::commit_verify_accepted(")
    m_rb = re.search(r"if \(accepted_counts\[b\] == 0u\) \{[\s\S]*?\n            \}", commit_fn)
    assert m_rb is not None, "Failed to extract real c_b==0 rollback block from commit_verify_accepted"
    rb_block = m_rb.group(0)

    cpp_src = f"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "moe/moe_c4_b2_pack.h"

static_assert(kP3NumBuckets == 7u && kP3W2IndBase == 7u && kP3NumIndirectSlots == 14u);
static_assert(kP3B1FastTileThreshC4 == 4u && kP3B1FastTileThreshB2 == 6u);
static_assert(kP3FlagForceNaxNoMr4 == 8u);

using std::min;
using uint = uint32_t;

struct MockArgs {{
    uint32_t B = 0u;
    uint32_t flags = 0u;
    uint64_t w13_b2_csr_ptr = 0ull;
    uint64_t w2_b2_csr_ptr = 0ull;
    uint32_t bucket_tile_stride = kP3MaxTilesPerBucket;
    uint64_t indirect_args_ptr = 0ull;
}};

struct SimResult {{
    std::array<uint32_t, kP3NumBuckets> totals{{}};
    std::array<uint32_t, kP3NumIndirectSlots * kP3IndirectStrideU32> ind{{}};
}};

static void assert_exact_indirect_args(
    const SimResult& res,
    const std::array<uint32_t, kP3NumBuckets>& expected_totals)
{{
    assert(res.totals == expected_totals);
    for (uint32_t b = 0u; b < kP3NumBuckets; ++b) {{
        const uint32_t nt = expected_totals[b];
        const uint32_t w13_x = (nt > 0u) ? kC4W13Nt : 0u;
        const uint32_t w2_x = (nt > 0u) ? kC4W2_64Nt : 0u;
        const uint32_t z = (nt > 0u) ? 1u : 0u;
        assert(res.ind[b * 3u + 0u] == w13_x);
        assert(res.ind[b * 3u + 1u] == nt);
        assert(res.ind[b * 3u + 2u] == z);
        assert(res.ind[(kP3W2IndBase + b) * 3u + 0u] == w2_x);
        assert(res.ind[(kP3W2IndBase + b) * 3u + 1u] == nt);
        assert(res.ind[(kP3W2IndBase + b) * 3u + 2u] == z);
    }}
}}

static SimResult run_real_count_bucket(
    uint32_t B, const std::vector<uint32_t>& ecounts, bool use_b2, bool force_nax)
{{
    SimResult out{{}};
    out.ind.fill(0xDEADBEEFu); // Poison to verify ALL 42 uint32s are overwritten by extracted shader code!
    MockArgs A{{}};
    A.B = B;
    A.flags = (force_nax ? kP3FlagForceNaxNoMr4 : 0u) | (use_b2 ? kP3FlagB2SparseDir : 0u);
    A.bucket_tile_stride = kP3MaxTilesPerBucket;
    A.indirect_args_ptr = reinterpret_cast<uint64_t>(out.ind.data());

    {p3_flags_block}
    std::array<uint32_t, 6> bucket_totals{{}};
    for (uint32_t c : ecounts) {{
        {p3_cls_block}
        for (uint32_t b = 0u; b < 6u; ++b) bucket_totals[b] += nb[b];
    }}
    {p3_gate_block}
    (void)bm16_bucket;
    const uint32_t tid = 0u;
    {p3_ind_block}
    for (uint32_t b = 0u; b < kP3NumBuckets; ++b) out.totals[b] = out.ind[b * 3u + 1u];
    return out;
}}

static bool eval_real_use_direct_m16(
    bool allow_direct_m16, bool unique_topk_per_tok, bool force_nax_no_mr4, uint32_t M_slots)
{{
    {dir_guard_line}
    return use_direct_m16;
}}

namespace omlx::v41 {{
static inline size_t win_ring_byte_offset(uint32_t layer, uint16_t slot, uint32_t ring_idx) {{
    return (size_t(layer) * 2u + size_t(slot)) * size_t(kWinSize) * size_t(kWinRowBytes)
         + size_t(ring_idx) * size_t(kWinRowBytes);
}}
}}

{snap_struct}

struct FakePool {{
    std::array<int32_t, 2> slot_pos{{-1, -1}};
    std::vector<int64_t> ehist;
    std::vector<float> pkv;
    std::vector<float> pgt;
    std::vector<uint8_t> wr;
    std::array<std::array<std::array<int32_t, 8>, 2>, kNumKvSrcLayers> pt{{}};

    FakePool()
        : ehist(2u * kEngramHistoryDepth, 0),
          pkv(2u * kNumRatio2SrcLayers * 2u * kHeadDim, 0.0f),
          pgt(2u * kNumRatio2SrcLayers * 2u * kHeadDim, 0.0f),
          wr(size_t(kNumLayers) * 2u * kWinSize * kWinRowBytes, 0u) {{
        for (auto& s : pt) for (auto& sl : s) sl.fill(-1);
    }}
    int32_t* slot_pos_data() {{ return slot_pos.data(); }}
    int64_t* engram_hist_data() {{ return ehist.data(); }}
    float* partial_kv_fp32_data() {{ return pkv.data(); }}
    float* partial_gate_fp32_data() {{ return pgt.data(); }}
    uint8_t* win_ring_data() {{ return wr.data(); }}
    int32_t get_page_table_entry(uint32_t src, uint16_t sl, uint32_t lp) const {{
        return pt[src][sl][lp];
    }}
    bool set_page_table_entry(uint32_t src, uint16_t sl, uint32_t lp, int32_t phys) {{
        pt[src][sl][lp] = phys;
        return true;
    }}
}};

struct FakeImpl {{
    FakePool p2_pool;
    std::vector<FastR1RollbackSlot> fast_r1_rollback_snaps;
}};

int main() {{
    // 1. REAL extracted p3_moe_count_and_bucket_build BM16_fast C4 (<=4) vs B2 (<=6) & EXACT all-42 indirect args
    {{
        auto c4_4 = run_real_count_bucket(8u, {{6, 6, 6, 6, 2}}, false, false);
        assert_exact_indirect_args(c4_4, {{1u, 0u, 0u, 0u, 0u, 4u, 0u}});
        auto c4_5 = run_real_count_bucket(8u, {{6, 6, 6, 6, 6}}, false, false);
        assert_exact_indirect_args(c4_5, {{0u, 5u, 0u, 0u, 0u, 0u, 0u}});
        auto b2_6 = run_real_count_bucket(8u, {{6, 6, 6, 6, 6, 6}}, true, false);
        assert_exact_indirect_args(b2_6, {{0u, 0u, 0u, 0u, 0u, 6u, 0u}});
        auto b2_7 = run_real_count_bucket(8u, {{6, 6, 6, 6, 6, 6, 6}}, true, false);
        assert_exact_indirect_args(b2_7, {{0u, 7u, 0u, 0u, 0u, 0u, 0u}});
    }}

    // 1b. Comprehensive BM=16/32/48/64 tile classification across ecounts {{0, 1, 2, 4, 6, 16, 17, 32, 33, 48, 49, 64, 65}}
    {{
        auto cls_all = run_real_count_bucket(
            8u, {{0, 1, 2, 4, 6, 16, 17, 32, 33, 48, 49, 64, 65}}, false, false);
        // MR4=3 (1,2,4), BM16=3 (6,16,tail of 65 -> BM16_fast), BM32=2 (17,32), BM48=2 (33,48), BM64=3 (49,64,65)
        assert_exact_indirect_args(cls_all, {{3u, 0u, 2u, 2u, 3u, 3u, 0u}});

        assert_exact_indirect_args(run_real_count_bucket(8u, {{0}},  false, false), {{0u, 0u, 0u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{1}},  false, false), {{1u, 0u, 0u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{2}},  false, false), {{1u, 0u, 0u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{4}},  false, false), {{1u, 0u, 0u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{6}},  false, false), {{0u, 0u, 0u, 0u, 0u, 1u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{16}}, false, false), {{0u, 0u, 0u, 0u, 0u, 1u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{17}}, false, false), {{0u, 0u, 1u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{32}}, false, false), {{0u, 0u, 1u, 0u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{33}}, false, false), {{0u, 0u, 0u, 1u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{48}}, false, false), {{0u, 0u, 0u, 1u, 0u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{49}}, false, false), {{0u, 0u, 0u, 0u, 1u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{64}}, false, false), {{0u, 0u, 0u, 0u, 1u, 0u, 0u}});
        assert_exact_indirect_args(run_real_count_bucket(8u, {{65}}, false, false), {{0u, 0u, 0u, 0u, 1u, 1u, 0u}});
    }}

    // 2. REAL extracted MR1 decoupling strictly B>=16 && mr24>0 && mr1>0
    {{
        auto b15 = run_real_count_bucket(15u, {{1, 1, 2, 3}}, false, false);
        assert_exact_indirect_args(b15, {{4u, 0u, 0u, 0u, 0u, 0u, 0u}});
        auto b16_only1 = run_real_count_bucket(16u, {{1, 1, 1}}, false, false);
        assert_exact_indirect_args(b16_only1, {{3u, 0u, 0u, 0u, 0u, 0u, 0u}});
        auto b16_mix = run_real_count_bucket(16u, {{1, 1, 2, 4}}, false, false);
        assert_exact_indirect_args(b16_mix, {{2u, 0u, 0u, 0u, 0u, 0u, 2u}});
    }}

    // 3. REAL extracted force_nax_no_mr4 disables MR4, MR1, and BM16_fast
    {{
        auto f = run_real_count_bucket(32u, {{1, 2, 4, 6}}, true, true);
        assert_exact_indirect_args(f, {{0u, 4u, 0u, 0u, 0u, 0u, 0u}});
    }}

    // 4. REAL extracted use_direct_m16 guard from moe_dispatch.mm
    assert(eval_real_use_direct_m16(true, true, false, 96u) == true);
    assert(eval_real_use_direct_m16(true, true, false, 97u) == false);
    assert(eval_real_use_direct_m16(true, false, false, 60u) == false);
    assert(eval_real_use_direct_m16(true, true, true, 60u) == false);
    assert(eval_real_use_direct_m16(false, true, false, 60u) == false);

    // 5. REAL extracted FastR1RollbackSlot struct, capture, allocated_lps & c_b==0 rollback / c_b==1 commit
    auto run_real_rollback = [&](int32_t old_pos, std::array<int32_t, kNumKvSrcLayers> pre_mapped,
                                 std::array<int32_t, kNumKvSrcLayers> expect_alloc, uint32_t acc_cnt) {{
        FakeImpl impl_obj;
        FakeImpl* impl_ = &impl_obj;
        const uint16_t sl = 1u;
        const uint32_t n_layers = kNumLayers;
        for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {{
            for (int32_t lp = 0; lp <= pre_mapped[s]; ++lp) {{
                impl_->p2_pool.set_page_table_entry(s, sl, uint32_t(lp), 100 + int32_t(s) * 10 + lp);
            }}
        }}
        uint8_t* wr = impl_->p2_pool.win_ring_data();
        int64_t* ehist = impl_->p2_pool.engram_hist_data();
        float* pkv_all = impl_->p2_pool.partial_kv_fp32_data();
        float* pgt_all = impl_->p2_pool.partial_gate_fp32_data();
        const int32_t new_pos = old_pos + 1;
        const uint32_t ring_idx = uint32_t(new_pos) & (kWinSize - 1u);

        impl_->p2_pool.slot_pos_data()[sl] = old_pos;
        for (uint32_t i = 0u; i < kEngramHistoryDepth; ++i) {{
            ehist[sl * kEngramHistoryDepth + i] = int64_t(11 + i);
        }}
        for (uint32_t r2 = 0u; r2 < kNumRatio2SrcLayers; ++r2) {{
            const size_t off = ((size_t(sl) * kNumRatio2SrcLayers + r2) * 2ULL) * kHeadDim;
            for (uint32_t d = 0u; d < kHeadDim; ++d) {{
                pkv_all[off + d] = float(r2 * kHeadDim + d + 1u);
                pgt_all[off + d] = 1000.0f + float(r2 * kHeadDim + d);
            }}
        }}
        for (uint32_t l = 0u; l < n_layers; ++l) {{
            std::memset(wr + omlx::v41::win_ring_byte_offset(l, sl, ring_idx), int((l + 7u) & 0xFFu), kWinRowBytes);
        }}

        FastR1RollbackSlot snap{{}};
        snap.slot_id = sl;
        snap.old_pos = old_pos;
        snap.new_pos = new_pos;
        snap.allocated_lps.fill(-1);
        {alloc_lps_block}
        assert(snap.allocated_lps == expect_alloc);
        {cap_block}
        // Verify exact payload byte count directly against the live FastR1RollbackSlot & runtime allocations
        const size_t live_snap_bytes = sizeof(snap.old_pos)
            + sizeof(snap.old_engram_hist)
            + snap.old_partial_kv.size() * sizeof(float)
            + snap.old_partial_gate.size() * sizeof(float)
            + snap.old_win_ring_row.size();
        assert(live_snap_bytes == 33436u);
        assert(32u * live_snap_bytes == 1069952u);
        impl_->fast_r1_rollback_snaps = {{snap}};

        // Simulate speculative forward mutation across ALL history entries, ratio-2 layers, and window-ring layers
        impl_->p2_pool.slot_pos_data()[sl] = new_pos;
        for (uint32_t i = 0u; i < kEngramHistoryDepth; ++i) {{
            ehist[sl * kEngramHistoryDepth + i] = int64_t(90 + i);
        }}
        for (uint32_t r2 = 0u; r2 < kNumRatio2SrcLayers; ++r2) {{
            const size_t off = ((size_t(sl) * kNumRatio2SrcLayers + r2) * 2ULL) * kHeadDim;
            for (uint32_t d = 0u; d < kHeadDim; ++d) {{
                pkv_all[off + d] = -100.0f - float(r2 * kHeadDim + d);
                pgt_all[off + d] = -200.0f - float(r2 * kHeadDim + d);
            }}
        }}
        for (uint32_t l = 0u; l < n_layers; ++l) {{
            std::memset(wr + omlx::v41::win_ring_byte_offset(l, sl, ring_idx), uint8_t(0xA0u + l), kWinRowBytes);
        }}
        for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {{
            if (expect_alloc[s] >= 0) impl_->p2_pool.set_page_table_entry(s, sl, uint32_t(expect_alloc[s]), 900 + int32_t(s));
        }}

        const std::vector<uint32_t> accepted_counts{{acc_cnt}};
        const uint32_t b = 0u;
        {rb_block}

        if (acc_cnt == 0u) {{
            assert(impl_->p2_pool.slot_pos_data()[sl] == old_pos);
            for (uint32_t i = 0u; i < kEngramHistoryDepth; ++i) {{
                assert(ehist[sl * kEngramHistoryDepth + i] == int64_t(11 + i));
            }}
            for (uint32_t r2 = 0u; r2 < kNumRatio2SrcLayers; ++r2) {{
                const size_t off = ((size_t(sl) * kNumRatio2SrcLayers + r2) * 2ULL) * kHeadDim;
                for (uint32_t d = 0u; d < kHeadDim; ++d) {{
                    assert(pkv_all[off + d] == float(r2 * kHeadDim + d + 1u));
                    assert(pgt_all[off + d] == 1000.0f + float(r2 * kHeadDim + d));
                }}
            }}
            for (uint32_t l = 0u; l < n_layers; ++l) {{
                const uint8_t* row = wr + omlx::v41::win_ring_byte_offset(l, sl, ring_idx);
                for (size_t byte_i = 0u; byte_i < kWinRowBytes; ++byte_i) {{
                    assert(row[byte_i] == uint8_t((l + 7u) & 0xFFu));
                }}
            }}
            for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {{
                for (int32_t lp = 0; lp < 8; ++lp) {{
                    const int32_t exp = (lp <= pre_mapped[s]) ? (100 + int32_t(s) * 10 + lp) : -1;
                    assert(impl_->p2_pool.get_page_table_entry(s, sl, uint32_t(lp)) == exp);
                }}
            }}
        }} else {{
            assert(impl_->p2_pool.slot_pos_data()[sl] == new_pos);
            for (uint32_t i = 0u; i < kEngramHistoryDepth; ++i) {{
                assert(ehist[sl * kEngramHistoryDepth + i] == int64_t(90 + i));
            }}
            for (uint32_t r2 = 0u; r2 < kNumRatio2SrcLayers; ++r2) {{
                const size_t off = ((size_t(sl) * kNumRatio2SrcLayers + r2) * 2ULL) * kHeadDim;
                for (uint32_t d = 0u; d < kHeadDim; ++d) {{
                    assert(pkv_all[off + d] == -100.0f - float(r2 * kHeadDim + d));
                    assert(pgt_all[off + d] == -200.0f - float(r2 * kHeadDim + d));
                }}
            }}
            for (uint32_t l = 0u; l < n_layers; ++l) {{
                const uint8_t* row = wr + omlx::v41::win_ring_byte_offset(l, sl, ring_idx);
                for (size_t byte_i = 0u; byte_i < kWinRowBytes; ++byte_i) {{
                    assert(row[byte_i] == uint8_t(0xA0u + l));
                }}
            }}
            for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {{
                for (int32_t lp = 0; lp < 8; ++lp) {{
                    const int32_t exp = (lp <= pre_mapped[s]) ? (100 + int32_t(s) * 10 + lp)
                                      : ((lp == expect_alloc[s]) ? (900 + int32_t(s)) : -1);
                    assert(impl_->p2_pool.get_page_table_entry(s, sl, uint32_t(lp)) == exp);
                }}
            }}
        }}
    }};

    run_real_rollback(-1,  {{-1, -1, -1, -1}}, {{-1, -1, -1,  0}}, 0u);
    run_real_rollback(0,   {{-1, -1, -1,  0}}, {{ 0,  0,  0, -1}}, 0u);
    run_real_rollback(1,   {{ 0,  0,  0,  0}}, {{-1, -1, -1, -1}}, 0u);
    run_real_rollback(127, {{ 0,  0,  0,  0}}, {{-1, -1, -1,  1}}, 0u);
    run_real_rollback(127, {{ 0,  0,  0,  0}}, {{-1, -1, -1,  1}}, 1u);
    run_real_rollback(255, {{ 0,  0,  0,  1}}, {{-1, -1, -1,  2}}, 0u);
    run_real_rollback(256, {{ 0,  0,  0,  2}}, {{ 1,  1,  1, -1}}, 0u);

    std::printf("PASS_NP4_MOE_AND_R1_LIVE\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="np4_moe_r1_") as td:
        src_p = Path(td) / "verify_np4_moe_r1.cpp"
        bin_p = Path(td) / "verify_np4_moe_r1"
        src_p.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_NP4_MOE_AND_R1_LIVE" in r.stdout


def test_np4_shaders_and_dispatchers_contract() -> None:
    """Verify 100% live production wiring across p3/p4 shaders, dispatchers, ext.mm, and exec.mm."""
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    p4 = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    d_h = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text(encoding="utf-8")
    d_mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text(encoding="utf-8")
    m_h = (NATIVE_ROOT / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    m_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    impl_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    # P3 7-bucket MoE, BM16_fast, direct_m16 v2, MR1 decoupling, force_nax_no_mr4
    for sym in (
        "kP3BucketBm16Fast",
        "kP3BucketBm16Std",
        "kP3BucketDirectM16",
        "kP3B1FastTileThreshC4",
        "kP3B1FastTileThreshB2",
        "kP3FlagForceNaxNoMr4",
        "p3_w13_nax_c4_16_fast",
        "p3_w13_nax_b2_16_fast",
        "p3_w2_nax_c4_16_fast",
        "p3_w2_nax_b2_16_fast",
        "p3_w13_nax_c4_ext_16_fast",
        "p3_w13_nax_c4_16_fast_fp32",
        "p3_w13_nax_c4_ext_16_fast_fp32",
        "p3_w13_nax_b2_16_fast_fp32",
        "p3_w2_nax_c4_ext_16_fast",
        "p3_w2_nax_c4_16_fast_fp32",
        "p3_w2_nax_c4_ext_16_fast_fp32",
        "p3_w2_nax_b2_16_fast_fp32",
        "p3_w13_mr1_c4",
        "p3_w13_mr1_c4_ext",
        "p3_w13_mr1_b2",
        "p3_w13_mr1_c4_fp32",
        "p3_w13_mr1_c4_ext_fp32",
        "p3_w13_mr1_b2_fp32",
        "p3_w2_mr1_c4",
        "p3_w2_mr1_c4_ext",
        "p3_w2_mr1_b2",
        "p3_w2_mr1_c4_fp32",
        "p3_w2_mr1_c4_ext_fp32",
        "p3_w2_mr1_b2_fp32",
        "p3_moe_scatter_and_gather_x",
        "p3_w13_mr4_b2_fp32",
        "exec_w2_mr1_dualhalf",
        "tg_gather_pos[96]",
        "const uint total_bm16_tiles = sg_offs[11u] + sg_sums[11u];",
    ):
        assert sym in p3, f"Missing in p3 shader: {sym}"

    # P4 cold-SLC kernels + static_assert safety guards + no BM=128 wo_a
    for sym in (
        "k_p4_gemv_n4_4sg_b4",
        "k_p4_gemv_wqb_rope_n32_8sg_b4",
        "k_p4_gemv_wqb_rope_n32_8sg_b6",
        "k_p4_dense_bm48_skn",
        "k_p4_dense_bm16_skn",
        "k_p4_dense_bm128_nsg8_skn_rf",
        "k_p4_dense_bm128_nsg8_skn_lf",
        "k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf",
        "k_p4_splitk_reduce_bf16",
        "static_assert(!(BM == 128 && !SPLIT_K)",
    ):
        assert sym in p4, f"Missing in p4 shader: {sym}"

    # Dispatchers
    assert "encode_nax_gemm_part_only" in d_mm
    assert "encode_nax_splitk_reduce_only" in d_mm
    assert "if (plan.regime == DenseRegime::kDecodeGemvB1to3)" in d_mm
    assert "(M_slots <= 96u)" in m_mm
    assert "unique_topk_per_tok" in m_mm
    assert "kP3W2IndBase + uint32_t(b)" in m_mm
    assert "enable_mr1_decouple = (!force_nax_no_mr4) && (B >= 16u);" in m_mm
    w13_fp32_ver = _extract_braced_function(m_mm, "void MoeDispatcher::encode_w13_fp32_verify(")
    assert "for (uint32_t b = 0u; b < kP3NumBuckets; ++b)" in w13_fp32_ver
    assert "pso_w13_fp32_[mode][b]" in w13_fp32_ver
    w2_fp32_ver = _extract_braced_function(m_mm, "void MoeDispatcher::encode_w2_fp32_verify(")
    assert "for (uint32_t b = 0u; b < kP3NumBuckets; ++b)" in w2_fp32_ver
    assert "pso_w2_fp32_[mode][b]" in w2_fp32_ver

    # Runtime wiring: transactional fast_r1_decode + active_slots + pipelined sh_w2 + MTP t_n==1 Schedule L
    assert "struct FastR1RollbackSlot" in impl_h
    assert "allocated_lps" in impl_h
    assert "bool fast_r1_committed = false;" in impl_h
    assert "req.active_slots = seq_slot_ids;" in ext_mm
    assert "impl_->fast_r1_committed" in exec_mm
    assert "impl_->fast_r1_rollback_snaps" in exec_mm
    assert "snap.allocated_lps[src]" in exec_mm
    assert "select_shared_w2_pipelined_regime" in exec_mm
    assert "encode_nax_gemm_part_only" in exec_mm
    assert "encode_nax_splitk_reduce_only" in exec_mm
    assert "/*has_shared_mode=*/2u, topo.swiglu_limit, mtp_topk, mtp_ne" in exec_mm
    assert "encode_b1_w2_160tg_6sg_fused_add(enc4, at, lwp, mscr, mtp_topk);" in exec_mm
    assert "req.multiseq_meta.emit_logit_mask[b] == 0u" in exec_mm
    assert "req.multiseq_meta.seq_start_pos[b] != cur_pos + 1" in exec_mm

    # Core dispatcher & runtime safety regression contracts
    # F1: 64 MiB cap_splitk + default SK=1 in M>=49
    assert "cap_splitk" in d_mm
    assert "(64ULL << 20)" in d_mm
    # F2: MTP t_n==1 true 4-phase Schedule L (no encode_gate_fp32_mtl4 inside if (t_n == 1u)!)
    mtp_fn = _extract_braced_function(
        exec_mm, "bool IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked("
    )
    assert "/*has_shared_mode=*/2u, topo.swiglu_limit, mtp_topk, mtp_ne" in mtp_fn
    mtp_tn1_block = _extract_braced_function(mtp_fn, "if (t_n == 1u) {")
    assert "encode_gate_stage_a_mtl4" in mtp_tn1_block
    assert "encode_gate_stage_b_mtl4" in mtp_tn1_block
    assert "encode_gate_fp32_mtl4" not in mtp_tn1_block
    # F3: fast_r1_decode strict validation
    assert "req.multiseq_meta.total_tokens == B" in exec_mm
    assert "req.multiseq_meta.seq_offset[b] != b" in exec_mm
    assert "(accepted_nodes.empty() || accepted_nodes.size() == B)" in exec_mm
    assert "(accepted_nodes[b].size() != 1u || accepted_nodes[b][0] != 0u)" in exec_mm
    assert "accepted_counts[b] == 0u && !accepted_nodes[b].empty()" in exec_mm
    # F4: Exact routed dispatch count returned by encode_batched_with_shared_w2
    assert "uint32_t encode_batched_with_shared_w2(" in m_h
    assert "dispatches += 14u;" not in exec_mm
    assert exec_mm.count("dispatches += impl_->p3_moe.encode_batched_with_shared_w2(") == 2
    # F5: Fail-closed gemv_args_gpu_addr
    assert "uint64_t gemv_args_gpu_addr = 0ull" not in d_h
    assert "if (gemv_args_gpu_addr == 0ull) return 0u;" in d_mm
    # F6: Explicit k_p4_gemv_n32_8sg_b4 executable parity check (DenseOpKind::kSharedW2 at M = 2, 4)
    test4_block = _extract_braced_function(d_mm, "for (uint32_t M : {2u, 4u}) {")
    assert "select_dense_regime(DenseOpKind::kSharedW2, M, N, K)" in test4_block
    assert "disp.encode_nax_gemm_part_only(enc, at, DenseOpKind::kSharedW2, M, N, K, 0ull, &sh_plan" in test4_block
    assert "out_report->oob_canary_violations += check_canaries(bOut" in test4_block
    assert "compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size())" in test4_block
    assert "out_report->max_rel_l2_b2_b3_gemv = std::max(out_report->max_rel_l2_b2_b3_gemv, rel);" in test4_block


def test_np4_audit_real_code_r22(tmp_path: Path) -> None:
    """Exercise formal/audit_real_code.py check_r22_np4_fast_r1_and_mtp_tn1 across real repo & mutations."""
    mod_name = "_np4_audit_real_code_r22"
    mod_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    assert spec is not None and spec.loader is not None
    audit_real_code = importlib.util.module_from_spec(spec)
    prev_mod = sys.modules.get(mod_name)
    sys.modules[mod_name] = audit_real_code
    try:
        spec.loader.exec_module(audit_real_code)

        assert audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(REPO_ROOT) == []

        # Missing files -> no-op empty list
        assert audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path / "absent") == []

        # Synthetic broken tree exercises missing / weakened / out-of-scope guards
        rt = tmp_path / "omlx/native/deepseek_v41_metal41/runtime"
        rt.mkdir(parents=True)
        (rt / "v41_integrated_forward_impl.h").write_text(
            "struct FastR1RollbackSlot { int x; };\nint allocated_lps;\n", encoding="utf-8"
        )
        (rt / "v41_metal41_ext.mm").write_text("void f() {}\n", encoding="utf-8")
        (rt / "v41_integrated_model_exec.mm").write_text(
            "void IntegratedForwardEngine::step_verify_tree_batch() {\n"
            "  const char* s = \"}{\\\"}\"; char c = '{'; (void)s; (void)c;\n"
            "  if (impl_->verify_stage_pending && req.transactional_verify) {}\n"
            "}\n",
            encoding="utf-8",
        )
        findings = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert all(f.rule == "R22_NP4_FAST_R1_AND_MTP_TN1" for f in findings)
        assert any("lacks allocated_lps" in f.message for f in findings)
        assert any("weakened with &&" in f.message for f in findings)
        assert any("missing unconditional" in f.message for f in findings)
        assert any("impl_->fast_r1_committed = true;" in f.message for f in findings)
        assert any("Missing IntegratedForwardEngine::commit_verify_accepted" in f.message for f in findings)
        assert any("encode_dspark_mtp_forward_locked" in f.message for f in findings)

        # Unbalanced braces caught cleanly on struct, step_verify_tree_batch, and commit_verify_accepted
        (rt / "v41_integrated_forward_impl.h").write_text("struct FastR1RollbackSlot {\n", encoding="utf-8")
        (rt / "v41_integrated_model_exec.mm").write_text(
            "void IntegratedForwardEngine::step_verify_tree_batch() {\n", encoding="utf-8"
        )
        findings_unbal = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert sum("unbalanced braces" in f.message for f in findings_unbal) >= 2

        (rt / "v41_integrated_model_exec.mm").write_text(
            "void IntegratedForwardEngine::commit_verify_accepted() {\n", encoding="utf-8"
        )
        findings_commit_unbal = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert any("commit_verify_accepted has unbalanced braces" in f.message for f in findings_commit_unbal)

        # Missing if (impl_->fast_r1_committed) branch inside commit_verify_accepted must be caught
        (rt / "v41_integrated_model_exec.mm").write_text(
            "void IntegratedForwardEngine::commit_verify_accepted() {\n"
            "  const char* q = \"{\\\"\"; (void)q;\n"
            "}\n",
            encoding="utf-8",
        )
        findings_commit_no_branch = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert any("missing balanced if (impl_->fast_r1_committed) branch" in f.message for f in findings_commit_no_branch)

        # Out-of-scope commit_verify_accepted needles placed outside if (impl_->fast_r1_committed) must be caught!
        (rt / "v41_integrated_model_exec.mm").write_text(
            "void decoy() {\n"
            "  // snap.allocated_lps[src]\n"
            "  auto x = \"snap.allocated_lps[src]\"; (void)x;\n"
            "}\n"
            "void IntegratedForwardEngine::commit_verify_accepted() {\n"
            "  if (impl_->fast_r1_committed) { const char* q = \"{\\\"\"; (void)q; }\n"
            "  auto outside = \"snap.allocated_lps[src] impl_->fast_r1_committed = false;\"; (void)outside;\n"
            "}\n",
            encoding="utf-8",
        )
        findings_commit_miss = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert any("impl_->fast_r1_committed = false;" in f.message for f in findings_commit_miss)
        assert any("snap.allocated_lps[src]" in f.message for f in findings_commit_miss)
        assert any("accepted_nodes batch size check" in f.message for f in findings_commit_miss)
        assert any("c_b==1 accepted_nodes size/root check" in f.message for f in findings_commit_miss)
        assert any("c_b==0 non-empty accepted_nodes rejection" in f.message for f in findings_commit_miss)

        # Scoped t_n == 1u block inside encode_dspark_mtp_forward_locked calling encode_gate_fp32_mtl4
        (rt / "v41_integrated_forward_impl.h").write_text("struct Empty {};\n", encoding="utf-8")
        (rt / "v41_integrated_model_exec.mm").write_text(
            "void IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked() {\n"
            "  if (t_n == 1u) { if (true) { encode_gate_fp32_mtl4(); } }\n"
            "}\n",
            encoding="utf-8",
        )
        findings_tn1 = audit_real_code.check_r22_np4_fast_r1_and_mtp_tn1(tmp_path)
        assert any("has_shared_mode=2u" in f.message for f in findings_tn1)
        assert any("stage_a_mtl4" in f.message for f in findings_tn1)
        assert any("encode_gate_fp32_mtl4" in f.message for f in findings_tn1)
    finally:
        if prev_mod is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev_mod


def test_np4_moe_num_psos_total_and_wqb_b6_guard() -> None:
    moe_h = (NATIVE_ROOT / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    fwd_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    fwd_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8")
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")

    assert "uint32_t num_psos_total_compiled() const { return num_psos_total_; }" in moe_h
    assert "uint32_t num_psos_total_ = 0u;" in moe_h
    assert "num_psos_total_ = 0u;" in moe_mm

    # Verify EVERY compiled PSO creation path in moe_dispatch.mm goes through make_pso and increments num_psos_total_++
    make_pso_block = _extract_braced_function(moe_mm, "auto make_pso = [&](")
    assert "newComputePipelineStateWithDescriptor" in make_pso_block
    assert "num_psos_total_++;" in make_pso_block
    assert moe_mm.count("newComputePipelineState") == make_pso_block.count("newComputePipelineState")
    assert moe_mm.count("newComputePipelineState") == 1
    assert moe_mm.find("num_psos_total_ = 0u;") < moe_mm.find('make_pso("')

    # Production C ABI + IntegratedForwardEngine + nanobind PSO count wiring
    assert "v41_p3_pso_total_count(const V41P3Context* ctx);" in moe_h
    assert "uint32_t v41_p3_pso_total_count(const V41P3Context* ctx)" in moe_mm
    assert "ctx->dispatcher.num_psos_total_compiled()" in moe_mm
    assert "uint32_t p3_pso_total_count = 0;" in fwd_h
    assert "s.p3_pso_total_count = impl_->p3_moe.num_psos_total_compiled();" in fwd_mm
    assert 'd["p3_pso_total_count"] = s.p3_pso_total_count;' in ext_mm

    dense_mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text(encoding="utf-8")
    assert "else if (B <= 6u)" in dense_mm
    assert "p_gemv_wqb_rope_n32_b6" in dense_mm
    assert "p_gemv_wqb_rope_bn" in dense_mm


def test_np4_fast_r1_eligibility_cpp20() -> None:
    """Compile and execute the real fast_r1_decode eligibility block extracted from v41_integrated_model_exec.mm."""
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    step_fn = _extract_braced_function(exec_mm, "IntegratedForwardEngine::step_verify_tree_batch(")
    elig_block = _extract_braced_function(step_fn, "if (req.has_multiseq_meta && !req.save_verify_state) {")
    cpp_src = f"""
#include <array>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

constexpr uint32_t kMaxBatch = 32u;
constexpr uint32_t kMaxPagesPerSeq = 1024u;
constexpr uint32_t kPageRows = 128u;

struct FakeMultiSeq {{
    uint32_t num_seqs = 1u;
    uint32_t total_tokens = 1u;
    std::array<uint16_t, kMaxBatch> slot_id{{}};
    std::array<uint32_t, kMaxBatch> seq_len{{}};
    std::array<uint32_t, kMaxBatch> seq_offset{{}};
    std::array<uint8_t, kMaxBatch> emit_logit_mask{{}};
    std::array<int32_t, kMaxBatch> seq_start_pos{{}};
}};
struct FakeReq {{
    bool has_multiseq_meta = true;
    bool save_verify_state = false;
    bool skip_logits = false;
    std::vector<int32_t> input_ids;
    std::vector<uint64_t> tree_anc_masks;
    std::vector<uint32_t> tree_depths;
    std::vector<uint16_t> tree_parents;
    FakeMultiSeq multiseq_meta{{}};
}};
struct FakeRes {{ std::string error; }};
struct FakePool {{
    std::array<int32_t, kMaxBatch> pos{{}};
    int32_t* slot_pos_data() {{ return pos.data(); }}
}};
struct FakeImpl {{ FakePool p2_pool{{}}; }};

static FakeRes eval_elig(const FakeReq& req, FakeImpl* impl_) {{
    FakeRes err_res{{}};
    bool fast_r1_decode = false;
    uint32_t fast_B = 0u;
    {elig_block}
    if (!fast_r1_decode) err_res.error = "FALLBACK";
    else err_res.error = "FAST_" + std::to_string(fast_B);
    return err_res;
}}

static FakeReq make_base(int32_t cur_pos) {{
    FakeReq r{{}};
    r.input_ids = {{42}};
    r.multiseq_meta.num_seqs = 1u;
    r.multiseq_meta.total_tokens = 1u;
    r.multiseq_meta.slot_id[0] = 3u;
    r.multiseq_meta.seq_len[0] = 1u;
    r.multiseq_meta.seq_offset[0] = 0u;
    r.multiseq_meta.emit_logit_mask[0] = 1u;
    r.multiseq_meta.seq_start_pos[0] = cur_pos + 1;
    return r;
}}

int main() {{
    FakeImpl impl{{}};
    impl.p2_pool.pos[3] = 127;
    impl.p2_pool.pos[5] = 42;
    assert(eval_elig(make_base(127), &impl).error == "FAST_1");

    // Positive B=2 distinct valid slots
    FakeReq r_b2{{}};
    r_b2.input_ids = {{10, 20}};
    r_b2.multiseq_meta.num_seqs = 2u;
    r_b2.multiseq_meta.total_tokens = 2u;
    r_b2.multiseq_meta.slot_id[0] = 3u;
    r_b2.multiseq_meta.slot_id[1] = 5u;
    r_b2.multiseq_meta.seq_len[0] = 1u;
    r_b2.multiseq_meta.seq_len[1] = 1u;
    r_b2.multiseq_meta.seq_offset[0] = 0u;
    r_b2.multiseq_meta.seq_offset[1] = 1u;
    r_b2.multiseq_meta.emit_logit_mask[0] = 1u;
    r_b2.multiseq_meta.emit_logit_mask[1] = 1u;
    r_b2.multiseq_meta.seq_start_pos[0] = 128;
    r_b2.multiseq_meta.seq_start_pos[1] = 43;
    assert(eval_elig(r_b2, &impl).error == "FAST_2");

    // num_seqs == 0 and num_seqs > 32 fall back cleanly
    FakeReq r_b0 = make_base(127);
    r_b0.multiseq_meta.num_seqs = 0u;
    r_b0.multiseq_meta.total_tokens = 0u;
    r_b0.input_ids.clear();
    assert(eval_elig(r_b0, &impl).error == "FALLBACK");

    FakeReq r_b33 = make_base(127);
    r_b33.multiseq_meta.num_seqs = 33u;
    r_b33.multiseq_meta.total_tokens = 33u;
    r_b33.input_ids.assign(33u, 1);
    assert(eval_elig(r_b33, &impl).error == "FALLBACK");

    // total_tokens != B and input_ids.size() != B fall back cleanly
    FakeReq r_tot = make_base(127);
    r_tot.multiseq_meta.total_tokens = 2u;
    assert(eval_elig(r_tot, &impl).error == "FALLBACK");

    FakeReq r_ids = make_base(127);
    r_ids.input_ids = {{42, 43}};
    assert(eval_elig(r_ids, &impl).error == "FALLBACK");

    // seq_len[b] != 1 and seq_offset[b] != b fall back cleanly
    FakeReq r_len = make_base(127);
    r_len.multiseq_meta.seq_len[0] = 2u;
    assert(eval_elig(r_len, &impl).error == "FALLBACK");

    FakeReq r_off = make_base(127);
    r_off.multiseq_meta.seq_offset[0] = 1u;
    assert(eval_elig(r_off, &impl).error == "FALLBACK");

    // slot_id >= kMaxBatch falls back cleanly
    FakeReq r_sl = make_base(127);
    r_sl.multiseq_meta.slot_id[0] = static_cast<uint16_t>(kMaxBatch);
    assert(eval_elig(r_sl, &impl).error == "FALLBACK");

    // Duplicate slot_id across B >= 2 falls back cleanly
    FakeReq r_dup = r_b2;
    r_dup.multiseq_meta.slot_id[1] = 3u;
    r_dup.multiseq_meta.seq_start_pos[1] = 128;
    assert(eval_elig(r_dup, &impl).error == "FALLBACK");

    // cur_pos < -1 falls back cleanly (cur_pos == -1 is valid initial token)
    impl.p2_pool.pos[3] = -2;
    assert(eval_elig(make_base(-2), &impl).error == "FALLBACK");
    impl.p2_pool.pos[3] = -1;
    assert(eval_elig(make_base(-1), &impl).error == "FAST_1");

    // cur_pos + 1 >= kMaxSeqTokens (incl. INT32_MAX without signed overflow UB) falls back cleanly
    constexpr int32_t kMaxTok = static_cast<int32_t>(kMaxPagesPerSeq * kPageRows);
    impl.p2_pool.pos[3] = kMaxTok - 2;
    assert(eval_elig(make_base(kMaxTok - 2), &impl).error == "FAST_1");
    impl.p2_pool.pos[3] = kMaxTok - 1;
    assert(eval_elig(make_base(kMaxTok - 1), &impl).error == "FALLBACK");
    FakeReq r_imax = make_base(0);
    r_imax.multiseq_meta.seq_start_pos[0] = INT32_MAX;
    impl.p2_pool.pos[3] = INT32_MAX;
    assert(eval_elig(r_imax, &impl).error == "FALLBACK");
    impl.p2_pool.pos[3] = 127;

    // emit_logit_mask == 0 falls back when !skip_logits, stays fast when skip_logits == true
    FakeReq r_no_emit = make_base(127);
    r_no_emit.multiseq_meta.emit_logit_mask[0] = 0u;
    assert(eval_elig(r_no_emit, &impl).error == "FALLBACK");
    r_no_emit.skip_logits = true;
    assert(eval_elig(r_no_emit, &impl).error == "FAST_1");

    // seq_start_pos != cur_pos + 1 falls back cleanly
    FakeReq r_bad_pos = make_base(127);
    r_bad_pos.multiseq_meta.seq_start_pos[0] = 129;
    assert(eval_elig(r_bad_pos, &impl).error == "FALLBACK");

    // Invalid non-trivial and mismatched R=1 tree metadata rejected before stripping
    FakeReq r_anc = make_base(127); r_anc.tree_anc_masks = {{2ULL}};
    assert(eval_elig(r_anc, &impl).error.find("tree_anc_masks") != std::string::npos);
    FakeReq r_anc_sz = make_base(127); r_anc_sz.tree_anc_masks = {{1ULL, 1ULL}};
    assert(eval_elig(r_anc_sz, &impl).error.find("tree_anc_masks size") != std::string::npos);

    FakeReq r_dep = make_base(127); r_dep.tree_depths = {{1u}};
    assert(eval_elig(r_dep, &impl).error.find("tree_depths") != std::string::npos);
    FakeReq r_dep_sz = make_base(127); r_dep_sz.tree_depths = {{0u, 0u}};
    assert(eval_elig(r_dep_sz, &impl).error.find("tree_depths size") != std::string::npos);

    FakeReq r_par = make_base(127); r_par.tree_parents = {{0u}};
    assert(eval_elig(r_par, &impl).error.find("tree_parents") != std::string::npos);
    FakeReq r_par_sz = make_base(127); r_par_sz.tree_parents = {{0xFFFFu, 0xFFFFu}};
    assert(eval_elig(r_par_sz, &impl).error.find("tree_parents size") != std::string::npos);

    std::printf("PASS_FAST_R1_ELIG\\n");
    return 0;
}}
"""
    cxx = _find_cxx()
    with tempfile.TemporaryDirectory(prefix="np4_elig_") as td:
        src = Path(td) / "np4_elig.cpp"
        exe = Path(td) / "np4_elig"
        src.write_text(cpp_src, encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        assert "PASS_FAST_R1_ELIG" in out
