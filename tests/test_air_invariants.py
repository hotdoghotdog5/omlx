"""
Pure-CPU pytest suite for formal/air/check_air_invariants.py (T1-1)
and formal/silicon/check_applegpu_nt.py FC matrix self-check (T1-4).

Zero GPU / Metal runtime calls — uses offline `metal -std=metal4.1 -fmetal-math-mode=safe -S -emit-llvm`
and host `clang++ -std=c++20` only.

Run:
  /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python -m pytest --noconftest tests/test_air_invariants.py -v
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECK_AIR = REPO_ROOT / "formal/air/check_air_invariants.py"
CHECK_NT = REPO_ROOT / "formal/silicon/check_applegpu_nt.py"
PY = sys.executable


def _run_air(args: list[str], tmp_path: pathlib.Path) -> tuple[int, dict, str]:
    jout = tmp_path / "report.json"
    cmd = [PY, str(CHECK_AIR), *args, "--json-out", str(jout)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(jout.read_text(encoding="utf-8")) if jout.exists() else {}
    return r.returncode, data, r.stdout + r.stderr


def _finding_codes(data: dict) -> list[str]:
    return [f["code"] for s in data.get("shaders", []) for f in s.get("findings", [])]


# ---------------------------------------------------------------------------
# (a) Synthetic addrspace(3) WAR race without barrier -> fixed with barrier
# ---------------------------------------------------------------------------

def test_anticheat_tg_war_race_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad_war.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_war_bad(
    device uint* out [[buffer(0)]],
    const device uint* inp [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh_pref[4];
    if (tid == 0u) {
        sh_pref[0] = inp[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = sh_pref[0];
    // Missing barrier here! tid==0 overwrites sh_pref[0] while other lanes read it.
    if (tid == 0u) {
        sh_pref[0] = cur + inp[1];
    }
    out[tid] = cur;
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "b"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on WAR race, got rc=0:\n{out}"
    assert "TG_WAR_RACE" in codes, f"Expected TG_WAR_RACE in {codes}:\n{out}"

    good = tmp_path / "good_war.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_war_good(
    device uint* out [[buffer(0)]],
    const device uint* inp [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh_pref[4];
    if (tid == 0u) {
        sh_pref[0] = inp[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = sh_pref[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sh_pref[0] = cur + inp[1];
    }
    out[tid] = cur;
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "b"], tmp_path / "good")
    assert rc_ok == 0, f"Expected clean pass on barrier-fixed WAR kernel, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (b) Synthetic dynamic-indexed alloca -> fixed with register/constant select
# ---------------------------------------------------------------------------

def test_anticheat_dynamic_alloca_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad_alloca.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_dyn_alloca(
    device float* out [[buffer(0)]],
    const device uint* idx [[buffer(1)]],
    const device float* inp [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    float arr[16];
    for (uint i = 0u; i < 16u; ++i) {
        arr[i] = inp[tid * 16u + i];
    }
    uint k = idx[tid] & 15u;
    arr[k] = arr[k] + 1.0f;
    out[tid] = arr[(k + 3u) & 15u];
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "a"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on dynamic alloca, got rc=0:\n{out}"
    assert "ALLOCA_DYNAMIC_INDEX" in codes, f"Expected ALLOCA_DYNAMIC_INDEX in {codes}:\n{out}"

    good = tmp_path / "good_alloca.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_no_alloca(
    device float* out [[buffer(0)]],
    const device uint* idx [[buffer(1)]],
    const device float* inp [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint k = idx[tid] & 15u;
    float a = inp[tid * 16u + k] + 1.0f;
    float b = inp[tid * 16u + ((k + 3u) & 15u)];
    out[tid] = a + b;
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "a"], tmp_path / "good")
    assert rc_ok == 0, f"Expected clean pass without dynamic alloca, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (c) Synthetic thread-ID divergent threadgroup_barrier -> fixed outside branch
# ---------------------------------------------------------------------------

def test_anticheat_warpdrf_divergent_barrier_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad_div.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_div_bad(
    device uint* out [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh[64];
    sh[tid] = tid;
    if (tid < 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out[tid] = sh[tid ^ 1u];
    } else {
        out[tid] = tid;
    }
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "b"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on divergent barrier, got rc=0:\n{out}"
    assert "WARPDRF_DIVERGENT_WG_BARRIER" in codes, f"Expected WARPDRF_DIVERGENT_WG_BARRIER in {codes}:\n{out}"

    good = tmp_path / "good_div.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_div_good(
    device uint* out [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh[64];
    sh[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        out[tid] = sh[tid ^ 1u];
    } else {
        out[tid] = tid;
    }
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "b"], tmp_path / "good")
    assert rc_ok == 0, f"Expected clean pass with uniform barrier, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (d) Synthetic host-vs-Metal struct size mismatch -> fixed with matching struct
# ---------------------------------------------------------------------------

def test_anticheat_abi_size_mismatch_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad_hdr = tmp_path / "bad_abi.h"
    bad_hdr.write_text(
        """#pragma once
#include <cstdint>
struct SynthAbiParams {
    uint64_t ptr;
    uint32_t n;
    uint32_t pad0;
    uint64_t extra_host_only;  // Causes 8-byte drift vs Metal!
};
""",
        encoding="utf-8",
    )
    metal_src = tmp_path / "abi_kern.metal"
    metal_src.write_text(
        """#include <metal_stdlib>
using namespace metal;
struct SynthAbiParams {
    uint64_t ptr;
    uint32_t n;
    uint32_t pad0;
};
kernel void k_abi_test(
    constant SynthAbiParams& P [[buffer(0)]],
    device uint* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < P.n) out[tid] = P.pad0;
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(
        ["--file", str(metal_src), "--pass", "c", "--host-header", str(bad_hdr), "--host-struct", "SynthAbiParams"],
        tmp_path / "bad",
    )
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on ABI mismatch, got rc=0:\n{out}"
    assert "ABI_SIZE_MISMATCH" in codes, f"Expected ABI_SIZE_MISMATCH in {codes}:\n{out}"

    good_hdr = tmp_path / "good_abi.h"
    good_hdr.write_text(
        """#pragma once
#include <cstdint>
struct SynthAbiParams {
    uint64_t ptr;
    uint32_t n;
    uint32_t pad0;
};
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(
        ["--file", str(metal_src), "--pass", "c", "--host-header", str(good_hdr), "--host-struct", "SynthAbiParams"],
        tmp_path / "good",
    )
    assert rc_ok == 0, f"Expected clean ABI match, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (e) Synthetic exponent-shift overflow trap (S-0265 #2) -> fixed with clamp
# ---------------------------------------------------------------------------

def test_anticheat_exp_shift_overflow_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad_exp.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_exp_ovf_bad(
    device float* out [[buffer(0)]],
    const device uint* bases [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint b2_base = bases[tid];
    out[tid] = as_type<float>((b2_base + 14u) << 23);
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "a"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on unclamped (b2_base + 14u) << 23, got rc=0:\n{out}"
    assert "EXP_SHIFT_OVERFLOW_TRAP" in codes, f"Expected EXP_SHIFT_OVERFLOW_TRAP in {codes}:\n{out}"

    good = tmp_path / "good_exp.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_exp_ovf_good(
    device float* out [[buffer(0)]],
    const device uint* bases [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint b2_base = bases[tid];
    uint e = min(b2_base + 14u, 254u);
    out[tid] = as_type<float>(e << 23);
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "a"], tmp_path / "good")
    assert rc_ok == 0, f"Expected clean pass with clamped exponent, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (f) Synthetic host-to-shader orphan buffer slot binding (S-0166 #4 / S-0239 #4)
# ---------------------------------------------------------------------------

def test_anticheat_host_binding_orphan_slot_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    fake_mm = tmp_path / "fake_dispatch.mm"
    fake_mm.write_text(
        """void dispatch_k(id<MTLComputeCommandEncoder> enc, id<MTLArgumentTable> tbl) {
    id<MTLComputePipelineState> pso_foo = make_pso(@"k_slot_test");
    [tbl setAddress:addr0 atIndex:0];
    [tbl setAddress:addr1 atIndex:1];
    [enc setArgumentTable:tbl];
    [enc setComputePipelineState:pso_foo];
}
""",
        encoding="utf-8",
    )
    bad_metal = tmp_path / "bad_slots.metal"
    bad_metal.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_slot_test(
    device uint* out [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    out[tid] = tid;
}
""",
        encoding="utf-8",
    )
    fake_hdr = tmp_path / "empty.h"
    fake_hdr.write_text("#pragma once\n", encoding="utf-8")
    rc, data, out = _run_air(
        ["--file", str(bad_metal), "--pass", "c", "--host-header", str(fake_hdr), "--host-mm", str(fake_mm)],
        tmp_path / "bad",
    )
    codes = _finding_codes(data)
    assert rc != 0, f"Expected failure on orphan buffer slot atIndex:1, got rc=0:\n{out}"
    assert "HOST_BINDING_ORPHAN_SLOT" in codes, f"Expected HOST_BINDING_ORPHAN_SLOT in {codes}:\n{out}"

    good_metal = tmp_path / "good_slots.metal"
    good_metal.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_slot_test(
    device uint* out [[buffer(0)]],
    const device uint* mask [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    out[tid] = mask[tid];
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(
        ["--file", str(good_metal), "--pass", "c", "--host-header", str(fake_hdr), "--host-mm", str(fake_mm)],
        tmp_path / "good",
    )
    assert rc_ok == 0, f"Expected clean pass when [[buffer(1)]] is declared, got {rc_ok}:\n{out_ok}"
    assert _finding_codes(data_ok) == []


# ---------------------------------------------------------------------------
# (g) check_applegpu_nt.py --self-check (100% FC coverage, pure CPU)
# ---------------------------------------------------------------------------

def test_check_applegpu_nt_self_check_passes() -> None:
    r = subprocess.run([PY, str(CHECK_NT), "--self-check"], capture_output=True, text=True)
    assert r.returncode == 0, f"--self-check failed:\n{r.stdout}\n{r.stderr}"
    assert "PASS" in r.stdout


def test_check_applegpu_nt_fc_coverage_fails_closed_on_missing_fc(tmp_path: pathlib.Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "formal/silicon"))
    try:
        import check_applegpu_nt as nt
    finally:
        sys.path.pop(0)

    sh_dir = tmp_path / "shaders"
    inc_dir = tmp_path / "include"
    sh_dir.mkdir()
    inc_dir.mkdir()
    # Create 13 dummy shaders where p6 declares an uncovered FC 9
    for i in range(13):
        name = "p6_csa2_w0p2v3.metal" if i == 0 else f"dummy_{i}.metal"
        body = "constant bool kExtra [[function_constant(9)]];\n" if i == 0 else ""
        (sh_dir / name).write_text(body, encoding="utf-8")
    errs = nt.verify_fc_matrix_coverage(sh_dir, inc_dir)
    assert any("p6_csa2_w0p2v3.metal" in e and "[9]" in e for e in errs), f"Expected uncovered FC 9 error, got {errs}"


# ---------------------------------------------------------------------------
# (h) Pass 2: DEV-06 check_r22_up6_p1_dualview_safety + S-0372 checks
# ---------------------------------------------------------------------------

def test_dev06_up6_p1_dualview_safety_live_and_mutation(tmp_path: pathlib.Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "formal"))
    try:
        import audit_real_code as arc
    finally:
        sys.path.pop(0)

    live_findings = arc.check_r22_up6_p1_dualview_safety(REPO_ROOT)
    assert live_findings == [], f"Unexpected DEV-06 findings on live repo: {[f.format() for f in live_findings]}"

    # Clone just the 5 inspected files into tmp_path and mutate each invariant one at a time
    rels = [
        "omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.h",
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.h",
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
    ]
    def _reset_tree() -> None:
        for r in rels:
            dst = tmp_path / r
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((REPO_ROOT / r).read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

    mutations = [
        ("omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.h", "kDvRowOffMask     = 0x1FFFFFFFu", "kDvRowOffMask     = 0x0FFFFFFFu"),
        ("omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm", "Missing wo_a MXFP8 weight or 2D scale", "removed_woa_msg"),
        ("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm", "topo.ced_exact_invariance && is_prefill", "topo.ced_exact_invariance"),
        ("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm", "Set 12 (Dense+Head+DSpark+TB2-B2) exceeds kMaxSetBytes", "removed_set12_guard"),
    ]
    for rel, old, new in mutations:
        _reset_tree()
        p = tmp_path / rel
        txt = p.read_text(encoding="utf-8")
        assert old in txt, f"Needle missing in {rel}: {old}"
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        mut_findings = arc.check_r22_up6_p1_dualview_safety(tmp_path)
        assert mut_findings, f"check_r22_up6_p1_dualview_safety missed mutation ({old!r}) in {rel}!"


def test_anticheat_s0372_tgmem_oob_max_m_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "p9_bad_maxm.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
struct P { uint M; uint N; };
kernel void k_bad_maxm(
    device float* out [[buffer(0)]],
    constant P& P [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 128;
    threadgroup float Ys[BM * BN];
    if (P.M == 0u || P.M > 160u) return;
    for (uint m = tid; m < P.M; m += 32u) {
        out[m] = Ys[m * 128u];
    }
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "a"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0 and "TGMEM_OOB_MAX_M" in codes, f"Expected TGMEM_OOB_MAX_M, got rc={rc} codes={codes}:\n{out}"

    good = tmp_path / "p9_good_maxm.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
struct P { uint M; uint N; };
kernel void k_good_maxm(
    device float* out [[buffer(0)]],
    constant P& P [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 128;
    threadgroup float Ys[BM * BN];
    if (P.M == 0u || P.M > 16u) return;
    for (uint m = tid; m < P.M; m += 32u) {
        out[m] = Ys[m * 128u];
    }
}
""",
        encoding="utf-8",
    )
    rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "a"], tmp_path / "good")
    assert "TGMEM_OOB_MAX_M" not in _finding_codes(data_ok), f"Unexpected TGMEM_OOB_MAX_M on fixed kernel:\n{out_ok}"


def test_anticheat_s0372_silent_bos0_fallback_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "p9_bad_bos0.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_bad_bos0(
    device int32_t* out_tok [[buffer(0)]],
    const device float* logits [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    float z_max = logits[tid];
    uint ga = (z_max > 0.0f) ? tid : 0xFFFFFFFFu;
    uint win = (ga == 0xFFFFFFFFu) ? 0u : ga;
    if (!isfinite(z_max)) {
        if (tid == 0u) {
            out_tok[0] = 0;
        }
        return;
    }
    if (tid == 0u) out_tok[0] = int32_t(win);
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "a"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0 and codes.count("SILENT_BOS0_FALLBACK") >= 2, f"Expected >=2 SILENT_BOS0_FALLBACK, got {codes}:\n{out}"

    good = tmp_path / "p9_good_bos0.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k_good_bos0(
    device int32_t* out_tok [[buffer(0)]],
    const device float* logits [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int32_t kP9InvalidTokenSentinel = -1;
    float z_max = logits[tid];
    uint ga = (z_max > 0.0f) ? tid : 0xFFFFFFFFu;
    int32_t win = (ga == 0xFFFFFFFFu) ? kP9InvalidTokenSentinel : int32_t(ga);
    if (!isfinite(z_max)) {
        if (tid == 0u) {
            out_tok[0] = kP9InvalidTokenSentinel;
        }
        return;
    }
    if (tid == 0u) out_tok[0] = win;
}
""",
        encoding="utf-8",
    )
    _rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "a"], tmp_path / "good")
    assert "SILENT_BOS0_FALLBACK" not in _finding_codes(data_ok), f"Unexpected SILENT_BOS0_FALLBACK:\n{out_ok}"


def test_anticheat_s0372_empty_mask_greedy_v0_caught_and_fixed(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "p9_bad_em.metal"
    bad.write_text(
        """#include <metal_stdlib>
using namespace metal;
struct P { uint is_stochastic; uint needs_kernel1b; uint V; uint flags; };
kernel void k_bad_em(
    device uint* empty_mask_rows_out [[buffer(0)]],
    constant P& P [[buffer(1)]],
    uint b [[thread_position_in_grid]])
{
    if (P.is_stochastic != 0u && P.needs_kernel1b == 0u && P.V == 0u) return;
    empty_mask_rows_out[b] = 0u;
}
""",
        encoding="utf-8",
    )
    rc, data, out = _run_air(["--file", str(bad), "--pass", "a"], tmp_path / "bad")
    codes = _finding_codes(data)
    assert rc != 0 and codes.count("EMPTY_MASK_GREEDY_V0_GUARD") >= 2, f"Expected >=2 EMPTY_MASK_GREEDY_V0_GUARD, got {codes}:\n{out}"

    good = tmp_path / "p9_good_em.metal"
    good.write_text(
        """#include <metal_stdlib>
using namespace metal;
struct P { uint is_stochastic; uint needs_kernel1b; uint V; uint flags; };
kernel void k_good_em(
    device uint* empty_mask_rows_out [[buffer(0)]],
    constant P& P [[buffer(1)]],
    uint b [[thread_position_in_grid]])
{
    const bool grammar_enabled = (P.flags != 0u);
    if (P.needs_kernel1b == 0u && P.V == 0u) {
        if (grammar_enabled) empty_mask_rows_out[b] = 1u;
        return;
    }
    if (grammar_enabled) empty_mask_rows_out[b] = 0u;
}
""",
        encoding="utf-8",
    )
    _rc_ok, data_ok, out_ok = _run_air(["--file", str(good), "--pass", "a"], tmp_path / "good")
    assert "EMPTY_MASK_GREEDY_V0_GUARD" not in _finding_codes(data_ok), f"Unexpected EMPTY_MASK_GREEDY_V0_GUARD:\n{out_ok}"


# ---------------------------------------------------------------------------
# (i) Informational full scan across all 13 real .metal shaders (Pass C must have 0 ABI mismatches!)
# ---------------------------------------------------------------------------

def test_repo_all_shaders_pass_c_abi_zero_drift(tmp_path: pathlib.Path) -> None:
    _rc, data, out = _run_air(["--all-shaders", "--pass", "c"], tmp_path / "all_c")
    assert data.get("total_shaders", 0) >= 13, f"Expected >=13 shaders:\n{out}"
    abi_errors = [
        f
        for s in data["shaders"]
        for f in s["findings"]
        if f["code"] in ("ABI_SIZE_MISMATCH", "ABI_ALIGN_MISMATCH", "ABI_OFFSET_MISMATCH", "BINDING_INDEX_COLLISION")
    ]
    assert abi_errors == [], f"Unexpected cross-boundary ABI drift:\n{abi_errors}"
