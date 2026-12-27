"""Pure-Python CI tests for UP1-P01 (exact sampling, BOS-0 safety, Design A v2 math).

Strictly zero macOS-only .so or MLX imports so it runs on any Linux/macOS CI runner.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
METAL_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
P9_SHADER = METAL_ROOT / "shaders/p9_dspark_q4_mtp.metal"
P1_SHADER = METAL_ROOT / "shaders/p1_barriers_common.metal"
DSPARK_PACK_H = METAL_ROOT / "dspark/dspark_pack.h"
DSPARK_DISPATCH_MM = METAL_ROOT / "dspark/dspark_q4_dispatch.mm"
EXEC_MM = METAL_ROOT / "runtime/v41_integrated_model_exec.mm"
FWD_H = METAL_ROOT / "runtime/v41_integrated_forward.h"
EXT_MM = METAL_ROOT / "runtime/v41_metal41_ext.mm"
ENGINE_PY = REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
O3B_H = METAL_ROOT / "spec/o3b_spec_host.h"
O3B_CPP = METAL_ROOT / "spec/o3b_spec_host.cpp"
NT_PY = REPO_ROOT / "formal/silicon/check_applegpu_nt.py"


def _cw7_exp_neg_scalar(x: float) -> float:
    if x < -88.722839:
        return 0.0
    if x < -87.33654475:
        x = -87.33654475
    kf = round(x * 1.4426950408889634)
    r = x - kf * 0.693145751953125 - kf * 1.428606765330187e-6
    p = 1.0 / 5040.0
    for c in (1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        p = p * r + c
    return p * (2.0 ** kf)


def _o56_ceil_pz_int(z_int: int, p_f32: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", p_f32))[0]
    m24 = (b & 0x7FFFFF) | 0x800000
    lo = m24 * (z_int & 0xFFFFFF)
    c = m24 * (z_int >> 24) + (lo >> 24)
    rem = lo & 0xFFFFFF
    s = 126 - (b >> 23)
    if s >= 64:
        return 1
    low = c & ((1 << s) - 1)
    return int((c >> s) + (1 if (low | rem) != 0 else 0))


def _exact_sampling_tie_rule_keep_ties(
    top_p: float, top_k: int, min_p: float, min_tokens_to_keep: int
) -> bool:
    """Matches omlx/utils/sampling.py:2568-2589 (assuming xtc_probability == 0)."""
    has_tp = 0.0 < top_p < 1.0
    has_mp = 0.0 < min_p <= 1.0
    if has_tp and top_k > 0 and not has_mp:
        return False  # apply_top_p_top_k truncates cutoff ties by rank
    if 0 < top_k <= 64 and min_tokens_to_keep == 1:
        return False  # _fused_topk truncates cutoff ties by rank
    return has_tp


def test_p9_shader_zero_bfloat_add_and_atomic_ulong() -> None:
    src = P9_SHADER.read_text(encoding="utf-8")
    for lineno, line in enumerate(src.splitlines(), start=1):
        code = line.split("//", 1)[0]
        assert not ("bfloat" in code and "+=" in code), f"bfloat += at line {lineno}: {line}"
        assert "atomic<ulong>" not in code and "atomic_ulong" not in code, (
            f"forbidden atomic ulong at line {lineno}: {line}"
        )


def test_up1_p01_required_kernels_and_abi_sizes() -> None:
    p9_src = P9_SHADER.read_text(encoding="utf-8")
    pack_src = DSPARK_PACK_H.read_text(encoding="utf-8")
    nt_src = NT_PY.read_text(encoding="utf-8")

    required_kernels = (
        "p9_filter_logits_row",
        "o56_p9x_scan",
        "o56_p9x_finish",
        "p9_tg_k25_scan",
        "p9_tg_k25_finish",
        "p9_dspark_verify_reject_sample_sparse",
        "p9_radik_topp_select",
        "p9_radik_topp_finish",
    )
    for k in required_kernels:
        assert f"kernel void {k}(" in p9_src, f"missing kernel {k} in p9_dspark_q4_mtp.metal"
        assert f'"{k}"' in nt_src, f"missing kernel {k} in check_applegpu_nt.py"

    # Verify exact ABI static_asserts
    for check in (
        "sizeof(O56P9Params) == 64",
        "sizeof(O56ChunkHdr) == 16",
        "sizeof(O56SparseSupport64) == 528",
        "sizeof(P9RadikParams) == 64",
        "sizeof(P9RadikStatus) == 32",
    ):
        assert check in pack_src, f"missing ABI assertion: {check}"
    assert "sizeof(O56FinishTg) == 5480" in p9_src
    assert "sizeof(O56FinishTg) <= 8192" in p9_src


def test_bos0_and_empty_mask_plumbing() -> None:
    p9_src = P9_SHADER.read_text(encoding="utf-8")
    p1_src = P1_SHADER.read_text(encoding="utf-8")
    fwd_src = FWD_H.read_text(encoding="utf-8")
    exec_src = EXEC_MM.read_text(encoding="utf-8")
    ext_src = EXT_MM.read_text(encoding="utf-8")
    eng_src = ENGINE_PY.read_text(encoding="utf-8")

    # P9 BOS-0 guards
    assert "const bool poisoned = (raw_tok < 0);" in p9_src
    assert "sh_last_tok[0] = kP9InvalidTokenSentinel;" in p9_src
    assert "const bool dtok_valid = (dtok >= 0 && uint(dtok) < P.V);" in p9_src
    assert "if (!isfinite(z_max) || argmax_i == 0xFFFFFFFFu)" in p9_src
    assert "kP9ReadoutFlagEmptyMask" in p9_src
    # P1 BOS-0 guard
    assert "kP9InvalidTokenSentinel" in p1_src
    # EmptyMask end-to-end plumbing
    assert "bool empty_mask = false;" in fwd_src
    assert "out.empty_mask = (ro.status_flags & kP9ReadoutFlagEmptyMask) != 0u;" in exec_src
    assert 'd["empty_mask"] = r.empty_mask;' in ext_src
    assert '"empty_mask": bool(res.get("empty_mask", False))' in eng_src


def test_o56_tie_rule_and_dispatch_wiring() -> None:
    p9_src = P9_SHADER.read_text(encoding="utf-8")
    mm_src = DSPARK_DISPATCH_MM.read_text(encoding="utf-8")
    o3b_src = O3B_CPP.read_text(encoding="utf-8")

    # Exact sampling.py:2568-2589 tie rule in all 3 implementations (incl. top_k > 64 && has_top_p && !has_min_p)
    assert "(P.top_k <= 64u && !(has_min_p && P.min_tokens_to_keep > 1u)) ||" in p9_src
    assert "(has_top_p && !has_min_p)" in p9_src
    assert "if (top_p && P.min_tokens_to_keep > 1u && P.has_min_p != 0u)" in p9_src
    assert "!(has_min_p && safe_min_keep > 1)" in o3b_src
    assert "(has_tp && !has_min_p)" in o3b_src
    assert _exact_sampling_tie_rule_keep_ties(0.95, 20, 0.0, 2) is False
    assert _exact_sampling_tie_rule_keep_ties(0.95, 20, 0.1, 2) is True
    assert _exact_sampling_tie_rule_keep_ties(0.95, 20, 0.1, 1) is False
    assert _exact_sampling_tie_rule_keep_ties(0.95, 128, 0.0, 1) is False
    assert _exact_sampling_tie_rule_keep_ties(0.95, 128, 0.1, 1) is True
    assert "radik_status_draft_buf" in mm_src

    # is_stochastic == 2u early write-back Better-Wheel + Track G K<=25 assert
    assert "if (P.is_stochastic == 2u)" in p9_src
    assert "use_early_raw_wb ? 2u" in mm_src
    assert "assert(kTrackGK25SV * params.top_k <= 2048u);" in mm_src
    assert "OMLX_UP1_P01_SAMPLER" in mm_src


def test_design_a_v2_host_contracts() -> None:
    h_src = O3B_H.read_text(encoding="utf-8")
    c_src = O3B_CPP.read_text(encoding="utf-8")

    assert "filter_logits_probs_f32_v2" in h_src
    assert "EdgeSlot" in h_src
    assert "std::unordered_map<int32_t, int32_t> children" not in h_src
    assert "uint64_t seen_mask[4]" in c_src
    assert "cw7_exp_neg_scalar" in c_src
    assert "near_boundary" in c_src
    assert "1e-5" in c_src
    assert "p_sorted && q_sorted" in c_src


def test_cw7_exp_and_ceil_pz_numerical_soundness() -> None:
    # Degree-7 Cody-Waite exp_neg error over [-38, 0] must be < 2e-7
    max_rel = 0.0
    for i in range(0, 38001, 19):
        x = -i * 0.001
        ref = math.exp(x)
        got = _cw7_exp_neg_scalar(x)
        max_rel = max(max_rel, abs(got - ref) / ref)
    assert max_rel < 2e-7, f"cw7_exp max_rel={max_rel:.3e} >= 2e-7"
    assert _cw7_exp_neg_scalar(-89.0) == 0.0

    # Exact ceil(p * Z) integer equivalence for 2^-44 scaled masses
    z_base = 1 << 44
    for p_raw in (0.1, 0.5, 0.9, 0.95, 0.99):
        p32 = struct.unpack("<f", struct.pack("<f", p_raw))[0]
        for mult in (1, 3, 17, 1024):
            z_int = z_base * mult + 12345
            got = _o56_ceil_pz_int(z_int, p32)
            # Check exact integer inequality: got - 1 < p32 * z_int <= got
            # Use exact rational p32 = m * 2^e
            bits = struct.unpack("<I", struct.pack("<f", p32))[0]
            m = (bits & 0x7FFFFF) | 0x800000
            e = (bits >> 23) - 127 - 23
            lhs_hi = got * (1 << (-e))
            lhs_lo = (got - 1) * (1 << (-e))
            rhs = m * z_int
            assert lhs_lo < rhs <= lhs_hi, f"ceil_pz failed for p={p32} z={z_int}"


def test_gpu_ab_test_gate4_hygiene() -> None:
    gpu_test = REPO_ROOT / "tests/test_up1_p01_gpu_ab.py"
    tree = ast.parse(gpu_test.read_text(encoding="utf-8"))
    has_top_level_gpu_mark = False
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "pytestmark":
                    src = ast.unparse(node.value)
                    if "pytest.mark.gpu" in src:
                        has_top_level_gpu_mark = True
    assert has_top_level_gpu_mark, "test_up1_p01_gpu_ab.py must declare top-level pytestmark = pytest.mark.gpu"
    assert "pytest.mark.skip" not in gpu_test.read_text(encoding="utf-8")


def test_audit_fixes_contracts_and_multiround_radix_remk() -> None:
    o3b_h = O3B_H.read_text(encoding="utf-8")
    o3b_c = O3B_CPP.read_text(encoding="utf-8")
    p9_src = P9_SHADER.read_text(encoding="utf-8")
    mm_src = DSPARK_DISPATCH_MM.read_text(encoding="utf-8")
    exec_src = EXEC_MM.read_text(encoding="utf-8")
    gpu_src = (REPO_ROOT / "tests/test_up1_p01_gpu_ab.py").read_text(encoding="utf-8")

    # Audit #1: running rem_k across multi-round MSB radix descent
    assert "size_t rem_k = K;" in o3b_c
    assert "rem_k -= static_cast<size_t>(prev_cum);" in o3b_c
    # Pure-Python verification of multi-round rem_k with >512 ties in top-1 and top-2 bytes
    def _f32_desc_key(val: float) -> int:
        u = struct.unpack("<I", struct.pack("<f", val))[0]
        mask = 0xFFFFFFFF if (u & 0x80000000) else 0x80000000
        return int((~(u ^ mask)) & 0xFFFFFFFF)

    # 600 values in top-1 bin 0x41 (600 > 512), 600 values sharing top-2 bytes (0x41, 0x00)
    vals = (
        [float.fromhex("0x1.000000p+3")] * 600  # strictly larger top-1 byte group
        + [float.fromhex("0x1.000000p+2")] * 600  # top-2 tie group > 512
        + [float.fromhex("0x1.000002p+2")] * 10
        + [float.fromhex("0x1.000004p+2")] * 5
    )
    k_target = 612
    hist = [0] * 256
    for v in vals:
        hist[_f32_desc_key(v) >> 24] += 1
    cum = 0
    tbin = 255
    for b in range(256):
        cum += hist[b]
        if cum >= k_target:
            tbin = b
            break
    prefix = tbin
    shift = 24
    rem_k = k_target
    while shift >= 8 and hist[prefix & 0xFF] > 512:
        prev_cum = sum(hist[: prefix & 0xFF])
        rem_k -= prev_cum
        nshift = shift - 8
        mhi = 0 if shift == 32 else ((0xFFFFFFFF << shift) & 0xFFFFFFFF)
        ehi = (prefix << shift) & 0xFFFFFFFF
        shist = [0] * 256
        for v in vals:
            key = _f32_desc_key(v)
            if (key & mhi) == ehi:
                shist[(key >> nshift) & 0xFF] += 1
        scum = 0
        sbin = 255
        for b in range(256):
            scum += shist[b]
            if scum >= rem_k:
                sbin = b
                break
        hist = shist
        prefix = (prefix << 8) | sbin
        shift = nshift
    kth_expected = sorted(vals, reverse=True)[k_target - 1]
    assert (prefix << shift) == (_f32_desc_key(kth_expected) & ((0xFFFFFFFF << shift) & 0xFFFFFFFF))

    # Audit #2: real FP64 fallback in v41_integrated_model_exec.mm (no (void)lse_out_ro placeholder)
    assert "(void)lse_out_ro;" not in exec_src
    assert "filter_logits_probs_fp64(" in exec_src

    # Audit #3: per-cycle status clearing & strict draft path gating
    assert "clear_p01_status_buffers(" in mm_src
    assert "draft_o56_path1_active" in exec_src
    assert "draft_radik_path2_active" in exec_src

    # Audit #4: inline patched fallback in p9_radik_topp_finish
    assert "const bool need_fb =" in p9_src
    assert "fb_bs_done" in p9_src

    # Audit #5: OOB guard on step < k_steps
    assert "(!markov || P.step < P.k_steps)" in p9_src

    # Audit #6: full ro->* update on sparse-verify uncertified abort
    assert p9_src.count("ro->dspark_ring_head[b]") >= 4

    # Audit #7: top_k > 64 && has_min_p && min_tokens_to_keep == 1 tie-break
    assert "const uint thr_tie = (P.top_k > 64u && !(has_min_p && P.min_tokens_to_keep > 1u)) ? st.cutoff_tie_keep : P.V;" in p9_src

    # Audit #8: cooperative coalesced split-32b atomic_uint mass histogram
    assert "threadgroup atomic_uint bin_lo_l[256];" in p9_src
    assert "atomic_fetch_add_explicit(&bin_lo_l[b]" in p9_src

    # Audit #9: real GPU A/B harness (no stub)
    assert "o56_p9x_scan" in gpu_src and "p9_tg_k25_scan" in gpu_src and "p9_radik_topp_select" in gpu_src

    # Audit #10: EdgeSlot::pack_key guard
    assert "static uint64_t pack_key(int32_t parent, int32_t tok)" in o3b_h
    assert "EdgeSlot::pack_key(parent, tok)" in o3b_c


def test_up1_p01_teardown_bos0_sentinel_and_symbol_contracts() -> None:
    """Verify release_resources_locked() frees all 9 UP1-P01 buffers, BOS-0 sentinel on abort,
    and every UP1-P01 public C++ symbol and Metal kernel is wired in production sources.
    """
    mm_src = DSPARK_DISPATCH_MM.read_text(encoding="utf-8")
    p9_src = P9_SHADER.read_text(encoding="utf-8")
    p1_src = P1_SHADER.read_text(encoding="utf-8")
    o3b_src = O3B_CPP.read_text(encoding="utf-8")

    # Auditor Finding #1: all 9 UP1-P01 scratch buffers nilled in release_resources_locked()
    rel_start = mm_src.index("void release_resources_locked()")
    rel_end = mm_src.index("static std::mutex& quarantine_mutex()", rel_start)
    rel_body = mm_src[rel_start:rel_end]
    for buf in (
        "o56_c_vals_buf",
        "o56_c_ids_buf",
        "o56_c_hdr_buf",
        "o56_sp_target_buf",
        "o56_sp_draft_buf",
        "radik_status_target_buf",
        "radik_status_draft_buf",
        "radik_zmax_target_buf",
        "radik_zmax_draft_buf",
    ):
        assert f"{buf} = nil;" in rel_body, f"release_resources_locked() missing {buf} = nil;"

    # Defensive BOS-0 sentinel on both kO56FlagUncertified early returns
    assert "for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = 0;" not in p9_src
    assert p9_src.count("ro->emitted_tokens[b][k] = kP9InvalidTokenSentinel;") >= 2

    # All changed public C++ symbols in dspark_q4_dispatch.mm
    for sym in (
        "select_up1_p01_sampler_mode",
        "split_ln_min_p_df",
        "reset_markov_params_cursor",
        "encode_o56_p9x_exact",
        "encode_tg_k25_exact",
        "encode_radik_topp_exact",
        "encode_verify_reject_sample_sparse",
        "has_o56_uncertified_rows",
        "has_radik_uncertified_rows",
        "o56_target_support_buffer",
        "o56_draft_support_buffer",
        "radik_status_buffer",
        "radik_draft_status_buffer",
        "owned_residency_buffers",
    ):
        assert sym in mm_src, f"missing UP1-P01 symbol in dspark_q4_dispatch.mm: {sym}"

    # All changed public C++ symbols in o3b_spec_host.cpp
    for sym in ("find_edge", "insert_edge", "insert_sequence", "query_suffix"):
        assert sym in o3b_src, f"missing UP1-P01 symbol in o3b_spec_host.cpp: {sym}"

    # Remaining changed Metal kernels mapped to UP1-P01 parity checks
    assert "kernel void v41_p1_dspark_prep_meta(" in p1_src
    assert "kernel void p9_mk8_gather_embed(" in p9_src
    assert "kernel void p9_mk_q8_nax_32x128_8sg_16k_stoch(" in p9_src


def test_check_applegpu_nt_required_shader_kernels_enforcement() -> None:
    """Exercise REQUIRED_SHADER_KERNELS guard in formal/silicon/check_applegpu_nt.py (both pass & fail)."""
    spec = importlib.util.spec_from_file_location("check_applegpu_nt_up1_p01", NT_PY)
    assert spec is not None and spec.loader is not None
    nt_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = nt_mod
    try:
        spec.loader.exec_module(nt_mod)
    finally:
        sys.modules.pop(spec.name, None)

    required = sorted(nt_mod.REQUIRED_SHADER_KERNELS["p9_dspark_q4_mtp.metal"])
    assert len(required) == 8

    with tempfile.TemporaryDirectory(prefix="up1_p01_nt_") as td:
        tdir = pathlib.Path(td)
        fake_shader = tdir / "p9_dspark_q4_mtp.metal"
        fake_shader.write_text("kernel void dummy() {}\n", encoding="utf-8")
        out_dir = tdir / "out"
        out_dir.mkdir()

        def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            if any("metal-nm" in c for c in cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(f"0 T {k}" for k in required), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(nt_mod.subprocess, "run", side_effect=_fake_run):
            res = nt_mod.compile_and_analyze_shader(tdir, tdir / "ba", fake_shader, out_dir, None)
        assert len(res) == len(required)

        def _fake_run_missing(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            if any("metal-nm" in c for c in cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout="0 T p9_filter_logits_row\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            patch.object(nt_mod.subprocess, "run", side_effect=_fake_run_missing),
            pytest.raises(RuntimeError, match="Required kernels missing from p9_dspark_q4_mtp.metal"),
        ):
            nt_mod.compile_and_analyze_shader(tdir, tdir / "ba", fake_shader, out_dir, None)


def test_audit_real_code_r22_up1_p01_invariants_coverage() -> None:
    """Exercise check_r22_up1_p01_invariants cleanly on real repo and fail-closed temp mutations."""
    audit_path = REPO_ROOT / "formal/audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code_up1_p01", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit_mod
    try:
        spec.loader.exec_module(audit_mod)
    finally:
        sys.modules.pop(spec.name, None)

    assert audit_mod.check_r22_up1_p01_invariants(REPO_ROOT) == []
    with tempfile.TemporaryDirectory(prefix="up1_p01_r22_") as td:
        root = pathlib.Path(td)
        assert any("Missing dspark_q4_dispatch.mm" in f.message for f in audit_mod.check_r22_up1_p01_invariants(root))
        mm_p = root / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
        mm_p.parent.mkdir(parents=True, exist_ok=True)
        mm_p.write_text("// empty\n", encoding="utf-8")
        assert any("Missing p9_dspark_q4_mtp.metal" in f.message for f in audit_mod.check_r22_up1_p01_invariants(root))
        p9_p = root / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
        p9_p.parent.mkdir(parents=True, exist_ok=True)
        p9_p.write_text("for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = 0;\n", encoding="utf-8")
        msgs = "\n".join(f.message for f in audit_mod.check_r22_up1_p01_invariants(root))
        assert "Missing release_resources_locked()" in msgs
        assert "writes 0 instead of kP9InvalidTokenSentinel" in msgs
        assert "Expected both kO56FlagUncertified early returns" in msgs
        mm_p.write_text("void release_resources_locked() {\n  // leaked all\n}\n", encoding="utf-8")
        assert any("o56_c_vals_buf" in f.message for f in audit_mod.check_r22_up1_p01_invariants(root))

