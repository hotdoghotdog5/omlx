# SPDX-License-Identifier: MIT
"""Cross-platform pure-Python unit tests for NP-5 CED invariance argument resolution.

Zero MLX, zero numpy, zero GPU/Metal/macOS dependencies; runs cleanly under
`pytest --noconftest` on both macOS and Linux bare-metal CI runners.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_python_resolve_native_ced_args_exact_invariance() -> None:
    """Verify real DeepSeekV41Metal41Engine propagates ced_exact_invariance and fails closed."""
    d = object.__new__(DeepSeekV41Metal41Engine)
    d._lossless_ced_enabled = False
    d._lossless_ced_tail_mode = "exact"
    d._lossless_ced_exact_invariance = False

    # Disabled default vs explicit override / attribute override
    assert d._resolve_native_ced_args(seq_start=0, seq_len=4096, num_seqs=1, kwargs={}) == {}
    assert d._resolve_native_ced_args(seq_start=0, seq_len=4096, num_seqs=1, kwargs={"ced_exact_invariance": True}) == {
        "ced_exact_invariance": True
    }
    d.configure_lossless_ced(enabled=False, tail_mode="window", exact_invariance=True)
    assert d._lossless_ced_exact_invariance is True
    assert d._resolve_native_ced_args(seq_start=0, seq_len=4096, num_seqs=1, kwargs={}) == {
        "ced_exact_invariance": True
    }

    # Enabled with window mode maps to exact (mode_code=1) and unknown ced_tail_mode falls back cleanly
    d.configure_lossless_ced(enabled=True, tail_mode="window", exact_invariance=True)
    assert d._resolve_native_ced_args(seq_start=0, seq_len=4096, num_seqs=1, kwargs={}) == {
        "ced_tail_mode": 1,
        "ced_total_prompt_len": 4096,
        "ced_tail_override": 0,
        "ced_forbid_skip_for_prefix_snapshot": False,
        "ced_exact_invariance": True,
    }
    assert d._resolve_native_ced_args(
        seq_start=0, seq_len=4096, num_seqs=1, kwargs={"ced_tail_mode": "legacy_off"}
    ) == {"ced_exact_invariance": True}
    assert d._resolve_native_ced_args(
        seq_start=0, seq_len=4096, num_seqs=1, kwargs={"ced_tail_mode": "legacy_off", "ced_exact_invariance": False}
    ) == {}

    # Enabled with exact mode always propagates ced_exact_invariance=True and fails closed on False override
    d.configure_lossless_ced(enabled=True, tail_mode="exact", exact_invariance=True)
    out = d._resolve_native_ced_args(
        seq_start=0,
        seq_len=4096,
        num_seqs=1,
        kwargs={"ced_total_prompt_len": 65536},
    )
    assert out["ced_exact_invariance"] is True
    assert out["ced_tail_mode"] == 1
    assert out["ced_total_prompt_len"] == 65536
    with pytest.raises(ValueError, match="incompatible"):
        d._resolve_native_ced_args(
            seq_start=0,
            seq_len=4096,
            num_seqs=1,
            kwargs={"ced_total_prompt_len": 65536, "ced_exact_invariance": False},
        )


def test_audit_real_code_r22_full_coverage(tmp_path: pathlib.Path) -> None:
    """Exercise all branches of check_r22_np5_ce127_and_splitk_guard and run_all_checks on CPU."""
    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    arc = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = arc
    spec.loader.exec_module(arc)

    # Full repo audit via run_all_checks (covers R22 wiring + live clean pass)
    all_findings = arc.run_all_checks(REPO_ROOT, check_git=False)
    r22_live = [f for f in all_findings if f.rule == "R22_NP5_CE127_AND_SPLITK_GUARD"]
    assert r22_live == []

    # Missing native root returns [] cleanly
    empty_root = tmp_path / "empty_repo"
    assert arc.check_r22_np5_ce127_and_splitk_guard(empty_root) == []

    # Minimal native root with no optional target files (covers exists()==False branches and build-dir skip)
    minimal_root = tmp_path / "minimal_repo"
    min_native = minimal_root / "omlx" / "native" / "deepseek_v41_metal41"
    (min_native / "build").mkdir(parents=True)
    (min_native / "build" / "ignored.metal").write_text(
        "float bad = as_type<float>(uint32_t(127 - ce) << 23);\n",
        encoding="utf-8",
    )
    (min_native / "notes.txt").write_text("not a source file\n", encoding="utf-8")
    assert arc.check_r22_np5_ce127_and_splitk_guard(minimal_root) == []

    # Full synthetic failing tree exercising all 4 sub-checks (a, b, c, d)
    bad_root = tmp_path / "bad_repo"
    native = bad_root / "omlx" / "native" / "deepseek_v41_metal41"
    (native / "include").mkdir(parents=True)
    (native / "shaders").mkdir(parents=True)
    (native / "moe").mkdir(parents=True)
    (native / "runtime").mkdir(parents=True)

    (native / "include" / "v41_ocp_mx_common.h").write_text(
        "const int e1 = metal::min(ce, 126);\n"
        "float ok = as_type<float>(uint32_t(127 - e1) << 23);\n"
        "float ok2 = as_type<float>(uint32_t(127 - metal::min(ce, 126)) << 23);\n"
        "const int e = metal::max(x, -9);\n"
        "const float inv_step = as_type<float>(uint32_t(127 - e) << 23);\n"
        "// float ignored_comment = as_type<float>(uint32_t(127 - ce) << 23);\n"
        "float bad_cast = as_type<float>(uint32_t(127 - int(ce)) << 23);\n"
        "float bad_same_line_min = as_type<float>(uint32_t(127 - ce) << 23) + float(metal::min(other, 126));\n"
        "float bad_raw_e = as_type<float>(uint32_t(127 - e) << 23);\n",
        encoding="utf-8",
    )
    (native / "shaders" / "p5_indexer_w0p1v2.metal").write_text(
        "// const uint h_val = q_beg;\n"
        "const uint h_val = (uint(st + q_beg) * 2654435761u) % uint(stride);\n",
        encoding="utf-8",
    )
    (native / "shaders" / "p3_moe_c4_b2_nax.metal").write_text(
        "kernel void p3_moe_count_and_bucket_build() {\n  const bool allow_mr4 = true;\n}\n"
        "kernel void p3_moe_scatter_and_gather_x() {\n  const bool allow_mr4 = true;\n}\n",
        encoding="utf-8",
    )
    (native / "moe" / "moe_c4_b2_pack.h").write_text("// missing flag\n", encoding="utf-8")
    (native / "runtime" / "v41_integrated_model_exec.mm").write_text(
        "if (use_compact_topk && (ced_exact || select_csa2_branch(0, 0, 0) == kP6Branch64HPacked)) { /* noop */ }\n",
        encoding="utf-8",
    )

    findings = arc.check_r22_np5_ce127_and_splitk_guard(bad_root)
    msgs = [f.message for f in findings]
    assert len(findings) == 15
    assert all(f.rule == "R22_NP5_CE127_AND_SPLITK_GUARD" for f in findings)
    assert any("127 - ce" in m for m in msgs)
    assert any("bad_same_line_min" in m for m in msgs)
    assert any("127 - e" in m for m in msgs)
    assert any("q_beg" in m for m in msgs)
    assert any("kP3FlagForceNaxNoMr4" in m for m in msgs)
    assert any("p3_moe_count_and_bucket_build" in m for m in msgs)
    assert any("p3_moe_scatter_and_gather_x" in m for m in msgs)
    assert any("engram_splitk" in m for m in msgs)
    assert any("p4_splitk allocation" in m for m in msgs)
    assert any("48 MiB/16 MiB" in m for m in msgs)
    assert any("splitk_cap" in m for m in msgs)
    assert any("kSharedW13SwiGLU" in m for m in msgs)
    assert any("gate_f2b_done" in m for m in msgs)
    assert any("kP6Branch64HPacked" in m for m in msgs)
    assert any("!ced_exact" in m for m in msgs)
