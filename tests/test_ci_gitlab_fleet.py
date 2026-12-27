"""Unit tests for the 6-gate GitLab CI pipeline scripts and dynamic fleet sharder."""
from __future__ import annotations

import ast
import datetime
import importlib
import importlib.abc
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
import types
import urllib.parse
from pathlib import Path
from typing import Any
from unittest import mock

try:
    import yaml as _YAML_MOD
except ImportError:
    _YAML_MOD = None

import pytest

_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "ci").is_dir() else Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "ci"))
gate0_sast = importlib.import_module("gate0_sast")
gate1b_coverage_proof_gap = importlib.import_module("gate1b_coverage_proof_gap")

import agent_mr_review
import gate1_unit_compile
import gate2_bench_kld
import generate_merge_report
import run_distributed_proofs
import verify_proof_mutations

try:
    import numpy as np
    import run_gate2_mac_studio_bench
except ImportError:
    np = None
    run_gate2_mac_studio_bench = None


def test_kld_summary_nats_and_bits_exact() -> None:
    fwd = [0.0001] * 2000
    rev = [0.0002] * 2000
    am = [True] * 1998 + [False] * 2
    s = gate2_bench_kld.compute_kld_summary(fwd, rev, am)
    assert s["tokens_evaluated"] == 2000
    assert math.isclose(s["forward_kl_nats"]["p50"], 0.0001, rel_tol=1e-9)
    assert math.isclose(s["forward_kl_bits"]["p50"], 0.0001 / math.log(2.0), rel_tol=1e-9)
    assert math.isclose(s["reverse_kl_nats"]["p99_9"], 0.0002, rel_tol=1e-9)
    assert math.isclose(s["argmax_match_pct"], 99.9, rel_tol=1e-9)


def test_gate2_catches_kld_and_perf_regressions() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    baseline = {
        "status": "locked",
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 800.0},
    }
    good = {
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 800.0},
        "kld": gate2_bench_kld.compute_kld_summary([2e-5] * 2000, [2e-5] * 2000, [True] * 2000),
    }
    assert gate2_bench_kld.evaluate_against_gates(good, baseline, thresholds)["overall_ok"] is True

    bad = {
        "decode_ms": {**good["decode_ms"], "moe": 2.3},
        "prefill_tok_s": {"m4096": 950.0, "long_ctx": 800.0},
        "kld": gate2_bench_kld.compute_kld_summary([2e-3] * 2000, [2e-3] * 2000, [True] * 1900 + [False] * 100),
    }
    res = gate2_bench_kld.evaluate_against_gates(bad, baseline, thresholds)
    assert res["overall_ok"] is False
    assert any("decode_ms.moe" in f for f in res["failures"])
    assert any("prefill_tok_s.m4096" in f for f in res["failures"])
    assert any("argmax_match_pct" in f for f in res["failures"])


def test_gate3_enforces_single_pillar_tests_and_proofs() -> None:
    multi = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/foo.cpp",
            "omlx/native/deepseek_v41_metal41/indexer/bar.cpp",
            "tests/test_x.py",
            "formal/lean/V41Formal/StatePoolBounds.lean",
        ],
        "",
    )
    assert multi["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in multi["findings"])

    no_proof = agent_mr_review.deterministic_review(
        ["omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal", "tests/test_p3.py"],
        "",
    )
    assert no_proof["ok"] is False
    assert any(f["rule"] == "MISSING_FORMAL_PROOF" for f in no_proof["findings"])

    single_ok = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/foo.cpp",
            "tests/test_p3.py",
            "formal/lean/V41Formal/StatePoolBounds.lean",
        ],
        "diff --git a/formal/lean/V41Formal/StatePoolBounds.lean b/formal/lean/V41Formal/StatePoolBounds.lean\n"
        "+theorem ok_thm : 1 = 1 := by decide\n",
    )
    assert single_ok["ok"] is True

    bad_sorry = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/foo.cpp",
            "tests/test_p3.py",
            "formal/lean/V41Formal/StatePoolBounds.lean",
        ],
        "diff --git a/formal/lean/V41Formal/StatePoolBounds.lean b/formal/lean/V41Formal/StatePoolBounds.lean\n"
        "+theorem bad_thm : 1 = 2 := by sorry\n",
    )
    assert bad_sorry["ok"] is False
    assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in bad_sorry["findings"])


def test_fleet_weighted_scheduler_and_offline_graceful_skip() -> None:
    cfg = run_distributed_proofs.load_fleet_config(REPO_ROOT / "ci/fleet_config.json")
    all_nodes = cfg["nodes"]
    assert len(all_nodes) == 4
    items = run_distributed_proofs.discover_work_items()
    assert len(items) >= 16
    item_ids = {j["id"] for j in items}
    for required_id in (
        "lean_statepoolbounds",
        "lean_codecandmasksoundness",
        "lean_residencyandmemorybudget",
        "lean_losslesscedexactness",
        "lean_option3bspeculativesafety",
        "lean_checkaxioms",
        "lean_full_build_and_anticheat",
        "z3_05_p4_scale_low_and_act_clamp",
        "z3_06_o3b_ced_and_sparse_dir",
        "z3_anticheat",
    ):
        assert required_id in item_ids, f"Missing fleet work item: {required_id}"

    # All 4 online: ONLY AGX3 runs on mac-studio; all 20 pure-CPU proof jobs offload to fleet
    assign4 = run_distributed_proofs.assign_items_weighted(items, all_nodes)
    assert set(assign4.keys()) == {"mac-studio", "proxmox", "kyle-desktop", "macbook"}
    total_assigned = sum(len(v) for v in assign4.values())
    assert total_assigned == len(items)
    studio_ids = {j["id"] for j in assign4["mac-studio"]}
    assert studio_ids == {"silicon_metal41_werror_agx3"}
    macbook_ids = {j["id"] for j in assign4["macbook"]}
    assert "tla_model_check_anticheat" in macbook_ids
    assert "lean_full_build_and_anticheat" not in studio_ids
    assert "z3_05_p4_scale_low_and_act_clamp" not in studio_ids

    # Offline laptop excluded cleanly; TLC falls back to mac-studio while other CPU jobs stay off it
    three_nodes = [n for n in all_nodes if n["name"] != "macbook"]
    assign3 = run_distributed_proofs.assign_items_weighted(items, three_nodes)
    assert "macbook" not in assign3
    assert sum(len(v) for v in assign3.values()) == len(items)
    studio3_ids = {j["id"] for j in assign3["mac-studio"]}
    assert studio3_ids == {"silicon_metal41_werror_agx3", "tla_model_check_anticheat"}

    yaml_out = run_distributed_proofs.render_child_pipeline_yaml(three_nodes, assign3)
    assert "fleet_mac_studio_" in yaml_out
    assert "fleet_proxmox_" in yaml_out
    assert "fleet_macbook_" not in yaml_out
    assert "lean_statepoolbounds" in yaml_out
    assert "lean_residencyandmemorybudget" in yaml_out
    assert "lean_losslesscedexactness" in yaml_out
    assert "lean_option3bspeculativesafety" in yaml_out
    assert "z3_05_p4_scale_low_and_act_clamp" in yaml_out
    assert "z3_06_o3b_ced_and_sparse_dir" in yaml_out


def test_merge_report_contains_required_sections() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1_ok = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True},
        "py_compile": {"ok": True, "files_compiled": 10},
        "cpp20_werror": {"ok": True, "skipped": True},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native_ok = {
        "overall_ok": True,
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18, "cpp_files_checked": 3, "mm_files_checked": 15},
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "build_ext": {"ok": True, "skipped": False},
    }
    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g1b_cov_ok = {
        "overall_ok": True,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "pass"},
        "failures": [],
    }
    md = generate_merge_report.build_markdown_report(
        g1_ok,
        {"overall_ok": True, "mode": "live", "failures": []},
        {"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}},
        {"overall_ok": True, "suites": [], "file_mutations": []},
        {"overall_ok": True, "total_online_cores": 88, "estimated_speedup_vs_mac_studio_only": 2.1, "online_nodes": [], "offline_nodes": ["macbook"], "detection_source": "cli_override"},
        thresholds,
        g0_gitleaks=g0_ok,
        g0_sast_cpu=g0_sast_cpu_ok,
        g0_sast_macos=g0_sast_macos_ok,
        g1_native=g1_native_ok,
        g1b_cov=g1b_cov_ok,
    )
    assert "READY FOR HUMAN REVIEW & MERGE APPROVAL" in md
    assert "metal4.1=8/8" in md
    assert "cpp=3, mm=15" in md
    assert "metal4.1=SKIP" not in md
    assert "forward_kl" in md and "reverse_kl" in md
    assert "<!-- omlx-ci-merge-report -->" in md

    md_missing = generate_merge_report.build_markdown_report(
        None, None, None, None, None, thresholds
    )
    assert "BLOCKED — CI GATE FAILURE" in md_missing


def _extract_gate2_script_block() -> str:
    """Extract the shell script body under mac_studio_bench_kld in .gitlab-ci.yml."""
    yml_lines = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8").splitlines()
    in_job = False
    in_block = False
    block_lines: list[str] = []
    for line in yml_lines:
        if line.startswith("mac_studio_bench_kld:"):
            in_job = True
            continue
        if in_job and line and not line.startswith(" "):
            break
        if in_job and line.strip() == "- |":
            in_block = True
            continue
        if in_block:
            if line.startswith("  ") and not line.startswith("      ") and line.strip():
                break
            block_lines.append(line)
    assert block_lines, "Failed to extract mac_studio_bench_kld script block from .gitlab-ci.yml"
    return textwrap.dedent("\n".join(block_lines))


def test_gate2_fails_closed_on_placeholder_and_null_baselines(tmp_path: Path) -> None:
    thresholds_path = REPO_ROOT / "ci/kld_thresholds.json"
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    assert thresholds["status"] == "locked_option_a_research_backed"

    good_candidate = {
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 800.0},
        "kld": gate2_bench_kld.compute_kld_summary([2e-5] * 2000, [2e-5] * 2000, [True] * 2000),
    }
    cand_path = tmp_path / "cand.json"
    cand_path.write_text(json.dumps(good_candidate), encoding="utf-8")

    # 0. Real repo ci/baseline_metrics.json is locked, complete, and passes validate_baseline.
    repo_baseline = json.loads((REPO_ROOT / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    assert repo_baseline["status"] == "locked_mac_studio_exclusive_baseline"
    assert repo_baseline["bos_token_id"] == 0
    assert repo_baseline["engine_backend"] == "native_metal41"
    assert 0.0 < float(repo_baseline["gt_ppl"]) <= 25.0
    assert gate2_bench_kld.validate_baseline(repo_baseline) == []

    # 1. Placeholder baseline must fail closed via evaluate_against_gates
    placeholder_baseline = {
        "schema_version": 1,
        "status": "placeholder_awaiting_first_exclusive_mac_studio_run",
        "decode_ms": {c: None for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": None, "long_ctx": None},
    }
    ph_base_path = tmp_path / "placeholder_base.json"
    ph_base_path.write_text(json.dumps(placeholder_baseline), encoding="utf-8")
    res_ph = gate2_bench_kld.evaluate_against_gates(good_candidate, placeholder_baseline, thresholds)
    assert res_ph["overall_ok"] is False
    assert any("placeholder" in f for f in res_ph["failures"])
    assert any("decode_ms.moe" in f for f in res_ph["failures"])
    assert any("prefill_tok_s.m4096" in f for f in res_ph["failures"])

    # 2. CLI --candidate-json (without --dry-run) fails closed on placeholder baseline
    out_ph = tmp_path / "out_ph.json"
    proc_ph = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/gate2_bench_kld.py"),
            "--thresholds",
            str(thresholds_path),
            "--baseline",
            str(ph_base_path),
            "--candidate-json",
            str(cand_path),
            "--out",
            str(out_ph),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ph.returncode != 0
    rep_ph = json.loads(out_ph.read_text(encoding="utf-8"))
    assert rep_ph["overall_ok"] is False
    assert any("placeholder" in f for f in rep_ph["failures"])

    # 3. Non-placeholder status with null baseline metric must also fail closed
    null_baseline = {
        "status": "locked",
        "decode_ms": {**{c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS}, "attention": None},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": None},
        "kld": {
            "tokens_evaluated": 2000,
            "forward_kl_nats": {"p50": 1e-5, "p90": 2e-5, "p99": 3e-5, "p99_9": 4e-5},
            "reverse_kl_nats": {"p50": 1e-5, "p90": 2e-5, "p99": 3e-5, "p99_9": None},
            "argmax_match_pct": 99.9,
        },
    }
    null_base_path = tmp_path / "null_base.json"
    null_base_path.write_text(json.dumps(null_baseline), encoding="utf-8")
    out_null = tmp_path / "out_null.json"
    proc_null = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/gate2_bench_kld.py"),
            "--thresholds",
            str(thresholds_path),
            "--baseline",
            str(null_base_path),
            "--candidate-json",
            str(cand_path),
            "--out",
            str(out_null),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_null.returncode != 0
    rep_null = json.loads(out_null.read_text(encoding="utf-8"))
    assert rep_null["overall_ok"] is False
    assert any("decode_ms.attention" in f for f in rep_null["failures"])
    assert any("prefill_tok_s.long_ctx" in f for f in rep_null["failures"])
    assert any("kld.reverse_kl_nats.p99_9" in f for f in rep_null["failures"])

    # 4. CLI --bench-cmd rejects placeholder baseline BEFORE invoking mutex script
    marker = tmp_path / "mutex_called"
    fake_mutex = tmp_path / "fake_mutex.sh"
    fake_mutex.write_text(f"#!/bin/sh\ntouch {marker}\nexit 99\n", encoding="utf-8")
    fake_mutex.chmod(0o755)
    out_pre = tmp_path / "out_pre.json"
    proc_pre = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/gate2_bench_kld.py"),
            "--thresholds",
            str(thresholds_path),
            "--baseline",
            str(ph_base_path),
            "--mutex-script",
            str(fake_mutex),
            "--bench-cmd",
            "echo should-not-run",
            "--out",
            str(out_pre),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pre.returncode != 0
    assert not marker.exists(), "Mutex script must not be invoked when baseline is placeholder"
    rep_pre = json.loads(out_pre.read_text(encoding="utf-8"))
    assert rep_pre["overall_ok"] is False
    assert rep_pre["mode"] == "invalid_baseline"


def test_gate2_fails_closed_when_bench_cmd_missing_or_empty(tmp_path: Path) -> None:
    thresholds_path = REPO_ROOT / "ci/kld_thresholds.json"
    base_path = REPO_ROOT / "ci/baseline_metrics.json"

    for label, extra_args in (
        ("omitted", []),
        ("empty", ["--bench-cmd", ""]),
        ("whitespace", ["--bench-cmd", "   "]),
    ):
        out_path = tmp_path / f"unconf_{label}.json"
        env = {k: v for k, v in os.environ.items() if k != "CI_GATE2_BENCH_CMD"}
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "ci/gate2_bench_kld.py"),
                "--thresholds",
                str(thresholds_path),
                "--baseline",
                str(base_path),
                "--out",
                str(out_path),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected non-zero exit when bench-cmd is {label}"
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        assert rep["overall_ok"] is False
        assert rep["mode"] == "unconfigured"
        assert any("CI_GATE2_BENCH_CMD is not configured" in f for f in rep["failures"])


def test_gitlab_ci_gate2_never_silently_falls_back_to_dry_run(tmp_path: Path) -> None:
    script = _extract_gate2_script_block()
    assert 'CI_PIPELINE_SOURCE:-}" = "web"' in script
    assert 'CI_ALLOW_GATE2_DRY_RUN:-}" = "1"' in script

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    py_shim = bin_dir / "python3"
    py_shim.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n", encoding="utf-8")
    py_shim.chmod(0o755)

    # Copy ci/ into tmp_path so Path(__file__).resolve() writes artifacts/ strictly in tmp_path
    shutil.copytree(REPO_ROOT / "ci", tmp_path / "ci")
    artifact = tmp_path / "artifacts/gate2_bench_kld.json"

    def run_block(pipeline_source: str, allow_dry_run: str) -> subprocess.CompletedProcess[str]:
        if artifact.exists():
            artifact.unlink()
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CI_GATE2_BENCH_CMD", "CI_PIPELINE_SOURCE", "CI_ALLOW_GATE2_DRY_RUN")
        }
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        env["CI_PIPELINE_SOURCE"] = pipeline_source
        env["CI_ALLOW_GATE2_DRY_RUN"] = allow_dry_run
        env["GPU_MUTEX_SCRIPT"] = str(tmp_path / "nonexistent_mutex.sh")
        return subprocess.run(
            ["bash", "-eu", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # MR pipeline MUST fail closed even if CI_ALLOW_GATE2_DRY_RUN=1
    for src, allow in (
        ("merge_request_event", ""),
        ("merge_request_event", "1"),
        ("push", ""),
        ("push", "1"),
        ("web", ""),
    ):
        res = run_block(src, allow)
        assert res.returncode != 0, f"Expected fail-closed for source={src}, allow={allow}"
        rep = json.loads(artifact.read_text(encoding="utf-8"))
        assert rep["overall_ok"] is False
        assert rep.get("mode") != "dry_run"
        assert any("CI_GATE2_BENCH_CMD is not configured" in f for f in rep["failures"])

    # Only explicit web + CI_ALLOW_GATE2_DRY_RUN=1 permits dry-run self-test
    res_web = run_block("web", "1")
    assert res_web.returncode == 0, res_web.stderr
    rep_web = json.loads(artifact.read_text(encoding="utf-8"))
    assert rep_web["mode"] == "dry_run"
    assert rep_web["overall_ok"] is True


def test_gate6_human_review_bypass_and_fail_closed():
    gmr = generate_merge_report
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True},
        "py_compile": {"ok": True, "files_compiled": 1},
        "cpp20_werror": {"ok": True, "skipped": True},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18, "cpp_files_checked": 3, "mm_files_checked": 15},
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "build_ext": {"ok": True, "skipped": False},
    }
    g1b_cov = {
        "overall_ok": True,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "pass"},
        "failures": [],
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": [], "decode_diffs": {}, "prefill_diffs": {}}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["P1"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.79, "online_nodes": []}

    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    rep_bypass = gmr.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov, bypass_human_review=True
    )
    assert "AUTO-MERGE AUTHORIZED" in rep_bypass
    assert "CI_BYPASS_HUMAN_REVIEW=1" in rep_bypass

    rep_blocked = gmr.build_markdown_report(
        g1, {"overall_ok": False, "failures": ["x"]}, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in rep_blocked
    assert "auto-merge is BLOCKED" in rep_blocked

    # Missing or failed gate1_metal41_objcxx must fail closed
    rep_no_native = gmr.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=None, g1b_cov=g1b_cov, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in rep_no_native
    assert "1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `MISSING/FAIL`" in rep_no_native

    rep_failed_native = gmr.build_markdown_report(
        g1,
        g2,
        g3,
        g4,
        g5,
        thresholds,
        g0_gitleaks=g0_ok,
        g0_sast_cpu=g0_sast_cpu_ok,
        g0_sast_macos=g0_sast_macos_ok,
        g1_native={**g1_native, "overall_ok": False},
        g1b_cov=g1b_cov,
        bypass_human_review=True,
    )
    assert "BLOCKED — CI GATE FAILURE" in rep_failed_native

    rep_human = gmr.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov, bypass_human_review=False
    )
    assert "READY FOR HUMAN REVIEW & MERGE APPROVAL" in rep_human


def test_gate5_pytest_shards_have_no_fail_open_echo() -> None:
    items = run_distributed_proofs.discover_work_items()
    shards = [it for it in items if it["id"].startswith("pytest_cpu_shard_")]
    assert len(shards) == 4
    for sh in shards:
        cmd_text = "\n".join(sh["script"])
        assert "|| echo" not in cmd_text
        assert "skipped shard" not in cmd_text


def test_gate5_unassigned_proof_items_fail_closed(tmp_path: Path) -> None:
    cfg = run_distributed_proofs.load_fleet_config(REPO_ROOT / "ci/fleet_config.json")
    proxmox_only = [n for n in cfg["nodes"] if n["name"] == "proxmox"]
    items = run_distributed_proofs.discover_work_items()

    # Direct scheduler call must raise ValueError when any item has no eligible runner
    try:
        run_distributed_proofs.assign_items_weighted(items, proxmox_only)
        raise AssertionError("Expected ValueError for unassigned proof items")
    except ValueError as exc:
        msg = str(exc)
        assert "silicon_metal41_werror_agx3" in msg
        assert "tla_model_check_anticheat" in msg

    # Passing unassigned_out records all missing-capability items cleanly
    unassigned: list[dict] = []
    run_distributed_proofs.assign_items_weighted(items, proxmox_only, unassigned_out=unassigned)
    unassigned_ids = {u["id"] for u in unassigned}
    assert "silicon_metal41_werror_agx3" in unassigned_ids
    assert "tla_model_check_anticheat" in unassigned_ids

    # CLI must exit non-zero and record overall_ok=False with unassigned_items
    out_yaml = tmp_path / "child.yml"
    out_sum = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/run_distributed_proofs.py"),
            "--online-hosts",
            "proxmox",
            "--out-yaml",
            str(out_yaml),
            "--out-summary",
            str(out_sum),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    summary = json.loads(out_sum.read_text(encoding="utf-8"))
    assert summary["overall_ok"] is False
    assert {u["id"] for u in summary["unassigned_items"]} >= {
        "silicon_metal41_werror_agx3",
        "tla_model_check_anticheat",
    }

    # Empty child pipeline YAML must fail loudly instead of emitting a passing noop
    empty_yaml = run_distributed_proofs.render_child_pipeline_yaml([], {})
    assert "exit 1" in empty_yaml
    assert "fleet_noop_no_eligible_nodes" not in empty_yaml


def test_gate4_fails_closed_when_tools_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(verify_proof_mutations.shutil, "which", lambda _name: None)
    monkeypatch.setattr(verify_proof_mutations.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delenv("CI_PYTEST_BIN", raising=False)

    dummy_test = tmp_path / "test_dummy.py"
    dummy_test.write_text("def test_x():\n    assert 1 == 1\n", encoding="utf-8")
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)

    py_res = verify_proof_mutations.mutate_python_test("test_dummy.py")
    assert len(py_res) == 1
    assert py_res[0]["caught"] is False
    assert py_res[0]["skipped"] is False

    lean_dir = tmp_path / "formal/lean/V41Formal"
    lean_dir.mkdir(parents=True)
    lean_file = lean_dir / "Dummy.lean"
    lean_file.write_text("theorem ok : 1 = 1 := by decide\n", encoding="utf-8")
    lean_res = verify_proof_mutations.mutate_lean_file(lean_file, lean_dir.parent)
    assert len(lean_res) == 1
    assert lean_res[0]["caught"] is False
    assert lean_res[0]["skipped"] is False

    # main() must fail closed when .lean and .smt2 changed and lake/z3 are missing
    monkeypatch.setattr(
        verify_proof_mutations,
        "_changed_files",
        lambda _b, _h: ["formal/lean/V41Formal/Dummy.lean", "formal/z3/dummy.smt2"],
    )
    out_json = tmp_path / "g4.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_proof_mutations.py", "--out", str(out_json)],
    )
    rc = verify_proof_mutations.main()
    assert rc != 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["overall_ok"] is False
    statuses = {s["suite"]: s for s in rep["suites"]}
    assert statuses["lean_verify_anticheat"]["caught"] is False
    assert statuses["lean_verify_anticheat"]["skipped"] is False
    assert statuses["z3_verify_anticheat"]["caught"] is False
    assert statuses["z3_verify_anticheat"]["skipped"] is False


def test_gate4_baseline_check_and_mutates_all_asserts(monkeypatch, tmp_path: Path) -> None:
    pytest_shim = tmp_path / "pytest_shim.sh"
    pytest_shim.write_text(f"#!/bin/sh\nexec {sys.executable} -m pytest \"$@\"\n", encoding="utf-8")
    pytest_shim.chmod(0o755)
    monkeypatch.setenv("CI_PYTEST_BIN", str(pytest_shim))
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)

    # 1. Broken baseline (missing import) must FAIL CLOSED, never count as CAUGHT
    broken = tmp_path / "test_broken_base.py"
    broken.write_text(
        "import nonexistent_module_for_gate4_test_xyz\n"
        "def test_never_runs():\n"
        "    assert 1 == 1\n",
        encoding="utf-8",
    )
    res_broken = verify_proof_mutations.mutate_python_test("test_broken_base.py")
    assert len(res_broken) == 1
    assert res_broken[0]["baseline_ok"] is False
    assert res_broken[0]["caught"] is False

    # 2. Zero-assert test file must fail closed
    empty_t = tmp_path / "test_no_assert.py"
    empty_t.write_text("def test_noop():\n    x = 1 + 1\n    return x\n", encoding="utf-8")
    res_empty = verify_proof_mutations.mutate_python_test("test_no_assert.py")
    assert len(res_empty) == 1
    assert res_empty[0]["caught"] is False

    # 3. Valid multi-assertion test file must mutate ALL eligible assertions
    multi = tmp_path / "test_multi_asserts.py"
    multi.write_text(
        "def test_all_three():\n"
        "    assert 2 + 2 == 4\n"
        "    assert 1 < 3\n"
        "    assert (None is None)\n",
        encoding="utf-8",
    )
    res_all = verify_proof_mutations.mutate_python_test("test_multi_asserts.py")
    assert len(res_all) == 3, res_all
    assert all(r["baseline_ok"] is True and r["caught"] is True for r in res_all), res_all

    # 4. changed_lines scopes mutations to changed assertions
    res_scoped = verify_proof_mutations.mutate_python_test("test_multi_asserts.py", changed_lines={3, 4})
    assert len(res_scoped) == 2, res_scoped
    assert all(r["baseline_ok"] is True and r["caught"] is True for r in res_scoped), res_scoped


def test_gate4_pytest74_and_9_assertion_failure_detection() -> None:
    fn = verify_proof_mutations._is_pytest_assertion_failure

    # Pytest 7.4 rewritten assertion output (NO literal "AssertionError" substring)
    pytest74_out = (
        "F\n"
        "=== FAILURES ===\n"
        "___ test_all_three ___\n"
        "test_multi_asserts.py:2: in test_all_three\n"
        "    assert (2 + 2) != 4\n"
        "E   assert (2 + 2) != 4\n"
        "FAILED test_multi_asserts.py::test_all_three - assert (2 + 2) != 4\n"
    )
    assert fn(1, pytest74_out) is True
    assert fn(1, "FAILED test_x.py::test_y - assert False\n") is True

    # Pytest 9.x / explicit AssertionError
    assert fn(1, "E   AssertionError: boom\n") is True

    # Non-assertion errors / collection errors / non-1 exit codes must return False
    assert fn(1, "E   TypeError: unsupported operand\n") is False
    assert fn(1, "E   ImportError: cannot import name foo\n") is False
    assert fn(1, "E   ModuleNotFoundError: No module named bar\n") is False
    assert fn(1, "E   NameError: name 'x' is not defined\n") is False
    assert fn(1, "E   SyntaxError: invalid syntax\n") is False
    assert fn(1, "ERROR collecting test_x.py\nE   assert False\n") is False
    assert fn(1, "________________ ERROR collecting tests/test_foo.py ________________\nE   assert False\n") is False
    assert fn(1, "    assert fn(1, \"ERROR collecting test_x.py\") is True\nE   assert False is True\n") is True
    assert fn(1, "INTERNALERROR> assert False\n") is False
    assert fn(2, "E   assert False\n") is False
    assert fn(0, "E   assert False\n") is False


def test_gate4_mutate_python_test_preserves_repo_root_mirror(monkeypatch, tmp_path: Path) -> None:
    pytest_shim = tmp_path / "pytest_shim.sh"
    pytest_shim.write_text(f"#!/bin/sh\nexec {sys.executable} -m pytest \"$@\"\n", encoding="utf-8")
    pytest_shim.chmod(0o755)
    monkeypatch.setenv("CI_PYTEST_BIN", str(pytest_shim))

    repo = tmp_path / "repo"
    (repo / "ci").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "ci/helper_mod.py").write_text("VALUE = 42\n", encoding="utf-8")
    (repo / "tests/test_uses_parents.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "sys.path.insert(0, str(ROOT / 'ci'))\n"
        "import helper_mod\n"
        "def test_reads_repo_root():\n"
        "    assert (ROOT / 'ci/helper_mod.py').is_file()\n"
        "    assert helper_mod.VALUE == 42\n"
        f"    assert os.environ['OMLX_REPO_ROOT'] == {str(repo)!r}\n"
        f"    assert {str(repo)!r} in os.environ['PYTHONPATH'].split(os.pathsep)\n"
        f"    assert {str(repo / 'ci')!r} in os.environ['PYTHONPATH'].split(os.pathsep)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", repo)
    results = verify_proof_mutations.mutate_python_test("tests/test_uses_parents.py")
    assert len(results) == 5, results
    assert all(r["baseline_ok"] is True and r["caught"] is True for r in results), results
    # Real helper file remains untouched (zero repo mutation)
    assert (repo / "ci/helper_mod.py").read_text(encoding="utf-8") == "VALUE = 42\n"


def test_gate3_require_agent_lean_comments_and_sharding(monkeypatch, tmp_path: Path) -> None:
    gitlab_yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert "ci/agent_mr_review.py --require-agent" in gitlab_yml

    # Missing agy/cmd fails closed when require_agent=True
    monkeypatch.delenv("CI_REVIEW_AGENT_CMD", raising=False)
    monkeypatch.setattr(agent_mr_review.shutil, "which", lambda _name: None)
    missing_res = agent_mr_review.run_headless_agent_review(["a.py"], "diff", require_agent=True)
    assert missing_res["executed"] is False
    assert missing_res["ok"] is False

    # Lean comment stripping catches sorry/admit followed by -- comments and nested blocks
    for bad_line in (
        "+theorem bad1 : 1 = 2 := by sorry -- todo zero",
        "+theorem bad2 : 1 = 2 := by admit -- forbid later",
        "+/- outer /- inner -/ -/ theorem bad3 : 1 = 2 := by sorry",
    ):
        res_bad = agent_mr_review.deterministic_review(
            ["formal/lean/V41Formal/X.lean"],
            f"diff --git a/formal/lean/V41Formal/X.lean b/formal/lean/V41Formal/X.lean\n{bad_line}\n",
        )
        assert res_bad["ok"] is False, f"Expected block on: {bad_line}"
        assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in res_bad["findings"])

    # Pure comments mentioning sorry/admit and sorryAx references remain allowed
    res_ok = agent_mr_review.deterministic_review(
        ["formal/lean/V41Formal/X.lean"],
        "diff --git a/formal/lean/V41Formal/X.lean b/formal/lean/V41Formal/X.lean\n"
        "+-- zero sorry or admit allowed here\n"
        "+/- forbid sorry /- nested admit -/ -/\n"
        "+#print axioms my_thm -- expect no sorryAx\n"
        "+theorem ok_thm : 1 = 1 := by decide\n",
    )
    assert res_ok["ok"] is True

    # Sharding keeps 100% of large multi-file diff with zero truncation
    sec_a = "diff --git a/a.py b/a.py\n" + ("+line_a = 1\n" * 40)
    sec_b = "diff --git a/b.py b/b.py\n" + ("+line_b = 2\n" * 40)
    big_diff = sec_a + sec_b
    chunks = agent_mr_review._shard_diff_text(big_diff, max_chars=250)
    assert len(chunks) >= 3
    assert all(len(c) <= 250 for c in chunks)
    # Every added line from both files must appear across shards
    joined = "\n".join(chunks)
    assert joined.count("+line_a = 1") == 40
    assert joined.count("+line_b = 2") == 40

    # Mock review agent called per chunk; rejection on chunk 2 fails closed
    call_log = tmp_path / "calls.txt"
    mock_agent = tmp_path / "mock_agent.py"
    mock_agent.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        f"log = pathlib.Path({str(call_log)!r})\n"
        "n = len(log.read_text().splitlines()) + 1 if log.exists() else 1\n"
        "log.write_text((log.read_text() if log.exists() else '') + f'{n}\\n')\n"
        "ok = n < 2\n"
        "print(json.dumps({'approved': ok, 'summary': f'chunk {n}', 'findings': [] if ok else ['bad chunk 2']}))\n",
        encoding="utf-8",
    )
    mock_agent.chmod(0o755)
    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", f"{sys.executable} {mock_agent}")
    sharded_res = agent_mr_review.run_headless_agent_review(
        ["a.py", "b.py"], big_diff, require_agent=True, max_chunk_chars=250
    )
    assert sharded_res["executed"] is True
    assert sharded_res["ok"] is False
    assert sharded_res["chunks_reviewed"] == 2
    assert sharded_res["chunks_total"] == len(chunks)


def test_gate1_fail_closed_flags_and_gitlab_ci_split(monkeypatch) -> None:
    gitlab_yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert "gate1_metal41_objcxx_compile:" in gitlab_yml
    assert "--require-metal" in gitlab_yml
    assert "--require-objcxx" in gitlab_yml
    assert "--require-cpp20" in gitlab_yml
    assert "--require-pytest" in gitlab_yml

    monkeypatch.setattr(gate1_unit_compile, "find_cryptex_metal_bin", lambda: None)
    metal_res = gate1_unit_compile.check_metal41_shaders(require_metal=True)
    assert metal_res["ok"] is False
    assert metal_res["skipped"] is False

    monkeypatch.setattr(gate1_unit_compile.shutil, "which", lambda _name: None)
    monkeypatch.setattr(gate1_unit_compile.importlib.util, "find_spec", lambda _name: None)
    cpp_res = gate1_unit_compile.check_cpp20_syntax(require_cpp20=True, require_objcxx=True)
    assert cpp_res["ok"] is False
    assert cpp_res["skipped"] is False

    monkeypatch.delenv("CI_PYTEST_BIN", raising=False)
    orig_is_file = Path.is_file

    def _fake_is_file(self: Path) -> bool:
        if "omlx-venv-" in str(self) and (str(self).endswith("/pytest") or str(self).endswith("/python")):
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _fake_is_file)
    pytest_res = gate1_unit_compile.check_cpu_unit_tests([], require_pytest=True)
    assert pytest_res["ok"] is False
    assert pytest_res["skipped"] is False


def test_gate6_fails_closed_when_auto_merge_fails(monkeypatch, tmp_path: Path) -> None:
    ad = tmp_path / "artifacts"
    ad.mkdir()
    (ad / "gate0_gitleaks.json").write_text(
        json.dumps({
            "overall_ok": True,
            "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
            "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
            "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
        }),
        encoding="utf-8",
    )
    g0_sast_cpu_payload = json.dumps({
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    })
    g0_sast_macos_payload = json.dumps({
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    })
    (ad / "gate0_sast_cpu.json").write_text(g0_sast_cpu_payload, encoding="utf-8")
    (ad / "gate0_sast_macos.json").write_text(g0_sast_macos_payload, encoding="utf-8")
    (ad / "gate1_unit_compile.json").write_text(
        json.dumps({
            "overall_ok": True,
            "weight_free_guard": {"ok": True},
            "py_compile": {"ok": True, "files_compiled": 5},
            "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 3},
            "pytest_cpu": {"ok": True, "skipped": False},
        }),
        encoding="utf-8",
    )
    (ad / "gate1_metal41_objcxx.json").write_text(
        json.dumps({
            "overall_ok": True,
            "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18, "cpp_files_checked": 3, "mm_files_checked": 15},
            "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
            "metal41_zero_spill": {"ok": True, "skipped": False},
            "build_ext": {"ok": True, "skipped": False},
        }),
        encoding="utf-8",
    )
    (ad / "gate1b_coverage_proof_gap.json").write_text(
        json.dumps({
            "overall_ok": True,
            "mode": "active",
            "python_diff_coverage": {"ok": True, "status": "pass"},
            "cpp_objcxx": {"ok": True, "status": "n/a"},
            "metal_kernels": {"ok": True, "status": "n/a"},
            "js_diff_coverage": {"ok": True, "status": "n/a"},
            "swift_diff_coverage": {"ok": True, "status": "n/a"},
            "proof_obligations": {"ok": True, "status": "pass"},
            "failures": [],
        }),
        encoding="utf-8",
    )
    (ad / "gate2_bench_kld.json").write_text(json.dumps({"overall_ok": True, "mode": "live", "failures": []}), encoding="utf-8")
    (ad / "gate3_review.json").write_text(json.dumps({"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}}), encoding="utf-8")
    (ad / "gate4_mutations.json").write_text(json.dumps({"overall_ok": True, "suites": [], "file_mutations": []}), encoding="utf-8")
    (ad / "gate5_fleet_plan.json").write_text(json.dumps({"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.8, "online_nodes": []}), encoding="utf-8")

    monkeypatch.setattr(generate_merge_report, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("CI_BYPASS_HUMAN_REVIEW", "1")
    monkeypatch.setattr(
        generate_merge_report,
        "trigger_auto_merge_mr_detail",
        lambda: (False, "auto-merge HTTP 403 for MR !1: Forbidden"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir",
            "artifacts",
            "--thresholds",
            str(REPO_ROOT / "ci/kld_thresholds.json"),
            "--out",
            "ci_merge_report.md",
            "--auto-merge-on-bypass",
        ],
    )
    rc = generate_merge_report.main()
    assert rc != 0
    md_out = (tmp_path / "ci_merge_report.md").read_text(encoding="utf-8")
    assert "BLOCKED — AUTO-MERGE FAILED" in md_out
    assert "metal4.1=8/8" in md_out
    assert "HTTP 403" in md_out
    j_out = json.loads((tmp_path / "ci_merge_report.json").read_text(encoding="utf-8"))
    assert j_out["overall_ok"] is False
    assert j_out["auto_merge"]["attempted"] is True
    assert j_out["auto_merge"]["ok"] is False
    assert "HTTP 403" in j_out["auto_merge"]["detail"]

    # When auto-merge succeeds, exit code is 0 and overall_ok is True
    monkeypatch.setattr(
        generate_merge_report,
        "trigger_auto_merge_mr_detail",
        lambda: (True, "auto-merge scheduled/completed for MR !1 (HTTP 200)"),
    )
    rc_ok = generate_merge_report.main()
    assert rc_ok == 0
    j_ok = json.loads((tmp_path / "ci_merge_report.json").read_text(encoding="utf-8"))
    assert j_ok["overall_ok"] is True
    assert j_ok["auto_merge"]["ok"] is True

    # Missing gate1_metal41_objcxx.json must NOT trigger auto-merge and must set overall_ok=False
    called = []
    monkeypatch.setattr(
        generate_merge_report,
        "trigger_auto_merge_mr_detail",
        lambda: (called.append(True), (True, "should not run"))[1],
    )
    (ad / "gate1_metal41_objcxx.json").unlink()
    rc_missing = generate_merge_report.main()
    assert rc_missing == 0
    assert called == []
    j_missing = json.loads((tmp_path / "ci_merge_report.json").read_text(encoding="utf-8"))
    assert j_missing["overall_ok"] is False
    assert j_missing["gates_1_to_5_ok"] is False


def test_gate1_cryptex_metal_discovery_and_empty_objcxx_fail_closed(monkeypatch, tmp_path: Path) -> None:
    fake_base = tmp_path / "CryptexMount"
    fake_bin = fake_base / "Metal.xctoolchain" / "usr" / "bin"
    fake_bin.mkdir(parents=True)
    (fake_bin / "metal").write_text("", encoding="utf-8")
    (fake_bin / "metallib").write_text("", encoding="utf-8")

    class _FakeRun:
        returncode = 0
        stdout = f"Asset Path: {fake_base}\nToolchain Search Path: {fake_base}\n"
        stderr = ""

    def _fake_subprocess_run(cmd, *args, **kwargs):
        if cmd == ["xcodebuild", "-showComponent", "MetalToolchain"]:
            return _FakeRun()
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_subprocess_run)
    found = gate1_unit_compile.find_cryptex_metal_bin()
    assert found == fake_bin

    # require_objcxx=True must fail closed if 0 .mm files exist under native dir
    native_dir = tmp_path / "omlx/native/deepseek_v41_metal41"
    (native_dir / "include").mkdir(parents=True)
    (native_dir / "runtime").mkdir(parents=True)
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate1_unit_compile.sys, "platform", "darwin")
    monkeypatch.setattr(gate1_unit_compile.shutil, "which", lambda name: "/usr/bin/clang++" if name == "clang++" else None)
    monkeypatch.setattr(gate1_unit_compile, "_locate_nanobind_includes", lambda **_kw: ([], None))
    res = gate1_unit_compile.check_cpp20_syntax(require_cpp20=False, require_objcxx=True)
    assert res["ok"] is False
    assert any("no .mm Objective-C++ files found" in e for e in res["errors"])


def test_kld_thresholds_locked_option_a_research_backed(tmp_path: Path) -> None:
    thresholds_path = REPO_ROOT / "ci/kld_thresholds.json"
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    expected = {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}

    assert thresholds["status"] == "locked_option_a_research_backed"
    assert thresholds["forward_kl_max_nats"] == expected
    assert thresholds["reverse_kl_max_nats"] == expected
    assert thresholds["argmax_match_min_pct"] == 98.5

    raw_text = thresholds_path.read_text(encoding="utf-8")
    for url in (
        "https://consensus.app/papers/details/w:5970448e-4821-4ec7-9746-f0828db1b73b/?utm_source=unknown",
        "https://consensus.app/papers/details/w:12597903-17d4-450f-a170-79618dce8eb2/?utm_source=unknown",
        "https://consensus.app/papers/details/w:b6f42e20-6978-4f7e-86b1-e952dec247b6/?utm_source=unknown",
        "https://github.com/ggml-org/llama.cpp/pull/6936",
    ):
        assert url in raw_text

    # Gate 2 accepts locked_option_a_research_backed and enforces exact Option A boundaries
    baseline = {
        "status": "locked",
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 800.0},
    }
    base_path = tmp_path / "locked_base.json"
    base_path.write_text(json.dumps(baseline), encoding="utf-8")

    # Exactly at Option A limits passes (including argmax 98.5% = 1970/2000)
    at_limit_kld = {
        "tokens_evaluated": 2000,
        "forward_kl_nats": dict(expected),
        "reverse_kl_nats": dict(expected),
        "argmax_match_pct": 98.5,
    }
    cand_ok = {
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 800.0},
        "kld": at_limit_kld,
    }
    cand_ok_path = tmp_path / "cand_ok.json"
    cand_ok_path.write_text(json.dumps(cand_ok), encoding="utf-8")
    out_ok = tmp_path / "out_ok.json"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/gate2_bench_kld.py"),
            "--thresholds",
            str(thresholds_path),
            "--baseline",
            str(base_path),
            "--candidate-json",
            str(cand_ok_path),
            "--out",
            str(out_ok),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    rep_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert rep_ok["overall_ok"] is True
    assert rep_ok["thresholds_status"] == "locked_option_a_research_backed"

    # Slightly exceeding each limit fails
    for direction in ("forward_kl_nats", "reverse_kl_nats"):
        for pct, lim in expected.items():
            bad_kld = {
                "tokens_evaluated": 2000,
                "forward_kl_nats": dict(expected),
                "reverse_kl_nats": dict(expected),
                "argmax_match_pct": 98.5,
            }
            bad_kld[direction][pct] = lim + 1e-6
            bad_res = gate2_bench_kld.evaluate_against_gates(
                {**cand_ok, "kld": bad_kld}, baseline, thresholds
            )
            assert bad_res["overall_ok"] is False
            assert any(pct in f for f in bad_res["failures"])

    low_argmax_res = gate2_bench_kld.evaluate_against_gates(
        {**cand_ok, "kld": {**at_limit_kld, "argmax_match_pct": 98.49}}, baseline, thresholds
    )
    assert low_argmax_res["overall_ok"] is False
    assert any("argmax_match_pct" in f for f in low_argmax_res["failures"])


def test_gate3_lean_comment_stripper_respects_string_literals() -> None:
    for bad_line in (
        '+def s := "foo -- bar"; theorem t1 : 1 = 2 := by sorry',
        '+def s := "/- not a comment"; theorem t2 : 1 = 2 := by sorry',
        '+def s := "quote \\" -- still string"; theorem t3 : 1 = 2 := by admit',
    ):
        res_bad = agent_mr_review.deterministic_review(
            ["formal/lean/V41Formal/Str.lean"],
            f"diff --git a/formal/lean/V41Formal/Str.lean b/formal/lean/V41Formal/Str.lean\n{bad_line}\n",
        )
        assert res_bad["ok"] is False, f"Expected LEAN_SORRY_OR_ADMIT block on: {bad_line}"
        assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in res_bad["findings"])

    # Escaped trailing backslash ends string literal properly so real comment afterward is stripped
    res_ok = agent_mr_review.deterministic_review(
        ["formal/lean/V41Formal/Str.lean"],
        "diff --git a/formal/lean/V41Formal/Str.lean b/formal/lean/V41Formal/Str.lean\n"
        '+def s := "path\\\\" -- comment mentioning sorry and admit\n'
        "+theorem ok_thm : 1 = 1 := by decide\n",
    )
    assert res_ok["ok"] is True


def test_gate3_lean_comment_stripper_respects_char_literals() -> None:
    # Single-quoted char literal containing '"' must NOT falsely enter string literal state
    res_char_quote = agent_mr_review.deterministic_review(
        ["formal/lean/V41Formal/Char.lean"],
        "diff --git a/formal/lean/V41Formal/Char.lean b/formal/lean/V41Formal/Char.lean\n"
        "+def q : Char := '\"' -- comment\n"
        "+theorem bad : 1 = 2 := by sorry\n",
    )
    assert res_char_quote["ok"] is False
    assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in res_char_quote["findings"])

    for bad_diff in (
        "+def bs : Char := '\\\\' -- comment\n+theorem bad : 1 = 2 := by sorry\n",
        "+def sq : Char := '\\'' -- comment\n+theorem bad : 1 = 2 := by admit\n",
        "+def hx : Char := '\\x22' -- comment\n+theorem bad : 1 = 2 := by sorry\n",
        "+theorem foo' (x' : Nat) : x' = x' := by sorry\n",
    ):
        res_bad = agent_mr_review.deterministic_review(
            ["formal/lean/V41Formal/Char.lean"],
            f"diff --git a/formal/lean/V41Formal/Char.lean b/formal/lean/V41Formal/Char.lean\n{bad_diff}",
        )
        assert res_bad["ok"] is False, f"Expected LEAN_SORRY_OR_ADMIT block on: {bad_diff!r}"
        assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in res_bad["findings"])

    res_ok = agent_mr_review.deterministic_review(
        ["formal/lean/V41Formal/Char.lean"],
        "diff --git a/formal/lean/V41Formal/Char.lean b/formal/lean/V41Formal/Char.lean\n"
        "+def q : Char := '\"' -- comment mentioning sorry and admit\n"
        "+theorem ok' (x' : Nat) : x' = x' := rfl\n",
    )
    assert res_ok["ok"] is True


def test_gate6_forged_skipped_g1_native_fails_closed(monkeypatch, tmp_path: Path) -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True},
        "py_compile": {"ok": True, "files_compiled": 5},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 3},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.8, "online_nodes": []}

    forged_variants = [
        ("nested_checks_metal_skipped", {"overall_ok": True, "checks": {"metal41_werror": {"skipped": True, "ok": True}, "cpp20_werror": {"skipped": False, "ok": True}}}),
        ("top_level_metal_skipped", {"overall_ok": True, "metal41_werror": {"skipped": True, "ok": True}, "cpp20_werror": {"skipped": False, "ok": True}}),
        ("top_level_cpp_skipped", {"overall_ok": True, "metal41_werror": {"skipped": False, "ok": True}, "cpp20_werror": {"skipped": True, "ok": True}}),
        ("missing_both_keys", {"overall_ok": True}),
        ("missing_metal_key", {"overall_ok": True, "cpp20_werror": {"skipped": False, "ok": True}}),
        ("missing_cpp_key", {"overall_ok": True, "metal41_werror": {"skipped": False, "ok": True}}),
        ("missing_ok_inside_metal", {"overall_ok": True, "metal41_werror": {"skipped": False}, "cpp20_werror": {"skipped": False, "ok": True}}),
    ]
    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    for label, forged in forged_variants:
        md = generate_merge_report.build_markdown_report(
            g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=forged, bypass_human_review=True
        )
        assert "BLOCKED — CI GATE FAILURE" in md, f"{label}: markdown must report BLOCKED"
        assert "0 | Gitleaks Secret Scan | `PASS`" in md, f"{label}: Gate 0 must be PASS"
        assert "0a | SAST (Cross-Platform) | `PASS`" in md, f"{label}: Gate 0a must be PASS"
        assert "0b | SAST (macOS Native) | `PASS`" in md, f"{label}: Gate 0b must be PASS"
        assert "1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `MISSING/FAIL`" in md, f"{label}: Gate 1b must be MISSING/FAIL"
        assert "AUTO-MERGE AUTHORIZED" not in md, f"{label}: must not authorize auto-merge"

        # CLI main() must also fail closed and NOT invoke auto-merge
        run_dir = tmp_path / label
        ad = run_dir / "artifacts"
        ad.mkdir(parents=True)
        (ad / "gate0_gitleaks.json").write_text(json.dumps(g0_ok), encoding="utf-8")
        (ad / "gate0_sast_cpu.json").write_text(json.dumps(g0_sast_cpu_ok), encoding="utf-8")
        (ad / "gate0_sast_macos.json").write_text(json.dumps(g0_sast_macos_ok), encoding="utf-8")
        (ad / "gate1_unit_compile.json").write_text(json.dumps(g1), encoding="utf-8")
        (ad / "gate1_metal41_objcxx.json").write_text(json.dumps(forged), encoding="utf-8")
        (ad / "gate1b_coverage_proof_gap.json").write_text(
            json.dumps({
                "overall_ok": True,
                "mode": "active",
                "python_diff_coverage": {"ok": True, "status": "pass"},
                "cpp_objcxx": {"ok": True, "status": "n/a"},
                "metal_kernels": {"ok": True, "status": "n/a"},
                "js_diff_coverage": {"ok": True, "status": "n/a"},
                "swift_diff_coverage": {"ok": True, "status": "n/a"},
                "proof_obligations": {"ok": True, "status": "pass"},
                "failures": [],
            }),
            encoding="utf-8",
        )
        (ad / "gate2_bench_kld.json").write_text(json.dumps(g2), encoding="utf-8")
        (ad / "gate3_review.json").write_text(json.dumps(g3), encoding="utf-8")
        (ad / "gate4_mutations.json").write_text(json.dumps(g4), encoding="utf-8")
        (ad / "gate5_fleet_plan.json").write_text(json.dumps(g5), encoding="utf-8")

        called = []
        monkeypatch.setattr(generate_merge_report, "REPO_ROOT", run_dir)
        monkeypatch.setenv("CI_BYPASS_HUMAN_REVIEW", "1")
        monkeypatch.setattr(
            generate_merge_report,
            "trigger_auto_merge_mr_detail",
            lambda: (called.append(True), (True, "should not run"))[1],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "generate_merge_report.py",
                "--artifacts-dir",
                "artifacts",
                "--thresholds",
                str(REPO_ROOT / "ci/kld_thresholds.json"),
                "--out",
                "ci_merge_report.md",
                "--auto-merge-on-bypass",
            ],
        )
        generate_merge_report.main()
        assert called == [], f"{label}: auto-merge must NOT be triggered"
        j_out = json.loads((run_dir / "ci_merge_report.json").read_text(encoding="utf-8"))
        assert j_out["gates_1_to_5_ok"] is False, f"{label}: gates_1_to_5_ok must be False"
        assert j_out["overall_ok"] is False, f"{label}: overall_ok must be False"


def test_gitlab_ci_runner_tag_routing() -> None:
    parsed = _parse_yaml_strict((REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))

    gate1_native = parsed["gate1_metal41_objcxx_compile"]
    assert gate1_native["tags"] == ["mac-studio", "bare-metal", "apple-silicon"]
    assert "mac-studio" in gate1_native["tags"]
    assert any(
        'OMLX_VENV_PYTHON="${OMLX_VENV_PYTHON:-/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python}"' in line
        for line in gate1_native["script"]
    )

    gate3 = parsed["agent_proof_review"]
    assert gate3["tags"] == ["macbook", "bare-metal", "apple-silicon"]
    assert "mac-studio" not in gate3["tags"]
    assert any(
        line.startswith('export PATH="') and "$HOME/.pi/agent/bin" in line
        for line in gate3["script"]
    )

    gate2 = parsed["mac_studio_bench_kld"]
    assert gate2["tags"] == ["mac-studio", "bare-metal", "gpu-bench"]
    assert "mac-studio" in gate2["tags"]


def test_pytest_ini_markers_and_pure_cpu_manifest(tmp_path: Path) -> None:
    ini_text = (REPO_ROOT / "pytest.ini").read_text(encoding="utf-8")
    for marker in ("slow:", "integration:", "turboquant:", "gpu:", "silicon:", "asyncio:"):
        assert marker in ini_text, f"pytest.ini missing required marker declaration: {marker}"

    tests, errors = gate1_unit_compile.load_cpu_unit_tests()
    assert errors == []
    assert "tests/test_ci_gitlab_fleet.py" in tests
    assert "tests/test_server_sse_parity.py" in tests
    assert len(tests) >= 4
    for rel in tests:
        assert (REPO_ROOT / rel).is_file(), f"Missing manifest test file: {rel}"

    # Missing manifest and missing test entries must fail closed
    _, miss_err = gate1_unit_compile.load_cpu_unit_tests(tmp_path / "does_not_exist.json")
    assert miss_err and "missing pure-CPU unit test manifest" in miss_err[0]
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({"tests": ["tests/nonexistent_cpu_test_xyz.py"]}), encoding="utf-8")
    _, bad_err = gate1_unit_compile.load_cpu_unit_tests(bad_manifest)
    assert bad_err and "missing from repo" in bad_err[0]

    # Gate 5 pytest shards must use ci/cpu_unit_tests.json + noconftest=True + fail-closed else 1
    items = run_distributed_proofs.discover_work_items()
    shards = [it for it in items if it["id"].startswith("pytest_cpu_shard_")]
    assert len(shards) == 4
    for sh in shards:
        cmd = "\n".join(sh["script"])
        assert "ci/cpu_unit_tests.json" in cmd
        assert "gate1_unit_compile.check_cpu_unit_tests" in cmd
        assert "noconftest=True" in cmd
        assert "else 1" in cmd
        assert "glob('test_*.py')" not in cmd


def test_run_gate2_mac_studio_bench_self_test_and_fail_closed(tmp_path: Path) -> None:
    # 1. All 6 required production residency/head env vars must be configured before any mlx/omlx import,
    #    and REPO_ROOT isolation + .gitlab-ci.yml build_ext.py artifact pass-through must be present.
    expected_env = {
        "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "1000",
        "OMLX_V41_GATE25_FAST_DENSE": "1",
        "OMLX_V41_MOE_TILED_MODE": "auto",
        "OMLX_V41_SHARED_KV_VERIFY_ATTN": "1",
        "OMLX_DSV41_MAX_VERIFY_ROWS": "256",
        "OMLX_V41_SHORTLIST_HEAD": "0",
    }
    src = (REPO_ROOT / "ci/run_gate2_mac_studio_bench.py").read_text(encoding="utf-8")
    env_pos = src.index("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS")
    for k, v in expected_env.items():
        assert f'"{k}": "{v}"' in src[: src.index("def _log")]
    assert "import mlx" not in src[:env_pos]
    assert "import omlx" not in src[:env_pos]
    assert "from omlx" not in src[:env_pos]
    assert "sys.path.insert(0, _REPO_ROOT_STR)" in src
    assert "is_relative_to(repo_resolved)" in src

    gitlab_yml_path = REPO_ROOT / ".gitlab-ci.yml"
    gitlab_yml = gitlab_yml_path.read_text(encoding="utf-8")
    assert "--build-ext" in gitlab_yml
    assert "build/_v41_metal41_ext*.so" in gitlab_yml
    assert "omlx/native/deepseek_v41_metal41/runtime/build_ext.py" in (
        REPO_ROOT / "ci/gate1_unit_compile.py"
    ).read_text(encoding="utf-8")
    # Validate .gitlab-ci.yml is syntactically valid YAML (via _parse_yaml_strict and ruby -ryaml when present).
    parsed_yml = _parse_yaml_strict(gitlab_yml)
    assert "gate1_metal41_objcxx_compile" in parsed_yml
    ruby_errors: list[str] = []
    ruby_bin = shutil.which("ruby")
    if ruby_bin:
        yproc = subprocess.run(
            [ruby_bin, "-ryaml", "-e", "YAML.load_file(ARGV[0])", str(gitlab_yml_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if yproc.returncode != 0:
            ruby_errors.append(f".gitlab-ci.yml invalid YAML (ruby): {yproc.stderr}")
    assert not ruby_errors, "; ".join(ruby_errors)

    # Gate 2 KLD/golden .npy runner requires numpy (present in mac-studio omlx-venv; optional on bare stdlib runners).
    if run_gate2_mac_studio_bench is None or np is None:
        pytest.skip("numpy / run_gate2_mac_studio_bench not installed in this environment")

    assert run_gate2_mac_studio_bench.PROD_ENV == expected_env
    sys_path_proc = subprocess.run(
        [sys.executable, "-c", "import sys, run_gate2_mac_studio_bench; print(sys.path[0])"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "ci")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(sys_path_proc.stdout.strip()).resolve() == Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT).resolve()

    # Extension resolver must reject any .so located outside build_dir.
    bdir = tmp_path / "build"
    bdir.mkdir()
    outside_so = tmp_path / "stale_runtime" / "_v41_metal41_ext.so"
    outside_so.parent.mkdir()
    outside_so.write_bytes(b"stale")
    inside_so = bdir / "_v41_metal41_ext.so"
    inside_so.write_bytes(b"fresh")
    assert run_gate2_mac_studio_bench._resolve_repo_build_ext(lambda _d: outside_so, bdir) is None
    assert run_gate2_mac_studio_bench._resolve_repo_build_ext(lambda _d: inside_so, bdir) == inside_so.resolve()

    # 2. Subprocess --self-test runs strictly CPU-only (zero mlx/omlx import) and exits 0.
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "ci/run_gate2_mac_studio_bench.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"self-test failed: {proc.stderr}\n{proc.stdout}"
    assert "self-test PASS" in proc.stdout

    # 3. Native profile_b1_stages mapping + missing / non-positive / non-finite fail-closed.
    stages = run_gate2_mac_studio_bench._synthetic_native_stage_pairs()
    nat_dec, nat_meta = run_gate2_mac_studio_bench.aggregate_native_b1_stages(
        stages, total_step_ms=12.8, disk_engram_ms=0.15
    )
    assert set(nat_dec.keys()) == set(gate2_bench_kld.DECODE_COMPONENTS)
    assert all(math.isfinite(v) and v > 0.0 for v in nat_dec.values())
    assert nat_meta["disk_engram_ms"] == 0.15

    # Missing required stage fails closed
    try:
        run_gate2_mac_studio_bench.aggregate_native_b1_stages(
            [(k, v) for k, v in stages if k != "p2_decode_attn_40l"],
            total_step_ms=12.8,
        )
        raise AssertionError("Expected RuntimeError for missing native stage")
    except RuntimeError as exc:
        assert "p2_decode_attn_40l" in str(exc)

    # Non-positive required stage fails closed
    try:
        run_gate2_mac_studio_bench.aggregate_native_b1_stages(
            [(k, 0.0 if k == "lm_head_1x" else v) for k, v in stages],
            total_step_ms=12.8,
        )
        raise AssertionError("Expected RuntimeError for non-positive native stage")
    except RuntimeError as exc:
        assert "lm_head_1x" in str(exc)

    # Non-finite required stage fails closed
    try:
        run_gate2_mac_studio_bench.aggregate_native_b1_stages(
            [(k, float("nan") if k == "wo_a_40l" else v) for k, v in stages],
            total_step_ms=12.8,
        )
        raise AssertionError("Expected RuntimeError for non-finite native stage")
    except RuntimeError as exc:
        assert "wo_a_40l" in str(exc)

    # 4. GATE2_MIN_TOKENS and Python zero-call hook guards fail closed.
    try:
        run_gate2_mac_studio_bench.validate_min_tokens(15, 128, 2000)
        raise AssertionError("Expected ValueError for token count < GATE2_MIN_TOKENS")
    except ValueError as exc:
        assert "GATE2_MIN_TOKENS" in str(exc)

    try:
        run_gate2_mac_studio_bench.validate_python_hook_counts(
            {**{b: 1 for b in run_gate2_mac_studio_bench.REQUIRED_PYTHON_HOOK_BUCKETS}, "moe": 0}
        )
        raise AssertionError("Expected RuntimeError for 0 moe hook calls")
    except RuntimeError as exc:
        assert "moe" in str(exc)

    # 5. BOS attention-sink prepending, ground-truth PPL, corrupted golden .npy SHA-256,
    #    metadata mismatches (incl. bos_token_id), and NaN logits fail closed.
    class _FakeTokNoBos:
        def encode(self, _text: str):
            return [42, 43, 44, 45, 46]

    assert run_gate2_mac_studio_bench._tokenize_text(_FakeTokNoBos(), "hi", bos_token_id=0) == [
        0, 42, 43, 44, 45, 46
    ]
    assert run_gate2_mac_studio_bench._ensure_bos([0, 42], 0) == [0, 42]
    fake_val = tmp_path / "val.jsonl"
    fake_val.write_text(
        json.dumps({"id": "r1", "source": "s", "conversations": [{"role": "user", "content": "abc"}]}) + "\n",
        encoding="utf-8",
    )
    sel_prompts, _ = run_gate2_mac_studio_bench.select_val500_prompts(
        fake_val, _FakeTokNoBos(), num_prompts=1, prefix_len=2, cont_len=3, bos_token_id=0
    )
    assert sel_prompts[0]["token_ids"][0] == 0
    pf_toks = run_gate2_mac_studio_bench.build_prefill_tokens(fake_val, _FakeTokNoBos(), 5, bos_token_id=0)
    assert pf_toks[0] == 0

    gt_logits = np.zeros((4, 16), dtype=np.float32)
    mean_nll, gt_ppl = run_gate2_mac_studio_bench.compute_ground_truth_nll_ppl(gt_logits, [0, 1, 2, 3])
    assert math.isclose(mean_nll, math.log(16.0), rel_tol=1e-12)
    assert math.isclose(gt_ppl, 16.0, rel_tol=1e-12)

    # gt_ppl fail-closed sanity guard (passes healthy ~3.54, rejects corruption/inf/nan).
    run_gate2_mac_studio_bench.validate_gt_ppl_sanity(3.54, 25.0)
    for bad_ppl in (1053.92, float("inf"), float("nan"), 0.0):
        try:
            run_gate2_mac_studio_bench.validate_gt_ppl_sanity(bad_ppl, 25.0)
            raise AssertionError(f"Expected RuntimeError for gt_ppl={bad_ppl!r}")
        except RuntimeError as exc:
            assert "perplexity sanity FAIL" in str(exc)

    # Non-BOS seed in _measure_decode_python and invalid chunk_rows / total_tokens must fail closed.
    try:
        run_gate2_mac_studio_bench._measure_decode_python(None, None, [42, 43], bos_token_id=0)
        raise AssertionError("Expected ValueError for non-BOS seed in _measure_decode_python")
    except ValueError as exc:
        assert "BOS" in str(exc)

    try:
        run_gate2_mac_studio_bench.compute_ground_truth_nll_ppl(gt_logits, [0, 1, 2, 3], chunk_rows=0)
        raise AssertionError("Expected ValueError for chunk_rows <= 0")
    except ValueError as exc:
        assert "chunk_rows" in str(exc)

    try:
        run_gate2_mac_studio_bench.build_prefill_tokens(fake_val, _FakeTokNoBos(), 0, bos_token_id=0)
        raise AssertionError("Expected ValueError for total_tokens <= 0")
    except ValueError as exc:
        assert "total_tokens" in str(exc)

    rng = np.random.default_rng(7)
    arr = rng.standard_normal((16, 32)).astype(np.float32)
    gnpy = tmp_path / "golden.npy"
    pids = ["p0"]
    psha = run_gate2_mac_studio_bench._sha256_json(pids)
    run_gate2_mac_studio_bench.save_golden_logits(
        gnpy,
        arr,
        prompt_ids=pids,
        prompt_sources=["unit"],
        prompts_sha256=psha,
        prefix_len=4,
        cont_len=16,
        model_path="unit",
        git_commit="unit",
        val_jsonl="unit",
        engine_backend="native_metal41",
        bos_token_id=0,
        mean_gt_nll=mean_nll,
        gt_ppl=gt_ppl,
        ext_so_sha256="deadbeef",
    )
    for bad_kw, needle in (
        ({"expected_prefix_len": 8}, "prefix_len"),
        ({"expected_cont_len": 32}, "cont_len"),
        ({"expected_bos_token_id": 1}, "bos_token_id"),
        ({"expected_engine_backend": "python_mlx"}, "engine_backend"),
    ):
        kw = {
            "expected_prompt_ids": pids,
            "expected_prompts_sha256": psha,
            "expected_tokens": 16,
            "expected_prefix_len": 4,
            "expected_cont_len": 16,
            "expected_engine_backend": "native_metal41",
            "expected_bos_token_id": 0,
            "expected_vocab": 32,
        }
        kw.update(bad_kw)
        try:
            run_gate2_mac_studio_bench.load_and_verify_golden_logits(gnpy, **kw)
            raise AssertionError(f"Expected ValueError for {needle} mismatch")
        except ValueError as exc:
            assert needle in str(exc)

    bad = arr.copy()
    bad[0, 0] += 1.0
    np.save(gnpy, bad, allow_pickle=False)
    try:
        run_gate2_mac_studio_bench.load_and_verify_golden_logits(
            gnpy,
            expected_prompt_ids=pids,
            expected_prompts_sha256=psha,
            expected_tokens=16,
            expected_prefix_len=4,
            expected_cont_len=16,
            expected_engine_backend="native_metal41",
            expected_bos_token_id=0,
            expected_vocab=32,
        )
        raise AssertionError("Expected ValueError on corrupted golden logits SHA-256")
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)

    bad_nan = arr.copy()
    bad_nan[0, 0] = np.nan
    try:
        run_gate2_mac_studio_bench.compute_exact_kld_arrays(arr, bad_nan)
        raise AssertionError("Expected ValueError on NaN candidate logits")
    except ValueError as exc:
        assert "Non-finite" in str(exc)


def test_gate5_discover_work_items_eager_manifest_validation(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "ci").mkdir()
    (tmp_path / "tests").mkdir()
    lean_dir = tmp_path / "formal/lean/V41Formal"
    lean_dir.mkdir(parents=True)
    for mod in run_distributed_proofs.REQUIRED_LEAN_MODULES:
        (lean_dir / mod).write_text("", encoding="utf-8")
    z3_dir = tmp_path / "formal/z3"
    z3_dir.mkdir(parents=True)
    for pf in run_distributed_proofs.REQUIRED_Z3_PROOFS:
        (z3_dir / pf).write_text("", encoding="utf-8")
    manifest = tmp_path / "ci/cpu_unit_tests.json"
    monkeypatch.setattr(run_distributed_proofs, "REPO_ROOT", tmp_path)

    # Non-string / empty entry raises ValueError eagerly
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / "tests" / name).write_text("", encoding="utf-8")
    for bad_entry in (123, "", "   ", None):
        manifest.write_text(
            json.dumps({"tests": ["tests/a.py", "tests/b.py", "tests/c.py", bad_entry]}),
            encoding="utf-8",
        )
        try:
            run_distributed_proofs.discover_work_items()
            raise AssertionError(f"Expected ValueError for invalid manifest entry {bad_entry!r}")
        except ValueError as exc:
            assert "invalid entr" in str(exc)

    # Missing file entry raises FileNotFoundError eagerly
    manifest.write_text(
        json.dumps({"tests": ["tests/a.py", "tests/b.py", "tests/c.py", "tests/missing.py"]}),
        encoding="utf-8",
    )
    try:
        run_distributed_proofs.discover_work_items()
        raise AssertionError("Expected FileNotFoundError for missing manifest test file")
    except FileNotFoundError as exc:
        assert "tests/missing.py" in str(exc)

    # All 4 existing files succeed
    (tmp_path / "tests" / "d.py").write_text("", encoding="utf-8")
    manifest.write_text(
        json.dumps({"tests": ["tests/a.py", "tests/b.py", "tests/c.py", "tests/d.py"]}),
        encoding="utf-8",
    )
    items = run_distributed_proofs.discover_work_items()
    assert len([i for i in items if i["id"].startswith("pytest_cpu_shard_")]) == 4


def test_ci_bypass_human_review_default_off_and_tailscale_fallback(monkeypatch) -> None:
    # 1. Default CI_BYPASS_HUMAN_REVIEW in .gitlab-ci.yml must be "0" (mandatory human review ON).
    gitlab_yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert 'CI_BYPASS_HUMAN_REVIEW: "0"' in gitlab_yml
    assert 'CI_BYPASS_HUMAN_REVIEW: "1"' not in gitlab_yml

    # 2. Tailscale peer online fallback discovers all 4 online fleet hosts and excludes offline peers.
    cfg = run_distributed_proofs.load_fleet_config(REPO_ROOT / "ci/fleet_config.json")
    monkeypatch.setattr(run_distributed_proofs.shutil, "which", lambda name: "/usr/bin/tailscale" if name == "tailscale" else None)

    def _make_ts_mock(macbook_online: bool):
        payload = {
            "Self": {"Online": True, "TailscaleIPs": ["100.64.0.11", "fd7a::1"]},
            "Peer": {
                "p1": {"Online": True, "TailscaleIPs": ["100.64.0.12"]},
                "p2": {"Online": True, "TailscaleIPs": ["100.64.0.13"]},
                "p3": {"Online": macbook_online, "TailscaleIPs": ["100.64.0.14"]},
                "p_unrelated": {"Online": True, "TailscaleIPs": ["100.64.0.99"]},
            },
        }

        class _FakeProc:
            returncode = 0
            stdout = json.dumps(payload)
            stderr = ""

        return lambda cmd, *args, **kwargs: _FakeProc()

    monkeypatch.setattr(run_distributed_proofs.subprocess, "run", _make_ts_mock(True))
    tags_all = run_distributed_proofs.query_online_runner_tags_via_tailscale(cfg)
    assert {"mac-studio", "proxmox", "kyle-desktop", "macbook"}.issubset(tags_all)

    monkeypatch.setattr(run_distributed_proofs.subprocess, "run", _make_ts_mock(False))
    tags_three = run_distributed_proofs.query_online_runner_tags_via_tailscale(cfg)
    assert {"mac-studio", "proxmox", "kyle-desktop"}.issubset(tags_three)
    assert "macbook" not in tags_three


def test_provision_script_defaults_to_non_admin_project_scoped_tokens() -> None:
    script_path = REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh"
    src = script_path.read_text(encoding="utf-8")
    assert "DANGER_BOOTSTRAP_ROOT=0" in src
    assert "--danger-bootstrap-root" in src
    assert "omlx-ci-temp-bootstrap" in src
    assert "revoke_temp_bootstrap_root" in src
    assert "trap cleanup EXIT" in src
    assert "omlx-ci-local-maintainer" in src
    assert "omlx-ci-api-reporter" in src
    assert '20, ["api"], 180' in src
    assert '["read_api"]' not in src
    assert 'chmod 600 "${TMP_JSON}"' in src
    assert "ResourceAccessTokens::CreateService" in src
    assert '"access_level": 40' in src or ", 40, " in src
    assert '"access_level": 20' in src or ", 20, " in src
    assert 'upsert_ci_var(api, proj_id, "GITLAB_API_TOKEN", reporter_pat, protected=True, masked=True)' in src
    assert 'protected=False' not in src
    assert 'non_admin_project_scoped_maintainer_40_and_protected_masked_reporter_20' in src
    assert 'upsert_ci_var(api, proj_id, "CI_BYPASS_HUMAN_REVIEW", "0", protected=True, masked=False)' in src
    assert "omlx-ci-fleet-pat" not in src
    # Verify syntax with bash -n
    proc = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"


def test_security_and_fail_closed_invariants(monkeypatch, tmp_path: Path) -> None:
    # 1. AGENTS.md human-review policy matches .gitlab-ci.yml CI_BYPASS_HUMAN_REVIEW="0"
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "Current mode (`CI_BYPASS_HUMAN_REVIEW=0`)" in agents_md
    assert "Current mode (`CI_BYPASS_HUMAN_REVIEW=1`)" not in agents_md

    # 2. provision_gitlab_project_and_runners.sh: strict PROJECT_PATH validation, no Ruby interpolation,
    #    atomic create-before-revoke in both Ruby and Python paths
    prov = (REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh").read_text(encoding="utf-8")
    assert '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$' in prov
    assert 'proj_path = "${PROJECT_PATH}"' not in prov
    assert 'OMLX_PROJECT_PATH_B64' in prov
    assert "Base64.strict_decode64" in prov
    rot_rb = prov[prov.index("def rotate_project_token") : prov.index("maint_tok = rotate_project_token")]
    assert rot_rb.index("ResourceAccessTokens::CreateService.new") < rot_rb.index("find_each(&:revoke!)")
    rot_py = prov[prov.index("def rotate_project_access_token_api") : prov.index("proj_enc =")]
    assert rot_py.index('api_fn(\n        "POST"') < rot_py.index('api_fn("DELETE"')

    # 3. Full-file Lean comment stripping prevents cross-hunk `/-` bypass
    lean_dir = tmp_path / "formal/lean/V41Formal"
    lean_dir.mkdir(parents=True)
    lean_file = lean_dir / "CrossHunk.lean"
    lean_file.write_text(
        "theorem ok_t : 1 = 1 := rfl\n"
        "/- unclosed comment in hunk 1\n"
        "ignored line -/\n"
        "theorem bad_t : 1 = 2 := by sorry\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(agent_mr_review, "REPO_ROOT", tmp_path)
    cross_res = agent_mr_review.deterministic_review(
        ["formal/lean/V41Formal/CrossHunk.lean"],
        "diff --git a/formal/lean/V41Formal/CrossHunk.lean b/formal/lean/V41Formal/CrossHunk.lean\n"
        "+/- unclosed comment in hunk 1\n"
        "@@ -10,0 +11,1 @@\n"
        "+theorem bad_t : 1 = 2 := by sorry\n",
    )
    assert cross_res["ok"] is False
    assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" and "(file)" in f["detail"] for f in cross_res["findings"])

    # Also catch axiom injection in full file
    lean_axiom = lean_dir / "Ax.lean"
    lean_axiom.write_text("axiom cheat : False\n", encoding="utf-8")
    ax_res = agent_mr_review.deterministic_review(["formal/lean/V41Formal/Ax.lean"], "")
    assert ax_res["ok"] is False
    assert any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in ax_res["findings"])

    # 4. gate1_unit_compile.py: include_objcxx=bool(args.require_objcxx), require_cpp20 empty fails,
    #    load_cpu_unit_tests rejects duplicates and escaping paths
    g1_src = (REPO_ROOT / "ci/gate1_unit_compile.py").read_text(encoding="utf-8")
    assert "include_objcxx=bool(args.require_objcxx)" in g1_src
    assert 'include_objcxx=(sys.platform == "darwin" or args.require_objcxx)' not in g1_src
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", tmp_path)
    native_empty = tmp_path / "omlx/native/deepseek_v41_metal41"
    native_empty.mkdir(parents=True)
    monkeypatch.setattr(gate1_unit_compile.shutil, "which", lambda n: "/usr/bin/clang++" if n == "clang++" else None)
    empty_cpp_res = gate1_unit_compile.check_cpp20_syntax(require_cpp20=True)
    assert empty_cpp_res["ok"] is False
    assert any("no .cpp C++20 files" in e for e in empty_cpp_res["errors"])

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/t1.py").write_text("", encoding="utf-8")
    dup_m = tmp_path / "dup.json"
    dup_m.write_text(json.dumps({"tests": ["tests/t1.py", "tests/t1.py"]}), encoding="utf-8")
    _, dup_errs = gate1_unit_compile.load_cpu_unit_tests(dup_m)
    assert dup_errs and "duplicate" in dup_errs[0]
    esc_m = tmp_path / "esc.json"
    esc_m.write_text(json.dumps({"tests": ["../outside.py"]}), encoding="utf-8")
    _, esc_errs = gate1_unit_compile.load_cpu_unit_tests(esc_m)
    assert esc_errs and "escapes repo root" in esc_errs[0]

    # 5. _extract_verdict_json handles braces-in-prose; malformed findings fails closed;
    #    _shard_diff_text strictly respects max_chars even when header >= max_chars
    prose_out = (
        "Checking code {foo: bar} and {broken json\n"
        '{"approved": true, "summary": "ok", "findings": null}\n'
        "trailing note {not json}\n"
    )
    parsed_v = agent_mr_review._extract_verdict_json(prose_out)
    assert parsed_v == {"approved": True, "summary": "ok", "findings": None}

    bad_findings_agent = tmp_path / "bad_findings.py"
    bad_findings_agent.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'approved': True, 'summary': 'ok', 'findings': 'oops_string'}))\n",
        encoding="utf-8",
    )
    bad_findings_agent.chmod(0o755)
    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", f"{sys.executable} {bad_findings_agent}")
    bf_res = agent_mr_review.run_headless_agent_review(["a.py"], "+x = 1\n", require_agent=True)
    assert bf_res["executed"] is True and bf_res["ok"] is False
    assert "malformed non-list findings" in bf_res["reason"]

    # Null findings treated as empty list cleanly
    null_findings_agent = tmp_path / "null_findings.py"
    null_findings_agent.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        "assert 'All MR changed test files' in prompt\n"
        "assert 'All MR changed proof files' in prompt\n"
        "print(json.dumps({'approved': True, 'summary': 'ok', 'findings': None}))\n",
        encoding="utf-8",
    )
    null_findings_agent.chmod(0o755)
    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", f"{sys.executable} {null_findings_agent}")
    nf_res = agent_mr_review.run_headless_agent_review(
        ["omlx/a.py", "tests/t.py", "formal/lean/V41Formal/X.lean"], "+x = 1\n", require_agent=True
    )
    assert nf_res["ok"] is True and nf_res["findings"] == []

    # Oversized header edge case in _shard_diff_text
    long_hdr_diff = "diff --git a/very/long/path/name.py b/very/long/path/name.py\n+line1 = 1\n+line2 = 2\n"
    shrunk = agent_mr_review._shard_diff_text(long_hdr_diff, max_chars=25)
    assert all(len(c) <= 25 for c in shrunk)
    assert "".join(shrunk) == long_hdr_diff

    # 6. _gate_ok rejects dry_run/self_test, executed=False, and entry ok=False;
    #    build_markdown_report handles partial dicts without KeyError
    assert generate_merge_report._gate_ok({"overall_ok": True, "mode": "dry_run"}, reject_non_live_modes=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "mode": "self_test"}, reject_non_live_modes=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "mode": "live"}, reject_non_live_modes=True) is True
    assert generate_merge_report._gate_ok({"overall_ok": True, "agent_review": {"executed": False}}, require_agent_executed=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "agent_review": {"executed": True}}, require_agent_executed=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "agent_review": {"executed": True, "ok": False}}, require_agent_executed=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "agent_review": {"executed": True, "ok": 1}}, require_agent_executed=True) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "agent_review": {"executed": True, "ok": True}}, require_agent_executed=True) is True
    assert generate_merge_report._gate_ok({"overall_ok": True, "suites": [{"suite": "s", "ok": False}]}) is False
    assert generate_merge_report._gate_ok({"overall_ok": True, "file_mutations": [{"file": "f", "ok": False}]}) is False
    partial_md = generate_merge_report.build_markdown_report(
        {"overall_ok": True},
        {"overall_ok": True},
        {"overall_ok": True},
        {"overall_ok": True},
        {"overall_ok": True},
        {"forward_kl_max_nats": {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}, "reverse_kl_max_nats": {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}},
    )
    assert "BLOCKED — CI GATE FAILURE" in partial_md

    # 7. gate2_bench_kld.py --self-test passes individual percentile/argmax boundary checks
    g2_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "ci/gate2_bench_kld.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert g2_proc.returncode == 0, g2_proc.stderr
    assert "self-test PASS" in g2_proc.stdout

    # 8. Tailscale fallback handles non-dict JSON root safely
    monkeypatch.setattr(run_distributed_proofs.shutil, "which", lambda n: "/usr/bin/tailscale" if n == "tailscale" else None)

    class _ListProc:
        returncode = 0
        stdout = "[1, 2, 3]"
        stderr = ""

    monkeypatch.setattr(run_distributed_proofs.subprocess, "run", lambda *a, **kw: _ListProc())
    assert run_distributed_proofs.query_online_runner_tags_via_tailscale({"nodes": []}) == set()


def test_gate2_asymmetric_forward_reverse_kl_thresholds() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    tight = {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    loose = {"p50": 0.004, "p90": 0.010, "p99": 0.04, "p99_9": 0.08}
    baseline = {
        "status": "locked",
        "decode_ms": {c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
    }
    # Both asymmetry directions must pass run_self_test so reading the wrong dict
    # in either direction is caught immediately.
    asym_fwd_tight = {
        **thresholds,
        "forward_kl_max_nats": dict(tight),
        "reverse_kl_max_nats": dict(loose),
    }
    asym_rev_tight = {
        **thresholds,
        "forward_kl_max_nats": dict(loose),
        "reverse_kl_max_nats": dict(tight),
    }
    assert gate2_bench_kld.run_self_test(asym_fwd_tight, baseline) == 0
    assert gate2_bench_kld.run_self_test(asym_rev_tight, baseline) == 0

    # Verify evaluate_against_gates enforces all 4 percentiles independently in both directions.
    base_good_kld = {
        "tokens_evaluated": 2000,
        "forward_kl_nats": {"p50": 0.0005, "p90": 0.004, "p99": 0.015, "p99_9": 0.04},
        "reverse_kl_nats": {"p50": 0.0005, "p90": 0.004, "p99": 0.015, "p99_9": 0.04},
        "argmax_match_pct": 99.5,
    }
    for pct in gate2_bench_kld.PERCENTILES:
        mid = (tight[pct] + loose[pct]) / 2.0

        # Tight forward, loose reverse: reverse at midpoint passes; forward at midpoint fails.
        ok_rev_mid = {
            **base_good_kld,
            "reverse_kl_nats": {**base_good_kld["reverse_kl_nats"], pct: mid},
        }
        res_ok_r = gate2_bench_kld.evaluate_against_gates(
            {"decode_ms": dict(baseline["decode_ms"]), "prefill_tok_s": dict(baseline["prefill_tok_s"]), "kld": ok_rev_mid},
            baseline,
            asym_fwd_tight,
        )
        assert res_ok_r["overall_ok"] is True, (pct, res_ok_r["failures"])

        bad_fwd_mid = {
            **base_good_kld,
            "forward_kl_nats": {**base_good_kld["forward_kl_nats"], pct: mid},
        }
        res_bad_f = gate2_bench_kld.evaluate_against_gates(
            {"decode_ms": dict(baseline["decode_ms"]), "prefill_tok_s": dict(baseline["prefill_tok_s"]), "kld": bad_fwd_mid},
            baseline,
            asym_fwd_tight,
        )
        assert res_bad_f["overall_ok"] is False and len(res_bad_f["failures"]) == 1
        assert f"forward_kl {pct}" in res_bad_f["failures"][0]

        # Tight reverse, loose forward: forward at midpoint passes; reverse at midpoint fails.
        res_ok_f = gate2_bench_kld.evaluate_against_gates(
            {"decode_ms": dict(baseline["decode_ms"]), "prefill_tok_s": dict(baseline["prefill_tok_s"]), "kld": bad_fwd_mid},
            baseline,
            asym_rev_tight,
        )
        assert res_ok_f["overall_ok"] is True, (pct, res_ok_f["failures"])

        res_bad_r = gate2_bench_kld.evaluate_against_gates(
            {"decode_ms": dict(baseline["decode_ms"]), "prefill_tok_s": dict(baseline["prefill_tok_s"]), "kld": ok_rev_mid},
            baseline,
            asym_rev_tight,
        )
        assert res_bad_r["overall_ok"] is False and len(res_bad_r["failures"]) == 1
        assert f"reverse_kl {pct}" in res_bad_r["failures"][0]


def test_strict_verdicts_lean_escapes_and_build_ext_fail_closed(monkeypatch, tmp_path: Path) -> None:
    # 1. agent_mr_review: approved must be strictly True (not "false" or 1)
    for bad_approved in ("false", 1, "true", None):
        ag = tmp_path / f"ag_{type(bad_approved).__name__}_{bad_approved}.py"
        ag.write_text(
            f"#!{sys.executable}\n"
            "import json\n"
            f"print(json.dumps({{'approved': {bad_approved!r}, 'summary': 's', 'findings': []}}))\n",
            encoding="utf-8",
        )
        ag.chmod(0o755)
        monkeypatch.setenv("CI_REVIEW_AGENT_CMD", f"{sys.executable} {ag}")
        res_ag = agent_mr_review.run_headless_agent_review(["a.py"], "+x=1\n", require_agent=True)
        assert res_ag["executed"] is True and res_ag["ok"] is False, (bad_approved, res_ag)

    # 1b. Lean interpolated string s!"...{sorry}...", sorryAx, native_decide, unsafe, path escape
    lean_dir = tmp_path / "formal/lean/V41Formal"
    lean_dir.mkdir(parents=True)
    monkeypatch.setattr(agent_mr_review, "REPO_ROOT", tmp_path)
    for name, body in (
        ("Interp.lean", 'def f := s!"val={sorry}"\n'),
        ("SorryAx.lean", "theorem t := sorryAx\n"),
        ("NativeDec.lean", "theorem t : 1 = 1 := by native_decide\n"),
        ("Unsafe.lean", "unsafe def g := 0\n"),
    ):
        (lean_dir / name).write_text(body, encoding="utf-8")
        r_l = agent_mr_review.deterministic_review([f"formal/lean/V41Formal/{name}"], "")
        assert r_l["ok"] is False and any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in r_l["findings"]), (name, r_l)
    r_esc = agent_mr_review.deterministic_review(["formal/lean/../../../outside.lean"], "")
    assert r_esc["ok"] is False and any(f["rule"] == "PATH_ESCAPE" for f in r_esc["findings"])

    # 2. generate_merge_report._gate_ok uses strict `is True` everywhere
    gok = generate_merge_report._gate_ok
    assert gok({"overall_ok": 1}) is False
    assert gok({"overall_ok": "true"}) is False
    assert gok({"overall_ok": True, "checks": {"a": {"ok": 1}}}) is False
    assert gok({"overall_ok": True, "suites": [{"suite": "s"}]}) is False
    assert gok({"overall_ok": True, "suites": [{"suite": "s", "caught": 1}]}) is False
    assert gok({"overall_ok": True, "file_mutations": [{"file": "f", "ok": "true"}]}) is False
    assert gok({"overall_ok": True, "suites": [{"suite": "s", "caught": True}]}) is True

    # 3. run_distributed_proofs fails closed on missing formal/lean dir and --online-hosts matching 0
    monkeypatch.setattr(run_distributed_proofs, "REPO_ROOT", tmp_path / "empty_repo")
    (tmp_path / "empty_repo").mkdir()
    try:
        run_distributed_proofs.discover_work_items()
        raise AssertionError("Expected FileNotFoundError when formal/lean is missing")
    except FileNotFoundError as exc:
        assert "Lean 4 proof directory missing" in str(exc)

    bad_host_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ci/run_distributed_proofs.py"),
            "--online-hosts",
            "nonexistent-host-xyz",
            "--out-yaml",
            str(tmp_path / "bad.yml"),
            "--out-summary",
            str(tmp_path / "bad.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_host_proc.returncode != 0
    assert "matched 0 configured fleet runners" in bad_host_proc.stderr

    # 4. provision_gitlab_project_and_runners.sh checks DELETE status and returns 1 on revoke failure
    prov = (REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh").read_text(encoding="utf-8")
    assert "if st_d not in (200, 204):" in prov
    assert "return 1" in prov

    # 5. gate1_unit_compile.py --build-ext failure marks overall_ok=False in report JSON
    fake_ext_repo = tmp_path / "ext_repo"
    rt = fake_ext_repo / "omlx/native/deepseek_v41_metal41/runtime"
    rt.mkdir(parents=True)
    (rt / "build_ext.py").write_text("import sys; sys.exit(7)\n", encoding="utf-8")
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", fake_ext_repo)
    ext_fail = gate1_unit_compile.run_build_ext(sys.executable)
    assert ext_fail["ok"] is False and ext_fail["exit_code"] == 7
    out_g1 = tmp_path / "g1_ext_fail.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate1_unit_compile.py",
            "--skip-metal",
            "--skip-pytest",
            "--build-ext",
            "--ext-python",
            sys.executable,
            "--out",
            str(out_g1),
        ],
    )
    rc_g1 = gate1_unit_compile.main()
    assert rc_g1 == 1
    rep_g1 = json.loads(out_g1.read_text(encoding="utf-8"))
    assert rep_g1["overall_ok"] is False
    assert rep_g1["build_ext"]["ok"] is False

    # 6. Defense-in-depth type, numeric, and import checks:
    # (a) _check_not_skipped uses strict `is False`
    assert generate_merge_report._check_not_skipped({"c": {"skipped": 0, "ok": True}}, "c") is False
    assert generate_merge_report._check_not_skipped({"c": {"skipped": False, "ok": True}}, "c") is True
    # (b) evaluate_against_gates rejects bool / NaN / Inf in decode_ms, prefill_tok_s, tokens_evaluated
    g2_th = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g2_base = {
        "status": "locked",
        "decode_ms": {c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1000.0, "long_ctx": 900.0},
    }
    g2_good_kld = gate2_bench_kld.compute_kld_summary([1e-5] * 2000, [1e-5] * 2000, [True] * 2000)
    r_bad_toks = gate2_bench_kld.evaluate_against_gates(
        {"decode_ms": dict(g2_base["decode_ms"]), "prefill_tok_s": dict(g2_base["prefill_tok_s"]), "kld": {**g2_good_kld, "tokens_evaluated": True}},
        g2_base,
        g2_th,
    )
    assert r_bad_toks["overall_ok"] is False and any("invalid KLD tokens_evaluated" in f for f in r_bad_toks["failures"])
    r_bad_dec = gate2_bench_kld.evaluate_against_gates(
        {"decode_ms": {**g2_base["decode_ms"], "moe": float("nan")}, "prefill_tok_s": dict(g2_base["prefill_tok_s"]), "kld": g2_good_kld},
        g2_base,
        g2_th,
    )
    assert r_bad_dec["overall_ok"] is False and any("non-finite/invalid decode_ms.moe" in f for f in r_bad_dec["failures"])
    r_bad_pre = gate2_bench_kld.evaluate_against_gates(
        {"decode_ms": dict(g2_base["decode_ms"]), "prefill_tok_s": {**g2_base["prefill_tok_s"], "m4096": True}, "kld": g2_good_kld},
        g2_base,
        g2_th,
    )
    assert r_bad_pre["overall_ok"] is False and any("non-finite/invalid prefill_tok_s.m4096" in f for f in r_bad_pre["failures"])
    # (c) ci.run_distributed_proofs imports cleanly from repo root without ci/ on sys.path
    imp_proc = subprocess.run(
        [sys.executable, "-c", "import ci.run_distributed_proofs as m; assert hasattr(m, 'discover_work_items')"],
        cwd=REPO_ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert imp_proc.returncode == 0, imp_proc.stderr
    # (d) run_build_ext catches OSError for missing --ext-python and returns ok=False
    ext_missing = gate1_unit_compile.run_build_ext("/nonexistent/omlx_missing_python_xyz")
    assert ext_missing["ok"] is False and any("failed executing" in e for e in ext_missing["errors"])


def test_bootstrap_revocation_build_ext_gate_and_lean_interpolated_strings(monkeypatch, tmp_path: Path) -> None:
    # 1. revoke_temp_bootstrap_root parses qm guest exec JSON exitcode & TEMP_BOOTSTRAP_REVOKED=1
    script_path = REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh"
    script_src = script_path.read_text(encoding="utf-8")
    func_start = script_src.index("revoke_temp_bootstrap_root() {")
    func_end = script_src.index("\ncleanup()")
    func_body = script_src[func_start:func_end]

    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir()
    mock_ssh = bin_dir / "ssh"
    harness = (
        "set -Eeuo pipefail\n"
        "DANGER_BOOTSTRAP_ROOT=1\nBOOTSTRAP_REVOKED=0\n"
        "PROXMOX_PORT=2255\nPROXMOX_SSH=mock\nVMID=130\n"
        + func_body
        + "\nrevoke_temp_bootstrap_root\n"
    )
    env_mock = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}

    neg_cases = [
        ("ssh_fail", '#!/bin/sh\nexit 255\n', "ssh failed"),
        ("malformed_json", '#!/bin/sh\nprintf \'%s\\n\' \'not-json{\'\n', "invalid JSON"),
        ("non_dict_json", '#!/bin/sh\nprintf \'%s\\n\' \'[0]\'\n', "not an object"),
        ("bool_exitcode", '#!/bin/sh\nprintf \'%s\\n\' \'{"exitcode": false, "out-data": "TEMP_BOOTSTRAP_REVOKED=1\\n"}\'\n', "exited False"),
        ("nonzero_exitcode", '#!/bin/sh\nprintf \'%s\\n\' \'{"exitcode": 1, "out-data": "TEMP_BOOTSTRAP_REVOKED=1\\n"}\'\n', "exited 1"),
        ("missing_marker", '#!/bin/sh\nprintf \'%s\\n\' \'{"exitcode": 0, "out-data": "nothing"}\'\n', "missing TEMP_BOOTSTRAP_REVOKED=1"),
    ]
    for label, mock_body, expected_stderr in neg_cases:
        mock_ssh.write_text(mock_body, encoding="utf-8")
        mock_ssh.chmod(0o755)
        proc = subprocess.run(["bash", "-c", harness], env=env_mock, capture_output=True, text=True, check=False)
        assert proc.returncode == 1, f"{label}: expected rc=1, got {proc.returncode}"
        assert expected_stderr in proc.stderr, f"{label}: expected {expected_stderr!r} in stderr {proc.stderr!r}"

    # Positive case: ssh exits 0, integer exitcode == 0, marker present -> rc == 0
    mock_ssh.write_text('#!/bin/sh\nprintf \'%s\\n\' \'{"exitcode": 0, "out-data": "TEMP_BOOTSTRAP_REVOKED=1\\n"}\'\n', encoding="utf-8")
    p_ok = subprocess.run(["bash", "-c", harness], env=env_mock, capture_output=True, text=True, check=False)
    assert p_ok.returncode == 0, p_ok.stderr

    # --help prints full comment header including --danger-bootstrap-root and tail usage lines
    p_help = subprocess.run(["bash", str(script_path), "--help"], capture_output=True, text=True, check=False)
    assert p_help.returncode == 0
    assert "--danger-bootstrap-root" in p_help.stdout
    assert "Run from mac-studio" in p_help.stdout

    # 2. Gate 6 production callers (_gates_1_to_5_ok & build_markdown_report) enforce build_ext on g1_native
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True, "skipped": False},
        "py_compile": {"ok": True, "skipped": False, "files_compiled": 1},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": [], "decode_diffs": {}, "prefill_diffs": {}}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": []}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.8, "online_nodes": []}
    base_nat = {
        "overall_ok": True,
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18},
    }
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g1b_cov_ok = {
        "overall_ok": True,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "pass"},
        "failures": [],
    }
    for label, bad_nat in (
        ("missing_build_ext", dict(base_nat)),
        ("skipped_build_ext", {**base_nat, "build_ext": {"ok": True, "skipped": True}}),
        ("failed_build_ext", {**base_nat, "build_ext": {"ok": False, "skipped": False}}),
    ):
        assert generate_merge_report._gates_1_to_5_ok(g1, bad_nat, g2, g3, g4, g5, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=g1b_cov_ok) is False, label
        md_bad = generate_merge_report.build_markdown_report(
            g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=bad_nat, g1b_cov=g1b_cov_ok
        )
        assert "BLOCKED — CI GATE FAILURE" in md_bad, label
        assert "1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `MISSING/FAIL`" in md_bad, label

    good_nat = {**base_nat, "build_ext": {"ok": True, "skipped": False}}
    assert generate_merge_report._gates_1_to_5_ok(g1, good_nat, g2, g3, g4, g5, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=g1b_cov_ok) is True
    md_good = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=good_nat, g1b_cov=g1b_cov_ok
    )
    assert "READY FOR HUMAN REVIEW & MERGE APPROVAL" in md_good
    assert "1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `PASS`" in md_good

    # 3. Lean interpolated strings s!"...", f!"...", m!"..." vs identifier-suffix non-interpolated foo_s!"..."
    assert agent_mr_review._strip_lean_comments(['s!"a {b /- c -/}" -- d']) == ['s!"a {b }" ']
    assert agent_mr_review._strip_lean_comments(['f!"a {b /- c -/}" -- d']) == ['f!"a {b }" ']
    assert agent_mr_review._strip_lean_comments(['m!"a {b /- c -/}" -- d']) == ['m!"a {b }" ']
    assert agent_mr_review._strip_lean_comments(['foo_s!"a {b /- c -/}" -- d']) == ['foo_s!"a {b /- c -/}" ']

    lean_dir = tmp_path / "formal/lean/V41Formal"
    lean_dir.mkdir(parents=True)
    monkeypatch.setattr(agent_mr_review, "REPO_ROOT", tmp_path)
    for name, body in (
        ("SInterp.lean", 'def s := s!"x={sorry}"\n'),
        ("FInterp.lean", 'def f := f!"x={sorry}"\n'),
        ("MInterp.lean", 'def m := m!"y={admit}"\n'),
    ):
        (lean_dir / name).write_text(body, encoding="utf-8")
        r_l = agent_mr_review.deterministic_review([f"formal/lean/V41Formal/{name}"], "")
        assert r_l["ok"] is False and any(f["rule"] == "LEAN_SORRY_OR_ADMIT" for f in r_l["findings"]), (name, r_l)


def test_lint_hygiene_manifest_types_mutation_and_gate2_validation(monkeypatch, tmp_path: Path) -> None:
    # 1. Zero lint/type suppression comments across ci/*.py and this test file
    forbidden_markers = ("# no" + "qa", "# type: " + "ignore")
    scanned = sorted((REPO_ROOT / "ci").glob("*.py")) + [Path(__file__).resolve()]
    hits = [
        f"{p.name}:{ln_no}"
        for p in scanned
        for ln_no, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1)
        if any(m in ln for m in forbidden_markers)
    ]
    assert hits == []

    # 2. Typed manifest exceptions (zero error-message substring dispatch)
    with pytest.raises(gate1_unit_compile.ManifestNotFoundError):
        gate1_unit_compile.load_cpu_unit_tests(tmp_path / "missing.json", repo_root=tmp_path, raise_on_error=True)
    m_missing_test = tmp_path / "m_miss.json"
    m_missing_test.write_text(json.dumps({"tests": ["tests/does_not_exist.py"]}), encoding="utf-8")
    with pytest.raises(gate1_unit_compile.ManifestTestMissingError):
        gate1_unit_compile.load_cpu_unit_tests(m_missing_test, repo_root=tmp_path, raise_on_error=True)
    m_dup = tmp_path / "m_dup.json"
    t_real = tmp_path / "tests"
    t_real.mkdir()
    (t_real / "t1.py").write_text("", encoding="utf-8")
    m_dup.write_text(json.dumps({"tests": ["tests/t1.py", "tests/t1.py"]}), encoding="utf-8")
    with pytest.raises(gate1_unit_compile.ManifestValidationError):
        gate1_unit_compile.load_cpu_unit_tests(m_dup, repo_root=tmp_path, raise_on_error=True)

    # 3. Tailscale fallback requires Self.Online is True (missing/False excluded)
    cfg = {"nodes": [{"name": "mac-studio", "tailscale_ip": "100.64.0.1", "tags": ["mac-studio", "agx3"]}]}
    monkeypatch.setattr(run_distributed_proofs.shutil, "which", lambda _name: "/usr/bin/tailscale")
    for self_obj, expected in (
        ({"TailscaleIPs": ["100.64.0.1"]}, set()),
        ({"Online": False, "TailscaleIPs": ["100.64.0.1"]}, set()),
        ({"Online": True, "TailscaleIPs": ["100.64.0.1"]}, {"mac-studio", "agx3"}),
    ):
        with monkeypatch.context() as m:
            m.setattr(
                run_distributed_proofs.subprocess,
                "run",
                lambda *_a, _s=self_obj, **_kw: subprocess.CompletedProcess(
                    ["tailscale"], 0, stdout=json.dumps({"Self": _s, "Peer": {}}), stderr=""
                ),
            )
            assert run_distributed_proofs.query_online_runner_tags_via_tailscale(cfg) == expected

    # 4. verify_proof_mutations: _run_one includes tail when caught=False
    bad_test_dir = tmp_path / "tests"
    bad_test = bad_test_dir / "test_escape_tail.py"
    bad_test.write_text("def test_noop():\n    assert 1 == 1\n", encoding="utf-8")
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_proof_mutations, "_resolve_pytest_cmd", lambda: [sys.executable, "-m", "pytest"])
    run_calls = {"n": 0}

    def _fake_mut_run(cmd, *args, **kwargs):
        run_calls["n"] += 1
        if run_calls["n"] == 1:
            return subprocess.CompletedProcess(cmd, 0, stdout="1 passed", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ESCAPED_SENTINEL_OUTPUT\n1 passed", stderr="")

    with monkeypatch.context() as m:
        m.setattr(verify_proof_mutations.subprocess, "run", _fake_mut_run)
        mut_res = verify_proof_mutations.mutate_python_test("tests/test_escape_tail.py")
    assert len(mut_res) == 1
    assert mut_res[0]["caught"] is False
    assert "ESCAPED_SENTINEL_OUTPUT" in mut_res[0]["tail"]

    # 5. verify_proof_mutations: mutate_lean_file regex does not span across := or theorem header
    lean_root = tmp_path / "formal/lean/V41Formal"
    lean_root.mkdir(parents=True)
    lean_file = lean_root / "Multi.lean"
    lean_file.write_text(
        "theorem t1 (a : Nat) : a = a := by rfl\n"
        "theorem t2 (a b : Nat) (h : a ≤ b) : a < b + 1 := by omega\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_proof_mutations.shutil, "which", lambda name: "/usr/bin/lake" if name == "lake" else None)
    captured_mutated: list[str] = []

    def _capture_lean_run(cmd, cwd=None, **_kw):
        captured_mutated.append((Path(cwd) / "V41Formal/Multi.lean").read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 1, stdout="error: failed", stderr="")

    with monkeypatch.context() as m:
        m.setattr(verify_proof_mutations.subprocess, "run", _capture_lean_run)
        lean_res = verify_proof_mutations.mutate_lean_file(lean_file, tmp_path / "formal/lean")
    assert len(lean_res) == 1 and lean_res[0]["caught"] is True
    assert "theorem t1 (a : Nat) : a = a := by rfl\n" in captured_mutated[0]
    assert "a > b + 1 := by omega" in captured_mutated[0]

    # 6. verify_proof_mutations: inline # comment operator token is NOT mutated
    commented_src = (
        "def test_c():\n"
        "    assert (a  # == is not\n"
        "        == b)\n"
    )
    c_muts = verify_proof_mutations._collect_assert_mutations(commented_src, ast.parse(commented_src), None)
    assert len(c_muts) == 1
    assert "# == is not" in c_muts[0][1]
    assert "        != b)" in c_muts[0][1]

    # 7. _locate_nanobind_includes prefers ext_python, then OMLX_VENV_PYTHON
    fake_ext_py = tmp_path / "ext_py"
    fake_env_py = tmp_path / "env_py"
    fake_ext_py.write_text("", encoding="utf-8")
    fake_env_py.write_text("", encoding="utf-8")
    probed: list[str] = []

    def _fake_nb_run(cmd, **_kw):
        probed.append(cmd[0])
        if cmd[0] == str(fake_ext_py):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        if cmd[0] == str(fake_env_py):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(["/inc/py", "/inc/nb"]), stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setenv("OMLX_VENV_PYTHON", str(fake_env_py))
    with monkeypatch.context() as m:
        m.setattr(gate1_unit_compile.subprocess, "run", _fake_nb_run)
        flags, err = gate1_unit_compile._locate_nanobind_includes(ext_python=str(fake_ext_py))
    assert err is None and flags == ["-I/inc/py", "-I/inc/nb"]
    assert probed[:2] == [str(fake_ext_py), str(fake_env_py)]

    # 8. gate2_bench_kld rejects negative KLD and out-of-range argmax_match_pct
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    baseline = json.loads((REPO_ROOT / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    neg_kld = json.loads(json.dumps(baseline))
    neg_kld["kld"]["forward_kl_nats"]["p50"] = -1e-4
    r_neg = gate2_bench_kld.evaluate_against_gates(neg_kld, baseline, thresholds)
    assert r_neg["overall_ok"] is False and any("negative forward_kl_nats.p50" in f for f in r_neg["failures"])
    for bad_am in (-0.1, 100.1):
        bad_cand = json.loads(json.dumps(baseline))
        bad_cand["kld"]["argmax_match_pct"] = bad_am
        r_am = gate2_bench_kld.evaluate_against_gates(bad_cand, baseline, thresholds)
        assert r_am["overall_ok"] is False and any("out-of-range kld.argmax_match_pct" in f for f in r_am["failures"])

    # 9. provision_gitlab_project_and_runners.sh rejects . / .. PROJECT_PATH and paginates DELETE
    script_path = REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh"
    for bad_pp in ("./omlx", "../omlx", "dsp41/.", "dsp41/.."):
        proc = subprocess.run(
            ["bash", str(script_path)],
            env={**os.environ, "GITLAB_PROJECT_PATH": bad_pp},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2 and "forbidden" in proc.stderr, (bad_pp, proc.returncode, proc.stderr)
    prov_src = script_path.read_text(encoding="utf-8")
    assert "for page in range(1, 21):" in prov_src
    assert "page={page}" in prov_src
    # Execute the real rotate_project_access_token_api() across 2 pages (100 items on page 1, old token on page 2)
    fn_start = prov_src.index("def rotate_project_access_token_api(")
    fn_end = prov_src.index("\n\nproj_enc = ", fn_start)
    ns = {"datetime": datetime, "sys": sys}
    exec(prov_src[fn_start:fn_end], ns)
    deleted_ids: list[str] = []
    pages_hit: list[str] = []

    def _mock_api(method: str, path: str, body=None):
        if method == "GET":
            pages_hit.append(path)
            if path.endswith("page=1"):
                return 200, [{"id": i, "name": "other", "active": True} for i in range(1, 101)]
            if path.endswith("page=2"):
                return 200, [{"id": 777, "name": "omlx-ci-api-reporter", "active": True}]
            return 200, []
        if method == "POST":
            return 201, {"id": 888, "token": "new-tok"}
        if method == "DELETE":
            deleted_ids.append(path)
            return 204, None
        return 500, "unexpected"

    new_tok = ns["rotate_project_access_token_api"](_mock_api, 2, "omlx-ci-api-reporter", 20, ["api"])
    assert new_tok == "new-tok"
    assert len(pages_hit) == 2 and "page=2" in pages_hit[1]
    assert deleted_ids == ["/projects/2/access_tokens/777"]

    # 10. agent_mr_review catches subprocess.TimeoutExpired cleanly
    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", "/usr/bin/fake-agent")

    def _raise_timeout(cmd, **_kw):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=600, output="partial out", stderr="partial err")

    with monkeypatch.context() as m:
        m.setattr(agent_mr_review.subprocess, "run", _raise_timeout)
        t_res = agent_mr_review.run_headless_agent_review(["ci/a.py"], "diff --git a/ci/a.py b/ci/a.py\n", True)
    assert t_res["executed"] is True and t_res["ok"] is False
    assert "timed out" in t_res["reason"]

    # 11. run_gate2_mac_studio_bench validation checks (numpy optional on bare stdlib runners)
    if run_gate2_mac_studio_bench is None:
        pytest.skip("numpy / run_gate2_mac_studio_bench not installed in this environment")

    with pytest.raises(RuntimeError):
        run_gate2_mac_studio_bench._run_cmd([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert run_gate2_mac_studio_bench._run_cmd([sys.executable, "-c", "import sys; sys.exit(3)"], allow_error=True) == ""

    valid_raw = {k: 1.0 for k in run_gate2_mac_studio_bench.DECODE_SUBCOMPONENTS_7}
    for bad_val in (-0.1, float("nan"), float("inf"), True):
        bad_raw = {**valid_raw, "moe": bad_val}
        with pytest.raises(ValueError):
            run_gate2_mac_studio_bench.normalize_decode_components(bad_raw, 10.0, 10.0)
    with pytest.raises(ValueError):
        run_gate2_mac_studio_bench.normalize_decode_components({k: 1.0 for k in ("attention",)}, 10.0, 10.0)
    with pytest.raises(ValueError):
        run_gate2_mac_studio_bench.normalize_decode_components(valid_raw, 10.0, 0.0)

    class _DummyLM:
        def make_cache(self):
            return []

        def __call__(self, *_a, **_kw):
            return None

    class _DummyMX:
        int32 = "int32"

        @staticmethod
        def array(x, dtype=None):
            return x

        @staticmethod
        def eval(_x):
            return None

        @staticmethod
        def synchronize():
            return None

        @staticmethod
        def clear_cache():
            return None

    for bad_reps in (0, -1, False):
        with pytest.raises(ValueError):
            run_gate2_mac_studio_bench._measure_prefill(_DummyMX(), _DummyLM(), None, [0] * 16384, reps=bad_reps)
    monkeypatch.setattr(run_gate2_mac_studio_bench.time, "perf_counter", lambda: 1.0)
    with pytest.raises(RuntimeError):
        run_gate2_mac_studio_bench._measure_prefill(_DummyMX(), _DummyLM(), None, [0] * 16384, reps=1)


def test_fleet_shard_source_of_truth_and_decode_rounding_guards() -> None:
    # 1. Generated Gate 5 shard command uses load_cpu_unit_tests as single source of truth
    items = run_distributed_proofs.discover_work_items()
    shard_items = [it for it in items if it["id"].startswith("pytest_cpu_shard_")]
    assert len(shard_items) == 4
    for idx, it in enumerate(shard_items):
        cmd_str = "\n".join(it["script"])
        assert "gate1_unit_compile.load_cpu_unit_tests" in cmd_str
        assert f"raise_on_error=True)[0][{idx}::4]" in cmd_str

    # 2. gate2_bench_kld self-test passes with negative/range/bool coverage
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    baseline = json.loads((REPO_ROOT / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    assert gate2_bench_kld.run_self_test(thresholds, baseline) == 0

    # 3. run_gate2_mac_studio_bench rounding, indexer hook guard, and duplicate native stage check
    if run_gate2_mac_studio_bench is None:
        pytest.skip("numpy / run_gate2_mac_studio_bench not installed in this environment")

    # Exact cumulative 6-decimal rounding case (rem = -2e-6 -> host_overhead > 0)
    raw_round = {
        "attention": 0.14285651,
        "moe": 0.14285651,
        "dense": 0.14285651,
        "indexer": 0.14285651,
        "mhc": 0.14285651,
        "lm_head": 0.14285651,
        "engram": 0.14285994,
    }
    norm_round, _ = run_gate2_mac_studio_bench.normalize_decode_components(
        raw_round, instrumented_total_ms=0.999999, uninstrumented_total_ms=1.0
    )
    assert norm_round["host_overhead"] > 0.0
    assert math.isclose(
        sum(norm_round[k] for k in (*run_gate2_mac_studio_bench.DECODE_SUBCOMPONENTS_7, "host_overhead")),
        norm_round["total_step_ms"],
        abs_tol=1e-9,
    )

    # Required Python hook buckets include indexer and reject 0 calls
    assert "indexer" in run_gate2_mac_studio_bench.REQUIRED_PYTHON_HOOK_BUCKETS
    with pytest.raises(RuntimeError, match="indexer"):
        run_gate2_mac_studio_bench.validate_python_hook_counts(
            {**{b: 1 for b in run_gate2_mac_studio_bench.REQUIRED_PYTHON_HOOK_BUCKETS}, "indexer": 0}
        )

    # Duplicate stage label in aggregate_native_b1_stages fails closed
    full_stages = [(s, 0.5) for s in run_gate2_mac_studio_bench.REQUIRED_NATIVE_B1_STAGES]
    full_stages.append(("moe_dup_probe", 0.1))
    full_stages.append(("wo_a_40l", 0.6))
    with pytest.raises(RuntimeError, match="Duplicate native stage label: wo_a_40l"):
        run_gate2_mac_studio_bench.aggregate_native_b1_stages(full_stages, total_step_ms=12.0)


def test_gate2_subms_component_floor_and_profile_stability() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    perf_limits = thresholds["perf_regression_limits"]
    assert perf_limits["component_decode_ms_min_delta_ms"] == 0.15
    assert perf_limits["component_decode_ms_max_regression_pct"] == 5.0
    assert perf_limits["total_decode_ms_max_regression_pct"] == 2.0
    assert perf_limits["prefill_m4096_tok_s_max_drop_pct"] == 2.0
    assert perf_limits["prefill_long_ctx_tok_s_max_drop_pct"] == 2.0
    assert thresholds["argmax_match_min_pct"] == 98.5
    assert thresholds["forward_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    assert thresholds["reverse_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}

    base = {
        "status": "locked",
        "decode_ms": {
            "attention": 1.239,
            "moe": 7.301,
            "dense": 6.223,
            "indexer": 0.453,
            "mhc": 0.806,
            "lm_head": 1.064,
            "engram": 0.987,
            "host_overhead": 0.181,
            "total_step_ms": 18.254,
        },
        "prefill_tok_s": {"m4096": 1839.0, "long_ctx": 1832.0},
    }
    ok_kld = gate2_bench_kld.compute_kld_summary([1e-5] * 2000, [1e-5] * 2000, [True] * 2000)

    # Sub-ms jitter (+0.049 ms / +27.1% on host_overhead=0.181 ms) passes under 0.15 ms floor
    jitter_cand = {
        "decode_ms": {**base["decode_ms"], "host_overhead": 0.230},
        "prefill_tok_s": dict(base["prefill_tok_s"]),
        "kld": ok_kld,
    }
    res_jitter = gate2_bench_kld.evaluate_against_gates(jitter_cand, base, thresholds)
    assert res_jitter["overall_ok"] is True, res_jitter["failures"]

    # Real component regression (+0.20 ms / +10% on 2.0 ms -> >5% AND >0.15 ms) fails
    real_base = {**base, "decode_ms": {**base["decode_ms"], "attention": 2.0}}
    real_cand = {
        "decode_ms": {**real_base["decode_ms"], "attention": 2.20},
        "prefill_tok_s": dict(base["prefill_tok_s"]),
        "kld": ok_kld,
    }
    res_real = gate2_bench_kld.evaluate_against_gates(real_cand, real_base, thresholds)
    assert res_real["overall_ok"] is False
    assert any("decode_ms.attention" in f and "+0.200 ms" in f for f in res_real["failures"])

    # total_step_ms +2.5% STILL fails with NO ms floor
    total_cand = {
        "decode_ms": {**base["decode_ms"], "total_step_ms": 18.254 * 1.025},
        "prefill_tok_s": dict(base["prefill_tok_s"]),
        "kld": ok_kld,
    }
    res_total = gate2_bench_kld.evaluate_against_gates(total_cand, base, thresholds)
    assert res_total["overall_ok"] is False
    assert any("decode_ms.total_step_ms" in f for f in res_total["failures"])

    if run_gate2_mac_studio_bench is None:
        pytest.skip("numpy / run_gate2_mac_studio_bench not installed in this environment")

    # --ram-engram raises wired-limit cap to 472 GiB; default remains 440 GiB
    assert run_gate2_mac_studio_bench._resolve_wired_limit_cap_bytes(False) == 440 * 1024**3
    assert run_gate2_mac_studio_bench._resolve_wired_limit_cap_bytes(True) == 472 * 1024**3

    # CLI defaults and prefill-before-decode ordering
    parsed = run_gate2_mac_studio_bench.build_parser().parse_args([])
    assert parsed.profile_warmup_iters == 10
    assert parsed.profile_bench_iters == 25
    assert parsed.profile_reps == 3
    src = (REPO_ROOT / "ci/run_gate2_mac_studio_bench.py").read_text(encoding="utf-8")
    live_body = src[src.index("def run_live_benchmark(") :]
    assert live_body.index("_measure_prefill(") < live_body.index("_measure_decode_native(")

    # profile_reps=3 median calculation + duplicate/missing/mismatch label rejection
    base_stages = run_gate2_mac_studio_bench._synthetic_native_stage_pairs()
    rep0 = [(k, v + (0.40 if k == "p2_decode_attn_40l" else 0.0)) for k, v in base_stages]
    rep1 = [(k, v + (0.10 if k == "p2_decode_attn_40l" else 0.0)) for k, v in base_stages]
    rep2 = [(k, v + (0.20 if k == "p2_decode_attn_40l" else 0.0)) for k, v in base_stages]
    reps_seq = [rep0, rep1, rep2]
    calls: list[tuple[int, int, int]] = []

    def _fake_profile_ok(*, slot_id: int, warmup_iters: int, bench_iters: int):
        calls.append((slot_id, warmup_iters, bench_iters))
        return reps_seq[len(calls) - 1]

    med_pairs, rep_maps = run_gate2_mac_studio_bench._collect_native_profile_stage_medians(
        _fake_profile_ok, slot_id=7, warmup_iters=10, bench_iters=25, profile_reps=3
    )
    assert calls == [(7, 10, 25), (7, 10, 25), (7, 10, 25)]
    assert len(rep_maps) == 3
    med_map = dict(med_pairs)
    base_p2 = dict(base_stages)["p2_decode_attn_40l"]
    assert math.isclose(med_map["p2_decode_attn_40l"], base_p2 + 0.20, rel_tol=1e-12)

    # Duplicate label on rep 1 fails closed
    dup_rep1 = [*base_stages, ("wo_a_40l", 0.99)]
    dup_seq = [base_stages, dup_rep1, base_stages]
    dup_idx = 0

    def _fake_profile_dup(**_kw):
        nonlocal dup_idx
        out = dup_seq[dup_idx]
        dup_idx += 1
        return out

    with pytest.raises(RuntimeError, match="Duplicate native stage label: wo_a_40l"):
        run_gate2_mac_studio_bench._collect_native_profile_stage_medians(
            _fake_profile_dup, slot_id=0, warmup_iters=10, bench_iters=25, profile_reps=3
        )

    # Missing required label on rep 2 fails closed
    miss_rep2 = [p for p in base_stages if p[0] != "indexer_proj_8l"]
    miss_seq = [base_stages, base_stages, miss_rep2]
    miss_idx = 0

    def _fake_profile_miss(**_kw):
        nonlocal miss_idx
        out = miss_seq[miss_idx]
        miss_idx += 1
        return out

    with pytest.raises(RuntimeError, match="indexer_proj_8l"):
        run_gate2_mac_studio_bench._collect_native_profile_stage_medians(
            _fake_profile_miss, slot_id=0, warmup_iters=10, bench_iters=25, profile_reps=3
        )

    # Cross-rep extra non-required label mismatch fails closed
    extra_rep1 = [*base_stages, ("unexpected_extra_stage", 0.01)]
    extra_seq = [base_stages, extra_rep1, base_stages]
    extra_idx = 0

    def _fake_profile_extra(**_kw):
        nonlocal extra_idx
        out = extra_seq[extra_idx]
        extra_idx += 1
        return out

    with pytest.raises(RuntimeError, match="stage label set mismatch"):
        run_gate2_mac_studio_bench._collect_native_profile_stage_medians(
            _fake_profile_extra, slot_id=0, warmup_iters=10, bench_iters=25, profile_reps=3
        )

    # Invalid profile_reps/warmup/bench args fail closed
    for bad_kw in (
        {"profile_reps": 0},
        {"profile_reps": True},
        {"warmup_iters": -1},
        {"bench_iters": 0},
    ):
        kw = {"slot_id": 0, "warmup_iters": 10, "bench_iters": 25, "profile_reps": 3}
        kw.update(bad_kw)
        with pytest.raises(ValueError):
            run_gate2_mac_studio_bench._collect_native_profile_stage_medians(_fake_profile_ok, **kw)


def test_gate1_nanobind_cpp_and_spec_host_build(monkeypatch, tmp_path) -> None:
    """Gate 1 supplies nanobind includes to nanobind .cpp files and fails closed when required."""
    fake_native = tmp_path / "omlx/native/deepseek_v41_metal41"
    (fake_native / "include").mkdir(parents=True)
    (fake_native / "runtime").mkdir(parents=True)
    spec_dir = fake_native / "spec"
    spec_dir.mkdir(parents=True)
    plain_cpp = fake_native / "moe_pack.cpp"
    plain_cpp.write_text("int f() { return 1; }\n", encoding="utf-8")
    nb_cpp = spec_dir / "o3b_spec_host.cpp"
    nb_cpp.write_text("#include <nanobind/nanobind.h>\nint g() { return 2; }\n", encoding="utf-8")

    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate1_unit_compile.shutil, "which", lambda name: "/usr/bin/clang++" if name == "clang++" else None)

    seen_cmds: list[list[str]] = []

    def _ok_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _ok_run)

    # Case 1: Linux proof-fleet runner without nanobind, require_cpp20=False -> skips only nanobind .cpp
    monkeypatch.setattr(gate1_unit_compile, "_locate_nanobind_includes", lambda **_kw: ([], "no nanobind"))
    res_skip = gate1_unit_compile.check_cpp20_syntax(require_cpp20=False, include_objcxx=False)
    assert res_skip["ok"] is True
    assert res_skip["cpp_files_checked"] == 1
    assert res_skip["skipped_nanobind_cpp"] == ["omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp"]

    # Case 2: require_cpp20=True without nanobind -> fails closed!
    res_fail = gate1_unit_compile.check_cpp20_syntax(require_cpp20=True, include_objcxx=False)
    assert res_fail["ok"] is False
    assert any("o3b_spec_host.cpp" in e and "nanobind" in e for e in res_fail["errors"])

    # Case 2b: require_cpp20=False, require_objcxx=True without nanobind -> fails closed on o3b_spec_host.cpp!
    res_objcxx_fail = gate1_unit_compile.check_cpp20_syntax(require_cpp20=False, require_objcxx=True)
    assert res_objcxx_fail["ok"] is False
    assert any("o3b_spec_host.cpp" in e and "nanobind" in e for e in res_objcxx_fail["errors"])

    # Case 3: nanobind available -> compiles BOTH plain and nanobind .cpp with -Inb flags
    seen_cmds.clear()
    monkeypatch.setattr(gate1_unit_compile, "_locate_nanobind_includes", lambda **_kw: (["-I/fake/nb"], None))
    res_ok = gate1_unit_compile.check_cpp20_syntax(require_cpp20=True, include_objcxx=False)
    assert res_ok["ok"] is True
    assert res_ok["cpp_files_checked"] == 2
    assert res_ok["skipped_nanobind_cpp"] == []
    nb_cmds = [c for c in seen_cmds if str(nb_cpp) in c]
    assert len(nb_cmds) == 1 and "-I/fake/nb" in nb_cmds[0] and f"-I{spec_dir}" in nb_cmds[0]


def _parse_yaml_strict(yaml_text: str) -> dict:
    """Parse YAML via PyYAML when available or ruby stdlib JSON bridge."""
    if _YAML_MOD is not None:
        parsed = _YAML_MOD.safe_load(yaml_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected YAML mapping, got {type(parsed).__name__}")
        return parsed
    ruby_bin = shutil.which("ruby")
    if ruby_bin is None:
        raise FileNotFoundError("Neither PyYAML nor ruby stdlib YAML parser is available")
    proc = subprocess.run(
        [ruby_bin, "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.load(STDIN.read))"],
        input=yaml_text,
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping, got {type(parsed).__name__}")
    return parsed


def test_gate5_child_pipeline_parent_rules_and_cross_host_pytest_shards(
    monkeypatch, tmp_path: Path
) -> None:
    expected_rules = [{"if": '$CI_PIPELINE_SOURCE == "parent_pipeline"'}]
    cfg = run_distributed_proofs.load_fleet_config(REPO_ROOT / "ci/fleet_config.json")
    all_nodes = cfg["nodes"]
    items = run_distributed_proofs.discover_work_items()
    assign4 = run_distributed_proofs.assign_items_weighted(items, all_nodes)
    child_yaml = run_distributed_proofs.render_child_pipeline_yaml(all_nodes, assign4)
    parsed = _parse_yaml_strict(child_yaml)

    assert parsed["workflow"]["rules"] == expected_rules
    reserved = {"workflow", "stages", "variables"}
    job_names = [k for k in parsed.keys() if k not in reserved]
    assert len(job_names) == len(items)
    for name in job_names:
        assert parsed[name]["rules"] == expected_rules

    empty_parsed = _parse_yaml_strict(run_distributed_proofs.render_child_pipeline_yaml([], {}))
    assert empty_parsed["workflow"]["rules"] == expected_rules
    assert empty_parsed["fleet_fail_no_eligible_nodes"]["rules"] == expected_rules

    # check_cpu_unit_tests passes --noconftest for explicit shard targets when requested.
    seen_cmd: list[str] = []

    def _fake_pytest_run(cmd, **_kw):
        seen_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="1 passed", stderr="")

    monkeypatch.setenv("CI_PYTEST_BIN", "/usr/bin/fake-pytest")
    with monkeypatch.context() as m:
        m.setattr(gate1_unit_compile.subprocess, "run", _fake_pytest_run)
        res_nc = gate1_unit_compile.check_cpu_unit_tests(
            ["tests/test_ci_gitlab_fleet.py"], require_pytest=True, noconftest=True
        )
    assert res_nc["ok"] is True
    assert res_nc["skipped"] is False
    assert res_nc["test_files_count"] == 1
    assert "--noconftest" in seen_cmd
    assert seen_cmd[0] == "/usr/bin/fake-pytest"

    # Execute the YAML-parsed pytest_cpu_shard_0 command under a python3 without pytest installed.
    shard_jobs = [k for k in job_names if k.endswith("_pytest_cpu_shard_0")]
    assert len(shard_jobs) == 1
    shard_script = parsed[shard_jobs[0]]["script"]
    assert len(shard_script) == 2
    assert shard_script[0].startswith('export PATH="')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    py_marker = tmp_path / "py_no_pytest_ran"
    py_no_pytest = bin_dir / "python3"
    py_no_pytest.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"pathlib.Path({str(py_marker)!r}).write_text('1', encoding='utf-8')\n"
        "class _BlockPytest:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'pytest' or fullname.startswith('pytest.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'pytest'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPytest())\n"
        "code = sys.argv[sys.argv.index('-c') + 1]\n"
        "exec(compile(code, '<shard>', 'exec'), {'__name__': '__main__'})\n",
        encoding="utf-8",
    )
    py_no_pytest.chmod(0o755)
    args_log = tmp_path / "pytest_args.json"
    fake_pytest = bin_dir / "fake_pytest"
    fake_pytest.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(args_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "print('SHARD_DELEGATED_OK')\n",
        encoding="utf-8",
    )
    fake_pytest.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "CI_PYTEST_BIN": str(fake_pytest),
    }
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    proc = subprocess.run(
        ["bash", "-eu", "-c", shard_script[1]],
        cwd=real_repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert py_marker.is_file()
    assert "SHARD_DELEGATED_OK" in proc.stdout
    recorded_args = json.loads(args_log.read_text(encoding="utf-8"))
    assert "--noconftest" in recorded_args
    expected_shard0 = gate1_unit_compile.load_cpu_unit_tests(
        real_repo / "ci/cpu_unit_tests.json", repo_root=real_repo, raise_on_error=True
    )[0][0::4]
    assert recorded_args[-len(expected_shard0) :] == expected_shard0


def test_gitlab_api_token_policy_alignment_and_dev04_provisioning(capsys) -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    gmr_src = (REPO_ROOT / "ci/generate_merge_report.py").read_text(encoding="utf-8")
    prov_path = REPO_ROOT / "ci/provision_gitlab_project_and_runners.sh"
    prov_src = prov_path.read_text(encoding="utf-8")

    for doc in (agents_md, gmr_src, prov_src):
        flat = " ".join(ln.lstrip().lstrip("#").strip() for ln in doc.splitlines())
        assert "protected=True, masked=True, raw=True" in flat
        assert "protected=False" not in flat
        assert "access_level=20" in flat
        assert "protected=True" in flat
        assert "CI_BYPASS_HUMAN_REVIEW" in flat
        assert "never exposed to unprotected MR branches" in flat
        assert "zero-privilege Tailscale CLI / ping liveness discovery" in flat
        assert "/merge_requests/<iid>/notes" in flat
        assert "cannot push code, edit CI variables, trigger protected pipelines, or merge MRs" in flat
    assert "protected: true" not in agents_md
    assert "protected: true" not in gmr_src

    assert prov_src.count("ApplicationSetting.current.update!(max_artifacts_size: 100)") == 2
    assert prov_src.count("if ApplicationSetting.current.max_artifacts_size != 100") == 2
    assert "1 MB" in prov_src
    assert "~1.2 MB" in prov_src
    assert "elif st == 404:" in prov_src

    syntax_proc = subprocess.run(["bash", "-n", str(prov_path)], capture_output=True, text=True, check=False)
    assert syntax_proc.returncode == 0

    fn_start = prov_src.index("def upsert_ci_var(")
    fn_end = prov_src.index("\n\ndef rotate_project_access_token_api(", fn_start)
    ns: dict = {"urllib": urllib, "sys": sys}
    exec(prov_src[fn_start:fn_end], ns)
    upsert_ci_var = ns["upsert_ci_var"]

    expected_tok_payload = {
        "key": "GITLAB_API_TOKEN",
        "value": "tok",
        "protected": True,
        "masked": True,
        "raw": True,
        "variable_type": "env_var",
    }
    calls_put: list[tuple[str, str, dict | None]] = []

    def _api_exists(method: str, path: str, body=None):
        calls_put.append((method, path, body))
        return (200, {"key": "GITLAB_API_TOKEN"})

    upsert_ci_var(_api_exists, 2, "GITLAB_API_TOKEN", "tok", protected=True, masked=True)
    assert calls_put == [
        ("GET", "/projects/2/variables/GITLAB_API_TOKEN", None),
        ("PUT", "/projects/2/variables/GITLAB_API_TOKEN", expected_tok_payload),
    ]

    calls_post: list[tuple[str, str, dict | None]] = []

    def _api_missing(method: str, path: str, body=None):
        calls_post.append((method, path, body))
        if method == "GET":
            return (404, "Not Found")
        return (201, {"key": "GITLAB_API_TOKEN"})

    upsert_ci_var(_api_missing, 2, "GITLAB_API_TOKEN", "tok", protected=True, masked=True)
    assert calls_post == [
        ("GET", "/projects/2/variables/GITLAB_API_TOKEN", None),
        ("POST", "/projects/2/variables", expected_tok_payload),
    ]

    expected_bypass_payload = {
        "key": "CI_BYPASS_HUMAN_REVIEW",
        "value": "0",
        "protected": True,
        "masked": False,
        "raw": True,
        "variable_type": "env_var",
    }
    calls_bypass: list[tuple[str, str, dict | None]] = []

    def _api_bypass(method: str, path: str, body=None):
        calls_bypass.append((method, path, body))
        return (200, {"key": "CI_BYPASS_HUMAN_REVIEW"})

    upsert_ci_var(_api_bypass, 2, "CI_BYPASS_HUMAN_REVIEW", "0", protected=True, masked=False)
    assert calls_bypass == [
        ("GET", "/projects/2/variables/CI_BYPASS_HUMAN_REVIEW", None),
        ("PUT", "/projects/2/variables/CI_BYPASS_HUMAN_REVIEW", expected_bypass_payload),
    ]

    calls_put_err: list[tuple[str, str, dict | None]] = []

    def _api_put_err(method: str, path: str, body=None):
        calls_put_err.append((method, path, body))
        if method == "GET":
            return (200, {"key": "GITLAB_API_TOKEN"})
        return (500, "put-fail")

    capsys.readouterr()
    with pytest.raises(SystemExit) as put_exc:
        upsert_ci_var(_api_put_err, 2, "GITLAB_API_TOKEN", "tok", protected=True, masked=True)
    assert put_exc.value.code == 1
    assert capsys.readouterr().err == "ERROR updating CI variable GITLAB_API_TOKEN: HTTP 500 put-fail\n"
    assert calls_put_err == [
        ("GET", "/projects/2/variables/GITLAB_API_TOKEN", None),
        ("PUT", "/projects/2/variables/GITLAB_API_TOKEN", expected_tok_payload),
    ]

    calls_post_err: list[tuple[str, str, dict | None]] = []

    def _api_post_err(method: str, path: str, body=None):
        calls_post_err.append((method, path, body))
        if method == "GET":
            return (404, "Not Found")
        return (422, "post-fail")

    capsys.readouterr()
    with pytest.raises(SystemExit) as post_exc:
        upsert_ci_var(_api_post_err, 2, "GITLAB_API_TOKEN", "tok", protected=True, masked=True)
    assert post_exc.value.code == 1
    assert capsys.readouterr().err == "ERROR creating CI variable GITLAB_API_TOKEN: HTTP 422 post-fail\n"
    assert calls_post_err == [
        ("GET", "/projects/2/variables/GITLAB_API_TOKEN", None),
        ("POST", "/projects/2/variables", expected_tok_payload),
    ]

    for err_status in (401, 403, 500):
        err_calls: list[tuple[str, str]] = []

        def _api_err(method: str, path: str, body=None, _st: int = err_status):
            err_calls.append((method, path))
            return (_st, "error")

        with pytest.raises(RuntimeError, match=f"HTTP {err_status}"):
            upsert_ci_var(_api_err, 2, "GITLAB_API_TOKEN", "tok", protected=True, masked=True)
        assert err_calls == [("GET", "/projects/2/variables/GITLAB_API_TOKEN")]


def test_gate1_mutually_exclusive_flags_and_probe_oserror(monkeypatch) -> None:
    script = str(REPO_ROOT / "ci/gate1_unit_compile.py")
    p_metal = subprocess.run(
        [sys.executable, script, "--skip-metal", "--require-metal"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_metal.returncode == 2
    assert "--skip-metal and --require-metal are mutually exclusive" in p_metal.stderr

    p_pytest = subprocess.run(
        [sys.executable, script, "--skip-pytest", "--require-pytest"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pytest.returncode == 2
    assert "--skip-pytest and --require-pytest are mutually exclusive" in p_pytest.stderr

    monkeypatch.delenv("CI_PYTEST_BIN", raising=False)
    monkeypatch.setattr(gate1_unit_compile.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(gate1_unit_compile.shutil, "which", lambda _name: None)
    orig_is_file = Path.is_file

    def _fake_is_file(self: Path) -> bool:
        s = str(self)
        if "omlx-venv-" in s and s.endswith("/pytest"):
            return False
        if "omlx-venv-" in s and s.endswith("/python"):
            return True
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _fake_is_file)

    probed_all_fail: list[str] = []

    def _raise_oserror(cmd, **_kw):
        probed_all_fail.append(cmd[0])
        raise OSError("Permission denied")

    with monkeypatch.context() as m:
        m.setattr(gate1_unit_compile.subprocess, "run", _raise_oserror)
        res_missing = gate1_unit_compile.check_cpu_unit_tests([], require_pytest=True)
    assert res_missing["ok"] is False
    assert res_missing["skipped"] is False
    assert res_missing["reason"] == "pytest not found in PATH or active python (required)"
    assert res_missing["errors"] == ["missing required pytest binary/module"]
    assert probed_all_fail == [
        "/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python",
        "/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python",
    ]

    probed_fallback: list[list[str]] = []

    def _first_oserror_second_ok(cmd, **_kw):
        probed_fallback.append(list(cmd))
        if cmd[0].endswith("omlx-venv-085/bin/python"):
            raise OSError("Permission denied")
        return subprocess.CompletedProcess(cmd, 0, stdout="1 passed", stderr="")

    with monkeypatch.context() as m:
        m.setattr(gate1_unit_compile.subprocess, "run", _first_oserror_second_ok)
        res_ok = gate1_unit_compile.check_cpu_unit_tests(
            ["tests/test_ci_gitlab_fleet.py"], require_pytest=True
        )
    assert res_ok["ok"] is True
    assert res_ok["skipped"] is False
    assert res_ok["pytest_cmd"] == "/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python -m pytest"
    assert probed_fallback == [
        ["/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python", "-c", "import pytest"],
        ["/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python", "-c", "import pytest"],
        [
            "/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python",
            "-m",
            "pytest",
            "-q",
            "-m",
            "not slow and not integration and not gpu",
            "tests/test_ci_gitlab_fleet.py",
        ],
    ]


def test_gate4_malformed_json_fails_closed_in_merge_report() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True, "skipped": False},
        "py_compile": {"ok": True, "skipped": False, "files_compiled": 1},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18},
        "build_ext": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}}
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.8, "online_nodes": []}

    malformed_g4_cases = [
        {"overall_ok": True, "suites": None, "file_mutations": []},
        {"overall_ok": True, "suites": [], "file_mutations": None},
        {"overall_ok": True, "suites": None, "file_mutations": None},
        {"overall_ok": True, "suites": "bad", "file_mutations": []},
        {"overall_ok": True, "suites": [], "file_mutations": {"k": "v"}},
        {"overall_ok": True, "suites": 123, "file_mutations": []},
        {"overall_ok": True, "suites": []},
        {"overall_ok": True, "file_mutations": []},
        {"overall_ok": True, "suites": ["not-a-dict"], "file_mutations": [42]},
    ]
    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g1b_cov_ok = {
        "overall_ok": True,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "pass"},
        "failures": [],
    }
    for bad_g4 in malformed_g4_cases:
        assert generate_merge_report._gate_ok(bad_g4, required_list_keys=("suites", "file_mutations")) is False
        assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, bad_g4, g5, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=g1b_cov_ok) is False
        md = generate_merge_report.build_markdown_report(
            g1, g2, g3, bad_g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
        )
        assert "BLOCKED — CI GATE FAILURE" in md
        assert "0 | Gitleaks Secret Scan | `PASS`" in md
        assert "0a | SAST (Cross-Platform) | `PASS`" in md
        assert "0b | SAST (macOS Native) | `PASS`" in md
        assert "4 | Anti-Cheat Bug-Reintroduction | `MISSING/FAIL`" in md

    md_none = generate_merge_report.build_markdown_report(
        g1, g2, g3, {"overall_ok": True, "suites": None, "file_mutations": None}, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok
    )
    assert "suites=n/a, file_muts=n/a" in md_none

    md_invalid_entries = generate_merge_report.build_markdown_report(
        g1, g2, g3, {"overall_ok": True, "suites": ["bad-suite"], "file_mutations": [42]}, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok
    )
    assert "| `bad-suite` | invalid entry | `INVALID` |" in md_invalid_entries
    assert "| `42` | invalid entry | `INVALID` |" in md_invalid_entries

    md_bad_g5 = generate_merge_report.build_markdown_report(
        g1, g2, g3, {"overall_ok": True, "suites": [], "file_mutations": []}, "bad", thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok
    )
    assert "0 | Gitleaks Secret Scan | `PASS`" in md_bad_g5
    assert "0a | SAST (Cross-Platform) | `PASS`" in md_bad_g5
    assert "0b | SAST (macOS Native) | `PASS`" in md_bad_g5
    assert "5 | Distributed Fleet Proofs | `MISSING/FAIL`" in md_bad_g5
    assert "online_cores=n/a, est_speedup=n/ax" in md_bad_g5


def test_dev01_tailscale_candidate_resolution_and_ping_fallback(monkeypatch) -> None:
    cfg = run_distributed_proofs.load_fleet_config(REPO_ROOT / "ci/fleet_config.json")
    mac_app = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    brew_ts = "/opt/homebrew/bin/tailscale"

    # 1. On darwin with bare PATH (shutil.which returns None), app bundle CLI is still preferred.
    monkeypatch.setattr(run_distributed_proofs.sys, "platform", "darwin")
    monkeypatch.setattr(run_distributed_proofs.shutil, "which", lambda name: brew_ts if name == "tailscale" else None)
    real_is_file = Path.is_file

    def _fake_is_file(self: Path) -> bool:
        if str(self) in (mac_app, brew_ts):
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _fake_is_file)
    candidates = run_distributed_proofs._candidate_tailscale_binaries()
    assert candidates[0] == mac_app
    assert brew_ts in candidates

    # 2. If the first candidate fails (non-JSON / bad rc), next candidate succeeds and matches IP + DNSName.
    called_bins: list[str] = []

    def _fake_run_ts(cmd, *args, **kwargs):
        called_bins.append(cmd[0])
        if cmd[0] == mac_app:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="app cli busy")
        payload = {
            "Self": {"Online": True, "TailscaleIPs": ["100.64.0.11"], "DNSName": "kyles-mac-studio.example.internal."},
            "Peer": {
                "p1": {"Online": True, "TailscaleIPs": ["100.99.99.99"], "DNSName": "proxmox.example.internal."},
                "p2": {"Online": True, "TailscaleIPs": ["100.64.0.13"], "DNSName": "workstation.example.internal."},
                "p3": {"Online": True, "TailscaleIPs": ["100.64.0.14"], "DNSName": "kyle-laptop.example.internal."},
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="Warning: version skew")

    errs: list[str] = []
    monkeypatch.setattr(run_distributed_proofs.subprocess, "run", _fake_run_ts)
    tags = run_distributed_proofs.query_online_runner_tags_via_tailscale(cfg, errors_out=errs)
    assert called_bins == [mac_app, brew_ts]
    assert {"mac-studio", "proxmox", "kyle-desktop", "macbook"}.issubset(tags)
    assert len(errs) == 1
    assert "exited 1" in errs[0]

    # 3. Direct ICMP ping probe succeeds for reachable fleet hosts when API + Tailscale are unavailable.
    monkeypatch.setattr(run_distributed_proofs.shutil, "which", lambda name: "/sbin/ping" if name == "ping" else None)

    def _fake_ping(cmd, *args, **kwargs):
        target_ip = cmd[-1]
        rc = 0 if target_ip in ("100.64.0.11", "100.64.0.12", "100.64.0.13") else 1
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

    monkeypatch.setattr(run_distributed_proofs.subprocess, "run", _fake_ping)
    ping_errs: list[str] = []
    ping_tags = run_distributed_proofs.query_online_runner_tags_via_ping(cfg, errors_out=ping_errs)
    assert {"mac-studio", "proxmox", "kyle-desktop"}.issubset(ping_tags)
    assert "macbook" not in ping_tags
    assert ping_errs == []


def test_dev01_fail_closed_discovery_and_gate6_degraded_reporting(monkeypatch, tmp_path: Path) -> None:
    # 1. All discovery methods fail & no fallback env -> fail closed (exit 1, discovery_ok=False).
    monkeypatch.delenv("GITLAB_API_TOKEN", raising=False)
    monkeypatch.delenv("CI_JOB_TOKEN", raising=False)
    monkeypatch.delenv("CI_API_V4_URL", raising=False)
    monkeypatch.delenv("CI_PROJECT_ID", raising=False)
    monkeypatch.delenv("CI_ALLOW_DISCOVERY_FALLBACK", raising=False)
    monkeypatch.setattr(
        run_distributed_proofs,
        "query_online_runner_tags_via_tailscale",
        lambda cfg, errors_out=None: (errors_out.append("ts failed") if errors_out is not None else None) or set(),
    )
    monkeypatch.setattr(
        run_distributed_proofs,
        "query_online_runner_tags_via_ping",
        lambda cfg, errors_out=None: (errors_out.append("ping failed") if errors_out is not None else None) or set(),
    )
    out_yaml = tmp_path / "child.yml"
    out_sum = tmp_path / "gate5.json"
    monkeypatch.setattr(
        run_distributed_proofs.sys,
        "argv",
        ["run_distributed_proofs.py", "--out-yaml", str(out_yaml), "--out-summary", str(out_sum)],
    )
    rc_fail = run_distributed_proofs.main()
    assert rc_fail == 1
    fail_plan = json.loads(out_sum.read_text(encoding="utf-8"))
    assert fail_plan["overall_ok"] is False
    assert fail_plan["discovery_ok"] is False
    assert fail_plan["discovery_mode"] == "discovery_failed"
    assert fail_plan["fallback_mac_studio_only"] is False
    assert fail_plan["online_hosts"] == []
    assert fail_plan["offline_hosts"] == ["mac-studio", "proxmox", "kyle-desktop", "macbook"]
    assert "ts failed" in fail_plan["discovery_errors"]
    assert "ping failed" in fail_plan["discovery_errors"]
    assert "fleet_fail_no_eligible_nodes" in out_yaml.read_text(encoding="utf-8")

    # 2. Explicit CI_ALLOW_DISCOVERY_FALLBACK=1 emits loud fallback_mac_studio_only=True.
    monkeypatch.setenv("CI_ALLOW_DISCOVERY_FALLBACK", "1")
    rc_fb = run_distributed_proofs.main()
    assert rc_fb == 0
    fb_plan = json.loads(out_sum.read_text(encoding="utf-8"))
    assert fb_plan["overall_ok"] is True
    assert fb_plan["discovery_ok"] is False
    assert fb_plan["discovery_mode"] == "fallback_mac_studio_only"
    assert fb_plan["fallback_mac_studio_only"] is True
    assert fb_plan["online_hosts"] == ["mac-studio"]
    assert fb_plan["offline_hosts"] == ["proxmox", "kyle-desktop", "macbook"]

    # 3. Gate 6 loudly marks fallback_mac_studio_only=True as DEGRADED (single-host fallback) and blocks auto-merge.
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True, "skipped": False},
        "py_compile": {"ok": True, "skipped": False, "files_compiled": 1},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18},
        "build_ext": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}

    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_sast_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_sast_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g1b_cov_ok = {
        "overall_ok": True,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "pass"},
        "failures": [],
    }
    md_degraded = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, fb_plan, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=False
    )
    assert "DEGRADED (single-host fallback)" in md_degraded
    assert "| 5 | Distributed Fleet Proofs | `DEGRADED (single-host fallback)` |" in md_degraded
    assert "fallback_mac_studio_only:** `True`" in md_degraded
    assert "discovery_ok:** `False`" in md_degraded
    assert "['mac-studio']" in md_degraded
    assert "['proxmox', 'kyle-desktop', 'macbook']" in md_degraded

    # Auto-merge bypass must fail closed on degraded Gate 5 fallback.
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "gate0_gitleaks.json").write_text(json.dumps(g0_ok), encoding="utf-8")
    (art_dir / "gate0_sast_cpu.json").write_text(json.dumps(g0_sast_cpu_ok), encoding="utf-8")
    (art_dir / "gate0_sast_macos.json").write_text(json.dumps(g0_sast_macos_ok), encoding="utf-8")
    (art_dir / "gate1_unit_compile.json").write_text(json.dumps(g1), encoding="utf-8")
    (art_dir / "gate1_metal41_objcxx.json").write_text(json.dumps(g1_native), encoding="utf-8")
    (art_dir / "gate1b_coverage_proof_gap.json").write_text(
        json.dumps({
            "overall_ok": True,
            "mode": "active",
            "python_diff_coverage": {"ok": True, "status": "pass"},
            "cpp_objcxx": {"ok": True, "status": "n/a"},
            "metal_kernels": {"ok": True, "status": "n/a"},
            "js_diff_coverage": {"ok": True, "status": "n/a"},
            "swift_diff_coverage": {"ok": True, "status": "n/a"},
            "proof_obligations": {"ok": True, "status": "pass"},
            "failures": [],
        }),
        encoding="utf-8",
    )
    (art_dir / "gate2_bench_kld.json").write_text(json.dumps(g2), encoding="utf-8")
    (art_dir / "gate3_review.json").write_text(json.dumps(g3), encoding="utf-8")
    (art_dir / "gate4_mutations.json").write_text(json.dumps(g4), encoding="utf-8")
    (art_dir / "gate5_fleet_plan.json").write_text(json.dumps(fb_plan), encoding="utf-8")
    report_md = tmp_path / "ci_merge_report.md"
    report_json = tmp_path / "ci_merge_report.json"
    monkeypatch.setenv("CI_BYPASS_HUMAN_REVIEW", "1")
    monkeypatch.setattr(
        generate_merge_report.sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir", str(art_dir),
            "--out", str(report_md),
            "--out-json", str(report_json),
            "--auto-merge-on-bypass",
        ],
    )
    rc_g6 = generate_merge_report.main()
    assert rc_g6 == 1
    g6_payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert g6_payload["overall_ok"] is False
    assert g6_payload["gate5_fallback_mac_studio_only"] is True
    assert "BLOCKED — GATE 5 SINGLE-HOST FALLBACK" in report_md.read_text(encoding="utf-8")
    assert "triggering automatic merge" not in report_md.read_text(encoding="utf-8")


def test_dev10_path_append_order_and_bypass_default() -> None:
    gitlab_yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert 'CI_BYPASS_HUMAN_REVIEW: "0"' in gitlab_yml
    assert 'CI_BYPASS_HUMAN_REVIEW: "1"' not in gitlab_yml

    items = run_distributed_proofs.discover_work_items()
    path_lines = [cmd for item in items for cmd in item["script"] if cmd.startswith("export PATH=")]
    assert len(path_lines) >= 6
    for cmd in path_lines:
        assert cmd.startswith('export PATH="$PATH:')
        assert ':$PATH"' not in cmd

    for rel_path, min_count in ((".gitlab-ci.yml", 3), ("ci/bootstrap_runner_macos.sh", 1)):
        file_path_lines = [
            line.strip().removeprefix("- ")
            for line in (REPO_ROOT / rel_path).read_text(encoding="utf-8").splitlines()
            if "export PATH=" in line
        ]
        assert len(file_path_lines) >= min_count
        for cmd in file_path_lines:
            assert cmd.startswith('export PATH="$PATH:')
            assert ':$PATH"' not in cmd


def test_formal_anticheat_scripts_cross_platform_resolution(tmp_path: Path) -> None:
    scripts = sorted((REPO_ROOT / "formal").glob("*/verify_anticheat.sh"))
    rel_names = [s.relative_to(REPO_ROOT).as_posix() for s in scripts]
    assert "formal/z3/verify_anticheat.sh" in rel_names
    assert "formal/lean/verify_anticheat.sh" in rel_names
    assert "formal/tla/verify_anticheat.sh" in rel_names

    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "/Users/" not in text
        if "/opt/homebrew/bin/" in text or "/usr/local/bin/" in text:
            assert "command -v " in text
            cmd_v_pos = text.index("command -v ")
            if "/opt/homebrew/bin/" in text:
                assert cmd_v_pos < text.index("/opt/homebrew/bin/")
            if "/usr/local/bin/" in text:
                assert cmd_v_pos < text.index("/usr/local/bin/")

    lean_text = (REPO_ROOT / "formal/lean/verify_anticheat.sh").read_text(encoding="utf-8")
    assert 'export PATH="$PATH:$HOME/.elan/bin"' in lean_text
    assert 'export PATH="$HOME/.elan/bin:$PATH"' not in lean_text

    z3_text = (REPO_ROOT / "formal/z3/verify_anticheat.sh").read_text(encoding="utf-8")
    assert 'Z3="/opt/homebrew/bin/z3"' in z3_text
    assert 'command -v z3' in z3_text
    assert 'Z3="$(command -v z3' in z3_text

    tla_text = (REPO_ROOT / "formal/tla/verify_anticheat.sh").read_text(encoding="utf-8")
    assert 'TLC="$(command -v tlc' in tla_text
    assert 'command -v tlc' in tla_text

    # Behavioral check: a `z3` earlier on PATH must be chosen over `/opt/homebrew/bin/z3`.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "z3_invoked"
    fake_z3 = fake_bin / "z3"
    fake_z3.write_text(
        f"#!/usr/bin/env bash\ntouch '{marker}'\necho 'STUB_Z3_CALLED'\nexit 1\n",
        encoding="utf-8",
    )
    fake_z3.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "formal/z3/verify_anticheat.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert marker.exists() is True


def test_generate_proof_pipeline_artifacts_when_always() -> None:
    parsed = _parse_yaml_strict((REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))
    gen_job = parsed["generate_proof_pipeline"]
    assert gen_job["artifacts"]["when"] == "always"
    assert "artifacts/gate5_fleet_plan.json" in gen_job["artifacts"]["paths"]


def test_gate6_g5_fallback_blocks_without_auto_merge_flag(monkeypatch, tmp_path: Path) -> None:
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True, "skipped": False},
        "py_compile": {"ok": True, "skipped": False, "files_compiled": 1},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18},
        "build_ext": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["p3"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5_fb = {
        "overall_ok": True,
        "discovery_ok": False,
        "discovery_mode": "fallback_mac_studio_only",
        "fallback_mac_studio_only": True,
        "online_hosts": ["mac-studio"],
        "offline_hosts": ["proxmox", "kyle-desktop", "macbook"],
        "total_online_cores": 36,
        "estimated_speedup_vs_mac_studio_only": 1.0,
        "online_nodes": [],
    }
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "gate0_gitleaks.json").write_text(
        json.dumps({
            "overall_ok": True,
            "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
            "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
            "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
        }),
        encoding="utf-8",
    )
    g0_sast_cpu_payload = json.dumps({
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    })
    g0_sast_macos_payload = json.dumps({
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    })
    (art_dir / "gate0_sast_cpu.json").write_text(g0_sast_cpu_payload, encoding="utf-8")
    (art_dir / "gate0_sast_macos.json").write_text(g0_sast_macos_payload, encoding="utf-8")
    (art_dir / "gate1_unit_compile.json").write_text(json.dumps(g1), encoding="utf-8")
    (art_dir / "gate1_metal41_objcxx.json").write_text(json.dumps(g1_native), encoding="utf-8")
    (art_dir / "gate1b_coverage_proof_gap.json").write_text(
        json.dumps({
            "overall_ok": True,
            "mode": "active",
            "python_diff_coverage": {"ok": True, "status": "pass"},
            "cpp_objcxx": {"ok": True, "status": "n/a"},
            "metal_kernels": {"ok": True, "status": "n/a"},
            "js_diff_coverage": {"ok": True, "status": "n/a"},
            "swift_diff_coverage": {"ok": True, "status": "n/a"},
            "proof_obligations": {"ok": True, "status": "pass"},
            "failures": [],
        }),
        encoding="utf-8",
    )
    (art_dir / "gate2_bench_kld.json").write_text(json.dumps(g2), encoding="utf-8")
    (art_dir / "gate3_review.json").write_text(json.dumps(g3), encoding="utf-8")
    (art_dir / "gate4_mutations.json").write_text(json.dumps(g4), encoding="utf-8")
    (art_dir / "gate5_fleet_plan.json").write_text(json.dumps(g5_fb), encoding="utf-8")

    report_md = tmp_path / "ci_merge_report.md"
    report_json = tmp_path / "ci_merge_report.json"
    monkeypatch.setenv("CI_BYPASS_HUMAN_REVIEW", "1")
    monkeypatch.setattr(
        generate_merge_report.sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir", str(art_dir),
            "--out", str(report_md),
            "--out-json", str(report_json),
        ],
    )
    rc = generate_merge_report.main()
    assert rc == 1
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["overall_ok"] is False
    assert payload["gate5_fallback_mac_studio_only"] is True
    assert payload["auto_merge"]["attempted"] is False
    assert "BLOCKED — GATE 5 SINGLE-HOST FALLBACK" in report_md.read_text(encoding="utf-8")


def test_agent_mr_review_v3_next_pillars_scope_fail_closed(monkeypatch, tmp_path: Path) -> None:
    """Verify Gate 3 Next-Pillars v3 branch/Pillar scoping is accurate and strictly fail-closed."""
    # 1. _resolve_v3_pillar_scope: ABI base, recognized branches/IDs, and fail-closed unknowns
    assert agent_mr_review._resolve_v3_pillar_scope(None) == (None, None)
    assert agent_mr_review._resolve_v3_pillar_scope("") == (None, None)
    assert agent_mr_review._resolve_v3_pillar_scope("refs/heads/np-v3/abi-base") == ("np-v3/abi-base", None)
    assert agent_mr_review._resolve_v3_pillar_scope("PR-ABI-1") == ("np-v3/abi-base", None)
    assert agent_mr_review._resolve_v3_pillar_scope("np-v3/p04-moe-7bucket") == (
        "np-v3/p04",
        frozenset({"p1", "p3", "p4"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("NP-10") == (
        "np-v3/p10",
        frozenset({"p1", "p2", "p3", "p5", "p7", "p8", "p9"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("TB-2") == (
        "np-v3/tb2",
        frozenset({"p1", "p2", "p5", "p6"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("np-v3/p99-nonexistent") == (None, None)
    assert agent_mr_review._resolve_v3_pillar_scope("NP-99") == (None, None)
    assert agent_mr_review._resolve_v3_pillar_scope("feature/unrecognized") == (None, None)

    # 2. _detect_active_branch precedence: CLI > CI_MERGE_REQUEST_SOURCE_BRANCH_NAME > V3_PILLAR_ID > CI_COMMIT_REF_NAME > git rev-parse
    monkeypatch.delenv("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", raising=False)
    monkeypatch.delenv("V3_PILLAR_ID", raising=False)
    monkeypatch.delenv("CI_COMMIT_REF_NAME", raising=False)
    assert agent_mr_review._detect_active_branch("np-v3/abi-base") == "np-v3/abi-base"
    monkeypatch.setenv("V3_PILLAR_ID", "NP-4")
    monkeypatch.setenv("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", "np-v3/p05-ced")
    monkeypatch.setenv("CI_COMMIT_REF_NAME", "refs/merge-requests/42/merge")
    assert agent_mr_review._detect_active_branch("") == "np-v3/p05-ced"
    monkeypatch.delenv("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", raising=False)
    assert agent_mr_review._detect_active_branch("") == "NP-4"
    monkeypatch.delenv("V3_PILLAR_ID", raising=False)
    monkeypatch.setenv("CI_COMMIT_REF_NAME", "np-v3/p08-dspark")
    assert agent_mr_review._detect_active_branch("") == "np-v3/p08-dspark"
    monkeypatch.delenv("CI_COMMIT_REF_NAME", raising=False)
    with monkeypatch.context() as m:
        m.setattr(
            agent_mr_review.subprocess,
            "run",
            lambda *_a, **_kw: subprocess.CompletedProcess([], 0, "np-v3/p02-idx\n", ""),
        )
        assert agent_mr_review._detect_active_branch("") == "np-v3/p02-idx"
    with monkeypatch.context() as m:
        m.setattr(
            agent_mr_review.subprocess,
            "run",
            lambda *_a, **_kw: subprocess.CompletedProcess([], 0, "HEAD\n", ""),
        )
        assert agent_mr_review._detect_active_branch("") == ""
    with monkeypatch.context() as m:
        m.setattr(
            agent_mr_review.subprocess,
            "run",
            lambda *_a, **_kw: subprocess.CompletedProcess([], 1, "", "err"),
        )
        assert agent_mr_review._detect_active_branch("") == ""

    # 3. deterministic_review on np-v3/abi-base: passes WITH substantive v41_metal41_abi.h diff, fails WITHOUT it
    abi_diff = (
        f"diff --git a/{agent_mr_review.CANONICAL_V3_ABI_HEADER} b/{agent_mr_review.CANONICAL_V3_ABI_HEADER}\n"
        f"--- a/{agent_mr_review.CANONICAL_V3_ABI_HEADER}\n"
        f"+++ b/{agent_mr_review.CANONICAL_V3_ABI_HEADER}\n"
        "@@ -1,1 +1,2 @@\n"
        "+V41_CONSTEXPR uint32_t kExampleAbiField = 42u;\n"
    )
    abi_ok = agent_mr_review.deterministic_review(
        [
            agent_mr_review.CANONICAL_V3_ABI_HEADER,
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
            "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
            "tests/test_pr_abi_1_v3_contract.py",
            "formal/audit_real_code.py",
        ],
        abi_diff,
        pillar_scope="np-v3/abi-base",
    )
    assert abi_ok["ok"] is True
    assert abi_ok["pillar_scope"] == "np-v3/abi-base"
    assert "p9" in abi_ok["pillars_touched"]

    abi_no_hdr = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
            "tests/test_pr_abi_1_v3_contract.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="np-v3/abi-base",
    )
    assert abi_no_hdr["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in abi_no_hdr["findings"])

    # 4. Recognized NP-X / TB-X branches: PASS inside allowed set, FAIL-CLOSED on out-of-scope leak
    p04_ok = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "tests/test_p04.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="np-v3/p04-moe-nax",
    )
    assert p04_ok["ok"] is True

    p04_leak = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
            "tests/test_p04.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="np-v3/p04-moe-nax",
    )
    assert p04_leak["ok"] is False
    assert any(
        f["rule"] == "SINGLE_PILLAR_VIOLATION" and "['p5']" in f["detail"]
        for f in p04_leak["findings"]
    )

    # Unrecognized branch stays fail-closed on legacy rule
    unknown_fail = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
            "tests/test_x.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="feature/random",
    )
    assert unknown_fail["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in unknown_fail["findings"])

    # 5. run_headless_agent_review injects v3 scope guidance into prompt for abi-base, pillar, and legacy
    captured_prompts: list[str] = []

    def _fake_agent(_argv, input="", **_kw):
        captured_prompts.append(input)
        return subprocess.CompletedProcess([], 0, json.dumps({"approved": True, "summary": "ok", "findings": []}), "")

    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", "/usr/bin/fake-agent")
    with monkeypatch.context() as m:
        m.setattr(agent_mr_review.subprocess, "run", _fake_agent)
        for scope in ("np-v3/abi-base", "np-v3/p04-moe", None):
            res = agent_mr_review.run_headless_agent_review(
                ["ci/agent_mr_review.py"], "+x=1\n", require_agent=True, pillar_scope=scope
            )
            assert res["ok"] is True
    assert "PR-ABI-1" in captured_prompts[0]
    assert "allowed subsystems: ['p1', 'p3', 'p4']" in captured_prompts[1]
    assert "legacy strict single-subsystem scope" in captured_prompts[2]

    # 6. main() --pillar + --skip-agent end-to-end
    with monkeypatch.context() as m:
        m.setattr(agent_mr_review, "REPO_ROOT", tmp_path)
        m.setattr(
            agent_mr_review,
            "_git_changed_files",
            lambda _b, _h: [
                agent_mr_review.CANONICAL_V3_ABI_HEADER,
                "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
                "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
                "tests/test_pr_abi_1_v3_contract.py",
                "formal/audit_real_code.py",
            ],
        )
        m.setattr(agent_mr_review, "_git_diff_text", lambda _b, _h: abi_diff)
        m.setattr(
            agent_mr_review,
            "_git_show_file",
            lambda rev, _p: (
                "V41_CONSTEXPR uint32_t kExampleAbiField = 42u;\n"
                if rev == "def"
                else ""
            ),
        )
        m.setattr(
            agent_mr_review.sys,
            "argv",
            [
                "agent_mr_review.py",
                "--base-sha", "abc",
                "--head-sha", "def",
                "--pillar", "np-v3/abi-base",
                "--skip-agent",
                "--out-json", "out/g3.json",
                "--out-md", "out/g3.md",
            ],
        )
        assert agent_mr_review.main() == 0
    g3_data = json.loads((tmp_path / "out/g3.json").read_text(encoding="utf-8"))
    assert g3_data["overall_ok"] is True
    assert g3_data["deterministic"]["pillar_scope"] == "np-v3/abi-base"

    # 7. Audit R2 p05 (dspark ce==127) & p07 (FlowPrefill statepool + SSD Engram codecs)
    p05_ok = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.cpp",
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "tests/test_p05.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="np-v3/p05-ced-exact",
    )
    assert p05_ok["ok"] is True

    p07_ok = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
            "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "tests/test_p07.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="np-v3/p07-flowprefill",
    )
    assert p07_ok["ok"] is True

def test_agent_mr_review_up_per_pillar_and_sanctioned_abi_scoping() -> None:
    """UP-1..UP-7 branches enforce tight per-Pillar subsystems and explicit sanctioned ABI allowlist."""
    # 1. Exact per-Pillar resolution (including up5 p00-a/p00-b and up6 tb01..tb03)
    assert agent_mr_review._resolve_v3_pillar_scope("up1/p01-exact-sampling-bos0") == (
        "up1/p01",
        frozenset({"p1", "p9"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up5/p00-a-ci-proof-scaffolding") == (
        "up5/p00-a",
        frozenset(),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up5/p00-b-p9-exactness-fixes") == (
        "up5/p00-b",
        frozenset({"p9"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up5/p03-dflash2") == (
        "up5/p03",
        frozenset({"p9"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up6/tb01-dense-mxfp6-e2m3") == (
        "up6/tb01",
        frozenset({"p1", "p4", "p7"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up1/P05-TrackO") == (
        "up1/p05",
        frozenset({"p1", "p6"}),
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up7/p06-hashv2-seqlock-undo-pin") == (
        "up7/p06",
        frozenset({"p2"}),
    )

    # 2. Explicit sanctioned ABI branch allowlist (rejects arbitrary up<N>/pr-abi-<M>)
    assert agent_mr_review._resolve_v3_pillar_scope("up4/pr-abi-2") == ("up4/pr-abi-2", None)
    assert agent_mr_review._resolve_v3_pillar_scope("PR-ABI-2") == ("up4/pr-abi-2", None)
    assert agent_mr_review._resolve_v3_pillar_scope("up3/p00-abi-up3-foundation") == (
        "up3/p00-abi-up3-foundation",
        None,
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up6/p00-abi-up6-foundation") == (
        "up6/p00-abi-up6-foundation",
        None,
    )
    assert agent_mr_review._resolve_v3_pillar_scope("up2/p02-moe-mr1-mr2-w2persist") == (
        "up2/p02-moe-mr1-mr2-w2persist",
        None,
    )
    for bad_branch in (
        "up7/pr-abi-3",
        "up8/pr-abi-2",
        "up1/pr-abi-foo",
        "up8/p01-bad",
        "up1/multi-pillar",
        "up3/p06-unlisted",
        "up7/p99-unlisted",
    ):
        assert agent_mr_review._resolve_v3_pillar_scope(bad_branch) == (None, None)

    # 3. Substantive ABI diff enforcement: real decl passes; comment-only & whitespace-only fail closed
    abi_hdr = agent_mr_review.CANONICAL_V3_ABI_HEADER
    abi_diff = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -10,1 +10,2 @@\n"
        "+struct FooAbi { uint32_t x; };\n"
    )
    comment_only_diff = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -10,2 +10,4 @@\n"
        " uint32_t untouched_context = 0;\n"
        "+// just a comment mentioning uint32_t struct\n"
        "+/* multi-line block\n"
        "+   comment mentioning constexpr */\n"
        "\\ No newline at end of file\n"
    )
    other_file_diff = (
        "diff --git a/omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm "
        "b/omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm\n"
        "@@ -1,1 +1,2 @@\n"
        "+uint32_t local_var = 1;\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(abi_diff) is True
    assert agent_mr_review._has_substantive_abi_diff(comment_only_diff) is False
    assert agent_mr_review._has_substantive_abi_diff(other_file_diff) is False
    # Context block-comment tracking: added comment inside existing /* ... */ is False;
    # deleting /* opener and adding a real decl is True (separate old/new block comment state).
    ctx_comment_diff = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -20,3 +20,4 @@\n"
        " /* existing block\n"
        "+   added doc line mentioning struct uint32_t\n"
        "    still comment\n"
        " */\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(ctx_comment_diff) is False
    replace_comment_with_decl = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -20,2 +20,2 @@\n"
        "-/* old comment\n"
        "+struct RealAbi { uint32_t x; };\n"
        " */\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(replace_comment_with_decl) is True
    # Inline block-comment token separation and string literal containing "/*"
    inline_blk_decl = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -30,1 +30,1 @@\n"
        "+const/*c*/uint32_t/*c*/x = 1;\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(inline_blk_decl) is True
    str_slash_star_ctx = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -40,1 +40,2 @@\n"
        ' const char* p = "a \\"/*\\"";\n'
        "+struct RealAbi2 { uint32_t y; };\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(str_slash_star_ctx) is True
    # C++14 digit separator must NOT open a char literal; u8' char literal MUST still be skipped
    digit_sep_decl = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -50,1 +50,1 @@\n"
        "+foo(1'000); struct Hidden { uint32_t x; };\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(digit_sep_decl) is True
    assert agent_mr_review._strip_block_comment_line("auto c = u8'x'; auto n = 0xFF'00;", False) == (
        "auto c = u8 ; auto n = 0xFF'00;",
        False,
        None,
    )
    assert agent_mr_review._strip_block_comment_line("auto z = u8'0';", False) == ("auto z = u8 ;", False, None)
    assert agent_mr_review._strip_block_comment_line("foo.u8'0';", False) == ("foo.u8 ;", False, None)
    # Multi-line C++ raw string literal and unmatched leading */ closing pre-existing comment
    raw_str_diff = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -70,1 +70,4 @@\n"
        '+R"tok(\n'
        "+struct FakeInRaw { uint32_t x; };\n"
        '+)tok"\n'
        "+// Real letter R outside raw string\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(raw_str_diff) is False
    unmatched_close_comment = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -80,1 +80,1 @@\n"
        "+doc comment mentioning struct uint32_t */\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(unmatched_close_comment) is False
    unmatched_close_then_decl = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -85,1 +85,1 @@\n"
        "+doc comment */ struct RealAfterClose { uint32_t x; };\n"
    )
    assert agent_mr_review._has_substantive_abi_diff(unmatched_close_then_decl) is True
    assert agent_mr_review._strip_block_comment_line("int R = 1;", False) == ("int R = 1;", False, None)
    # Valid prefixes (u, U, L, u8), arbitrary C++20 d-char-seq (===), and invalid prefix (fooR")
    assert agent_mr_review._has_substantive_abi_diff(
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n--- a/{abi_hdr}\n+++ b/{abi_hdr}\n@@ -90,1 +90,2 @@\n"
        '+fooR"(\n+struct RealAfterBadPrefix { uint32_t x; };\n'
    ) is True
    assert agent_mr_review._has_substantive_abi_diff(
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n--- a/{abi_hdr}\n+++ b/{abi_hdr}\n@@ -91,1 +91,1 @@\n"
        '+u8R"(struct FakeU8 { uint32_t x; };)"\n'
    ) is False
    assert agent_mr_review._has_substantive_abi_diff(
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n--- a/{abi_hdr}\n+++ b/{abi_hdr}\n@@ -92,1 +92,1 @@\n"
        '+LR"(struct FakeL { uint32_t x; };)"\n'
    ) is False
    assert agent_mr_review._has_substantive_abi_diff(
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n--- a/{abi_hdr}\n+++ b/{abi_hdr}\n@@ -93,1 +93,1 @@\n"
        '+R"===(struct FakeEq { uint32_t x; };)==="\n'
    ) is False
    for hex_flt_line in (
        "+double a = 0x1.a'bp0;\n",
        "+double b = 0x.a'bp0;\n",
        "+double c = 0x1.fp3'0;\n",
        "+double d = .5'0;\n",
    ):
        hf_diff = (
            f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
            f"--- a/{abi_hdr}\n"
            f"+++ b/{abi_hdr}\n"
            "@@ -60,1 +60,1 @@\n"
            f"{hex_flt_line}"
        )
        assert agent_mr_review._has_substantive_abi_diff(hf_diff) is True
        assert "'" in agent_mr_review._strip_block_comment_line(hex_flt_line[1:], False)[0]
    for kw_char_line in (
        "+case'a': struct Hidden { uint32_t x; };\n",
        "+foo(sizeof'0'); struct Hidden { uint32_t x; };\n",
    ):
        kw_diff = (
            f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
            f"--- a/{abi_hdr}\n"
            f"+++ b/{abi_hdr}\n"
            "@@ -55,1 +55,1 @@\n"
            f"{kw_char_line}"
        )
        assert agent_mr_review._has_substantive_abi_diff(kw_diff) is True

    pr_abi2_files = [
        abi_hdr,
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
        "tests/test_pr_abi_2.py",
        "formal/audit_real_code.py",
    ]
    assert agent_mr_review.deterministic_review(pr_abi2_files, abi_diff, pillar_scope="up4/pr-abi-2")["ok"] is True
    comment_fail = agent_mr_review.deterministic_review(pr_abi2_files, comment_only_diff, pillar_scope="up4/pr-abi-2")
    assert comment_fail["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in comment_fail["findings"])

    # Unsanctioned up7/pr-abi-3 falls back to legacy single-subsystem rule and fails closed
    unsanctioned_abi = agent_mr_review.deterministic_review(pr_abi2_files, abi_diff, pillar_scope="up7/pr-abi-3")
    assert unsanctioned_abi["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in unsanctioned_abi["findings"])

    # 4. Tight per-Pillar scoping blocks cross-Pillar leaks within the same UP campaign
    up5_p03_ok = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
            "tests/test_up5.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up5/p03-dflash2",
    )
    assert up5_p03_ok["ok"] is True

    # up5/p03 only allows p9 (NOT p7 codecs or p5 indexer!)
    up5_p03_leak = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
            "tests/test_up5.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up5/p03-dflash2",
    )
    assert up5_p03_leak["ok"] is False
    assert any(
        f["rule"] == "SINGLE_PILLAR_VIOLATION" and "['p5', 'p7']" in f["detail"]
        for f in up5_p03_leak["findings"]
    )

    # up7/p06 only allows p2 (NOT p1 runtime)
    up7_p06_leak = agent_mr_review.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
            "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
            "tests/test_up7.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up7/p06-hashv2-seqlock-undo-pin",
    )
    assert up7_p06_leak["ok"] is False
    assert any(
        f["rule"] == "SINGLE_PILLAR_VIOLATION" and "['p1']" in f["detail"]
        for f in up7_p06_leak["findings"]
    )


def test_verify_proof_mutations_gpu_marker_detection_and_mixed_files(monkeypatch, tmp_path: Path) -> None:
    """Gate 4 AST GPU marker detection handles nested classes, deletes, mutations, and mixed CPU/GPU files."""

    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = pytest.mark.gpu\ndef test_a(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = [pytest.mark.gpu()]\ndef test_a(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("@pytest.mark.gpu\ndef test_a(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("@pytest.mark.gpu\nclass TestG:\n    def test_a(self): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("def test_cpu(): assert 1\n")) is False
    # Negative edge cases: comments/strings, mixed GPU+unmarked class, fake.mark.gpu
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse('# pytestmark = pytest.mark.gpu\ns = "@pytest.mark.gpu"\ndef test_cpu(): assert 1\n')) is False
    assert (
        verify_proof_mutations._is_gpu_marked_test_file(
            ast.parse("@pytest.mark.gpu\ndef test_g(): assert 1\nclass TestCpu:\n    def test_c(self): assert 1\n")
        )
        is False
    )
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("@fake.mark.gpu\ndef test_g(): assert 1\n")) is False
    assert (
        verify_proof_mutations._is_gpu_marked_test_file(
            ast.parse("pytestmark = pytest.mark.gpu\npytestmark = []\ndef test_cpu(): assert 1\n")
        )
        is False
    )
    # Nested unmarked class inside a GPU-marked file (and inside a GPU-marked outer class)
    assert (
        verify_proof_mutations._is_gpu_marked_test_file(
            ast.parse(
                "@pytest.mark.gpu\n"
                "def test_g(): assert 1\n"
                "class TestOuter:\n"
                "    @pytest.mark.gpu\n"
                "    def test_outer_gpu(self): assert 1\n"
                "    class TestInner:\n"
                "        def test_inner_cpu(self): assert 1\n"
            )
        )
        is False
    )
    assert (
        verify_proof_mutations._is_gpu_marked_test_file(
            ast.parse(
                "@pytest.mark.gpu\n"
                "class TestOuter:\n"
                "    class TestInner:\n"
                "        def test_inner_inherited(self): assert 1\n"
            )
        )
        is True
    )
    # del pytestmark, subscript/method/AugAssign/conditional mutations reset module_gpu fail-closed
    for mut_src in (
        "pytestmark = pytest.mark.gpu\ndel pytestmark\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndel pytestmark[0]\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\npytestmark.clear()\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\npytestmark[:] = []\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\npytestmark *= 0\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nif flag:\n    del pytestmark\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nif flag:\n    pytestmark = []\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nif flag:\n    pytestmark += [pytest.mark.slow]\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndel (pytestmark, other)\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\npytestmark[0], x = None, 1\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\npytestmark, x = [], 1\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\n[*pytestmark] = []\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nmatch flag:\n    case _:\n        del pytestmark\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nmatch flag:\n    case pytestmark:\n        pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nmatch flag:\n    case [*pytestmark]:\n        pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nmatch flag:\n    case {**pytestmark}:\n        pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nfor pytestmark in [[]]:\n    pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nwith ctx() as pytestmark:\n    pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ntry:\n    pass\nexcept Exception as pytestmark:\n    pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nif (pytestmark := []):\n    pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\n_ = (pytestmark := [])\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\n(pytestmark := [])\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\n[(pytestmark := []) for _ in [1]]\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nimport math as pytestmark\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nfrom math import sin as pytestmark\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndef pytestmark(): pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nclass pytestmark: pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nif True:\n    def pytestmark(): pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndef helper(x=(pytestmark := [])): pass\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndef helper(x: (pytestmark := [])) -> int: return 1\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\ndef helper() -> (pytestmark := []): return 1\ndef test_c(): assert 1\n",
        "pytestmark = [pytest.mark.gpu]\nclass C(base := (pytestmark := [])): pass\ndef test_c(): assert 1\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\ndef test_cpu(x: (pytestmark := [])) -> int: assert 2\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\nclass TestCpu(base := (pytestmark := [])):\n    def test_cpu(self): assert 2\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\nif True:\n    def test_cpu_if(): assert 2\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\nif False:\n    pass\nelse:\n    def test_cpu_else(): assert 2\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\ntry:\n    pass\nexcept Exception:\n    def test_cpu_exc(): assert 2\nfinally:\n    def test_cpu_fin(): assert 3\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\nmatch flag:\n    case _:\n        class TestCpuMatch:\n            def test_m(self): assert 2\n",
        "@pytest.mark.gpu\ndef test_gpu(): assert 1\nfor _ in [1]:\n    with ctx():\n        def test_nested_cf(): assert 2\n",
    ):
        assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse(mut_src)) is False

    if sys.version_info >= (3, 12):
        assert (
            verify_proof_mutations._is_gpu_marked_test_file(
                ast.parse("pytestmark = [pytest.mark.gpu]\ntype pytestmark = int\ndef test_c(): assert 1\n")
            )
            is False
        )
        assert (
            verify_proof_mutations._is_gpu_marked_test_file(
                ast.parse("pytestmark = [pytest.mark.gpu]\nif True:\n    type pytestmark = int\ndef test_c(): assert 1\n")
            )
            is False
        )

    # Non-pytestmark delete / attribute call / non-matching target / safe nested if stay neutral
    assert (
        verify_proof_mutations._is_gpu_marked_test_file(
            ast.parse(
                "pytestmark = pytest.mark.gpu\n"
                "del other\n"
                "del obj.attr\n"
                "obj.x = 1\n"
                "if True:\n"
                "    x = 1\n"
                "def test_g(): assert 1\n"
            )
        )
        is True
    )
    # AnnAssign, bare AnnAssign, AugAssign (+=), Starred unpacking, and mixed CPU/GPU files
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark: object = pytest.mark.gpu\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark: list = [pytest.mark.gpu()]\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = pytest.mark.gpu\npytestmark: object\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = [pytest.mark.gpu]\npytestmark += [pytest.mark.slow]\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = [pytest.mark.gpu]\npytestmark = [*pytestmark, pytest.mark.slow]\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = [*other]\ndef test_c(): assert 1\n")) is False
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = [*other, pytest.mark.gpu]\ndef test_g(): assert 1\n")) is True
    assert verify_proof_mutations._is_gpu_marked_test_file(ast.parse("pytestmark = pytest.mark.gpu\npytestmark = pytestmark + [pytest.mark.slow]\ndef test_g(): assert 1\n")) is True

    mixed_src = (
        "import pytest\n"
        "@pytest.mark.gpu\n"
        "def test_gpu_fn():\n"
        "    assert 1 == 1\n"
        "@pytest.mark.gpu\n"
        "class TestGpu:\n"
        "    def test_gpu_m(self):\n"
        "        assert 2 == 2\n"
        "class TestMixed:\n"
        "    @pytest.mark.gpu\n"
        "    def test_gpu_inner(self):\n"
        "        assert 3 == 3\n"
        "    def test_cpu_inner(self):\n"
        "        assert 4 == 4\n"
        "def test_cpu_fn():\n"
        "    assert 5 == 5\n"
    )
    mixed_tree = ast.parse(mixed_src)
    assert verify_proof_mutations._is_gpu_marked_test_file(mixed_tree) is False
    mixed_muts = verify_proof_mutations._collect_assert_mutations(mixed_src, mixed_tree, None)
    assert [m[0] for m in mixed_muts] == ["assert_invert_Eq_line_14", "assert_invert_Eq_line_16"]
    # Control-flow nested CPU test discovery in _collect_assert_mutations (symmetric with _collect_test_gpu_marks)
    cf_src = (
        "import pytest\n"
        "@pytest.mark.gpu\n"
        "def test_gpu_top():\n"
        "    assert 1 == 1\n"
        "if True:\n"
        "    def test_cpu_in_if():\n"
        "        assert 2 == 2\n"
    )
    cf_muts = verify_proof_mutations._collect_assert_mutations(cf_src, ast.parse(cf_src), None)
    assert [m[0] for m in cf_muts] == ["assert_invert_Eq_line_7"]

    gpu_test_dir = tmp_path / "tests"
    gpu_test_dir.mkdir(exist_ok=True)
    mixed_file = gpu_test_dir / "test_mixed_cpu_gpu.py"
    mixed_file.write_text(mixed_src, encoding="utf-8")
    gpu_test = gpu_test_dir / "test_gpu_only.py"
    gpu_test.write_text("import pytest\npytestmark = pytest.mark.gpu\ndef test_g(): assert 1 == 1\n", encoding="utf-8")
    bad_syn = gpu_test_dir / "test_bad_syn.py"
    bad_syn.write_text("def broken(:\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
        assert verify_proof_mutations.is_gpu_marked_test_path("tests/missing.py") is False
        assert verify_proof_mutations.is_gpu_marked_test_path("tests/test_bad_syn.py") is False
        assert verify_proof_mutations.is_gpu_marked_test_path("tests/test_gpu_only.py") is True
        assert verify_proof_mutations.mutate_python_test("tests/test_gpu_only.py") == []
        mixed_res = verify_proof_mutations.mutate_python_test("tests/test_mixed_cpu_gpu.py", changed_lines={4})
        assert len(mixed_res) == 2
        assert all(r["caught"] is True for r in mixed_res)


def test_gate4_deferred_gpu_tests_gate6_integration(monkeypatch, tmp_path: Path) -> None:
    """Gate 4 main() emits top-level deferred_gpu_tests and Gate 6 still fails closed on skips."""
    gpu_test_dir = tmp_path / "tests"
    gpu_test_dir.mkdir(exist_ok=True)
    gpu_test = gpu_test_dir / "test_gpu_only.py"
    gpu_test.write_text("import pytest\npytestmark = pytest.mark.gpu\ndef test_g(): assert 1 == 1\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
        m.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_gpu_only.py"])
        m.setattr(
            verify_proof_mutations.sys,
            "argv",
            ["verify_proof_mutations.py", "--base-sha", "abc", "--head-sha", "def", "--out", "out/g4.json"],
        )
        assert verify_proof_mutations.main() == 0

    g4_deferred = json.loads((tmp_path / "out/g4.json").read_text(encoding="utf-8"))
    assert g4_deferred["overall_ok"] is True
    assert g4_deferred["deferred_gpu_tests"] == ["tests/test_gpu_only.py"]
    assert g4_deferred["file_mutations"] == []

    # Gate 4 -> Gate 6 integration: deferred_gpu_tests PASSES Gate 6 & renders DEFERRED_GPU,
    # while ANY skipped=True in file_mutations or suites STILL FAILS Gate 6!
    assert generate_merge_report._gate_ok(g4_deferred, required_list_keys=("suites", "file_mutations")) is True
    forged_skip = {
        **g4_deferred,
        "file_mutations": [{"file": "tests/x.py", "mutation": "pytest_missing", "caught": True, "skipped": True}],
    }
    assert generate_merge_report._gate_ok(forged_skip, required_list_keys=("suites", "file_mutations")) is False
    md_out = generate_merge_report.build_markdown_report(
        None,
        None,
        None,
        g4_deferred,
        None,
        {
            "forward_kl_max_nats": {"p50": 0.01, "p90": 0.01, "p99": 0.01, "p99_9": 0.01},
            "reverse_kl_max_nats": {"p50": 0.01, "p90": 0.01, "p99": 0.01, "p99_9": 0.01},
        },
    )
    assert "deferred_gpu=1" in md_out
    assert "DEFERRED_GPU" in md_out


def test_clang_tidy_macos_sdk_isysroot_cross_platform(monkeypatch, tmp_path: Path) -> None:
    """Ensure gate0_sast._run_clang_tidy_check passes -isysroot <sdk> on darwin even when run on Linux."""

    fake_sdk = tmp_path / "FakeMacOS.sdk"
    seen_cmds: list[list[str]] = []

    def _fake_run_tool_check(*, build_cmd, files, tool_name, **_kw):
        seen_cmds.append(build_cmd(f"/usr/bin/{tool_name}"))
        return {
            "ok": True,
            "skipped": False,
            "status": "PASS",
            "tool": tool_name,
            "files_checked": len(files),
            "errors": [],
        }

    monkeypatch.setattr(gate0_sast.sys, "platform", "darwin")
    monkeypatch.setattr(gate0_sast, "_find_macos_sdk", lambda: fake_sdk)
    monkeypatch.setattr(gate0_sast, "_locate_nanobind_includes", lambda: [])
    monkeypatch.setattr(gate0_sast, "_run_tool_check", _fake_run_tool_check)

    res = gate0_sast._run_clang_tidy_check(
        ["omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"],
        tmp_path,
    )
    assert res["ok"] is True
    idx = seen_cmds[0].index("-isysroot")
    assert seen_cmds[0][idx + 1] == str(fake_sdk)


def test_has_substantive_abi_diff_full_file_mid_comment_and_raw_string(monkeypatch, tmp_path: Path) -> None:
    """Full-file ABI stripping defeats mid-comment and mid-raw-string hunk bypasses."""
    abi_hdr = agent_mr_review.CANONICAL_V3_ABI_HEADER

    # Mid-block-comment edit where a 3-line hunk cannot see the opening /*
    base_blk = (
        "/* header doc\n"
        " * line 2\n"
        " * line 3\n"
        " * line 4\n"
        " * line 5\n"
        " * line 6\n"
        " * line 7\n"
        " */\n"
        "struct Real { uint32_t x; };\n"
    )
    head_blk = base_blk.replace(" * line 5\n", " struct Fake { uint32_t x; };\n")
    hunk_only = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -4,3 +4,3 @@\n"
        " * line 4\n"
        "- * line 5\n"
        "+ struct Fake { uint32_t x; };\n"
        " * line 6\n"
    )
    assert agent_mr_review._strip_cpp_file_lines(head_blk)[-1] == "struct Real { uint32_t x; };"
    assert agent_mr_review._strip_cpp_file_lines(head_blk)[4] == ""
    assert agent_mr_review._has_substantive_abi_diff(
        hunk_only,
        base_contents=base_blk,
        head_contents=head_blk,
    ) is False

    # Mid-raw-string edit where a 3-line hunk cannot see R"doc(
    base_raw = (
        'constexpr const char* kDoc = R"doc(\n'
        "line 2\n"
        "line 3\n"
        "line 4\n"
        "line 5\n"
        "line 6\n"
        "line 7\n"
        ')doc";\n'
        "struct Real { uint32_t x; };\n"
    )
    head_raw = base_raw.replace("line 5\n", "struct Fake { uint32_t x; };\n")
    assert agent_mr_review._has_substantive_abi_diff(
        hunk_only,
        base_contents=base_raw,
        head_contents=head_raw,
    ) is False

    # Real ABI declaration change outside comments/raw strings MUST return True
    head_real = base_blk.replace(
        "struct Real { uint32_t x; };\n",
        "struct Real { uint64_t x; };\n",
    )
    assert agent_mr_review._has_substantive_abi_diff(
        "",
        base_contents=base_blk,
        head_contents=head_real,
    ) is True

    # Backslash line continuations in // comments and string literals must NOT satisfy ABI check
    base_cont = "struct Keep { uint32_t k; };\n"
    head_line_cont = base_cont + "// note \\\nstruct FakeLineCont { uint32_t x; };\n"
    base_str_cont = base_cont + 'const char *s = "a \\\nold text";\n'
    head_str_cont = base_cont + 'const char *s = "a \\\nstruct FakeStrCont { uint32_t x; };";\n'
    hunk_line_cont = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -1,1 +1,3 @@\n"
        " struct Keep { uint32_t k; };\n"
        "+// note \\\n"
        "+struct FakeLineCont { uint32_t x; };\n"
    )
    hunk_str_cont = (
        f"diff --git a/{abi_hdr} b/{abi_hdr}\n"
        f"--- a/{abi_hdr}\n"
        f"+++ b/{abi_hdr}\n"
        "@@ -1,3 +1,3 @@\n"
        ' const char *s = "a \\\n'
        '-old text";\n'
        '+struct FakeStrCont { uint32_t x; };";\n'
    )
    assert agent_mr_review._has_substantive_abi_diff("", base_contents=base_cont, head_contents=head_line_cont) is False
    assert agent_mr_review._has_substantive_abi_diff("", base_contents=base_str_cont, head_contents=head_str_cont) is False
    assert agent_mr_review._has_substantive_abi_diff(hunk_line_cont) is False
    assert agent_mr_review._has_substantive_abi_diff(hunk_str_cont) is False

    # End-to-end main() path fetches full ABI header via git show and blocks mid-comment bypass
    repo = tmp_path / "abi_repo"
    repo.mkdir()
    git_bin = shutil.which("git") or "/usr/bin/git"
    subprocess.run([git_bin, "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run([git_bin, "config", "user.email", "ci@local"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.name", "CI"], cwd=repo, check=True)

    abi_path = repo / abi_hdr
    abi_path.parent.mkdir(parents=True)
    abi_path.write_text(base_blk, encoding="utf-8")
    p3_file = repo / "omlx/native/deepseek_v41_metal41/moe/a.mm"
    p3_file.parent.mkdir(parents=True)
    p3_file.write_text("// base\n", encoding="utf-8")
    p4_file = repo / "omlx/native/deepseek_v41_metal41/dense/b.mm"
    p4_file.parent.mkdir(parents=True)
    p4_file.write_text("// base\n", encoding="utf-8")
    t_file = repo / "tests/test_abi.py"
    t_file.parent.mkdir(parents=True)
    t_file.write_text("def test_ok(): assert 1 == 1\n", encoding="utf-8")
    f_file = repo / "formal/audit_real_code.py"
    f_file.parent.mkdir(parents=True)
    f_file.write_text("# proof\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "-A"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.run([git_bin, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    abi_path.write_text(head_blk, encoding="utf-8")
    p3_file.write_text("// changed\n", encoding="utf-8")
    p4_file.write_text("// changed\n", encoding="utf-8")
    t_file.write_text("def test_ok(): assert 2 == 2\n", encoding="utf-8")
    f_file.write_text("# proof updated\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "-A"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-m", "mid-comment bypass attempt"], cwd=repo, check=True, capture_output=True)
    head_sha = subprocess.run([git_bin, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    monkeypatch.setattr(agent_mr_review, "REPO_ROOT", repo)
    assert agent_mr_review._git_show_file(base_sha, "does/not/exist.h") == ""
    with pytest.raises(RuntimeError, match="git show"):
        agent_mr_review._git_show_file("nonexistent_rev_xyz", abi_hdr)
    with monkeypatch.context() as m:
        m.setattr(
            agent_mr_review.subprocess,
            "run",
            lambda *_a, **_kw: subprocess.CompletedProcess(
                ["git", "show"], 128, "", "fatal: bad object deadbeef"
            ),
        )
        with pytest.raises(RuntimeError, match="bad object"):
            agent_mr_review._git_show_file("deadbeef", abi_hdr)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agent_mr_review.py",
            "--base-sha",
            base_sha,
            "--head-sha",
            head_sha,
            "--pillar",
            "np-v3/abi-base",
            "--skip-agent",
            "--out-json",
            "artifacts/g3_bypass.json",
            "--out-md",
            "artifacts/g3_bypass.md",
        ],
    )
    rc = agent_mr_review.main()
    assert rc == 1
    rep = json.loads((repo / "artifacts/g3_bypass.json").read_text(encoding="utf-8"))
    assert rep["overall_ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in rep["deterministic"]["findings"])

    # Real edit outside comment passes main()
    abi_path.write_text(head_real, encoding="utf-8")
    subprocess.run([git_bin, "add", "-A"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-m", "real abi change"], cwd=repo, check=True, capture_output=True)
    real_sha = subprocess.run([git_bin, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agent_mr_review.py",
            "--base-sha",
            base_sha,
            "--head-sha",
            real_sha,
            "--pillar",
            "np-v3/abi-base",
            "--skip-agent",
            "--out-json",
            "artifacts/g3_real.json",
            "--out-md",
            "artifacts/g3_real.md",
        ],
    )
    assert agent_mr_review.main() == 0
    rep_real = json.loads((repo / "artifacts/g3_real.json").read_text(encoding="utf-8"))
    assert rep_real["overall_ok"] is True


def test_gitlab_ci_parallel_dag_and_sast_macos_tags() -> None:
    """Non-mac-studio Gates (1-Apple, 3, 4, 4-Apple, 5) decouple from mac-studio; Gate 6 requires all 13."""
    yml_path = REPO_ROOT / ".gitlab-ci.yml"
    yml_text = yml_path.read_text(encoding="utf-8")
    parsed = _parse_yaml_strict(yml_text)

    sast_tags = parsed["sast_macos_native"]["tags"]
    assert sast_tags == ["bare-metal", "apple-silicon"]
    assert "mac-studio" not in sast_tags

    apple_cov = parsed["gate1_apple_cpu_coverage"]
    assert apple_cov["stage"] == "gate1_unit_and_compile"
    assert {"macbook", "bare-metal", "apple-silicon"} == set(apple_cov["tags"])
    assert "mac-studio" not in apple_cov["tags"]
    apple_cov_needs = [n["job"] if isinstance(n, dict) else n for n in apple_cov["needs"]]
    assert apple_cov_needs == ["gitleaks_secret_scan"]
    assert "gate1_metal41_objcxx_compile" not in apple_cov_needs
    assert "mac_studio_bench_kld" not in apple_cov_needs

    g1b_needs = [n["job"] if isinstance(n, dict) else n for n in parsed["coverage_and_proof_gap"]["needs"]]
    assert g1b_needs == [
        "unit_and_compile",
        "gate1_apple_cpu_coverage",
        "gate1_metal41_objcxx_compile",
    ]

    for job_name in (
        "agent_proof_review",
        "mutation_proof_check",
        "mutation_proof_check_apple",
        "generate_proof_pipeline",
    ):
        needs = parsed[job_name]["needs"]
        need_jobs = [n["job"] if isinstance(n, dict) else n for n in needs]
        assert need_jobs == ["unit_and_compile"]
        assert "gate1_metal41_objcxx_compile" not in need_jobs
        assert "mac_studio_bench_kld" not in need_jobs

    hr_needs = parsed["human_review_report"]["needs"]
    hr_jobs = {n["job"] if isinstance(n, dict) else n for n in hr_needs}
    expected_upstream = {
        "gitleaks_secret_scan",
        "sast_cross_platform",
        "sast_macos_native",
        "unit_and_compile",
        "gate1_apple_cpu_coverage",
        "gate1_metal41_objcxx_compile",
        "coverage_and_proof_gap",
        "mac_studio_bench_kld",
        "agent_proof_review",
        "mutation_proof_check",
        "mutation_proof_check_apple",
        "generate_proof_pipeline",
        "distributed_fleet_proofs",
    }
    assert len(hr_jobs) == 13
    assert hr_jobs == expected_upstream


def test_agent_mr_review_loads_gate0_sast_without_ci_on_sys_path(monkeypatch) -> None:
    """agent_mr_review loads sibling gate0_sast whether imported as ci.agent_mr_review or directly."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", "import ci.agent_mr_review; assert ci.agent_mr_review._gate0_sast is not None"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Exercise cold-load branch, missing-spec ImportError branch, and failed exec_module cleanup
    saved = sys.modules.pop("gate0_sast", None)
    try:
        loaded = agent_mr_review._load_gate0_sast()
        assert hasattr(loaded, "_extract_c_comment_step")
        assert agent_mr_review._load_gate0_sast() is loaded

        sys.modules.pop("gate0_sast", None)
        monkeypatch.setattr(agent_mr_review.importlib.util, "spec_from_file_location", lambda *_a, **_kw: None)
        with pytest.raises(ImportError, match="cannot load gate0_sast"):
            agent_mr_review._load_gate0_sast()

        class _BoomLoader(importlib.abc.Loader):
            def create_module(self, spec: object) -> None:
                return None

            def exec_module(self, module: object) -> None:
                raise RuntimeError("boom")

        boom_spec = agent_mr_review.importlib.util.spec_from_loader("gate0_sast", _BoomLoader())
        monkeypatch.setattr(agent_mr_review.importlib.util, "spec_from_file_location", lambda *_a, **_kw: boom_spec)
        with pytest.raises(RuntimeError, match="boom"):
            agent_mr_review._load_gate0_sast()
        assert "gate0_sast" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["gate0_sast"] = saved
        else:
            sys.modules.pop("gate0_sast", None)


def _write_cobertura(path: Path, sources: list[str], file_lines: dict[str, list[str]]) -> Path:
    src_xml = "".join(f"<source>{s}</source>" for s in sources)
    cls_xml = ""
    for rel, line_tags in file_lines.items():
        cls_xml += f'<class filename="{rel}" name="m"><lines>{"".join(line_tags)}</lines></class>'
    path.write_text(
        f'<?xml version="1.0" ?><coverage version="1.0"><sources>{src_xml}</sources>'
        f'<packages><package name="p"><classes>{cls_xml}</classes></package></packages></coverage>\n',
        encoding="utf-8",
    )
    return path


def test_apple_cpu_unit_tests_manifest_and_exemption(tmp_path: Path) -> None:
    real_repo = (REPO_ROOT / "ci").resolve().parent
    manifest = real_repo / "ci/apple_cpu_unit_tests.json"
    assert manifest.is_file()
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    assert gate1b_coverage_proof_gap.validate_apple_cpu_unit_tests(manifest, real_repo) == raw

    # Both unit test manifests MUST be locked under ci_security_and_gates (DEV-01)
    ob_map_path = real_repo / "ci/proof_obligation_map.json"
    waivers_path = real_repo / "ci/proof_waivers.json"
    ob_map = json.loads(ob_map_path.read_text(encoding="utf-8"))
    ci_gate = next(o for o in ob_map["obligations"] if o["id"] == "ci_security_and_gates")
    assert "ci/cpu_unit_tests.json" in ci_gate["patterns"]
    assert "ci/apple_cpu_unit_tests.json" in ci_gate["patterns"]
    for manifest_rel in ("ci/cpu_unit_tests.json", "ci/apple_cpu_unit_tests.json"):
        ob_res = gate1b_coverage_proof_gap.evaluate_proof_obligations(
            [manifest_rel], ob_map_path, waivers_path, real_repo
        )
        assert ob_res["ok"] is False, f"{manifest_rel} must require tests/test_ci_*.py updates"

    # Validation accepts valid tests/test_*.py and tests/sub/test_*.py entries
    t1 = tmp_path / "tests/test_apple_a.py"
    t2 = tmp_path / "tests/sub/test_apple_b.py"
    t1.parent.mkdir(parents=True)
    t2.parent.mkdir(parents=True)
    t1.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    t2.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    good = tmp_path / "ci/apple_cpu_unit_tests.json"
    good.parent.mkdir(parents=True)
    good.write_text(json.dumps(["tests/test_apple_a.py", "tests/sub/test_apple_b.py"]), encoding="utf-8")
    assert gate1b_coverage_proof_gap.validate_apple_cpu_unit_tests(good, tmp_path) == [
        "tests/test_apple_a.py",
        "tests/sub/test_apple_b.py",
    ]

    # Validation fails closed on bad manifests and invalid entries
    with pytest.raises(ValueError, match="missing Apple CPU"):
        gate1b_coverage_proof_gap.validate_apple_cpu_unit_tests(tmp_path / "absent.json", tmp_path)
    bad_json = tmp_path / "bad_json.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        gate1b_coverage_proof_gap.validate_apple_cpu_unit_tests(bad_json, tmp_path)
    payload: Any
    for payload in (
        {"tests": []},
        [123],
        [""],
        ["tests\\test_apple_a.py"],
        ["/abs/tests/test_apple_a.py"],
        ["tests/../tests/test_apple_a.py"],
        ["omlx/mod.py"],
        ["tests/helper.py"],
        ["tests/test_apple_a.py", "tests/test_apple_a.py"],
        ["tests/test_missing_xyz.py"],
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            gate1b_coverage_proof_gap.validate_apple_cpu_unit_tests(bad, tmp_path)


def test_gate1b_apple_cov_xml_union_merge_and_cli(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "omlx/apple_mod.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "def fn(x: int) -> int:\n"
        "    if x > 0:\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )
    git_bin = shutil.which("git")
    assert git_bin is not None
    subprocess.run([git_bin, "init", "-q"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.name", "CI"], cwd=repo, check=True)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "README.md"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (repo / "ci").mkdir()
    (repo / "ci/apple_cpu_unit_tests.json").write_text("[]\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests/test_ci_apple_manifest.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(
        [git_bin, "add", "omlx/apple_mod.py", "ci/apple_cpu_unit_tests.json", "tests/test_ci_apple_manifest.py"],
        cwd=repo,
        check=True,
    )
    subprocess.run([git_bin, "commit", "-q", "-m", "add apple mod"], cwd=repo, check=True)
    head_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Pure unit test of merge_cobertura_coverage edge cases
    assert gate1b_coverage_proof_gap.merge_cobertura_coverage(None, None) is None
    only_a = {"a.py": {1: {"hits": 2, "branches_cov": 1, "branches_total": 2, "missing_branches": {"3"}}}}
    assert gate1b_coverage_proof_gap.merge_cobertura_coverage(only_a, None) == only_a
    assert gate1b_coverage_proof_gap.merge_cobertura_coverage(None, only_a) == only_a

    # Disjoint missing-branches union -> 2/2 (100%); identical missing-branches -> 1/2 (50%)
    xml_cpu = _write_cobertura(
        tmp_path / "cov_cpu.xml",
        [str(repo)],
        {
            "omlx/apple_mod.py": [
                '<line number="1" hits="1"/>',
                '<line number="2" hits="1" branch="true" condition-coverage="50% (1/2)" missing-branches="4"/>',
                '<line number="3" hits="1"/>',
                '<line number="4" hits="0"/>',
            ]
        },
    )
    xml_apple_complementary = _write_cobertura(
        tmp_path / "cov_apple_ok.xml",
        [str(repo)],
        {
            "omlx/apple_mod.py": [
                '<line number="1" hits="1"/>',
                '<line number="2" hits="1" branch="true" condition-coverage="50% (1/2)" missing-branches="3"/>',
                '<line number="3" hits="0"/>',
                '<line number="4" hits="1"/>',
            ]
        },
    )
    xml_apple_same_miss = _write_cobertura(
        tmp_path / "cov_apple_miss.xml",
        [str(repo)],
        {
            "omlx/apple_mod.py": [
                '<line number="1" hits="1"/>',
                '<line number="2" hits="1" branch="true" condition-coverage="50% (1/2)" missing-branches="4"/>',
                '<line number="3" hits="1"/>',
                '<line number="4" hits="0"/>',
            ]
        },
    )
    merged_ok = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        gate1b_coverage_proof_gap.parse_cobertura_xml(xml_cpu, repo),
        gate1b_coverage_proof_gap.parse_cobertura_xml(xml_apple_complementary, repo),
    )
    assert merged_ok is not None
    assert merged_ok["omlx/apple_mod.py"][2]["branches_cov"] == 2
    assert merged_ok["omlx/apple_mod.py"][2]["branches_total"] == 2
    assert merged_ok["omlx/apple_mod.py"][4]["hits"] == 1

    merged_same = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        gate1b_coverage_proof_gap.parse_cobertura_xml(xml_cpu, repo),
        gate1b_coverage_proof_gap.parse_cobertura_xml(xml_apple_same_miss, repo),
    )
    assert merged_same is not None
    assert merged_same["omlx/apple_mod.py"][2]["branches_cov"] == 1
    assert merged_same["omlx/apple_mod.py"][4]["hits"] == 0

    # Fallback merge when missing-branches attribute is omitted or branches_total differs
    m_nob = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        {"a.py": {5: {"hits": 0, "branches_cov": 0, "branches_total": 0}}},
        {"a.py": {5: {"hits": 1, "branches_cov": 1, "branches_total": 2, "missing_branches": {"9"}}}},
    )
    assert m_nob is not None and m_nob["a.py"][5]["branches_total"] == 2
    m_nob_rev = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        {"a.py": {5: {"hits": 1, "branches_cov": 1, "branches_total": 2, "missing_branches": {"9"}}}},
        {"a.py": {5: {"hits": 0, "branches_cov": 0, "branches_total": 0}}},
    )
    assert m_nob_rev is not None and m_nob_rev["a.py"][5]["branches_total"] == 2
    m_diff_tot = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        {"a.py": {5: {"hits": 1, "branches_cov": 2, "branches_total": 4, "missing_branches": {"6", "7"}}}},
        {"a.py": {5: {"hits": 2, "branches_cov": 1, "branches_total": 2, "missing_branches": {"8"}}}},
    )
    assert m_diff_tot is not None and m_diff_tot["a.py"][5]["branches_total"] == 4
    assert m_diff_tot["a.py"][5]["branches_cov"] == 2
    m_diff_tot_rev = gate1b_coverage_proof_gap.merge_cobertura_coverage(
        {"a.py": {5: {"hits": 2, "branches_cov": 1, "branches_total": 2, "missing_branches": {"8"}}}},
        {"a.py": {5: {"hits": 1, "branches_cov": 2, "branches_total": 4, "missing_branches": {"6", "7"}}}},
    )
    assert m_diff_tot_rev is not None and m_diff_tot_rev["a.py"][5]["branches_total"] == 4
    assert m_diff_tot_rev["a.py"][5]["missing_branches"] == {"6", "7"}

    th = REPO_ROOT / "ci/coverage_thresholds.json"
    ob = REPO_ROOT / "ci/proof_obligation_map.json"
    wv = REPO_ROOT / "ci/proof_waivers.json"
    # Without apple_cov_xml -> fails both line (75% < 85%) and branch (50% < 75%)
    rep_cpu_only = gate1b_coverage_proof_gap.evaluate_diff(
        base_sha=base_sha,
        head_sha=head_sha,
        repo_root=repo,
        cov_xml=xml_cpu,
        thresholds_path=th,
        obligation_map_path=ob,
        waivers_path=wv,
    )
    assert rep_cpu_only["overall_ok"] is False
    # With complementary apple_cov_xml -> passes at 100% line & 100% branch
    rep_merged_ok = gate1b_coverage_proof_gap.evaluate_diff(
        base_sha=base_sha,
        head_sha=head_sha,
        repo_root=repo,
        cov_xml=xml_cpu,
        apple_cov_xml=xml_apple_complementary,
        thresholds_path=th,
        obligation_map_path=ob,
        waivers_path=wv,
    )
    assert rep_merged_ok["overall_ok"] is True
    assert rep_merged_ok["python_diff_coverage"]["standard_line_pct"] == 100.0
    assert rep_merged_ok["python_diff_coverage"]["standard_branch_pct"] == 100.0
    # With identical uncovered apple_cov_xml -> STILL fails (no threshold weakening!)
    rep_merged_fail = gate1b_coverage_proof_gap.evaluate_diff(
        base_sha=base_sha,
        head_sha=head_sha,
        repo_root=repo,
        cov_xml=xml_cpu,
        apple_cov_xml=xml_apple_same_miss,
        thresholds_path=th,
        obligation_map_path=ob,
        waivers_path=wv,
    )
    assert rep_merged_fail["overall_ok"] is False
    # Malformed apple_cov_xml fails closed loudly
    bad_xml = tmp_path / "bad_apple.xml"
    bad_xml.write_text("<not-coverage/>", encoding="utf-8")
    rep_bad_xml = gate1b_coverage_proof_gap.evaluate_diff(
        base_sha=base_sha,
        head_sha=head_sha,
        repo_root=repo,
        cov_xml=xml_cpu,
        apple_cov_xml=bad_xml,
        thresholds_path=th,
        obligation_map_path=ob,
        waivers_path=wv,
    )
    assert rep_bad_xml["overall_ok"] is False
    assert any("invalid Apple Cobertura XML" in f for f in rep_bad_xml["failures"])

    # Invalid ci/apple_cpu_unit_tests.json fails closed inside evaluate_diff
    (repo / "ci/apple_cpu_unit_tests.json").write_text('{"bad": true}\n', encoding="utf-8")
    rep_bad_manifest = gate1b_coverage_proof_gap.evaluate_diff(
        base_sha=base_sha,
        head_sha=head_sha,
        repo_root=repo,
        cov_xml=xml_cpu,
        apple_cov_xml=xml_apple_complementary,
        thresholds_path=th,
        obligation_map_path=ob,
        waivers_path=wv,
    )
    assert rep_bad_manifest["overall_ok"] is False
    assert any("apple_cpu_unit_tests.json" in f for f in rep_bad_manifest["failures"])


def test_gitlab_ci_apple_cov_wiring_and_gate4_linux_skip(tmp_path: Path, monkeypatch) -> None:
    parsed = _parse_yaml_strict((REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))
    g1_apple = parsed["gate1_apple_cpu_coverage"]
    assert "artifacts/coverage_apple.xml" in g1_apple["artifacts"]["paths"]
    assert "macbook" in g1_apple["tags"] and "mac-studio" not in g1_apple["tags"]
    script_joined = "\n".join(g1_apple["script"])
    assert "CI_VENV_PYTHON" in script_joined
    assert "ci/apple_cpu_unit_tests.json" in script_joined
    assert "validate_apple_cpu_unit_tests" in script_joined
    assert "not gpu" in script_joined
    assert "artifacts/coverage_apple.xml" in script_joined
    assert '"coverage", "run"' in script_joined
    assert '"--branch"' in script_joined
    assert '"--source=omlx,scripts,ci,formal"' in script_joined
    assert '"-m", "pytest"' in script_joined
    assert '"coverage", "xml"' in script_joined
    assert "--cov=" not in script_joined
    assert "--cov-branch" not in script_joined
    assert "eval " not in script_joined

    g1_native = parsed["gate1_metal41_objcxx_compile"]
    assert "artifacts/coverage_apple.xml" not in g1_native["artifacts"]["paths"]
    assert "coverage_apple.xml" not in "\n".join(g1_native["script"])

    g1b = parsed["coverage_and_proof_gap"]
    assert any("--apple-cov-xml artifacts/coverage_apple.xml" in line for line in g1b["script"])

    # verify_proof_mutations skips Apple CPU manifest entries on Linux only
    assert verify_proof_mutations.load_apple_cpu_unit_tests(tmp_path / "missing.json") == set()
    m_path = tmp_path / "apple_cpu_unit_tests.json"
    m_path.write_text(json.dumps(["tests/test_mlx_cpu.py"]), encoding="utf-8")
    apple_set = verify_proof_mutations.load_apple_cpu_unit_tests(m_path)
    assert apple_set == {"tests/test_mlx_cpu.py"}
    assert verify_proof_mutations.should_skip_apple_cpu_test_on_host("tests/test_mlx_cpu.py", apple_set, platform="linux") is True
    assert verify_proof_mutations.should_skip_apple_cpu_test_on_host("tests/test_other_cpu.py", apple_set, platform="linux") is False
    assert verify_proof_mutations.should_skip_apple_cpu_test_on_host("tests/test_mlx_cpu.py", apple_set, platform="darwin") is False

    bad_m = tmp_path / "bad_apple.json"
    bad_m.write_text(json.dumps({"tests": ["tests/test_x.py"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        verify_proof_mutations.load_apple_cpu_unit_tests(bad_m)

    # Exercise verify_proof_mutations.main() deferring an Apple CPU test on non-darwin
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
    (tmp_path / "ci").mkdir(exist_ok=True)
    (tmp_path / "ci/apple_cpu_unit_tests.json").write_text(json.dumps(["tests/test_mlx_cpu.py"]), encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_mlx_cpu.py").write_text("def test_a():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_mlx_cpu.py"])
    monkeypatch.setattr(verify_proof_mutations.sys, "platform", "linux")
    out_g4 = tmp_path / "g4.json"
    monkeypatch.setattr(sys, "argv", ["verify_proof_mutations.py", "--out", str(out_g4)])
    assert verify_proof_mutations.main() == 0
    g4_rep = json.loads(out_g4.read_text(encoding="utf-8"))
    assert g4_rep["deferred_apple_cpu_tests"] == ["tests/test_mlx_cpu.py"]
    assert g4_rep["file_mutations"] == []


def test_gate4_apple_cpu_only_mode_and_gitlab_ci_wiring(tmp_path: Path, monkeypatch) -> None:
    # 1. .gitlab-ci.yml defines mutation_proof_check_apple (fail-closed) and wires into human_review_report
    parsed = _parse_yaml_strict((REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))
    job = parsed["mutation_proof_check_apple"]
    assert job["stage"] == "gate4_mutation_proof_check"
    assert job["allow_failure"] is False
    assert {"macbook", "apple-silicon"}.issubset(set(job["tags"]))
    assert "artifacts/gate4_mutations_apple.json" in job["artifacts"]["paths"]
    job_script = "\n".join(job["script"])
    assert "ci/verify_proof_mutations.py --only-apple-cpu-manifest" in job_script
    assert "artifacts/gate4_mutations_apple.json" in job_script
    assert "CI_PYTEST_BIN" in job_script
    assert "eval " not in job_script

    hr = parsed["human_review_report"]
    hr_needs = {n["job"] if isinstance(n, dict) else n for n in hr["needs"]}
    assert "mutation_proof_check_apple" in hr_needs
    assert any(
        "--gate4-apple-json artifacts/gate4_mutations_apple.json" in line
        for line in hr["script"]
    )

    # 2. --only-apple-cpu-manifest with 0 changed Apple-CPU files exits 0 cleanly
    pytest_shim = tmp_path / "pytest_shim.sh"
    pytest_shim.write_text(f"#!/bin/sh\nexec {sys.executable} -m pytest \"$@\"\n", encoding="utf-8")
    pytest_shim.chmod(0o755)
    monkeypatch.setenv("CI_PYTEST_BIN", str(pytest_shim))
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
    (tmp_path / "ci").mkdir(exist_ok=True)
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "ci/apple_cpu_unit_tests.json").write_text(
        json.dumps(["tests/test_mlx_cpu.py", "tests/test_mlx_bad.py", "tests/test_mlx_gpu.py"]),
        encoding="utf-8",
    )
    (tmp_path / "tests/test_other.py").write_text("def test_o():\n    assert 1 == 1\n", encoding="utf-8")
    monkeypatch.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_other.py"])
    out_empty = tmp_path / "g4_apple_empty.json"
    monkeypatch.setattr(
        sys, "argv", ["verify_proof_mutations.py", "--only-apple-cpu-manifest", "--out", str(out_empty)]
    )
    assert verify_proof_mutations.main() == 0
    rep_empty = json.loads(out_empty.read_text(encoding="utf-8"))
    assert rep_empty["gate"] == "gate4_mutations_apple"
    assert rep_empty["overall_ok"] is True
    assert rep_empty["apple_cpu_only"] is True
    assert rep_empty["changed_proof_and_test_files"] == []
    assert rep_empty["file_mutations"] == []
    assert rep_empty["suites"] == []

    # 3. Changed Apple-CPU test runs full baseline + AST mutation check and catches mutations
    (tmp_path / "tests/test_mlx_cpu.py").write_text(
        "def test_ok():\n    assert 2 + 2 == 4\n", encoding="utf-8"
    )
    monkeypatch.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_mlx_cpu.py"])
    out_ok = tmp_path / "g4_apple_ok.json"
    monkeypatch.setattr(
        sys, "argv", ["verify_proof_mutations.py", "--only-apple-cpu-manifest", "--out", str(out_ok)]
    )
    assert verify_proof_mutations.main() == 0
    rep_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert rep_ok["overall_ok"] is True
    assert rep_ok["changed_proof_and_test_files"] == ["tests/test_mlx_cpu.py"]
    assert len(rep_ok["file_mutations"]) == 1
    assert rep_ok["file_mutations"][0]["caught"] is True

    # 4. Escaped/broken baseline fails closed
    (tmp_path / "tests/test_mlx_bad.py").write_text(
        "def test_bad():\n    return 1\n", encoding="utf-8"
    )
    monkeypatch.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_mlx_bad.py"])
    out_fail = tmp_path / "g4_apple_fail.json"
    monkeypatch.setattr(
        sys, "argv", ["verify_proof_mutations.py", "--only-apple-cpu-manifest", "--out", str(out_fail)]
    )
    assert verify_proof_mutations.main() == 1
    rep_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert rep_fail["overall_ok"] is False
    assert rep_fail["file_mutations"][0]["caught"] is False

    # 5. GPU-marked file listed in ci/apple_cpu_unit_tests.json fails closed
    (tmp_path / "tests/test_mlx_gpu.py").write_text(
        "import pytest\npytestmark = pytest.mark.gpu\ndef test_g():\n    assert 1 == 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_proof_mutations, "_changed_files", lambda _b, _h: ["tests/test_mlx_gpu.py"])
    out_gpu = tmp_path / "g4_apple_gpu.json"
    monkeypatch.setattr(
        sys, "argv", ["verify_proof_mutations.py", "--only-apple-cpu-manifest", "--out", str(out_gpu)]
    )
    assert verify_proof_mutations.main() == 1
    rep_gpu = json.loads(out_gpu.read_text(encoding="utf-8"))
    assert rep_gpu["overall_ok"] is False
    assert rep_gpu["file_mutations"][0]["mutation"] == "gpu_marked_in_apple_cpu_manifest"


def test_gate6_report_requires_gate4_apple_json_when_provided(tmp_path: Path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    thresholds = tmp_path / "kld_thresholds.json"
    thresholds.write_text(
        json.dumps(
            {
                "status": "test",
                "dataset": {"name": "ds", "min_tokens": 100},
                "forward_kl_max_nats": {"p50": 1, "p90": 1, "p99": 1, "p99_9": 1},
                "reverse_kl_max_nats": {"p50": 1, "p90": 1, "p99": 1, "p99_9": 1},
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "gate0_gitleaks.json").write_text(
        json.dumps(
            {
                "overall_ok": True,
                "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
                "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
                "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
            }
        ),
        encoding="utf-8",
    )
    for fn, mode in (("gate0_sast_cpu.json", "cross-platform"), ("gate0_sast_macos.json", "macos-native")):
        (artifacts / fn).write_text(
            json.dumps(
                {
                    "overall_ok": True,
                    "mode": mode,
                    "checks": {"suppression_audit": {"ok": True, "skipped": False}},
                    "failures": [],
                }
            ),
            encoding="utf-8",
        )
    (artifacts / "gate1_unit_compile.json").write_text(
        json.dumps(
            {
                "overall_ok": True,
                "weight_free_guard": {"ok": True, "skipped": False},
                "py_compile": {"ok": True, "skipped": False, "files_compiled": 1},
                "pytest_cpu": {"ok": True, "skipped": False},
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "gate1_metal41_objcxx.json").write_text(
        json.dumps(
            {
                "overall_ok": True,
                "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 1, "shaders_total": 1},
                "metal41_zero_spill": {"ok": True, "skipped": False},
                "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 1},
                "build_ext": {"ok": True, "skipped": False},
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "gate1b_coverage_proof_gap.json").write_text(
        json.dumps(
            {
                "overall_ok": True,
                "mode": "active",
                "failures": [],
                "python_diff_coverage": {"ok": True, "skipped": False, "status": "pass"},
                "cpp_objcxx": {"ok": True, "skipped": False, "status": "n/a"},
                "metal_kernels": {"ok": True, "skipped": False, "status": "n/a"},
                "js_diff_coverage": {"ok": True, "skipped": False, "status": "n/a"},
                "swift_diff_coverage": {"ok": True, "skipped": False, "status": "n/a"},
                "proof_obligations": {"ok": True, "skipped": False, "status": "pass"},
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "gate2_bench_kld.json").write_text(
        json.dumps({"overall_ok": True, "mode": "live", "failures": []}), encoding="utf-8"
    )
    (artifacts / "gate3_review.json").write_text(
        json.dumps({"overall_ok": True, "agent_review": {"executed": True, "ok": True}}),
        encoding="utf-8",
    )
    (artifacts / "gate4_mutations.json").write_text(
        json.dumps({"overall_ok": True, "suites": [], "file_mutations": []}), encoding="utf-8"
    )
    (artifacts / "gate5_fleet_plan.json").write_text(
        json.dumps({"overall_ok": True, "online_nodes": []}), encoding="utf-8"
    )
    monkeypatch.setattr(generate_merge_report, "REPO_ROOT", tmp_path)
    out_md = tmp_path / "rep.md"
    out_json = tmp_path / "rep.json"
    apple_path = artifacts / "gate4_mutations_apple.json"

    # Missing file -> fails closed
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir",
            "artifacts",
            "--gate4-apple-json",
            "artifacts/gate4_mutations_apple.json",
            "--thresholds",
            "kld_thresholds.json",
            "--out",
            "rep.md",
            "--out-json",
            "rep.json",
        ],
    )
    assert generate_merge_report.main() == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["overall_ok"] is False
    assert json.loads(out_json.read_text(encoding="utf-8"))["gate4_apple_ok"] is False
    assert "4b | Anti-Cheat (Apple CPU) | `MISSING/FAIL`" in out_md.read_text(encoding="utf-8")

    # Failed Apple mutation artifact -> fails closed
    apple_path.write_text(
        json.dumps(
            {
                "overall_ok": False,
                "suites": [],
                "file_mutations": [{"file": "tests/test_a.py", "mutation": "x", "caught": False}],
            }
        ),
        encoding="utf-8",
    )
    assert generate_merge_report.main() == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["overall_ok"] is False
    assert json.loads(out_json.read_text(encoding="utf-8"))["gate4_apple_ok"] is False

    # Passing Apple mutation artifact (via absolute path) -> PASS
    apple_path.write_text(
        json.dumps(
            {
                "overall_ok": True,
                "suites": [],
                "file_mutations": [{"file": "tests/test_a.py", "mutation": "x", "caught": True}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir",
            "artifacts",
            "--gate4-apple-json",
            str(apple_path),
            "--thresholds",
            "kld_thresholds.json",
            "--out",
            "rep.md",
            "--out-json",
            "rep.json",
        ],
    )
    assert generate_merge_report.main() == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["overall_ok"] is True
    assert payload["gate4_apple_ok"] is True
    assert "4b | Anti-Cheat (Apple CPU) | `PASS`" in out_md.read_text(encoding="utf-8")


def test_conftest_gpu_mutex_guard_and_p1_mark_and_rule_e(monkeypatch) -> None:
    """Audit #16 DEV-04 + DEV-06: fail-closed conftest GPU mutex, P1 gpu mark, Rule E negative assert."""
    conftest_path = REPO_ROOT / "tests" / "conftest.py"
    fail_msgs: list[str] = []

    class _FailError(AssertionError):
        pass

    def _fake_fail(msg: str, pytrace: bool = True) -> None:
        fail_msgs.append(msg)
        raise _FailError(msg)

    fake_pytest = types.SimpleNamespace(
        fail=_fake_fail,
        skip=lambda *_a, **_kw: None,
        Item=object,
        fixture=lambda *_a, **_kw: (lambda fn: fn),
        hookimpl=lambda *_a, **_kw: (lambda fn: fn),
        mark=types.SimpleNamespace(),
    )
    fake_mlx_core = types.SimpleNamespace()
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.__dict__["core"] = fake_mlx_core
    stubs = {
        "mlx": fake_mlx,
        "mlx.core": fake_mlx_core,
        "pytest": fake_pytest,
        "omlx._torch_stub": types.SimpleNamespace(install=lambda: None),
        "omlx.patches.m5_gather_qmm": types.SimpleNamespace(apply_m5_gather_qmm_workaround=lambda: None),
        "omlx.request": types.SimpleNamespace(Request=object, SamplingParams=object),
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_test_conftest_gpu_guard", conftest_path)
        assert spec is not None and spec.loader is not None
        conftest_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conftest_mod)
    setup_hook = conftest_mod.pytest_runtest_setup

    class _FakeItem:
        def __init__(self, nodeid: str, is_gpu: bool) -> None:
            self.nodeid = nodeid
            self._is_gpu = is_gpu

        def get_closest_marker(self, name: str) -> object | None:
            return object() if (name == "gpu" and self._is_gpu) else None

    monkeypatch.delenv("OMLX_GPU_MUTEX_HELD", raising=False)
    monkeypatch.delenv("OMLX_ALLOW_UNMUTEXED_GPU", raising=False)

    # Non-GPU test is never blocked
    setup_hook(_FakeItem("tests/test_cpu.py::test_ok", False))
    assert fail_msgs == []

    # GPU test without mutex env vars MUST fail closed
    gpu_item = _FakeItem("tests/test_gpu.py::test_kernel", True)
    try:
        setup_hook(gpu_item)
        raise AssertionError("Expected fail-closed pytest.fail for unmutexed GPU test")
    except _FailError as exc:
        assert "OMLX_GPU_MUTEX_HELD=1" in str(exc)
        assert gpu_item.nodeid in str(exc)
    assert len(fail_msgs) == 1

    # Passes with OMLX_GPU_MUTEX_HELD=1
    monkeypatch.setenv("OMLX_GPU_MUTEX_HELD", "1")
    setup_hook(gpu_item)
    monkeypatch.delenv("OMLX_GPU_MUTEX_HELD", raising=False)

    # Passes with OMLX_ALLOW_UNMUTEXED_GPU=1
    monkeypatch.setenv("OMLX_ALLOW_UNMUTEXED_GPU", "1")
    setup_hook(gpu_item)
    monkeypatch.delenv("OMLX_ALLOW_UNMUTEXED_GPU", raising=False)

    # P1 live-GPU runtime suite is explicitly marked gpu
    p1_src = (REPO_ROOT / "tests" / "test_v3_p1_metal41_runtime.py").read_text(encoding="utf-8")
    assert "pytestmark = pytest.mark.gpu" in p1_src

    # Audit #16 DEV-06: Rule E allows negative assertions while still catching real skips / except:pass
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in src') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except("assert 'pytest.mark.skip' not in text") is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except("# pytest.mark.skip comment") is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except("@pytest.mark.skip(reason='broken')") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("@pytest.mark.skipif(True, reason='x')") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("pytest.mark.skipif(True, reason='x')") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skipif" not in src') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in src, "pytest.mark.skipif"') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in src  # pytest.mark.skipif') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in (a if pytest.mark.skipif(True, reason="x") else b)') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("pytest.mark.skip('x')") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("@unittest.skip('x')") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("except: pass") is True

    neg_diff = (
        "diff --git a/tests/test_sample_neg.py b/tests/test_sample_neg.py\n"
        "--- a/tests/test_sample_neg.py\n"
        "+++ b/tests/test_sample_neg.py\n"
        "@@ -1,1 +1,2 @@\n"
        " def test_x():\n"
        '+    assert "pytest.mark.skip" not in "ok"\n'
    )
    neg_res = agent_mr_review.deterministic_review(["tests/test_sample_neg.py"], neg_diff)
    assert not any(f.get("rule") == "WEAKENED_TEST_OR_SWALLOWED_ERR" for f in neg_res["findings"])

    # Audit #17 DEV-04: block chained/bypass single-line skip assertions via AST verification
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in src, "skip found"') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in x; pytest.mark.skip("y")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in x or pytest.mark.skip("y")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in x, pytest.mark.skip("y")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in (x if pytest.mark.skip("y") else z)') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" not in x and (') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "foo" not in x  # pytest.mark.skip') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("# Rule E allows negative assertions while still catching except:pass") is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except("except:pass") is True
    comment_diff = (
        "diff --git a/tests/test_sample_cmt.py b/tests/test_sample_cmt.py\n"
        "--- a/tests/test_sample_cmt.py\n"
        "+++ b/tests/test_sample_cmt.py\n"
        "@@ -1,1 +1,2 @@\n"
        " def test_x():\n"
        "+    # notes about except:pass stay allowed\n"
    )
    cmt_res = agent_mr_review.deterministic_review(["tests/test_sample_cmt.py"], comment_diff)
    assert not any(f.get("rule") == "WEAKENED_TEST_OR_SWALLOWED_ERR" for f in cmt_res["findings"])

    # Audit #17 DEV-01 & DEV-06: verify GPU-marked suites and E402-clean placement
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    for rel in (
        "tests/test_o3b_wt1a_rope_verify_attn.py",
        "tests/test_o3b_wt1b_moe_dense_lmhead.py",
        "tests/test_o3b_wt1e_tree_sam_sched_sse.py",
    ):
        txt = (real_repo / rel).read_text(encoding="utf-8")
        assert "pytestmark = pytest.mark.gpu" in txt, f"Missing GPU marker in {rel}"
    p1_real = (real_repo / "tests" / "test_v3_p1_metal41_runtime.py").read_text(encoding="utf-8")
    assert p1_real.index("from omlx.patches.deepseek_v41.metal41_engine import") < p1_real.index("pytestmark = pytest.mark.gpu")


def test_agent_mr_review_no_tools_prompt_and_dsml_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 3 reminds --no-tools models not to emit DSML XML and retries once on non-JSON output."""
    seen_prompts: list[str] = []
    replies: list[str] = [
        '<｜DSML｜ calls><invoke name="bash"><parameter name="cmd">ls</parameter></invoke></｜DSML｜ calls>',
        '{"approved": true, "summary": "clean after retry", "findings": []}',
    ]

    def _fake_run(argv: Any, **kwargs: Any) -> Any:
        del argv
        seen_prompts.append(str(kwargs.get("input", "")))
        return subprocess.CompletedProcess(["fake-agent"], 0, replies.pop(0), "")

    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", "fake-agent")
    monkeypatch.setattr(agent_mr_review.subprocess, "run", _fake_run)
    res_ok = agent_mr_review.run_headless_agent_review(
        ["ci/agent_mr_review.py", "tests/test_ci_gitlab_fleet.py"],
        "diff --git a/ci/a.py b/ci/a.py\n+x = 1\n",
        require_agent=True,
    )
    assert res_ok["ok"] is True
    assert len(seen_prompts) == 2
    assert "Tools are disabled (--no-tools)" in seen_prompts[0]
    assert "<DSML>" in seen_prompts[0]
    assert "Your previous response emitted non-JSON or tool-call markup" in seen_prompts[1]

    # Both attempts emit non-JSON -> still fail closed
    replies[:] = [
        "<｜DSML｜ calls>bad1",
        "<｜DSML｜ calls>bad2",
    ]
    seen_prompts.clear()
    res_fail = agent_mr_review.run_headless_agent_review(
        ["ci/agent_mr_review.py"],
        "diff --git a/ci/a.py b/ci/a.py\n+x = 1\n",
        require_agent=True,
    )
    assert res_fail["ok"] is False
    assert len(seen_prompts) == 2
    assert "did not contain structured JSON verdict" in res_fail["reason"]

    # Non-zero exit code -> fail closed immediately on attempt 1
    def _fake_nonzero(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del argv, kwargs
        return subprocess.CompletedProcess(["fake-agent"], 2, "partial", "agent boom")

    monkeypatch.setattr(agent_mr_review.subprocess, "run", _fake_nonzero)
    res_nz = agent_mr_review.run_headless_agent_review(
        ["ci/agent_mr_review.py"],
        "diff --git a/ci/a.py b/ci/a.py\n+x = 1\n",
        require_agent=True,
    )
    assert res_nz["ok"] is False
    assert res_nz["executed"] is True
    assert "review agent exited 2 on chunk 1/1" in res_nz["reason"]
    assert "agent boom" in res_nz["raw_output"]


def test_rule_e_self_test_assert_exemption_stays_fail_closed() -> None:
    """Rule E exempts direct _is_forbidden_skip_or_bare_except(<str>) assertions while catching bypasses."""
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("except:pass") is True') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert _is_forbidden_skip_or_bare_except("pytest.mark.skip") is True') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("x") is False; pytest.mark.skip("y")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("x") is False  # pytest.mark.skip') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("x") is False  # except:pass') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("x") is False, "pytest.mark.skip"') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except(pytest.mark.skip("y")) is False') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('pytest.mark.skip("real")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('@pytest.mark.skip(reason="real")') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except("except: pass") is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('"+    # notes about except:pass stay allowed\\n"') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except("'+    assert \"pytest.mark.skip\" not in \"ok\"\\n'") is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('"+    pytest.mark.skip(\\"real\\")\\n"') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('"+    except: pass\\n"') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("pytest.mark.skip", "extra") is False') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert "pytest.mark.skip" is False') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert other_helper("pytest.mark.skip") is False') is True
    assert agent_mr_review._is_forbidden_skip_or_bare_except('assert agent_mr_review._is_forbidden_skip_or_bare_except("@pytest.mark.skipif(True, reason=\'x\')") is True') is False
    assert agent_mr_review._is_forbidden_skip_or_bare_except('msg = "@unittest.skip(reason=1)"') is True
    assert agent_mr_review._has_forbidden_comment_token('("unterminated') is True


def test_ci_requirements_lockfile_present_and_valid() -> None:
    """Audit #23 BOUND-03: pinned CI requirements lockfile exists, parses, and is obligation-locked."""
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    lock_path = real_repo / "ci" / "requirements-ci-lock.txt"
    assert lock_path.is_file()
    raw_lines = [ln.strip() for ln in lock_path.read_text(encoding="utf-8").splitlines()]
    pinned: dict[str, str] = {}
    apt_pkgs: set[str] = set()
    for ln in raw_lines:
        if not ln:
            continue
        if ln.startswith("# apt: "):
            apt_pkgs.add(ln.removeprefix("# apt: ").strip())
            continue
        if ln.startswith("#"):
            continue
        assert "==" in ln, f"Unpinned requirement line: {ln}"
        pkg, ver = ln.split("==", 1)
        assert pkg and ver
        pinned[pkg] = ver
    assert pinned == {
        "mlx": "0.32.5",
        "mlx-lm": "0.32.2",
        "mlx-vlm": "0.8.1",
        "nanobind": "3.1.0",
        "openai-harmony": "0.0.8",
        "pillow": "13.0.0",
        "transformers": "5.25.1",
        "pytest": "9.2.0",
        "pytest-asyncio": "1.5.0",
        "pytest-cov": "7.1.0",
        "coverage": "7.18.0",
    }
    assert apt_pkgs == {
        "python3-pytest",
        "python3-pytest-asyncio",
        "python3-pil",
        "z3-solver",
    }
    ob_map = json.loads((real_repo / "ci" / "proof_obligation_map.json").read_text(encoding="utf-8"))
    ci_gate = next(o for o in ob_map["obligations"] if o["id"] == "ci_security_and_gates")
    assert "ci/requirements-ci-lock.txt" in ci_gate["patterns"]


def test_verify_proof_mutations_excludes_conftest_and_keeps_empty_test_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 4 excludes tests/conftest.py & helpers while failing closed on 0-assert test_*.py files."""
    assert verify_proof_mutations._is_test_module_path("tests/conftest.py") is False
    assert verify_proof_mutations._is_test_module_path("tests/helpers.py") is False
    assert verify_proof_mutations._is_test_module_path("tests/test_sample.py") is True
    assert verify_proof_mutations._is_test_module_path("tests/sub/test_nested.py") is True
    assert verify_proof_mutations._is_test_module_path("omlx/test_not_under_tests.py") is False

    empty_test = tmp_path / "tests" / "test_empty_only.py"
    empty_test.parent.mkdir(parents=True, exist_ok=True)
    empty_test.write_text("def test_noop() -> None:\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
    mut_res = verify_proof_mutations.mutate_python_test("tests/test_empty_only.py")
    assert len(mut_res) == 1
    assert mut_res[0]["mutation"] == "no_eligible_assert_found"
    assert mut_res[0]["caught"] is False


def test_verify_proof_mutations_apple_cpu_conftest_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default mutate_python_test passes --noconftest; Apple CPU manifest mode loads conftest.py."""
    seen_cmds: list[list[str]] = []
    real_run = verify_proof_mutations.subprocess.run

    def _spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        seen_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    pytest_shim = tmp_path / "pytest_shim.sh"
    pytest_shim.write_text(f"#!/bin/sh\nexec {sys.executable} -m pytest \"$@\"\n", encoding="utf-8")
    pytest_shim.chmod(0o755)
    monkeypatch.setenv("CI_PYTEST_BIN", str(pytest_shim))
    monkeypatch.setattr(verify_proof_mutations, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_proof_mutations.subprocess, "run", _spy_run)
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_cf.py").write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")

    seen_cmds.clear()
    res_default = verify_proof_mutations.mutate_python_test("tests/test_cf.py")
    assert res_default and all(r["caught"] for r in res_default)
    assert seen_cmds and all("--noconftest" in c for c in seen_cmds)

    seen_cmds.clear()
    res_apple = verify_proof_mutations.mutate_python_test("tests/test_cf.py", use_conftest=True)
    assert res_apple and all(r["caught"] for r in res_apple)
    assert seen_cmds and all("--noconftest" not in c for c in seen_cmds)


def test_gate2_kld_thresholds_and_attribution_ledger_contract() -> None:
    """Option A KLD limits stay untouched, B=4 limits exist, and ledger is obligation-locked."""
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    th = json.loads((real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    assert th["dataset"]["min_tokens"] == 2000
    assert th["forward_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    assert th["reverse_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    assert th["argmax_match_min_pct"] == 98.5
    assert th["perf_regression_limits"]["decode_b4_step_ms_max_regression_pct"] == 2.0
    assert th["perf_regression_limits"]["decode_b4_agg_tok_s_max_drop_pct"] == 2.0

    ledger = json.loads((real_repo / "ci/kld_attribution_ledger.json").read_text(encoding="utf-8"))
    assert ledger["schema_version"] == 1
    assert isinstance(ledger["entries"], list)

    ob_map = json.loads((real_repo / "ci/proof_obligation_map.json").read_text(encoding="utf-8"))
    ci_gate = next(o for o in ob_map["obligations"] if o["id"] == "ci_security_and_gates")
    assert "ci/kld_attribution_ledger.json" in ci_gate["patterns"]

    ci_yml = (real_repo / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert "--skip-if-omlx-unchanged" in ci_yml


def test_gate2_omlx_unchanged_skip_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty-omlx/ skip emits verifiable SHA receipt and fails closed on any change or bad ref."""
    git_bin = shutil.which("git")
    assert git_bin is not None
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([git_bin, "init", "-q"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.name", "CI"], cwd=repo, check=True)
    (repo / "omlx").mkdir()
    (repo / "omlx/eng.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "ci").mkdir()
    (repo / "ci/README.md").write_text("v1\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "."], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Pure-CI change: omlx/ tree SHA identical
    (repo / "ci/README.md").write_text("v2\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "ci/README.md"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "ci only"], cwd=repo, check=True)
    ci_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    ok_skip, meta_skip = gate2_bench_kld.check_omlx_tree_unchanged(base_sha, ci_sha, repo)
    assert ok_skip is True
    assert meta_skip["omlx_tree_sha"] == meta_skip["base_omlx_tree_sha"]
    assert len(meta_skip["omlx_tree_sha"]) == 40
    assert meta_skip["changed_omlx_files"] == []

    # Invalid / missing refs fail closed
    assert gate2_bench_kld.check_omlx_tree_unchanged("", ci_sha, repo)[0] is False
    assert gate2_bench_kld.check_omlx_tree_unchanged("-bad", ci_sha, repo)[0] is False
    assert gate2_bench_kld.check_omlx_tree_unchanged("deadbeef_missing", ci_sha, repo)[0] is False

    # Any omlx/ edit fails closed (must run full benchmark)
    (repo / "omlx/eng.py").write_text("X = 2\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "omlx/eng.py"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "omlx edit"], cwd=repo, check=True)
    omlx_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    ok_changed, meta_changed = gate2_bench_kld.check_omlx_tree_unchanged(base_sha, omlx_sha, repo)
    assert ok_changed is False
    assert meta_changed["changed_omlx_files"] == ["omlx/eng.py"]
    assert meta_changed["omlx_tree_sha"] != meta_changed["base_omlx_tree_sha"]

    # CLI --skip-if-omlx-unchanged emits valid PASS receipt on ci_sha
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    (repo / "ci/kld_thresholds.json").write_text(
        (real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    base_obj = json.loads((real_repo / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    base_obj["omlx_tree_sha"] = meta_skip["omlx_tree_sha"]
    (repo / "ci/baseline_metrics.json").write_text(json.dumps(base_obj), encoding="utf-8")
    monkeypatch.setattr(gate2_bench_kld, "REPO_ROOT", repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate2_bench_kld.py",
            "--base-sha",
            base_sha,
            "--head-sha",
            ci_sha,
            "--skip-if-omlx-unchanged",
            "--bench-cmd",
            "",
            "--out",
            "artifacts/gate2_bench_kld.json",
        ],
    )
    assert gate2_bench_kld.main() == 0
    receipt = json.loads((repo / "artifacts/gate2_bench_kld.json").read_text(encoding="utf-8"))
    assert receipt["mode"] == "skipped_unchanged_omlx"
    assert receipt["overall_ok"] is True
    assert receipt["skipped_unchanged_omlx_tree"] is True
    assert receipt["omlx_tree_sha"] == meta_skip["omlx_tree_sha"]

    # generate_merge_report accepts genuine skip receipt and rejects forged ones
    assert generate_merge_report._gate_ok(receipt, reject_non_live_modes=True) is True
    assert gate2_bench_kld._HEX40_RE.match(receipt["base_receipt_commit"]) is not None
    assert len(receipt["base_golden_sha256"]) == 64
    forged = dict(receipt, omlx_tree_sha="0" * 40)
    assert generate_merge_report._gate_ok(forged, reject_non_live_modes=True) is False
    forged_flag = dict(receipt, skipped_unchanged_omlx_tree=False)
    assert generate_merge_report._gate_ok(forged_flag, reject_non_live_modes=True) is False
    forged_bv = dict(receipt, baseline_valid=None)
    assert generate_merge_report._gate_ok(forged_bv, reject_non_live_modes=True) is False
    forged_rcpt = dict(receipt, base_receipt_commit="not-a-40-hex")
    assert generate_merge_report._gate_ok(forged_rcpt, reject_non_live_modes=True) is False
    forged_rcpt_miss = {k: v for k, v in receipt.items() if k != "base_receipt_commit"}
    assert generate_merge_report._gate_ok(forged_rcpt_miss, reject_non_live_modes=True) is False

    # When omlx/ changed, --skip-if-omlx-unchanged declines skip and fails closed without bench-cmd
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate2_bench_kld.py",
            "--base-sha",
            base_sha,
            "--head-sha",
            omlx_sha,
            "--skip-if-omlx-unchanged",
            "--bench-cmd",
            "",
            "--out",
            "artifacts/gate2_declined.json",
        ],
    )
    assert gate2_bench_kld.main() == 2


def test_gate2_b4_concurrency_gate_and_legacy_warning() -> None:
    """B=4 gate enforces step_ms/agg_tok_s when baseline has decode_b4 and warns on legacy baselines."""
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    th = json.loads((real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    base_kld = gate2_bench_kld.compute_kld_summary([0.0] * 2000, [0.0] * 2000, [True] * 2000)
    base_no_b4: dict[str, Any] = {
        "status": "locked",
        "decode_ms": {c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0},
        "kld": base_kld,
    }
    good_no_b4: dict[str, Any] = {
        "decode_ms": {c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0},
        "kld": base_kld,
    }
    r_legacy = gate2_bench_kld.evaluate_against_gates(good_no_b4, base_no_b4, th)
    assert r_legacy["overall_ok"] is True
    assert any("lacks decode_b4" in w for w in r_legacy["warnings"])

    # Invalid candidate decode_b4 still fails closed even on legacy baseline
    r_legacy_bad = gate2_bench_kld.evaluate_against_gates(
        {**good_no_b4, "decode_b4": {"step_ms": -1.0, "agg_tok_s": 100.0}}, base_no_b4, th
    )
    assert r_legacy_bad["overall_ok"] is False
    assert any("decode_b4.step_ms" in f for f in r_legacy_bad["failures"])

    # Baseline with malformed decode_b4 fails validate_baseline
    assert gate2_bench_kld.validate_baseline({**base_no_b4, "decode_b4": "bad"}) != []
    assert gate2_bench_kld.validate_baseline({**base_no_b4, "decode_b4": {"step_ms": 0.0, "agg_tok_s": 100.0}}) != []

    base_b4 = {**base_no_b4, "decode_b4": {"step_ms": 20.0, "agg_tok_s": 200.0}}
    good_b4 = {**good_no_b4, "decode_b4": {"step_ms": 20.2, "agg_tok_s": 198.0}}
    assert gate2_bench_kld.evaluate_against_gates(good_b4, base_b4, th)["overall_ok"] is True

    # Missing candidate decode_b4 when baseline enforces it -> FAIL
    r_miss = gate2_bench_kld.evaluate_against_gates(good_no_b4, base_b4, th)
    assert r_miss["overall_ok"] is False
    assert any("missing required decode_b4" in f for f in r_miss["failures"])

    # Regressed step_ms (> +2%) and dropped agg_tok_s (< -2%) -> FAIL
    r_reg = gate2_bench_kld.evaluate_against_gates(
        {**good_no_b4, "decode_b4": {"step_ms": 20.6, "agg_tok_s": 194.0}}, base_b4, th
    )
    assert r_reg["overall_ok"] is False
    assert any("decode_b4.step_ms regressed" in f for f in r_reg["failures"])
    assert any("decode_b4.agg_tok_s dropped" in f for f in r_reg["failures"])

    # Non-finite candidate decode_b4 -> FAIL
    r_nan = gate2_bench_kld.evaluate_against_gates(
        {**good_no_b4, "decode_b4": {"step_ms": float("nan"), "agg_tok_s": 200.0}}, base_b4, th
    )
    assert r_nan["overall_ok"] is False
    assert any("non-finite/invalid decode_b4.step_ms" in f for f in r_nan["failures"])


def test_gate2_dual_kld_attribution_ledger_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attribution computes lossless_gain / measured / neutral ROI, records ledger, and renders report."""
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    th = json.loads((real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    kld0 = gate2_bench_kld.compute_kld_summary([0.0] * 2000, [0.0] * 2000, [True] * 2000)
    kld_small = gate2_bench_kld.compute_kld_summary([1e-4] * 2000, [1e-4] * 2000, [True] * 2000)

    base: dict[str, Any] = {
        "status": "locked",
        "baseline_commit_full": "a" * 40,
        "decode_ms": {**{c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS}, "total_step_ms": 18.0},
        "decode_b4": {"step_ms": 20.0, "agg_tok_s": 200.0},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0},
        "kld": kld0,
    }
    cand_lossless = {
        "git_commit_full": "b" * 40,
        "decode_ms": {**{c: 1.0 for c in gate2_bench_kld.DECODE_COMPONENTS}, "total_step_ms": 17.5},
        "decode_b4": {"step_ms": 19.5, "agg_tok_s": 205.1},
        "prefill_tok_s": {"m4096": 2600.0, "long_ctx": 2450.0},
        "kld": kld0,
        "incremental_kld": kld0,
    }
    attr_ll = gate2_bench_kld.compute_kld_attribution(cand_lossless, base)
    assert attr_ll["roi_label"] == "lossless_gain"
    assert attr_ll["speedup_per_kl_roi"] is None
    assert attr_ll["perf_deltas"]["decode_b1_delta_ms"] == pytest.approx(-0.5)
    assert attr_ll["perf_deltas"]["decode_b4_delta_ms"] == pytest.approx(-0.5)

    cand_meas = {**cand_lossless, "kld": kld_small}
    attr_m = gate2_bench_kld.compute_kld_attribution(cand_meas, base)
    assert attr_m["roi_label"] == "measured"
    assert attr_m["speedup_per_kl_roi"] == pytest.approx(0.5 / 1e-4)

    attr_n = gate2_bench_kld.compute_kld_attribution(
        {
            **cand_lossless,
            "decode_ms": base["decode_ms"],
            "decode_b4": base["decode_b4"],
            "prefill_tok_s": base["prefill_tok_s"],
        },
        base,
    )
    assert attr_n["roi_label"] == "neutral"

    # Ledger append + dedup + error handling
    ledger_path = tmp_path / "kld_attribution_ledger.json"
    with pytest.raises(FileNotFoundError):
        gate2_bench_kld.record_ledger_entry(ledger_path, {"mr_iid": "1", "commit_sha": "c1"})
    ledger_path.write_text('{"schema_version": 2, "entries": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid KLD attribution ledger"):
        gate2_bench_kld.record_ledger_entry(ledger_path, {"mr_iid": "1", "commit_sha": "c1"})
    ledger_path.write_text('{"schema_version": 1, "entries": []}\n', encoding="utf-8")
    gate2_bench_kld.record_ledger_entry(ledger_path, {"mr_iid": "1", "commit_sha": "c1", "v": 1})
    gate2_bench_kld.record_ledger_entry(ledger_path, {"mr_iid": "1", "commit_sha": "c1", "v": 2})
    gate2_bench_kld.record_ledger_entry(ledger_path, {"mr_iid": "2", "commit_sha": "c2", "v": 3})
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(saved["entries"]) == 2
    assert saved["entries"][0]["v"] == 2

    # CLI --record-ledger end-to-end
    cand_file = tmp_path / "cand.json"
    base_file = tmp_path / "base.json"
    th_file = tmp_path / "th.json"
    cand_file.write_text(json.dumps(cand_lossless), encoding="utf-8")
    base_file.write_text(json.dumps(base), encoding="utf-8")
    th_file.write_text(json.dumps(th), encoding="utf-8")
    monkeypatch.setattr(gate2_bench_kld, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate2_bench_kld.py",
            "--thresholds",
            "th.json",
            "--baseline",
            "base.json",
            "--candidate-json",
            str(cand_file),
            "--record-ledger",
            str(ledger_path),
            "--mr-iid",
            "99",
            "--branch",
            "feat/test",
            "--out",
            "g2.json",
        ],
    )
    assert gate2_bench_kld.main() == 0
    g2_rep = json.loads((tmp_path / "g2.json").read_text(encoding="utf-8"))
    saved2 = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert any(e["mr_iid"] == "99" and e["branch"] == "feat/test" for e in saved2["entries"])

    # Relative --record-ledger resolves against REPO_ROOT
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate2_bench_kld.py",
            "--thresholds",
            "th.json",
            "--baseline",
            "base.json",
            "--candidate-json",
            str(cand_file),
            "--record-ledger",
            "rel_ledger.json",
            "--mr-iid",
            "100",
            "--branch",
            "feat/rel",
            "--out",
            "g2_rel.json",
        ],
    )
    (tmp_path / "rel_ledger.json").write_text('{"schema_version": 1, "entries": []}\n', encoding="utf-8")
    assert gate2_bench_kld.main() == 0
    assert json.loads((tmp_path / "rel_ledger.json").read_text(encoding="utf-8"))["entries"][0]["mr_iid"] == "100"

    # check_omlx_tree_unchanged fails closed on non-SHA rev-parse, git diff failure, and changed list
    def _fake_subproc_nonsha(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        del cmd
        return subprocess.CompletedProcess(["git"], 0, "not-a-sha\n", "")

    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld.subprocess, "run", _fake_subproc_nonsha)
        assert gate2_bench_kld.check_omlx_tree_unchanged("a", "b", tmp_path)[0] is False

    def _fake_subproc_diff_fail(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "diff" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return subprocess.CompletedProcess(cmd, 0, ("a" * 40) + "\n", "")

    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld.subprocess, "run", _fake_subproc_diff_fail)
        assert gate2_bench_kld.check_omlx_tree_unchanged("a", "b", tmp_path)[0] is False

    def _fake_subproc_diff_nonempty(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "diff" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "omlx/x.py\n", "")
        return subprocess.CompletedProcess(cmd, 0, ("a" * 40) + "\n", "")

    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld.subprocess, "run", _fake_subproc_diff_nonempty)
        assert gate2_bench_kld.check_omlx_tree_unchanged("a", "b", tmp_path)[0] is False

    md = generate_merge_report.build_markdown_report(
        None,
        g2_rep,
        None,
        None,
        None,
        th,
    )
    assert "decode_b4.step_ms" in md
    assert "decode_b4.agg_tok_s" in md
    assert "Per-MR KLD/KLR Attribution & ROI" in md
    assert "lossless_gain" in md

    md_skip = generate_merge_report.build_markdown_report(
        None,
        {
            "overall_ok": True,
            "mode": "skipped_unchanged_omlx",
            "skipped_unchanged_omlx_tree": True,
            "baseline_valid": True,
            "base_receipt_commit": "b" * 40,
            "base_omlx_tree_sha": "a" * 40,
            "omlx_tree_sha": "a" * 40,
            "failures": [],
        },
        None,
        None,
        None,
        th,
    )
    assert "skipped_unchanged_omlx" in md_skip
    assert "bit-for-bit identical" in md_skip


def test_run_gate2_mac_studio_bench_b4_and_ced_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure-CPU mock tests for _measure_decode_b4_native, CED prefill, and CLI flags."""
    assert run_gate2_mac_studio_bench is not None
    parent_npy = tmp_path / "p.npy"
    parser = run_gate2_mac_studio_bench.build_parser()
    parsed = parser.parse_args(
        ["--update-baseline", "ci/b.json", "--ced-prefill", "--parent-golden-npy", str(parent_npy)]
    )
    assert parsed.update_baseline == "ci/b.json"
    assert parsed.ced_prefill is True
    assert parsed.parent_golden_npy == str(parent_npy)

    class _FakeArr:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def __getitem__(self, _idx: Any) -> _FakeArr:
            return self

        def item(self) -> int:
            return 7

    class _FakeMx:
        int32 = "int32"

        @staticmethod
        def array(val: Any, dtype: Any = None) -> _FakeArr:
            del dtype
            b = len(val) if isinstance(val, list) else 1
            return _FakeArr((b, 1))

        @staticmethod
        def eval(*_a: Any) -> None:
            return None

        @staticmethod
        def synchronize() -> None:
            return None

        @staticmethod
        def clear_cache() -> None:
            return None

        @staticmethod
        def argmax(_x: Any, *_a: Any) -> _FakeArr:
            return _FakeArr((1,))

    closed: list[int] = []
    seen_ced_kwargs: list[dict[str, Any]] = []

    class _FakeLm:
        def make_cache(self) -> dict[str, int]:
            cid = len(closed)
            closed.append(cid)
            return {"cid": cid}

        def __call__(self, inp: Any, cache: Any = None, **kw: Any) -> _FakeArr:
            del inp, cache
            if kw.get("lossless_ced_prefill"):
                seen_ced_kwargs.append(dict(kw))
            return _FakeArr((1, 4))

    class _FakeEng:
        def free_cache_slots(self, _c: Any) -> None:
            return None

        def release_cache(self, _c: Any) -> None:
            return None

        def forward_verify_batch(self, inp: Any, row_caches: Any, **kw: Any) -> tuple[_FakeArr, None, list[Any]]:
            assert inp.shape[0] == 4
            assert len(row_caches) == 4
            assert kw.get("use_tree_verify") is False
            return _FakeArr((4, 4)), None, []

    tokens = [0] + [1] * 16400
    b4, b4_meta = run_gate2_mac_studio_bench._measure_decode_b4_native(
        _FakeMx(), _FakeLm(), _FakeEng(), tokens, warmup_steps=1, timed_steps=3
    )
    assert b4["step_ms"] > 0.0
    assert b4["agg_tok_s"] > 0.0
    assert b4_meta["batch_size"] == 4
    assert len(b4_meta["samples_ms"]) == 3

    with pytest.raises(ValueError, match="batch_size"):
        run_gate2_mac_studio_bench._measure_decode_b4_native(
            _FakeMx(), _FakeLm(), _FakeEng(), tokens, batch_size=0
        )
    with pytest.raises(ValueError, match="timed_steps"):
        run_gate2_mac_studio_bench._measure_decode_b4_native(
            _FakeMx(), _FakeLm(), _FakeEng(), tokens, timed_steps=0
        )
    with pytest.raises(ValueError, match="warmup_steps"):
        run_gate2_mac_studio_bench._measure_decode_b4_native(
            _FakeMx(), _FakeLm(), _FakeEng(), tokens, warmup_steps=-1
        )
    with pytest.raises(ValueError, match="missing leading BOS"):
        run_gate2_mac_studio_bench._measure_decode_b4_native(
            _FakeMx(), _FakeLm(), _FakeEng(), [9] + [1] * 200, warmup_steps=0, timed_steps=1
        )
    with pytest.raises(RuntimeError, match="forward_verify_batch"):
        run_gate2_mac_studio_bench._measure_decode_b4_native(
            _FakeMx(), _FakeLm(), object(), tokens
        )
    with monkeypatch.context() as m:
        m.setattr(run_gate2_mac_studio_bench, "_is_pos_finite", lambda _v: False)
        with pytest.raises(RuntimeError, match="Invalid B=4 step_ms"):
            run_gate2_mac_studio_bench._measure_decode_b4_native(
                _FakeMx(), _FakeLm(), _FakeEng(), tokens, warmup_steps=0, timed_steps=1
            )

    pre, pre_meta = run_gate2_mac_studio_bench._measure_prefill(
        _FakeMx(), _FakeLm(), _FakeEng(), tokens[:16384], reps=1, measure_ced=True
    )
    assert pre["m4096"] > 0.0 and pre["long_ctx"] > 0.0
    assert pre["m4096_ced"] > 0.0 and pre["long_ctx_ced"] > 0.0
    assert "m4096_ced_median_ms" in pre_meta and "long_ctx_ced_median_ms" in pre_meta
    assert seen_ced_kwargs and all(kw.get("lossless_ced_prefill") is True for kw in seen_ced_kwargs)

    # CED prefill invalid median timing guards
    with monkeypatch.context() as m:
        calls = {"n": 0}

        def _pos_then_bad(_v: Any) -> bool:
            calls["n"] += 1
            return calls["n"] <= 2

        m.setattr(run_gate2_mac_studio_bench, "_is_pos_finite", _pos_then_bad)
        with pytest.raises(RuntimeError, match="Invalid m4096_ced_med_ms"):
            run_gate2_mac_studio_bench._measure_prefill(
                _FakeMx(), _FakeLm(), _FakeEng(), tokens[:16384], reps=1, measure_ced=True
            )
        calls["n"] = 0

        def _pos3_then_bad(_v: Any) -> bool:
            calls["n"] += 1
            return calls["n"] <= 3

        m.setattr(run_gate2_mac_studio_bench, "_is_pos_finite", _pos3_then_bad)
        with pytest.raises(RuntimeError, match="Invalid long_ctx_ced_med_ms"):
            run_gate2_mac_studio_bench._measure_prefill(
                _FakeMx(), _FakeLm(), _FakeEng(), tokens[:16384], reps=1, measure_ced=True
            )

    # compute_incremental_kld_if_requested: empty path -> (None, None), valid parent -> exact KLD
    assert run_gate2_mac_studio_bench.compute_incremental_kld_if_requested(
        "",
        run_gate2_mac_studio_bench.np.zeros((2, 4), dtype=run_gate2_mac_studio_bench.np.float32),
        prompt_ids=["p0"],
        prompts_sha256="s",
        expected_tokens=2,
        prefix_len=1,
        cont_len=2,
        engine_backend="native_metal41",
        bos_token_id=0,
        vocab_size=4,
    ) == (None, None)
    arr = run_gate2_mac_studio_bench.np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=run_gate2_mac_studio_bench.np.float32,
    )
    run_gate2_mac_studio_bench.save_golden_logits(
        parent_npy,
        arr,
        prompt_ids=["p0"],
        prompt_sources=["src0"],
        prompts_sha256="sha_p",
        prefix_len=1,
        cont_len=2,
        model_path="/model",
        git_commit="abc",
        val_jsonl="/val.jsonl",
        engine_backend="native_metal41",
        bos_token_id=0,
        mean_gt_nll=0.5,
        gt_ppl=1.6,
    )
    inc_kld, pmeta = run_gate2_mac_studio_bench.compute_incremental_kld_if_requested(
        str(parent_npy),
        arr,
        prompt_ids=["p0"],
        prompts_sha256="sha_p",
        expected_tokens=2,
        prefix_len=1,
        cont_len=2,
        engine_backend="native_metal41",
        bos_token_id=0,
        vocab_size=4,
    )
    assert inc_kld is not None and pmeta is not None
    assert inc_kld["tokens_evaluated"] == 2
    assert inc_kld["forward_kl_nats"]["p50"] == pytest.approx(0.0)
    assert inc_kld["argmax_match_pct"] == pytest.approx(100.0)


def test_run_live_benchmark_b4_ced_incremental_and_update_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure-CPU mocked end-to-end test of run_live_benchmark B=4, CED, incremental KLD, and --update-baseline."""
    assert run_gate2_mac_studio_bench is not None
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text('{"id":"p0","source":"s","text":"hi"}\n', encoding="utf-8")
    golden_npy = tmp_path / "golden.npy"
    parent_npy = tmp_path / "parent.npy"
    out_json = tmp_path / "cand.json"
    upd_base = tmp_path / "baseline_out.json"
    fake_build = tmp_path / "build"
    fake_build.mkdir()
    fake_so = fake_build / "_v41_metal41_ext.cpython-312-darwin.so"
    fake_so.write_bytes(b"fake-so-bytes")

    arr = run_gate2_mac_studio_bench.np.array(
        [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]],
        dtype=run_gate2_mac_studio_bench.np.float32,
    )
    run_gate2_mac_studio_bench.save_golden_logits(
        golden_npy,
        arr,
        prompt_ids=["p0"],
        prompt_sources=["src0"],
        prompts_sha256="sha_p",
        prefix_len=1,
        cont_len=2,
        model_path=str(model_dir),
        git_commit="abc",
        val_jsonl=str(val_jsonl),
        engine_backend="native_metal41",
        bos_token_id=0,
        mean_gt_nll=0.5,
        gt_ppl=1.6,
    )
    run_gate2_mac_studio_bench.save_golden_logits(
        parent_npy,
        arr,
        prompt_ids=["p0"],
        prompt_sources=["src0"],
        prompts_sha256="sha_p",
        prefix_len=1,
        cont_len=2,
        model_path=str(model_dir),
        git_commit="abc",
        val_jsonl=str(val_jsonl),
        engine_backend="native_metal41",
        bos_token_id=0,
        mean_gt_nll=0.5,
        gt_ppl=1.6,
    )

    class _FakeMxMod(types.ModuleType):
        def device_info(self) -> dict[str, int]:
            return {"max_recommended_working_set_size": 64 * 1024**3}

        def set_wired_limit(self, _v: int) -> int:
            return 0

        def clear_cache(self) -> None:
            return None

    class _FakeEng:
        has_loaded_weights = True
        _lossless_ced_enabled = True

    class _FakeLm:
        _config = types.SimpleNamespace(vocab_size=4)
        _native_metal41_engine = _FakeEng()

    class _FakeModel:
        language_model = _FakeLm()

        def close(self) -> None:
            return None

    fake_mx = _FakeMxMod("mlx.core")

    class _FakeMlxRoot(types.ModuleType):
        core = fake_mx

    class _FakeLoadingMod(types.ModuleType):
        @staticmethod
        def load(*_a: Any, **_kw: Any) -> tuple[_FakeModel, types.SimpleNamespace]:
            return (_FakeModel(), types.SimpleNamespace(tokenizer=object()))

    class _FakeM41Mod(types.ModuleType):
        @staticmethod
        def find_extension_binary(*_a: Any, **_kw: Any) -> str:
            return str(fake_so)

    fake_mlx = _FakeMlxRoot("mlx")
    fake_omlx = types.ModuleType("omlx")
    fake_omlx.__file__ = str(tmp_path / "omlx" / "__init__.py")
    fake_patches = types.ModuleType("omlx.patches")
    fake_v41 = types.ModuleType("omlx.patches.deepseek_v41")
    fake_loading = _FakeLoadingMod("omlx.patches.deepseek_v41.loading")
    fake_m41 = _FakeM41Mod("omlx.patches.deepseek_v41.metal41_engine")

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "omlx", fake_omlx)
    monkeypatch.setitem(sys.modules, "omlx.patches", fake_patches)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41", fake_v41)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.loading", fake_loading)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.metal41_engine", fake_m41)
    monkeypatch.setattr(run_gate2_mac_studio_bench, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_gate2_mac_studio_bench, "_verify_omlx_from_repo_root", lambda _m: tmp_path / "omlx/__init__.py")
    monkeypatch.setattr(run_gate2_mac_studio_bench, "resolve_bos_token_id", lambda _p: 0)
    monkeypatch.setattr(
        run_gate2_mac_studio_bench,
        "select_val500_prompts",
        lambda *_a, **_kw: ([{"id": "p0", "source": "src0", "token_ids": [0, 1, 2]}], "sha_p"),
    )
    monkeypatch.setattr(run_gate2_mac_studio_bench, "build_prefill_tokens", lambda *_a, **_kw: [0] * 16384)
    seen_ced: list[bool] = []

    def _fake_measure_prefill(
        *_a: Any, **kw: Any
    ) -> tuple[dict[str, float], dict[str, float]]:
        mc = bool(kw.get("measure_ced"))
        seen_ced.append(mc)
        res = {"m4096": 2500.0, "long_ctx": 2400.0}
        meta: dict[str, float] = {}
        if mc:
            res["m4096_ced"] = 2900.0
            res["long_ctx_ced"] = 2800.0
            meta["m4096_ced_median_ms"] = 1412.0
        return (res, meta)

    monkeypatch.setattr(run_gate2_mac_studio_bench, "_measure_prefill", _fake_measure_prefill)
    decode_ms = {
        "attention": 3.0,
        "moe": 5.0,
        "dense": 4.0,
        "indexer": 1.0,
        "mhc": 1.0,
        "lm_head": 1.0,
        "engram": 1.0,
        "host_overhead": 1.0,
        "total_step_ms": 17.0,
    }
    monkeypatch.setattr(
        run_gate2_mac_studio_bench, "_measure_decode_native", lambda *_a, **_kw: (decode_ms, {"src": "mock"})
    )
    monkeypatch.setattr(
        run_gate2_mac_studio_bench,
        "_measure_decode_b4_native",
        lambda *_a, **_kw: ({"step_ms": 30.0, "agg_tok_s": 133.33}, {"batch_size": 4}),
    )
    monkeypatch.setattr(
        run_gate2_mac_studio_bench, "_collect_teacher_forced_logits", lambda *_a, **_kw: (arr, [0, 1])
    )
    monkeypatch.setattr(
        run_gate2_mac_studio_bench,
        "_run_cmd",
        lambda cmd: "12345" if "hw.memsize" in cmd else ("a" * 40 if "HEAD:omlx" in cmd else "abc1234"),
    )
    monkeypatch.setattr(run_gate2_mac_studio_bench, "validate_gt_ppl_sanity", lambda *_a, **_kw: None)

    parser = run_gate2_mac_studio_bench.build_parser()
    args = parser.parse_args(
        [
            "--backend",
            "native",
            "--model-path",
            str(model_dir),
            "--val-jsonl",
            str(val_jsonl),
            "--golden-npy",
            str(golden_npy),
            "--parent-golden-npy",
            str(parent_npy),
            "--out",
            str(out_json),
            "--update-baseline",
            str(upd_base),
            "--num-prompts",
            "1",
            "--prefix-len",
            "1",
            "--cont-len",
            "2",
            "--min-tokens",
            "2",
        ]
    )
    assert run_gate2_mac_studio_bench.run_live_benchmark(args) == 0
    assert seen_ced == [True]
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["decode_b4"] == {"step_ms": 30.0, "agg_tok_s": 133.33}
    assert payload["incremental_kld"]["tokens_evaluated"] == 2
    assert payload["metadata"]["decode_b4_detail"] == {"batch_size": 4}
    assert payload["metadata"]["parent_golden_logits"] is not None
    base_obj = json.loads(upd_base.read_text(encoding="utf-8"))
    assert base_obj["decode_b4"] == {"step_ms": 30.0, "agg_tok_s": 133.33}
    assert base_obj["kld"]["tokens_evaluated"] == 2
    assert base_obj["omlx_tree_sha"] == "a" * 40

    # Auto-detect via lm._config.ced_layout_supported() when _lossless_ced_enabled is False, and --no-ced-prefill opt-out
    fake_eng_noced = _FakeEng()
    fake_eng_noced._lossless_ced_enabled = False
    _FakeLm._native_metal41_engine = fake_eng_noced
    _FakeLm._config = types.SimpleNamespace(vocab_size=4, ced_layout_supported=lambda: True)
    seen_ced.clear()
    assert run_gate2_mac_studio_bench.run_live_benchmark(args) == 0
    assert seen_ced == [True]

    no_ced_args = parser.parse_args(
        [
            "--backend",
            "native",
            "--model-path",
            str(model_dir),
            "--val-jsonl",
            str(val_jsonl),
            "--golden-npy",
            str(golden_npy),
            "--out",
            str(out_json),
            "--no-ced-prefill",
            "--num-prompts",
            "1",
            "--prefix-len",
            "1",
            "--cont-len",
            "2",
            "--min-tokens",
            "2",
        ]
    )
    seen_ced.clear()
    assert run_gate2_mac_studio_bench.run_live_benchmark(no_ced_args) == 0
    assert seen_ced == [False]


def test_gate2_ced_prefill_fail_closed_and_attribution_report() -> None:
    """Validate fail-closed m4096_ced / long_ctx_ced gating, baseline validation, and report deltas."""
    th = json.loads((REPO_ROOT / "ci" / "kld_thresholds.json").read_text(encoding="utf-8"))
    base_no_ced: dict[str, Any] = {
        "schema_version": 3,
        "status": "locked_mac_studio_exclusive_baseline",
        "decode_ms": {c: 2.0 for c in gate2_bench_kld.DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0},
        "decode_b4": {"step_ms": 30.0, "agg_tok_s": 133.33},
        "kld": {
            "tokens_evaluated": 2048,
            "forward_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
            "reverse_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
            "argmax_match_pct": 100.0,
        },
    }
    def _clone(obj: dict[str, Any]) -> dict[str, Any]:
        cloned: dict[str, Any] = json.loads(json.dumps(obj))
        return cloned

    base_ced = _clone(base_no_ced)
    base_ced["prefill_tok_s"]["m4096_ced"] = 4500.0
    base_ced["prefill_tok_s"]["long_ctx_ced"] = 4300.0
    assert gate2_bench_kld.validate_baseline(base_ced) == []

    bad_base = _clone(base_ced)
    bad_base["prefill_tok_s"]["m4096_ced"] = -1.0
    assert any("m4096_ced" in e for e in gate2_bench_kld.validate_baseline(bad_base))

    good_cand = _clone(base_ced)
    good_cand["prefill_tok_s"]["m4096_ced"] = 4550.0
    good_cand["prefill_tok_s"]["long_ctx_ced"] = 4320.0
    res_ok = gate2_bench_kld.evaluate_against_gates(good_cand, base_ced, th)
    assert res_ok["overall_ok"] is True
    assert res_ok["prefill_diffs"]["m4096_ced"]["delta_tok_s"] == pytest.approx(50.0)
    assert res_ok["prefill_diffs"]["long_ctx_ced"]["delta_tok_s"] == pytest.approx(20.0)
    assert res_ok["kld_attribution"]["perf_deltas"]["prefill_m4096_ced_delta_tps"] == pytest.approx(50.0)
    assert res_ok["kld_attribution"]["perf_deltas"]["prefill_long_ctx_ced_delta_tps"] == pytest.approx(20.0)

    md = generate_merge_report.build_markdown_report(None, res_ok, None, None, None, th)
    assert "prefill_m4096_ced_delta_tps" in md
    assert "prefill_long_ctx_ced_delta_tps" in md
    assert "m4096_ced" in md
    assert "long_ctx_ced" in md

    # Candidate missing CED metrics fails closed when baseline has them
    miss_cand = _clone(base_no_ced)
    res_miss = gate2_bench_kld.evaluate_against_gates(miss_cand, base_ced, th)
    assert res_miss["overall_ok"] is False
    assert any("missing required prefill_tok_s.m4096_ced" in f for f in res_miss["failures"])
    assert any("missing required prefill_tok_s.long_ctx_ced" in f for f in res_miss["failures"])

    # Candidate non-finite CED metric fails closed when baseline has it
    nan_cand = _clone(good_cand)
    nan_cand["prefill_tok_s"]["m4096_ced"] = float("nan")
    res_nan = gate2_bench_kld.evaluate_against_gates(nan_cand, base_ced, th)
    assert res_nan["overall_ok"] is False
    assert any("non-finite/invalid prefill_tok_s.m4096_ced" in f for f in res_nan["failures"])

    # Candidate CED prefill drop > 2% fails closed
    drop_cand = _clone(good_cand)
    drop_cand["prefill_tok_s"]["m4096_ced"] = 4300.0
    drop_cand["prefill_tok_s"]["long_ctx_ced"] = 4100.0
    res_drop = gate2_bench_kld.evaluate_against_gates(drop_cand, base_ced, th)
    assert res_drop["overall_ok"] is False
    assert any("prefill_tok_s.m4096_ced dropped" in f for f in res_drop["failures"])
    assert any("prefill_tok_s.long_ctx_ced dropped" in f for f in res_drop["failures"])

    # Legacy baseline lacking CED emits warning, accepts valid finite candidate, rejects non-finite candidate
    res_leg = gate2_bench_kld.evaluate_against_gates(good_cand, base_no_ced, th)
    assert res_leg["overall_ok"] is True
    assert any("lacks prefill_tok_s.m4096_ced" in w for w in res_leg["warnings"])
    assert res_leg["prefill_diffs"]["m4096_ced"]["candidate"] == pytest.approx(4550.0)
    res_leg_bad = gate2_bench_kld.evaluate_against_gates(nan_cand, base_no_ced, th)
    assert res_leg_bad["overall_ok"] is False
    assert any("non-finite/invalid prefill_tok_s.m4096_ced" in f for f in res_leg_bad["failures"])


def test_gate2_audit25_skip_hardening_ledger_ci_and_rev_kl_roi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit #25 DEV-03: sensitive-file skip denial, receipt checks, CI ledger wiring, rev-KL ROI."""
    assert _YAML_MOD is not None
    # 1. check_omlx_tree_unchanged declines skip on sensitive-file change or sensitive git-diff error
    def _fake_sens_changed(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "diff" in cmd and "ci/gate2_bench_kld.py" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "ci/gate2_bench_kld.py\n", "")
        if "diff" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, ("a" * 40) + "\n", "")

    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld.subprocess, "run", _fake_sens_changed)
        ok_s, meta_s = gate2_bench_kld.check_omlx_tree_unchanged("a", "b", tmp_path)
        assert ok_s is False
        assert "ci/gate2_bench_kld.py" in meta_s["reason"]

    def _fake_sens_err(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "diff" in cmd and "ci/gate2_bench_kld.py" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "git err")
        if "diff" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, ("a" * 40) + "\n", "")

    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld.subprocess, "run", _fake_sens_err)
        ok_e, meta_e = gate2_bench_kld.check_omlx_tree_unchanged("a", "b", tmp_path)
        assert ok_e is False
        assert "gate2 sensitive files failed" in meta_e["reason"]

    # 2. _validate_skip_receipt rejects missing/bad commit, golden sha, and mismatched omlx_tree_sha
    valid_base: dict[str, Any] = {
        "baseline_commit_full": "c" * 40,
        "golden_logits_meta": {"npy_sha256": "d" * 64},
        "omlx_tree_sha": "e" * 40,
    }
    assert gate2_bench_kld._validate_skip_receipt(valid_base, "e" * 40) == (
        True,
        "",
        "c" * 40,
        "d" * 64,
    )
    assert gate2_bench_kld._validate_skip_receipt({"baseline_commit_full": "bad"}, "e" * 40)[0] is False
    assert (
        gate2_bench_kld._validate_skip_receipt(
            {"baseline_commit_full": "c" * 40, "golden_logits_meta": {"npy_sha256": "short"}},
            "e" * 40,
        )[0]
        is False
    )
    assert gate2_bench_kld._validate_skip_receipt(valid_base, "f" * 40)[0] is False
    # Missing or invalid omlx_tree_sha MUST fail closed (force live Gate 2).
    missing_tree_base = {k: v for k, v in valid_base.items() if k != "omlx_tree_sha"}
    ok_miss, reason_miss, _, _ = gate2_bench_kld._validate_skip_receipt(missing_tree_base, "e" * 40)
    assert ok_miss is False
    assert "omlx_tree_sha" in reason_miss
    for bad_tree in (None, 123, "short", "E" * 40, "g" * 40):
        bad_tree_base = dict(valid_base, omlx_tree_sha=bad_tree)
        ok_bad, reason_bad, _, _ = gate2_bench_kld._validate_skip_receipt(bad_tree_base, "e" * 40)
        assert ok_bad is False
        assert "omlx_tree_sha" in reason_bad

    # CLI --skip-if-omlx-unchanged declines skip when baseline receipt lacks omlx_tree_sha
    real_repo = Path(os.environ.get("OMLX_REPO_ROOT") or REPO_ROOT)
    no_tree_repo = tmp_path / "no_tree_rcpt_repo"
    (no_tree_repo / "ci").mkdir(parents=True)
    (no_tree_repo / "ci/kld_thresholds.json").write_text(
        (real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    no_tree_base = json.loads((real_repo / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    no_tree_base.pop("omlx_tree_sha", None)
    (no_tree_repo / "ci/baseline_metrics.json").write_text(json.dumps(no_tree_base), encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(gate2_bench_kld, "REPO_ROOT", no_tree_repo)
        m.setattr(
            gate2_bench_kld,
            "check_omlx_tree_unchanged",
            lambda *_a: (True, {"base_omlx_tree_sha": "a" * 40, "omlx_tree_sha": "a" * 40}),
        )
        m.setattr(
            sys,
            "argv",
            [
                "gate2_bench_kld.py",
                "--base-sha",
                "a" * 40,
                "--head-sha",
                "b" * 40,
                "--skip-if-omlx-unchanged",
                "--bench-cmd",
                "",
                "--out",
                "artifacts/g2_no_tree.json",
            ],
        )
        assert gate2_bench_kld.main() == 2

    # run_gate2_mac_studio_bench._get_omlx_tree_sha returns exact 40-hex SHA and fails closed on invalid output
    if run_gate2_mac_studio_bench is not None:
        git_bin = shutil.which("git") or "/usr/bin/git"
        assert run_gate2_mac_studio_bench._get_omlx_tree_sha(real_repo) == subprocess.check_output(
            [git_bin, "-C", str(real_repo), "rev-parse", "HEAD:omlx"], text=True
        ).strip()
        with monkeypatch.context() as m:
            m.setattr(run_gate2_mac_studio_bench, "_run_cmd", lambda _cmd: "INVALID_SHA")
            with pytest.raises(RuntimeError, match="Invalid omlx tree SHA"):
                run_gate2_mac_studio_bench._get_omlx_tree_sha(real_repo)

    # CLI --skip-if-omlx-unchanged declines skip when baseline receipt is incomplete
    repo = tmp_path / "rcpt_repo"
    (repo / "ci").mkdir(parents=True)
    (repo / "ci/kld_thresholds.json").write_text(
        (real_repo / "ci/kld_thresholds.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    bad_base = json.loads((real_repo / "ci/baseline_metrics.json").read_text(encoding="utf-8"))
    bad_base["baseline_commit_full"] = "not-sha"
    (repo / "ci/baseline_metrics.json").write_text(json.dumps(bad_base), encoding="utf-8")
    monkeypatch.setattr(gate2_bench_kld, "REPO_ROOT", repo)
    monkeypatch.setattr(
        gate2_bench_kld,
        "check_omlx_tree_unchanged",
        lambda *_a: (True, {"base_omlx_tree_sha": "a" * 40, "omlx_tree_sha": "a" * 40}),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate2_bench_kld.py",
            "--base-sha",
            "a" * 40,
            "--head-sha",
            "b" * 40,
            "--skip-if-omlx-unchanged",
            "--bench-cmd",
            "",
            "--out",
            "artifacts/g2_bad_rcpt.json",
        ],
    )
    assert gate2_bench_kld.main() == 2

    # 3. .gitlab-ci.yml wires --record-ledger, ledger artifact, and CI_GATE2_PARENT_GOLDEN_NPY
    ci_cfg = _YAML_MOD.safe_load((real_repo / ".gitlab-ci.yml").read_text(encoding="utf-8"))
    g2_job = ci_cfg["mac_studio_bench_kld"]
    g2_script = "\n".join(g2_job["script"])
    assert "--record-ledger artifacts/kld_attribution_ledger.json" in g2_script
    assert "CI_GATE2_PARENT_GOLDEN_NPY" in g2_script
    assert "artifacts/kld_attribution_ledger.json" in g2_job["artifacts"]["paths"]

    # 4. compute_kld_attribution tracks rev-KL, lossless_gain across any perf metric, and b4 ROI fallback
    zero_kl = {
        "forward_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
        "reverse_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
        "argmax_match_pct": 100.0,
    }
    rev_reg_kl = {
        "forward_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
        "reverse_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.01, "p99_9": 0.01},
        "argmax_match_pct": 100.0,
    }
    base_a = {
        "kld": zero_kl,
        "decode_ms": {"total_step_ms": 18.0},
        "decode_b4": {"step_ms": 30.0},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0, "m4096_ced": 4400.0, "long_ctx_ced": 4200.0},
    }
    cand_rev = {
        "kld": rev_reg_kl,
        "decode_ms": {"total_step_ms": 17.5},
        "decode_b4": {"step_ms": 29.0},
        "prefill_tok_s": {"m4096": 2500.0, "long_ctx": 2400.0, "m4096_ced": 4400.0, "long_ctx_ced": 4200.0},
    }
    a_rev = gate2_bench_kld.compute_kld_attribution(cand_rev, base_a)
    assert a_rev["max_delta_fwd_kl_nats"] == pytest.approx(0.0)
    assert a_rev["max_delta_rev_kl_nats"] == pytest.approx(0.01)
    assert a_rev["max_delta_kl_nats"] == pytest.approx(0.01)
    assert a_rev["roi_label"] == "measured"
    assert a_rev["speedup_per_kl_roi"] == pytest.approx(50.0)

    cand_rev_b4 = {"kld": rev_reg_kl, "decode_b4": {"step_ms": 29.0}}
    a_b4 = gate2_bench_kld.compute_kld_attribution(cand_rev_b4, base_a)
    assert a_b4["roi_label"] == "measured"
    assert a_b4["speedup_per_kl_roi"] == pytest.approx(100.0)

    cand_ced_gain = {
        "kld": zero_kl,
        "prefill_tok_s": {"m4096_ced": 4600.0},
    }
    a_ced = gate2_bench_kld.compute_kld_attribution(cand_ced_gain, base_a)
    assert a_ced["roi_label"] == "lossless_gain"
    assert a_ced["speedup_per_kl_roi"] is None

    cand_neutral = {"kld": zero_kl}
    a_neu = gate2_bench_kld.compute_kld_attribution(cand_neutral, base_a)
    assert a_neu["roi_label"] == "neutral"


def test_wave_integration_branches_and_up1_p05_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Authorized wave integration branches allow p1..p9 with explicit review prompt guidance; non-wave stays strict."""
    all_p = frozenset(f"p{i}" for i in range(1, 10))
    for br in ("np-v3/wave-a-batch-1", "np-v3/wave-a-batch-2", "up1/wave-b-batch-1", "up7/wave-c.1_rc"):
        assert agent_mr_review._resolve_v3_pillar_scope(br) == (br, all_p)
        assert agent_mr_review._is_wave_integration_scope(br) is True
    for bad in ("np-v3/wave-", "up8/wave-a", "np-v3/WAVE-A", "feature/wave-a"):
        assert agent_mr_review._is_wave_integration_scope(bad) is False
        assert agent_mr_review._resolve_v3_pillar_scope(bad) == (None, None)

    multi_files = [
        "omlx/native/deepseek_v41_metal41/shaders/p2_attention.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p9_dspark.metal",
        "tests/test_wave_batch.py",
        "formal/lean/WaveBatch.lean",
    ]
    res_wave = agent_mr_review.deterministic_review(
        multi_files, "", pillar_scope="np-v3/wave-a-batch-1"
    )
    assert not any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in res_wave["findings"])

    res_nonwave = agent_mr_review.deterministic_review(
        multi_files, "", pillar_scope="feature/random-bundle"
    )
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in res_nonwave["findings"])

    # up1/p05 allows p1 + p6, rejects p3
    up1_p05_ok = [
        "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
        "omlx/native/deepseek_v41_metal41/csa2/csa2_op.mm",
        "tests/test_up1_p05.py",
        "formal/lean/Up1P05.lean",
    ]
    res_p05_ok = agent_mr_review.deterministic_review(
        up1_p05_ok, "", pillar_scope="up1/p05-o56-urp"
    )
    assert not any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in res_p05_ok["findings"])
    res_p05_bad = agent_mr_review.deterministic_review(
        [*up1_p05_ok, "omlx/native/deepseek_v41_metal41/moe/moe_op.mm"],
        "",
        pillar_scope="up1/p05-o56-urp",
    )
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in res_p05_bad["findings"])

    # Headless agent prompt includes Batched Wave Integration MR guidance while preserving quality checks
    seen_prompts: list[str] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen_prompts.append(str(_kw.get("input", "")))
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"approved": True, "summary": "ok", "findings": []}), ""
        )

    fake_cli = tmp_path / "fake_agy.sh"
    fake_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("CI_REVIEW_AGENT_CMD", f"{fake_cli} --no-tools")
    monkeypatch.setattr(agent_mr_review.subprocess, "run", _fake_run)
    verdict = agent_mr_review.run_headless_agent_review(
        multi_files, "+int x = 1;\n", require_agent=True, pillar_scope="np-v3/wave-a-batch-1"
    )
    assert verdict["ok"] is True
    assert len(seen_prompts) == 1
    assert "Batched Wave Integration MR" in seen_prompts[0]
    assert "do NOT reject on multi-pillar scope" in seen_prompts[0]
    assert "zero security/UB defects" in seen_prompts[0]


def test_gate1b_excludes_protocol_ellipsis_stubs_keeps_real_lines(tmp_path: Path) -> None:
    """Protocol `...` stub methods match coverage.py (no false stale-XML failure) while real lines stay required."""
    sample = tmp_path / "proto_sample.py"
    sample.write_text(
        "import typing\n"
        "from typing import Generic, Protocol, TypeVar\n"
        "T = TypeVar('T')\n"
        "class _StatVfsResult(Protocol):\n"
        "    x: int\n"
        "    def f_frsize(self) -> int: ...\n"
        "    def f_bsize(self) -> int:\n"
        "        ...\n"
        "    def f_doc(self) -> int:\n"
        '        """Docstring."""\n'
        "        ...\n"
        "    async def f_async(self) -> int: ...\n"
        "    def real_method(self) -> int:\n"
        "        val = 1\n"
        "        return val\n"
        "class _Qualified(typing.Protocol):\n"
        "    def q(self) -> int: ...\n"
        "class _GenericProto(Protocol[T], Generic[T]):\n"
        "    def g(self, v: T) -> T: ...\n"
        "class _NotProto:\n"
        "    def stub_real(self) -> int: ...\n",
        encoding="utf-8",
    )
    exec_lines = gate1b_coverage_proof_gap.python_executable_lines(sample)
    # Single-line and bare-ellipsis Protocol stubs excluded
    assert 6 not in exec_lines  # def f_frsize(self) -> int: ...
    assert 7 not in exec_lines  # def f_bsize(self) -> int:
    assert 8 not in exec_lines  # ...
    assert 11 not in exec_lines  # ... after docstring
    assert 12 not in exec_lines  # async def f_async(self) -> int: ...
    assert 17 not in exec_lines  # typing.Protocol stub
    assert 19 not in exec_lines  # Protocol[T] stub
    # Docstring-preceded Protocol def header, real method body, and non-Protocol stub remain executable
    assert 9 in exec_lines  # def f_doc(self) -> int: (coverage.py tracks this header line)
    assert 13 in exec_lines
    assert 14 in exec_lines
    assert 15 in exec_lines
    assert 21 in exec_lines
