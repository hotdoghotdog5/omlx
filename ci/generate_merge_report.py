#!/usr/bin/env python3
"""Gate 6: Plain-English Human-Review Merge Report Generator & GitLab MR Note Publisher.

Aggregates Gate 1-5 JSON artifacts into `ci_merge_report.md` (with exact per-component
and total decode ms diff, prefill tok/s diff, KLD p50/p90/p99/p99.9 nats & bits vs
thresholds, subagent review verdict, mutation-reintroduction matrix, online fleet nodes
and speedup, and READY FOR HUMAN REVIEW & MERGE APPROVAL checklist), and posts or updates
the comment directly on the GitLab Merge Request via the GitLab Notes API.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
LN2 = math.log(2.0)
NOTE_MARKER = "<!-- omlx-ci-merge-report -->"
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f}%"


def _extract_check(gate: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    val = gate.get(name)
    if isinstance(val, dict):
        return val
    checks = gate.get("checks")
    if isinstance(checks, dict) and isinstance(checks.get(name), dict):
        return checks[name]
    return None


def _check_not_skipped(gate: Dict[str, Any], name: str) -> bool:
    chk = _extract_check(gate, name)
    if chk is None:
        return False
    return chk.get("skipped", False) is False and chk.get("ok") is True


def _gate_ok(
    gate: object,
    *,
    required_non_skipped: tuple[str, ...] = (),
    disallow_any_skipped_in_checks: bool = True,
    require_agent_executed: bool = False,
    reject_non_live_modes: bool = False,
    required_mode: str | None = None,
    required_dict_keys: tuple[str, ...] = (),
    required_checks_keys: tuple[str, ...] = (),
    required_list_keys: tuple[str, ...] = (),
    required_empty_list_keys: tuple[str, ...] = (),
) -> bool:
    if not isinstance(gate, dict) or gate.get("overall_ok") is not True:
        return False
    if required_mode is not None and gate.get("mode") != required_mode:
        return False
    if reject_non_live_modes and gate.get("mode") in ("dry_run", "self_test"):
        return False
    if gate.get("mode") == "skipped_unchanged_omlx":
        base_tree = gate.get("base_omlx_tree_sha")
        cur_tree = gate.get("omlx_tree_sha")
        base_receipt = gate.get("base_receipt_commit")
        if (
            gate.get("skipped_unchanged_omlx_tree") is not True
            or gate.get("baseline_valid") is not True
            or not isinstance(base_receipt, str)
            or not _HEX40_RE.match(base_receipt)
            or not isinstance(base_tree, str)
            or not isinstance(cur_tree, str)
            or not _HEX40_RE.match(base_tree)
            or base_tree != cur_tree
            or gate.get("failures") != []
        ):
            return False
    if require_agent_executed:
        agent = gate.get("agent_review")
        if (
            not isinstance(agent, dict)
            or agent.get("executed") is not True
            or agent.get("ok") is not True
        ):
            return False
    for dict_key in required_dict_keys:
        if not isinstance(gate.get(dict_key), dict):
            return False
    if required_checks_keys:
        checks_obj = gate.get("checks")
        if not isinstance(checks_obj, dict):
            return False
        for req_chk in required_checks_keys:
            chk_val = checks_obj.get(req_chk)
            if not isinstance(chk_val, dict):
                return False
            if chk_val.get("skipped", False) is not False or chk_val.get("ok") is not True:
                return False
    for name in required_non_skipped:
        if not _check_not_skipped(gate, name):
            return False
    if disallow_any_skipped_in_checks and "checks" in gate:
        checks = gate.get("checks")
        if not isinstance(checks, dict):
            return False
        for chk in checks.values():
            if not isinstance(chk, dict):
                return False
            if chk.get("skipped", False) is not False or chk.get("ok") is not True:
                return False
    for list_key in required_list_keys:
        if not isinstance(gate.get(list_key), list):
            return False
    for empty_list_key in required_empty_list_keys:
        val = gate.get(empty_list_key)
        if not isinstance(val, list) or len(val) != 0:
            return False
    for list_key in ("suites", "file_mutations"):
        if list_key not in gate:
            continue
        entries = gate.get(list_key)
        if not isinstance(entries, list):
            return False
        for entry in entries:
            if not isinstance(entry, dict):
                return False
            if entry.get("skipped", False) is not False:
                return False
            has_caught = "caught" in entry
            has_ok = "ok" in entry
            if not has_caught and not has_ok:
                return False
            if has_caught and entry.get("caught") is not True:
                return False
            if has_ok and entry.get("ok") is not True:
                return False
    return True


def _is_g5_fallback(g5: object) -> bool:
    if not isinstance(g5, dict):
        return False
    return bool(
        g5.get("fallback_mac_studio_only") is True
        or g5.get("detection_source") == "fallback_mac_studio_only"
        or g5.get("discovery_mode") == "fallback_mac_studio_only"
    )


G1_NATIVE_REQUIRED = ("metal41_werror", "metal41_zero_spill", "cpp20_werror", "build_ext")
G1B_COV_SECTIONS = (
    "python_diff_coverage",
    "cpp_objcxx",
    "metal_kernels",
    "js_diff_coverage",
    "swift_diff_coverage",
    "proof_obligations",
)


def _g1b_cov_ok(g1b_cov: object) -> bool:
    if not _gate_ok(g1b_cov) or not isinstance(g1b_cov, dict):
        return False
    mode = g1b_cov.get("mode")
    if mode not in ("active", "n/a_non_executable"):
        return False
    failures = g1b_cov.get("failures")
    if not isinstance(failures, list) or len(failures) != 0:
        return False
    allowed_statuses = (
        ("n/a", "n/a_non_executable")
        if mode == "n/a_non_executable"
        else ("pass", "n/a", "n/a_non_executable")
    )
    has_pass = False
    for sec_name in G1B_COV_SECTIONS:
        sec = g1b_cov.get(sec_name)
        if not isinstance(sec, dict):
            return False
        if sec.get("ok") is not True or sec.get("skipped", False) is not False:
            return False
        status = sec.get("status")
        if status not in allowed_statuses:
            return False
        if status == "pass":
            has_pass = True
    return mode != "active" or has_pass


def _gates_1_to_5_ok(
    g1: object,
    g1_native: object,
    g2: object,
    g3: object,
    g4: object,
    g5: object,
    *,
    g0_gitleaks: object = None,
    g0_sast_cpu: object = None,
    g0_sast_macos: object = None,
    g1b_cov: object = None,
    g4_apple: object = None,
    require_g4_apple: bool = False,
) -> bool:
    checks = [
        _gate_ok(g0_gitleaks, required_non_skipped=("git_scan", "dir_scan", "suppression_audit")),
        _gate_ok(
            g0_sast_cpu,
            required_mode="cross-platform",
            required_dict_keys=("checks",),
            required_checks_keys=("suppression_audit",),
            required_empty_list_keys=("failures",),
        ),
        _gate_ok(
            g0_sast_macos,
            required_mode="macos-native",
            required_dict_keys=("checks",),
            required_checks_keys=("suppression_audit",),
            required_empty_list_keys=("failures",),
        ),
        _gate_ok(g1, required_non_skipped=("weight_free_guard", "py_compile", "pytest_cpu")),
        _gate_ok(g1_native, required_non_skipped=G1_NATIVE_REQUIRED),
        _g1b_cov_ok(g1b_cov),
        _gate_ok(g2, reject_non_live_modes=True),
        _gate_ok(g3, require_agent_executed=True),
        _gate_ok(g4, required_list_keys=("suites", "file_mutations")),
        _gate_ok(g5),
    ]
    if require_g4_apple or g4_apple is not None:
        checks.append(_gate_ok(g4_apple, required_list_keys=("suites", "file_mutations")))
    return all(checks)


def build_markdown_report(
    g1: object,
    g2: object,
    g3: object,
    g4: object,
    g5: object,
    thresholds: Dict[str, Any],
    *,
    g0_gitleaks: object = None,
    g0_sast_cpu: object = None,
    g0_sast_macos: object = None,
    g1_native: object = None,
    g1b_cov: object = None,
    g4_apple: object = None,
    require_g4_apple: bool = False,
    bypass_human_review: bool = False,
    auto_merge_result: Optional[Dict[str, Any]] = None,
) -> str:
    g0_gl_ok = _gate_ok(g0_gitleaks, required_non_skipped=("git_scan", "dir_scan", "suppression_audit"))
    g0_cpu_ok = _gate_ok(
        g0_sast_cpu,
        required_mode="cross-platform",
        required_dict_keys=("checks",),
        required_checks_keys=("suppression_audit",),
        required_empty_list_keys=("failures",),
    )
    g0_macos_ok = _gate_ok(
        g0_sast_macos,
        required_mode="macos-native",
        required_dict_keys=("checks",),
        required_checks_keys=("suppression_audit",),
        required_empty_list_keys=("failures",),
    )
    g1_ok = _gate_ok(g1, required_non_skipped=("weight_free_guard", "py_compile", "pytest_cpu"))
    g1_native_ok = _gate_ok(g1_native, required_non_skipped=G1_NATIVE_REQUIRED)
    g1b_cov_ok = _g1b_cov_ok(g1b_cov)
    g2_ok = _gate_ok(g2, reject_non_live_modes=True)
    g3_ok = _gate_ok(g3, require_agent_executed=True)
    g4_ok = _gate_ok(g4, required_list_keys=("suites", "file_mutations"))
    check_g4_apple = require_g4_apple or g4_apple is not None
    g4_apple_ok = _gate_ok(g4_apple, required_list_keys=("suites", "file_mutations")) if check_g4_apple else True
    g5_ok = _gate_ok(g5)
    g5_fallback = _is_g5_fallback(g5)
    all_ok = (
        g0_gl_ok
        and g0_cpu_ok
        and g0_macos_ok
        and g1_ok
        and g1_native_ok
        and g1b_cov_ok
        and g2_ok
        and g3_ok
        and g4_ok
        and g4_apple_ok
        and g5_ok
    )
    auto_merge_failed = bool(
        auto_merge_result and auto_merge_result.get("attempted") and not auto_merge_result.get("ok")
    )
    if all_ok and bypass_human_review and g5_fallback:
        badge = "BLOCKED — GATE 5 SINGLE-HOST FALLBACK"
    elif all_ok and bypass_human_review and auto_merge_failed:
        badge = "BLOCKED — AUTO-MERGE FAILED"
    elif all_ok and bypass_human_review:
        badge = "AUTO-MERGE AUTHORIZED (HUMAN REVIEW BYPASSED; GATES 1-5 PASS)"
    elif all_ok and g5_fallback:
        badge = "READY FOR HUMAN REVIEW (GATE 5 DEGRADED: SINGLE-HOST FALLBACK)"
    elif all_ok:
        badge = "READY FOR HUMAN REVIEW & MERGE APPROVAL"
    else:
        badge = "BLOCKED — CI GATE FAILURE"
    mr_iid = os.environ.get("CI_MERGE_REQUEST_IID", "local")
    src_branch = os.environ.get("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", "local-branch")
    tgt_branch = os.environ.get("CI_MERGE_REQUEST_TARGET_BRANCH_NAME", "dsp41/v0.8.5-custom")
    sha = os.environ.get("CI_COMMIT_SHORT_SHA", "HEAD")

    ds_meta = thresholds.get("dataset") if isinstance(thresholds.get("dataset"), dict) else {}
    lines: List[str] = [
        NOTE_MARKER,
        f"## oMLX 6-Gate CI Merge Report — `{badge}`",
        "",
        f"- **MR:** `!{mr_iid}` (`{src_branch}` -> `{tgt_branch}`, commit `{sha}`)",
        f"- **KLD Threshold Profile:** `{thresholds.get('status', 'unknown')}` (`{ds_meta.get('name', 'unknown')}`, `N >= {ds_meta.get('min_tokens', 'n/a')}` tokens)",
        "",
        "### Gate Summary",
        "| Gate | Stage | Status | Details |",
        "|------|-------|--------|---------|",
    ]
    g0_git = (_extract_check(g0_gitleaks, "git_scan") or {}) if isinstance(g0_gitleaks, dict) else {}
    g0_dir = (_extract_check(g0_gitleaks, "dir_scan") or {}) if isinstance(g0_gitleaks, dict) else {}
    g0_sup = (_extract_check(g0_gitleaks, "suppression_audit") or {}) if isinstance(g0_gitleaks, dict) else {}
    lines.append(
        f"| 0 | Gitleaks Secret Scan | `{'PASS' if g0_gl_ok else 'MISSING/FAIL'}` | "
        f"git={g0_git.get('findings_count', 'n/a') if isinstance(g0_gitleaks, dict) else 'n/a'}, "
        f"dir={g0_dir.get('findings_count', 'n/a') if isinstance(g0_gitleaks, dict) else 'n/a'}, "
        f"allow_sup={g0_sup.get('violations_count', 'n/a') if isinstance(g0_gitleaks, dict) else 'n/a'} |"
    )
    g0_cpu_checks_raw = g0_sast_cpu.get("checks") if isinstance(g0_sast_cpu, dict) else None
    g0_cpu_checks = g0_cpu_checks_raw if isinstance(g0_cpu_checks_raw, dict) else None
    g0_cpu_fails_raw = g0_sast_cpu.get("failures") if isinstance(g0_sast_cpu, dict) else None
    g0_cpu_fails = g0_cpu_fails_raw if isinstance(g0_cpu_fails_raw, list) else None
    g0_macos_checks_raw = g0_sast_macos.get("checks") if isinstance(g0_sast_macos, dict) else None
    g0_macos_checks = g0_macos_checks_raw if isinstance(g0_macos_checks_raw, dict) else None
    g0_macos_fails_raw = g0_sast_macos.get("failures") if isinstance(g0_sast_macos, dict) else None
    g0_macos_fails = g0_macos_fails_raw if isinstance(g0_macos_fails_raw, list) else None
    lines.append(
        f"| 0a | SAST (Cross-Platform) | `{'PASS' if g0_cpu_ok else 'MISSING/FAIL'}` | "
        f"checks={len(g0_cpu_checks) if g0_cpu_checks is not None else 'n/a'}, "
        f"failures={len(g0_cpu_fails) if g0_cpu_fails is not None else 'n/a'} |"
    )
    lines.append(
        f"| 0b | SAST (macOS Native) | `{'PASS' if g0_macos_ok else 'MISSING/FAIL'}` | "
        f"checks={len(g0_macos_checks) if g0_macos_checks is not None else 'n/a'}, "
        f"failures={len(g0_macos_fails) if g0_macos_fails is not None else 'n/a'} |"
    )
    g1_py = (g1.get("py_compile") if isinstance(g1, dict) else None) or {}
    g1_cpp = (_extract_check(g1, "cpp20_werror") or {}) if isinstance(g1, dict) else {}
    g1_native_cpp = (_extract_check(g1_native, "cpp20_werror") or {}) if isinstance(g1_native, dict) else {}
    g1_native_metal = (_extract_check(g1_native, "metal41_werror") or {}) if isinstance(g1_native, dict) else {}
    g3_det = (g3.get("deterministic") if isinstance(g3, dict) else None) or {}
    g3_agent = (g3.get("agent_review") if isinstance(g3, dict) else None) or {}
    lines.append(
        f"| 1a | Unit Tests & Static Compilers | `{'PASS' if g1_ok else 'MISSING/FAIL'}` | "
        f"py_compile={g1_py.get('files_compiled', 'n/a') if isinstance(g1, dict) else 'n/a'}, "
        f"cpp20={('SKIP' if g1_cpp.get('skipped') else g1_cpp.get('files_checked', 0)) if isinstance(g1, dict) else 'n/a'} |"
    )
    if isinstance(g1_native, dict):
        native_cpp_desc = (
            f"cpp20/objcxx={g1_native_cpp.get('files_checked', 0)}"
            if not g1_native_cpp.get("skipped")
            else "cpp20/objcxx=FAIL(skipped)"
        )
        if not g1_native_cpp.get("skipped") and "mm_files_checked" in g1_native_cpp:
            native_cpp_desc = (
                f"cpp={g1_native_cpp.get('cpp_files_checked', 0)}, "
                f"mm={g1_native_cpp.get('mm_files_checked', 0)}"
            )
        native_metal_desc = (
            f"metal4.1={g1_native_metal.get('shaders_passed', 0)}/{g1_native_metal.get('shaders_total', g1_native_metal.get('shaders_passed', 0))}"
            if not g1_native_metal.get("skipped")
            else "metal4.1=FAIL(skipped)"
        )
        lines.append(
            f"| 1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `{'PASS' if g1_native_ok else 'MISSING/FAIL'}` | "
            f"{native_cpp_desc}, {native_metal_desc} |"
        )
    else:
        lines.append(
            "| 1b | Metal 4.1 & Obj-C++20 (Mac Studio) | `MISSING/FAIL` | metal4.1=n/a, cpp20/objcxx=n/a |"
        )
    if isinstance(g1b_cov, dict):
        raw_cov_py = g1b_cov.get("python_diff_coverage")
        cov_py = raw_cov_py if isinstance(raw_cov_py, dict) else {}
        raw_cov_failures = g1b_cov.get("failures")
        cov_fail_str = str(len(raw_cov_failures)) if isinstance(raw_cov_failures, list) else "n/a"
        lines.append(
            f"| 1c | Diff Coverage & Proof Obligations | `{'PASS' if g1b_cov_ok else 'MISSING/FAIL'}` | "
            f"mode={g1b_cov.get('mode', 'n/a')}, py_status={cov_py.get('status', 'n/a')}, failures={cov_fail_str} |"
        )
    else:
        lines.append(
            "| 1c | Diff Coverage & Proof Obligations | `MISSING/FAIL` | artifact missing |"
        )
    if isinstance(g2, dict) and g2.get("mode") == "skipped_unchanged_omlx":
        g2_detail = f"mode=skipped_unchanged_omlx, omlx_tree={str(g2.get('omlx_tree_sha', 'n/a'))[:12]}"
    elif isinstance(g2, dict):
        g2_detail = f"mode={g2.get('mode', 'live')}, failures={len(g2.get('failures', []))}"
    else:
        g2_detail = "mode=n/a, failures=n/a"
    lines.append(
        f"| 2 | Mac Studio Bench & KLD | `{'PASS' if g2_ok else 'MISSING/FAIL'}` | {g2_detail} |"
    )
    lines.append(
        f"| 3 | Subagent Code/Test/Proof Review | `{'PASS' if g3_ok else 'MISSING/FAIL'}` | "
        f"pillars={g3_det.get('pillars_touched', 'n/a') if isinstance(g3, dict) else 'n/a'}, "
        f"agent={g3_agent.get('executed') if isinstance(g3, dict) else 'n/a'} |"
    )
    g4_suites = g4.get("suites") if isinstance(g4, dict) and isinstance(g4.get("suites"), list) else None
    g4_muts = g4.get("file_mutations") if isinstance(g4, dict) and isinstance(g4.get("file_mutations"), list) else None
    raw_g4_def = g4.get("deferred_gpu_tests") if isinstance(g4, dict) else None
    g4_def_gpu: list[Any] = raw_g4_def if isinstance(raw_g4_def, list) else []
    g4_def_str = f", deferred_gpu={len(g4_def_gpu)}" if g4_def_gpu else ""
    lines.append(
        f"| 4 | Anti-Cheat Bug-Reintroduction | `{'PASS' if g4_ok else 'MISSING/FAIL'}` | "
        f"suites={len(g4_suites) if g4_suites is not None else 'n/a'}, "
        f"file_muts={len(g4_muts) if g4_muts is not None else 'n/a'}{g4_def_str} |"
    )
    if check_g4_apple:
        g4a_muts = g4_apple.get("file_mutations") if isinstance(g4_apple, dict) and isinstance(g4_apple.get("file_mutations"), list) else None
        lines.append(
            f"| 4b | Anti-Cheat (Apple CPU) | `{'PASS' if g4_apple_ok else 'MISSING/FAIL'}` | "
            f"file_muts={len(g4a_muts) if g4a_muts is not None else 'n/a'} |"
        )
    g5_status = (
        "DEGRADED (single-host fallback)"
        if (g5_ok and g5_fallback)
        else ("PASS" if g5_ok else "MISSING/FAIL")
    )
    g5_mode = (
        g5.get("discovery_mode") or g5.get("detection_source") or "n/a"
        if isinstance(g5, dict)
        else "n/a"
    )
    lines.append(
        f"| 5 | Distributed Fleet Proofs | `{g5_status}` | "
        f"mode={g5_mode}, "
        f"online_cores={g5.get('total_online_cores', 'n/a') if isinstance(g5, dict) else 'n/a'}, "
        f"est_speedup={g5.get('estimated_speedup_vs_mac_studio_only', 'n/a') if isinstance(g5, dict) else 'n/a'}x, "
        f"fallback_mac_studio_only={g5_fallback} |"
    )
    lines.append("")

    # Gate 2 Decode & Prefill breakdown
    lines.append("### Gate 2 — Performance Diff (Decode ms & Prefill tok/s)")
    if isinstance(g2, dict) and g2.get("mode") == "skipped_unchanged_omlx":
        lines.append(
            f"_Skipped live Mac Studio benchmark: `omlx/` tree bit-for-bit identical "
            f"(`{g2.get('omlx_tree_sha', 'n/a')}`) between base and head._"
        )
    elif isinstance(g2, dict) and g2.get("decode_diffs"):
        lines.append("| Component | Baseline (ms) | Candidate (ms) | Delta (%) |")
        lines.append("|-----------|--------------:|---------------:|----------:|")
        for comp, d in g2["decode_diffs"].items():
            lines.append(
                f"| `{comp}` | {_fmt_num(d.get('baseline'))} | {_fmt_num(d.get('candidate'))} | {_fmt_pct(d.get('delta_pct'))} |"
            )
        if g2.get("decode_b4_diffs"):
            lines.append("")
            lines.append("| B=4 Concurrent Metric | Baseline | Candidate | Delta (%) |")
            lines.append("|-----------------------|---------:|----------:|----------:|")
            for k, d in g2["decode_b4_diffs"].items():
                digits = 3 if k == "step_ms" else 1
                lines.append(
                    f"| `decode_b4.{k}` | {_fmt_num(d.get('baseline'), digits)} | "
                    f"{_fmt_num(d.get('candidate'), digits)} | {_fmt_pct(d.get('delta_pct'))} |"
                )
        lines.append("")
        lines.append("| Prefill Metric | Baseline (tok/s) | Candidate (tok/s) | Delta (%) |")
        lines.append("|----------------|-----------------:|------------------:|----------:|")
        for k, d in g2.get("prefill_diffs", {}).items():
            lines.append(
                f"| `{k}` | {_fmt_num(d.get('baseline'), 1)} | {_fmt_num(d.get('candidate'), 1)} | {_fmt_pct(d.get('delta_pct'))} |"
            )
    else:
        lines.append("_Pending live `mac-studio` exclusive GPU benchmark run (baseline/candidate JSON not yet populated)._")
    lines.append("")

    # Gate 2 KLD table (nats & bits)
    lines.append("### Gate 2 — Effectively-Lossless KLD vs Thresholds")
    lines.append("| Metric | Percentile | Measured (nats) | Measured (bits) | Threshold (nats) | Threshold (bits) |")
    lines.append("|--------|------------|----------------:|----------------:|-----------------:|-----------------:|")
    cand_obj = g2.get("candidate") if isinstance(g2, dict) else None
    cand_kld = cand_obj.get("kld", {}) if isinstance(cand_obj, dict) else {}
    for direction in ("forward_kl", "reverse_kl"):
        got = cand_kld.get(f"{direction}_nats", {})
        lims = thresholds[f"{direction}_max_nats"]
        for p in ("p50", "p90", "p99", "p99_9"):
            gv = got.get(p)
            lv = float(lims[p])
            lines.append(
                f"| `{direction}` | `{p}` | {_fmt_num(gv, 6)} | "
                f"{_fmt_num(None if gv is None else gv / LN2, 6)} | {lv:.6f} | {lv / LN2:.6f} |"
            )
    lines.append("")

    # Gate 2 Per-MR KLD/KLR Attribution & ROI Table
    raw_attr = g2.get("kld_attribution") if isinstance(g2, dict) else None
    if isinstance(raw_attr, dict):
        lines.append("### Gate 2 — Per-MR KLD/KLR Attribution & ROI")
        lines.append("| Field | Value |")
        lines.append("|-------|-------|")
        raw_dt = raw_attr.get("delta_total_kld")
        dt: dict[str, Any] = raw_dt if isinstance(raw_dt, dict) else {}
        raw_dfwd = dt.get("forward_kl_nats")
        dfwd: dict[str, Any] = raw_dfwd if isinstance(raw_dfwd, dict) else {}
        raw_pd = raw_attr.get("perf_deltas")
        pd: dict[str, Any] = raw_pd if isinstance(raw_pd, dict) else {}
        raw_inc = raw_attr.get("incremental_kld")
        inc_fwd: dict[str, Any] = (
            raw_inc["forward_kl_nats"]
            if isinstance(raw_inc, dict) and isinstance(raw_inc.get("forward_kl_nats"), dict)
            else {}
        )
        inc_p50 = inc_fwd.get("p50")
        inc_p99 = inc_fwd.get("p99")
        lines.append(f"| `delta_total_fwd_kl` (p50 / p99 nats) | `{_fmt_num(dfwd.get('p50'), 6)}` / `{_fmt_num(dfwd.get('p99'), 6)}` |")
        lines.append(f"| `delta_argmax_match_pct` | `{_fmt_num(dt.get('argmax_match_pct_delta'), 3)}%` |")
        lines.append(f"| `incremental_fwd_kl` vs parent (p50 / p99 nats) | `{_fmt_num(inc_p50, 6)}` / `{_fmt_num(inc_p99, 6)}` |")
        lines.append(f"| `decode_b1_delta_ms` | `{_fmt_num(pd.get('decode_b1_delta_ms'), 3)}` |")
        lines.append(f"| `decode_b4_delta_ms` | `{_fmt_num(pd.get('decode_b4_delta_ms'), 3)}` |")
        lines.append(f"| `prefill_m4096_delta_tps` | `{_fmt_num(pd.get('prefill_m4096_delta_tps'), 1)}` |")
        lines.append(f"| `prefill_long_ctx_delta_tps` | `{_fmt_num(pd.get('prefill_long_ctx_delta_tps'), 1)}` |")
        if pd.get("prefill_m4096_ced_delta_tps") is not None:
            lines.append(
                f"| `prefill_m4096_ced_delta_tps` | `{_fmt_num(pd.get('prefill_m4096_ced_delta_tps'), 1)}` |"
            )
        if pd.get("prefill_long_ctx_ced_delta_tps") is not None:
            lines.append(
                f"| `prefill_long_ctx_ced_delta_tps` | `{_fmt_num(pd.get('prefill_long_ctx_ced_delta_tps'), 1)}` |"
            )
        lines.append(f"| `speedup_per_kl_roi` (`{raw_attr.get('roi_label', 'n/a')}`) | `{_fmt_num(raw_attr.get('speedup_per_kl_roi'), 4)}` |")
        lines.append("")

    # Gate 4 Mutation Matrix
    lines.append("### Gate 4 — Anti-Cheat Bug-Reintroduction Matrix")
    if g4_suites or g4_muts or g4_def_gpu:
        lines.append("| Target / Suite | Mutation | Result |")
        lines.append("|----------------|----------|--------|")
        for s in g4_suites or []:
            if not isinstance(s, dict):
                lines.append(f"| `{s}` | invalid entry | `INVALID` |")
                continue
            st = "SKIP" if s.get("skipped") else ("CAUGHT" if s.get("caught") else "ESCAPED")
            lines.append(f"| `{s.get('suite', 'unknown')}` | full suite | `{st}` |")
        for m in g4_muts or []:
            if not isinstance(m, dict):
                lines.append(f"| `{m}` | invalid entry | `INVALID` |")
                continue
            st = "SKIP" if m.get("skipped") else ("CAUGHT" if m.get("caught") else "ESCAPED")
            lines.append(f"| `{m.get('file', 'unknown')}` | `{m.get('mutation', 'unknown')}` | `{st}` |")
        for gf in g4_def_gpu:
            lines.append(f"| `{gf}` | deferred to silicon gate | `DEFERRED_GPU` |")
    else:
        lines.append("_No modified proof/test files required targeted mutation runs._")
    lines.append("")

    # Gate 5 Online Fleet Nodes
    lines.append("### Gate 5 — Bare-Metal Proof Fleet")
    if isinstance(g5, dict):
        discovery_mode = g5.get("discovery_mode") or g5.get("detection_source") or "unknown"
        discovery_ok = g5.get("discovery_ok", not g5_fallback)
        online_hosts = g5.get("online_hosts")
        if online_hosts is None:
            online_hosts = [n["name"] for n in g5.get("online_nodes", []) if isinstance(n, dict) and n.get("name")]
        offline_hosts = g5.get("offline_hosts")
        if offline_hosts is None:
            offline_hosts = g5.get("offline_nodes")
        discovery_errors = g5.get("discovery_errors") or []
        if g5_fallback:
            lines.append(
                "> **WARNING — `DEGRADED (single-host fallback)`:** Fleet discovery failed and "
                "fell back to `mac-studio` only (`fallback_mac_studio_only=True`). "
                "Do not treat single-host coverage as full fleet validation."
            )
            lines.append("")
        lines.append(
            f"- **Discovery Mode:** `{discovery_mode}` | **discovery_ok:** `{discovery_ok}` | "
            f"**fallback_mac_studio_only:** `{g5_fallback}`"
        )
        lines.append(
            f"- **Online Hosts:** `{online_hosts or ['none']}` | "
            f"**Offline Hosts:** `{offline_hosts or ['none']}`"
        )
        if discovery_errors:
            lines.append(f"- **Discovery Errors:** `{discovery_errors}`")
        if g5.get("online_nodes"):
            lines.append("| Host | Cores | Weight | Assigned Jobs | Cost |")
            lines.append("|------|------:|-------:|--------------:|-----:|")
            for n in g5["online_nodes"]:
                lines.append(
                    f"| `{n['name']}` | {n['cpu_cores']} | {n['weight']} | {len(n['assigned_jobs'])} | {n['assigned_cost']} |"
                )
    else:
        lines.append("_Fleet plan not generated._")
    lines.append("")

    # Human Approval Checklist (or Bypass Mode Notice)
    if bypass_human_review:
        lines.append("### Merge Mode (`CI_BYPASS_HUMAN_REVIEW=1`)")
        if all_ok and g5_fallback:
            lines.append("- Human reviewer approval stage is bypassed (`CI_BYPASS_HUMAN_REVIEW=1`), **but automatic merge is BLOCKED** because Gate 5 fell back to `mac-studio` only (`DEGRADED (single-host fallback)`).")
        elif all_ok and auto_merge_failed:
            lines.append("- Human reviewer approval stage is bypassed (`CI_BYPASS_HUMAN_REVIEW=1`), **but automatic merge FAILED**.")
            lines.append(f"- **Auto-merge error:** {auto_merge_result.get('detail', 'unknown error')}")
        elif all_ok:
            lines.append("- Human reviewer approval stage is **bypassed** per project configuration (`CI_BYPASS_HUMAN_REVIEW=1`).")
            if auto_merge_result and auto_merge_result.get("attempted"):
                lines.append(f"- Gates 1-5 ALL PASSED — auto-merge succeeded: {auto_merge_result.get('detail', 'ok')}")
            else:
                lines.append("- Gates 1–5 ALL PASSED — triggering automatic merge via GitLab API (set `CI_BYPASS_HUMAN_REVIEW=0` to re-enable manual approval).")
        else:
            lines.append("- Human reviewer approval stage is bypassed (`CI_BYPASS_HUMAN_REVIEW=1`), **but auto-merge is BLOCKED** because one or more of Gates 1–5 failed or are missing.")
    else:
        lines.append("### Human Review & Merge Approval Checklist")
        lines.append("- [ ] Single feature / single Pillar confirmed per `AGENTS.md`")
        lines.append("- [ ] Decode component breakdown & prefill `tok/s` acceptable")
        lines.append("- [ ] KLD `p50/p90/p99/p99.9` within effectively-lossless thresholds")
        lines.append("- [ ] Subagent review & mutation-reintroduction matrix reviewed")
        lines.append("- [ ] Approved by human maintainer (Kyle) — click **Approve & Merge**")
    lines.append("")
    return "\n".join(lines)


def trigger_auto_merge_mr_detail() -> tuple[bool, str]:
    """Trigger GitLab auto-merge and return (ok, diagnostic_detail)."""
    api_url = os.environ.get("CI_API_V4_URL", "").rstrip("/")
    proj_id = os.environ.get("CI_PROJECT_ID", "")
    mr_iid = os.environ.get("CI_MERGE_REQUEST_IID", "")
    token = os.environ.get("GITLAB_API_TOKEN", "")
    commit_sha = os.environ.get("CI_COMMIT_SHA", "")
    missing = [
        name
        for name, val in (
            ("CI_API_V4_URL", api_url),
            ("CI_PROJECT_ID", proj_id),
            ("CI_MERGE_REQUEST_IID", mr_iid),
            ("GITLAB_API_TOKEN", token),
        )
        if not val
    ]
    if missing:
        msg = f"missing GitLab MR API env var(s): {', '.join(missing)}"
        print(f"[Gate 6] ERROR: {msg}", file=sys.stderr)
        return False, msg

    url = f"{api_url}/projects/{proj_id}/merge_requests/{mr_iid}/merge"
    headers = {"PRIVATE-TOKEN": token, "Content-Type": "application/json"}
    payload: Dict[str, Any] = {"auto_merge": True, "merge_when_pipeline_succeeds": True}
    if commit_sha:
        payload["sha"] = commit_sha
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            msg = f"auto-merge scheduled/completed for MR !{mr_iid} (HTTP {resp.status})"
            print(f"[Gate 6] {msg}.")
            return True, msg
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        msg = f"auto-merge HTTP {exc.code} for MR !{mr_iid}: {err_body}"
        print(f"[Gate 6] ERROR: {msg}", file=sys.stderr)
        return False, msg
    except (urllib.error.URLError, TimeoutError) as exc:
        msg = f"auto-merge request failed: {exc}"
        print(f"[Gate 6] ERROR: {msg}", file=sys.stderr)
        return False, msg


def trigger_auto_merge_mr() -> bool:
    """Trigger GitLab Merge-When-Pipeline-Succeeds / auto-merge when Gates 1-5 pass and bypass is enabled."""
    ok, _detail = trigger_auto_merge_mr_detail()
    return ok


def post_or_update_mr_note(body: str) -> None:
    # GITLAB_API_TOKEN is a project-scoped Reporter (access_level=20, scope api) token
    # provisioned with protected=True, masked=True, raw=True so it is never exposed to
    # unprotected MR branches. Gate 5 uses zero-privilege Tailscale CLI / ping liveness
    # discovery without needing a GitLab API token, and Gate 6 publishes `ci_merge_report.md`
    # artifact on all MR pipelines and posts MR notes (`/merge_requests/<iid>/notes`) when
    # GITLAB_API_TOKEN is available on protected pipelines.
    # Reporter (access_level=20) cannot push code, edit CI variables, trigger protected
    # pipelines, or merge MRs. CI_BYPASS_HUMAN_REVIEW defaults to "0" and stays strictly
    # protected=True; Gate 6 fails closed if CI_BYPASS_HUMAN_REVIEW=1 is ever set without
    # a Maintainer token.
    api_url = os.environ.get("CI_API_V4_URL", "").rstrip("/")
    proj_id = os.environ.get("CI_PROJECT_ID", "")
    mr_iid = os.environ.get("CI_MERGE_REQUEST_IID", "")
    token = os.environ.get("GITLAB_API_TOKEN", "")
    if not (api_url and proj_id and mr_iid and token):
        print("[Gate 6] GitLab API env not set; report saved locally as artifact only.")
        return

    base = f"{api_url}/projects/{proj_id}/merge_requests/{mr_iid}/notes"
    headers = {"PRIVATE-TOKEN": token, "Content-Type": "application/json"}

    # Check if an existing report note can be updated in place
    existing_id = None
    try:
        req = urllib.request.Request(f"{base}?per_page=100", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            notes = json.loads(resp.read().decode("utf-8"))
        for n in notes:
            if NOTE_MARKER in str(n.get("body", "")):
                existing_id = n["id"]
                break
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[Gate 6] WARN: failed listing MR notes: {exc}", file=sys.stderr)

    data = json.dumps({"body": body}).encode("utf-8")
    if existing_id is not None:
        req = urllib.request.Request(f"{base}/{existing_id}", data=data, headers=headers, method="PUT")
    else:
        req = urllib.request.Request(base, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[Gate 6] MR note {'updated' if existing_id else 'posted'} (HTTP {resp.status}).")
    except urllib.error.URLError as exc:
        print(f"[Gate 6] WARN: failed posting MR note: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--gate4-apple-json", default="")
    ap.add_argument("--thresholds", default="ci/kld_thresholds.json")
    ap.add_argument("--out", default="ci_merge_report.md")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--post-mr-note", action="store_true")
    ap.add_argument("--auto-merge-on-bypass", action="store_true")
    args = ap.parse_args()

    ad = REPO_ROOT / args.artifacts_dir
    thresholds = json.loads((REPO_ROOT / args.thresholds).read_text(encoding="utf-8"))
    g0_gitleaks = _load_json(ad / "gate0_gitleaks.json")
    g0_sast_cpu = _load_json(ad / "gate0_sast_cpu.json")
    g0_sast_macos = _load_json(ad / "gate0_sast_macos.json")
    g1 = _load_json(ad / "gate1_unit_compile.json")
    g1_native = _load_json(ad / "gate1_metal41_objcxx.json")
    g1b_cov = _load_json(ad / "gate1b_coverage_proof_gap.json")
    g2 = _load_json(ad / "gate2_bench_kld.json")
    g3 = _load_json(ad / "gate3_review.json")
    g4 = _load_json(ad / "gate4_mutations.json")
    require_g4_apple = bool(args.gate4_apple_json)
    g4_apple_path = (
        Path(args.gate4_apple_json)
        if Path(args.gate4_apple_json).is_absolute()
        else REPO_ROOT / args.gate4_apple_json
    ) if require_g4_apple else None
    g4_apple = _load_json(g4_apple_path) if g4_apple_path is not None else None
    g5 = _load_json(ad / "gate5_fleet_plan.json")
    bypass = os.environ.get("CI_BYPASS_HUMAN_REVIEW", "0").strip().lower() in ("1", "true", "yes")
    g5_fallback = _is_g5_fallback(g5)
    all_ok = _gates_1_to_5_ok(
        g1,
        g1_native,
        g2,
        g3,
        g4,
        g5,
        g0_gitleaks=g0_gitleaks,
        g0_sast_cpu=g0_sast_cpu,
        g0_sast_macos=g0_sast_macos,
        g1b_cov=g1b_cov,
        g4_apple=g4_apple,
        require_g4_apple=require_g4_apple,
    )

    auto_merge_result: Dict[str, Any] = {"attempted": False, "ok": None, "detail": ""}
    exit_code = 0
    if args.auto_merge_on_bypass and bypass and all_ok and not g5_fallback:
        am_ok, am_detail = trigger_auto_merge_mr_detail()
        auto_merge_result = {"attempted": True, "ok": am_ok, "detail": am_detail}
        if not am_ok:
            exit_code = 1
    elif bypass and all_ok and g5_fallback:
        if args.auto_merge_on_bypass:
            auto_merge_result = {
                "attempted": False,
                "ok": False,
                "detail": "blocked: Gate 5 fell back to mac-studio only (DEGRADED)",
            }
        exit_code = 1

    report = build_markdown_report(
        g1,
        g2,
        g3,
        g4,
        g5,
        thresholds,
        g0_gitleaks=g0_gitleaks,
        g0_sast_cpu=g0_sast_cpu,
        g0_sast_macos=g0_sast_macos,
        g1_native=g1_native,
        g1b_cov=g1b_cov,
        g4_apple=g4_apple,
        require_g4_apple=require_g4_apple,
        bypass_human_review=bypass,
        auto_merge_result=auto_merge_result,
    )
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    out_json_path = Path(args.out_json) if args.out_json else Path(args.out).with_suffix(".json")
    if not out_json_path.is_absolute():
        out_json_path = REPO_ROOT / out_json_path
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    json_payload = {
        "gate": "gate6_human_review_report",
        "bypass_human_review": bypass,
        "gate0_gitleaks_ok": _gate_ok(g0_gitleaks, required_non_skipped=("git_scan", "dir_scan", "suppression_audit")),
        "gate0_sast_cpu_ok": _gate_ok(
            g0_sast_cpu,
            required_mode="cross-platform",
            required_dict_keys=("checks",),
            required_checks_keys=("suppression_audit",),
            required_empty_list_keys=("failures",),
        ),
        "gate0_sast_macos_ok": _gate_ok(
            g0_sast_macos,
            required_mode="macos-native",
            required_dict_keys=("checks",),
            required_checks_keys=("suppression_audit",),
            required_empty_list_keys=("failures",),
        ),
        "gate1b_cov_ok": _g1b_cov_ok(g1b_cov),
        "gate4_apple_ok": _gate_ok(g4_apple, required_list_keys=("suites", "file_mutations")) if require_g4_apple else None,
        "gates_1_to_5_ok": all_ok,
        "gate5_fallback_mac_studio_only": g5_fallback,
        "auto_merge": auto_merge_result,
        "overall_ok": bool(all_ok and exit_code == 0),
        "report_md": args.out,
    }
    out_json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Gate 6] Wrote {args.out} ({len(report)} bytes) and {out_json_path}")

    if args.post_mr_note:
        post_or_update_mr_note(report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
