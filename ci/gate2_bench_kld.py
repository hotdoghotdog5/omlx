#!/usr/bin/env python3
"""Gate 2: Mac Studio Exclusive Benchmark & Effectively-Lossless KLD Regression Gate.

Must run ONLY on mac-studio wrapped inside /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh.
Evaluates:
  (a) Per-decode ms breakdown (attention, moe, dense, indexer, mhc, lm_head, engram,
      host_overhead) AND total_step_ms
  (b) Prefill tok/s (m4096 and long_ctx)
  (c) Forward & reverse KLD percentiles (p50, p90, p99, p99.9) in BOTH nats and bits,
      plus argmax_match_pct on N >= 2,000 real tokens from dsp41_regen_val500.jsonl

Compares against ci/baseline_metrics.json (target branch) and ci/kld_thresholds.json.
Supports --dry-run / --candidate-json / --self-test for safe CPU verification without
acquiring the GPU hardware mutex.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import typing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
LN2 = math.log(2.0)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
GATE2_SENSITIVE_FILES = (
    "ci/run_gate2_mac_studio_bench.py",
    "ci/gate2_bench_kld.py",
    "ci/kld_thresholds.json",
    "ci/baseline_metrics.json",
    "pyproject.toml",
)

DECODE_COMPONENTS = (
    "attention",
    "moe",
    "dense",
    "indexer",
    "mhc",
    "lm_head",
    "engram",
    "host_overhead",
    "total_step_ms",
)
DECODE_B4_METRICS = ("step_ms", "agg_tok_s")
PERCENTILES = ("p50", "p90", "p99", "p99_9")


def _validate_git_ref(ref: str) -> bool:
    return bool(ref and not ref.startswith("-") and "\x00" not in ref and ref.strip() == ref)


def check_omlx_tree_unchanged(
    base_sha: str,
    head_sha: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed check returning (True, meta) iff omlx/ tree is bit-for-bit identical."""
    meta: dict[str, Any] = {
        "base_sha": base_sha,
        "head_sha": head_sha,
        "base_omlx_tree_sha": None,
        "omlx_tree_sha": None,
        "changed_omlx_files": None,
        "reason": "",
    }
    if not _validate_git_ref(base_sha) or not _validate_git_ref(head_sha):
        meta["reason"] = "missing or invalid base_sha/head_sha"
        return False, meta
    git_bin = shutil.which("git") or "/usr/bin/git"

    base_res = subprocess.run(
        [git_bin, "-C", str(repo_root), "rev-parse", f"{base_sha}:omlx"],
        capture_output=True,
        text=True,
        check=False,
    )
    head_res = subprocess.run(
        [git_bin, "-C", str(repo_root), "rev-parse", f"{head_sha}:omlx"],
        capture_output=True,
        text=True,
        check=False,
    )
    if base_res.returncode != 0 or head_res.returncode != 0:
        meta["reason"] = "git rev-parse :omlx failed"
        return False, meta
    base_tree = base_res.stdout.strip()
    head_tree = head_res.stdout.strip()
    meta["base_omlx_tree_sha"] = base_tree
    meta["omlx_tree_sha"] = head_tree
    if not _HEX40_RE.match(base_tree) or not _HEX40_RE.match(head_tree):
        meta["reason"] = "non-SHA output from git rev-parse :omlx"
        return False, meta
    if base_tree != head_tree:
        diff_res = subprocess.run(
            [git_bin, "-C", str(repo_root), "diff", "--name-only", f"{base_sha}..{head_sha}", "--", "omlx/"],
            capture_output=True,
            text=True,
            check=False,
        )
        changed = [ln.strip() for ln in diff_res.stdout.splitlines() if ln.strip()] if diff_res.returncode == 0 else []
        meta["changed_omlx_files"] = changed
        meta["reason"] = "omlx/ tree SHA differs between base and head"
        return False, meta

    diff_res = subprocess.run(
        [git_bin, "-C", str(repo_root), "diff", "--name-only", f"{base_sha}..{head_sha}", "--", "omlx/"],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_res.returncode != 0:
        meta["reason"] = "git diff -- omlx/ failed"
        return False, meta
    changed = [ln.strip() for ln in diff_res.stdout.splitlines() if ln.strip()]
    meta["changed_omlx_files"] = changed
    if changed:
        meta["reason"] = f"omlx/ has {len(changed)} changed file(s)"
        return False, meta
    sens_res = subprocess.run(
        [
            git_bin,
            "-C",
            str(repo_root),
            "diff",
            "--name-only",
            f"{base_sha}..{head_sha}",
            "--",
            *GATE2_SENSITIVE_FILES,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if sens_res.returncode != 0:
        meta["reason"] = "git diff -- gate2 sensitive files failed"
        return False, meta
    changed_sens = [ln.strip() for ln in sens_res.stdout.splitlines() if ln.strip()]
    meta["changed_gate2_sensitive_files"] = changed_sens
    if changed_sens:
        meta["reason"] = f"Gate 2 sensitive file(s) changed: {', '.join(changed_sens)}"
        return False, meta
    return True, meta


def _validate_skip_receipt(
    baseline: dict[str, Any], base_omlx_tree_sha: str
) -> tuple[bool, str, str | None, str | None]:
    """Require a valid baseline receipt commit, golden SHA-256, and matching 40-hex omlx_tree_sha."""
    base_commit = baseline.get("baseline_commit_full")
    if not isinstance(base_commit, str) or not _HEX40_RE.match(base_commit):
        return False, "baseline_metrics.json missing valid 40-hex baseline_commit_full", None, None
    gmeta = baseline.get("golden_logits_meta")
    golden_sha = gmeta.get("npy_sha256") if isinstance(gmeta, dict) else None
    if not isinstance(golden_sha, str) or not _HEX64_RE.match(golden_sha):
        return False, "baseline_metrics.json missing valid 64-hex golden_logits_meta.npy_sha256", None, None
    base_tree_sha = baseline.get("omlx_tree_sha")
    if not isinstance(base_tree_sha, str) or not _HEX40_RE.match(base_tree_sha):
        return False, "baseline_metrics.json missing valid 40-hex omlx_tree_sha", None, None
    if base_tree_sha != base_omlx_tree_sha:
        return (
            False,
            f"baseline_metrics.json omlx_tree_sha={base_tree_sha!r} != {base_omlx_tree_sha}",
            None,
            None,
        )
    return True, "", base_commit, golden_sha


def nats_to_bits(x: Optional[float]) -> Optional[float]:
    return None if x is None else x / LN2


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty sample")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_kld_summary(
    fwd_kl_nats: List[float], rev_kl_nats: List[float], argmax_matches: List[bool]
) -> Dict[str, Any]:
    """Compute p50/p90/p99/p99.9 forward & reverse KL in nats and bits."""
    n = len(fwd_kl_nats)
    if n == 0 or len(rev_kl_nats) != n or len(argmax_matches) != n:
        raise ValueError("mismatched or empty KLD arrays")
    sf = sorted(float(x) for x in fwd_kl_nats)
    sr = sorted(float(x) for x in rev_kl_nats)
    qs = {"p50": 0.50, "p90": 0.90, "p99": 0.99, "p99_9": 0.999}
    fwd_nats = {k: _percentile(sf, q) for k, q in qs.items()}
    rev_nats = {k: _percentile(sr, q) for k, q in qs.items()}
    return {
        "tokens_evaluated": n,
        "forward_kl_nats": fwd_nats,
        "forward_kl_bits": {k: nats_to_bits(v) for k, v in fwd_nats.items()},
        "reverse_kl_nats": rev_nats,
        "reverse_kl_bits": {k: nats_to_bits(v) for k, v in rev_nats.items()},
        "argmax_match_pct": 100.0 * sum(1 for m in argmax_matches if m) / n,
    }


def _is_positive_finite_number(val: Any) -> typing.TypeGuard[int | float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val)) and float(val) > 0.0


def _is_non_negative_finite_number(val: Any) -> typing.TypeGuard[int | float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val)) and float(val) >= 0.0


def validate_baseline(baseline: Dict[str, Any]) -> List[str]:
    """Fail-closed validation ensuring baseline_metrics.json is locked and complete."""
    errors: List[str] = []
    status = str(baseline.get("status", "")).strip()
    if not status or status.lower().startswith("placeholder"):
        errors.append(
            f"baseline_metrics.json status is placeholder/unset ({status!r}); "
            "live locked baseline is required for real Gate 2 runs"
        )

    base_dec = baseline.get("decode_ms")
    if not isinstance(base_dec, dict):
        errors.append("baseline_metrics.json missing required object decode_ms")
    else:
        for comp in DECODE_COMPONENTS:
            bv = base_dec.get(comp)
            if not _is_positive_finite_number(bv):
                errors.append(
                    f"baseline_metrics.json missing/invalid required metric decode_ms.{comp} ({bv!r})"
                )

    base_pre = baseline.get("prefill_tok_s")
    if not isinstance(base_pre, dict):
        errors.append("baseline_metrics.json missing required object prefill_tok_s")
    else:
        for key in ("m4096", "long_ctx"):
            bv = base_pre.get(key)
            if not _is_positive_finite_number(bv):
                errors.append(
                    f"baseline_metrics.json missing/invalid required metric prefill_tok_s.{key} ({bv!r})"
                )
        for key in ("m4096_ced", "long_ctx_ced"):
            if key in base_pre:
                bv = base_pre.get(key)
                if not _is_positive_finite_number(bv):
                    errors.append(
                        f"baseline_metrics.json missing/invalid required metric prefill_tok_s.{key} ({bv!r})"
                    )

    if "decode_b4" in baseline:
        base_b4 = baseline.get("decode_b4")
        if not isinstance(base_b4, dict):
            errors.append("baseline_metrics.json decode_b4 must be an object when present")
        else:
            for key in DECODE_B4_METRICS:
                bv = base_b4.get(key)
                if not _is_positive_finite_number(bv):
                    errors.append(
                        f"baseline_metrics.json missing/invalid required metric decode_b4.{key} ({bv!r})"
                    )

    if "kld" in baseline:
        base_kld = baseline.get("kld")
        if not isinstance(base_kld, dict):
            errors.append("baseline_metrics.json kld must be an object when present")
        else:
            toks = base_kld.get("tokens_evaluated")
            if isinstance(toks, bool) or not isinstance(toks, int) or toks <= 0:
                errors.append(
                    f"baseline_metrics.json missing/invalid required metric kld.tokens_evaluated ({toks!r})"
                )
            for direction in ("forward_kl_nats", "reverse_kl_nats"):
                dmap = base_kld.get(direction)
                if not isinstance(dmap, dict):
                    errors.append(f"baseline_metrics.json missing required object kld.{direction}")
                else:
                    for p in PERCENTILES:
                        pv = dmap.get(p)
                        if not _is_non_negative_finite_number(pv):
                            errors.append(
                                f"baseline_metrics.json missing/invalid required metric kld.{direction}.{p} ({pv!r})"
                            )
            am = base_kld.get("argmax_match_pct")
            if not _is_non_negative_finite_number(am):
                errors.append(
                    f"baseline_metrics.json missing/invalid required metric kld.argmax_match_pct ({am!r})"
                )

    return errors


def _write_failure_report(
    out_path: Path,
    thresholds: Dict[str, Any],
    baseline: Dict[str, Any],
    mode: str,
    failures: List[str],
    warnings: Optional[List[str]] = None,
) -> None:
    report = {
        "gate": "gate2_bench_kld",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "overall_ok": False,
        "thresholds_status": thresholds.get("status"),
        "baseline_status": baseline.get("status"),
        "failures": failures,
        "warnings": warnings or [],
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate_against_gates(
    candidate: Dict[str, Any],
    baseline: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """Check candidate metrics against KLD thresholds and baseline perf regression limits."""
    failures: List[str] = []
    warnings: List[str] = []

    min_tokens = int(thresholds["dataset"]["min_tokens"])
    kld = candidate.get("kld", {})
    raw_toks = kld.get("tokens_evaluated")
    if isinstance(raw_toks, bool) or not isinstance(raw_toks, int) or raw_toks < 0:
        failures.append(f"invalid KLD tokens_evaluated={raw_toks!r}")
    elif raw_toks < min_tokens:
        failures.append(f"KLD tokens_evaluated={raw_toks} < required min_tokens={min_tokens}")

    for direction in ("forward_kl", "reverse_kl"):
        got_nats = kld.get(f"{direction}_nats", {})
        limits = thresholds[f"{direction}_max_nats"]
        for p in PERCENTILES:
            val = got_nats.get(p)
            lim = float(limits[p])
            if val is None:
                failures.append(f"missing {direction}_nats.{p}")
            elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                failures.append(f"non-finite {direction}_nats.{p}={val!r}")
            elif float(val) < 0.0:
                failures.append(f"negative {direction}_nats.{p}={float(val):.6g} < 0")
            elif float(val) > lim:
                failures.append(
                    f"{direction} {p}={float(val):.6g} nats ({float(val)/LN2:.6g} bits) "
                    f"> limit {lim:.6g} nats ({lim/LN2:.6g} bits)"
                )

    am_val = kld.get("argmax_match_pct")
    am_min = float(thresholds["argmax_match_min_pct"])
    if am_val is None:
        failures.append("missing kld.argmax_match_pct")
    elif isinstance(am_val, bool) or not isinstance(am_val, (int, float)) or not math.isfinite(float(am_val)):
        failures.append(f"non-finite kld.argmax_match_pct={am_val!r}")
    elif float(am_val) < 0.0 or float(am_val) > 100.0:
        failures.append(f"out-of-range kld.argmax_match_pct={float(am_val):.3f}% (expected 0..100)")
    elif float(am_val) < am_min:
        failures.append(f"argmax_match_pct={float(am_val):.3f}% < min {am_min:.3f}%")

    # Performance regression diffs vs baseline (fail closed on placeholder or null baseline)
    baseline_errors = validate_baseline(baseline)
    failures.extend(baseline_errors)

    perf_limits = thresholds["perf_regression_limits"]
    raw_min_delta_ms = perf_limits.get("component_decode_ms_min_delta_ms", 0.0)
    if not _is_non_negative_finite_number(raw_min_delta_ms):
        failures.append(
            f"invalid thresholds.perf_regression_limits.component_decode_ms_min_delta_ms={raw_min_delta_ms!r}"
        )
        comp_min_delta_ms: Optional[float] = None
    else:
        comp_min_delta_ms = float(raw_min_delta_ms)

    decode_diffs: Dict[str, Dict[str, Optional[float]]] = {}
    cand_dec = candidate.get("decode_ms", {})
    base_dec = baseline.get("decode_ms", {}) if isinstance(baseline.get("decode_ms"), dict) else {}

    for comp in DECODE_COMPONENTS:
        cv = cand_dec.get(comp)
        bv = base_dec.get(comp)
        if cv is not None and not _is_positive_finite_number(cv):
            decode_diffs[comp] = {"baseline": bv, "candidate": cv, "delta_ms": None, "delta_pct": None}
            failures.append(f"non-finite/invalid decode_ms.{comp}={cv!r}")
        elif cv is not None and _is_positive_finite_number(bv):
            delta_ms = cv - bv
            delta_pct = (delta_ms / bv) * 100.0
            decode_diffs[comp] = {"baseline": bv, "candidate": cv, "delta_ms": delta_ms, "delta_pct": delta_pct}
            if comp == "total_step_ms":
                max_reg = float(perf_limits["total_decode_ms_max_regression_pct"])
                if delta_pct > max_reg:
                    failures.append(
                        f"decode_ms.{comp} regressed +{delta_pct:.2f}% ({bv:.3f} -> {cv:.3f} ms, limit +{max_reg:.2f}%)"
                    )
            else:
                max_reg = float(perf_limits["component_decode_ms_max_regression_pct"])
                if (
                    comp_min_delta_ms is not None
                    and delta_pct > max_reg
                    and delta_ms > comp_min_delta_ms
                ):
                    if comp_min_delta_ms > 0.0:
                        failures.append(
                            f"decode_ms.{comp} regressed +{delta_pct:.2f}% (+{delta_ms:.3f} ms; "
                            f"{bv:.3f} -> {cv:.3f} ms, limit +{max_reg:.2f}% and >{comp_min_delta_ms:.3f} ms)"
                        )
                    else:
                        failures.append(
                            f"decode_ms.{comp} regressed +{delta_pct:.2f}% ({bv:.3f} -> {cv:.3f} ms, limit +{max_reg:.2f}%)"
                        )
        else:
            decode_diffs[comp] = {"baseline": bv, "candidate": cv, "delta_ms": None, "delta_pct": None}
            if cv is None:
                warnings.append(f"decode_ms.{comp} not measured")

    prefill_diffs: Dict[str, Dict[str, Optional[float]]] = {}
    cand_pre = candidate.get("prefill_tok_s", {})
    base_pre = baseline.get("prefill_tok_s", {}) if isinstance(baseline.get("prefill_tok_s"), dict) else {}
    for key, lim_key in (
        ("m4096", "prefill_m4096_tok_s_max_drop_pct"),
        ("long_ctx", "prefill_long_ctx_tok_s_max_drop_pct"),
    ):
        cv = cand_pre.get(key)
        bv = base_pre.get(key)
        if cv is not None and not _is_positive_finite_number(cv):
            prefill_diffs[key] = {"baseline": bv, "candidate": cv, "delta_tok_s": None, "delta_pct": None}
            failures.append(f"non-finite/invalid prefill_tok_s.{key}={cv!r}")
        elif cv is not None and _is_positive_finite_number(bv):
            delta_tps = cv - bv
            delta_pct = (delta_tps / bv) * 100.0
            prefill_diffs[key] = {"baseline": bv, "candidate": cv, "delta_tok_s": delta_tps, "delta_pct": delta_pct}
            max_drop = float(perf_limits[lim_key])
            if delta_pct < -max_drop:
                failures.append(
                    f"prefill_tok_s.{key} dropped {delta_pct:.2f}% ({bv:.1f} -> {cv:.1f} tok/s, limit -{max_drop:.2f}%)"
                )
        else:
            prefill_diffs[key] = {"baseline": bv, "candidate": cv, "delta_tok_s": None, "delta_pct": None}

    for key, lim_key in (
        ("m4096_ced", "prefill_m4096_tok_s_max_drop_pct"),
        ("long_ctx_ced", "prefill_long_ctx_tok_s_max_drop_pct"),
    ):
        cv = cand_pre.get(key)
        if key in base_pre:
            bv = base_pre.get(key)
            if cv is None:
                prefill_diffs[key] = {
                    "baseline": float(bv) if _is_positive_finite_number(bv) else None,
                    "candidate": None,
                    "delta_tok_s": None,
                    "delta_pct": None,
                }
                failures.append(
                    f"candidate missing required prefill_tok_s.{key} (baseline enforces CED prefill gate)"
                )
            elif not _is_positive_finite_number(cv):
                prefill_diffs[key] = {
                    "baseline": float(bv) if _is_positive_finite_number(bv) else None,
                    "candidate": None,
                    "delta_tok_s": None,
                    "delta_pct": None,
                }
                failures.append(f"non-finite/invalid prefill_tok_s.{key}={cv!r}")
            elif _is_positive_finite_number(bv):
                cv_f = float(cv)
                bv_f = float(bv)
                delta_tps = cv_f - bv_f
                delta_pct = (delta_tps / bv_f) * 100.0
                prefill_diffs[key] = {
                    "baseline": bv_f,
                    "candidate": cv_f,
                    "delta_tok_s": delta_tps,
                    "delta_pct": delta_pct,
                }
                max_drop = float(perf_limits[lim_key])
                if delta_pct < -max_drop:
                    failures.append(
                        f"prefill_tok_s.{key} dropped {delta_pct:.2f}% ({bv_f:.1f} -> {cv_f:.1f} tok/s, limit -{max_drop:.2f}%)"
                    )
        else:
            warnings.append(
                f"baseline_metrics.json lacks prefill_tok_s.{key}; skipping CED prefill regression check until baseline is ratcheted"
            )
            if cv is not None and not _is_positive_finite_number(cv):
                prefill_diffs[key] = {
                    "baseline": None,
                    "candidate": None,
                    "delta_tok_s": None,
                    "delta_pct": None,
                }
                failures.append(f"non-finite/invalid prefill_tok_s.{key}={cv!r}")
            elif cv is not None:
                prefill_diffs[key] = {
                    "baseline": None,
                    "candidate": float(cv),
                    "delta_tok_s": None,
                    "delta_pct": None,
                }

    decode_b4_diffs: dict[str, dict[str, float | None]] = {}
    cand_b4 = candidate.get("decode_b4")
    base_b4 = baseline.get("decode_b4")
    if isinstance(base_b4, dict):
        b4_step_lim = float(perf_limits.get("decode_b4_step_ms_max_regression_pct", 2.0))
        b4_tps_lim = float(perf_limits.get("decode_b4_agg_tok_s_max_drop_pct", 2.0))
        if not isinstance(cand_b4, dict):
            failures.append("candidate missing required decode_b4 metrics (baseline enforces B=4 gate)")
            for key in DECODE_B4_METRICS:
                raw_bv = base_b4.get(key)
                decode_b4_diffs[key] = {
                    "baseline": float(raw_bv) if _is_positive_finite_number(raw_bv) else None,
                    "candidate": None,
                    "delta": None,
                    "delta_pct": None,
                }
        else:
            for key, max_lim, is_latency in (
                ("step_ms", b4_step_lim, True),
                ("agg_tok_s", b4_tps_lim, False),
            ):
                cv = cand_b4.get(key)
                bv = base_b4.get(key)
                if not _is_positive_finite_number(cv):
                    decode_b4_diffs[key] = {
                        "baseline": float(bv) if _is_positive_finite_number(bv) else None,
                        "candidate": None,
                        "delta": None,
                        "delta_pct": None,
                    }
                    failures.append(f"non-finite/invalid decode_b4.{key}={cv!r}")
                elif _is_positive_finite_number(bv):
                    cv_f = float(cv)
                    bv_f = float(bv)
                    delta = cv_f - bv_f
                    delta_pct = (delta / bv_f) * 100.0
                    decode_b4_diffs[key] = {
                        "baseline": bv_f,
                        "candidate": cv_f,
                        "delta": delta,
                        "delta_pct": delta_pct,
                    }
                    if is_latency and delta_pct > max_lim:
                        failures.append(
                            f"decode_b4.{key} regressed +{delta_pct:.2f}% ({bv_f:.3f} -> {cv_f:.3f} ms, limit +{max_lim:.2f}%)"
                        )
                    elif not is_latency and delta_pct < -max_lim:
                        failures.append(
                            f"decode_b4.{key} dropped {delta_pct:.2f}% ({bv_f:.1f} -> {cv_f:.1f} tok/s, limit -{max_lim:.2f}%)"
                        )
    else:
        warnings.append("baseline_metrics.json lacks decode_b4; skipping B=4 regression check until baseline is ratcheted")
        if isinstance(cand_b4, dict):
            for key in DECODE_B4_METRICS:
                cv = cand_b4.get(key)
                if cv is not None and not _is_positive_finite_number(cv):
                    decode_b4_diffs[key] = {"baseline": None, "candidate": None, "delta": None, "delta_pct": None}
                    failures.append(f"non-finite/invalid decode_b4.{key}={cv!r}")
                else:
                    decode_b4_diffs[key] = {
                        "baseline": None,
                        "candidate": float(cv) if _is_positive_finite_number(cv) else None,
                        "delta": None,
                        "delta_pct": None,
                    }

    attribution = compute_kld_attribution(candidate, baseline)
    return {
        "overall_ok": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "decode_diffs": decode_diffs,
        "decode_b4_diffs": decode_b4_diffs,
        "prefill_diffs": prefill_diffs,
        "kld_attribution": attribution,
    }


def compute_kld_attribution(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    parent_kld: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute dual total + per-MR incremental KLD/KLR attribution and perf-ROI metrics."""
    raw_ck = candidate.get("kld")
    raw_bk = baseline.get("kld")
    cand_kld: dict[str, Any] = raw_ck if isinstance(raw_ck, dict) else {}
    base_kld: dict[str, Any] = raw_bk if isinstance(raw_bk, dict) else {}
    inc_kld = parent_kld if isinstance(parent_kld, dict) else candidate.get("incremental_kld")

    delta_total_kld: dict[str, Any] = {}
    max_delta_fwd = 0.0
    max_delta_rev = 0.0
    for direction in ("forward_kl_nats", "reverse_kl_nats"):
        raw_cm = cand_kld.get(direction)
        raw_bm = base_kld.get(direction)
        c_map: dict[str, Any] = raw_cm if isinstance(raw_cm, dict) else {}
        b_map: dict[str, Any] = raw_bm if isinstance(raw_bm, dict) else {}
        d_map: dict[str, float | None] = {}
        for p in PERCENTILES:
            cv = c_map.get(p)
            bv = b_map.get(p)
            if _is_non_negative_finite_number(cv) and _is_non_negative_finite_number(bv):
                diff = round(float(cv) - float(bv), 9)
                d_map[p] = diff
                if direction == "forward_kl_nats" and diff > max_delta_fwd:
                    max_delta_fwd = diff
                elif direction == "reverse_kl_nats" and diff > max_delta_rev:
                    max_delta_rev = diff
            else:
                d_map[p] = None
        delta_total_kld[direction] = d_map

    c_am = cand_kld.get("argmax_match_pct")
    b_am = base_kld.get("argmax_match_pct")
    if _is_non_negative_finite_number(c_am) and _is_non_negative_finite_number(b_am):
        delta_total_kld["argmax_match_pct_delta"] = round(float(c_am) - float(b_am), 6)
    else:
        delta_total_kld["argmax_match_pct_delta"] = None

    def _delta(obj_a: Any, obj_b: Any, key: str) -> float | None:
        if not isinstance(obj_a, dict) or not isinstance(obj_b, dict):
            return None
        va = obj_a.get(key)
        vb = obj_b.get(key)
        if _is_positive_finite_number(va) and _is_positive_finite_number(vb):
            return round(float(va) - float(vb), 6)
        return None

    b1_delta = _delta(candidate.get("decode_ms"), baseline.get("decode_ms"), "total_step_ms")
    b4_delta = _delta(candidate.get("decode_b4"), baseline.get("decode_b4"), "step_ms")
    m4k_delta = _delta(candidate.get("prefill_tok_s"), baseline.get("prefill_tok_s"), "m4096")
    lctx_delta = _delta(candidate.get("prefill_tok_s"), baseline.get("prefill_tok_s"), "long_ctx")
    m4k_ced_delta = _delta(candidate.get("prefill_tok_s"), baseline.get("prefill_tok_s"), "m4096_ced")
    lctx_ced_delta = _delta(candidate.get("prefill_tok_s"), baseline.get("prefill_tok_s"), "long_ctx_ced")
    max_delta_kl = max(max_delta_fwd, max_delta_rev)
    any_perf_improved = (
        (b1_delta is not None and b1_delta < 0.0)
        or (b4_delta is not None and b4_delta < 0.0)
        or (m4k_delta is not None and m4k_delta > 0.0)
        or (lctx_delta is not None and lctx_delta > 0.0)
        or (m4k_ced_delta is not None and m4k_ced_delta > 0.0)
        or (lctx_ced_delta is not None and lctx_ced_delta > 0.0)
    )
    if max_delta_kl <= 0.0 and any_perf_improved:
        roi: float | None = None
        roi_label = "lossless_gain"
    elif max_delta_kl > 0.0:
        speedup_ms = -b1_delta if b1_delta is not None else (-b4_delta if b4_delta is not None else None)
        roi = round(speedup_ms / max_delta_kl, 4) if speedup_ms is not None else None
        roi_label = "measured"
    else:
        roi = None
        roi_label = "neutral"

    return {
        "total_kld": cand_kld or None,
        "delta_total_kld": delta_total_kld,
        "incremental_kld": inc_kld if isinstance(inc_kld, dict) else None,
        "perf_deltas": {
            "decode_b1_delta_ms": b1_delta,
            "decode_b4_delta_ms": b4_delta,
            "prefill_m4096_delta_tps": m4k_delta,
            "prefill_long_ctx_delta_tps": lctx_delta,
            "prefill_m4096_ced_delta_tps": m4k_ced_delta,
            "prefill_long_ctx_ced_delta_tps": lctx_ced_delta,
        },
        "max_delta_fwd_kl_nats": round(max_delta_fwd, 9),
        "max_delta_rev_kl_nats": round(max_delta_rev, 9),
        "max_delta_kl_nats": round(max_delta_kl, 9),
        "speedup_per_kl_roi": roi,
        "roi_label": roi_label,
    }


def record_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically append/update an MR entry in kld_attribution_ledger.json."""
    if not ledger_path.is_file():
        raise FileNotFoundError(f"KLD attribution ledger not found: {ledger_path}")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(ledger, dict) or ledger.get("schema_version") != 1 or not isinstance(ledger.get("entries"), list):
        raise ValueError(f"Invalid KLD attribution ledger schema in {ledger_path}")
    entries: list[dict[str, Any]] = ledger["entries"]
    mr_key = entry.get("mr_iid")
    sha_key = entry.get("commit_sha")
    replaced = False
    for idx, cur in enumerate(entries):
        if isinstance(cur, dict) and cur.get("mr_iid") == mr_key and cur.get("commit_sha") == sha_key:
            entries[idx] = entry
            replaced = True
            break
    if not replaced:
        entries.append(entry)
    tmp_path = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(ledger_path)
    return ledger


def run_self_test(thresholds: Dict[str, Any], baseline: Dict[str, Any]) -> int:
    """Validate KLD math, fail-closed placeholder checks, and regression detection."""
    live_base = {
        "status": "locked",
        "decode_ms": {c: 1.0 for c in DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
    }
    good = {
        "decode_ms": {c: 1.0 for c in DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
        "kld": compute_kld_summary(
            [1e-5] * 2000, [1.2e-5] * 2000, [True] * 1995 + [False] * 5
        ),
    }
    good_res = evaluate_against_gates(good, live_base, thresholds)
    assert good_res["overall_ok"], f"Expected synthetic good case to pass: {good_res['failures']}"

    if str(baseline.get("status", "")).lower().startswith("placeholder"):
        ph_res = evaluate_against_gates(good, baseline, thresholds)
        assert not ph_res["overall_ok"] and any("placeholder" in f for f in ph_res["failures"]), (
            "Expected placeholder baseline to fail closed"
        )

    bad_kld = {
        "decode_ms": {c: 1.0 for c in DECODE_COMPONENTS},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
        "kld": compute_kld_summary(
            [6e-2] * 2000, [6e-2] * 2000, [True] * 1800 + [False] * 200
        ),
    }
    bad_res = evaluate_against_gates(bad_kld, live_base, thresholds)
    assert not bad_res["overall_ok"] and len(bad_res["failures"]) >= 5, "Expected KLD violations to be caught"

    # Individual boundary failures for each percentile and argmax threshold
    base_kld = {
        "tokens_evaluated": 2000,
        "forward_kl_nats": {"p50": 1e-5, "p90": 1e-5, "p99": 1e-5, "p99_9": 1e-5},
        "reverse_kl_nats": {"p50": 1e-5, "p90": 1e-5, "p99": 1e-5, "p99_9": 1e-5},
        "argmax_match_pct": 99.5,
    }
    for direction, max_key in (
        ("forward_kl_nats", "forward_kl_max_nats"),
        ("reverse_kl_nats", "reverse_kl_max_nats"),
    ):
        for pct in PERCENTILES:
            kld_case = {
                "tokens_evaluated": 2000,
                "forward_kl_nats": dict(base_kld["forward_kl_nats"]),
                "reverse_kl_nats": dict(base_kld["reverse_kl_nats"]),
                "argmax_match_pct": 99.5,
            }
            kld_case[direction][pct] = float(thresholds[max_key][pct]) + 1e-6
            r_case = evaluate_against_gates({**good, "kld": kld_case}, live_base, thresholds)
            dir_label = direction.removesuffix("_nats")
            assert not r_case["overall_ok"] and len(r_case["failures"]) == 1, (
                f"Expected exact single failure for {direction}.{pct}, got {r_case['failures']}"
            )
            assert dir_label in r_case["failures"][0] and pct in r_case["failures"][0], (
                f"Expected {dir_label} and {pct} in failure message, got {r_case['failures'][0]!r}"
            )
    r_am = evaluate_against_gates(
        {
            **good,
            "kld": {
                **base_kld,
                "argmax_match_pct": float(thresholds["argmax_match_min_pct"]) - 0.01,
            },
        },
        live_base,
        thresholds,
    )
    assert not r_am["overall_ok"] and len(r_am["failures"]) == 1 and "argmax_match_pct" in r_am["failures"][0]

    # Exact boundary equality (== threshold) must pass.
    at_eq_kld = {
        "tokens_evaluated": 2000,
        "forward_kl_nats": {p: float(thresholds["forward_kl_max_nats"][p]) for p in PERCENTILES},
        "reverse_kl_nats": {p: float(thresholds["reverse_kl_max_nats"][p]) for p in PERCENTILES},
        "argmax_match_pct": float(thresholds["argmax_match_min_pct"]),
    }
    r_eq = evaluate_against_gates({**good, "kld": at_eq_kld}, live_base, thresholds)
    assert r_eq["overall_ok"], f"Exact boundary equality should pass: {r_eq['failures']}"

    # Under-minimum tokens_evaluated (< 2000) must fail closed.
    r_low_tok = evaluate_against_gates({**good, "kld": {**at_eq_kld, "tokens_evaluated": 1999}}, live_base, thresholds)
    assert not r_low_tok["overall_ok"] and any("tokens_evaluated" in f for f in r_low_tok["failures"])

    # Non-finite NaN / Inf values must fail closed.
    for nf_val in (float("nan"), float("inf")):
        r_nf = evaluate_against_gates(
            {**good, "kld": {**base_kld, "forward_kl_nats": {**base_kld["forward_kl_nats"], "p50": nf_val}}},
            live_base,
            thresholds,
        )
        assert not r_nf["overall_ok"] and any("non-finite" in f for f in r_nf["failures"])
    r_nf_am = evaluate_against_gates(
        {**good, "kld": {**base_kld, "argmax_match_pct": float("nan")}},
        live_base,
        thresholds,
    )
    assert not r_nf_am["overall_ok"] and any("non-finite" in f for f in r_nf_am["failures"])

    # Negative KLD, out-of-range argmax_match_pct (> 100), and bool inputs must fail closed.
    r_neg = evaluate_against_gates(
        {**good, "kld": {**base_kld, "forward_kl_nats": {**base_kld["forward_kl_nats"], "p50": -1e-4}}},
        live_base,
        thresholds,
    )
    assert not r_neg["overall_ok"] and any("negative forward_kl_nats.p50" in f for f in r_neg["failures"])
    r_am_hi = evaluate_against_gates(
        {**good, "kld": {**base_kld, "argmax_match_pct": 100.1}},
        live_base,
        thresholds,
    )
    assert not r_am_hi["overall_ok"] and any("out-of-range kld.argmax_match_pct" in f for f in r_am_hi["failures"])
    r_bool_tok = evaluate_against_gates({**good, "kld": {**base_kld, "tokens_evaluated": True}}, live_base, thresholds)
    assert not r_bool_tok["overall_ok"] and any("tokens_evaluated" in f for f in r_bool_tok["failures"])
    r_bool_kld = evaluate_against_gates(
        {**good, "kld": {**base_kld, "reverse_kl_nats": {**base_kld["reverse_kl_nats"], "p90": False}}},
        live_base,
        thresholds,
    )
    assert not r_bool_kld["overall_ok"] and any("non-finite reverse_kl_nats.p90" in f for f in r_bool_kld["failures"])
    r_bool_am = evaluate_against_gates(
        {**good, "kld": {**base_kld, "argmax_match_pct": True}},
        live_base,
        thresholds,
    )
    assert not r_bool_am["overall_ok"] and any("non-finite kld.argmax_match_pct" in f for f in r_bool_am["failures"])

    bad_perf = {
        "decode_ms": {**{c: 1.0 for c in DECODE_COMPONENTS}, "moe": 1.20, "total_step_ms": 1.05},
        "prefill_tok_s": {"m4096": 1100.0, "long_ctx": 900.0},
        "kld": good["kld"],
    }
    perf_res = evaluate_against_gates(bad_perf, live_base, thresholds)
    assert not perf_res["overall_ok"] and any("moe" in f for f in perf_res["failures"])
    assert any("total_step_ms" in f for f in perf_res["failures"])
    assert any("m4096" in f for f in perf_res["failures"])

    # Sub-ms component noise floor (0.15 ms) passes small jitter; total_step_ms has NO floor.
    subms_base = {
        "status": "locked",
        "decode_ms": {**{c: 1.0 for c in DECODE_COMPONENTS}, "host_overhead": 0.181, "total_step_ms": 18.254},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
    }
    subms_jitter = {
        "decode_ms": {**subms_base["decode_ms"], "host_overhead": 0.230},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
        "kld": good["kld"],
    }
    subms_res = evaluate_against_gates(subms_jitter, subms_base, thresholds)
    assert subms_res["overall_ok"], f"Expected sub-ms jitter within floor to pass: {subms_res['failures']}"
    total_only_reg = {
        "decode_ms": {**subms_base["decode_ms"], "total_step_ms": 18.254 * 1.025},
        "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 900.0},
        "kld": good["kld"],
    }
    total_res = evaluate_against_gates(total_only_reg, subms_base, thresholds)
    assert not total_res["overall_ok"] and any("total_step_ms" in f for f in total_res["failures"])
    for bad_floor in (-0.01, float("nan"), float("inf"), True):
        bad_th = {
            **thresholds,
            "perf_regression_limits": {
                **thresholds["perf_regression_limits"],
                "component_decode_ms_min_delta_ms": bad_floor,
            },
        }
        bf_res = evaluate_against_gates(good, live_base, bad_th)
        assert not bf_res["overall_ok"] and any("component_decode_ms_min_delta_ms" in f for f in bf_res["failures"])
    print("[Gate 2] self-test PASS (good passes, placeholder fails closed, KLD/decode/prefill regressions caught).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="ci/kld_thresholds.json")
    ap.add_argument("--baseline", default="ci/baseline_metrics.json")
    ap.add_argument("--candidate-json", default="")
    ap.add_argument("--bench-cmd", default=os.environ.get("CI_GATE2_BENCH_CMD", ""))
    ap.add_argument("--mutex-script", default="/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh")
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA", ""))
    ap.add_argument("--head-sha", default=os.environ.get("CI_COMMIT_SHA", "HEAD"))
    ap.add_argument("--skip-if-omlx-unchanged", action="store_true")
    ap.add_argument("--record-ledger", default="")
    ap.add_argument("--mr-iid", default=os.environ.get("CI_MERGE_REQUEST_IID", "local"))
    ap.add_argument("--branch", default=os.environ.get("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", "local"))
    ap.add_argument("--out", default="artifacts/gate2_bench_kld.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    thresholds = json.loads((REPO_ROOT / args.thresholds).read_text(encoding="utf-8"))
    baseline = json.loads((REPO_ROOT / args.baseline).read_text(encoding="utf-8"))

    if args.self_test:
        return run_self_test(thresholds, baseline)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_if_omlx_unchanged:
        base_errs = validate_baseline(baseline)
        if not base_errs:
            unchanged, tree_meta = check_omlx_tree_unchanged(args.base_sha, args.head_sha, REPO_ROOT)
            if unchanged:
                rcpt_ok, rcpt_reason, rcpt_commit, rcpt_golden = _validate_skip_receipt(
                    baseline, str(tree_meta["base_omlx_tree_sha"])
                )
                if rcpt_ok:
                    report = {
                        "gate": "gate2_bench_kld",
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "mode": "skipped_unchanged_omlx",
                        "overall_ok": True,
                        "skipped_unchanged_omlx_tree": True,
                        "base_sha": tree_meta["base_sha"],
                        "head_sha": tree_meta["head_sha"],
                        "base_omlx_tree_sha": tree_meta["base_omlx_tree_sha"],
                        "omlx_tree_sha": tree_meta["omlx_tree_sha"],
                        "base_receipt_commit": rcpt_commit,
                        "base_golden_sha256": rcpt_golden,
                        "changed_omlx_files": [],
                        "thresholds_status": thresholds.get("status"),
                        "baseline_status": baseline.get("status"),
                        "baseline_valid": True,
                        "failures": [],
                        "warnings": [],
                    }
                    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[Gate 2] SKIP (omlx/ unchanged, tree={tree_meta['omlx_tree_sha'][:12]}) -> {args.out}"
                    )
                    return 0
                print(f"[Gate 2] omlx/ skip declined ({rcpt_reason}); running full benchmark.")
            else:
                print(f"[Gate 2] omlx/ skip declined ({tree_meta['reason']}); running full benchmark.")

    if args.dry_run:
        report = {
            "gate": "gate2_bench_kld",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "dry_run",
            "overall_ok": True,
            "thresholds_status": thresholds.get("status"),
            "baseline_status": baseline.get("status"),
            "dataset": thresholds["dataset"],
            "mutex_script_present": Path(args.mutex_script).is_file(),
            "note": "GPU benchmark NOT executed in --dry-run mode. Live CI invokes --bench-cmd inside run_exclusive.sh.",
        }
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 2] dry-run OK -> {args.out}")
        return 0

    bench_cmd = args.bench_cmd.strip()
    if args.candidate_json:
        candidate = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
    elif bench_cmd:
        baseline_errors = validate_baseline(baseline)
        if baseline_errors:
            _write_failure_report(
                out_path, thresholds, baseline, "invalid_baseline", baseline_errors
            )
            print("[Gate 2] FAIL: baseline_metrics.json is not ready for live Gate 2:", file=sys.stderr)
            for err in baseline_errors:
                print(f"  [FAIL] {err}", file=sys.stderr)
            return 2
        mutex = Path(args.mutex_script)
        if not mutex.is_file():
            msg = f"GPU mutex script missing: {mutex}"
            _write_failure_report(out_path, thresholds, baseline, "missing_mutex", [msg])
            print(f"[Gate 2] FAIL: {msg}", file=sys.stderr)
            return 2
        cand_file = out_path.parent / "gate2_candidate_raw.json"
        env = dict(os.environ)
        env["GATE2_OUT_JSON"] = str(cand_file)
        env["GATE2_VAL_JSONL"] = str(thresholds["dataset"]["default_path"])
        env["GATE2_MIN_TOKENS"] = str(thresholds["dataset"]["min_tokens"])
        cmd = [str(mutex), "gitlab-ci-gate2", "--", "bash", "-lc", bench_cmd]
        res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
        if res.returncode != 0:
            msg = f"benchmark command exited {res.returncode}"
            _write_failure_report(out_path, thresholds, baseline, "bench_cmd_failed", [msg])
            print(f"[Gate 2] FAIL: {msg}", file=sys.stderr)
            return res.returncode
        candidate = json.loads(cand_file.read_text(encoding="utf-8"))
    else:
        msg = "CI_GATE2_BENCH_CMD is not configured (provide --bench-cmd or --candidate-json)"
        _write_failure_report(out_path, thresholds, baseline, "unconfigured", [msg])
        print(f"[Gate 2] FAIL: {msg}", file=sys.stderr)
        return 2

    verdict = evaluate_against_gates(candidate, baseline, thresholds)
    report = {
        "gate": "gate2_bench_kld",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "thresholds_status": thresholds.get("status"),
        "baseline_status": baseline.get("status"),
        "candidate": candidate,
        **verdict,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.record_ledger:
        ledger_path = Path(args.record_ledger)
        if not ledger_path.is_absolute():
            ledger_path = REPO_ROOT / ledger_path
        entry = {
            "timestamp_utc": report["timestamp_utc"],
            "mr_iid": str(args.mr_iid),
            "branch": str(args.branch),
            "commit_sha": str(candidate.get("git_commit_full") or candidate.get("git_commit") or args.head_sha),
            "baseline_commit": baseline.get("baseline_commit_full") or baseline.get("baseline_commit"),
            "overall_ok": report["overall_ok"],
            "attribution": report["kld_attribution"],
        }
        record_ledger_entry(ledger_path, entry)
        print(f"[Gate 2] Recorded KLD attribution ledger entry -> {ledger_path}")
    print(f"[Gate 2] overall_ok={report['overall_ok']} failures={len(report['failures'])}")
    for f in report["failures"]:
        print(f"  [FAIL] {f}")
    for w in report["warnings"]:
        print(f"  [WARN] {w}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
