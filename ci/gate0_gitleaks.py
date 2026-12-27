#!/usr/bin/env python3
"""Gate 0: Fail-Closed Bare-Metal Gitleaks Secret Scanner & Suppression Audit.

Scans ALL three MR surfaces with `--redact` and `--ignore-gitleaks-allow`:
  1. Full MR commit range (`gitleaks git --log-opts=<base>..HEAD`)
  2. Current working tree (`gitleaks dir --no-banner`) excluding `.git`, `.lake`, `build`
  3. Inline suppression audit rejecting any newly added gitleaks inline allow
     comment in `<base>..HEAD` (or working-tree diff) unless explicitly allowlisted
     via a `SUPPRESSION_ALLOW:` entry in `ci/gitleaks.toml`.

Exits non-zero if `gitleaks` is missing, `base_sha` is missing/unreachable on an MR
event, any scan errors or emits malformed JSON, any secret is found, or any
unauthorized gitleaks allow-directive suppression is added.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPRESSION_RE = re.compile(r"gitleaks\s*:\s*allow", re.IGNORECASE)
SUPPRESSION_ALLOW_MARKER = "SUPPRESSION_ALLOW:"
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# Applied ONLY to `gitleaks dir` via a temporary config copy so `gitleaks git`
# never skips secrets committed (and possibly later deleted) under these paths.
DIR_ONLY_EXCLUDED_PATHS: Tuple[str, ...] = (
    r"^\.git(?:/|$)",
    r"(?:^|/)\.lake(?:/|$)",
    r"^build(?:/|$)",
    r"(?:^|/)__pycache__/.*\.pyc$",
)
FORBIDDEN_TRACKED_PATH_RES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("build/", re.compile(r"^build(?:/|$)")),
    (".lake/", re.compile(r"(?:^|/)\.lake(?:/|$)")),
    ("__pycache__/*.pyc", re.compile(r"(?:^|/)__pycache__/.*\.pyc$")),
)


def _run(
    cmd: List[str],
    *,
    cwd: Path,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _sanitize_findings(raw_items: List[Any]) -> List[Dict[str, Any]]:
    """Strip raw secret/match/line fields as defense-in-depth beyond `--redact`."""
    sanitized: List[Dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        sanitized.append({
            "rule_id": str(item.get("RuleID") or "unknown"),
            "file": str(item.get("File") or ""),
            "start_line": int(item.get("StartLine") or 0),
            "end_line": int(item.get("EndLine") or 0),
            "commit": str(item.get("Commit") or ""),
            "fingerprint": str(item.get("Fingerprint") or ""),
            "description": str(item.get("Description") or ""),
        })
    return sanitized


def _parse_gitleaks_report(report_path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    if not report_path.is_file():
        return None, f"gitleaks report file missing: {report_path}"
    raw_text = report_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        return None, "gitleaks emitted empty report file"
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"malformed JSON in gitleaks report: {exc}"
    if not isinstance(parsed, list):
        return None, f"expected JSON list in gitleaks report, got {type(parsed).__name__}"
    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            return None, f"expected dict entry at index {idx} in gitleaks report, got {type(entry).__name__}"
    return _sanitize_findings(parsed), None


def _gitleaks_version(gitleaks_bin: str) -> str:
    try:
        res = _run([gitleaks_bin, "version"], cwd=REPO_ROOT, timeout=15)
        if res.returncode == 0:
            return (res.stdout or res.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return "unknown"


def resolve_and_verify_base_sha(
    repo_root: Path,
    base_sha: str,
    head_sha: str,
    *,
    require_base_sha: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve and verify reachability of base_sha..head_sha in git history."""
    candidate = base_sha.strip()
    if not candidate:
        if require_base_sha:
            return None, "missing required base_sha (CI_MERGE_REQUEST_DIFF_BASE_SHA) on merge request event"
        candidate = "HEAD~1"

    res_base = _run(["git", "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"], cwd=repo_root, timeout=30)
    if res_base.returncode != 0 or not res_base.stdout.strip():
        return None, f"base_sha '{candidate}' is unreachable or invalid (ensure GIT_DEPTH=0)"
    resolved_base = res_base.stdout.strip()

    res_head = _run(["git", "rev-parse", "--verify", "--quiet", f"{head_sha}^{{commit}}"], cwd=repo_root, timeout=30)
    if res_head.returncode != 0 or not res_head.stdout.strip():
        return None, f"head_sha '{head_sha}' is unreachable or invalid"
    resolved_head = res_head.stdout.strip()

    res_mb = _run(["git", "merge-base", resolved_base, resolved_head], cwd=repo_root, timeout=30)
    if res_mb.returncode != 0 or not res_mb.stdout.strip():
        return None, f"no common merge-base between {resolved_base[:12]} and {resolved_head[:12]}"

    return resolved_base, None


def _write_dir_scan_config(base_config_path: Path, dest_path: Path) -> Path:
    """Create a temporary gitleaks config appending dir-only artifact exclusions.

    Keeping `DIR_ONLY_EXCLUDED_PATHS` out of `ci/gitleaks.toml` guarantees that
    `gitleaks git` (and any standalone `--config ci/gitleaks.toml` invocation)
    still scans commits touching `build/`, `.lake/`, and `__pycache__/*.pyc`.
    """
    cfg_text = base_config_path.read_text(encoding="utf-8", errors="replace")
    if cfg_text and not cfg_text.endswith("\n"):
        cfg_text += "\n"
    paths_toml = "\n".join(f"  '''{pat}'''," for pat in DIR_ONLY_EXCLUDED_PATHS)
    dir_cfg = (
        f"{cfg_text}\n"
        "[[allowlists]]\n"
        'description = "Exclude VCS metadata and generated build/bytecode artifacts from dir scans only"\n'
        "paths = [\n"
        f"{paths_toml}\n"
        "]\n"
    )
    dest_path.write_text(dir_cfg, encoding="utf-8")
    return dest_path


def _run_gitleaks_subcommand(
    gitleaks_bin: str,
    subcmd: str,
    *,
    repo_root: Path,
    config_path: Path,
    extra_args: List[str],
    timeout: int,
    dir_only_excludes: bool = False,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="omlx_gitleaks_") as td:
        effective_config = config_path
        if dir_only_excludes:
            effective_config = _write_dir_scan_config(config_path, Path(td) / "dir_gitleaks.toml")
        report_path = Path(td) / "report.json"
        cmd = [
            gitleaks_bin,
            subcmd,
            "--config",
            str(effective_config),
            "--no-banner",
            "--no-color",
            "--redact",
            "--ignore-gitleaks-allow",
            "--report-format",
            "json",
            "--report-path",
            str(report_path),
            "--exit-code",
            "1",
            *extra_args,
            ".",
        ]
        try:
            proc = _run(cmd, cwd=repo_root, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "skipped": False,
                "exit_code": -1,
                "findings_count": 0,
                "findings": [],
                "errors": [f"gitleaks {subcmd} timed out after {timeout}s"],
            }
        except OSError as exc:
            return {
                "ok": False,
                "skipped": False,
                "exit_code": -1,
                "findings_count": 0,
                "findings": [],
                "errors": [f"gitleaks {subcmd} failed to execute: {exc}"],
            }

        if proc.returncode not in (0, 1):
            err_tail = (proc.stderr or proc.stdout or "").strip()[:600]
            return {
                "ok": False,
                "skipped": False,
                "exit_code": proc.returncode,
                "findings_count": 0,
                "findings": [],
                "errors": [f"gitleaks {subcmd} exited {proc.returncode}: {err_tail}"],
            }

        findings, parse_err = _parse_gitleaks_report(report_path)
        if parse_err is not None or findings is None:
            return {
                "ok": False,
                "skipped": False,
                "exit_code": proc.returncode,
                "findings_count": 0,
                "findings": [],
                "errors": [parse_err or "failed parsing gitleaks report"],
            }

        ok = proc.returncode == 0 and len(findings) == 0
        errors: List[str] = []
        if not ok:
            errors.append(f"gitleaks {subcmd} detected {len(findings)} secret finding(s)")
        return {
            "ok": ok,
            "skipped": False,
            "exit_code": proc.returncode,
            "findings_count": len(findings),
            "findings": findings,
            "errors": errors,
        }


def _parse_toml_string_array(text: str, key: str) -> List[str]:
    """Parse a TOML string array for `key` without truncating on `[` or `]` inside strings."""
    m = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*\[", text)
    if not m:
        return []
    i = m.end()
    n = len(text)
    items: List[str] = []
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        ch = text[i]
        if ch == "]":
            break
        if ch == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if text.startswith("'''", i):
            end = text.find("'''", i + 3)
            if end == -1:
                break
            items.append(text[i + 3 : end])
            i = end + 3
        elif text.startswith('"""', i):
            end = text.find('"""', i + 3)
            if end == -1:
                break
            items.append(text[i + 3 : end])
            i = end + 3
        elif ch == "'":
            end = text.find("'", i + 1)
            if end == -1:
                break
            items.append(text[i + 1 : end])
            i = end + 1
        elif ch == '"':
            i += 1
            buf: List[str] = []
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}.get(nxt, nxt))
                    i += 2
                elif c == '"':
                    i += 1
                    break
                else:
                    buf.append(c)
                    i += 1
            items.append("".join(buf))
        else:
            break
    return items


def load_suppression_allowlist(config_path: Path) -> List[Tuple[List[re.Pattern[str]], List[re.Pattern[str]]]]:
    """Parse optional `[[allowlists]]` blocks marked with `SUPPRESSION_ALLOW:` in config.

    Uses stdlib `tomllib` when available (Python 3.11+) and falls back to a string-aware
    TOML array parser on Python 3.9/3.10 so regex character classes (`[0-9]`) never truncate.
    Matches entries strictly with AND semantics across both `paths` and `regexes`.
    """
    if not config_path.is_file():
        return []
    raw_bytes = config_path.read_bytes()
    allowed: List[Tuple[List[re.Pattern[str]], List[re.Pattern[str]]]] = []
    try:
        tomllib = importlib.import_module("tomllib")
    except ImportError:
        text = raw_bytes.decode("utf-8", errors="replace")
        blocks = re.split(r"(?m)^\s*\[\[allowlists\]\]\s*$", text)[1:]
        for block in blocks:
            m_next = re.search(r"(?m)^\s*\[", block)
            if m_next:
                block = block[: m_next.start()]
            desc_m = re.search(r"""(?m)^\s*description\s*=\s*(?:"([^"]*)"|'([^']*)')""", block)
            desc_val = (desc_m.group(1) if desc_m.group(1) is not None else desc_m.group(2)) if desc_m else ""
            if not desc_val.startswith(SUPPRESSION_ALLOW_MARKER):
                continue
            raw_paths = _parse_toml_string_array(block, "paths")
            raw_regexes = _parse_toml_string_array(block, "regexes")
            path_pats = [re.compile(p) for p in raw_paths if p]
            line_pats = [re.compile(r) for r in raw_regexes if r]
            if path_pats and line_pats:
                allowed.append((path_pats, line_pats))
        return allowed

    doc = tomllib.loads(raw_bytes.decode("utf-8", errors="replace"))
    for entry in doc.get("allowlists") or []:
        if not isinstance(entry, dict):
            continue
        desc = str(entry.get("description") or "")
        if not desc.startswith(SUPPRESSION_ALLOW_MARKER):
            continue
        raw_paths = entry.get("paths") or []
        raw_regexes = entry.get("regexes") or []
        path_pats = [re.compile(str(p)) for p in raw_paths if str(p)]
        line_pats = [re.compile(str(r)) for r in raw_regexes if str(r)]
        if path_pats and line_pats:
            allowed.append((path_pats, line_pats))
    return allowed


def _is_suppression_allowlisted(
    rel_path: str,
    line_text: str,
    allowlist: List[Tuple[List[re.Pattern[str]], List[re.Pattern[str]]]],
) -> bool:
    for path_pats, line_pats in allowlist:
        if any(p.search(rel_path) for p in path_pats) and any(r.search(line_text) for r in line_pats):
            return True
    return False


def _scan_diff_for_suppressions(
    diff_text: str,
    scope: str,
    allowlist: List[Tuple[List[re.Pattern[str]], List[re.Pattern[str]]]],
) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    cur_file = ""
    cur_line = 0
    hunk_old_remaining = 0
    hunk_new_remaining = 0
    for raw in diff_text.splitlines():
        if hunk_old_remaining > 0 or hunk_new_remaining > 0:
            if raw.startswith("+"):
                added = raw[1:]
                if SUPPRESSION_RE.search(added):
                    if not _is_suppression_allowlisted(cur_file, added, allowlist):
                        violations.append({
                            "rule_id": "unauthorized-gitleaks-allow",
                            "file": cur_file,
                            "start_line": cur_line,
                            "scope": scope,
                        })
                cur_line += 1
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            elif raw.startswith("-"):
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
            elif raw.startswith(" "):
                cur_line += 1
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            # Lines like `\ No newline at end of file` leave counters unchanged.
            continue

        if raw.startswith("diff --git "):
            cur_file = ""
            cur_line = 0
            hunk_old_remaining = 0
            hunk_new_remaining = 0
        elif raw.startswith("+++ "):
            target = raw[4:].rstrip("\t")
            if target == "/dev/null":
                cur_file = ""
            elif target.startswith("b/"):
                cur_file = target[2:]
            else:
                cur_file = target
        elif raw.startswith("@@ "):
            m = HUNK_HEADER_RE.match(raw)
            if m:
                hunk_old_remaining = int(m.group(1)) if m.group(1) is not None else 1
                cur_line = int(m.group(2))
                hunk_new_remaining = int(m.group(3)) if m.group(3) is not None else 1
            else:
                cur_line = 0
                hunk_old_remaining = 0
                hunk_new_remaining = 0
    return violations


def run_suppression_audit(
    repo_root: Path,
    base_sha: str,
    head_sha: str,
    config_path: Path,
) -> Dict[str, Any]:
    """Reject any newly added inline gitleaks allow-directive in MR diff or working tree."""
    allowlist = load_suppression_allowlist(config_path)
    violations: List[Dict[str, Any]] = []
    errors: List[str] = []

    for scope, cmd in (
        ("mr_diff", ["git", "-c", "core.quotepath=false", "diff", "--unified=0", f"{base_sha}..{head_sha}"]),
        ("working_tree_diff", ["git", "-c", "core.quotepath=false", "diff", "--unified=0", head_sha]),
    ):
        res = _run(cmd, cwd=repo_root, timeout=60)
        if res.returncode != 0:
            errors.append(f"{scope} git diff exited {res.returncode}: {(res.stderr or '').strip()[:300]}")
            continue
        violations.extend(_scan_diff_for_suppressions(res.stdout, scope, allowlist))

    ok = len(errors) == 0 and len(violations) == 0
    if violations:
        errors.append(f"detected {len(violations)} unauthorized inline gitleaks allow-directive suppression(s)")
    return {
        "ok": ok,
        "skipped": False,
        "violations_count": len(violations),
        "violations": violations,
        "errors": errors,
    }


def _fail_result(reason: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "skipped": False,
        "exit_code": -1,
        "findings_count": 0,
        "findings": [],
        "errors": [reason],
    }


def _check_excluded_artifact_files(
    repo_root: Path,
    base_sha: Optional[str],
    head_sha: str,
) -> Tuple[List[str], Optional[str]]:
    """Fail closed if any dir-scan-excluded artifact path is tracked or committed.

    `gitleaks dir` excludes `build/`, `.lake/`, and `__pycache__/*.pyc` so local
    generated artifacts do not create noise. Checking both the current git index
    (`git ls-files -z`) and the MR commit range (`git log --diff-filter=ACMR
    --name-only -z <base>..HEAD`) ensures neither force-adding nor add-then-delete
    commits under those paths can slip through unflagged.
    """
    commands: List[Tuple[str, List[str]]] = [
        ("git ls-files -z", ["git", "-c", "core.quotepath=false", "ls-files", "-z"]),
    ]
    if base_sha:
        commands.append((
            "git log --name-only -z",
            [
                "git",
                "-c",
                "core.quotepath=false",
                "log",
                "--format=",
                "--diff-filter=ACMR",
                "--name-only",
                "-z",
                f"{base_sha}..{head_sha}",
            ],
        ))

    matched: set[str] = set()
    for label, cmd in commands:
        try:
            res = _run(cmd, cwd=repo_root, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            return [], f"{label} failed: {exc}"
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout or "").strip()[:300]
            return [], f"{label} exited {res.returncode}: {err_tail}"
        for entry in res.stdout.split("\0"):
            if entry and any(pat.search(entry) for _name, pat in FORBIDDEN_TRACKED_PATH_RES):
                matched.add(entry)

    forbidden = sorted(matched)
    if forbidden:
        sample = ", ".join(forbidden[:10])
        return (
            forbidden,
            f"tracked/committed file(s) under dir-scan excluded artifact path(s) "
            f"(build/, .lake/, __pycache__/*.pyc) are forbidden: {sample}",
        )
    return [], None


def run_gate0_gitleaks(
    *,
    repo_root: Path,
    config_path: Path,
    base_sha: str,
    head_sha: str,
    require_base_sha: bool,
    timeout: int = 300,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    gitleaks_bin = shutil.which("gitleaks")
    if not gitleaks_bin:
        err = "gitleaks binary not found in PATH (fail-closed)"
        return {
            "gate": "gate0_gitleaks",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(time.monotonic() - t0, 3),
            "gitleaks_version": None,
            "base_sha": base_sha,
            "head_sha": head_sha,
            "git_scan": _fail_result(err),
            "dir_scan": _fail_result(err),
            "suppression_audit": {
                "ok": False,
                "skipped": False,
                "violations_count": 0,
                "violations": [],
                "errors": [err],
            },
            "overall_ok": False,
        }

    if not config_path.is_file() or config_path.stat().st_size == 0:
        err = f"gitleaks config missing or empty: {config_path}"
        return {
            "gate": "gate0_gitleaks",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(time.monotonic() - t0, 3),
            "gitleaks_version": _gitleaks_version(gitleaks_bin),
            "base_sha": base_sha,
            "head_sha": head_sha,
            "git_scan": _fail_result(err),
            "dir_scan": _fail_result(err),
            "suppression_audit": {
                "ok": False,
                "skipped": False,
                "violations_count": 0,
                "violations": [],
                "errors": [err],
            },
            "overall_ok": False,
        }

    resolved_base, base_err = resolve_and_verify_base_sha(
        repo_root,
        base_sha,
        head_sha,
        require_base_sha=require_base_sha,
    )
    if base_err is not None or resolved_base is None:
        git_scan = _fail_result(base_err or "unresolved base_sha")
        supp_audit: Dict[str, Any] = {
            "ok": False,
            "skipped": False,
            "violations_count": 0,
            "violations": [],
            "errors": [base_err or "unresolved base_sha"],
        }
    else:
        git_scan = _run_gitleaks_subcommand(
            gitleaks_bin,
            "git",
            repo_root=repo_root,
            config_path=config_path,
            extra_args=[f"--log-opts={resolved_base}..{head_sha}"],
            timeout=timeout,
        )
        supp_audit = run_suppression_audit(repo_root, resolved_base, head_sha, config_path)

    dir_scan = _run_gitleaks_subcommand(
        gitleaks_bin,
        "dir",
        repo_root=repo_root,
        config_path=config_path,
        extra_args=[],
        timeout=timeout,
        dir_only_excludes=True,
    )

    forbidden_files, forbidden_err = _check_excluded_artifact_files(
        repo_root,
        base_sha=resolved_base,
        head_sha=head_sha,
    )
    if forbidden_err is not None:
        dir_scan["ok"] = False
        dir_scan["errors"] = [*dir_scan.get("errors", []), forbidden_err]
        if forbidden_files:
            dir_scan["forbidden_artifact_files"] = forbidden_files
            build_pat = FORBIDDEN_TRACKED_PATH_RES[0][1]
            tracked_build = [p for p in forbidden_files if build_pat.search(p)]
            if tracked_build:
                dir_scan["tracked_build_files"] = tracked_build

    overall_ok = bool(git_scan["ok"] and dir_scan["ok"] and supp_audit["ok"])
    return {
        "gate": "gate0_gitleaks",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_s": round(time.monotonic() - t0, 3),
        "gitleaks_version": _gitleaks_version(gitleaks_bin),
        "config": str(config_path),
        "base_sha": resolved_base or base_sha,
        "head_sha": head_sha,
        "git_scan": git_scan,
        "dir_scan": dir_scan,
        "suppression_audit": supp_audit,
        "overall_ok": overall_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 0 bare-metal Gitleaks secret scanner & suppression audit.")
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "")
    ap.add_argument("--head-sha", default="HEAD")
    ap.add_argument("--config", default="ci/gitleaks.toml")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--out", default="artifacts/gate0_gitleaks.json")
    ap.add_argument(
        "--require-base-sha",
        action="store_true",
        default=(os.environ.get("CI_PIPELINE_SOURCE") == "merge_request_event"),
    )
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo_root / cfg_path

    report = run_gate0_gitleaks(
        repo_root=repo_root,
        config_path=cfg_path,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        require_base_sha=args.require_base_sha,
        timeout=args.timeout,
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Gate 0 Gitleaks] overall_ok={report['overall_ok']} "
        f"version={report['gitleaks_version']} duration={report['duration_s']}s"
    )
    for key in ("git_scan", "dir_scan", "suppression_audit"):
        sec = report[key]
        status = "PASS" if sec["ok"] else "FAIL"
        print(f"  - {key}: {status}")
        for err in sec.get("errors", []):
            print(f"      ERROR: {err}")
        for f in sec.get("findings", [])[:25]:
            commit = f["commit"][:12] if f["commit"] else "worktree"
            print(f"      rule={f['rule_id']} file={f['file']}:{f['start_line']} commit={commit}")
        for v in sec.get("violations", [])[:25]:
            print(f"      rule={v['rule_id']} file={v['file']}:{v['start_line']} scope={v['scope']}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
