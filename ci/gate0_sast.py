#!/usr/bin/env python3
"""Gate 0: Multi-language bare-metal SAST runner (zero Docker).

Inspects files modified in ``<base_sha>..HEAD`` (or ``<base_sha>..<head_sha>``),
runs language-appropriate bare-metal analyzers (static analyzers run
offline/locally, while ``pip-audit`` queries the vulnerability database and
fails closed if offline/unreachable), scopes ``ruff``, ``bandit``, ``mypy``,
and Semgrep failure reporting strictly to added/modified diff lines (reporting
untouched legacy issues as informational counts without weakening rules),
performs a fail-closed inline-suppression audit against
``ci/sast_allowlist.json``, and emits ``artifacts/gate0_sast_cpu.json``
(``--mode cross-platform``) or ``artifacts/gate0_sast_macos.json``
(``--mode macos-native``).

Required analyzers that are missing or report findings on changed lines ALWAYS
fail closed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST_SCHEMA_VERSION = 1
REQUIRED_ALLOWLIST_FIELDS = ("path", "rule_id", "line_hash", "justification", "expires_utc")
EXTRA_TOOL_DIRS = (
    "/opt/homebrew/opt/llvm/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
)

C_COMMENT_RULE_IDS = frozenset({"cpp_nolintnextline", "cpp_nolint", "cppcheck_suppress"})
C_COMMENT_SUFFIXES = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".inl",
        ".ipp",
        ".tpp",
        ".cu",
        ".cuh",
        ".m",
        ".mm",
        ".metal",
        ".glsl",
        ".wgsl",
        ".hlsl",
        ".js",
        ".cjs",
        ".mjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".swift",
        ".java",
        ".go",
        ".rs",
        ".css",
        ".scss",
    }
)
JS_TS_SUFFIXES = frozenset({".js", ".cjs", ".mjs", ".ts", ".tsx", ".jsx"})
LEADING_STAR_COMMENT_RE = re.compile(r"^\s*\*(?!\s*[a-zA-Z_]\w*\s*=)(?!/)(.*)$")
RUST_CHAR_LITERAL_RE = re.compile(
    r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]{1,6}\}|['\"\\nrt0])|[^'\\])'"
)
JS_REGEX_PREFIX_KEYWORDS = frozenset(
    {
        "return",
        "case",
        "throw",
        "typeof",
        "void",
        "delete",
        "in",
        "instanceof",
        "new",
        "yield",
        "await",
        "of",
        "else",
        "do",
        "default",
    }
)

# Tokenized so this file never triggers its own added-line suppression scanner.
SUPPRESSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("python_noqa", re.compile(r"#\s*(?:(?:ruff|flake8)\s*:\s*)?no" + r"qa\b", re.IGNORECASE)),
    ("python_type_ignore", re.compile(r"#\s*type:\s*ig" + r"nore\b", re.IGNORECASE)),
    ("python_nosec", re.compile(r"#\s*no" + r"sec\b", re.IGNORECASE)),
    ("cpp_nolintnextline", re.compile(r"\bNOL" + r"INTNEXTLINE\b", re.IGNORECASE)),
    ("cpp_nolint", re.compile(r"\bNOL" + r"INT(?:BEGIN|END)?\b", re.IGNORECASE)),
    ("cppcheck_suppress", re.compile(r"\bcppcheck-" + r"suppress\b", re.IGNORECASE)),
    ("shellcheck_disable", re.compile(r"\bshellcheck\s+dis" + r"able=", re.IGNORECASE)),
    ("eslint_disable", re.compile(r"\beslint-" + r"disable\b", re.IGNORECASE)),
    ("swiftlint_disable", re.compile(r"\bswiftlint:" + r"disable\b", re.IGNORECASE)),
    ("no" + "semgrep", re.compile(r"\bno" + r"semgrep\b", re.IGNORECASE)),
)

YAMLLINT_CONFIG = "{extends: default, rules: {line-length: disable, document-start: disable}}"
MYPY_LINE_RE = re.compile(r"^([^:\n]+):(\d+):(?:\d+:)?\s*(error|note):\s*(.*)$")
MYPY_NOTE_RE = re.compile(r"^(?:[^:\n]+:(?:\d+:(?:\d+:)?)?\s*)?note:", re.IGNORECASE)
MYPY_LINELESS_ERROR_RE = re.compile(r"^(?:(?P<path>.+?):\s*)?error:\s*(?P<msg>.+)$")
MYPY_GLOBAL_PREFIX_RE = re.compile(r"^mypy:\s*(?P<msg>.+)$")
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def compute_line_hash(line_text: str) -> str:
    """Return canonical SHA-256 hex digest of a stripped diff line."""
    return hashlib.sha256(line_text.strip().encode("utf-8")).hexdigest()


def _parse_utc_timestamp(raw: str) -> dt.datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware UTC datetime."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("timestamp must be a non-empty string")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include timezone (UTC): {raw!r}")
    return parsed.astimezone(dt.timezone.utc)


def load_allowlist(
    path: Path,
    *,
    now_utc: dt.datetime | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate ``sast_allowlist.json``. Expired entries fail closed."""
    errors: list[str] = []
    if not path.is_file():
        return [], [f"missing SAST allowlist file: {path}"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], [f"invalid JSON in SAST allowlist {path}: {exc}"]
    if not isinstance(data, dict):
        return [], [f"SAST allowlist {path} root must be a JSON object"]
    schema_ver = data.get("schema_version")
    if isinstance(schema_ver, bool) or schema_ver != ALLOWLIST_SCHEMA_VERSION:
        errors.append(
            f"SAST allowlist schema_version must be {ALLOWLIST_SCHEMA_VERSION}, got {schema_ver!r}"
        )
    entries = data.get("entries")
    if not isinstance(entries, list):
        errors.append("SAST allowlist 'entries' must be a list")
        return [], errors

    ref_now = (now_utc or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"allowlist entry[{idx}] must be an object")
            continue
        missing_fields = [
            f
            for f in REQUIRED_ALLOWLIST_FIELDS
            if not isinstance(entry.get(f), str) or not entry[f].strip()
        ]
        if missing_fields:
            errors.append(f"allowlist entry[{idx}] missing/empty field(s): {missing_fields}")
            continue
        lhash = entry["line_hash"].strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", lhash):
            errors.append(f"allowlist entry[{idx}] line_hash must be 64-char SHA-256 hex: {lhash!r}")
            continue
        try:
            expires_dt = _parse_utc_timestamp(entry["expires_utc"])
        except ValueError as exc:
            errors.append(f"allowlist entry[{idx}] invalid expires_utc: {exc}")
            continue
        if expires_dt <= ref_now:
            errors.append(
                f"allowlist entry[{idx}] expired at {entry['expires_utc']} "
                f"for {entry['path']} ({entry['rule_id']})"
            )
            continue
        validated.append({
            "path": entry["path"].strip(),
            "rule_id": entry["rule_id"].strip(),
            "line_hash": lhash,
            "justification": entry["justification"].strip(),
            "expires_utc": entry["expires_utc"].strip(),
        })
    return validated, errors


def _build_tool_env() -> dict[str, str]:
    """Return environment with standard bare-metal tool directories on PATH."""
    env = dict(os.environ)
    parts: list[str] = []
    existing = env.get("PATH", "")
    if existing:
        parts.extend(p for p in existing.split(os.pathsep) if p)
    home_local = str(Path.home() / ".local" / "bin")
    for d in (*EXTRA_TOOL_DIRS, home_local):
        if d not in parts:
            parts.append(d)
    env["PATH"] = os.pathsep.join(parts)
    env.setdefault("SEMGREP_SEND_METRICS", "off")
    return env


def resolve_tool(
    name: str,
    *,
    preferred_paths: Sequence[str] = (),
    which_fn: Callable[[str], str | None] | None = None,
) -> str | None:
    """Resolve a bare-metal analyzer binary path (injected which_fn overrides host paths)."""
    if which_fn is not None:
        return which_fn(name)
    for cand in preferred_paths:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    tool_path = _build_tool_env()["PATH"]
    return shutil.which(name, path=tool_path)


def _normalize_rel_path(raw_path: str, repo_root: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    norm = raw_path.replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def _parse_strict_line_int(val: object) -> int | None:
    """Return line number if strictly an int (excluding bool), else None."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _git_changed_files(repo_root: Path, base_sha: str, head_sha: str) -> list[str]:
    git_bin = resolve_tool("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "-c", "core.quotepath=false", "diff", "--name-only", "--diff-filter=ACMR", f"{base_sha}..{head_sha}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    )
    out: list[str] = []
    for raw in res.stdout.splitlines():
        rel = raw.strip()
        if rel and (repo_root / rel).is_file():
            out.append(rel)
    return out


def _parse_diff_added_lines(diff_text: str) -> list[tuple[str, int, str]]:
    """Parse unified diff text into ``(rel_path, new_line_no, line_text)`` using a hunk state machine."""
    added: list[tuple[str, int, str]] = []
    cur_file: str | None = None
    cur_line = 0
    hunk_old_remaining = 0
    hunk_new_remaining = 0
    for raw in diff_text.split("\n"):
        if raw.endswith("\r"):
            raw = raw[:-1]
        if hunk_old_remaining > 0 or hunk_new_remaining > 0:
            if raw.startswith("+"):
                if cur_file is not None:
                    added.append((cur_file, cur_line, raw[1:]))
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
            cur_file = None
            cur_line = 0
            hunk_old_remaining = 0
            hunk_new_remaining = 0
        elif raw.startswith("+++ "):
            target = raw[4:].rstrip("\t")
            if target == "/dev/null":
                cur_file = None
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
    return added


def _git_added_lines(repo_root: Path, base_sha: str, head_sha: str) -> list[tuple[str, int, str]]:
    """Return list of ``(rel_path, new_line_no, line_text)`` for added lines in diff."""
    git_bin = resolve_tool("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "-c", "core.quotepath=false", "diff", "-U0", "--no-color", f"{base_sha}..{head_sha}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    )
    return _parse_diff_added_lines(res.stdout)


def _index_added_lines(added_lines: Sequence[tuple[str, int, str]]) -> dict[str, set[int]]:
    indexed: dict[str, set[int]] = {}
    for rel, lineno, _text in added_lines:
        norm = rel.replace("\\", "/")
        indexed.setdefault(norm, set()).add(lineno)
    return indexed


def _is_vendor_python(rel: str) -> bool:
    return fnmatch.fnmatch(rel, "omlx/patches/*/vendor/*") or fnmatch.fnmatch(
        rel, "omlx/patches/*/vendor"
    )


def _is_vendor_or_minified_js(rel: str) -> bool:
    name = Path(rel).name
    if name.endswith((".min.js", ".min.cjs", ".umd.js", ".umd.cjs")):
        return True
    parts = Path(rel).parts
    return any(p in ("vendor", "node_modules") for p in parts)


def _is_dockerfile(rel: str) -> bool:
    name = Path(rel).name
    return name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".Dockerfile")


def _is_python_dep_manifest(rel: str) -> bool:
    name = Path(rel).name
    if name in ("pyproject.toml", "uv.lock", "poetry.lock", "Pipfile.lock"):
        return True
    return name.startswith("requirements") and name.endswith(".txt")


def categorize_files(files: Sequence[str]) -> dict[str, list[str]]:
    """Group changed files by analyzer category."""
    cats: dict[str, list[str]] = {
        "python": [],
        "python_deps": [],
        "cpp20": [],
        "objcxx": [],
        "metal": [],
        "shell": [],
        "yaml": [],
        "gh_workflows": [],
        "js": [],
        "swift": [],
        "dockerfile": [],
        "ruby": [],
    }
    for rel in files:
        norm = rel.replace("\\", "/")
        if norm.endswith(".py") and not _is_vendor_python(norm):
            cats["python"].append(norm)
        if _is_python_dep_manifest(norm):
            cats["python_deps"].append(norm)
        if norm.endswith((".cpp", ".cc", ".cxx", ".h", ".hpp")):
            cats["cpp20"].append(norm)
        if norm.endswith(".mm"):
            cats["objcxx"].append(norm)
        if norm.endswith(".metal"):
            cats["metal"].append(norm)
        if norm.endswith(".sh"):
            cats["shell"].append(norm)
        if norm.endswith((".yml", ".yaml")):
            cats["yaml"].append(norm)
            if norm.startswith(".github/workflows/"):
                cats["gh_workflows"].append(norm)
        if norm.endswith((".js", ".cjs")) and not _is_vendor_or_minified_js(norm):
            cats["js"].append(norm)
        if norm.endswith(".swift"):
            cats["swift"].append(norm)
        if _is_dockerfile(norm):
            cats["dockerfile"].append(norm)
        if norm.endswith(".rb"):
            cats["ruby"].append(norm)
    return cats


def _has_line_continuation(line: str) -> bool:
    """Return True if ``line`` ends with an odd number of trailing backslashes."""
    bs = 0
    idx = len(line) - 1
    while idx >= 0 and line[idx] == "\\":
        bs += 1
        idx -= 1
    return (bs % 2) == 1


def _is_cpp_digit_separator(line: str, idx: int) -> bool:
    """Return True when ``line[idx]`` (a single quote) is a C++14/20 digit separator."""
    if idx <= 0 or line[idx - 1] not in "0123456789abcdefABCDEF":
        return False
    # Exclude UTF-8 char literal prefix u8'...'
    if (
        idx >= 2
        and line[idx - 2 : idx] == "u8"
        and (idx == 2 or not (line[idx - 3].isalnum() or line[idx - 3] == "_"))
    ):
        return False
    j = idx - 1
    while j >= 0 and line[j] in "0123456789abcdefABCDEF'":
        j -= 1
    if (
        j >= 1
        and line[j] in "xXbB"
        and line[j - 1] == "0"
        and (j == 1 or not (line[j - 2].isalnum() or line[j - 2] == "_"))
    ):
        return True
    if j >= 0 and line[j] == ".":
        return True
    # Hex float exponent (0x1p1'0, 0x1.2p+1'0) and signed decimal exponent (1e+1'0, 1e-1'0).
    exp_idx = j
    if exp_idx >= 0 and line[exp_idx] in "+-":
        exp_idx -= 1
    if (
        exp_idx >= 1
        and line[exp_idx] in "pPeE"
        and all(c in "0123456789'" for c in line[j + 1 : idx])
    ):
        exp_ch = line[exp_idx]
        m = exp_idx - 1
        if exp_ch in "pP":
            has_hex_digit = False
            while m >= 0 and line[m] in "0123456789abcdefABCDEF'.":
                if line[m] in "0123456789abcdefABCDEF":
                    has_hex_digit = True
                m -= 1
            if (
                has_hex_digit
                and m >= 1
                and line[m] in "xX"
                and line[m - 1] == "0"
                and (m == 1 or not (line[m - 2].isalnum() or line[m - 2] == "_"))
            ):
                return True
        else:
            has_dec_digit = False
            while m >= 0 and line[m] in "0123456789'.":
                if line[m] in "0123456789":
                    has_dec_digit = True
                m -= 1
            if has_dec_digit and (m < 0 or not (line[m].isalnum() or line[m] == "_")):
                return True
    if j < 0 or not (line[j].isalpha() or line[j] == "_"):
        return line[j + 1] in "0123456789"
    return False


def _match_rust_raw_string_delim(line: str, idx: int) -> tuple[str, int] | None:
    """If ``line[idx:]`` starts a Rust raw string literal, return ``(end_marker, body_start)``."""
    n = len(line)
    if line[idx] != "r":
        return None
    valid_prefix = (
        idx == 0
        or not (line[idx - 1].isalnum() or line[idx - 1] == "_")
        or (
            line[idx - 1] in ("b", "c")
            and (idx == 1 or not (line[idx - 2].isalnum() or line[idx - 2] == "_"))
        )
    )
    if not valid_prefix:
        return None
    j = idx + 1
    while j < n and line[j] == "#":
        j += 1
    if j >= n or line[j] != '"':
        return None
    return ('"' + "#" * (j - (idx + 1)), j + 1)


def _match_cpp_raw_string_delim(line: str, idx: int) -> tuple[str, int] | None:
    """If ``line[idx:]`` starts a C++ raw string literal, return ``(delim, body_start)``."""
    n = len(line)
    if line[idx] != "R" or idx + 1 >= n or line[idx + 1] != '"':
        return None
    valid_prefix = (
        idx == 0
        or not (line[idx - 1].isalnum() or line[idx - 1] == "_")
        or (
            line[idx - 1] in ("u", "U", "L")
            and (idx == 1 or not (line[idx - 2].isalnum() or line[idx - 2] == "_"))
        )
        or (
            idx >= 2
            and line[idx - 2 : idx] == "u8"
            and (idx == 2 or not (line[idx - 3].isalnum() or line[idx - 3] == "_"))
        )
    )
    if not valid_prefix:
        return None
    paren_idx = line.find("(", idx + 2)
    if paren_idx == -1:
        return None
    delim = line[idx + 2 : paren_idx]
    if len(delim) > 16 or any(c in "()\\ \t\v\f\r\n" for c in delim):
        return None
    return (delim, paren_idx + 1)


def _match_js_regex_end(line: str, idx: int) -> int | None:
    """If ``line[idx]`` starts a JS/TS regex literal, return index after closing flags."""
    if line[idx] != "/":
        return None
    # Check previous non-whitespace token to distinguish regex literal from division.
    p = idx - 1
    while p >= 0 and line[p] in " \t":
        p -= 1
    if p >= 0:
        prev_ch = line[p]
        if prev_ch not in "=(,[:;!&|?{}~^+-*%<>/":
            if prev_ch.isalnum() or prev_ch in ("_", "$"):
                w_end = p + 1
                while p >= 0 and (line[p].isalnum() or line[p] in ("_", "$")):
                    p -= 1
                word = line[p + 1 : w_end]
                if word not in JS_REGEX_PREFIX_KEYWORDS:
                    return None
                q = p
                while q >= 0 and line[q] in " \t":
                    q -= 1
                if q >= 0 and line[q] == ".":
                    return None
            else:
                return None

    n = len(line)
    j = idx + 1
    in_class = False
    while j < n:
        ch = line[j]
        if ch == "\\" and j + 1 < n:
            j += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "/" and not in_class:
            j += 1
            while j < n and line[j].isalpha():
                j += 1
            return j
        j += 1
    return None


def _extract_c_comment_step(
    line: str,
    in_block_comment: bool,
    *,
    suffix: str = "",
    in_line_comment_cont: bool = False,
    quote: str | None = None,
    raw_delim: str | None = None,
    tpl_brace_depths: list[int] | None = None,
    code_out: list[str] | None = None,
    clear_on_unmatched_close: bool = False,
) -> tuple[str, bool, bool, str | None, str | None, list[int]]:
    """Extract comment text (and optionally stripped code into ``code_out``) from one line."""
    out: list[str] = []
    i = 0
    n = len(line)
    is_js = suffix in JS_TS_SUFFIXES
    is_rust = suffix == ".rs"
    line_cont = _has_line_continuation(line)
    depths = list(tpl_brace_depths) if tpl_brace_depths else []

    if in_line_comment_cont:
        return (line, False, line_cont, None, None, depths)

    while i < n:
        if raw_delim is not None:
            end_marker = raw_delim if is_rust else (")" + raw_delim + '"')
            end_idx = line.find(end_marker, i)
            if end_idx == -1:
                break
            if code_out is not None:
                code_out.append(" ")
            i = end_idx + len(end_marker)
            raw_delim = None
            continue
        if in_block_comment:
            end_idx = line.find("*/", i)
            if end_idx == -1:
                out.append(line[i:])
                break
            out.append(line[i:end_idx])
            out.append(" ")
            if code_out is not None:
                code_out.append(" ")
            in_block_comment = False
            i = end_idx + 2
            continue
        if quote is not None:
            if line[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if is_js and quote == "`" and line[i] == "$" and i + 1 < n and line[i + 1] == "{":
                depths.append(0)
                quote = None
                i += 2
                continue
            if line[i] == quote:
                if code_out is not None:
                    code_out.append(" ")
                quote = None
            i += 1
            continue
        ch = line[i]
        if is_js and depths:
            if ch == "{":
                depths[-1] += 1
                i += 1
                continue
            if ch == "}":
                if depths[-1] == 0:
                    depths.pop()
                    quote = "`"
                else:
                    depths[-1] -= 1
                i += 1
                continue
        if not is_js and not is_rust and ch == "R":
            raw_match = _match_cpp_raw_string_delim(line, i)
            if raw_match is not None:
                raw_delim, i = raw_match
                continue
        if is_rust and ch == "r":
            rust_raw_match = _match_rust_raw_string_delim(line, i)
            if rust_raw_match is not None:
                raw_delim, i = rust_raw_match
                continue
        if ch == '"':
            quote = '"'
            i += 1
            continue
        if ch == "`" and is_js:
            quote = "`"
            i += 1
            continue
        if ch == "'":
            if is_rust:
                m_char = RUST_CHAR_LITERAL_RE.match(line, i)
                if m_char is not None:
                    i = m_char.end()
                    continue
                if i + 1 < n and (line[i + 1].isalpha() or line[i + 1] == "_"):
                    i += 1
                    continue
            elif _is_cpp_digit_separator(line, i):
                if code_out is not None:
                    code_out.append(ch)
                i += 1
                continue
            quote = "'"
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                out.append(line[i + 2 :])
                in_line_comment_cont = line_cont
                break
            if nxt == "*":
                in_block_comment = True
                i += 2
                continue
        if ch == "/" and is_js:
            regex_end = _match_js_regex_end(line, i)
            if regex_end is not None:
                i = regex_end
                continue
        if clear_on_unmatched_close and ch == "*" and i + 1 < n and line[i + 1] == "/" and code_out is not None:
            code_out.clear()
            code_out.append(" ")
            i += 2
            continue
        if code_out is not None:
            code_out.append(ch)
        i += 1

    if quote in ('"', "'") and not line_cont:
        quote = None
    return ("".join(out), in_block_comment, in_line_comment_cont, quote, raw_delim, depths)


def _extract_c_comment_text(
    line: str,
    in_block_comment: bool,
    *,
    suffix: str = "",
) -> tuple[str, bool]:
    comment_text, in_block, _, _, _, _ = _extract_c_comment_step(
        line, in_block_comment, suffix=suffix
    )
    return (comment_text, in_block)


def _scan_text_c_comments(text: str, *, suffix: str = "") -> list[str]:
    comments: list[str] = []
    in_block = False
    in_line_cont = False
    quote: str | None = None
    raw_delim: str | None = None
    tpl_brace_depths: list[int] = []
    for raw in text.split("\n"):
        if raw.endswith("\r"):
            raw = raw[:-1]
        comment_text, in_block, in_line_cont, quote, raw_delim, tpl_brace_depths = (
            _extract_c_comment_step(
                raw,
                in_block,
                suffix=suffix,
                in_line_comment_cont=in_line_cont,
                quote=quote,
                raw_delim=raw_delim,
                tpl_brace_depths=tpl_brace_depths,
            )
        )
        comments.append(comment_text)
    return comments


def _scan_file_c_comments(file_path: Path, *, suffix: str = "") -> list[str]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return _scan_text_c_comments(text, suffix=suffix or file_path.suffix.lower())


def _git_show_file_text(repo_root: Path, rev: str, rel: str) -> str | None:
    """Read file contents at ``rev:rel`` via ``git show``; return None if unavailable."""
    git_bin = resolve_tool("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "-c", "core.quotepath=false", "show", f"{rev}:{rel}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        return None
    return res.stdout


def audit_inline_suppressions(
    added_lines: Sequence[tuple[str, int, str]],
    allowlist_entries: Sequence[dict[str, Any]],
    allowlist_errors: Sequence[str],
    *,
    repo_root: Path | None = None,
    head_sha: str = "HEAD",
) -> dict[str, Any]:
    """Audit added diff lines for every inline SAST/lint suppression marker."""
    allowed_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for al_entry in allowlist_entries:
        key = (al_entry["path"], al_entry["rule_id"], al_entry["line_hash"])
        allowed_index[key] = al_entry

    violations: list[str] = list(allowlist_errors)
    matched_allowlist: list[dict[str, Any]] = []
    scanned_hits = 0
    comment_text_by_file: dict[str, list[str] | None] = {}
    prev_rel: str | None = None
    prev_lineno = -1
    in_block_state = False
    in_line_cont_state = False
    quote_state: str | None = None
    raw_delim_state: str | None = None
    tpl_brace_depths_state: list[int] = []

    for rel, lineno, text in added_lines:
        suffix = Path(rel).suffix.lower()
        comment_text: str
        if repo_root is not None and suffix in C_COMMENT_SUFFIXES:
            if rel not in comment_text_by_file:
                if head_sha != "HEAD":
                    rev_text = _git_show_file_text(repo_root, head_sha, rel)
                    comment_text_by_file[rel] = (
                        _scan_text_c_comments(rev_text, suffix=suffix)
                        if rev_text is not None
                        else None
                    )
                else:
                    cand = repo_root / rel
                    comment_text_by_file[rel] = (
                        _scan_file_c_comments(cand, suffix=suffix) if cand.is_file() else None
                    )
            cached = comment_text_by_file[rel]
            if cached is not None and 1 <= lineno <= len(cached):
                comment_text = cached[lineno - 1]
            else:
                comment_text, _ = _extract_c_comment_text(text, False, suffix=suffix)
        elif repo_root is not None:
            comment_text, _ = _extract_c_comment_text(text, False, suffix=suffix)
        else:
            if rel != prev_rel or lineno != prev_lineno + 1:
                in_block_state = False
                in_line_cont_state = False
                quote_state = None
                raw_delim_state = None
                tpl_brace_depths_state = []
            was_in_block = in_block_state
            was_in_line_cont = in_line_cont_state
            was_in_quote = quote_state is not None
            was_in_raw = raw_delim_state is not None
            (
                comment_text,
                in_block_state,
                in_line_cont_state,
                quote_state,
                raw_delim_state,
                tpl_brace_depths_state,
            ) = _extract_c_comment_step(
                text,
                in_block_state,
                suffix=suffix,
                in_line_comment_cont=in_line_cont_state,
                quote=quote_state,
                raw_delim=raw_delim_state,
                tpl_brace_depths=tpl_brace_depths_state,
            )
            if (
                suffix in C_COMMENT_SUFFIXES
                and not was_in_block
                and not was_in_line_cont
                and not was_in_quote
                and not was_in_raw
                and not comment_text.strip()
            ):
                m_star = LEADING_STAR_COMMENT_RE.match(text)
                if m_star:
                    comment_text = m_star.group(1)
            prev_rel = rel
            prev_lineno = lineno

        for rule_id, pat in SUPPRESSION_PATTERNS:
            target = comment_text if rule_id in C_COMMENT_RULE_IDS else text
            if pat.search(target):
                scanned_hits += 1
                lhash = compute_line_hash(text)
                matched = allowed_index.get((rel, rule_id, lhash))
                if matched is not None:
                    matched_allowlist.append({
                        "path": rel,
                        "line": lineno,
                        "rule_id": rule_id,
                        "line_hash": lhash,
                        "justification": matched["justification"],
                        "expires_utc": matched["expires_utc"],
                    })
                else:
                    snippet = text.strip()[:160]
                    violations.append(
                        f"unallowlisted inline suppression {rule_id} at {rel}:{lineno} "
                        f"(line_hash={lhash}): {snippet}"
                    )

    return {
        "ok": len(violations) == 0,
        "skipped": False,
        "added_lines_scanned": len(added_lines),
        "suppressions_detected": scanned_hits,
        "allowlisted_matches": matched_allowlist,
        "errors": violations,
    }


def _execute_binary(
    *,
    check_name: str,
    tool_name: str,
    files: Sequence[str],
    build_cmd: Callable[[str], list[str]],
    repo_root: Path,
    preferred_paths: Sequence[str] = (),
    timeout_s: int = 300,
    which_fn: Callable[[str], str | None] | None = None,
) -> tuple[str | None, subprocess.CompletedProcess[str] | None, dict[str, Any] | None]:
    binary = resolve_tool(tool_name, preferred_paths=preferred_paths, which_fn=which_fn)
    if not binary:
        return None, None, {
            "ok": False,
            "skipped": False,
            "status": "MISSING_TOOL",
            "tool": tool_name,
            "files": list(files),
            "errors": [
                f"required analyzer '{tool_name}' not found for {check_name} (fail-closed)"
            ],
        }
    cmd = build_cmd(binary)
    try:
        res = subprocess.run(
            cmd,
            cwd=repo_root,
            env=_build_tool_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return binary, None, {
            "ok": False,
            "skipped": False,
            "status": "TIMEOUT",
            "tool": tool_name,
            "binary": binary,
            "files": list(files),
            "errors": [f"{check_name} timed out after {timeout_s}s"],
        }
    except OSError as exc:
        return binary, None, {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": tool_name,
            "binary": binary,
            "files": list(files),
            "errors": [f"{check_name} failed to execute {binary}: {exc}"],
        }
    return binary, res, None


def _run_tool_check(
    *,
    check_name: str,
    tool_name: str,
    files: Sequence[str],
    build_cmd: Callable[[str], list[str]],
    repo_root: Path,
    preferred_paths: Sequence[str] = (),
    timeout_s: int = 300,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Execute one bare-metal analyzer check with strict fail-closed semantics."""
    binary, res, err_result = _execute_binary(
        check_name=check_name,
        tool_name=tool_name,
        files=files,
        build_cmd=build_cmd,
        repo_root=repo_root,
        preferred_paths=preferred_paths,
        timeout_s=timeout_s,
        which_fn=which_fn,
    )
    if err_result is not None or res is None:
        return err_result or {"ok": False, "skipped": False, "status": "EXEC_ERROR", "errors": ["unknown error"]}

    combined = (res.stdout + "\n" + res.stderr).strip()
    tail_lines = combined.splitlines()[-40:] if combined else []
    ok = res.returncode == 0
    return {
        "ok": ok,
        "skipped": False,
        "status": "PASS" if ok else "FAIL",
        "tool": tool_name,
        "binary": binary,
        "files_checked": len(files),
        "exit_code": res.returncode,
        "errors": [] if ok else ([f"{check_name} exited {res.returncode}"] + tail_lines[:15]),
        "output_tail": "\n".join(tail_lines),
    }


def _run_ruff_diff_scoped(
    py_files: Sequence[str],
    added_by_file: dict[str, set[int]],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    # S603 is excluded solely in ruff because it flags any list-based subprocess.run(argv, shell=False)
    # with variable arguments; bandit -ll -ii and ci/semgrep/python_security.yml strictly ban shell=True
    # and command-injection patterns. --target-version py39 preserves Python 3.9+ dt.timezone.utc compat.
    binary, res, err_result = _execute_binary(
        check_name="ruff",
        tool_name="ruff",
        files=py_files,
        build_cmd=lambda b: [
            b,
            "check",
            "--no-fix",
            "--target-version",
            "py39",
            "--select",
            "E,F,W,I,N,UP,B,SIM,S",
            "--ignore",
            "E501,B905,S603",
            "--per-file-ignores",
            "tests/*:S101",
            "--output-format",
            "json",
            *py_files,
        ],
        repo_root=repo_root,
        which_fn=which_fn,
    )
    if err_result is not None or res is None:
        return err_result or {"ok": False, "skipped": False, "status": "EXEC_ERROR", "errors": ["unknown error"]}

    raw_out = res.stdout.strip()
    if res.returncode not in (0, 1):
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "ruff",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": [f"ruff exited {res.returncode}", (res.stderr or raw_out)[:400]],
        }
    if not raw_out and res.returncode == 1:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "ruff",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["ruff exited 1 with empty stdout"],
        }
    try:
        items = json.loads(raw_out) if raw_out else []
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "ruff",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": [f"failed parsing ruff JSON output: {exc}"],
        }
    if not isinstance(items, list):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "ruff",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["ruff JSON root is not a list"],
        }

    tool_errors: list[str] = []
    new_findings: list[str] = []
    legacy_count = 0
    legacy_sample: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            tool_errors.append("ruff JSON contains non-object finding entry")
            continue
        raw_filename = item.get("filename")
        rel = _normalize_rel_path(raw_filename, repo_root) if isinstance(raw_filename, str) and raw_filename.strip() else ""
        raw_loc = item.get("location")
        loc: dict[str, Any] = raw_loc if isinstance(raw_loc, dict) else {}
        raw_row = loc.get("row")
        row_val = _parse_strict_line_int(raw_row)
        row = row_val if row_val is not None else 0
        code = str(item.get("code", ""))
        msg = str(item.get("message", ""))
        formatted = f"{rel}:{row}: {code} {msg}"
        if not rel:
            tool_errors.append(f"ruff finding missing/invalid filename={raw_filename!r}: {code} {msg}")
        elif row_val is None or row <= 0:
            new_findings.append(f"{formatted} (invalid row={raw_row!r})")
        else:
            end_row_val: int | None = row_val
            invalid_end_msg = ""
            if "end_location" in item:
                raw_end_loc = item.get("end_location")
                if not isinstance(raw_end_loc, dict):
                    end_row_val = None
                    invalid_end_msg = f"invalid end_location={raw_end_loc!r}"
                elif "row" in raw_end_loc:
                    raw_end_row = raw_end_loc.get("row")
                    parsed_end_row = _parse_strict_line_int(raw_end_row)
                    if parsed_end_row is None or parsed_end_row <= 0:
                        end_row_val = None
                        invalid_end_msg = f"invalid end_location.row={raw_end_row!r}"
                    else:
                        end_row_val = parsed_end_row
            if end_row_val is None:
                new_findings.append(f"{formatted} ({invalid_end_msg})")
            else:
                end_row = end_row_val if end_row_val >= row else row
                if any(row <= ln <= end_row for ln in added_by_file.get(rel, set())):
                    new_findings.append(formatted)
                else:
                    legacy_count += 1
                    if len(legacy_sample) < 10:
                        legacy_sample.append(formatted)

    if res.returncode == 1 and len(new_findings) == 0 and legacy_count == 0 and len(tool_errors) == 0:
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "ruff",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "new_count": 0,
            "legacy_count": 0,
            "legacy_findings_sample": [],
            "errors": [
                "ruff exited 1 with zero findings and zero errors",
                (res.stderr or res.stdout)[:400],
            ],
        }

    all_errors = [*tool_errors, *new_findings]
    ok = len(all_errors) == 0
    return {
        "ok": ok,
        "skipped": False,
        "status": "PASS" if ok else "FAIL",
        "tool": "ruff",
        "binary": binary,
        "files_checked": len(py_files),
        "exit_code": res.returncode,
        "new_count": len(new_findings),
        "legacy_count": legacy_count,
        "legacy_findings_sample": legacy_sample,
        "errors": all_errors[:30],
    }


def _run_bandit_diff_scoped(
    py_files: Sequence[str],
    added_by_file: dict[str, set[int]],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="omlx_bandit_") as tmp_dir:
        out_path = Path(tmp_dir) / "bandit.json"
        binary, res, err_result = _execute_binary(
            check_name="bandit",
            tool_name="bandit",
            files=py_files,
            build_cmd=lambda b: [b, "-q", "-ll", "-ii", "-f", "json", "-o", str(out_path), *py_files],
            repo_root=repo_root,
            which_fn=which_fn,
        )
        if err_result is not None or res is None:
            return err_result or {"ok": False, "skipped": False, "status": "EXEC_ERROR", "errors": ["unknown error"]}

        if res.returncode not in (0, 1):
            return {
                "ok": False,
                "skipped": False,
                "status": "EXEC_ERROR",
                "tool": "bandit",
                "binary": binary,
                "files_checked": len(py_files),
                "exit_code": res.returncode,
                "errors": [f"bandit exited {res.returncode}", (res.stderr or res.stdout)[:400]],
            }
        if not out_path.is_file():
            return {
                "ok": False,
                "skipped": False,
                "status": "EXEC_ERROR",
                "tool": "bandit",
                "binary": binary,
                "files_checked": len(py_files),
                "exit_code": res.returncode,
                "errors": ["bandit did not write JSON output file", (res.stderr or res.stdout)[:400]],
            }
        raw_out = out_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_out and res.returncode == 1:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "bandit",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["bandit exited 1 with empty stdout"],
        }
    if not raw_out:
        payload: object = {"results": []}
    else:
        try:
            payload = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "skipped": False,
                "status": "PARSE_ERROR",
                "tool": "bandit",
                "binary": binary,
                "files_checked": len(py_files),
                "exit_code": res.returncode,
                "errors": [f"failed parsing bandit JSON output: {exc}"],
            }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "bandit",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["bandit JSON root is not an object"],
        }
    if "results" not in payload:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "bandit",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["bandit JSON missing 'results' key"],
        }
    results = payload["results"]
    if not isinstance(results, list):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "bandit",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": ["bandit JSON 'results' is not a list"],
        }
    tool_errors: list[str] = []
    if "errors" in payload:
        bd_errors = payload["errors"]
        if not isinstance(bd_errors, list):
            return {
                "ok": False,
                "skipped": False,
                "status": "PARSE_ERROR",
                "tool": "bandit",
                "binary": binary,
                "files_checked": len(py_files),
                "exit_code": res.returncode,
                "errors": ["bandit JSON 'errors' is not a list"],
            }
        for err in bd_errors:
            if isinstance(err, dict):
                msg = str(err.get("reason") or err.get("message") or err)
                fname = err.get("filename")
                if isinstance(fname, str) and fname:
                    rel_err = _normalize_rel_path(fname, repo_root)
                    tool_errors.append(f"bandit engine error ({rel_err}): {msg}")
                else:
                    tool_errors.append(f"bandit engine error: {msg}")
            else:
                tool_errors.append(f"bandit engine error: {err}")

    new_findings: list[str] = []
    legacy_count = 0
    legacy_sample: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            tool_errors.append("bandit JSON contains non-object finding entry")
            continue
        raw_filename = item.get("filename")
        rel = _normalize_rel_path(raw_filename, repo_root) if isinstance(raw_filename, str) and raw_filename.strip() else ""
        raw_row = item.get("line_number")
        row_val = _parse_strict_line_int(raw_row)
        row = row_val if row_val is not None else 0
        tid = str(item.get("test_id", ""))
        sev = str(item.get("issue_severity", ""))
        text = str(item.get("issue_text", ""))
        formatted = f"{rel}:{row}: {tid} ({sev}) {text}"
        if not rel:
            tool_errors.append(f"bandit finding missing/invalid filename={raw_filename!r}: {tid} ({sev}) {text}")
        elif row_val is None or row <= 0:
            new_findings.append(f"{formatted} (invalid line_number={raw_row!r})")
        else:
            span_lines: set[int] | None = {row}
            invalid_range_msg = ""
            if "line_range" in item:
                raw_line_range = item.get("line_range")
                if not isinstance(raw_line_range, list):
                    span_lines = None
                    invalid_range_msg = f"invalid line_range={raw_line_range!r}"
                else:
                    for entry in raw_line_range:
                        parsed_ln = _parse_strict_line_int(entry)
                        if parsed_ln is None or parsed_ln <= 0:
                            span_lines = None
                            invalid_range_msg = f"invalid line_range={raw_line_range!r}"
                            break
                        if span_lines is not None:
                            span_lines.add(parsed_ln)
            if span_lines is None:
                new_findings.append(f"{formatted} ({invalid_range_msg})")
            elif any(ln in added_by_file.get(rel, set()) for ln in span_lines):
                new_findings.append(formatted)
            else:
                legacy_count += 1
                if len(legacy_sample) < 10:
                    legacy_sample.append(formatted)

    if res.returncode == 1 and len(new_findings) == 0 and legacy_count == 0 and len(tool_errors) == 0:
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "bandit",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "new_count": 0,
            "legacy_count": 0,
            "legacy_findings_sample": [],
            "errors": [
                "bandit exited 1 with zero findings and zero errors",
                (res.stderr or res.stdout)[:400],
            ],
        }

    all_errors = [*tool_errors, *new_findings]
    ok = len(all_errors) == 0
    return {
        "ok": ok,
        "skipped": False,
        "status": "PASS" if ok else "FAIL",
        "tool": "bandit",
        "binary": binary,
        "files_checked": len(py_files),
        "exit_code": res.returncode,
        "new_count": len(new_findings),
        "legacy_count": legacy_count,
        "legacy_findings_sample": legacy_sample,
        "errors": all_errors[:30],
    }


def _run_mypy_diff_scoped(
    py_files: Sequence[str],
    added_by_file: dict[str, set[int]],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    binary, res, err_result = _execute_binary(
        check_name="mypy",
        tool_name="mypy",
        files=py_files,
        build_cmd=lambda b: [b, "--follow-imports=silent", "--explicit-package-bases", *py_files],
        repo_root=repo_root,
        which_fn=which_fn,
    )
    if err_result is not None or res is None:
        return err_result or {"ok": False, "skipped": False, "status": "EXEC_ERROR", "errors": ["unknown error"]}

    combined = (res.stdout + "\n" + res.stderr).strip()
    new_findings: list[str] = []
    legacy_count = 0
    legacy_sample: list[str] = []
    parsed_errors = 0
    for line in combined.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = MYPY_LINE_RE.match(stripped)
        if m:
            raw_path, row_s, level, msg = m.groups()
            if level != "error":
                continue
            parsed_errors += 1
            rel = _normalize_rel_path(raw_path, repo_root)
            row = int(row_s)
            formatted = f"{rel}:{row}: error: {msg}"
            if row <= 0:
                new_findings.append(f"{formatted} (invalid line={row})")
            elif row in added_by_file.get(rel, set()):
                new_findings.append(formatted)
            else:
                legacy_count += 1
                if len(legacy_sample) < 10:
                    legacy_sample.append(formatted)
            continue
        if MYPY_NOTE_RE.match(stripped):
            continue
        m_lineless = MYPY_LINELESS_ERROR_RE.match(stripped)
        if m_lineless:
            raw_path = m_lineless.group("path")
            msg = m_lineless.group("msg")
            parsed_errors += 1
            if raw_path:
                rel = _normalize_rel_path(raw_path, repo_root)
                new_findings.append(f"{rel}: error: {msg}")
            else:
                new_findings.append(f"mypy: error: {msg}")
            continue
        m_global = MYPY_GLOBAL_PREFIX_RE.match(stripped)
        if m_global:
            parsed_errors += 1
            new_findings.append(f"mypy: {m_global.group('msg')}")

    if res.returncode != 0 and parsed_errors == 0:
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "mypy",
            "binary": binary,
            "files_checked": len(py_files),
            "exit_code": res.returncode,
            "errors": [f"mypy exited {res.returncode} without parseable diagnostics", combined[:400]],
        }

    ok = len(new_findings) == 0
    return {
        "ok": ok,
        "skipped": False,
        "status": "PASS" if ok else "FAIL",
        "tool": "mypy",
        "binary": binary,
        "files_checked": len(py_files),
        "exit_code": res.returncode,
        "new_count": len(new_findings),
        "legacy_count": legacy_count,
        "legacy_findings_sample": legacy_sample,
        "errors": new_findings[:30],
    }


def _find_macos_sdk() -> Path | None:
    for cand in (
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"),
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
    ):
        if cand.is_dir():
            return cand
    return None


def _resolve_config_path(raw: str, repo_root: Path, default_rel: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    in_repo = repo_root / raw
    if in_repo.exists() or raw != default_rel:
        return in_repo
    return SCRIPT_REPO_ROOT / raw


def _run_pip_audit_checks(
    dep_files: Sequence[str],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    binary = resolve_tool("pip-audit", which_fn=which_fn)
    if not binary:
        return {
            "ok": False,
            "skipped": False,
            "status": "MISSING_TOOL",
            "tool": "pip-audit",
            "files": list(dep_files),
            "errors": ["required analyzer 'pip-audit' not found for python_deps (fail-closed)"],
        }

    req_files = [f for f in dep_files if Path(f).name.startswith("requirements") and f.endswith(".txt")]
    lock_dirs: list[Path] = []
    project_dirs: list[Path] = []
    for f in dep_files:
        name = Path(f).name
        target_dir = (repo_root / f).parent
        if name in ("uv.lock", "poetry.lock", "Pipfile.lock"):
            if target_dir not in lock_dirs:
                lock_dirs.append(target_dir)
        elif name == "pyproject.toml" and target_dir not in project_dirs:
            project_dirs.append(target_dir)

    # Tightly scoped temporary ignore (remove once upstream Pillow publishes a fix):
    # CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9): pillow==13.0.0 has fix_versions=[];
    # CWE-190 SIGFPE in PIL.ImageMath integer '/' and '%' on crafted mode-'I' TIFFs (unused by oMLX).
    ignore_vuln_args = ["--ignore-vuln", "CVE-2026-137940"]
    cmds: list[list[str]] = []
    for rf in req_files:
        cmds.append([binary, "-r", rf, "--disable-pip", "--no-deps", *ignore_vuln_args])
    for ldir in lock_dirs:
        cmds.append([binary, "--locked", str(ldir)])
    for pdir in project_dirs:
        if pdir not in lock_dirs:
            cmds.append([binary, str(pdir)])
    if not cmds:
        cmds.append([binary, str(repo_root)])

    errors: list[str] = []
    tails: list[str] = []
    exec_error = False
    for cmd in cmds:
        try:
            res = subprocess.run(
                cmd,
                cwd=repo_root,
                env=_build_tool_env(),
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            exec_error = True
            errors.append(f"pip-audit failed ({' '.join(cmd)}): {exc}")
            continue
        combined = (res.stdout + "\n" + res.stderr).strip()
        if combined:
            tails.extend(combined.splitlines()[-20:])
        if res.returncode != 0:
            errors.append(f"pip-audit exited {res.returncode} for: {' '.join(cmd)}")
            errors.extend(combined.splitlines()[-10:])
    if exec_error:
        status = "EXEC_ERROR"
    elif errors:
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "ok": len(errors) == 0,
        "skipped": False,
        "status": status,
        "tool": "pip-audit",
        "binary": binary,
        "files_checked": len(dep_files),
        "errors": errors,
        "output_tail": "\n".join(tails[-40:]),
    }


def _semgrep_base_cmd(binary: str, config_path: Path, *, scan_unknown: bool = False) -> list[str]:
    cmd = [
        binary,
        "--config",
        str(config_path),
        "--metrics=off",
        "--disable-version-check",
        "--no-git-ignore",
        "--error",
    ]
    if scan_unknown:
        cmd.append("--scan-unknown-extensions")
    return cmd


def _run_semgrep_pack(
    *,
    check_name: str,
    rule_file: Path,
    files: Sequence[str],
    repo_root: Path,
    added_by_file: dict[str, set[int]] | None = None,
    scan_unknown: bool = False,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    if not rule_file.is_file():
        return {
            "ok": False,
            "skipped": False,
            "status": "MISSING_CONFIG",
            "errors": [f"missing Semgrep rule pack: {rule_file}"],
        }
    binary, res, err_result = _execute_binary(
        check_name=check_name,
        tool_name="semgrep",
        files=files,
        build_cmd=lambda b: [
            *_semgrep_base_cmd(b, rule_file, scan_unknown=scan_unknown),
            "--json",
            *files,
        ],
        repo_root=repo_root,
        which_fn=which_fn,
    )
    if err_result is not None or res is None:
        return err_result or {"ok": False, "skipped": False, "status": "EXEC_ERROR", "errors": ["unknown error"]}

    if res.returncode not in (0, 1):
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} exited {res.returncode}", (res.stderr or res.stdout)[:400]],
        }
    raw_out = res.stdout.strip()
    if not raw_out:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} returned empty stdout (exit {res.returncode})"],
        }
    try:
        payload = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"failed parsing {check_name} JSON output: {exc}"],
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} JSON root is not an object"],
        }
    if "results" not in payload or "errors" not in payload:
        missing_keys = [k for k in ("results", "errors") if k not in payload]
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} JSON missing required key(s): {missing_keys}"],
        }
    results = payload["results"]
    sg_errors = payload["errors"]
    if not isinstance(results, list):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} JSON 'results' is not a list"],
        }
    if not isinstance(sg_errors, list):
        return {
            "ok": False,
            "skipped": False,
            "status": "PARSE_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "errors": [f"{check_name} JSON 'errors' is not a list"],
        }

    tool_errors: list[str] = []
    for err in sg_errors:
        if isinstance(err, dict):
            msg = str(err.get("message") or err.get("long_msg") or err.get("short_msg") or err)
        else:
            msg = str(err)
        tool_errors.append(f"{check_name} engine error: {msg}")

    new_findings: list[str] = []
    legacy_count = 0
    legacy_sample: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            tool_errors.append(f"{check_name} JSON contains non-object finding entry")
            continue
        raw_path = item.get("path")
        rel = _normalize_rel_path(raw_path, repo_root) if isinstance(raw_path, str) and raw_path.strip() else ""
        start_raw = item.get("start")
        start_obj: dict[str, Any] = start_raw if isinstance(start_raw, dict) else {}
        end_raw = item.get("end")
        end_obj: dict[str, Any] = end_raw if isinstance(end_raw, dict) else {}
        raw_start_line = start_obj.get("line")
        start_line_val = _parse_strict_line_int(raw_start_line)
        raw_end_line = end_obj.get("line")
        end_line_val = start_line_val if raw_end_line is None else _parse_strict_line_int(raw_end_line)
        start_line = start_line_val if start_line_val is not None else 0
        check_id = str(item.get("check_id", ""))
        extra_raw = item.get("extra")
        extra: dict[str, Any] = extra_raw if isinstance(extra_raw, dict) else {}
        sev = str(extra.get("severity", ""))
        msg = str(extra.get("message", "")).replace("\n", " ").strip()
        if not rel:
            new_findings.append(f"{check_name} finding missing/invalid path={raw_path!r}: {check_id} ({sev}) {msg}")
            continue
        formatted = f"{rel}:{start_line}: {check_id} ({sev}) {msg}"
        if start_line_val is None or start_line <= 0 or end_line_val is None:
            is_new = True
            if start_line_val is None or end_line_val is None:
                formatted = (
                    f"{formatted} (invalid line span start={raw_start_line!r}, end={raw_end_line!r})"
                )
        elif added_by_file is None:
            is_new = True
        else:
            end_line = end_line_val if end_line_val >= start_line else start_line
            changed = added_by_file.get(rel, set())
            is_new = any(start_line <= ln <= end_line for ln in changed)
        if is_new:
            new_findings.append(formatted)
        else:
            legacy_count += 1
            if len(legacy_sample) < 10:
                legacy_sample.append(formatted)

    if res.returncode == 1 and len(new_findings) == 0 and legacy_count == 0 and len(tool_errors) == 0:
        return {
            "ok": False,
            "skipped": False,
            "status": "EXEC_ERROR",
            "tool": "semgrep",
            "binary": binary,
            "files_checked": len(files),
            "exit_code": res.returncode,
            "new_count": 0,
            "legacy_count": 0,
            "legacy_findings_sample": [],
            "errors": [
                f"{check_name} exited 1 with zero findings and zero errors",
                (res.stderr or res.stdout)[:400],
            ],
        }

    all_errors = [*tool_errors, *new_findings]
    ok = len(all_errors) == 0
    return {
        "ok": ok,
        "skipped": False,
        "status": "PASS" if ok else "FAIL",
        "tool": "semgrep",
        "binary": binary,
        "files_checked": len(files),
        "exit_code": res.returncode,
        "new_count": len(new_findings),
        "legacy_count": legacy_count,
        "legacy_findings_sample": legacy_sample,
        "errors": all_errors[:30],
    }


def _run_ruby_syntax_check(
    ruby_files: Sequence[str],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    binary = resolve_tool("ruby", which_fn=which_fn)
    if not binary:
        return {
            "ok": False,
            "skipped": False,
            "status": "MISSING_TOOL",
            "tool": "ruby",
            "files": list(ruby_files),
            "errors": ["required analyzer 'ruby' not found for ruby syntax check (fail-closed)"],
        }
    errors: list[str] = []
    tails: list[str] = []
    exec_error = False
    for rf in ruby_files:
        try:
            res = subprocess.run(
                [binary, "-c", rf],
                cwd=repo_root,
                env=_build_tool_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired:
            exec_error = True
            errors.append(f"ruby -c timed out after 60s on {rf}")
            continue
        except OSError as exc:
            exec_error = True
            errors.append(f"ruby -c failed to execute {binary} on {rf}: {exc}")
            continue
        combined = (res.stdout + "\n" + res.stderr).strip()
        if combined:
            tails.append(f"{rf}: {combined}")
        if res.returncode != 0:
            errors.append(f"ruby -c failed on {rf}: {combined}")
    if exec_error:
        status = "EXEC_ERROR"
    elif errors:
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "ok": len(errors) == 0,
        "skipped": False,
        "status": status,
        "tool": "ruby",
        "binary": binary,
        "files_checked": len(ruby_files),
        "errors": errors,
        "output_tail": "\n".join(tails[-20:]),
    }


_OBJCXX_HEADER_SYNTAX_RE = re.compile(
    r"(?:^|\n)\s*(?:#\s*import\b|@(?:protocol|interface|class)\b)"
    r"|\bid\s*<\s*[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*\s*>"
    r"|\bNS_ASSUME_NONNULL_(?:BEGIN|END)\b"
)
CLANG_TIDY_OBJCXX_CHECKS = "-*,bugprone-*,clang-analyzer-*,modernize-use-override"


def _strip_c_comments_and_strings(text: str) -> str:
    """Strip C/C++ comments and string/char/raw-string literals in linear time via _extract_c_comment_step."""
    out_lines: list[str] = []
    in_block = False
    in_line_cont = False
    quote: str | None = None
    raw_delim: str | None = None

    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        code_buf: list[str] = []
        _, in_block, in_line_cont, quote, raw_delim, _ = _extract_c_comment_step(
            line,
            in_block,
            in_line_comment_cont=in_line_cont,
            quote=quote,
            raw_delim=raw_delim,
            code_out=code_buf,
        )
        out_lines.append("".join(code_buf))
    return "\n".join(out_lines)


def _is_objcxx_header(rel_path: str, repo_root: Path) -> bool:
    """Return True if a .h/.hpp header contains live Objective-C++ syntax unsupported by cppcheck."""
    if Path(rel_path).suffix.lower() not in {".h", ".hpp", ".hh", ".hxx"}:
        return False
    disk_path = repo_root / rel_path
    if not disk_path.is_file():
        return False
    text = disk_path.read_text(encoding="utf-8", errors="replace")
    return bool(_OBJCXX_HEADER_SYNTAX_RE.search(_strip_c_comments_and_strings(text)))


def _partition_cppcheck_files(
    cpp_files: Sequence[str],
    repo_root: Path,
) -> tuple[list[str], list[str]]:
    """Split C/C++ files into (pure_cpp_files, objcxx_headers_skipped_for_cppcheck)."""
    pure_cpp: list[str] = []
    skipped_objcxx: list[str] = []
    for f in cpp_files:
        if _is_objcxx_header(f, repo_root):
            skipped_objcxx.append(f)
        else:
            pure_cpp.append(f)
    return pure_cpp, skipped_objcxx


_STANDALONE_HEADER_SUFFIXES = frozenset({".h", ".hpp", ".hh", ".hxx"})
_MRC_SELECTOR_RE = re.compile(
    r"(?:(?:\]\s*)|(?:[A-Za-z0-9_\)]\s+))(?:retain|release|autorelease|retainCount)\s*$"
)
_SUPER_DEALLOC_RE = re.compile(r"^\s*super\s+dealloc\s*$")


def _has_mrc_message_send(stripped_text: str) -> bool:
    """Detect ObjC MRC message sends across arbitrarily nested bracket expressions in O(N)."""
    stack: list[list[str]] = []
    for ch in stripped_text:
        if ch == "[":
            if stack:
                stack[-1].append(" EXPR ")
            stack.append([])
        elif ch == "]" and stack:
            inner = "".join(stack.pop()).strip()
            if _MRC_SELECTOR_RE.search(inner) or _SUPER_DEALLOC_RE.match(inner):
                return True
        elif stack:
            stack[-1].append(ch)
    return False


def _is_mrc_objcxx_file(rel_path: str, repo_root: Path) -> bool:
    """Return True if an Objective-C++ source file uses manual retain/release (MRC)."""
    disk_path = repo_root / rel_path
    if not disk_path.is_file():
        return False
    text = disk_path.read_text(encoding="utf-8", errors="replace")
    return _has_mrc_message_send(_strip_c_comments_and_strings(text))


def _run_cppcheck_check(
    pure_cpp: Sequence[str],
    repo_root: Path,
    *,
    skipped_objcxx: Sequence[str] = (),
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    native_dir = repo_root / "omlx/native/deepseek_v41_metal41"
    inc_flags = [
        f"-I{inc}"
        for inc in (native_dir, native_dir / "include", native_dir / "runtime")
        if inc.is_dir()
    ]
    # Standalone headers lack their .mm/.cpp callers in cppcheck invocations, so
    # scope unusedStructMember strictly to direct header arguments while keeping
    # `style` fully enabled (and keeping unusedStructMember active on .cpp/.cc/.cxx).
    header_suppressions = [
        f"--suppress=unusedStructMember:{f}"
        for f in pure_cpp
        if Path(f).suffix.lower() in _STANDALONE_HEADER_SUFFIXES
    ]
    res = _run_tool_check(
        check_name="cppcheck",
        tool_name="cppcheck",
        files=pure_cpp,
        build_cmd=lambda b: [
            b,
            "--language=c++",
            "--std=c++20",
            "-U__METAL_VERSION__",
            "-U__OBJC__",
            "-D__builtin_available(...)=__omlx_builtin_available()",
            "--enable=warning,style,performance,portability",
            "--check-level=exhaustive",
            *header_suppressions,
            "--error-exitcode=1",
            *inc_flags,
            *pure_cpp,
        ],
        repo_root=repo_root,
        which_fn=which_fn,
    )
    res["skipped_objcxx_headers"] = list(skipped_objcxx)
    return res


def _discover_python_candidates() -> list[str]:
    """Build portable Python executable candidates without hardcoded host paths."""
    raw: list[str] = []
    env_py = os.environ.get("OMLX_VENV_PYTHON", "").strip()
    if env_py:
        raw.append(env_py)
    if sys.executable:
        raw.append(sys.executable)
    venv_dir = os.environ.get("VIRTUAL_ENV", "").strip()
    if venv_dir:
        raw.append(str(Path(venv_dir) / "bin" / "python"))
        raw.append(str(Path(venv_dir) / "bin" / "python3"))
    if sys.prefix:
        raw.append(str(Path(sys.prefix) / "bin" / "python"))
        raw.append(str(Path(sys.prefix) / "bin" / "python3"))
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            raw.append(found)
    return raw


def _run_python_include_probe(
    probe: str,
    py_candidates: Sequence[str] | None = None,
) -> list[str]:
    """Run a JSON-list include-dir probe across ordered Python candidates."""
    raw_cands = py_candidates if py_candidates is not None else _discover_python_candidates()
    ordered: list[str] = []
    for cand in raw_cands:
        if cand and Path(cand).is_file() and cand not in ordered:
            ordered.append(cand)
    for py_bin in ordered:
        try:
            res = subprocess.run(
                [py_bin, "-c", probe], capture_output=True, text=True, timeout=15, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if res.returncode == 0 and res.stdout.strip():
            try:
                dirs = json.loads(res.stdout.strip().splitlines()[-1])
            except json.JSONDecodeError:
                continue
            if isinstance(dirs, list):
                flags = [f"-I{d}" for d in dirs if isinstance(d, str) and d and Path(d).is_dir()]
                if flags:
                    return flags
    return []


def _locate_nanobind_includes(py_candidates: Sequence[str] | None = None) -> list[str]:
    """Locate Python.h + nanobind include flags dynamically via env, active venv, PATH, or sysconfig."""
    probe = (
        "import json, sysconfig, pathlib, nanobind; "
        "nb = pathlib.Path(nanobind.include_dir()).resolve(); "
        "rb = nb.parent / 'ext' / 'robin_map' / 'include'; "
        "print(json.dumps([sysconfig.get_path('include'), str(nb), "
        "str(rb) if rb.is_dir() else str(nb.parent / 'src')]))"
    )
    found = _run_python_include_probe(probe, py_candidates)
    if found:
        return found
    py_inc = sysconfig.get_path("include")
    return [f"-I{py_inc}"] if (py_inc and Path(py_inc).is_dir()) else []


def _locate_mlx_includes(py_candidates: Sequence[str] | None = None) -> list[str]:
    """Locate MLX and bundled metal-cpp include flags dynamically when mlx is installed."""
    probe = (
        "import json, pathlib, mlx.core as mx; "
        "inc = pathlib.Path(mx.__file__).resolve().parent / 'include'; "
        "mc = inc / 'metal_cpp'; "
        "print(json.dumps([str(inc), str(mc)] if mc.is_dir() else [str(inc)]))"
    )
    return _run_python_include_probe(probe, py_candidates)


def _custom_kernel_include_flags(mm_files: Sequence[str], repo_root: Path) -> list[str]:
    """Collect custom_kernels shared, per-package csrc, and MLX/metal-cpp include flags."""
    if not any(f.startswith("omlx/custom_kernels/") for f in mm_files):
        return []
    flags: list[str] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        s = str(p)
        if p.is_dir() and s not in seen:
            seen.add(s)
            flags.append(f"-I{s}")

    _add(repo_root / "omlx/custom_kernels/include")
    for f in mm_files:
        if not f.startswith("omlx/custom_kernels/"):
            continue
        parts = Path(f).parts
        if "csrc" in parts:
            csrc_idx = parts.index("csrc")
            _add(repo_root.joinpath(*parts[: csrc_idx + 1]))
    flags.extend(_locate_mlx_includes())
    return flags


def _run_clang_tidy_check(
    mm_files: Sequence[str],
    repo_root: Path,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    if not mm_files:
        return {
            "ok": True,
            "skipped": True,
            "status": "SKIP",
            "tool": "clang-tidy",
            "files_checked": 0,
            "errors": [],
            "output_tail": "",
        }
    sdk = _find_macos_sdk() if sys.platform == "darwin" else None
    base_flags: list[str] = ["-x", "objective-c++", "-std=c++20"]
    if sdk is not None:
        base_flags.extend(["-isysroot", str(sdk)])
    native_dir = repo_root / "omlx/native/deepseek_v41_metal41"
    for inc in (native_dir, native_dir / "include", native_dir / "runtime"):
        if inc.is_dir():
            base_flags.append(f"-I{inc}")
    base_flags.extend(_custom_kernel_include_flags(mm_files, repo_root))
    base_flags.extend(_locate_nanobind_includes())

    arc_files: list[str] = []
    mrc_files: list[str] = []
    for f in mm_files:
        (mrc_files if _is_mrc_objcxx_file(f, repo_root) else arc_files).append(f)
    groups: list[tuple[list[str], list[str]]] = []
    if arc_files:
        groups.append((arc_files, ["-fobjc-arc", "-fobjc-arc-exceptions"]))
    if mrc_files:
        groups.append((mrc_files, []))

    results: list[dict[str, Any]] = []
    for grp_files, arc_flags in groups:
        grp_flags = [*base_flags[:2], *arc_flags, *base_flags[2:]]

        def _build_ct_cmd(
            b: str,
            _gf: list[str] = grp_files,
            _fl: list[str] = grp_flags,
        ) -> list[str]:
            return [b, f"--checks={CLANG_TIDY_OBJCXX_CHECKS}", *_gf, "--", *_fl]

        results.append(
            _run_tool_check(
                check_name="clang_tidy_objcxx",
                tool_name="clang-tidy",
                files=grp_files,
                build_cmd=_build_ct_cmd,
                repo_root=repo_root,
                preferred_paths=("/opt/homebrew/opt/llvm/bin/clang-tidy",),
                which_fn=which_fn,
            )
        )
    if len(results) == 1:
        return results[0]
    errors: list[str] = []
    tails: list[str] = []
    for r in results:
        errors.extend(r.get("errors", []))
        if r.get("output_tail"):
            tails.append(r["output_tail"])
    any_skipped = any(bool(r.get("skipped", False)) for r in results)
    all_skipped = all(bool(r.get("skipped", False)) for r in results)
    ok = all(bool(r.get("ok", False)) for r in results) and (all_skipped or not any_skipped)
    if not ok and any_skipped and not all_skipped:
        errors.append("clang-tidy mixed skipped and non-skipped ARC/MRC groups")
    status = "SKIP" if all_skipped else ("PASS" if ok else "FAIL")
    return {
        "ok": ok,
        "skipped": any_skipped,
        "status": status,
        "tool": "clang-tidy",
        "files_checked": sum(int(r.get("files_checked", 0)) for r in results),
        "errors": errors,
        "output_tail": "\n".join("\n".join(tails).splitlines()[-20:]),
    }


def run_gate0_sast(
    *,
    mode: str,
    base_sha: str,
    head_sha: str = "HEAD",
    repo_root: Path | None = None,
    allowlist_path: Path | None = None,
    semgrep_dir: Path | None = None,
    now_utc: dt.datetime | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Run Gate 0 SAST + inline suppression audit and return structured JSON payload."""
    if mode not in ("cross-platform", "macos-native"):
        raise ValueError(f"unsupported mode: {mode!r}")

    root = (repo_root or SCRIPT_REPO_ROOT).resolve()
    al_path = allowlist_path or _resolve_config_path("ci/sast_allowlist.json", root, "ci/sast_allowlist.json")
    sg_dir = semgrep_dir or _resolve_config_path("ci/semgrep", root, "ci/semgrep")
    t0 = time.monotonic()

    changed_files = _git_changed_files(root, base_sha, head_sha)
    added_lines = _git_added_lines(root, base_sha, head_sha)
    added_by_file = _index_added_lines(added_lines)
    cats = categorize_files(changed_files)

    allowlist_entries, allowlist_errors = load_allowlist(al_path, now_utc=now_utc)
    checks: dict[str, dict[str, Any]] = {}
    not_applicable: list[str] = []
    deferred_macos: list[str] = []
    skipped_objcxx_headers: list[str] = []

    checks["suppression_audit"] = audit_inline_suppressions(
        added_lines, allowlist_entries, allowlist_errors, repo_root=root, head_sha=head_sha
    )

    if not sg_dir.is_dir():
        checks["semgrep_rules_dir"] = {
            "ok": False,
            "skipped": False,
            "status": "MISSING_CONFIG",
            "errors": [f"hermetic Semgrep rules directory missing: {sg_dir}"],
        }

    # Python (.py, skipping omlx/patches/*/vendor)
    if cats["python"]:
        py_files = cats["python"]
        checks["ruff"] = _run_ruff_diff_scoped(py_files, added_by_file, root, which_fn=which_fn)
        checks["bandit"] = _run_bandit_diff_scoped(py_files, added_by_file, root, which_fn=which_fn)
        checks["mypy"] = _run_mypy_diff_scoped(py_files, added_by_file, root, which_fn=which_fn)
        checks["semgrep_python"] = _run_semgrep_pack(
            check_name="semgrep_python",
            rule_file=sg_dir / "python_security.yml",
            files=py_files,
            repo_root=root,
            added_by_file=added_by_file,
            which_fn=which_fn,
        )
    else:
        not_applicable.extend(["ruff", "bandit", "mypy", "semgrep_python"])

    # Python dependency vulnerability audit
    if cats["python_deps"]:
        checks["pip_audit"] = _run_pip_audit_checks(cats["python_deps"], root, which_fn=which_fn)
    else:
        not_applicable.append("pip_audit")

    # C++20 / headers (.cpp, .cc, .cxx, .h, .hpp)
    if cats["cpp20"]:
        cpp_files = cats["cpp20"]
        pure_cpp, skipped_objcxx = _partition_cppcheck_files(cpp_files, root)
        skipped_objcxx_headers.extend(skipped_objcxx)
        if pure_cpp:
            checks["cppcheck"] = _run_cppcheck_check(
                pure_cpp, root, skipped_objcxx=skipped_objcxx, which_fn=which_fn
            )
        else:
            not_applicable.append("cppcheck")
        checks["semgrep_cpp20"] = _run_semgrep_pack(
            check_name="semgrep_cpp20",
            rule_file=sg_dir / "objcxx_metal_safety.yml",
            files=cpp_files,
            repo_root=root,
            added_by_file=added_by_file,
            which_fn=which_fn,
        )
    else:
        not_applicable.extend(["cppcheck", "semgrep_cpp20"])

    # Objective-C++20 (.mm, macos-native only)
    if cats["objcxx"]:
        if mode == "macos-native":
            mm_files = cats["objcxx"]
            checks["clang_tidy_objcxx"] = _run_clang_tidy_check(mm_files, root, which_fn=which_fn)
            checks["semgrep_objcxx"] = _run_semgrep_pack(
                check_name="semgrep_objcxx",
                rule_file=sg_dir / "objcxx_metal_safety.yml",
                files=mm_files,
                repo_root=root,
                added_by_file=added_by_file,
                scan_unknown=True,
                which_fn=which_fn,
            )
        else:
            deferred_macos.extend(cats["objcxx"])
            not_applicable.extend(["clang_tidy_objcxx", "semgrep_objcxx"])
    else:
        not_applicable.extend(["clang_tidy_objcxx", "semgrep_objcxx"])

    # Metal 4.1 (.metal)
    if cats["metal"]:
        checks["semgrep_metal41"] = _run_semgrep_pack(
            check_name="semgrep_metal41",
            rule_file=sg_dir / "metal41_agx3.yml",
            files=cats["metal"],
            repo_root=root,
            added_by_file=added_by_file,
            which_fn=which_fn,
        )
    else:
        not_applicable.append("semgrep_metal41")

    # Shell (.sh)
    if cats["shell"]:
        sh_files = cats["shell"]
        checks["shellcheck"] = _run_tool_check(
            check_name="shellcheck",
            tool_name="shellcheck",
            files=sh_files,
            build_cmd=lambda b: [b, "-S", "warning", *sh_files],
            repo_root=root,
            which_fn=which_fn,
        )
    else:
        not_applicable.append("shellcheck")

    # YAML (.yml, .yaml) + actionlint (.github/workflows/*.yml)
    if cats["yaml"]:
        yml_files = cats["yaml"]
        checks["yamllint"] = _run_tool_check(
            check_name="yamllint",
            tool_name="yamllint",
            files=yml_files,
            build_cmd=lambda b: [b, "-d", YAMLLINT_CONFIG, *yml_files],
            repo_root=root,
            which_fn=which_fn,
        )
    else:
        not_applicable.append("yamllint")

    if cats["gh_workflows"]:
        wf_files = cats["gh_workflows"]
        checks["actionlint"] = _run_tool_check(
            check_name="actionlint",
            tool_name="actionlint",
            files=wf_files,
            build_cmd=lambda b: [b, *wf_files],
            repo_root=root,
            which_fn=which_fn,
        )
    else:
        not_applicable.append("actionlint")

    # JS/CJS (skipping minified, UMD bundles, and vendor/node_modules)
    if cats["js"]:
        js_files = cats["js"]
        checks["semgrep_js"] = _run_semgrep_pack(
            check_name="semgrep_js",
            rule_file=sg_dir / "js_security.yml",
            files=js_files,
            repo_root=root,
            added_by_file=added_by_file,
            which_fn=which_fn,
        )
        local_eslint = str(root / "ci/tools/node_modules/.bin/eslint")
        checks["eslint"] = _run_tool_check(
            check_name="eslint",
            tool_name="eslint",
            files=js_files,
            build_cmd=lambda b: [b, *js_files],
            repo_root=root,
            preferred_paths=(local_eslint,),
            which_fn=which_fn,
        )
    else:
        not_applicable.extend(["semgrep_js", "eslint"])

    # Swift (.swift, macos-native only)
    if cats["swift"]:
        if mode == "macos-native":
            sw_files = cats["swift"]
            checks["swiftlint"] = _run_tool_check(
                check_name="swiftlint",
                tool_name="swiftlint",
                files=sw_files,
                build_cmd=lambda b: [b, "lint", "--strict", *sw_files],
                repo_root=root,
                which_fn=which_fn,
            )
        else:
            deferred_macos.extend(cats["swift"])
            not_applicable.append("swiftlint")
    else:
        not_applicable.append("swiftlint")

    # Dockerfile
    if cats["dockerfile"]:
        df_files = cats["dockerfile"]
        checks["hadolint"] = _run_tool_check(
            check_name="hadolint",
            tool_name="hadolint",
            files=df_files,
            build_cmd=lambda b: [b, *df_files],
            repo_root=root,
            which_fn=which_fn,
        )
    else:
        not_applicable.append("hadolint")

    # Ruby (Formula/*.rb and *.rb)
    if cats["ruby"]:
        checks["ruby_syntax"] = _run_ruby_syntax_check(cats["ruby"], root, which_fn=which_fn)
    else:
        not_applicable.append("ruby_syntax")

    failures: list[str] = []
    for name, chk in checks.items():
        if not chk.get("ok", False):
            errs = chk.get("errors") or [f"{name} failed"]
            failures.append(f"{name}: {errs[0]}")

    overall_ok = len(failures) == 0
    return {
        "gate": "gate0_sast",
        "mode": mode,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "duration_s": round(time.monotonic() - t0, 3),
        "changed_files_count": len(changed_files),
        "changed_files_by_lang": {k: v for k, v in cats.items() if v},
        "deferred_to_macos_native": sorted(set(deferred_macos)),
        "skipped_objcxx_headers": sorted(set(skipped_objcxx_headers)),
        "not_applicable_analyzers": not_applicable,
        "checks": checks,
        "failures": failures,
        "overall_ok": overall_ok,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate 0 bare-metal multi-language SAST runner")
    ap.add_argument(
        "--mode",
        choices=("cross-platform", "macos-native"),
        default="cross-platform",
    )
    ap.add_argument(
        "--base-sha",
        default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "HEAD~1",
    )
    ap.add_argument("--head-sha", default="HEAD")
    ap.add_argument("--repo-root", default="")
    ap.add_argument("--allowlist", default="ci/sast_allowlist.json")
    ap.add_argument("--semgrep-dir", default="ci/semgrep")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    default_out = (
        "artifacts/gate0_sast_cpu.json"
        if args.mode == "cross-platform"
        else "artifacts/gate0_sast_macos.json"
    )
    out_raw = args.out or default_out
    root = Path(args.repo_root).resolve() if args.repo_root else SCRIPT_REPO_ROOT
    al_path = _resolve_config_path(args.allowlist, root, "ci/sast_allowlist.json")
    sg_dir = _resolve_config_path(args.semgrep_dir, root, "ci/semgrep")

    report = run_gate0_sast(
        mode=args.mode,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        repo_root=root,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )

    out_path = Path(out_raw)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Gate 0 SAST ({args.mode})] overall_ok={report['overall_ok']} "
        f"checks={len(report['checks'])} failures={len(report['failures'])} "
        f"duration={report['duration_s']}s"
    )
    for name, chk in report["checks"].items():
        status = chk.get("status", "PASS" if chk.get("ok") else "FAIL")
        extra = ""
        if "legacy_count" in chk:
            extra = f" (new={chk.get('new_count', 0)}, legacy={chk['legacy_count']})"
        print(f"  - {name}: {status}{extra}")
        if not chk.get("ok"):
            for err in chk.get("errors", [])[:12]:
                print(f"      {err}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
