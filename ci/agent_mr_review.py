#!/usr/bin/env python3
"""Gate 3: Fresh Subagent Code, Test & Formal Proof Adequacy Review.

Runs after Gate 1b (coverage_and_proof_gap) passes, in parallel with Gates 2, 4, and 5. Inspects 100% of the MR diff
(`git diff $CI_MERGE_REQUEST_DIFF_BASE_SHA..HEAD`) to enforce AGENTS.md:
  (a) Strictly single-feature / single-Pillar PR compliance (rejects multi-Pillar bundling)
  (b) Sufficient & comprehensive unit tests covering modified production code paths
  (c) Sufficient Lean 4 / Z3 / TLA+ / audit_real_code.py / silicon proof coverage

When CI_REVIEW_AGENT_CMD is set (default: `agy --model gemini-helium-high` if installed),
invokes a fresh headless review subagent on the full diff and merges its verdict with the
deterministic structural checks. Emits structured JSON + Markdown artifacts.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tokenize
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_gate0_sast() -> Any:
    """Load sibling gate0_sast.py regardless of whether ci/ is on sys.path."""
    existing = sys.modules.get("gate0_sast")
    if existing is not None:
        return existing
    path = Path(__file__).resolve().with_name("gate0_sast.py")
    spec = importlib.util.spec_from_file_location("gate0_sast", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load gate0_sast from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate0_sast"] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("gate0_sast", None)
        raise
    return mod


_gate0_sast = _load_gate0_sast()

PILLAR_SUBSYSTEM_MAP = {
    "p1_runtime": "omlx/native/deepseek_v41_metal41/runtime/",
    "p2_statepool": "omlx/native/deepseek_v41_metal41/statepool/",
    "p3_moe": "omlx/native/deepseek_v41_metal41/moe/",
    "p4_dense": "omlx/native/deepseek_v41_metal41/dense/",
    "p5_indexer": "omlx/native/deepseek_v41_metal41/indexer/",
    "p6_csa2": "omlx/native/deepseek_v41_metal41/csa2/",
    "p7_codecs": "omlx/native/deepseek_v41_metal41/codecs/",
    "p8_mhc": "omlx/native/deepseek_v41_metal41/mhc/",
    "p9_dspark": "omlx/native/deepseek_v41_metal41/dspark/",
    "p9_spec": "omlx/native/deepseek_v41_metal41/spec/",
}

SHADER_PILLAR_RE = re.compile(r"shaders/(p[1-9])_")

CANONICAL_V3_ABI_HEADER = "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"

V3_NEXT_PILLARS_ALLOWED_SUBSYSTEMS: dict[str, frozenset[str]] = {
    "p01": frozenset({"p1", "p2", "p9"}),
    "p02": frozenset({"p1", "p2", "p5"}),
    "p03": frozenset({"p1", "p2", "p6", "p7"}),
    "p04": frozenset({"p1", "p3", "p4"}),
    "p05": frozenset({"p1", "p3", "p4", "p5", "p8", "p9"}),
    "p06": frozenset({"p1", "p7", "p9"}),
    "p07": frozenset({"p1", "p2", "p3", "p4", "p5", "p7"}),
    "p08": frozenset({"p1", "p9"}),
    "p09": frozenset({"p1", "p9"}),
    "p10": frozenset({"p1", "p2", "p3", "p5", "p7", "p8", "p9"}),
    "p11": frozenset({"p1", "p7"}),
    "p12": frozenset({"p1"}),
    "tb1": frozenset({"p1", "p3", "p8"}),
    "tb2": frozenset({"p1", "p2", "p5", "p6"}),
    "tb3": frozenset({"p1", "p3", "p7"}),
    "tb4": frozenset({"p1", "p3"}),
}

UP_PILLAR_ALLOWED_SUBSYSTEMS: dict[tuple[str, str], frozenset[str]] = {
    # UP-1: M5 Hyper-Kernels
    ("up1", "p01"): frozenset({"p1", "p9"}),
    ("up1", "p02"): frozenset({"p1", "p2", "p5", "p7", "p8", "p9"}),
    ("up1", "p03"): frozenset({"p1", "p4", "p5", "p6", "p7"}),
    ("up1", "p04"): frozenset({"p2", "p6"}),
    ("up1", "p05"): frozenset({"p1", "p6"}),
    ("up1", "p06"): frozenset({"p1", "p3", "p4", "p5", "p7", "p8", "p9"}),
    ("up1", "p07"): frozenset({"p1", "p3", "p4", "p5", "p7", "p8", "p9"}),
    ("up1", "p08"): frozenset({"p3", "p5", "p9"}),
    ("up1", "p09"): frozenset({"p1", "p8"}),
    ("up1", "p10"): frozenset({"p1", "p3", "p4", "p8", "p9"}),
    ("up1", "p11"): frozenset({"p1", "p4", "p7", "p8", "p9"}),
    ("up1", "p12"): frozenset({"p1", "p3"}),
    ("up1", "p13"): frozenset({"p1", "p3", "p7", "p9"}),
    ("up1", "p14"): frozenset({"p1"}),
    # UP-2: Decode Floor B=1..32
    ("up2", "p00"): frozenset({"p1", "p7", "p8", "p9"}),
    ("up2", "p01"): frozenset({"p1", "p3", "p8"}),
    ("up2", "p02"): frozenset({"p1", "p3", "p8"}),
    ("up2", "p03"): frozenset({"p1", "p3"}),
    ("up2", "p04"): frozenset({"p1", "p4"}),
    ("up2", "p05"): frozenset({"p1", "p4", "p7", "p8"}),
    ("up2", "p06"): frozenset({"p1", "p2", "p9"}),
    ("up2", "p07"): frozenset({"p1", "p7", "p9"}),
    ("up2", "p08"): frozenset({"p1", "p2", "p5"}),
    ("up2", "p09"): frozenset({"p1", "p4", "p6", "p9"}),
    ("up2", "p10"): frozenset({"p1", "p3", "p4", "p7", "p8", "p9"}),
    ("up2", "p11"): frozenset({"p1", "p9"}),
    # UP-3: Prefill Floor
    ("up3", "p00"): frozenset({"p1", "p2", "p3", "p4", "p6"}),
    ("up3", "p01"): frozenset({"p1", "p5", "p7", "p8"}),
    ("up3", "p02"): frozenset({"p1", "p2", "p7"}),
    ("up3", "p03"): frozenset({"p1", "p3"}),
    ("up3", "p04"): frozenset({"p1", "p2", "p7", "p8"}),
    ("up3", "p05"): frozenset({"p1", "p5"}),
    ("up3", "p07"): frozenset({"p1", "p6"}),
    ("up3", "p08"): frozenset({"p1", "p3", "p4", "p8"}),
    ("up3", "p09"): frozenset({"p1", "p3", "p4", "p6", "p7", "p8"}),
    ("up3", "p10"): frozenset({"p1", "p3"}),
    # UP-4: Mixed Prefill/Decode Concurrency
    ("up4", "p01"): frozenset({"p1", "p5"}),
    ("up4", "p02"): frozenset({"p1", "p9"}),
    ("up4", "p03"): frozenset({"p1", "p2", "p3", "p5", "p7", "p9"}),
    ("up4", "p04"): frozenset({"p1", "p9"}),
    ("up4", "p05"): frozenset({"p1", "p9"}),
    ("up4", "p06"): frozenset({"p1", "p2", "p6"}),
    ("up4", "p07"): frozenset({"p1"}),
    ("up4", "p08"): frozenset({"p1", "p2", "p9"}),
    ("up4", "p09"): frozenset({"p9"}),
    ("up4", "p10"): frozenset({"p1", "p7", "p9"}),
    # UP-5: DFlash2 / DFly2 tau=8
    ("up5", "p00-a"): frozenset(),
    ("up5", "p00-b"): frozenset({"p9"}),
    ("up5", "p01"): frozenset({"p1", "p4", "p9"}),
    ("up5", "p02"): frozenset({"p1", "p2", "p7", "p9"}),
    ("up5", "p03"): frozenset({"p9"}),
    ("up5", "p04"): frozenset({"p1", "p7", "p9"}),
    ("up5", "p05"): frozenset({"p1", "p9"}),
    ("up5", "p06"): frozenset({"p1", "p9"}),
    ("up5", "p07"): frozenset(),
    # UP-6: Lossless Compaction / SLC-DRAM Floor
    ("up6", "p00"): frozenset({"p1", "p2", "p3", "p5", "p8", "p9"}),
    ("up6", "p01"): frozenset({"p1", "p4", "p7", "p9"}),
    ("up6", "p02"): frozenset({"p1", "p4", "p7"}),
    ("up6", "p03"): frozenset({"p1", "p3"}),
    ("up6", "p04"): frozenset({"p1", "p3"}),
    ("up6", "p05"): frozenset({"p1", "p3", "p4", "p5"}),
    ("up6", "p06"): frozenset({"p1", "p3", "p4"}),
    ("up6", "p07"): frozenset({"p1", "p2", "p4", "p7", "p8"}),
    ("up6", "p08"): frozenset({"p1", "p2", "p5"}),
    ("up6", "p09"): frozenset({"p1", "p2", "p5"}),
    ("up6", "p10"): frozenset({"p1", "p7"}),
    ("up6", "p11"): frozenset({"p1", "p9"}),
    ("up6", "p12"): frozenset({"p1", "p4", "p7", "p8"}),
    ("up6", "tb01"): frozenset({"p1", "p4", "p7"}),
    ("up6", "tb02"): frozenset({"p1", "p3"}),
    ("up6", "tb03"): frozenset({"p1", "p2", "p3", "p4", "p6"}),
    # UP-7: Serving Fabric / Wall-Clock Locality
    ("up7", "p01"): frozenset(),
    ("up7", "p02"): frozenset(),
    ("up7", "p03"): frozenset({"p1", "p9"}),
    ("up7", "p04"): frozenset({"p1", "p9"}),
    ("up7", "p05"): frozenset({"p1", "p2", "p5", "p9"}),
    ("up7", "p06"): frozenset({"p2"}),
    ("up7", "p07"): frozenset({"p1", "p2", "p5"}),
    ("up7", "p08"): frozenset(),
    ("up7", "p09"): frozenset({"p1", "p2", "p3", "p8", "p9"}),
    ("up7", "p10"): frozenset({"p1", "p2", "p5", "p9"}),
    ("up7", "p11"): frozenset({"p1", "p9"}),
    ("up7", "p12"): frozenset({"p1"}),
}

_V3_BRANCH_RE = re.compile(r"^np-v3/(p\d{2}|tb[1-4])(?:-[A-Za-z0-9._-]+)?$")
_V3_PILLAR_ID_RE = re.compile(r"^(?:np-?(\d{1,2})|tb-?([1-4]))$", re.IGNORECASE)
_UP_CAMPAIGN_BRANCH_RE = re.compile(
    r"^(up[1-7])/((p00-[ab]|p[0-9]{2}|tb[0-9]{1,2})(?:-[A-Za-z0-9._-]+)?)$",
    re.IGNORECASE,
)
WAVE_INTEGRATION_BRANCH_RE = re.compile(r"^(?:np-v3|up[1-7])/wave-[a-z0-9._-]+$")
ALL_PILLAR_SUBSYSTEMS: frozenset[str] = frozenset(f"p{i}" for i in range(1, 10))

SANCTIONED_ABI_BRANCHES: frozenset[str] = frozenset({
    "np-v3/abi-base",
    "up4/pr-abi-2",
    "up2/p02-moe-mr1-mr2-w2persist",
    "up3/p00-abi-up3-foundation",
    "up6/p00-abi-up6-foundation",
})

_ABI_DECL_LINE_RE = re.compile(
    r"(?:\b(?:struct|union|enum|class|typedef|using|static_assert|V41_STATIC_ASSERT|"
    r"V41_CONSTEXPR|constexpr|const|uint\d+_t|int\d+_t|float|double|bool|char|void|size_t)\b"
    r"|#\s*define\b)"
)


def _is_abi_base_scope(scope_name: str | None) -> bool:
    return bool(scope_name is not None and scope_name in SANCTIONED_ABI_BRANCHES)


def _is_wave_integration_scope(scope_name: str | None) -> bool:
    return bool(scope_name is not None and WAVE_INTEGRATION_BRANCH_RE.match(scope_name))


def _strip_block_comment_line(
    raw: str,
    in_block_comment: bool,
    raw_delim: str | None = None,
) -> tuple[str, bool, str | None]:
    """Strip inline //, /* ... */, raw/string/char literals, and unmatched */ via gate0_sast."""
    code_buf: list[str] = []
    _, in_block, _, _, next_raw, _ = _gate0_sast._extract_c_comment_step(
        raw,
        in_block_comment,
        raw_delim=raw_delim,
        code_out=code_buf,
        clear_on_unmatched_close=True,
    )
    return "".join(code_buf).strip(), in_block, next_raw


def _strip_abi_hunk_line(
    raw: str,
    state: tuple[bool, bool, str | None, str | None],
) -> tuple[str, tuple[bool, bool, str | None, str | None]]:
    """Strip a single ABI diff line using gate0_sast's full C++ lexer state."""
    in_block, in_line_cont, quote, raw_delim = state
    code_buf: list[str] = []
    _, next_block, next_line_cont, next_quote, next_raw, _ = _gate0_sast._extract_c_comment_step(
        raw,
        in_block,
        in_line_comment_cont=in_line_cont,
        quote=quote,
        raw_delim=raw_delim,
        code_out=code_buf,
        clear_on_unmatched_close=True,
    )
    return "".join(code_buf).strip(), (next_block, next_line_cont, next_quote, next_raw)


def _strip_cpp_file_lines(source: str) -> list[str]:
    """Strip C/C++ comments and string/raw/char literals from line 1 to EOF via gate0_sast."""
    return [ln.strip() for ln in _gate0_sast._strip_c_comments_and_strings(source).splitlines()]


def _has_substantive_abi_diff(
    diff_text: str,
    *,
    base_contents: str | None = None,
    head_contents: str | None = None,
) -> bool:
    """Return True iff the diff to CANONICAL_V3_ABI_HEADER modifies ABI declarations/constants."""
    if base_contents is not None or head_contents is not None:
        base_stripped = _strip_cpp_file_lines(base_contents or "")
        head_stripped = _strip_cpp_file_lines(head_contents or "")
        for dline in difflib.unified_diff(base_stripped, head_stripped, n=0, lineterm=""):
            if dline.startswith(("+++ ", "--- ", "@@ ")):
                continue
            if dline.startswith(("+", "-")) and _ABI_DECL_LINE_RE.search(dline[1:]):
                return True
        return False
    in_abi = False
    empty_state: tuple[bool, bool, str | None, str | None] = (False, False, None, None)
    old_state = empty_state
    new_state = empty_state
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" ")
            in_abi = len(parts) >= 4 and parts[3] == f"b/{CANONICAL_V3_ABI_HEADER}"
            old_state = empty_state
            new_state = empty_state
            continue
        if not in_abi:
            continue
        if line.startswith("@@ "):
            old_state = empty_state
            new_state = empty_state
            continue
        if line.startswith(("+++ ", "--- ", "index ", "new file ", "deleted file ")):
            continue
        if line.startswith(" "):
            _, old_state = _strip_abi_hunk_line(line[1:], old_state)
            _, new_state = _strip_abi_hunk_line(line[1:], new_state)
            continue
        if line.startswith("-"):
            code, old_state = _strip_abi_hunk_line(line[1:], old_state)
        elif line.startswith("+"):
            code, new_state = _strip_abi_hunk_line(line[1:], new_state)
        else:
            continue
        if code and _ABI_DECL_LINE_RE.search(code):
            return True
    return False


def _resolve_v3_pillar_scope(branch_or_pillar: str | None) -> tuple[str | None, frozenset[str] | None]:
    """Resolve a Next-Pillars v3 or UP-1..UP-7 branch/pillar scope to (canonical_scope, allowed_subsystems).

    Returns (branch, None) for explicit `SANCTIONED_ABI_BRANCHES` (plus `PR-ABI-1`/`PR-ABI-2`),
    ("np-v3/<key>", frozenset(...)) for recognized `np-v3/pXX-*` / `np-v3/tbX-*` / `NP-X` / `TB-X`,
    ("up<1..7>/<pillar>", frozenset(...)) for recognized entries in `UP_PILLAR_ALLOWED_SUBSYSTEMS`,
    or (None, None) when unrecognized (failing closed to the legacy single-directory rule).
    """
    raw = (branch_or_pillar or "").strip()
    if raw.startswith("refs/heads/"):
        raw = raw[len("refs/heads/") :]
    if not raw:
        return None, None
    low = raw.lower()
    if low == "pr-abi-1":
        return "np-v3/abi-base", None
    if low == "pr-abi-2":
        return "up4/pr-abi-2", None
    if low in SANCTIONED_ABI_BRANCHES:
        return low, None
    if WAVE_INTEGRATION_BRANCH_RE.match(raw):
        return raw, ALL_PILLAR_SUBSYSTEMS
    bm = _V3_BRANCH_RE.match(raw)
    if bm:
        key = bm.group(1)
        allowed = V3_NEXT_PILLARS_ALLOWED_SUBSYSTEMS.get(key)
        if allowed is not None:
            return f"np-v3/{key}", allowed
    upm = _UP_CAMPAIGN_BRANCH_RE.match(raw)
    if upm:
        camp = upm.group(1).lower()
        pillar_key = upm.group(3).lower()
        allowed = UP_PILLAR_ALLOWED_SUBSYSTEMS.get((camp, pillar_key))
        if allowed is not None:
            return f"{camp}/{pillar_key}", allowed
    pm = _V3_PILLAR_ID_RE.match(low)
    if pm:
        key = f"p{int(pm.group(1)):02d}" if pm.group(1) is not None else f"tb{pm.group(2)}"
        allowed = V3_NEXT_PILLARS_ALLOWED_SUBSYSTEMS.get(key)
        if allowed is not None:
            return f"np-v3/{key}", allowed
    return None, None


def _detect_active_branch(explicit_pillar: str = "") -> str:
    """Resolve active branch/pillar scope from CLI arg, MR source branch, V3_PILLAR_ID, commit ref, or git HEAD."""
    for cand in (
        explicit_pillar.strip(),
        os.environ.get("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", "").strip(),
        os.environ.get("V3_PILLAR_ID", "").strip(),
        os.environ.get("CI_COMMIT_REF_NAME", "").strip(),
    ):
        if cand:
            return cand
    git_bin = shutil.which("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    branch = (res.stdout or "").strip() if res.returncode == 0 else ""
    return "" if branch in ("", "HEAD") else branch


def _git_changed_files(base_sha: str, head_sha: str) -> List[str]:
    res = subprocess.run(
        ["git", "diff", "--name-only", f"{base_sha}..{head_sha}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def _git_diff_text(base_sha: str, head_sha: str) -> str:
    res = subprocess.run(
        ["git", "diff", f"{base_sha}..{head_sha}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _git_show_file(rev: str, rel_path: str) -> str:
    """Return full file contents at ``rev:rel_path``, or empty string if absent (add/delete)."""
    git_bin = shutil.which("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "show", f"{rev}:{rel_path}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode == 0:
        return res.stdout
    err = (res.stderr or "").strip()
    if res.returncode == 128 and (
        "exists on disk, but not in" in err or "does not exist in" in err
    ):
        return ""
    raise RuntimeError(f"git show {rev}:{rel_path} failed (rc={res.returncode}): {err}")


_LEAN_HEX_CHAR_RE = re.compile(r"'\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})'")


def _strip_lean_comments(lines: List[str]) -> List[str]:
    """Strip Lean 4 line comments (-- ...) and nested block comments (/- ... -/).

    Tracks Lean double-quoted string literals (handling backslash escapes such as
    ``\\\\`` and ``\\"``), Lean 4 interpolated strings ``s!"...{expr}..."``,
    ``f!"...{expr}..."``, and ``m!"...{expr}..."`` (so code inside ``{...}`` is
    NOT masked as string content), and single-quoted char literals
    (e.g. ``'"'``, ``'\\\\'``, ``'\\''``, ``'\\x22'``). Identifier primes (``foo'``,
    ``x'``) are NOT treated as opening a char literal.
    """
    out: List[str] = []
    depth = 0
    in_string = False
    is_interp_string = False
    interp_stack: List[tuple[int, bool]] = []
    for line in lines:
        buf: List[str] = []
        i = 0
        n = len(line)
        while i < n:
            if in_string:
                ch = line[i]
                if ch == "\\" and i + 1 < n:
                    buf.append(line[i : i + 2])
                    i += 2
                elif is_interp_string and ch == "{":
                    buf.append("{")
                    interp_stack.append((0, True))
                    in_string = False
                    is_interp_string = False
                    i += 1
                elif ch == '"':
                    buf.append('"')
                    in_string = False
                    is_interp_string = False
                    i += 1
                else:
                    buf.append(ch)
                    i += 1
            elif depth > 0:
                if i + 1 < n and line[i] == "/" and line[i + 1] == "-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i] == "-" and line[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            else:
                if interp_stack and line[i] == "{":
                    top_d, top_is_interp = interp_stack[-1]
                    interp_stack[-1] = (top_d + 1, top_is_interp)
                    buf.append("{")
                    i += 1
                elif interp_stack and line[i] == "}":
                    top_d, top_is_interp = interp_stack[-1]
                    buf.append("}")
                    if top_d == 0:
                        interp_stack.pop()
                        in_string = True
                        is_interp_string = top_is_interp
                    else:
                        interp_stack[-1] = (top_d - 1, top_is_interp)
                    i += 1
                elif line[i] == "'":
                    prev_is_ident = i > 0 and (line[i - 1].isalnum() or line[i - 1] in "_'")
                    if not prev_is_ident:
                        if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                            buf.append(line[i : i + 4])
                            i += 4
                            continue
                        hm = _LEAN_HEX_CHAR_RE.match(line, i)
                        if hm is not None:
                            buf.append(hm.group(0))
                            i = hm.end()
                            continue
                        if i + 2 < n and line[i + 1] not in ("'", "\\") and line[i + 2] == "'":
                            buf.append(line[i : i + 3])
                            i += 3
                            continue
                    buf.append("'")
                    i += 1
                elif (
                    i + 2 < n
                    and line[i : i + 3] in ('s!"', 'f!"', 'm!"')
                    and not (i > 0 and (line[i - 1].isalnum() or line[i - 1] in "_'"))
                ):
                    in_string = True
                    is_interp_string = True
                    buf.append(line[i : i + 3])
                    i += 3
                elif line[i] == '"':
                    in_string = True
                    is_interp_string = False
                    buf.append('"')
                    i += 1
                elif i + 1 < n and line[i] == "/" and line[i + 1] == "-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i] == "-" and line[i + 1] == "-":
                    break
                else:
                    buf.append(line[i])
                    i += 1
        out.append("".join(buf))
    return out


def _shard_diff_text(diff_text: str, max_chars: int = 120_000) -> List[str]:
    """Split diff text cleanly across per-file chunks <= max_chars with zero truncation."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1 (got {max_chars})")
    if not diff_text:
        return [""]
    if len(diff_text) <= max_chars:
        return [diff_text]

    file_sections: List[str] = []
    cur_lines: List[str] = []
    for ln in diff_text.splitlines(keepends=True):
        if ln.startswith("diff --git ") and cur_lines:
            file_sections.append("".join(cur_lines))
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        file_sections.append("".join(cur_lines))

    chunks: List[str] = []
    cur_chunk = ""
    for sec in file_sections:
        if len(sec) > max_chars:
            if cur_chunk:
                chunks.append(cur_chunk)
                cur_chunk = ""
            lines = sec.splitlines(keepends=True)
            header = lines[0] if lines and lines[0].startswith("diff --git ") else ""
            if header and len(header) >= max_chars:
                # Header itself meets/exceeds max_chars; slice full section strictly <= max_chars.
                for off in range(0, len(sec), max_chars):
                    chunks.append(sec[off : off + max_chars])
                continue
            part = header
            start_idx = 1 if header else 0
            for ln in lines[start_idx:]:
                if len(header) + len(ln) > max_chars:
                    if part and part != header:
                        chunks.append(part)
                    step = max(1, max_chars - len(header))
                    for off in range(0, len(ln), step):
                        chunks.append(header + ln[off : off + step])
                    part = header
                elif len(part) + len(ln) > max_chars and part != header:
                    chunks.append(part)
                    part = header + ln
                else:
                    part += ln
            if part and part != header:
                chunks.append(part)
            elif not lines[start_idx:] and header:
                chunks.append(header)
        elif len(cur_chunk) + len(sec) > max_chars and cur_chunk:
            chunks.append(cur_chunk)
            cur_chunk = sec
        else:
            cur_chunk += sec
    if cur_chunk:
        chunks.append(cur_chunk)
    return chunks


def _extract_verdict_json(out: str) -> Dict[str, Any] | None:
    """Scan agent output with JSONDecoder.raw_decode for structured verdict object.

    Prefers the last valid JSON dict containing 'approved' or 'verdict', falling back
    to the last valid JSON dict if none match. Never uses greedy regex across braces.
    """
    decoder = json.JSONDecoder()
    candidates: List[Dict[str, Any]] = []
    idx = 0
    n = len(out)
    while idx < n:
        pos = out.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(out, pos)
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        idx = max(pos + 1, end)
    if not candidates:
        return None
    for obj in reversed(candidates):
        if "approved" in obj or "verdict" in obj:
            return obj
    return candidates[-1]


def deterministic_review(
    files: list[str],
    diff_text: str,
    pillar_scope: str | None = None,
    *,
    abi_base_contents: str | None = None,
    abi_head_contents: str | None = None,
) -> dict[str, Any]:
    """Enforce objective AGENTS.md single-Pillar, test, and formal-proof rules."""
    findings: list[dict[str, str]] = []
    pillars_touched: set[str] = set()
    prod_files: list[str] = []
    test_files: list[str] = []
    proof_files: list[str] = []

    for f in files:
        for pk, prefix in PILLAR_SUBSYSTEM_MAP.items():
            if f.startswith(prefix):
                pillars_touched.add(pk)
        sm = SHADER_PILLAR_RE.search(f)
        if sm:
            pillars_touched.add(sm.group(1))
        if f.startswith("tests/") and f.endswith(".py"):
            test_files.append(f)
        elif f.startswith("formal/") and (
            f.endswith((".lean", ".smt2", ".tla", ".py", ".sh"))
        ):
            proof_files.append(f)
        elif f.startswith("omlx/") and f.endswith((".py", ".mm", ".cpp", ".h", ".metal")):
            prod_files.append(f)

    # Rule A: strictly one Pillar per MR when native engine code is modified (fail-closed)
    pillar_nums = {p.split("_")[0] for p in pillars_touched}
    scope_name, allowed_subs = _resolve_v3_pillar_scope(pillar_scope)
    if _is_abi_base_scope(scope_name):
        if len(pillar_nums) > 1 and (
            CANONICAL_V3_ABI_HEADER not in files
            or not _has_substantive_abi_diff(
                diff_text,
                base_contents=abi_base_contents,
                head_contents=abi_head_contents,
            )
        ):
            findings.append({
                "severity": "BLOCKING",
                "rule": "SINGLE_PILLAR_VIOLATION",
                "detail": (
                    f"Branch `{scope_name}` touches {len(pillar_nums)} subsystems ({sorted(pillar_nums)}) "
                    f"without substantive ABI declaration/constant edits to `{CANONICAL_V3_ABI_HEADER}`."
                ),
            })
    elif allowed_subs is not None:
        disallowed = sorted(pillar_nums - allowed_subs)
        if disallowed:
            findings.append({
                "severity": "BLOCKING",
                "rule": "SINGLE_PILLAR_VIOLATION",
                "detail": (
                    f"Pillar `{scope_name}` touches out-of-scope subsystem(s) {disallowed} "
                    f"(allowed: {sorted(allowed_subs)})."
                ),
            })
    elif len(pillar_nums) > 1:
        findings.append({
            "severity": "BLOCKING",
            "rule": "SINGLE_PILLAR_VIOLATION",
            "detail": (
                f"MR touches {len(pillar_nums)} distinct Pillars ({sorted(pillar_nums)}). "
                "AGENTS.md requires strictly ONE Pillar / feature per MR."
            ),
        })

    # Rule B: production code changes require tests
    if prod_files and not test_files:
        findings.append({
            "severity": "BLOCKING",
            "rule": "MISSING_UNIT_TESTS",
            "detail": (
                f"{len(prod_files)} production file(s) modified under omlx/ with 0 modified/added files under tests/."
            ),
        })

    # Rule C: native/shader/kernel changes require Lean / Z3 / TLA+ / audit_real_code / silicon proofs
    native_prod = [f for f in prod_files if f.startswith("omlx/native/")]
    if native_prod and not proof_files:
        findings.append({
            "severity": "BLOCKING",
            "rule": "MISSING_FORMAL_PROOF",
            "detail": (
                f"{len(native_prod)} native/kernel file(s) modified with 0 Lean/Z3/TLA+/formal updates."
            ),
        })

    # Parse added lines per file path so Lean/Python lint rules only inspect relevant files
    added_by_file: Dict[str, List[str]] = {}
    cur_file = ""
    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            parts = ln.split(" ")
            cur_file = parts[3][2:] if len(parts) >= 4 and parts[3].startswith("b/") else ""
            added_by_file.setdefault(cur_file, [])
        elif ln.startswith("+") and not ln.startswith("+++") and cur_file:
            added_by_file[cur_file].append(ln[1:])

    # Rule D: forbid sorry/admit/axiom/sorryAx/native_decide/unsafe in Lean files after stripping comments.
    # Scan BOTH the full on-disk file contents (so a prior hunk's `/-` cannot mask a
    # later hunk's forbidden token) AND the added diff lines (so synthetic or unapplied
    # diffs injecting forbidden tokens are also caught). Verify path stays inside REPO_ROOT.
    repo_resolved = REPO_ROOT.resolve()
    lean_files_checked: Set[str] = set()
    lean_candidates = list(dict.fromkeys([*files, *added_by_file.keys()]))
    forbidden_lean_re = re.compile(r"\b(sorry|admit|axiom|sorryAx|native_decide|unsafe)\b")
    for fpath in lean_candidates:
        if not (fpath.startswith("formal/lean/") and fpath.endswith(".lean")):
            continue
        if fpath in lean_files_checked:
            continue
        lean_files_checked.add(fpath)
        scan_targets: List[tuple[str, List[str]]] = []
        disk_path = (REPO_ROOT / fpath).resolve()
        if not disk_path.is_relative_to(repo_resolved):
            findings.append({
                "severity": "BLOCKING",
                "rule": "PATH_ESCAPE",
                "detail": f"Lean path escapes repo root: {fpath}",
            })
            continue
        if disk_path.is_file():
            scan_targets.append(("file", disk_path.read_text(encoding="utf-8").splitlines()))
        diff_added = added_by_file.get(fpath, [])
        if diff_added:
            scan_targets.append(("diff", diff_added))
        found_bad = False
        for scope, scan_lines in scan_targets:
            stripped_lines = _strip_lean_comments(scan_lines)
            for raw_ln, clean_ln in zip(scan_lines, stripped_lines):
                if forbidden_lean_re.search(clean_ln):
                    findings.append({
                        "severity": "BLOCKING",
                        "rule": "LEAN_SORRY_OR_ADMIT",
                        "detail": f"Forbidden Lean proof token in {fpath} ({scope}): {raw_ln[:160]}",
                    })
                    found_bad = True
                    break
            if found_bad:
                break

    # Rule E: forbid weakened test markers or bare except:pass in Python code/tests
    for fpath, added_lines in added_by_file.items():
        if not ((fpath.startswith("omlx/") or fpath.startswith("tests/")) and fpath.endswith(".py")):
            continue
        for ln in added_lines:
            if _is_forbidden_skip_or_bare_except(ln):
                findings.append({
                    "severity": "BLOCKING",
                    "rule": "WEAKENED_TEST_OR_SWALLOWED_ERR",
                    "detail": f"Forbidden skip or bare except:pass in {fpath}: {ln[:160]}",
                })
                break

    blocking = [f for f in findings if f["severity"] == "BLOCKING"]
    return {
        "ok": len(blocking) == 0,
        "pillar_scope": scope_name,
        "pillars_touched": sorted(pillar_nums),
        "prod_files": prod_files,
        "test_files": test_files,
        "proof_files": proof_files,
        "findings": findings,
    }


_RULE_E_SKIP_RE = re.compile(r"pytest\.mark\.(?:skip|skipif)\b")
_RULE_E_FORBIDDEN_RE = re.compile(
    r"except\s*:\s*pass|@unittest\.skip\b|pytest\.mark\.(?:skip|skipif)\b"
)


def _is_rule_e_self_test_assert(stmt: ast.Assert) -> bool:
    """Allow direct unit-test assertions of _is_forbidden_skip_or_bare_except(<str>) is True/False."""
    test = stmt.test
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or not isinstance(test.ops[0], ast.Is)
        or len(test.comparators) != 1
        or not isinstance(test.comparators[0], ast.Constant)
        or not isinstance(test.comparators[0].value, bool)
    ):
        return False
    call = test.left
    if not isinstance(call, ast.Call) or len(call.args) != 1 or call.keywords:
        return False
    arg = call.args[0]
    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return False
    func = call.func
    is_target = (
        isinstance(func, ast.Name) and func.id == "_is_forbidden_skip_or_bare_except"
    ) or (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "agent_mr_review"
        and func.attr == "_is_forbidden_skip_or_bare_except"
    )
    if not is_target:
        return False
    return not (
        stmt.msg is not None
        and _RULE_E_FORBIDDEN_RE.search(ast.unparse(stmt.msg))
    )


def _has_forbidden_comment_token(line: str) -> bool:
    try:
        for tok in tokenize.generate_tokens(io.StringIO(line).readline):
            if tok.type == tokenize.COMMENT and _RULE_E_FORBIDDEN_RE.search(tok.string):
                return True
    except tokenize.TokenError:
        return True
    return False


def _is_forbidden_skip_or_bare_except(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("#"):
        return False
    if not _RULE_E_FORBIDDEN_RE.search(stripped):
        return False
    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        return True
    if (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Assert)
        and _is_rule_e_self_test_assert(tree.body[0])
        and not _has_forbidden_comment_token(stripped)
    ):
        return False
    if (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        lit = tree.body[0].value.value
        if lit.startswith("+") and lit.endswith("\n"):
            return _is_forbidden_skip_or_bare_except(lit[1:])
    if re.search(r"except\s*:\s*pass|@unittest\.skip\b", stripped):
        return True
    # Matched pytest.mark.(skip|skipif): allow ONLY standalone negative contract assertions
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return True
    stmt = tree.body[0]
    test = stmt.test
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or not isinstance(test.ops[0], ast.NotIn)
        or not isinstance(test.left, ast.Constant)
        or not isinstance(test.left.value, str)
        or "pytest.mark.skip" not in test.left.value
    ):
        return True
    if any(_RULE_E_SKIP_RE.search(ast.unparse(comp)) for comp in test.comparators):
        return True
    return _has_forbidden_comment_token(stripped) or (
        stmt.msg is not None and bool(_RULE_E_SKIP_RE.search(ast.unparse(stmt.msg)))
    )


def run_headless_agent_review(
    files: list[str],
    diff_text: str,
    require_agent: bool,
    max_chunk_chars: int = 120_000,
    pillar_scope: str | None = None,
) -> dict[str, Any]:
    """Run fresh headless review agent across 100% of the diff (sharded with zero truncation)."""
    cmd_str = os.environ.get("CI_REVIEW_AGENT_CMD", "").strip()
    if not cmd_str:
        agy_bin = shutil.which("agy")
        if agy_bin:
            cmd_str = f"{shlex.quote(agy_bin)} --model gemini-helium-high"
    if not cmd_str:
        return {
            "executed": False,
            "ok": not require_agent,
            "reason": "no headless agent CLI (CI_REVIEW_AGENT_CMD / agy) available in runner PATH",
            "raw_output": "",
        }

    chunks = _shard_diff_text(diff_text, max_chars=max_chunk_chars)
    argv = shlex.split(cmd_str)
    all_findings: List[str] = []
    summaries: List[str] = []
    chunk_count = len(chunks)
    all_test_files = [f for f in files if f.startswith("tests/") and f.endswith(".py")]
    all_proof_files = [
        f for f in files if f.startswith("formal/") and f.endswith((".lean", ".smt2", ".tla", ".py", ".sh"))
    ]

    scope_name, allowed_subs = _resolve_v3_pillar_scope(pillar_scope)
    scope_guidance = (
        f"Active v3 branch/Pillar scope: `{scope_name}` "
        + (
            "(authorized **Batched Wave Integration MR** combining previously individually-audited pillars across p1..p9; do NOT reject on multi-pillar scope — STILL strictly enforce ALL technical quality checks: no stubs/placeholders, full test & formal proof adequacy, zero silent `=0` disables, zero anti-cheat mismatches, zero security/UB defects).\n"
            if _is_wave_integration_scope(scope_name)
            else "(canonical shared ABI freeze; cross-subsystem struct/constant/caller alignment is in-scope when v41_metal41_abi.h is modified).\n"
            if _is_abi_base_scope(scope_name)
            else f"(allowed subsystems: {sorted(allowed_subs)}; runtime/ caller wiring for this single v3 Pillar is in-scope, out-of-scope subsystem bundling must be rejected).\n"
            if allowed_subs is not None
            else "(legacy strict single-subsystem scope).\n"
        )
    )

    for idx, chunk in enumerate(chunks, start=1):
        prompt = (
            "You are a strict fresh-context MR Code, Test & Formal Proof Adequacy Reviewer.\n"
            "Inspect 100% of the diff chunk below against AGENTS.md:\n"
            "1. Strictly ONE feature / ONE cohesive subsystem (or ONE Pillar for engine changes) per MR.\n"
            "   Evaluate MR scope holistically against the cohesive single-subsystem feature (do NOT reject\n"
            "   a cohesive CI-fleet hardening MR solely for updating multiple ci/*.py files together, nor\n"
            "   PR-ABI-1 shared ABI alignment or runtime/ caller wiring within the declared v3 Pillar).\n"
            f"   {scope_guidance}"
            "2. Comprehensive unit tests covering every modified path and edge case.\n"
            "   Do NOT reject a chunk solely because `tests/...` files appear in a later chunk; evaluate\n"
            "   test adequacy when test files are present in this chunk (deterministic Rule B already enforces\n"
            "   MR-wide test presence).\n"
            "3. Lean 4 / Z3 / TLA+ / formal proof updates are required ONLY when `omlx/native/` or `formal/`\n"
            "   invariants are modified (CI-only MRs are verified by unit + mutation tests in `tests/test_ci_*.py`).\n"
            "Respond with JSON only: {\"approved\": true|false, \"summary\": \"...\", \"findings\": [\"...\"]}.\n"
            "CRITICAL: Tools are disabled (--no-tools). Do NOT invoke bash/tools or emit <DSML> XML tool-call markup; inspect ONLY the diff provided above and output ONLY the JSON verdict object.\n\n"
            f"Chunk: {idx}/{chunk_count}\n"
            f"Changed files ({len(files)}): {', '.join(files)}\n"
            f"All MR changed test files ({len(all_test_files)}): {all_test_files}\n"
            f"All MR changed proof files ({len(all_proof_files)}): {all_proof_files}\n\n"
            f"```diff\n{chunk}\n```\n"
        )
        out = ""
        parsed: dict[str, Any] | None = None
        for attempt in range(2):
            cur_prompt = (
                prompt
                if attempt == 0
                else prompt
                + "\nYour previous response emitted non-JSON or tool-call markup, which is forbidden because tools are disabled. Output ONLY the valid JSON verdict object now.\n"
            )
            try:
                res = subprocess.run(argv, input=cur_prompt, capture_output=True, text=True, timeout=600, check=False)
            except subprocess.TimeoutExpired as exc:
                partial_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                partial_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                return {
                    "executed": True,
                    "ok": False,
                    "chunks_total": chunk_count,
                    "chunks_reviewed": idx,
                    "reason": f"review agent timed out after {exc.timeout}s on chunk {idx}/{chunk_count}",
                    "raw_output": (partial_out + "\n" + partial_err).strip()[:4000],
                }
            out = (res.stdout or "").strip()
            if res.returncode != 0:
                return {
                    "executed": True,
                    "ok": False,
                    "chunks_total": chunk_count,
                    "chunks_reviewed": idx,
                    "reason": f"review agent exited {res.returncode} on chunk {idx}/{chunk_count}",
                    "raw_output": (out + "\n" + (res.stderr or "")).strip()[:4000],
                }

            parsed = _extract_verdict_json(out)
            if parsed is not None:
                break
        if parsed is None:
            return {
                "executed": True,
                "ok": False,
                "chunks_total": chunk_count,
                "chunks_reviewed": idx,
                "reason": f"review agent output did not contain structured JSON verdict on chunk {idx}/{chunk_count}",
                "raw_output": out[:4000],
            }
        raw_findings = parsed.get("findings")
        if raw_findings is None:
            chunk_findings: List[str] = []
        elif isinstance(raw_findings, list):
            chunk_findings = [str(x) for x in raw_findings]
        else:
            return {
                "executed": True,
                "ok": False,
                "chunks_total": chunk_count,
                "chunks_reviewed": idx,
                "reason": f"malformed non-list findings field on chunk {idx}/{chunk_count}: {type(raw_findings).__name__}",
                "raw_output": out[:4000],
            }
        summaries.append(str(parsed.get("summary", "")))
        all_findings.extend(chunk_findings)
        if parsed.get("approved") is not True:
            return {
                "executed": True,
                "ok": False,
                "chunks_total": chunk_count,
                "chunks_reviewed": idx,
                "summary": " | ".join(s for s in summaries if s),
                "findings": all_findings,
            }

    return {
        "executed": True,
        "ok": True,
        "chunks_total": chunk_count,
        "chunks_reviewed": chunk_count,
        "summary": " | ".join(s for s in summaries if s),
        "findings": all_findings,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "HEAD~1")
    ap.add_argument("--head-sha", default="HEAD")
    ap.add_argument("--pillar", default="", help="Optional Next-Pillars v3 branch or Pillar ID (e.g. np-v3/abi-base, np-v3/p04-moe, NP-4)")
    ap.add_argument("--require-agent", action="store_true", default=os.environ.get("CI_REQUIRE_AGENT_REVIEW") == "1")
    ap.add_argument("--skip-agent", action="store_true")
    ap.add_argument("--out-json", default="artifacts/gate3_review.json")
    ap.add_argument("--out-md", default="artifacts/gate3_review.md")
    args = ap.parse_args()

    files = _git_changed_files(args.base_sha, args.head_sha)
    diff_text = _git_diff_text(args.base_sha, args.head_sha)
    active_scope = _detect_active_branch(args.pillar)
    abi_base_contents: str | None = None
    abi_head_contents: str | None = None
    if CANONICAL_V3_ABI_HEADER in files:
        abi_base_contents = _git_show_file(args.base_sha, CANONICAL_V3_ABI_HEADER)
        abi_head_contents = _git_show_file(args.head_sha, CANONICAL_V3_ABI_HEADER)

    det = deterministic_review(
        files,
        diff_text,
        pillar_scope=active_scope,
        abi_base_contents=abi_base_contents,
        abi_head_contents=abi_head_contents,
    )
    agent_res = (
        {"executed": False, "ok": True, "reason": "skipped by flag"}
        if args.skip_agent
        else run_headless_agent_review(files, diff_text, args.require_agent, pillar_scope=active_scope)
    )

    overall_ok = bool(det["ok"] and agent_res["ok"])
    payload = {
        "gate": "gate3_agent_proof_review",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_sha": args.base_sha,
        "head_sha": args.head_sha,
        "changed_files_count": len(files),
        "deterministic": det,
        "agent_review": agent_res,
        "overall_ok": overall_ok,
    }

    json_path = REPO_ROOT / args.out_json
    md_path = REPO_ROOT / args.out_md
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "### Gate 3 — Subagent Code, Test & Proof Adequacy Review",
        f"- **Verdict:** `{'PASS' if overall_ok else 'FAIL'}`",
        f"- **Changed files:** `{len(files)}` | **Pillars touched:** `{det['pillars_touched'] or ['none']}`",
        f"- **Tests changed:** `{len(det['test_files'])}` | **Proofs changed:** `{len(det['proof_files'])}`",
        f"- **Headless agent executed:** `{agent_res.get('executed')}` ({agent_res.get('reason', agent_res.get('summary', 'ok'))})",
    ]
    if det["findings"]:
        md.append("\n**Deterministic Findings:**")
        for f in det["findings"]:
            md.append(f"- **[{f['severity']}] {f['rule']}**: {f['detail']}")
    for af in agent_res.get("findings", []):
        md.append(f"- **[AGENT]**: {af}")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
