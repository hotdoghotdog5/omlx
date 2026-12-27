#!/usr/bin/env python3
"""Gate 1b: Diff coverage and formal proof obligation verifier (fail-closed).

Evaluates only changed/added executable code in <base_sha>..<head_sha>:
- Python diff line and branch coverage from Cobertura coverage.xml (stale-XML safe)
- C++20/Obj-C++20 optional llvm-cov JSON diff coverage + symbol-to-test mapping
- Metal 4.1 kernel void parity-test mapping + Gate 1b metal41_werror/0-spill checks
- Optional JS (apps/omlx-web/**/*.js) and Swift (apps/omlx-mac/**/*.swift) diff coverage
- Formal proof obligation map (including deletions) and unexpired waiver validation
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
import xml.parsers.expat
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_SUFFIXES = (".cpp", ".cc", ".cxx", ".mm", ".h", ".hpp")
COND_COV_RE = re.compile(r"\((\d+)\s*/\s*(\d+)\)")
UINT_STR_RE = re.compile(r"^\d+$")
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
ISO_FRAC_RE = re.compile(r"(\.\d+)")
COMPACT_TZ_RE = re.compile(r"([+-])(\d{2})(\d{2})$")
NAMESPACE_OPEN_RE = re.compile(r"^\s*namespace(?:\s+([A-Za-z_][A-Za-z0-9_:]*))?\s*(?:\{|$)")
METAL_KERNEL_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
CPP_FUNC_RE = re.compile(
    r"^\s*(?:\[\[[^\]]*\]\]\s*)*(?!if\b|for\b|while\b|switch\b|return\b|else\b|catch\b|sizeof\b|decltype\b|namespace\b|class\b|struct\b|enum\b|typedef\b|using\b)"
    r"(?:(?:inline|constexpr|consteval|virtual|extern|unsigned|signed|const|volatile)\s+)*"
    r"[A-Za-z_][A-Za-z0-9_:<>,\s*&]*\s+"
    r"(?:(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)::)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:\{|->|$)"
)
CPP_INTERNAL_STATIC_RE = re.compile(
    r"^(?:\[\[[^\]]*\]\]\s*)*(?:(?:inline|constexpr|consteval|constinit|thread_local)\s+)*static\b"
)
CPP_CLASS_OPEN_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct)\s+(?:(?:alignas\([^)]*\)|[A-Z_][A-Z0-9_]*)\s+)*([A-Za-z_][A-Za-z0-9_]*)(?:\s+final)?\s*(?::[^{;]+)?\{"
)
CPP_CLASS_HEADER_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct)\s+(?:(?:alignas\([^)]*\)|[A-Z_][A-Z0-9_]*)\s+)*([A-Za-z_][A-Za-z0-9_]*)(?:\s+final)?\s*(?::[^{;]+)?$"
)
CPP_ACCESS_SPEC_RE = re.compile(r"^\s*(public|protected|private)\s*:")
CPP_MEMBER_DECL_RE = re.compile(
    r"^\s*(?:\[\[[^\]]*\]\]\s*)*(?!if\b|for\b|while\b|switch\b|return\b|else\b|catch\b|sizeof\b|decltype\b|namespace\b|class\b|struct\b|enum\b|typedef\b|using\b|friend\b)"
    r"(?:(?:virtual|static|inline|constexpr|consteval|explicit|unsigned|signed|const|volatile)\s+)*"
    r"[A-Za-z_][A-Za-z0-9_:<>,\s*&]*\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
OBJCXX_METHOD_RE = re.compile(r"^\s*[+-]\s*\([^)]+\)\s*([A-Za-z_][A-Za-z0-9_]*)")
CPP_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "return", "else", "catch", "sizeof",
    "alignof", "decltype", "static_assert", "new", "delete", "operator", "main",
    "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
    "void", "int", "bool", "char", "float", "double", "auto", "size_t",
    "uint32_t", "uint64_t", "int32_t", "int64_t", "short", "long", "signed", "unsigned",
})
MAX_LLVM_COV_LINE = 1_000_000
MAX_LLVM_COV_SPAN = 200_000
EMPTY_FRAC_RE = re.compile(r"\.(?!\d)")
FNPTR_GROUP_RE = re.compile(r"\(\s*\*[^()]*\)")
C_COMMENT_OR_STR_RE = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*[\s\S]*?\*/|//[^\n]*)')
LEAN_COMMENT_RE = re.compile(r"/-([\s\S]*?)-/|--[^\n]*")
SMT_COMMENT_RE = re.compile(r";[^\n]*")
TLA_COMMENT_RE = re.compile(r"\(\*[\s\S]*?\*\)|\\\*[^\n]*")


def _posix_rel(path: str) -> str:
    s = path.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if ".." in s.split("/"):
        raise ValueError(f"path traversal ('..') forbidden: {path!r}")
    return s


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _parse_strict_pct(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number in [0, 100], got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 100.0:
        raise ValueError(f"{label} must be a finite number in [0, 100], got {value!r}")
    return num


def _parse_uint_str(raw: object, label: str, *, min_val: int = 0) -> int:
    if not isinstance(raw, str) or UINT_STR_RE.match(raw) is None:
        raise ValueError(f"{label} must be a non-negative integer string, got {raw!r}")
    val = int(raw)
    if val < min_val:
        raise ValueError(f"{label} must be >= {min_val}, got {val}")
    return val


def _validate_git_ref(ref: str, label: str = "git ref") -> str:
    if not isinstance(ref, str) or not ref or ref.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in ref):
        raise ValueError(f"invalid {label}: {ref!r}")
    return ref


def _contained_path(raw_path: str, repo_root: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("empty path is forbidden")
    if "\x00" in raw_path:
        raise ValueError(f"NUL byte in path is forbidden: {raw_path!r}")
    repo_resolved = repo_root.resolve()
    p = Path(raw_path)
    cand = p.resolve() if p.is_absolute() else (repo_root / _posix_rel(raw_path)).resolve()
    if not cand.is_relative_to(repo_resolved):
        raise ValueError(f"path escapes repository root: {raw_path!r}")
    return cand


def _is_contained_file(path: Path, repo_resolved: Path) -> bool:
    return path.is_file() and path.resolve().is_relative_to(repo_resolved)


def _validate_schema_v1(raw: object, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or not _is_strict_int(raw.get("schema_version")) or raw["schema_version"] != 1:
        raise ValueError(f"{label} must have integer schema_version=1")
    return raw


def match_glob_pattern(rel_path: str, pattern: str) -> bool:
    """Match a repo-relative POSIX path against a glob pattern supporting **, *, and ?."""
    norm_path = _posix_rel(rel_path)
    norm_pat = _posix_rel(pattern)
    parts: list[str] = ["^"]
    i = 0
    n = len(norm_pat)
    while i < n:
        ch = norm_pat[i]
        if ch == "*":
            if i + 1 < n and norm_pat[i + 1] == "*":
                if i + 2 < n and norm_pat[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return re.match("".join(parts), norm_path) is not None


def _run_git(args: Sequence[str], repo_root: Path) -> str:
    git_bin = shutil.which("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "-c", "core.quotepath=false", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout


def parse_diff_added_content(diff_text: str) -> dict[str, list[tuple[int, str]]]:
    """Parse git diff -U0 output into {repo_rel_path: [(line_no, added_text), ...]}."""
    result: dict[str, list[tuple[int, str]]] = {}
    current_file: str | None = None
    next_line = 0
    hunk_old_remaining = 0
    hunk_new_remaining = 0
    for raw in diff_text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if hunk_old_remaining > 0 or hunk_new_remaining > 0:
            if line.startswith("+"):
                if current_file is not None:
                    result[current_file].append((next_line, line[1:]))
                next_line += 1
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            elif line.startswith("-"):
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
            elif line.startswith(" "):
                next_line += 1
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            continue
        if line.startswith("diff --git "):
            current_file = None
            next_line = 0
            hunk_old_remaining = 0
            hunk_new_remaining = 0
        elif line.startswith("+++ "):
            target = line[4:].rstrip("\t")
            current_file = None if target == "/dev/null" else _posix_rel(target[2:] if target.startswith("b/") else target)
            if current_file is not None:
                result.setdefault(current_file, [])
        elif line.startswith("@@ ") and current_file is not None:
            m = HUNK_HEADER_RE.match(line)
            if m:
                hunk_old_remaining = int(m.group(1)) if m.group(1) is not None else 1
                next_line = int(m.group(2))
                hunk_new_remaining = int(m.group(3)) if m.group(3) is not None else 1
    return result


def parse_diff_added_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse git diff -U0 output into {repo_rel_path: set of 1-based added/modified line numbers}."""
    return {rel: {ln for ln, _text in entries} for rel, entries in parse_diff_added_content(diff_text).items()}


def parse_diff_touched_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse git diff -U0 output into added lines plus pure-deletion hunk anchor lines."""
    touched = parse_diff_added_lines(diff_text)
    current_file: str | None = None
    hunk_old_remaining = 0
    hunk_new_remaining = 0
    for raw in diff_text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if hunk_old_remaining > 0 or hunk_new_remaining > 0:
            if line.startswith("+"):
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            elif line.startswith("-"):
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
            elif line.startswith(" "):
                if hunk_old_remaining > 0:
                    hunk_old_remaining -= 1
                if hunk_new_remaining > 0:
                    hunk_new_remaining -= 1
            continue
        if line.startswith("diff --git "):
            current_file = None
            hunk_old_remaining = 0
            hunk_new_remaining = 0
        elif line.startswith("+++ "):
            target = line[4:].rstrip("\t")
            current_file = None if target == "/dev/null" else _posix_rel(target[2:] if target.startswith("b/") else target)
            if current_file is not None:
                touched.setdefault(current_file, set())
        elif line.startswith("@@ ") and current_file is not None:
            m = HUNK_HEADER_RE.match(line)
            if m:
                hunk_old_remaining = int(m.group(1)) if m.group(1) is not None else 1
                next_line = int(m.group(2))
                hunk_new_remaining = int(m.group(3)) if m.group(3) is not None else 1
                if hunk_new_remaining == 0 and hunk_old_remaining > 0:
                    touched[current_file].add(max(1, next_line))
    return touched


def _norm_lex_abs(path: Path) -> Path:
    norm = os.path.normpath(os.path.abspath(str(path)))
    while norm.startswith("//"):
        norm = norm[1:]
    return Path(norm)


def _is_under_repo(lex_path: Path, repo_lex: Path, repo_resolved: Path) -> bool:
    if lex_path.is_relative_to(repo_lex) or lex_path.is_relative_to(repo_resolved):
        return True
    return any(anc.resolve().is_relative_to(repo_resolved) for anc in (lex_path, *lex_path.parents))


def _resolve_cobertura_path(filename: str, sources: Sequence[str], repo_root: Path) -> str | None:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("empty Cobertura filename is forbidden")
    if "\x00" in filename:
        raise ValueError("NUL byte forbidden in Cobertura filename")
    validated_sources: list[str] = []
    for src in sources:
        if "\x00" in src:
            raise ValueError("NUL byte forbidden in Cobertura source")
        if ".." in src.replace("\\", "/").split("/"):
            raise ValueError(f"path traversal ('..') forbidden: {src!r}")
        validated_sources.append(src)
    repo_resolved = repo_root.resolve()
    repo_lex = _norm_lex_abs(repo_root)
    raw = Path(filename)
    if raw.is_absolute():
        if ".." in filename.replace("\\", "/").split("/"):
            raise ValueError(f"path traversal ('..') forbidden: {filename!r}")
        resolved = raw.resolve()
        if resolved.is_relative_to(repo_resolved):
            return _posix_rel(str(resolved.relative_to(repo_resolved)))
        raw_norm = _norm_lex_abs(raw)
        if _is_under_repo(raw_norm, repo_lex, repo_resolved):
            raise ValueError(f"Cobertura filename escapes repository root: {filename!r}")
        return None
    norm_name = _posix_rel(filename)
    for src in validated_sources:
        src_p = Path(src)
        src_base = src_p if src_p.is_absolute() else (repo_root / src_p)
        cand = (src_base / norm_name).resolve()
        if not cand.is_relative_to(repo_resolved):
            src_lex = _norm_lex_abs(src_base)
            if not src_p.is_absolute() or _is_under_repo(src_lex, repo_lex, repo_resolved):
                raise ValueError(f"Cobertura filename escapes repository root: {filename!r}")
            continue
        if cand.is_file():
            return _posix_rel(str(cand.relative_to(repo_resolved)))
    for src in validated_sources:
        src_p = Path(src)
        if not src_p.is_absolute():
            continue
        tail_parts = [p for p in src.replace("\\", "/").split("/") if p and p != "."]
        if (
            not tail_parts
            or tail_parts[0] == "tmp"
            or tail_parts[:2] == ["private", "tmp"]
            or tail_parts[:2] == ["var", "folders"]
            or tail_parts[:3] == ["private", "var", "folders"]
            or tail_parts[:2] == ["var", "tmp"]
            or tail_parts[:3] == ["private", "var", "tmp"]
            or any(p.startswith("pytest-of-") for p in tail_parts)
        ):
            continue
        for depth in range(len(tail_parts), 0, -1):
            cross = (repo_root.joinpath(*tail_parts[-depth:]) / norm_name).resolve()
            if not cross.is_relative_to(repo_resolved):
                raise ValueError(f"Cobertura filename escapes repository root: {filename!r}")
            if cross.is_file():
                return _posix_rel(str(cross.relative_to(repo_resolved)))
    fallback = (repo_root / norm_name).resolve()
    if not fallback.is_relative_to(repo_resolved):
        raise ValueError(f"Cobertura filename escapes repository root: {filename!r}")
    if fallback.is_file():
        return _posix_rel(str(fallback.relative_to(repo_resolved)))
    return norm_name


def _parse_cobertura_expat(xml_path: Path) -> tuple[list[str], list[tuple[str, list[dict[str, str]]]]]:
    """Fail-closed Cobertura parser using expat with DTD/entity handlers rejected."""
    parser = xml.parsers.expat.ParserCreate()

    def _forbid_dtd(*_args: object) -> NoReturn:
        raise ValueError(f"DTD/entity forbidden in Cobertura XML: {xml_path}")

    parser.StartDoctypeDeclHandler = _forbid_dtd
    parser.EntityDeclHandler = _forbid_dtd
    parser.UnparsedEntityDeclHandler = _forbid_dtd
    parser.NotationDeclHandler = _forbid_dtd
    parser.ExternalEntityRefHandler = _forbid_dtd

    sources: list[str] = []
    classes: list[tuple[str, list[dict[str, str]]]] = []
    stack: list[str] = []
    class_stack: list[int | None] = []
    root_tag: str | None = None
    source_parts: list[str] | None = None

    def _start(name: str, attrs: dict[str, str]) -> None:
        nonlocal root_tag, source_parts
        if root_tag is None:
            root_tag = name
            if name != "coverage":
                raise ValueError(f"Expected <coverage> root element in {xml_path}, got <{name}>")
        if name == "source" and stack == ["coverage", "sources"]:
            source_parts = []
        elif name == "class":
            filename = attrs.get("filename", "")
            if filename:
                classes.append((filename, []))
                class_stack.append(len(classes) - 1)
            else:
                class_stack.append(None)
        elif (
            name == "line"
            and len(stack) >= 2
            and stack[-1] == "lines"
            and stack[-2] == "class"
            and class_stack
            and class_stack[-1] is not None
        ):
            classes[class_stack[-1]][1].append(dict(attrs))
        stack.append(name)

    def _end(name: str) -> None:
        nonlocal source_parts
        stack.pop()
        if name == "source" and source_parts is not None:
            joined = "".join(source_parts).strip()
            if joined:
                sources.append(joined)
            source_parts = None
        elif name == "class":
            class_stack.pop()

    def _data(chunk: str) -> None:
        if source_parts is not None:
            source_parts.append(chunk)

    parser.StartElementHandler = _start
    parser.EndElementHandler = _end
    parser.CharacterDataHandler = _data

    try:
        parser.Parse(xml_path.read_bytes(), True)
    except (xml.parsers.expat.ExpatError, LookupError) as exc:
        raise ValueError(str(exc)) from exc
    return sources, classes


def _merge_line_entry(prev: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Merge two Cobertura line coverage records by unioning hits and branch outcomes."""
    prev_hits, cur_hits = int(prev["hits"]), int(cur["hits"])
    hits = max(prev_hits, cur_hits)
    prev_bt, prev_bc = int(prev["branches_total"]), int(prev["branches_cov"])
    cur_bt, cur_bc = int(cur["branches_total"]), int(cur["branches_cov"])
    prev_mb = prev.get("missing_branches")
    cur_mb = cur.get("missing_branches")
    # In cross-version Cobertura merges (Linux coverage.py 7.6.0 unexecuted vs Apple
    # coverage.py 7.18.0 executed), an unexecuted side with branches_cov == 0 can report
    # phantom branches_total on constructs like `with`, `@dataclass`, or generators.
    # Ignore the unexecuted side's branches only when its branches_cov == 0 so a side
    # with nonzero covered branches is never discarded.
    if prev_hits == 0 and cur_hits > 0 and prev_bc == 0:
        out: dict[str, Any] = {"hits": hits, "branches_cov": cur_bc, "branches_total": cur_bt}
        if isinstance(cur_mb, set):
            out["missing_branches"] = set(cur_mb)
        return out
    if cur_hits == 0 and prev_hits > 0 and cur_bc == 0:
        out = {"hits": hits, "branches_cov": prev_bc, "branches_total": prev_bt}
        if isinstance(prev_mb, set):
            out["missing_branches"] = set(prev_mb)
        return out
    if prev_bt == 0 and cur_bt > 0:
        out = {"hits": hits, "branches_cov": cur_bc, "branches_total": cur_bt}
        if isinstance(cur_mb, set):
            out["missing_branches"] = set(cur_mb)
        return out
    if cur_bt == 0 and prev_bt > 0:
        out = {"hits": hits, "branches_cov": prev_bc, "branches_total": prev_bt}
        if isinstance(prev_mb, set):
            out["missing_branches"] = set(prev_mb)
        return out
    if isinstance(prev_mb, set) and isinstance(cur_mb, set) and prev_bt == cur_bt:
        merged_mb = prev_mb & cur_mb
        est_cov = max(0, prev_bt - len(merged_mb))
        merged_cov = min(prev_bt, max(prev_bc, cur_bc, est_cov))
        return {
            "hits": hits,
            "branches_cov": merged_cov,
            "branches_total": prev_bt,
            "missing_branches": merged_mb,
        }
    best_tot, best_cov = max((prev_bt, prev_bc), (cur_bt, cur_bc))
    out = {"hits": hits, "branches_cov": best_cov, "branches_total": best_tot}
    if isinstance(prev_mb, set) and (prev_bt, prev_bc) >= (cur_bt, cur_bc):
        out["missing_branches"] = set(prev_mb)
    elif isinstance(cur_mb, set):
        out["missing_branches"] = set(cur_mb)
    return out


def merge_cobertura_coverage(
    base: dict[str, dict[int, dict[str, Any]]] | None,
    extra: dict[str, dict[int, dict[str, Any]]] | None,
) -> dict[str, dict[int, dict[str, Any]]] | None:
    """Return a new Cobertura coverage map with unioned line hits and branch coverage."""
    if base is None and extra is None:
        return None
    merged: dict[str, dict[int, dict[str, Any]]] = {}
    for src in (base, extra):
        if src is None:
            continue
        for rel_path, line_map in src.items():
            dst = merged.setdefault(rel_path, {})
            for line_no, entry in line_map.items():
                prev = dst.get(line_no)
                if prev is None:
                    copied = dict(entry)
                    if isinstance(copied.get("missing_branches"), set):
                        copied["missing_branches"] = set(copied["missing_branches"])
                    dst[line_no] = copied
                else:
                    dst[line_no] = _merge_line_entry(prev, entry)
    return merged


def validate_apple_cpu_unit_tests(manifest_path: Path, repo_root: Path) -> list[str]:
    """Validate ci/apple_cpu_unit_tests.json as a pure JSON list of tests/test_*.py paths."""
    if not manifest_path.is_file():
        raise ValueError(f"missing Apple CPU unit test manifest: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON in Apple CPU unit test manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError(f"Apple CPU unit test manifest {manifest_path} must be a JSON list of tests/test_*.py paths")
    repo_resolved = repo_root.resolve()
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Apple CPU manifest index {idx} must be a non-empty string, got {item!r}")
        if "\\" in item or item.startswith("/"):
            raise ValueError(f"Apple CPU manifest path must be a relative POSIX path: {item!r}")
        rel = _posix_rel(item)
        parts = PurePosixPath(rel).parts
        if ".." in parts or not parts or parts[0] != "tests" or not parts[-1].startswith("test_") or not rel.endswith(".py"):
            raise ValueError(f"Apple CPU manifest entry must match tests/**/test_*.py: {item!r}")
        if rel in seen:
            raise ValueError(f"duplicate Apple CPU manifest entry: {rel}")
        resolved = _contained_path(rel, repo_root)
        if not _is_contained_file(resolved, repo_resolved):
            raise ValueError(f"Apple CPU manifest test file missing or escapes repo: {rel}")
        seen.add(rel)
        out.append(rel)
    return out


def parse_cobertura_xml(xml_path: Path, repo_root: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """Parse Cobertura coverage.xml into {rel_path: {line_no: {hits, branches_cov, branches_total}}}."""
    sources, classes = _parse_cobertura_expat(xml_path)
    data: dict[str, dict[int, dict[str, Any]]] = {}
    for filename, line_attrs_list in classes:
        rel_path = _resolve_cobertura_path(filename, sources, repo_root)
        if rel_path is None:
            continue
        file_map = data.setdefault(rel_path, {})
        for attrib in line_attrs_list:
            num = _parse_uint_str(attrib.get("number"), f"line number in {filename}", min_val=1)
            hits = _parse_uint_str(attrib.get("hits", "0"), f"hits on line {num} in {filename}", min_val=0)
            b_cov = 0
            b_tot = 0
            missing_br: set[str] | None = None
            if attrib.get("branch") == "true":
                m = COND_COV_RE.search(attrib.get("condition-coverage", ""))
                if not m:
                    raise ValueError(f"Missing or malformed condition-coverage on branch line {num} in {filename}")
                b_cov, b_tot = int(m.group(1)), int(m.group(2))
                if b_cov < 0 or b_tot < 0 or b_cov > b_tot:
                    raise ValueError(f"Invalid branch coverage ({b_cov}/{b_tot}) on line {num} in {filename}")
                if "missing-branches" in attrib:
                    missing_br = {tok.strip() for tok in attrib["missing-branches"].split(",") if tok.strip()}
            cur_entry: dict[str, Any] = {"hits": hits, "branches_cov": b_cov, "branches_total": b_tot}
            if missing_br is not None:
                cur_entry["missing_branches"] = missing_br
            prev = file_map.get(num)
            if prev is None:
                file_map[num] = cur_entry
            else:
                file_map[num] = _merge_line_entry(prev, cur_entry)
    return data


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                lines.update(range(body[0].lineno, (body[0].end_lineno or body[0].lineno) + 1))
    return lines


def _is_protocol_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    if isinstance(base, ast.Name):
        return base.id == "Protocol"
    return isinstance(base, ast.Attribute) and base.attr == "Protocol"


def _is_ellipsis_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _protocol_stub_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or not any(_is_protocol_base(b) for b in node.bases):
            continue
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = stmt.body
            if len(body) == 1 and _is_ellipsis_expr(body[0]):
                lines.add(stmt.lineno)
                lines.add(body[0].lineno)
            elif len(body) == 2 and _is_docstring_expr(body[0]) and _is_ellipsis_expr(body[1]):
                lines.add(body[1].lineno)
    return lines


def python_executable_lines(src_path: Path) -> set[int]:
    """Return 1-based statement-header line numbers containing executable Python code."""
    raw_bytes = src_path.read_bytes()
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw_bytes).readline)
    except (LookupError, SyntaxError):
        encoding = "utf-8"
    source = raw_bytes.decode(encoding, errors="replace")
    tree = ast.parse(source, filename=str(src_path))
    doc_lines = _docstring_lines(tree)
    skip_lines: set[int] = set(doc_lines) | _protocol_stub_lines(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            skip_lines.add(node.lineno)
            for body_stmt in node.body:
                for child in ast.walk(body_stmt):
                    if isinstance(child, ast.stmt):
                        skip_lines.add(child.lineno)
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            skip_lines.add(node.lineno)
    exec_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.Pass, ast.Nonlocal, ast.Global)) and node.lineno not in skip_lines:
            exec_lines.add(node.lineno)
    return exec_lines


def _is_test_py(rel: str) -> bool:
    name = Path(rel).name
    return rel.startswith("tests/") or name.startswith("test_") or name.endswith("_test.py")


def _matches_any(rel: str, patterns: Sequence[str]) -> bool:
    return any(match_glob_pattern(rel, pat) for pat in patterns)


def _pct(covered: int, total: int) -> float | None:
    return None if total == 0 else round((covered / total) * 100.0, 2)


def evaluate_python_diff_coverage(
    changed_lines: dict[str, set[int]],
    cov_data: dict[str, dict[int, dict[str, Any]]] | None,
    thresholds: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Compute diff line and branch coverage for changed non-test Python files."""
    gate_patterns = thresholds.get("ci_gate_patterns", ["ci/gate*.py", "ci/verify_proof_mutations.py"])
    std_line_min = _parse_strict_pct(thresholds["python_line_min_pct"], "python_line_min_pct")
    std_branch_min = _parse_strict_pct(thresholds["python_branch_min_pct"], "python_branch_min_pct")
    gate_line_min = _parse_strict_pct(thresholds["ci_gate_line_min_pct"], "ci_gate_line_min_pct")
    gate_branch_min = _parse_strict_pct(thresholds["ci_gate_branch_min_pct"], "ci_gate_branch_min_pct")

    py_files = sorted(f for f, lns in changed_lines.items() if f.endswith(".py") and not _is_test_py(f) and lns)
    if not py_files:
        return {"ok": True, "status": "n/a", "files": [], "failures": []}

    failures: list[str] = []
    file_reports: list[dict[str, Any]] = []
    totals = {"std_lc": 0, "std_lt": 0, "std_bc": 0, "std_bt": 0, "gate_lc": 0, "gate_lt": 0, "gate_bc": 0, "gate_bt": 0}
    any_executable = False
    repo_resolved = repo_root.resolve()

    for rel in py_files:
        src_path = _contained_path(rel, repo_root)
        if not _is_contained_file(src_path, repo_resolved):
            continue
        added = changed_lines[rel]
        is_gate = _matches_any(rel, gate_patterns)
        exec_lines = python_executable_lines(src_path)
        file_cov = cov_data.get(rel) if cov_data is not None else None

        if file_cov is None:
            touched_exec = sorted(added & exec_lines)
            if not touched_exec:
                file_reports.append({"file": rel, "status": "n/a_non_executable", "is_ci_gate": is_gate})
                continue
            any_executable = True
            reason = "coverage XML missing" if cov_data is None else "file missing from coverage XML"
            failures.append(f"{rel}: {reason} ({len(touched_exec)} changed executable line(s))")
            file_reports.append({"file": rel, "status": "missing_coverage", "is_ci_gate": is_gate, "uncovered_lines": touched_exec[:30]})
            continue

        covered_lines: list[int] = []
        uncovered_lines: list[int] = []
        missing_from_xml: list[int] = []
        br_cov = 0
        br_tot = 0
        for ln in sorted(added):
            entry = file_cov.get(ln)
            if entry is None:
                if ln in exec_lines:
                    uncovered_lines.append(ln)
                    missing_from_xml.append(ln)
                continue
            if entry["hits"] > 0:
                covered_lines.append(ln)
            else:
                uncovered_lines.append(ln)
            br_cov += int(entry["branches_cov"])
            br_tot += int(entry["branches_total"])

        tot_ln = len(covered_lines) + len(uncovered_lines)
        if tot_ln == 0:
            file_reports.append({"file": rel, "status": "n/a_non_executable", "is_ci_gate": is_gate})
            continue
        any_executable = True
        line_pct = _pct(len(covered_lines), tot_ln)
        branch_pct = _pct(br_cov, br_tot)
        line_min = gate_line_min if is_gate else std_line_min
        br_min = gate_branch_min if is_gate else std_branch_min
        file_ok = True
        if missing_from_xml:
            file_ok = False
            failures.append(f"{rel}: stale coverage XML missing executable line(s): {missing_from_xml[:20]}")
        if line_pct is not None and line_pct < line_min:
            file_ok = False
            failures.append(f"{rel}: diff line coverage {line_pct:.2f}% < {line_min:.2f}% (uncovered lines: {uncovered_lines[:20]})")
        if branch_pct is not None and branch_pct < br_min:
            file_ok = False
            failures.append(f"{rel}: diff branch coverage {branch_pct:.2f}% < {br_min:.2f}%")

        prefix = "gate" if is_gate else "std"
        totals[f"{prefix}_lc"] += len(covered_lines)
        totals[f"{prefix}_lt"] += tot_ln
        totals[f"{prefix}_bc"] += br_cov
        totals[f"{prefix}_bt"] += br_tot
        file_reports.append({
            "file": rel,
            "status": "pass" if file_ok else "fail",
            "is_ci_gate": is_gate,
            "lines_covered": len(covered_lines),
            "lines_total": tot_ln,
            "line_pct": line_pct,
            "branches_covered": br_cov,
            "branches_total": br_tot,
            "branch_pct": branch_pct,
            "uncovered_lines": uncovered_lines[:30],
        })

    if not any_executable and not failures:
        return {"ok": True, "status": "n/a_non_executable", "files": file_reports, "failures": []}

    std_lp, std_bp = _pct(totals["std_lc"], totals["std_lt"]), _pct(totals["std_bc"], totals["std_bt"])
    gate_lp, gate_bp = _pct(totals["gate_lc"], totals["gate_lt"]), _pct(totals["gate_bc"], totals["gate_bt"])
    return {
        "ok": len(failures) == 0,
        "status": "pass" if not failures else "fail",
        "standard_line_pct": std_lp,
        "standard_branch_pct": std_bp,
        "ci_gate_line_pct": gate_lp,
        "ci_gate_branch_pct": gate_bp,
        "files": file_reports,
        "failures": failures,
    }


def strip_source_comments(text: str, suffix: str) -> str:
    """Strip comments while preserving string literals so comments cannot satisfy test mapping."""
    if suffix == ".py":
        out: list[str] = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type != tokenize.COMMENT:
                    out.append(tok.string)
            return " ".join(out)
        except tokenize.TokenError:
            return re.sub(r"#[^\n]*", "", text)
    if suffix == ".sh":
        return re.sub(r"(?<!\\)#[^\n]*", "", text)
    if suffix == ".lean":
        return LEAN_COMMENT_RE.sub("", text)
    if suffix == ".smt2":
        return SMT_COMMENT_RE.sub("", text)
    if suffix == ".tla":
        return TLA_COMMENT_RE.sub("", text)
    return C_COMMENT_OR_STR_RE.sub(lambda m: m.group(0) if m.group(0)[0] in ("\"", "'") else "", text)


def _strip_c_comments_keep_lines(text: str) -> str:
    """Strip C/C++/Metal comments and string/char contents while preserving line numbers."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*") or tok[0] in ("\"", "'"):
            return " " + ("\n" * tok.count("\n"))
        return ""
    return C_COMMENT_OR_STR_RE.sub(_repl, text)


def _collect_search_corpus(repo_root: Path, roots: Sequence[str]) -> str:
    chunks: list[str] = []
    repo_resolved = repo_root.resolve()
    for root_name in roots:
        root = repo_root / root_name
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if _is_contained_file(p, repo_resolved) and p.suffix in (".py", ".cpp", ".mm", ".h", ".metal", ".sh", ".lean", ".smt2", ".tla"):
                chunks.append(strip_source_comments(p.read_text(encoding="utf-8", errors="ignore"), p.suffix))
    return "\n".join(chunks)


def _strip_cpp_template_and_fnptr_groups(text: str) -> str:
    """Strip balanced <...> template args and (*...) function-pointer groups."""
    no_fnptr = FNPTR_GROUP_RE.sub("", text)
    out: list[str] = []
    depth = 0
    for ch in no_fnptr:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _match_cpp_symbol_qualified(clean: str) -> tuple[str | None, str | None]:
    """Return (enclosing_class_or_None, symbol_name) for public C++/Obj-C++ definitions."""
    if (
        not clean
        or clean.startswith(("#", "/*", "*", "namespace ", "using ", "typedef "))
        or CPP_INTERNAL_STATIC_RE.match(clean) is not None
    ):
        return None, None
    norm = _strip_cpp_template_and_fnptr_groups(clean)
    mo = OBJCXX_METHOD_RE.match(norm)
    if mo:
        name = mo.group(1)
        if not name or name in CPP_KEYWORDS or name.startswith("_"):
            return None, None
        return None, name
    mc = CPP_FUNC_RE.match(norm)
    if not mc:
        return None, None
    qual, name = mc.group(1), mc.group(2)
    if not name or name in CPP_KEYWORDS or name.startswith("_"):
        return None, None
    return qual, name


def _match_cpp_symbol(clean: str) -> str | None:
    _qual, name = _match_cpp_symbol_qualified(clean)
    return name


def _collect_cpp_non_public_methods(repo_root: Path) -> set[tuple[str, str]]:
    """Collect (ClassName, method_name) pairs declared strictly private/protected in omlx/native headers."""
    native_root = repo_root / "omlx/native"
    if not native_root.is_dir():
        return set()
    repo_resolved = repo_root.resolve()
    public_methods: set[tuple[str, str]] = set()
    non_public_methods: set[tuple[str, str]] = set()
    for hdr in sorted(native_root.rglob("*")):
        if hdr.suffix not in (".h", ".hpp", ".hh", ".hxx") or not _is_contained_file(hdr, repo_resolved):
            continue
        lines = _strip_c_comments_keep_lines(hdr.read_text(encoding="utf-8", errors="ignore")).splitlines()
        brace_depth = 0
        # Stack entries: (class_body_brace_depth, class_name, current_access)
        scope_stack: list[tuple[int, str, str]] = []
        pending_class: tuple[str, str] | None = None
        decl_buf = ""
        for raw_clean in lines:
            clean = raw_clean.strip()
            opens = clean.count("{")
            closes = clean.count("}")
            if clean and not clean.startswith("#"):
                if pending_class is not None:
                    if clean.startswith("{") and opens > closes:
                        default_acc = "private" if pending_class[0] == "class" else "public"
                        scope_stack.append((brace_depth + opens - closes, pending_class[1], default_acc))
                        pending_class = None
                        decl_buf = ""
                        brace_depth = max(0, brace_depth + opens - closes)
                        continue
                    if ";" in clean:
                        pending_class = None
                if scope_stack and brace_depth == scope_stack[-1][0]:
                    am = CPP_ACCESS_SPEC_RE.match(clean)
                    if am:
                        decl_buf = ""
                        top_d, top_c, _top_a = scope_stack[-1]
                        scope_stack[-1] = (top_d, top_c, am.group(1))
                        clean_after = clean[am.end() :].strip()
                    else:
                        clean_after = clean
                    if clean_after:
                        candidate = f"{decl_buf} {clean_after}".strip() if decl_buf else clean_after
                        cm = CPP_CLASS_OPEN_RE.match(candidate)
                        if cm and opens > closes:
                            decl_buf = ""
                            default_acc = "private" if cm.group(1) == "class" else "public"
                            scope_stack.append((brace_depth + opens - closes, cm.group(2), default_acc))
                        elif ";" in clean_after or "{" in clean_after or "}" in clean_after:
                            mm = CPP_MEMBER_DECL_RE.match(_strip_cpp_template_and_fnptr_groups(candidate))
                            if mm:
                                mname = mm.group(1)
                                if mname not in CPP_KEYWORDS and not mname.startswith("_"):
                                    _top_d, top_c, top_a = scope_stack[-1]
                                    if top_a == "public":
                                        public_methods.add((top_c, mname))
                                    else:
                                        non_public_methods.add((top_c, mname))
                            decl_buf = ""
                        else:
                            pm = CPP_CLASS_HEADER_RE.match(clean_after)
                            if pm:
                                pending_class = (pm.group(1), pm.group(2))
                            else:
                                decl_buf = candidate
                else:
                    decl_buf = ""
                    cm = CPP_CLASS_OPEN_RE.match(clean)
                    if cm and opens > closes:
                        default_acc = "private" if cm.group(1) == "class" else "public"
                        scope_stack.append((brace_depth + opens - closes, cm.group(2), default_acc))
                    else:
                        pm = CPP_CLASS_HEADER_RE.match(clean)
                        if pm:
                            pending_class = (pm.group(1), pm.group(2))
            brace_depth = max(0, brace_depth + opens - closes)
            while scope_stack and brace_depth < scope_stack[-1][0]:
                scope_stack.pop()
                decl_buf = ""
    return non_public_methods - public_methods


def extract_modified_cpp_symbols(
    changed_lines: dict[str, set[int]],
    added_content: dict[str, list[tuple[int, str]]],
    repo_root: Path,
) -> list[dict[str, str]]:
    """Extract added or enclosing modified public C++/Obj-C++ symbols under omlx/native/.

    Excludes TU-internal symbols inside anonymous ``namespace { ... }``,
    ``static`` / ``inline static`` free helpers, and out-of-line class methods
    whose header declarations are strictly ``private:`` or ``protected:``.
    """
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    repo_resolved = repo_root.resolve()
    non_public_methods = _collect_cpp_non_public_methods(repo_root)
    for rel, lines in sorted(changed_lines.items()):
        if not rel.startswith("omlx/native/") or not rel.endswith(CPP_SUFFIXES) or not lines:
            continue
        src_path = _contained_path(rel, repo_root)
        if not _is_contained_file(src_path, repo_resolved):
            for _ln, raw in added_content.get(rel, []):
                qual, sym = _match_cpp_symbol_qualified(_strip_c_comments_keep_lines(raw).strip())
                if sym and not (qual and (qual, sym) in non_public_methods) and (rel, sym) not in seen:
                    seen.add((rel, sym))
                    found.append({"file": rel, "symbol": sym})
            continue
        cleaned_lines = _strip_c_comments_keep_lines(src_path.read_text(encoding="utf-8", errors="ignore")).splitlines()
        brace_depth = 0
        namespace_depths: list[tuple[int, bool]] = []
        pending_namespace: bool | None = None
        current_sym: str | None = None
        sym_body_depth: int | None = None
        sig_buf = ""
        sig_start_ln = 0
        for idx, raw_clean in enumerate(cleaned_lines, start=1):
            clean = raw_clean.strip()
            opens = clean.count("{")
            closes = clean.count("}")
            if current_sym is None and brace_depth == len(namespace_depths):
                nm = NAMESPACE_OPEN_RE.match(clean)
                if nm:
                    sig_buf = ""
                    is_anon = nm.group(1) is None
                    if opens > closes:
                        brace_depth += opens - closes
                        namespace_depths.append((brace_depth, is_anon))
                        pending_namespace = None
                    elif opens == 0:
                        pending_namespace = is_anon
                    continue
                if pending_namespace is not None:
                    if opens > 0:
                        brace_depth += opens
                        namespace_depths.append((brace_depth, pending_namespace))
                        pending_namespace = None
                        brace_depth -= closes
                        while namespace_depths and brace_depth < namespace_depths[-1][0]:
                            namespace_depths.pop()
                    elif clean and not clean.startswith("#"):
                        pending_namespace = None
                    continue
                in_anon_ns = any(is_anon for _d, is_anon in namespace_depths)
                if clean and not clean.startswith("#") and not in_anon_ns:
                    if not sig_buf:
                        sig_start_ln = idx
                    sig_buf = f"{sig_buf} {clean}".strip()
                    qual, cand = _match_cpp_symbol_qualified(sig_buf)
                    if cand and (qual and (qual, cand) in non_public_methods):
                        cand = None
                    if cand and (opens > 0 or idx in lines):
                        current_sym = cand
                        if opens > 0:
                            sym_body_depth = brace_depth + 1
                        if any(ln in lines for ln in range(sig_start_ln, idx + 1)) and (rel, current_sym) not in seen:
                            seen.add((rel, current_sym))
                            found.append({"file": rel, "symbol": current_sym})
                        sig_buf = ""
                    elif ";" in clean or (opens > 0 and not cand):
                        sig_buf = ""
            if current_sym is not None and idx in lines and (rel, current_sym) not in seen:
                seen.add((rel, current_sym))
                found.append({"file": rel, "symbol": current_sym})
            brace_depth += opens - closes
            if sym_body_depth is not None and brace_depth < sym_body_depth:
                current_sym = None
                sym_body_depth = None
            elif current_sym is not None and sym_body_depth is None and opens > 0:
                sym_body_depth = brace_depth
            if brace_depth < 0:
                brace_depth = 0
                current_sym = None
                sym_body_depth = None
                namespace_depths.clear()
                sig_buf = ""
            else:
                while namespace_depths and brace_depth < namespace_depths[-1][0]:
                    namespace_depths.pop()
    return found


def _parse_llvm_cov_json(path: Path, repo_root: Path) -> dict[str, dict[int, int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("data"), list):
        raise ValueError(f"llvm-cov JSON must be an object with a 'data' list: {path}")
    out: dict[str, dict[int, int]] = {}
    repo_resolved = repo_root.resolve()
    for data_entry in raw["data"]:
        if not isinstance(data_entry, dict) or not isinstance(data_entry.get("files"), list):
            raise ValueError(f"llvm-cov data entry must be an object with a 'files' list: {path}")
        for f_entry in data_entry["files"]:
            if not isinstance(f_entry, dict):
                raise ValueError(f"llvm-cov file entry must be an object: {path}")
            fname = f_entry.get("filename")
            if not isinstance(fname, str):
                raise ValueError(f"llvm-cov filename must be a string: {fname!r}")
            if Path(fname).is_absolute():
                fp = Path(fname).resolve()
                if not fp.is_relative_to(repo_resolved):
                    continue
            else:
                fp = _contained_path(fname, repo_root)
            rel = _posix_rel(str(fp.relative_to(repo_resolved)))
            segments = f_entry.get("segments")
            if not isinstance(segments, list):
                raise ValueError(f"llvm-cov segments must be a list for {fname!r}")
            validated: list[tuple[int, int, bool]] = []
            for seg in segments:
                if (
                    not isinstance(seg, list)
                    or len(seg) < 4
                    or not _is_strict_int(seg[0])
                    or seg[0] < 1
                    or seg[0] > MAX_LLVM_COV_LINE
                    or not _is_strict_int(seg[2])
                    or seg[2] < 0
                    or type(seg[3]) is not bool
                ):
                    raise ValueError(f"invalid llvm-cov segment {seg!r} in {fname!r}")
                validated.append((seg[0], seg[2], seg[3]))
            line_map = out.setdefault(rel, {})
            for idx, (ln, count, has_count) in enumerate(validated):
                if not has_count:
                    continue
                end_ln = max(ln, validated[idx + 1][0] - 1) if idx + 1 < len(validated) else ln
                if end_ln - ln > MAX_LLVM_COV_SPAN:
                    raise ValueError(f"llvm-cov segment span too large ({ln}..{end_ln}) in {fname!r}")
                for cur in range(ln, end_ln + 1):
                    line_map[cur] = max(line_map.get(cur, 0), count)
    return out


def evaluate_cpp_objcxx_coverage(
    changed_lines: dict[str, set[int]],
    added_content: dict[str, list[tuple[int, str]]],
    llvm_cov_path: Path | None,
    thresholds: dict[str, Any],
    repo_root: Path,
    *,
    added_lines: dict[str, set[int]] | None = None,
) -> dict[str, Any]:
    """Verify C++/Obj-C++ symbol-to-test mapping and optional llvm-cov diff line coverage."""
    cpp_files = sorted(f for f, lns in changed_lines.items() if f.startswith("omlx/native/") and f.endswith(CPP_SUFFIXES) and lns)
    if not cpp_files:
        return {"ok": True, "status": "n/a", "symbols_checked": [], "missing_symbols": [], "failures": []}

    failures: list[str] = []
    symbols = extract_modified_cpp_symbols(changed_lines, added_content, repo_root)
    missing_symbols: list[dict[str, str]] = []
    if symbols:
        corpus = _collect_search_corpus(repo_root, ("tests", "formal"))
        for entry in symbols:
            if re.search(rf"\b{re.escape(entry['symbol'])}\b", corpus) is None:
                missing_symbols.append(entry)
        sym_pct = _pct(len(symbols) - len(missing_symbols), len(symbols))
        sym_min = _parse_strict_pct(thresholds["cpp_symbol_test_map_min_pct"], "cpp_symbol_test_map_min_pct")
        if sym_pct is not None and sym_pct < sym_min:
            for entry in missing_symbols:
                failures.append(f"{entry['file']}: public symbol '{entry['symbol']}' not referenced in tests/ or formal/")
            failures.append(f"cpp/objcxx symbol-to-test mapping {sym_pct:.2f}% < {sym_min:.2f}%")

    line_pct: float | None = None
    cov_source = changed_lines if added_lines is None else added_lines
    if llvm_cov_path is not None and any(cov_source.get(rel) for rel in cpp_files):
        if not llvm_cov_path.is_file():
            failures.append(f"llvm-cov JSON missing: {llvm_cov_path}")
        else:
            cov_map = _parse_llvm_cov_json(llvm_cov_path, repo_root)
            cov_hits = 0
            cov_tot = 0
            for rel in cpp_files:
                f_cov = cov_map.get(rel, {})
                for ln in cov_source.get(rel, set()):
                    if ln in f_cov:
                        cov_tot += 1
                        if f_cov[ln] > 0:
                            cov_hits += 1
            if cov_tot == 0:
                failures.append(f"llvm-cov JSON contains 0 instrumented changed lines for {cpp_files}")
            else:
                line_pct = _pct(cov_hits, cov_tot)
                min_pct = _parse_strict_pct(thresholds["cpp_objcxx_line_min_pct"], "cpp_objcxx_line_min_pct")
                if line_pct is not None and line_pct < min_pct:
                    failures.append(f"cpp/objcxx diff line coverage {line_pct:.2f}% < {min_pct:.2f}%")

    return {
        "ok": len(failures) == 0,
        "status": "pass" if not failures else "fail",
        "files": cpp_files,
        "symbols_checked": symbols,
        "missing_symbols": missing_symbols,
        "llvm_cov_line_pct": line_pct,
        "failures": failures,
    }


def extract_modified_metal_kernels(
    changed_lines: dict[str, set[int]],
    added_content: dict[str, list[tuple[int, str]]],
    repo_root: Path,
) -> list[dict[str, str]]:
    """Extract every added or modified Metal `kernel void <name>` in changed .metal files."""
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    repo_resolved = repo_root.resolve()
    for rel, lines in sorted(changed_lines.items()):
        if not rel.endswith(".metal") or not lines:
            continue
        src_path = _contained_path(rel, repo_root)
        if not _is_contained_file(src_path, repo_resolved):
            for _ln, raw in added_content.get(rel, []):
                for m in METAL_KERNEL_RE.finditer(_strip_c_comments_keep_lines(raw)):
                    key = (rel, m.group(1))
                    if key not in seen:
                        seen.add(key)
                        found.append({"file": rel, "kernel": m.group(1)})
            continue
        cleaned_lines = _strip_c_comments_keep_lines(src_path.read_text(encoding="utf-8", errors="ignore")).splitlines()
        current_kernel: str | None = None
        kernel_body_depth: int | None = None
        brace_depth = 0
        sig_buf = ""
        sig_start_ln = 0
        for idx, raw_clean in enumerate(cleaned_lines, start=1):
            clean = raw_clean.strip()
            opens = clean.count("{")
            closes = clean.count("}")
            if current_kernel is None and brace_depth == 0 and clean and not clean.startswith("#"):
                if not sig_buf:
                    sig_start_ln = idx
                sig_buf = f"{sig_buf} {clean}".strip()
                km = METAL_KERNEL_RE.search(sig_buf)
                if km and (opens > 0 or idx in lines):
                    current_kernel = km.group(1)
                    if opens > 0:
                        kernel_body_depth = brace_depth + 1
                    if any(ln in lines for ln in range(sig_start_ln, idx + 1)) and (rel, current_kernel) not in seen:
                        seen.add((rel, current_kernel))
                        found.append({"file": rel, "kernel": current_kernel})
                    sig_buf = ""
                elif ";" in clean or (opens > 0 and not km):
                    sig_buf = ""
            if current_kernel is not None and idx in lines and (rel, current_kernel) not in seen:
                seen.add((rel, current_kernel))
                found.append({"file": rel, "kernel": current_kernel})
            brace_depth += opens - closes
            if kernel_body_depth is not None and brace_depth < kernel_body_depth:
                current_kernel = None
                kernel_body_depth = None
            elif current_kernel is not None and kernel_body_depth is None and opens > 0:
                kernel_body_depth = brace_depth
            if brace_depth < 0:
                brace_depth = 0
                current_kernel = None
                kernel_body_depth = None
                sig_buf = ""
    return found


def evaluate_metal_kernels(
    changed_lines: dict[str, set[int]],
    added_content: dict[str, list[tuple[int, str]]],
    gate1_native_json: Path | None,
    thresholds: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Verify Metal kernel parity-test mapping plus Gate 1b metal41_werror and 0-spill checks."""
    metal_files = sorted(f for f, lns in changed_lines.items() if f.endswith(".metal") and lns)
    if not metal_files:
        return {"ok": True, "status": "n/a", "kernels_checked": [], "missing_kernels": [], "failures": []}

    failures: list[str] = []
    if gate1_native_json is None or not gate1_native_json.is_file():
        failures.append(f"gate1 native JSON required for .metal changes but missing: {gate1_native_json}")
    else:
        try:
            native = json.loads(gate1_native_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            native = None
            failures.append(f"gate1 native JSON invalid ({gate1_native_json}): {exc}")
        if not isinstance(native, dict) or native.get("overall_ok") is not True:
            failures.append("gate1_metal41_objcxx overall_ok must be true (required for .metal changes)")
        else:
            for key in ("metal41_werror", "metal41_zero_spill"):
                chk = native.get(key)
                if not isinstance(chk, dict) or chk.get("skipped") is not False or chk.get("ok") is not True:
                    failures.append(f"gate1_metal41_objcxx {key} did not pass (required for .metal changes)")

    kernels = extract_modified_metal_kernels(changed_lines, added_content, repo_root)
    missing: list[dict[str, str]] = []
    if kernels:
        corpus = _collect_search_corpus(repo_root, ("tests", "formal/silicon"))
        for entry in kernels:
            if re.search(rf"\b{re.escape(entry['kernel'])}\b", corpus) is None:
                missing.append(entry)
        k_pct = _pct(len(kernels) - len(missing), len(kernels))
        k_min = _parse_strict_pct(thresholds["metal_kernel_parity_map_min_pct"], "metal_kernel_parity_map_min_pct")
        if k_pct is not None and k_pct < k_min:
            for entry in missing:
                failures.append(f"{entry['file']}: Metal kernel '{entry['kernel']}' missing parity test reference in tests/ or formal/silicon/")
            failures.append(f"metal kernel parity mapping {k_pct:.2f}% < {k_min:.2f}%")

    return {
        "ok": len(failures) == 0,
        "status": "pass" if not failures else "fail",
        "files": metal_files,
        "kernels_checked": kernels,
        "missing_kernels": missing,
        "failures": failures,
    }


def _parse_lcov_file(path: Path, repo_root: Path) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    repo_resolved = repo_root.resolve()
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("SF:"):
            fp = _contained_path(line[3:].strip(), repo_root)
            current = _posix_rel(str(fp.relative_to(repo_resolved)))
            out.setdefault(current, {})
        elif line.strip() == "end_of_record":
            current = None
        elif line.startswith("DA:") and current is not None:
            parts = line[3:].split(",")
            if len(parts) < 2:
                raise ValueError(f"malformed LCOV DA record: {line!r}")
            ln = _parse_uint_str(parts[0].strip(), "LCOV line number", min_val=1)
            hits = _parse_uint_str(parts[1].strip(), "LCOV hit count", min_val=0)
            out[current][ln] = max(out[current].get(ln, 0), hits)
    return out


def _evaluate_line_map_language(
    label: str,
    prefix: str,
    suffix: str,
    changed_lines: dict[str, set[int]],
    cov_path: Path | None,
    min_pct: float,
    repo_root: Path,
) -> dict[str, Any]:
    files = sorted(
        f for f, lns in changed_lines.items()
        if f.startswith(prefix) and f.endswith(suffix) and ".test." not in f and "/tests/" not in f and lns
    )
    if not files:
        return {"ok": True, "status": "n/a", "files": [], "line_pct": None, "failures": []}
    if cov_path is None or not cov_path.is_file():
        return {"ok": False, "status": "fail", "files": files, "line_pct": None, "failures": [f"{label}: modified files present but coverage report missing ({cov_path})"]}
    repo_resolved = repo_root.resolve()
    if cov_path.suffix == ".info" or cov_path.name.endswith(".lcov"):
        cov_map = _parse_lcov_file(cov_path, repo_root)
    else:
        raw = json.loads(cov_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{label}: coverage JSON must be an object mapping file paths to line hit objects")
        cov_map = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                raise ValueError(f"{label}: invalid coverage JSON entry for {k!r}")
            fp = _contained_path(k, repo_root)
            rel = _posix_rel(str(fp.relative_to(repo_resolved)))
            line_hits: dict[int, int] = {}
            for ln_k, hit_v in v.items():
                ln_i = _parse_uint_str(ln_k, f"{label} line number in {rel}", min_val=1)
                if not _is_strict_int(hit_v) or hit_v < 0:
                    raise ValueError(f"{label}: invalid hit count {hit_v!r} for {rel}:{ln_i}")
                line_hits[ln_i] = hit_v
            cov_map[rel] = line_hits
    hits = 0
    total = 0
    for rel in files:
        f_cov = cov_map.get(rel, {})
        for ln in changed_lines[rel]:
            if ln in f_cov:
                total += 1
                if f_cov[ln] > 0:
                    hits += 1
    pct = _pct(hits, total)
    failures: list[str] = []
    if total == 0:
        failures.append(f"{label}: coverage report contains 0 instrumented changed lines for {files}")
    elif pct is not None and pct < min_pct:
        failures.append(f"{label}: diff line coverage {pct:.2f}% < {min_pct:.2f}%")
    return {"ok": len(failures) == 0, "status": "pass" if not failures else "fail", "files": files, "line_pct": pct, "failures": failures}


def _parse_utc_timestamp(value: str) -> dt.datetime:
    norm = value.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    if EMPTY_FRAC_RE.search(norm):
        raise ValueError(f"timestamp has empty fractional seconds: {value!r}")
    norm = COMPACT_TZ_RE.sub(r"\1\2:\3", norm)
    norm = ISO_FRAC_RE.sub(lambda m: "." + (m.group(1)[1:] + "000000")[:6], norm, count=1)
    parsed = dt.datetime.fromisoformat(norm)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include UTC timezone offset or Z: {value!r}")
    return parsed.astimezone(dt.timezone.utc)


def load_and_validate_waivers(
    waivers_path: Path,
    now_utc: dt.datetime | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Load and fail-closed validate proof waivers (rejecting schema errors and expired entries)."""
    if not waivers_path.is_file():
        return [], [f"missing proof waivers file: {waivers_path}"]
    raw = json.loads(waivers_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not _is_strict_int(raw.get("schema_version")) or raw["schema_version"] != 1 or not isinstance(raw.get("waivers"), list):
        return [], [f"proof waivers file {waivers_path} must have integer schema_version=1 and a waivers list"]

    ref_now = (now_utc or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    valid: list[dict[str, str]] = []
    errors: list[str] = []
    required_keys = ("path", "obligation_id", "justification", "expires_utc")
    for idx, entry in enumerate(raw["waivers"]):
        if not isinstance(entry, dict):
            errors.append(f"waiver[{idx}]: must be an object")
            continue
        missing = [k for k in required_keys if not isinstance(entry.get(k), str) or not entry[k].strip()]
        if missing:
            errors.append(f"waiver[{idx}]: missing or empty field(s): {missing}")
            continue
        try:
            expires = _parse_utc_timestamp(entry["expires_utc"])
        except ValueError as exc:
            errors.append(f"waiver[{idx}]: invalid expires_utc ({exc})")
            continue
        if expires <= ref_now:
            errors.append(f"waiver[{idx}] expired for {entry['path']} ({entry['obligation_id']}): expires_utc={entry['expires_utc']}")
            continue
        valid.append({k: entry[k].strip() for k in required_keys})
    return valid, errors


def _waiver_covers(waivers: Sequence[dict[str, str]], obligation_id: str, rel_path: str) -> bool:
    return any(w["obligation_id"] == obligation_id and match_glob_pattern(rel_path, w["path"]) for w in waivers)


def evaluate_proof_obligations(
    changed_files: Sequence[str],
    obligation_map_path: Path,
    waivers_path: Path,
    repo_root: Path,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate modified and deleted files against ci/proof_obligation_map.json and unexpired waivers."""
    if not obligation_map_path.is_file():
        return {"ok": False, "status": "fail", "matched": [], "failures": [f"missing obligation map: {obligation_map_path}"]}
    omap = json.loads(obligation_map_path.read_text(encoding="utf-8"))
    if not isinstance(omap, dict) or not _is_strict_int(omap.get("schema_version")) or omap["schema_version"] != 1:
        return {"ok": False, "status": "fail", "matched": [], "failures": ["obligation map must have integer schema_version=1"]}
    obligations = omap.get("obligations")
    if not isinstance(obligations, list) or not obligations:
        return {"ok": False, "status": "fail", "matched": [], "failures": ["obligation map must define non-empty obligations list"]}

    waivers, waiver_errors = load_and_validate_waivers(waivers_path, now_utc=now_utc)
    failures: list[str] = list(waiver_errors)
    matched_reports: list[dict[str, Any]] = []
    norm_changed = [_posix_rel(f) for f in changed_files]
    repo_resolved = repo_root.resolve()

    for ob in obligations:
        ob_id = ob["id"]
        hit_files = [f for f in norm_changed if _matches_any(f, ob.get("patterns", []))]
        req_files = ob.get("required_existing_files", [])
        deleted_req = [f for f in norm_changed if f in req_files and not _is_contained_file(_contained_path(f, repo_root), repo_resolved)]
        if not hit_files and not deleted_req:
            continue

        missing_req = [rf for rf in req_files if not _is_contained_file(_contained_path(rf, repo_root), repo_resolved)]
        for rf in missing_req:
            failures.append(f"[{ob_id}] required proof/verifier file missing on disk: {rf}")
        missing_globs: list[str] = []
        for rg in ob.get("required_existing_globs", []):
            norm_rg = _posix_rel(rg)
            if not any(_is_contained_file(m, repo_resolved) for m in repo_root.glob(norm_rg)):
                missing_globs.append(rg)
                failures.append(f"[{ob_id}] required proof/test glob matches zero files on disk: {rg}")

        acc_patterns = ob.get("accepted_update_patterns", [])
        updated_proofs = [f for f in norm_changed if _matches_any(f, acc_patterns) and _is_contained_file(_contained_path(f, repo_root), repo_resolved)]
        unwaived = [f for f in hit_files if not _waiver_covers(waivers, ob_id, f)]
        ob_ok = not missing_req and not missing_globs and (bool(updated_proofs) or not unwaived)
        if hit_files and not updated_proofs and unwaived:
            failures.append(f"[{ob_id}] modified {unwaived} without updating any mapped proof/verifier/test matching {acc_patterns} or providing a valid unexpired waiver")
        matched_reports.append({"id": ob_id, "ok": ob_ok, "matched_files": hit_files, "updated_proof_files": updated_proofs, "waived_files": [f for f in hit_files if f not in unwaived]})

    status = "n/a" if not matched_reports and not failures else ("pass" if not failures else "fail")
    return {"ok": len(failures) == 0, "status": status, "matched": matched_reports, "active_waivers": len(waivers), "failures": failures}


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise human-readable markdown summary for Gate 1b."""
    status = "PASS" if report["overall_ok"] else "FAIL"
    lines = [
        f"## Gate 1b — Diff Coverage & Proof Obligations (`{status}`)",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Range:** `{report['base_sha']}..{report['head_sha']}` ({len(report['changed_files'])} changed file(s))",
        "",
        "| Check | Status | Details |",
        "|-------|--------|---------|",
    ]
    py = report["python_diff_coverage"]
    cpp = report["cpp_objcxx"]
    mtl = report["metal_kernels"]
    js = report["js_diff_coverage"]
    sw = report["swift_diff_coverage"]
    pr = report["proof_obligations"]
    lines.extend([
        f"| Python diff cov | `{py['status']}` | std_line={py.get('standard_line_pct')}, std_br={py.get('standard_branch_pct')}, gate_line={py.get('ci_gate_line_pct')}, gate_br={py.get('ci_gate_branch_pct')} |",
        f"| C++20/Obj-C++20 | `{cpp['status']}` | symbols={len(cpp.get('symbols_checked', []))}, missing={len(cpp.get('missing_symbols', []))}, llvm_cov={cpp.get('llvm_cov_line_pct')} |",
        f"| Metal 4.1 kernels | `{mtl['status']}` | kernels={len(mtl.get('kernels_checked', []))}, missing={len(mtl.get('missing_kernels', []))} |",
        f"| JS diff cov | `{js['status']}` | line_pct={js.get('line_pct')} |",
        f"| Swift diff cov | `{sw['status']}` | line_pct={sw.get('line_pct')} |",
        f"| Proof obligations | `{pr['status']}` | matched={len(pr.get('matched', []))}, waivers={pr.get('active_waivers', 0)} |",
    ])
    if report["failures"]:
        lines.extend(["", "### Failures", *[f"- {f}" for f in report["failures"]]])
    lines.append("")
    return "\n".join(lines)


def evaluate_diff(
    *,
    base_sha: str,
    head_sha: str,
    repo_root: Path = REPO_ROOT,
    cov_xml: Path | None = None,
    apple_cov_xml: Path | None = None,
    llvm_cov_json: Path | None = None,
    js_cov: Path | None = None,
    swift_cov: Path | None = None,
    gate1_native_json: Path | None = None,
    thresholds_path: Path | None = None,
    obligation_map_path: Path | None = None,
    waivers_path: Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Run all Gate 1b checks against base_sha..head_sha and return the structured report."""
    t0 = time.monotonic()
    _validate_git_ref(base_sha, "base_sha")
    _validate_git_ref(head_sha, "head_sha")
    th_path = thresholds_path or (repo_root / "ci/coverage_thresholds.json")
    ob_path = obligation_map_path or (repo_root / "ci/proof_obligation_map.json")
    wv_path = waivers_path or (repo_root / "ci/proof_waivers.json")
    thresholds = _validate_schema_v1(json.loads(th_path.read_text(encoding="utf-8")), f"thresholds {th_path}")

    names_out = _run_git(["diff", "--name-only", "--no-renames", "-z", "--diff-filter=ACDMR", f"{base_sha}..{head_sha}", "--"], repo_root)
    changed_files = [_posix_rel(entry) for entry in names_out.split("\0") if entry]
    diff_text = _run_git(
        [
            "diff",
            "-U0",
            "--no-color",
            "--no-ext-diff",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--diff-filter=ACMR",
            f"{base_sha}..{head_sha}",
            "--",
        ],
        repo_root,
    )
    changed_lines = parse_diff_added_lines(diff_text)
    touched_lines = parse_diff_touched_lines(diff_text)
    added_content = parse_diff_added_content(diff_text)

    cov_data: dict[str, dict[int, dict[str, Any]]] | None = None
    cov_parse_error: str | None = None
    if cov_xml is not None and cov_xml.is_file():
        try:
            cov_data = parse_cobertura_xml(cov_xml, repo_root)
        except (OSError, KeyError, ValueError) as exc:
            cov_parse_error = f"invalid Cobertura XML {cov_xml}: {exc}"
    if apple_cov_xml is not None and apple_cov_xml.is_file():
        try:
            apple_data = parse_cobertura_xml(apple_cov_xml, repo_root)
            cov_data = merge_cobertura_coverage(cov_data, apple_data)
        except (OSError, KeyError, ValueError) as exc:
            err_msg = f"invalid Apple Cobertura XML {apple_cov_xml}: {exc}"
            cov_parse_error = f"{cov_parse_error}; {err_msg}" if cov_parse_error else err_msg

    py_res = evaluate_python_diff_coverage(changed_lines, cov_data, thresholds, repo_root)
    if cov_parse_error:
        py_res["ok"] = False
        py_res["status"] = "fail"
        py_res["failures"].insert(0, cov_parse_error)

    cpp_res = evaluate_cpp_objcxx_coverage(touched_lines, added_content, llvm_cov_json, thresholds, repo_root, added_lines=changed_lines)
    metal_res = evaluate_metal_kernels(touched_lines, added_content, gate1_native_json, thresholds, repo_root)
    js_res = _evaluate_line_map_language("js", "apps/omlx-web/", ".js", changed_lines, js_cov, _parse_strict_pct(thresholds["js_line_min_pct"], "js_line_min_pct"), repo_root)
    swift_res = _evaluate_line_map_language("swift", "apps/omlx-mac/", ".swift", changed_lines, swift_cov, _parse_strict_pct(thresholds["swift_line_min_pct"], "swift_line_min_pct"), repo_root)
    proof_res = evaluate_proof_obligations(changed_files, ob_path, wv_path, repo_root, now_utc=now_utc)
    apple_manifest = repo_root / "ci/apple_cpu_unit_tests.json"
    if apple_manifest.is_file() or "ci/apple_cpu_unit_tests.json" in changed_files:
        try:
            validate_apple_cpu_unit_tests(apple_manifest, repo_root)
        except ValueError as exc:
            proof_res["ok"] = False
            proof_res["status"] = "fail"
            proof_res["failures"].append(f"ci/apple_cpu_unit_tests.json validation failed: {exc}")

    sections = (py_res, cpp_res, metal_res, js_res, swift_res, proof_res)
    all_failures = [f for sec in sections for f in sec.get("failures", [])]
    overall_ok = all(sec["ok"] for sec in sections)
    mode = "active" if any(sec["status"] in ("pass", "fail") for sec in sections) else "n/a_non_executable"
    return {
        "gate": "gate1b_coverage_proof_gap",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_s": round(time.monotonic() - t0, 3),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "mode": mode,
        "changed_files": changed_files,
        "python_diff_coverage": py_res,
        "cpp_objcxx": cpp_res,
        "metal_kernels": metal_res,
        "js_diff_coverage": js_res,
        "swift_diff_coverage": swift_res,
        "proof_obligations": proof_res,
        "failures": all_failures,
        "overall_ok": overall_ok,
    }


def _opt_path(raw: str, repo_root: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (repo_root / p)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Gate 1b diff coverage and proof obligation checks."""
    ap = argparse.ArgumentParser(description="Gate 1b diff coverage and proof obligation checker")
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "HEAD~1")
    ap.add_argument("--head-sha", default=os.environ.get("CI_COMMIT_SHA") or "HEAD")
    ap.add_argument("--cov-xml", default="artifacts/coverage.xml")
    ap.add_argument("--apple-cov-xml", default="")
    ap.add_argument("--llvm-cov-json", default="")
    ap.add_argument("--js-cov", default="")
    ap.add_argument("--swift-cov", default="")
    ap.add_argument("--gate1-native-json", default="")
    ap.add_argument("--thresholds", default="ci/coverage_thresholds.json")
    ap.add_argument("--obligation-map", default="ci/proof_obligation_map.json")
    ap.add_argument("--waivers", default="ci/proof_waivers.json")
    ap.add_argument("--out", default="artifacts/gate1b_coverage_proof_gap.json")
    ap.add_argument("--out-md", default="artifacts/gate1b_coverage_proof_gap.md")
    args = ap.parse_args(argv)

    try:
        report = evaluate_diff(
            base_sha=args.base_sha,
            head_sha=args.head_sha,
            repo_root=REPO_ROOT,
            cov_xml=_opt_path(args.cov_xml, REPO_ROOT),
            apple_cov_xml=_opt_path(args.apple_cov_xml, REPO_ROOT),
            llvm_cov_json=_opt_path(args.llvm_cov_json, REPO_ROOT),
            js_cov=_opt_path(args.js_cov, REPO_ROOT),
            swift_cov=_opt_path(args.swift_cov, REPO_ROOT),
            gate1_native_json=_opt_path(args.gate1_native_json, REPO_ROOT),
            thresholds_path=_opt_path(args.thresholds, REPO_ROOT),
            obligation_map_path=_opt_path(args.obligation_map, REPO_ROOT),
            waivers_path=_opt_path(args.waivers, REPO_ROOT),
        )
    except (OSError, ValueError, KeyError, RuntimeError, SyntaxError, json.JSONDecodeError) as exc:
        empty = {"ok": False, "status": "fail"}
        report = {
            "gate": "gate1b_coverage_proof_gap",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": 0.0,
            "base_sha": args.base_sha,
            "head_sha": args.head_sha,
            "mode": "error",
            "changed_files": [],
            "python_diff_coverage": empty,
            "cpp_objcxx": empty,
            "metal_kernels": empty,
            "js_diff_coverage": empty,
            "swift_diff_coverage": empty,
            "proof_obligations": empty,
            "failures": [f"gate1b execution error: {exc}"],
            "overall_ok": False,
        }

    out_json = _opt_path(args.out, REPO_ROOT)
    out_md = _opt_path(args.out_md, REPO_ROOT)
    if out_json is None or out_md is None:
        raise ValueError("--out and --out-md must be non-empty paths")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"[Gate 1b] overall_ok={report['overall_ok']} mode={report['mode']} failures={len(report['failures'])}")
    for fail in report["failures"]:
        print(f"  - FAIL: {fail}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
