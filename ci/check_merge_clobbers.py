#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""MERGE-CLOBBER-1: Git merge one-sided clobber detector (inspired by D-0114).

For every merge commit M with parents P1, P2 in a rev range (default:
`d3acdebca109..HEAD`), computes `B = git merge-base P1 P2`, intersects the
files modified on both sides under `omlx/` (configurable), and flags any file
where `M` matches `P1` or `P2` verbatim (`git diff --quiet P_k M -- f`) while
`P1` and `P2` themselves differ on `f`.

Also extracts added Python (`def`/`class`) and C++/ObjC++ function definitions
from `git diff B..<dropped_parent> -- f` and reports which of those symbols are
still missing from `HEAD:<f>`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

PY_DEF_RE = re.compile(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
CPP_DEF_RE = re.compile(
    r"^\+\s*(?:static\s+|inline\s+|virtual\s+|constexpr\s+|explicit\s+|extern\s+\"C\"\s+)*"
    r"(?:[A-Za-z_][A-Za-z0-9_:<>*&,\s]*?\s+)?"
    r"(?:[A-Za-z_][A-Za-z0-9_:]*::)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*|noexcept\s*)*\{"
)
CPP_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "else", "do", "return", "sizeof",
    "alignof", "decltype", "namespace", "struct", "class", "enum", "union",
    "try", "lambda", "operator",
}

# Pure parser/boilerplate noise (generic language/struct/STL tokens, never pillar symbols).
PY_BOILERPLATE_NOISE = frozenset({"__init__"})
CPP_BOILERPLATE_NOISE = frozenset({"done", "Impl", "stable_sort"})

# Forensically verified refactored symbol replacements (ec446519).
# Credited ONLY when the replacement symbol is verified to exist in HEAD.
SUPERSEDED_SYMBOL_MAP: dict[str, str] = {
    "v41_slot_stride": "effective_max_batch",
    "emit_queue_device_barrier": "emit_cross_cb_producer_barrier",
    "resolve_mode_for_raw": "resolve_mode_single",
    "resolve_w13_mode": "resolve_mode_w13",
    "resolve_w2_mode": "resolve_mode_w2",
    "pso_write_ovf_indirect_args": "pso_write_ovf_indirect",
}

NATIVE_V41_PREFIX = "omlx/native/deepseek_v41_metal41/"
NATIVE_V41_SUFFIXES = (".h", ".hh", ".hpp", ".mm", ".cpp", ".cc", ".cxx")

DEFAULT_CAMPAIGN_BRANCHES = (
    "demo/camp-wave-a",
    "demo/camp-up1",
    "demo/camp-up2",
    "demo/camp-up3",
    "demo/camp-up4",
    "demo/camp-up5",
    "demo/camp-up6",
    "demo/camp-up7",
)
# Exclude unexpanded preprocessor token-paste prefixes like `kernel void foo_##SUFFIX(`
METAL_KERNEL_VOID_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*##)")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT_RE = re.compile(r"//[^\n]*")


@dataclass
class MergeClobberFinding:
    rule: str
    merge_commit: str
    merge_subject: str
    file: str
    kept_parent: str
    dropped_parent: str
    kept_side: str
    dropped_side: str
    dropped_symbols: list[str]
    missing_in_head_symbols: list[str]
    file_missing_in_head: bool
    superseded_symbols: dict[str, str] = field(default_factory=dict)
    moved_in_tree: dict[str, str] = field(default_factory=dict)


@dataclass
class KernelUnionFinding:
    rule: str
    kernel_name: str
    source_branches: list[str]
    source_files: list[str]
    target: str


def _git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def _git_quiet(repo_root: Path, *args: str) -> int:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode


def _extract_added_symbols(diff_text: str, rel_path: str) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    is_py = rel_path.endswith(".py")
    is_cpp = rel_path.endswith((".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".mm", ".m"))
    for line in diff_text.splitlines():
        if line.startswith("+++") or not line.startswith("+"):
            continue
        sym: str | None = None
        if is_py:
            m = PY_DEF_RE.match(line)
            if m:
                cand = m.group(1)
                if cand not in PY_BOILERPLATE_NOISE:
                    sym = cand
        elif is_cpp:
            m = CPP_DEF_RE.match(line)
            if m:
                cand = m.group(1)
                if cand not in CPP_KEYWORDS and cand not in CPP_BOILERPLATE_NOISE:
                    sym = cand
        if sym and sym not in seen_set:
            seen_set.add(sym)
            seen.append(sym)
    return seen


def _load_native_v41_head_tree(
    native_tree_cache: dict[str, str] | None,
    repo_root: Path,
) -> dict[str, str]:
    """Lazily load all HEAD source/header files under omlx/native/deepseek_v41_metal41/."""
    if native_tree_cache is not None:
        return native_tree_cache
    out: dict[str, str] = {}
    ls = _git(repo_root, "ls-tree", "-r", "--name-only", "HEAD", "--", NATIVE_V41_PREFIX, check=False)
    if ls.returncode != 0:
        return out
    for rel in ls.stdout.splitlines():
        if not rel.endswith(NATIVE_V41_SUFFIXES):
            continue
        blob = _git(repo_root, "show", f"HEAD:{rel}", check=False)
        if blob.returncode == 0:
            out[rel] = blob.stdout
    return out


def _symbol_declared_and_defined_in_native_tree(
    sym: str,
    exclude_rel_path: str,
    native_tree: dict[str, str],
) -> str | None:
    """Return relative path if `sym` is genuinely declared & defined in another native V41 file at HEAD.

    Requires an actual struct/class/function/method definition (never a mere call site
    or dangling declaration without definition). For out-of-line `Class::sym(...) {`
    definitions in .mm/.cpp, also verifies a matching declaration in a header.
    """
    esc = re.escape(sym)
    struct_def_re = re.compile(rf"^\s*(?:template\s*<[^>]*>\s*)?(?:struct|class)\s+{esc}\b[^{{;]*\{{", re.MULTILINE)
    # Out-of-line member definition: `RetType Class::sym(...) [const|noexcept|override|final]* {`
    qual_def_re = re.compile(
        rf"^\s*(?:static\s+|inline\s+|constexpr\s+|virtual\s+|explicit\s+)*"
        rf"(?:[A-Za-z_][A-Za-z0-9_:<>*&,\s]*?\s+)?"
        rf"[A-Za-z_][A-Za-z0-9_:<>]*::{esc}\s*\([^;{{}}]{{0,600}}\)\s*"
        rf"(?:const\s*|noexcept(?:\([^)]*\))?\s*|override\s*|final\s*)*\{{",
        re.MULTILINE | re.DOTALL,
    )
    # Free / inline / static / in-class method definition with explicit return type or specifier.
    free_def_re = re.compile(
        rf"^\s*(?:static\s+|inline\s+|constexpr\s+|virtual\s+|explicit\s+|extern\s+\"C\"\s+)*"
        rf"(?:const\s+|unsigned\s+|signed\s+|struct\s+|enum\s+)?"
        rf"(?:[A-Za-z_][A-Za-z0-9_:<>]*[*&\s]+)+"
        rf"{esc}\s*\([^;{{}}]{{0,600}}\)\s*"
        rf"(?:const\s*|noexcept(?:\([^)]*\))?\s*|override\s*|final\s*)*\{{",
        re.MULTILINE | re.DOTALL,
    )
    decl_re = re.compile(rf"\b{esc}\s*\(")
    hdr_texts = [txt for p, txt in native_tree.items() if p.endswith((".h", ".hh", ".hpp"))]

    for other_rel in sorted(native_tree):
        if other_rel == exclude_rel_path:
            continue
        text = native_tree[other_rel]
        if sym not in text:
            continue
        if struct_def_re.search(text):
            return other_rel
        if qual_def_re.search(text):
            # Out-of-line method definition must also have a header declaration.
            if any(decl_re.search(ht) for ht in hdr_texts):
                return other_rel
        m_free = free_def_re.search(text)
        if m_free:
            # Reject control-flow expressions like `else if (sym(...)) {`
            prefix = m_free.group(0).lstrip()
            first_tok = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", prefix)
            if first_tok and first_tok.group(1) not in CPP_KEYWORDS:
                return other_rel
    return None


def _symbol_exists_in_head_text(sym: str, head_text: str, is_py: bool) -> bool:
    if is_py:
        pat = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(sym)}\b", re.MULTILINE)
    else:
        pat = re.compile(rf"\b{re.escape(sym)}\s*\(")
    return bool(pat.search(head_text))


def _find_missing_in_head(
    head_cache: dict[str, str | None],
    repo_root: Path,
    rel_path: str,
    symbols: list[str],
    native_tree_box: list[dict[str, str] | None],
) -> tuple[bool, list[str], dict[str, str], dict[str, str]]:
    if rel_path not in head_cache:
        res = _git(repo_root, "show", f"HEAD:{rel_path}", check=False)
        head_cache[rel_path] = res.stdout if res.returncode == 0 else None
    head_text = head_cache[rel_path]
    if head_text is None:
        return True, list(symbols), {}, {}

    missing: list[str] = []
    superseded: dict[str, str] = {}
    moved: dict[str, str] = {}
    is_py = rel_path.endswith(".py")
    is_native_v41 = rel_path.startswith(NATIVE_V41_PREFIX) and rel_path.endswith(NATIVE_V41_SUFFIXES)

    for sym in symbols:
        if _symbol_exists_in_head_text(sym, head_text, is_py):
            continue

        # 1. Check forensically verified superseded symbol map (ONLY if replacement actually exists in HEAD!).
        replacement = SUPERSEDED_SYMBOL_MAP.get(sym)
        if replacement:
            if _symbol_exists_in_head_text(replacement, head_text, is_py):
                superseded[sym] = replacement
                continue
            if is_native_v41:
                if native_tree_box[0] is None:
                    native_tree_box[0] = _load_native_v41_head_tree(None, repo_root)
                moved_repl = _symbol_declared_and_defined_in_native_tree(
                    replacement, rel_path, native_tree_box[0]
                )
                if moved_repl is not None:
                    superseded[sym] = f"{replacement}@{moved_repl}"
                    continue

        # 2. Check if the symbol legitimately moved elsewhere in omlx/native/deepseek_v41_metal41/
        #    (credited ONLY when genuinely declared & defined at HEAD).
        if is_native_v41:
            if native_tree_box[0] is None:
                native_tree_box[0] = _load_native_v41_head_tree(None, repo_root)
            moved_path = _symbol_declared_and_defined_in_native_tree(
                sym, rel_path, native_tree_box[0]
            )
            if moved_path is not None:
                moved[sym] = moved_path
                continue

        missing.append(sym)
    return False, missing, superseded, moved


def scan_merge_clobbers(
    repo_root: Path,
    rev_range: str = "d3acdebca109..HEAD",
    path_prefix: str = "omlx/",
    check_head_symbols: bool = True,
) -> list[MergeClobberFinding]:
    """Scan merge commits in `rev_range` for one-sided verbatim clobbers."""
    log_res = _git(
        repo_root,
        "log",
        "--merges",
        "--format=%H%x00%P%x00%s",
        rev_range,
        check=False,
    )
    if log_res.returncode != 0:
        raise RuntimeError(f"git log failed for {rev_range}: {log_res.stderr.strip()}")

    findings: list[MergeClobberFinding] = []
    head_cache: dict[str, str | None] = {}
    native_tree_box: list[dict[str, str] | None] = [None]
    diff_args = ["--", path_prefix] if path_prefix else []

    for raw_line in log_res.stdout.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\x00", 2)
        if len(parts) < 3:
            continue
        merge_sha, parents_str, subject = parts
        parents = parents_str.split()
        if len(parents) < 2:
            continue
        p1, p2 = parents[0], parents[1]

        mb_res = _git(repo_root, "merge-base", p1, p2, check=False)
        if mb_res.returncode != 0 or not mb_res.stdout.strip():
            continue
        base = mb_res.stdout.strip()

        d1 = _git(repo_root, "diff", "--name-only", f"{base}..{p1}", *diff_args, check=False)
        d2 = _git(repo_root, "diff", "--name-only", f"{base}..{p2}", *diff_args, check=False)
        if d1.returncode != 0 or d2.returncode != 0:
            continue

        both = sorted({x for x in d1.stdout.splitlines() if x} & {x for x in d2.stdout.splitlines() if x})
        for rel_path in both:
            # Skip converged identical edits where P1 and P2 already match.
            if _git_quiet(repo_root, "diff", "--quiet", p1, p2, "--", rel_path) == 0:
                continue
            eq_p1 = _git_quiet(repo_root, "diff", "--quiet", p1, merge_sha, "--", rel_path) == 0
            eq_p2 = _git_quiet(repo_root, "diff", "--quiet", p2, merge_sha, "--", rel_path) == 0
            if not (eq_p1 or eq_p2):
                continue

            if eq_p1:
                kept, dropped, kept_side, dropped_side = p1, p2, "P1", "P2"
            else:
                kept, dropped, kept_side, dropped_side = p2, p1, "P2", "P1"

            dropped_diff = _git(
                repo_root, "diff", "-U0", f"{base}..{dropped}", "--", rel_path, check=False
            )
            dropped_syms = (
                _extract_added_symbols(dropped_diff.stdout, rel_path)
                if dropped_diff.returncode == 0
                else []
            )
            file_missing_head = False
            missing_head_syms: list[str] = []
            superseded_syms: dict[str, str] = {}
            moved_syms: dict[str, str] = {}
            if check_head_symbols:
                file_missing_head, missing_head_syms, superseded_syms, moved_syms = _find_missing_in_head(
                    head_cache, repo_root, rel_path, dropped_syms, native_tree_box
                )

            findings.append(
                MergeClobberFinding(
                    rule="MERGE-CLOBBER-1",
                    merge_commit=merge_sha,
                    merge_subject=subject,
                    file=rel_path,
                    kept_parent=kept,
                    dropped_parent=dropped,
                    kept_side=kept_side,
                    dropped_side=dropped_side,
                    dropped_symbols=dropped_syms,
                    missing_in_head_symbols=missing_head_syms,
                    file_missing_in_head=file_missing_head,
                    superseded_symbols=superseded_syms,
                    moved_in_tree=moved_syms,
                )
            )
    return findings


def _extract_metal_kernels(source_text: str) -> set[str]:
    stripped = BLOCK_COMMENT_RE.sub("", source_text)
    stripped = LINE_COMMENT_RE.sub("", stripped)
    return set(METAL_KERNEL_VOID_RE.findall(stripped))


def _collect_metal_kernels_at_ref(
    repo_root: Path,
    ref: str,
    path_prefix: str = "omlx/",
) -> dict[str, set[str]]:
    ls_args = ["ls-tree", "-r", "--name-only", ref]
    if path_prefix:
        ls_args.extend(["--", path_prefix])
    res = _git(repo_root, *ls_args, check=False)
    if res.returncode != 0:
        return {}
    out: dict[str, set[str]] = {}
    for rel_path in res.stdout.splitlines():
        if not rel_path.endswith(".metal"):
            continue
        blob = _git(repo_root, "show", f"{ref}:{rel_path}", check=False)
        if blob.returncode != 0:
            continue
        kernels = _extract_metal_kernels(blob.stdout)
        if kernels:
            out[rel_path] = kernels
    return out


def _collect_metal_kernels_in_worktree(
    repo_root: Path,
    path_prefix: str = "omlx/",
) -> dict[str, set[str]]:
    search_root = (repo_root / path_prefix) if path_prefix else repo_root
    if not search_root.exists():
        return {}
    out: dict[str, set[str]] = {}
    for mp in sorted(search_root.rglob("*.metal")):
        if not mp.is_file():
            continue
        try:
            text = mp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        kernels = _extract_metal_kernels(text)
        if kernels:
            rel_path = mp.relative_to(repo_root).as_posix()
            out[rel_path] = kernels
    return out


def scan_kernel_void_union(
    repo_root: Path,
    branches: tuple[str, ...] = DEFAULT_CAMPAIGN_BRANCHES,
    path_prefix: str = "omlx/",
    target: str = "worktree",
) -> tuple[list[KernelUnionFinding], dict[str, object]]:
    """KERNEL-UNION-1: verify every `kernel void` across existing campaign branches
    is preserved in `HEAD` or the working tree so merges can never silently drop Metal kernels.
    """
    existing_branches = [
        br for br in branches
        if _git_quiet(repo_root, "rev-parse", "--verify", "--quiet", br) == 0
    ]
    if not existing_branches:
        return [], {
            "checked_branches": [],
            "target": target,
            "union_kernel_count": 0,
            "target_kernel_count": 0,
        }

    union_branches: dict[str, set[str]] = {}
    union_files: dict[str, set[str]] = {}
    for br in existing_branches:
        by_file = _collect_metal_kernels_at_ref(repo_root, br, path_prefix=path_prefix)
        for rel_path, kernels in by_file.items():
            for kname in kernels:
                union_branches.setdefault(kname, set()).add(br)
                union_files.setdefault(kname, set()).add(rel_path)

    if target == "HEAD":
        target_by_file = _collect_metal_kernels_at_ref(repo_root, "HEAD", path_prefix=path_prefix)
    else:
        target_by_file = _collect_metal_kernels_in_worktree(repo_root, path_prefix=path_prefix)
    target_kernels = {k for ks in target_by_file.values() for k in ks}

    findings: list[KernelUnionFinding] = []
    for kname in sorted(union_branches):
        if kname not in target_kernels:
            findings.append(
                KernelUnionFinding(
                    rule="KERNEL-UNION-1",
                    kernel_name=kname,
                    source_branches=sorted(union_branches[kname]),
                    source_files=sorted(union_files[kname]),
                    target=target,
                )
            )
    meta: dict[str, object] = {
        "checked_branches": existing_branches,
        "target": target,
        "union_kernel_count": len(union_branches),
        "target_kernel_count": len(target_kernels),
    }
    return findings, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MERGE-CLOBBER-1 & KERNEL-UNION-1: detect one-sided merge clobbers and dropped Metal kernels."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--rev-range", type=str, default="d3acdebca109..HEAD")
    parser.add_argument("--path-prefix", type=str, default="omlx/")
    parser.add_argument("--no-check-head-symbols", action="store_true")
    parser.add_argument("--no-kernel-union", action="store_true")
    parser.add_argument("--kernel-union-only", action="store_true")
    parser.add_argument(
        "--kernel-union-target",
        choices=("worktree", "HEAD"),
        default="worktree",
        help="Compare campaign branch kernel union against working tree or HEAD (default: worktree).",
    )
    parser.add_argument(
        "--kernel-union-branches",
        nargs="+",
        default=list(DEFAULT_CAMPAIGN_BRANCHES),
        help="Campaign branches to union for KERNEL-UNION-1 (missing branches are skipped).",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    findings: list[MergeClobberFinding] = []
    if not args.kernel_union_only:
        try:
            findings = scan_merge_clobbers(
                repo_root=repo_root,
                rev_range=args.rev_range,
                path_prefix=args.path_prefix,
                check_head_symbols=not args.no_check_head_symbols,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    kernel_findings: list[KernelUnionFinding] = []
    kernel_meta: dict[str, object] = {
        "checked_branches": [],
        "target": args.kernel_union_target,
        "union_kernel_count": 0,
        "target_kernel_count": 0,
    }
    if not args.no_kernel_union:
        kernel_findings, kernel_meta = scan_kernel_void_union(
            repo_root=repo_root,
            branches=tuple(args.kernel_union_branches),
            path_prefix=args.path_prefix,
            target=args.kernel_union_target,
        )

    report = {
        "tool": "check_merge_clobbers",
        "rule": "MERGE-CLOBBER-1",
        "repo_root": str(repo_root),
        "rev_range": args.rev_range,
        "path_prefix": args.path_prefix,
        "total_findings": len(findings),
        "findings": [asdict(f) for f in findings],
        "kernel_union": {
            "rule": "KERNEL-UNION-1",
            **kernel_meta,
            "missing_count": len(kernel_findings),
            "findings": [asdict(kf) for kf in kernel_findings],
        },
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    has_failures = False
    if findings:
        has_failures = True
        for fi in findings:
            extras: list[str] = []
            if fi.superseded_symbols:
                extras.append(f"superseded={fi.superseded_symbols}")
            if fi.moved_in_tree:
                extras.append(f"moved_in_tree={fi.moved_in_tree}")
            miss = (
                f"MISSING_IN_HEAD={fi.missing_in_head_symbols}"
                if fi.missing_in_head_symbols
                else ("FILE_MISSING_IN_HEAD" if fi.file_missing_in_head else "symbols_present_or_none")
            )
            extra_str = (" " + " ".join(extras)) if extras else ""
            print(
                f"{fi.file}: [MERGE-CLOBBER-1] merge={fi.merge_commit[:9]} "
                f"kept={fi.kept_side}({fi.kept_parent[:9]}) dropped={fi.dropped_side}({fi.dropped_parent[:9]}) "
                f"dropped_syms={fi.dropped_symbols} {miss}{extra_str} | {fi.merge_subject}",
                flush=True,
            )
        print(f"\nSummary: {len(findings)} one-sided merge clobber(s) in {args.rev_range}", flush=True)
    elif not args.kernel_union_only:
        print(f"OK: 0 one-sided merge clobbers in {args.rev_range}", flush=True)

    if kernel_findings:
        has_failures = True
        for kf in kernel_findings:
            print(
                f"{kf.source_files[0]}: [KERNEL-UNION-1] missing kernel void '{kf.kernel_name}' "
                f"in {kf.target} (present on branches={kf.source_branches})",
                flush=True,
            )
        print(
            f"\nSummary: {len(kernel_findings)} missing Metal kernel(s) in {args.kernel_union_target} "
            f"(union={kernel_meta['union_kernel_count']}, present={kernel_meta['target_kernel_count']}, "
            f"branches={len(kernel_meta['checked_branches'])})",
            flush=True,
        )
    elif not args.no_kernel_union:
        print(
            f"OK: 0 missing Metal kernels in {args.kernel_union_target} "
            f"(union={kernel_meta['union_kernel_count']}, branches={len(kernel_meta['checked_branches'])})",
            flush=True,
        )

    return 1 if has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
