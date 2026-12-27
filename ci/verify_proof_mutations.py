#!/usr/bin/env python3
"""Gate 4: Anti-Cheat Bug-Reintroduction Mutation Verification.

Runs after Gate 1b (coverage_and_proof_gap) passes, in parallel with Gates 2, 3, and 5. Inspects `git diff --name-only <base>..HEAD` for every
modified Lean file (.lean), Lean-like verifier (formal/audit_real_code.py, formal/silicon/*),
Z3 SMT2 file (.smt2), or test file (tests/*.py).

In an ISOLATED temporary copy (NEVER dirtying the repo!), systematically reintroduces
representative bug/failure classes and asserts that the modified proof or test STILL FAILS
loudly (catching tautological/weakened proofs and softened test assertions).
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]


def _changed_files(base_sha: str, head_sha: str) -> List[str]:
    res = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base_sha}..{head_sha}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def _changed_added_lines(base_sha: str, head_sha: str, rel_path: str) -> Set[int]:
    """Return 1-based line numbers added/modified in HEAD for rel_path."""
    res = subprocess.run(
        ["git", "diff", "-U0", f"{base_sha}..{head_sha}", "--", rel_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return set()
    changed: Set[int] = set()
    for ln in res.stdout.splitlines():
        if ln.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,(\d+))?", ln)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                for line_no in range(start, start + count):
                    changed.add(line_no)
    return changed


def mutate_lean_file(src_path: Path, tmp_lean_dir: Path) -> List[Dict[str, Any]]:
    """Run automated theorem-conclusion & guard mutation checks on ALL matching sites."""
    rel = src_path.relative_to(REPO_ROOT / "formal/lean")
    results: List[Dict[str, Any]] = []
    if src_path.name == "CheckAxioms.lean":
        return results
    if not shutil.which("lake"):
        return [{
            "file": f"formal/lean/{rel}",
            "mutation": "lake_missing",
            "caught": False,
            "skipped": False,
            "reason": "lake not installed on this host",
        }]

    original = src_path.read_text(encoding="utf-8")
    candidates: List[Tuple[str, str]] = []

    # 1. Flip every strict `<` inequality in a theorem/def body to `>` (breaks soundness)
    for idx, m_lt in enumerate(
        re.finditer(r"(theorem\s+[\w']+(?:(?!:=|\btheorem\b)[\s\S])*?:\s*[^:\n]+?)( < )([^\n]+?:=)", original),
        start=1,
    ):
        s = original[: m_lt.start(2)] + " > " + original[m_lt.end(2) :]
        candidates.append((f"flip_theorem_lt_to_gt_{idx}", s))

    # 2. Drop every `if ... > 0 then ... else 0` guard if present
    for idx, m_if in enumerate(re.finditer(r"if\s+([\w']+\s*>\s*0)\s+then\s+([^\n]+?)\s+else\s+0", original), start=1):
        s = original[: m_if.start()] + m_if.group(2) + original[m_if.end() :]
        candidates.append((f"drop_zero_guard_{idx}", s))

    # 3. Perturb every numeric equality literal (`= N` -> `= N + 1`) inside a theorem
    for idx, m_eq in enumerate(re.finditer(r"(theorem\s+[\w']+[\s\S]{0,160}?=\s*)(\d+)(\s*:=)", original), start=1):
        val = int(m_eq.group(2))
        s = original[: m_eq.start(2)] + str(val + 1) + original[m_eq.end(2) :]
        candidates.append((f"perturb_theorem_constant_plus1_{idx}", s))

    # 4. Change `=` in every `by decide` theorem to `!=` if no other mutator fired
    if not candidates:
        for idx, m_thm in enumerate(re.finditer(r"(theorem\s+[\w']+[^\n]*?)( = )([^\n]*?:=\s*by\s+decide)", original), start=1):
            s = original[: m_thm.start(2)] + " ≠ " + original[m_thm.end(2) :]
            candidates.append((f"invert_decide_equality_{idx}", s))

    if not candidates and re.search(r"\btheorem\s+[\w']+", original):
        return [{
            "file": f"formal/lean/{rel}",
            "mutation": "no_mutation_candidate_matched",
            "caught": False,
            "skipped": False,
            "reason": "file defines theorem(s) but zero automated mutators matched",
        }]

    for name, mutated in candidates:
        target = tmp_lean_dir / rel
        target.write_text(mutated, encoding="utf-8")
        res = subprocess.run(
            ["lake", "env", "lean", str(rel)],
            cwd=tmp_lean_dir,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        target.write_text(original, encoding="utf-8")
        caught = res.returncode != 0 and ("error:" in (res.stdout + res.stderr))
        results.append({
            "file": f"formal/lean/{rel}",
            "mutation": name,
            "caught": caught,
            "exit_code": res.returncode,
        })
    return results


def _line_col_to_offset(lines: List[str], lineno: int, col: int) -> int:
    """Convert 1-based AST lineno and UTF-8 byte col_offset to Python str index."""
    prefix = sum(len(ln) for ln in lines[: lineno - 1])
    target_bytes = lines[lineno - 1].encode("utf-8")[:col]
    return prefix + len(target_bytes.decode("utf-8", errors="ignore"))


def _collect_assert_mutations(
    original: str,
    tree: ast.Module,
    changed_lines: Set[int] | None,
) -> List[Tuple[str, str]]:
    """Build mutated copies for ALL changed (or all eligible) assertions in test_* functions."""
    lines = original.splitlines(keepends=True)
    swap_map: Dict[type[ast.cmpop], Tuple[str, str]] = {
        ast.Eq: ("==", "!="),
        ast.NotEq: ("!=", "=="),
        ast.Lt: ("<", ">="),
        ast.LtE: ("<=", ">"),
        ast.Gt: (">", "<="),
        ast.GtE: (">=", "<"),
        ast.Is: ("is", "is not"),
        ast.IsNot: ("is not", "is"),
        ast.In: ("in", "not in"),
        ast.NotIn: ("not in", "in"),
    }

    def _has_gpu_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
        return any(_is_gpu_mark_expr(dec) for dec in node.decorator_list)

    def _collect_from_body(body: list[ast.stmt], *, in_gpu_scope: bool, in_test_fn: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                _collect_from_body(
                    node.body,
                    in_gpu_scope=in_gpu_scope or _has_gpu_decorator(node),
                    in_test_fn=False,
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node_gpu = in_gpu_scope or _has_gpu_decorator(node)
                if node_gpu:
                    continue
                is_test = node.name.startswith("test_")
                _collect_from_body(
                    node.body,
                    in_gpu_scope=False,
                    in_test_fn=is_test or in_test_fn,
                )
            elif in_test_fn and not in_gpu_scope:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assert):
                        key = (sub.lineno, sub.col_offset)
                        if key not in seen_spans:
                            seen_spans.add(key)
                            assert_nodes.append(sub)
            elif isinstance(node, _CONTROL_FLOW_STMTS):
                for sub_body in _iter_control_flow_bodies(node):
                    _collect_from_body(
                        sub_body,
                        in_gpu_scope=in_gpu_scope,
                        in_test_fn=False,
                    )

    assert_nodes: List[ast.Assert] = []
    seen_spans: Set[Tuple[int, int]] = set()
    _collect_from_body(tree.body, in_gpu_scope=False, in_test_fn=False)
    assert_nodes.sort(key=lambda s: (s.lineno, s.col_offset))

    if changed_lines:
        filtered = [
            s
            for s in assert_nodes
            if any(ln in changed_lines for ln in range(s.lineno, (s.end_lineno or s.lineno) + 1))
        ]
        if filtered:
            assert_nodes = filtered

    mutations: List[Tuple[str, str]] = []
    for stmt in assert_nodes:
        test_expr = stmt.test
        t_start = _line_col_to_offset(lines, test_expr.lineno, test_expr.col_offset)
        end_ln = test_expr.end_lineno or test_expr.lineno
        end_col = test_expr.end_col_offset if test_expr.end_col_offset is not None else test_expr.col_offset
        t_end = _line_col_to_offset(lines, end_ln, end_col)
        test_src = original[t_start:t_end]

        if (
            isinstance(test_expr, ast.Compare)
            and len(test_expr.ops) == 1
            and type(test_expr.ops[0]) in swap_map
            and test_expr.left.end_lineno is not None
            and test_expr.left.end_col_offset is not None
        ):
            op_obj = test_expr.ops[0]
            op_name = type(op_obj).__name__
            old_op, new_op = swap_map[type(op_obj)]
            op_l = _line_col_to_offset(lines, test_expr.left.end_lineno, test_expr.left.end_col_offset)
            op_r = _line_col_to_offset(lines, test_expr.comparators[0].lineno, test_expr.comparators[0].col_offset)
            between = original[op_l:op_r]
            mut_between = _replace_operator_token(between, old_op, new_op)
            if mut_between is not None:
                mutated = original[:op_l] + mut_between + original[op_r:]
                mutations.append((f"assert_invert_{op_name}_line_{stmt.lineno}", mutated))
                continue

        mutated = f"{original[:t_start]}not ({test_src}){original[t_end:]}"
        mutations.append((f"assert_negate_line_{stmt.lineno}", mutated))
    return mutations


def _replace_operator_token(between: str, old_op: str, new_op: str) -> str | None:
    """Replace the real Python comparison operator token in ``between``, ignoring comments."""
    b_lines = between.splitlines(keepends=True)
    if not b_lines:
        return None
    parts = old_op.split()
    try:
        tokens = [
            tok
            for tok in tokenize.generate_tokens(io.StringIO(between).readline)
            if tok.type not in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            )
        ]
    except (tokenize.TokenError, IndentationError):
        return None

    for i in range(len(tokens) - len(parts) + 1):
        window = tokens[i : i + len(parts)]
        if [t.string for t in window] != parts:
            continue
        if len(parts) == 1 and window[0].type not in (tokenize.OP, tokenize.NAME):
            continue
        if len(parts) > 1 and any(t.type != tokenize.NAME for t in window):
            continue
        s_row, s_col = window[0].start
        e_row, e_col = window[-1].end
        s_off = sum(len(ln) for ln in b_lines[: s_row - 1]) + s_col
        e_off = sum(len(ln) for ln in b_lines[: e_row - 1]) + e_col
        return between[:s_off] + new_op + between[e_off:]
    return None


def _resolve_pytest_cmd() -> List[str] | None:
    """Resolve pytest invocation (CI_PYTEST_BIN, pytest on PATH, or python -m pytest)."""
    pytest_bin = os.environ.get("CI_PYTEST_BIN") or shutil.which("pytest")
    if pytest_bin:
        return [pytest_bin]
    if importlib.util.find_spec("pytest") is not None:
        return [sys.executable, "-m", "pytest"]
    return None


_PYTEST_REWRITTEN_ASSERT_RE = re.compile(r"^\s*E\s+assert\b", re.MULTILINE)
_PYTEST_COLLECT_ERR_RE = re.compile(r"^(?:(?:_+ )?ERROR collecting\b|INTERNALERROR>)", re.MULTILINE)
_PYTEST_NON_ASSERT_ERR_RE = re.compile(
    r"^\s*E\s+(?:ImportError|ModuleNotFoundError|NameError|TypeError|SyntaxError|IndentationError)\b",
    re.MULTILINE,
)


def _is_pytest_assertion_failure(returncode: int, combined: str) -> bool:
    """Detect genuine pytest assertion failures across pytest 7.x and 9.x."""
    if returncode != 1:
        return False
    if _PYTEST_COLLECT_ERR_RE.search(combined):
        return False
    if _PYTEST_NON_ASSERT_ERR_RE.search(combined):
        return False
    return (
        "AssertionError" in combined
        or bool(_PYTEST_REWRITTEN_ASSERT_RE.search(combined))
        or " - assert " in combined
    )


def _create_isolated_repo_mirror(tmp_root: Path, test_rel: str) -> Path:
    """Create a symlink-mirrored repo layout under tmp_root with real parents for test_rel.

    Ensures ``Path(__file__).resolve().parents[1]`` inside a mutated ``tests/*.py``
    file resolves to a complete repo view (ci/, omlx/, formal/, AGENTS.md, etc.)
    without modifying or copying anything in the real repository.
    """
    rel_path = Path(test_rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Refusing to mirror invalid relative test path: {test_rel!r}")

    cur_real = REPO_ROOT
    cur_tmp = tmp_root
    parts = rel_path.parts
    for idx, part in enumerate(parts[:-1]):
        cur_tmp.mkdir(parents=True, exist_ok=True)
        for entry in cur_real.iterdir():
            if entry.name == part or (idx == 0 and entry.name == ".git"):
                continue
            dst = cur_tmp / entry.name
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(entry)
        cur_real = cur_real / part
        cur_tmp = cur_tmp / part
    cur_tmp.mkdir(parents=True, exist_ok=True)
    # Symlink sibling entries next to the mutated test file (excluding the mutated file itself)
    target_name = parts[-1]
    if cur_real.is_dir():
        for entry in cur_real.iterdir():
            if entry.name == target_name:
                continue
            dst = cur_tmp / entry.name
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(entry)
    return cur_tmp / target_name


def _build_mutation_env() -> Dict[str, str]:
    env = dict(os.environ)
    pp_parts = [str(REPO_ROOT)]
    ci_dir = REPO_ROOT / "ci"
    if ci_dir.is_dir():
        pp_parts.append(str(ci_dir))
    existing_pp = env.get("PYTHONPATH", "")
    for item in existing_pp.split(os.pathsep):
        if item and item not in pp_parts:
            pp_parts.append(item)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    env["OMLX_REPO_ROOT"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _timeout_tail(exc: subprocess.TimeoutExpired) -> str:
    parts: List[str] = []
    for raw in (exc.stdout, exc.stderr):
        if not raw:
            continue
        parts.append(raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw))
    return "\n".join("\n".join(parts).splitlines()[-15:])


def _is_gpu_mark_expr(expr: ast.expr) -> bool:
    """Return True iff expr is pytest.mark.gpu or pytest.mark.gpu(...)."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    return (
        isinstance(target, ast.Attribute)
        and target.attr == "gpu"
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "mark"
        and isinstance(target.value.value, ast.Name)
        and target.value.value.id == "pytest"
    )


def _pytestmark_expr_has_gpu(val: ast.expr, current_module_gpu: bool) -> bool:
    """Return True iff pytestmark RHS expression evaluates to include pytest.mark.gpu."""
    if _is_gpu_mark_expr(val):
        return True
    if isinstance(val, ast.Name) and val.id == "pytestmark":
        return current_module_gpu
    if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
        for el in val.elts:
            if isinstance(el, ast.Starred):
                if isinstance(el.value, ast.Name) and el.value.id == "pytestmark" and current_module_gpu:
                    return True
                continue
            if _is_gpu_mark_expr(el):
                return True
    if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
        return _pytestmark_expr_has_gpu(val.left, current_module_gpu) or _pytestmark_expr_has_gpu(
            val.right, current_module_gpu
        )
    return False


def _extract_pytestmark_assign_value(node: ast.stmt) -> ast.expr | None:
    """Return RHS expression if node is `pytestmark = expr` or `pytestmark: T = expr`."""
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
    ):
        return node.value
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "pytestmark"
    ):
        return node.value
    return None


def _target_touches_pytestmark(target: ast.expr) -> bool:
    """Return True if target refers to `pytestmark`, a subscript, or unpacking containing it."""
    if isinstance(target, ast.Name):
        return target.id == "pytestmark"
    if isinstance(target, ast.Subscript):
        return _target_touches_pytestmark(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_target_touches_pytestmark(el) for el in target.elts)
    if isinstance(target, ast.Starred):
        return _target_touches_pytestmark(target.value)
    return False


_CONTROL_FLOW_STMTS = tuple(
    t
    for t in (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        getattr(ast, "Match", None),
        getattr(ast, "TryStar", None),
    )
    if t is not None
)


def _stmt_mutates_pytestmark_fail_closed(node: ast.stmt) -> bool:
    """Return True if node deletes, mutates, or unpack-assigns `pytestmark`."""
    if isinstance(node, ast.Delete):
        return any(_target_touches_pytestmark(t) for t in node.targets)
    if isinstance(node, ast.AugAssign):
        return (isinstance(node.target, ast.Subscript) and _target_touches_pytestmark(node.target)) or (
            isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
            and not isinstance(node.op, ast.Add)
        )
    if isinstance(node, ast.Assign):
        return any(
            isinstance(t, (ast.Subscript, ast.Tuple, ast.List, ast.Starred))
            and _target_touches_pytestmark(t)
            for t in node.targets
        )
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Subscript) and _target_touches_pytestmark(node.target)
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        fn = node.value.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "pytestmark":
            return True
    return False


def _ast_node_rebinds_pytestmark(sub: ast.AST) -> bool:
    """Return True if a non-Assign/Delete AST node rebinds `pytestmark`."""
    if isinstance(sub, ast.NamedExpr):
        return _target_touches_pytestmark(sub.target)
    if isinstance(sub, (ast.For, ast.AsyncFor)):
        return _target_touches_pytestmark(sub.target)
    if isinstance(sub, (ast.With, ast.AsyncWith)):
        return any(
            item.optional_vars is not None and _target_touches_pytestmark(item.optional_vars)
            for item in sub.items
        )
    if isinstance(sub, ast.ExceptHandler):
        return sub.name == "pytestmark"
    if isinstance(sub, (ast.Import, ast.ImportFrom)):
        return any(
            (alias.asname if alias.asname is not None else alias.name.split(".", 1)[0]) == "pytestmark"
            for alias in sub.names
        )
    type_alias_cls = getattr(ast, "TypeAlias", None)
    if type_alias_cls is not None and isinstance(sub, type_alias_cls):
        name = getattr(sub, "name", None)
        return isinstance(name, ast.Name) and name.id == "pytestmark"
    match_as = getattr(ast, "MatchAs", None)
    match_star = getattr(ast, "MatchStar", None)
    match_mapping = getattr(ast, "MatchMapping", None)
    if (match_as is not None and isinstance(sub, match_as)) or (
        match_star is not None and isinstance(sub, match_star)
    ):
        return getattr(sub, "name", None) == "pytestmark"
    if match_mapping is not None and isinstance(sub, match_mapping):
        return getattr(sub, "rest", None) == "pytestmark"
    return False


def _exprs_rebind_pytestmark(exprs: list[ast.expr | None]) -> bool:
    """Return True if any expression in exprs rebinds `pytestmark` (e.g. NamedExpr)."""
    return any(
        expr is not None and any(_ast_node_rebinds_pytestmark(sub) for sub in ast.walk(expr))
        for expr in exprs
    )


def _nested_block_touches_pytestmark(node: ast.stmt) -> bool:
    """Return True if any control-flow block assigns, deletes, mutates, or rebinds `pytestmark`."""
    for sub in ast.walk(node):
        if _ast_node_rebinds_pytestmark(sub):
            return True
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == "pytestmark":
            return True
        if not isinstance(sub, ast.stmt):
            continue
        if _stmt_mutates_pytestmark_fail_closed(sub):
            return True
        if _extract_pytestmark_assign_value(sub) is not None:
            return True
        if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name) and sub.target.id == "pytestmark":
            return True
    return False


def _iter_control_flow_bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return all nested statement lists inside a control-flow statement."""
    bodies: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        val = getattr(stmt, attr, None)
        if isinstance(val, list) and val:
            bodies.append(val)
    for h in getattr(stmt, "handlers", ()):
        if h.body:
            bodies.append(h.body)
    for c in getattr(stmt, "cases", ()):
        if c.body:
            bodies.append(c.body)
    return bodies


def _collect_test_gpu_marks(body: list[ast.stmt], inherited_gpu: bool, out: list[bool]) -> None:
    """Recursively collect per-test GPU mark status across nested ClassDef and control-flow scopes."""
    for item in body:
        if isinstance(item, ast.ClassDef):
            cls_gpu = inherited_gpu or any(_is_gpu_mark_expr(dec) for dec in item.decorator_list)
            _collect_test_gpu_marks(item.body, cls_gpu, out)
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
            out.append(inherited_gpu or any(_is_gpu_mark_expr(dec) for dec in item.decorator_list))
        elif isinstance(item, _CONTROL_FLOW_STMTS):
            for sub_body in _iter_control_flow_bodies(item):
                _collect_test_gpu_marks(sub_body, inherited_gpu, out)


def _is_gpu_marked_test_file(tree: ast.Module) -> bool:
    """Return True iff module sets pytestmark=pytest.mark.gpu or marks ALL test_* funcs/methods gpu.

    Handles ``ast.Assign``, ``ast.AnnAssign`` (preserving prior ``module_gpu`` on bare
    annotations with ``value=None``), ``ast.AugAssign`` (``+=``), ``ast.Delete`` (``del pytestmark``),
    subscript/method mutations, nested control-flow mutations (fail-closed to ``False``),
    and nested ``ClassDef`` scopes matching ``_collect_assert_mutations``.
    """
    module_gpu = False
    test_marked: list[bool] = []
    for node in tree.body:
        assigned_val = _extract_pytestmark_assign_value(node)
        if assigned_val is not None:
            module_gpu = _pytestmark_expr_has_gpu(assigned_val, module_gpu)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
            and isinstance(node.op, ast.Add)
        ):
            module_gpu = module_gpu or _pytestmark_expr_has_gpu(node.value, module_gpu)
        elif _stmt_mutates_pytestmark_fail_closed(node):
            module_gpu = False
        elif isinstance(node, _CONTROL_FLOW_STMTS):
            if _nested_block_touches_pytestmark(node):
                module_gpu = False
            for sub_body in _iter_control_flow_bodies(node):
                _collect_test_gpu_marks(sub_body, False, test_marked)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                *(a for a in (node.args.vararg, node.args.kwarg) if a is not None),
            ]
            header_exprs: list[ast.expr | None] = [
                *node.decorator_list,
                *node.args.defaults,
                *node.args.kw_defaults,
                node.returns,
                *(a.annotation for a in all_args),
            ]
            if node.name == "pytestmark" or _exprs_rebind_pytestmark(header_exprs):
                module_gpu = False
            if node.name.startswith("test_"):
                test_marked.append(any(_is_gpu_mark_expr(dec) for dec in node.decorator_list))
        elif isinstance(node, ast.ClassDef):
            cls_header_exprs: list[ast.expr | None] = [
                *node.decorator_list,
                *node.bases,
                *(kw.value for kw in node.keywords),
            ]
            if node.name == "pytestmark" or _exprs_rebind_pytestmark(cls_header_exprs):
                module_gpu = False
            cls_gpu = any(_is_gpu_mark_expr(dec) for dec in node.decorator_list)
            _collect_test_gpu_marks(node.body, cls_gpu, test_marked)
        elif any(_ast_node_rebinds_pytestmark(sub) for sub in ast.walk(node)):
            module_gpu = False
    return module_gpu or (bool(test_marked) and all(test_marked))


def load_apple_cpu_unit_tests(manifest_path: Path | None = None) -> set[str]:
    """Load relative POSIX test paths from ci/apple_cpu_unit_tests.json (empty set if absent)."""
    path = manifest_path or (REPO_ROOT / "ci/apple_cpu_unit_tests.json")
    if not path.is_file():
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        raise ValueError(f"{path} must be a JSON list of relative test paths")
    return {p.replace("\\", "/") for p in raw}


def should_skip_apple_cpu_test_on_host(
    test_rel: str,
    apple_tests: set[str],
    platform: str | None = None,
) -> bool:
    """Return True iff running on non-darwin host and test_rel is listed in ci/apple_cpu_unit_tests.json."""
    eff_platform = sys.platform if platform is None else platform
    return eff_platform != "darwin" and test_rel.replace("\\", "/") in apple_tests


def is_gpu_marked_test_path(test_rel: str) -> bool:
    """Return True if test_rel exists, parses cleanly, and is strictly GPU-marked."""
    src = REPO_ROOT / test_rel
    if not src.is_file():
        return False
    try:
        tree = ast.parse(src.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    return _is_gpu_marked_test_file(tree)


def mutate_python_test(
    test_rel: str,
    changed_lines: set[int] | None = None,
    *,
    use_conftest: bool = False,
) -> list[dict[str, Any]]:
    """Verify baseline passes, then mutate ALL changed/eligible assertions in an isolated temp copy."""
    src = REPO_ROOT / test_rel
    if not src.is_file():
        return []
    pytest_cmd = _resolve_pytest_cmd()
    if not pytest_cmd:
        return [{
            "file": test_rel,
            "mutation": "pytest_missing",
            "baseline_ok": False,
            "caught": False,
            "skipped": False,
            "reason": "pytest not installed on this runner",
        }]

    original = src.read_text(encoding="utf-8")
    try:
        tree = ast.parse(original)
    except SyntaxError as exc:
        return [{
            "file": test_rel,
            "mutation": "parse",
            "baseline_ok": False,
            "caught": False,
            "reason": f"syntax error: {exc}",
        }]

    if _is_gpu_marked_test_file(tree):
        return []

    mutations = _collect_assert_mutations(original, tree, changed_lines)
    if not mutations:
        return [{
            "file": test_rel,
            "mutation": "no_eligible_assert_found",
            "baseline_ok": False,
            "caught": False,
            "skipped": False,
            "reason": "no assert statements found inside test_* functions",
        }]

    env = _build_mutation_env()
    conftest_args = [] if use_conftest else ["--noconftest"]

    with tempfile.TemporaryDirectory(prefix="omlx_mut_test_") as td:
        mut_file = _create_isolated_repo_mirror(Path(td), test_rel)

        # 1. Baseline check on unmutated copy MUST pass before accepting any mutation failure
        mut_file.write_text(original, encoding="utf-8")
        try:
            base_res = subprocess.run(
                [*pytest_cmd, "-q", "-x", "-m", "not gpu", *conftest_args, "-p", "no:cacheprovider", str(mut_file)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return [{
                "file": test_rel,
                "mutation": "baseline_unmutated",
                "baseline_ok": False,
                "caught": False,
                "exit_code": None,
                "reason": f"unmutated baseline test timed out after {exc.timeout}s",
                "tail": _timeout_tail(exc),
            }]
        if base_res.returncode != 0:
            tail = "\n".join((base_res.stdout + "\n" + base_res.stderr).splitlines()[-15:])
            return [{
                "file": test_rel,
                "mutation": "baseline_unmutated",
                "baseline_ok": False,
                "caught": False,
                "exit_code": base_res.returncode,
                "reason": "unmutated baseline test failed; refusing to count mutation failures as CAUGHT",
                "tail": tail,
            }]

        # 2. Mutate ALL eligible assertions in parallel isolated mirrors (100% coverage, faster CI)
        def _run_one(item: Tuple[str, str]) -> Dict[str, Any]:
            mut_name, mutated_src = item
            with tempfile.TemporaryDirectory(prefix="omlx_mut_one_") as td_one:
                one_file = _create_isolated_repo_mirror(Path(td_one), test_rel)
                one_file.write_text(mutated_src, encoding="utf-8")
                try:
                    res = subprocess.run(
                        [*pytest_cmd, "-q", "-x", "-m", "not gpu", *conftest_args, "-p", "no:cacheprovider", "--tb=short", str(one_file)],
                        cwd=REPO_ROOT,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    return {
                        "file": test_rel,
                        "mutation": mut_name,
                        "baseline_ok": True,
                        "caught": False,
                        "exit_code": None,
                        "reason": f"mutation pytest run timed out after {exc.timeout}s",
                        "tail": _timeout_tail(exc),
                    }
            combined = res.stdout + "\n" + res.stderr
            is_assert_fail = _is_pytest_assertion_failure(res.returncode, combined)
            tail = "\n".join(combined.splitlines()[-15:])
            return {
                "file": test_rel,
                "mutation": mut_name,
                "baseline_ok": True,
                "caught": is_assert_fail,
                "exit_code": res.returncode,
                "tail": tail,
            }

        max_workers = max(1, min(8, os.cpu_count() or 1, len(mutations)))
        if max_workers == 1:
            return [_run_one(m) for m in mutations]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(_run_one, mutations))


def run_suite_script(label: str, cmd: List[str], cwd: Path) -> Dict[str, Any]:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=900, check=False)
    tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-20:])
    return {
        "suite": label,
        "caught": res.returncode == 0,
        "exit_code": res.returncode,
        "tail": tail,
    }


def _is_test_module_path(rel_path: str) -> bool:
    """Return True only for pytest test_*.py modules under tests/ (excluding conftest/helpers)."""
    norm = rel_path.replace("\\", "/")
    return norm.startswith("tests/") and Path(norm).name.startswith("test_") and norm.endswith(".py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "HEAD~1")
    ap.add_argument("--head-sha", default="HEAD")
    ap.add_argument("--run-all-anticheat", action="store_true")
    ap.add_argument(
        "--only-apple-cpu-manifest",
        action="store_true",
        help="Restrict mutation checks strictly to changed test files listed in ci/apple_cpu_unit_tests.json (for darwin runners).",
    )
    ap.add_argument("--out", default="artifacts/gate4_mutations.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    files = _changed_files(args.base_sha, args.head_sha)
    test_files = [f for f in files if _is_test_module_path(f)]
    apple_cpu_tests = load_apple_cpu_unit_tests()

    if args.only_apple_cpu_manifest:
        apple_changed = [f for f in test_files if f.replace("\\", "/") in apple_cpu_tests]
        mutation_results: list[dict[str, Any]] = []
        for tf in apple_changed:
            if is_gpu_marked_test_path(tf):
                mutation_results.append({
                    "file": tf,
                    "mutation": "gpu_marked_in_apple_cpu_manifest",
                    "baseline_ok": False,
                    "caught": False,
                    "skipped": False,
                    "reason": "GPU-marked test must not be listed in ci/apple_cpu_unit_tests.json",
                })
                continue
            changed = _changed_added_lines(args.base_sha, args.head_sha, tf)
            # Match gate1_apple_cpu_coverage (which loads tests/conftest.py for hermetic fixtures).
            mutation_results.extend(
                mutate_python_test(tf, changed_lines=changed or None, use_conftest=True)
            )
        overall_ok = all(r["caught"] for r in mutation_results)
        report = {
            "gate": "gate4_mutations_apple",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(time.monotonic() - t0, 3),
            "apple_cpu_only": True,
            "changed_proof_and_test_files": apple_changed,
            "deferred_gpu_tests": [],
            "deferred_apple_cpu_tests": [],
            "suites": [],
            "file_mutations": mutation_results,
            "overall_ok": overall_ok,
        }
        out_path = REPO_ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Gate 4 Apple CPU] overall_ok={overall_ok} changed={len(apple_changed)} "
            f"file_mutations={len(mutation_results)}"
        )
        for m in mutation_results:
            st = "SKIP" if m.get("skipped") else ("CAUGHT" if m["caught"] else "ESCAPED")
            print(f"  - {m['file']} [{m['mutation']}]: {st}")
        return 0 if overall_ok else 1

    lean_files = [f for f in files if f.startswith("formal/lean/") and f.endswith(".lean")]
    z3_files = [f for f in files if f.startswith("formal/z3/") and f.endswith(".smt2")]
    audit_touched = any(
        f in ("formal/audit_real_code.py",) or f.startswith("formal/silicon/") for f in files
    )

    suite_results: List[Dict[str, Any]] = []
    mutation_results = []

    # 1. Always run audit_real_code.py --anticheat if touched or requested
    if audit_touched or args.run_all_anticheat:
        suite_results.append(
            run_suite_script(
                "audit_real_code_anticheat",
                [sys.executable, "formal/audit_real_code.py", "--anticheat"],
                REPO_ROOT,
            )
        )

    # 2. Lean 4 anti-cheat suite + per-file mutations in isolated temp copy
    if lean_files or args.run_all_anticheat:
        if shutil.which("lake"):
            suite_results.append(
                run_suite_script(
                    "lean_verify_anticheat",
                    ["bash", "formal/lean/verify_anticheat.sh"],
                    REPO_ROOT,
                )
            )
            if lean_files:
                with tempfile.TemporaryDirectory(prefix="omlx_lean_mut_") as td:
                    tmp_lean = Path(td) / "lean"
                    shutil.copytree(REPO_ROOT / "formal/lean", tmp_lean)
                    for lf in lean_files:
                        p = tmp_lean / Path(lf).relative_to("formal/lean")
                        if p.is_file():
                            mutation_results.extend(mutate_lean_file(REPO_ROOT / lf, tmp_lean))
        else:
            suite_results.append({
                "suite": "lean_verify_anticheat",
                "caught": False,
                "skipped": False,
                "reason": "lake not installed on this host (fail-closed)",
            })

    # 3. Z3 anti-cheat suite
    if z3_files or args.run_all_anticheat:
        if shutil.which("z3"):
            suite_results.append(
                run_suite_script(
                    "z3_verify_anticheat",
                    ["bash", "formal/z3/verify_anticheat.sh"],
                    REPO_ROOT,
                )
            )
        else:
            suite_results.append({
                "suite": "z3_verify_anticheat",
                "caught": False,
                "skipped": False,
                "reason": "z3 not installed on this host (fail-closed)",
            })

    # 4. Per-file AST assertion-inversion check on every modified CPU test file
    deferred_gpu_tests: list[str] = []
    deferred_apple_cpu_tests: list[str] = []
    for tf in test_files:
        if is_gpu_marked_test_path(tf):
            deferred_gpu_tests.append(tf)
            continue
        if should_skip_apple_cpu_test_on_host(tf, apple_cpu_tests):
            deferred_apple_cpu_tests.append(tf)
            continue
        changed = _changed_added_lines(args.base_sha, args.head_sha, tf)
        mutation_results.extend(mutate_python_test(tf, changed_lines=changed or None))

    all_suites_ok = all(r["caught"] for r in suite_results)
    all_muts_ok = all(r["caught"] for r in mutation_results)
    overall_ok = all_suites_ok and all_muts_ok

    report = {
        "gate": "gate4_mutation_proof_check",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_s": round(time.monotonic() - t0, 3),
        "changed_proof_and_test_files": {
            "lean": lean_files,
            "z3": z3_files,
            "audit_or_silicon_touched": audit_touched,
            "tests": test_files,
        },
        "deferred_gpu_tests": deferred_gpu_tests,
        "deferred_apple_cpu_tests": deferred_apple_cpu_tests,
        "suites": suite_results,
        "file_mutations": mutation_results,
        "overall_ok": overall_ok,
    }
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Gate 4] overall_ok={overall_ok} suites={len(suite_results)} "
        f"file_mutations={len(mutation_results)} deferred_gpu_tests={len(deferred_gpu_tests)}"
    )
    for r in suite_results:
        st = "SKIP" if r.get("skipped") else ("PASS" if r["caught"] else "FAIL")
        print(f"  - suite {r['suite']}: {st}")
    for m in mutation_results:
        st = "SKIP" if m.get("skipped") else ("CAUGHT" if m["caught"] else "ESCAPED")
        print(f"  - {m['file']} [{m['mutation']}]: {st}")
    for gf in deferred_gpu_tests:
        print(f"  - {gf} [deferred_gpu_test]: DEFERRED_TO_SILICON_GATE")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
