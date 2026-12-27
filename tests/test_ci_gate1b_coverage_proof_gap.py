"""Pure-CPU unit tests for Gate 1b diff coverage, proof obligations, and Gate 6 wiring."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_ci_module(name: str) -> ModuleType:
    path = REPO_ROOT / "ci" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate1_unit_compile = _load_ci_module("gate1_unit_compile")
g1b = _load_ci_module("gate1b_coverage_proof_gap")
generate_merge_report = _load_ci_module("generate_merge_report")


GIT_BIN = shutil.which("git") or "/usr/bin/git"


def _init_git_repo(repo: Path) -> str:
    subprocess.run([GIT_BIN, "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run([GIT_BIN, "config", "user.email", "ci@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run([GIT_BIN, "config", "user.name", "CI"], cwd=repo, check=True, capture_output=True)
    (repo / "ci").mkdir(parents=True, exist_ok=True)
    for fname in ("coverage_thresholds.json", "proof_obligation_map.json"):
        (repo / "ci" / fname).write_text((REPO_ROOT / "ci" / fname).read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "ci/proof_waivers.json").write_text(json.dumps({"schema_version": 1, "waivers": []}), encoding="utf-8")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    subprocess.run([GIT_BIN, "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run([GIT_BIN, "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    return subprocess.run([GIT_BIN, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit_all(repo: Path, msg: str) -> str:
    subprocess.run([GIT_BIN, "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run([GIT_BIN, "commit", "-m", msg], cwd=repo, check=True, capture_output=True)
    return subprocess.run([GIT_BIN, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _write_cobertura(path: Path, source_dir: Path, filename: str, lines_xml: str) -> None:
    path.write_text(
        f'<?xml version="1.0" ?>\n'
        f'<coverage version="7.0">\n'
        f'  <sources><source>{source_dir}</source></sources>\n'
        f'  <packages><package name="."><classes>\n'
        f'    <class name="{filename}" filename="{filename}">\n'
        f'      <lines>\n{lines_xml}\n      </lines>\n'
        f'    </class>\n'
        f'  </classes></package></packages>\n'
        f'</coverage>\n',
        encoding="utf-8",
    )


def test_glob_matching_and_diff_parsers() -> None:
    assert g1b.match_glob_pattern("omlx/native/deepseek_v41_metal41/statepool/a.mm", "omlx/native/deepseek_v41_metal41/statepool/**") is True
    assert g1b.match_glob_pattern("omlx/native/deepseek_v41_metal41/shaders/p2_foo.metal", "**/p2_*.metal") is True
    assert g1b.match_glob_pattern("ci/gate1b_coverage_proof_gap.py", "ci/gate*.py") is True
    assert g1b.match_glob_pattern("ci/a.py", "ci/?.py") is True
    assert g1b.match_glob_pattern("ci/ab.py", "ci/?.py") is False

    sample_diff = (
        "diff --git a/deleted.py b/deleted.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-x = 1\n"
        "diff --git a/omlx/mod.py b/omlx/mod.py\n"
        "+++ b/omlx/mod.py\n"
        "@@ -5,0 +6,2 @@\n"
        "+a = 1\n"
        "+b = 2\n"
        "@@ -10,1 +12,0 @@\n"
    )
    assert g1b.parse_diff_added_lines(sample_diff) == {"omlx/mod.py": {6, 7}}
    assert g1b.parse_diff_added_content(sample_diff)["omlx/mod.py"] == [(6, "a = 1"), (7, "b = 2")]

    # Added lines starting with ++ or ++  inside a hunk must not be dropped as +++ headers
    plus_diff = (
        "diff --git a/omlx/native/a.cpp b/omlx/native/a.cpp\n"
        "+++ b/omlx/native/a.cpp\n"
        "@@ -1,0 +1,3 @@\n"
        "++i;\n"
        "++ x;\n"
        "+return i;\n"
        "diff --git a/omlx/b.py b/omlx/b.py\n"
        "+++ b/omlx/b.py\n"
        "@@ -1,1 +1,2 @@\n"
        " context_line\n"
        "+added_after_ctx = 1\n"
    )
    assert g1b.parse_diff_added_content(plus_diff)["omlx/native/a.cpp"] == [(1, "+i;"), (2, "+ x;"), (3, "return i;")]
    assert g1b.parse_diff_added_lines(plus_diff)["omlx/native/a.cpp"] == {1, 2, 3}
    assert g1b.parse_diff_added_content(plus_diff)["omlx/b.py"] == [(2, "added_after_ctx = 1")]

    # _posix_rel preserves dotfiles, strips repeated ./, and rejects .. traversal
    assert g1b._posix_rel("././a/b.py") == "a/b.py"
    assert g1b._posix_rel(".env") == ".env"
    assert g1b._posix_rel(".unbounded-pillars/x") == ".unbounded-pillars/x"
    assert g1b._posix_rel("a/b..c.py") == "a/b..c.py"
    for bad_rel in ("../secret.py", "a/../b.py"):
        try:
            g1b._posix_rel(bad_rel)
            raise AssertionError(f"Expected ValueError for {bad_rel}")
        except ValueError as exc:
            assert ".." in str(exc)


def test_cobertura_parser_and_malformed_xml(tmp_path: Path) -> None:
    src = tmp_path / "omlx"
    src.mkdir()
    py = src / "sample.py"
    py.write_text("x = 1\ny = 2\n", encoding="utf-8")
    cov = tmp_path / "cov.xml"
    _write_cobertura(
        cov,
        src,
        "sample.py",
        '        <line number="1" hits="2" branch="true" condition-coverage="50% (1/2)"/>\n'
        '        <line number="1" hits="1" branch="true" condition-coverage="100% (2/2)"/>\n'
        '        <line number="2" hits="0"/>',
    )
    cov_text = cov.read_text(encoding="utf-8").replace("</classes>", '<class name="empty" filename=""><lines/></class></classes>')
    cov.write_text(cov_text, encoding="utf-8")
    parsed = g1b.parse_cobertura_xml(cov, tmp_path)
    assert parsed["omlx/sample.py"][1] == {"hits": 2, "branches_cov": 2, "branches_total": 2}
    assert parsed["omlx/sample.py"][2] == {"hits": 0, "branches_cov": 0, "branches_total": 0}

    abs_cov = tmp_path / "abs_cov.xml"
    _write_cobertura(abs_cov, src, str(py.resolve()), '        <line number="1" hits="1"/>')
    assert g1b.parse_cobertura_xml(abs_cov, tmp_path)["omlx/sample.py"][1]["hits"] == 1

    ext_cov = tmp_path / "ext_cov.xml"
    _write_cobertura(ext_cov, Path("/nonexistent"), "foo.py", '        <line number="1" hits="1"/>')
    assert "foo.py" in g1b.parse_cobertura_xml(ext_cov, tmp_path)

    repo = tmp_path / "malformed_repo"
    repo.mkdir()
    base = _init_git_repo(repo)
    (repo / "omlx").mkdir()
    (repo / "omlx/sample.py").write_text("x = 1\n", encoding="utf-8")
    head = _commit_all(repo, "add sample")
    bad_xml = repo / "bad.xml"
    bad_xml.write_text("<not valid", encoding="utf-8")
    rep_bad = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=repo, cov_xml=bad_xml)
    assert rep_bad["overall_ok"] is False
    assert any("invalid Cobertura XML" in f for f in rep_bad["failures"])


def test_python_diff_coverage_stale_xml_and_thresholds(tmp_path: Path) -> None:
    base = _init_git_repo(tmp_path)
    mod_dir = tmp_path / "omlx"
    mod_dir.mkdir()
    mod_file = mod_dir / "calc.py"
    mod_file.write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import os\n"
        "def calc(x):\n"
        "    # interior comment\n"
        "    if x > 0:\n"
        "        return 1\n"
        "    if x == 0:\n"
        "        return 0\n"
        "    return -1\n",
        encoding="utf-8",
    )
    head = _commit_all(tmp_path, "add calc")

    # Missing coverage XML fails closed
    rep_no_xml = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=tmp_path, cov_xml=tmp_path / "missing.xml")
    assert rep_no_xml["overall_ok"] is False
    assert any("coverage XML missing" in f for f in rep_no_xml["failures"])

    # Stale coverage XML missing executable line 11 fails closed
    cov_stale = tmp_path / "stale.xml"
    _write_cobertura(
        cov_stale,
        mod_dir,
        "calc.py",
        "\n".join([
            '        <line number="2" hits="1"/>',
            '        <line number="5" hits="1"/>',
            '        <line number="7" hits="1" branch="true" condition-coverage="100% (2/2)"/>',
            '        <line number="8" hits="1"/>',
            '        <line number="9" hits="1" branch="true" condition-coverage="100% (2/2)"/>',
            '        <line number="10" hits="1"/>',
        ]),
    )
    rep_stale = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=tmp_path, cov_xml=cov_stale)
    assert rep_stale["overall_ok"] is False
    assert any("stale coverage XML missing executable line(s): [11]" in f for f in rep_stale["failures"])

    # Low line coverage (<85%) rejects
    cov_low_line = tmp_path / "low_line.xml"
    _write_cobertura(
        cov_low_line,
        mod_dir,
        "calc.py",
        "\n".join([
            '        <line number="2" hits="1"/>',
            '        <line number="5" hits="1"/>',
            '        <line number="7" hits="1" branch="true" condition-coverage="100% (2/2)"/>',
            '        <line number="8" hits="0"/>',
            '        <line number="9" hits="0"/>',
            '        <line number="10" hits="0"/>',
            '        <line number="11" hits="0"/>',
        ]),
    )
    rep_low_line = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=tmp_path, cov_xml=cov_low_line)
    assert rep_low_line["overall_ok"] is False
    assert any("diff line coverage 42.86% < 85.00%" in f for f in rep_low_line["failures"])

    # Low branch coverage (<75%) rejects
    cov_low_br = tmp_path / "low_br.xml"
    _write_cobertura(
        cov_low_br,
        mod_dir,
        "calc.py",
        "\n".join([
            '        <line number="2" hits="1"/>',
            '        <line number="5" hits="1"/>',
            '        <line number="7" hits="1" branch="true" condition-coverage="50% (1/2)"/>',
            '        <line number="8" hits="1"/>',
            '        <line number="9" hits="1" branch="true" condition-coverage="50% (1/2)"/>',
            '        <line number="10" hits="1"/>',
            '        <line number="11" hits="1"/>',
        ]),
    )
    rep_low_br = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=tmp_path, cov_xml=cov_low_br)
    assert rep_low_br["overall_ok"] is False
    assert any("diff branch coverage 50.00% < 75.00%" in f for f in rep_low_br["failures"])

    # Full line+branch coverage passes and interior comment (line 6) does not cause stale-XML false positive
    cov_ok = tmp_path / "ok.xml"
    _write_cobertura(
        cov_ok,
        mod_dir,
        "calc.py",
        "\n".join([
            '        <line number="2" hits="1"/>',
            '        <line number="5" hits="1"/>',
            '        <line number="7" hits="1" branch="true" condition-coverage="100% (2/2)"/>',
            '        <line number="8" hits="1"/>',
            '        <line number="9" hits="1" branch="true" condition-coverage="100% (2/2)"/>',
            '        <line number="10" hits="1"/>',
            '        <line number="11" hits="1"/>',
        ]),
    )
    rep_ok = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=tmp_path, cov_xml=cov_ok)
    assert rep_ok["overall_ok"] is True
    assert rep_ok["python_diff_coverage"]["standard_line_pct"] == 100.0
    assert rep_ok["python_diff_coverage"]["standard_branch_pct"] == 100.0

    # Comment-only edit inside an existing covered file returns n/a_non_executable
    mod_file.write_text(mod_file.read_text(encoding="utf-8") + "# trailing comment\n", encoding="utf-8")
    cmt_head = _commit_all(tmp_path, "comment edit")
    rep_cmt = g1b.evaluate_diff(base_sha=head, head_sha=cmt_head, repo_root=tmp_path, cov_xml=cov_ok)
    assert rep_cmt["overall_ok"] is True
    assert rep_cmt["python_diff_coverage"]["status"] == "n/a_non_executable"

    # Missing file on disk inside changed_lines is skipped cleanly
    res_miss_file = g1b.evaluate_python_diff_coverage({"omlx/gone.py": {1}}, {}, json.loads((REPO_ROOT / "ci/coverage_thresholds.json").read_text(encoding="utf-8")), tmp_path)
    assert res_miss_file["ok"] is True


def test_ci_gate_100pct_threshold_and_non_executable_changes(tmp_path: Path) -> None:
    base = _init_git_repo(tmp_path)
    (tmp_path / "docs.md").write_text("just docs\n", encoding="utf-8")
    doc_head = _commit_all(tmp_path, "docs only")
    rep_docs = g1b.evaluate_diff(base_sha=base, head_sha=doc_head, repo_root=tmp_path, cov_xml=None)
    assert rep_docs["overall_ok"] is True
    assert rep_docs["mode"] == "n/a_non_executable"

    doc_py = tmp_path / "omlx/only_doc.py"
    doc_py.parent.mkdir(parents=True, exist_ok=True)
    doc_py.write_text('"""Module docstring only."""\n# comment\n', encoding="utf-8")
    doc_py_head = _commit_all(tmp_path, "doc py")
    rep_doc_py = g1b.evaluate_diff(base_sha=doc_head, head_sha=doc_py_head, repo_root=tmp_path, cov_xml=None)
    assert rep_doc_py["overall_ok"] is True
    assert rep_doc_py["python_diff_coverage"]["status"] == "n/a_non_executable"

    # CI gate script requires 100.0% line coverage
    gate_py = tmp_path / "ci/gate_demo.py"
    gate_py.write_text("".join(f"x{i} = {i}\n" for i in range(1, 11)), encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_ci_demo.py").write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    gate_head = _commit_all(tmp_path, "add gate demo")
    cov_90 = tmp_path / "gate_cov_90.xml"
    _write_cobertura(cov_90, tmp_path / "ci", "gate_demo.py", "\n".join(f'        <line number="{i}" hits="{1 if i <= 9 else 0}"/>' for i in range(1, 11)))
    rep_90 = g1b.evaluate_diff(base_sha=doc_py_head, head_sha=gate_head, repo_root=tmp_path, cov_xml=cov_90)
    assert rep_90["overall_ok"] is False
    assert any("diff line coverage 90.00% < 100.00%" in f for f in rep_90["failures"])

    cov_100 = tmp_path / "gate_cov_100.xml"
    _write_cobertura(cov_100, tmp_path / "ci", "gate_demo.py", "\n".join(f'        <line number="{i}" hits="1"/>' for i in range(1, 11)))
    rep_100 = g1b.evaluate_diff(base_sha=doc_py_head, head_sha=gate_head, repo_root=tmp_path, cov_xml=cov_100)
    assert rep_100["overall_ok"] is True
    assert rep_100["python_diff_coverage"]["ci_gate_line_pct"] == 100.0


def test_comment_stripping_metal_zero_spill_and_enclosing_cpp_symbol(tmp_path: Path) -> None:
    assert "hidden" not in g1b.strip_source_comments('x = "kept"  # hidden\n', ".py")
    assert "kept" in g1b.strip_source_comments('x = "kept"  # hidden\n', ".py")
    assert "cmt" not in g1b.strip_source_comments('x = "unclosed # cmt\n', ".py")
    assert "cmt" not in g1b.strip_source_comments('x = "str" /* cmt */ // cmt2\n', ".cpp")
    assert "cmt" not in g1b.strip_source_comments("a = 1 -- cmt\n/- block -/", ".lean")
    assert "cmt" not in g1b.strip_source_comments("(assert true) ; cmt\n", ".smt2")
    assert "cmt" not in g1b.strip_source_comments("echo ok # cmt\n", ".sh")
    assert g1b._match_cpp_symbol("#include <vector>") is None
    assert g1b.extract_modified_cpp_symbols({"omlx/native/gone.mm": {1}}, {}, tmp_path) == []
    assert g1b.extract_modified_metal_kernels({"omlx/native/gone.metal": {1}}, {}, tmp_path) == []

    # Enclosing existing Metal kernel body edit (no kernel void line in added_content)
    sh_existing = tmp_path / "omlx/native/existing.metal"
    sh_existing.parent.mkdir(parents=True, exist_ok=True)
    sh_existing.write_text("kernel void existing_k(device float* out [[buffer(0)]]) {\n    out[0] = 2.0f;\n}\n", encoding="utf-8")
    assert g1b.extract_modified_metal_kernels({"omlx/native/existing.metal": {2}}, {}, tmp_path) == [{"file": "omlx/native/existing.metal", "kernel": "existing_k"}]
    assert g1b._collect_search_corpus(tmp_path, ("does_not_exist_dir",)) == ""

    _init_git_repo(tmp_path)
    for pf in (
        "formal/lean/V41Formal/StatePoolBounds.lean",
        "formal/lean/V41Formal/ResidencyAndMemoryBudget.lean",
        "formal/tla/V41EngineSafety.tla",
        "formal/audit_real_code.py",
    ):
        fp = tmp_path / pf
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("# proof\n" if pf.endswith(".py") else "-- proof\n", encoding="utf-8")
    rt = tmp_path / "omlx/native/deepseek_v41_metal41/runtime/demo.mm"
    rt.parent.mkdir(parents=True, exist_ok=True)
    rt.write_text("int v41_existing_fn(int x) {\n    return x + 1;\n}\n", encoding="utf-8")
    base = _commit_all(tmp_path, "seed proofs and existing fn")

    sh = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p2_demo.metal"
    sh.parent.mkdir(parents=True, exist_ok=True)
    sh.write_text("kernel void my_new_kernel(device float* out [[buffer(0)]]) {\n    out[0] = 1.0f;\n}\n", encoding="utf-8")
    # Modify body line inside existing C++ function AND add a brand-new public C++ function
    rt.write_text("int v41_existing_fn(int x) {\n    return x + 42;\n}\nint v41_brand_new_fn(int y) {\n    return y;\n}\n", encoding="utf-8")
    # Comment-only references must NOT satisfy mapping
    (tmp_path / "formal/silicon").mkdir(parents=True, exist_ok=True)
    (tmp_path / "formal/silicon/parity_p2.py").write_text("# my_new_kernel\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_other.py").write_text("# v41_existing_fn\n", encoding="utf-8")
    mid = _commit_all(tmp_path, "modify kernel and existing fn body with comment-only refs")

    # Missing --gate1-native-json fails closed for .metal changes
    rep_no_native = g1b.evaluate_diff(base_sha=base, head_sha=mid, repo_root=tmp_path)
    assert rep_no_native["overall_ok"] is False
    assert any("gate1 native JSON required" in f for f in rep_no_native["failures"])
    assert any("my_new_kernel" in f for f in rep_no_native["failures"])
    assert any("v41_existing_fn" in f for f in rep_no_native["failures"])

    # Missing metal41_zero_spill fails closed
    native_no_spill = tmp_path / "native_no_spill.json"
    native_no_spill.write_text(json.dumps({"overall_ok": True, "metal41_werror": {"ok": True, "skipped": False}}), encoding="utf-8")
    rep_spill = g1b.evaluate_diff(base_sha=base, head_sha=mid, repo_root=tmp_path, gate1_native_json=native_no_spill)
    assert rep_spill["overall_ok"] is False
    assert any("metal41_zero_spill did not pass" in f for f in rep_spill["failures"])

    # Missing llvm-cov JSON or 0 instrumented lines fails closed
    rep_no_llvm = g1b.evaluate_diff(base_sha=base, head_sha=mid, repo_root=tmp_path, llvm_cov_json=tmp_path / "missing_llvm.json")
    assert any("llvm-cov JSON missing" in f for f in rep_no_llvm["failures"])

    llvm_empty = tmp_path / "llvm_empty.json"
    llvm_empty.write_text(json.dumps({"data": [{"files": []}]}), encoding="utf-8")
    rep_empty_llvm = g1b.evaluate_diff(base_sha=base, head_sha=mid, repo_root=tmp_path, llvm_cov_json=llvm_empty)
    assert any("0 instrumented changed lines" in f for f in rep_empty_llvm["failures"])

    # Add real code refs, valid native JSON (werror + zero_spill), llvm-cov, and proof update
    (tmp_path / "formal/silicon/parity_p2.py").write_text("KERNEL = 'my_new_kernel'\n", encoding="utf-8")
    (tmp_path / "tests/test_rt.py").write_text("SYM = ('v41_existing_fn', 'v41_brand_new_fn')\n", encoding="utf-8")
    (tmp_path / "formal/audit_real_code.py").write_text("# updated\n", encoding="utf-8")
    native_ok = tmp_path / "native_ok.json"
    native_ok.write_text(json.dumps({"overall_ok": True, "metal41_werror": {"ok": True, "skipped": False}, "metal41_zero_spill": {"ok": True, "skipped": False}}), encoding="utf-8")
    llvm_low = tmp_path / "llvm_low.json"
    llvm_low.write_text(json.dumps({"data": [{"files": [{"filename": str(rt.resolve()), "segments": [[2, 1, 0, True], [3, 1, 0, False]]}]}]}), encoding="utf-8")
    head_ok = _commit_all(tmp_path, "add real refs")
    py_cov_ok = tmp_path / "py_cov_ok.xml"
    _write_cobertura(py_cov_ok, tmp_path / "formal/silicon", "parity_p2.py", '        <line number="1" hits="1"/>')

    rep_llvm_low = g1b.evaluate_diff(base_sha=base, head_sha=head_ok, repo_root=tmp_path, cov_xml=py_cov_ok, gate1_native_json=native_ok, llvm_cov_json=llvm_low)
    assert rep_llvm_low["overall_ok"] is False
    assert any("cpp/objcxx diff line coverage 0.00% < 75.00%" in f for f in rep_llvm_low["failures"])

    llvm_ok = tmp_path / "llvm_ok.json"
    llvm_ok.write_text(json.dumps({"data": [{"files": [{"filename": str(rt.resolve()), "segments": [[2, 1, 3, True], [3, 1, 0, False]]}]}]}), encoding="utf-8")
    rep_ok = g1b.evaluate_diff(base_sha=base, head_sha=head_ok, repo_root=tmp_path, cov_xml=py_cov_ok, gate1_native_json=native_ok, llvm_cov_json=llvm_ok)
    assert rep_ok["overall_ok"] is True
    assert rep_ok["cpp_objcxx"]["llvm_cov_line_pct"] == 100.0


def test_js_swift_waivers_deleted_proof_and_cli_error(monkeypatch, tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    for pf in (
        "formal/lean/V41Formal/ResidencyAndMemoryBudget.lean",
        "formal/tla/V41EngineSafety.tla",
        "formal/audit_real_code.py",
    ):
        fp = tmp_path / pf
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("# proof\n" if pf.endswith(".py") else "-- proof\n", encoding="utf-8")
    base = _commit_all(tmp_path, "seed proofs")

    # Deleting a required proof file fails closed via --diff-filter=ACDMR
    (tmp_path / "formal/tla/V41EngineSafety.tla").unlink()
    del_head = _commit_all(tmp_path, "delete tla proof")
    rep_del = g1b.evaluate_diff(base_sha=base, head_sha=del_head, repo_root=tmp_path)
    assert rep_del["overall_ok"] is False
    assert any("required proof/verifier file missing on disk: formal/tla/V41EngineSafety.tla" in f for f in rep_del["failures"])

    # Restore TLA file and test JS/Swift + waivers
    (tmp_path / "formal/tla/V41EngineSafety.tla").write_text("-- restored\n", encoding="utf-8")
    js = tmp_path / "apps/omlx-web/app.js"
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text("export function f() {\n  return 1;\n}\n", encoding="utf-8")
    sw = tmp_path / "apps/omlx-mac/View.swift"
    sw.parent.mkdir(parents=True, exist_ok=True)
    sw.write_text("func g() -> Int {\n  return 2\n}\n", encoding="utf-8")
    js_head = _commit_all(tmp_path, "add js and swift")
    rep_js_miss = g1b.evaluate_diff(base_sha=del_head, head_sha=js_head, repo_root=tmp_path)
    assert any("js: modified files present" in f for f in rep_js_miss["failures"])
    assert any("swift: modified files present" in f for f in rep_js_miss["failures"])

    lcov = tmp_path / "js.info"
    lcov.write_text(f"SF:{js.resolve()}\nDA:1,1\nDA:2,1\nDA:3,1\nend_of_record\n", encoding="utf-8")
    sw_low = tmp_path / "sw_low.json"
    sw_low.write_text(json.dumps({"apps/omlx-mac/View.swift": {"1": 1, "2": 0, "3": 0}}), encoding="utf-8")
    assert g1b.evaluate_diff(base_sha=del_head, head_sha=js_head, repo_root=tmp_path, js_cov=lcov, swift_cov=sw_low)["overall_ok"] is False

    sw_empty = tmp_path / "sw_empty.json"
    sw_empty.write_text(json.dumps({}), encoding="utf-8")
    rep_sw_empty = g1b.evaluate_diff(base_sha=del_head, head_sha=js_head, repo_root=tmp_path, js_cov=lcov, swift_cov=sw_empty)
    assert any("0 instrumented changed lines" in f for f in rep_sw_empty["failures"])

    sw_ok = tmp_path / "sw_ok.json"
    sw_ok.write_text(json.dumps({"apps/omlx-mac/View.swift": {"1": 1, "2": 1, "3": 1}}), encoding="utf-8")
    assert g1b.evaluate_diff(base_sha=del_head, head_sha=js_head, repo_root=tmp_path, js_cov=lcov, swift_cov=sw_ok)["overall_ok"] is True

    # Waivers validation: missing file, bad schema, expired/malformed, and valid
    now = dt.datetime(2026, 12, 22, 20, 0, 0, tzinfo=dt.timezone.utc)
    _, errs_miss = g1b.load_and_validate_waivers(tmp_path / "no_waivers.json", now_utc=now)
    assert any("missing proof waivers file" in e for e in errs_miss)
    wv_schema = tmp_path / "wv_schema.json"
    wv_schema.write_text(json.dumps({"schema_version": 2, "waivers": []}), encoding="utf-8")
    _, errs_schema = g1b.load_and_validate_waivers(wv_schema, now_utc=now)
    assert any("schema_version=1" in e for e in errs_schema)

    wv_bad = tmp_path / "wv_bad.json"
    wv_bad.write_text(json.dumps({"schema_version": 1, "waivers": ["bad", {"path": "a"}, {"path": "a", "obligation_id": "x", "justification": "j", "expires_utc": "2027-01-01T00:00:00"}, {"path": "a", "obligation_id": "x", "justification": "j", "expires_utc": "2026-01-01T00:00:00Z"}]}), encoding="utf-8")
    _, errs_bad = g1b.load_and_validate_waivers(wv_bad, now_utc=now)
    assert len(errs_bad) == 4

    wv_ok = tmp_path / "wv_ok.json"
    wv_ok.write_text(json.dumps({"schema_version": 1, "waivers": [{"path": "omlx/**", "obligation_id": "runtime_and_abi", "justification": "ok", "expires_utc": "2027-01-15T00:00:00Z"}]}), encoding="utf-8")
    valid_w, errs_ok = g1b.load_and_validate_waivers(wv_ok, now_utc=now)
    assert len(valid_w) == 1 and errs_ok == []

    # Obligation map edge cases: missing, empty, required glob matches zero files
    assert g1b.evaluate_proof_obligations(["ci/gate1b.py"], tmp_path / "no_omap.json", wv_ok, tmp_path)["ok"] is False
    empty_omap = tmp_path / "empty_omap.json"
    empty_omap.write_text(json.dumps({"schema_version": 1, "obligations": []}), encoding="utf-8")
    assert g1b.evaluate_proof_obligations(["ci/gate1b.py"], empty_omap, wv_ok, tmp_path)["ok"] is False
    rep_glob_miss = g1b.evaluate_proof_obligations(["ci/gate_x.py"], tmp_path / "ci/proof_obligation_map.json", wv_ok, tmp_path)
    assert any("matches zero files" in f for f in rep_glob_miss["failures"])

    # CLI error path (bad JSON config) and __main__ entrypoint on invalid git SHA
    monkeypatch.setattr(g1b, "REPO_ROOT", tmp_path)
    bad_th = tmp_path / "bad_th.json"
    bad_th.write_text("{invalid", encoding="utf-8")
    rc_err = g1b.main(["--base-sha", base, "--head-sha", js_head, "--thresholds", str(bad_th), "--out", "artifacts/err.json", "--out-md", "artifacts/err.md"])
    assert rc_err == 1
    err_json = json.loads((tmp_path / "artifacts/err.json").read_text(encoding="utf-8"))
    assert err_json["overall_ok"] is False
    assert err_json["mode"] == "error"
    assert "### Failures" in (tmp_path / "artifacts/err.md").read_text(encoding="utf-8")

    # Exercise __main__ guard directly (also covers _run_git error branch)
    monkeypatch.setattr(sys, "argv", [
        str(REPO_ROOT / "ci/gate1b_coverage_proof_gap.py"),
        "--base-sha", "deadbeef_missing",
        "--head-sha", "HEAD",
        "--out", str(tmp_path / "main_err.json"),
        "--out-md", str(tmp_path / "main_err.md"),
    ])
    try:
        runpy.run_path(str(REPO_ROOT / "ci/gate1b_coverage_proof_gap.py"), run_name="__main__")
        raise AssertionError("Expected SystemExit")
    except SystemExit as exc:
        assert exc.code == 1
    assert json.loads((tmp_path / "main_err.json").read_text(encoding="utf-8"))["overall_ok"] is False


def test_real_repo_obligation_map_and_waivers_valid() -> None:
    omap = json.loads((REPO_ROOT / "ci/proof_obligation_map.json").read_text(encoding="utf-8"))
    for ob in omap["obligations"]:
        for rf in ob.get("required_existing_files", []):
            assert (REPO_ROOT / rf).is_file(), f"Missing proof file for {ob['id']}: {rf}"
        for rg in ob.get("required_existing_globs", []):
            assert list(REPO_ROOT.glob(rg)), f"Glob matches zero files for {ob['id']}: {rg}"
    waivers, errs = g1b.load_and_validate_waivers(REPO_ROOT / "ci/proof_waivers.json")
    assert waivers == []
    assert errs == []


def test_gate1_wiring_zero_spill_and_gate6_cross_check(monkeypatch, tmp_path: Path) -> None:
    # 1. check_metal41_zero_spill: missing verifier, skip when absent, pass/fail execution
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", tmp_path)
    assert gate1_unit_compile.check_metal41_zero_spill(require_metal=True)["ok"] is False
    checker = tmp_path / "formal/silicon/check_applegpu_nt.py"
    checker.parent.mkdir(parents=True)
    checker.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(gate1_unit_compile, "find_cryptex_metal_bin", lambda: None)
    assert gate1_unit_compile.check_metal41_zero_spill(require_metal=False)["skipped"] is True
    with monkeypatch.context() as m:
        m.setattr(gate1_unit_compile.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "ok", ""))
        assert gate1_unit_compile.check_metal41_zero_spill(require_metal=True)["ok"] is True

    # 2. _resolve_cov_targets: no-base, top-level module stem, subpkg, ci, git failure raises
    assert gate1_unit_compile._resolve_cov_targets(None) == ["ci"]
    fake_repo = tmp_path / "r1"
    fake_repo.mkdir()
    base = _init_git_repo(fake_repo)
    (fake_repo / "omlx/sub").mkdir(parents=True)
    (fake_repo / "omlx/sub/mod.py").write_text("x = 1\n", encoding="utf-8")
    (fake_repo / "ci/helper.py").write_text("VAL = 1\n", encoding="utf-8")
    (fake_repo / "top_mod.py").write_text("TOP = 1\n", encoding="utf-8")
    (fake_repo / "NOTES.txt").write_text("non-py\n", encoding="utf-8")
    _commit_all(fake_repo, "add mods")
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", fake_repo)
    tgts = gate1_unit_compile._resolve_cov_targets(base)
    assert "omlx/sub" in tgts and "ci" in tgts and "top_mod" in tgts

    # Overlapping descendant directories are pruned when their ancestor is present
    # (prevents ambiguous bare "__init__.py" entries across multiple Cobertura <source> roots).
    (fake_repo / "omlx/top.py").write_text("Z = 1\n", encoding="utf-8")
    (fake_repo / "omlx_extra").mkdir(parents=True)
    (fake_repo / "omlx_extra/mod.py").write_text("E = 1\n", encoding="utf-8")
    _commit_all(fake_repo, "add omlx top and sibling")
    tgts_pruned = gate1_unit_compile._resolve_cov_targets(base)
    assert "omlx" in tgts_pruned
    assert "omlx/sub" not in tgts_pruned
    assert "omlx_extra" in tgts_pruned

    # Verify gate1_unit_compile.main() records metal41_zero_spill
    with monkeypatch.context() as m:
        m.delenv("CI_MERGE_REQUEST_DIFF_BASE_SHA", raising=False)
        m.setattr(
            sys,
            "argv",
            ["gate1_unit_compile.py", "--base-sha", base, "--skip-metal", "--skip-pytest", "--out", "artifacts/g1.json"],
        )
        assert gate1_unit_compile.main() == 0
    g1_out = json.loads((fake_repo / "artifacts/g1.json").read_text(encoding="utf-8"))
    assert g1_out["metal41_zero_spill"]["skipped"] is True
    try:
        gate1_unit_compile._resolve_cov_targets("deadbeef_missing")
        raise AssertionError("Expected RuntimeError on failed git diff")
    except RuntimeError as exc:
        assert "git diff failed" in str(exc)

    # 3. _resolve_pytest_python covers -m, sibling python (deterministic on Linux where /usr/bin/python is absent), shebang script, and fallback
    monkeypatch.undo()
    assert gate1_unit_compile._resolve_pytest_python([sys.executable, "-m", "pytest"]) == sys.executable
    assert Path(gate1_unit_compile._resolve_pytest_python([str(Path(sys.executable).with_name("pytest"))])).is_file()
    venv_bin = tmp_path / "venv_bin"
    venv_bin.mkdir()
    (venv_bin / "python").write_text("", encoding="utf-8")
    (venv_bin / "pytest").write_text("", encoding="utf-8")
    assert gate1_unit_compile._resolve_pytest_python([str(venv_bin / "pytest")]) == str(venv_bin / "python")
    fake_bin = tmp_path / "fake_pytest"
    fake_bin.write_text(f"#!{sys.executable}\nprint('hi')\n", encoding="utf-8")
    assert gate1_unit_compile._resolve_pytest_python([str(fake_bin)]) == sys.executable
    fake_no_sb = tmp_path / "fake_no_sb"
    fake_no_sb.write_text("print('hi')\n", encoding="utf-8")
    assert Path(gate1_unit_compile._resolve_pytest_python([str(fake_no_sb)])).is_file()
    assert gate1_unit_compile._pytest_supports_cov([sys.executable, "-m", "pytest"]) is True

    # 4. check_cpu_unit_tests: missing pytest-cov, git diff error, stale XML unlink, real XML output
    monkeypatch.setattr(gate1_unit_compile, "_pytest_supports_cov", lambda _cmd: False)
    assert gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml="artifacts/cov.xml")["ok"] is False

    monkeypatch.setattr(gate1_unit_compile, "_pytest_supports_cov", lambda _cmd: True)
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", fake_repo)
    res_git_err = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml=str(fake_repo / "c.xml"), base_sha="deadbeef_missing")
    assert res_git_err["ok"] is False
    assert "git diff failed" in res_git_err["errors"][0]

    stale_xml = fake_repo / "stale_cov.xml"
    stale_xml.write_text("<stale/>", encoding="utf-8")
    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "", ""))
    res_stale = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml=str(stale_xml), base_sha=None)
    assert res_stale["ok"] is False
    assert stale_xml.exists() is False
    # Out-of-repo and directory --cov-xml paths must be rejected fail-closed
    outside_cov = tmp_path / "outside_cov.xml"
    res_outside = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml=str(outside_cov), base_sha=None)
    assert res_outside["ok"] is False and "escapes repository root" in res_outside["errors"][0]
    cov_dir = fake_repo / "cov_dir"
    cov_dir.mkdir()
    res_dir = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml=str(cov_dir), base_sha=None)
    assert res_dir["ok"] is False and "is a directory" in res_dir["errors"][0]
    monkeypatch.setattr(gate1_unit_compile, "load_cpu_unit_tests", lambda: (["tests/test_config.py"], []))
    res_rel_manifest = gate1_unit_compile.check_cpu_unit_tests([], require_pytest=True, cov_xml="artifacts/rel_cov.xml", base_sha=None)
    assert res_rel_manifest["ok"] is False
    assert res_rel_manifest["mode"] == "pure_cpu_manifest"
    monkeypatch.undo()

    real_root = gate1_unit_compile.REPO_ROOT
    artifacts_dir = real_root / "artifacts"
    artifacts_existed = artifacts_dir.exists()
    real_cov_dir = artifacts_dir / f"_test_gate1_real_cov_{os.getpid()}"
    real_cov = real_cov_dir / "cov.xml"
    try:
        res_real = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, noconftest=True, cov_xml=str(real_cov), base_sha=None)
        assert res_real["ok"] is True, res_real
        assert real_cov.is_file() is True
        parsed_real = g1b.parse_cobertura_xml(real_cov, real_root)
        assert isinstance(parsed_real, dict) and len(parsed_real) > 0
        assert any(any(v["hits"] >= 0 for v in lines.values()) for lines in parsed_real.values())
    finally:
        if real_cov_dir.exists():
            shutil.rmtree(real_cov_dir)
        if not artifacts_existed and artifacts_dir.is_dir() and not any(artifacts_dir.iterdir()):
            artifacts_dir.rmdir()

    # 5. Gate 6 cross-checks g1b_cov mode, failures list, all 6 sections, and metal41_zero_spill
    g0_gl_ok = {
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
    g1 = {"overall_ok": True, "weight_free_guard": {"ok": True}, "py_compile": {"ok": True, "files_compiled": 1}, "cpp20_werror": {"ok": True, "skipped": True}, "pytest_cpu": {"ok": True, "skipped": False}}
    g1_native = {"overall_ok": True, "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 1, "cpp_files_checked": 1, "mm_files_checked": 0}, "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 1, "shaders_total": 1}, "metal41_zero_spill": {"ok": True, "skipped": False}, "build_ext": {"ok": True, "skipped": False}}
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["ci"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5 = {"overall_ok": True, "total_online_cores": 32, "estimated_speedup_vs_mac_studio_only": 1.0, "online_nodes": []}
    g1b_valid = {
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
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=None) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "mode": "error"}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "failures": ["mismatch"]}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "failures": "bad"}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "metal_kernels": None}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "metal_kernels": {"ok": True, "skipped": True, "status": "pass"}}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov={**g1b_valid, "proof_obligations": {"ok": True, "status": "fail"}}) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, {**g1_native, "metal41_zero_spill": {"ok": True, "skipped": True}}, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=g1b_valid) is False
    assert generate_merge_report._gates_1_to_5_ok(g1, g1_native, g2, g3, g4, g5, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1b_cov=g1b_valid) is True
    md_bad_fails = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov={**g1b_valid, "failures": "corrupt"}
    )
    assert "failures=n/a" in md_bad_fails
    assert "1c | Diff Coverage & Proof Obligations | `MISSING/FAIL`" in md_bad_fails


def _expect_value_error(fn: Callable[[], object], match: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert match in str(exc), f"Expected {match!r} in {str(exc)!r}"
        return
    raise AssertionError(f"Expected ValueError matching {match!r}")


def test_expat_parser_fail_closed(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "omlx"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")

    # 1. Valid Cobertura XML including empty class, branch aggregation, and declared encoding
    good = tmp_path / "good.xml"
    good.write_text(
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<!-- comment -->'
        f'<coverage><sources><source>{src}</source></sources>'
        f'<packages><package><classes>'
        f'<class filename="" />'
        f'<class filename="empty.py" />'
        f'<class filename="a.py"><lines>'
        f'<line number="1" hits="2" branch="true" condition-coverage="50% (1/2)"/>'
        f'<line number="1" hits="1" branch="true" condition-coverage="100% (2/4)"/>'
        f'<line number="1" hits="0" branch="true" condition-coverage="50% (1/2)"/>'
        f'</lines></class>'
        f'</classes></package></packages></coverage>',
        encoding="utf-8",
    )
    parsed = g1b.parse_cobertura_xml(good, tmp_path)
    assert parsed["omlx/a.py"][1] == {"hits": 2, "branches_cov": 2, "branches_total": 4}
    assert parsed["empty.py"] == {}

    latin1_xml = tmp_path / "latin1.xml"
    latin1_xml.write_bytes(
        (
            f'<?xml version="1.0" encoding="iso-8859-1"?>'
            f'<coverage><sources><source>{src}</source></sources>'
            f'<packages><package><classes>'
            f'<class filename="a.py"><lines><line number="1" hits="3"/></lines></class>'
            f'</classes></package></packages></coverage>'
        ).encode("iso-8859-1")
    )
    parsed_latin1 = g1b.parse_cobertura_xml(latin1_xml, tmp_path)
    assert parsed_latin1["omlx/a.py"][1]["hits"] == 3

    # 2. Reject malformed, empty, wrong root, DTD, external entity, XXE, and billion-laughs payloads
    for name, body in (
        ("malformed", "<coverage><unclosed>"),
        ("empty", ""),
        ("wrong_root", "<report/>"),
        ("dtd", '<!DOCTYPE coverage SYSTEM "http://evil"><coverage/>'),
        ("entity", '<!DOCTYPE coverage [<!ENTITY a "b">]><coverage/>'),
        (
            "xxe",
            '<!DOCTYPE coverage [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<coverage><sources><source>&xxe;</source></sources></coverage>',
        ),
        (
            "billion_laughs",
            '<!DOCTYPE coverage [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            '<coverage><sources><source>&lol2;</source></sources></coverage>',
        ),
        ("bad_encoding", '<?xml version="1.0" encoding="bogus-enc"?><coverage/>'),
    ):
        bad = tmp_path / f"{name}.xml"
        bad.write_text(body, encoding="utf-8")
        _expect_value_error(partial(g1b.parse_cobertura_xml, bad, tmp_path), "")

    # Cobertura numeric/branch/path validation
    bad_cases = (
        ("neg_num", '<class filename="a.py"><lines><line number="-1" hits="1"/></lines></class>', "non-negative"),
        ("neg_hits", '<class filename="a.py"><lines><line number="1" hits="-2"/></lines></class>', "non-negative"),
        ("zero_num", '<class filename="a.py"><lines><line number="0" hits="1"/></lines></class>', ">= 1"),
        ("bad_branch", '<class filename="a.py"><lines><line number="1" hits="1" branch="true"/></lines></class>', "condition-coverage"),
        ("bcov_gt_btot", '<class filename="a.py"><lines><line number="1" hits="1" branch="true" condition-coverage="200% (3/2)"/></lines></class>', "Invalid branch coverage"),
        ("traverse", '<class filename="../escape.py"><lines><line number="1" hits="1"/></lines></class>', ".."),
        ("abs_traverse", '<class filename="/tmp/../etc/passwd"><lines><line number="1" hits="1"/></lines></class>', ".."),
    )
    for name, cls_xml, expected in bad_cases:
        p = tmp_path / f"{name}.xml"
        p.write_text(f'<coverage><sources><source>{src}</source></sources>{cls_xml}</coverage>', encoding="utf-8")
        _expect_value_error(partial(g1b.parse_cobertura_xml, p, tmp_path), expected)

    # Empty filename rejection
    _expect_value_error(lambda: g1b._resolve_cobertura_path("  ", [], tmp_path), "empty")

    # Relative Cobertura source resolution and symlink escape guard
    rel_src_cov = tmp_path / "rel_src.xml"
    rel_src_cov.write_text(
        '<coverage><sources><source>omlx</source></sources>'
        '<class filename="a.py"><lines><line number="1" hits="1"/></lines></class></coverage>',
        encoding="utf-8",
    )
    assert g1b.parse_cobertura_xml(rel_src_cov, tmp_path)["omlx/a.py"][1]["hits"] == 1

    # External absolute paths outside repo_root are skipped cleanly (zero pollution) and fail closed when repo files are missing
    ext_repo = tmp_path / "ext_abs_repo"
    ext_repo.mkdir()
    ext_base = _init_git_repo(ext_repo)
    (ext_repo / "ci/gate1_unit_compile.py").write_text("X = 1\n", encoding="utf-8")
    (ext_repo / "omlx/sub").mkdir(parents=True)
    (ext_repo / "omlx/sub/mod.py").write_text("Y = 2\n", encoding="utf-8")
    ext_head = _commit_all(ext_repo, "add files for external/cross-runner cobertura tests")

    ext_only_xml = ext_repo / "ext_only.xml"
    ext_only_xml.write_text(
        '<coverage><sources><source>/var/lib/gitlab-runner/builds/abc/0/dsp41/omlx/ci</source></sources>'
        '<class filename="/tmp/pytest-of-gitlab-runner/pytest-2636/test_foo/repo/ci/helper_mod.py">'
        '<lines><line number="1" hits="1"/></lines></class>'
        '<class filename="/etc/passwd"><lines><line number="1" hits="1"/></lines></class></coverage>',
        encoding="utf-8",
    )
    assert g1b.parse_cobertura_xml(ext_only_xml, ext_repo) == {}
    rep_ext_only = g1b.evaluate_diff(base_sha=ext_base, head_sha=ext_head, repo_root=ext_repo, cov_xml=ext_only_xml)
    assert rep_ext_only["overall_ok"] is False
    assert any("missing from coverage XML" in f for f in rep_ext_only["failures"])

    # External absolute entries skipped alongside repo-relative & cross-runner <source> suffix entries (1-level and 2-level)
    mixed_xml = ext_repo / "mixed.xml"
    mixed_xml.write_text(
        '<coverage><sources>'
        '<source>/var/lib/gitlab-runner/builds/abc/0/dsp41/omlx/ci</source>'
        '<source>/other/runner/omlx/sub</source>'
        '</sources>'
        '<class filename="/tmp/pytest-of-gitlab-runner/pytest-2636/test_foo/repo/ci/helper_mod.py">'
        '<lines><line number="1" hits="1"/></lines></class>'
        '<class filename="/etc/passwd"><lines><line number="1" hits="1"/></lines></class>'
        '<class filename="ci/gate1_unit_compile.py"><lines><line number="1" hits="1"/></lines></class>'
        '<class filename="gate1_unit_compile.py"><lines><line number="1" hits="3"/></lines></class>'
        '<class filename="mod.py"><lines><line number="1" hits="2"/></lines></class>'
        '<class filename="unknown_missing.py"><lines><line number="1" hits="1"/></lines></class>'
        '</coverage>',
        encoding="utf-8",
    )
    parsed_mixed = g1b.parse_cobertura_xml(mixed_xml, ext_repo)
    assert set(parsed_mixed.keys()) == {"ci/gate1_unit_compile.py", "omlx/sub/mod.py", "unknown_missing.py"}
    assert parsed_mixed["ci/gate1_unit_compile.py"][1]["hits"] == 3
    assert parsed_mixed["omlx/sub/mod.py"][1]["hits"] == 2
    assert g1b._resolve_cobertura_path("mod.py", ["omlx/sub"], ext_repo) == "omlx/sub/mod.py"
    assert g1b._resolve_cobertura_path("gate1_unit_compile.py", ["/var/lib/gitlab-runner/builds/abc/0/dsp41/omlx/ci"], ext_repo) == "ci/gate1_unit_compile.py"
    assert g1b._resolve_cobertura_path("mod.py", ["/other/runner/omlx/sub"], ext_repo) == "omlx/sub/mod.py"
    assert g1b._resolve_cobertura_path("mod.py", ["relative_nonexistent"], ext_repo) == "mod.py"
    assert g1b._resolve_cobertura_path("gate1_unit_compile.py", ["/"], ext_repo) == "gate1_unit_compile.py"

    # Finding 1: longest-to-shortest suffix disambiguation, depth-5 path, and cross-runner beating root fallback
    for rel_p in ("a/b/c/m.py", "c/m.py", "m.py", "a/b/c/d/e/deep.py", "sub/mod.py", "mod.py"):
        fp = ext_repo / rel_p
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("V = 1\n", encoding="utf-8")
    assert g1b._resolve_cobertura_path("m.py", ["/other/a/b/c"], ext_repo) == "a/b/c/m.py"
    assert g1b._resolve_cobertura_path("deep.py", ["/other/a/b/c/d/e"], ext_repo) == "a/b/c/d/e/deep.py"
    assert g1b._resolve_cobertura_path("mod.py", ["/other/runner/sub"], ext_repo) == "sub/mod.py"

    # Finding 2: reject NUL bytes and ".." traversal (including backslash) in filename and <source>
    _expect_value_error(lambda: g1b._resolve_cobertura_path("a\x00b.py", [], ext_repo), "NUL byte")
    _expect_value_error(lambda: g1b._resolve_cobertura_path("a.py", ["omlx\x00sub"], ext_repo), "NUL byte")
    _expect_value_error(lambda: g1b._resolve_cobertura_path("a.py", ["/other/../etc"], ext_repo), "..")
    _expect_value_error(lambda: g1b._resolve_cobertura_path("a.py", ["../etc"], ext_repo), "..")
    _expect_value_error(lambda: g1b._resolve_cobertura_path("a.py", ["..\\etc"], ext_repo), "..")
    _expect_value_error(lambda: g1b._resolve_cobertura_path("/other\\..\\etc\\passwd", [], ext_repo), "..")

    # Finding 3 + FIXABLE-2: block temp/pytest and //temp <source> paths; preserve //other/runner/sub
    for temp_src in (
        "/".join(("", "tmp", "pytest-of-gitlab-runner", "pytest-2636", "test_foo", "repo", "ci")),
        "/".join(("", "private", "tmp", "ci")),
        "/".join(("", "", "tmp", "ci")),
        "/".join(("", "", "private", "tmp", "ci")),
        "/".join(("", "var", "tmp", "ci")),
        "/".join(("", "private", "var", "tmp", "ci")),
        "/".join(("", "\\tmp", "ci")),
        "/".join(("", "tmp\\", "ci")),
        "/".join(("", "var", "tmp\\", "ci")),
        "/var/folders/xx/ci",
        "/private/var/folders/xx/ci",
        "/custom/pytest-of-ci/ci",
    ):
        assert g1b._resolve_cobertura_path("gate1_unit_compile.py", [temp_src], ext_repo) == "gate1_unit_compile.py"
    assert g1b._resolve_cobertura_path("mod.py", ["//other/runner/sub"], ext_repo) == "sub/mod.py"

    outside = tmp_path.parent / f"{tmp_path.name}_outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    try:
        sym = tmp_path / "escape_link.py"
        sym.symlink_to(outside)
        _expect_value_error(lambda: g1b._resolve_cobertura_path("escape_link.py", [], tmp_path), "escapes repository root")
        # Finding 4 + FIXABLE-2: absolute path (and leading //) lexically inside repo_root symlinking outside raises ValueError
        abs_sym = ext_repo / "abs_escape_link.py"
        abs_sym.symlink_to(outside)
        _expect_value_error(lambda: g1b._resolve_cobertura_path(str(abs_sym), [], ext_repo), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path(f"/{abs_sym}", [], ext_repo), "escapes repository root")
        assert g1b._resolve_cobertura_path(str(ext_repo / "ci/gate1_unit_compile.py"), [], ext_repo) == "ci/gate1_unit_compile.py"
        # FIXABLE-1: escaping symlink reached via relative, in-repo absolute, and cross-runner <source> raises ValueError
        cross_sym = ext_repo / "sub/esc.py"
        cross_sym.symlink_to(outside)
        _expect_value_error(lambda: g1b._resolve_cobertura_path("esc.py", ["sub"], ext_repo), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path("esc.py", [str(ext_repo / "sub")], ext_repo), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path("esc.py", ["/other/runner/sub"], ext_repo), "escapes repository root")
        # FIXABLE-3: relative repo_root still catches escaping absolute symlink inside repo_root
        monkeypatch.chdir(ext_repo.parent)
        _expect_value_error(lambda: g1b._resolve_cobertura_path(str(abs_sym), [], Path(ext_repo.name)), "escapes repository root")
        # Symlinked repo parent prefix in both directions (repo_link -> ext_repo)
        repo_link = tmp_path / "repo_link"
        repo_link.symlink_to(ext_repo)
        _expect_value_error(lambda: g1b._resolve_cobertura_path(str(ext_repo / "abs_escape_link.py"), [], repo_link), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path("esc.py", [str(ext_repo / "sub")], repo_link), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path(str(repo_link / "abs_escape_link.py"), [], ext_repo), "escapes repository root")
        _expect_value_error(lambda: g1b._resolve_cobertura_path("esc.py", [str(repo_link / "sub")], ext_repo), "escapes repository root")
        monkeypatch.chdir(repo_link.parent)
        _expect_value_error(lambda: g1b._resolve_cobertura_path(str(ext_repo / "abs_escape_link.py"), [], Path(repo_link.name)), "escapes repository root")
    finally:
        if outside.exists():
            outside.unlink()


def test_git_option_injection_and_quotepath_guard(monkeypatch, tmp_path: Path) -> None:
    for bad_ref in ("", "-n", "--output=/tmp/x", "HEAD\nfoo", "a\x7fb"):
        _expect_value_error(partial(g1b._validate_git_ref, bad_ref), "invalid")
        _expect_value_error(partial(gate1_unit_compile._validate_git_ref, bad_ref), "invalid")

    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[object]:
        captured.append(cmd)
        empty: object = b"" if kw.get("text") is False else ""
        return subprocess.CompletedProcess(cmd, 0, empty, empty)

    monkeypatch.setattr(g1b.subprocess, "run", _fake_run)
    g1b._run_git(["diff", "--name-only", "HEAD~1..HEAD", "--"], tmp_path)
    assert captured[-1][1:3] == ["-c", "core.quotepath=false"]

    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_run)
    gate1_unit_compile.check_weight_free_diff("HEAD~1")
    assert captured[-1][1:3] == ["-c", "core.quotepath=false"]
    assert captured[-1][-1] == "--"
    gate1_unit_compile._resolve_cov_targets("HEAD~1")
    assert captured[-1][1:3] == ["-c", "core.quotepath=false"]
    assert captured[-1][-1] == "--"
    gate1_unit_compile.check_weight_free_diff(None)
    assert captured[-1][1:3] == ["-c", "core.quotepath=false"]


def test_cpp_namespaces_multiline_comments_strings_and_metal(tmp_path: Path) -> None:
    cpp_rel = "omlx/native/ns_demo.cpp"
    cpp = tmp_path / cpp_rel
    cpp.parent.mkdir(parents=True, exist_ok=True)
    cpp.write_text(
        'int forward_decl(int x);\n'
        'namespace outer {\n'
        'namespace empty_ns\n'
        '{}\n'
        'namespace skipped_ns\n'
        'int not_ns_var = 0;\n'
        'namespace inner\n'
        '{\n'
        'int ns_func(\n'
        '    int a,\n'
        '    int b) {\n'
        '    const char* s = "} int fake_sym() {";\n'
        '    // { } line comment\n'
        '    /* { } block comment */\n'
        '    return a + b + (s[0] != 0);\n'
        '}\n'
        'int next_brace_fn(int q)\n'
        '{\n'
        '    return q;\n'
        '}\n'
        '}\n'
        '}\n'
        'namespace {\n'
        'int anon_func(int z) {\n'
        '    return z;\n'
        '}\n'
        '}\n'
        '}\n',
        encoding="utf-8",
    )
    syms = g1b.extract_modified_cpp_symbols({cpp_rel: {15, 17, 25}}, {}, tmp_path)
    # anon_func lives inside anonymous `namespace {}` (TU-internal) and is intentionally excluded.
    assert syms == [
        {"file": cpp_rel, "symbol": "ns_func"},
        {"file": cpp_rel, "symbol": "next_brace_fn"},
    ]

    # Single-line missing-file added_content fallback strips comments and strings
    assert g1b.extract_modified_cpp_symbols(
        {"omlx/native/virtual.cpp": {1}},
        {"omlx/native/virtual.cpp": [(1, "int virt_fn(int x) { /* comment */ return x; }")]},
        tmp_path,
    ) == [{"file": "omlx/native/virtual.cpp", "symbol": "virt_fn"}]

    # Metal multi-line signature, block comment, and string literal containing fake kernel
    mtl_rel = "omlx/native/ml.metal"
    mtl = tmp_path / mtl_rel
    mtl.write_text(
        '/* kernel void fake_comment_k() { */\n'
        'float helper_decl(float x);\n'
        'kernel void real_ml_k(\n'
        '    device float* out [[buffer(0)]]\n'
        ') {\n'
        '    out[0] = 3.0f;\n'
        '}\n'
        'kernel void next_brace_k(device float* out)\n'
        '{\n'
        '    out[0] = 4.0f;\n'
        '}\n'
        '}\n',
        encoding="utf-8",
    )
    kernels = g1b.extract_modified_metal_kernels({mtl_rel: {6, 8}}, {}, tmp_path)
    assert kernels == [
        {"file": mtl_rel, "kernel": "real_ml_k"},
        {"file": mtl_rel, "kernel": "next_brace_k"},
    ]
    assert g1b.extract_modified_metal_kernels(
        {"omlx/native/virtual.metal": {1}},
        {"omlx/native/virtual.metal": [(1, "kernel void virt_k(device float* a) {")]},
        tmp_path,
    ) == [{"file": "omlx/native/virtual.metal", "kernel": "virt_k"}]

    # TLA+ comment stripping in corpus collection
    tla_dir = tmp_path / "formal/tla"
    tla_dir.mkdir(parents=True, exist_ok=True)
    (tla_dir / "Spec.tla").write_text(
        "\\* real_ml_k line comment\n"
        "(* ns_func block comment *)\n"
        "VISIBLE_TOKEN == 1\n",
        encoding="utf-8",
    )
    corpus = g1b._collect_search_corpus(tmp_path, ("formal",))
    assert "VISIBLE_TOKEN" in corpus
    assert "real_ml_k" not in corpus
    assert "ns_func" not in corpus


def test_strict_schemas_thresholds_llvm_lcov_linemap_and_metal_native(tmp_path: Path) -> None:
    # _parse_strict_pct rejects bool, NaN, inf, <0, >100
    for bad_pct in (True, False, float("nan"), float("inf"), -0.1, 100.1, "90"):
        _expect_value_error(partial(g1b._parse_strict_pct, bad_pct, "pct"), "finite number")
    assert g1b._parse_strict_pct(100, "pct") == 100.0

    # _contained_path rejects NUL, empty, and out-of-repo absolute paths
    _expect_value_error(lambda: g1b._contained_path("a\x00b", tmp_path), "NUL")
    _expect_value_error(lambda: g1b._contained_path("", tmp_path), "empty")
    _expect_value_error(lambda: g1b._contained_path("/etc/passwd", tmp_path), "escapes repository root")

    # schema_version: true rejected in waivers, obligation map, and thresholds
    wv_bool = tmp_path / "wv_bool.json"
    wv_bool.write_text(json.dumps({"schema_version": True, "waivers": []}), encoding="utf-8")
    assert any("integer schema_version=1" in e for e in g1b.load_and_validate_waivers(wv_bool)[1])

    om_bool = tmp_path / "om_bool.json"
    om_bool.write_text(json.dumps({"schema_version": True, "obligations": [{"id": "x"}]}), encoding="utf-8")
    assert g1b.evaluate_proof_obligations(["ci/gate1.py"], om_bool, wv_bool, tmp_path)["ok"] is False

    th_bool = tmp_path / "th_bool.json"
    th_bool.write_text(json.dumps({"schema_version": True}), encoding="utf-8")
    _expect_value_error(
        lambda: g1b.evaluate_diff(base_sha="HEAD~1", head_sha="HEAD", repo_root=tmp_path, thresholds_path=th_bool),
        "integer schema_version=1",
    )

    # _parse_llvm_cov_json strict validation
    for name, payload in (
        ("not_dict", []),
        ("bad_data_entry", {"data": [123]}),
        ("bad_file_entry", {"data": [{"files": [123]}]}),
        ("non_str_fname", {"data": [{"files": [{"filename": 123, "segments": []}]}]}),
        ("bad_segments", {"data": [{"files": [{"filename": "a.cpp", "segments": "no"}]}]}),
        ("short_seg", {"data": [{"files": [{"filename": "a.cpp", "segments": [[1, 0, 1]]}]}]}),
        ("bool_ln", {"data": [{"files": [{"filename": "a.cpp", "segments": [[True, 0, 1, True]]}]}]}),
        ("neg_cnt", {"data": [{"files": [{"filename": "a.cpp", "segments": [[1, 0, -1, True]]}]}]}),
        ("int_flag", {"data": [{"files": [{"filename": "a.cpp", "segments": [[1, 0, 1, 1]]}]}]}),
        ("escape", {"data": [{"files": [{"filename": "../x.cpp", "segments": [[1, 0, 1, True]]}]}]}),
    ):
        p = tmp_path / f"llvm_{name}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        _expect_value_error(partial(g1b._parse_llvm_cov_json, p, tmp_path), "")

    # _parse_lcov_file strict validation
    bad_lcov = tmp_path / "bad.info"
    bad_lcov.write_text("SF:apps/omlx-web/a.js\nDA:12\n", encoding="utf-8")
    _expect_value_error(lambda: g1b._parse_lcov_file(bad_lcov, tmp_path), "malformed LCOV")
    neg_lcov = tmp_path / "neg.info"
    neg_lcov.write_text("SF:apps/omlx-web/a.js\nDA:1,-3\n", encoding="utf-8")
    _expect_value_error(lambda: g1b._parse_lcov_file(neg_lcov, tmp_path), "non-negative")

    # _evaluate_line_map_language strict validation
    lm_cases: tuple[tuple[str, object], ...] = (
        ("list_root", []),
        ("non_dict_entry", {"apps/omlx-mac/A.swift": "bad"}),
        ("bool_hits", {"apps/omlx-mac/A.swift": {"1": True}}),
        ("neg_hits", {"apps/omlx-mac/A.swift": {"1": -1}}),
    )
    for lm_name, lm_payload in lm_cases:
        p = tmp_path / f"lm_{lm_name}.json"
        p.write_text(json.dumps(lm_payload), encoding="utf-8")
        _expect_value_error(
            partial(
                g1b._evaluate_line_map_language,
                "swift",
                "apps/omlx-mac/",
                ".swift",
                {"apps/omlx-mac/A.swift": {1}},
                p,
                75.0,
                tmp_path,
            ),
            "",
        )

    # evaluate_metal_kernels strict overall_ok & strict bool skipped
    th = json.loads((REPO_ROOT / "ci/coverage_thresholds.json").read_text(encoding="utf-8"))
    for name, raw_txt in (
        ("bad_json", "{oops"),
        ("overall_false", json.dumps({"overall_ok": False, "metal41_werror": {"ok": True, "skipped": False}, "metal41_zero_spill": {"ok": True, "skipped": False}})),
        ("skipped_int_zero", json.dumps({"overall_ok": True, "metal41_werror": {"ok": True, "skipped": False}, "metal41_zero_spill": {"ok": True, "skipped": 0}})),
    ):
        nat = tmp_path / f"nat_{name}.json"
        nat.write_text(raw_txt, encoding="utf-8")
        res = g1b.evaluate_metal_kernels({"omlx/native/k.metal": {1}}, {}, nat, th, tmp_path)
        assert res["ok"] is False, name


def test_type_checking_else_stale_file_ok_glob_ob_ok_and_syntax_error_cli(monkeypatch, tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    py_dir = tmp_path / "omlx"
    py_dir.mkdir(exist_ok=True)
    tc_py = py_dir / "tc.py"
    tc_py.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import os\n"
        "else:\n"
        "    REAL_VAL = 1\n",
        encoding="utf-8",
    )
    exec_lns = g1b.python_executable_lines(tc_py)
    assert 3 not in exec_lns
    assert 5 in exec_lns

    # missing_from_xml marks file_ok=False in file_reports
    th = json.loads((REPO_ROOT / "ci/coverage_thresholds.json").read_text(encoding="utf-8"))
    res_stale = g1b.evaluate_python_diff_coverage({"omlx/tc.py": {1, 5}}, {"omlx/tc.py": {1: {"hits": 1, "branches_cov": 0, "branches_total": 0}}}, th, tmp_path)
    assert res_stale["ok"] is False
    assert res_stale["files"][0]["status"] == "fail"

    # required_existing_globs zero-match marks ob_ok=False
    ob_res = g1b.evaluate_proof_obligations(["ci/gate1.py"], tmp_path / "ci/proof_obligation_map.json", tmp_path / "ci/proof_waivers.json", tmp_path)
    assert ob_res["ok"] is False
    assert ob_res["matched"][0]["ok"] is False

    # SyntaxError in CLI main() writes fail-closed Gate 1b JSON and exits 1
    bad_base = _commit_all(tmp_path, "add tc")
    (py_dir / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    bad_head = _commit_all(tmp_path, "add broken syntax py")
    monkeypatch.setattr(g1b, "REPO_ROOT", tmp_path)
    rc = g1b.main(["--base-sha", bad_base, "--head-sha", bad_head, "--out", "artifacts/syn_err.json", "--out-md", "artifacts/syn_err.md"])
    assert rc == 1
    rep = json.loads((tmp_path / "artifacts/syn_err.json").read_text(encoding="utf-8"))
    assert rep["overall_ok"] is False and rep["mode"] == "error"
    assert rep["python_diff_coverage"]["ok"] is False
    _expect_value_error(lambda: g1b.main(["--base-sha", bad_base, "--head-sha", bad_head, "--out", ""]), "non-empty paths")


def test_gate1_test_filter_env_shebang_zero_spill_fail_and_policy_rules(monkeypatch, tmp_path: Path) -> None:
    # _is_test_py & _resolve_cov_targets exclude test_*.py and *_test.py outside tests/
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    base = _init_git_repo(fake_repo)
    (fake_repo / "pkg").mkdir()
    (fake_repo / "pkg/test_helper.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (fake_repo / "pkg/helper_test.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (fake_repo / "pkg/real.py").write_text("X = 1\n", encoding="utf-8")
    _commit_all(fake_repo, "add pkg")
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", fake_repo)
    assert gate1_unit_compile._resolve_cov_targets(base) == ["pkg"]

    # #!/usr/bin/env python3 shebang resolution
    env_script = tmp_path / "env_pytest"
    env_script.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
    resolved_env_py = gate1_unit_compile._resolve_pytest_python([str(env_script)])
    assert Path(resolved_env_py).is_file()

    # check_metal41_zero_spill non-zero exit fails closed
    checker = fake_repo / "formal/silicon/check_applegpu_nt.py"
    checker.parent.mkdir(parents=True, exist_ok=True)
    checker.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 2, "", "spill!"))
    spill_res = gate1_unit_compile.check_metal41_zero_spill(require_metal=True)
    assert spill_res["ok"] is False and spill_res["exit_code"] == 2

    # Policy manifests cover dspark/p9/spec and CI scripts/configs
    omap = json.loads((REPO_ROOT / "ci/proof_obligation_map.json").read_text(encoding="utf-8"))
    by_id = {ob["id"]: ob for ob in omap["obligations"]}
    assert "p9_dspark_q4_mtp_and_spec" in by_id
    for pat in (
        "omlx/native/deepseek_v41_metal41/dspark/**",
        "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
        "omlx/native/deepseek_v41_metal41/spec/**",
    ):
        assert pat in by_id["p9_dspark_q4_mtp_and_spec"]["patterns"]
    ci_pats = by_id["ci_security_and_gates"]["patterns"]
    for pat in (
        ".gitlab-ci.yml",
        "ci/gate*.py",
        "ci/gitleaks.toml",
        "ci/semgrep/*.yml",
        "ci/kld_thresholds.json",
        "ci/baseline_metrics.json",
        "ci/cpu_unit_tests.json",
        "ci/apple_cpu_unit_tests.json",
        "ci/proof_obligation_map.json",
        "ci/proof_waivers.json",
        "ci/coverage_thresholds.json",
        "ci/run_gate2_mac_studio_bench.py",
        "ci/fleet_config.json",
        "ci/bootstrap_runner_*.sh",
        "ci/provision_gitlab_project_and_runners.sh",
    ):
        assert pat in ci_pats
    ob_map_path = REPO_ROOT / "ci/proof_obligation_map.json"
    waivers_path = REPO_ROOT / "ci/proof_waivers.json"
    for locked_file in (
        ".gitlab-ci.yml",
        "ci/gate0_sast.py",
        "ci/gitleaks.toml",
        "ci/kld_thresholds.json",
        "ci/baseline_metrics.json",
        "ci/cpu_unit_tests.json",
        "ci/apple_cpu_unit_tests.json",
        "ci/proof_obligation_map.json",
    ):
        res_locked = g1b.evaluate_proof_obligations(
            [locked_file], ob_map_path, waivers_path, REPO_ROOT
        )
        assert res_locked["ok"] is False, f"{locked_file} must stay locked under ci_security_and_gates"
    th = json.loads((REPO_ROOT / "ci/coverage_thresholds.json").read_text(encoding="utf-8"))
    for pat in (
        "ci/generate_merge_report.py",
        "ci/agent_mr_review.py",
        "ci/run_distributed_proofs.py",
        "ci/run_gate2_mac_studio_bench.py",
    ):
        assert pat in th["ci_gate_patterns"]


def test_xhigh_audit_fixes_encoding_hunk_py39_renames_and_gate6_coherence(tmp_path: Path, monkeypatch) -> None:
    # 1. Non-UTF-8 Python source (latin-1 cookie + invalid coding fallback) and ast.Global skip
    latin_py = tmp_path / "latin_mod.py"
    latin_py.write_bytes(b"# coding: latin-1\nval = '\xe9'\ndef f():\n    global val\n    return val\n")
    exec_lns = g1b.python_executable_lines(latin_py)
    assert 2 in exec_lns
    assert 3 in exec_lns
    assert 4 not in exec_lns
    assert 5 in exec_lns

    bad_cookie_py = tmp_path / "bad_cookie.py"
    bad_cookie_py.write_bytes(b"# coding: nonexistent-encoding-xyz\nx = 1\n")
    assert 2 in g1b.python_executable_lines(bad_cookie_py)

    # 1b. Non-UTF-8 bytes in git diff / gate1_unit_compile do not raise UnicodeDecodeError
    repo = tmp_path / "nonutf8_repo"
    repo.mkdir()
    _init_git_repo(repo)
    data_file = repo / "note.txt"
    data_file.write_bytes(b"base\n")
    base = _commit_all(repo, "base-note")
    data_file.write_bytes(b"caf\xe9\n")
    head = _commit_all(repo, "non-utf8")
    diff_out = g1b._run_git(
        ["diff", "-U0", "--no-color", "--no-ext-diff", f"{base}..{head}", "--"], repo
    )
    assert "caf" in diff_out
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", repo)
    assert gate1_unit_compile.check_weight_free_diff(base)["ok"] is True
    assert gate1_unit_compile._resolve_cov_targets(base) == ["ci"]

    # 2. parse_diff_added_content splits strictly on \n, ignores \u2028/\r spoofing, tracks old+new counts, resets on diff --git
    spoof_diff = (
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\t\n"
        "@@ -1,2 +1,3 @@\n"
        "-old1\r\n"
        " ctx\n"
        "+x = 'a\u2028+++ b/spoof.py'\n"
        "+y = 2\r\n"
        "diff --git a/b.py b/b.py\n"
        "--- a/b.py\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-deleted\n"
    )
    parsed = g1b.parse_diff_added_content(spoof_diff)
    assert set(parsed.keys()) == {"a.py"}
    assert parsed["a.py"] == [(2, "x = 'a\u2028+++ b/spoof.py'"), (3, "y = 2")]

    # 3. Py 3.9-compatible ISO-8601 fractional seconds and compact UTC offset parsing
    t_short = g1b._parse_utc_timestamp("2026-12-22T20:00:00.5Z")
    t_long = g1b._parse_utc_timestamp("2026-12-22T20:00:00.123456789+0000")
    t_offset = g1b._parse_utc_timestamp("2026-12-22T22:00:00+0200")
    assert t_short.microsecond == 500000
    assert t_long.microsecond == 123456
    assert t_offset.hour == 20 and t_offset.tzinfo == dt.timezone.utc

    # 4. Rename of required_existing_files proof caught via --no-renames
    ren_repo = tmp_path / "ren_repo"
    ren_repo.mkdir()
    _init_git_repo(ren_repo)
    req_proof = ren_repo / "formal/proof.lean"
    req_proof.parent.mkdir(parents=True)
    req_proof.write_text("theorem t : True := by trivial\n", encoding="utf-8")
    (ren_repo / "ci/proof_obligation_map.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "obligations": [
                    {
                        "id": "ren_test",
                        "patterns": ["src/**"],
                        "required_existing_files": ["formal/proof.lean"],
                        "accepted_update_patterns": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ren_base = _commit_all(ren_repo, "base-proof")
    moved = ren_repo / "formal/moved_proof.lean"
    req_proof.rename(moved)
    ren_head = _commit_all(ren_repo, "rename required proof")
    ren_rep = g1b.evaluate_diff(base_sha=ren_base, head_sha=ren_head, repo_root=ren_repo)
    assert ren_rep["overall_ok"] is False
    assert "formal/proof.lean" in ren_rep["changed_files"]
    assert any("required proof/verifier file missing on disk: formal/proof.lean" in f for f in ren_rep["failures"])

    # 5. Gate 6 rejects mode=n/a_non_executable paired with status=pass, and emits gate1b_cov_ok JSON boolean
    g1b_na_bad = {
        "overall_ok": True,
        "mode": "n/a_non_executable",
        "python_diff_coverage": {"ok": True, "status": "pass"},
        "cpp_objcxx": {"ok": True, "status": "n/a"},
        "metal_kernels": {"ok": True, "status": "n/a"},
        "js_diff_coverage": {"ok": True, "status": "n/a"},
        "swift_diff_coverage": {"ok": True, "status": "n/a"},
        "proof_obligations": {"ok": True, "status": "n/a"},
        "failures": [],
    }
    assert generate_merge_report._g1b_cov_ok(g1b_na_bad) is False
    g1b_na_ok = {**g1b_na_bad, "python_diff_coverage": {"ok": True, "status": "n/a"}}
    assert generate_merge_report._g1b_cov_ok(g1b_na_ok) is True
    # Forged mode=active where all 6 sections are n/a or n/a_non_executable must be rejected
    g1b_active_all_na = {
        **g1b_na_ok,
        "mode": "active",
        "python_diff_coverage": {"ok": True, "status": "n/a_non_executable"},
    }
    assert generate_merge_report._g1b_cov_ok(g1b_active_all_na) is False

    ad = tmp_path / "artifacts"
    ad.mkdir()
    (ad / "gate1b_coverage_proof_gap.json").write_text(json.dumps(g1b_na_bad), encoding="utf-8")
    out_md = tmp_path / "r.md"
    out_json = tmp_path / "r.json"
    monkeypatch.setattr(generate_merge_report, "REPO_ROOT", REPO_ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_merge_report.py", "--artifacts-dir", str(ad), "--out", str(out_md), "--out-json", str(out_json)],
    )
    assert generate_merge_report.main() == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["gate1b_cov_ok"] is False
    (ad / "gate1b_coverage_proof_gap.json").write_text(json.dumps(g1b_na_ok), encoding="utf-8")
    assert generate_merge_report.main() == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["gate1b_cov_ok"] is True


def test_weight_free_diff_nul_raw_bytes_fail_closed_and_size(monkeypatch, tmp_path: Path) -> None:
    """Verify check_weight_free_diff uses -z raw bytes, fails closed on git errors, and checks blob sizes."""
    calls: list[tuple[list[str], dict[str, object]]] = []

    def _fake_run_bytes(payload: bytes, rc: int = 0, stderr: bytes = b"") -> object:
        def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, rc, stdout=payload, stderr=stderr)
        return _runner

    # Real file whose path contains a non-UTF-8 byte (surrogateescape via os.fsdecode on POSIX; mock safe on APFS)
    big_rel_bytes = b"docs/blob_\xff_big.dat"
    big_rel_str = os.fsdecode(big_rel_bytes)
    big_file = tmp_path / "docs" / "real_big.dat"
    big_file.parent.mkdir(parents=True)
    big_file.write_bytes(b"x" * 32)
    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate1_unit_compile, "MAX_NEW_BLOB_BYTES", 10)
    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_run_bytes(b"docs/clean_\xff_name.md\0ci/sample.py\0"))
    res_clean = gate1_unit_compile.check_weight_free_diff(None)
    assert res_clean["ok"] is True
    assert res_clean["checked_files"] == 2
    assert res_clean["violations"] == []
    assert "-z" in calls[-1][0] and "ls-files" in calls[-1][0]
    assert calls[-1][1].get("text") is False

    # Forbidden weight suffix with non-UTF-8 bytes + lockfile path + oversized file check
    monkeypatch.setattr(
        gate1_unit_compile.subprocess,
        "run",
        _fake_run_bytes(b".unbounded-pillars/LOCK\0models/bad_\xff_weights.safetensors\0docs/real_big.dat\0"),
    )
    res_bad = gate1_unit_compile.check_weight_free_diff(None)
    assert res_bad["ok"] is False
    assert res_bad["checked_files"] == 3
    assert len(res_bad["violations"]) == 3
    assert any("forbidden lockfile path" in v for v in res_bad["violations"])
    assert any(".safetensors" in v for v in res_bad["violations"])
    assert any("exceeds 20 MiB cap" in v for v in res_bad["violations"])
    assert all(isinstance(v.encode("utf-8"), bytes) for v in res_bad["violations"])
    assert any("\\xff" in v for v in res_bad["violations"])

    # Also verify non-UTF-8 decoded path preserves exact OS bytes for fsdecode
    assert big_rel_str != big_rel_bytes.decode("utf-8", errors="replace") or "\ufffd" in big_rel_str
    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_run_bytes(b"", rc=128, stderr=b"fatal: bad ls-files"))
    res_ls_err = gate1_unit_compile.check_weight_free_diff(None)
    assert res_ls_err["ok"] is False and "git ls-files failed (exit 128)" in res_ls_err["violations"][0]

    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_run_bytes(b"", rc=128, stderr=b"fatal: bad rev"))
    res_diff_err = gate1_unit_compile.check_weight_free_diff("HEAD~1")
    assert res_diff_err["ok"] is False and "git diff failed (exit 128)" in res_diff_err["violations"][0]
    assert "--no-renames" in calls[-1][0] and "-z" in calls[-1][0]


def test_xhigh_audit_fixes_renames_prefixes_cov_env_cpp_deletions_llvm_and_polish(monkeypatch, tmp_path: Path) -> None:
    # 1. Pure rename (R100) + diff.mnemonicPrefix + diff.noprefix + space/U+2028 filenames via -z
    repo = tmp_path / "ren_prefix_repo"
    repo.mkdir()
    _init_git_repo(repo)
    subprocess.run([GIT_BIN, "config", "diff.mnemonicPrefix", "true"], cwd=repo, check=True)
    subprocess.run([GIT_BIN, "config", "diff.noprefix", "true"], cwd=repo, check=True)
    old_py = repo / "docs/helper.py"
    old_py.parent.mkdir(parents=True)
    old_py.write_text("def renamed_fn():\n    return 42\n", encoding="utf-8")
    spaced = repo / "docs/ lead space\u2028note.md"
    spaced.write_text("v1\n", encoding="utf-8")
    base = _commit_all(repo, "base-ren")
    new_py = repo / "ci/gate_renamed.py"
    new_py.parent.mkdir(parents=True, exist_ok=True)
    old_py.rename(new_py)
    spaced.write_text("v2\n", encoding="utf-8")
    head = _commit_all(repo, "pure-rename-r100")
    rep = g1b.evaluate_diff(base_sha=base, head_sha=head, repo_root=repo)
    assert rep["overall_ok"] is False
    assert "ci/gate_renamed.py" in rep["changed_files"]
    assert "docs/ lead space\u2028note.md" in rep["changed_files"]
    assert rep["python_diff_coverage"]["status"] == "fail"
    assert any("ci/gate_renamed.py" in f for f in rep["python_diff_coverage"]["failures"])

    # 2. Per-invocation COVERAGE_FILE isolation & cleanup in check_cpu_unit_tests
    fake_repo = tmp_path / "cov_env_repo"
    fake_repo.mkdir()
    cov_xml = fake_repo / "artifacts" / "cov.xml"
    outer_cov = fake_repo / ".coverage"
    outer_cov.write_text("keep-me", encoding="utf-8")
    seen_env: list[dict[str, str]] = []

    def _fake_pytest(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env_obj = kwargs.get("env")
        assert isinstance(env_obj, dict)
        seen_env.append(env_obj)
        assert kwargs.get("encoding") == "utf-8" and kwargs.get("errors") == "replace"
        cov_file = Path(env_obj["COVERAGE_FILE"])
        cov_file.write_text("temp-db", encoding="utf-8")
        Path(f"{cov_file}-parallel").write_text("temp-parallel", encoding="utf-8")
        cov_xml.write_text("<coverage/>", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "1 passed", "")

    monkeypatch.setattr(gate1_unit_compile, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(gate1_unit_compile, "_pytest_supports_cov", lambda _cmd: True)
    monkeypatch.setattr(gate1_unit_compile.subprocess, "run", _fake_pytest)
    res_cov = gate1_unit_compile.check_cpu_unit_tests(["tests/test_config.py"], require_pytest=True, cov_xml=str(cov_xml), base_sha=None)
    assert res_cov["ok"] is True
    assert len(seen_env) == 1
    assert seen_env[0]["COVERAGE_FILE"].startswith(str(cov_xml.parent / ".coverage."))
    assert outer_cov.read_text(encoding="utf-8") == "keep-me"
    assert list(cov_xml.parent.glob(".coverage.*")) == []
    monkeypatch.undo()

    # 3. Complex C++ template + function-pointer signature extracts engine_quarantine_store (not 'void')
    cpp_repo = tmp_path / "cpp_sig_repo"
    cpp_repo.mkdir()
    _init_git_repo(cpp_repo)
    cpp_file = cpp_repo / "omlx/native/quarantine.cpp"
    cpp_file.parent.mkdir(parents=True)
    cpp_file.write_text(
        "#include <memory>\n"
        "#include <vector>\n"
        "std::vector<std::unique_ptr<void, void (*)(void*)>>& engine_quarantine_store() {\n"
        "    static std::vector<std::unique_ptr<void, void (*)(void*)>> store;\n"
        "    return store;\n"
        "}\n",
        encoding="utf-8",
    )
    syms = g1b.extract_modified_cpp_symbols({"omlx/native/quarantine.cpp": {4}}, {}, cpp_repo)
    sym_names = [s["symbol"] for s in syms]
    assert "engine_quarantine_store" in sym_names
    assert "void" not in sym_names
    assert (
        g1b._match_cpp_symbol(
            "q_off, cur_S, 0u, static_cast<uint32_t>(std::max<int32_t>(1, (cur_S + 63) / 64))"
        )
        is None
    )
    assert (
        g1b._match_cpp_symbol(
            "q8_mk, reinterpret_cast<const uint16_t*>(mke.ptr()), mk_v, mk_r, aerr)) {"
        )
        is None
    )

    # 4. Pure-deletion edits inside a .metal kernel and a C++ function body are caught
    del_repo = tmp_path / "del_repo"
    del_repo.mkdir()
    _init_git_repo(del_repo)
    metal_file = del_repo / "omlx/native/k.metal"
    metal_file.parent.mkdir(parents=True)
    metal_file.write_text(
        "kernel void safe_kernel(device float* out [[buffer(0)]]) {\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    out[0] = 1.0f;\n"
        "}\n",
        encoding="utf-8",
    )
    cpp_del = del_repo / "omlx/native/guard.cpp"
    cpp_del.write_text(
        "void check_bounds(int n) {\n"
        "    if (n < 0) return;\n"
        "    (void)n;\n"
        "}\n",
        encoding="utf-8",
    )
    del_base = _commit_all(del_repo, "base-del")
    metal_file.write_text(
        "kernel void safe_kernel(device float* out [[buffer(0)]]) {\n"
        "    out[0] = 1.0f;\n"
        "}\n",
        encoding="utf-8",
    )
    cpp_del.write_text(
        "void check_bounds(int n) {\n"
        "    (void)n;\n"
        "}\n",
        encoding="utf-8",
    )
    del_head = _commit_all(del_repo, "pure-deletions")
    del_diff = g1b._run_git(
        ["diff", "-U0", "--no-color", "--no-ext-diff", "--no-renames", "--src-prefix=a/", "--dst-prefix=b/", "--diff-filter=ACMR", f"{del_base}..{del_head}", "--"],
        del_repo,
    )
    touched = g1b.parse_diff_touched_lines(del_diff)
    assert touched["omlx/native/k.metal"] == {1}
    assert touched["omlx/native/guard.cpp"] == {1}
    del_llvm = del_repo / "llvm.json"
    del_llvm.write_text(json.dumps({"data": [{"files": []}]}), encoding="utf-8")
    del_rep = g1b.evaluate_diff(base_sha=del_base, head_sha=del_head, repo_root=del_repo, llvm_cov_json=del_llvm)
    assert del_rep["overall_ok"] is False
    assert del_rep["metal_kernels"]["status"] == "fail"
    assert any("gate1 native JSON required" in f for f in del_rep["metal_kernels"]["failures"])
    assert any("safe_kernel" in f for f in del_rep["metal_kernels"]["failures"])
    assert del_rep["cpp_objcxx"]["status"] == "fail"
    assert any("check_bounds" in f for f in del_rep["cpp_objcxx"]["failures"])
    assert not any("0 instrumented changed lines" in f for f in del_rep["cpp_objcxx"]["failures"])

    # Also cover pure-deletion hunk at line 0 (file emptied) clamping to 1 and context/added lines in parse_diff_touched_lines
    synth_diff = (
        "diff --git a/omlx/native/x.metal b/omlx/native/x.metal\n"
        "+++ b/omlx/native/x.metal\n"
        "@@ -1,2 +0,0 @@\n"
        "-a\n"
        "-b\n"
        "@@ -5,1 +5,2 @@\n"
        " ctx\n"
        "+new\n"
    )
    assert g1b.parse_diff_touched_lines(synth_diff)["omlx/native/x.metal"] == {1, 6}

    # 5. _parse_llvm_cov_json skips external absolute headers, rejects relative escape, and caps line/span
    llvm_repo = tmp_path / "llvm_repo"
    llvm_repo.mkdir()
    (llvm_repo / "omlx/native").mkdir(parents=True)
    ext_llvm = tmp_path / "ext_llvm.json"
    ext_llvm.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "files": [
                            {"filename": "/usr/include/stdint.h", "segments": [[1, 0, 1, True]]},
                            {"filename": str(llvm_repo / "omlx/native/ok.cpp"), "segments": [[1, 0, 3, True], [2, 0, 0, False]]},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    parsed_ext = g1b._parse_llvm_cov_json(ext_llvm, llvm_repo)
    assert list(parsed_ext.keys()) == ["omlx/native/ok.cpp"]
    assert parsed_ext["omlx/native/ok.cpp"][1] == 3

    rel_esc = tmp_path / "rel_esc.json"
    rel_esc.write_text(json.dumps({"data": [{"files": [{"filename": "../escape.cpp", "segments": [[1, 0, 1, True]]}]}]}), encoding="utf-8")
    _expect_value_error(partial(g1b._parse_llvm_cov_json, rel_esc, llvm_repo), "..")

    huge_line = tmp_path / "huge_line.json"
    huge_line.write_text(json.dumps({"data": [{"files": [{"filename": "omlx/native/ok.cpp", "segments": [[2_000_000, 0, 1, True]]}]}]}), encoding="utf-8")
    _expect_value_error(partial(g1b._parse_llvm_cov_json, huge_line, llvm_repo), "invalid llvm-cov segment")

    huge_span = tmp_path / "huge_span.json"
    huge_span.write_text(
        json.dumps({"data": [{"files": [{"filename": "omlx/native/ok.cpp", "segments": [[1, 0, 1, True], [500_000, 0, 0, False]]}]}]}),
        encoding="utf-8",
    )
    _expect_value_error(partial(g1b._parse_llvm_cov_json, huge_span, llvm_repo), "segment span too large")

    # 6. Polish items: empty fractional seconds, LCOV end_of_record reset, .gitlab-ci.yml obligation
    _expect_value_error(partial(g1b._parse_utc_timestamp, "2026-12-24T20:00:00.Z"), "empty fractional")
    _expect_value_error(partial(g1b._parse_utc_timestamp, "2026-12-24T20:00:00."), "empty fractional")

    lcov_eor = tmp_path / "eor.info"
    lcov_eor.write_text("SF:apps/omlx-web/a.js\nDA:1,2\nend_of_record\nDA:99,5\n", encoding="utf-8")
    parsed_lcov = g1b._parse_lcov_file(lcov_eor, tmp_path)
    assert parsed_lcov["apps/omlx-web/a.js"] == {1: 2}

    ob_map = json.loads((REPO_ROOT / "ci/proof_obligation_map.json").read_text(encoding="utf-8"))
    ci_ob = next(o for o in ob_map["obligations"] if o["id"] == "ci_security_and_gates")
    assert ".gitlab-ci.yml" in ci_ob["patterns"]
    cpu_manifest = json.loads((REPO_ROOT / "ci/cpu_unit_tests.json").read_text(encoding="utf-8"))
    assert "tests/test_pr_abi_1_v3_contract.py" in cpu_manifest["tests"]


def test_extract_modified_cpp_symbols_skips_private_protected_and_anon_ns(tmp_path: Path) -> None:
    """Private/protected out-of-line C++ methods, static inline helpers, and anon-namespace helpers are excluded; public & overloaded stay required."""
    spec_dir = tmp_path / "omlx/native/spec"
    spec_dir.mkdir(parents=True)
    hdr = spec_dir / "demo.h"
    hdr.write_text(
        "namespace demo {\n"
        "class Engine {\n"
        "public:\n"
        "    void run_public(int x);\n"
        "    int overloaded(int x);\n"
        "    [[nodiscard]] int attr_overloaded(int x);\n"
        "    [[nodiscard]]\n"
        "    int\n"
        "    multi_overloaded(\n"
        "        int x);\n"
        "protected:\n"
        "    void prot_helper(int x);\n"
        "private:\n"
        "    struct Inner {\n"
        "        void inner_pub();\n"
        "    };\n"
        "    int priv_helper(int x) const;\n"
        "    int overloaded(int x, int y);\n"
        "    int attr_overloaded(int x, int y);\n"
        "    int multi_overloaded(int x, int y);\n"
        "};\n"
        "}\n",
        encoding="utf-8",
    )
    cpp = spec_dir / "demo.cpp"
    cpp_src = (
        "namespace {\n"
        "int anon_helper(int x) { return x; }\n"
        "}\n"
        "inline static int static_inline_helper(int x) { return x; }\n"
        "namespace demo {\n"
        "void Engine::run_public(int x) { (void)x; }\n"
        "int Engine::overloaded(int x) { return x; }\n"
        "int Engine::attr_overloaded(int x) { return x; }\n"
        "int Engine::multi_overloaded(int x) { return x; }\n"
        "void Engine::Inner::inner_pub() {}\n"
        "void Engine::prot_helper(int x) { (void)x; }\n"
        "int Engine::priv_helper(int x) const { return x; }\n"
        "int Engine::overloaded(int x, int y) { return x + y; }\n"
        "int Engine::attr_overloaded(int x, int y) { return x + y; }\n"
        "int Engine::multi_overloaded(int x, int y) { return x + y; }\n"
        "}\n"
    )
    cpp.write_text(cpp_src, encoding="utf-8")
    rel_cpp = "omlx/native/spec/demo.cpp"
    all_lines = set(range(1, len(cpp_src.splitlines()) + 1))
    syms = g1b.extract_modified_cpp_symbols({rel_cpp: all_lines}, {}, tmp_path)
    names = [s["symbol"] for s in syms]
    assert names == [
        "run_public",
        "overloaded",
        "attr_overloaded",
        "multi_overloaded",
        "inner_pub",
    ]
    # Missing native dir returns empty cleanly; ObjC++ helper path stays intact
    assert g1b._collect_cpp_non_public_methods(tmp_path / "empty") == set()
    assert g1b._match_cpp_symbol_qualified("- (void)doThing:(int)x") == (None, "doThing")
    assert g1b._match_cpp_symbol_qualified("- (void)_privThing:(int)x") == (None, None)
    assert g1b._match_cpp_symbol_qualified("namespace foo {") == (None, None)
    assert g1b._match_cpp_symbol("inline static void h() {") is None
    assert g1b._match_cpp_symbol("inline constexpr static int h2() {") is None
    assert g1b._match_cpp_symbol("[[maybe_unused]] static void h3() {") is None
    assert g1b._match_cpp_symbol("[[maybe_unused]] inline constexpr static void h4() {") is None
    assert g1b._match_cpp_symbol("[[maybe_unused]] void pub_attr() {") == "pub_attr"
    assert g1b._match_cpp_symbol("void free_fn() {") == "free_fn"
    # Missing-file added_content fallback excludes strictly private/protected out-of-line methods
    missing_rel = "omlx/native/spec/missing_demo.cpp"
    fallback_syms = g1b.extract_modified_cpp_symbols(
        {missing_rel: {1, 2, 3}},
        {
            missing_rel: [
                (1, "void Engine::priv_helper(int x) const { return; }"),
                (2, "void Engine::prot_helper(int x) { return; }"),
                (3, "void Engine::run_public(int x) { return; }"),
            ]
        },
        tmp_path,
    )
    assert fallback_syms == [{"file": missing_rel, "symbol": "run_public"}]

    # Allman-brace class/struct headers in .hh header + forward decl + next-line anonymous namespace
    allman_hdr = spec_dir / "allman.hh"
    allman_hdr.write_text(
        "class FwdOnly\n"
        ";\n"
        "class AllmanFoo\n"
        "{\n"
        "private:\n"
        "    struct AllmanInner\n"
        "    {\n"
        "        void inner_allman_pub();\n"
        "    };\n"
        "    void af_priv();\n"
        "public:\n"
        "    void af_pub();\n"
        "};\n",
        encoding="utf-8",
    )
    allman_cpp = spec_dir / "allman.cpp"
    allman_src = (
        "namespace\n"
        "{\n"
        "void anon_allman_helper() {}\n"
        "}\n"
        "void AllmanFoo::AllmanInner::inner_allman_pub() {}\n"
        "void AllmanFoo::af_priv() {}\n"
        "void AllmanFoo::af_pub() {}\n"
    )
    allman_cpp.write_text(allman_src, encoding="utf-8")
    rel_allman = "omlx/native/spec/allman.cpp"
    allman_syms = g1b.extract_modified_cpp_symbols(
        {rel_allman: set(range(1, len(allman_src.splitlines()) + 1))},
        {},
        tmp_path,
    )
    assert [s["symbol"] for s in allman_syms] == ["inner_allman_pub", "af_pub"]


def test_merge_line_entry_skips_unexecuted_phantom_branches() -> None:
    """Unexecuted side (hits=0) must not inject phantom branches over an executed side (hits>0)."""
    linux_phantom = {"hits": 0, "branches_cov": 0, "branches_total": 2, "missing_branches": {"1->2", "1->exit"}}
    apple_exec = {"hits": 1, "branches_cov": 0, "branches_total": 0}
    m1 = g1b._merge_line_entry(linux_phantom, apple_exec)
    assert m1["hits"] == 1
    assert m1["branches_cov"] == 0
    assert m1["branches_total"] == 0
    assert "missing_branches" not in m1

    m2 = g1b._merge_line_entry(apple_exec, linux_phantom)
    assert m2["hits"] == 1
    assert m2["branches_cov"] == 0
    assert m2["branches_total"] == 0
    assert "missing_branches" not in m2

    # Executed side with real missing_branches preserves its own missing_branches
    apple_partial = {"hits": 3, "branches_cov": 1, "branches_total": 2, "missing_branches": {"1->exit"}}
    m3 = g1b._merge_line_entry(linux_phantom, apple_partial)
    assert m3 == {"hits": 3, "branches_cov": 1, "branches_total": 2, "missing_branches": {"1->exit"}}
    m4 = g1b._merge_line_entry(apple_partial, linux_phantom)
    assert m4 == {"hits": 3, "branches_cov": 1, "branches_total": 2, "missing_branches": {"1->exit"}}

    # Both executed: conservative union preserved (including missing_branches intersection)
    other_exec = {"hits": 2, "branches_cov": 1, "branches_total": 2, "missing_branches": {"1->2"}}
    m_both = g1b._merge_line_entry(apple_partial, other_exec)
    assert m_both["hits"] == 3
    assert m_both["branches_cov"] == 2
    assert m_both["branches_total"] == 2
    assert m_both["missing_branches"] == set()

    # Both unexecuted: conservative max branch total preserved
    unexec_a = {"hits": 0, "branches_cov": 0, "branches_total": 0}
    m_none = g1b._merge_line_entry(unexec_a, linux_phantom)
    assert m_none["hits"] == 0
    assert m_none["branches_total"] == 2
    assert m_none["missing_branches"] == {"1->2", "1->exit"}

    # Unexecuted side with nonzero branches_cov must NOT be discarded (DEV-08)
    weird_prev = {"hits": 0, "branches_cov": 1, "branches_total": 2, "missing_branches": {"1->2"}}
    m_keep_prev = g1b._merge_line_entry(weird_prev, apple_exec)
    assert m_keep_prev["branches_total"] == 2
    assert m_keep_prev["branches_cov"] == 1
    m_keep_cur = g1b._merge_line_entry(apple_exec, weird_prev)
    assert m_keep_cur["branches_total"] == 2
    assert m_keep_cur["branches_cov"] == 1

