from __future__ import annotations

import datetime as dt
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_ci_module(name: str) -> types.ModuleType:
    path = REPO_ROOT / "ci" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate0_sast = _load_ci_module("gate0_sast")
generate_merge_report = _load_ci_module("generate_merge_report")


def _git(cwd: Path, *args: str) -> str:
    git_bin = shutil.which("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "ci-test@example.com")
    _git(repo, "config", "user.name", "CI Test")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


def _commit_files(repo: Path, files: dict[str, str], msg: str = "change") -> str:
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _write_allowlist(path: Path, entries: list[dict[str, str]]) -> Path:
    path.write_text(
        json.dumps({"schema_version": 1, "entries": entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _suppression_tokens() -> dict[str, str]:
    # Build tokens dynamically so this test file adds zero inline suppressions.
    return {
        "python_noqa": "x = 1  # " + "noqa: F841",
        "python_type_ignore": "x = 1  # " + "type: ig" + "nore",
        "python_nosec": "x = 1  # " + "no" + "sec",
        "cpp_nolint": "int x = 1; // " + "NOL" + "INT",
        "cpp_nolintnextline": "// " + "NOL" + "INT" + "NEXTLINE",
        "cppcheck_suppress": "// " + "cppcheck-" + "suppress unusedVariable",
        "shellcheck_disable": "# " + "shellcheck dis" + "able=SC2086",
        "eslint_disable": "// " + "eslint-" + "disable-next-line",
        "swiftlint_disable": "// " + "swiftlint:" + "disable all",
        "no" + "semgrep": "x = 1  # " + "no" + "semgrep",
    }


def test_inline_suppression_audit_case_insensitive_and_multi_marker() -> None:
    tokens = _suppression_tokens()
    added = [(f"file_{idx}.txt", idx + 1, line) for idx, line in enumerate(tokens.values())]
    res = gate0_sast.audit_inline_suppressions(added, [], [])
    assert res["ok"] is False
    assert res["suppressions_detected"] == len(tokens)
    assert len(res["errors"]) == len(tokens)

    # Case-insensitive uppercase marker + two distinct markers on the same line
    multi_line = "x = 1  # " + "NO" + "QA: F841  # " + "NO" + "SEC"
    multi_res = gate0_sast.audit_inline_suppressions([("a.py", 1, multi_line)], [], [])
    assert multi_res["ok"] is False
    assert multi_res["suppressions_detected"] == 2
    assert len(multi_res["errors"]) == 2


def test_allowlist_validation_unexpired_expired_and_malformed(tmp_path: Path) -> None:
    now = dt.datetime(2026, 12, 22, 12, 0, 0, tzinfo=dt.timezone.utc)
    line = "x = 1  # " + "no" + "qa: F841"
    lhash = gate0_sast.compute_line_hash(line)
    added = [("omlx/sample.py", 7, line)]

    valid_al = _write_allowlist(
        tmp_path / "valid.json",
        [
            {
                "path": "omlx/sample.py",
                "rule_id": "python_noqa",
                "line_hash": lhash,
                "justification": "legacy external contract",
                "expires_utc": "2027-01-15T00:00:00Z",
            }
        ],
    )
    entries, errs = gate0_sast.load_allowlist(valid_al, now_utc=now)
    ok_res = gate0_sast.audit_inline_suppressions(added, entries, errs)
    assert ok_res["ok"] is True

    expired_al = _write_allowlist(
        tmp_path / "expired.json",
        [
            {
                "path": "omlx/sample.py",
                "rule_id": "python_noqa",
                "line_hash": lhash,
                "justification": "expired exception",
                "expires_utc": "2026-12-01T00:00:00Z",
            }
        ],
    )
    exp_entries, exp_errs = gate0_sast.load_allowlist(expired_al, now_utc=now)
    assert gate0_sast.audit_inline_suppressions(added, exp_entries, exp_errs)["ok"] is False

    wrong_hash_res = gate0_sast.audit_inline_suppressions(
        [("omlx/sample.py", 7, "x = 2  # " + "no" + "qa: F841")],
        entries,
        errs,
    )
    assert wrong_hash_res["ok"] is False

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    _, bad_errs = gate0_sast.load_allowlist(bad_json, now_utc=now)
    assert len(bad_errs) == 1

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({"schema_version": 2, "entries": []}), encoding="utf-8")
    _, schema_errs = gate0_sast.load_allowlist(bad_schema, now_utc=now)
    assert len(schema_errs) == 1

    missing_field_al = _write_allowlist(
        tmp_path / "missing_field.json",
        [{"path": "omlx/sample.py", "rule_id": "python_noqa"}],
    )
    _, mf_errs = gate0_sast.load_allowlist(missing_field_al, now_utc=now)
    assert len(mf_errs) == 1


def test_diff_line_scoping_passes_legacy_and_fails_new_lines(tmp_path: Path) -> None:
    repo = tmp_path / "legacy"
    _init_repo(repo)
    legacy_py = (
        "import urllib.request\n"
        "def fetch(url: str) -> bytes:\n"
        "    with urllib.request.urlopen(url, timeout=5) as resp:\n"
        "        return resp.read()\n"
        "def clean() -> int:\n"
        "    return 1\n"
    )
    _commit_files(repo, {"legacy.py": legacy_py}, msg="add legacy")
    prev_head = _git(repo, "rev-parse", "HEAD")

    # Modify only the clean function; pre-existing B310 on untouched line 3 is legacy_count=1
    updated_py = legacy_py.replace("return 1", "return 2")
    _commit_files(repo, {"legacy.py": updated_py}, msg="touch clean line")
    al_path = REPO_ROOT / "ci/sast_allowlist.json"
    sg_dir = REPO_ROOT / "ci/semgrep"

    pass_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=prev_head,
        repo_root=repo,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    assert pass_rep["checks"]["bandit"]["ok"] is True
    assert pass_rep["checks"]["bandit"]["legacy_count"] == 1
    assert pass_rep["checks"]["bandit"]["new_count"] == 0

    # Adding a brand-new vulnerable line must fail closed while keeping the untouched finding legacy
    _commit_files(
        repo,
        {"legacy.py": updated_py + "def bad() -> int:\n    return " + "ev" + "al('1')\n"},
        msg="add vuln line",
    )
    fail_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=prev_head,
        repo_root=repo,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    bd_fail = fail_rep["checks"]["bandit"]
    assert fail_rep["overall_ok"] is False
    assert bd_fail["ok"] is False
    assert bd_fail["status"] == "FAIL"
    assert bd_fail["legacy_count"] == 1
    assert bd_fail["new_count"] == 1


def test_semgrep_diff_line_scoping_legacy_vs_new(tmp_path: Path) -> None:
    repo = tmp_path / "sg_legacy"
    base = _init_repo(repo)
    legacy_py = (
        "def run_old(ns: dict[str, object]) -> None:\n"
        "    ex" + "ec('x = 1', ns)\n"
        "def clean() -> int:\n"
        "    return 1\n"
    )
    _commit_files(repo, {"legacy.py": legacy_py}, msg="add legacy exec")
    prev_head = _git(repo, "rev-parse", "HEAD")

    # Touching only an unrelated clean line must classify the pre-existing finding as legacy
    updated_py = legacy_py.replace("return 1", "return 2")
    _commit_files(repo, {"legacy.py": updated_py}, msg="touch clean line")
    al_path = REPO_ROOT / "ci/sast_allowlist.json"
    sg_dir = REPO_ROOT / "ci/semgrep"

    pass_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=prev_head,
        repo_root=repo,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    sg_pass = pass_rep["checks"]["semgrep_python"]
    assert sg_pass["ok"] is True
    assert sg_pass["legacy_count"] == 1
    assert sg_pass["new_count"] == 0

    # Adding a new Semgrep finding must fail closed (new > 0, ok=False)
    _commit_files(
        repo,
        {"legacy.py": updated_py + "def bad() -> int:\n    return " + "ev" + "al('1')\n"},
        msg="add new eval",
    )
    fail_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=base,
        repo_root=repo,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    sg_fail = fail_rep["checks"]["semgrep_python"]
    assert fail_rep["overall_ok"] is False
    assert sg_fail["ok"] is False
    assert sg_fail["new_count"] >= 1


def test_vulnerable_python_shell_missing_tools_and_config(tmp_path: Path) -> None:
    al_path = REPO_ROOT / "ci/sast_allowlist.json"
    sg_dir = REPO_ROOT / "ci/semgrep"

    repo_py = tmp_path / "vuln_py"
    base_py = _init_repo(repo_py)
    bad_py = (
        "import subprocess\n"
        "def run_cmd(cmd: str) -> None:\n"
        "    subprocess." + "run(cmd, sh" + "ell=True, check=False)\n"
        "    " + "ev" + "al('1 + 1')\n"
    )
    _commit_files(repo_py, {"app.py": bad_py})
    py_report = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=base_py,
        repo_root=repo_py,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    assert py_report["overall_ok"] is False
    sg_py = py_report["checks"]["semgrep_python"]
    assert sg_py["ok"] is False
    assert sg_py["status"] == "FAIL"
    assert sg_py["new_count"] >= 1
    assert any("omlx-py-subprocess-shell-true" in e for e in sg_py["errors"]), sg_py["errors"]

    # Missing Semgrep config directory fails closed with MISSING_CONFIG
    missing_cfg = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=base_py,
        repo_root=repo_py,
        allowlist_path=al_path,
        semgrep_dir=tmp_path / "no_semgrep_here",
    )
    assert missing_cfg["overall_ok"] is False
    assert missing_cfg["checks"]["semgrep_rules_dir"]["status"] == "MISSING_CONFIG"

    # ShellCheck warning + deterministic MISSING_TOOL via injected which_fn
    repo_sh = tmp_path / "vuln_sh"
    base_sh = _init_repo(repo_sh)
    _commit_files(repo_sh, {"run.sh": "#!/usr/bin/env bash\nrm -rf $target_dir/\n"})
    sh_report = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=base_sh,
        repo_root=repo_sh,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
    )
    assert sh_report["overall_ok"] is False
    sc_chk = sh_report["checks"]["shellcheck"]
    assert sc_chk["ok"] is False
    assert sc_chk["status"] == "FAIL"
    assert any("SC2115" in e for e in sc_chk["errors"]), sc_chk["errors"]
    assert "SC2115" in sc_chk["output_tail"]
    assert "SC2154" in sc_chk["output_tail"]

    # Deterministic MISSING_TOOL even for macos-native clang-tidy when which_fn returns None
    repo_mm = tmp_path / "mm_missing"
    base_mm = _init_repo(repo_mm)
    _commit_files(repo_mm, {"a.mm": "int f() { return 0; }\n"})
    missing_mm = gate0_sast.run_gate0_sast(
        mode="macos-native",
        base_sha=base_mm,
        repo_root=repo_mm,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
        which_fn=lambda _name: None,
    )
    assert missing_mm["overall_ok"] is False
    assert missing_mm["checks"]["clang_tidy_objcxx"]["status"] == "MISSING_TOOL"


def test_semgrep_objcxx_metal_js_umd_filtering_and_cli_exit(tmp_path: Path) -> None:
    al_path = REPO_ROOT / "ci/sast_allowlist.json"
    sg_dir = REPO_ROOT / "ci/semgrep"

    repo = tmp_path / "multi"
    base = _init_repo(repo)
    _commit_files(
        repo,
        {
            "omlx/patches/demo/vendor/ignored.py": "x=1\n",
            "static/vendor.min.js": "var a=1;ev" + "al('1');\n",
            "static/marked.umd.js": "var b=1;ev" + "al('2');\n",
            "web/bad.js": "function f(el, v) { el.innerHTML = v; }\n",
            "k/bad.metal": "kernel void k(device uint *o, uint s) { o[0] = (1u << s); }\n",
            "n/bad.mm": (
                "#include <fcntl.h>\n"
                "void f(int fd, char *d, const char *s) {\n"
                "    sp" + "rintf(d, \"%s\", s);\n"
                "    fcntl(fd, F_NOCACHE, 1);\n"
                "}\n"
            ),
        },
    )
    cats = gate0_sast.categorize_files(
        [
            "omlx/patches/demo/vendor/ignored.py",
            "static/vendor.min.js",
            "static/marked.umd.js",
            "web/bad.js",
            "k/bad.metal",
            "n/bad.mm",
        ]
    )
    assert cats["python"] == []
    assert cats["js"] == ["web/bad.js"]

    cpu_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=base,
        repo_root=repo,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
        which_fn=lambda name: gate0_sast.resolve_tool(name) if name != "eslint" else None,
    )
    assert cpu_rep["overall_ok"] is False
    sg_js = cpu_rep["checks"]["semgrep_js"]
    assert sg_js["ok"] is False
    assert sg_js["status"] == "FAIL"
    assert any("omlx-js-innerhtml" in e for e in sg_js["errors"]), sg_js["errors"]
    assert cpu_rep["checks"]["eslint"]["status"] == "MISSING_TOOL"
    sg_metal = cpu_rep["checks"]["semgrep_metal41"]
    assert sg_metal["ok"] is False
    assert sg_metal["status"] == "FAIL"
    assert any("omlx-metal-unguarded-shift" in e for e in sg_metal["errors"]), sg_metal["errors"]
    assert cpu_rep["deferred_to_macos_native"] == ["n/bad.mm"]

    # Exercise ci/semgrep/objcxx_metal_safety.yml directly against n/bad.mm
    objcxx_rep = gate0_sast._run_semgrep_pack(
        check_name="semgrep_objcxx",
        rule_file=sg_dir / "objcxx_metal_safety.yml",
        files=["n/bad.mm"],
        repo_root=repo,
        added_by_file={"n/bad.mm": {1, 2, 3, 4, 5}},
        scan_unknown=True,
    )
    assert objcxx_rep["ok"] is False
    assert objcxx_rep["new_count"] >= 2
    assert any("omlx-objcxx-unsafe-sprintf-strcpy" in e for e in objcxx_rep["errors"])
    assert any("omlx-objcxx-fnocache-without-frdahead" in e for e in objcxx_rep["errors"])

    # CLI exit code: 0 on clean diff, 1 on failing diff
    clean_repo = tmp_path / "clean_cli"
    clean_base = _init_repo(clean_repo)
    _commit_files(clean_repo, {"ok.py": "def add(a: int, b: int) -> int:\n    return a + b\n"})
    out_ok = tmp_path / "ok.json"
    rc_ok = gate0_sast.main([
        "--mode", "cross-platform",
        "--base-sha", clean_base,
        "--repo-root", str(clean_repo),
        "--allowlist", str(al_path),
        "--semgrep-dir", str(sg_dir),
        "--out", str(out_ok),
    ])
    assert rc_ok == 0
    assert json.loads(out_ok.read_text(encoding="utf-8"))["overall_ok"] is True

    out_fail = tmp_path / "fail.json"
    rc_fail = gate0_sast.main([
        "--mode", "cross-platform",
        "--base-sha", base,
        "--repo-root", str(repo),
        "--allowlist", str(al_path),
        "--semgrep-dir", str(sg_dir),
        "--out", str(out_fail),
    ])
    assert rc_fail == 1


def test_semgrep_ruff_bandit_fail_closed_edge_cases(monkeypatch, tmp_path: Path) -> None:
    rule_file = REPO_ROOT / "ci/semgrep/python_security.yml"

    def _stub_exec(rc: int, stdout: str, stderr: str = "") -> None:
        def _fake_exec(**kwargs: Any) -> Any:
            cmd = kwargs["build_cmd"]("/usr/bin/fake") if "build_cmd" in kwargs else ["fake"]
            if kwargs.get("tool_name") == "bandit" and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text(stdout, encoding="utf-8")
            return (
                "/usr/bin/fake",
                subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=stdout, stderr=stderr),
                None,
            )

        monkeypatch.setattr(gate0_sast, "_execute_binary", _fake_exec)

    def _run_sg(
        added_by_file: dict[str, set[int]] | None = None,
        *,
        target_rule_file: Path | None = None,
    ) -> dict[str, object]:
        res = gate0_sast._run_semgrep_pack(
            check_name="semgrep_test",
            rule_file=target_rule_file if target_rule_file is not None else rule_file,
            files=["a.py"],
            repo_root=tmp_path,
            added_by_file=added_by_file,
        )
        assert isinstance(res, dict)
        return res

    # Missing rule pack -> MISSING_CONFIG
    r_missing_cfg = _run_sg({"a.py": {1}}, target_rule_file=tmp_path / "missing_rules.yml")
    assert r_missing_cfg["ok"] is False and r_missing_cfg["status"] == "MISSING_CONFIG"

    # Non-(0, 1) exit code -> EXEC_ERROR
    _stub_exec(2, "", "fatal crash")
    r_exec = _run_sg({"a.py": {1}})
    assert r_exec["ok"] is False and r_exec["status"] == "EXEC_ERROR"

    # Invalid JSON -> PARSE_ERROR
    _stub_exec(0, "{not-json")
    r_bad_json = _run_sg({"a.py": {1}})
    assert r_bad_json["ok"] is False and r_bad_json["status"] == "PARSE_ERROR"

    # Non-dict JSON root, non-list results, non-list errors -> PARSE_ERROR
    _stub_exec(0, "[]")
    r_list_root = _run_sg({"a.py": {1}})
    assert r_list_root["ok"] is False and r_list_root["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"results": {}, "errors": []}))
    r_bad_res_list = _run_sg({"a.py": {1}})
    assert r_bad_res_list["ok"] is False and r_bad_res_list["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"results": [], "errors": {}}))
    r_bad_err_list = _run_sg({"a.py": {1}})
    assert r_bad_err_list["ok"] is False and r_bad_err_list["status"] == "PARSE_ERROR"

    # Empty stdout at exit 1 (and exit 0) -> PARSE_ERROR
    _stub_exec(1, "")
    r_empty1 = _run_sg({"a.py": {1}})
    assert r_empty1["ok"] is False and r_empty1["status"] == "PARSE_ERROR"
    _stub_exec(0, "")
    r_empty0 = _run_sg({"a.py": {1}})
    assert r_empty0["ok"] is False and r_empty0["status"] == "PARSE_ERROR"

    # Missing 'results' or 'errors' keys -> PARSE_ERROR
    _stub_exec(0, json.dumps({"errors": []}))
    r_no_res = _run_sg({"a.py": {1}})
    assert r_no_res["ok"] is False and r_no_res["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"results": []}))
    r_no_err = _run_sg({"a.py": {1}})
    assert r_no_err["ok"] is False and r_no_err["status"] == "PARSE_ERROR"

    # Non-empty errors array -> FAIL
    _stub_exec(0, json.dumps({"results": [], "errors": [{"message": "parse timeout"}]}))
    r_sg_err = _run_sg({"a.py": {1}})
    assert r_sg_err["ok"] is False and r_sg_err["status"] == "FAIL"
    sg_errs = r_sg_err["errors"]
    assert isinstance(sg_errs, list)
    assert any("parse timeout" in str(e) for e in sg_errs)

    # Non-dict entry in results -> FAIL
    _stub_exec(0, json.dumps({"results": ["not-a-dict"], "errors": []}))
    r_nondict = _run_sg({"a.py": {1}})
    assert r_nondict["ok"] is False and r_nondict["status"] == "FAIL"
    nondict_errs = r_nondict["errors"]
    assert isinstance(nondict_errs, list)
    assert any("non-object" in str(e) for e in nondict_errs)

    def _finding(
        path: str = "a.py",
        start_line: object = 10,
        end_line: object = 10,
    ) -> str:
        return json.dumps({
            "results": [{
                "check_id": "test.rule",
                "path": path,
                "start": {"line": start_line},
                "end": {"line": end_line},
                "extra": {"severity": "ERROR", "message": "boom"},
            }],
            "errors": [],
        })

    # start_line <= 0 fails closed as new
    _stub_exec(1, _finding(start_line=0, end_line=0))
    r_zero = _run_sg({"a.py": {1}})
    assert r_zero["ok"] is False and r_zero["new_count"] == 1

    # bool line number fails closed as new (never coerced to int(True)==1)
    _stub_exec(1, _finding(start_line=True, end_line=True))
    r_bool = _run_sg({"a.py": {5}})
    assert r_bool["ok"] is False and r_bool["new_count"] == 1

    # bool end.line fails closed as new
    _stub_exec(1, _finding(start_line=10, end_line=True))
    r_bool_end = _run_sg({"a.py": {5}})
    assert r_bool_end["ok"] is False and r_bool_end["new_count"] == 1
    bool_end_errs = r_bool_end["errors"]
    assert isinstance(bool_end_errs, list)
    assert any("invalid line span" in str(e) for e in bool_end_errs)

    # end.line < start.line clamps to start_line (10 is new, 6 is legacy)
    _stub_exec(1, _finding(start_line=10, end_line=5))
    r_inverted_hit = _run_sg({"a.py": {10}})
    assert r_inverted_hit["ok"] is False and r_inverted_hit["new_count"] == 1
    r_inverted_miss = _run_sg({"a.py": {6}})
    assert r_inverted_miss["ok"] is True and r_inverted_miss["legacy_count"] == 1

    # added_by_file=None treats finding as new
    _stub_exec(1, _finding(start_line=10, end_line=10))
    r_none_added = _run_sg(None)
    assert r_none_added["ok"] is False and r_none_added["new_count"] == 1

    # Empty path fails closed as new
    _stub_exec(1, _finding(path="", start_line=10, end_line=10))
    r_empty_path = _run_sg({"a.py": {1}})
    assert r_empty_path["ok"] is False and r_empty_path["new_count"] == 1

    # Multi-line span: start.line < added_line <= end.line matches as new; outside is legacy
    _stub_exec(1, _finding(start_line=5, end_line=10))
    r_span_hit = _run_sg({"a.py": {10}})
    assert r_span_hit["ok"] is False and r_span_hit["new_count"] == 1
    r_span_miss = _run_sg({"a.py": {11}})
    assert r_span_miss["ok"] is True and r_span_miss["legacy_count"] == 1

    # Ruff: rc=2 EXEC_ERROR, invalid JSON PARSE_ERROR, wrong root type PARSE_ERROR
    _stub_exec(2, "", "ruff crashed")
    rf_rc2 = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_rc2["ok"] is False and rf_rc2["status"] == "EXEC_ERROR"
    _stub_exec(0, "{not-json")
    rf_bad_json = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_bad_json["ok"] is False and rf_bad_json["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"not": "a list"}))
    rf_bad_root = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_bad_root["ok"] is False and rf_bad_root["status"] == "PARSE_ERROR"

    # Ruff: empty stdout at exit 1 -> PARSE_ERROR; bool row fails closed
    _stub_exec(1, "")
    rf_empty = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_empty["ok"] is False and rf_empty["status"] == "PARSE_ERROR"
    _stub_exec(1, json.dumps([{"filename": "a.py", "location": {"row": True}, "code": "F841", "message": "x"}]))
    rf_bool = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {5}}, tmp_path)
    assert rf_bool["ok"] is False and rf_bool["new_count"] == 1

    # Bandit: rc=2 EXEC_ERROR, invalid JSON PARSE_ERROR, wrong root type PARSE_ERROR, non-list results PARSE_ERROR
    _stub_exec(2, "", "bandit crashed")
    bd_rc2 = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_rc2["ok"] is False and bd_rc2["status"] == "EXEC_ERROR"
    _stub_exec(0, "{not-json")
    bd_bad_json = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_bad_json["ok"] is False and bd_bad_json["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps(["not-an-object"]))
    bd_bad_root = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_bad_root["ok"] is False and bd_bad_root["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"results": "not-a-list", "errors": []}))
    bd_bad_results = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_bad_results["ok"] is False and bd_bad_results["status"] == "PARSE_ERROR"

    # Bandit: empty stdout at exit 1 -> PARSE_ERROR; missing 'results' -> PARSE_ERROR; bool line fails closed
    _stub_exec(1, "")
    bd_empty = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_empty["ok"] is False and bd_empty["status"] == "PARSE_ERROR"
    _stub_exec(0, json.dumps({"errors": []}))
    bd_missing = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_missing["ok"] is False and bd_missing["status"] == "PARSE_ERROR"
    _stub_exec(1, json.dumps({"results": [{"filename": "a.py", "line_number": True, "test_id": "B307", "issue_severity": "MEDIUM", "issue_text": "bad"}]}))
    bd_bool = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {5}}, tmp_path)
    assert bd_bool["ok"] is False and bd_bool["new_count"] == 1

    # Bandit: -q -o <tmpfile> isolates pure JSON from rich progress bars on stdout
    def _stub_bandit_with_progress(**kwargs: Any) -> Any:
        cmd = kwargs["build_cmd"]("/usr/bin/bandit")
        assert "-q" in cmd and "-o" in cmd
        out_fp = Path(cmd[cmd.index("-o") + 1])
        out_fp.write_text(json.dumps({"results": [], "errors": []}), encoding="utf-8")
        return "/usr/bin/bandit", subprocess.CompletedProcess(cmd, 0, "Working... 100%\n", ""), None

    monkeypatch.setattr(gate0_sast, "_execute_binary", _stub_bandit_with_progress)
    bd_prog = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_prog["ok"] is True and bd_prog["status"] == "PASS" and bd_prog["new_count"] == 0

    # Bandit: missing -o output file fails closed with EXEC_ERROR (never falls back to stdout)
    def _stub_bandit_no_file(**kwargs: Any) -> Any:
        cmd = kwargs["build_cmd"]("/usr/bin/bandit")
        return "/usr/bin/bandit", subprocess.CompletedProcess(cmd, 0, '{"results": []}', "no file"), None

    monkeypatch.setattr(gate0_sast, "_execute_binary", _stub_bandit_no_file)
    bd_no_file = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_no_file["ok"] is False and bd_no_file["status"] == "EXEC_ERROR"
    assert bd_no_file["errors"][0] == "bandit did not write JSON output file"


def test_gate6_blocks_on_missing_or_failed_sast_and_ci_wiring() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g0_gl_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_cpu_ok = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_macos_ok = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_fail = {
        "overall_ok": False,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": False, "skipped": False}},
        "failures": ["suppression_audit: bad"],
    }
    g0_forged_skip = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": True}},
        "failures": [],
    }
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True},
        "py_compile": {"ok": True, "files_compiled": 1},
        "cpp20_werror": {"ok": True, "skipped": True},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 1},
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 1, "shaders_total": 1},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "build_ext": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["ci"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.5, "online_nodes": []}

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

    md_missing = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=None, g0_sast_macos=g0_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_missing
    assert "0a | SAST (Cross-Platform) | `MISSING/FAIL`" in md_missing
    assert "0b | SAST (macOS Native) | `PASS`" in md_missing

    md_fail = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_cpu_ok, g0_sast_macos=g0_fail, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=False
    )
    assert "BLOCKED — CI GATE FAILURE" in md_fail
    assert "0a | SAST (Cross-Platform) | `PASS`" in md_fail
    assert "0b | SAST (macOS Native) | `MISSING/FAIL`" in md_fail

    md_skip = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_forged_skip, g0_sast_macos=g0_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_skip
    assert "0a | SAST (Cross-Platform) | `MISSING/FAIL`" in md_skip
    assert "0b | SAST (macOS Native) | `PASS`" in md_skip

    # Swapped mode artifacts must fail closed in both _gates_1_to_5_ok and build_markdown_report
    assert (
        generate_merge_report._gates_1_to_5_ok(
            g1,
            g1_native,
            g2,
            g3,
            g4,
            g5,
            g0_gitleaks=g0_gl_ok,
            g0_sast_cpu=g0_macos_ok,
            g0_sast_macos=g0_cpu_ok,
        )
        is False
    )
    md_swapped = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_macos_ok, g0_sast_macos=g0_cpu_ok, g1_native=g1_native, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_swapped
    assert "0a | SAST (Cross-Platform) | `MISSING/FAIL`" in md_swapped
    assert "0b | SAST (macOS Native) | `MISSING/FAIL`" in md_swapped

    # Truthy non-container checks/failures must not raise TypeError and must render MISSING/FAIL
    g0_bad_cpu = {"overall_ok": True, "mode": "cross-platform", "checks": True, "failures": 42}
    g0_bad_macos = {"overall_ok": True, "mode": "macos-native", "checks": True, "failures": 99}
    assert (
        generate_merge_report._gates_1_to_5_ok(
            g1,
            g1_native,
            g2,
            g3,
            g4,
            g5,
            g0_gitleaks=g0_gl_ok,
            g0_sast_cpu=g0_bad_cpu,
            g0_sast_macos=g0_bad_macos,
        )
        is False
    )
    md_non_container = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_bad_cpu, g0_sast_macos=g0_bad_macos, g1_native=g1_native, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_non_container
    assert "0a | SAST (Cross-Platform) | `MISSING/FAIL` | checks=n/a, failures=n/a |" in md_non_container
    assert "0b | SAST (macOS Native) | `MISSING/FAIL` | checks=n/a, failures=n/a |" in md_non_container

    # Non-empty failures list or omitted checks dict must fail closed
    g0_nonempty_fails = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": ["ruff: error"],
    }
    g0_no_checks_dict = {
        "overall_ok": True,
        "mode": "macos-native",
        "suppression_audit": {"ok": True, "skipped": False},
        "failures": [],
    }
    g0_empty_checks_top_sup = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {},
        "suppression_audit": {"ok": True, "skipped": False},
        "failures": [],
    }
    assert (
        generate_merge_report._gates_1_to_5_ok(
            g1,
            g1_native,
            g2,
            g3,
            g4,
            g5,
            g0_gitleaks=g0_gl_ok,
            g0_sast_cpu=g0_empty_checks_top_sup,
            g0_sast_macos=g0_macos_ok,
        )
        is False
    )
    assert (
        generate_merge_report._gates_1_to_5_ok(
            g1,
            g1_native,
            g2,
            g3,
            g4,
            g5,
            g0_gitleaks=g0_gl_ok,
            g0_sast_cpu=g0_nonempty_fails,
            g0_sast_macos=g0_macos_ok,
        )
        is False
    )
    assert (
        generate_merge_report._gates_1_to_5_ok(
            g1,
            g1_native,
            g2,
            g3,
            g4,
            g5,
            g0_gitleaks=g0_gl_ok,
            g0_sast_cpu=g0_cpu_ok,
            g0_sast_macos=g0_no_checks_dict,
        )
        is False
    )
    md_forged_sast = generate_merge_report.build_markdown_report(
        g1,
        g2,
        g3,
        g4,
        g5,
        thresholds,
        g0_gitleaks=g0_gl_ok,
        g0_sast_cpu=g0_nonempty_fails,
        g0_sast_macos=g0_no_checks_dict,
        g1_native=g1_native,
        bypass_human_review=True,
    )
    assert "BLOCKED — CI GATE FAILURE" in md_forged_sast
    assert "0a | SAST (Cross-Platform) | `MISSING/FAIL`" in md_forged_sast
    assert "0b | SAST (macOS Native) | `MISSING/FAIL`" in md_forged_sast

    md_ok = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_gl_ok, g0_sast_cpu=g0_cpu_ok, g0_sast_macos=g0_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=False
    )
    assert "READY FOR HUMAN REVIEW & MERGE APPROVAL" in md_ok

    gitlab_yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert gitlab_yml.index("gate0_security_and_sast") < gitlab_yml.index("gate1_unit_and_compile")
    assert "sast_cross_platform:" in gitlab_yml
    assert "sast_macos_native:" in gitlab_yml
    allowlist_data = json.loads((REPO_ROOT / "ci/sast_allowlist.json").read_text(encoding="utf-8"))
    assert allowlist_data == {"schema_version": 1, "entries": []}


def test_bandit_errors_and_nondict_entries_fail_closed(monkeypatch, tmp_path: Path) -> None:
    def _stub_exec(rc: int, stdout: str, stderr: str = "") -> None:
        def _fake_exec(**kwargs: Any) -> Any:
            cmd = kwargs["build_cmd"]("/usr/bin/fake") if "build_cmd" in kwargs else ["fake"]
            if kwargs.get("tool_name") == "bandit" and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text(stdout, encoding="utf-8")
            return (
                "/usr/bin/fake",
                subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=stdout, stderr=stderr),
                None,
            )

        monkeypatch.setattr(gate0_sast, "_execute_binary", _fake_exec)

    # Bandit non-empty errors list -> FAIL even when results is empty
    _stub_exec(
        0,
        json.dumps({"results": [], "errors": [{"filename": "a.py", "reason": "syntax error"}]}),
    )
    bd_err = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_err["ok"] is False and bd_err["status"] == "FAIL"
    assert any("syntax error" in e for e in bd_err["errors"])

    # Bandit non-list errors -> PARSE_ERROR
    _stub_exec(0, json.dumps({"results": [], "errors": "boom"}))
    bd_bad_errs = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_bad_errs["ok"] is False and bd_bad_errs["status"] == "PARSE_ERROR"

    # Bandit non-dict entry inside results -> FAIL
    _stub_exec(0, json.dumps({"results": ["not-a-dict"], "errors": []}))
    bd_nondict = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_nondict["ok"] is False and bd_nondict["status"] == "FAIL"
    assert any("non-object" in e for e in bd_nondict["errors"])

    # Ruff non-dict entry inside JSON list -> FAIL
    _stub_exec(0, json.dumps(["not-a-dict"]))
    rf_nondict = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_nondict["ok"] is False and rf_nondict["status"] == "FAIL"
    assert any("non-object" in e for e in rf_nondict["errors"])

    # Ruff missing/empty/non-string filename -> FAIL closed (not legacy)
    for bad_fname in (None, "", "   ", 123):
        _stub_exec(
            1,
            json.dumps([{"filename": bad_fname, "location": {"row": 5}, "code": "F401", "message": "unused"}]),
        )
        rf_bad_fn = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
        assert rf_bad_fn["ok"] is False and rf_bad_fn["status"] == "FAIL", bad_fname
        assert rf_bad_fn["legacy_count"] == 0, bad_fname
        assert any("missing/invalid filename" in e for e in rf_bad_fn["errors"]), bad_fname

    # Ruff exit 1 with zero findings and zero errors -> EXEC_ERROR
    _stub_exec(1, "[]", "ruff fatal stderr")
    rf_rc1 = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert rf_rc1["ok"] is False and rf_rc1["status"] == "EXEC_ERROR"

    # Bandit exit 1 with zero findings and zero errors -> EXEC_ERROR
    _stub_exec(1, json.dumps({"results": [], "errors": []}), "bandit fatal stderr")
    bd_rc1 = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
    assert bd_rc1["ok"] is False and bd_rc1["status"] == "EXEC_ERROR"

    # Semgrep whitespace-only path -> FAIL closed (not legacy), and exit 1 with zero findings -> EXEC_ERROR
    _stub_exec(
        1,
        json.dumps({
            "results": [{"path": "   ", "start": {"line": 5}, "end": {"line": 5}, "check_id": "r", "extra": {"severity": "ERROR", "message": "m"}}],
            "errors": [],
        }),
    )
    sg_ws = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=REPO_ROOT / "ci/semgrep/python_security.yml",
        files=["a.py"],
        repo_root=tmp_path,
        added_by_file={"a.py": {1}},
    )
    assert sg_ws["ok"] is False and sg_ws["status"] == "FAIL"
    assert sg_ws["legacy_count"] == 0
    assert any("missing/invalid path" in e for e in sg_ws["errors"])

    _stub_exec(1, json.dumps({"results": [], "errors": []}), "semgrep fatal stderr")
    sg_rc1 = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=REPO_ROOT / "ci/semgrep/python_security.yml",
        files=["a.py"],
        repo_root=tmp_path,
        added_by_file={"a.py": {1}},
    )
    assert sg_rc1["ok"] is False and sg_rc1["status"] == "EXEC_ERROR"

    # Bandit missing/empty/non-string filename -> FAIL closed (not legacy)
    for bad_fname in (None, "", "   ", 123):
        _stub_exec(
            1,
            json.dumps({
                "results": [{"filename": bad_fname, "line_number": 5, "test_id": "B602", "issue_severity": "HIGH", "issue_text": "shell"}],
                "errors": [],
            }),
        )
        bd_bad_fn = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {1}}, tmp_path)
        assert bd_bad_fn["ok"] is False and bd_bad_fn["status"] == "FAIL", bad_fname
        assert bd_bad_fn["legacy_count"] == 0, bad_fname
        assert any("missing/invalid filename" in e for e in bd_bad_fn["errors"]), bad_fname


def test_categorize_files_cpp20_extensions() -> None:
    cats = gate0_sast.categorize_files(["a.cpp", "b.cc", "c.cxx", "d.h", "e.hpp", "f.mm"])
    assert cats["cpp20"] == ["a.cpp", "b.cc", "c.cxx", "d.h", "e.hpp"]
    assert cats["objcxx"] == ["f.mm"]


def test_suppression_patterns_ruff_nolint_block_and_dual_same_line() -> None:
    cases = [
        ("python_noqa", "x = 1  # ruff: " + "no" + "qa: F401"),
        ("python_noqa", "# ruff:" + "no" + "qa"),
        ("python_noqa", "# flake8: " + "no" + "qa"),
        ("cpp_nolint", "// " + "NOL" + "INTBEGIN(bugprone-*)"),
        ("cpp_nolint", "// " + "NOL" + "INTEND(bugprone-*)"),
        ("cpp_nolint", "int x = 1; /* " + "NOL" + "INT */"),
        ("cpp_nolint", "int x = 1; /* foo " + "NOL" + "INT */"),
        ("cpp_nolint", "int x = 1; // foo " + "NOL" + "INT"),
        ("cpp_nolint", "/* " + "NOL" + "INTBEGIN */"),
        ("cpp_nolint", "/* " + "NOL" + "INTEND */"),
        ("cpp_nolintnextline", "/* " + "NOL" + "INT" + "NEXTLINE */"),
        ("cppcheck_suppress", "/* " + "cppcheck-" + "suppress memleak */"),
    ]
    for idx, (expected_rule, line) in enumerate(cases):
        res = gate0_sast.audit_inline_suppressions([(f"f_{idx}.cpp", 1, line)], [], [])
        assert res["ok"] is False, line
        assert res["suppressions_detected"] == 1, line
        assert len(res["errors"]) == 1, line
        assert expected_rule in res["errors"][0], (expected_rule, res["errors"][0])

    # Dual NOLINTNEXTLINE + NOLINT on the same line must both be detected
    dual_line = "// " + "NOL" + "INT" + "NEXTLINE  /* " + "NOL" + "INT */"
    dual_res = gate0_sast.audit_inline_suppressions([("dual.cpp", 3, dual_line)], [], [])
    assert dual_res["ok"] is False
    assert dual_res["suppressions_detected"] == 2
    assert len(dual_res["errors"]) == 2
    assert any("cpp_nolintnextline" in e for e in dual_res["errors"])
    assert any("cpp_nolint " in e for e in dual_res["errors"])

    # Closed block comment followed by prose/string literal must NOT false-positive
    safe_lines = [
        '/* note */ const char *msg = "do not use ' + "NOL" + 'INT";',
        '/* doc */ const char *msg = "' + "cppcheck-" + 'suppress";',
    ]
    for idx, line in enumerate(safe_lines):
        res_safe = gate0_sast.audit_inline_suppressions([(f"safe_{idx}.cpp", 1, line)], [], [])
        assert res_safe["ok"] is True, (line, res_safe)
        assert res_safe["suppressions_detected"] == 0, (line, res_safe)

    # Second block comment on same line containing NOLINT must still be caught
    second_comment = "/* ok */ /* foo " + "NOL" + "INT */"
    res_second = gate0_sast.audit_inline_suppressions([("second.cpp", 1, second_comment)], [], [])
    assert res_second["ok"] is False and res_second["suppressions_detected"] == 1


def test_parse_diff_added_lines_hunk_state_machine_and_non_utf8(tmp_path: Path) -> None:
    # Added line starting with "++ /dev/null" inside a hunk must NOT reset cur_file
    hijack_diff = (
        "diff --git a/src/foo.cpp b/src/foo.cpp\n"
        "--- a/src/foo.cpp\n"
        "+++ b/src/foo.cpp\n"
        "@@ -1,0 +2,2 @@ int main()\n"
        "+++ /dev/null\n"
        "+int x = 1; // " + "NOL" + "INT\n"
    )
    parsed = gate0_sast._parse_diff_added_lines(hijack_diff)
    assert parsed == [
        ("src/foo.cpp", 2, "++ /dev/null"),
        ("src/foo.cpp", 3, "int x = 1; // " + "NOL" + "INT"),
    ]
    sup = gate0_sast.audit_inline_suppressions(parsed, [], [])
    assert sup["ok"] is False and sup["suppressions_detected"] == 1

    # Non-UTF-8 bytes in a real git repo diff must not crash _git_added_lines
    git_bin = shutil.which("git") or "/usr/bin/git"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([git_bin, "init", "-q"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.email", "ci@test.local"], cwd=repo, check=True)
    subprocess.run([git_bin, "config", "user.name", "CI"], cwd=repo, check=True)
    target = repo / "latin.cpp"
    target.write_bytes(b"int a = 1;\n")
    subprocess.run([git_bin, "add", "latin.cpp"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base_sha = subprocess.check_output([git_bin, "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    target.write_bytes(b"int a = 1;\n// bad utf8 \xff\xfe // " + b"NOL" + b"INT\n")
    subprocess.run([git_bin, "add", "latin.cpp"], cwd=repo, check=True)
    subprocess.run([git_bin, "commit", "-q", "-m", "nonutf8"], cwd=repo, check=True)
    added = gate0_sast._git_added_lines(repo, base_sha, "HEAD")
    assert len(added) == 1 and added[0][0] == "latin.cpp"
    sup_utf8 = gate0_sast.audit_inline_suppressions(added, [], [])
    assert sup_utf8["ok"] is False and sup_utf8["suppressions_detected"] == 1


def test_mypy_diff_scoped_unit_cases(monkeypatch, tmp_path: Path) -> None:
    def _stub_exec(rc: int, stdout: str, stderr: str = "") -> None:
        monkeypatch.setattr(
            gate0_sast,
            "_execute_binary",
            lambda **_kwargs: (
                "/usr/bin/mypy",
                subprocess.CompletedProcess(args=["mypy"], returncode=rc, stdout=stdout, stderr=stderr),
                None,
            ),
        )

    # Legacy line-numbered error + note -> PASS
    _stub_exec(
        1,
        "a.py:10: error: Incompatible types [assignment]\n"
        "a.py:10: note: See docs for details\n",
    )
    r_legacy = gate0_sast._run_mypy_diff_scoped(["a.py"], {"a.py": {20}}, tmp_path)
    assert r_legacy["ok"] is True
    assert r_legacy["legacy_count"] == 1
    assert r_legacy["new_count"] == 0

    # New line-numbered error on added line -> FAIL
    _stub_exec(1, "a.py:20: error: Name 'x' is not defined [name-defined]\n")
    r_new = gate0_sast._run_mypy_diff_scoped(["a.py"], {"a.py": {20}}, tmp_path)
    assert r_new["ok"] is False
    assert r_new["new_count"] == 1

    # Exit != 0 with 0 parsed errors (note only) -> EXEC_ERROR
    _stub_exec(2, "a.py:10: note: Only a note\n", "fatal internal crash")
    r_exec = gate0_sast._run_mypy_diff_scoped(["a.py"], {"a.py": {20}}, tmp_path)
    assert r_exec["ok"] is False and r_exec["status"] == "EXEC_ERROR"

    # Line-less/global error alongside a legacy line-numbered error -> FAIL closed as new
    for global_line in (
        "foo.py: error: Duplicate module named 'foo'",
        "foo.py: error: bad: note: trailing detail",
        "pyproject.toml: error: Error constructing plugin instance",
        "mypy: error: invalid config option",
        "mypy: error: invalid option: note: see docs",
        "mypy: configuration failure without error prefix",
    ):
        _stub_exec(
            1,
            "a.py:10: error: Legacy issue [assignment]\n"
            "a.py:10: note: error: should be ignored inside note\n"
            f"{global_line}\n",
        )
        r_glob = gate0_sast._run_mypy_diff_scoped(["a.py"], {"a.py": {20}}, tmp_path)
        assert r_glob["ok"] is False, global_line
        assert r_glob["status"] == "FAIL", global_line
        assert r_glob["legacy_count"] == 1, global_line
        assert r_glob["new_count"] == 1, global_line

    # Verify exact mypy invocation argv includes --explicit-package-bases
    seen_cmd: list[str] = []

    def _capture_exec(**kwargs):
        seen_cmd.extend(kwargs["build_cmd"]("/usr/bin/mypy"))
        return (
            "/usr/bin/mypy",
            subprocess.CompletedProcess(args=list(seen_cmd), returncode=0, stdout="", stderr=""),
            None,
        )

    monkeypatch.setattr(gate0_sast, "_execute_binary", _capture_exec)
    r_argv = gate0_sast._run_mypy_diff_scoped(["omlx/a.py"], {"omlx/a.py": {1}}, tmp_path)
    assert r_argv["ok"] is True
    assert seen_cmd == ["/usr/bin/mypy", "--follow-imports=silent", "--explicit-package-bases", "omlx/a.py"]


def test_pip_audit_checks_unit_cases(monkeypatch, tmp_path: Path) -> None:
    # Missing tool -> MISSING_TOOL
    r_miss = gate0_sast._run_pip_audit_checks(
        ["requirements.txt"],
        tmp_path,
        which_fn=lambda _n: None,
    )
    assert r_miss["ok"] is False and r_miss["status"] == "MISSING_TOOL"

    # Clean pass
    monkeypatch.setattr(
        gate0_sast.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=["pip-audit"], returncode=0, stdout="No known vulnerabilities found", stderr=""),
    )
    r_ok = gate0_sast._run_pip_audit_checks(
        ["requirements.txt"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_ok["ok"] is True and r_ok["status"] == "PASS"

    # Vulnerability found (exit 1) -> FAIL
    monkeypatch.setattr(
        gate0_sast.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=["pip-audit"], returncode=1, stdout="Found 1 known vulnerability", stderr=""),
    )
    r_vuln = gate0_sast._run_pip_audit_checks(
        ["pyproject.toml"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_vuln["ok"] is False and r_vuln["status"] == "FAIL"
    assert any("exited 1" in e for e in r_vuln["errors"])

    # Subdirectory lockfile scans its parent directory (not only repo_root)
    seen_cmds: list[list[str]] = []

    def _record_ok(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="No known vulnerabilities found", stderr="")

    monkeypatch.setattr(gate0_sast.subprocess, "run", _record_ok)
    r_sub = gate0_sast._run_pip_audit_checks(
        ["subpkg/uv.lock"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_sub["ok"] is True and r_sub["status"] == "PASS"
    assert seen_cmds == [["/usr/bin/pip-audit", "--locked", str(tmp_path / "subpkg")]]

    # Exact command shapes: requirements.txt, pyproject.toml (no --locked), and dedup with uv.lock
    seen_cmds.clear()
    r_req = gate0_sast._run_pip_audit_checks(
        ["requirements.txt"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_req["ok"] is True and r_req["status"] == "PASS"
    assert seen_cmds == [
        [
            "/usr/bin/pip-audit",
            "-r",
            "requirements.txt",
            "--disable-pip",
            "--no-deps",
            "--ignore-vuln",
            "CVE-2026-137940",
        ]
    ]

    seen_cmds.clear()
    r_proj = gate0_sast._run_pip_audit_checks(
        ["pyproject.toml"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_proj["ok"] is True and r_proj["status"] == "PASS"
    assert seen_cmds == [["/usr/bin/pip-audit", str(tmp_path)]]

    seen_cmds.clear()
    r_dedup = gate0_sast._run_pip_audit_checks(
        ["pyproject.toml", "uv.lock"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_dedup["ok"] is True and r_dedup["status"] == "PASS"
    assert seen_cmds == [["/usr/bin/pip-audit", "--locked", str(tmp_path)]]

    # Exec error (OSError) -> EXEC_ERROR
    def _raise_os(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise OSError("network sandbox error")

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_os)
    r_err = gate0_sast._run_pip_audit_checks(
        ["uv.lock"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_err["ok"] is False and r_err["status"] == "EXEC_ERROR"
    assert any("network sandbox error" in e for e in r_err["errors"])

    # TimeoutExpired -> EXEC_ERROR
    def _raise_timeout(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["pip-audit"], timeout=300)

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_timeout)
    r_to = gate0_sast._run_pip_audit_checks(
        ["uv.lock"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/pip-audit",
    )
    assert r_to["ok"] is False and r_to["status"] == "EXEC_ERROR"


def test_ruby_syntax_check_unit_cases(monkeypatch, tmp_path: Path) -> None:
    # Missing tool -> MISSING_TOOL
    r_miss = gate0_sast._run_ruby_syntax_check(
        ["Formula/omlx.rb"],
        tmp_path,
        which_fn=lambda _n: None,
    )
    assert r_miss["ok"] is False and r_miss["status"] == "MISSING_TOOL"

    # Pass
    monkeypatch.setattr(
        gate0_sast.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=["ruby"], returncode=0, stdout="Syntax OK", stderr=""),
    )
    r_ok = gate0_sast._run_ruby_syntax_check(
        ["Formula/omlx.rb"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/ruby",
    )
    assert r_ok["ok"] is True and r_ok["status"] == "PASS"

    # Syntax fail
    monkeypatch.setattr(
        gate0_sast.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=["ruby"], returncode=1, stdout="", stderr="syntax error"),
    )
    r_fail = gate0_sast._run_ruby_syntax_check(
        ["Formula/omlx.rb"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/ruby",
    )
    assert r_fail["ok"] is False and r_fail["status"] == "FAIL"

    # Timeout -> structured EXEC_ERROR
    def _raise_timeout(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["ruby", "-c"], timeout=60)

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_timeout)
    r_to = gate0_sast._run_ruby_syntax_check(
        ["Formula/omlx.rb"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/ruby",
    )
    assert r_to["ok"] is False and r_to["status"] == "EXEC_ERROR"
    assert any("timed out" in e for e in r_to["errors"])

    # OSError -> structured EXEC_ERROR
    def _raise_os(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise OSError("bad ruby exec")

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_os)
    r_os = gate0_sast._run_ruby_syntax_check(
        ["Formula/omlx.rb"],
        tmp_path,
        which_fn=lambda _n: "/usr/bin/ruby",
    )
    assert r_os["ok"] is False and r_os["status"] == "EXEC_ERROR"
    assert any("bad ruby exec" in e for e in r_os["errors"])


def test_semgrep_all_rules_non_vacuous(tmp_path: Path) -> None:
    sg_dir = REPO_ROOT / "ci/semgrep"

    # 1. objcxx_metal_safety.yml: unchecked malloc (>10 lines apart) & (void)posix_memalign
    filler = "\n".join(f"    int pad_{i} = {i};" for i in range(14))
    cpp_content = (
        "#include <cstdlib>\n"
        "void f(void **out) {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        f"{filler}\n"
        "    buf[0] = 42;\n"
        "    (void)posix_memalign(out, 64, 128);\n"
        "}\n"
    )
    cpp_file = tmp_path / "sample.cpp"
    cpp_file.write_text(cpp_content, encoding="utf-8")
    cpp_added = set(range(1, len(cpp_content.splitlines()) + 1))
    res_cpp = gate0_sast._run_semgrep_pack(
        check_name="semgrep_cpp20",
        rule_file=sg_dir / "objcxx_metal_safety.yml",
        files=["sample.cpp"],
        repo_root=tmp_path,
        added_by_file={"sample.cpp": cpp_added},
    )
    assert res_cpp["ok"] is False, res_cpp
    assert any("omlx-objcxx-unchecked-malloc" in e for e in res_cpp["errors"]), res_cpp
    assert any("omlx-objcxx-unchecked-posix-memalign" in e for e in res_cpp["errors"]), res_cpp

    # 1b. Unbraced null checks (single-line, multi-line, NULL/abort/std::abort, guarded write) must NOT false-positive
    cpp_clean_content = (
        "#include <cstdlib>\n"
        "void f_ok() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (buf == nullptr) return;\n"
        "    buf[0] = 42;\n"
        "}\n"
        "void f_ok_multiline() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (buf == nullptr)\n"
        "        return;\n"
        "    buf[0] = 42;\n"
        "}\n"
        "void f_ok_abort() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (buf == NULL) abort();\n"
        "    buf[0] = 42;\n"
        "}\n"
        "void f_ok_std_abort() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (!buf) std::abort();\n"
        "    buf[0] = 42;\n"
        "}\n"
        "void f_ok_guarded() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (buf) buf[0] = 42;\n"
        "}\n"
        "int f_ok_ret() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    if (!buf) return -1;\n"
        "    buf[0] = 7;\n"
        "    return 0;\n"
        "}\n"
    )
    cpp_clean = tmp_path / "sample_clean.cpp"
    cpp_clean.write_text(cpp_clean_content, encoding="utf-8")
    res_cpp_clean = gate0_sast._run_semgrep_pack(
        check_name="semgrep_cpp20",
        rule_file=sg_dir / "objcxx_metal_safety.yml",
        files=["sample_clean.cpp"],
        repo_root=tmp_path,
        added_by_file={"sample_clean.cpp": set(range(1, len(cpp_clean_content.splitlines()) + 1))},
    )
    assert res_cpp_clean["ok"] is True, res_cpp_clean

    # 1c. Dereference BEFORE null check must STILL be caught
    cpp_late_check = (
        "#include <cstdlib>\n"
        "void f_bad() {\n"
        "    int *buf = malloc(16 * sizeof(int));\n"
        "    buf[0] = 1;\n"
        "    if (buf == nullptr) return;\n"
        "}\n"
    )
    cpp_bad_late = tmp_path / "sample_late.cpp"
    cpp_bad_late.write_text(cpp_late_check, encoding="utf-8")
    res_cpp_late = gate0_sast._run_semgrep_pack(
        check_name="semgrep_cpp20",
        rule_file=sg_dir / "objcxx_metal_safety.yml",
        files=["sample_late.cpp"],
        repo_root=tmp_path,
        added_by_file={"sample_late.cpp": set(range(1, len(cpp_late_check.splitlines()) + 1))},
    )
    assert res_cpp_late["ok"] is False, res_cpp_late
    assert any("omlx-objcxx-unchecked-malloc" in e for e in res_cpp_late["errors"]), res_cpp_late

    # 2. metal41_agx3.yml: fast math pragma & metal::fast:: namespace call
    metal_content = (
        "#pragma clang fp contract(fast)\n"
        "kernel void k(device float *o) {\n"
        "    o[0] = metal::fast::exp(o[0]);\n"
        "}\n"
    )
    metal_file = tmp_path / "sample.metal"
    metal_file.write_text(metal_content, encoding="utf-8")
    res_metal = gate0_sast._run_semgrep_pack(
        check_name="semgrep_metal41",
        rule_file=sg_dir / "metal41_agx3.yml",
        files=["sample.metal"],
        repo_root=tmp_path,
        added_by_file={"sample.metal": {1, 2, 3, 4}},
    )
    assert res_metal["ok"] is False, res_metal
    assert any("omlx-metal-unsafe-fast-math-pragma" in e for e in res_metal["errors"]), res_metal
    assert any("omlx-metal-unsafe-fast-namespace-math" in e for e in res_metal["errors"]), res_metal

    # 3. js_security.yml: eval, new Function, document.write
    js_content = (
        "function run(x) {\n"
        "    " + "ev" + "al(x);\n"
        "    const fn = new " + "Func" + "tion('return 1');\n"
        "    docu" + "ment.write(x);\n"
        "    return fn();\n"
        "}\n"
    )
    js_file = tmp_path / "sample.js"
    js_file.write_text(js_content, encoding="utf-8")
    res_js = gate0_sast._run_semgrep_pack(
        check_name="semgrep_js",
        rule_file=sg_dir / "js_security.yml",
        files=["sample.js"],
        repo_root=tmp_path,
        added_by_file={"sample.js": {1, 2, 3, 4, 5, 6}},
    )
    assert res_js["ok"] is False, res_js
    assert any("omlx-js-eval" in e for e in res_js["errors"]), res_js
    assert any("omlx-js-new-function" in e for e in res_js["errors"]), res_js
    assert any("omlx-js-document-write" in e for e in res_js["errors"]), res_js

    # 4. python_security.yml: yaml unsafe load, pickle loads, bare except pass, hardcoded secret, cmd injection
    py_content = (
        "import os\n"
        "import pickle\n"
        "import yaml\n"
        "def bad(data, cmd):\n"
        "    yaml.unsafe_load(data)\n"
        "    yaml.load_all(data)\n"
        "    pickle.loads(data)\n"
        "    try:\n"
        "        os.system(cmd)\n"
        "    except:\n"
        "        pass\n"
        "    api_key = '" + "super_real_value_12345" + "'\n"
        "    return api_key\n"
    )
    py_file = tmp_path / "sample.py"
    py_file.write_text(py_content, encoding="utf-8")
    res_py = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=sg_dir / "python_security.yml",
        files=["sample.py"],
        repo_root=tmp_path,
        added_by_file={"sample.py": set(range(1, len(py_content.splitlines()) + 1))},
    )
    assert res_py["ok"] is False, res_py
    for expected_rule in (
        "omlx-py-yaml-unsafe-load",
        "omlx-py-pickle-loads",
        "omlx-py-bare-except-pass",
        "omlx-py-hardcoded-secret",
        "omlx-py-subprocess-command-injection",
    ):
        assert any(expected_rule in e for e in res_py["errors"]), (expected_rule, res_py["errors"])

    # 4b. yaml.load_all with explicit SafeLoader / CSafeLoader must pass cleanly
    py_yaml_pos = tmp_path / "yaml_load_all_bad.py"
    py_yaml_pos.write_text("import yaml\nlist(yaml.load_all(data))\n", encoding="utf-8")
    res_yaml_pos = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=sg_dir / "python_security.yml",
        files=["yaml_load_all_bad.py"],
        repo_root=tmp_path,
        added_by_file={"yaml_load_all_bad.py": {1, 2}},
    )
    assert res_yaml_pos["ok"] is False, res_yaml_pos
    assert any("omlx-py-yaml-unsafe-load" in e for e in res_yaml_pos["errors"]), res_yaml_pos

    py_yaml_safe = tmp_path / "yaml_load_all_safe.py"
    py_yaml_safe.write_text(
        "from yaml import CSafeLoader, SafeLoader\n"
        "import yaml\n"
        "def ok(data):\n"
        "    list(yaml.load_all(data, Loader=SafeLoader))\n"
        "    list(yaml.load_all(data, Loader=CSafeLoader))\n"
        "    yaml.load(stream=data, Loader=yaml.SafeLoader)\n"
        "    list(yaml.load_all(stream=data, Loader=SafeLoader))\n",
        encoding="utf-8",
    )
    res_yaml_safe = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=sg_dir / "python_security.yml",
        files=["yaml_load_all_safe.py"],
        repo_root=tmp_path,
        added_by_file={"yaml_load_all_safe.py": {1, 2, 3, 4, 5, 6, 7}},
    )
    assert res_yaml_safe["ok"] is True, res_yaml_safe
    assert res_yaml_safe["new_count"] == 0, res_yaml_safe

    # 4c. Keyword stream= calls without SafeLoader must be caught
    kw_cases = (
        ("yaml_kw_load.py", "import yaml\nyaml.load(stream=data)\n"),
        ("yaml_kw_load_all.py", "import yaml\nlist(yaml.load_all(stream=data))\n"),
    )
    for fname, snippet in kw_cases:
        (tmp_path / fname).write_text(snippet, encoding="utf-8")
    kw_names = [fname for fname, _ in kw_cases]
    res_kw = gate0_sast._run_semgrep_pack(
        check_name="semgrep_python",
        rule_file=sg_dir / "python_security.yml",
        files=kw_names,
        repo_root=tmp_path,
        added_by_file={fname: {1, 2} for fname in kw_names},
    )
    assert res_kw["ok"] is False, (kw_names, res_kw)
    assert res_kw["status"] == "FAIL", (kw_names, res_kw)
    assert res_kw["new_count"] >= len(kw_names), (kw_names, res_kw)
    for fname in kw_names:
        assert any(
            e.startswith(f"{fname}:") and "omlx-py-yaml-unsafe-load" in e
            for e in res_kw["errors"]
        ), (fname, res_kw)


def test_gate6_json_payload_includes_sast_booleans(monkeypatch, tmp_path: Path) -> None:
    ad = tmp_path / "artifacts"
    ad.mkdir()
    g0_gl = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    g0_cpu = {
        "overall_ok": True,
        "mode": "cross-platform",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g0_macos = {
        "overall_ok": True,
        "mode": "macos-native",
        "checks": {"suppression_audit": {"ok": True, "skipped": False}},
        "failures": [],
    }
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True, "skipped": False},
        "py_compile": {"ok": True, "skipped": False, "checked": 1},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 18},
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
    g5 = {"overall_ok": True, "total_online_cores": 106, "estimated_speedup_vs_mac_studio_only": 2.5, "online_nodes": []}

    for name, obj in (
        ("gate0_gitleaks.json", g0_gl),
        ("gate0_sast_cpu.json", g0_cpu),
        ("gate0_sast_macos.json", g0_macos),
        ("gate1_unit_compile.json", g1),
        ("gate1_metal41_objcxx.json", g1_native),
        ("gate1b_coverage_proof_gap.json", g1b_cov),
        ("gate2_bench_kld.json", g2),
        ("gate3_review.json", g3),
        ("gate4_mutations.json", g4),
        ("gate5_fleet_plan.json", g5),
    ):
        (ad / name).write_text(json.dumps(obj), encoding="utf-8")

    out_md = tmp_path / "ci_merge_report.md"
    out_json = tmp_path / "ci_merge_report.json"
    monkeypatch.setattr(generate_merge_report, "REPO_ROOT", REPO_ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_merge_report.py",
            "--artifacts-dir",
            str(ad),
            "--out",
            str(out_md),
            "--out-json",
            str(out_json),
        ],
    )
    rc = generate_merge_report.main()
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["gate0_gitleaks_ok"] is True
    assert payload["gate0_sast_cpu_ok"] is True
    assert payload["gate0_sast_macos_ok"] is True
    assert payload["gate1b_cov_ok"] is True
    assert payload["overall_ok"] is True

    # Failed SAST CPU artifact must flip gate0_sast_cpu_ok to False in JSON payload
    (ad / "gate0_sast_cpu.json").write_text(
        json.dumps({**g0_cpu, "overall_ok": False, "failures": ["ruff: err"]}),
        encoding="utf-8",
    )
    rc_fail = generate_merge_report.main()
    assert rc_fail == 0
    payload_fail = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload_fail["gate0_sast_cpu_ok"] is False
    assert payload_fail["gate0_sast_macos_ok"] is True
    assert payload_fail["gate1b_cov_ok"] is True
    assert payload_fail["gates_1_to_5_ok"] is False
    assert payload_fail["overall_ok"] is False


def test_categorize_files_all_languages_and_exclusions() -> None:
    cats = gate0_sast.categorize_files(
        [
            "requirements.txt",
            "pyproject.toml",
            "uv.lock",
            "scripts/check.sh",
            "configs/app.yaml",
            ".github/workflows/ci.yml",
            "Sources/App.swift",
            "Dockerfile",
            "Dockerfile.dev",
            "Formula/omlx.rb",
            "web/vendor/lib.js",
            "ui/node_modules/pkg/index.js",
            "web/app.js",
        ]
    )
    assert cats["python_deps"] == ["requirements.txt", "pyproject.toml", "uv.lock"]
    assert cats["shell"] == ["scripts/check.sh"]
    assert cats["yaml"] == ["configs/app.yaml", ".github/workflows/ci.yml"]
    assert cats["gh_workflows"] == [".github/workflows/ci.yml"]
    assert cats["swift"] == ["Sources/App.swift"]
    assert cats["dockerfile"] == ["Dockerfile", "Dockerfile.dev"]
    assert cats["ruby"] == ["Formula/omlx.rb"]
    assert cats["js"] == ["web/app.js"]


def test_execute_binary_timeout_and_oserror(monkeypatch, tmp_path: Path) -> None:
    def _raise_timeout(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["/usr/bin/fake"], timeout=7)

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_timeout)
    binary_to, res_to, err_to = gate0_sast._execute_binary(
        check_name="fake_timeout",
        tool_name="fake",
        files=["a.py"],
        build_cmd=lambda b: [b, "a.py"],
        repo_root=tmp_path,
        timeout_s=7,
        which_fn=lambda _n: "/usr/bin/fake",
    )
    assert binary_to == "/usr/bin/fake"
    assert res_to is None
    assert err_to is not None
    assert err_to["ok"] is False
    assert err_to["status"] == "TIMEOUT"
    assert any("timed out after 7s" in e for e in err_to["errors"])

    def _raise_os(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise OSError("permission denied")

    monkeypatch.setattr(gate0_sast.subprocess, "run", _raise_os)
    binary_os, res_os, err_os = gate0_sast._execute_binary(
        check_name="fake_os",
        tool_name="fake",
        files=["a.py"],
        build_cmd=lambda b: [b, "a.py"],
        repo_root=tmp_path,
        which_fn=lambda _n: "/usr/bin/fake",
    )
    assert binary_os == "/usr/bin/fake"
    assert res_os is None
    assert err_os is not None
    assert err_os["ok"] is False
    assert err_os["status"] == "EXEC_ERROR"
    assert any("permission denied" in e for e in err_os["errors"])


def test_load_allowlist_all_error_paths(tmp_path: Path) -> None:
    now = dt.datetime(2026, 12, 22, 12, 0, 0, tzinfo=dt.timezone.utc)
    valid_hash = gate0_sast.compute_line_hash("x = 1")

    # Missing file
    entries, errs = gate0_sast.load_allowlist(tmp_path / "missing.json", now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "missing SAST allowlist file" in errs[0]

    # Non-dict JSON root
    list_root = tmp_path / "list_root.json"
    list_root.write_text("[]", encoding="utf-8")
    entries, errs = gate0_sast.load_allowlist(list_root, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "root must be a JSON object" in errs[0]

    # Non-list entries
    bad_entries = tmp_path / "bad_entries.json"
    bad_entries.write_text(json.dumps({"schema_version": 1, "entries": {}}), encoding="utf-8")
    entries, errs = gate0_sast.load_allowlist(bad_entries, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "'entries' must be a list" in errs[0]

    # bool schema_version (True must not compare equal to 1)
    bool_schema = tmp_path / "bool_schema.json"
    bool_schema.write_text(json.dumps({"schema_version": True, "entries": []}), encoding="utf-8")
    entries, errs = gate0_sast.load_allowlist(bool_schema, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "schema_version must be 1" in errs[0]

    # Non-dict entry
    nondict_entry = tmp_path / "nondict_entry.json"
    nondict_entry.write_text(json.dumps({"schema_version": 1, "entries": ["bad"]}), encoding="utf-8")
    entries, errs = gate0_sast.load_allowlist(nondict_entry, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "must be an object" in errs[0]

    # Invalid 64-char hex line_hash
    bad_hash_al = _write_allowlist(
        tmp_path / "bad_hash.json",
        [
            {
                "path": "omlx/a.py",
                "rule_id": "python_noqa",
                "line_hash": "not-a-sha256",
                "justification": "test",
                "expires_utc": "2027-01-15T00:00:00Z",
            }
        ],
    )
    entries, errs = gate0_sast.load_allowlist(bad_hash_al, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "64-char SHA-256 hex" in errs[0]

    # Naive expires_utc (missing timezone)
    naive_ts_al = _write_allowlist(
        tmp_path / "naive_ts.json",
        [
            {
                "path": "omlx/a.py",
                "rule_id": "python_noqa",
                "line_hash": valid_hash,
                "justification": "test",
                "expires_utc": "2027-01-15T00:00:00",
            }
        ],
    )
    entries, errs = gate0_sast.load_allowlist(naive_ts_al, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "timezone" in errs[0]

    # Invalid expires_utc format
    invalid_ts_al = _write_allowlist(
        tmp_path / "invalid_ts.json",
        [
            {
                "path": "omlx/a.py",
                "rule_id": "python_noqa",
                "line_hash": valid_hash,
                "justification": "test",
                "expires_utc": "not-a-timestamp",
            }
        ],
    )
    entries, errs = gate0_sast.load_allowlist(invalid_ts_al, now_utc=now)
    assert entries == [] and len(errs) == 1
    assert "invalid expires_utc" in errs[0]


def test_run_gate0_sast_dispatch_and_invalid_mode(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported mode"):
        gate0_sast.run_gate0_sast(mode="invalid-mode", base_sha="HEAD")

    changed = [
        "Sources/App.swift",
        ".github/workflows/ci.yml",
        "Dockerfile",
        "cfg.yaml",
        "src/a.cpp",
    ]
    monkeypatch.setattr(gate0_sast, "_git_changed_files", lambda *_a: list(changed))
    monkeypatch.setattr(
        gate0_sast,
        "_git_added_lines",
        lambda *_a: [(path, 1, "clean line") for path in changed],
    )

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        out = json.dumps({"results": [], "errors": []}) if "semgrep" in cmd[0] else ""
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(gate0_sast.subprocess, "run", _fake_run)

    def _fake_which(name: str) -> str:
        return f"/fake/bin/{name}"

    al_path = REPO_ROOT / "ci/sast_allowlist.json"
    sg_dir = REPO_ROOT / "ci/semgrep"

    cpu_rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha="base",
        repo_root=tmp_path,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
        which_fn=_fake_which,
    )
    assert cpu_rep["overall_ok"] is True
    assert cpu_rep["deferred_to_macos_native"] == ["Sources/App.swift"]
    assert "swiftlint" not in cpu_rep["checks"]
    assert "swiftlint" in cpu_rep["not_applicable_analyzers"]
    for chk_name in ("yamllint", "actionlint", "hadolint", "cppcheck", "semgrep_cpp20"):
        assert cpu_rep["checks"][chk_name]["status"] == "PASS", chk_name

    assert ["/fake/bin/actionlint", ".github/workflows/ci.yml"] in seen_cmds
    assert ["/fake/bin/hadolint", "Dockerfile"] in seen_cmds
    assert [
        "/fake/bin/yamllint",
        "-d",
        gate0_sast.YAMLLINT_CONFIG,
        ".github/workflows/ci.yml",
        "cfg.yaml",
    ] in seen_cmds
    assert [
        "/fake/bin/cppcheck",
        "--language=c++",
        "--std=c++20",
        "-U__METAL_VERSION__",
        "-U__OBJC__",
        "-D__builtin_available(...)=__omlx_builtin_available()",
        "--enable=warning,style,performance,portability",
        "--check-level=exhaustive",
        "--error-exitcode=1",
        "src/a.cpp",
    ] in seen_cmds

    seen_cmds.clear()
    mac_rep = gate0_sast.run_gate0_sast(
        mode="macos-native",
        base_sha="base",
        repo_root=tmp_path,
        allowlist_path=al_path,
        semgrep_dir=sg_dir,
        which_fn=_fake_which,
    )
    assert mac_rep["overall_ok"] is True
    assert mac_rep["deferred_to_macos_native"] == []
    assert mac_rep["checks"]["swiftlint"]["status"] == "PASS"
    assert ["/fake/bin/swiftlint", "lint", "--strict", "Sources/App.swift"] in seen_cmds


def test_ruff_and_bandit_multiline_spans_and_invalid_ranges(monkeypatch, tmp_path: Path) -> None:
    def _stub_exec(rc: int, stdout: str, stderr: str = "") -> None:
        def _fake_exec(**kwargs: Any) -> Any:
            cmd = kwargs["build_cmd"]("/usr/bin/fake") if "build_cmd" in kwargs else ["fake"]
            if kwargs.get("tool_name") == "bandit" and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text(stdout, encoding="utf-8")
            return (
                "/usr/bin/fake",
                subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=stdout, stderr=stderr),
                None,
            )

        monkeypatch.setattr(gate0_sast, "_execute_binary", _fake_exec)

    # Ruff: multi-line span (row=5, end_location.row=8) with added line 7 fails closed
    ruff_multiline = json.dumps([
        {
            "filename": "a.py",
            "location": {"row": 5, "column": 1},
            "end_location": {"row": 8, "column": 10},
            "code": "SIM102",
            "message": "collapsible if",
        }
    ])
    _stub_exec(1, ruff_multiline)
    rf_hit = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {7}}, tmp_path)
    assert rf_hit["ok"] is False and rf_hit["status"] == "FAIL"
    assert rf_hit["new_count"] == 1 and rf_hit["legacy_count"] == 0

    rf_miss = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {9}}, tmp_path)
    assert rf_miss["ok"] is True and rf_miss["new_count"] == 0 and rf_miss["legacy_count"] == 1

    # Ruff: invalid end_location or end_location.row fails closed as new finding
    bad_ends: tuple[object, ...] = (None, "bad", [], {"row": 0}, {"row": -2}, {"row": True}, {"row": "8"}, {"row": None})
    for bad_end in bad_ends:
        _stub_exec(
            1,
            json.dumps([
                {
                    "filename": "a.py",
                    "location": {"row": 5},
                    "end_location": bad_end,
                    "code": "SIM102",
                    "message": "bad end",
                }
            ]),
        )
        rf_bad = gate0_sast._run_ruff_diff_scoped(["a.py"], {"a.py": {99}}, tmp_path)
        assert rf_bad["ok"] is False and rf_bad["status"] == "FAIL", bad_end
        assert rf_bad["new_count"] == 1 and rf_bad["legacy_count"] == 0, bad_end

    # Bandit: multi-line line_range [5, 6, 7, 8] with added line 7 fails closed
    bd_multiline = json.dumps({
        "results": [
            {
                "filename": "a.py",
                "line_number": 5,
                "line_range": [5, 6, 7, 8],
                "test_id": "B602",
                "issue_severity": "HIGH",
                "issue_text": "subprocess call",
            }
        ],
        "errors": [],
    })
    _stub_exec(1, bd_multiline)
    bd_hit = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {7}}, tmp_path)
    assert bd_hit["ok"] is False and bd_hit["status"] == "FAIL"
    assert bd_hit["new_count"] == 1 and bd_hit["legacy_count"] == 0

    bd_miss = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {9}}, tmp_path)
    assert bd_miss["ok"] is True and bd_miss["new_count"] == 0 and bd_miss["legacy_count"] == 1

    # Bandit: invalid line_range fails closed as new finding
    bad_ranges: tuple[object, ...] = (None, "bad", {}, [5, 0], [5, -1], [5, True], [5, "7"])
    for bad_range in bad_ranges:
        _stub_exec(
            1,
            json.dumps({
                "results": [
                    {
                        "filename": "a.py",
                        "line_number": 5,
                        "line_range": bad_range,
                        "test_id": "B602",
                        "issue_severity": "HIGH",
                        "issue_text": "bad range",
                    }
                ],
                "errors": [],
            }),
        )
        bd_bad = gate0_sast._run_bandit_diff_scoped(["a.py"], {"a.py": {99}}, tmp_path)
        assert bd_bad["ok"] is False and bd_bad["status"] == "FAIL", bad_range
        assert bd_bad["new_count"] == 1 and bd_bad["legacy_count"] == 0, bad_range


def test_bandit_missing_tool_returns_err_result(tmp_path: Path) -> None:
    """Missing bandit binary returns _execute_binary err_result fail-closed."""
    bd_missing_bin = gate0_sast._run_bandit_diff_scoped(
        ["a.py"], {"a.py": {1}}, tmp_path, which_fn=lambda _name: None
    )
    assert bd_missing_bin["ok"] is False
    assert bd_missing_bin["status"] == "MISSING_TOOL"
    assert bd_missing_bin["tool"] == "bandit"


def test_multiline_cpp_block_comment_suppressions(tmp_path: Path) -> None:
    nolint_tok = "NOL" + "INT"
    nolint_next_tok = "NOL" + "INT" + "NEXTLINE"
    cppcheck_tok = "cppcheck-" + "suppress"

    # Multi-line block comment with leading '*' (no repo_root)
    star_lines = [
        ("a.cpp", 1, "/*"),
        ("a.cpp", 2, " * " + nolint_next_tok + "(bugprone-*)"),
        ("a.cpp", 3, " * " + cppcheck_tok + " memleak"),
        ("a.cpp", 4, " */"),
    ]
    res_star = gate0_sast.audit_inline_suppressions(star_lines, [], [])
    assert res_star["ok"] is False
    assert res_star["suppressions_detected"] == 2
    assert any("cpp_nolintnextline" in e for e in res_star["errors"])
    assert any("cppcheck_suppress" in e for e in res_star["errors"])

    # Multi-line block comment WITHOUT leading '*' (no repo_root)
    plain_lines = [
        ("b.cpp", 1, "/*"),
        ("b.cpp", 2, " " + nolint_tok),
        ("b.cpp", 3, " */"),
    ]
    res_plain = gate0_sast.audit_inline_suppressions(plain_lines, [], [])
    assert res_plain["ok"] is False
    assert res_plain["suppressions_detected"] == 1
    assert any("cpp_nolint " in e for e in res_plain["errors"])

    # Pre-existing untouched '/*' on line 1 with added suppression on line 2 in a real git repo
    repo = tmp_path / "block_repo"
    _init_repo(repo)
    _commit_files(
        repo,
        {
            "src/unit.cpp": "/*\n existing note\n */\nint ok() { return 0; }\n",
        },
        msg="base block comment",
    )
    prev_head = _git(repo, "rev-parse", "HEAD")
    _commit_files(
        repo,
        {
            "src/unit.cpp": (
                "/*\n"
                " " + nolint_tok + "\n"
                " existing note\n"
                " */\n"
                "/* note */ const char *msg = \"do not use " + nolint_tok + "\";\n"
                "int ok() { return 0; }\n"
            ),
        },
        msg="add suppression inside untouched block comment",
    )
    rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=prev_head,
        repo_root=repo,
        allowlist_path=REPO_ROOT / "ci/sast_allowlist.json",
        semgrep_dir=REPO_ROOT / "ci/semgrep",
    )
    sup = rep["checks"]["suppression_audit"]
    assert rep["overall_ok"] is False
    assert sup["ok"] is False
    assert sup["suppressions_detected"] == 1
    assert len(sup["errors"]) == 1
    assert "cpp_nolint at src/unit.cpp:2" in sup["errors"][0]


def test_metal41_unguarded_shift_variable_bound_and_real_shaders(tmp_path: Path) -> None:
    sg_rule = REPO_ROOT / "ci/semgrep/metal41_agx3.yml"

    pos_cases = {
        "unrelated_mask.metal": "kernel void k(device uint *o, uint v, uint x, uint shift) { uint m = x & 31; o[0] = v << shift; }\n",
        "unrelated_ternary.metal": "kernel void k(device uint *o, uint v, uint cond, uint shift) { uint a = cond ? 1 : 0; o[0] = v << shift; }\n",
        "lhs_ternary.metal": "kernel void k(device uint *o, bool flag, uint a, uint b, uint shift) { o[0] = (flag ? a : b) << shift; }\n",
        "other_var_if.metal": "kernel void k(device uint *o, uint v, uint s1, uint s2) { if (s1 < 32u) { o[0] = v << s2; } }\n",
        "mask_after_shift.metal": "kernel void k(device uint *o, uint v, uint x, uint shift) { o[0] = v << shift; shift = x & 31; }\n",
        "if_bound_100u.metal": "kernel void k(device uint *o, uint v, uint shift) { if (shift < 100u) { o[0] = v << shift; } }\n",
        "if_bound_lim.metal": "kernel void k(device uint *o, uint v, uint shift, uint lim) { if (shift < lim) { o[0] = v << shift; } }\n",
        "for_64u.metal": "kernel void k(device uint *o, uint v) { for (uint s = 0u; s < 64u; ++s) { o[s] = v << s; } }\n",
        "wrong_ternary_branch.metal": "kernel void k(device uint *o, uint v, uint shift) { o[0] = (shift < 32u) ? 0u : (v << shift); }\n",
        "unrelated_lt32_ternary.metal": "kernel void k(device uint *o, uint v, uint shift) { uint a = (shift < 32u) ? 1u : 2u; o[0] = v << shift; }\n",
        "expr_add_shift.metal": "kernel void k(device uint *o, uint v, uint a, uint shift) { o[0] = v << (a + shift); }\n",
        "expr_shift_add.metal": "kernel void k(device uint *o, uint v, uint a, uint shift) { o[0] = v << (shift + a); }\n",
        "compound_shift_assign.metal": "kernel void k(device uint *o, uint v, uint shift) { v <<= shift; o[0] = v; }\n",
        "paren_shift.metal": "kernel void k(device uint *o, uint v, uint shift) { o[0] = v << (shift); }\n",
        "upper_shift.metal": "kernel void k(device uint *o, uint v, uint SHIFT) { o[0] = v << SHIFT; }\n",
        "pascal_shift.metal": "kernel void k(device uint *o, uint v, uint Shift) { o[0] = v << Shift; }\n",
        "ternary_false_branch.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s < 32u) ? (v << s) : (v << s); }\n",
        "ternary_subsequent_stmt.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s < 32u) ? (v << s) : 0u; o[1] = v << s; }\n",
        "ternary_eq1_subsequent.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s == 1u) ? (v << s) : 0u; o[1] = v << s; }\n",
        "ternary_eq64.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s == 64u) ? (v << s) : 0u; }\n",
        "if_lt32u_offset_shift.metal": "kernel void k(device uint *o, uint v, uint s) { if (s < 32u) { o[0] = v << (s + 1u); } }\n",
        "if_lt32u_offset_then_direct.metal": "kernel void k(device uint *o, uint v, uint s) { if (s < 32u) { o[0] = v << (s + 1u); o[1] = v << s; } }\n",
        "if_lt32u_var_offset_shift.metal": "kernel void k(device uint *o, uint v, uint s) { if (s < 32u) { uint r = v << (s + 1u); o[0] = r; } }\n",
        "mask_then_reassign_bare.metal": "kernel void k(device uint *o, uint v, uint x, uint y, uint s) { s = x & 31; s = y; o[0] = v << s; }\n",
        "mask_then_reassign_decl.metal": "kernel void k(device uint *o, uint v, uint x, uint y) { uint s = x & 31; s = y; o[0] = v << s; }\n",
        "for_r_unbounded.metal": "kernel void k(device uint *o, uint v, uint R) { for (uint s = 0u; s < R; ++s) { o[s] = uint64_t(1) << s; } }\n",
        "radix_unguarded_32u.metal": "kernel void k(device uint *o, uint v) { for (uint r = 0u; r < 4u; ++r) { const uint shift = 24u - r * 8u; o[r] = v << (shift + 8u); } }\n",
        "ternary_lt32_true_1u.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s < 32u) ? (1u) : (v << s); }\n",
        "ternary_lt32_true_0u.metal": "kernel void k(device uint *o, uint v, uint s) { o[0] = (s < 32u) ? (0u) : (v << s); }\n",
        "ternary_lt32_both_shifts.metal": "kernel void k(device uint *o, uint v, uint w, uint s) { o[0] = (s < 32u) ? (v << s) : (w >> s); }\n",
        "ternary_ge63_both_shifts.metal": "kernel void k(device uint64_t *o, uint64_t v, uint s) { o[0] = (s >= 63u) ? (v << s) : (v << (s + 1u)); }\n",
        "ternary_eq0_both_shifts.metal": "struct P { uint sh; }; kernel void k(device uint *o, uint v, P p) { o[0] = (p.sh == 0u) ? (v >> p.sh) : (v >> p.sh); }\n",
        "ternary_gt0_both_shifts.metal": "struct P { uint sh; }; kernel void k(device uint *o, uint v, P p) { o[0] = (p.sh > 0u) ? (v >> p.sh) : (v >> p.sh); }\n",
        "ternary_eq0_cast_both_shifts.metal": "struct P { uint sh; }; kernel void k(device uint *o, int v, P p) { o[0] = (p.sh == 0u) ? (uint(v) >> p.sh) : (uint(v) >> p.sh); }\n",
        "ternary_gt0_arrow_cast_both_shifts.metal": "struct P { uint sh; }; kernel void k(device uint *o, int v, const device P *p) { o[0] = (p->sh > 0u) ? (uint(v) >> p->sh) : (uint(v) >> p->sh); }\n",
        "if_lt16_leading_shift.metal": "kernel void k(device uint *o, device const uchar *bs, uint bp, uint v, uint s) { if (s < 16u) { o[0] = v << (s + 20u); v |= (uint(bs[bp]) << (24u - s)); s += 8u; bp++; v |= (uint(bs[bp]) << (24u - s)); s += 8u; bp++; } }\n",
        "for_r_reassigned_after_check.metal": "kernel void k(device uint64_t *o, uint R) { if (R == 0u || R > kVerifyMaxTreeNodes || 0u) { return; } R = 100u; for (uint s = 0u; s < R; ++s) { o[s] = uint64_t(1) << s; } }\n",
    }
    for name, src in pos_cases.items():
        (tmp_path / name).write_text(src, encoding="utf-8")
    # Batch <=13 files per call so per-batch findings stay well under _run_semgrep_pack's 30-error cap.
    pos_names = list(pos_cases.keys())
    batch_size = 13
    for idx in range(0, len(pos_names), batch_size):
        batch_names = pos_names[idx : idx + batch_size]
        res = gate0_sast._run_semgrep_pack(
            check_name="semgrep_metal41",
            rule_file=sg_rule,
            files=batch_names,
            repo_root=tmp_path,
            added_by_file={name: {1} for name in batch_names},
        )
        assert res["ok"] is False, (batch_names, res)
        assert res["status"] == "FAIL", (batch_names, res)
        assert res["new_count"] >= len(batch_names), (batch_names, res)
        for name in batch_names:
            assert any(
                e.startswith(f"{name}:") and "omlx-metal-unguarded-shift" in e
                for e in res["errors"]
            ), (name, res)

    neg_cases = {
        "masked_var.metal": "kernel void k(device uint *o, uint v, uint x) { uint shift = x & 31; o[0] = v << shift; }\n",
        "masked_const_var.metal": "kernel void k(device uint *o, uint v, uint x) { const uint shift = x & 31; uint y = x; o[0] = (v << shift) + y; }\n",
        "inline_mask.metal": "kernel void k(device uint *o, uint v, uint shift) { o[0] = v << (shift & 31u); }\n",
        "ternary_guard.metal": "kernel void k(device uint *o, uint v, uint shift) { o[0] = (shift < 32u) ? (v << shift) : 0u; }\n",
        "if_guard.metal": "kernel void k(device uint *o, uint v, uint shift) { if (shift < 32u) { o[0] = v << shift; } }\n",
        "if_guard_var.metal": "kernel void k(device uint *o, uint v, uint shift) { if (shift < 32u) { uint r = v << shift; o[0] = r; } }\n",
    }
    for name, src in neg_cases.items():
        (tmp_path / name).write_text(src, encoding="utf-8")
    neg_names = list(neg_cases.keys())
    neg_res = gate0_sast._run_semgrep_pack(
        check_name="semgrep_metal41",
        rule_file=sg_rule,
        files=neg_names,
        repo_root=tmp_path,
        added_by_file={name: {1} for name in neg_names},
    )
    assert neg_res["ok"] is True, (neg_names, neg_res)
    assert neg_res["new_count"] == 0, (neg_names, neg_res)

    # All real production Metal 4.1 shaders must report 0 findings
    shaders_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders"
    shader_rels = sorted(p.relative_to(REPO_ROOT).as_posix() for p in shaders_dir.glob("*.metal"))
    assert len(shader_rels) >= 9
    real_res = gate0_sast._run_semgrep_pack(
        check_name="semgrep_metal41",
        rule_file=sg_rule,
        files=shader_rels,
        repo_root=REPO_ROOT,
        added_by_file=None,
    )
    assert real_res["ok"] is True, real_res
    assert real_res["new_count"] == 0, real_res


def test_mypy_zero_line_fails_closed(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        gate0_sast,
        "_execute_binary",
        lambda **_kwargs: (
            "/usr/bin/mypy",
            subprocess.CompletedProcess(
                args=["mypy"],
                returncode=1,
                stdout="a.py:0: error: Module level error [misc]\n",
                stderr="",
            ),
            None,
        ),
    )
    res = gate0_sast._run_mypy_diff_scoped(["a.py"], {"a.py": {5}}, tmp_path)
    assert res["ok"] is False
    assert res["status"] == "FAIL"
    assert res["new_count"] == 1
    assert res["legacy_count"] == 0
    assert any("invalid line=0" in e for e in res["errors"])


def test_parse_diff_added_lines_unicode_separator_and_crlf() -> None:
    diff_text = (
        "diff --git a/src/sep.py b/src/sep.py\r\n"
        "--- a/src/sep.py\r\n"
        "+++ b/src/sep.py\r\n"
        "@@ -1,0 +1,2 @@\r\n"
        "+x = 'a\u2028b'\r\n"
        "+y = 2\r\n"
    )
    parsed = gate0_sast._parse_diff_added_lines(diff_text)
    assert parsed == [
        ("src/sep.py", 1, "x = 'a\u2028b'"),
        ("src/sep.py", 2, "y = 2"),
    ]


def test_c_lexer_digit_raw_cont_rust_js_and_suffixes() -> None:
    nolint_tok = "NOL" + "INT"

    # C++14/20 digit separators, char prefixes, and raw string literals
    cpp_cases = [
        ("digit_dec.cpp", f"int x = 1'000; // {nolint_tok}"),
        ("digit_bin.cpp", f"unsigned x = 0b1010'0101u; // {nolint_tok}"),
        ("digit_hex.cpp", f"unsigned x = 0xFF'00; // {nolint_tok}"),
        ("digit_hex_float_p.cpp", f"double x = 0x1p1'0; // {nolint_tok}"),
        ("digit_hex_float_dot_p.cpp", f"double x = 0x1.2p1'0; // {nolint_tok}"),
        ("digit_hex_float_plus.cpp", f"double x = 0x1p+1'0; // {nolint_tok}"),
        ("digit_hex_float_cap_minus.cpp", f"double x = 0x1.2P-1'0; // {nolint_tok}"),
        ("digit_dec_exp.cpp", f"double x = 1e1'0; // {nolint_tok}"),
        ("digit_dec_exp_plus.cpp", f"double x = 1e+1'0; // {nolint_tok}"),
        ("digit_dec_exp_minus.cpp", f"double x = 1e-1'0; // {nolint_tok}"),
        ("char_wide.cpp", f"wchar_t c = L'x'; // {nolint_tok}"),
        ("char_u8.cpp", f"char c = u8'x'; // {nolint_tok}"),
        ("raw_quote.cpp", f'const char *s = R"(")"; // {nolint_tok}'),
        ("raw_bs.cpp", 'const char *s = R"(\\)"; // ' + nolint_tok),
        ("raw_delim.cu", f'const char *s = R"TAG( )" )TAG"; // {nolint_tok}'),
        ("raw_shader.glsl", f'const char *s = R"(\\)"; // {nolint_tok}'),
        ("raw_inl.inl", f"int x = 1'000; // {nolint_tok}"),
        ("raw_ipp.ipp", f"int x = 1'000; // {nolint_tok}"),
        ("raw_tpp.tpp", f"int x = 1'000; // {nolint_tok}"),
        ("raw_cuh.cuh", f"int x = 1'000; // {nolint_tok}"),
        ("raw_wgsl.wgsl", f"// {nolint_tok}"),
        ("raw_hlsl.hlsl", f"// {nolint_tok}"),
        ("rust_life.rs", f"fn f<'a>(x: &'a str, y: &'b str) {{ // {nolint_tok}"),
        ("rust_char.rs", f"let c = '/'; // {nolint_tok}"),
        ("rust_raw_bs.rs", 'let s = r"a\\"; // ' + nolint_tok),
        ("rust_raw_hash.rs", f'let s = r#"a " b"#; // {nolint_tok}'),
        ("rust_raw_bytes.rs", f'let s = br#"a " b"#; // {nolint_tok}'),
        ("rust_raw_cstr.rs", 'let s = cr"a\\"; // ' + nolint_tok),
        ("rust_raw_ident.rs", f"let x = r#type; let c = '/'; // {nolint_tok}"),
        ("js_tpl.js", f"const s = `a ' b`; // {nolint_tok}"),
        ("js_tpl_nested.js", f"const s = `${{`a ' b`}}`; // {nolint_tok}"),
        ("js_tpl_obj_brace.ts", f"const s = `${{{{ a: 1 }}}} '`; // {nolint_tok}"),
        ("js_tpl_deep_nested.js", f"const s = `${{a ? `${{b}}` : `'`}} // not comment`; // {nolint_tok}"),
        ("js_regex.ts", f"const r = /'/; // {nolint_tok}"),
        ("js_regex_else.js", f"else /'/.test(s); // {nolint_tok}"),
        ("js_regex_do.js", f"do /'/.test(s); while (0); // {nolint_tok}"),
        ("js_regex_default.js", f"export default /'/; // {nolint_tok}"),
        ("js_div.mjs", f"const x = a / b; // {nolint_tok}"),
        ("js_prop_default_div.js", f"const x = mod.default / 2; // {nolint_tok}"),
        ("js_opt_prop_default_div.js", f"const x = a?.default / 2; // {nolint_tok}"),
        ("js_prop_else_div.js", f"const x = mod.else / 2; // {nolint_tok}"),
        ("js_prop_do_div.js", f"const x = mod.do / 2; // {nolint_tok}"),
        ("js_prop_in_div.js", f"const x = obj.in / 2; // {nolint_tok}"),
    ]
    for fname, line in cpp_cases:
        res = gate0_sast.audit_inline_suppressions([(fname, 1, line)], [], [])
        assert res["ok"] is False, (fname, line, res)
        assert res["suppressions_detected"] == 1, (fname, line, res)

    # Direct checks on _is_cpp_digit_separator for exponent forms and non-separators
    for valid_expr in (
        "0x1p1'0",
        "0x1.2p1'0",
        "0x1p+1'0",
        "0x1.2P-1'0",
        "1e1'0",
        "1e+1'0",
        "1e-1'0",
    ):
        assert gate0_sast._is_cpp_digit_separator(valid_expr, valid_expr.index("'")) is True, valid_expr
    for invalid_expr in ("foo_p1'0", "0xp1'0", "u8'x'", "foo_1e1'0"):
        assert gate0_sast._is_cpp_digit_separator(invalid_expr, invalid_expr.index("'")) is False, invalid_expr

    # Multi-line nested JS template literal must not leak inner comment-like text
    js_tpl_multi = (
        "const s = `${\n"
        "  `a ' b`\n"
        f"}} // {nolint_tok} inside outer`; // {nolint_tok}\n"
    )
    js_comments = gate0_sast._scan_text_c_comments(js_tpl_multi, suffix=".js")
    assert js_comments[0] == ""
    assert js_comments[1] == ""
    assert js_comments[2].strip() == nolint_tok

    # Multi-line Rust raw string must not leak inner comment-like text
    rust_raw_multi = (
        'let s = r#"{\n'
        f"  // {nolint_tok}\n"
        f'"#; // {nolint_tok}\n'
    )
    rust_comments = gate0_sast._scan_text_c_comments(rust_raw_multi, suffix=".rs")
    assert rust_comments[1] == ""
    assert rust_comments[2].strip() == nolint_tok

    # Multi-line line continuations in comments and strings (no repo_root)
    cont_comment = [
        ("cont.cpp", 1, "// comment \\"),
        ("cont.cpp", 2, f" {nolint_tok}"),
    ]
    res_cc = gate0_sast.audit_inline_suppressions(cont_comment, [], [])
    assert res_cc["ok"] is False and res_cc["suppressions_detected"] == 1

    cont_string = [
        ("str.cpp", 1, 'const char *s = "hello \\'),
        ("str.cpp", 2, f'world"; // {nolint_tok}'),
    ]
    res_cs = gate0_sast.audit_inline_suppressions(cont_string, [], [])
    assert res_cs["ok"] is False and res_cs["suppressions_detected"] == 1

    # Multi-line raw string literal must not leak inner comment-like text
    raw_multi = (
        'const char *s = R"TAG(\n'
        f"  // {nolint_tok}\n"
        ')TAG";\n'
        f"int x = 1; // {nolint_tok}\n"
    )
    comments = gate0_sast._scan_text_c_comments(raw_multi, suffix=".cpp")
    assert comments[1] == ""
    assert nolint_tok in comments[3]

    # Leading '*' fallback must NOT fire on non-C files such as Makefile
    mk_res = gate0_sast.audit_inline_suppressions(
        [("Makefile", 1, f" * {nolint_tok}")],
        [],
        [],
    )
    assert mk_res["ok"] is True
    assert mk_res["suppressions_detected"] == 0

    # New C-like suffixes must be present in C_COMMENT_SUFFIXES
    for ext in (".inl", ".ipp", ".tpp", ".cu", ".cuh", ".glsl", ".wgsl", ".hlsl"):
        assert ext in gate0_sast.C_COMMENT_SUFFIXES


def test_audit_inline_suppressions_reads_head_sha_revision(tmp_path: Path) -> None:
    nolint_tok = "NOL" + "INT"
    repo = tmp_path / "rev_repo"
    _init_repo(repo)
    c1 = _commit_files(
        repo,
        {"src/rev.cpp": "/*\n clean note\n */\nint f() { return 0; }\n"},
        msg="c1 base",
    )
    c2 = _commit_files(
        repo,
        {"src/rev.cpp": f"/*\n {nolint_tok}\n clean note\n */\nint f() {{ return 0; }}\n"},
        msg="c2 add suppression inside untouched block comment",
    )
    # Clean working tree in c3 so working-tree scan would miss c2's suppression
    _commit_files(
        repo,
        {"src/rev.cpp": "/*\n clean note\n */\nint f() { return 0; }\n"},
        msg="c3 clean",
    )

    rep = gate0_sast.run_gate0_sast(
        mode="cross-platform",
        base_sha=c1,
        head_sha=c2,
        repo_root=repo,
        allowlist_path=REPO_ROOT / "ci/sast_allowlist.json",
        semgrep_dir=REPO_ROOT / "ci/semgrep",
    )
    sup = rep["checks"]["suppression_audit"]
    assert rep["overall_ok"] is False
    assert sup["ok"] is False
    assert sup["suppressions_detected"] == 1
    assert any("cpp_nolint at src/rev.cpp:2" in e for e in sup["errors"]), sup["errors"]


def test_cppcheck_language_cpp_and_clang_tidy_objcxx_checks(monkeypatch, tmp_path: Path) -> None:
    """Verify Gate 0 SAST cppcheck uses --language=c++ (skipping ObjC++ headers), Gate 6 compatibility, and clang-tidy checks."""
    native = tmp_path / "omlx/native/deepseek_v41_metal41"
    (native / "include").mkdir(parents=True)
    (native / "runtime").mkdir(parents=True)
    pure_h = "omlx/native/deepseek_v41_metal41/include/pure.h"
    pure_cmp_h = "omlx/native/deepseek_v41_metal41/include/pure_cmp.h"
    objc_h = "omlx/native/deepseek_v41_metal41/runtime/objc_hdr.h"
    objc_multi_h = "omlx/native/deepseek_v41_metal41/runtime/objc_multi.h"
    objc_digit_sep_h = "omlx/native/deepseek_v41_metal41/runtime/objc_digit_sep.h"
    objc_unterm_quote_h = "omlx/native/deepseek_v41_metal41/runtime/objc_unterm_quote.h"
    (tmp_path / pure_h).write_text("namespace v41 { constexpr int kX = 1; }\n", encoding="utf-8")
    (tmp_path / pure_cmp_h).write_text(
        "// id<MTLBuffer> in comment must NOT skip cppcheck \\\n"
        "@protocol ContinuedComment;\n"
        "/*\n"
        " * @protocol MTLDevice;\n"
        " */\n"
        'constexpr const char* kEsc = "a \\" @protocol Foo";\n'
        'constexpr const char* kRawJson = R"({"buf": "id<MTLBuffer>"})";\n'
        'constexpr const char* kRawBs = R"(\\)";\n'
        'constexpr const char* kRawMulti = R"TAG(\n'
        "@protocol MultiRaw;\n"
        ')TAG";\n'
        "constexpr int kThousand = 1'000; // don't trigger char quote\n"
        "inline bool check(int id, int max_slots) { return id < 32 && id < max_slots; }\n",
        encoding="utf-8",
    )
    (tmp_path / objc_h).write_text("@protocol MTLBuffer;\nstruct S { id<MTLBuffer> b; };\n", encoding="utf-8")
    (tmp_path / objc_multi_h).write_text("struct M { id<MTLBuffer, NSCopying> b; };\n", encoding="utf-8")
    (tmp_path / objc_digit_sep_h).write_text(
        "constexpr int a = 1'000;\n@protocol WrappedByDigitSep;\nconstexpr int b = 2'000;\n",
        encoding="utf-8",
    )
    (tmp_path / objc_unterm_quote_h).write_text(
        "#warning don't break next line\n@protocol AfterUnterminatedQuote;\n",
        encoding="utf-8",
    )

    # 1. _is_objcxx_header detection (positive + negative comment/raw-string/escape/digit-sep cases)
    assert gate0_sast._is_objcxx_header("foo.cpp", tmp_path) is False
    assert gate0_sast._is_objcxx_header("missing.h", tmp_path) is False
    assert gate0_sast._is_objcxx_header(pure_h, tmp_path) is False
    assert gate0_sast._is_objcxx_header(pure_cmp_h, tmp_path) is False
    assert gate0_sast._is_objcxx_header(objc_h, tmp_path) is True
    assert gate0_sast._is_objcxx_header(objc_multi_h, tmp_path) is True
    assert gate0_sast._is_objcxx_header(objc_digit_sep_h, tmp_path) is True
    assert gate0_sast._is_objcxx_header(objc_unterm_quote_h, tmp_path) is True

    # 2. _partition_cppcheck_files + run_gate0_sast on ObjC++-header-only diff passes Gate 6!
    assert gate0_sast._partition_cppcheck_files([objc_h], tmp_path) == ([], [objc_h])
    assert gate0_sast._partition_cppcheck_files([pure_h, pure_cmp_h, objc_h], tmp_path) == (
        [pure_h, pure_cmp_h],
        [objc_h],
    )

    objc_repo = tmp_path / "objc_only_repo"
    _init_repo(objc_repo)
    c0 = _commit_files(objc_repo, {"README.md": "init\n"}, msg="base")
    _commit_files(
        objc_repo,
        {"omlx/native/deepseek_v41_metal41/runtime/objc_hdr.h": "@protocol MTLBuffer;\nstruct S { id<MTLBuffer> b; };\n"},
        msg="objc hdr",
    )
    with monkeypatch.context() as m:
        m.setattr(
            gate0_sast,
            "_run_semgrep_pack",
            lambda **kw: {
                "ok": True,
                "skipped": False,
                "status": "PASS",
                "tool": "semgrep",
                "files_checked": len(kw["files"]),
                "new_count": 0,
                "legacy_count": 0,
                "errors": [],
            },
        )
        rep_objc = gate0_sast.run_gate0_sast(
            mode="cross-platform",
            base_sha=c0,
            repo_root=objc_repo,
            allowlist_path=REPO_ROOT / "ci/sast_allowlist.json",
            semgrep_dir=REPO_ROOT / "ci/semgrep",
        )
    assert rep_objc["overall_ok"] is True
    assert "cppcheck" not in rep_objc["checks"]
    assert "cppcheck" in rep_objc["not_applicable_analyzers"]
    assert rep_objc["skipped_objcxx_headers"] == ["omlx/native/deepseek_v41_metal41/runtime/objc_hdr.h"]
    assert (
        generate_merge_report._gate_ok(
            rep_objc,
            required_checks_keys=("suppression_audit",),
            disallow_any_skipped_in_checks=True,
        )
        is True
    )

    # 3. _run_cppcheck_check with mixed pure C++ + ObjC++ headers passes --language=c++ & -I flags
    seen_cmds: list[list[str]] = []

    def _fake_run_tool_check(*, check_name, tool_name, files, build_cmd, repo_root, **kw):
        seen_cmds.append(build_cmd(f"/usr/bin/{tool_name}"))
        return {"ok": True, "skipped": False, "status": "PASS", "tool": tool_name, "files_checked": len(files), "errors": []}

    monkeypatch.setattr(gate0_sast, "_run_tool_check", _fake_run_tool_check)
    cpp_res = gate0_sast._run_cppcheck_check([pure_h, pure_cmp_h], tmp_path, skipped_objcxx=[objc_h])
    assert cpp_res["ok"] is True
    assert cpp_res["skipped_objcxx_headers"] == [objc_h]
    assert "--language=c++" in seen_cmds[0]
    assert "--std=c++20" in seen_cmds[0]
    assert "-U__METAL_VERSION__" in seen_cmds[0]
    assert "-U__OBJC__" in seen_cmds[0]
    assert "-D__builtin_available(...)=__omlx_builtin_available()" in seen_cmds[0]
    assert "--enable=warning,style,performance,portability" in seen_cmds[0]
    assert "--check-level=exhaustive" in seen_cmds[0]
    assert f"--suppress=unusedStructMember:{pure_h}" in seen_cmds[0]
    assert f"--suppress=unusedStructMember:{pure_cmp_h}" in seen_cmds[0]
    assert pure_h in seen_cmds[0] and pure_cmp_h in seen_cmds[0] and objc_h not in seen_cmds[0]
    assert any(arg.startswith("-I") and arg.endswith("include") for arg in seen_cmds[0])

    # 3b. Pure .cpp file MUST NOT get unusedStructMember suppression and keeps exhaustive check level
    cpp_tu = "omlx/native/deepseek_v41_metal41/dspark/unit.cpp"
    gate0_sast._run_cppcheck_check([cpp_tu], tmp_path)
    cpp_tu_cmd = seen_cmds[-1]
    assert "--enable=warning,style,performance,portability" in cpp_tu_cmd
    assert "--check-level=exhaustive" in cpp_tu_cmd
    assert not any(arg.startswith("--suppress=") for arg in cpp_tu_cmd)

    # 4. _locate_nanobind_includes is portable (zero hardcoded /Users/omlx paths) and resolves dynamically
    assert "/Users/omlx/" not in (REPO_ROOT / "ci/gate0_sast.py").read_text(encoding="utf-8")
    fake_venv = tmp_path / "venv"
    (fake_venv / "bin").mkdir(parents=True)
    venv_py = fake_venv / "bin" / "python"
    venv_py.write_text("", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setenv("OMLX_VENV_PYTHON", str(venv_py))
        m.setenv("VIRTUAL_ENV", str(fake_venv))
        m.setattr(gate0_sast.shutil, "which", lambda name: str(venv_py) if name == "python3" else None)
        cands = gate0_sast._discover_python_candidates()
        assert cands[0] == str(venv_py)
        m.setenv("OMLX_VENV_PYTHON", "")
        cands_no_env = gate0_sast._discover_python_candidates()
        assert str(venv_py) in cands_no_env

    inc_a = tmp_path / "py_inc"
    inc_b = tmp_path / "nb_inc"
    inc_a.mkdir()
    inc_b.mkdir()
    fake_py1 = tmp_path / "py_bad"
    fake_py2 = tmp_path / "py_json_err"
    fake_py3 = tmp_path / "py_good"
    for p in (fake_py1, fake_py2, fake_py3):
        p.write_text("", encoding="utf-8")

    def _fake_subproc_run(cmd, **_kw):
        if cmd[0] == str(fake_py1):
            raise OSError("not executable")
        if cmd[0] == str(fake_py2):
            return subprocess.CompletedProcess(cmd, 0, "not-json\n", "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps([str(inc_a), str(inc_b)]), "")

    with monkeypatch.context() as m:
        m.setattr(gate0_sast.subprocess, "run", _fake_subproc_run)
        found_flags = gate0_sast._locate_nanobind_includes([str(fake_py1), str(fake_py2), str(fake_py3)])
    assert found_flags == [f"-I{inc_a}", f"-I{inc_b}"]

    with monkeypatch.context() as m:
        m.setattr(gate0_sast.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, "", "no nb"))
        m.setattr(gate0_sast.sysconfig, "get_path", lambda name: str(inc_a) if name == "include" else None)
        fallback_flags = gate0_sast._locate_nanobind_includes([str(fake_py1)])
    assert fallback_flags == [f"-I{inc_a}"]

    with monkeypatch.context() as m:
        m.setattr(gate0_sast.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, "", "no nb"))
        m.setattr(
            gate0_sast.sysconfig,
            "get_path",
            lambda name: str(tmp_path / "no_such_py_inc") if name == "include" else None,
        )
        missing_fallback = gate0_sast._locate_nanobind_includes([str(fake_py1)])
    assert missing_fallback == []

    # 5. _run_clang_tidy_check enables explicit non-empty --checks=... + ObjC++20/Python/nanobind flags
    mm_file = "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"
    ct_res = gate0_sast._run_clang_tidy_check([mm_file], tmp_path)
    assert ct_res["ok"] is True
    ct_cmd = seen_cmds[-1]
    assert f"--checks={gate0_sast.CLANG_TIDY_OBJCXX_CHECKS}" in ct_cmd
    assert "-x" in ct_cmd and "objective-c++" in ct_cmd
    assert "-fobjc-arc" in ct_cmd and "-fobjc-arc-exceptions" in ct_cmd
    assert any(arg.startswith("-I") and arg.endswith("runtime") for arg in ct_cmd)

    # 6. MRC detection, custom_kernels csrc/include/MLX includes, and mixed ARC+MRC clang-tidy split
    ck_inc = tmp_path / "omlx/custom_kernels/include"
    ck_csrc = tmp_path / "omlx/custom_kernels/quant_matmul/csrc"
    ck_ane = ck_csrc / "ane"
    ck_inc.mkdir(parents=True)
    ck_ane.mkdir(parents=True)
    mrc_rel = "omlx/custom_kernels/quant_matmul/csrc/ane/ane_hybrid.mm"
    arc_rel = "omlx/native/deepseek_v41_metal41/runtime/arc_only.mm"
    (tmp_path / mrc_rel).write_text("void f(id obj) { [obj release]; }\n", encoding="utf-8")
    (tmp_path / arc_rel).write_text("void g(id obj) { (void)obj; }\n", encoding="utf-8")
    assert gate0_sast._is_mrc_objcxx_file(mrc_rel, tmp_path) is True
    assert gate0_sast._is_mrc_objcxx_file(arc_rel, tmp_path) is False
    assert gate0_sast._is_mrc_objcxx_file("omlx/missing.mm", tmp_path) is False
    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_locate_mlx_includes", lambda _c=None: ["-I/fake/mlx/include"])
        ck_flags = gate0_sast._custom_kernel_include_flags([arc_rel, mrc_rel], tmp_path)
    assert f"-I{ck_inc}" in ck_flags
    assert f"-I{ck_csrc}" in ck_flags
    assert "-I/fake/mlx/include" in ck_flags

    # Also exercise _locate_mlx_includes with a real probe mock
    mlx_inc = tmp_path / "mlx_inc"
    mlx_inc.mkdir()
    with monkeypatch.context() as m:
        m.setattr(
            gate0_sast.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, json.dumps([str(mlx_inc)]), ""),
        )
        assert gate0_sast._locate_mlx_includes([str(fake_py3)]) == [f"-I{mlx_inc}"]

    seen_cmds.clear()

    def _fake_split_tool_check(*, check_name, tool_name, files, build_cmd, repo_root, **kw):
        seen_cmds.append(build_cmd(f"/usr/bin/{tool_name}"))
        return {
            "ok": True,
            "skipped": False,
            "status": "PASS",
            "tool": tool_name,
            "files_checked": len(files),
            "errors": [],
            "output_tail": f"checked {files[0]}",
        }

    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_run_tool_check", _fake_split_tool_check)
        m.setattr(gate0_sast, "_locate_mlx_includes", lambda _c=None: ["-I/fake/mlx/include"])
        mixed_ct = gate0_sast._run_clang_tidy_check([arc_rel, mrc_rel], tmp_path)
    assert mixed_ct["ok"] is True
    assert mixed_ct["files_checked"] == 2
    assert len(seen_cmds) == 2
    assert arc_rel in seen_cmds[0] and "-fobjc-arc" in seen_cmds[0]
    assert mrc_rel in seen_cmds[1] and "-fobjc-arc" not in seen_cmds[1]
    assert f"-I{ck_inc}" in seen_cmds[1] and f"-I{ck_csrc}" in seen_cmds[1]
    assert "-I/fake/mlx/include" in seen_cmds[1]
    assert "checked " in mixed_ct["output_tail"]

    # 7. Nested ObjC MRC brackets, raw-string stripping via _extract_c_comment_step, and skipped merge preservation
    assert gate0_sast._has_mrc_message_send("void f(id a) { [[[a get] copy] release]; }") is True
    assert gate0_sast._has_mrc_message_send("void f(id a) { [[a get]release]; }") is True
    assert gate0_sast._has_mrc_message_send("void f(id obj) { [obj release]; }") is True
    assert gate0_sast._has_mrc_message_send("void f() { [self.foo autorelease]; }") is True
    assert gate0_sast._has_mrc_message_send("void f() { [foo() release]; }") is True
    assert gate0_sast._has_mrc_message_send("void f() { [super dealloc]; }") is True
    assert gate0_sast._has_mrc_message_send("void f(int x) { auto fn = [x, release]() {}; }") is False
    assert gate0_sast._has_mrc_message_send("void f() { auto fn = [this, retain]() {}; }") is False
    assert gate0_sast._has_mrc_message_send("void f(int release) { auto fn = [x = release]() {}; }") is False
    assert gate0_sast._has_mrc_message_send("void f(id a) { [a doThing:[b release_name]]; }") is False
    # C++ operator expressions inside brackets must NOT be misclassified as MRC sends
    assert gate0_sast._has_mrc_message_send("int f(int* arr, int x, int release) { return arr[x + release]; }") is False
    assert gate0_sast._has_mrc_message_send("int f(int* arr, int n, int retain) { return arr[n - retain]; }") is False
    assert gate0_sast._has_mrc_message_send("int f(int* arr, int a, int release) { return arr[a & release]; }") is False
    assert gate0_sast._has_mrc_message_send("int f(int* arr, int a, int b, int release) { return arr[a ? b : release]; }") is False
    assert "modernize-use-override" in gate0_sast.CLANG_TIDY_OBJCXX_CHECKS
    # Explicit end-to-end _is_objcxx_header checks for #import, @interface, @class, NS_ASSUME_NONNULL_BEGIN
    for idx, snippet in enumerate((
        "#import <Foundation/Foundation.h>\n",
        "@interface MyObj : NSObject\n@end\n",
        "@class ForwardObj;\n",
        "NS_ASSUME_NONNULL_BEGIN\nvoid f(void);\nNS_ASSUME_NONNULL_END\n",
    )):
        rel_hdr = f"omlx/native/deepseek_v41_metal41/runtime/objc_kw_{idx}.h"
        (tmp_path / rel_hdr).write_text(snippet, encoding="utf-8")
        assert gate0_sast._OBJCXX_HEADER_SYNTAX_RE.search(snippet) is not None, snippet
        assert gate0_sast._is_objcxx_header(rel_hdr, tmp_path) is True, snippet
    # Empty mm_files skips cleanly
    empty_ct = gate0_sast._run_clang_tidy_check([], tmp_path)
    assert empty_ct["ok"] is True
    assert empty_ct["skipped"] is True
    assert empty_ct["status"] == "SKIP"
    assert empty_ct["files_checked"] == 0
    assert empty_ct["output_tail"] == ""
    # _run_python_include_probe handles subprocess.TimeoutExpired cleanly
    def _fake_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["python3"], timeout=15)

    with monkeypatch.context() as m:
        m.setattr(gate0_sast.subprocess, "run", _fake_timeout)
        assert gate0_sast._run_python_include_probe("print('[]')", [str(fake_py3)]) == []
    # Multi-line output_tail across ARC+MRC groups truncates strictly to last 20 lines
    tail_calls = {"n": 0}

    def _fake_multiline_ct(**kw):
        tail_calls["n"] += 1
        prefix = f"g{tail_calls['n']}"
        lines = "\n".join(f"{prefix}-L{i:02d}" for i in range(1, 16))
        return {
            "ok": True,
            "skipped": False,
            "status": "PASS",
            "tool": kw["tool_name"],
            "files_checked": 1,
            "errors": [],
            "output_tail": lines,
        }

    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_run_tool_check", _fake_multiline_ct)
        m.setattr(gate0_sast, "_locate_mlx_includes", lambda _c=None: ["-I/fake/mlx/include"])
        trunc_ct = gate0_sast._run_clang_tidy_check([arc_rel, mrc_rel], tmp_path)
    tail_lines = trunc_ct["output_tail"].splitlines()
    assert len(tail_lines) == 20
    assert tail_lines[0] == "g1-L11"
    assert tail_lines[-1] == "g2-L15"
    # Mixed ARC+MRC run where one non-skipped group fails reports ok=False, status='FAIL'
    fail_calls = {"n": 0}

    def _fake_one_fail_ct(**kw):
        fail_calls["n"] += 1
        if fail_calls["n"] == 1:
            return {
                "ok": False,
                "skipped": False,
                "status": "FAIL",
                "tool": kw["tool_name"],
                "files_checked": 1,
                "errors": ["arc clang-tidy error"],
                "output_tail": "arc failed",
            }
        return {
            "ok": True,
            "skipped": False,
            "status": "PASS",
            "tool": kw["tool_name"],
            "files_checked": 1,
            "errors": [],
            "output_tail": "mrc ok",
        }

    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_run_tool_check", _fake_one_fail_ct)
        m.setattr(gate0_sast, "_locate_mlx_includes", lambda _c=None: ["-I/fake/mlx/include"])
        one_fail_ct = gate0_sast._run_clang_tidy_check([arc_rel, mrc_rel], tmp_path)
    assert one_fail_ct["ok"] is False
    assert one_fail_ct["skipped"] is False
    assert one_fail_ct["status"] == "FAIL"
    assert "arc clang-tidy error" in one_fail_ct["errors"]
    stripped = gate0_sast._strip_c_comments_and_strings(
        'const char* s = R"tok([obj release])tok"; /* [x release] */ int a = 1\'000;\n'
    )
    assert "[obj release]" not in stripped and "[x release]" not in stripped
    assert "1'000" in stripped

    def _fake_all_skipped(**kw):
        return {"ok": True, "skipped": True, "status": "SKIP", "tool": kw["tool_name"], "files_checked": 0, "errors": []}

    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_run_tool_check", _fake_all_skipped)
        skip_ct = gate0_sast._run_clang_tidy_check([arc_rel, mrc_rel], tmp_path)
    assert skip_ct["skipped"] is True and skip_ct["status"] == "SKIP" and skip_ct["ok"] is True

    calls = {"n": 0}

    def _fake_mixed_skipped(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"ok": True, "skipped": True, "status": "SKIP", "tool": kw["tool_name"], "files_checked": 0, "errors": []}
        return {"ok": True, "skipped": False, "status": "PASS", "tool": kw["tool_name"], "files_checked": 1, "errors": []}

    with monkeypatch.context() as m:
        m.setattr(gate0_sast, "_run_tool_check", _fake_mixed_skipped)
        mix_skip = gate0_sast._run_clang_tidy_check([arc_rel, mrc_rel], tmp_path)
    assert mix_skip["skipped"] is True and mix_skip["status"] == "FAIL" and mix_skip["ok"] is False
    assert any("mixed skipped" in e for e in mix_skip["errors"])

