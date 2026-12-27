"""Pure-CPU unit tests for Gate 0 bare-metal Gitleaks secret scanner & suppression audit."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "ci").is_dir() else Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "ci"))

import gate0_gitleaks
import generate_merge_report

GITLEAKS_CONFIG = REPO_ROOT / "ci/gitleaks.toml"


def _init_git_repo(repo: Path) -> str:
    """Create an isolated git repo with a clean baseline commit and return its SHA."""
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "ci-test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("clean baseline\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=repo, check=True)
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _commit_file(repo: Path, rel: str, content: str, msg: str = "update") -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", rel], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=repo, check=True)
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _join(parts: tuple[str, ...]) -> str:
    return "".join(parts)


def _fake_glpat() -> str:
    return _join(("glpat", "-", "Ab12", "Cd34", "Ef56", "Gh78", "Ij90", "Kl"))


def _fake_glpat_routed() -> str:
    return _join(("glpat", "-", "AbCd", "Ef12", ".01.", "9x8y", "7z6w", "5v4u", "3t2s", "1r"))


def _fake_glrt() -> str:
    return _join(("glrt", "-", "Zy98", "Xw76", "Vu54", "Ts32", "Rq10", "Po"))


def _fake_gloas() -> str:
    return _join(("gloas", "-", "Mn12", "Op34", "Qr56", "St78", "Uv90", "Wx"))


def _fake_openai() -> str:
    return _join(("sk", "-", "proj-", "Ab12", "Cd34", "Ef56", "Gh78", "Ij90", "Kl12"))


def _fake_deepseek() -> str:
    return _join(("sk", "-", "Ds12", "_Ab34", "-Cd56", "Ef78", "Gh90", "Ij12"))


def _fake_anthropic() -> str:
    return _join(("sk", "-ant-", "api03-", "A1B2", "C3D4", "E5F6", "G7H8", "I9J0", "K1L2"))


def _fake_openrouter() -> str:
    return _join(("sk", "-or-", "v1-", "01234567", "89abcdef", "01234567", "89abcdef"))


def _fake_hf() -> str:
    return _join(("hf", "_", "A1b2C3d4", "E5f6G7h8", "I9j0K1l2", "M3n4O5p6"))


def test_clean_repo_passes_all_gate0_checks(tmp_path: Path) -> None:
    repo = tmp_path / "clean_repo"
    base_sha = _init_git_repo(repo)
    _commit_file(repo, "app.py", "def add(a: int, b: int) -> int:\n    return a + b\n", "feat: add helper")

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is True
    assert rep["git_scan"]["ok"] is True
    assert rep["git_scan"]["findings_count"] == 0
    assert rep["dir_scan"]["ok"] is True
    assert rep["dir_scan"]["findings_count"] == 0
    assert rep["suppression_audit"]["ok"] is True
    assert rep["suppression_audit"]["violations_count"] == 0


def test_commit_range_catches_custom_secrets_and_redacts(tmp_path: Path) -> None:
    cases = [
        ("omlx-gitlab-pat", f'TOKEN = "{_fake_glpat()}"'),
        ("omlx-gitlab-pat", f'TOKEN = "{_fake_glpat_routed()}"'),
        ("omlx-gitlab-runner-token", f'TOKEN = "{_fake_glrt()}"'),
        ("omlx-gitlab-oauth-token", f'TOKEN = "{_fake_gloas()}"'),
        ("omlx-openai-api-key", f'TOKEN = "{_fake_openai()}"'),
        ("omlx-deepseek-api-key", f'DEEPSEEK_API_KEY = "{_fake_deepseek()}"'),
        ("omlx-anthropic-api-key", f'TOKEN = "{_fake_anthropic()}"'),
        ("omlx-openrouter-api-key", f'TOKEN = "{_fake_openrouter()}"'),
        ("omlx-huggingface-token", f'TOKEN = "{_fake_hf()}"'),
        ("omlx-gitlab-token-file-leak", f'.config/omlx-ci/gitlab_token = "{_join(("glp", "0123", "4567", "89ab", "cdef", "XYZ"))}"'),
    ]
    for idx, (rule_id, line_content) in enumerate(cases):
        repo = tmp_path / f"repo_{idx}_{rule_id}"
        base_sha = _init_git_repo(repo)
        _commit_file(repo, "leaked.py", f"{line_content}\n", "accidental leak")
        # Remove it in a subsequent commit to prove full MR commit-range scanning catches it
        _commit_file(repo, "leaked.py", 'TOKEN = ""\n', "remove leak")

        rep = gate0_gitleaks.run_gate0_gitleaks(
            repo_root=repo,
            config_path=GITLEAKS_CONFIG,
            base_sha=base_sha,
            head_sha="HEAD",
            require_base_sha=True,
        )
        assert rep["overall_ok"] is False
        assert rep["git_scan"]["ok"] is False
        assert rep["git_scan"]["findings_count"] >= 1
        assert any(f["rule_id"] == rule_id for f in rep["git_scan"]["findings"])
        raw_val = line_content.split('"', 1)[1].rstrip('"')
        assert raw_val not in json.dumps(rep)


def test_allowlisted_production_file_is_still_scanned_for_new_secrets(tmp_path: Path) -> None:
    """Regression test: Gitleaks 8.30.1 skips whole files when `paths` is in global [[allowlists]]."""
    repo = tmp_path / "no_whole_file_bypass"
    base_sha = _init_git_repo(repo)
    fake_secret = _fake_glpat_routed()
    allowlisted_line = _join((
        "        # One-token routed experts: ",
        "gate+up/SwiGLU and down/weighted-sum in\n",
    ))
    _commit_file(
        repo,
        "omlx/engine/vlm.py",
        f"{allowlisted_line}LEAKED_TOKEN = \"{fake_secret}\"\n",
        "secret in file containing allowlisted false-positive line",
    )

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert rep["dir_scan"]["ok"] is False
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["git_scan"]["findings"])
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["dir_scan"]["findings"])
    assert fake_secret not in json.dumps(rep)


def test_appended_secret_on_allowlisted_line_is_caught(tmp_path: Path) -> None:
    """Regression test: `regexTarget = \"line\"` allowlist entries must be full-line anchored."""
    repo = tmp_path / "anchored_allowlist_repo"
    base_sha = _init_git_repo(repo)
    fake_secret = _fake_glpat_routed()
    allowlisted_line = _join((
        "        # One-token routed experts: ",
        "gate+up/SwiGLU and down/weighted-sum in",
    ))
    _commit_file(
        repo,
        "omlx/engine/vlm.py",
        f'{allowlisted_line}  # {fake_secret}\n',
        "secret appended to allowlisted line",
    )

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert rep["dir_scan"]["ok"] is False
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["git_scan"]["findings"])
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["dir_scan"]["findings"])
    assert fake_secret not in json.dumps(rep)


def test_tracked_build_file_fails_closed(tmp_path: Path) -> None:
    """Ensure `git add -f build/...` cannot bypass the `^build(?:/|$)` dir-scan exclusion."""
    repo = tmp_path / "tracked_build_repo"
    base_sha = _init_git_repo(repo)
    (repo / "build").mkdir()
    (repo / "build" / "leak.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-f", "build/leak.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "force-add build artifact"], cwd=repo, check=True)

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["dir_scan"]["ok"] is False
    assert rep["dir_scan"]["tracked_build_files"] == ["build/leak.py"]
    assert any("build/" in err for err in rep["dir_scan"]["errors"])


def test_suppression_audit_non_ascii_path_and_single_quoted_desc(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "non_ascii_repo"
    base_sha = _init_git_repo(repo)
    rel = "café.py"
    marker = _join(("gitleaks", ":allow"))
    _commit_file(repo, rel, f'X = "val"  # {marker}\n', "add non-ascii suppression")

    res = gate0_gitleaks.run_suppression_audit(repo, base_sha, "HEAD", GITLEAKS_CONFIG)
    assert res["ok"] is False
    assert res["violations_count"] == 1
    assert res["violations"][0]["file"] == rel

    # Force Python <3.11 fallback parser and verify single-quoted description is honored.
    cfg = tmp_path / "single_quoted.toml"
    cfg.write_text(
        "[[allowlists]]\n"
        "description = 'SUPPRESSION_ALLOW: test fixture'\n"
        "paths = ['^café\\.py$']\n"
        "regexes = ['^X = \"val\"']\n",
        encoding="utf-8",
    )
    real_import = gate0_gitleaks.importlib.import_module

    def _no_tomllib(name: str):
        if name == "tomllib":
            raise ImportError("simulated pre-3.11")
        return real_import(name)

    monkeypatch.setattr(gate0_gitleaks.importlib, "import_module", _no_tomllib)
    res_allowed = gate0_gitleaks.run_suppression_audit(repo, base_sha, "HEAD", cfg)
    assert res_allowed["ok"] is True
    assert res_allowed["violations_count"] == 0


def test_pkcs8_private_key_and_working_tree_suppression_with_spaces(tmp_path: Path) -> None:
    repo = tmp_path / "pkcs8_wt_repo"
    base_sha = _init_git_repo(repo)
    _commit_file(repo, "dir with spaces/file.py", "X = 1\n", "baseline file with spaces")
    marker = _join(("gitleaks", ":allow"))
    (repo / "dir with spaces/file.py").write_text(f'X = "val"  # {marker}\n', encoding="utf-8")
    fake_pkcs8 = _join(("-----BEGIN ", "PRIVATE KEY-----"))
    (repo / "key.pem").write_text(f"{fake_pkcs8}\nnot-a-real-key\n", encoding="utf-8")

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert any(f["rule_id"] == "omlx-ssh-private-key" for f in rep["dir_scan"]["findings"])
    assert rep["suppression_audit"]["ok"] is False
    v0 = rep["suppression_audit"]["violations"][0]
    assert v0["scope"] == "working_tree_diff"
    assert v0["file"] == "dir with spaces/file.py"


def test_empty_report_and_bad_exit_code_and_toml_brackets_parser(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "edge_repo"
    base_sha = _init_git_repo(repo)

    # Empty report file fails closed
    empty_bin = tmp_path / "empty_gitleaks.py"
    empty_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if 'version' in sys.argv:\n"
        "    print('fake-0.0.0')\n"
        "    sys.exit(0)\n"
        "idx = sys.argv.index('--report-path') + 1\n"
        "pathlib.Path(sys.argv[idx]).write_text('', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    empty_bin.chmod(0o755)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda n: str(empty_bin) if n == "gitleaks" else None)
    rep_empty = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_empty["overall_ok"] is False
    assert rep_empty["git_scan"]["ok"] is False
    assert rep_empty["dir_scan"]["ok"] is False

    # Non-0/1 exit code fails closed
    err_bin = tmp_path / "err_gitleaks.py"
    err_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if 'version' in sys.argv:\n"
        "    print('fake-0.0.0')\n"
        "    sys.exit(0)\n"
        "sys.stderr.write('boom config error\\n')\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    err_bin.chmod(0o755)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda n: str(err_bin) if n == "gitleaks" else None)
    rep_err = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_err["overall_ok"] is False
    assert rep_err["git_scan"]["exit_code"] == 2
    assert rep_err["dir_scan"]["exit_code"] == 2

    # Fallback TOML string-array parser preserves regex character classes containing `[` and `]`
    sample_block = "paths = ['''^tests/[a-z0-9_]+\\.py$''']\nregexes = ['''FIXTURE_[0-9]{4}''']\n"
    assert gate0_gitleaks._parse_toml_string_array(sample_block, "paths") == [r"^tests/[a-z0-9_]+\.py$"]
    assert gate0_gitleaks._parse_toml_string_array(sample_block, "regexes") == [r"FIXTURE_[0-9]{4}"]


def test_working_tree_dir_scan_catches_uncommitted_ssh_and_gitlab_url_leak(tmp_path: Path) -> None:
    repo = tmp_path / "dir_leak_repo"
    base_sha = _init_git_repo(repo)
    fake_ssh_hdr = _join(("-----BEGIN ", "OPENSSH PRIVATE KEY-----"))
    fake_url_tok = _join(("tok", "0123456789abcdefXYZ"))
    (repo / "id_ed25519").write_text(f"{fake_ssh_hdr}\nnot-a-real-key\n", encoding="utf-8")
    (repo / "remote.txt").write_text(
        f"https://oauth2:{fake_url_tok}@gitlab.example.com/dsp41/omlx.git\n",
        encoding="utf-8",
    )

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is True
    assert rep["dir_scan"]["ok"] is False
    rules = {f["rule_id"] for f in rep["dir_scan"]["findings"]}
    assert "omlx-ssh-private-key" in rules
    assert "omlx-gitlab-token-file-leak" in rules
    assert fake_url_tok not in json.dumps(rep)


def test_newly_added_gitleaks_allow_suppression_fails_closed(tmp_path: Path) -> None:
    repo = tmp_path / "supp_repo"
    base_sha = _init_git_repo(repo)
    marker = "gitleaks" + ":allow"
    _commit_file(repo, "cfg.py", f'X = "placeholder"  # {marker}\n', "add suppression")

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["suppression_audit"]["ok"] is False
    assert rep["suppression_audit"]["violations_count"] == 1
    assert rep["suppression_audit"]["violations"][0]["file"] == "cfg.py"
    assert rep["suppression_audit"]["violations"][0]["rule_id"] == "unauthorized-gitleaks-allow"


def test_missing_gitleaks_binary_fails_closed(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "missing_bin_repo"
    base_sha = _init_git_repo(repo)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda _name: None)

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert rep["git_scan"]["skipped"] is False
    assert rep["dir_scan"]["ok"] is False
    assert rep["suppression_audit"]["ok"] is False


def test_missing_or_unreachable_base_sha_fails_closed(tmp_path: Path) -> None:
    repo = tmp_path / "base_sha_repo"
    _init_git_repo(repo)

    rep_missing = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha="",
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_missing["overall_ok"] is False
    assert rep_missing["git_scan"]["ok"] is False
    assert rep_missing["suppression_audit"]["ok"] is False

    rep_unreach = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha="deadbeef" * 5,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_unreach["overall_ok"] is False
    assert rep_unreach["git_scan"]["ok"] is False


def test_malformed_json_report_fails_closed(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "bad_json_repo"
    base_sha = _init_git_repo(repo)
    fake_bin = tmp_path / "fake_gitleaks.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if 'version' in sys.argv:\n"
        "    print('fake-0.0.0')\n"
        "    sys.exit(0)\n"
        "idx = sys.argv.index('--report-path') + 1\n"
        "pathlib.Path(sys.argv[idx]).write_text('{not valid json', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda n: str(fake_bin) if n == "gitleaks" else None)

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert rep["dir_scan"]["ok"] is False


def test_gate6_blocks_when_gate0_gitleaks_missing_or_failed() -> None:
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    g1 = {
        "overall_ok": True,
        "weight_free_guard": {"ok": True},
        "py_compile": {"ok": True, "files_compiled": 1},
        "cpp20_werror": {"ok": True, "skipped": True},
        "pytest_cpu": {"ok": True, "skipped": False},
    }
    g1_native = {
        "overall_ok": True,
        "cpp20_werror": {"ok": True, "skipped": False, "files_checked": 1, "cpp_files_checked": 1, "mm_files_checked": 0},
        "metal41_werror": {"ok": True, "skipped": False, "shaders_passed": 8, "shaders_total": 8},
        "metal41_zero_spill": {"ok": True, "skipped": False},
        "build_ext": {"ok": True, "skipped": False},
    }
    g2 = {"overall_ok": True, "mode": "live", "failures": []}
    g3 = {"overall_ok": True, "deterministic": {"pillars_touched": ["p1"]}, "agent_review": {"executed": True, "ok": True}}
    g4 = {"overall_ok": True, "suites": [], "file_mutations": []}
    g5 = {"overall_ok": True, "total_online_cores": 36, "estimated_speedup_vs_mac_studio_only": 1.0, "online_nodes": []}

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
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=None, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_missing
    assert "0 | Gitleaks Secret Scan | `MISSING/FAIL`" in md_missing

    g0_fail = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": True, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    md_skipped = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_fail, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
    )
    assert "BLOCKED — CI GATE FAILURE" in md_skipped
    assert "0 | Gitleaks Secret Scan | `MISSING/FAIL`" in md_skipped
    assert "AUTO-MERGE AUTHORIZED" not in md_skipped

    g0_ok = {
        "overall_ok": True,
        "git_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "dir_scan": {"ok": True, "skipped": False, "findings_count": 0},
        "suppression_audit": {"ok": True, "skipped": False, "violations_count": 0},
    }
    md_ok = generate_merge_report.build_markdown_report(
        g1, g2, g3, g4, g5, thresholds, g0_gitleaks=g0_ok, g0_sast_cpu=g0_sast_cpu_ok, g0_sast_macos=g0_sast_macos_ok, g1_native=g1_native, g1b_cov=g1b_cov_ok, bypass_human_review=True
    )
    assert "0 | Gitleaks Secret Scan | `PASS`" in md_ok
    assert "AUTO-MERGE AUTHORIZED" in md_ok


def test_gitlab_ci_wires_gate0_gitleaks_and_full_depth() -> None:
    yml = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert 'GIT_DEPTH: "0"' in yml
    assert yml.index("gate0_security_and_sast") < yml.index("gate1_unit_and_compile")
    assert "gitleaks_secret_scan:" in yml
    assert "artifacts/gate0_gitleaks.json" in yml
    assert "job: gitleaks_secret_scan" in yml


def test_secret_in_build_committed_and_deleted_caught_and_dir_only_exclude_preserved(tmp_path: Path) -> None:
    repo = tmp_path / "build_history_secret_repo"
    base_sha = _init_git_repo(repo)
    fake_secret = _fake_glpat_routed()
    target = repo / "build" / "leak.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f'TOKEN = "{fake_secret}"\n', encoding="utf-8")
    subprocess.run(["git", "add", "-f", "build/leak.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "commit secret in build/"], cwd=repo, check=True)
    subprocess.run(["git", "rm", "-q", "build/leak.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "delete secret in build/"], cwd=repo, check=True)

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["git_scan"]["findings"])
    assert fake_secret not in json.dumps(rep)
    assert rep["dir_scan"]["ok"] is False
    assert rep["dir_scan"]["tracked_build_files"] == ["build/leak.py"]
    assert rep["dir_scan"]["forbidden_artifact_files"] == ["build/leak.py"]

    # Untracked local build/ artifact remains excluded from dir_scan so normal builds do not add noise.
    clean_repo = tmp_path / "clean_untracked_build_repo"
    clean_base = _init_git_repo(clean_repo)
    (clean_repo / "build").mkdir()
    (clean_repo / "build" / "generated.txt").write_text(f'TOKEN = "{fake_secret}"\n', encoding="utf-8")
    rep_clean = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=clean_repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=clean_base,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_clean["overall_ok"] is True
    assert rep_clean["dir_scan"]["ok"] is True
    assert rep_clean["dir_scan"]["findings_count"] == 0


def test_tracked_and_committed_lake_and_pycache_pyc_fail_closed(tmp_path: Path) -> None:
    repo = tmp_path / "lake_pycache_repo"
    base_sha = _init_git_repo(repo)
    lake_file = repo / ".lake" / "cache.txt"
    lake_file.parent.mkdir(parents=True, exist_ok=True)
    fake_secret = _fake_glpat()
    lake_file.write_text(f'TOKEN = "{fake_secret}"\n', encoding="utf-8")

    pyc_file = repo / "pkg" / "__pycache__" / "mod.pyc"
    pyc_file.parent.mkdir(parents=True, exist_ok=True)
    pyc_file.write_bytes(b"\x00\x01binary-pyc-payload\n")

    subprocess.run(["git", "add", "-f", ".lake/cache.txt", "pkg/__pycache__/mod.pyc"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "force-add .lake and pyc"], cwd=repo, check=True)

    # Also verify history check catches them after deletion.
    subprocess.run(["git", "rm", "-q", ".lake/cache.txt", "pkg/__pycache__/mod.pyc"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "delete .lake and pyc"], cwd=repo, check=True)

    rep = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep["overall_ok"] is False
    assert rep["git_scan"]["ok"] is False
    assert any(f["rule_id"] == "omlx-gitlab-pat" for f in rep["git_scan"]["findings"])
    assert fake_secret not in json.dumps(rep)
    assert rep["dir_scan"]["ok"] is False
    assert rep["dir_scan"]["forbidden_artifact_files"] == [".lake/cache.txt", "pkg/__pycache__/mod.pyc"]


def test_scan_diff_catches_plus_plus_lines_without_header_hijack() -> None:
    marker = _join(("gitleaks", ":allow"))
    diff_text = "\n".join([
        "diff --git a/src/demo.cpp b/src/demo.cpp",
        "index 1111111..2222222 100644",
        "--- a/src/demo.cpp",
        "+++ b/src/demo.cpp",
        "@@ -10,1 +10,4 @@ void f() {",
        " int x = 0;",
        f"+++i; // {marker}",
        f"+++ foo // {marker}",
        f"+int y = 1; // {marker}",
        "@@ -20,1 +23,1 @@",
        f"-int old_val = 0;",
        f"+int new_val = 0; // {marker}",
        r"\ No newline at end of file",
    ])
    violations = gate0_gitleaks._scan_diff_for_suppressions(diff_text, "mr_diff", [])
    assert violations == [
        {"rule_id": "unauthorized-gitleaks-allow", "file": "src/demo.cpp", "start_line": 11, "scope": "mr_diff"},
        {"rule_id": "unauthorized-gitleaks-allow", "file": "src/demo.cpp", "start_line": 12, "scope": "mr_diff"},
        {"rule_id": "unauthorized-gitleaks-allow", "file": "src/demo.cpp", "start_line": 13, "scope": "mr_diff"},
        {"rule_id": "unauthorized-gitleaks-allow", "file": "src/demo.cpp", "start_line": 23, "scope": "mr_diff"},
    ]


def test_suppression_allowlist_tomllib_and_and_semantics(tmp_path: Path) -> None:
    import importlib

    # Verify stdlib tomllib path is exercised when running on Python 3.11+ (e.g. CI venv 3.12).
    if sys.version_info >= (3, 11):
        assert importlib.import_module("tomllib") is not None

    marker = _join(("gitleaks", ":allow"))
    cfg = tmp_path / "supp_allow.toml"
    cfg.write_text(
        "[[allowlists]]\n"
        'description = "SUPPRESSION_ALLOW: verified fixture"\n'
        "paths = ['''^tests/fixtures/[a-z0-9_]+\\.py$''']\n"
        "regexes = ['''^OK_FIXTURE_[0-9]{2} = ''']\n",
        encoding="utf-8",
    )

    repo = tmp_path / "supp_and_repo"
    base_sha = _init_git_repo(repo)
    # Matches BOTH paths and regexes -> allowed.
    _commit_file(repo, "tests/fixtures/ok_case.py", f'OK_FIXTURE_01 = "v"  # {marker}\n', "allowed")
    res_ok = gate0_gitleaks.run_suppression_audit(repo, base_sha, "HEAD", cfg)
    assert res_ok["ok"] is True
    assert res_ok["violations_count"] == 0

    # Matches ONLY paths (regex mismatch) -> MUST fail.
    base_only_path = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    _commit_file(repo, "tests/fixtures/bad_line.py", f'OTHER_LINE = "v"  # {marker}\n', "path only")
    res_path_only = gate0_gitleaks.run_suppression_audit(repo, base_only_path, "HEAD", cfg)
    assert res_path_only["ok"] is False
    assert res_path_only["violations_count"] == 1
    assert res_path_only["violations"][0]["file"] == "tests/fixtures/bad_line.py"

    # Matches ONLY regexes (path mismatch) -> MUST fail.
    base_only_regex = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    _commit_file(repo, "src/bad_path.py", f'OK_FIXTURE_02 = "v"  # {marker}\n', "regex only")
    res_regex_only = gate0_gitleaks.run_suppression_audit(repo, base_only_regex, "HEAD", cfg)
    assert res_regex_only["ok"] is False
    assert res_regex_only["violations_count"] == 1
    assert res_regex_only["violations"][0]["file"] == "src/bad_path.py"


def test_missing_or_empty_config_and_timeout_and_invalid_json_shapes(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "robustness_repo"
    base_sha = _init_git_repo(repo)

    # Missing config file fails closed.
    rep_missing_cfg = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=tmp_path / "does_not_exist.toml",
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_missing_cfg["overall_ok"] is False
    assert rep_missing_cfg["git_scan"]["ok"] is False
    assert rep_missing_cfg["dir_scan"]["ok"] is False
    assert rep_missing_cfg["suppression_audit"]["ok"] is False
    assert any("missing or empty" in err for err in rep_missing_cfg["git_scan"]["errors"])

    # Empty config file fails closed.
    empty_cfg = tmp_path / "empty.toml"
    empty_cfg.write_text("", encoding="utf-8")
    rep_empty_cfg = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=empty_cfg,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_empty_cfg["overall_ok"] is False
    assert any("missing or empty" in err for err in rep_empty_cfg["dir_scan"]["errors"])

    # Non-list JSON report fails closed.
    obj_json_bin = tmp_path / "obj_json_gitleaks.py"
    obj_json_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if 'version' in sys.argv:\n"
        "    print('fake-0.0.0')\n"
        "    sys.exit(0)\n"
        "idx = sys.argv.index('--report-path') + 1\n"
        "pathlib.Path(sys.argv[idx]).write_text('{\"findings\": []}', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    obj_json_bin.chmod(0o755)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda n: str(obj_json_bin) if n == "gitleaks" else None)
    rep_obj_json = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_obj_json["overall_ok"] is False
    assert any("expected JSON list" in err for err in rep_obj_json["git_scan"]["errors"])

    # Non-dict entry inside JSON list fails closed.
    bad_entry_bin = tmp_path / "bad_entry_gitleaks.py"
    bad_entry_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if 'version' in sys.argv:\n"
        "    print('fake-0.0.0')\n"
        "    sys.exit(0)\n"
        "idx = sys.argv.index('--report-path') + 1\n"
        "pathlib.Path(sys.argv[idx]).write_text('[\"not-a-dict\"]', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    bad_entry_bin.chmod(0o755)
    monkeypatch.setattr(gate0_gitleaks.shutil, "which", lambda n: str(bad_entry_bin) if n == "gitleaks" else None)
    rep_bad_entry = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
    )
    assert rep_bad_entry["overall_ok"] is False
    assert any("expected dict entry" in err for err in rep_bad_entry["dir_scan"]["errors"])

    # subprocess.TimeoutExpired fails closed.
    real_run = gate0_gitleaks._run

    def _timeout_on_gitleaks(cmd, *, cwd, timeout=300):
        if Path(cmd[0]).name == "bad_entry_gitleaks.py" and len(cmd) > 1 and cmd[1] in ("git", "dir"):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        return real_run(cmd, cwd=cwd, timeout=timeout)

    monkeypatch.setattr(gate0_gitleaks, "_run", _timeout_on_gitleaks)
    rep_timeout = gate0_gitleaks.run_gate0_gitleaks(
        repo_root=repo,
        config_path=GITLEAKS_CONFIG,
        base_sha=base_sha,
        head_sha="HEAD",
        require_base_sha=True,
        timeout=7,
    )
    assert rep_timeout["overall_ok"] is False
    assert any("timed out after 7s" in err for err in rep_timeout["git_scan"]["errors"])
    assert any("timed out after 7s" in err for err in rep_timeout["dir_scan"]["errors"])


def test_non_utf8_diff_bytes_and_main_exit_codes(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "non_utf8_main_repo"
    base_sha = _init_git_repo(repo)
    out_pass = tmp_path / "pass.json"
    out_fail = tmp_path / "fail.json"

    # main() returns 0 and writes JSON report on clean repo.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate0_gitleaks.py",
            "--repo-root",
            str(repo),
            "--config",
            str(GITLEAKS_CONFIG),
            "--base-sha",
            base_sha,
            "--head-sha",
            "HEAD",
            "--out",
            str(out_pass),
        ],
    )
    rc_pass = gate0_gitleaks.main()
    assert rc_pass == 0
    assert json.loads(out_pass.read_text(encoding="utf-8"))["overall_ok"] is True

    # Commit invalid UTF-8 bytes alongside an unauthorized suppression.
    marker = _join(("gitleaks", ":allow"))
    bin_file = repo / "latin1.txt"
    bin_file.write_bytes(b"\xff\xfeheader  # " + marker.encode("ascii") + b"\n")
    subprocess.run(["git", "add", "latin1.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "non-utf8 suppression"], cwd=repo, check=True)

    # main() must not raise UnicodeDecodeError, must write JSON report, and must return 1.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate0_gitleaks.py",
            "--repo-root",
            str(repo),
            "--config",
            str(GITLEAKS_CONFIG),
            "--base-sha",
            base_sha,
            "--head-sha",
            "HEAD",
            "--out",
            str(out_fail),
        ],
    )
    rc_fail = gate0_gitleaks.main()
    assert rc_fail == 1
    rep_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert rep_fail["overall_ok"] is False
    assert rep_fail["suppression_audit"]["ok"] is False
    assert rep_fail["suppression_audit"]["violations_count"] == 1
    assert rep_fail["suppression_audit"]["violations"][0]["file"] == "latin1.txt"
