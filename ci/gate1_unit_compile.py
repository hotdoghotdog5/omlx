#!/usr/bin/env python3
"""Gate 1: Fast CPU unit tests, py_compile, C++20 -Werror, Metal 4.1 -Werror, and weight-free guard.

Exits non-zero on any compiler warning/error, forbidden large weight/binary file in diff,
or failing CPU unit test. Writes structured JSON to --out (default artifacts/gate1_unit_compile.json).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = (
    ".safetensors",
    ".gguf",
    ".ggml",
    ".bin",
    ".pt",
    ".pth",
    ".omlx_v41_arena",
    ".metallib",
    ".so",
    ".dylib",
)

ALLOWLIST_PREFIXES = ("tests/fixtures/prefill_contract/",)
MAX_NEW_BLOB_BYTES = 20 * 1024 * 1024  # 20 MiB hard ceiling on non-allowlisted MR files


def find_cryptex_metal_bin() -> Path | None:
    """Locate macOS Cryptex Metal 4.1 toolchain bin directory, if present.

    Matches formal/silicon/check_applegpu_nt.py: prefer `xcodebuild -showComponent
    MetalToolchain` -> `Toolchain Search Path:` / `Metal.xctoolchain/usr/bin`, then
    the cryptexd mount glob (`Metal.xctoolchain/usr/bin`), then `xcrun --find metal`.
    """
    try:
        rc_xb = subprocess.run(
            ["xcodebuild", "-showComponent", "MetalToolchain"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        rc_xb = None
    if rc_xb is not None and rc_xb.returncode == 0:
        for line in rc_xb.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                base = Path(line.split("Toolchain Search Path:", 1)[1].strip())
                cand = base / "Metal.xctoolchain" / "usr" / "bin"
                if (cand / "metal").is_file() and (cand / "metallib").is_file():
                    return cand

    metal_tc = Path("/var/run/com.apple.security.cryptexd/mnt")
    try:
        if metal_tc.exists():
            for p in sorted(metal_tc.glob("com.apple.MobileAsset.MetalToolchain*/Metal.xctoolchain/usr/bin")):
                if (p / "metal").is_file():
                    return p
    except OSError:
        pass

    if shutil.which("xcrun"):
        res = subprocess.run(
            ["xcrun", "--find", "metal"], capture_output=True, text=True, check=False
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).parent

    clt_bin = Path("/Library/Developer/CommandLineTools/usr/bin")
    if (clt_bin / "metal").is_file():
        return clt_bin
    return None


def _validate_git_ref(ref: str, label: str = "git ref") -> str:
    if not isinstance(ref, str) or not ref or ref.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in ref):
        raise ValueError(f"invalid {label}: {ref!r}")
    return ref


def _is_test_py(rel: str) -> bool:
    name = Path(rel).name
    return rel.startswith("tests/") or name.startswith("test_") or name.endswith("_test.py")


def check_weight_free_diff(base_sha: str | None) -> Dict[str, Any]:
    """Ensure no model weights, binaries, or >20 MiB files enter via the MR diff."""
    violations: List[str] = []
    files: List[str] = []
    git_bin = shutil.which("git") or "/usr/bin/git"
    if base_sha:
        _validate_git_ref(base_sha, "base_sha")
        cmd = [git_bin, "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames", "-z", "--diff-filter=ACMR", f"{base_sha}..HEAD", "--"]
    else:
        cmd = [git_bin, "-c", "core.quotepath=false", "ls-files", "-z"]
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=False, check=False)
    if res.returncode != 0:
        err_txt = os.fsdecode(res.stderr or res.stdout).strip()
        label = "git diff" if base_sha else "git ls-files"
        return {
            "ok": False,
            "checked_files": 0,
            "violations": [f"{label} failed (exit {res.returncode}): {err_txt}"],
        }
    files = [os.fsdecode(entry) for entry in res.stdout.split(b"\0") if entry]

    for rel in files:
        safe_rel = rel.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="backslashreplace")
        if rel.startswith(".unbounded-pillars/"):
            violations.append(f"forbidden lockfile path modified: {safe_rel}")
        if rel.endswith(FORBIDDEN_SUFFIXES) and not rel.startswith(ALLOWLIST_PREFIXES):
            violations.append(f"forbidden weight/binary suffix: {safe_rel}")
        fp = REPO_ROOT / rel
        if fp.is_file() and not rel.startswith(ALLOWLIST_PREFIXES):
            sz = fp.stat().st_size
            if sz > MAX_NEW_BLOB_BYTES:
                violations.append(f"file exceeds 20 MiB cap ({sz / (1024 * 1024):.2f} MiB): {safe_rel}")

    return {"ok": len(violations) == 0, "checked_files": len(files), "violations": violations}


def check_py_compile() -> Dict[str, Any]:
    """Compile-check Python files across ci/, formal/, and omlx/."""
    errors: List[str] = []
    count = 0
    for root_name in ("ci", "formal"):
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for py in sorted(root.rglob("*.py")):
            count += 1
            try:
                py_compile.compile(str(py), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"{py.relative_to(REPO_ROOT)}: {exc}")
    # Also compile any Python files modified in omlx/ or tests/
    for root_name in ("omlx", "tests"):
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for py in sorted(root.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            count += 1
            try:
                py_compile.compile(str(py), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"{py.relative_to(REPO_ROOT)}: {exc}")
    return {"ok": len(errors) == 0, "files_compiled": count, "errors": errors}


def _find_macos_sdk() -> Path | None:
    """Locate macOS SDK dynamically via xcrun before falling back to known CLT SDK paths."""
    if shutil.which("xcrun"):
        res = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            cand = Path(res.stdout.strip())
            if cand.is_dir():
                return cand
    for cand in (
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"),
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
    ):
        if cand.is_dir():
            return cand
    return None


class ManifestValidationError(ValueError):
    """Base error for pure-CPU unit test manifest validation failures."""


class ManifestNotFoundError(FileNotFoundError):
    """Raised when the pure-CPU unit test manifest file does not exist."""


class ManifestTestMissingError(FileNotFoundError):
    """Raised when one or more test files listed in the manifest are missing from repo."""


def _locate_nanobind_includes(ext_python: str | None = None) -> tuple[list[str], str | None]:
    """Locate Python + nanobind include flags for Objective-C++ extension syntax checks."""
    py_candidates: List[str] = []
    for cand in (
        (ext_python or "").strip(),
        os.environ.get("OMLX_VENV_PYTHON", "").strip(),
        sys.executable,
        "/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python",
        "/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python",
    ):
        if cand and Path(cand).is_file() and cand not in py_candidates:
            py_candidates.append(cand)

    probe = (
        "import json, sysconfig, pathlib, nanobind; "
        "nb = pathlib.Path(nanobind.include_dir()).resolve(); "
        "rb = nb.parent / 'ext' / 'robin_map' / 'include'; "
        "print(json.dumps([sysconfig.get_path('include'), str(nb), str(rb) if rb.is_dir() else str(nb.parent / 'src')]))"
    )
    for py_bin in py_candidates:
        try:
            res = subprocess.run([py_bin, "-c", probe], capture_output=True, text=True, check=False)
        except OSError:
            continue
        if res.returncode == 0 and res.stdout.strip():
            try:
                dirs = json.loads(res.stdout.strip().splitlines()[-1])
                return [f"-I{d}" for d in dirs if d], None
            except json.JSONDecodeError:
                continue
    return [], "nanobind include directories not found in active python or omlx-venv"


def check_cpp20_syntax(
    *,
    require_cpp20: bool = False,
    include_objcxx: bool = False,
    require_objcxx: bool = False,
    ext_python: str | None = None,
) -> Dict[str, Any]:
    """Syntax-check pure C++20 (*.cpp) and optional Objective-C++20 (*.mm) sources with -Werror."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        if require_cpp20 or require_objcxx:
            return {
                "ok": False,
                "skipped": False,
                "reason": "no clang++ or g++ available (required)",
                "errors": ["missing required C++20 compiler (clang++/g++)"],
            }
        return {"ok": True, "skipped": True, "reason": "no clang++ or g++ available"}
    native_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
    if not native_dir.exists():
        if require_cpp20 or require_objcxx:
            return {
                "ok": False,
                "skipped": False,
                "reason": "native dir absent (required)",
                "errors": ["omlx/native/deepseek_v41_metal41 directory absent"],
            }
        return {"ok": True, "skipped": True, "reason": "native dir absent"}

    inc_dir = native_dir / "include"
    runtime_dir = native_dir / "runtime"
    sdk = _find_macos_sdk() if sys.platform == "darwin" else None
    sdk_flags = ["-isysroot", str(sdk)] if sdk else []

    cpp_files = sorted(native_dir.rglob("*.cpp"))
    checked: List[str] = []
    skipped_nb_cpp: List[str] = []
    errors: List[str] = []
    if require_cpp20 and not cpp_files:
        errors.append("no .cpp C++20 files found under native dir (required)")

    nb_resolved = False
    nb_flags: List[str] = []
    nb_err: str | None = None

    def _ensure_nb() -> tuple[list[str], str | None]:
        nonlocal nb_resolved, nb_flags, nb_err
        if not nb_resolved:
            nb_flags, nb_err = _locate_nanobind_includes(ext_python=ext_python)
            nb_resolved = True
        return nb_flags, nb_err

    for cf in cpp_files:
        rel = str(cf.relative_to(REPO_ROOT))
        try:
            cf_text = cf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            cf_text = ""
        needs_nb = "nanobind/" in cf_text
        extra_inc: List[str] = [f"-I{cf.parent}"]
        if needs_nb:
            flags, err_msg = _ensure_nb()
            if err_msg:
                if require_cpp20 or require_objcxx:
                    errors.append(f"{rel}: C++20 nanobind check failed: {err_msg}")
                else:
                    skipped_nb_cpp.append(rel)
                continue
            extra_inc.extend(flags)
        cmd = [
            cxx,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsyntax-only",
            *sdk_flags,
            f"-I{inc_dir}",
            *extra_inc,
            str(cf),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        checked.append(rel)
        if res.returncode != 0:
            errors.append(f"{rel}: {(res.stderr or res.stdout).strip()[:800]}")

    mm_checked: List[str] = []
    check_mm = include_objcxx or require_objcxx
    if check_mm:
        if sys.platform != "darwin":
            if require_objcxx:
                errors.append("Objective-C++ (*.mm) syntax check required on macOS but running on non-darwin host")
        elif "clang++" not in Path(cxx).name:
            if require_objcxx:
                errors.append(f"Objective-C++ (*.mm) syntax check requires clang++, found {cxx}")
        else:
            mm_files = sorted(native_dir.rglob("*.mm"))
            if require_objcxx and not mm_files:
                errors.append("no .mm Objective-C++ files found under native dir (required)")
            for mf in mm_files:
                rel = str(mf.relative_to(REPO_ROOT))
                try:
                    mf_text = mf.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    mf_text = ""
                needs_nb = "nanobind/" in mf_text
                extra_mm_inc: List[str] = []
                if needs_nb:
                    mm_nb_flags, mm_nb_err = _ensure_nb()
                    if mm_nb_err:
                        errors.append(f"{rel}: Objective-C++ nanobind check failed: {mm_nb_err}")
                        continue
                    extra_mm_inc.extend(mm_nb_flags)
                cmd = [
                    cxx,
                    "-x",
                    "objective-c++",
                    "-std=c++20",
                    "-fobjc-arc",
                    "-fobjc-arc-exceptions",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsyntax-only",
                    *sdk_flags,
                    f"-I{inc_dir}",
                    f"-I{runtime_dir}",
                    *extra_mm_inc,
                    str(mf),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                mm_checked.append(rel)
                if res.returncode != 0:
                    errors.append(f"{rel}: {(res.stderr or res.stdout).strip()[:800]}")

    return {
        "ok": len(errors) == 0,
        "skipped": False,
        "compiler": cxx,
        "files_checked": len(checked) + len(mm_checked),
        "cpp_files_checked": len(checked),
        "mm_files_checked": len(mm_checked),
        "skipped_nanobind_cpp": skipped_nb_cpp,
        "errors": errors,
    }


def check_metal41_shaders(*, require_metal: bool = False) -> Dict[str, Any]:
    """Compile all Metal 4.1 shaders with -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror."""
    tc_bin = find_cryptex_metal_bin()
    shader_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders"
    inc_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/include"
    if not shader_dir.exists():
        if require_metal:
            return {
                "ok": False,
                "skipped": False,
                "reason": "shader dir absent (required)",
                "errors": ["omlx/native/deepseek_v41_metal41/shaders directory absent"],
            }
        return {"ok": True, "skipped": True, "reason": "shader dir absent"}
    if not tc_bin or not (tc_bin / "metal").is_file():
        if require_metal:
            return {
                "ok": False,
                "skipped": False,
                "reason": "Metal 4.1 Cryptex toolchain not installed on this host (required)",
                "errors": ["Metal 4.1 compiler not found"],
            }
        return {"ok": True, "skipped": True, "reason": "Metal 4.1 Cryptex toolchain not installed on this host"}

    metal_bin = str(tc_bin / "metal")
    ver = subprocess.run([metal_bin, "--version"], capture_output=True, text=True, check=False)
    ver_out = (ver.stdout + ver.stderr).lower()
    if ver.returncode != 0 or "cannot execute tool" in ver_out or "missing metal toolchain" in ver_out:
        if require_metal:
            return {
                "ok": False,
                "skipped": False,
                "reason": "Metal 4.1 Cryptex toolchain inaccessible in current session (required)",
                "errors": [f"Metal 4.1 compiler inaccessible: {(ver.stdout + ver.stderr).strip()[:400]}"],
            }
        return {"ok": True, "skipped": True, "reason": "Metal 4.1 Cryptex toolchain inaccessible in current session"}

    sdk = _find_macos_sdk() if sys.platform == "darwin" else None
    sdk_flags = ["-isysroot", str(sdk)] if sdk else []

    shaders = sorted(shader_dir.glob("*.metal"))
    if require_metal and not shaders:
        return {
            "ok": False,
            "skipped": False,
            "reason": "no .metal shaders found (required)",
            "errors": ["shader dir contains 0 .metal files"],
        }
    errors: List[str] = []
    passed: List[str] = []
    with tempfile.TemporaryDirectory(prefix="omlx_gate1_metal_") as td:
        tmp = Path(td)
        for sh in shaders:
            air = tmp / f"{sh.stem}.air"
            cmd = [
                metal_bin,
                *sdk_flags,
                "-std=metal4.1",
                "-fmetal-math-mode=safe",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(inc_dir),
                "-c",
                str(sh),
                "-o",
                str(air),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                passed.append(sh.name)
            else:
                errors.append(f"{sh.name}: {(res.stderr or res.stdout).strip()[:800]}")
    return {
        "ok": len(errors) == 0,
        "skipped": False,
        "toolchain": str(tc_bin),
        "shaders_total": len(shaders),
        "shaders_passed": len(passed),
        "errors": errors,
    }


def load_cpu_unit_tests(
    manifest_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    raise_on_error: bool = False,
) -> tuple[List[str], List[str]]:
    """Load and validate the cross-platform pure-CPU unit test manifest."""
    root = repo_root or REPO_ROOT
    path = manifest_path or (root / "ci/cpu_unit_tests.json")
    if not path.is_file():
        msg = f"missing pure-CPU unit test manifest: {path}"
        if raise_on_error:
            raise ManifestNotFoundError(msg)
        return [], [msg]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"invalid pure-CPU unit test manifest {path}: {exc}"
        if raise_on_error:
            raise ManifestValidationError(msg) from exc
        return [], [msg]
    raw_tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(raw_tests, list) or not raw_tests:
        msg = f"pure-CPU unit test manifest {path} must define a non-empty 'tests' list of paths"
        if raise_on_error:
            raise ManifestValidationError(msg)
        return [], [msg]
    repo_resolved = root.resolve()
    seen: set[str] = set()
    invalid: List[str] = []
    dups: List[str] = []
    escaped: List[str] = []
    missing: List[str] = []
    for idx, t in enumerate(raw_tests):
        if not isinstance(t, str) or not t.strip():
            invalid.append(f"index {idx}: {t!r}")
            continue
        if t in seen:
            dups.append(t)
            continue
        seen.add(t)
        resolved = (root / t).resolve()
        if not resolved.is_relative_to(repo_resolved):
            escaped.append(t)
        elif not resolved.is_file():
            missing.append(t)
    errors: List[str] = []
    if invalid:
        errors.append(f"pure-CPU unit test manifest {path} contains invalid entries: {invalid}")
    if dups:
        errors.append(f"pure-CPU unit test manifest {path} contains duplicate entries: {dups}")
    if escaped:
        errors.append(f"pure-CPU unit test manifest {path} escapes repo root: {escaped}")
    if missing:
        errors.append(f"pure-CPU unit test file(s) missing from repo: {missing}")
    if errors:
        if raise_on_error:
            msg = "; ".join(errors)
            if missing and not (invalid or dups or escaped):
                raise ManifestTestMissingError(msg)
            raise ManifestValidationError(msg)
        return [], errors
    return list(raw_tests), []


def run_build_ext(ext_python: str = "") -> Dict[str, Any]:
    """Build native Metal 4.1 + O3B spec-host nanobind extensions so Gate 1b records its verdict atomically."""
    script = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/build_ext.py"
    if not script.is_file():
        return {"ok": False, "skipped": False, "errors": [f"build script missing: {script}"]}
    scripts: List[Path] = [script]
    spec_script = REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/build_spec_host.py"
    if spec_script.is_file():
        scripts.append(spec_script)
    py_bin = ext_python.strip() or os.environ.get("OMLX_VENV_PYTHON", "").strip()
    if not py_bin:
        cand = "/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python"
        py_bin = cand if Path(cand).is_file() else sys.executable
    tails: List[str] = []
    for sc in scripts:
        try:
            res = subprocess.run([py_bin, str(sc)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        except OSError as exc:
            return {
                "ok": False,
                "skipped": False,
                "python": py_bin,
                "errors": [f"failed executing {py_bin} {sc}: {exc}"],
            }
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-30:])
        tails.append(f"[{sc.name}]\n{tail}")
        if res.returncode != 0:
            return {
                "ok": False,
                "skipped": False,
                "python": py_bin,
                "exit_code": res.returncode,
                "errors": [f"{sc.name} exited {res.returncode}: {tail[:800]}"],
            }
    return {
        "ok": True,
        "skipped": False,
        "python": py_bin,
        "exit_code": 0,
        "scripts_built": [sc.name for sc in scripts],
        "summary_tail": "\n".join(tails),
    }


def check_metal41_zero_spill(*, require_metal: bool = False) -> dict[str, Any]:
    """Run offline AGX3 0-spill verifier (formal/silicon/check_applegpu_nt.py --fail-on-spill)."""
    checker = REPO_ROOT / "formal/silicon/check_applegpu_nt.py"
    if not checker.is_file():
        return {"ok": False, "skipped": False, "errors": [f"missing 0-spill verifier: {checker}"]}
    if not require_metal and find_cryptex_metal_bin() is None:
        return {"ok": True, "skipped": True, "reason": "Metal 4.1 toolchain not present"}
    res = subprocess.run(
        [sys.executable, str(checker), "--fail-on-spill"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-20:])
    return {"ok": res.returncode == 0, "skipped": False, "exit_code": res.returncode, "summary_tail": tail}


def _resolve_cov_targets(base_sha: str | None) -> list[str]:
    """Select coverage.py target directories/modules for modified non-test Python files."""
    if not base_sha:
        return ["ci"]
    _validate_git_ref(base_sha, "base_sha")
    git_bin = shutil.which("git") or "/usr/bin/git"
    res = subprocess.run(
        [git_bin, "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames", "-z", "--diff-filter=ACMR", f"{base_sha}..HEAD", "--"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git diff failed for coverage targets ({base_sha}..HEAD): {(res.stderr or res.stdout).strip()}")
    targets: list[str] = []
    seen: set[str] = set()
    for rel in res.stdout.split("\0"):
        if not rel or not rel.endswith(".py") or _is_test_py(rel):
            continue
        parts = Path(rel).parts
        if parts[0] in ("ci", "formal"):
            target = parts[0]
        elif len(parts) > 1:
            target = str(Path(*parts[:-1]))
        else:
            target = Path(rel).stem
        if target not in seen and (REPO_ROOT / rel).exists():
            seen.add(target)
            targets.append(target)
    if not targets:
        return ["ci"]
    # Prune redundant descendant directories so coverage.py never emits
    # ambiguous bare "__init__.py" entries across overlapping <source> roots.
    pruned: list[str] = []
    for cand in sorted(targets, key=lambda p: (len(Path(p).parts), p)):
        cand_parts = Path(cand).parts
        if any(
            len(Path(anc).parts) < len(cand_parts)
            and cand_parts[: len(Path(anc).parts)] == Path(anc).parts
            for anc in pruned
        ):
            continue
        pruned.append(cand)
    return pruned


def _resolve_pytest_python(pytest_cmd: list[str]) -> str:
    """Resolve the Python interpreter backing a pytest command."""
    if len(pytest_cmd) >= 2 and pytest_cmd[1] == "-m":
        return pytest_cmd[0]
    script_path = Path(pytest_cmd[0])
    sibling = script_path.with_name("python")
    if sibling.is_file():
        return str(sibling)
    if script_path.is_file():
        first = script_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0:1]
        if first and first[0].startswith("#!"):
            shebang = first[0][2:].strip().split()
            if shebang:
                if Path(shebang[0]).name == "env" and len(shebang) >= 2:
                    env_py = shutil.which(shebang[1])
                    if env_py:
                        return env_py
                elif Path(shebang[0]).is_file():
                    return shebang[0]
    return shutil.which("python3") or sys.executable


def _pytest_supports_cov(pytest_cmd: list[str]) -> bool:
    """Return True if the resolved pytest interpreter has pytest-cov installed."""
    py_bin = _resolve_pytest_python(pytest_cmd)
    probe = subprocess.run(
        [py_bin, "-c", "import pytest_cov"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return probe.returncode == 0


def check_cpu_unit_tests(
    pytest_args: List[str],
    *,
    require_pytest: bool = False,
    noconftest: bool = False,
    cov_xml: str | None = None,
    base_sha: str | None = None,
) -> Dict[str, Any]:
    """Run fast cross-platform pure-CPU unit tests (zero MLX/GPU/ANE, --noconftest)."""
    pytest_cmd: List[str] | None = None
    env_pytest = os.environ.get("CI_PYTEST_BIN")
    if env_pytest:
        pytest_cmd = [env_pytest]
    elif importlib.util.find_spec("pytest") is not None:
        pytest_cmd = [sys.executable, "-m", "pytest"]
    elif shutil.which("pytest"):
        pytest_cmd = [shutil.which("pytest") or "pytest"]
    else:
        for cand_py in (
            "/Users/omlx/dsp41-dspine/omlx-venv-085/bin/python",
            "/Users/omlx/dsp41-dspine/omlx-venv-084/bin/python",
        ):
            cand_pytest = str(Path(cand_py).with_name("pytest"))
            if Path(cand_pytest).is_file():
                pytest_cmd = [cand_pytest]
                break
            if Path(cand_py).is_file():
                try:
                    probe = subprocess.run(
                        [cand_py, "-c", "import pytest"], capture_output=True, text=True, check=False
                    )
                except OSError:
                    continue
                if probe.returncode == 0:
                    pytest_cmd = [cand_py, "-m", "pytest"]
                    break
    if not pytest_cmd:
        if require_pytest:
            return {
                "ok": False,
                "skipped": False,
                "reason": "pytest not found in PATH or active python (required)",
                "errors": ["missing required pytest binary/module"],
            }
        return {"ok": True, "skipped": True, "reason": "pytest not found in PATH"}

    using_manifest = not pytest_args
    cov_flags: list[str] = []
    cov_out: Path | None = None
    cov_targets: list[str] = []
    if cov_xml:
        if not _pytest_supports_cov(pytest_cmd):
            return {
                "ok": False,
                "skipped": False,
                "mode": "pure_cpu_manifest" if using_manifest else "explicit_targets",
                "errors": [f"pytest-cov not available in pytest environment ({' '.join(pytest_cmd)}) for --cov-xml"],
            }
        cov_out = Path(cov_xml)
        if not cov_out.is_absolute():
            cov_out = REPO_ROOT / cov_out
        cov_out = cov_out.resolve()
        if not cov_out.is_relative_to(REPO_ROOT.resolve()):
            return {
                "ok": False,
                "skipped": False,
                "mode": "pure_cpu_manifest" if using_manifest else "explicit_targets",
                "errors": [f"--cov-xml path escapes repository root: {cov_xml}"],
            }
        if cov_out.is_dir():
            return {
                "ok": False,
                "skipped": False,
                "mode": "pure_cpu_manifest" if using_manifest else "explicit_targets",
                "errors": [f"--cov-xml path is a directory, not a file: {cov_xml}"],
            }
        if cov_out.exists():
            cov_out.unlink()
        cov_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            cov_targets = _resolve_cov_targets(base_sha)
        except (RuntimeError, ValueError) as exc:
            return {
                "ok": False,
                "skipped": False,
                "mode": "pure_cpu_manifest" if using_manifest else "explicit_targets",
                "errors": [str(exc)],
            }
        for tgt in cov_targets:
            cov_flags.append(f"--cov={tgt}")
        cov_flags.extend(["--cov-branch", f"--cov-report=xml:{cov_out}"])

    if using_manifest:
        targets, manifest_errors = load_cpu_unit_tests()
        if manifest_errors:
            return {
                "ok": False,
                "skipped": False,
                "mode": "pure_cpu_manifest",
                "errors": manifest_errors,
            }
        cmd = [*pytest_cmd, "-q", "--noconftest", "-m", "not slow and not integration and not gpu", *cov_flags, *targets]
    else:
        targets = list(pytest_args)
        extra_args = ["--noconftest"] if noconftest else []
        cmd = [*pytest_cmd, "-q", *extra_args, "-m", "not slow and not integration and not gpu", *cov_flags, *targets]

    cov_env: dict[str, str] | None = None
    cov_file_base: Path | None = None
    if cov_out is not None:
        cov_file_base = cov_out.with_name(f".coverage.{os.getpid()}.{time.time_ns()}")
        cov_env = {**os.environ, "COVERAGE_FILE": str(cov_file_base)}
    try:
        res = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=cov_env,
            check=False,
        )
    finally:
        if cov_file_base is not None:
            for cov_part in cov_file_base.parent.glob(f"{cov_file_base.name}*"):
                cov_part.unlink()
    tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-30:])
    cov_ok = (cov_out is None) or cov_out.is_file()
    out: dict[str, Any] = {
        "ok": res.returncode == 0 and cov_ok,
        "skipped": False,
        "mode": "pure_cpu_manifest" if using_manifest else "explicit_targets",
        "test_files_count": len(targets),
        "pytest_cmd": " ".join(pytest_cmd),
        "exit_code": res.returncode,
        "summary_tail": tail,
    }
    if cov_out is not None:
        out["cov_xml"] = str(cov_xml)
        out["cov_targets"] = cov_targets
        if not cov_ok:
            out["errors"] = [f"expected coverage XML was not generated: {cov_out}"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-sha", default=os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or "")
    ap.add_argument("--out", default="artifacts/gate1_unit_compile.json")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--skip-metal", action="store_true")
    ap.add_argument("--require-cpp20", action="store_true")
    ap.add_argument("--require-objcxx", action="store_true")
    ap.add_argument("--require-metal", action="store_true")
    ap.add_argument("--require-pytest", action="store_true")
    ap.add_argument("--build-ext", action="store_true")
    ap.add_argument("--ext-python", default="")
    ap.add_argument("--pytest-target", action="append", default=[])
    ap.add_argument("--cov-xml", default="")
    args = ap.parse_args()
    if args.skip_metal and args.require_metal:
        ap.error("--skip-metal and --require-metal are mutually exclusive")
    if args.skip_pytest and args.require_pytest:
        ap.error("--skip-pytest and --require-pytest are mutually exclusive")

    t0 = time.monotonic()
    cpp_res = check_cpp20_syntax(
        require_cpp20=args.require_cpp20,
        include_objcxx=bool(args.require_objcxx),
        require_objcxx=args.require_objcxx,
        ext_python=args.ext_python or None,
    )
    metal_res = (
        {"ok": True, "skipped": True, "reason": "skipped by flag"}
        if args.skip_metal
        else check_metal41_shaders(require_metal=args.require_metal)
    )
    build_ext_res = (
        run_build_ext(args.ext_python)
        if args.build_ext
        else {"ok": True, "skipped": True, "reason": "skipped by flag"}
    )
    results: Dict[str, Any] = {
        "gate": "gate1_unit_compile",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weight_free_guard": check_weight_free_diff(args.base_sha or None),
        "py_compile": check_py_compile(),
        "cpp20_werror": cpp_res,
        "metal41_werror": metal_res,
        "metal41_zero_spill": (
            {"ok": True, "skipped": True, "reason": "skipped by flag"}
            if args.skip_metal
            else check_metal41_zero_spill(require_metal=args.require_metal)
        ),
        "pytest_cpu": (
            {"ok": True, "skipped": True, "reason": "skipped by flag"}
            if args.skip_pytest
            else check_cpu_unit_tests(
                args.pytest_target,
                require_pytest=args.require_pytest,
                cov_xml=args.cov_xml or None,
                base_sha=args.base_sha or None,
            )
        ),
    }
    if args.build_ext:
        results["build_ext"] = build_ext_res
    results["duration_s"] = round(time.monotonic() - t0, 3)
    check_keys = [
        "weight_free_guard",
        "py_compile",
        "cpp20_werror",
        "metal41_werror",
        "metal41_zero_spill",
        "pytest_cpu",
    ]
    if args.build_ext:
        check_keys.append("build_ext")
    results["overall_ok"] = all(results[k]["ok"] for k in check_keys)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"[Gate 1] overall_ok={results['overall_ok']} duration={results['duration_s']}s")
    for k in check_keys:
        v = results[k]
        status = "SKIP" if v.get("skipped") else ("PASS" if v["ok"] else "FAIL")
        print(f"  - {k}: {status}")
        if not v["ok"]:
            for err in v.get("errors", v.get("violations", []))[:10]:
                print(f"      {err}")
            if v.get("summary_tail"):
                print(v["summary_tail"])
    return 0 if results["overall_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
