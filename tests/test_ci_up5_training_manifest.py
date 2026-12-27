# SPDX-License-Identifier: MIT
"""CI gate manifest & static hygiene checks for tools/up5_training/ (stdlib-only)."""
from __future__ import annotations

import ast
import json
import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools/up5_training"
FORBIDDEN_SUFFIXES = (".safetensors", ".gguf", ".pt", ".pth", ".bin", ".so", ".metallib")
MAX_BLOB_BYTES = 20 * 1024 * 1024
FORBIDDEN_TOP_IMPORTS = frozenset({"torch", "mlx", "jax", "cupy"})


def test_cpu_unit_tests_manifest_registers_up5_training() -> None:
    manifest_path = REPO_ROOT / "ci/cpu_unit_tests.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    tests = data["tests"]
    assert len(tests) == len(set(tests))
    assert "tests/test_up5_training_pipelines.py" in tests
    assert "tests/test_ci_up5_training_manifest.py" in tests
    for rel in tests:
        assert (REPO_ROOT / rel).is_file(), f"Missing manifest test file: {rel}"


def test_all_up5_training_files_py_compile_and_zero_gpu_imports() -> None:
    py_files = sorted(TOOLS_DIR.rglob("*.py"))
    assert len(py_files) >= 8
    for py_path in py_files:
        py_compile.compile(str(py_path), doraise=True)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_TOP_IMPORTS, (
                        f"{py_path.name} imports forbidden module {root!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_TOP_IMPORTS, (
                    f"{py_path.name} imports from forbidden module {root!r}"
                )


def test_no_weights_or_oversized_blobs_under_up5_training() -> None:
    for fp in TOOLS_DIR.rglob("*"):
        if not fp.is_file():
            continue
        assert not fp.name.endswith(FORBIDDEN_SUFFIXES), f"Forbidden binary suffix: {fp}"
        assert fp.stat().st_size <= MAX_BLOB_BYTES, f"File exceeds 20 MiB cap: {fp}"
