# SPDX-License-Identifier: MIT
"""Dedicated live macOS (Apple CPU, zero-GPU) smoke tests for Pillar NP-10."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_CANDIDATE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "formal").is_dir() else Path.cwd()


def _load_vm_watchdog_module():
    path = REPO_ROOT / "formal" / "silicon" / "vm_watchdog.py"
    spec = importlib.util.spec_from_file_location("vm_watchdog", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_np10_live_macos_host_statistics64_smoke() -> None:
    vm_watchdog = _load_vm_watchdog_module()
    snap = vm_watchdog.read_vm_gib_host_statistics64()
    assert snap is not None
    assert snap["host_info64_count"] >= 35
    assert snap["free_gib"] >= 0.0
    assert snap["compressor_gib"] >= 0.0
