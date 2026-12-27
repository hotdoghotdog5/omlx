# SPDX-License-Identifier: MIT
"""macOS Metal 4.1 extension & live-GPU verification suite for Pillar NP-10.

Isolated behind top-level ``pytestmark = pytest.mark.gpu`` (directly in module AST body)
so Linux proof-fleet Gate 4 never loads the macOS ``.so`` or touches Metal/MLX.
Zero conditional or unconditional test-skip calls.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41 import metal41_engine as eng

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_vm_watchdog():
    path = REPO_ROOT / "formal" / "silicon" / "vm_watchdog.py"
    spec = importlib.util.spec_from_file_location("_np10_gpu_vm_watchdog", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_vm_bounds(before: dict[str, float], after: dict[str, float]) -> None:
    """Enforce locked PREFERENCES_LOCKED_v24..v30 VM & compressor invariants."""
    pageouts_delta = after["pageouts"] - before["pageouts"]
    swapouts_delta = after["swapouts"] - before["swapouts"]
    comp_before = before["compressor_gib"]
    comp_after = after["compressor_gib"]
    comp_delta = comp_after - comp_before
    assert pageouts_delta == 0, f"pageouts_delta={pageouts_delta} != 0"
    assert swapouts_delta == 0, f"swapouts_delta={swapouts_delta} != 0"
    assert comp_delta <= 2.0, f"comp_delta={comp_delta:.3f} GiB > 2.0 GiB"
    assert comp_after <= 16.0, f"comp_abs={comp_after:.3f} GiB > 16.0 GiB"


def test_np10_canonical_residency_plan_native_ext() -> None:
    assert eng.find_extension_binary() is not None, (
        "Native Metal 4.1 extension `_v41_metal41_ext` must be built before GPU suite"
    )
    vm = _load_vm_watchdog()
    snap_before = vm.read_vm_gib_host_statistics64()
    assert snap_before is not None

    mod = eng.load_v41_metal41_extension()
    for disk_stream in (False, True):
        plan = mod.canonical_residency_plan(False, disk_stream)
        active = [e for e in plan["entries"] if e["active_on_queue"] == 1]
        assert plan["num_sets"] == 24
        assert len(active) == 24
        assert plan["entries"][23]["active_on_queue"] == 0  # Set 23 free/inactive (merged into Set 22')
        assert plan["entries"][22]["active_on_queue"] == 1  # Set 22' = Idx + StatePool
        assert plan["entries"][24]["active_on_queue"] == 1  # Set 24 = Scratch separate

    snap_after = vm.read_vm_gib_host_statistics64()
    assert snap_after is not None
    _assert_vm_bounds(snap_before, snap_after)
