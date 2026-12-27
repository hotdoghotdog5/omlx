# SPDX-License-Identifier: Apache-2.0
"""GPU/ANE W0-6 probe verification suite for UP1-P14 (requires exclusive M5 Ultra slot).

Run strictly via FIFO queue / /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_DIR = REPO_ROOT / "scripts" / "probes" / "up1_p14"
ANE_DIR = REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "csrc" / "ane"
RUN_EXCLUSIVE = Path("/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh")


def test_ane_hybrid_metal_uses_32x32_tiled_pack_and_zero_bfloat_pluseq():
    metal_src = (ANE_DIR / "ane_hybrid.metal").read_text(encoding="utf-8")
    assert "threadgroup float16_t tile[32][33];" in metal_src
    assert "planar1 != planar0" in metal_src
    assert "bfloat +=" not in metal_src


def test_w06_probe_sources_have_required_fixes():
    sync_mm = (PROBE_DIR / "probe_ane_metal41_sync.mm").read_text(encoding="utf-8")
    assert "Up1AneSyncProbePrivate" in sync_mm
    assert "oracle_negative_control" in sync_mm
    assert "gpu_overlap_work" in sync_mm
    assert "setCompletionHandler:" in sync_mm
    assert "kANEFDisableIOFencesUseSharedEventsKey" in sync_mm
    assert "kANEFEnableFWToFWSignal" in sync_mm

    kcliff_mm = (PROBE_DIR / "probe_ane_kcliff_p5_a8w4.mm").read_text(encoding="utf-8")
    assert "DualDiePool" in kcliff_mm
    assert "0xFC00u" in kcliff_mm
    assert "0xFF80u" in kcliff_mm
    assert "mil_fp16_overflow_negctrl_conv" in kcliff_mm
    assert "ovf_ctrl_half_abs" in kcliff_mm
    assert "AppleT6050dCLPC" in kcliff_mm
    assert "dlclose" in kcliff_mm
    assert "5.039" in kcliff_mm

    cm_py = (PROBE_DIR / "probe_coreml_a8w4_compute_plan.py").read_text(encoding="utf-8")
    assert "CompiledMLModel" in cm_py
    assert 'dev_counts["Other"] == 0' in cm_py
    assert "k5120_w8a8_int32_proof" in cm_py
    assert "_load_compiled_with_timeout" in cm_py
    assert "_explicit_rmsnorm" in cm_py


def test_w06_run_probe_ane_metal41_sync_live(tmp_path):
    assert RUN_EXCLUSIVE.is_file(), f"Missing exclusive hardware wrapper: {RUN_EXCLUSIVE}"
    clang_bin = shutil.which("clang++")
    assert clang_bin is not None, "clang++ not found on PATH"
    bin_path = tmp_path / "probe_ane_metal41_sync"
    subprocess.run(
        [
            clang_bin,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fobjc-arc",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "IOSurface",
            "-framework",
            "CoreVideo",
            str(PROBE_DIR / "probe_ane_metal41_sync.mm"),
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    json_out = tmp_path / "sync_out.json"
    subprocess.run(
        [str(RUN_EXCLUSIVE), str(bin_path), "--arms", "P0,P1,P2,P3,P4,P5,P6", "--iters", "200", "--json-out", str(json_out)],
        check=True,
    )
    assert json_out.is_file()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    neg = data["oracle_negative_control"]
    assert neg["passed"] is True
    assert neg["detected_stale_lines"] == 1
    assert neg["detected_torn_lines"] == 1
    assert data["quarantined"] is False
    p123 = data["P1_P2_P3"]
    assert isinstance(p123["hw_2x2_sweep"], list) and len(p123["hw_2x2_sweep"]) == 4
    for entry in p123["hw_2x2_sweep"]:
        assert entry["ring_slots"] == 4
        assert entry["stale_lines"] == 0
        assert entry["torn_lines"] == 0
        assert entry["cb2_feedback_count"] > 0
