# SPDX-License-Identifier: MIT
"""GPU verification tests for UP2-P6 (Parts A, B, C) + UP2-TB3.

MUST be executed strictly via the global FIFO queue:
  /Users/omlx/dsp41-dspine/worktrees-np-v3/.fifo_queue/pending/
NEVER invoke directly from an implementation worker!
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
HARNESS_MM = REPO_ROOT / "tests" / "up2_p06_gpu_parity_harness.mm"


def _ensure_ext_importable() -> object:
    build_dir = REPO_ROOT / "build"
    if str(build_dir) not in sys.path:
        sys.path.insert(0, str(build_dir))
    import _v41_metal41_ext as ext  # type: ignore[import-not-found]
    return ext


def test_up2_p06_metal41_shaders_compile_werror() -> None:
    """Verify p1 & p2 MSL 4.1 shaders compile cleanly under MTLMathModeSafe -Werror."""
    for extra_flag in ("-DV41_P2_OPT_IN_FAST_EXP2=0", "-DV41_P2_OPT_IN_FAST_EXP2=1"):
        for rel in ("shaders/p1_barriers_common.metal", "shaders/p2_decode_attn_bk64.metal"):
            if rel.startswith("shaders/p1_") and extra_flag.endswith("=1"):
                continue
            path = NATIVE_ROOT / rel
            res = subprocess.run(
                [
                    "xcrun", "-sdk", "macosx", "metal",
                    "-std=metal4.1", "-fmetal-math-mode=safe", "-O2",
                    "-Wall", "-Wextra", "-Werror",
                    extra_flag,
                    "-c", str(path), "-o", "/tmp/up2_p06_gpu_check.air",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"{rel} ({extra_flag}) failed:\n{res.stderr}"
    try:
        os.remove("/tmp/up2_p06_gpu_check.air")
    except OSError:
        pass


def test_up2_p06_numerical_parity_all_kernels() -> None:
    """Compile & run live Metal 4.1 numerical parity across ALL new UP2-P6 + UP2-TB3 kernels."""
    bin_path = Path("/tmp/up2_p06_gpu_parity_harness")
    sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    comp = subprocess.run(
        [
            "clang++", "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
            "-isysroot", sdk_path,
            f"-I{NATIVE_ROOT / 'include'}",
            f"-I{NATIVE_ROOT / 'statepool'}",
            str(HARNESS_MM),
            "-framework", "Foundation",
            "-framework", "Metal",
            "-o", str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Harness compile failed:\n{comp.stderr}"
    try:
        env = os.environ.copy()
        env["MTL_SHADER_VALIDATION"] = "1"
        run = subprocess.run(
            [str(bin_path), str(NATIVE_ROOT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, f"GPU parity failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    finally:
        try:
            bin_path.unlink()
        except OSError:
            pass


def test_up2_p06_engine_init_builds_all_new_psos() -> None:
    """Initialize IntegratedForwardEngine live on M5 Ultra and confirm 26/26 P1 PSOs + all P2/MODE1 PSOs."""
    ext = _ensure_ext_importable()
    rt = ext.Metal41Runtime()
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = ext.IntegratedForwardEngine(rt, str(NATIVE_ROOT))
    try:
        summary = eng.initialize(1024)
        assert summary["ok"], f"IntegratedForwardEngine.initialize failed: {summary.get('error')}"
        assert summary["p1_ready"] is True
        assert summary["p2_ready"] is True
        assert summary["p1_glue_pso_count"] == 26
        assert eng.is_ready() is True
    finally:
        eng.close()
        rt.close()
