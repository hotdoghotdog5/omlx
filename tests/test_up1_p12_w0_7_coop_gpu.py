# SPDX-License-Identifier: MIT
"""GPU W0-7 Cooperative Metal 4.1 + SME2p1 Gate Test for UP1-P12.

Gate 4 CI Hygiene:
  - Top-level `pytestmark = pytest.mark.gpu` directly in tree.body
  - ZERO test skip markers
  - Executed strictly via FIFO queue / exclusive hardware mutex (never run directly!).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
PROBE_BIN = BUILD_DIR / "probe_coop_metal41_spec"


def _ensure_probe_built() -> Path:
    if PROBE_BIN.is_file():
        return PROBE_BIN
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    native = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-isysroot",
        sdk,
        f"-I{native / 'include'}",
        f"-I{native / 'runtime'}",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-framework",
        "IOKit",
        str(native / "runtime" / "v41_sme2p1_moe_engine.cpp"),
        str(native / "runtime" / "v41_coop_metal41_scheduler.mm"),
        str(native / "probes" / "probe_coop_metal41_spec.mm"),
        "-o",
        str(PROBE_BIN),
    ]
    subprocess.run(cmd, check=True)
    return PROBE_BIN


def test_w07_pure_cpu_fmopa_vs_smopa_bench_and_sqnr():
    bin_path = _ensure_probe_built()
    proc = subprocess.run([str(bin_path), "--mode=cpu-bench"], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    assert data["smstart_canary_ok"] is True
    assert data["fmopa_zah_b2_sqnr_db_k512"] >= 45.0
    assert data["fmopa_zah_c4_sqnr_db_k512"] >= 45.0
    assert data["smopa_l1_mad_det_pct"] >= 99.0
    assert data["winner"] in {"fmopa_zah", "smopa"}


def test_w07_21cb_ced_and_41cb_40l_uma_canary_dmb_ish_and_sy():
    bin_path = _ensure_probe_built()
    for layers, expected_cbs in ((20, 21), (40, 41)):
        for extra_flags, expect_mode in (([], "dmb_ish"), (["--dmb-sy"], "dmb_sy")):
            proc = subprocess.run(
                [str(bin_path), f"--layers={layers}", "--hops=10", *extra_flags],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            assert data["num_cbs"] == expected_cbs
            assert data["canary_errors"] == 0
            assert data["barrier_mode"] == expect_mode
            assert data["clpc_found"] is True
            assert data["clpc_droop_pct"] <= 1.0


def test_w07_coop_real_cpu_expert_budget_and_gate2_kld():
    bin_path = _ensure_probe_built()
    proc = subprocess.run(
        [str(bin_path), "--layers=20", "--hops=2", "--cpu-budget=8"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["num_cbs"] == 21
    assert data["cpu_expert_budget"] == 8
    assert data["total_cpu_experts_run"] > 0
    assert data["canary_errors"] == 0
    assert data["clpc_found"] is True
    assert data["clpc_droop_pct"] <= 1.0

    kld_proc = subprocess.run(
        [str(bin_path), "--mode=gate2-kld"],
        capture_output=True,
        text=True,
        check=True,
    )
    kld = json.loads(kld_proc.stdout)
    assert kld["layers_checked"] == 5
    assert kld["reference"] == "fp64_exact"
    assert kld["b2_sparse_dir_tested"] is True
    assert kld["covers_b2_and_c4_l39w2"] is True
    assert kld["sqnr_db"] >= 45.0
    assert kld["max_kld"] <= 1e-4
