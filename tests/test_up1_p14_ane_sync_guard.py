# SPDX-License-Identifier: Apache-2.0
"""Pure-Python CI tests for UP1-P14 ANE admission, scale, canary, and overlap guards.

Strictly free of macOS-only .so / MLX / CoreML / Torch imports.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41.ane_sync_guard import (
    FP16_MIN_NORMAL,
    L20_PROBE_GIB,
    NP12_VIT_ANED_FP16_GIB,
    P5_4K_RING_GIB,
    SYNC_4K_RING_GIB,
    T1C_RING_GIB,
    T_GT_0_2DEEP_GIB,
    AneRamAdmissionInput,
    check_ane_ram_admission,
    check_rmsnorm_epsilon_canary,
    compute_ane_fp16_scale,
    compute_ane_target_max,
    explicit_rmsnorm_reference,
    plan_vit_preimage_overlap,
    run_ane_load_canary,
    run_vit_preimage_overlap,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ane_sync_guard_has_zero_macos_or_mlx_imports():
    guard_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "ane_sync_guard.py"
    tree = ast.parse(guard_path.read_text(encoding="utf-8"))
    forbidden = {"mlx", "torch", "coremltools", "Foundation", "Metal", "IOSurface", "ctypes"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Forbidden CI imports found: {imported & forbidden}"


def test_ram_admission_requires_np3_mode1():
    no_mode1 = check_ane_ram_admission(
        AneRamAdmissionInput(
            np3_mode1_active=False,
            base_wired_gib=472.116,
            ring_gib=SYNC_4K_RING_GIB,
            vit_aned_fp16_gib=NP12_VIT_ANED_FP16_GIB,
        )
    )
    assert not no_mode1.admitted
    assert "MODE1" in no_mode1.reason
    assert no_mode1.avail_plus_vis_gib < 14.0


def test_ram_admission_mode1_pass_and_l20_probe_cliff():
    # Worst-legal with MODE1 + NP-12 (1.050G) + SYNC 4K (0.3125G) + P5 (0.035G) -> PASS!
    ok = check_ane_ram_admission(
        AneRamAdmissionInput(
            np3_mode1_active=True,
            base_wired_gib=472.116,
            ring_gib=SYNC_4K_RING_GIB,
            extra_ane_gib=P5_4K_RING_GIB,
            vit_aned_fp16_gib=NP12_VIT_ANED_FP16_GIB,
            extra_residency_sets=0,
            dma_map_slots=8,
        )
    )
    assert ok.admitted
    assert ok.avail_plus_vis_gib >= 14.0

    # RT2-D2 cw4:119 catch: 2.963 + 0.064 (L20 probe) = 3.027 GiB -> 13.973 GiB < 14.0 GiB FAIL!
    cliff = check_ane_ram_admission(
        AneRamAdmissionInput(
            np3_mode1_active=True,
            base_wired_gib=472.116,
            ring_gib=0.0,
            extra_ane_gib=2.963 + L20_PROBE_GIB,
            vit_aned_fp16_gib=0.0,
        )
    )
    assert not cliff.admitted
    assert abs(cliff.avail_plus_vis_gib - 13.973) < 1e-6

    # Reject +1 residency set (must stay inside Set 24 / kV3ResidencyActiveSets=24)
    bad_set = check_ane_ram_admission(
        AneRamAdmissionInput(np3_mode1_active=True, extra_residency_sets=1)
    )
    assert not bad_set.admitted

    # Reject > 8/24 DMA map slots or negative DMA map slots
    bad_dma = check_ane_ram_admission(
        AneRamAdmissionInput(np3_mode1_active=True, dma_map_slots=9)
    )
    assert not bad_dma.admitted
    neg_dma = check_ane_ram_admission(
        AneRamAdmissionInput(np3_mode1_active=True, dma_map_slots=-1)
    )
    assert not neg_dma.admitted

    # Reject negative RAM charges and sam_reserve_gib < 2.000 GiB hard floor
    for field in ("base_wired_gib", "ring_gib", "extra_ane_gib", "vit_aned_fp16_gib"):
        neg_res = check_ane_ram_admission(
            AneRamAdmissionInput(np3_mode1_active=True, **{field: -0.1})
        )
        assert not neg_res.admitted, f"Expected negative {field} to be rejected"
        assert "Negative" in neg_res.reason
    low_sam = check_ane_ram_admission(
        AneRamAdmissionInput(np3_mode1_active=True, sam_reserve_gib=1.999)
    )
    assert not low_sam.admitted
    assert "sam_reserve_gib" in low_sam.reason

    # Sanity check T1-c + T>0 constants are exact locked v3 values
    assert abs(T1C_RING_GIB - 0.15625) < 1e-9
    assert abs(T_GT_0_2DEEP_GIB - 0.077) < 1e-9


def test_ane_fp16_scales_floor_and_wl1_guard():
    # Moderate-large activation stays >= 2^-14 (2^-10 at 1e6, target_max=1024)
    sc_1e6 = compute_ane_fp16_scale(1e6, w_l1_max=16.0)
    assert sc_1e6 == 2.0**-10
    assert sc_1e6 >= FP16_MIN_NORMAL

    # Huge activations (> 1024 * 2^14 = 16.78M) clamp exactly to 2^-14 IEEE FP16 min normal!
    for mag in (2e7, 1e9, 1e12, 1e20):
        sc = compute_ane_fp16_scale(mag, w_l1_max=16.0)
        assert sc >= FP16_MIN_NORMAL
        assert sc == 2.0**-14

    # Small activations cap at 2^4 = 16.0
    assert compute_ane_fp16_scale(1.0, w_l1_max=1.0) == 16.0

    # Large ||W||_1 (e.g. L8.wo_b = 255.11) caps target_max = 16384 / 255.11 < 1024
    tmax = compute_ane_target_max(255.11)
    assert abs(tmax - (16384.0 / 255.11)) < 1e-6
    assert compute_ane_fp16_scale(64.0, w_l1_max=255.11) <= tmax / 64.0 + 1e-9

    # Non-finite input fails closed
    with pytest.raises(ValueError):
        compute_ane_fp16_scale(float("inf"))
    with pytest.raises(ValueError):
        compute_ane_fp16_scale(float("nan"))


def test_coremltools_2912_load_timeout_and_serialization_canary():
    # Healthy load passes
    res_ok = run_ane_load_canary(
        lambda: {"ok": True},
        timeout_s=1.0,
        max_latency_ms=100.0,
        canary_eval_fn=lambda m: 1.0 if m["ok"] else float("nan"),
    )
    assert res_ok.ok

    # Hang times out and fails closed (#2912)
    res_hang = run_ane_load_canary(
        lambda: time.sleep(0.5),
        timeout_s=0.05,
        serialize=False,
    )
    assert not res_hang.ok
    assert "timed out" in res_hang.reason

    # Silent CPU fallback latency exceeded fails closed
    res_slow = run_ane_load_canary(
        lambda: 42,
        timeout_s=1.0,
        max_latency_ms=10.0,
        canary_eval_fn=lambda _: (time.sleep(0.04) or 1.0),
        serialize=False,
    )
    assert not res_slow.ok
    assert "CPU fallback" in res_slow.reason

    # Non-finite canary output fails closed
    res_nan = run_ane_load_canary(
        lambda: 0,
        timeout_s=1.0,
        canary_eval_fn=lambda _: float("nan"),
        serialize=False,
    )
    assert not res_nan.ok

    # Concurrent calls with serialize=True never overlap inside load_fn
    active = 0
    max_active = 0
    mu = threading.Lock()

    def _tracked_load():
        nonlocal active, max_active
        with mu:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with mu:
            active -= 1
        return 1

    threads = [
        threading.Thread(target=run_ane_load_canary, kwargs={"load_fn": _tracked_load, "timeout_s": 2.0})
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_active == 1


def test_coremltools_2821_rmsnorm_epsilon_canary():
    # Explicit reference passes with ~0 relative L2 error
    ok = check_rmsnorm_epsilon_canary(explicit_rmsnorm_reference, eps=1e-6, scale=1e4)
    assert ok.ok
    assert ok.rel_l2_error < 1e-12

    # Buggy coremltools#2821 formula inflates eps by global max^2 (e.g. outlier m=1e4) -> MUST fail closed!
    def _buggy_2821(x, w, eps):
        import math

        m = 1e4  # global tensor max from outlier channel (coremltools#2821)
        mean_sq = sum((v / m) ** 2 for v in x) / len(x)
        denom = math.sqrt(mean_sq + eps) * m  # MISSING / m^2!
        return [v / denom * wi for v, wi in zip(x, w)]

    bad = check_rmsnorm_epsilon_canary(_buggy_2821, eps=1e-6, scale=1e4)
    assert not bad.ok
    assert "2821" in bad.reason


def test_track_o_vit_preimage_overlap_planner_and_executor():
    assert not plan_vit_preimage_overlap([], 128).can_overlap
    assert not plan_vit_preimage_overlap([(0, 16)], 128).can_overlap
    plan = plan_vit_preimage_overlap([(24, 16), (60, 8)], 128)
    assert plan.can_overlap
    assert plan.preimage_end == 24

    # Overlap path executes both and preserves exact outputs
    res = run_vit_preimage_overlap(
        [(24, 16)],
        128,
        lambda: "vit_features",
        lambda n: f"pre_{n}",
        ane_healthy=True,
    )
    assert res.overlapped
    assert res.vit_output == "vit_features"
    assert res.preimage_output == "pre_24"

    # Unhealthy ANE canary forces sequential fallback with exact outputs
    res_fb = run_vit_preimage_overlap(
        [(24, 16)],
        128,
        lambda: "vit_features",
        lambda n: f"pre_{n}",
        ane_healthy=False,
    )
    assert not res_fb.overlapped
    assert res_fb.reason == "ane_canary_unhealthy"
    assert res_fb.vit_output == "vit_features"
    assert res_fb.preimage_output == "pre_24"
