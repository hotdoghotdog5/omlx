# SPDX-License-Identifier: MIT
"""Unit tests for OPT-210 two-mode engine telemetry."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from omlx import telemetry_opt210 as opt210  # noqa: E402


def test_production_mode_zero_eval_and_e_unique_double_buffer(monkeypatch):
    monkeypatch.setenv("OMLX_OPT210_ENABLED", "1")
    monkeypatch.delenv("OMLX_OPT210_PROFILE", raising=False)
    monkeypatch.setenv("OMLX_OPT210_LOG_EVERY", "2")
    opt210.get_collector().reset()

    assert opt210.is_enabled() is True
    assert opt210.is_profile_mode() is False

    # Simulate step 0 forward pass (B=4, 2 layers: layer0 has 10 unique, layer1 has 14 unique -> mean 12.0)
    opt210.begin_forward("standard", 4, 1)
    opt210.record_moe_indices(np.array([[0, 1, 2, 3, 4, 5], [0, 1, 2, 6, 7, 8], [0, 1, 2, 3, 4, 9], [0, 1, 2, 3, 4, 5]], dtype=np.int32))
    opt210.record_moe_indices(np.array([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11], [0, 1, 2, 12, 13, 5], [0, 1, 2, 3, 4, 5]], dtype=np.int32))
    opt210.finish_forward()

    # Step 0 commit: queue len == 1 -> MUST NOT pop in-flight step 0 yet (double-buffered!)
    p0 = opt210.on_standard_step_commit(batch_size=4, step_ms=25.0, uids=[1, 2, 3, 4], tokens=[opt210.TOK_THINK_OPEN, 42, 43, 44])
    assert p0 is None

    # Step 1 forward pass
    opt210.begin_forward("standard", 4, 1)
    opt210.record_moe_indices(np.array([[0, 1, 2, 3, 4, 5]] * 4, dtype=np.int32))
    opt210.finish_forward()

    # Step 1 commit: queue len == 2 -> pops step 0 (already evaluated), logs at LOG_EVERY=2
    p1 = opt210.on_standard_step_commit(
        batch_size=4,
        step_ms=27.0,
        uids=[1, 2, 3, 4],
        tokens=[opt210.TOK_THINK_CLOSE, opt210.TOK_DSML_BAR, 100, 101],
    )
    assert p1 is not None
    assert p1["mode"] == "production"
    assert p1["kind"] == "standard"
    assert p1["B"] == 4 and p1["R"] == 1
    assert p1["steps"] == 2
    assert abs(p1["standard_ms"]["mean"] - 26.0) < 1e-6
    assert p1["step_period_ms"] is not None
    assert p1["step_period_ms"]["mean"] >= 0.0
    assert p1["E_unique"] is not None
    assert abs(p1["E_unique"]["mean"] - 12.0) < 1e-6
    assert p1["E_unique"]["min"] == 10.0
    assert p1["E_unique"]["max"] == 14.0
    # Segment check: step0 had 4 thinking tokens; step1 had uid1->content (</think>), uid2->tool_call (DSML), uid3/4->thinking
    assert p1["segments"]["thinking"] == 6
    assert p1["segments"]["content"] == 1
    assert p1["segments"]["tool_call"] == 1


def test_verify_commit_acceptance_and_segments(monkeypatch):
    monkeypatch.setenv("OMLX_OPT210_ENABLED", "1")
    monkeypatch.delenv("OMLX_OPT210_PROFILE", raising=False)
    monkeypatch.setenv("OMLX_OPT210_LOG_EVERY", "1")
    opt210.get_collector().reset()

    opt210.begin_forward("verify", 2, 5)
    opt210.record_moe_indices(np.arange(20, dtype=np.int32).reshape(10, 2))
    opt210.finish_forward()

    payload = opt210.on_verify_commit(
        batch_size=2,
        width=5,
        verify_ms=31.5,
        drafted_counts=[4, 4],
        accepted_counts=[3, 1],
        uids=[10, 20],
        emitted_token_lists=[[100, opt210.TOK_THINK_CLOSE, 200, 201], [300, 301]],
    )
    assert payload is not None
    assert payload["kind"] == "verify"
    assert payload["B"] == 2 and payload["R"] == 5
    assert payload["verify_ms"]["mean"] == 31.5
    assert payload["E_unique"]["mean"] == 20.0
    # p_0: drafted 2, accepted 2 (1.0); p_1: drafted 2, accepted 1 (0.5); p_2: drafted 1, accepted 1 (1.0); p_3: drafted 1, accepted 0 (0.0)
    acc = payload["acceptance"]
    assert acc["p_0"]["rate"] == 1.0
    assert acc["p_1"]["rate"] == 0.5
    assert acc["p_2"]["rate"] == 1.0
    assert acc["p_3"]["rate"] == 0.0
    assert payload["segments"] == {"thinking": 3, "content": 3, "tool_call": 0}


def test_profiling_mode_drafter_and_engram(monkeypatch):
    monkeypatch.setenv("OMLX_OPT210_PROFILE", "1")
    monkeypatch.setenv("OMLX_OPT210_PROFILE_LOG_EVERY", "1")
    opt210.get_collector().reset()

    assert opt210.is_profile_mode() is True
    opt210.record_unprofiled_drafter_ref(1, 15, 5.0)
    opt210.record_rollback_profile(1.2)
    prof = opt210.record_drafter_profile(
        batch_size=1,
        max_k=15,
        ring_update_ms=0.5,
        draft_backbone_ms=2.0,
        draft_head_ms=1.1,
        refine_select_ms=1.8,
        total_profiled_ms=5.7,
        path="draft",
    )
    assert prof is not None
    assert prof["component"] == "dspine_drafter"
    assert abs(prof["means"]["rollback_ms"] - 1.2) < 1e-6
    assert abs(prof["means"]["barrier_overhead_ms"] - 0.3) < 1e-3

    eng = opt210.record_engram_profile(
        kind="standard",
        batch_size=8,
        width=1,
        hash_ms=0.05,
        layer_ms={1: 0.45, 14: 0.50},
        forward_total_ms=33.33,
        prefetch_enabled=True,
    )
    assert eng is not None
    assert eng["component"] == "engram_decode"
    assert abs(eng["engram_total_ms_mean"] - 1.0) < 1e-4
    assert abs(eng["engram_pct_mean"] - 3.0) < 0.02
