# SPDX-License-Identifier: MIT
"""Pillar NP-1 Phase B live M5 Ultra GPU verification suite (FIFO mutex required!).

NEVER runs during pure-CPU pytest: gated strictly behind `OMLX_RUN_NP1_GPU=1`.
Must be invoked under `/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh np-v3-p01 -- ...`
with BOTH `MTL_SHADER_VALIDATION=0` (perf/parity) and `MTL_SHADER_VALIDATION=1` (bounds).

Exercises on real DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp 40L checkpoint weights:
  - 3-slot 2-deep serial CB ring (`submit_speculative_2deep_serial`, `reap_speculative_2deep_serial`,
    `rollback_2deep_discarded_slots`, `drain_2deep_ring`, `in_flight_cb_count`)
  - Producer cross-CB barrier `MTLStageDispatch | MTLStageBlit` (`MTL4VisibilityOptionDevice`)
  - GPU `slot_pos` advance (`v41_p1_advance_decode_slot_pos`)
  - Complete B=32 delta rollback (`v41_p1_delta_rollback_snapshot`, `v41_p1_delta_rollback_restore`)
  - DSpark 3-slot ring (`reset_markov_params_cursor`, `begin_2deep_serial_cycle`,
    `commit_2deep_serial_cycle`, `wait_cycle_slot`, `drain_all_cycles`, `slot_signal_value`,
    `set_external_q4_async_callbacks`, `owned_residency_buffers`)
  - Queue 4 wait helpers (`wait_for_queue4_signal`, `signaled_event_value`)
  - StatePool COW + per-slot SPSC ring (`ensure_writable_page`, `bind_freed_pages_ring_slot`)
  - Rootless AppleT6050dCLPC energy (`sample_clpc_energy_json`) + async targeted IOReport residency
    (`start_residency_telemetry`, `stop_residency_telemetry`, `latest_residency_telemetry_json`)
  - `0.000` nats parity (1-deep vs 2-deep serial), `< 150 us` inter-CB host gap, and
    `vm_stat` `pageouts_delta == 0` / `swapouts_delta == 0`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

ACTIVE_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)
REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

pytestmark = pytest.mark.gpu


def _vm_stat_counters() -> dict[str, float]:
    vm_stat_bin = shutil.which("vm_stat") or "/usr/bin/vm_stat"
    out = subprocess.check_output([vm_stat_bin], text=True)
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_bytes = int(m_ps.group(1)) if m_ps else 16384
    res: dict[str, float] = {"page_bytes": float(page_bytes)}
    for key in ("Pageouts", "Swapouts", "Pages wired down", "Pages occupied by compressor"):
        m = re.search(rf"{re.escape(key)}:\s+(\d+)", out)
        res[key] = float(int(m.group(1))) if m else 0.0
    return res


def _verify_np1_native_symbols_present() -> None:
    dspark_h = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.h").read_text()
    for sym in (
        "reset_markov_params_cursor",
        "begin_2deep_serial_cycle",
        "commit_2deep_serial_cycle",
        "wait_cycle_slot",
        "drain_all_cycles",
        "slot_signal_value",
        "set_external_q4_async_callbacks",
        "owned_residency_buffers",
    ):
        assert sym in dspark_h, f"missing {sym} in dspark_q4_dispatch.h"
    rt_h = (NATIVE_ROOT / "runtime" / "metal41_runtime.h").read_text()
    for sym in ("wait_for_queue4_signal", "signaled_event_value"):
        assert sym in rt_h, f"missing {sym} in metal41_runtime.h"
    sp_h = (NATIVE_ROOT / "statepool" / "state_pool.h").read_text()
    for sym in ("ensure_writable_page", "bind_freed_pages_ring_slot"):
        assert sym in sp_h, f"missing {sym} in state_pool.h"
    p1_metal = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text()
    for kern in (
        "v41_p1_advance_decode_slot_pos",
        "v41_p1_delta_rollback_snapshot",
        "v41_p1_delta_rollback_restore",
    ):
        assert f"kernel void {kern}(" in p1_metal, f"missing kernel {kern}"


def _prefill_slot(ig, slot: int, prompt: np.ndarray) -> None:
    res = dict(
        ig.forward_step(
            input_ids=prompt,
            is_prefill=True,
            skip_logits=False,
            last_token_only=True,
            active_slots=[slot],
            image_mask=np.empty((0,), dtype=np.uint8),
            seq_lens=[len(prompt)],
            seq_start_pos=[0],
            seq_slot_ids=[slot],
            emit_logit_mask=[1],
        )
    )
    assert res["ok"] is True, res


def test_np1_gpu_2deep_parity_rollback_and_telemetry() -> None:
    assert ACTIVE_CHECKPOINT.is_dir(), f"Missing checkpoint: {ACTIVE_CHECKPOINT}"
    _verify_np1_native_symbols_present()
    vm0 = _vm_stat_counters()

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(ACTIVE_CHECKPOINT, promote_engram_to_ram=False)
        assert load_res["ok"] is True, load_res
        ig = eng._integrated
        assert ig is not None and ig.is_ready()
        assert eng.dspark_has_native_mtp() is True

        # 1. Start async >= 1000 ms targeted IOReport residency telemetry off hot path
        assert ig.start_residency_telemetry(1000) is True
        assert ig.in_flight_cb_count() == 0

        # 2. Allocate 3 identical real-40L prompt slots: 1-deep ref, 2-deep serial, & rollback check
        prompt = np.array([1, 128, 256, 512, 1024, 2048, 4096, 8192], dtype=np.int32)
        s_ref = eng.allocate_slot()
        s_2dp = eng.allocate_slot()
        s_rb = eng.allocate_slot()
        assert s_ref >= 0 and s_2dp >= 0 and s_rb >= 0

        _prefill_slot(ig, s_ref, prompt)
        _prefill_slot(ig, s_2dp, prompt)
        _prefill_slot(ig, s_rb, prompt)

        draft_inputs = [
            [100 + i, 101 + i, 102 + i, 103 + i, 104 + i, 105 + i] for i in range(6)
        ]

        # Capture 1-deep baseline across 6 greedy speculative cycles
        ref_emitted: list[list[int]] = []
        ref_pos: list[int] = []
        for toks in draft_inputs:
            r_ref = dict(
                ig.step_speculative_verify_and_draft(
                    active_slots=[s_ref],
                    draft_tokens=toks,
                    seq_lens=[len(toks)],
                    k_draft=5,
                    temperature=0.0,
                    run_target_verify=True,
                    append_context=True,
                    reserve_ahead_tokens=6,
                )
            )
            assert r_ref["ok"] is True, r_ref.get("error")
            ref_emitted.append(list(r_ref["emitted_tokens"]))
            ref_pos.append(int(ig.get_slot_pos(s_ref)))

        # Sample rootless AppleT6050dCLPC energy (nJ) across hot-path window
        clpc_raw = ig.sample_clpc_energy_json(80)
        clpc = json.loads(clpc_raw)
        assert clpc["valid"] is True and clpc["using_apple_clpc"] is True

        # Capture 2-deep serial CB ring (overlap CB[t+1] behind CB[t]) + in-loop AppleT6050dCLPC sample
        h_list: list[dict] = []
        got_emitted: list[list[int]] = []
        got_pos: list[int] = []
        gaps_us: list[float] = []
        clpc_in_loop: dict | None = None
        for idx, toks in enumerate(draft_inputs):
            if idx >= 2:
                r_prev = dict(ig.reap_speculative_2deep_serial(h_list.pop(0), 30000))
                assert r_prev["ok"] is True, r_prev.get("error")
                got_emitted.append(list(r_prev["emitted_tokens"]))
                got_pos.append(int(r_prev["slot_pos_after"][0]))
                if idx != 4:
                    gaps_us.append(float(r_prev["cpu_gap_us"]))
            h = dict(
                ig.submit_speculative_2deep_serial(
                    active_slots=[s_2dp],
                    draft_tokens=toks,
                    seq_lens=[len(toks)],
                    k_draft=5,
                    temperature=0.0,
                    run_target_verify=True,
                    append_context=True,
                    reserve_ahead_tokens=6,
                    enable_tpos_2deep_ring=False,
                )
            )
            assert h["ok"] is True, h.get("error")
            assert ig.in_flight_cb_count() >= 1
            if idx == 3:
                # Sample rootless AppleT6050dCLPC energy (nJ) strictly inside the active 2-deep loop
                clpc_in_loop = json.loads(ig.sample_clpc_energy_json(40))
            h_list.append(h)

        assert clpc_in_loop is not None
        assert clpc_in_loop["valid"] is True and clpc_in_loop["using_apple_clpc"] is True

        while h_list:
            r_rem = dict(ig.reap_speculative_2deep_serial(h_list.pop(0), 30000))
            assert r_rem["ok"] is True, r_rem.get("error")
            got_emitted.append(list(r_rem["emitted_tokens"]))
            got_pos.append(int(r_rem["slot_pos_after"][0]))
            gaps_us.append(float(r_rem["cpu_gap_us"]))

        assert ig.drain_2deep_ring(30000) is True
        assert ig.in_flight_cb_count() == 0

        # Exact parity: 1-deep vs 2-deep serial (0 token drift, identical slot_pos trajectory)
        assert got_emitted == ref_emitted, f"2-deep mismatch: {got_emitted} vs {ref_emitted}"
        assert got_pos == ref_pos, f"slot_pos mismatch: {got_pos} vs {ref_pos}"
        med_gap = float(np.median(gaps_us)) if gaps_us else 0.0
        assert med_gap < 150.0, f"median host inter-CB gap {med_gap:.2f} us >= 150 us"

        # 3. R_max=1 2-deep parity & rollback check (exercises GPU slot_pos advance + pending_r1_pos_delta)
        s_r1_ref = eng.allocate_slot()
        s_r1_2dp = eng.allocate_slot()
        assert s_r1_ref >= 0 and s_r1_2dp >= 0
        _prefill_slot(ig, s_r1_ref, prompt)
        _prefill_slot(ig, s_r1_2dp, prompt)
        r1_toks = [[111], [222], [333], [444]]
        r1_ref_emitted: list[list[int]] = []
        r1_ref_pos: list[int] = []
        for toks in r1_toks:
            rr = dict(
                ig.step_speculative_verify_and_draft(
                    active_slots=[s_r1_ref],
                    draft_tokens=toks,
                    seq_lens=[1],
                    k_draft=0,
                    temperature=0.0,
                    run_target_verify=True,
                    append_context=True,
                )
            )
            assert rr["ok"] is True, rr.get("error")
            r1_ref_emitted.append(list(rr["emitted_tokens"]))
            r1_ref_pos.append(int(ig.get_slot_pos(s_r1_ref)))

        r1_handles: list[dict] = []
        r1_got_emitted: list[list[int]] = []
        r1_got_pos: list[int] = []
        for idx, toks in enumerate(r1_toks):
            if idx >= 2:
                rp = dict(ig.reap_speculative_2deep_serial(r1_handles.pop(0), 30000))
                assert rp["ok"] is True, rp.get("error")
                r1_got_emitted.append(list(rp["emitted_tokens"]))
                r1_got_pos.append(int(rp["slot_pos_after"][0]))
            hh = dict(
                ig.submit_speculative_2deep_serial(
                    active_slots=[s_r1_2dp],
                    draft_tokens=toks,
                    seq_lens=[1],
                    k_draft=0,
                    temperature=0.0,
                    run_target_verify=True,
                    append_context=True,
                )
            )
            assert hh["ok"] is True, hh.get("error")
            r1_handles.append(hh)
        while r1_handles:
            rp = dict(ig.reap_speculative_2deep_serial(r1_handles.pop(0), 30000))
            assert rp["ok"] is True, rp.get("error")
            r1_got_emitted.append(list(rp["emitted_tokens"]))
            r1_got_pos.append(int(rp["slot_pos_after"][0]))
        assert ig.drain_2deep_ring(30000) is True
        assert r1_got_emitted == r1_ref_emitted, f"R_max=1 mismatch: {r1_got_emitted} vs {r1_ref_emitted}"
        assert r1_got_pos == r1_ref_pos, f"R_max=1 slot_pos mismatch: {r1_got_pos} vs {r1_ref_pos}"

        pos_r1_before_rb = int(ig.get_slot_pos(s_r1_2dp))
        h_r1_rb = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_r1_2dp],
                draft_tokens=[555],
                seq_lens=[1],
                k_draft=0,
                temperature=0.0,
                run_target_verify=True,
                append_context=True,
            )
        )
        assert h_r1_rb["ok"] is True, h_r1_rb.get("error")
        r_r1_rb = dict(ig.reap_speculative_2deep_serial(h_r1_rb, 30000))
        assert r_r1_rb["ok"] is True, r_r1_rb.get("error")
        assert int(ig.get_slot_pos(s_r1_2dp)) == pos_r1_before_rb + 1
        assert ig.rollback_2deep_discarded_slots(int(h_r1_rb["cb_slot"]), 0x1) is True
        assert int(ig.get_slot_pos(s_r1_2dp)) == pos_r1_before_rb
        eng.free_slot(s_r1_ref)
        eng.free_slot(s_r1_2dp)

        # 4. Stochastic T>0 2-deep fail-closed + 1-deep->2-deep ring transition + rollback check
        s_tp = eng.allocate_slot()
        assert s_tp >= 0
        _prefill_slot(ig, s_tp, prompt)
        ig.dspark_reset_slot(s_tp, 0x9E3779B97F4A7C15)
        bad_tp = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_tp],
                draft_tokens=draft_inputs[0],
                seq_lens=[len(draft_inputs[0])],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=True,
            )
        )
        assert bad_tp["ok"] is False, "T>0 K_max>0 without prior matching draft must fail closed"

        tp_seed = dict(
            ig.step_speculative_verify_and_draft(
                active_slots=[s_tp],
                draft_tokens=[77],
                seq_lens=[1],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
            )
        )
        assert tp_seed["ok"] is True, tp_seed.get("error")
        tp_pos0 = int(ig.get_slot_pos(s_tp))
        tp_toks = [int(tp_seed["emitted_tokens"][0][-1])] + list(tp_seed["next_draft_tokens"][0][:5])
        h_tp0 = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_tp],
                draft_tokens=tp_toks,
                seq_lens=[len(tp_toks)],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=True,
            )
        )
        assert h_tp0["ok"] is True, h_tp0.get("error")
        r_tp0 = dict(ig.reap_speculative_2deep_serial(h_tp0, 30000))
        assert r_tp0["ok"] is True, r_tp0.get("error")
        assert int(r_tp0["slot_pos_after"][0]) > tp_pos0
        assert int(ig.get_slot_pos(s_tp)) == int(r_tp0["slot_pos_after"][0])
        assert ig.rollback_2deep_discarded_slots(int(h_tp0["cb_slot"]), 0x1) is True
        assert int(ig.get_slot_pos(s_tp)) == tp_pos0

        # Overlap two T>0 2-deep -> 2-deep CBs back-to-back (exercising base_logits[2] 1->0 ping-pong in flight!)
        h_tp1 = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_tp],
                draft_tokens=[int(tp_toks[0])],
                seq_lens=[1],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=True,
            )
        )
        assert h_tp1["ok"] is True, h_tp1.get("error")
        h_tp2 = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_tp],
                draft_tokens=[int(tp_toks[0])],
                seq_lens=[1],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=True,
            )
        )
        assert h_tp2["ok"] is True, h_tp2.get("error")
        assert ig.in_flight_cb_count() >= 1
        r_tp1 = dict(ig.reap_speculative_2deep_serial(h_tp1, 30000))
        assert r_tp1["ok"] is True, r_tp1.get("error")
        # Submit h_tp3 (R_max=6 reading slot from h_tp2 and writing opposite slot) while h_tp2 is STILL in flight!
        h_tp3 = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_tp],
                draft_tokens=tp_toks,
                seq_lens=[len(tp_toks)],
                seq_start_pos=[tp_pos0 + 3],
                k_draft=5,
                temperature=0.8,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=True,
            )
        )
        assert h_tp3["ok"] is True, h_tp3.get("error")
        r_tp2 = dict(ig.reap_speculative_2deep_serial(h_tp2, 30000))
        assert r_tp2["ok"] is True, r_tp2.get("error")
        r_tp3 = dict(ig.reap_speculative_2deep_serial(h_tp3, 30000))
        assert r_tp3["ok"] is True, r_tp3.get("error")
        assert int(r_tp3["slot_pos_after"][0]) > tp_pos0 + 2
        assert ig.rollback_2deep_discarded_slots(int(h_tp3["cb_slot"]), 0x1) is True
        assert int(ig.get_slot_pos(s_tp)) == tp_pos0 + 2
        eng.free_slot(s_tp)

        # Verify actual non-zero delta rollback (`restore_slot_mask=0x1`) restores `slot_pos`
        pos_before_rb = int(ig.get_slot_pos(s_rb))
        h_rb = dict(
            ig.submit_speculative_2deep_serial(
                active_slots=[s_rb],
                draft_tokens=draft_inputs[0],
                seq_lens=[len(draft_inputs[0])],
                k_draft=5,
                temperature=0.0,
                run_target_verify=True,
                append_context=True,
                reserve_ahead_tokens=6,
                enable_tpos_2deep_ring=False,
            )
        )
        assert h_rb["ok"] is True, h_rb.get("error")
        r_rb = dict(ig.reap_speculative_2deep_serial(h_rb, 30000))
        assert r_rb["ok"] is True, r_rb.get("error")
        assert int(ig.get_slot_pos(s_rb)) > pos_before_rb
        assert ig.rollback_2deep_discarded_slots(int(h_rb["cb_slot"]), 0x1) is True
        assert int(ig.get_slot_pos(s_rb)) == pos_before_rb

        # Stop telemetry and assert valid JSON without banned metrics
        time.sleep(1.1)
        snap_raw = ig.latest_residency_telemetry_json()
        ig.stop_residency_telemetry()
        snap = json.loads(snap_raw)
        assert snap["valid"] is True, snap.get("error")
        assert snap["dcs_channels_observed"] == 32
        for banned in ("Device Utilization", "PSTR", "PDTR"):
            assert banned not in snap_raw

        eng.free_slot(s_ref)
        eng.free_slot(s_2dp)
        eng.free_slot(s_rb)

    vm1 = _vm_stat_counters()
    assert vm1["Pageouts"] - vm0["Pageouts"] == 0, f"Pageouts grew: {vm0} -> {vm1}"
    assert vm1["Swapouts"] - vm0["Swapouts"] == 0, f"Swapouts grew: {vm0} -> {vm1}"
    page_bytes = vm1["page_bytes"]
    comp_delta_gib = (
        (vm1["Pages occupied by compressor"] - vm0["Pages occupied by compressor"]) * page_bytes / float(1 << 30)
    )
    comp_abs_gib = vm1["Pages occupied by compressor"] * page_bytes / float(1 << 30)
    assert comp_delta_gib <= 2.0, f"Compressor grew {comp_delta_gib:.3f} GiB > 2.0 GiB: {vm0} -> {vm1}"
    assert comp_abs_gib <= 16.0, f"Compressor abs {comp_abs_gib:.3f} GiB > 16.0 GiB: {vm1}"
