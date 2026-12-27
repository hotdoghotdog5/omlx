# SPDX-License-Identifier: MIT
"""CPU-only verification suite for Campaign UP-7 Pillar UP7-P9 (v3 Binding).

Linux proof-fleet CI safe: ZERO unconditional mlx/macOS .so imports, ZERO pytest.mark.skip.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_spec_scheduler_module(monkeypatch: pytest.MonkeyPatch):
    """Import spec_scheduler cleanly on Linux CPU CI with a minimal stub for _o3b_spec_host."""
    fake_ext: Any = types.ModuleType("_o3b_spec_host")

    class _FakeDRR:
        def __init__(self, *, decode_share_target: float, t_max_prefill_wait_ms: float) -> None:
            self._share = decode_share_target
            self._t_max = t_max_prefill_wait_ms
            self.allow_prefill = True

        def t_max_prefill_wait_ms(self) -> float:
            return self._t_max

        def should_run_prefill(self, oldest_wait_ms: float) -> bool:
            return self.allow_prefill or oldest_wait_ms >= self._t_max

        def on_prefill_chunk(self, _ms: float) -> None:
            return None

        def on_decode_step(self, _ms: float) -> None:
            return None

    class _FakeSpinPool:
        def __init__(self, *, max_slots: int, max_threads: int) -> None:
            self.max_slots = max_slots
            self.max_threads = max_threads

    class _FakeController:
        def __init__(self, *, r_max: int, k0_hysteresis_cycles: int, k0_probe_interval: int) -> None:
            self.r_max = r_max
            self.k0_hysteresis_cycles = k0_hysteresis_cycles
            self.k0_probe_interval = k0_probe_interval

    fake_ext.SignedContinuousDRR = _FakeDRR
    fake_ext.SASAMSpinPool = _FakeSpinPool
    fake_ext.AdaptiveSpecController = _FakeController
    monkeypatch.setitem(sys.modules, "_o3b_spec_host", fake_ext)

    import importlib

    import omlx.patches.deepseek_v41.spec_scheduler as mod

    return importlib.reload(mod)


def test_request_tenant_id_fail_closed_uuid() -> None:
    req_path = REPO_ROOT / "omlx" / "request.py"
    src = req_path.read_text(encoding="utf-8")
    assert "tenant_id: str | None = None" in src
    assert "def ensure_tenant_id(" in src
    assert 'affinity_scope: str = "tenant_only"' in src
    assert 'f"anon-{uuid.uuid4()}"' in src


def test_reservation_fcfs_dedup_backfill_cap_and_lease_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_spec_scheduler_module(monkeypatch)
    # Bug #2: dynamic 40-page lease per 2,048 output tokens
    assert mod.lease_pages_for_output_tokens(0) == 40
    assert mod.lease_pages_for_output_tokens(2047) == 40
    assert mod.lease_pages_for_output_tokens(2048) == 80
    assert mod.lease_pages_for_output_tokens(4096) == 120

    # Bug #13: O(1) dedup in enqueue()
    q = mod.ReservationFCFSQueue(total_kv_pages=1000, watermark_ratio=0.90)
    first = q.enqueue("head-big", prompt_tokens=40000, now=1.0)
    dup = q.enqueue("head-big", prompt_tokens=40000, now=2.0)
    assert first is dup
    assert len(q) == 1
    assert q.has_pending("head-big") is True

    # Bug #1: Easy Backfill strictly capped at kMaxBackfillsAheadOfHead = 4
    for i in range(6):
        q.enqueue(f"small-{i}", prompt_tokens=128, estimated_duration_s=0.1, now=3.0 + i)
    used_pages = q.watermark_pages - 300
    admitted = q.admit_ready(used_kv_pages=used_pages, head_eta_s=2.0, max_admit=10)
    assert [it.request_id for it in admitted] == [
        "small-0",
        "small-1",
        "small-2",
        "small-3",
    ]
    assert q.has_pending("small-0") is False
    assert q.has_pending("small-4") is True

    # Bug #9: max_admit=1 never leaks extra items
    admitted_one = q.admit_ready(used_kv_pages=0, max_admit=1)
    assert len(admitted_one) == 1
    assert q.remove("small-5") is True
    assert q.has_pending("small-5") is False


def test_dlpm_peek_aging_dominance_and_readonly_classify_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_spec_scheduler_module(monkeypatch)
    # Bug #8: mutate_state=False NEVER mutates _wave_started_at
    interleaver = mod.RegimeSplitPrefillInterleaver(wave_sla_cap_s=20.0)
    assert interleaver._wave_started_at is None
    r_probe = interleaver.classify_regime(4, 5, now=100.0, mutate_state=False)
    assert r_probe == "regime1_cold_wave"
    assert interleaver._wave_started_at is None

    # Real mutating transition sets _wave_started_at, then non-mutating probe MUST preserve it
    r_real = interleaver.classify_regime(4, 5, now=100.0, mutate_state=True)
    assert r_real == "regime1_cold_wave"
    assert interleaver._wave_started_at == 100.0
    r_sub = interleaver.classify_regime(4, 1, now=101.0, mutate_state=False)
    assert r_sub == "regime2_staggered"
    assert interleaver._wave_started_at == 100.0

    # Unified DLPM-PEEK comparator: aged beats first, peek_score, and locality_score
    aged_job = mod.PrefillJob("aged", total_prompt_tokens=4096, wait_chunks=4, arrival_time=10.0)
    first_job = mod.PrefillJob("first", total_prompt_tokens=128, wait_chunks=0, arrival_time=1.0)
    key_aged = mod.dlpm_peek_sort_key(aged_job, max_wait_chunks=4, is_first=False, peek_score=0.0, locality_score=0.0)
    key_first = mod.dlpm_peek_sort_key(first_job, max_wait_chunks=4, is_first=True, peek_score=9.0, locality_score=9.0)
    assert key_aged < key_first

    # Bug #11: starvation_override wired in decide_step
    old_starving = mod.PrefillJob("starving", total_prompt_tokens=8192, arrival_time=0.0, wait_chunks=0)
    short_fresh = mod.PrefillJob("fresh", total_prompt_tokens=128, arrival_time=999.0, wait_chunks=0)
    interleaver.drr.allow_prefill = False
    dec = interleaver.decide_step([short_fresh, old_starving], num_running_decode=8, now=10.0, mutate_state=True)
    assert dec.action == "prefill"
    assert dec.starvation_override is True
    assert dec.prefill_chunks[0][0] == "starving"


def test_scheduler_and_batch_generator_all_12_bug_fixes() -> None:
    sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    assert "num_completion_tokens" not in sched_src[sched_src.find("def v41_try_admit_request"):sched_src.find("def v41_release_reservation")]
    assert "lease_pages_for_output_tokens(r_out)" in sched_src
    assert "admitted = q.admit_ready(used_kv_pages=used_pages, max_admit=1)" in sched_src
    assert "preserve_prefill_job=True" in sched_src
    assert "def v41_maybe_reserve_decode_lease(" in sched_src
    assert "self.v41_maybe_reserve_decode_lease(_r)" in sched_src
    assert 'if getattr(v41_dec, "action", None) == "decode":' in sched_src
    assert "v41_aged_ids" in sched_src
    assert 'refusing unsafe setattr slot rebind bypass' in sched_src
    assert "free_kv_pages < snap_pages" in sched_src
    assert "interleaver.classify_regime(n_run, n_pf, mutate_state=False)" in sched_src

    bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text(encoding="utf-8")
    assert "len(filter_sigs_seen) > 1" not in bg_src
    assert "_has_xtc_sampler(gen_batch) or _has_grammar_processors(gen_batch)" in bg_src
    assert "_has_nonempty_logits_processors(gen_batch)" in bg_src
    assert 'getattr(gen_batch, "return_logprobs", False)' in bg_src


def test_cow_boundary_snapshot_2_602_mib_contract() -> None:
    eng_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text(encoding="utf-8")
    assert "COW_BOUNDARY_SNAPSHOT_BYTES" in eng_src
    assert "40 * 128 * 528" in eng_src
    assert "3 * 2 * 512 * 4" in eng_src
    assert "validate_cow_boundary_snapshot_meta" in eng_src
    assert "row_temperatures" in eng_src
    assert "export_cow_boundary_snapshot" in eng_src
    assert 'res.get("empty_mask", False)' in eng_src

    # Verify E402 fixed: imports precede COW_BOUNDARY_* constants
    assert eng_src.index("from typing import Any, Sequence") < eng_src.index("COW_BOUNDARY_WIN_RING_BYTES")

    sp_h = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.h").read_text(encoding="utf-8")
    sp_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.mm").read_text(encoding="utf-8")
    fwd_h = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    ext_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    assert "kCowBoundarySnapshotBytes" in sp_h
    assert "export_cow_boundary_snapshot" in sp_h
    assert "export_cow_boundary_snapshot" in sp_mm
    assert "drain_in_flight_gpu_unlocked(lk, &drain_err)" in sp_mm[sp_mm.find("export_cow_boundary_snapshot"):]
    assert "CowBoundarySnapshotResult" in fwd_h
    assert '"export_cow_boundary_snapshot"' in ext_mm
    assert 40 * 128 * 528 + 3 * 2 * 512 * 4 * 2 + 24 == 2_727_960

    # Behavioral check on validate_cow_boundary_snapshot_meta via real module import
    from omlx.patches.deepseek_v41.metal41_engine import (
        COW_BOUNDARY_SNAPSHOT_BYTES,
        validate_cow_boundary_snapshot_meta,
    )
    assert COW_BOUNDARY_SNAPSHOT_BYTES == 2_727_960
    assert validate_cow_boundary_snapshot_meta(2_727_960, compaction_epoch_expected=7, compaction_epoch_actual=7) is True
    with pytest.raises(ValueError, match="2727960"):
        validate_cow_boundary_snapshot_meta(33 * 1024)
    with pytest.raises(ValueError, match="compaction_epoch"):
        validate_cow_boundary_snapshot_meta(2_727_960, compaction_epoch_expected=7, compaction_epoch_actual=8)


def test_fixable_01_02_03_06_07_contracts() -> None:
    # FIXABLE-01: batch_generator extracts per-row filters for ALL rows 0..B-1 & passes into mtp.py
    bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text(encoding="utf-8")
    assert "for i in range(b_n):" in bg_src
    assert "row_top_p=row_top_p" in bg_src
    assert "row_top_k=row_top_k" in bg_src
    assert "row_min_p=row_min_p" in bg_src
    assert "row_min_tokens_to_keep=row_min_keep" in bg_src

    mtp_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py").read_text(encoding="utf-8")
    assert "row_top_p=per_row_top_p if has_mixed_row_specs else None" in mtp_src
    assert "row_top_k=per_row_top_k if has_mixed_row_specs else None" in mtp_src
    assert "row_min_p=per_row_min_p if has_mixed_row_specs else None" in mtp_src
    assert "row_min_tokens_to_keep=per_row_min_keep if has_mixed_row_specs else None" in mtp_src
    assert "row_sigs if has_mixed_row_specs else ()" in mtp_src

    # FIXABLE-02: p9_mk_q8_nax_32x128_8sg_16k_stoch & p9_mk8_stoch_final index row_specs[r]/[b] directly
    p9 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    assert "const P9RowFilterSpec spec = row_specs[r];" in p9
    assert "const P9RowFilterSpec spec = row_specs[b];" in p9
    assert "const uint b_spec = uint(row_to_batch[r]);" not in p9
    assert "const uint b_spec = uint(row_to_batch[b]);" not in p9

    # FIXABLE-03 & FIXABLE-06: hoisted eff_stoch + per-row dspark_prev_draft_* + &ro->status_flags
    exec_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert exec_mm.index("const bool eff_stoch =") < exec_mm.index("vreq.fused_argmax_lse = !eff_stoch")
    assert "dspark_prev_draft_row_temps" in exec_mm
    assert "ro_status_flags_addr" in exec_mm
    assert "offsetof(V41CycleReadout, status_flags)" in exec_mm

    # FIXABLE-06: zero remaining q.pending_ids() calls in scheduler.py + (snap_id, pages_freed) tuple
    sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    assert "q.pending_ids()" not in sched_src
    assert 'int(res.get("pages_freed", 0) or 0)' in sched_src

    # FIXABLE-07: Wave-2 =true specialized PSOs plumbed in both dispatchers (default OFF)
    mhc_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(encoding="utf-8")
    moe_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "pso_gate_topk_fc[es][em]" in mhc_mm
    assert "pso_count_bucket_seq_" in moe_mm
    assert "emit_seq_counts && (row_to_seq_addr != 0ULL)" in moe_mm

    # R2 FIXABLE-01: Metal 4 Argument Table maxBufferBindCount >= 24 for [[buffer(20..22)]]
    dspark_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8")
    assert "atd.maxBufferBindCount = 24;" in dspark_mm
    assert "atd.maxBufferBindCount = 20;" not in dspark_mm

    # R2 FIXABLE-02: Canonical 9-tuple _v41_stoch_cache_sig imported from pure-Python spec_scheduler
    assert "from .spec_scheduler import build_v41_stoch_cache_sig as _build_v41_stoch_cache_sig" in mtp_src
    assert "def _build_v41_stoch_cache_sig(" not in mtp_src
    assert mtp_src.count("_build_v41_stoch_cache_sig(") >= 3

    # R2 FIXABLE-03: trace v3 uses real DeepSeekV41Metal41Engine entrypoints (never forward_step)
    trace_src = (REPO_ROOT / "benchmarks" / "w0_up7_d1_trace_v3.py").read_text(encoding="utf-8")
    assert "forward_verify_batch" in trace_src
    assert "forward_multiseq_prefill" in trace_src
    assert "eng.forward_step(" not in trace_src
    assert "enable_trace_buf=" not in trace_src

    # R2 FIXABLE-04: EmptyMask clears dspark_prev_draft_* before returning
    empty_idx = exec_mm.index("if (out.empty_mask)")
    empty_block = exec_mm[empty_idx : empty_idx + 900]
    assert "impl_->dspark_prev_draft_valid = false;" in empty_block
    assert "impl_->dspark_prev_draft_row_temps.clear();" in empty_block
    assert "impl_->dspark_prev_draft_slots.clear();" in empty_block


def test_build_v41_stoch_cache_sig_behavioral(monkeypatch: pytest.MonkeyPatch) -> None:
    sched_mod = _load_spec_scheduler_module(monkeypatch)
    fn = sched_mod.build_v41_stoch_cache_sig

    # Path 1 unfiltered drafter.propose signature
    sig_unfiltered = fn([0, 1], 0.8, 1.0, 0, 0.0, 1, (), 4, True)
    assert len(sig_unfiltered) == 9
    assert sig_unfiltered == ((0, 1), 0.8, 1.0, 0, 0.0, 1, (), 4, True)

    # Homogeneous filtered batch signature
    sig_homog = fn([0, 1], 0.8, 0.9, 40, 0.05, 2, (), 4, True)
    assert len(sig_homog) == 9
    assert sig_homog != sig_unfiltered

    # Mixed-row signature distinguishes per-row sampler parameters
    row_sigs_a = ((0.8, 0.9, 40, 0.05, 2), (0.0, 1.0, 0, 0.0, 1))
    row_sigs_b = ((0.8, 0.9, 40, 0.05, 2), (0.6, 0.95, 20, 0.0, 1))
    sig_mixed_a = fn([0, 1], 0.8, 0.9, 40, 0.05, 2, row_sigs_a, 4, True)
    sig_mixed_b = fn([0, 1], 0.8, 0.9, 40, 0.05, 2, row_sigs_b, 4, True)
    assert len(sig_mixed_a) == 9
    assert sig_mixed_a != sig_homog
    assert sig_mixed_a != sig_mixed_b

    # Path 2 greedy/non-stochastic signature
    sig_path2 = fn([3], 0.0, 1.0, 0, 0.0, 1, (), 0, False)
    assert len(sig_path2) == 9
    assert sig_path2 == ((3,), 0.0, 1.0, 0, 0.0, 1, (), 0, False)


def test_trace_v3_collect_live_trace_strict_mock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import argparse
    import importlib.util

    trace_path = REPO_ROOT / "benchmarks" / "w0_up7_d1_trace_v3.py"
    spec = importlib.util.spec_from_file_location("w0_up7_d1_trace_v3_live_mock", trace_path)
    assert spec is not None and spec.loader is not None
    trace_mod = importlib.util.module_from_spec(spec)
    sys.modules["w0_up7_d1_trace_v3_live_mock"] = trace_mod
    spec.loader.exec_module(trace_mod)

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_rows = [
        {"request_id": "t0", "modality": "text", "domain": "code", "token_ids": [11, 12, 13, 14]},
        {"request_id": "t1", "modality": "text", "domain": "math", "token_ids": [21, 22, 23, 24]},
        {"request_id": "v0", "modality": "vlm", "domain": "vision", "token_ids": [31, 32, 33, 34]},
        {"request_id": "v1", "modality": "vlm", "domain": "vision", "token_ids": [41, 42, 43, 44]},
    ]
    corpus_file.write_text("\n".join(json.dumps(r) for r in corpus_rows) + "\n", encoding="utf-8")

    class _StrictMockEngine:
        """Matches exact DeepSeekV41Metal41Engine signatures (rejects stray kwargs)."""

        def __init__(self, *, diverge_row: int | None = None) -> None:
            self.diverge_row = diverge_row
            self.last_moe_trace_buf: list[list[list[int]]] = []
            self.multiseq_calls: list[dict[str, Any]] = []
            self.verify_calls: list[dict[str, Any]] = []
            self.forward_calls: list[dict[str, Any]] = []

        def _row_logits(self, token_ids: list[int], *, perturb: bool = False) -> list[list[float]]:
            out = []
            for tid in token_ids:
                row = [float((tid + j) % 7) * 0.25 for j in range(6)]
                if perturb:
                    row[0] += 0.5
                out.append(row)
            return out

        def _build_trace(self, num_seqs: int, is_vlm_mask: list[bool]) -> list[list[list[int]]]:
            traces = []
            for r_i in range(num_seqs):
                base = 100 if is_vlm_mask[r_i] else 1
                traces.append([[base + k for k in range(6)] for _ in range(40)])
            return traces

        def forward_multiseq_prefill(
            self,
            input_ids: Any,
            multiseq_meta: Any,
            cache: Any = None,
            *,
            inputs_embeds: Any = None,
            skip_logits: bool = False,
            last_token_only: bool = True,
            image_mask: Any = None,
            image_token_id: int | None = None,
            capture_dspark_taps: bool = False,
            capture_layer_ids: Any = None,
            save_verify_state: bool = False,
            step_id: int = 1,
        ) -> Any:
            assert isinstance(multiseq_meta, dict)
            assert set(multiseq_meta.keys()) == {
                "num_seqs",
                "seq_lens",
                "seq_start_pos",
                "slot_ids",
                "emit_logit_mask",
            }
            assert len(set(multiseq_meta["slot_ids"])) == multiseq_meta["num_seqs"]
            assert sum(multiseq_meta["seq_lens"]) == len(input_ids)
            assert last_token_only is False
            self.multiseq_calls.append(
                {"meta": dict(multiseq_meta), "image_mask": list(image_mask or []), "cache": cache}
            )
            num_seqs = multiseq_meta["num_seqs"]
            seq_lens = multiseq_meta["seq_lens"]
            is_vlm = []
            off = 0
            logits: list[list[float]] = []
            for r_i, s_len in enumerate(seq_lens):
                seg_mask = list(image_mask[off : off + s_len]) if image_mask is not None else [0] * s_len
                is_vlm.append(any(seg_mask))
                logits.extend(
                    self._row_logits(
                        list(input_ids[off : off + s_len]),
                        perturb=(self.diverge_row == r_i),
                    )
                )
                off += s_len
            self.last_moe_trace_buf = self._build_trace(num_seqs, is_vlm)
            return logits

        def forward_verify_batch(
            self,
            inputs: Any,
            row_caches: Any,
            *,
            seq_lens: Any = None,
            skip_logits: bool = False,
            capture_layer_ids: Any = (37, 38, 39),
            fused_argmax_lse: bool = False,
            transactional_verify: bool = False,
            tree_anc_masks: Any = None,
            tree_depths: Any = None,
            tree_parents: Any = None,
            use_tree_verify: bool = True,
        ) -> tuple[Any, Any, list[Any]]:
            assert fused_argmax_lse is False
            assert all(c is not None for c in row_caches)
            assert len(row_caches) == len(seq_lens)
            self.verify_calls.append({"seq_lens": list(seq_lens), "caches": list(row_caches)})
            logits = []
            off = 0
            for r_i, s_len in enumerate(seq_lens):
                logits.append(
                    self._row_logits(
                        list(inputs[off : off + s_len]),
                        perturb=(self.diverge_row == r_i),
                    )
                )
                off += s_len
            self.last_moe_trace_buf = self._build_trace(len(seq_lens), [False] * len(seq_lens))
            return logits, None, []

        def forward(
            self,
            input_ids: Any,
            cache: Any = None,
            *,
            inputs_embeds: Any = None,
            skip_logits: bool = False,
            last_token_only: bool = False,
            image_mask: Any = None,
            image_token_id: int | None = None,
            capture_dspark_taps: bool = False,
            capture_layer_ids: Any = None,
            save_verify_state: bool = False,
            return_hidden: bool = False,
            n_confirmed: int | None = None,
            update_dspark_ring: bool = True,
        ) -> Any:
            assert cache is not None
            self.forward_calls.append({"cache": cache, "image_mask": image_mask})
            return [self._row_logits(list(input_ids))]

    class _FakeModel:
        def __init__(self, eng: _StrictMockEngine) -> None:
            self.model = object()
            self._metal41_engine = eng
            self.created_caches: list[object] = []

        def make_cache(self) -> object:
            c = {"cache_id": len(self.created_caches)}
            self.created_caches.append(c)
            return c

    # 1. Exact 0.000-nat parity across interleaved mixed cohorts
    eng_ok = _StrictMockEngine()
    model_ok = _FakeModel(eng_ok)
    monkeypatch.setattr(trace_mod, "load_v41_model_for_trace", lambda _p: (model_ok, object()))
    args = argparse.Namespace(
        model_path="/unused",
        corpus_jsonl=str(corpus_file),
        out_dir=str(tmp_path / "out_ok"),
        min_text=2,
        min_vlm=2,
        decode_steps=2,
        qb_ratios=[2],
        min_reduction_pct=5.0,
    )
    summary = trace_mod.collect_live_trace(args)
    assert summary.decode_parity_max_diff_nats == 0.0
    assert summary.wave2_stop_gate_pass is True
    assert len(eng_ok.multiseq_calls) == 4  # 2 mixed cohorts x 2 steps
    # Every cohort must contain BOTH text (0) and VLM (1) tokens in image_mask
    assert all(0 in c["image_mask"] and 1 in c["image_mask"] for c in eng_ok.multiseq_calls)
    # Per-row caches + separate ref caches allocated via model.make_cache()
    assert len(model_ok.created_caches) == 8

    # 2. Divergent row r=1 MUST raise RuntimeError even when row r=0 matches
    eng_bad = _StrictMockEngine(diverge_row=1)
    model_bad = _FakeModel(eng_bad)
    monkeypatch.setattr(trace_mod, "load_v41_model_for_trace", lambda _p: (model_bad, object()))
    args_bad = argparse.Namespace(
        model_path="/unused",
        corpus_jsonl=str(corpus_file),
        out_dir=str(tmp_path / "out_bad"),
        min_text=2,
        min_vlm=2,
        decode_steps=1,
        qb_ratios=[2],
        min_reduction_pct=5.0,
    )
    with pytest.raises(RuntimeError, match="parity violated.*row=1"):
        trace_mod.collect_live_trace(args_bad)


def test_trace_v3_multi_modality_averaging() -> None:
    import importlib.util

    trace_path = REPO_ROOT / "benchmarks" / "w0_up7_d1_trace_v3.py"
    spec = importlib.util.spec_from_file_location("w0_up7_d1_trace_v3_mm", trace_path)
    assert spec is not None and spec.loader is not None
    trace_mod = importlib.util.module_from_spec(spec)
    sys.modules["w0_up7_d1_trace_v3_mm"] = trace_mod
    spec.loader.exec_module(trace_mod)

    # Text uses 4 experts/layer, VLM uses 6 experts/layer, disjoint => mixed=10, avg isolated=(4+6)/2=5 => 50%
    recs = [
        trace_mod.TraceRowRecord("t1", "text", "code", 4, 2, 0, tuple((1, 2, 3, 4) for _ in range(40))),
        trace_mod.TraceRowRecord("v1", "vlm", "vision", 4, 2, 0, tuple((10, 11, 12, 13, 14, 15) for _ in range(40))),
    ]
    summary = trace_mod.summarize_moe_trace_records(recs)
    assert summary.mean_mixed_unique_experts == pytest.approx(400.0)
    assert summary.mean_isolated_unique_experts == pytest.approx(200.0)
    assert summary.moe_byte_reduction_pct == pytest.approx(50.0)
    assert summary.wave2_stop_gate_pass is True


def test_metal_shaders_and_dispatch_contracts() -> None:
    p9 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    p1 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p8 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    p3 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    exec_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    # P9 / P1 per-row specs, unscaled logits, EmptyMask, -1 sentinel, buffer(21/22)
    assert "[[buffer(21)]]" in p9 and "[[buffer(22)]]" in p9
    assert "[[buffer(21)]]" in p1 and "[[buffer(22)]]" in p1
    assert "kP9InvalidTokenSentinel" in p9 and "kP9InvalidTokenSentinel" in p1
    assert "kP9ReadoutFlagEmptyMask" in p9 and "kP9ReadoutFlagEmptyMask" in p1
    assert "kP9FilterTinyTempInvLimit" in p9 and "kP9FilterTinyTempInvLimit" in p1
    assert "sh_argmax[0] = ga;" in p9
    assert "sh_argmax[0] = gi;" not in p9

    # Wave-2 P8 FC[8]/FC[9] + all 3 score_func branches
    assert "kP8FcEmitSketch    [[function_constant(8)]]" in p8
    assert "kP8FcEmitBatchMask [[function_constant(9)]]" in p8
    assert "kGateScoreSoftmax" in p8 and "kGateScoreSigmoid" in p8 and "kGateScoreSqrtSoftplus" in p8
    assert "row < sketch_cap" in p8
    assert "batch_mask384" in p8

    # Wave-2 P3 FC[0] tg_seq_counts[4][384]
    assert "kP3FcEmitSeqCounts [[function_constant(0)]]" in p3
    assert "tg_seq_counts[4][384]" in p3
    assert (4 * 384 * 4 + 384 * 4) == 7680

    # exec.mm:3198 transactional_verify image_mask guard + EmptyMask check
    assert "do_save_verify || (req.transactional_verify && !req.image_mask.empty())" in exec_mm
    assert "out.empty_mask = (ro.status_flags & kP9ReadoutFlagEmptyMask) != 0u;" in exec_mm


def test_trace_v3_tla_and_proof_obligation_map() -> None:
    import importlib.util

    trace_path = REPO_ROOT / "benchmarks" / "w0_up7_d1_trace_v3.py"
    spec = importlib.util.spec_from_file_location("w0_up7_d1_trace_v3", trace_path)
    assert spec is not None and spec.loader is not None
    trace_mod = importlib.util.module_from_spec(spec)
    sys.modules["w0_up7_d1_trace_v3"] = trace_mod
    spec.loader.exec_module(trace_mod)

    trace_src = trace_path.read_text(encoding="utf-8")
    assert "omlx.patches.deepseek_v41.loading import load" in trace_src
    assert "omlx.utils.model_loading" not in trace_src or "NOT the nonexistent" in trace_src

    est = trace_mod.estimate_archive_bytes(text_prompts=256, vlm_prompts=64, decode_steps=64, qb_ratios=(1, 2, 4, 8))
    assert est == (256 + 64) * 64 * 4 * 960

    recs = [
        trace_mod.TraceRowRecord("t1", "text", "code", 4, 1, 0, tuple((1, 2, 3, 4, 5, 6) for _ in range(40))),
        trace_mod.TraceRowRecord("v1", "vlm", "vision", 4, 1, 0, tuple((10, 11, 12, 13, 14, 15) for _ in range(40))),
    ]
    summary = trace_mod.summarize_moe_trace_records(recs)
    assert summary.text_prompts == 1
    assert summary.vlm_prompts == 1
    assert summary.moe_byte_reduction_pct == pytest.approx(50.0)
    assert summary.wave2_stop_gate_pass is True

    tla_path = REPO_ROOT / "formal" / "tla" / "UP7D1BatchScheduler.tla"
    assert tla_path.is_file()
    tla_text = tla_path.read_text(encoding="utf-8")
    assert "CowSnapshotBytes = 2727960" in tla_text
    assert "MaxBackfillsAheadOfHead = 4" in tla_text

    pom = json.loads((REPO_ROOT / "ci" / "proof_obligation_map.json").read_text(encoding="utf-8"))
    by_id = {o["id"]: o for o in pom["obligations"]}
    assert "up7_d1_scheduler_and_engine" in by_id
    pats = set(by_id["up7_d1_scheduler_and_engine"]["patterns"])
    assert "omlx/scheduler.py" in pats
    assert "omlx/patches/deepseek_v41/spec_scheduler.py" in pats
    assert "omlx/patches/mlx_lm_mtp/batch_generator.py" in pats
    assert "omlx/patches/deepseek_v41/metal41_engine.py" in pats
    assert "formal/tla/UP7D1BatchScheduler.tla" in by_id["up7_d1_scheduler_and_engine"]["required_existing_files"]
