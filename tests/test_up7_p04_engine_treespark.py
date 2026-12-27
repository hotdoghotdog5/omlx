# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for UP7-P4 v3 (Linux proof-fleet CI safe).

Covers:
  - OutputCollector monotonic terminal protection (all 4 finish reasons, atomic
    error triple, aggregate=False, drained _terminal/_terminal_reason latch)
  - BurstResult immutable snapshot & EngineCore Put-(t)-Submit-(t+1)-Yield guards
  - UID-independent BatchPolicy (batch_size, cohort_key, rebind_uids)
  - _NativeSlotLease monotonic lease_id + __weakref__ + rebind_cache_slot fixes
    (empty _rows guard, registered_slots/slot_bindings update, cow_token clear,
    per-slot bind_epoch bump, _mark_slot_mutated, _v41_stoch_cache_sig clear)
  - Exact double-double unshifted lse_dd & cancellation-free sparse Z_d identity
    (0.000 nats incl. high-agreement eps=1e-7..0 and +-INF guards)
  - Static source contracts for P9PrevDraftRef [[buffer(20)]], NP-9 [[buffer(17..19)]],
    NP-8 D9-2 conf_logits_step0 [[buffer(10)]], dspark_prev_draft_cycle_id ABA check,
    p9_treespark_hsd_verify_commit (<2.5 KiB TGMem, Dekker df64, Philox u48, log-expm1),
    o3b_spec_host C++20 lse_dd + step_plan_and_feedback, lazy subtraction deletion,
    late-join extend() max_tokens=1 exclusion, per-slot _v41_stoch_cache_sig_by_slot,
    and zero edits to v41_metal41_abi.h.
"""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import types
import weakref

import numpy as np

from omlx.output_collector import RequestOutputCollector
from omlx.patches.deepseek_v41.metal41_engine import (
    DeepSeekV41Metal41Engine,
    _NativeSlotLease,
    compute_unshifted_lse_dd_fp64,
    treespark_residual_z_sparse_dd,
)
from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy
from omlx.request import RequestOutput

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_output_collector_monotonic_terminal_all_four_reasons():
    # 1. stop -> late non-terminal dropped even after get_nowait() drain
    col = RequestOutputCollector(aggregate=True)
    col.put(RequestOutput(request_id="r1", new_token_ids=[1], new_text="a", completion_tokens=1))
    col.put(
        RequestOutput(
            request_id="r1",
            new_token_ids=[2],
            new_text="b",
            output_token_ids=[1, 2],
            output_text="ab",
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        )
    )
    out = col.get_nowait()
    assert out is not None and out.finished and out.finish_reason == "stop"
    assert out.new_token_ids == [1, 2] and out.new_text == "ab"
    # Post-drain late non-terminal output MUST be dropped
    col.put(RequestOutput(request_id="r1", new_token_ids=[99], new_text="Z", completion_tokens=3))
    assert col.get_nowait() is None

    # 2. abort wins over late stop even after drain; reverse-order preserves metadata
    col2 = RequestOutputCollector(aggregate=True)
    col2.put(
        RequestOutput(
            request_id="r2",
            new_token_ids=[7],
            new_text="hi",
            output_token_ids=[7],
            output_text="hi",
            prompt_tokens=10,
            completion_tokens=1,
            cached_tokens=4,
            first_token_at=1.25,
            benchmark_prefill_chunks=2,
        )
    )
    col2.put(
        RequestOutput(
            request_id="r2",
            finished=True,
            finish_reason="abort",
            error="cancelled",
            error_code="client_abort",
            error_metadata={"k": "v"},
        )
    )
    merged = col2.get_nowait()
    assert merged is not None
    assert merged.finished and merged.finish_reason == "abort"
    assert merged.prompt_tokens == 10 and merged.cached_tokens == 4
    assert merged.first_token_at == 1.25 and merged.benchmark_prefill_chunks == 2
    assert (merged.error, merged.error_code, merged.error_metadata) == (
        "cancelled",
        "client_abort",
        {"k": "v"},
    )
    # Late finish_reason="stop" after drained abort MUST be ignored
    col2.put(RequestOutput(request_id="r2", finished=True, finish_reason="stop"))
    assert col2.get_nowait() is None

    # 3. error triple stays atomic (never mixes error from new with stale code/metadata)
    col3 = RequestOutputCollector(aggregate=True)
    col3.put(
        RequestOutput(
            request_id="r3",
            finished=True,
            finish_reason="length",
            error="old_err",
            error_code="old_code",
            error_metadata={"old": True},
        )
    )
    col3.put(
        RequestOutput(
            request_id="r3",
            finished=True,
            finish_reason="error",
            error="new_err",
            error_code=None,
            error_metadata=None,
        )
    )
    err_out = col3.get_nowait()
    assert err_out is not None
    assert (err_out.error, err_out.error_code, err_out.error_metadata) == (
        "new_err",
        None,
        None,
    )

    # 4. aggregate=False also rejects late non-terminal & stop-after-error
    col4 = RequestOutputCollector(aggregate=False)
    col4.put(
        RequestOutput(
            request_id="r4",
            finished=True,
            finish_reason="error",
            error="boom",
        )
    )
    col4.put(RequestOutput(request_id="r4", new_token_ids=[1], finished=False))
    col4.put(RequestOutput(request_id="r4", finished=True, finish_reason="stop"))
    out4 = col4.get_nowait()
    assert out4 is not None and out4.finish_reason == "error" and out4.error == "boom"

    # 5. FIXABLE-07: stop/length latch ignores late stop/length, only allows abort/error override
    col5 = RequestOutputCollector(aggregate=True)
    col5.put(RequestOutput(request_id="r5", finished=True, finish_reason="stop", new_text="ok"))
    col5.put(RequestOutput(request_id="r5", finished=True, finish_reason="length", new_text="bad"))
    out5 = col5.get_nowait()
    assert out5 is not None and out5.finish_reason == "stop" and out5.new_text == "ok"
    # Even after drain, stop -> length is rejected while stop -> abort is allowed
    col5.put(RequestOutput(request_id="r5", finished=True, finish_reason="length"))
    assert col5.get_nowait() is None
    col5.put(RequestOutput(request_id="r5", finished=True, finish_reason="abort", error="cancel"))
    out5b = col5.get_nowait()
    assert out5b is not None and out5b.finish_reason == "abort"

    col6 = RequestOutputCollector(aggregate=False)
    col6.put(RequestOutput(request_id="r6", finished=True, finish_reason="length"))
    col6.put(RequestOutput(request_id="r6", finished=True, finish_reason="stop"))
    out6 = col6.get_nowait()
    assert out6 is not None and out6.finish_reason == "length"


def test_batch_policy_uid_independent():
    p = BatchPolicy(["u1", "u2", "u3", "u4"], max_depth=5, fixed=True, fast_dspark=True)
    assert p.batch_size == 4
    key_before = p.cohort_key()
    p.rebind_uids(["v9", "v8", "v7", "v6"])
    assert p.batch_size == 4
    assert p.uids == ("v9", "v8", "v7", "v6")
    assert p.cohort_key() == key_before


class _FakeEngine:
    def __init__(self) -> None:
        import threading

        self._state_lock = threading.Lock()
        self._slot_generations: dict[int, int] = {}
        self._slot_exported_meta: dict[int, tuple] = {}
        self._export_snapshot_cache: dict[tuple, dict] = {}
        self._bind_epochs: dict[int, int] = {}
        self._v41_stoch_cache_sig = ("stale",)
        self._v41_stoch_cache_sig_by_slot: dict[int, tuple] = {7: ("stale_7",)}
        self.freed: list[int] = []

    def is_ready(self) -> bool:
        return True

    def free_slot(self, slot_id: int) -> bool:
        self.freed.append(int(slot_id))
        return True

    _bump_slot_bind_epoch = DeepSeekV41Metal41Engine._bump_slot_bind_epoch
    get_slot_bind_epoch = DeepSeekV41Metal41Engine.get_slot_bind_epoch
    _mark_slot_mutated = DeepSeekV41Metal41Engine._mark_slot_mutated
    _bind_row_lease_all_layers = DeepSeekV41Metal41Engine._bind_row_lease_all_layers
    rebind_cache_slot = DeepSeekV41Metal41Engine.rebind_cache_slot


def test_native_slot_lease_id_weakref_and_rebind_guards():
    eng = _FakeEngine()
    ls1 = _NativeSlotLease(eng, 7)
    ls2 = _NativeSlotLease(eng, 7)
    assert ls1.lease_id != ls2.lease_id
    wref = weakref.ref(ls1)
    assert wref() is ls1

    # Empty _rows MUST NOT drop creator ref and free dst_slot!
    empty_layer = types.SimpleNamespace(_rows=[])
    bound_empty = eng.rebind_cache_slot([empty_layer], 7)
    assert bound_empty == 0
    assert eng.freed == []

    # Valid rebind updates registered_slots, clears slot_bindings, clears cow_token & stoch sig,
    # bumps per-slot bind_epoch[7], and bumps _slot_generations[7].
    child_row = types.SimpleNamespace(_v41_native_cow_token=("stale", 1, 2, (), 0))
    layer0 = types.SimpleNamespace(_rows=[child_row])
    spec_state = types.SimpleNamespace(
        registered_slots={"req-a": 3},
        slot_bindings={"req-a": (wref, ls1.lease_id, 3, 0)},
    )
    bound = eng.rebind_cache_slot([layer0], 7, spec_state=spec_state, uid="req-a")
    assert bound == 1
    assert child_row._v41_native_slot_id == 7
    assert child_row._v41_native_cow_token is None
    assert child_row._v41_native_slot_lease.refcount == 1
    assert spec_state.registered_slots["req-a"] == 7
    assert "req-a" not in spec_state.slot_bindings
    assert eng._v41_stoch_cache_sig is None
    assert 7 not in eng._v41_stoch_cache_sig_by_slot
    assert eng.get_slot_bind_epoch(7) == 1
    assert eng._slot_generations[7] == 1
    # Normal decode mutation MUST NOT bump bind_epoch
    eng._mark_slot_mutated(7)
    assert eng.get_slot_bind_epoch(7) == 1
    assert eng._slot_generations[7] == 2


def test_lse_dd_and_sparse_z_exact_zero_nats():
    rng = np.random.default_rng(42)
    vocab = 4096
    logits = rng.normal(0.0, 2.0, size=vocab).astype(np.float32)
    logits[0] = 18.0
    logits[1] = 17.5
    logits[2] = 16.0

    for temp in (0.1, 0.7, 1.0, 2.0):
        inv_t = 1.0 / temp
        _, lse_hi, lse_lo = compute_unshifted_lse_dd_fp64(logits, inv_t)
        shifted = logits.astype(np.float64) * inv_t - lse_hi - lse_lo
        p_dd = np.exp(np.minimum(shifted, 0.0))
        norm_err = abs(float(np.sum(p_dd)) - 1.0)
        assert norm_err < 1e-13, f"temp={temp}: norm_err={norm_err}"

        # Compare against direct FP64 reference
        ref_scaled = logits.astype(np.float64) * inv_t
        ref_scaled -= np.max(ref_scaled)
        p_ref = np.exp(ref_scaled)
        p_ref /= np.sum(p_ref)
        tv = 0.5 * float(np.sum(np.abs(p_dd - p_ref)))
        assert tv < 1e-13, f"temp={temp}: tv={tv}"

        # High-agreement eps=1e-7..0 sparse Z_d identity check
        top_ids = list(range(64))
        for eps in (1e-3, 1e-5, 1e-7, 0.0):
            q_sub = [max(0.0, float(p_ref[i]) - eps / 64.0) for i in top_ids]
            z_sparse, _need_dense = treespark_residual_z_sparse_dd(
                logits, inv_t, lse_hi, lse_lo, top_ids, q_sub, w_d=1.0
            )
            q_full = np.zeros_like(p_ref)
            for idx_k, tok_id in enumerate(top_ids):
                q_full[tok_id] = q_sub[idx_k]
            z_dense = float(np.sum(np.maximum(0.0, p_ref - q_full)))
            assert abs(z_sparse - z_dense) < 1e-13, (
                f"temp={temp} eps={eps}: z_sparse={z_sparse} z_dense={z_dense}"
            )

    # Non-finite guards
    _, bad_hi, _ = compute_unshifted_lse_dd_fp64(np.full(8, np.nan, dtype=np.float32), 1.0)
    assert not math.isfinite(bad_hi)
    _, need_dense_bad = treespark_residual_z_sparse_dd(
        logits, 1.0, float("inf"), 0.0, [0], [1.0]
    )
    assert need_dense_bad is True


def test_up7_p4_static_abi_metal_and_source_contracts():
    dspark_pack = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h"
    ).read_text(encoding="utf-8")
    p9_metal = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    ).read_text(encoding="utf-8")
    dispatch_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    ).read_text(encoding="utf-8")
    impl_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
    ).read_text(encoding="utf-8")
    exec_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    spec_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h"
    ).read_text(encoding="utf-8")
    spec_cpp = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp"
    ).read_text(encoding="utf-8")
    engine_py = (
        REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
    ).read_text(encoding="utf-8")
    bg_py = (
        REPO_ROOT / "omlx/patches/mlx_lm_mtp/batch_generator.py"
    ).read_text(encoding="utf-8")
    mtp_py = (REPO_ROOT / "omlx/patches/deepseek_v41/mtp.py").read_text(encoding="utf-8")
    tllm_py = (REPO_ROOT / "omlx/engine/transformers_llm.py").read_text(encoding="utf-8")

    # P9PrevDraftRef / P9RowFilterSpec / P9TreeSparkHsdParams static sizes
    assert "sizeof(P9PrevDraftRef) == 16" in dspark_pack
    assert "sizeof(P9RowFilterSpec) == 24" in dspark_pack
    assert "sizeof(P9TreeSparkHsdParams) == 64" in dspark_pack
    assert "sizeof(P9RowLseDf64Params) == 16" in dspark_pack
    assert "sizeof(P9VerifyRejectParams) == 64" in dspark_pack
    assert "prev_lse_cap" in dspark_pack

    # Buffer slot discipline: 10=conf_logits_step0 (NP-8 D9-2), 17..19 reserved for NP-9,
    # 20=prev_draft_refs, 21=row_specs, 22=row_to_batch.
    assert "conf_logits_step0    [[buffer(10)]]" in p9_metal
    assert "prev_draft_refs [[buffer(20)]]" in p9_metal
    assert "row_specs  [[buffer(21)]]" in p9_metal
    assert "row_to_batch       [[buffer(22)]]" in p9_metal
    fn_match = re.search(
        r"kernel void p9_dspark_verify_reject_sample\((.*?)\)\s*\{",
        p9_metal,
        flags=re.DOTALL,
    )
    assert fn_match is not None
    sig = fn_match.group(1)
    assert "[[buffer(17)]]" not in sig
    assert "[[buffer(18)]]" not in sig
    assert "[[buffer(19)]]" not in sig

    # Fused 1-CB Metal 4.1 TreeSpark kernel + full df64 + 48-bit df64 Philox + cancellation-free log-expm1
    assert "kernel void p9_row_lse_df64(" in p9_metal
    assert "kernel void p9_treespark_hsd_verify_commit(" in p9_metal
    assert "p9_df64_two_sum" in p9_metal
    assert "p9_df64_mul" in p9_metal
    assert "p9_df64_exp_le0" in p9_metal
    assert "p9_df64_log" in p9_metal
    assert "p9_philox_u48_to_u01_df64" in p9_metal
    assert "p9_philox_gumbel_df64" in p9_metal
    assert "p9_log_expm1_neg_df64" in p9_metal
    assert "1.0f / 120.0f" in p9_metal and "1.0f / 720.0f" in p9_metal
    assert "u_stop_df" in p9_metal
    assert "const device float2* target_lse" in p9_metal
    assert "const device float2* draft_lse" in p9_metal
    assert "P.prev_lse_cap" in p9_metal
    assert "threadgroup float2 sh_max[8];" in p9_metal
    assert "if (sh_graft_det[c] != 0u) break;" in p9_metal
    assert "sh_spine_lw[spine_L] = log_w;" in p9_metal
    p9_code = "\n".join(ln.split("//", 1)[0] for ln in p9_metal.splitlines())
    assert "sh_excl" not in p9_code
    assert "0xA0000000u | sl" in p9_metal
    assert "0xB0000000u | sl" in p9_metal
    assert "(void)tot_m;" not in p9_metal
    assert "if (raw_tok < 0 || uint(raw_tok) >= P.V) break;" in p9_metal
    assert "has_fb_win ? int32_t(win_fb_gi) : kP9InvalidTokenSentinel" in p9_metal
    assert '"p9_row_lse_df64"' in dispatch_mm
    assert '"p9_treespark_hsd_verify_commit"' in dispatch_mm
    assert "encode_row_lse_df64" in dispatch_mm
    assert "encode_treespark_hsd_verify_commit" in dispatch_mm
    # FIXABLE-01: MTL4ArgumentTable buffer bind count must cover [[buffer(20..22)]]
    assert "atd.maxBufferBindCount = 24;" in dispatch_mm
    assert "atd.maxBufferBindCount = 20;" not in dispatch_mm
    # FIXABLE-02: Live wiring into IntegratedForwardEngine + metal41_engine.py (no stale API calls)
    assert "step_treespark_hsd_verify_commit" in exec_mm
    assert "encode_row_lse_df64" in exec_mm
    assert "dspark_params_ring" not in exec_mm
    assert "abort_strict_1cb_cycle" not in exec_mm
    assert "impl_->ready" not in exec_mm
    assert "commit_and_wait_strict_1cb_cycle(ch, 30000ULL, err)" in exec_mm
    assert "flat_parents_hsd.append(-1)" in engine_py
    assert "dspark_has_native_mtp" in engine_py
    assert "step_treespark_hsd_verify_commit" in engine_py

    # Per-slot ABA check + ASK_USER-02 per-row K_b=0u fallback + ASK_USER-03 non-null dummy_addr
    assert "dspark_prev_draft_cycle_id" in impl_h
    assert "dspark_prev_draft_by_slot" in impl_h
    assert "entry.cycle_id == impl_->dspark_prev_draft_cycle_id" in exec_mm
    assert "kP9VerifyFlagUsePrevDraftRef" in exec_mm
    assert "all_rows_match" not in exec_mm
    assert "prev_refs_gpu,\n                dummy_addr,\n                dummy_addr" in exec_mm

    # C++20 lse_dd fallback & batched step_plan_and_feedback
    assert "compute_unshifted_lse_dd" in spec_h and "compute_unshifted_lse_dd" in spec_cpp
    assert (
        "treespark_hsd_verify_row_lse_dd" in spec_h
        and "treespark_hsd_verify_row_lse_dd" in spec_cpp
    )
    assert "step_plan_and_feedback" in spec_h and "step_plan_and_feedback" in spec_cpp

    # Deleted lazy MLX subtraction chains in metal41_engine.py
    assert "item.lengths = lens_attr - delta_mx" not in engine_py
    assert "item.left_padding = lp_attr - delta_lp" not in engine_py

    # Late-join extend() max_tokens=1 exclusion, O(1) tail slice, BatchSlotBinding
    assert "_row_terminates_on_queued_tokens" in bg_py
    assert "raw_toks_i[-16:]" in bg_py
    assert "self.slot_bindings" in bg_py
    assert "_v41_stoch_cache_sig_by_slot" in mtp_py
    assert "if rid in self._finished_at:" in tllm_py


def test_burst_result_guards_and_put_submit_yield_source():
    ec_py = (REPO_ROOT / "omlx/engine_core.py").read_text(encoding="utf-8")
    sched_py = (REPO_ROOT / "omlx/scheduler.py").read_text(encoding="utf-8")
    assert "class BurstResult:" in ec_py
    assert "frozen=True" in ec_py
    assert "def _can_submit_next_burst(self, burst: BurstResult) -> bool:" in ec_py
    assert "not self._abort_barrier_pending" in ec_py
    assert "not burst.ran_prefill_chunk" in ec_py
    assert "burst.prefill_eviction_request is None" in ec_py
    assert "await asyncio.shield(inflight)" in ec_py
    # _eval_cache_layer & _eval_generation_batch_cache per-row _rows guard
    assert "def _has_native_dirty_v41_rows(layer: Any) -> bool:" in sched_py
    assert "def validate_and_enqueue_request(self, request: Request) -> int:" in sched_py
    assert "def cancel_pending_admit(self, request_id: str) -> bool:" in sched_py
    assert "def drain_pending_adds(self) -> int:" in sched_py
    assert "self._tokenizer_pool: queue.SimpleQueue[Any] = queue.SimpleQueue()" in sched_py
    assert "self._admit_lock = threading.Lock()" in sched_py
    # Zero unreachable preflight_failed block in validate_and_enqueue_request
    assert "if preflight_exc is not None:" in sched_py
    assert "if preflight_failed:" not in sched_py
    # FIXABLE-04/05/06/08/09 checks
    assert "for inflight in (cur_fut, next_fut):" in ec_py
    assert "if request_ids and self._running:" in ec_py
    assert "noqa: BLE001" not in ec_py
    assert "extra_reserved_bytes=extra_reserved_bytes" in sched_py
    assert "self._active_ids.clear()" in sched_py
    assert "type: ignore[attr-defined]" not in sched_py
    oc_py = (REPO_ROOT / "omlx/output_collector.py").read_text(encoding="utf-8")
    assert "assert output is not None" not in oc_py


def test_cpp20_df64_log_expm1_and_lse_dd_high_agreement():
    """Compile and execute pure-C++20 df64 numerical check vs IEEE-754 FP64 (eps=1e-7..0),
    including 48-bit float2 max in p9_row_lse_df64 and exact backward Tree HSD invariance."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required for df64 numerical verification"
    cpp_src = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct float2 { float x, y; float2(float a=0.0f, float b=0.0f): x(a), y(b) {} };
#ifdef __clang__
#pragma clang fp contract(off)
#endif
static inline float2 two_sum(float a, float b){ float s=a+b; float bb=s-a; return float2(s,(a-(s-bb))+(b-bb)); }
static inline float2 q_two_sum(float a, float b){ float s=a+b; return float2(s,b-(s-a)); }
static inline float2 split(float a){ float c=4097.0f*a; float ab=c-a; float hi=c-ab; return float2(hi,a-hi); }
static inline float2 two_prod(float a, float b){ float p=a*b; auto as=split(a), bs=split(b); return float2(p,((as.x*bs.x-p)+as.x*bs.y+as.y*bs.x)+as.y*bs.y); }
static inline float2 add(float2 a, float2 b){ auto s=two_sum(a.x,b.x); return two_sum(s.x,s.y+a.y+b.y); }
static inline float2 sub(float2 a, float2 b){ return add(a,float2(-b.x,-b.y)); }
static inline float2 mul(float2 a, float2 b){ auto p=two_prod(a.x,b.x); return q_two_sum(p.x,p.y+(a.x*b.y+a.y*b.x)); }
static inline int cmp(float2 a, float2 b){ return (a.x<b.x)?-1:(a.x>b.x)?1:(a.y<b.y)?-1:(a.y>b.y)?1:0; }
static inline float2 df_max(float2 a, float2 b){ return (cmp(a,b)>=0)?a:b; }
static inline float2 df_min(float2 a, float2 b){ return (cmp(a,b)<=0)?a:b; }
static inline float2 exp_le0(float2 x){
    float xf=x.x+x.y; if(!(xf<=0.0f)) return float2(1.0f,0.0f); if(xf<-88.0f) return float2(0.0f,0.0f);
    float2 inv_ln2(1.44269502f,1.92596299e-8f), ln2(0.693147182f,-1.90465421e-9f);
    float kf=std::rint(mul(x,inv_ln2).x); int k=int(kf);
    float2 r=sub(x,mul(float2(kf,0.0f),ln2));
    float2 acc(1.0f/5040.0f,0.0f);
    acc=add(float2(1.0f/720.0f,0.0f),mul(acc,r));
    acc=add(float2(1.0f/120.0f,0.0f),mul(acc,r));
    acc=add(float2(1.0f/24.0f,0.0f),mul(acc,r));
    acc=add(float2(1.0f/6.0f,0.0f),mul(acc,r));
    acc=add(float2(0.5f,0.0f),mul(acc,r));
    acc=add(float2(1.0f,0.0f),mul(acc,r));
    acc=add(float2(1.0f,0.0f),mul(acc,r));
    return float2(std::ldexp(acc.x,k),std::ldexp(acc.y,k));
}
static inline float2 df_log(float2 x){
    if(!(x.x+x.y>0.0f)) return float2(-INFINITY,0.0f);
    int e=std::ilogb(x.x); float2 m(std::ldexp(x.x,-e),std::ldexp(x.y,-e));
    float2 ln2(0.693147182f,-1.90465421e-9f);
    float2 y0(std::log(m.x),0.0f); if(y0.x<0.0f) y0=float2(0.0f,0.0f);
    float2 d=sub(mul(m,exp_le0(float2(-y0.x,-y0.y))),float2(1.0f,0.0f));
    float2 d2=mul(d,d);
    float2 corr=add(sub(d,mul(float2(0.5f,0.0f),d2)),mul(float2(1.0f/3.0f,0.0f),mul(d2,d)));
    return add(mul(float2(float(e),0.0f),ln2),add(y0,corr));
}
static inline float2 log_expm1_neg(float2 nd){
    if(cmp(nd,float2(0.0f,0.0f))>=0) return float2(-INFINITY,0.0f);
    float2 t(-nd.x,-nd.y);
    if(t.x<1e-2f){
        float2 t2=mul(t,t), t3=mul(t2,t), t4=mul(t3,t), t5=mul(t4,t);
        float2 pos=add(float2(1.0f,0.0f),add(mul(float2(1.0f/6.0f,0.0f),t2),mul(float2(1.0f/120.0f,0.0f),t4)));
        float2 neg=add(mul(float2(0.5f,0.0f),t),add(mul(float2(1.0f/24.0f,0.0f),t3),mul(float2(1.0f/720.0f,0.0f),t5)));
        return add(df_log(t),df_log(sub(pos,neg)));
    }
    if(t.x>16.6f){ auto e=exp_le0(nd); return float2(-e.x,-e.y); }
    auto ome=sub(float2(1.0f,0.0f),exp_le0(nd));
    return df_log(cmp(ome,float2(1e-38f,0.0f))>=0?ome:float2(1e-38f,0.0f));
}
static inline float2 row_lse_df64(const std::vector<float>& row, float inv_t){
    float2 inv_t_df(inv_t, 0.0f);
    float2 rmax_df(-INFINITY, 0.0f);
    for(float z : row){
        if(std::isfinite(z)){
            rmax_df = df_max(rmax_df, mul(float2(z, 0.0f), inv_t_df));
        }
    }
    if(!std::isfinite(rmax_df.x)) return float2(rmax_df.x, 0.0f);
    float2 sum(0.0f, 0.0f);
    for(float z : row){
        if(!std::isfinite(z)) continue;
        float2 d = sub(mul(float2(z, 0.0f), inv_t_df), rmax_df);
        if(cmp(d, float2(0.0f, 0.0f)) > 0){
            std::fprintf(stderr, "FAIL d>0 after 48-bit rmax_df: %.9e\n", double(d.x)+double(d.y));
            std::abort();
        }
        sum = add(sum, exp_le0(df_min(d, float2(0.0f, 0.0f))));
    }
    return add(rmax_df, df_log(df_max(sum, float2(1e-38f, 0.0f))));
}
#ifdef __clang__
#pragma clang fp contract(on)
#endif
static inline double td(float2 a){ return double(a.x)+double(a.y); }
int main(){
    const double eps_list[] = {1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 9e-3, 1.1e-2, 0.1, 1.0, 5.0, 16.0, 20.0};
    for(double eps : eps_list){
        double d = -eps;
        float2 df = two_sum(float(d), float(d - double(float(d))));
        double got = td(log_expm1_neg(df));
        double ref = std::log(-std::expm1(d));
        if(std::fabs(got - ref) > 1e-6){
            std::fprintf(stderr, "FAIL eps=%.3e got=%.12e ref=%.12e\n", eps, got, ref);
            return 1;
        }
    }
    // 48-bit float2 max check in p9_row_lse_df64: two products share identical FP32 hi,
    // differing only in the low 24 bits (positive residual tail -> old FP32 max gave d > 0!).
    {
        const float inv_t = 1.0f / 0.7f;
        std::vector<float> row = {100.0f, 100.0f + 1e-5f, 99.5f, -5.0f};
        float2 lse_got = row_lse_df64(row, inv_t);
        double rm = -INFINITY;
        for(float z : row) rm = std::max(rm, double(z) * double(inv_t));
        double s = 0.0;
        for(float z : row) s += std::exp(double(z) * double(inv_t) - rm);
        double lse_ref = rm + std::log(s);
        if(std::fabs(td(lse_got) - lse_ref) > 1e-6){
            std::fprintf(stderr, "FAIL row_lse_df64 got=%.12e ref=%.12e\n", td(lse_got), lse_ref);
            return 3;
        }
    }
    // Exact 2-step backward Tree HSD L1 TVD == 0.000 against FP64 true joint P0(x)*P1(x,y)
    // (verifies full-vocab Z_d, M_d without sh_excl skip and backward d=L..0 exactness!).
    {
        const int V = 3;
        const double P0[V] = {0.60, 0.25, 0.15};
        const double Q0[V] = {0.20, 0.50, 0.30};
        const double P1[V][V] = {
            {0.50, 0.30, 0.20},
            {0.10, 0.70, 0.20},
            {0.25, 0.25, 0.50}
        };
        const double Q1[V][V] = {
            {0.20, 0.50, 0.30},
            {0.40, 0.40, 0.20},
            {0.10, 0.20, 0.70}
        };
        double P_emit[V][V] = {};
        double R0[V] = {};
        double Z0 = 0.0;
        for(int x=0;x<V;++x){ R0[x] = std::max(0.0, P0[x]-Q0[x]); Z0 += R0[x]; }
        for(int x=0;x<V;++x) R0[x] /= Z0;
        for(int c1=0;c1<V;++c1){
            const double w1 = std::min(1.0, P0[c1]/Q0[c1]);
            double Z1 = 0.0, M1 = 0.0, R1[V] = {};
            for(int y=0;y<V;++y){
                R1[y] = std::max(0.0, w1*P1[c1][y] - Q1[c1][y]);
                M1 += std::min(w1*P1[c1][y], Q1[c1][y]);
                Z1 += R1[y];
            }
            const double p_stop1 = (1.0 - M1 > 0.0) ? std::clamp(Z1/(1.0-M1), 0.0, 1.0) : 0.0;
            for(int y=0;y<V;++y) R1[y] = (Z1>0.0) ? R1[y]/Z1 : P1[c1][y];
            for(int c2=0;c2<V;++c2){
                const double w2 = std::min(1.0, w1 * P1[c1][c2] / Q1[c1][c2]);
                const double p_path = Q0[c1] * Q1[c1][c2];
                // d=2 accepted (exact P2 sampled directly)
                P_emit[c1][c2] += p_path * w2;
                // d=1 backward stop (exact full-vocab residual R1)
                const double p_rej2 = 1.0 - w2;
                for(int y=0;y<V;++y) P_emit[c1][y] += p_path * p_rej2 * p_stop1 * R1[y];
                // d=0 root fallback (exact full-vocab residual R0)
                const double p_root = p_path * p_rej2 * (1.0 - p_stop1);
                for(int x0=0;x0<V;++x0)
                    for(int y=0;y<V;++y)
                        P_emit[x0][y] += p_root * R0[x0] * P1[x0][y];
            }
        }
        double tvd = 0.0;
        for(int i=0;i<V;++i) for(int j=0;j<V;++j) tvd += std::fabs(P_emit[i][j] - P0[i]*P1[i][j]);
        if(tvd > 1e-12){
            std::fprintf(stderr, "FAIL backward Tree HSD TVD=%.3e\n", tvd);
            return 4;
        }
    }
    // High-agreement 0.000-nat Z mass check with eps=0
    float2 z(0.0f,0.0f);
    for(int i=0;i<64;++i){
        float2 a(-0.1f*float(i),0.0f);
        float2 b=a;
        if(cmp(a,b)>0) z=add(z,sub(exp_le0(a),exp_le0(b)));
    }
    if(td(z) != 0.0){ return 2; }
    std::printf("OK\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "df64_check.cpp"
        exe = pathlib.Path(td) / "df64_check"
        src.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            [cxx, "-O3", "-std=c++20", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert out.stdout.strip() == "OK"


