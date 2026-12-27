# SPDX-License-Identifier: MIT
"""Pure-CPU unit & static-contract tests for UP4-P4 (Single-Queue q4 Isolation & CLPC).

ZERO Metal GPU / ANE / 40L calls, ZERO `pytest.skip`, Linux `proof-fleet` safe.
"""

from __future__ import annotations

import json
import re
import struct
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

from omlx.utils.bg_cpu_budget import (
    BackgroundCpuBudget,
    BgCpuBudgetConfig,
    ThrottleState,
)
from omlx.utils.clpc_power import (
    CLPC_BUNDLE_ID,
    CLPC_CHANNELS,
    CLPC_DEFAULT_PD0R_GUARD_W,
    CLPC_PACKAGE_ENERGY_ID,
    ClpcPowerReader,
    ClpcPowerSnapshot,
    build_snapshot_from_raw_deltas,
    calibrated_t_micro_cb_min_ms,
    delta_watts,
    unit_scale_j,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. C++ / Metal static invariants (Lock Level 0, Leaf 5.5, macOS 27.0, Option A+, BOS-0)
# ---------------------------------------------------------------------------


def _strip_cpp_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _strip_py_comments(text: str) -> str:
    """Return executable Python source lines with `#` comments and triple-quoted docstrings stripped."""
    no_doc = re.sub(r'""".*?"""|\'\'\'.*?\'\'\'', "", text, flags=re.S)
    return "\n".join(line.split("#", 1)[0] for line in no_doc.splitlines())


def test_metal41_runtime_lock_hierarchy_and_close_order() -> None:
    rt_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.h").read_text()
    rt_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm").read_text()

    assert "q4_gpu_gate_mutex()" in rt_h
    assert "lock_q4_gpu_gate()" in rt_h
    assert "commit_q4_locked(" in rt_h
    assert "with_q4_commit_lock(" in rt_h
    assert "is_closing()" in rt_h

    # Two-phase close(): unlock q4_commit_mu BEFORE wait_for_queue4_idle() and arena->close()
    close_body = _strip_cpp_comments(
        rt_mm.split("void Metal41Runtime::close() {", 1)[1].split(
            "id<MTLDevice> Metal41Runtime::device()", 1
        )[0]
    )
    m_lock = close_body.find("std::lock_guard<std::mutex> commit_lock(impl_->q4_commit_mu);")
    m_closing = close_body.find("impl_->closing.exchange(true")
    m_wait = close_body.find("wait_for_queue4_idle(")
    m_arena_close = close_body.find("impl_->arena->close();")
    m_clear_cb = close_body.find("impl_->arena->set_gpu_drain_callback(nullptr);")
    assert 0 <= m_lock < m_closing < m_wait < m_arena_close
    # In the healthy path, set_gpu_drain_callback(nullptr) runs AFTER arena->close().
    assert close_body.rfind("impl_->arena->set_gpu_drain_callback(nullptr);") > m_arena_close
    assert m_clear_cb != -1

    # macOS 27.0 availability guards present for languageVersion/mathMode/persistent hints
    assert "@available(macOS 27.0, *)" in rt_mm
    assert rt_mm.count("@available(macOS 27.0, *)") >= 2
    assert "respondsToSelector:@selector(setOptimizeForPersistentKernel:)" in rt_mm
    assert "respondsToSelector:@selector(setForwardProgressUsage:)" in rt_mm


def test_no_direct_q4_commit_bypasses() -> None:
    # step_dispatcher.mm & v41_integrated_forward.mm must route through commit_and_signal_q4
    sd_mm = _strip_cpp_comments(
        (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm").read_text()
    )
    fwd_mm = _strip_cpp_comments(
        (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm").read_text()
    )
    exec_mm = _strip_cpp_comments(
        (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
    )
    assert "[runtime.queue4() commit:" not in sd_mm
    assert "runtime.commit_and_signal_q4(" in sd_mm
    assert "Metal41Runtime::lock_q4_gpu_gate()" in sd_mm
    assert "[q4 commit:" not in fwd_mm
    assert "impl_->runtime->commit_and_signal_q4(" in fwd_mm
    assert "Metal41Runtime::lock_q4_gpu_gate()" in fwd_mm
    assert "Metal41Runtime::lock_q4_gpu_gate()" in exec_mm
    assert "set_shared_q4_commit_lock(" in exec_mm
    assert "if (ev_val == 0ULL)" in exec_mm
    assert "reset_readout_status_flags(cycle_id);" in exec_mm

    # dspark_q4_dispatch.mm must share Metal41Runtime's Leaf-5.5 q4_commit_mu (NO split private mutex!)
    ds_mm = _strip_cpp_comments(
        (REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm").read_text()
    )
    assert "std::mutex q4_commit_mu;" not in ds_mm
    assert "shared_q4_commit_lock_fn" in ds_mm
    assert "set_shared_q4_commit_lock(" in ds_mm
    assert "commit_q4_locked(" in ds_mm
    assert "set_runtime_closing_query(" in ds_mm
    assert "reset_readout_status_flags(" in ds_mm
    # commit_q4_locked snapshots ready/queue4 under dspark.mu before calling shared q4_commit_mu
    commit_fn = ds_mm.split("bool DsparkQ4Dispatcher::commit_q4_locked(", 1)[1].split(
        "void DsparkQ4Dispatcher::set_runtime_closing_query(", 1
    )[0]
    assert "std::lock_guard<std::mutex> lock(impl_->mu);" in commit_fn
    assert "id<MTL4CommandQueue> q4 = impl_->queue4;" in commit_fn
    # encode_markov_q8_chain must explicitly bind slots 8..13 on filtered path
    mk_fn = ds_mm.split("bool DsparkQ4Dispatcher::encode_markov_q8_chain(", 1)[1].split(
        "bool DsparkQ4Dispatcher::encode_filter_logits_row(", 1
    )[0]
    for idx in range(8, 14):
        assert f"[at setAddress:impl_->safe_addr(0ULL) atIndex:{idx}];" in mk_fn
    # Fail closed if kP9FilterFlagWriteEmptyStat requested with no status_flags buffer bound,
    # unconditionally propagate eff_status + all 5 Option A+ pointers into eff_params,
    # and fail closed if params ring buffer is exhausted on reupload!
    enc_filter_fn = ds_mm.split("bool DsparkQ4Dispatcher::encode_filter_logits_row(", 1)[1].split(
        "bool DsparkQ4Dispatcher::encode_confidence_head(", 1
    )[0]
    assert "((eff_params.filter_flags & kP9FilterFlagWriteEmptyStat) != 0u) && eff_status == 0ULL" in enc_filter_fn
    assert "eff_params.status_flags_ptr == 0ULL" not in enc_filter_fn
    assert "eff_params.status_flags_ptr = eff_status;" in enc_filter_fn
    assert "eff_params.filter_flags |= kP9FilterFlagWriteEmptyStat;" in enc_filter_fn
    for eff_field, eff_var in (
        ("row_params_ptr", "eff_row_params"),
        ("grammar_bitmask_ptr", "eff_grammar"),
        ("sparse_penalty_ptr", "eff_penalty"),
        ("out_top_logprobs_vals_ptr", "eff_lp_vals"),
        ("out_top_logprobs_ids_ptr", "eff_lp_ids"),
    ):
        assert f"eff_params.{eff_field} = {eff_var};" in enc_filter_fn
        assert f"(eff_params.{eff_field} != params.{eff_field})" in enc_filter_fn
    assert "(eff_params.status_flags_ptr != params.status_flags_ptr)" in enc_filter_fn
    assert "(eff_params.filter_flags != params.filter_flags)" in enc_filter_fn
    reupload_block = enc_filter_fn.split("if (needs_reupload) {", 1)[1].split(
        "const size_t p_idx =", 1
    )[0]
    assert "impl_->mk_params_ring_buf == nil ||" in reupload_block
    assert "impl_->mk_params_cursor >= Impl::kMkParamsRingCapacity" in reupload_block
    assert "return false;" in reupload_block
    assert "eff_params_gpu_addr" in enc_filter_fn

    # Status flag clear moved OUT of encode_verify_reject_sample into begin_strict_1cb_cycle
    begin_fn = ds_mm.split("bool DsparkQ4Dispatcher::begin_strict_1cb_cycle(", 1)[1].split(
        "bool DsparkQ4Dispatcher::commit_and_wait_strict_1cb_cycle(", 1
    )[0]
    verify_fn = ds_mm.split("bool DsparkQ4Dispatcher::encode_verify_reject_sample(", 1)[1].split(
        "bool DsparkQ4Dispatcher::encode_philox_sample(", 1
    )[0]
    assert "status_flags = 0u;" in begin_fn
    assert "status_flags = 0u;" not in verify_fn


def test_p9_filter_logits_option_aplus_and_bos0_fix() -> None:
    p9 = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal").read_text()
    ds_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    ).read_text()

    filter_fn = p9.split("kernel void p9_filter_logits_row(", 1)[1]
    for idx in range(8, 14):
        assert f"[[buffer({idx})]]" in filter_fn
        assert f"atIndex:{idx}]" in ds_mm

    # Must NEVER emit BOS 0 on empty/non-finite row
    assert "sh_argmax[0] = (ga == 0xFFFFFFFFu) ? 0u : ga;" not in filter_fn
    assert "kP9InvalidTokenSentinel" in filter_fn
    assert "kP9ReadoutFlagEmptyMask" in filter_fn
    assert "cur_tok[r] = kP9InvalidTokenSentinel;" in filter_fn
    assert "out_tok[r] = kP9InvalidTokenSentinel;" in filter_fn
    assert "out_lse[r] = -INFINITY;" in filter_fn

    # Option A+ flags + min_tokens/eos_masked + pre-filter full-vocab LSE for top_logprobs
    for flag in (
        "kP9FilterFlagPerRowParams",
        "kP9FilterFlagGrammarMask",
        "kP9FilterFlagSparsePenalty",
        "kP9FilterFlagNonDestructive",
        "kP9FilterFlagEmitTopLogp",
        "kP9FilterFlagWriteEmptyStat",
    ):
        assert flag in filter_fn
    assert "row_eos_masked" in filter_fn
    assert "rp.emitted_tokens < rp.min_tokens" in filter_fn
    assert "P.eos_token_id_plus1" in filter_fn
    assert "row_is_greedy = ((rp.row_flags & 1u) != 0u) || (rp.inv_temp == 0.0f);" in filter_fn
    assert "const bool non_destructive = ((P.filter_flags & kP9FilterFlagNonDestructive) != 0u) || emit_top_lp;" in filter_fn
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in filter_fn
    assert "sh_full_lse[0]" in filter_fn
    assert "sh_raw_lse[0] = final_lse;" not in filter_fn
    assert "gm * eff_inv_temp - full_lse" in filter_fn

    # Named field eos_token_id_plus1 in frozen 128 B P9FilterLogitsParams
    pack_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h").read_text()
    assert "uint32_t eos_token_id_plus1;" in pack_h
    assert "V41_OFFSETOF(P9FilterLogitsParams, eos_token_id_plus1) == 116" in pack_h

    # p9_tg_sample_inverse_cdf must initialize bi = 0xFFFFFFFFu and return kP9InvalidTokenSentinel (-1)
    inv_cdf = p9.split("p9_tg_sample_inverse_cdf(", 1)[1].split(
        "kernel void p9_dspark_verify_reject_sample(", 1
    )[0]
    assert "uint bi = 0xFFFFFFFFu;" in inv_cdf
    assert "isfinite(val) && (val > bv || (val == bv && v < bi))" in inv_cdf
    assert "(gi == 0xFFFFFFFFu || !isfinite(gm)) ? kP9InvalidTokenSentinel : int32_t(gi)" in inv_cdf

    # Stochastic branch of p9_dspark_verify_reject_sample must guard res_tok < 0 and bonus_tok < 0
    verify_msl = p9.split("kernel void p9_dspark_verify_reject_sample(", 1)[1].split(
        "static inline uint p9_f32_to_ordered_u32(", 1
    )[0]
    assert "if (res_tok < 0)" in verify_msl
    assert "if (bonus_tok < 0)" in verify_msl

    # p9_mk8_gather_embed must not clamp negative token IDs to BOS 0
    gather_fn = p9.split("kernel void p9_mk8_gather_embed(", 1)[1].split(
        "static inline void p9_decode_q8_word_to_bf(", 1
    )[0]
    assert "raw_tok < 0" in gather_fn


def test_native_clpc_ioreport_bridge_and_ext_wiring() -> None:
    clpc_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/clpc_ioreport.h").read_text()
    clpc_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/clpc_ioreport.mm").read_text()
    build_py = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/build_ext.py").read_text()
    ext_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm").read_text()
    clpc_py = (REPO_ROOT / "omlx/utils/clpc_power.py").read_text()

    assert "read_clpc_power_snapshot" in clpc_h
    assert "IOReportCreateSubscription" in clpc_mm
    assert "IOReportCreateSamplesDelta" in clpc_mm
    assert "IOReportIterate" in clpc_mm
    for hex_id in (
        "0x1018b3010eULL",
        "0x19edeca11aULL",
        "0x18188bd883ULL",
        "0x1aa33196f9ULL",
        "0x1b0b3c717eULL",
        "0x099ee79a95ULL",
    ):
        assert hex_id in clpc_mm
    assert "clpc_ioreport.mm" in build_py
    assert "-lIOReport" in build_py
    assert "safe_cf_release(" in clpc_mm
    assert "if (!cf_id || !cf_type || !cf_name)" in clpc_mm
    assert "if (!cf_unit)" in clpc_mm
    assert "if (!cf_drv)" in clpc_mm
    assert "if (!arr)" in clpc_mm
    assert "matched_channels == 0u" in clpc_mm
    assert "no_clpc_channels_matched" in clpc_mm
    assert '"\\xce\\xbcJ"' in clpc_mm
    assert '"read_clpc_power_snapshot"' in ext_mm
    assert "load_v41_metal41_extension" in clpc_py
    assert "ext, \"read_clpc_power_snapshot\"" in clpc_py


def test_residency_arena_untouched_isolation_note() -> None:
    # Verify our Lane C static contract: metal41_runtime exposes the Leaf 5.5 hook
    # for UP4-P6 without claiming ownership of residency_arena.{h,mm}.
    rt_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.h").read_text()
    assert "with_q4_commit_lock" in rt_h


# ---------------------------------------------------------------------------
# 2. Static repo invariants: ZERO raw mx.clear_cache() & ZERO with mx.stream(mx.cpu):
# ---------------------------------------------------------------------------


def test_zero_raw_mx_clear_cache_in_up4_p04_callers() -> None:
    targets = [
        REPO_ROOT / "omlx/engine/embedding.py",
        REPO_ROOT / "omlx/engine/vlm.py",
        REPO_ROOT / "omlx/engine_pool.py",
        REPO_ROOT / "omlx/patches/deepseek_v41/loading.py",
    ]
    for path in targets:
        code = _strip_py_comments(path.read_text())
        assert "mx.clear_cache()" not in code, f"raw mx.clear_cache() found in {path}"
        assert "_sync_and_clear_cache_all_executors" in code, (
            f"missing _sync_and_clear_cache_all_executors in {path}"
        )


def test_zero_with_mx_stream_cpu_in_serving_paths() -> None:
    # mlx==0.32.5 ml-explore/mlx#5196: with mx.stream(mx.cpu): is banned on serving paths.
    scan_paths = [
        REPO_ROOT / "omlx/cache",
        REPO_ROOT / "omlx/engine",
        REPO_ROOT / "omlx/patches/deepseek_v41",
    ]
    hits: list[str] = []
    for root in scan_paths:
        for p in sorted(root.rglob("*.py")):
            code = _strip_py_comments(p.read_text())
            if "with mx.stream(mx.cpu)" in code:
                hits.append(str(p.relative_to(REPO_ROOT)))
    sched_code = _strip_py_comments((REPO_ROOT / "omlx/scheduler.py").read_text())
    if "with mx.stream(mx.cpu)" in sched_code:
        hits.append("omlx/scheduler.py")
    assert hits == [], f"Banned `with mx.stream(mx.cpu):` found in: {hits}"


# ---------------------------------------------------------------------------
# 3. Single-queue isolation, loading.py decoupled preserve_mtp, mtp/dspark guards
# ---------------------------------------------------------------------------


def test_engine_core_embedding_and_keep_warm_wiring() -> None:
    ec = (REPO_ROOT / "omlx/engine_core.py").read_text()
    assert "initializer=_init_global_mlx_stream" in ec
    assert "_global_mlx_executor_lock" in ec
    assert "register_mlx_executor(ex)" in ec

    emb = (REPO_ROOT / "omlx/engine/embedding.py").read_text()
    assert "self._tokenizer_lock = threading.Lock()" in emb
    assert "with self._tokenizer_lock:" in emb
    assert "with _mx_buffer_access_lock, self._tokenizer_lock:" in emb

    ep = (REPO_ROOT / "omlx/engine_pool.py").read_text()
    assert "if not active_native:" in ep
    assert "is_heartbeat_running" in ep
    assert "poll_clpc_once" in ep

    m41 = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    assert "self._bg_cpu_budget.attach_clpc_reader(self._clpc_reader)" in m41
    assert "sampling_route = classify_q4_sampling_route(route_rows)" in m41
    assert "eff_needs_kernel1b =" in m41

    ssd = (REPO_ROOT / "omlx/cache/paged_ssd_cache.py").read_text()
    save_fn = ssd.split("def save_block(", 1)[1].split("if not HAS_MLX:", 1)[0]
    assert "is_native_v41_raw_cache(cache_data)" in save_fn
    assert "if not isinstance(raw_map, Mapping):" in save_fn
    assert "return False" in save_fn
    assert "write_native_snapshot_np(" in save_fn

    ms = (REPO_ROOT / "omlx/utils/metal_sync.py").read_text()
    drain_fn = ms.split("def _sync_and_clear_cache_all_executors(", 1)[1].split(
        "def clear_thread_streams(", 1
    )[0]
    assert "logger.warning(" in drain_fn
    assert "return False" in drain_fn
    assert "return True" in drain_fn


def test_loading_decoupled_preserve_mtp_and_gc_freeze() -> None:
    loading = (REPO_ROOT / "omlx/patches/deepseek_v41/loading.py").read_text()
    native_block = loading.split("want_mtp = bool(config.preserve_mtp)", 1)[1].split(
        "return model, processor", 1
    )[0]
    pos_opt_a = native_block.find("m41_engine.load_checkpoint_option_a(")
    pos_mlx_mtp = native_block.find("_load_native_mtp_weights(")
    assert 0 <= pos_opt_a < pos_mlx_mtp
    assert "if want_mtp and not m41_engine.dspark_has_native_mtp():" in native_block
    assert "DeepSeek V4.1 MLX fallback MTP weights loaded" in native_block
    assert "DeepSeek V4.1 native Metal 4.1 MTP weights loaded" not in native_block
    # Non-native whole_config path & gc.freeze() preserved intact
    assert "model.language_model.mtp = make_stages(whole_config)" in loading
    assert "_gc.freeze()" in loading

    mtp_py = (REPO_ROOT / "omlx/patches/deepseek_v41/mtp.py").read_text()
    assert "dspark_append_context called without native Metal 4.1 DSpark MTP and self.mtp is None" in mtp_py
    assert "project_lm_head_with_mtp_norm" in mtp_py
    assert "dspark_markov requires MLX self.mtp stages" in mtp_py
    assert "dspark_confidence requires MLX self.mtp stages" in mtp_py
    assert "dspark_confidence_split requires MLX self.mtp stages" in mtp_py
    # Ensure duplicate dead guard inside dspark_append_context was deleted
    append_fn = mtp_py.split("def dspark_append_context(", 1)[1].split(
        "def dspark_dfly2_prepare(", 1
    )[0]
    assert "dspark_hidden_rows requires MLX self.mtp stages" not in append_fn

    dspark_py = (REPO_ROOT / "omlx/patches/deepseek_v41/dspark.py").read_text()
    assert "dspark.forward_spec requires MLX model.mtp stages" in dspark_py
    assert "dspark.proposal_forward requires MLX model.mtp stages" in dspark_py
    assert "dspark.proposal_hidden requires MLX model.mtp stages" in dspark_py
    assert "DSparkDrafterAdapter.append_context requires MLX self._model.mtp" in dspark_py
    assert "DSparkDrafterAdapter.propose MLX fallback requires self._model.mtp" in dspark_py
    # In propose(), native DSpark check MUST precede proposal_hidden()
    propose_fn = dspark_py.split("class DSparkDrafterAdapter:", 1)[1].split(
        "def propose(", 1
    )[1]
    assert propose_fn.find("dspark_has_native_mtp()") < propose_fn.find("proposal_hidden(")


# ---------------------------------------------------------------------------
# 4. q4 uniform-sampler routing vs all 11 OpenAI/oMLX sampling features
# ---------------------------------------------------------------------------


def _load_sampling_router():
    """Import classify_q4_sampling_route & OPENAI_SAMPLING_FEATURES without MLX."""
    src = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    tail = src.split("# UP4-P4 Option A+: Canonical list of all 11", 1)[1]
    ns: dict = {"Any": object, "Mapping": dict, "Sequence": list}
    from collections.abc import Mapping, Sequence
    from typing import Any

    ns = {"Any": Any, "Mapping": Mapping, "Sequence": Sequence}
    exec("# UP4-P4 Option A+: Canonical list of all 11" + tail, ns)
    return ns["OPENAI_SAMPLING_FEATURES"], ns["classify_q4_sampling_route"]


def test_q4_uniform_sampler_routing_preserves_all_11_openai_features() -> None:
    features, classify = _load_sampling_router()
    assert len(features) == 11

    # Uniform {T, top_p, top_k, min_p} -> q4_fast_path
    r_uniform = classify(
        [
            {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
            {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        ]
    )
    assert r_uniform["route"] == "q4_fast_path"
    assert r_uniform["reasons"] == []
    assert r_uniform["uniform_sig"] == (0.7, 0.95, 20, 0.05, 1)

    # Heterogeneous {T, top_p, top_k, min_p} -> full_path
    r_het = classify(
        [
            {"temperature": 0.0},
            {"temperature": 0.7, "top_p": 0.9},
        ]
    )
    assert r_het["route"] == "full_path"
    assert "heterogeneous_sampler_params" in r_het["reasons"]

    # Every single one of the 11 OpenAI / oMLX features MUST stay on full_path
    feature_cases = {
        "logprobs": {"temperature": 0.7, "logprobs": True},
        "top_logprobs": {"temperature": 0.7, "top_logprobs": 5},
        "logit_bias": {"temperature": 0.7, "logit_bias": {42: -10.0}},
        "frequency_penalty": {"temperature": 0.7, "frequency_penalty": 0.5},
        "presence_penalty": {"temperature": 0.7, "presence_penalty": 0.3},
        "repetition_penalty": {"temperature": 0.7, "repetition_penalty": 1.15},
        "min_tokens": {"temperature": 0.7, "min_tokens": 8},
        "stop": {"temperature": 0.7, "stop": ["</s>"]},
        "json_schema": {"temperature": 0.7, "json_schema": {"type": "object"}},
        "xtc_probability": {"temperature": 0.7, "xtc_probability": 0.2},
        "logits_processors": {"temperature": 0.7, "logits_processors": [object()]},
    }
    assert set(feature_cases.keys()) == set(features)
    for feat, row in feature_cases.items():
        res = classify([row])
        assert res["route"] == "full_path", f"{feat} leaked onto uniform q4 fast path!"
        assert feat in res["reasons"], f"{feat} missing from route reasons: {res}"


# ---------------------------------------------------------------------------
# 5. Pure-NumPy native-only snapshot bypass (zero MLX, zero mx.stream(mx.cpu))
# ---------------------------------------------------------------------------


def test_native_only_pure_numpy_snapshot_writer() -> None:
    src = (REPO_ROOT / "omlx/cache/paged_ssd_cache.py").read_text()
    start = src.index("def _write_safetensors_no_mx(")
    end = src.index("def parse_size(")
    ns: dict = {
        "Any": object,
        "Mapping": dict,
        "json": json,
        "os": __import__("os"),
        "struct": struct,
    }
    from collections.abc import Mapping
    from typing import Any

    ns["Any"] = Any
    ns["Mapping"] = Mapping
    exec(src[start:end], ns)

    is_native = ns["is_native_v41_raw_cache"]
    write_np = ns["write_native_snapshot_np"]

    class _NativeDummy:
        _v41_native_slot_id = 3

    class _MlxDummy:
        pass

    assert is_native(_NativeDummy()) is True
    assert is_native(_MlxDummy()) is False
    assert is_native(None) is False

    with tempfile.TemporaryDirectory() as tmp:
        out_path = str(Path(tmp) / "native_snap.safetensors")
        arr_k = np.arange(16, dtype=np.uint8).reshape(2, 8)
        arr_s = np.array([1.25, -0.5], dtype=np.float32)
        nbytes = write_np(out_path, {"k": arr_k, "s": arr_s}, metadata={"format": "native_np"})
        assert nbytes == Path(out_path).stat().st_size
        raw = Path(out_path).read_bytes()
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        assert hdr["__metadata__"]["format"] == "native_np"
        assert hdr["k"]["dtype"] == "U8" and hdr["k"]["shape"] == [2, 8]
        assert hdr["s"]["dtype"] == "F32" and hdr["s"]["shape"] == [2]
        payload = raw[8 + hdr_len :]
        k_off = hdr["k"]["data_offsets"]
        s_off = hdr["s"]["data_offsets"]
        assert np.array_equal(np.frombuffer(payload[k_off[0] : k_off[1]], dtype=np.uint8).reshape(2, 8), arr_k)
        assert np.array_equal(np.frombuffer(payload[s_off[0] : s_off[1]], dtype=np.float32), arr_s)


# ---------------------------------------------------------------------------
# 6. AppleT6050dCLPC 6-channel reader + BackgroundCpuBudget Schmitt & DVFS floor
# ---------------------------------------------------------------------------


def test_clpc_channels_unit_guards_and_snapshot() -> None:
    assert len(CLPC_CHANNELS) == 6
    expected_ids = {
        "CPU Energy": 0x1018B3010E,
        "GPU Energy": 0x19EDECA11A,
        "ANE": 0x18188BD883,
        "DRAM": 0x1AA33196F9,
        "DCS": 0x1B0B3C717E,
        "Package Energy": 0x99EE79A95,
    }
    assert {name: cid for _, _, name, cid in CLPC_CHANNELS} == expected_ids
    assert CLPC_PACKAGE_ENERGY_ID == 0x99EE79A95
    assert CLPC_BUNDLE_ID == "com.apple.driver.AppleT6050dCLPC"

    # unit_scale_j & fmt==1 / raw>=0 / dt>0 guards
    assert unit_scale_j("nJ") == pytest.approx(1e-9)
    assert unit_scale_j("mJ") == pytest.approx(1e-3)
    assert unit_scale_j("J") == pytest.approx(1.0)
    assert unit_scale_j("24Mticks") == 0.0

    # Matches rt2_w01 live JSON sample: 13888940576 nJ / 0.510013 s ~= 27.232525 W
    w = delta_watts(13_888_940_576, "nJ", 0.510013, fmt=1)
    assert w is not None and w == pytest.approx(27.232525, rel=1e-5)
    assert delta_watts(1000, "nJ", 0.5, fmt=2) is None
    assert delta_watts(-1, "nJ", 0.5, fmt=1) is None
    assert delta_watts(1000, "24Mticks", 0.5, fmt=1) is None
    assert delta_watts(1000, "nJ", 0.0, fmt=1) is None

    snap = build_snapshot_from_raw_deltas(
        {
            expected_ids["CPU Energy"]: (8_407_118_224, "nJ", 1),
            expected_ids["DRAM"]: (2_056_945_780, "nJ", 1),
            expected_ids["DCS"]: (1_723_970_792, "nJ", 1),
            expected_ids["Package Energy"]: (13_888_940_576, "nJ", 1),
        },
        0.510013,
        is_live=False,
    )
    assert snap.cpu_w == pytest.approx(16.484127, rel=1e-5)
    assert snap.dram_w == pytest.approx(4.033125, rel=1e-5)
    assert snap.package_w == pytest.approx(27.232525, rel=1e-5)
    assert snap.within_pd0r_guard(CLPC_DEFAULT_PD0R_GUARD_W) is True


def test_bg_cpu_budget_clpc_hook_q_eng_and_dvfs_floor() -> None:
    samples = [210.0, 280.0, 280.0, 295.0, 295.0, 240.0, 240.0]
    idx = {"i": 0}
    lock = threading.Lock()

    def _provider() -> ClpcPowerSnapshot:
        with lock:
            w = samples[min(idx["i"], len(samples) - 1)]
            idx["i"] += 1
        return ClpcPowerSnapshot(package_w=w, cpu_w=w * 0.25, gpu_w=w * 0.65, dt_s=0.002)

    reader = ClpcPowerReader(sample_provider=_provider, enable_darwin_probe=False)
    budget = BackgroundCpuBudget(BgCpuBudgetConfig())
    budget.attach_clpc_reader(reader)
    budget.register_q_eng_active(True)

    assert budget.q_eng_active is True
    assert reader.q_eng_active is True

    # t=0: 210 W -> NORMAL
    assert budget.poll_clpc_once(now_ms=0.0) is ThrottleState.NORMAL
    assert budget.pd0r_below_guard() is True
    assert budget.compute_t_micro_cb_min_ms(base_floor_ms=2.0) == pytest.approx(2.5)

    # t=2..5: 280 W held >= 2 ms -> THROTTLED (12 -> 6 total, bg_cap=4)
    assert budget.poll_clpc_once(now_ms=2.0) is ThrottleState.NORMAL
    assert budget.poll_clpc_once(now_ms=5.0) is ThrottleState.THROTTLED
    assert budget.effective_total_cap == 6
    assert budget.effective_bg_cap == 4
    assert budget.pd0r_below_guard() is True
    assert budget.compute_t_micro_cb_min_ms(base_floor_ms=2.0) > 3.5

    # t=6..9: 295 W held >= 2 ms -> CRITICAL (6 -> 2 total, bg_cap=0, 2 P9 reserved!)
    assert budget.poll_clpc_once(now_ms=6.0) is ThrottleState.THROTTLED
    assert budget.poll_clpc_once(now_ms=9.0) is ThrottleState.CRITICAL
    assert budget.effective_total_cap == 2
    assert budget.effective_bg_cap == 0
    assert budget.pd0r_below_guard() is False
    assert calibrated_t_micro_cb_min_ms(295.0, q_eng_active=True, base_floor_ms=2.0) == pytest.approx(4.5)

    # t=10..22: 240 W held >= 10 ms -> NORMAL
    assert budget.poll_clpc_once(now_ms=10.0) is ThrottleState.CRITICAL
    assert budget.poll_clpc_once(now_ms=22.0) is ThrottleState.NORMAL
    assert budget.effective_total_cap == 12
    assert budget.pd0r_below_guard() is True
    assert budget.snapshot().toggles == 3
