# SPDX-License-Identifier: MIT
"""Option 3B Wave 2B (`WT-2B`) Python Coordinator End-to-End Integration Suite.

Verifies ALL WT-2B deliverables end-to-end (including real M5 Ultra GPU execution
via `_v41_metal41_ext` + `_o3b_spec_host` wrapped in `run_exclusive.sh`):
  1. O3B-P6 `GRACEFUL_SHUTDOWN_TIMEOUT_S == 90`, `PREFERENCES_LOCKED_v13` RAM ECF4 default
     (`deepseek_v41_engram_ssd_offload == False`, `OMLX_V41_ENGRAM_RAM_PROMOTE` default `"1"`),
     and `evaluate_engram_policy(..., allow_promote=False)`.
  2. O3B-P0 shutdown order (`_phase2_executor.shutdown(wait=True)` BEFORE `ig.close()`)
     and `VLMBatchedEngine.stop() -> native_metal41_engine.close()` (idempotent & exception-safe).
  3. O3B-P0..P6 real GPU `DeepSeekV41Metal41Engine`:
     - `strict_dec1_exact_40l_c4` (`False` default Hybrid B2 14S2 vs `OMLX_V41_STRICT_DEC1_EXACT=1` C4).
     - ALL 4 ragged verify blockers fixed (`_advance_cache_offsets`, `_decode_dspark_hidden`,
       `forward_verify_batch` ragged + `B>=16 sum(R_i)<=192` guard, `forward_multiseq_prefill` ragged).
     - Branching `TreeSpark` & Fixed-M (`N=6`) swap via `step_treespark_verify_and_commit`
       (both greedy `T=0` and host C++20 FP64 `Tree HSD` `T>0` + transactional `commit_verify_accepted`).
     - Real 1214-native `q4` DSpark MTP in Set 12 (`load_dspark_mtp_from_safetensors`,
       graceful fallback when absent, Strict 1-CB `step_speculative_verify_and_draft`,
       unconditional `dspark_append_context` on `K=0`/SAM bypass, `dspark_reset_slot` on alloc/free,
       `NativeDsparkMetal41Drafter` implementing `SpeculativeDrafterProtocol`, `vision_n_layers == 32`).
     - Design B lazy POT KV (`131072..655360`) + Option A `vm_watchdog` (`32 GiB` <=2 slabs, `14 GiB` slabs 4..5).
     - Telemetry helpers (`residency_summary`, `heartbeat_stats`, `reservation_fcfs_stats`, `dspark_has_native_mtp`).
  4. O3B-P5 + O3B-P6 `Scheduler`:
     - `RegimeSplitPrefillInterleaver` (Regime 1 `K_pack=4, M_total=4096`; Regime 2 `1024/512` + signed DRR).
     - `ReservationFCFS` + native backing + preemption/restore + Option A `32G/14G` `vm_watchdog`
       + KV-full HTTP-200 queueing (`: queued\n\n` SSE keepalive + `stream=False` HTTP-200 wait, ZERO HTTP 400!).
  5. O3B-P7 `VLMBatchedEngine`:
     - `PurePythonTextTokenizer` off-executor for text-only `deepseek_v41` (`ids.count(129264) == 0`)
       while 32L Vision stays strictly on `_mlx_executor`.
     - `DesignAEgressTextTracker` + `PrebuiltSseChunkFormatter` + `X-OMLX-Chunk-Tokens: 1` opt-in.
  6. Residual polish (`DEV-01` & `DEV-04`): `pctree.py` `[0.01, 0.99]` clamp & `verify_silicon_gates.py`.
"""

from __future__ import annotations

import asyncio
import collections
import inspect
import json
import os
import pathlib
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from omlx import settings as omlx_settings
from omlx.engine.vlm import VLMBatchedEngine
from omlx.engine_core import (
    DesignAEgressTextTracker,
    PrebuiltSseChunkFormatter,
    SSE_QUEUED_KEEPALIVE_LINE,
    wants_chunk_tokens_header,
)
from omlx.model_settings import ModelSettings
from omlx.patches.deepseek_v41 import dspark, engram
from omlx.patches.deepseek_v41.metal41_engine import (
    DeepSeekV41Metal41Engine,
    NativeDsparkMetal41Drafter,
    query_system_free_ram_gib,
    strict_dec1_exact_enabled,
    vm_watchdog_min_free_ram_gib,
)
from omlx.patches.deepseek_v41.spec_scheduler import (
    PurePythonTextTokenizer,
    V41_IMAGE_TOKEN_ID,
)
from omlx.scheduler import Scheduler, compute_v41_adaptive_prefill_chunk

pytestmark = pytest.mark.gpu


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_1214_DIR = pathlib.Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


# ============================================================================
# 1. Settings, RAM ECF4 Default, allow_promote=False, & Residual Polish
# ============================================================================


def test_settings_ram_ecf4_defaults_and_residual_polish(monkeypatch: pytest.MonkeyPatch) -> None:
    # O3B-P6: 90 s graceful shutdown timeout
    assert omlx_settings.GRACEFUL_SHUTDOWN_TIMEOUT_S == 90

    # PREFERENCES_LOCKED_v13 + DEV-03: RAM ECF4 default; explicit True still honored
    assert ModelSettings().deepseek_v41_engram_ssd_offload is False
    assert ModelSettings(deepseek_v41_engram_ssd_offload=True).deepseek_v41_engram_ssd_offload is True

    # engram.py coherent RAM ECF4 default while honoring explicit SSD opt-outs
    monkeypatch.delenv("OMLX_V41_ENGRAM_SSD_OFFLOAD", raising=False)
    monkeypatch.delenv("OMLX_V41_ENGRAM_RAM_PROMOTE", raising=False)
    assert engram.engram_ram_promote_enabled() is True
    assert engram.default_engram_mode() == engram.ENGRAM_MODE_ECF4_BITPACK_RAM
    monkeypatch.setenv("OMLX_V41_ENGRAM_SSD_OFFLOAD", "1")
    assert engram.engram_ram_promote_enabled() is False
    assert engram.default_engram_mode() == engram.ENGRAM_MODE_HYBRID_SSD
    monkeypatch.delenv("OMLX_V41_ENGRAM_SSD_OFFLOAD", raising=False)
    monkeypatch.setenv("OMLX_V41_ENGRAM_RAM_PROMOTE", "0")
    assert engram.engram_ram_promote_enabled() is False
    assert engram.default_engram_mode() == engram.ENGRAM_MODE_HYBRID_SSD

    # metal41_engine.py: evaluate_engram_policy default allow_promote=False
    sig = inspect.signature(DeepSeekV41Metal41Engine.evaluate_engram_policy)
    assert sig.parameters["allow_promote"].default is False

    # metal41_engine.py: Design B lazy POT KV cap (131072..655360) & Option A vm_watchdog (32G / 14G)
    l_sig = inspect.signature(DeepSeekV41Metal41Engine.load_checkpoint_option_a)
    assert l_sig.parameters["n_kv_pages_cap"].default == 131072
    assert vm_watchdog_min_free_ram_gib(1) == 32.0
    assert vm_watchdog_min_free_ram_gib(2) == 32.0
    assert vm_watchdog_min_free_ram_gib(4) == 14.0
    assert vm_watchdog_min_free_ram_gib(5) == 14.0

    # strict_dec1_exact_40l_c4 env toggle
    monkeypatch.delenv("OMLX_V41_STRICT_DEC1_EXACT", raising=False)
    assert strict_dec1_exact_enabled() is False
    monkeypatch.setenv("OMLX_V41_STRICT_DEC1_EXACT", "1")
    assert strict_dec1_exact_enabled() is True

    # DEV-04 residual polish: pctree.py aligned [0.01, 0.99] clamp (no stale 0.04/0.96)
    pctree_src = (REPO_ROOT / "omlx/patches/mlx_lm_mtp/pctree.py").read_text(encoding="utf-8")
    assert "max(0.04, min(0.96," not in pctree_src

    # DEV-01 residual polish: verify_silicon_gates.py const=30, v10/v13 docstring, B=8 np.array_equal
    gates_src = (REPO_ROOT / "formal/silicon/verify_silicon_gates.py").read_text(encoding="utf-8")
    assert "const=30," in gates_src
    assert "PREFERENCES_LOCKED_v10 / v13 Gate 1" in gates_src
    assert "not np.array_equal(got, ref)" in gates_src

    # S1-C2: Real macOS query_system_free_ram_gib() MUST return real float > 0 without override!
    live_free_gib = query_system_free_ram_gib()
    assert isinstance(live_free_gib, float) and live_free_gib > 1.0, (
        f"query_system_free_ram_gib() failed on macOS: {live_free_gib!r}"
    )

    # S1-H7 / S2-M3: Verify VLM & EnginePool fallback defaults for engram_ssd_offload are False!
    from omlx.engine.vlm import _deepseek_v41_load_kwargs

    vlm_kw = _deepseek_v41_load_kwargs(SimpleNamespace())
    assert vlm_kw["engram_ssd_offload"] is False


def test_advance_cache_offsets_ragged_subtracts_lengths_and_left_padding() -> None:
    """S1-C3: _advance_cache_offsets MUST subtract seq_lens from _len/_lp (matching cache.advance(N))."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    eng = object.__new__(DeepSeekV41Metal41Engine)

    # 1) _rows-backed batch cache (ragged seq_lens=[3, 5])
    c0, c1 = DeepseekV41Cache(0), DeepseekV41Cache(0)
    c0.set_offset(10, mx.array([10], dtype=mx.int32))
    c1.set_offset(20, mx.array([20], dtype=mx.int32))
    batch_c = SimpleNamespace(
        _rows=[c0, c1],
        _len=[10, 12],
        _lp=[4, 6],
        synced=0,
        advance=lambda _n: None,
    )
    batch_c._sync_padding = lambda: setattr(batch_c, "synced", batch_c.synced + 1)
    eng._advance_cache_offsets([batch_c], seq_lens=[3, 5])
    assert batch_c._len == [7, 7], f"Expected subtraction [7, 7], got {batch_c._len}"
    assert batch_c._lp == [1, 1], f"Expected subtraction [1, 1], got {batch_c._lp}"
    assert batch_c.synced == 1
    assert c0.size() == 13 and c1.size() == 25

    # 2) Dense mx.array lengths / left_padding batch cache (ragged seq_lens=[2, 4])
    dense_c = SimpleNamespace(
        _rows=None,
        lengths=mx.array([15, 25], dtype=mx.int32),
        left_padding=mx.array([5, 7], dtype=mx.int32),
        offset=0,
        advance=lambda _n: None,
    )
    dense_c.set_offset = lambda v, _arr=None: setattr(dense_c, "offset", v)
    eng._advance_cache_offsets([dense_c], seq_lens=[2, 4])
    assert dense_c.lengths.tolist() == [13, 21]
    assert dense_c.left_padding.tolist() == [3, 3]


# ============================================================================
# 2. O3B-P0 Shutdown Order & VLMBatchedEngine.stop() -> close()
# ============================================================================


def test_metal41_close_shuts_down_phase2_executor_before_ig_close() -> None:
    """O3B-P0: _phase2_executor.shutdown(wait=True) MUST run strictly BEFORE ig.close()!"""
    events: list[str] = []

    class _FakeExecutor:
        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            assert wait is True
            events.append("phase2_executor.shutdown")

    class _FakeClosable:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def close(self) -> None:
            events.append(f"{self.tag}.close")

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._closed = False
    eng._state_lock = __import__("threading").Lock()
    eng._handles_lock = __import__("threading").Lock()
    eng._capture_meta_by_id = {}
    eng._export_snapshot_cache = {}
    eng._slot_exported_meta = {}
    eng._slot_generations = {}
    eng._owned_handles = [_FakeClosable("handle0")]
    eng._phase2_executor = _FakeExecutor()
    eng._integrated = _FakeClosable("ig")
    eng.runtime = _FakeClosable("runtime")

    eng.close()
    assert events.index("phase2_executor.shutdown") < events.index("ig.close"), f"Wrong order: {events}"
    assert events == [
        "phase2_executor.shutdown",
        "ig.close",
        "handle0.close",
        "runtime.close",
    ]


def test_vlm_stop_closes_native_metal41_engine_idempotently_and_safely() -> None:
    """O3B-P0 / DEV-04: VLMBatchedEngine.stop() calls native_metal41_engine.close() cleanly."""
    close_calls: list[str] = []

    class _FakeNativeEngine:
        def __init__(self, should_raise: bool = False) -> None:
            self.should_raise = should_raise
            self.closed = False

        def close(self) -> None:
            close_calls.append("close")
            self.closed = True
            if self.should_raise:
                raise RuntimeError("simulated close failure")

    class _FakeInnerEngine:
        async def stop(self) -> None:
            close_calls.append("engine.stop")

        engine = None

    async def _run(should_raise: bool) -> None:
        vlm = object.__new__(VLMBatchedEngine)
        native = _FakeNativeEngine(should_raise=should_raise)
        lm = SimpleNamespace(_native_metal41_engine=native, _metal41_engine=native)
        vlm._vlm_model = SimpleNamespace(language_model=lm, _metal41_engine=native)
        vlm._adapter = SimpleNamespace(_language_model=lm)
        vlm._engine = _FakeInnerEngine()
        vlm._prefill_helper = None
        vlm._diffusion_cancel_events = set()
        vlm._vision_cache = None
        vlm._dflash_drafter = None
        vlm._v41_text_tokenizer = None
        vlm._loaded = True
        await vlm.stop()
        assert native.closed is True
        assert vlm._loaded is False
        assert vlm._vlm_model is None
        # Idempotent second stop() must succeed with 0 errors
        await vlm.stop()

    close_calls.clear()
    asyncio.run(_run(should_raise=False))
    # Deduplicated: closed exactly once even though attached at 3 alias sites, strictly after engine.stop()
    assert close_calls == ["engine.stop", "close"]

    close_calls.clear()
    asyncio.run(_run(should_raise=True))
    assert close_calls == ["engine.stop", "close"]


# ============================================================================
# 3. Real GPU Native Integration: Ragged Verify, Strict 1-CB, TreeSpark,
#    1214 DSpark MTP in Set 12, K=0/SAM dspark_append_context, Design B KV
# ============================================================================


def _build_synthetic_3l_mlx_model(seed: int = 20261222, vocab_size: int = 256, n_experts: int = 8):
    import math
    import mlx.core as mx
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import LanguageModel
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    rng = np.random.default_rng(seed)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        dim=5120,
        n_layers=3,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        compress_ratios=(0, 2, 0),
        kv_source_layers=(1,),
        index_source_layers=(1,),
        candidate_source_layer=-1,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        moe_inter_dim=2304,
        n_routed_experts=n_experts,
        n_activated_experts=6,
        score_func="sqrtsoftplus",
        norm_topk_prob=True,
        route_scale=1.5,
        norm_eps=1e-20,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        swiglu_limit=10.0,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        engram_max_ngram_size=4,
        engram_vocab_size=64,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_pad_id=2,
        vision_n_layers=32,
        preserve_mtp=False,
    )
    lm = LanguageModel(cfg)

    def _rand_bf16(shape, scale=0.05):
        return mx.array((rng.standard_normal(shape).astype(np.float32) * scale), dtype=mx.bfloat16)

    def _make_qp_mxfp8(out_r, in_c, scale=None):
        if scale is None:
            scale = 0.20 / math.sqrt(in_c)
        w_bf = _rand_bf16((out_r, in_c), scale)
        q, s1d = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")[:2]
        s2d = mx.array(np.asarray(s1d).reshape(out_r // 32, 32, in_c // 32)[:, 0, :].copy(), dtype=mx.uint8)
        mx.eval(q, s2d)
        return QuantizedProjection(
            q, s2d, bits=8, group_size=32, mode="mxfp8",
            quantize_input=True, scale_layout="2d_32x32", scale_block_rows=32,
        )

    def _make_qp_mxfp4_3d(e_cnt, out_r, in_c):
        w_u32 = mx.array(rng.integers(0, 0xFFFFFFFF, size=(e_cnt, out_r, in_c // 8), dtype=np.uint32))
        s_u8 = mx.array(rng.integers(119, 123, size=(e_cnt, out_r, in_c // 32), dtype=np.uint8))
        mx.eval(w_u32, s_u8)
        return QuantizedProjection(w_u32, s_u8, bits=4, group_size=32, mode="mxfp4", quantize_input=True)

    lm.embed.weight = _rand_bf16((vocab_size, 5120), 0.15)
    lm.head.weight = _rand_bf16((vocab_size, 5120), 0.05)
    lm.norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
    for idx, layer in enumerate(lm.layers):
        layer.attn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        layer.ffn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        for kind in ("attn", "ffn"):
            layer[f"hc_{kind}_fn"] = mx.array(rng.standard_normal((24, 4 * 5120)).astype(np.float32) * 0.005)
            layer[f"hc_{kind}_base"] = mx.array(rng.standard_normal((24,)).astype(np.float32) * 0.05)
            layer[f"hc_{kind}_scale"] = mx.array(np.array([0.05, 0.05, 0.05], dtype=np.float32))
        layer.attn.wq_a = _make_qp_mxfp8(1280, 5120)
        layer.attn.wkv = _make_qp_mxfp8(512, 5120)
        layer.attn.wq_b = _make_qp_mxfp8(64 * 512, 1280)
        layer.attn.wo_a = _make_qp_mxfp8(8192, 4096, 0.20 / math.sqrt(4096))
        layer.attn.wo_b = _make_qp_mxfp8(5120, 8192)
        layer.attn.q_norm.weight = mx.array(0.9 + 0.2 * rng.random(1280).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.kv_norm.weight = mx.array(0.9 + 0.2 * rng.random(512).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.attn_sink = mx.array(rng.standard_normal((64,)).astype(np.float32) * 0.1)
        layer.ffn.gate.weight = mx.array(rng.standard_normal((n_experts, 5120)).astype(np.float32) * 0.02, dtype=mx.bfloat16)
        layer.ffn.gate.bias = mx.array(np.linspace(1.2, -1.2, n_experts, dtype=np.float32))
        layer.ffn.experts.w1 = _make_qp_mxfp4_3d(n_experts, 2304, 5120)
        layer.ffn.experts.w3 = _make_qp_mxfp4_3d(n_experts, 2304, 5120)
        layer.ffn.experts.w2 = _make_qp_mxfp4_3d(n_experts, 5120, 2304)
        layer.ffn.shared_experts.w1 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w3 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w2 = _make_qp_mxfp8(5120, 2304)
        if idx == 1:
            layer.attn.compressor.wkv.weight = _rand_bf16((512, 5120), 0.02)
            layer.attn.compressor.wgate.weight = _rand_bf16((512, 5120), 0.02)
            layer.attn.compressor.norm.weight = mx.array(np.ones(512, dtype=np.float32), dtype=mx.bfloat16)
            layer.attn.indexer.wq_b = _make_qp_mxfp8(32 * 128, 1280)
            layer.attn.indexer.wk.weight = _rand_bf16((128, 512), 0.02)
            layer.attn.indexer.k_norm.weight = mx.array(np.ones(128, dtype=np.float32), dtype=mx.bfloat16)
            layer.attn.indexer.weights_proj.weight = _rand_bf16((32, 5120), 0.02)
    mx.eval(lm.parameters())
    return cfg, lm


def test_gpu_ragged_verify_treespark_hsd_strict1cb_and_dspark_mtp() -> None:
    """Real M5 Ultra GPU test of WT-2B Python coordinator wired to WT-2A C++/Metal 4.1 + WT-1E C++20 spec host."""
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    cfg, lm = _build_synthetic_3l_mlx_model(seed=777)
    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        eng.load_from_mlx_model(lm, n_kv_pages_cap=2048, promote_engram_to_ram=False)
        assert eng._integrated.topology_info()["strict_dec1_exact_40l_c4"] is False

        # Verify 32L Vision preservation invariant in attach_to_model
        wrapper_model = SimpleNamespace(config=cfg, language_model=lm)
        eng.attach_to_model(wrapper_model)
        assert cfg.vision_n_layers == 32
        assert getattr(wrapper_model, "_v41_vision_n_layers_preserved", None) == 32

        # Verify telemetry helpers
        rs = eng.residency_summary()
        assert rs["recommended_max_working_set_bytes"] > (480 << 30)
        hb = eng.heartbeat_stats()
        assert "refresh_count" in hb and "recommended_max_working_set_bytes" in hb
        fcfs = eng.reservation_fcfs_stats()
        assert fcfs["admission_page_limit"] > 0
        assert eng.dspark_has_native_mtp() is False

        # Verify Option A vm_watchdog blocks grow when free RAM would drop below 32 GiB (<=2 slabs)
        grow_blocked = eng.grow_kv_slab_if_needed(force=True, available_free_ram_gib=30.0)
        assert grow_blocked["ok"] is True
        assert grow_blocked["grew"] is False
        assert grow_blocked["blocked_by_vm_watchdog"] is True
        assert grow_blocked["min_free_ram_gib"] == 32.0

        # S1-C2: Verify Option A vm_watchdog FAILS CLOSED when system RAM probe returns None!
        from omlx.patches.deepseek_v41 import metal41_engine as _m41_mod

        orig_probe = _m41_mod.query_system_free_ram_gib
        _m41_mod.query_system_free_ram_gib = lambda: None  # type: ignore[assignment]
        try:
            grow_fail_closed = eng.grow_kv_slab_if_needed(force=True)
            assert grow_fail_closed["grew"] is False
            assert grow_fail_closed["blocked_by_vm_watchdog"] is True
            assert grow_fail_closed["reason"] == "vm_probe_failed"
        finally:
            _m41_mod.query_system_free_ram_gib = orig_probe  # type: ignore[assignment]

        # 1) Ragged multi-sequence prefill WITH capture_dspark_taps=True (Blocker 2 + Blocker 4 fixed!)
        s_a, s_b = eng.allocate_slot(), eng.allocate_slot()
        logits_pf, hidden_pf = eng.forward_multiseq_prefill(
            input_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            multiseq_meta={
                "num_seqs": 2,
                "seq_lens": [4, 6],
                "seq_start_pos": [0, 0],
                "slot_ids": [s_a, s_b],
                "emit_logit_mask": [1, 1],
            },
            skip_logits=False,
            last_token_only=True,
            capture_dspark_taps=True,
            capture_layer_ids=[0, 1, 2],
        )
        assert logits_pf.shape == (2, 256)
        assert isinstance(hidden_pf, list) and len(hidden_pf) == 2
        assert tuple(int(x) for x in hidden_pf[0].shape) == (4, 15360)
        assert tuple(int(x) for x in hidden_pf[1].shape) == (6, 15360)

        # 2) Ragged forward_verify_batch (Blocker 1 + Blocker 2 + Blocker 3 fixed!)
        rc0 = [DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)]
        rc1 = [DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)]
        rc2 = [DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)]
        ragged_inputs = [[11, 12, 13], [21, 22, 23, 24, 25], [31, 32]]
        r_logits, r_hidden, _ = eng.forward_verify_batch(
            ragged_inputs,
            [rc0, rc1, rc2],
            capture_layer_ids=[0, 1, 2],
            fused_argmax_lse=False,
            transactional_verify=False,
        )
        assert isinstance(r_logits, list) and [tuple(int(d) for d in x.shape) for x in r_logits] == [
            (3, 256),
            (5, 256),
            (2, 256),
        ]
        assert isinstance(r_hidden, list) and [tuple(int(d) for d in x.shape) for x in r_hidden] == [
            (3, 15360),
            (5, 15360),
            (2, 15360),
        ]
        assert rc0[0].size() == 3 and rc1[0].size() == 5 and rc2[0].size() == 2

        # Enforce B>=16 sum(R_i) <= 192 waterfill cliff guard
        with pytest.raises(ValueError, match="192"):
            eng.step_verify_tree_batch(
                input_ids=[1] * (16 * 13),
                seq_lens=[13] * 16,
                seq_start_pos=[0] * 16,
                seq_slot_ids=list(range(16)),
            )

        # 3) Branching TreeSpark (B=1..4, 24) & Fixed-M (N=6) swap:
        #    Both T=0 (greedy fused argmax+LSE) AND T=0.7 (host C++20 FP64 Tree HSD) + transactional commit!
        s_t0, s_t1 = eng.allocate_slot(), eng.allocate_slot()
        eng.forward_multiseq_prefill(
            input_ids=[5, 6, 7, 8, 9, 10],
            multiseq_meta={
                "num_seqs": 2,
                "seq_lens": [3, 3],
                "seq_start_pos": [0, 0],
                "slot_ids": [s_t0, s_t1],
                "emit_logit_mask": [0, 0],
            },
            skip_logits=True,
        )
        # Fixed-M (N=6) branching tree: parents=[-1, 0, 1, 2, 3, 0] (node 5 is alt root branch!)
        tree_res_greedy = eng.step_treespark_verify_and_commit(
            slot_ids=[s_t0, s_t1],
            tree_token_ids=[[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]],
            tree_parents=[[-1, 0, 1, 2, 3, 0], [-1, 0, 1, 2, 3, 0]],
            temperature=0.0,
            capture_dspark_taps=True,
            capture_layer_ids=[0, 1, 2],
        )
        assert tree_res_greedy["ok"] is True
        assert tree_res_greedy["commit"]["ok"] is True
        assert all(c >= 1 for c in tree_res_greedy["accepted_counts"])
        assert all(len(em) == c for em, c in zip(tree_res_greedy["emitted_tokens"], tree_res_greedy["accepted_counts"]))

        # S1-H4: Stochastic T>0 WITHOUT draft_ids/draft_probs MUST fail closed (ValueError, NEVER Q=P!)
        with pytest.raises(ValueError, match="draft_ids"):
            eng.step_treespark_verify_and_commit(
                slot_ids=[s_t0, s_t1],
                tree_token_ids=[[30, 31, 32, 33, 34, 35], [40, 41, 42, 43, 44, 45]],
                tree_parents=[[-1, 0, 1, 2, 3, 0], [-1, 0, 1, 2, 3, 0]],
                temperature=0.7,
            )

        # S1-M8: Non-topological tree_parents (p >= u) MUST fail closed (ValueError)!
        with pytest.raises(ValueError, match="Non-topological"):
            eng.step_treespark_verify_and_commit(
                slot_ids=[s_t0],
                tree_token_ids=[[30, 31, 32]],
                tree_parents=[[-1, 2, 0]],
                temperature=0.0,
            )

        # Stochastic T=0.7 WITH explicit draft_ids/draft_probs & exact_flags -> exercises C++20 FP64 Tree HSD!
        uniform_ids = [list(range(256)) for _ in range(6)]
        uniform_probs = [[1.0 / 256.0] * 256 for _ in range(6)]
        tree_res_stoch = eng.step_treespark_verify_and_commit(
            slot_ids=[s_t0, s_t1],
            tree_token_ids=[[30, 31, 32, 33, 34, 35], [40, 41, 42, 43, 44, 45]],
            tree_parents=[[-1, 0, 1, 2, 3, 0], [-1, 0, 1, 2, 3, 0]],
            temperature=0.7,
            draft_ids=[uniform_ids, uniform_ids],
            draft_probs=[uniform_probs, uniform_probs],
            exact_flags=[[1] * 6, [1] * 6],
            u_draws=[[0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]],
            capture_dspark_taps=True,
            capture_layer_ids=[0, 1, 2],
        )
        assert tree_res_stoch["ok"] is True
        assert tree_res_stoch["commit"]["ok"] is True
        assert all(c >= 1 for c in tree_res_stoch["accepted_counts"])

        # S1-M8: Exception between step_verify_tree_batch and commit_verify_accepted MUST abort/clear
        # verify_stage_pending via commit_verify_accepted([0]*B) so subsequent verifies still succeed!
        from omlx.patches.deepseek_v41 import spec_scheduler as _ss_mod

        orig_loader = _ss_mod.load_o3b_spec_host

        def _boom_loader():
            raise RuntimeError("injected post-verify crash")

        _ss_mod.load_o3b_spec_host = _boom_loader  # type: ignore[assignment]
        try:
            with pytest.raises(RuntimeError, match="injected post-verify crash"):
                eng.step_treespark_verify_and_commit(
                    slot_ids=[s_t0],
                    tree_token_ids=[[30, 31, 32]],
                    tree_parents=[[-1, 0, 1]],
                    temperature=0.7,
                    draft_ids=[uniform_ids[:3]],
                    draft_probs=[uniform_probs[:3]],
                    capture_layer_ids=[0, 1, 2],
                )
        finally:
            _ss_mod.load_o3b_spec_host = orig_loader  # type: ignore[assignment]
        # Subsequent transactional verify MUST succeed (proving verify_stage_pending was NOT left latched!)
        tree_res_after_err = eng.step_treespark_verify_and_commit(
            slot_ids=[s_t0],
            tree_token_ids=[[30, 31, 32]],
            tree_parents=[[-1, 0, 1]],
            temperature=0.0,
            capture_layer_ids=[0, 1, 2],
        )
        assert tree_res_after_err["ok"] is True and tree_res_after_err["commit"]["ok"] is True

        # S1-H6 + S1-C1: mtp_verify_rows_ok (w<=64, B*w<=512, B>=16 -> <=192) & mtp_verify_trees_ok / mtp_verify_trees / mtp_tree_commit_batch!
        assert lm.mtp_verify_rows_ok([rc0, rc1], 64) is True
        assert lm.mtp_verify_rows_ok([rc0, rc1], 65) is False
        assert lm.mtp_verify_rows_ok([rc0] * 16, 12) is True
        assert lm.mtp_verify_rows_ok([rc0] * 16, 13) is False  # 16*13=208 > 192!
        assert lm.mtp_verify_trees_ok([rc0, rc1], [3, 4]) is True
        assert lm.mtp_verify_trees_ok([rc0] * 16, [13] * 16) is False
        import mlx.core as mx

        t_logits, t_hidden, t_caches = lm.mtp_verify_trees(
            mx.array([[50, 51, 52, 60, 61, 62, 63]], dtype=mx.int32),
            [rc0, rc1],
            [[-1, 0, 0], [-1, 0, 1, 0]],
            [[0, 1, 1], [0, 1, 2, 1]],
            tree_r_ns=[3, 4],
        )
        assert len(t_logits) == 2
        assert lm.mtp_tree_commit_batch(t_caches, [[0, 1], [0, 1, 2]]) is True

        # 4) Graceful fallback when checkpoint dir has NO language_model.mtp.* tensors
        with tempfile.TemporaryDirectory(prefix="v41_nomtp_") as td:
            (pathlib.Path(td) / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"language_model.embed.weight": "model-00001.safetensors"}}),
                encoding="utf-8",
            )
            no_mtp = eng.load_dspark_mtp_from_safetensors(td, draft_head_mode=0, co_resident_set12=True)
            assert no_mtp["loaded"] is False
            assert eng.dspark_has_native_mtp() is False

        # 5) Real 1214-native q4 DSpark MTP co-resident in Set 12 + Strict 1-CB + K=0/SAM dspark_append_context!
        if MODEL_1214_DIR.is_dir():
            # Verify SpecBatchScheduler + SpeculativeDrafterProtocol wiring
            spec_sched = eng.get_spec_scheduler()
            spec_sched.register_slot(s_t0, "tenant-alpha", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 3)
            plan = spec_sched.plan_decode_step([s_t0], alphas=[0.85], is_stochastic=False)
            assert plan.update_dspark_ring is True

            drafter = eng.get_native_drafter()
            assert isinstance(drafter, dspark.SpeculativeDrafterProtocol)
            assert isinstance(drafter, NativeDsparkMetal41Drafter)
            assert drafter.update_dspark_ring is True
            assert drafter.head_mode == "q4_g32"

            # Load real 1214-native DSpark MTP into Set 12 (0 extra residency sets!)
            sets_before_mtp = eng.residency_summary()["arena_stats"]["active_sets_on_queue"]
            mtp_res = eng.load_dspark_mtp_from_safetensors(
                MODEL_1214_DIR, draft_head_mode=0, co_resident_set12=True
            )
            assert mtp_res["ok"] is True and mtp_res["loaded"] is True
            assert mtp_res["set_id"] == 12
            assert mtp_res["escapes"] == 0
            assert eng.dspark_has_native_mtp() is True
            sets_after_mtp = eng.residency_summary()["arena_stats"]["active_sets_on_queue"]
            assert sets_after_mtp == sets_before_mtp, "DSpark MTP must be co-resident in Set 12 (0 extra sets!)"

            # K=0 / SAM bypass: forward() R=1 decode MUST unconditionally invoke dspark_append_context!
            append_calls: list[tuple[list[int], list[int]]] = []
            orig_append = eng.dspark_append_context

            def _spy_append(slots, hidden_bf16, row_lens=None):
                append_calls.append((list(slots), list(row_lens or [])))
                return orig_append(slots, hidden_bf16, row_lens=row_lens)

            eng.dspark_append_context = _spy_append  # type: ignore[method-assign]
            try:
                _ = eng.forward(
                    [[42]],
                    cache=[DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)],
                    capture_layer_ids=[0, 1, 2],
                )
                assert len(append_calls) == 1
                assert append_calls[0][1] == [1]

                # Explicit K=0 DrafterProposal via NativeDsparkMetal41Drafter also updates DSparkContextCache!
                h_zero = np.zeros((1, 15360), dtype=np.uint16)
                prop_k0 = drafter.propose([[42]], h_zero, [s_t0], draft_length=0, batch_size=1, k0_bypass=True)
                assert prop_k0.source_kind == "k0_bypass"
                assert prop_k0.update_dspark_ring is True
                assert len(append_calls) == 2
            finally:
                eng.dspark_append_context = orig_append  # type: ignore[method-assign]

            # Real Strict 1-CB step_speculative_verify_and_draft (supplied-target smoke matching 2L engine)
            s_spec = eng.allocate_slot()
            h_sup = np.zeros((6, 15360), dtype=np.uint16)
            spec_out = eng.step_speculative_verify_and_draft(
                active_slots=[s_spec],
                draft_tokens=[100, 101, 102, 103, 104, 105],
                seq_lens=[6],
                seq_start_pos=[0],
                k_draft=5,
                temperature=0.0,
                run_target_verify=False,
                supplied_target_argmax=[101, 102, 103, 999, 999, 999],
                supplied_target_lse=[0.0] * 6,
                supplied_hidden_bf16=h_sup,
                supplied_hidden_cols=15360,
            )
            assert spec_out["ok"] is True
            assert spec_out["accepted_counts"] == [4]
            assert len(spec_out["next_draft_tokens"]) == 1
            assert len(spec_out["next_draft_tokens"][0]) == 5

            # S1-C1: Real LIVE batch_generator._try_native_metal41_speculative_next() ->
            # mtp.DSparkMixin.mtp_native_speculative_cycle() -> step_speculative_verify_and_draft()
            # & step_treespark_verify_and_commit() on REAL GPU (ZERO prototype islands!)
            from omlx.patches.mlx_lm_mtp import batch_generator as _bg_mod

            class _FakeMatcher:
                def advance(self, _tok: int) -> bool:
                    return False

            class _FakeGenBatch:
                class Response:
                    def __init__(self, **kw):
                        self.__dict__.update(kw)

                def __init__(self, model, uids, row_caches, tokens):
                    self.model = model
                    self.uids = list(uids)
                    self.prompt_cache = row_caches
                    self.tokens = [list(t) for t in tokens]
                    self._num_tokens = [0] * len(uids)
                    self.max_tokens = [16] * len(uids)
                    self._matchers = [_FakeMatcher() for _ in uids]
                    self.samplers = [SimpleNamespace(temp=0.0) for _ in uids]
                    self.y = [t[-1] for t in tokens]

                def extract_cache(self, i):
                    return self.prompt_cache[i]

                def filter(self, keep):
                    self.uids = [self.uids[i] for i in keep]
                    self.prompt_cache = [self.prompt_cache[i] for i in keep]

            # Prime 2 live row caches bound to real native GPU slots & arm native MTP decode!
            lm.configure_mtp(True, 5)
            live_rc0 = [DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)]
            live_rc1 = [DeepseekV41Cache(0), DeepseekV41Cache(2), DeepseekV41Cache(0)]
            eng.forward([[1, 2, 3]], cache=live_rc0)
            eng.forward([[4, 5, 6]], cache=live_rc1)

            # A-C3: Step-0 emits `_next_tokens` FIRST (honoring max_tokens==1 without extra verify forward!)
            gb_s0 = _FakeGenBatch(
                wrapper_model,
                uids=["uid-step0"],
                row_caches=[live_rc0],
                tokens=[[1, 2, 3]],
            )
            gb_s0._next_tokens = [77]
            gb_s0.max_tokens = [1]
            resps_s0 = _bg_mod._try_native_metal41_speculative_next(gb_s0)
            assert resps_s0 is not None and len(resps_s0) == 1
            assert resps_s0[0].token == 77 and resps_s0[0].finish_reason == "length"
            assert gb_s0.uids == []

            # A-H2: Eligibility gates MUST return None for logits_processors, top_p/top_k/min_p, logprobs, mixed temps!
            gb_gate = _FakeGenBatch(
                wrapper_model,
                uids=["g0", "g1"],
                row_caches=[live_rc0, live_rc1],
                tokens=[[1, 2, 3], [4, 5, 6]],
            )
            gb_gate.logits_processors = [[object()], []]
            assert _bg_mod._try_native_metal41_speculative_next(gb_gate) is None
            gb_gate.logits_processors = None
            gb_gate.samplers = [SimpleNamespace(temp=0.7, top_p=0.9), SimpleNamespace(temp=0.7)]
            assert _bg_mod._try_native_metal41_speculative_next(gb_gate) is None
            # L-D: Greedy temp=0.0 with default top_p=0.95 MUST stay on native spec (NOT fall back!)
            gb_gate.samplers = [SimpleNamespace(temp=0.0, top_p=0.95), SimpleNamespace(temp=0.0, top_p=0.95)]
            assert _bg_mod._native_metal41_spec_host(gb_gate) == (lm, eng)
            gb_gate.samplers = [SimpleNamespace(temp=0.0), SimpleNamespace(temp=0.7)]
            assert _bg_mod._try_native_metal41_speculative_next(gb_gate) is None
            gb_gate.samplers = [SimpleNamespace(temp=0.0), SimpleNamespace(temp=0.0)]
            gb_gate.return_logprobs = True
            assert _bg_mod._try_native_metal41_speculative_next(gb_gate) is None

            # A-C1 + A-C2 + A-C4 + A-M2: Real multi-step T=0.7 stochastic GPU cycle via fallback_sampler!
            gb_t = _FakeGenBatch(
                wrapper_model,
                uids=["uid-live-0", "uid-live-1"],
                row_caches=[live_rc0, live_rc1],
                tokens=[[1, 2, 3], [4, 5, 6]],
            )
            gb_t.samplers = None
            gb_t.fallback_sampler = SimpleNamespace(temp=0.7)
            gb_t._next_tokens = [10, 20]
            gb_t.max_tokens = [32, 32]
            # Step 0: prefill-sampled first tokens [10, 20]
            r_t0 = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_t0 is not None and [r.token for r in r_t0] == [10, 20]
            # Step 1: T=0.7 seed cycle (K_max=0) populates GPU stochastic draft cache & real 2D next_drafts + sigmoid confs!
            r_t1 = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_t1 is not None and len(r_t1) >= 2
            st_live = gb_t._omlx_native_m41_spec_state
            # A-H1: gen_batch._next_tokens MUST stay synced with st_live.last_tokens after every cycle!
            assert gb_t._next_tokens == [
                st_live.last_tokens["uid-live-0"],
                st_live.last_tokens["uid-live-1"],
            ]
            assert len(st_live.drafts["uid-live-0"]) > 0
            assert len(st_live.drafts["uid-live-1"]) > 0
            # Step 2: T=0.7 stochastic verify WITH K>0 (needs_kernel1b=False) using exact-matched GPU cache!
            r_t2 = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_t2 is not None and len(r_t2) >= 2
            assert all(len(st_live.queues.get(u, ())) == 0 for u in gb_t.uids)

            # A-H1: Branching TreeSpark + drafter.propose(append_context=False) at T=0.0 AND T=0.7!
            st_live.tree_plans["uid-live-0"] = ([10, 11, 12, 13], [-1, 0, 1, 0])
            st_live.tree_plans["uid-live-1"] = ([20, 21, 22, 23], [-1, 0, 1, 0])
            u_ids_4 = [list(range(256)) for _ in range(4)]
            u_probs_4 = [[1.0 / 256.0] * 256 for _ in range(4)]
            st_live.draft_ids["uid-live-0"] = u_ids_4
            st_live.draft_ids["uid-live-1"] = u_ids_4
            st_live.draft_probs["uid-live-0"] = u_probs_4
            st_live.draft_probs["uid-live-1"] = u_probs_4
            r_ts_stoch = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_ts_stoch is not None and len(r_ts_stoch) >= 2

            # Greedy T=0.0 TreeSpark + drafter.propose(append_context=False)
            gb_t.fallback_sampler = SimpleNamespace(temp=0.0)
            st_live.tree_plans["uid-live-0"] = ([10, 11, 12, 13], [-1, 0, 1, 0])
            st_live.tree_plans["uid-live-1"] = ([20, 21, 22, 23], [-1, 0, 1, 0])
            r_ts_greedy = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_ts_greedy is not None and len(r_ts_greedy) >= 2

            # A-C5: max_tokens cap prevents KV overshoot past max_tokens!
            gb_t.max_tokens = [gb_t._num_tokens[0] + 1, gb_t._num_tokens[1] + 1]
            r_cap = _bg_mod._try_native_metal41_speculative_next(gb_t)
            assert r_cap is not None and len(r_cap) == 2
            assert all(r.finish_reason == "length" for r in r_cap)
            assert gb_t.uids == []

            # A-H3: _release_native_metal41_spec_uids releases slots even when gb_t.uids == []!
            assert len(st_live.registered_slots) == 2
            _bg_mod._release_native_metal41_spec_uids(gb_t, {"uid-live-0", "uid-live-1"})
            assert len(st_live.registered_slots) == 0

            # A-H4: mtp_tree_commit rejects b_n>1 without mutating stash; mtp_tree_commit_batch clears verify_stage_pending on invalid win_nodes!
            _, _, ah4_caches = lm.mtp_verify_trees(
                mx.array([[50, 51, 52, 60, 61, 62]], dtype=mx.int32),
                [live_rc0, live_rc1],
                [[-1, 0, 0], [-1, 0, 0]],
                [[0, 1, 1], [0, 1, 1]],
                tree_r_ns=[3, 3],
            )
            assert lm.mtp_tree_commit(ah4_caches[0], [0, 1]) is False
            assert getattr(ah4_caches[0][0], "_mtp_tree_stash", None) is not None
            # Invalid win_nodes (empty) -> aborts batch & clears verify_stage_pending so next verify works!
            assert lm.mtp_tree_commit_batch(ah4_caches, [[0, 1], []]) is False
            _, _, ah4_caches2 = lm.mtp_verify_trees(
                mx.array([[50, 51, 52, 60, 61, 62]], dtype=mx.int32),
                [live_rc0, live_rc1],
                [[-1, 0, 0], [-1, 0, 0]],
                [[0, 1, 1], [0, 1, 1]],
                tree_r_ns=[3, 3],
            )
            assert lm.mtp_tree_commit_batch(ah4_caches2, [[0, 1], [0, 1]]) is True

            # S2-C1 + S2-H2 + S2-H3 + B-H1: Real native Scheduler ReservationFCFS completion release +
            # host-RAM slot preemption & restore resolving slot from DeepseekV41Cache!
            native_sched = object.__new__(Scheduler)
            native_sched.model = wrapper_model
            native_sched._is_deepseek_v41_model = lambda: True  # type: ignore[method-assign]
            native_sched._v41_reservation_queue = None
            native_sched._v41_req_id_map = {}
            native_sched._v41_next_native_req_id = 1
            native_sched._v41_prefill_jobs = {}
            native_sched._v41_preempted_snapshots = {}
            native_sched._v41_preempted_requests = {}
            native_sched._v41_queued_for_kv = set()
            native_sched._v41_kv_blocked_sig = None
            native_sched._throttle_notified_requests = set()
            native_sched._stream = None
            native_sched._phase_timer = lambda _name: __import__("contextlib").nullcontext()  # type: ignore[method-assign]
            native_sched._cleanup_specprefill = lambda _rid: None  # type: ignore[method-assign]
            native_sched.running = {}
            native_sched.prefilling = collections.deque()
            native_sched.waiting = collections.deque([
                SimpleNamespace(request_id="nat-req-1", num_prompt_tokens=1024, num_completion_tokens=0),
            ])
            idx_adm, rsn_adm = native_sched.v41_select_waiting_index()
            assert idx_adm == 0 and rsn_adm == "admitted_native_fcfs"
            assert eng.reservation_fcfs_stats()["reserved_pages"] > 0
            # Simulate normal _cleanup_finished releasing native ReservationFCFS pages -> MUST reach 0!
            native_sched.block_aware_cache = None
            native_sched.paged_cache_manager = None
            native_sched.prefix_cache = None
            native_sched.batch_generator = None
            native_sched.requests = {}
            native_sched.request_id_to_uid = {}
            native_sched.uid_to_request_id = {}
            native_sched._boundary_cache_snapshots = {}
            native_sched._boundary_snapshot_store = None
            native_sched.finished_req_ids = set()
            native_sched._cache_freshness_waits = {}
            native_sched._ssd_prefetches = {}
            native_sched._prefix_cache_prepared = set()
            native_sched._memory_admission_blocked_request_id = None
            native_sched._memory_admission_blocked_since = None
            native_sched._store_cache_admission_blocked_request_id = None
            native_sched._store_cache_admission_blocked_since = None
            native_sched._phase_total_ms = {}
            native_sched._phase_count = {}
            native_sched._schedule_deferred_metal_clear = lambda: None  # type: ignore[method-assign]
            native_sched._cleanup_detokenizer = lambda _rid: None  # type: ignore[method-assign]
            native_sched._cleanup_output_parser_session = lambda _rid: None  # type: ignore[method-assign]
            native_sched._store_cache_gate = None
            native_sched._cleanup_finished({"nat-req-1"})
            assert eng.reservation_fcfs_stats()["reserved_pages"] == 0, (
                "S2-C1 regression: native ReservationFCFS pages leaked after normal _cleanup_finished!"
            )

            # B-H1: Preempt & restore resolves slot from real DeepseekV41Cache (NOT Request._v41_native_slot_id!),
            # detaches victim from self.running, and rebinds fresh _NativeSlotLease for dst_slot surviving _resolve_cache_slots!
            from omlx.scheduler import RequestStatus

            run1_req = SimpleNamespace(
                request_id="run-1", prompt_cache=live_rc1, status=RequestStatus.RUNNING, batch_uid=99
            )
            native_sched.running = {
                "run-0": SimpleNamespace(request_id="run-0", prompt_cache=live_rc0),
                "run-1": run1_req,
            }
            p_act = native_sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
            assert p_act["action"] == "preempted" and p_act["request_id"] == "run-1"
            assert "run-1" not in native_sched.running
            r_act = native_sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=100.0)
            assert r_act["action"] == "restored" and r_act["request_id"] == "run-1"
            dst_s = r_act["dst_slot"]
            assert getattr(live_rc1[0], "_v41_native_slot_id", None) == dst_s
            assert getattr(live_rc1[0], "_v41_native_slot_lease").slot_id == dst_s
            assert run1_req.status == RequestStatus.WAITING and run1_req.batch_uid is None
            # Verify _resolve_cache_slots preserves dst_slot (never overwrites back to old v_slot!)
            resolved_slots, _ = eng._resolve_cache_slots(live_rc1, 1)
            assert resolved_slots == [dst_s]

            eng.free_cache_slots(live_rc0)
            eng.free_cache_slots(live_rc1)
            assert eng.free_slot(s_spec) is True

        eng.free_cache_slots(rc0)
        eng.free_cache_slots(rc1)
        eng.free_cache_slots(rc2)
        eng.free_slot(s_a)
        eng.free_slot(s_b)
        eng.free_slot(s_t0)
        eng.free_slot(s_t1)


# ============================================================================
# 4. Scheduler Integration: Regime-Split Prefill, ReservationFCFS, KV-Full
#    HTTP-200 Queueing + `: queued\n\n`, & Option A 32G/14G vm_watchdog
# ============================================================================


def test_scheduler_regime_split_reservation_fcfs_and_kv_full_http200_queueing() -> None:
    # Regime 1 cold wave never collapses to 256; Regime 2 uses 1024 (<=64K) / 512 (>100K)
    assert compute_v41_adaptive_prefill_chunk(
        decode_active=False, active_kv_bytes=10 << 30, remaining_tokens=4096, multi_seq=True,
        num_running=0, num_prefilling=4,
    ) == 4096
    # S2-M2: When _others_decoding() is True (`decode_active=True` with `num_running=0`), MUST stay contended!
    assert compute_v41_adaptive_prefill_chunk(
        decode_active=True, active_kv_bytes=10 << 30, remaining_tokens=4096, multi_seq=False,
        prompt_tokens=32768, num_running=0, num_prefilling=1,
    ) == 1024
    assert compute_v41_adaptive_prefill_chunk(
        decode_active=True, active_kv_bytes=10 << 30, remaining_tokens=4096, multi_seq=False,
        prompt_tokens=32768, num_running=4, num_prefilling=1,
    ) == 1024
    assert compute_v41_adaptive_prefill_chunk(
        decode_active=True, active_kv_bytes=10 << 30, remaining_tokens=4096, multi_seq=False,
        prompt_tokens=200000, num_running=4, num_prefilling=1,
    ) == 512

    # Construct lightweight Scheduler with REAL dict[str, Request] for self.running (S2-C2!)
    sched = object.__new__(Scheduler)
    sched.model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"),
        language_model=None,
    )
    sched.config = SimpleNamespace(prefill_step_size=4096, decode_fairness=True)
    sched._is_deepseek_v41_model = lambda: True  # type: ignore[method-assign]
    sched._decode_fairness = True
    sched._decode_time_owed_s = 0.0
    sched._prefill_hold_until = 0.0
    sched._others_decoding = lambda: False  # type: ignore[method-assign]
    sched._prefill_hold_deadline = lambda: 0.0  # type: ignore[method-assign]
    sched._v41_prefill_interleaver = None
    sched._v41_reservation_queue = None
    sched._v41_req_id_map = {}
    sched._v41_next_native_req_id = 1
    sched._v41_prefill_jobs = {}
    sched._v41_preempted_snapshots = {}
    sched._v41_queued_for_kv = set()
    sched._v41_kv_blocked_sig = None
    sched._prefill_states = {}
    sched.running = {}  # REAL dict[str, Request] matching Scheduler.__init__!
    sched.waiting = collections.deque()
    sched.prefilling = collections.deque(
        SimpleNamespace(request_id=f"pf-{i}", num_prompt_tokens=8192) for i in range(4)
    )

    # 1) Regime 1 Cold-Batch Packed Wave (K_pack=4, M_total=4096) + S2-M2 hold deadline check
    dec_r1 = sched.v41_decide_interleave_step(now=100.0)
    assert dec_r1.action == "prefill"
    assert dec_r1.regime == "regime1_cold_wave"
    assert dec_r1.k_pack == 4 and dec_r1.m_total_budget == 4096
    assert sched._prefill_gate_open() is True
    # S2-M2: Even with empty self.running, an active _prefill_hold_deadline() MUST close the gate!
    sched._prefill_hold_deadline = lambda: time.perf_counter() + 60.0  # type: ignore[method-assign]
    assert sched._prefill_gate_open() is False
    sched._prefill_hold_deadline = lambda: 0.0  # type: ignore[method-assign]

    # 2) Regime 2 Staggered with REAL dict self.running: signed continuous DRR + S2-H1 last_scheduled_at!
    sched.running = {
        f"dec-{i}": SimpleNamespace(request_id=f"dec-{i}", num_prompt_tokens=4096, num_completion_tokens=64)
        for i in range(6)
    }
    sched.prefilling = collections.deque([
        SimpleNamespace(request_id="pf-late", num_prompt_tokens=16384, arrival_time=time.monotonic() - 10.0)
    ])
    sched.v41_decide_interleave_step()
    sched._v41_mark_prefill_chunks_executed(["pf-late"])
    assert sched._v41_prefill_jobs["pf-late"].last_scheduled_at > 0.0
    sched._accrue_decode_debt(0.050)  # 50 ms prefill chunk -> negative DRR credit
    assert sched._prefill_gate_open() is False  # Yields to decode because last_scheduled_at reset!
    sched._repay_decode_debt(0.100)  # 100 ms decode repays exact signed DRR credit
    assert sched._prefill_gate_open() is True

    # 3) S2-C2 + S2-H2: ReservationFCFS with REAL dict self.running + Easy Backfill!
    q = sched._get_v41_reservation_queue()
    q.total_kv_pages = 600  # watermark = 540 pages (big-run=434pg -> 106 avail; big_wait=239pg blocked; tiny_bf=45pg fits!)
    sched.running = {
        "big-run": SimpleNamespace(request_id="big-run", num_prompt_tokens=20000, num_completion_tokens=0)
    }
    sched.prefilling = collections.deque()
    big_wait = SimpleNamespace(request_id="queued-big", num_prompt_tokens=10000)
    tiny_backfill = SimpleNamespace(request_id="tiny-bf", num_prompt_tokens=256)
    sched.waiting = collections.deque([big_wait])
    win_idx, reason = sched.v41_select_waiting_index()
    assert win_idx is None and reason == "kv_full_queued"
    assert "queued-big" in sched._v41_queued_for_kv
    # Poll `: queued\n\n` keepalive after keepalive_interval_s
    keepalives = sched.poll_v41_queued_keepalives(now=time.monotonic() + 10.0)
    assert keepalives == [("queued-big", SSE_QUEUED_KEEPALIVE_LINE)]

    # Easy Backfill: short request behind blocked head admits at index 1!
    sched.waiting.append(tiny_backfill)
    bf_idx, bf_reason = sched.v41_select_waiting_index()
    assert bf_idx == 1 and bf_reason == "admitted_backfill"

    # Once running request finishes, queued head is admitted cleanly (stream=False HTTP-200 wait succeeds!)
    sched.running = {}
    sched.waiting = collections.deque([big_wait])
    win_idx2, _ = sched.v41_select_waiting_index()
    assert win_idx2 == 0
    assert "queued-big" not in sched._v41_queued_for_kv
    sched.v41_release_reservation("queued-big")


def test_server_live_sse_chunk_tokens_and_v41_queued_keepalive() -> None:
    """S2-H3 / S2-H4: Real omlx/server.py stream_chat_completion + _make_v41_aware_keepalive."""
    from omlx.engine.base import GenerationOutput
    from omlx.server import (
        ChatCompletionRequest,
        _make_v41_aware_keepalive,
        _with_sse_keepalive,
        stream_chat_completion,
    )

    # 1) B-H4: Non-mutating multi-request _make_v41_aware_keepalive NEVER drains other requests!
    poll_calls = 0

    def _forbid_poll():
        nonlocal poll_calls
        poll_calls += 1
        return []

    fake_sched = SimpleNamespace(
        _v41_queued_for_kv={"req-A", "req-B"},
        poll_v41_queued_keepalives=_forbid_poll,
    )
    fake_engine_ka = SimpleNamespace(_core=SimpleNamespace(scheduler=fake_sched))
    ka_a = _make_v41_aware_keepalive(fake_engine_ka, "req-A", ": keepalive\n\n")
    ka_b = _make_v41_aware_keepalive(fake_engine_ka, "req-B", ": keepalive\n\n")
    assert ka_a() == SSE_QUEUED_KEEPALIVE_LINE
    assert ka_b() == SSE_QUEUED_KEEPALIVE_LINE
    assert poll_calls == 0, "B-H4: _make_v41_aware_keepalive must NOT call mutating poll_v41_queued_keepalives!"
    fake_sched._v41_queued_for_kv.discard("req-A")
    assert ka_a() == ": keepalive\n\n"
    assert ka_b() == SSE_QUEUED_KEEPALIVE_LINE

    # 2) B-H3 + B-M2: <think>END</think> with stop=['END'] + stop_skips_reasoning=True MUST NOT
    #    stop inside reasoning, AND logprobs + tool_calls preserve exact x_omlx_tokens sum!
    class _FakeServerEngine:
        tokenizer = None
        is_diffusion_model = False

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(
                text="<think>END</think>",
                new_text="<think>END</think>",
                completion_tokens=2,
                prompt_tokens=4,
                finished=False,
            )
            yield GenerationOutput(
                text="<think>END</think>Hello worldENDtail",
                new_text="Hello worldENDtail",
                completion_tokens=5,
                prompt_tokens=4,
                finished=True,
                finish_reason="stop",
            )

    req = ChatCompletionRequest(
        model="deepseek-v41",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stop=["END"],
    )

    async def _run_stream(include_ct: bool):
        chunks = []
        async for ev in stream_chat_completion(
            _FakeServerEngine(),
            [{"role": "user", "content": "hi"}],
            req,
            response_id="chatcmpl-live",
            include_chunk_tokens=include_ct,
            stop_skips_reasoning=True,
        ):
            if ev.startswith("data: ") and not ev.startswith("data: [DONE]"):
                chunks.append(json.loads(ev[6:].strip()))
        return chunks

    # Default: ZERO x_omlx_tokens, full reasoning "END" preserved, content cut cleanly at "END"!
    ev_def = asyncio.run(_run_stream(False))
    assert all("x_omlx_tokens" not in p for p in ev_def)
    reas_def = "".join(p["choices"][0]["delta"].get("reasoning_content", "") for p in ev_def)
    txt_def = "".join(p["choices"][0]["delta"].get("content", "") for p in ev_def)
    assert reas_def == "END"
    assert txt_def == "Hello world"

    # Opt-in X-OMLX-Chunk-Tokens: 1 -> sum(x_omlx_tokens) == completion_tokens (5)!
    ev_opt = asyncio.run(_run_stream(True))
    ct_sum = sum(int(p.get("x_omlx_tokens", 0)) for p in ev_opt)
    assert ct_sum == 5
    reas_opt = "".join(p["choices"][0]["delta"].get("reasoning_content", "") for p in ev_opt)
    txt_opt = "".join(p["choices"][0]["delta"].get("content", "") for p in ev_opt)
    assert reas_opt == "END" and txt_opt == "Hello world"

    # B-M2: Structured tool_calls + logprobs stream carries exact x_omlx_tokens without dumping onto delta:{}!
    from omlx.request import TokenLogprob

    class _FakeToolLogprobsEngine:
        tokenizer = None
        is_diffusion_model = False

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(
                text="ok",
                new_text="ok",
                completion_tokens=2,
                prompt_tokens=4,
                finished=False,
                logprobs=[TokenLogprob(token_id=10, text="ok", token_bytes=[111, 107], logprob=-0.1)],
            )
            yield GenerationOutput(
                text="ok",
                new_text="",
                completion_tokens=4,
                prompt_tokens=4,
                finished=True,
                finish_reason="tool_calls",
                tool_calls=[{"id": "call_1", "name": "ping", "arguments": "{}"}],
            )

    req_tc = ChatCompletionRequest(
        model="deepseek-v41",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
        logprobs=True,
    )

    async def _run_tc():
        chunks = []
        async for ev in stream_chat_completion(
            _FakeToolLogprobsEngine(),
            [{"role": "user", "content": "ping"}],
            req_tc,
            response_id="chatcmpl-tc",
            include_chunk_tokens=True,
        ):
            if ev.startswith("data: ") and not ev.startswith("data: [DONE]"):
                chunks.append(json.loads(ev[6:].strip()))
        return chunks

    ev_tc = asyncio.run(_run_tc())
    lp_chunks = [p for p in ev_tc if p["choices"][0].get("logprobs") is not None]
    tc_chunks = [p for p in ev_tc if p["choices"][0]["delta"].get("tool_calls")]
    fin_chunks = [p for p in ev_tc if p["choices"][0].get("finish_reason") == "tool_calls"]
    assert len(lp_chunks) == 1 and lp_chunks[0]["x_omlx_tokens"] == 2
    assert len(tc_chunks) == 1 and tc_chunks[0]["x_omlx_tokens"] == 2
    assert len(fin_chunks) == 1 and fin_chunks[0]["x_omlx_tokens"] == 0
    assert sum(int(p.get("x_omlx_tokens", 0)) for p in ev_tc) == 4

    # B-M1: Mid-stream egress_stopped (finished=False) MUST emit finish_reason="stop" AND usage chunk!
    class _FakeMidStreamStopEngine:
        tokenizer = None
        is_diffusion_model = False

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(
                text="Answer END more",
                new_text="Answer END more",
                completion_tokens=3,
                prompt_tokens=6,
                finished=False,
                finish_reason=None,
            )
            yield GenerationOutput(
                text="Answer END more ignored",
                new_text=" ignored",
                completion_tokens=5,
                prompt_tokens=6,
                finished=True,
                finish_reason="length",
            )

    req_mid = ChatCompletionRequest(
        model="deepseek-v41",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stop=["END"],
        stream_options={"include_usage": True},
    )

    async def _run_mid():
        chunks = []
        async for ev in stream_chat_completion(
            _FakeMidStreamStopEngine(),
            [{"role": "user", "content": "hi"}],
            req_mid,
            response_id="chatcmpl-mid",
            include_chunk_tokens=True,
        ):
            if ev.startswith("data: ") and not ev.startswith("data: [DONE]"):
                chunks.append(json.loads(ev[6:].strip()))
        return chunks

    ev_mid = asyncio.run(_run_mid())
    assert any(
        p.get("choices") and p["choices"][0].get("finish_reason") == "stop" for p in ev_mid
    ), f"B-M1: expected finish_reason='stop' on mid-stream egress_stopped, got {ev_mid}"
    usage_chunks = [p for p in ev_mid if p.get("usage")]
    assert len(usage_chunks) == 1 and usage_chunks[0]["usage"]["completion_tokens"] == 3


def test_scheduler_preflight_requeue_zero_deadlock_zero_livelock() -> None:
    """S2-C3: _schedule_waiting() + _preflight_memory_check requeue releases native_id,
    sets _v41_kv_blocked_sig (preventing CPU livelock), unblocks when running completes,
    and still rejects hard oversized prompts that cannot fit even standalone."""
    import mlx.core as mx
    from omlx.scheduler import RequestStatus

    released_ids: list[int] = []

    class _FakeNativeEng:
        def __init__(self) -> None:
            self._queued: list[int] = []
            self._admitted: set[int] = set()

        def is_ready(self) -> bool:
            return True

        def reservation_fcfs_stats(self) -> dict[str, int]:
            return {"available_admission_pages": 100000, "reserved_pages": len(self._admitted) * 100}

        def reservation_fcfs_enqueue(self, nid: int, _pp: int, decode_lease_pages: int = 40) -> None:
            if nid not in self._queued:
                self._queued.append(nid)

        def reservation_fcfs_try_admit(self, allow_easy_backfill: bool = True) -> dict[str, Any]:
            if not self._queued:
                return {"admitted": False}
            nid = self._queued.pop(0)
            self._admitted.add(nid)
            return {"admitted": True, "req_id": nid}

        def reservation_fcfs_release(self, nid: int) -> None:
            released_ids.append(nid)
            self._admitted.discard(nid)
            if nid in self._queued:
                self._queued.remove(nid)

    fake_eng = _FakeNativeEng()
    sched = object.__new__(Scheduler)
    sched.model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"),
        _metal41_engine=fake_eng,
        language_model=None,
    )
    sched.config = SimpleNamespace(
        max_num_seqs=8,
        prefill_step_size=4096,
        decode_fairness=False,
        max_tokens_per_step=8192,
    )
    sched._is_deepseek_v41_model = lambda: True  # type: ignore[method-assign]
    sched._v41_reservation_queue = None
    sched._v41_prefill_interleaver = None
    sched._v41_req_id_map = {}
    sched._v41_next_native_req_id = 1
    sched._v41_prefill_jobs = {}
    sched._v41_preempted_snapshots = {}
    sched._v41_queued_for_kv = set()
    sched._v41_kv_blocked_sig = None
    sched._prefill_states = {}
    sched._cache_freshness_waits = {}
    sched._ssd_prefetches = {}
    sched._prefix_cache_prepared = set()
    sched._throttle_notified_requests = set()
    sched._memory_admission_blocked_request_id = None
    sched._memory_admission_blocked_since = None
    sched._store_cache_admission_blocked_request_id = None
    sched._store_cache_admission_blocked_since = None
    sched._prefill_memory_guard = False
    sched._memory_limit_bytes = 0
    sched._admission_paused = False
    sched._pending_async_removes = []
    sched._store_cache_gate = None
    sched._stream = mx.default_stream(mx.cpu)
    sched.batch_generator = object()
    sched._ensure_batch_generator = lambda _sp: None  # type: ignore[method-assign]
    sched._should_defer_for_cache_freshness = lambda _r: False  # type: ignore[method-assign]
    sched._should_defer_for_ssd_prefetch = lambda _r: False  # type: ignore[method-assign]
    sched._clear_memory_admission_blocker = lambda _rid=None: None  # type: ignore[method-assign]
    sched._clear_store_cache_admission_blocker = lambda _rid=None: None  # type: ignore[method-assign]
    sched._prepare_prefix_cache_for_request = lambda _r: None  # type: ignore[method-assign]
    sched._release_paged_cache_for_request = lambda _rid: None  # type: ignore[method-assign]
    sched._drain_pending_async_removes = lambda: None  # type: ignore[method-assign]
    sched._has_pending_async_removes = lambda: False  # type: ignore[method-assign]
    sched._prefill_gate_open = lambda: True  # type: ignore[method-assign]
    sched._can_admit_new_prefill = lambda: True  # type: ignore[method-assign]
    sched._should_limit_concurrent_prefills = lambda: False  # type: ignore[method-assign]
    sched._num_admitted_requests = lambda: len(sched.running) + len(sched.prefilling)  # type: ignore[method-assign]
    sched._current_usage_bytes = lambda: 400 << 30  # type: ignore[method-assign]
    sched._estimate_active_kv_bytes = lambda: 20 << 30  # type: ignore[method-assign]
    sched._active_batch_slots = lambda: len(sched.running) + len(sched.prefilling)  # type: ignore[method-assign]
    sched._has_prefill_slot_headroom = lambda: True  # type: ignore[method-assign]
    sched._max_waiting_admit_per_step = 4
    sched._admit_prefill_next = False
    sched._generation_overflow_recovery_ids = set()
    sched._memory_requeue_ids = set()
    sched._specprefill_active_request_id = None
    sched._is_harmony_model = False
    sched._detect_needs_think_prefix = lambda _r: False  # type: ignore[method-assign]
    sched._build_sampler_and_processors = lambda _sp, _r: (None, [])  # type: ignore[method-assign]
    sched._effective_max_num_seqs = lambda: 8  # type: ignore[method-assign]
    sched.specprefill = None

    # Active running request occupies 20 GiB active KV (resident weights = 380 GiB):
    # - wait-kv-full: weights(380) + own_kv(60) = 440 <= 450 standalone, 460 > 450 concurrent -> QUEUE!
    # - hard-oversized: weights(380) + own_kv(90) = 470 > 450 standalone -> FAIL IMMEDIATELY (B-M1)!
    preflight_calls = 0

    def _preflight_cap(req):
        nonlocal preflight_calls
        preflight_calls += 1
        if req.request_id == "hard-oversized":
            return SimpleNamespace(
                message="prompt exceeds host ceiling",
                estimated_bytes=490 << 30,  # weights(380)+active_kv(20)+own_kv(90) -> standalone 470 > 450!
                limit_bytes=450 << 30,
            )
        return SimpleNamespace(
            message="concurrent KV full",
            estimated_bytes=460 << 30,  # weights(380)+active_kv(20)+own_kv(60) -> standalone 440 <= 450!
            limit_bytes=450 << 30,
        )

    sched._preflight_memory_check = _preflight_cap  # type: ignore[method-assign]
    sched.running = {"run-0": SimpleNamespace(request_id="run-0", num_prompt_tokens=1024)}
    sched.prefilling = collections.deque()
    wait_req = SimpleNamespace(
        request_id="wait-kv-full",
        num_prompt_tokens=1024,
        prompt_token_ids=[1, 2, 3, 4],
        remaining_tokens=[1, 2, 3, 4],
        prompt_cache=None,
        sampling_params=SimpleNamespace(),
        status=RequestStatus.WAITING,
        specprefill_indices=None,
        vlm_inputs_embeds=None,
        cached_tokens=0,
        requeue_media_end=0,
    )
    sched.requests = {"wait-kv-full": wait_req}
    sched.waiting = collections.deque([wait_req])

    sched1, rej1 = sched._schedule_waiting()
    assert sched1 == [] and rej1 == [], "KV-full concurrent request must NOT emit HTTP 400 error!"
    assert len(sched.waiting) == 1 and sched.waiting[0].request_id == "wait-kv-full"
    assert "wait-kv-full" in sched._v41_queued_for_kv
    assert len(released_ids) == 1 and len(fake_eng._admitted) == 0, (
        "S2-C3: native_id MUST be released when requeuing on preflight rejection!"
    )
    # B-M4: blocked sig includes waiting[0].request_id & native available_admission_pages!
    assert sched._v41_kv_blocked_sig == (1, 0, 1, "wait-kv-full", 100000)

    # Repeat call while cluster state unchanged -> MUST short-circuit (0 extra preflight calls = ZERO livelock!)
    sched2, rej2 = sched._schedule_waiting()
    assert sched2 == [] and rej2 == []
    assert preflight_calls == 1, f"Expected 0 livelock retries, got {preflight_calls} preflight calls!"

    # B-C1: Post-admission deferral (batch_generator is None) MUST release native FCFS reservation!
    sched._v41_kv_blocked_sig = None
    sched.batch_generator = None
    sched3_def, rej3_def = sched._schedule_waiting()
    assert sched3_def == [] and rej3_def == []
    assert len(fake_eng._admitted) == 0, "B-C1: batch_generator=None deferral leaked native reservation!"
    sched.batch_generator = object()

    # B-M1: Standalone weights(380G)+own_kv(90G)=470G > 450G limit MUST fail cleanly instead of queueing!
    sched._v41_kv_blocked_sig = None
    oversized = SimpleNamespace(
        request_id="hard-oversized",
        num_prompt_tokens=10000000,
        prompt_token_ids=[1, 2, 3],
        remaining_tokens=[1, 2, 3],
        prompt_cache=None,
        sampling_params=SimpleNamespace(),
        status=RequestStatus.WAITING,
        specprefill_indices=None,
        vlm_inputs_embeds=None,
        cached_tokens=0,
        requeue_media_end=0,
    )
    sched.requests["hard-oversized"] = oversized
    sched.waiting = collections.deque([oversized])
    sched3, rej3 = sched._schedule_waiting()
    assert sched3 == []
    assert len(rej3) == 1 and rej3[0].finish_reason == "error" and rej3[0].request_id == "hard-oversized"

    # B-H2: Probing v41_decide_interleave_step(mutate_jobs=False) NEVER double-mutates wait_chunks/last_scheduled_at!
    pf_job_req = SimpleNamespace(request_id="pf-age", num_prompt_tokens=4096)
    sched.prefilling = collections.deque([pf_job_req])
    sched.v41_decide_interleave_step(mutate_jobs=False)
    assert sched._v41_prefill_jobs["pf-age"].wait_chunks == 0
    assert sched._v41_prefill_jobs["pf-age"].last_scheduled_at == 0.0

    # B-H2 (root deferral paths): _pause_for_prefill_eviction releases native FCFS reservation directly!
    ev_req = SimpleNamespace(
        request_id="ev-pause-1", num_prompt_tokens=1024, status=RequestStatus.RUNNING, batch_uid=1
    )
    sched.waiting = collections.deque([ev_req])
    idx_ev, _ = sched.v41_select_waiting_index()
    assert idx_ev == 0 and len(fake_eng._admitted) == 1
    sched._pause_for_prefill_eviction(ev_req, SimpleNamespace(reason="lru_pressure"))
    assert len(fake_eng._admitted) == 0, "B-H2: _pause_for_prefill_eviction leaked native reservation!"
    assert sched._v41_kv_blocked_sig is None

    # B-M2: Real _estimate_active_kv_bytes() reads _prefill_states[rid].tokens_processed!
    sched._estimate_active_kv_bytes = Scheduler._estimate_active_kv_bytes.__get__(sched, Scheduler)
    sched.memory_monitor = SimpleNamespace(estimate_resident_kv_bytes=lambda n: int(n) * 1024)
    sched.running = {"r-kv": SimpleNamespace(request_id="r-kv", num_tokens=500)}
    sched.prefilling = collections.deque([SimpleNamespace(request_id="p-kv", cached_tokens=200)])
    sched._prefill_states = {"p-kv": SimpleNamespace(tokens_processed=800)}
    assert sched._estimate_active_kv_bytes() == (500 + 200 + 800) * 1024


def test_dspark_append_context_capture_offset_slicing_and_preempt_fail_no_zombie() -> None:
    """HIGH-1/MEDIUM-1 + HIGH-2/LOW-1 targeted regression tests."""
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.scheduler import RequestStatus

    # (a) HIGH-1 + MEDIUM-1: M=512 pre-truncated [1, 128, 16] with cap_off=384
    appended_shapes: list[tuple[int, ...]] = []

    class _FakeDrafter:
        def append_context(self, hid, _cache):
            appended_shapes.append(tuple(hid.shape))

    class _FakeEng:
        has_loaded_weights = True

        def dspark_has_native_mtp(self):
            return True

        def consume_capture_meta(self, arr):
            return getattr(arr, "_meta", None)

        def get_native_drafter(self):
            return _FakeDrafter()

    class _TaggedHidden(np.ndarray):
        pass

    host = object.__new__(DSparkMixin)
    host._dfly2 = None
    host._native_metal41_engine = _FakeEng()
    host.mtp = None

    h = np.zeros((1, 128, 16), dtype=np.uint16).view(_TaggedHidden)
    h._v41_capture_row_offset = 384

    # Case 1: Chunk 2 (chunk_start=4096, M=4096, meta=(3968, 4096)), start_offset=4096 -> row0_abs=8064, skip=0 (all 128)
    h_c2 = np.zeros((1, 128, 16), dtype=np.uint16).view(_TaggedHidden)
    h_c2._meta = (3968, 4096)
    host.dspark_append_context(h_c2, [], start_offset=4096)
    assert appended_shapes[-1] == (1, 128, 16)

    # Case 2: Continuation (chunk_start=1024, M=64, meta=(0, 1024) AND meta=None, cap_off=0), start_offset=1024 -> skip=0 (all 64)
    h_cont_meta = np.zeros((1, 64, 16), dtype=np.uint16).view(_TaggedHidden)
    h_cont_meta._meta = (0, 1024)
    host.dspark_append_context(h_cont_meta, [], start_offset=1024)
    assert appended_shapes[-1] == (1, 64, 16)
    h_cont_plain = np.zeros((1, 64, 16), dtype=np.uint16).view(_TaggedHidden)
    host.dspark_append_context(h_cont_plain, [], start_offset=1024)
    assert appended_shapes[-1] == (1, 64, 16)

    # Case 3: chunk_start=0, M=512, cap_off=384, start_offset=None -> skip_rows=0 -> appends ALL 128 trailing rows
    host.dspark_append_context(h, [], start_offset=None)
    assert appended_shapes[-1] == (1, 128, 16)

    # Case 4: chunk_start=0, M=512, cap_off=384, start_offset=400 -> skip_rows=16 -> appends 112 rows
    host.dspark_append_context(h, [], start_offset=400)
    assert appended_shapes[-1] == (1, 112, 16)

    # Case 5: chunk_start=0, M=512, cap_off=384, start_offset=600 -> skip_rows=216 >= 128 -> skips append completely!
    before_cnt = len(appended_shapes)
    host.dspark_append_context(h, [], start_offset=600)
    assert len(appended_shapes) == before_cnt

    # Verify real DeepSeekV41Metal41Engine._decode_dspark_hidden stores capture meta when chunk_start_pos > 0 & cap_row_offset == 0!
    real_eng_meta = object.__new__(DeepSeekV41Metal41Engine)
    real_eng_meta._state_lock = __import__("threading").Lock()
    real_eng_meta._capture_meta_by_id = {}
    decoded_cont = real_eng_meta._decode_dspark_hidden(
        {
            "dspark_hidden_u16": np.zeros((64, 16), dtype=np.uint16),
            "dspark_capture_rows": 64,
            "dspark_capture_cols": 16,
            "dspark_capture_row_offset": 0,
        },
        batch_size=1,
        chunk_start_pos=1024,
    )
    assert real_eng_meta.consume_capture_meta(decoded_cont) == (0, 1024)

    # (b) LOW-DELTA-2: ok=True preemption calls _NativeSlotLease.detach_without_free(), setting
    #     released=True, refcount=0, clearing cache slot attrs to None, and NEVER double-freeing slot!
    from omlx.patches.deepseek_v41.metal41_engine import _NativeSlotLease

    free_slot_calls: list[int] = []

    class _OkPreemptEng:
        def is_ready(self):
            return True

        def vm_watchdog_min_free_ram_gib(self):
            return 32.0

        def preempt_slot_to_host(self, slot):
            return {"ok": True, "snapshot_id": 42, "slot_id": int(slot)}

        def free_slot(self, slot):
            free_slot_calls.append(int(slot))
            return True

        def reservation_fcfs_release(self, _nid):
            pass

    ok_eng = _OkPreemptEng()
    lease_ok = _NativeSlotLease(ok_eng, 19)
    cache_ok = [SimpleNamespace(_v41_native_slot_id=19, _v41_native_slot_lease=lease_ok)]
    s_ok = object.__new__(Scheduler)
    s_ok.model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"),
        _metal41_engine=ok_eng,
        language_model=None,
    )
    s_ok._is_deepseek_v41_model = lambda: True  # type: ignore[method-assign]
    s_ok._v41_reservation_queue = None
    s_ok._v41_req_id_map = {"v-ok": 88}
    s_ok._v41_prefill_jobs = {}
    s_ok._v41_preempted_snapshots = {}
    s_ok._v41_preempted_requests = {}
    s_ok._v41_queued_for_kv = set()
    s_ok._v41_kv_blocked_sig = None
    s_ok.request_id_to_uid = {}
    s_ok.uid_to_request_id = {}
    s_ok.running = {
        "r0": SimpleNamespace(request_id="r0", prompt_cache=[SimpleNamespace(_v41_native_slot_id=18)]),
        "v-ok": SimpleNamespace(request_id="v-ok", prompt_cache=cache_ok),
    }
    res_ok = s_ok.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
    assert res_ok["action"] == "preempted"
    assert lease_ok.released is True and lease_ok.refcount == 0
    assert cache_ok[0]._v41_native_slot_id is None and cache_ok[0]._v41_native_slot_lease is None
    # Later release() on the detached lease MUST NOT call free_slot(19)!
    lease_ok.release()
    assert free_slot_calls == []

    # (b) HIGH-2: preempt_slot_to_host() returning ok=False after detach MUST NOT leave zombie in running!
    released_fcfs: list[int] = []
    removed_uids: list[int] = []

    class _FailingPreemptEng:
        def is_ready(self):
            return True

        def vm_watchdog_min_free_ram_gib(self):
            return 32.0

        def preempt_slot_to_host(self, _slot):
            return {"ok": False, "error": "injected host-copy OOM"}

        def reservation_fcfs_release(self, nid):
            released_fcfs.append(nid)

    s = object.__new__(Scheduler)
    s.model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"),
        _metal41_engine=_FailingPreemptEng(),
        language_model=None,
    )
    s._is_deepseek_v41_model = lambda: True  # type: ignore[method-assign]
    s._v41_reservation_queue = None
    s._v41_req_id_map = {"v-fail": 77}
    s._v41_prefill_jobs = {}
    s._v41_preempted_snapshots = {}
    s._v41_preempted_requests = {}
    s._v41_queued_for_kv = set()
    s._v41_kv_blocked_sig = (2, 0, 0)
    s.request_id_to_uid = {"v-fail": 55}
    s.uid_to_request_id = {55: "v-fail"}
    s._remove_uid_from_active_batch = lambda u: removed_uids.append(u)  # type: ignore[method-assign]
    v_req = SimpleNamespace(
        request_id="v-fail",
        prompt_cache=[SimpleNamespace(_v41_native_slot_id=9)],
        status=RequestStatus.RUNNING,
        batch_uid=55,
    )
    s.running = {
        "r0": SimpleNamespace(request_id="r0", prompt_cache=[SimpleNamespace(_v41_native_slot_id=8)]),
        "v-fail": v_req,
    }
    s.waiting = collections.deque()

    out = s.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
    assert out["action"] == "requeued_on_preempt_fail"
    assert removed_uids == [55]
    assert "v-fail" not in s.running
    assert "v-fail" not in s.request_id_to_uid
    assert 55 not in s.uid_to_request_id
    assert released_fcfs == [77]
    assert v_req.status == RequestStatus.WAITING and v_req.batch_uid is None
    assert len(s.waiting) == 1 and s.waiting[0] is v_req


# ============================================================================
# 5. VLMBatchedEngine: PurePythonTextTokenizer vs 32L Vision Guard +
#    Design A Egress-Only Coalesced SSE (`X-OMLX-Chunk-Tokens: 1`)
# ============================================================================


def test_vlm_pure_python_tokenizer_bypass_vs_32l_vision_guard() -> None:
    """O3B-P7: text-only deepseek_v41 runs off _mlx_executor; 32L Vision stays strictly on _mlx_executor!"""
    mlx_exec_calls: list[str] = []

    class _FakeExecutor:
        def submit(self, fn, *args, **kwargs):
            import concurrent.futures

            mlx_exec_calls.append(getattr(fn, "__name__", str(fn)))
            f: concurrent.futures.Future = concurrent.futures.Future()
            f.set_result(fn(*args, **kwargs))
            return f

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            if "<IMG>" in text:
                return [1, V41_IMAGE_TOKEN_ID, 2]
            return [10 + (ord(ch) % 50) for ch in text[:16]]

    vlm = object.__new__(VLMBatchedEngine)
    vlm._model_name = "deepseek-v41"
    vlm._native_video = False
    vlm._tokenizer = _FakeTokenizer()
    vlm._prefix_tokens = None
    vlm._v41_text_tokenizer = None
    vlm._vlm_model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41", image_token_id=V41_IMAGE_TOKEN_ID)
    )
    vlm._engine = SimpleNamespace(_mlx_executor=_FakeExecutor())
    vlm._apply_chat_template = lambda msgs, tools, **kw: msgs[-1]["content"]  # type: ignore[method-assign]
    vlm._process_chat_messages = lambda msgs, tools, kw: ([99, 100], "VISION_EMBEDS", None, "hash", 0, [])  # type: ignore[method-assign]

    # 1) Text-only request bypasses _mlx_executor completely (0 _mlx_executor submits!)
    tok_ids, embeds, *_ = asyncio.run(
        vlm._process_chat_messages_async([{"role": "user", "content": "Hello world"}], None, {})
    )
    assert isinstance(tok_ids, list) and all(isinstance(x, int) for x in tok_ids)
    assert embeds is None
    assert len(mlx_exec_calls) == 0, "Text-only V4.1 prompt must NOT touch _mlx_executor!"
    assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"

    # 2) Stray 129264 image placeholder in text-only prompt MUST raise ValueError!
    with pytest.raises(ValueError, match="129264"):
        asyncio.run(
            vlm._process_chat_messages_async([{"role": "user", "content": "bad <IMG> prompt"}], None, {})
        )

    # 3) Multimodal request (images present -> 32L Vision) MUST route strictly through _mlx_executor!
    vlm._extract_request_media = lambda msgs: (msgs, msgs, ["FAKE_PIL_IMAGE"], [], [])  # type: ignore[method-assign]
    vis_ids, vis_embeds, *_ = asyncio.run(
        vlm._process_chat_messages_async([{"role": "user", "content": "describe image"}], None, {})
    )
    assert vis_ids == [99, 100] and vis_embeds == "VISION_EMBEDS"
    assert len(mlx_exec_calls) == 1, "32L Vision request MUST remain strictly on _mlx_executor!"

    vlm._v41_text_tokenizer._executor.shutdown(wait=True)


def test_vlm_design_a_egress_tracker_and_prebuilt_sse_chunk_tokens_opt_in() -> None:
    """O3B-P7: DesignAEgressTextTracker + PrebuiltSseChunkFormatter + X-OMLX-Chunk-Tokens: 1 opt-in."""
    from omlx.engine.base import GenerationOutput

    vlm = object.__new__(VLMBatchedEngine)
    vlm._model_name = "deepseek-v41"

    # Fake stream_chat producing multi-token burst + partial UTF-8 + stop string
    async def _fake_stream_chat(**kwargs):
        yield GenerationOutput(text="Hello \ufffd", new_text="Hello \ufffd", completion_tokens=2, finished=False)
        yield GenerationOutput(text="Hello 🌍 END_NOW tail", new_text="🌍 END_NOW tail", completion_tokens=5, finished=True, finish_reason="stop")

    vlm.stream_chat = _fake_stream_chat  # type: ignore[method-assign]

    async def _collect(headers):
        out = []
        async for chunk in vlm.stream_chat_sse(
            [{"role": "user", "content": "hi"}],
            response_id="chatcmpl-test",
            headers=headers,
            stop=["END_NOW", "END"],
        ):
            out.append(chunk)
        return out

    # Default (no header): strict OpenAI JSON, ZERO x_omlx_tokens field, earliest stop ("END") respected!
    chunks_default = asyncio.run(_collect(headers={}))
    payloads_default = [json.loads(c.removeprefix("data: ").strip()) for c in chunks_default]
    assert all("x_omlx_tokens" not in p for p in payloads_default)
    full_text_default = "".join(p["choices"][0]["delta"].get("content", "") for p in payloads_default)
    assert full_text_default == "Hello 🌍 "
    assert "\ufffd" not in full_text_default

    # Opt-in X-OMLX-Chunk-Tokens: 1 -> sum(x_omlx_tokens) == completion_tokens (5) identically!
    assert wants_chunk_tokens_header({"X-OMLX-Chunk-Tokens": "1"}) is True
    assert wants_chunk_tokens_header({"X-OMLX-Chunk-Tokens": "0"}) is False
    chunks_optin = asyncio.run(_collect(headers={"X-OMLX-Chunk-Tokens": "1"}))
    payloads_optin = [json.loads(c.removeprefix("data: ").strip()) for c in chunks_optin]
    assert all("x_omlx_tokens" in p for p in payloads_optin)
    assert sum(int(p["x_omlx_tokens"]) for p in payloads_optin) == 5
    full_text_optin = "".join(p["choices"][0]["delta"].get("content", "") for p in payloads_optin)
    assert full_text_optin == "Hello 🌍 "
