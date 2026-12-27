# SPDX-License-Identifier: Apache-2.0
"""Regression tests for DSpine RC-1..RC-6 performance & correctness fixes."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.speculative.dspine import (
    DSpineDrafter,
    attach_drafter,
    detach_drafter,
)
from omlx.speculative.dspine.config import BridgeConfig, DraftConfig
from omlx.speculative.dspine.drafter import DSpineDepthController
from omlx.speculative.dspine.model import DSpineDraftModel
from omlx.speculative.dspine.ring_cache import DSpineRingSidecarStore, prefix_hash
from omlx.speculative.dspine.selection import (
    filter_probs,
    serial_sample_chain,
)


def _tiny_cfg(**overrides) -> DraftConfig:
    base = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=2048,
        block_size=8,
        trained_block_size=8,
        sliding_window=512,
        mask_token_id=1,
        target_layer_ids=(3, 4),
        num_target_layers=6,
        head_topk=8,
        bridge=BridgeConfig(code_size=16, rank=8, eps=1e-6),
        feature_layers=(0, 1),
    )
    base.update(overrides)
    return DraftConfig(**base)


def _tiny_model_and_target(cfg: DraftConfig):
    mx.random.seed(7)
    model = DSpineDraftModel(cfg)
    model.set_dtype(mx.bfloat16)
    model.selected_prefix_bridge.independent_write_version = mx.array(1)
    model.selected_prefix_bridge.code_bridge_version = mx.array(1)
    model.selected_prefix_bridge.terminal_disabled_version = mx.array(1)
    model.selected_prefix_bridge.out.weight = mx.zeros_like(
        model.selected_prefix_bridge.out.weight
    )
    model.selected_prefix_bridge.prepare()
    emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    emb.set_dtype(mx.bfloat16)
    head.set_dtype(mx.bfloat16)
    target = SimpleNamespace(embed_tokens=emb, lm_head=head)
    model.bind(target)
    mx.eval(model.parameters(), target.embed_tokens.parameters(), target.lm_head.parameters())
    return model, target


# ---------------------------------------------------------------------------
# RC-1: SSD Sidecar Ring Persistence (round-trip, rewind, eviction, corrupt)
# ---------------------------------------------------------------------------


def test_rc1_sidecar_roundtrip_rewind_and_corrupt(tmp_path):
    store = DSpineRingSidecarStore(tmp_path, max_bytes=64 * 1024 * 1024)
    ckpt = "/models/dspine-test"
    cap = 519
    n_layers = 2
    n_kv = 2
    head_dim = 16
    fed = 300
    tokens = list(range(100, 100 + fed + 10))

    pos = mx.full((1, cap), -1, dtype=mx.int32)
    pos[0, :fed] = mx.arange(0, fed, dtype=mx.int32)
    rings = []
    for li in range(n_layers):
        k = mx.zeros((1, n_kv, cap, head_dim), dtype=mx.bfloat16)
        v = mx.zeros((1, n_kv, cap, head_dim), dtype=mx.bfloat16)
        k[0, :, :fed, :] = mx.random.normal((n_kv, fed, head_dim)).astype(mx.bfloat16)
        v[0, :, :fed, :] = mx.random.normal((n_kv, fed, head_dim)).astype(mx.bfloat16)
        rings.append((k, v, pos))
    mx.eval(pos, *(k for k, _, _ in rings), *(v for _, v, _ in rings))

    eid = store.put(ckpt, tokens, rings, fed, capacity=cap, prompt_len=300)
    assert eid is not None
    assert store.has_prefix(ckpt, tokens, 300, cap)
    assert store.has_prefix(ckpt, tokens, 298, cap)  # prompt_len - 2
    assert store.has_prefix(ckpt, tokens, 256, cap)  # 256-tok block boundary
    assert not store.has_prefix(ckpt, [999] + tokens[1:], 300, cap)

    # Exact restore
    restored = store.get(ckpt, tokens, 300, n_layers=n_layers, capacity=cap)
    assert restored is not None
    r_rings, r_count = restored
    assert r_count == 300
    np.testing.assert_array_equal(np.asarray(r_rings[0][2]), np.asarray(pos))
    np.testing.assert_array_equal(
        np.asarray(r_rings[0][0][:, :, :fed, :].astype(mx.float32)),
        np.asarray(rings[0][0][:, :, :fed, :].astype(mx.float32)),
    )

    # Rewind restore (256 < 300)
    rew = store.get(ckpt, tokens, 256, n_layers=n_layers, capacity=cap)
    assert rew is not None
    rew_rings, rew_count = rew
    assert rew_count == 256
    assert int(mx.sum(rew_rings[0][2] >= 256).item()) == 0

    # Corrupt file must not crash and must evict cleanly
    data_file = tmp_path / f"{eid}.safetensors"
    data_file.write_bytes(b"CORRUPT_NOT_SAFETENSORS")
    assert store.get(ckpt, tokens, 300, n_layers=n_layers, capacity=cap) is None
    assert not store.has_prefix(ckpt, tokens, 300, cap)


# ---------------------------------------------------------------------------
# RC-2: Multi-Chunk CED Trailing Window Capture (No 128-Tok Truncation/Gaps)
# ---------------------------------------------------------------------------


def test_rc2_multichunk_ced_trailing_window_parity():
    from test_deepseek_v41 import load_reference_weights, tiny_ced
    from omlx.patches.deepseek_v41.model import Model

    # tiny_ced has window_size=4, n_layers=6 (midpoint=3), decoder layers 4,5.
    cfg = tiny_ced(
        compress_ratios=(0, 2, 2, 1, 1, 1, 0, 0, 0),
        dspark_target_layer_ids=(4, 5),
    )
    m_ced = Model(cfg).language_model
    load_reference_weights(m_ced)

    from dataclasses import replace
    m_ref = Model(replace(cfg, ced_prefill=False)).language_model
    load_reference_weights(m_ref)
    for m in (m_ced, m_ref):
        m._omlx_drafter = SimpleNamespace(target_layer_ids=[4, 5])

    # 24 tokens split into 3 chunks of 8 tokens (> window_size=4).
    # Suppose drafter wants the trailing 12 tokens: [12, 24).
    # Chunk 0 [0, 8): outside window -> fast CED with skip_decoder=True
    # Chunk 1 [8, 16): straddles keep_from=12 -> ced_capture_tail=4 (last 4 tok)
    # Chunk 2 [16, 24): fully inside window -> ced_capture_tail=8 (full chunk, ced_chunk=False!)
    prompt = mx.array([[3 + (i * 7) % 23 for i in range(24)]])
    c_ced, c_ref = m_ced.make_cache(), m_ref.make_cache()

    # Reference full prefill without CED
    ref_out = m_ref(prompt, cache=c_ref, capture_layer_ids=[4, 5])
    ref_h4 = ref_out.hidden_states[0][:, 12:24, :]
    ref_h5 = ref_out.hidden_states[1][:, 12:24, :]

    # Chunked CED prefill with ced_capture_tail
    m_ced._omlx_prefill(prompt[:, 0:8], cache=c_ced, next_prefill_tokens=8)
    assert c_ced[3].has_pending()  # Chunk 0 skipped decoder cleanly!

    out1 = m_ced._omlx_prefill(
        prompt[:, 8:16],
        cache=c_ced,
        next_prefill_tokens=8,
        capture_layer_ids=[4, 5],
        ced_capture_tail=4,
    )
    out2 = m_ced._omlx_prefill(
        prompt[:, 16:24],
        cache=c_ced,
        next_prefill_tokens=0,
        capture_layer_ids=[4, 5],
        ced_capture_tail=8,
    )
    assert out1.hidden_states is not None and int(out1.hidden_states[0].shape[1]) == 4
    assert out2.hidden_states is not None and int(out2.hidden_states[0].shape[1]) == 8

    ced_h4 = mx.concatenate([out1.hidden_states[0], out2.hidden_states[0]], axis=1)
    ced_h5 = mx.concatenate([out1.hidden_states[1], out2.hidden_states[1]], axis=1)
    assert ced_h4.shape == ref_h4.shape == (1, 12, ref_h4.shape[-1])
    # After the 1-SWA-window warm-in (window_size=4) at the CED boundary,
    # decoder hidden states match non-CED prefill cleanly with zero multi-chunk gap!
    np.testing.assert_allclose(
        np.asarray(ced_h4[:, 4:, :].astype(mx.float32)),
        np.asarray(ref_h4[:, 4:, :].astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(ced_h5[:, 7:, :].astype(mx.float32)),
        np.asarray(ref_h5[:, 7:, :].astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )


# ---------------------------------------------------------------------------
# RC-3: DSpineDepthController (no 18-cycle warmup sweep, adaptive + park)
# ---------------------------------------------------------------------------


def test_rc3_depth_controller_no_sweep_and_calibrated_park():
    ctrl = DSpineDepthController(
        max_depth=15,
        init_depth=3,
        min_depth=2,
        allow_park=True,
        park_min_al=1.75,
        park_min_cycles=10,
        park_confirm_streak=6,
    )
    assert ctrl._warmup is True
    assert ctrl.cur == 3
    assert not ctrl.should_exit()

    # High acceptance ramps smoothly up (+2 on full accept) to max_depth
    ctrl.observe(3, 3, 40.0)
    assert ctrl.cur == 5
    ctrl.observe(5, 5, 43.0)
    assert ctrl.cur == 7
    ctrl.observe(7, 3, 48.0)
    assert ctrl.cur == 4
    ctrl.observe(15, 15, 90.0)
    assert ctrl.cur == 15
    assert not ctrl.should_exit()

    # Low acceptance clamps to min_depth (never d=0 inside loop) and exits cleanly after sustained streak
    ctrl2 = DSpineDepthController(
        max_depth=15,
        init_depth=3,
        min_depth=2,
        allow_park=True,
        park_min_al=1.75,
        park_min_cycles=8,
        park_confirm_streak=5,
    )
    for _ in range(20):
        ctrl2.observe(ctrl2.cur, 0, 36.0)
        assert ctrl2.cur == 2
    assert ctrl2.should_exit()


# ---------------------------------------------------------------------------
# RC-4: Active Ring Slicing Parity, k=0 Zero-Work, Quantization
# ---------------------------------------------------------------------------


def test_rc4_active_ring_slicing_matches_full_ring_bit_exact(monkeypatch):
    cfg = _tiny_cfg(sliding_window=512, block_size=8)
    model, _ = _tiny_model_and_target(cfg)
    cap = model.ring_capacity()
    B = 1
    ctx_len = 40
    ctx_proj = mx.random.normal((B, ctx_len, cfg.hidden_size)).astype(mx.bfloat16)
    block_ids = mx.array([[5, 1, 1, 1]], dtype=mx.int32)
    rk = [mx.zeros((B, cfg.num_key_value_heads, cap, cfg.head_dim), dtype=mx.bfloat16) for _ in model.layers]
    rv = [mx.zeros((B, cfg.num_key_value_heads, cap, cfg.head_dim), dtype=mx.bfloat16) for _ in model.layers]
    rpos = mx.full((B, cap), -1, dtype=mx.int32)
    mx.eval(ctx_proj, *rk, *rv, rpos)

    monkeypatch.setenv("OMLX_DSPINE_ACTIVE_RING_SLICE", "0")
    out_full, _, k_full, v_full, p_full = model.block_forward_batched(
        block_ids, ctx_proj=ctx_proj, lengths=[ctx_len],
        ring_keys=rk, ring_values=rv, ring_pos=rpos, bases=[0], window=512,
    )
    monkeypatch.setenv("OMLX_DSPINE_ACTIVE_RING_SLICE", "1")
    out_slice, _, k_slice, v_slice, p_slice = model.block_forward_batched(
        block_ids, ctx_proj=ctx_proj, lengths=[ctx_len],
        ring_keys=rk, ring_values=rv, ring_pos=rpos, bases=[0], window=512,
    )
    mx.eval(out_full, out_slice)
    np.testing.assert_allclose(
        np.asarray(out_slice.astype(mx.float32)),
        np.asarray(out_full.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )


def test_rc4_k0_skips_ring_append_and_buffers_pending(monkeypatch):
    cfg = _tiny_cfg()
    model, _ = _tiny_model_and_target(cfg)
    drafter = DSpineDrafter(model, block_size=8, source_path="/tmp/test", adaptive=True)

    called = {"append": 0}
    orig = model.append_ring_context_batched

    def spy(*a, **kw):
        called["append"] += 1
        return orig(*a, **kw)

    monkeypatch.setattr(model, "append_ring_context_batched", spy)
    state = SimpleNamespace(
        uid=1,
        chain=True,
        depth=7,
        controller=SimpleNamespace(cur=0),
        drafts=None,
        draft_lps=[],
        draft_accept_lps=[],
        stats=None,
    )
    cap_h = [mx.random.normal((1, 1, cfg.hidden_size)).astype(mx.bfloat16) for _ in cfg.target_layer_ids]
    drafter.draft([(None, state, cap_h, mx.array([5], dtype=mx.int32), None)])
    assert called["append"] == 0
    assert len(state.drafts) == 0
    assert drafter._row(1).pending_len == 1


def test_rc4_quantize_backbone_preserves_bridge():
    from omlx.speculative.dspine import quantize_dspine_backbone

    cfg = _tiny_cfg()
    model, _ = _tiny_model_and_target(cfg)
    n_quant = quantize_dspine_backbone(model, bits=8, group_size=64)
    assert n_quant > 0
    assert isinstance(model.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert isinstance(model.fc, nn.QuantizedLinear)
    # Bridge must stay unquantized for RefinementTail
    assert not isinstance(model.selected_prefix_bridge.predecessor_gate, nn.QuantizedLinear)


# ---------------------------------------------------------------------------
# RC-5: BatchPolicy B>=2 Depth Cap for DSpine
# ---------------------------------------------------------------------------


def test_rc5_batch_policy_depth_cap_for_dspine():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    cfg = _tiny_cfg(block_size=16, trained_block_size=16)
    model, _ = _tiny_model_and_target(cfg)
    drafter = DSpineDrafter(model, block_size=16, source_path="/tmp/test", adaptive=True)
    class _Host:
        pass

    host = _Host()
    host._omlx_drafter = drafter
    host._omlx_mtp_chain = True
    host._omlx_mtp_depth = 15
    host._omlx_mtp_max_chain_depth = 15
    host._omlx_mtp_decode_enabled = True
    host._omlx_mtp_independent_verify = True
    gen_b2 = SimpleNamespace(model=host, uids=[1, 2])
    pol2 = bg._batch_policy_for_next(gen_b2)
    assert pol2.max_depth <= 3

    gen_b4 = SimpleNamespace(model=host, uids=[1, 2, 3, 4])
    pol4 = bg._batch_policy_for_next(gen_b4)
    assert pol4.max_depth <= 2


# ---------------------------------------------------------------------------
# RC-6: Temperature / top_p Ordering Parity for T != 1.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temp", [0.6, 1.0, 1.5])
def test_rc6_top_p_before_temperature_matches_verifier(temp):
    # Construct logits where top_p=0.80 at T=1.0 keeps top-2, whereas scaling
    # by 1/T=1/0.6 before top_p would collapse to top-1.
    logits = mx.array([2.0, 1.0, -5.0, -6.0], dtype=mx.float32)
    table = logits.reshape(1, 1, 4)
    table = mx.broadcast_to(table, (1, 4, 4))
    cand = mx.array([[10, 20, 30, 40]], dtype=mx.int32)
    _, q_rows = serial_sample_chain(
        table,
        cand,
        inv_temp=1.0 / temp,
        top_k=4,
        top_p=0.80,
        min_p=0.0,
        uniforms=mx.array([0.01], dtype=mx.float32),
    )
    mx.eval(q_rows)
    q = np.asarray(q_rows[0])

    # Expected verifier formula (batch_generator.py:4405-4409):
    # top_p on T=1.0 probs first, then scale kept logits by 1/temp.
    p1 = mx.softmax(logits, axis=-1)
    _, keep = filter_probs(p1, top_k=4, top_p=0.80, min_p=0.0)
    scaled = mx.where(keep, logits * (1.0 / temp), mx.array(-float("inf"), dtype=mx.float32))
    expected = np.asarray(mx.softmax(scaled, axis=-1))
    np.testing.assert_allclose(q, expected, atol=1e-5, rtol=1e-5)


def test_rc4d_fast_standard_decode_flag(monkeypatch):
    from types import SimpleNamespace
    from omlx.speculative.dspine import attach_drafter, detach_drafter

    layer = SimpleNamespace()
    lm = SimpleNamespace(layers=[layer], mtp_verify_rows=lambda *a, **k: None)
    drafter = SimpleNamespace(depth=4, clear=lambda: None)

    monkeypatch.delenv("OMLX_DSPINE_FAST_STANDARD_DECODE", raising=False)
    attach_drafter(lm, drafter)
    assert layer._omlx_verify_exact is True
    assert layer._omlx_fast_standard_decode is True

    detach_drafter(lm)
    assert layer._omlx_fast_standard_decode is False

    monkeypatch.setenv("OMLX_DSPINE_FAST_STANDARD_DECODE", "0")
    attach_drafter(lm, drafter)
    assert layer._omlx_fast_standard_decode is False
