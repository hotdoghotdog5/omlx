# SPDX-License-Identifier: MIT
"""Unit parity & regression tests for Wave 6 Step 10 + Step 12 Zero-Xcode Wins (#384)."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx import telemetry_opt210 as opt210
from omlx.patches.deepseek_v41 import decode_fused as DF
from omlx.patches.deepseek_v41 import decode_moe as DM
from omlx.patches.deepseek_v41 import dspark as DSPARK
from omlx.patches.deepseek_v41 import head as HEAD
from omlx.patches.deepseek_v41 import kernels as K
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import Indexer
from omlx.patches.deepseek_v41.mtp import DSparkMixin
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.utils.sampling import make_shared_sampler


def _make_affine_proj(out_dim: int, in_dim: int, bits: int, gs: int = 64, n_experts: int | None = None):
    shape = (out_dim, in_dim) if n_experts is None else (n_experts, out_dim, in_dim)
    w = mx.random.normal(shape, dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
    mx.eval(wq, sc, bi)
    return QuantizedProjection(wq, sc, bits, "affine", biases=bi, group_size=gs, quantize_input=True)


def _make_mock_moe(w1_bits: int, w3_bits: int, w2_bits: int, E: int = 32, dim: int = 512, inter: int = 256, gs: int = 64):
    cfg = SimpleNamespace(
        dim=dim,
        moe_inter_dim=inter,
        n_routed_experts=E,
        n_activated_experts=6,
        route_scale=1.5,
        swiglu_limit=10.0,
        gate_temp=1.0,
        score_func="sqrtsoftplus",
    )
    gate = SimpleNamespace(
        weight=mx.random.normal((E, dim), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16),
        bias=mx.random.normal((E,), dtype=mx.float32) * mx.array(0.01, dtype=mx.float32),
    )
    experts = SimpleNamespace(
        w1=_make_affine_proj(inter, dim, w1_bits, gs, E),
        w3=_make_affine_proj(inter, dim, w3_bits, gs, E),
        w2=_make_affine_proj(dim, inter, w2_bits, gs, E),
    )
    shared = SimpleNamespace(
        w1=_make_affine_proj(inter, dim, 8, gs),
        w3=_make_affine_proj(inter, dim, 8, gs),
        w2=_make_affine_proj(dim, inter, 8, gs),
    )
    mx.eval(gate.weight, gate.bias)
    return SimpleNamespace(gate=gate, experts=experts, shared_experts=shared), cfg


# --------------------------------------------------------------------------- #
# Win #1: Sorted mx.gather_qmm(sorted_indices=True) in decode_moe.py
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("layer_bits", [(2, 2, 3), (3, 3, 3)])
@pytest.mark.parametrize("nb", [4, 6, 8, 12, 16])
def test_win1_sorted_gather_qmm_parity(monkeypatch, layer_bits, nb):
    mx.random.seed(1000 + nb * 17 + layer_bits[0])
    moe, cfg = _make_mock_moe(*layer_bits, E=32, dim=512, inter=256, gs=64)
    x = mx.random.normal((nb, cfg.dim), dtype=mx.bfloat16) * mx.array(0.5, dtype=mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM", "0")
    out_ref, idx_ref, w_ref = DM.fused_decode_moe_nb(moe, x, cfg, mma=True)
    mx.eval(out_ref, idx_ref, w_ref)

    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM", "1")
    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM_MIN_NB", "4")
    out_gq, idx_gq, w_gq = DM.fused_decode_moe_nb(moe, x, cfg, mma=True)
    mx.eval(out_gq, idx_gq, w_gq)

    assert not bool(mx.any(mx.isnan(out_gq)).item())
    assert not bool(mx.any(mx.isinf(out_gq)).item())
    # Top-k indices and routing weights must match
    assert mx.array_equal(idx_ref, idx_gq).item()
    assert float(mx.max(mx.abs(w_ref - w_gq)).item()) < 1e-5

    ref_f = out_ref.astype(mx.float32)
    gq_f = out_gq.astype(mx.float32)
    max_abs = float(mx.max(mx.abs(ref_f - gq_f)).item())
    rms_ref = float(mx.sqrt(mx.mean(ref_f * ref_f)).item()) + 1e-8
    rms_err = float(mx.sqrt(mx.mean((ref_f - gq_f) ** 2)).item())
    rel_err = rms_err / rms_ref
    # BF16 accumulation order difference across GEMM + SwiGLU + FP8 act_quant stays tight
    assert max_abs < 0.08, f"nb={nb} bits={layer_bits} max_abs={max_abs:.5f}"
    assert rel_err < 0.02, f"nb={nb} bits={layer_bits} rel_err={rel_err:.5f}"


def test_win1_small_nb_stays_on_custom_kernel(monkeypatch):
    mx.random.seed(7)
    moe, cfg = _make_mock_moe(2, 2, 3, E=16, dim=512, inter=256, gs=64)
    x = mx.random.normal((2, cfg.dim), dtype=mx.bfloat16)
    mx.eval(x)
    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM", "1")
    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM_MIN_NB", "4")
    out1, idx1, _ = DM.fused_decode_moe_nb(moe, x, cfg, mma=False)
    monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM", "0")
    out0, idx0, _ = DM.fused_decode_moe_nb(moe, x, cfg, mma=False)
    mx.eval(out1, idx1, out0, idx0)
    assert mx.array_equal(out1, out0).item()
    assert mx.array_equal(idx1, idx0).item()


# --------------------------------------------------------------------------- #
# Win #2: Batch Non-Greedy MarkovHead in batch_generator.py
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("B", [1, 2, 4, 8])
def test_win2_batched_markov_head_logits_parity(B):
    mx.random.seed(2026 + B)
    c = SimpleNamespace(vocab_size=8192, dspark_markov_rank=256)
    mh = DSPARK.MarkovHead(c)
    mh.embed.weight = mx.random.normal((c.vocab_size, c.dspark_markov_rank), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    mh.head.weight = mx.random.normal((c.vocab_size, c.dspark_markov_rank), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    mx.eval(mh.embed.weight, mh.head.weight)

    ids = mx.array([(i * 137 + 19) % c.vocab_size for i in range(B)], dtype=mx.uint32)
    batched_logits, batched_emb = mh(ids)
    scalar_logits = mx.concatenate([mh(ids[r : r + 1])[0] for r in range(B)], axis=0)
    mx.eval(batched_logits, batched_emb, scalar_logits)
    max_diff = float(mx.max(mx.abs(batched_logits - scalar_logits)).item())
    assert max_diff < 1e-4, f"B={B} batched vs scalar MarkovHead diff={max_diff}"


def test_win2_dspark_draft_jobs_batches_non_greedy_markov(monkeypatch):
    mx.random.seed(99)
    vocab, rank, depth, B = 8192, 256, 3, 4
    c = SimpleNamespace(vocab_size=vocab, dspark_markov_rank=rank, dspark_block_size=5)
    mh = DSPARK.MarkovHead(c)
    mh.embed.weight = mx.random.normal((vocab, rank), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    mh.head.weight = mx.random.normal((vocab, rank), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    base_logits = mx.random.normal((B, depth, vocab), dtype=mx.float32)
    mx.eval(mh.embed.weight, mh.head.weight, base_logits)

    markov_calls = []

    class FakeHost:
        args = c
        _omlx_dspark_decode_enabled = True

        def dspark_hidden_rows(self, hiddens, anchors, caches, *, draft_length=None):
            return mx.zeros((len(hiddens), draft_length, 8), dtype=mx.bfloat16)

        def dspark_logits(self, hidden):
            return base_logits

        def dspark_markov(self, token_ids):
            markov_calls.append(tuple(token_ids.shape))
            return mh(token_ids)

    host = FakeHost()
    sampler = make_shared_sampler(temp=1.0, top_p=0.95, top_k=20)

    def make_jobs():
        jobs = []
        for r in range(B):
            gb = SimpleNamespace(model=host, samplers=[sampler], sampler=sampler, logits_processors=None, tokens=[[100 + r]], max_tokens=[128], _num_tokens=[1])
            st = SimpleNamespace(
                head_clone=True,
                mtp_cache=[],
                hist_offset=0,
                controller=SimpleNamespace(cur=depth),
                depth=depth,
                drafts=None,
                draft_lps=[],
                draft_accept_lps=[],
                copy_drafts=False,
                copy_history=[],
                context_copy=None,
            )
            jobs.append((gb, st, mx.zeros((1, 1, 8), dtype=mx.bfloat16), mx.array([100 + r], dtype=mx.uint32), None))
        return jobs

    monkeypatch.setenv("OMLX_DSPARK_BATCH_MARKOV", "1")
    jobs_batched = make_jobs()
    bg._dspark_draft_jobs(jobs_batched)
    assert markov_calls == [(B,)] * depth, f"Expected {depth} batched calls of ({B},), got {markov_calls}"

    # Verify draft_lps / draft_accept_lps match scalar formula for step 0 (same anchor!)
    for r in range(B):
        st = jobs_batched[r][1]
        assert st.drafts.shape == (depth,)
        assert len(st.draft_lps) == depth
        assert len(st.draft_accept_lps) == depth
        bias0, _ = mh(mx.array([100 + r], dtype=mx.uint32))
        lp0_ref = bg._logprobs(base_logits[r : r + 1, 0, :] + bias0).squeeze(0)
        acc0_ref = bg._accept_lp_for(sampler, lp0_ref[None]).squeeze(0)
        mx.eval(st.draft_lps[0], st.draft_accept_lps[0], lp0_ref, acc0_ref)
        assert float(mx.max(mx.abs(st.draft_lps[0] - lp0_ref)).item()) < 1e-4
        # Compare finite entries of accept_lp (both have -inf outside top_k/top_p)
        fin = mx.isfinite(acc0_ref)
        assert mx.array_equal(fin, mx.isfinite(st.draft_accept_lps[0])).item()
        diff_fin = mx.where(fin, mx.abs(st.draft_accept_lps[0] - acc0_ref), 0.0)
        assert float(mx.max(diff_fin).item()) < 1e-4


# --------------------------------------------------------------------------- #
# Win #3: Batched Layer 20 + Batched _verify_prepare Sparse Indexer
# --------------------------------------------------------------------------- #
def test_win3_block_max_select_rows_exact_match():
    mx.random.seed(303)
    B, bs, ratio = 4, 8, 1
    widths = [1024, 1500, 2048, 777]
    positions = [w - 1 for w in widths]
    block_counts = [min(64, (w + bs - 1) // bs) for w in widths]
    ms = max(widths)
    scores = mx.random.normal((1, B, ms), dtype=mx.float32)
    # Inject exact ties and -inf regions
    scores[:, :, 10:14] = scores[:, :, 10:11]
    scores[:, :, 50:58] = -float("inf")
    mx.eval(scores)

    batched = K.block_max_select_rows(scores, widths, block_counts, bs, positions, ratio)
    for r in range(B):
        v, ids = K._tile_topk(
            scores[:, r : r + 1, : widths[r]],
            block_counts[r],
            offset=0,
            block_size=bs,
            force_latest=True,
            start=positions[r],
            ratio=ratio,
        )
        ref = mx.sort(mx.where(v > -float("inf"), ids, -1), axis=-1)
        mx.eval(batched[r], ref)
        assert mx.array_equal(batched[r], ref).item(), f"row {r} block_max_select_rows mismatch"


def test_win3_layer20_and_verify_prepare_batched_parity(monkeypatch):
    # Disable NAX here so Win #3 tests exact bit-for-bit structural equivalence vs unbatched MMA
    monkeypatch.setenv("OMLX_V41_NAX_INDEXER", "0")
    mx.random.seed(304)
    c = ModelConfig(
        dim=256,
        q_lora_rank=128,
        head_dim=64,
        n_heads=8,
        rope_head_dim=32,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=32,
        candidate_source_layer=20,
        candidate_topk_blocks=16,
        candidate_block_size=8,
        window_size=16,
        n_layers=25,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 5,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24),
    )

    # 1. Layer 20 standard decode _index_select_nb parity across heterogeneous lengths
    B = 4
    idx20 = Indexer(c, 20)
    starts = [160, 220, 300, 128]
    keys = [
        pack_activation(mx.random.normal((1, s + 1, c.index_head_dim), dtype=mx.bfloat16), bits=4)
        for s in starts
    ]
    q = mx.random.normal((1, B, c.index_n_heads, c.index_head_dim), dtype=mx.bfloat16)
    w = mx.random.normal((1, B, c.index_n_heads), dtype=mx.float32) * 0.1
    mx.eval(*keys, q, w)

    shared_ref = [{"index_k": k} for k in keys]
    shared_bat = [{"index_k": k} for k in keys]

    monkeypatch.setenv("OMLX_V41_BATCH_VERIFY_INDEXER", "0")
    ids_ref = DF._index_select_nb(idx20, q, w, shared_ref, starts, 1, c)
    monkeypatch.setenv("OMLX_V41_BATCH_VERIFY_INDEXER", "1")
    ids_bat = DF._index_select_nb(idx20, q, w, shared_bat, starts, 1, c)
    mx.eval(*ids_ref, *ids_bat, *[s["candidates"] for s in shared_ref], *[s["candidates"] for s in shared_bat])

    for r in range(B):
        assert mx.array_equal(ids_ref[r], ids_bat[r]).item(), f"L20 ids mismatch row {r}"
        assert mx.array_equal(shared_ref[r]["candidates"], shared_bat[r]["candidates"]).item(), f"L20 candidates mismatch row {r}"

    # 2. Batched _verify_prepare_nb parity across B=4, R=4 on Layer 20 (cand src) + Layer 24 (cand consumer)
    R = 4
    idx24 = Indexer(c, 24)

    class DummyComp:
        ratio = 1
        def __init__(self):
            self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
            self.norm = nn.RMSNorm(c.head_dim)
        def __call__(self, x, cache, start):
            return self.norm(self.wkv(x))

    att20 = SimpleNamespace(_layer=20, indexer=idx20, compressor=DummyComp())
    att24 = SimpleNamespace(_layer=24, indexer=idx24)

    x_all = mx.random.normal((B * R, c.dim), dtype=mx.bfloat16) * 0.2
    qr_all = mx.random.normal((B * R, c.q_lora_rank), dtype=mx.bfloat16) * 0.2
    q_att = mx.random.normal((B * R, c.n_heads * c.head_dim), dtype=mx.bfloat16)
    packed_all = mx.random.randint(0, 255, (B * R, c.head_dim + c.head_dim // 32)).astype(mx.uint8)
    cos_all = mx.ones((B * R, c.rope_head_dim // 2), dtype=mx.float32)
    sin_all = mx.zeros((B * R, c.rope_head_dim // 2), dtype=mx.float32)
    mx.eval(x_all, qr_all, q_att, packed_all)

    def make_caches():
        caches = []
        for r in range(B):
            cc = DeepseekV41Cache(compress_ratio=1)
            cc[0] = mx.array([starts[r]], mx.int32)
            cc[1] = mx.random.randint(0, 255, (1, c.window_size, c.head_dim + c.head_dim // 32)).astype(mx.uint8)
            cc[2] = pack_activation(mx.random.normal((1, starts[r], c.head_dim), dtype=mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            cc[3] = keys[r][:, : starts[r]]
            cc._mtp_verify_state = {}
            caches.append(cc)
        mx.eval(*[item[1] for item in caches], *[item[2] for item in caches], *[item[3] for item in caches])
        return caches

    mx.random.seed(777)
    caches_ref = make_caches()
    mx.random.seed(777)
    caches_bat = make_caches()
    shareds_ref = [{} for _ in range(B)]
    shareds_bat = [{} for _ in range(B)]

    rows = [slice(r * R, (r + 1) * R) for r in range(B)]
    prep20_ref = [
        DF._verify_prepare(att20, x_all[sl], qr_all[sl], q_att[sl], packed_all[sl], cos_all[sl], sin_all[sl], caches_ref[r], shareds_ref[r], starts[r], c)
        for r, sl in enumerate(rows)
    ]
    prep20_bat = DF._verify_prepare_nb(att20, x_all, qr_all, q_att, packed_all, cos_all, sin_all, caches_bat, shareds_bat, starts, R, c)
    assert prep20_bat is not None

    for r in range(B):
        assert prep20_ref[r][0] == "bq" and prep20_bat[r][0] == "bq"
        assert mx.array_equal(prep20_ref[r][1], prep20_bat[r][1]).item()
        assert mx.array_equal(caches_ref[r]._mtp_verify_state["window"], caches_bat[r]._mtp_verify_state["window"]).item()
        assert mx.array_equal(shareds_ref[r]["_verify_tokens"][0]["block_idx"], shareds_bat[r]["_verify_tokens"][0]["block_idx"]).item()
        assert mx.array_equal(shareds_ref[r]["_verify_tokens"][0]["block_candidates"], shareds_bat[r]["_verify_tokens"][0]["block_candidates"]).item()

    # Now run Layer 24 (candidate consumer) on top of Layer 20 state
    prep24_ref = [
        DF._verify_prepare(att24, x_all[sl], qr_all[sl], q_att[sl], packed_all[sl], cos_all[sl], sin_all[sl], caches_ref[r], shareds_ref[r], starts[r], c)
        for r, sl in enumerate(rows)
    ]
    prep24_bat = DF._verify_prepare_nb(att24, x_all, qr_all, q_att, packed_all, cos_all, sin_all, caches_bat, shareds_bat, starts, R, c)
    assert prep24_bat is not None
    for r in range(B):
        assert mx.array_equal(shareds_ref[r]["_verify_tokens"][0]["block_idx"], shareds_bat[r]["_verify_tokens"][0]["block_idx"]).item()


# --------------------------------------------------------------------------- #
# Win #4: Runtime Zero-Xcode NAX matmul2d Sparse Indexer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("use_candidates", [False, True])
def test_win4_nax_indexer_scores_parity(monkeypatch, use_candidates):
    if not K.nax_indexer_available():
        pytest.skip("NAX not available on this device")
    mx.random.seed(404 + int(use_candidates))
    B, R, H, D = 4, 2, 32, 128
    Q = B * R
    key_lens = [1024, 1536, 2048, 768]
    keys = [
        pack_activation(mx.random.normal((1, n, D), dtype=mx.bfloat16) * mx.array(0.25, dtype=mx.bfloat16), bits=4)
        for n in key_lens
    ]
    q = mx.random.normal((1, Q, H, D), dtype=mx.bfloat16) * mx.array(0.25, dtype=mx.bfloat16)
    w = mx.random.normal((1, Q, H), dtype=mx.float32) * mx.array(0.1, dtype=mx.float32)
    positions = [key_lens[r] - 2 + j for r in range(B) for j in range(R)]
    key_indices = [r for r in range(B) for _ in range(R)]
    if use_candidates:
        cands_rows = []
        widths = []
        max_c = 512
        for r in range(B):
            for _ in range(R):
                w_r = min(max_c, key_lens[r] // 2)
                widths.append(w_r)
                row_c = np.sort(np.random.default_rng(10 + r).choice(key_lens[r], size=w_r, replace=False)).astype(np.int32)
                pad_c = np.pad(row_c, (0, max_c - w_r), constant_values=-1)
                cands_rows.append(pad_c)
        candidates = mx.array(np.stack(cands_rows, axis=0)[None], dtype=mx.int32)
    else:
        candidates = None
        widths = [min(key_lens[r], positions[r * R + j] + 1) for r in range(B) for j in range(R)]
    mx.eval(*keys, q, w)
    if candidates is not None:
        mx.eval(candidates)

    monkeypatch.setenv("OMLX_V41_NAX_INDEXER", "0")
    s_ref = K.packed_index_scores_rows(q, keys, w, positions, 1, widths, candidates, key_indices=key_indices)
    monkeypatch.setenv("OMLX_V41_NAX_INDEXER", "1")
    s_nax = K.packed_index_scores_rows(q, keys, w, positions, 1, widths, candidates, key_indices=key_indices)
    mx.eval(s_ref, s_nax)

    assert not bool(mx.any(mx.isnan(s_nax)).item())
    for qi in range(Q):
        wr = widths[qi]
        r_ref = s_ref[0, qi, :wr]
        r_nax = s_nax[0, qi, :wr]
        fin_ref = mx.isfinite(r_ref)
        fin_nax = mx.isfinite(r_nax)
        assert mx.array_equal(fin_ref, fin_nax).item(), f"row {qi} mask mismatch"
        diff = mx.where(fin_ref, mx.abs(r_ref - r_nax), 0.0)
        max_d = float(mx.max(diff).item())
        assert max_d <= 0.05, f"row {qi} max_abs_diff={max_d}"
        # Top-k overlap check (k=128)
        k_check = min(128, wr)
        ids_ref = set(np.asarray(K.index_select(s_ref[:, qi : qi + 1, :wr], k_check)).ravel().tolist())
        ids_nax = set(np.asarray(K.index_select(s_nax[:, qi : qi + 1, :wr], k_check)).ravel().tolist())
        overlap = len(ids_ref & ids_nax) / max(1, len(ids_ref))
        assert overlap >= 0.99, f"row {qi} top-{k_check} overlap={overlap:.4f}"


# --------------------------------------------------------------------------- #
# Win #5: head.py NQ>=12, OPT-005 Coalesced Rollback, OPT-210 Flat Idx
# --------------------------------------------------------------------------- #
def test_win5_head_bf16_matmul_parity(monkeypatch):
    mx.random.seed(505)
    V, D = 16384, 512
    w = mx.random.normal((V, D), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    x16 = mx.random.normal((16, D), dtype=mx.bfloat16) * mx.array(0.5, dtype=mx.bfloat16)
    x8 = x16[:8]
    mx.eval(w, x16, x8)

    monkeypatch.setenv("OMLX_V41_HEAD_BF16_MIN_NQ", "0")
    ref16 = HEAD.project_logits(x16, w)
    ref8 = HEAD.project_logits(x8, w)
    monkeypatch.setenv("OMLX_V41_HEAD_BF16_MIN_NQ", "12")
    fast16 = HEAD.project_logits(x16, w)
    fast8 = HEAD.project_logits(x8, w)
    mx.eval(ref16, ref8, fast16, fast8)

    assert mx.array_equal(ref8, fast8).item()
    assert fast16.dtype == mx.float32
    assert not bool(mx.any(mx.isnan(fast16)).item())
    # BF16 output rounding vs FP32 output
    rms_ref = float(mx.sqrt(mx.mean(ref16 * ref16)).item()) + 1e-8
    rms_err = float(mx.sqrt(mx.mean((ref16 - fast16) ** 2)).item())
    assert rms_err / rms_ref < 0.005
    assert mx.array_equal(mx.argmax(ref16, axis=-1), mx.argmax(fast16, axis=-1)).item()


def test_win5_opt005_coalesced_rollback_bit_identical():
    mx.random.seed(506)

    class MiniModel(DSparkMixin):
        def __init__(self):
            self._config = SimpleNamespace(window_size=16)
            self._hasher = None

    m = MiniModel()
    B, num_drafts, accepted = 4, 3, 1
    before = 32

    def build_stashed_caches():
        batch_caches = []
        for r in range(B):
            layer_caches = []
            snapshots = []
            vstates = []
            for l_idx, ratio in enumerate((0, 2, 1)):
                cc = DeepseekV41Cache(compress_ratio=ratio)
                cc[0] = mx.array([before + num_drafts + 1], mx.int32)
                win_full = mx.random.randint(0, 255, (1, 16 + num_drafts + 1, 68)).astype(mx.uint8)
                cc[1] = win_full[:, -16:]
                if ratio:
                    cc[2] = mx.random.randint(0, 255, (1, (before + num_drafts + 1) // ratio, 36)).astype(mx.uint8)
                    cc[3] = mx.random.randint(0, 255, (1, (before + num_drafts + 1) // ratio, 68)).astype(mx.uint8)
                st = {"window": win_full}
                if ratio > 1:
                    kv = mx.random.normal((1, (before % ratio) + num_drafts + 1, 64), dtype=mx.float32)
                    gate = mx.random.normal((1, (before % ratio) + num_drafts + 1, 1), dtype=mx.float32)
                    st["compressor"] = (kv, gate)
                    cc[4] = kv[:, :0]
                    cc[5] = gate[:, :0]
                cc.advance(before + num_drafts + 1)
                layer_caches.append(cc)
                snapshots.append((list(cc.cache), None, None))
                vstates.append(st)
            layer_caches[0]._mtp_draft_stash = (mx.zeros((1, num_drafts + 1), mx.uint32), snapshots, before, vstates)
            batch_caches.append(layer_caches)
        return batch_caches

    mx.random.seed(909)
    sync_caches = build_stashed_caches()
    mx.random.seed(909)
    coal_caches = build_stashed_caches()

    for r in range(B):
        assert m.mtp_partial_rollback(sync_caches[r], accepted, num_drafts, defer_eval=False)

    rb_states = []
    for r in range(B):
        assert m.mtp_partial_rollback(coal_caches[r], accepted, num_drafts, defer_eval=True)
        rb_states.extend(item.state for item in coal_caches[r])
    mx.async_eval(rb_states)
    mx.eval(rb_states)

    for r in range(B):
        for l_idx in range(3):
            c0, c1 = sync_caches[r][l_idx], coal_caches[r][l_idx]
            assert c0.size() == c1.size() == before + accepted + 1
            for slot in range(6):
                a0, a1 = c0[slot], c1[slot]
                if a0 is None:
                    assert a1 is None
                else:
                    assert mx.array_equal(a0, a1).item(), f"row {r} layer {l_idx} slot {slot} mismatch"


def test_win5_opt210_flat_idx_and_fast_e_unique(monkeypatch):
    mx.random.seed(507)
    moe, cfg = _make_mock_moe(2, 2, 3, E=32, dim=512, inter=256, gs=64)
    x = mx.random.normal((8, cfg.dim), dtype=mx.bfloat16)
    mx.eval(x)

    for toggle in ("0", "1"):
        monkeypatch.setenv("OMLX_V41_MOE_GATHER_QMM", toggle)
        outs = []
        idxs = []
        for _ in range(40):
            o, idx_flat, _ = DM.fused_decode_moe_nb(moe, x, cfg, mma=True, return_flat_idx=True)
            assert idx_flat.ndim == 1 and idx_flat.size == 8 * cfg.n_activated_experts
            outs.append(o)
            idxs.append(idx_flat)
        mx.eval(outs)
        t0 = time.perf_counter()
        eu = opt210._compute_e_unique_from_idxs(idxs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert eu is not None and 1.0 <= eu[0] <= 32.0
        assert dt_ms < 2.0, f"OPT-210 E_unique took {dt_ms:.3f} ms (toggle={toggle})"
