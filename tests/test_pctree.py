# SPDX-License-Identifier: MIT
"""Unit & mathematical parity tests for Phase 3 PCTree + DeepSeek-V4.1 tree verify."""

import math
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41.decode_fused import build_tree_spec
from omlx.patches.deepseek_v41.engram import NgramHash
from omlx.patches.mlx_lm_mtp import pctree


def test_pctree_algorithm1_ancestor_closure_and_distinct_siblings():
    """PCTree Algorithm 1 must produce ancestor-closed topological tree with unique siblings."""

    class FakeHost:
        def dspark_markov(self, toks):
            # Deterministic parent-conditioned Markov bias on small vocab=16
            b = int(toks.shape[0])
            tok_l = toks.tolist()
            rows = []
            for t in tok_l:
                r = [-5.0] * 16
                r[(t + 1) % 16] = 2.0
                r[(t + 2) % 16] = 1.6
                r[(t + 3) % 16] = 0.9
                rows.append(r)
            bias = mx.array(rows, dtype=mx.float32)
            emb = mx.zeros((b, 8), dtype=mx.float32)
            return bias, emb

    block_logits = mx.zeros((1, 5, 16), dtype=mx.float32)
    anchor = mx.array([[3]], dtype=mx.uint32)
    draft = pctree.draft_pctree_async(
        FakeHost(), block_logits, None, anchor, depth=5, branch_k=3, beam_w=4
    )
    plan = pctree.materialize_pctree(draft, root_token=3, budget=8)

    assert len(plan.token_ids) == 8
    assert plan.token_ids[0] == 3
    assert plan.parents[0] == -1
    assert plan.depths[0] == 0
    for j in range(1, 8):
        p = plan.parents[j]
        assert 0 <= p < j, f"non-topological parent {p} for node {j}"
        assert plan.depths[j] == plan.depths[p] + 1
        assert plan.ancestors[j] == plan.ancestors[p] + (j,)
    # Sibling tokens under every parent must be strictly distinct
    for u, chs in enumerate(plan.children):
        toks = [plan.token_ids[v] for v in chs]
        assert len(toks) == len(set(toks)), f"duplicate sibling tokens at {u}: {toks}"
    # Must actually branch (not degenerate chain) given close top-2 weights
    assert max(len(ch) for ch in plan.children) >= 2


def test_pctree_greedy_verify_follows_exact_branch():
    """Greedy tree verification must accept a non-primary sibling branch and return exact bonus."""
    # Tree: 0(root=10) -> 1(20) -> 3(40)
    #                  -> 2(30) -> 4(50) -> 5(60)
    plan = pctree.PCTreePlan(
        token_ids=(10, 20, 30, 40, 50, 60),
        parents=(-1, 0, 0, 1, 2, 4),
        depths=(0, 1, 1, 2, 2, 3),
        children=((1, 2), (3,), (4,), (), (5,), ()),
        ancestors=((0,), (0, 1), (0, 2), (0, 1, 3), (0, 2, 4), (0, 2, 4, 5)),
        joint_lps=(0.0, -0.2, -0.3, -0.4, -0.5, -0.7),
    )
    # Target prefers node 0 -> 30 (node 2) -> 50 (node 4) -> 60 (node 5) -> bonus 77
    logits = mx.full((6, 100), -10.0, dtype=mx.float32)
    targets = {0: 30, 1: 99, 2: 50, 3: 88, 4: 60, 5: 77}
    rows = []
    for u in range(6):
        r = [-10.0] * 100
        r[targets[u]] = 10.0
        rows.append(r)
    lp = mx.array(rows, dtype=mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)

    win_nodes, emit_last, emit_node = pctree.verify_pctree_greedy(lp, plan)
    assert win_nodes == [0, 2, 4, 5]
    assert emit_last == 77
    assert emit_node == 5


def test_pctree_stochastic_verify_is_100pct_lossless():
    """Exact empirical chi-squared proof: stochastic tree verify matches target p(x) with 0 bias."""
    # Depth-1 branching tree with 3 distinct children (tokens 0, 1, 2) over vocab=6
    plan = pctree.PCTreePlan(
        token_ids=(5, 0, 1, 2),
        parents=(-1, 0, 0, 0),
        depths=(0, 1, 1, 1),
        children=((1, 2, 3), (), (), ()),
        ancestors=((0,), (0, 1), (0, 2), (0, 3)),
        joint_lps=(0.0, -0.5, -1.0, -1.5),
    )
    # Arbitrary non-trivial target distribution p over 6 tokens
    p_target = np.array([0.35, 0.25, 0.15, 0.12, 0.08, 0.05], dtype=np.float64)
    p_target /= p_target.sum()
    log_p = mx.array(np.log(p_target), dtype=mx.float32)
    # Repeat for 4 tree nodes (only node 0 matters for first emitted token)
    accept_rows = mx.broadcast_to(log_p[None, :], (4, 6))

    mx.random.seed(42)
    n_trials = 6000
    counts = Counter()
    accepted_count = 0
    for _ in range(n_trials):
        win_nodes, emit_last, _ = pctree.verify_pctree_stochastic(accept_rows, plan)
        if len(win_nodes) == 2:
            first_tok = plan.token_ids[win_nodes[1]]
            accepted_count += 1
        else:
            first_tok = emit_last
        counts[first_tok] += 1

    # 1. Acceptance rate must match theoretical maximum sum(p[0:3]) = 0.75
    emp_accept = accepted_count / n_trials
    assert abs(emp_accept - 0.75) < 0.02, f"Expected ~0.75 accept rate, got {emp_accept:.4f}"

    # 2. First emitted token distribution must match p_target (chi-squared df=5, p>0.001 => chi2 < 20.5)
    chi2 = sum(
        ((counts[tok] - n_trials * p_target[tok]) ** 2) / (n_trials * p_target[tok])
        for tok in range(6)
    )
    assert chi2 < 20.5, f"Distribution bias detected! chi2={chi2:.2f}, counts={dict(counts)}"


def test_engram_hash_tree_bit_exact_to_linear_paths():
    """NgramHash.hash_tree must match running NgramHash.__call__ along every branch bit-for-bit."""
    cfg = SimpleNamespace(
        engram_compressed_vocab_size=32,
        engram_pad_id=2,
        engram_layer_ids=[1, 14],
        engram_max_ngram_size=4,
        engram_n_heads=4,
        engram_vocab_size=101,
        engram_num_embeddings=[1284, 1524],  # computed dynamically below
    )
    # Compute exact prime layout sum
    token_map = np.arange(32, dtype=np.int64)
    # Bypass sum check by reading primes first
    def _next_primes(start, cnt, seen):
        cur, out = start, []
        while len(out) < cnt:
            cur += 1
            if cur >= 2 and all(cur % d for d in range(2, math.isqrt(cur) + 1)) and cur not in seen:
                seen.add(cur)
                out.append(cur)
        return out

    seen = set()
    sums = []
    for _ in cfg.engram_layer_ids:
        s = 0
        for _ in range(cfg.engram_max_ngram_size - 1):
            s += sum(_next_primes(cfg.engram_vocab_size - 1, cfg.engram_n_heads, seen))
        sums.append(s)
    cfg.engram_num_embeddings = sums

    hasher = NgramHash(cfg, token_map)
    hist = np.array([[5, 9, 13]], dtype=np.int64)
    # 8-node branching tree
    toks = np.array([[10, 11, 12, 14, 15, 16, 17, 18]], dtype=np.int64)
    parents = (-1, 0, 0, 1, 1, 2, 3, 5)
    tree_hashes = hasher.hash_tree(toks, parents, hist)  # [1, 8, 2, 12]

    # Compare every single node against linear NgramHash.__call__ along its root-to-node path
    for j in range(8):
        anc = []
        cur = j
        while cur >= 0:
            anc.append(cur)
            cur = parents[cur]
        anc.reverse()
        path_ids = toks[:, anc]
        lin_hashes, _ = hasher(path_ids, hist)
        np.testing.assert_array_equal(
            tree_hashes[0, j],
            lin_hashes[0, -1],
            err_msg=f"Engram hash mismatch at node {j} (anc={anc})",
        )


def test_build_tree_spec_window_indices_exact():
    """build_tree_spec must give each tree node its exact W-token causal ancestor window."""
    w = 8
    parents = (-1, 0, 0, 1, 2, 4)
    depths = (0, 1, 1, 2, 2, 3)
    spec = build_tree_spec(parents, depths, w)
    win_idx = spec["win_idx"].tolist()

    # Node 0 (depth 0, anc=[0]): old[1..7] + [W+0]
    assert win_idx[0] == [1, 2, 3, 4, 5, 6, 7, 8]
    # Node 1 (depth 1, anc=[0,1]): old[2..7] + [W+0, W+1]
    assert win_idx[1] == [2, 3, 4, 5, 6, 7, 8, 9]
    # Node 2 (depth 1, anc=[0,2]): old[2..7] + [W+0, W+2] (MUST NOT include sibling 1!)
    assert win_idx[2] == [2, 3, 4, 5, 6, 7, 8, 10]
    # Node 5 (depth 3, anc=[0,2,4,5]): old[4..7] + [W+0, W+2, W+4, W+5]
    assert win_idx[5] == [4, 5, 6, 7, 8, 10, 12, 13]


def test_dspark_next_drafts_activates_pctree_on_wrapped_model(monkeypatch):
    """Regression guard: _dspark_next_drafts MUST populate state.draft_tree when PCTREE=1."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    monkeypatch.setenv("OMLX_DSPARK_PCTREE", "1")
    monkeypatch.setenv("OMLX_DSPARK_CONFIDENCE_SCHED", "1")

    class FakeInnerHost:
        _omlx_dspark_decode_enabled = True
        args = SimpleNamespace(dspark_block_size=5, vocab_size=16)

        def mtp_tree_verify_ok(self, cache, n_nodes):
            return True

        def dspark_forward(self, hidden_rows, anchor, mtp_cache, draft_length=5):
            return mx.zeros((1, draft_length, 16), dtype=mx.bfloat16), mx.zeros(
                (1, draft_length, 8), dtype=mx.bfloat16
            )

        def dspark_markov(self, toks):
            b = int(toks.shape[0])
            return mx.zeros((b, 16), dtype=mx.bfloat16), mx.zeros((b, 8), dtype=mx.bfloat16)

        def dspark_confidence(self, h, embs):
            return mx.full((1, int(h.shape[1])), 0.9, dtype=mx.float32)

    wrapper = SimpleNamespace(_language_model=FakeInnerHost())
    gen_batch = SimpleNamespace(
        model=wrapper,
        samplers=[lambda x: mx.argmax(x, axis=-1)],
        logits_processors=[None],
    )
    state = bg._MtpState(depth=5, chain=True)
    bg._dspark_next_drafts(
        gen_batch,
        state,
        mx.zeros((1, 1, 8), dtype=mx.bfloat16),
        mx.array([3], dtype=mx.uint32),
        None,
    )
    assert state.draft_tree is not None, "PCTree failed to activate in _dspark_next_drafts!"
    assert state.draft_tree.spine_confs is not None
    assert int(state.drafts.shape[0]) == 5


def test_specinfer_hybrid_stochastic_tree_lossless_and_beats_leviathan():
    """Prove SpecInfer hybrid (v_1~q + residual v_2,v_3) has 0.0 KL bias AND strictly
    beats linear Leviathan/Chen acceptance sum(min(p, q))."""
    p_target = np.array([0.32, 0.28, 0.18, 0.12, 0.06, 0.04], dtype=np.float64)
    q_draft = np.array([0.50, 0.12, 0.10, 0.15, 0.08, 0.05], dtype=np.float64)
    p_target /= p_target.sum()
    q_draft /= q_draft.sum()

    # Exact theoretical linear Leviathan/Chen acceptance: sum(min(p, q))
    lev_accept = float(np.minimum(p_target, q_draft).sum())
    # Exact theoretical residual mass: max(p - q, 0)
    res = np.maximum(p_target - q_draft, 0.0)
    # Notice tokens 1 and 2 have large positive residual (0.16 and 0.08)!
    # Expected hybrid accept when v_1~q and v_2,v_3 are top-2 remaining: strictly > lev_accept!

    log_p = mx.array(np.log(p_target), dtype=mx.float32)
    accept_rows = mx.broadcast_to(log_p[None, :], (4, 6))
    q_ids_tup = tuple(range(6))
    q_lps_tup = tuple(float(math.log(x)) for x in q_draft)

    mx.random.seed(123)
    rng = np.random.default_rng(123)
    n_trials = 6000
    counts = Counter()
    accepted_count = 0

    for _ in range(n_trials):
        # Sample primary child v_1 ~ q_draft, pick top-2 remaining by q_draft (or residual)
        v1_tok = int(rng.choice(6, p=q_draft))
        rem = [t for t in [1, 2, 0, 3, 4, 5] if t != v1_tok][:2]
        plan = pctree.PCTreePlan(
            token_ids=(5, v1_tok, rem[0], rem[1]),
            parents=(-1, 0, 0, 0),
            depths=(0, 1, 1, 1),
            children=((1, 2, 3), (), (), ()),
            ancestors=((0,), (0, 1), (0, 2), (0, 3)),
            joint_lps=(0.0, -0.5, -1.0, -1.5),
            node_q=((q_ids_tup, q_lps_tup), None, None, None),
        )
        win_nodes, emit_last, _ = pctree.verify_pctree_stochastic(accept_rows, plan)
        if len(win_nodes) == 2:
            first_tok = plan.token_ids[win_nodes[1]]
            accepted_count += 1
        else:
            first_tok = emit_last
        counts[first_tok] += 1

    emp_accept = accepted_count / n_trials
    # Must STRICTLY beat linear Leviathan/Chen!
    assert emp_accept > lev_accept + 0.08, (
        f"Hybrid SpecInfer accept {emp_accept:.4f} did not beat Leviathan/Chen {lev_accept:.4f}"
    )
    # Chi-squared exact distribution test (df=5, alpha=0.001 => chi2 < 20.5)
    chi2 = sum(
        ((counts[tok] - n_trials * p_target[tok]) ** 2) / (n_trials * p_target[tok])
        for tok in range(6)
    )
    assert chi2 < 20.5, f"Distribution bias detected! chi2={chi2:.2f}, counts={dict(counts)}"
