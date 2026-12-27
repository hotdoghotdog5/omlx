# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe unit tests for UP5-P5 hybrid compositor, grammar, and residency fixes."""

from __future__ import annotations

import importlib
import importlib.metadata
import pathlib
import sys
import types

import numpy as np
import pytest

from omlx.speculative.up5 import (
    BITMASK_UNCONSTRAINED_IDX,
    BITMASK_V41_BYTES_PER_NODE,
    BITMASK_V41_MAX_STEP_BYTES,
    BITMASK_V41_VOCAB,
    P9_READOUT_FLAG_EMPTY_MASK,
    CanonicalBpeFsmDrafter,
    DrafterBackendKind,
    DrafterCapabilities,
    DrafterExecutionMode,
    DraftProposalEdge,
    DraftProposalTree,
    HybridArchitecture,
    HybridCompositorConfig,
    HybridCompositorRouter,
    NeuralBlockDrafterAdapter,
    StepContext,
    SuffixMatchDrafter,
    UnifiedBlockDrafterProtocol,
    apply_stop_token_mask_guarded,
    build_arch_a_graft_splice_tree,
    compile_structural_tag_ebnf,
    compute_exact_lse_and_probs_fp64,
    deduplicate_bitmask_rows,
    extract_lossless_gaad_tokens,
    is_arch_b1_allowed,
    mark_grammar_max_tokens,
    preintersect_graft_chain,
    sample_projected_grammar_exact,
    structural_tag_has_max_tokens,
    trim_spec_tokens_keep_first_rejected,
    validate_graft_tree_invariants,
    validate_max_tokens_tree_guard,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_xgrammar():
    from omlx._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    return xgr


def _load_grammar_module_linux_safe(monkeypatch: pytest.MonkeyPatch):
    """Import ``omlx.api.grammar`` without requiring macOS MLX."""
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")

    class _FakeArray:
        def __init__(self, data):
            self._arr = np.asarray(data)

        def tolist(self):
            return self._arr.tolist()

        def __len__(self):
            return int(self._arr.shape[0])

        def __getitem__(self, idx):
            return self._arr[idx]

    fake_core.array = _FakeArray
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    # Stub apply_token_bitmask_mlx only if absent / needs mlx.
    fake_apply_mod = types.ModuleType("xgrammar.kernels.apply_token_bitmask_mlx")

    def _apply_mask_cpu(bitmask, logits, vocab_size):
        bm = np.asarray(bitmask._arr if isinstance(bitmask, _FakeArray) else bitmask, dtype=np.int32)
        lg = np.asarray(
            logits._arr if isinstance(logits, _FakeArray) else logits, dtype=np.float64
        ).copy()
        words = bm.view(np.uint32).reshape(-1)
        idx = np.arange(vocab_size, dtype=np.int64)
        allowed = ((words[idx // 32] >> (idx % 32)) & 1).astype(bool)
        lg[~allowed] = -np.inf
        return _FakeArray(lg)

    fake_apply_mod.apply_token_bitmask_mlx = _apply_mask_cpu
    monkeypatch.setitem(sys.modules, "xgrammar.kernels.apply_token_bitmask_mlx", fake_apply_mod)

    sys.modules.pop("omlx.api.grammar", None)
    return importlib.import_module("omlx.api.grammar")


def _make_neural_adapter(
    *,
    backend: DrafterBackendKind = DrafterBackendKind.DFLY2,
    has_hc: bool = False,
    supports_mode_1a: bool = True,
    supports_mode_2a: bool = False,
    tokens: tuple[int, ...] = (10, 11),
) -> NeuralBlockDrafterAdapter:
    caps = DrafterCapabilities(
        backend=backend,
        max_block_size=16,
        has_hidden_correction=has_hc,
        supports_mode_1a=supports_mode_1a,
        supports_mode_2a=supports_mode_2a,
    )

    def _propose(ctx: StepContext, budget: int) -> DraftProposalTree:
        root = ctx.prefix_tokens[-1] if ctx.prefix_tokens else 0
        edges = [
            DraftProposalEdge(
                node_id=i + 1,
                parent_id=i,
                token_id=tok,
                depth=i + 1,
                source=backend,
                log_prob=-0.1 * (i + 1),
                is_graft_det=False,
                is_spine_first=(i == 0),
            )
            for i, tok in enumerate(tokens[:budget])
        ]
        return DraftProposalTree(
            root_token=root,
            edges=edges,
            source_tag=backend.value,
            kv_ring_tax_ms=0.35,
            mode=ctx.requested_mode,
        )

    return NeuralBlockDrafterAdapter(caps, _propose)


# ---------------------------------------------------------------------------
# 1. UnifiedBlockDrafterProtocol, Arch A, Arch C, Arch B1 gating
# ---------------------------------------------------------------------------


def test_unified_protocol_and_arch_c_bypass_zero_kv_ring_tax():
    neural = _make_neural_adapter(tokens=(20, 21))
    sam = SuffixMatchDrafter(backend=DrafterBackendKind.SAM_64K, ngram_order=4)
    sa = SuffixMatchDrafter(backend=DrafterBackendKind.SA_256K_F1, ngram_order=4)
    bpe = CanonicalBpeFsmDrafter(lambda _pref, b: [70, 71, 72][:b], min_p_canon=0.80)

    for impl in (neural, sam, sa, bpe):
        assert isinstance(impl, UnifiedBlockDrafterProtocol)

    # Seed repeated code sequence in SAM so Arch C triggers with 0.00 ms DFly2 KV-ring tax.
    history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    sam.ingest_corpus(slot_id=3, tokens=history)

    router = HybridCompositorRouter(neural, sam_64k=sam, sa_256k_f1=sa, canonical_bpe_fsm=bpe)
    ctx = StepContext(slot_id=3, prefix_tokens=[1, 2, 3, 4], p_canon=0.50)
    plan = router.route_and_compose(ctx, budget_tokens=6)

    assert plan.arch == HybridArchitecture.ARCH_C_MODE_A_BYPASS
    assert plan.neural_invoked is False
    assert plan.has_zero_kv_ring_tax is True
    assert plan.kv_ring_tax_ms == 0.0
    assert [e.token_id for e in plan.tree.edges] == [5, 6, 7, 8, 9, 10]
    assert all(e.is_graft_det for e in plan.tree.edges)


def test_arch_a_preintersects_forbidden_grafts_and_falls_back_cleanly():
    neural = _make_neural_adapter(tokens=(10, 11))
    # Active grammar L_u allows {10, 11, 50}, then after 50 allows only {60}, forbidding 99.
    def mask_fn(prefix):
        m = np.zeros(128, dtype=bool)
        if tuple(prefix) == (1, 2, 3, 4):
            m[[10, 50]] = True
        elif tuple(prefix) == (1, 2, 3, 4, 10):
            m[[11]] = True
        elif tuple(prefix) == (1, 2, 3, 4, 50):
            m[[60]] = True
        else:
            m[[10]] = True
        return m

    kept, dropped = preintersect_graft_chain([1, 2, 3, 4], [50, 99, 77], mask_fn)
    assert kept == [50]
    assert dropped == 2

    res = build_arch_a_graft_splice_tree(
        [1, 2, 3, 4],
        neural.propose_block(StepContext(slot_id=0, prefix_tokens=[1, 2, 3, 4]), 4),
        [(DrafterBackendKind.CANONICAL_BPE_FSM, [50, 99, 77])],
        mask_fn=mask_fn,
    )
    validate_graft_tree_invariants([1, 2, 3, 4], res.tree, mask_fn=mask_fn)
    assert res.retained_graft_edges == 1
    assert res.dropped_illegal_graft_edges == 2
    assert res.all_grafts_dropped_fallback is False
    graft_edges = [e for e in res.tree.edges if e.source == DrafterBackendKind.CANONICAL_BPE_FSM]
    assert len(graft_edges) == 1
    assert graft_edges[0].token_id == 50
    assert graft_edges[0].is_graft_det is True

    # All-illegal graft drops cleanly back to masked neural tree.
    all_bad = build_arch_a_graft_splice_tree(
        [1, 2, 3, 4],
        neural.propose_block(StepContext(slot_id=0, prefix_tokens=[1, 2, 3, 4]), 4),
        [(DrafterBackendKind.SAM_64K, [99, 98])],
        mask_fn=mask_fn,
    )
    assert all_bad.all_grafts_dropped_fallback is True
    assert all_bad.retained_graft_edges == 0
    assert [e.token_id for e in all_bad.tree.edges] == [10, 11]


def test_arch_b1_strictly_gated_to_legacy_mode2a_hc_probe():
    lc_only = _make_neural_adapter(has_hc=False, supports_mode_1a=True, supports_mode_2a=False)
    hc_legacy = _make_neural_adapter(has_hc=True, supports_mode_1a=False, supports_mode_2a=True)

    assert is_arch_b1_allowed(
        lc_only.capabilities, DrafterExecutionMode.MODE_1A_PARALLEL_LC, allow_legacy_mode2a_probe=True
    ) is False
    assert is_arch_b1_allowed(
        hc_legacy.capabilities, DrafterExecutionMode.MODE_2A_SEQUENTIAL_HC, allow_legacy_mode2a_probe=False
    ) is False
    assert is_arch_b1_allowed(
        hc_legacy.capabilities, DrafterExecutionMode.MODE_2A_SEQUENTIAL_HC, allow_legacy_mode2a_probe=True
    ) is True

    router_b1 = HybridCompositorRouter(
        hc_legacy,
        config=HybridCompositorConfig(allow_legacy_arch_b1_probe=True),
    )
    plan = router_b1.route_and_compose(
        StepContext(
            slot_id=0,
            prefix_tokens=[1, 2],
            requested_mode=DrafterExecutionMode.MODE_2A_SEQUENTIAL_HC,
        ),
        budget_tokens=4,
    )
    assert plan.arch == HybridArchitecture.ARCH_B1_LEGACY_MODE2A_PROBE


# ---------------------------------------------------------------------------
# 2. Exact mu_proj L1 < 1e-12, vLLM#61383 FP64 LSE, #62818, #74201 GaaD
# ---------------------------------------------------------------------------


def test_mu_proj_mask_before_top_p_l1_exact():
    raw_probs = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float64)
    logits = np.log(raw_probs)
    legal = np.array([False, True, True, True], dtype=bool)

    _, probs_correct = compute_exact_lse_and_probs_fp64(
        logits, legal, temperature=1.0, top_p=0.75
    )
    expected = np.array([0.0, 0.6, 0.4, 0.0], dtype=np.float64)
    assert float(np.sum(np.abs(probs_correct - expected))) < 1e-12

    # Prove wrong order (top_p before mask) creates L1 = 0.8000 bias!
    _, pre_top_p = compute_exact_lse_and_probs_fp64(logits, None, temperature=1.0, top_p=0.75)
    wrong = np.where(legal, pre_top_p, 0.0)
    wrong /= np.sum(wrong)
    assert abs(float(np.sum(np.abs(wrong - expected))) - 0.8) < 1e-12


def test_vllm_61383_fp64_lse_and_degenerate_masked_fallback():
    # Token 0 is illegal BOS; FP32 LSE collapses to 25.0 and zeros residual!
    draft_logits = np.array([11.0, 25.0, -100.0], dtype=np.float32)
    target_logits = np.array([10.0, 25.0, -100.0], dtype=np.float32)
    legal_all = np.array([True, True, True], dtype=bool)

    lse_d, q = compute_exact_lse_and_probs_fp64(draft_logits, legal_all)
    assert lse_d > 25.0
    res = sample_projected_grammar_exact(target_logits, draft_logits, legal_all, u01=0.5)
    assert res.selected_token in (0, 1)
    assert res.status_flags == 0
    assert float(np.sum(np.abs(res.residual_fp64))) > 0.0
    assert np.isclose(float(np.sum(q)), 1.0, atol=1e-14)

    # Exact p == q degenerate case MUST use eager masked target argmax fallback (NEVER BOS 0!).
    legal_no_bos = np.array([False, True, True], dtype=bool)
    deg = sample_projected_grammar_exact(
        np.array([50.0, 1.0, 10.0]),
        np.array([50.0, 1.0, 10.0]),
        legal_no_bos,
    )
    assert deg.used_masked_fallback is True
    assert deg.selected_token == 2
    assert deg.status_flags == 0

    # Empty legal mask MUST return -1 + P9_READOUT_FLAG_EMPTY_MASK (== 1 << 2 = 4 per abi.h:144).
    assert P9_READOUT_FLAG_EMPTY_MASK == 4
    empty = sample_projected_grammar_exact(
        np.array([5.0, 2.0, 1.0]),
        None,
        np.array([False, False, False], dtype=bool),
    )
    assert empty.selected_token == -1
    assert empty.status_flags == 4

    # temperature == 0.0 must emit exact greedy one-hot strictly AFTER grammar masking.
    _, greedy_probs = compute_exact_lse_and_probs_fp64(
        np.array([50.0, 1.0, 10.0]),
        legal_no_bos,
        temperature=0.0,
    )
    assert np.array_equal(greedy_probs, np.array([0.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="temperature"):
        compute_exact_lse_and_probs_fp64(
            np.array([1.0, 2.0, 3.0]), legal_all, temperature=-0.5
        )


def test_vllm_62818_trim_and_74201_gaad_utf8_guard():
    acc, first_rej = trim_spec_tokens_keep_first_rejected([10, 11, 12, 13], 2, bonus_token=99)
    assert acc == [10, 11]
    assert first_rej == 12

    acc_all, bonus = trim_spec_tokens_keep_first_rejected([10, 11], 2, bonus_token=99)
    assert acc_all == [10, 11]
    assert bonus == 99

    class _FakeMatcher:
        def __init__(self, jf):
            self._jf = jf

        def find_jump_forward_string(self):
            return self._jf

        def find_jump_forward_tokens(self):
            return [999]

    # Re-tokenizes via HF BPE and drops unstable trailing merge boundary.
    res = extract_lossless_gaad_tokens(
        _FakeMatcher('{"a": "'),
        encode_bpe_fn=lambda s: [ord(ch) for ch in s],
        drop_trailing_boundary=True,
    )
    assert res.re_tokenized_from_bpe is True
    assert res.dropped_trailing_boundary is True
    assert res.tokens == [ord(ch) for ch in '{"a": ']

    # Split 2-byte UTF-8 sequence (xgrammar#1012) safely truncates before partial byte 0xC3.
    res_utf8 = extract_lossless_gaad_tokens(
        _FakeMatcher(b"ok\xc3"),
        encode_bpe_fn=lambda s: [ord(ch) for ch in s],
        drop_trailing_boundary=False,
    )
    assert res_utf8.utf8_truncated is True
    assert res_utf8.raw_text == "ok"
    assert res_utf8.tokens == [ord("o"), ord("k")]


# ---------------------------------------------------------------------------
# 3. Live xgrammar 0.2.9: vllm#68990 GrammarFormat EBNF + #1169 ban
# ---------------------------------------------------------------------------


def test_live_xgrammar_029_grammar_format_ebnf_restores_jump_forward():
    xgr = _load_xgrammar()
    assert importlib.metadata.version("xgrammar") == "0.2.9"

    vocab = ["{", "}", '"', ":", ",", " ", "a", "b", "x", "1", "2", "3", "<tool>", "</tool>", "<eos>"]
    ti = xgr.TokenizerInfo(vocab, vocab_size=len(vocab), stop_token_ids=[14])
    compiler = xgr.GrammarCompiler(ti)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    tag = {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "<tool>",
            "content": {"type": "json_schema", "json_schema": schema},
            "end": "</tool>",
        },
    }
    cg = compile_structural_tag_ebnf(compiler, tag, any_whitespace=False)
    matcher = xgr.GrammarMatcher(cg)
    assert matcher.find_jump_forward_string() == '<tool>{"a": "'
    assert matcher.accept_string("<tool>")
    assert matcher.find_jump_forward_string() == '{"a": "'
    assert matcher.accept_string("{")
    assert matcher.find_jump_forward_string() == '"a": "'
    assert not matcher.accept_string('  "a"')
    assert matcher.accept_string('"a": "x"')
    assert matcher.find_jump_forward_string() == ', "b": '


def test_live_xgrammar_029_1169_max_tokens_guard_and_router_fallback():
    tag = {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "<think>",
            "content": {"type": "any_text", "max_tokens": 2, "excludes": ["</think>"]},
            "end": "</think>",
        },
    }
    assert structural_tag_has_max_tokens(tag) is True
    with pytest.raises(ValueError, match="#1169"):
        validate_max_tokens_tree_guard(
            has_max_tokens=True,
            xgrammar_version="0.2.9",
            operation="traverse_draft_tree",
        )
    with pytest.raises(ValueError, match="#1169"):
        validate_max_tokens_tree_guard(
            has_max_tokens=True,
            xgrammar_version="0.2.9",
            operation="rollback",
        )

    router = HybridCompositorRouter(_make_neural_adapter(tokens=(1, 2, 3)))
    plan = router.route_and_compose(
        StepContext(slot_id=0, prefix_tokens=[0], grammar_has_max_tokens=True),
        budget_tokens=3,
    )
    assert plan.arch == HybridArchitecture.LINEAR_ONLY
    assert plan.grammar_fallback_linear is True


# ---------------------------------------------------------------------------
# 4. omlx/api/grammar.py G1-G4 fixes + bitmask dedup <= 7.890625 MiB/step
# ---------------------------------------------------------------------------


def test_grammar_py_g1_g2_g3_g4_fixes(monkeypatch: pytest.MonkeyPatch):
    xgr = _load_xgrammar()
    grammar_mod = _load_grammar_module_linux_safe(monkeypatch)

    # G4: root ::= "a" "<eos>" with stop_token_ids=[2]; stripping stop yields 0x0 without guard!
    vocab = ["a", "b", "<eos>"]
    ti = xgr.TokenizerInfo(vocab, vocab_size=len(vocab), stop_token_ids=[2])
    compiler = xgr.GrammarCompiler(ti)
    cg = compiler.compile_grammar(xgr.Grammar.from_ebnf('root ::= "a" "<eos>"'))
    proc = grammar_mod.GrammarConstraintProcessor(cg, vocab_size=len(vocab))

    assert proc.accept_token(0) is True
    assert proc._committed == 1
    assert proc.is_stopped is False

    # Call __call__ — G4 guard MUST preserve token 2 instead of emitting all-zero mask.
    import mlx.core as mx

    out_logits = proc(mx.array([0]), mx.array([0.0, 0.0, 0.0]))
    assert np.isfinite(out_logits[2])
    assert not np.isfinite(out_logits[0])
    assert not np.isfinite(out_logits[1])

    # G1: Rejected speculative token must NOT corrupt _committed or call matcher.accept_token().
    cg2 = compiler.compile_grammar(xgr.Grammar.from_ebnf('root ::= "a" "b" "<eos>"'))
    proc3 = grammar_mod.GrammarConstraintProcessor(cg2, vocab_size=len(vocab))
    proc3.sync([])
    proc3.sync([0, 0])  # tok 0 accepted, second tok 0 rejected!
    assert proc3._speculative == [(0, True), (0, False)]
    assert proc3.accept_token(1) is False
    assert proc3._committed == 1
    assert proc3.is_stopped is True

    # Direct rejected token does not advance _committed and sets is_stopped.
    proc4 = grammar_mod.GrammarConstraintProcessor(cg2, vocab_size=len(vocab))
    assert proc4.accept_token(1) is False
    assert proc4._committed == 0
    assert proc4.is_stopped is True

    # G2: advance() returns False on rejected token and stays False thereafter.
    proc5 = grammar_mod.GrammarConstraintProcessor(cg2, vocab_size=len(vocab))
    assert proc5.advance([0]) is True  # first_call=True -> False
    assert proc5.advance([1]) is False  # invalid token 1!
    assert proc5.is_stopped is True
    assert proc5.advance([0]) is False

    # G3: fork() produces independent clone + fill_draft_tree_bitmasks deduplicates safely
    # WITHOUT mutating proc6 and preserving exact per-node completion/stop-mask bits!
    proc6 = grammar_mod.GrammarConstraintProcessor(cg2, vocab_size=len(vocab))
    cloned = proc6.fork()
    assert cloned.accept_token(0) is True
    assert proc6._committed == 0
    assert cloned._committed == 1

    # Tree: node 0 (root, before "a") -> node 1 ("a") -> node 2 ("b").
    # After node 1 ("a"), legal token is "b" (bit 1); after node 2 ("b"), legal token is "<eos>" (bit 2).
    # Stop token 2 MUST remain set on the node requiring "<eos>" (G4 guard / completed node)!
    pool = proc6.fill_draft_tree_bitmasks(
        next_tok=[1, 2, -1],
        next_sib=[-1, -1, -1],
        draft_tokens=[0, 0, 1],
    )
    assert pool.bytes_used <= BITMASK_V41_MAX_STEP_BYTES
    mask_n0 = int(pool.unique_rows[int(pool.node_to_pool_idx[0]), 0])
    mask_n1 = int(pool.unique_rows[int(pool.node_to_pool_idx[1]), 0])
    mask_n2 = int(pool.unique_rows[int(pool.node_to_pool_idx[2]), 0])
    assert (mask_n0 & 0b111) == 0b001  # only token 0 ("a") legal
    assert (mask_n1 & 0b111) == 0b010  # only token 1 ("b") legal
    assert (mask_n2 & 0b111) == 0b100  # stop token 2 ("<eos>") preserved!
    # Verify proc6 was NOT mutated by fill_draft_tree_bitmasks.
    assert proc6._committed == 0
    assert proc6.is_terminated is False
    assert proc6.matcher.accept_token(0) is True

    # Verify completed node keeps stop token even when another token is also legal.
    cg_opt = compiler.compile_grammar(xgr.Grammar.from_ebnf('root ::= "a" | "a" "b"'))
    proc_opt = grammar_mod.GrammarConstraintProcessor(cg_opt, vocab_size=len(vocab))
    pool_opt = proc_opt.fill_draft_tree_bitmasks(
        next_tok=[1, -1],
        next_sib=[-1, -1],
        draft_tokens=[0, 0],
    )
    mask_opt_n1 = int(pool_opt.unique_rows[int(pool_opt.node_to_pool_idx[1]), 0])
    assert (mask_opt_n1 & 0b110) == 0b110  # both "b" (1) AND stop "<eos>" (2) allowed!

    # G3 + #1169: marked max_tokens grammar MUST raise on fill_draft_tree_bitmasks!
    cg_mt = mark_grammar_max_tokens(compiler.compile_grammar(xgr.Grammar.from_ebnf('root ::= "a"')), enabled=True)
    proc_mt = grammar_mod.GrammarConstraintProcessor(cg_mt, vocab_size=len(vocab))
    with pytest.raises(ValueError, match="#1169"):
        proc_mt.fill_draft_tree_bitmasks([1, -1], [-1, -1], [0, 0])

    # Pure G4 helper check with padded high bits set to 1.
    row = np.full(1, -1, dtype=np.int32)
    row[0] = 0b11111100  # only bit 2 legal inside vocab_size=3, bits 3..7 padding!
    guarded, triggered = apply_stop_token_mask_guarded(
        row, [2], vocab_size=3, is_completed=False
    )
    assert triggered is True
    assert int(guarded[0]) == int(row[0])


def test_bitmask_dedup_pool_cap_512_nodes_v41_vocab():
    assert BITMASK_V41_VOCAB == 129_280
    assert BITMASK_V41_BYTES_PER_NODE == 16_160
    assert BITMASK_V41_MAX_STEP_BYTES == 512 * 16_160

    width = BITMASK_V41_BYTES_PER_NODE // 4
    rows = np.full((512, width), -1, dtype=np.int32)
    rows[10:20, 0] = 0x000000FF
    rows[20:30, 0] = 0x000000FF
    need_apply = [10 <= i < 30 for i in range(512)]

    pool = deduplicate_bitmask_rows(rows, need_apply=need_apply)
    assert pool.unconstrained_nodes == 492
    assert pool.deduplicated_hits == 19
    assert pool.unique_rows.shape == (1, width)
    assert pool.bytes_used == BITMASK_V41_BYTES_PER_NODE
    assert pool.bytes_used <= BITMASK_V41_MAX_STEP_BYTES
    assert int(pool.node_to_pool_idx[0]) == BITMASK_UNCONSTRAINED_IDX
    assert int(pool.node_to_pool_idx[10]) == 0
    assert int(pool.node_to_pool_idx[29]) == 0


# ---------------------------------------------------------------------------
# 5. Zero-Dual-Residency Set 12 Swap Router & 9 Live Residency/Loader Fixes
# ---------------------------------------------------------------------------


def test_native_residency_and_loader_9_fixes_wired():
    dspark_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    ).read_text(encoding="utf-8")
    dspark_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.h"
    ).read_text(encoding="utf-8")
    arena_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.h"
    ).read_text(encoding="utf-8")
    arena_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm"
    ).read_text(encoding="utf-8")
    exec_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    fwd_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h"
    ).read_text(encoding="utf-8")
    loading_py = (REPO_ROOT / "omlx/patches/deepseek_v41/loading.py").read_text(encoding="utf-8")

    # Fix #1: No unconditional duplicate addResidencySet: in engine-hosted mode.
    assert "if (impl_->owns_queue) {\n                [impl_->queue4 addResidencySet:impl_->residency_set];\n            }" in dspark_mm

    # Fix #2: addResidencySet: strictly BEFORE requestResidency in reserve_external_set_slot.
    idx_add = arena_mm.index("[impl_->queue4 addResidencySet:rs];")
    idx_req = arena_mm.index("[rs requestResidency];", idx_add - 100)
    assert idx_add < idx_req

    # Fix #3, #4, #5: Fail-closed bool release_external_set_slot() + drain_in_flight_gpu_unlocked().
    assert "bool release_external_set_slot(" in arena_h
    assert "bool ResidencyArena::release_external_set_slot(" in arena_mm
    assert "drain_in_flight_gpu_unlocked(drain_err)" in arena_mm
    assert "alloc_ev" not in arena_mm
    assert "set_external_set_release_callback" in dspark_h
    assert "ext_release_cb(owned_ext_rs, owned_ext_bytes)" in dspark_mm
    assert "set_external_q4_drain_callback" in dspark_h

    # Fix #7: pause_heartbeat_ticks() waits on refresh_cv for in_flight_refresh_count == 0.
    assert "refresh_cv.wait(rlk" in arena_mm
    assert "in_flight_refresh_count == 0u" in arena_mm

    # Set 20 unchanged-kv_g0 rebuild-skip (never heartbeat dirty-skip!).
    assert "kv_g0_unchanged" in arena_mm

    # Fix #6, #8, #9 + explicit load_dfly2_drafter + finalize_loaded_weights() preservation.
    ext_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"
    ).read_text(encoding="utf-8")
    engine_py = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text(
        encoding="utf-8"
    )
    assert "raw_bsz > 6LL" in exec_mm
    assert "DsparkLoadRollbackGuard" in exec_mm
    assert "set_residency_mutation_guards" in exec_mm
    assert "DsparkLoadResult load_dfly2_drafter(" in fwd_h
    assert "DsparkLoadResult IntegratedForwardEngine::load_dfly2_drafter(" in exec_mm
    # Fix #3: load_dfly2_drafter acquires forward_mu + HeartbeatPauseGuard around finalize_loaded_weights.
    ld_idx = exec_mm.index("IntegratedForwardEngine::load_dfly2_drafter(")
    ld_body = exec_mm[ld_idx : ld_idx + 900]
    assert "std::lock_guard<std::mutex> step_lock(impl_->forward_mu);" in ld_body
    assert "HeartbeatPauseGuard hb_pause(impl_->runtime->arena());" in ld_body
    # Fix #4: clear residency_set before release_resources_locked() + canonical bind_residency_set order.
    assert "impl_->residency_set = nil;\n                        impl_->owns_rset = false;" in dspark_mm
    bind_idx = dspark_mm.index("void DsparkQ4Dispatcher::bind_residency_set(")
    bind_body = dspark_mm[bind_idx : bind_idx + 500]
    assert bind_body.index("endResidency") < bind_body.index("removeAllAllocations") < bind_body.index("commit")
    # Fix #2: real nanobind binding + DeepSeekV41Metal41Engine methods + direct loading.py call.
    assert '"load_dfly2_drafter"' in ext_mm
    assert "def finalize_loaded_weights(self) -> bool:" in engine_py
    assert "def load_dfly2_drafter(" in engine_py
    assert "load_dfly2_drafter=None" in loading_py
    assert "m41_engine.finalize_loaded_weights()" in loading_py
    assert 'if hasattr(m41_engine, "finalize_loaded_weights")' not in loading_py
    assert "self.attn = _nn.Module()" in loading_py
    assert 'object.__setattr__(model.language_model.layers[_l_idx].attn, "_dfly_capture_top", True)' in loading_py
