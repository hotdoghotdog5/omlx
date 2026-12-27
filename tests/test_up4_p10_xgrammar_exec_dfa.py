# SPDX-License-Identifier: MIT
"""Pure-CPU tests for UP4-P10: XGrammar [3]-Ring Verify Bitmask, Tier-1 GPU-Native DFA
(<= 256 states = 3.945 MiB), and T=0 lm_head Masked Argmax.

Zero GPU / Metal / MLX runtime dependency (Linux proof-fleet safe, 0 pytest.skip).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from omlx.patches.deepseek_v41.tier1_gpu_dfa import (
    K_NUM_DESCRIPTOR_SLOTS,
    K_P9_GRAMMAR_WORDS_PER_ROW,
    K_P9_INVALID_TOKEN_SENTINEL,
    K_P9_TIER1_DFA_BITMASK_BYTES,
    K_P9_TIER1_DFA_INVALID_STATE,
    K_P9_TIER1_DFA_MAX_STATES,
    K_P9_TIER1_DFA_UNCONSTRAINED_STATE,
    K_P9_VERIFY_GRAMMAR_RING_BYTES,
    K_P9_VERIFY_GRAMMAR_SLOT_BYTES,
    K_VERIFY_STAGE_CAP_M,
    K_VOCAB_SIZE,
    VerifyGrammarBitmaskRing,
    clear_stop_token_bits,
    compile_tier1_gpu_dfa,
    masked_argmax_t0,
    select_grammar_specdec_tier,
    truncate_invalid_draft_prefix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _set_bit(row_u32: np.ndarray, token_id: int) -> None:
    row_u32[token_id >> 5] |= np.uint32(1 << (token_id & 31))


def test_abi_constants_match_dspark_pack_header() -> None:
    hdr = (NATIVE_ROOT / "dspark" / "dspark_pack.h").read_text()
    abi = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text()

    assert "kP9GrammarWordsPerRow        = 4040u;" in hdr
    assert "kP9Tier1DfaMaxStates         = 256u;" in hdr
    assert "kP9VerifyGrammarSlotBytes    = kVerifyStageCapM * kP9GrammarWordsPerRow * 4u;" in hdr
    assert "kP9VerifyGrammarRingBytes    = kNumDescriptorSlots * kP9VerifyGrammarSlotBytes;" in hdr
    assert "kP9Tier1DfaBitmaskBytes      = kP9Tier1DfaMaxStates * kP9GrammarWordsPerRow * 4u;" in hdr
    assert "kP9InvalidTokenSentinel   = -1;" in abi

    assert K_P9_GRAMMAR_WORDS_PER_ROW * 32 >= K_VOCAB_SIZE
    assert K_P9_TIER1_DFA_BITMASK_BYTES == 256 * 4040 * 4 == 4_136_960
    assert K_P9_VERIFY_GRAMMAR_SLOT_BYTES == 512 * 4040 * 4 == 8_273_920
    assert K_P9_VERIFY_GRAMMAR_SLOT_BYTES % 256 == 0
    assert K_P9_VERIFY_GRAMMAR_RING_BYTES == 3 * 8_273_920 == 24_821_760
    assert abs(K_P9_VERIFY_GRAMMAR_RING_BYTES / (1024 * 1024) - 23.671875) < 1e-9
    assert abs(K_P9_TIER1_DFA_BITMASK_BYTES / (1024 * 1024) - 3.9453125) < 1e-9


def test_verify_grammar_ring_disjointness_alignment_and_stops() -> None:
    ring = VerifyGrammarBitmaskRing()
    assert ring.ring_slots == K_NUM_DESCRIPTOR_SLOTS == 3
    assert ring.cap_rows == K_VERIFY_STAGE_CAP_M == 512
    assert ring.words_per_row == K_P9_GRAMMAR_WORDS_PER_ROW == 4040
    assert ring.slot_stride_bytes == K_P9_VERIFY_GRAMMAR_SLOT_BYTES
    assert ring.total_bytes == K_P9_VERIFY_GRAMMAR_RING_BYTES

    # Verify (k+1) % 3 never collides with in-flight k % 3 across 1,000 steps
    for k in range(1000):
        s_gpu = ring.slot_index(k)
        s_cpu = ring.slot_index(k + 1)
        assert s_gpu != s_cpu
        assert ring.slot_byte_offset(k) % 256 == 0
        assert ring.slot_byte_offset(s_gpu) + ring.slot_stride_bytes <= ring.total_bytes

    # Write distinct rows into all 3 slots, verifying zero cross-slot clobber & stop bit clearing
    row0 = np.full(K_P9_GRAMMAR_WORDS_PER_ROW, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    row1 = np.full(K_P9_GRAMMAR_WORDS_PER_ROW, np.uint32(0xFFFFFFFF), dtype=np.uint32)

    stops = [0, 31, 32, 128799, 129279, 999999, -5]  # includes boundary + out-of-vocab
    ring.write_slot(0, np.stack([row0]), stop_token_ids=stops)
    ring.write_slot(1, np.stack([row1]), stop_token_ids=[10, 20])
    ring.write_slot(2, np.zeros((2, K_P9_GRAMMAR_WORDS_PER_ROW), dtype=np.uint32))

    # Slot 0: exact stop bits cleared, non-stop bits preserved, padding rows zeroed
    s0 = ring.read_slot(0, 1)[0]
    for tid in (0, 31, 32, 128799, 129279):
        assert ((int(s0[tid >> 5]) >> (tid & 31)) & 1) == 0
    for tid in (1, 10, 20, 30, 33, 129278):
        assert ((int(s0[tid >> 5]) >> (tid & 31)) & 1) == 1
    assert np.all(ring.read_slot(0)[1:] == 0)

    # Slot 1 untouched by Slot 0 and Slot 2 writes
    s1 = ring.read_slot(1, 1)[0]
    assert ((int(s1[0]) >> 0) & 1) == 1
    assert ((int(s1[0]) >> 10) & 1) == 0
    assert ((int(s1[0]) >> 20) & 1) == 0

    # Slot 2 completely empty
    assert np.all(ring.read_slot(2, 2) == 0)

    # Reject bad row count / width
    with pytest.raises(ValueError):
        ring.write_slot(0, np.zeros((513, K_P9_GRAMMAR_WORDS_PER_ROW), dtype=np.uint32))
    with pytest.raises(ValueError):
        ring.write_slot(0, np.zeros((1, 4039), dtype=np.uint32))


def test_clear_stop_token_bits_idempotent_and_validation() -> None:
    row = np.full(K_P9_GRAMMAR_WORDS_PER_ROW, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    clear_stop_token_bits(row, [7, 128, 129279])
    snap = row.copy()
    clear_stop_token_bits(row, [7, 128, 129279])
    assert np.array_equal(row, snap)
    assert ((int(row[0]) >> 7) & 1) == 0
    assert ((int(row[4]) >> 0) & 1) == 0
    assert ((int(row[129279 >> 5]) >> (129279 & 31)) & 1) == 0
    assert ((int(row[0]) >> 6) & 1) == 1

    with pytest.raises(ValueError):
        clear_stop_token_bits(row.astype(np.int32), [7])


def test_tier1_dfa_compilation_exact_parity_vs_reference() -> None:
    # Structured JSON-like DFA: '{"ok":true}' / '{"ok":false}' plus wildcard string branch
    # States: 0='{', 1='"', 2='ok', 3='"', 4=':', 5=(true->6 | false->6 | open_str->7),
    #         6='}' (accepting=8), 7=wildcard string body (self-loop via default_next, '"'->6), 8=accepting
    transitions = [
        {10: 1},
        {11: 2},
        {12: 3},
        {13: 4},
        {14: 5},
        {20: 6, 21: 6, 22: 7},
        {30: 8},
        {23: 6},  # default_next=7 allows any non-stop token inside string body
        {},       # accepting terminal state
    ]
    default_next = [None, None, None, None, None, None, None, 7, None]
    stops = [0, 129279]
    res = compile_tier1_gpu_dfa(
        transitions,
        start_state=0,
        accepting_states=[8],
        default_next=default_next,
        stop_token_ids=stops,
    )
    assert res.mode == "tier1_gpu_dfa"
    assert res.dfa is not None
    dfa = res.dfa
    assert dfa.num_states == 9
    assert dfa.bitmask_table_bytes == K_P9_TIER1_DFA_BITMASK_BYTES == 4_136_960
    assert dfa.state_bitmasks.shape == (K_P9_TIER1_DFA_MAX_STATES, K_P9_GRAMMAR_WORDS_PER_ROW)
    assert select_grammar_specdec_tier(9) == "tier1_gpu_dfa"
    assert select_grammar_specdec_tier(256) == "tier1_gpu_dfa"

    # Reference transition function
    def ref_step(st: int, tok: int) -> int:
        if tok in stops or not (0 <= tok < K_VOCAB_SIZE):
            return K_P9_TIER1_DFA_INVALID_STATE
        if tok in transitions[st]:
            return transitions[st][tok]
        dn = default_next[st]
        return dn if dn is not None else K_P9_TIER1_DFA_INVALID_STATE

    # Verify exact parity across deterministic, branching, wildcard, stop, and dead transitions
    seqs = [
        [10, 11, 12, 13, 14, 20, 30],
        [10, 11, 12, 13, 14, 21, 30],
        [10, 11, 12, 13, 14, 22, 500, 12345, 23, 30],
        [10, 11, 12, 13, 14, 22, 0],  # stop token blocked inside wildcard!
        [10, 999],                    # invalid token -> dead state
    ]
    for seq in seqs:
        s_dfa = dfa.start_state
        s_ref = 0
        for tok in seq:
            assert dfa.is_token_allowed(s_dfa, tok) == (ref_step(s_ref, tok) != K_P9_TIER1_DFA_INVALID_STATE)
            s_dfa = dfa.step_state(s_dfa, tok)
            s_ref = ref_step(s_ref, tok)
            assert s_dfa == s_ref
            if s_dfa == K_P9_TIER1_DFA_INVALID_STATE:
                break

    # Dead state bitmask fill is all-zero (fail-closed -> sentinel -1!)
    dead_mask = dfa.fill_bitmask_row(K_P9_TIER1_DFA_INVALID_STATE)
    assert np.all(dead_mask == 0)

    # Unconstrained sentinel allows full vocab
    unc_mask = dfa.fill_bitmask_row(K_P9_TIER1_DFA_UNCONSTRAINED_STATE)
    assert int(unc_mask[0]) == 0xFFFFFFFF
    assert int(unc_mask[K_P9_GRAMMAR_WORDS_PER_ROW - 1]) == 0xFFFFFFFF


def test_tier1_dfa_max_256_and_tier2_fallback() -> None:
    # Exactly 256 states fits Tier-1 GPU-native DFA
    trans_256 = [{(i + 1) % 256: (i + 1) % 256} for i in range(256)]
    res_256 = compile_tier1_gpu_dfa(trans_256, start_state=0, accepting_states=[255])
    assert res_256.mode == "tier1_gpu_dfa"
    assert res_256.dfa is not None
    assert res_256.dfa.num_states == 256
    assert res_256.dfa.bitmask_table_bytes == 4_136_960
    assert res_256.dfa.step_state(254, 255) == 255
    assert res_256.dfa.step_state(255, 0) == 0

    # 257 states cleanly falls back to Tier-2 unmasked draft + [3]-ring verify + CPU truncation
    trans_257 = [{1: (i + 1) % 257} for i in range(257)]
    res_257 = compile_tier1_gpu_dfa(trans_257, start_state=0)
    assert res_257.mode == "tier2_verify_ring_truncate"
    assert res_257.dfa is None
    assert "257" in res_257.fallback_reason
    assert select_grammar_specdec_tier(257) == "tier2_verify_ring_truncate"
    assert select_grammar_specdec_tier(0) == "tier2_verify_ring_truncate"

    # Verify CPU prefix truncation (R_b = j + 1) for Tier-2 mu^proj fallback
    allowed_seq = [11, 22, 33]
    cursor = {"i": 0}

    def accept(tok: int) -> bool:
        if cursor["i"] < len(allowed_seq) and tok == allowed_seq[cursor["i"]]:
            cursor["i"] += 1
            return True
        return False

    valid_prefix, r_b = truncate_invalid_draft_prefix([11, 22, 999, 33, 44], accept)
    assert valid_prefix == [11, 22]
    assert r_b == 3


def test_t0_masked_argmax_parity_and_empty_mask_sentinel() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 3.0, size=K_VOCAB_SIZE).astype(np.float32)
    # Place huge disallowed spikes including BOS 0!
    logits[0] = 1000.0
    logits[500] = 500.0
    logits[70000] = 123.0

    # Only tokens {10, 42, 129279} allowed; tie between 42 and 129279 -> lowest id 42 wins!
    logits[10] = 1.5
    logits[42] = 7.25
    logits[129279] = 7.25
    mask = np.zeros(K_P9_GRAMMAR_WORDS_PER_ROW, dtype=np.uint32)
    for t in (10, 42, 129279):
        _set_bit(mask, t)

    tok, val = masked_argmax_t0(logits, mask)
    assert tok == 42
    assert val == pytest.approx(7.25)

    # Disallow 42 -> 129279 wins
    clear_stop_token_bits(mask, [42])
    tok2, val2 = masked_argmax_t0(logits, mask)
    assert tok2 == 129279
    assert val2 == pytest.approx(7.25)

    # All-zero mask -> MUST return kP9InvalidTokenSentinel (-1), NEVER BOS 0!
    empty_mask = np.zeros(K_P9_GRAMMAR_WORDS_PER_ROW, dtype=np.uint32)
    tok_e, val_e = masked_argmax_t0(logits, empty_mask)
    assert tok_e == K_P9_INVALID_TOKEN_SENTINEL == -1
    assert tok_e != 0
    assert val_e == float("-inf")

    # Allowed tokens all NaN/-inf -> MUST return -1, NEVER BOS 0!
    bad_logits = np.full(K_VOCAB_SIZE, np.float32(-np.inf), dtype=np.float32)
    bad_logits[12] = np.float32(np.nan)
    bad_logits[0] = np.float32(99.0)  # BOS 0 disallowed
    one_mask = np.zeros(K_P9_GRAMMAR_WORDS_PER_ROW, dtype=np.uint32)
    _set_bit(one_mask, 12)
    tok_b, val_b = masked_argmax_t0(bad_logits, one_mask)
    assert tok_b == -1
    assert val_b == float("-inf")


def test_native_source_wiring_contracts() -> None:
    p7 = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    p7_h = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text()
    p7_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    p9 = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text()
    p9_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text()
    fwd_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.h").read_text()
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text()
    eng_py = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()

    # p7 masked argmax kernels: all 4 mt1..mt4 + bm128 variants & sentinel -1 (no BOS 0!)
    assert "P7_DEF_BM64_8SG_FUSED(1)" in p7
    assert "P7_DEF_BM64_8SG_FUSED(2)" in p7
    assert "P7_DEF_BM64_8SG_FUSED(3)" in p7
    assert "P7_DEF_BM64_8SG_FUSED(4)" in p7
    assert "p7_head_sz12_bm64_8sg_mt##MT##_fused_masked(" in p7
    for mt in (1, 2, 3, 4):
        sym = f"p7_head_sz12_bm64_8sg_mt{mt}_fused_masked"
        assert sym in p7_mm, f"Missing {sym} in head_embed_engram_dispatch.mm"
    assert "p7_head_sz12_bm128_8sg_1iter_fused_masked" in p7
    assert "p7_head_sz12_bm128_64_asym_8sg_fused_masked" in p7
    assert "p7_head_sz12_bm128_8sg_2iter_fused_masked" in p7
    assert "kP9InvalidTokenSentinel" in p7
    assert "grammar_bitmask_gpu_addr" in p7_h and "grammar_bitmask_gpu_addr" in p7_mm

    # p9 masked filter & Tier-1 DFA kernels & sentinel -1 (no BOS 0 on !isfinite(z_max) or inverse-CDF fallback!)
    assert "kernel void p9_filter_logits_row_masked(" in p9
    assert "kernel void p9_tier1_dfa_fill_bitmask(" in p9
    assert "kernel void p9_tier1_dfa_advance_state(" in p9
    assert "cur_tok[r] = kP9InvalidTokenSentinel;" in p9
    assert re.search(r"out_tok\[r\]\s*=\s*kP9InvalidTokenSentinel;", p9)

    # Audit Fix #1: p9_tg_sample_inverse_cdf uses bi = 0xFFFFFFFFu + isfinite guards + kP9InvalidTokenSentinel
    cdf_start = p9.index("static inline int32_t p9_tg_sample_inverse_cdf(")
    cdf_end = p9.index("kernel void p9_dspark_verify_reject_sample(")
    cdf_src = p9[cdf_start:cdf_end]
    assert "uint bi = 0xFFFFFFFFu;" in cdf_src
    assert "uint bi = 0u;" not in cdf_src
    assert "isfinite(val) && (val > bv || (val == bv && v < bi))" in cdf_src
    assert "isfinite(sm)" in cdf_src
    assert "isfinite(gm)" in cdf_src
    assert "kP9InvalidTokenSentinel" in cdf_src
    assert "(gi == 0xFFFFFFFFu) ? 0" not in cdf_src

    # Audit Fix #1b: p9_dspark_verify_reject_sample guards negative sentinels & ORs kP9ReadoutFlagEmptyMask
    rej_start = p9.index("kernel void p9_dspark_verify_reject_sample(")
    rej_end = p9.index("static inline uint p9_f32_to_ordered_u32(")
    rej_src = p9[rej_start:rej_end]
    assert "sh_last_tok[0] = kP9InvalidTokenSentinel;" in rej_src
    for guard in ("if (ttok < 0)", "if (bonus < 0)", "if (res_tok < 0)", "if (bonus_tok < 0)"):
        assert guard in rej_src, f"Missing {guard} in p9_dspark_verify_reject_sample"
    assert rej_src.count("kP9ReadoutFlagEmptyMask") >= 4
    assert "dtok >= 0 && isfinite(tv) && isfinite(dv)" in rej_src

    # Audit Fix #2: verify_grammar_bitmask_ring preserves bytes on scratch realloc (memset 0xFF only on initial alloc)
    assert "ns.verify_grammar_bitmask_ring = mk(size_t(kP9VerifyGrammarRingBytes));" in exec_mm
    ring_idx = exec_mm.index("ns.verify_grammar_bitmask_ring = mk(")
    ring_block = exec_mm[ring_idx : ring_idx + 1200]
    assert "scratch.verify_grammar_bitmask_ring != nil" in ring_block
    assert "std::memcpy(" in ring_block
    assert "scratch.verify_grammar_bitmask_ring.contents" in ring_block
    assert "else {" in ring_block and "0xFF" in ring_block

    # Audit Fix #3: fail-closed use_grammar_mask when !use_fused_head
    assert 'res.error = "use_grammar_mask requires fused_argmax_lse path";' in exec_mm
    assert "if (req.use_grammar_mask)" in exec_mm
    assert "upload_verify_grammar_bitmask" in exec_mm
    assert "upload_tier1_dfa_table" in exec_mm

    # Audit Fix #4: empty_mask surfaced end-to-end across C++ header, exec, pybind ext, and Python engine
    assert "bool empty_mask = false;" in fwd_h
    assert "out.empty_mask = (ro.status_flags & kP9ReadoutFlagEmptyMask) != 0u;" in exec_mm
    assert 'd["empty_mask"] = r.empty_mask;' in ext_mm
    assert '"empty_mask": bool(res.get("empty_mask", False)),' in eng_py

    # Audit Fix #5 & #6: Tier-1 DFA realloc residency detach, CSR monotonicity, B<=32 guard, dead var removed
    assert "upload_tier1_dfa_table" in p9_mm
    assert "p9_tier1_dfa_fill_bitmask" in p9_mm
    assert "p9_tier1_dfa_advance_state" in p9_mm
    assert "(void)ring;" not in p9_mm
    assert "num_edges > size_t(UINT32_MAX)" in p9_mm
    assert "row_offsets_u32 must be monotonic and <= num_edges" in p9_mm
    assert "trans_tok_ids_u32 must be strictly ascending per state" in p9_mm
    assert "removeAllocation:old_alloc" in p9_mm
    assert "impl_->owned_allocs.erase(it);" in p9_mm
    assert "impl_->attached_dspark_bytes - old_len" in p9_mm
    assert "params.B == 0u || params.B > kP9DsparkMaxReadoutB" in p9_mm

    # Atomic two-phase upload_tier1_dfa_table: Phase 1 allocates & attaches ALL buffers before any memset/memcpy
    up_start = p9_mm.index("bool DsparkQ4Dispatcher::upload_tier1_dfa_table(")
    up_end = p9_mm.index("void DsparkQ4Dispatcher::clear_tier1_dfa_table()")
    up_src = p9_mm[up_start:up_end]
    assert "pending_bufs" in up_src
    assert "rollback_pending(" in up_src
    assert "impl_->dfa_num_edges = 0u;" in up_src
    p1_alloc_idx = up_src.index("alloc_shared_untracked(impl_->device")
    p1_attach_idx = up_src.index("impl_->attach_locked(nb, nb_bytes, error_out)")
    p2_swap_idx = up_src.index("*specs[i].slot = pending_bufs[i];")
    p2_memset_idx = up_src.index("std::memset(slot.contents, 0, slot.length);")
    p2_memcpy_idx = up_src.index("std::memcpy(slot.contents, specs[i].src")
    assert p1_alloc_idx < p1_attach_idx < p2_swap_idx < p2_memset_idx < p2_memcpy_idx
    assert up_src.count("std::memcpy(") == 1
    assert "(void)use_view;" not in ext_mm

    # v41_metal41_ext.mm exports
    for sym in (
        "kP9GrammarWordsPerRow",
        "kP9VerifyGrammarRingBytes",
        "kP9Tier1DfaMaxStates",
        "kP9Tier1DfaBitmaskBytes",
        "upload_verify_grammar_bitmask",
        "verify_grammar_bitmask_ring_info",
        "upload_tier1_dfa_table",
        "use_tier1_dfa",
    ):
        assert sym in ext_mm, f"Missing {sym} in v41_metal41_ext.mm"

    # metal41_engine.py wiring + 2-D bitmask_u32 shape[0] == num_rows check
    for sym in (
        "def upload_verify_grammar_bitmask(",
        "def verify_grammar_bitmask_ring_info(",
        "def upload_tier1_dfa_table(",
        "use_tier1_dfa",
        "use_grammar_mask",
        "int(arr.shape[0]) != int(num_rows)",
    ):
        assert sym in eng_py, f"Missing {sym} in metal41_engine.py"


def test_metal41_engine_upload_bitmask_validates_2d_row_count() -> None:
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    class _DummyIntegrated:
        def is_ready(self) -> bool:
            return True

        def upload_verify_grammar_bitmask(self, cb_ring_idx, flat, num_rows, words_per_row):
            return {"ok": True, "cb_ring_idx": cb_ring_idx, "len": int(flat.size), "num_rows": num_rows}

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = _DummyIntegrated()

    bad = np.ones((3, K_P9_GRAMMAR_WORDS_PER_ROW), dtype=np.uint32)
    with pytest.raises(ValueError, match=r"\(2, 4040\)"):
        eng.upload_verify_grammar_bitmask(0, bad, num_rows=2)

    good = np.ones((2, K_P9_GRAMMAR_WORDS_PER_ROW), dtype=np.uint32)
    res = eng.upload_verify_grammar_bitmask(1, good, num_rows=2, stop_token_ids=[5])
    assert res["ok"] is True
    assert res["num_rows"] == 2
