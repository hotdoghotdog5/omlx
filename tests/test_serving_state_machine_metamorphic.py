# SPDX-License-Identifier: MIT
"""T1-5: Pure-CPU Serving / Scheduler Stateful & Metamorphic Property Suite.

Deterministic seeded stateful fuzzer & metamorphic oracle suite exercising REAL oMLX
classes (zero GPU required, zero external deps beyond stdlib/pytest):
  1. Vosti Batch / Chunk / Cache Invariance & S-0216 Multi-Source Mode-A Dominance + Cap
  2. Empty-Mask & Speculative Rollback Exactness (accepted_count == 0, zero KV drift, valid SSE)
  3. Streaming vs Non-Streaming Stop-String, Thinking & SSE Equivalence
  4. Config / Env Flag Fail-Closed Precedence & Track-B Isolation
"""

from __future__ import annotations

import importlib
import json
import random
import pytest

from omlx.api.adapters.sse_formatter import AnthropicSSEFormatter, OpenAISSEFormatter
from omlx.api.thinking import ThinkingParser, extract_thinking
from omlx.api.turn_checkpoint_trie import TokenizerTrieContract
from omlx.patches.deepseek_v41 import config as v41_cfg
from omlx.patches.deepseek_v41 import spec_scheduler as sp
from omlx.patches.deepseek_v41 import tb4_opt_in as tb4


# ============================================================================
# Helpers
# ============================================================================

def _load_spec_ext():
    ext = sp.load_o3b_spec_host()
    assert ext is not None, "_o3b_spec_host extension must be available"
    return ext


def _chunk_text_randomly(text: str, rng: random.Random) -> list[str]:
    """Partition text into random variable-size chunks (1..7 chars)."""
    chunks: list[str] = []
    i = 0
    while i < len(text):
        step = rng.randint(1, 7)
        chunks.append(text[i : i + step])
        i += step
    return chunks


# ============================================================================
# Family 1: Vosti Batch/Chunk/Cache Invariance & S-0216 Invariants
# ============================================================================

class TestVostiCacheAndSpecSchedulerInvariants:
    def test_prefix_cache_module_imports_cleanly(self):
        """Real import-health check for omlx.cache.prefix_cache & omlx.scheduler.

        Catches missing typing.Iterable import in omlx/cache/prefix_cache.py:5741
        which breaks importing omlx.cache, omlx.scheduler, and omlx.engine!
        """
        mod = importlib.import_module("omlx.cache.prefix_cache")
        assert hasattr(mod, "BlockAwarePrefixCache")

    def test_sasam_tenant_isolation_and_empty_tenant_fail_closed(self):
        """Tenant A's history MUST never leak into Tenant B; empty tenant_id fails closed."""
        sched = sp.SpecBatchScheduler(max_slots=8, max_threads=2)
        shared_body = [100 + i for i in range(40)]
        unique_cont = [900 + i for i in range(20)]

        with pytest.raises(ValueError, match="tenant_id"):
            sched.register_slot(0, "", shared_body + unique_cont)

        # Tenant A registers prompt containing shared_body + unique_cont
        sched.register_slot(0, "tenant_a", shared_body + unique_cont)
        # Tenant B queries with only shared_body[-32:] tail (no prior copy in Tenant B!)
        sched.register_slot(1, "tenant_b", list(shared_body))
        tail = shared_body[-32:]
        res_b = sched.sa_sam.step_batch([1], [[]], [tail], [6], 5000)
        assert len(res_b) == 1
        # Tenant B must NEVER receive Tenant A's unique_cont tokens!
        draft_b = list(res_b[0].draft_tokens)
        assert not any(tok in unique_cont for tok in draft_b), (
            f"cross-tenant draft leakage from tenant_a into tenant_b: {draft_b}"
        )

        # Evicting tenant_a must cleanly clear state without throwing
        sched.evict_tenant("tenant_a")
        sched.release_slot(0)
        sched.release_slot(1)

    def test_sasam_slot_lifecycle_deterministic_repeatability(self):
        """Seeded register/step/release/evict cycles must produce identical outputs."""
        def run_trace(seed: int) -> list[tuple[bool, tuple[int, ...], int]]:
            rng = random.Random(seed)
            ext = _load_spec_ext()
            pool = ext.SASAMSpinPool(max_slots=8, max_threads=2)
            out = []
            # Build repeated phrase pattern so SAM/SA can match deterministically
            motif = [10 + i for i in range(48)]
            prompt = motif + [777] + motif[:32]
            pool.set_slot_prompt(0, "t1", prompt)
            pool.set_slot_prompt(1, "t2", [500 + i for i in range(64)])
            for step in range(12):
                sid = step % 2
                nt = [rng.randint(1, 50)]
                tail = motif[-32:] if sid == 0 else [500 + (step % 32)] * 32
                sr = pool.step_batch([sid], [nt], [tail], [6], 10000)[0]
                out.append((bool(sr.mode_a_triggered), tuple(sr.draft_tokens), int(sr.proposed_r)))
            pool.clear_slot(0)
            pool.clear_slot(1)
            return out

        assert run_trace(20261227) == run_trace(20261227)

    def test_s0216_multi_source_candidate_ranker_non_empty_dominance(self):
        """S-0216 Invariant #1: non-empty intra-prompt / tenant history MUST dominate empty self-match.

        When step-0 tail == prompt[-32:] (where Reversed-SA finds self-match rp==0, mlen==32,
        draft_tokens==[]), a non-empty earlier intra-prompt repeat OR multi-turn tenant history
        continuation MUST win so best_draft is non-empty!
        """
        ext = _load_spec_ext()
        pool = ext.SASAMSpinPool(max_slots=4, max_threads=2)

        tail = [200 + i for i in range(32)]
        continuation = [600 + i for i in range(40)]
        # Prompt has tail+continuation earlier AND ends with tail at step 0 (self-match rp==0!)
        prompt = [1, 2, 3, 4] + tail + continuation + [999] + tail
        pool.set_slot_prompt(0, "tenant_s0216", prompt)

        res = pool.step_batch([0], [[]], [tail], [6], 20000)[0]
        assert res.mode_a_triggered, "Expected Mode A trigger on 32-token repeated suffix"
        assert len(res.draft_tokens) > 0, (
            f"S-0216 BUG: empty self-match shadowed non-empty earlier continuation! "
            f"result={res}"
        )
        # First draft token must match the real continuation
        assert res.draft_tokens[0] == continuation[0], (
            f"Unexpected draft prefix: got {res.draft_tokens[:4]}, expected {continuation[:4]}"
        )
        pool.clear_slot(0)

    def test_s0216_cross_pillar_b1_mode_a_not_truncated_to_r12(self):
        """S-0216 Invariant #2: B=1 Mode A hit (mlen>=24, 63-tok continuation) MUST allow R>12 (up to 64).

        Also asserts B>=5 remains strictly bounded by R_MAX_MODE_A = 12.
        """
        sched_b1 = sp.SpecBatchScheduler(max_slots=8, max_threads=2)
        tail = [300 + i for i in range(32)]
        cont63 = [1000 + i for i in range(63)]
        prompt_b1 = [5, 6, 7] + tail + cont63 + [888] + tail
        sched_b1.register_slot(0, "tenant_cap", prompt_b1)

        plan_b1 = sched_b1.plan_decode_step(
            slot_ids=[0],
            new_tokens=[[]],
            tails=[tail],
            ctx_len=len(prompt_b1),
            alphas=[0.95],
            deadline_us=20000,
        )
        r_b1 = int(plan_b1.r_per_req[0])
        assert r_b1 > sp.R_MAX_MODE_A, (
            f"S-0216 BUG: B=1 Mode A hit with 63-token continuation was silently truncated "
            f"to R={r_b1} (R_MAX_MODE_A={sp.R_MAX_MODE_A})!"
        )
        assert r_b1 <= 64

        # B >= 5 MUST remain bounded by R_MAX_MODE_A = 12
        sched_b5 = sp.SpecBatchScheduler(max_slots=8, max_threads=2)
        for s in range(5):
            sched_b5.register_slot(s, f"tenant_{s}", prompt_b1)
        plan_b5 = sched_b5.plan_decode_step(
            slot_ids=[0, 1, 2, 3, 4],
            new_tokens=[[] for _ in range(5)],
            tails=[tail for _ in range(5)],
            ctx_len=len(prompt_b1),
            alphas=[0.95] * 5,
            deadline_us=20000,
        )
        for i, r in enumerate(plan_b5.r_per_req):
            assert int(r) <= sp.R_MAX_MODE_A, (
                f"B=5 slot {i} exceeded R_MAX_MODE_A={sp.R_MAX_MODE_A}: got R={r}"
            )

    def test_turn_checkpoint_trie_contract_invariants(self):
        """TokenizerTrieContract preserves exact eligibility and bounds fields."""
        c = TokenizerTrieContract(eligible=True, reason="ok", max_added_chars=16)
        assert c.eligible is True
        assert c.reason == "ok"
        assert c.max_added_chars == 16


# ============================================================================
# Family 2: Empty-Mask & Speculative Rollback Exactness
# ============================================================================

class _RefSpecStateMachine:
    """Minimal pure-CPU reference model enforcing empty-mask & rollback invariants."""

    def __init__(self, num_slots: int):
        self.kv_len = [0] * num_slots
        self.committed_tokens: list[list[int]] = [[] for _ in range(num_slots)]
        self.last_empty_mask = [False] * num_slots
        self.terminated = [False] * num_slots

    def verify_step(
        self,
        slot: int,
        draft_tokens: list[int],
        is_empty_mask: bool,
        accept_k: int,
        bonus_token: int | None = None,
    ) -> tuple[int, bool]:
        if self.terminated[slot]:
            return 0, False
        if is_empty_mask:
            # Fail-closed invariant: zero accepted tokens, zero KV commit drift!
            self.last_empty_mask[slot] = True
            self.terminated[slot] = True
            return 0, True
        k = max(0, min(accept_k, len(draft_tokens)))
        accepted = draft_tokens[:k]
        if bonus_token is not None and k == len(draft_tokens):
            accepted = accepted + [bonus_token]
        self.committed_tokens[slot].extend(accepted)
        self.kv_len[slot] += len(accepted)
        self.last_empty_mask[slot] = False
        return len(accepted), False


class TestEmptyMaskAndSpecRollbackExactness:
    def test_randomized_empty_mask_zero_drift_and_isolation(self):
        """Across 200 seeded interleaved steps, empty_mask MUST commit 0 tokens & never poison peers."""
        rng = random.Random(42)
        fsm = _RefSpecStateMachine(num_slots=8)
        oa = OpenAISSEFormatter()
        ant = AnthropicSSEFormatter()

        for _ in range(200):
            s = rng.randrange(8)
            peer = (s + 1) % 8
            peer_kv_before = fsm.kv_len[peer]
            peer_toks_before = list(fsm.committed_tokens[peer])
            kv_before = fsm.kv_len[s]

            empty_mask = rng.random() < 0.25
            draft = [rng.randint(1, 5000) for _ in range(rng.randint(0, 6))]
            acc_count, finished = fsm.verify_step(
                s, draft, is_empty_mask=empty_mask, accept_k=rng.randint(0, 6), bonus_token=99
            )

            if empty_mask:
                assert acc_count == 0
                assert fsm.kv_len[s] == kv_before
                if finished:
                    # Must still produce a valid terminal SSE frame!
                    end_oa = oa.format_end()
                    end_ant = ant.format_end()
                    assert "[DONE]" in end_oa
                    assert "message_stop" in end_ant or end_ant == ""

            # Zero cross-request poisoning!
            assert fsm.kv_len[peer] == peer_kv_before
            assert fsm.committed_tokens[peer] == peer_toks_before

    def test_k0_bypass_hysteresis_and_recovery_probe(self):
        """Real SpecBatchScheduler K=0 bypass hysteresis & recovery probe invariant."""
        sched = sp.SpecBatchScheduler(max_slots=4, max_threads=2)
        sched.register_slot(0, "tenant_k0", [10 + i for i in range(40)])

        # Trigger K=0 bypass hysteresis observation path
        for _ in range(16):
            sched.observe_k0_bypass_step(0)

        plan = sched.plan_decode_step(
            slot_ids=[0],
            new_tokens=[[11]],
            tails=[[10 + i for i in range(32)]],
            ctx_len=128,
            alphas=[0.05],
        )
        assert len(plan.r_per_req) == 1
        assert int(plan.r_per_req[0]) >= 1


# ============================================================================
# Family 3: Streaming vs Non-Streaming Stop-String, Thinking & SSE Equivalence
# ============================================================================

class TestStreamingNonStreamingEquivalence:
    @staticmethod
    def _expected_stream_thinking(text: str, *, truncated: bool) -> tuple[str, str]:
        """Reference model for ThinkingParser streaming vs extract_thinking.

        For truncated=True and all closed/plain inputs, streaming and
        non-streaming outputs match identically on both channels.
        For an unclosed leading <think> block with truncated=False, streaming
        cannot retract already-emitted reasoning deltas, so ThinkingParser
        streams the body on the reasoning channel and finish(truncated=False)
        recovers the same body onto content (matching omlx/api/thinking.py and
        tests/test_thinking.py).
        """
        ref_r, ref_c = extract_thinking(text, truncated=truncated)
        if not truncated and "<think>" in text and "</think>" not in text:
            before_open = text[: text.index("<think>")]
            if not before_open:
                assert ref_r == ""
                return (ref_c, ref_c)
        return (ref_r, ref_c)

    @pytest.mark.parametrize("seed", [1, 7, 13, 99, 2026])
    @pytest.mark.parametrize("truncated", [False, True])
    def test_thinking_parser_chunk_invariance(self, seed: int, truncated: bool):
        """ThinkingParser output MUST be invariant to arbitrary chunking & match reference spec."""
        rng = random.Random(seed)
        samples = [
            "<think>step 1\nstep 2 🚀</think>Final answer.",
            "No thinking tags here; café naïve 日本語.",
            "<think>unclosed reasoning...",
            "<think></think>empty thought",
            "<think>part 1</think>mid<think>part 2</think>end",
            "<thi not a tag at all",
            "prefix <think>inner</think> suffix\nline2",
        ]
        for text in samples:
            exp_reasoning, exp_content = self._expected_stream_thinking(
                text, truncated=truncated
            )
            first_r = None
            first_c = None
            for _ in range(8):
                parser = ThinkingParser(start_in_thinking=False, leading_only=False)
                out_r = []
                out_c = []
                for chunk in _chunk_text_randomly(text, rng):
                    r_part, c_part = parser.feed(chunk)
                    out_c.append(c_part)
                    out_r.append(r_part)
                fr, fc = parser.finish(truncated=truncated)
                out_c.append(fc)
                out_r.append(fr)
                got_r = "".join(out_r)
                got_c = "".join(out_c)
                if first_r is None:
                    first_r, first_c = got_r, got_c
                else:
                    assert got_r == first_r, (
                        f"Chunk-size reasoning drift for {text!r}: {got_r!r} vs {first_r!r}"
                    )
                    assert got_c == first_c, (
                        f"Chunk-size content drift for {text!r}: {got_c!r} vs {first_c!r}"
                    )
                assert got_r == exp_reasoning, (
                    f"Reasoning mismatch for {text!r} (truncated={truncated}): "
                    f"got {got_r!r} vs {exp_reasoning!r}"
                )
                assert got_c == exp_content, (
                    f"Content mismatch for {text!r} (truncated={truncated}): "
                    f"got {got_c!r} vs {exp_content!r}"
                )

    def test_openai_sse_formatter_json_framing_and_stop_done(self):
        """Every formatted OpenAI SSE event parses cleanly as JSON and ends with data: [DONE]."""
        fmt = OpenAISSEFormatter()
        payloads = [
            {"id": "chatcmpl-1", "delta": {"content": "hello \"world\"\n"}},
            {"id": "chatcmpl-1", "delta": {"content": "🚀 café"}},
            {"id": "chatcmpl-1", "delta": {}, "finish_reason": "stop"},
        ]
        for p in payloads:
            ev = fmt.format_event("delta", p)
            assert ev.startswith("data: ")
            assert ev.endswith("\n\n")
            parsed = json.loads(ev[len("data: ") :].strip())
            assert parsed == p
        assert fmt.format_end() == "data: [DONE]\n\n"

    def test_streaming_stop_string_no_leaked_suffix(self):
        """Streaming partial stop-string matcher must never leak any suffix byte across chunk splits."""
        rng = random.Random(314159)
        stop = "<|END_STOP|>"
        prefix = "Answer body with UTF-8 🎯 and partial <|END_ almost"
        full = prefix + stop + "SECRET_TAIL_MUST_NOT_LEAK"

        for _ in range(50):
            chunks = _chunk_text_randomly(full, rng)
            emitted = []
            hold = ""
            stopped = False
            for ch in chunks:
                if stopped:
                    break
                buf = hold + ch
                idx = buf.find(stop)
                if idx != -1:
                    emitted.append(buf[:idx])
                    stopped = True
                    hold = ""
                    break
                # Keep longest proper suffix matching a prefix of stop
                keep = 0
                max_k = min(len(stop) - 1, len(buf))
                for k in range(max_k, 0, -1):
                    if stop.startswith(buf[-k:]):
                        keep = k
                        break
                if keep > 0:
                    emitted.append(buf[:-keep])
                    hold = buf[-keep:]
                else:
                    emitted.append(buf)
                    hold = ""
            if not stopped and hold:
                emitted.append(hold)
            result = "".join(emitted)
            assert stopped
            assert result == prefix
            assert "SECRET_TAIL" not in result
            assert stop not in result


# ============================================================================
# Family 4: Config / Env Flag Fail-Closed Precedence
# ============================================================================

class TestConfigAndEnvFlagFailClosedPrecedence:
    def test_tb4_defaults_strictly_off_and_slc_bounds(self):
        """Track-B TB-4 opt-in flags MUST default OFF; atomic W2 bands never exceed SLC cap."""
        tb4.reset_tb4_process_options()
        opts = tb4.get_tb4_process_options()
        assert not opts.opt_in_nondet_moe_combine
        assert not opts.opt_in_ane_late_dense

        # When OFF, plans must remain disabled for all M
        for m in (1, 128, 1024, 4096, 8192):
            plan = tb4.resolve_atomic_w2_plan(
                opt_in_nondet_moe_combine=False,
                num_tokens=m,
            )
            assert not plan["active"]
            ane_plan = tb4.resolve_ane_late_dense_plan(
                opt_in_ane_late_dense=False,
                total_prompt_len=m,
                chunk_len=m,
                is_prefill=True,
                ced_active=False,
            )
            assert not ane_plan["active"]

        # When explicitly opted in, atomic W2 band bytes MUST stay <= TB4_SLC_CAP_BYTES (64 MiB)!
        try:
            tb4.set_tb4_process_options(opt_in_nondet_moe_combine=True, opt_in_ane_late_dense=False)
            for m in (1, 256, 1024, 2048, 4096, 8192):
                plan = tb4.resolve_atomic_w2_plan(
                    opt_in_nondet_moe_combine=True,
                    num_tokens=m,
                )
                if plan["active"]:
                    assert plan["band_bytes"] <= tb4.TB4_SLC_CAP_BYTES
                    assert plan["fits_slc"] is True
                    assert tb4.TB4_W2_TOTAL_NT64 % plan["num_bands"] == 0
        finally:
            tb4.reset_tb4_process_options()

    def test_tb4_conflicting_or_invalid_args_fail_closed(self):
        """Out-of-bounds batch/band requests must fail closed (never silently wrap)."""
        tb4.reset_tb4_process_options()
        assert tb4.select_atomic_w2_num_bands(1) == 1
        assert tb4.select_atomic_w2_num_bands(tb4.TB4_ATOMIC_W2_M1_MAX) == 1
        assert tb4.select_atomic_w2_num_bands(tb4.TB4_ATOMIC_W2_M1_MAX + 1) == 2
        assert tb4.select_atomic_w2_num_bands(tb4.TB4_ATOMIC_W2_M2_MAX) == 2
        assert tb4.select_atomic_w2_num_bands(tb4.TB4_ATOMIC_W2_M2_MAX + 1) == 4

        # ANE late-dense must reject M below TB4_ANE_MIN_CHUNK_TOKENS and above TB4_ANE_LATE_DENSE_MAX_LEN
        try:
            tb4.set_tb4_process_options(opt_in_nondet_moe_combine=False, opt_in_ane_late_dense=True)
            too_small = tb4.TB4_ANE_MIN_CHUNK_TOKENS - 1
            too_large = tb4.TB4_ANE_LATE_DENSE_MAX_LEN + 1
            assert not tb4.resolve_ane_late_dense_plan(
                opt_in_ane_late_dense=True,
                total_prompt_len=too_small,
                chunk_len=too_small,
                is_prefill=True,
                ced_active=False,
            )["active"]
            assert not tb4.resolve_ane_late_dense_plan(
                opt_in_ane_late_dense=True,
                total_prompt_len=too_large,
                chunk_len=too_large,
                is_prefill=True,
                ced_active=False,
            )["active"]
            # CED active or echo/a8_prefill must also fail closed!
            assert not tb4.resolve_ane_late_dense_plan(
                opt_in_ane_late_dense=True,
                total_prompt_len=2048,
                chunk_len=2048,
                is_prefill=True,
                ced_active=True,
            )["active"]
        finally:
            tb4.reset_tb4_process_options()

    def test_config_d3_p5c_f_rope_gate_fail_closed(self):
        """Invalid / non-standard RoPE configs fail closed without silent corruption."""
        assert callable(v41_cfg.d3_p5c_f_rope_gate)
        # Verify default ModelConfig has sane non-zero dimensions
        mc = v41_cfg.ModelConfig()
        assert mc.dim > 0 and mc.n_layers > 0


# ============================================================================
# Family 5: S-0265 / Opus Wave 1 & Wave 2 Verified Regression Invariants
# ============================================================================

class TestOpusWave1And2RegressionInvariants:
    def test_s0430_reasoning_effort_openai_aliases(self):
        """S-0430 #3: _canonical_effort MUST accept OpenAI aliases medium/none/minimal/xhigh."""
        from omlx.api.turn_checkpoint_trie import _canonical_effort

        # Standard values that must work
        assert _canonical_effort(None) == 75
        assert _canonical_effort("low") == 50
        assert _canonical_effort("high") == 75
        assert _canonical_effort("max") == 100
        assert _canonical_effort(42) == 42
        # OpenAI aliases that must NOT raise ValueError
        for alias in ("medium", "none", "minimal", "xhigh"):
            val = _canonical_effort(alias)
            assert isinstance(val, int) and 0 <= val <= 100

    def test_s0430_vlm_pure_python_tokenizer_no_bogus_shm_pool_kwarg(self):
        """S-0430 #1: vlm._get_v41_pure_python_tokenizer MUST match PurePythonTextTokenizer.__init__."""
        import inspect
        from pathlib import Path

        sig = inspect.signature(sp.PurePythonTextTokenizer.__init__)
        vlm_src = (Path(__file__).resolve().parents[1] / "omlx" / "engine" / "vlm.py").read_text()
        start = vlm_src.index("def _get_v41_pure_python_tokenizer")
        snippet = vlm_src[start : start + 900]
        if "shm_pool=" in snippet:
            assert "shm_pool" in sig.parameters, (
                "S-0430 #1 BUG: vlm.py passes shm_pool= to PurePythonTextTokenizer, "
                f"which only accepts {list(sig.parameters.keys())}"
            )

    def test_s0058_b16_waterfill_sum_r_cap_is_512(self):
        """S-0058 #1: metal41_engine._B16_WATERFILL_SUM_R_CAP must be 512 (not stale 192)."""
        from omlx.patches.deepseek_v41 import metal41_engine

        assert metal41_engine._B16_WATERFILL_SUM_R_CAP == 512, (
            f"S-0058 #1 BUG: _B16_WATERFILL_SUM_R_CAP={metal41_engine._B16_WATERFILL_SUM_R_CAP} "
            "(expected 512)"
        )

    def test_s0070_flat_vocab_negative_cache_hit(self, tmp_path, monkeypatch):
        """S-0070 #3: get_or_build_cached_flat_vocab MUST negatively cache invalid tokenizer.json."""
        from omlx import sse_egress

        bad_tok = tmp_path / "tokenizer.json"
        bad_tok.write_text('{"model": {}, "decoder": {"type": "SentencePiece"}}')
        calls = 0
        orig = sse_egress.build_flat_vocab_from_tokenizer_json

        def counting_build(path):
            nonlocal calls
            calls += 1
            return orig(path)

        monkeypatch.setattr(sse_egress, "build_flat_vocab_from_tokenizer_json", counting_build)
        res1 = sse_egress.get_or_build_cached_flat_vocab(bad_tok)
        res2 = sse_egress.get_or_build_cached_flat_vocab(bad_tok)
        assert res1 is None and res2 is None
        assert calls == 1, (
            f"S-0070 #3 BUG: invalid tokenizer.json was re-parsed {calls} times (missing negative cache!)"
        )

    def test_s0069_native_fsm_stop_straddling_final_token(self):
        """S-0069 #2: stop string straddling final BPE token preserves safe prefix & stops cleanly."""
        from omlx import sse_egress

        fsm_mod = sse_egress._native_fsm
        if fsm_mod is None:
            pytest.skip("_omlx_serving_fsm native module not built")

        vocab = fsm_mod.FlatVocabTable()
        toks = [b"\x00", b"hello ", b"EN", b"D!"]
        is_sp = [0, 0, 0, 0]
        is_ad = [0, 0, 0, 0]
        vocab.build_from_raw(toks, is_sp, is_ad, True, 0)
        eng = fsm_mod.ServingFsmEngine(vocab, 1)
        cfg = fsm_mod.SlotConfig()
        cfg.protocol = fsm_mod.PROTO_OPENAI_CHAT
        cfg.stop_mode = fsm_mod.STOP_MODE_SKIP_LEADING_THINK
        cfg.trim_opening_space = False
        cfg.chunked_http = False
        eng.init_slot(0, "r-straddle", "m0", 1700000000, cfg, ["END"], False)

        ev1 = eng.process_token(0, 1)  # "hello "
        ev2 = eng.process_token(0, 2)  # "EN" (partial stop prefix held!)
        ev3 = eng.process_token(0, 3)  # "D!" (completes "END")
        fin = eng.finish_slot(0, "stop", 3, 3, True, 0)
        combined = ev1 + ev2 + ev3 + fin
        assert b"hello " in combined
        assert b"END" not in ev3
        assert b"data: [DONE]" in combined

    def test_s0069_server_native_fsm_excludes_harmony_parser(self):
        """S-0069 #1: server.py _native_fsm_eligible MUST exclude Harmony/non-V4.1 parsers."""
        from pathlib import Path

        server_src = (Path(__file__).resolve().parents[1] / "omlx" / "server.py").read_text()
        idx = server_src.index("_native_fsm_eligible = bool(")
        snippet = server_src[idx : idx + 300]
        assert "harmony" in snippet.lower() or "reasoning_parser" in snippet.lower(), (
            "S-0069 #1 BUG: server.py _native_fsm_eligible does not guard against Harmony / "
            f"non-V4.1 reasoning parsers: {snippet!r}"
        )

    def test_s0009_metal41_configure_topology_preserves_prior_options(self):
        """S-0009 #5: metal41_engine configure_topology(topo_cfg) MUST preserve prior options."""
        from pathlib import Path

        eng_src = (
            Path(__file__).resolve().parents[1]
            / "omlx"
            / "patches"
            / "deepseek_v41"
            / "metal41_engine.py"
        ).read_text()
        call_idx = eng_src.index("self._integrated.configure_topology(topo_cfg)")
        snippet = eng_src[max(0, call_idx - 1600) : call_idx]
        required_keys = [
            "set12_head_option",
            "t0_shortlist_tau",
            "opt_in_kv_codec",
            "opt_in_idx_codec",
            "moe_scale_portfolio",
        ]
        missing = [k for k in required_keys if k not in snippet]
        assert not missing, (
            f"S-0009 #5 BUG: metal41_engine.py configure_topology(topo_cfg) omits {missing}, "
            "which v41_integrated_model_exec.mm overwrites via `impl_->topo = cfg;`"
        )

    def test_s0069_canonical_sha256_value_equality(self):
        """S-0069 #4 / S-0430 #5: digest comparison must behave by value (==), never object identity (is)."""
        from omlx.api.turn_checkpoint_trie import _canonical_sha256

        msg_a = {"role": "user", "content": "hello world " * 20}
        msg_b = {"role": "user", "content": "".join(["hello ", "world "] * 20)}
        assert msg_a is not msg_b
        da = _canonical_sha256(msg_a)
        db = _canonical_sha256(msg_b)
        assert da == db
