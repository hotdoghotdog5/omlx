"""Unit tests for Phase 2 Zero-Training embedded_dspark optimizations."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import context_copy as cc
from omlx.patches.mlx_lm_mtp import deepseek_v4_dspark as dsd
from omlx.patches.mlx_lm_mtp import prompt_priming as pp
from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy


def test_sam_context_copy_matches_and_wide_unlocks(monkeypatch):
    cc.reset_shared_suffix_pool()
    monkeypatch.setenv("OMLX_DSPARK_SAM_COPY", "1")
    monkeypatch.setenv("OMLX_DSPARK_CROSS_SESSION_COPY", "0")
    copier = cc.ContextCopy(wide_window=True)
    assert copier.use_sam is True

    # Build a prompt with a 10-token phrase followed by 15 continuation tokens
    phrase = [100 + i for i in range(10)]
    cont = [200 + i for i in range(15)]
    filler = [300 + i for i in range(25)]
    prompt = phrase + cont + filler
    copier.extend(prompt, phrase)
    # 10-token initial probe (>= 10, < 24, not yet wide): proposes safe k=5 tokens (R=6)
    got = copier.propose(limit=15, wide_limit=15)
    assert got == cont[:5]
    # After 5/5 probe accepts (self._wide=True), immediately widens to full 15 tokens!
    copier.observe(5, 5)
    got_wide = copier.propose(limit=15, wide_limit=15)
    assert got_wide == cont[:15]

    # Now test >= 24-token verbatim match -> full 15 wide tokens immediately!
    long_phrase = [400 + i for i in range(24)]
    long_cont = [500 + i for i in range(18)]
    copier2 = cc.ContextCopy(wide_window=True)
    copier2.extend(long_phrase + long_cont + filler, long_phrase)
    got2 = copier2.propose(limit=15, wide_limit=15)
    assert got2 == long_cont[:15]


def test_sam_cross_session_pool_recovers_prior_turn(monkeypatch):
    cc.reset_shared_suffix_pool()
    monkeypatch.setenv("OMLX_DSPARK_SAM_COPY", "1")
    monkeypatch.setenv("OMLX_DSPARK_CROSS_SESSION_COPY", "1")

    # Request 1 emits a structured DSML/code span
    span = [700 + i for i in range(10)]
    cont = [800 + i for i in range(12)]
    c1 = cc.ContextCopy(wide_window=True)
    c1.extend([1, 2, 3, 4], span + cont)

    # Request 2 has NEVER seen cont in its own prompt, only matches span at tail
    c2 = cc.ContextCopy(wide_window=True)
    c2.extend([9, 10, 11, 12], span)
    got = c2.propose(limit=15, wide_limit=15)
    assert got == cont[:5]
    c2.observe(5, 5)
    got_wide = c2.propose(limit=15, wide_limit=15)
    assert got_wide[:12] == cont[:12] and len(got_wide) >= 12
    cc.reset_shared_suffix_pool()


def test_legacy_context_copy_unchanged_when_env_off(monkeypatch):
    monkeypatch.delenv("OMLX_DSPARK_SAM_COPY", raising=False)
    copier = cc.ContextCopy(wide_window=True)
    assert copier.use_sam is False
    phrase = [100 + i for i in range(10)]  # < 12 legacy enter threshold
    cont = [200 + i for i in range(10)]
    copier.extend(phrase + cont + [300, 301, 302], phrase)
    assert copier.propose(limit=15, wide_limit=15) == []


def test_confidence_head_depth_selector_monotonic_and_deterministic():
    # High confidence everywhere -> full 5 tokens
    assert bg._dspark_choose_depth_from_confs([0.95, 0.92, 0.90, 0.88, 0.85]) == 5
    # High early, dead tail -> truncates before dead tokens
    k_mid = bg._dspark_choose_depth_from_confs([0.92, 0.88, 0.15, 0.10, 0.08])
    assert k_mid in (2, 3)
    # Very low confidence everywhere -> 1 token
    assert bg._dspark_choose_depth_from_confs([0.10, 0.08, 0.05, 0.05, 0.05]) == 1
    # Deterministic
    a = bg._dspark_choose_depth_from_confs([0.82, 0.71, 0.44, 0.30, 0.20])
    b = bg._dspark_choose_depth_from_confs([0.82, 0.71, 0.44, 0.30, 0.20])
    assert a == b


def test_batch_policy_gate25_retuning_env_gated(monkeypatch):
    monkeypatch.delenv("OMLX_DSPARK_CONFIDENCE_SCHED", raising=False)
    p_off = BatchPolicy([1, 2, 3, 4], 5)
    assert p_off.cooldown == 128

    monkeypatch.setenv("OMLX_DSPARK_CONFIDENCE_SCHED", "1")
    p_on = BatchPolicy([1, 2, 3, 4], 5)
    assert p_on.cooldown == 64


def test_dspark_prefix_ring_and_uid_retention(monkeypatch):
    dsd.reset_dspark_prime_caches()
    monkeypatch.setenv("OMLX_DSPARK_PRIME_PERSIST", "1")

    class FakeHost:
        _omlx_dspark_decode_enabled = True

        def make_mtp_cache(self):
            return [dsd.DSparkContextCache(128) for _ in range(3)]

    host = FakeHost()
    prompt_toks = list(range(1000, 1200))
    caches = host.make_mtp_cache()
    for c in caches:
        c.append(mx.ones((1, 1, 128, 16), dtype=mx.float16), start_offset=72)
    assert caches[0].offset == 200

    # Save prefix ring & restore on warm prefix hit (cached_tokens=200)
    dsd.save_prefix_ring(host, prompt_toks, caches, 200)
    restored = dsd.prepare_prefix_ring(host, prompt_toks + [999, 998], cached_tokens=200)
    assert restored is not None
    assert restored.expected_target_offset == 200
    assert restored.caches[0].keys is not None
    assert restored.caches[0].keys.shape[2] == 128

    # Gap tolerance (e.g. 5 standard BatchPolicy calibration tokens skipped before take_primed)
    setattr(host, dsd._PRIME_CTX_ATTR, restored)
    got = dsd.take_primed(host, None, None, uid=42, cache_offset=206)  # gap = (206-1)-200 = 5
    assert got is not None
    got_caches, hist_off = got
    assert hist_off == 205
    assert got_caches[0].offset == 205
    assert got_caches[0].keys.shape[2] == 128

    # UID retention across batch/park handoff
    dsd.retain_uid_cache(host, 77, got_caches, 210)
    got_uid = dsd.take_primed(host, None, None, uid=77, cache_offset=216)  # gap = 5
    assert got_uid is not None
    assert got_uid[1] == 215
    assert got_uid[0][0].keys.shape[2] == 128
    dsd.reset_dspark_prime_caches()


def test_deepseek_v41_cache_offset_avoids_materialize():
    import mlx.core as mx
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    c0, c1 = DeepseekV41Cache(2), DeepseekV41Cache(2)
    c0.cache[0] = mx.array([100], mx.int32)
    c1.cache[0] = mx.array([200], mx.int32)
    merged = DeepseekV41Cache.merge([c0, c1])
    called = []
    orig = merged._materialize

    def spy():
        called.append(True)
        return orig()

    merged._materialize = spy
    off = merged.offset
    assert not called, "offset must not materialize dense KV slots"
    assert off.tolist() == [100, 200]


def test_context_copy_incremental_extend_avoids_rebuild():
    from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy

    c = ContextCopy(wide_window=False, use_sam=False)
    prompt = list(range(100, 300))
    assert c.extend(prompt, [300, 301]) is True
    rebuilds = []
    orig = c._rebuild
    c._rebuild = lambda h: (rebuilds.append(len(h)), orig(h))
    grown = prompt + [300, 301] + list(range(400, 430))
    assert c.extend(grown, [430]) is False
    assert not rebuilds
    assert c.extend(grown + [430], list(range(410, 424))) is False
    assert c.propose(5) == [424, 425, 426, 427, 428]
