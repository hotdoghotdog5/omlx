# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU verification suite for Campaign UP-4 Lane B (`UP4-P9`).

Covers:
  - ByteLevel inverse byte-map `uint16` LUT (`+0 B` drift) & `PrefixTokenCache._reuse`
    dummy `[(0, 0)]` offset guard (fixing `1.9918x` silent prompt doubling)
  - Dual-lane `spawn` unlinked-fd `mmap` tokenizer worker emitting `TokenSpan`
    (zero orphan files on `SIGKILL`, clean worker respawn, `BackgroundCpuBudget` P9 permit)
  - Zero-dep `pydantic_core.from_json` (`jiter`, Rust) & dict-key-safe
    `find_lone_surrogate` (verifying banned `orjson` is NOT imported!)
  - All 4 real `encoding.py` `129264` (`<｜deepseek_image｜>`) leak regressions
  - `vlm.py` strict text-only V4.1 `_prepared_prompt` reuse & `5x -> 1x`
    `convert_tools_for_template` deduplication
  - `remove_special_tokens_preserve_whitespace` (zero holdback, `stop=["<|"]` intact)
  - `<= 4T` persistent spin-free `SASAMSpinPool`, `uint64_t seen_mask`, `pending_publish_`
    single-owner drain, 36-slot `SAArtifact` slab freelist, `nb::ndarray` copy-before-enqueue,
    `LRU-32` bounded `TenantPrefixTrie`, `FlatCSRTrie`, & `UnifiedOASAM::swap_from`
  - `BatchGrammarBitmaskFiller` (`max_threads=1`, no `buf.fill(-1)`, scalar `clear_stops`,
    `[3]`-ring buffer), `truncate_invalid_draft_prefix`, & `SPSCEgressRing`

100% pure CPU, zero `pytest.skip`, Linux `proof-fleet` safe.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pydantic_core
import pytest
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from omlx.api.grammar import (
    BatchGrammarBitmaskFiller,
    build_stop_clear_pairs,
    create_grammar_compiler,
    create_tokenizer_info,
    scalar_clear_stops,
    truncate_invalid_draft_prefix,
)
from omlx.api.utils import (
    find_lone_surrogate,
    loads_json_strict,
    remove_special_tokens_preserve_whitespace,
)
from omlx.cache.token_span import TokenSpan
from omlx.output_collector import RequestOutputCollector
from omlx.patches.deepseek_v41 import encoding as v41_enc
from omlx.patches.deepseek_v41.spec_scheduler import PurePythonTextTokenizer, load_o3b_spec_host
from omlx.request import RequestOutput
from omlx.utils.bg_cpu_budget import BackgroundCpuBudget
from omlx.utils.prefix_tokens import (
    MIN_CHARS,
    PrefixTokenCache,
    build_byte_level_lut,
    compute_exact_utf8_offsets,
    prefix_byte_len,
    validate_token_offsets,
)
from omlx.utils.shm_tokenizer_worker import DualLaneTokenizerPool
from omlx.utils.spsc_egress import (
    EGRESS_FLAG_FINISHED,
    EGRESS_FLAG_TOOL_CALL,
    SPSCEgressRing,
)


def _make_bytelevel_bpe_tokenizer(tmp_path: Path) -> tuple[Tokenizer, Path]:
    """Build a deterministic self-contained ByteLevel BPE tokenizer (no model download)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu ",
        "Hello 😀🔥🚀 日本語テスト café\r\n",
        "<｜begin▁of▁sentence｜><｜end▁of▁sentence｜><｜deepseek_image｜>",
        '{"thought":"Analyzing","tool_calls":[{"name":"tool_fn_0","arguments":{"query":"x"}}]}',
        "def schedule_prefill_decode_batch(requests, kv_budget): return 0\n",
    ]
    specials = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜latest_reminder｜>",
        "<｜deepseek_image｜>",
        "<|place_holder_mm_span_0021|>",
        "<｜place▁holder▁for▁pointer▁replace｜>",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=1024,
        min_frequency=1,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return Tokenizer.from_file(str(tok_path)), tok_path


def _make_hf_fast_wrapper(backend: Tokenizer, eos_token_id: int = 1):
    """Wrap a `tokenizers.Tokenizer` for `xgrammar.TokenizerInfo.from_huggingface`."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<｜end▁of▁sentence｜>",
        bos_token="<｜begin▁of▁sentence｜>",
    )


# ---------------------------------------------------------------------------
# 1. ByteLevel inverse byte-map uint16 LUT & PrefixTokenCache._reuse 2x fix
# ---------------------------------------------------------------------------


def test_byte_level_lut_zero_drift_and_exact_utf8_offsets(tmp_path: Path) -> None:
    tok, _ = _make_bytelevel_bpe_tokenizer(tmp_path)
    lut = build_byte_level_lut(tok)
    assert lut.dtype == np.uint16
    assert lut.shape == (tok.get_vocab_size(),)

    sample = ("Hello 😀🔥🚀 日本語テスト café\r\n" * 16) + "TAIL_MARKER"
    enc = tok.encode(sample, add_special_tokens=False)
    actual_bytes = len(sample.encode("utf-8"))
    assert prefix_byte_len(enc.ids, lut) == actual_bytes

    offsets = compute_exact_utf8_offsets(enc.ids, lut)
    assert len(offsets) == len(enc.ids)
    assert offsets[0][0] == 0
    assert offsets[-1][1] == actual_bytes
    assert validate_token_offsets(sample, enc.ids, offsets)

    # Reject dummy [(0, 0)] offsets from `encode_batch_fast`!
    dummy_offsets = [(0, 0)] * len(enc.ids)
    assert not validate_token_offsets(sample, enc.ids, dummy_offsets)

    # Optional real DeepSeek-V4.1 tokenizer check (without pytest.skip!)
    real_tok_path = Path(
        "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp/tokenizer.json"
    )
    if real_tok_path.is_file():
        real_tok = Tokenizer.from_file(str(real_tok_path))
        real_lut = build_byte_level_lut(real_tok)
        real_enc = real_tok.encode(sample, add_special_tokens=False)
        assert prefix_byte_len(real_enc.ids, real_lut) == actual_bytes


def test_prefix_token_cache_reuse_rejects_dummy_offsets_no_doubling(tmp_path: Path) -> None:
    tok, _ = _make_bytelevel_bpe_tokenizer(tmp_path)
    unit = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    ef_seed = tok.encode_batch_fast([unit * 800], add_special_tokens=False)[0]
    exact_64 = tok.decode(ef_seed.ids[:64], skip_special_tokens=False)
    repeats = max(120, (MIN_CHARS // max(1, len(exact_64))) + 4)
    base = exact_64 * repeats
    assert len(base) >= MIN_CHARS

    ef = tok.encode_batch_fast([base], add_special_tokens=False)[0]
    ptc = PrefixTokenCache(tok)
    # Seed cache item with dummy `encode_batch_fast` [(0, 0)] offsets (the live RT2-CW1 repro!).
    ptc._items.append((base, ef.ids, ef.offsets))
    # Must NOT return ~2x doubled tokens!
    assert ptc._reuse(base + " tail", ptc._items[0], len(base)) is None

    # Now encode normally through `encode_span`: must return exact TokenSpan matching full encode.
    full_ids = tok.encode(base + " tail", add_special_tokens=False).ids
    ptc_clean = PrefixTokenCache(tok)
    span_base = ptc_clean.encode_span(base)
    assert isinstance(span_base, TokenSpan)
    span_ext = ptc_clean.encode_span(base + " tail")
    assert isinstance(span_ext, TokenSpan)
    assert span_ext.to_list() == full_ids
    assert ptc_clean.reused == 1
    assert ptc_clean.full == 1


def test_prefix_token_cache_reuse_handles_split_utf8_multibyte(tmp_path: Path) -> None:
    tok, _ = _make_bytelevel_bpe_tokenizer(tmp_path)
    unit = "😀🔥日本語"
    repeats = (MIN_CHARS // len(unit)) + 200
    base = unit * repeats
    assert len(base) >= MIN_CHARS
    new_text = base + "😀日本語_END"
    full_ids = tok.encode(new_text, add_special_tokens=False).ids

    enc = tok.encode(base, add_special_tokens=False)
    lut = build_byte_level_lut(tok)
    exact_offsets = compute_exact_utf8_offsets(enc.ids, lut)
    base_bytes = base.encode("utf-8")

    # Compute the exact `end` and `start_token` that `PrefixTokenCache._reuse` selects.
    shared = len(base)
    limit = len(base[: max(0, shared - 256)].encode("utf-8"))
    lo, hi = 0, len(exact_offsets)
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_offsets[mid][1] <= limit:
            lo = mid + 1
        else:
            hi = mid
    end = lo
    start_token = max(0, end - 64)
    assert start_token > 0

    # Test 1: Force `offsets[start_token][0]` to land strictly inside a multi-byte UTF-8
    # emoji/CJK character (continuation byte 0x80..0xBF). `_reuse` MUST walk `start_token`
    # backward to the leading byte boundary and reproduce exact `full_ids` (no crash!).
    shifted_offsets = list(exact_offsets)
    split_pos = start_token
    cur_a, cur_b = shifted_offsets[split_pos]
    if (base_bytes[cur_a] & 0xC0) != 0x80:
        # Advance forward within the multi-byte char at `split_pos` (or walk `prev` across one).
        cont_a = cur_a + 1
        while cont_a < len(base_bytes) and (base_bytes[cont_a] & 0xC0) != 0x80:
            cont_a += 1
        assert cont_a < len(base_bytes) and (base_bytes[cont_a] & 0xC0) == 0x80
        # Walk back to the multi-byte char's leading byte for `split_pos - 1`.
        lead_a = cont_a - 1
        while lead_a > 0 and (base_bytes[lead_a] & 0xC0) == 0x80:
            lead_a -= 1
        shifted_offsets[split_pos - 1] = (lead_a, cont_a)
        shifted_offsets[split_pos] = (cont_a, max(cont_a + 1, cur_b))
    assert (base_bytes[shifted_offsets[split_pos][0]] & 0xC0) == 0x80

    seen_suffixes: list[str] = []

    class _SpyBackend:
        def encode(self, text: str, add_special_tokens: bool = False):
            seen_suffixes.append(text)
            return tok.encode(text, add_special_tokens=add_special_tokens)

        def get_vocab(self):
            return tok.get_vocab()

        def to_str(self):
            return tok.to_str()

    ptc = PrefixTokenCache(_SpyBackend())
    reused = ptc._reuse(new_text, (base, enc.ids, shifted_offsets), shared)
    assert len(seen_suffixes) == 1
    assert seen_suffixes[0].startswith(("😀", "🔥", "日", "本", "語"))
    if reused is not None:
        assert reused[0] == full_ids

    # Test 2: Unrecoverable continuation-byte offset at ALL tokens 0..start_token MUST
    # return `None` cleanly (zero UnicodeDecodeError!).
    bad_cont = 1
    while bad_cont < len(base_bytes) and (base_bytes[bad_cont] & 0xC0) != 0x80:
        bad_cont += 1
    assert (base_bytes[bad_cont] & 0xC0) == 0x80
    corrupt_offsets = list(exact_offsets)
    for idx in range(0, start_token + 1):
        corrupt_offsets[idx] = (bad_cont, max(bad_cont, corrupt_offsets[idx][1]))
    assert ptc._reuse(new_text, (base, enc.ids, corrupt_offsets), shared) is None

    # Test 3: Out-of-range byte offset (`start > len(text_bytes)`) MUST return `None` cleanly.
    oob_offsets = list(exact_offsets)
    oob_offsets[start_token] = (len(new_text.encode("utf-8")) + 64, oob_offsets[start_token][1])
    assert ptc._reuse(new_text, (base, enc.ids, oob_offsets), shared) is None

    # Test 4: `encode_span()` with unrecoverable continuation-byte offsets falls back cleanly
    # to `_encode_full()` and produces exact `full_ids`.
    ptc_err = PrefixTokenCache(tok)
    with patch.object(
        PrefixTokenCache,
        "_encode_full",
        wraps=ptc_err._encode_full,
    ) as mock_full:
        ptc_err._items.append((base, enc.ids, corrupt_offsets))
        span_fb = ptc_err.encode_span(new_text)
        assert mock_full.call_count == 1
        assert span_fb.to_list() == full_ids


def test_dual_lane_fast_lane_not_blocked_by_ipc_lock(tmp_path: Path) -> None:
    import threading

    tok, tok_path = _make_bytelevel_bpe_tokenizer(tmp_path)
    pool = DualLaneTokenizerPool(
        tok,
        tokenizer_json_path=tok_path,
        long_threshold_chars=1024,
    )
    try:
        completed = threading.Event()
        result_box: list[TokenSpan] = []

        # Hold `pool._lock` to simulate an in-flight blocking long-lane / JSON offload IPC call.
        assert pool._lock.acquire(timeout=1.0)
        try:
            def _run_fast() -> None:
                result_box.append(pool.encode_fast_span("fast lane prompt"))
                assert pool.stats()["fast_lane_calls"] == 1
                completed.set()

            t = threading.Thread(target=_run_fast, daemon=True)
            t.start()
            assert completed.wait(timeout=1.0), "encode_fast_span() or stats() stalled on _lock!"
            t.join(timeout=1.0)
        finally:
            pool._lock.release()

        assert result_box[0].to_list() == tok.encode("fast lane prompt", add_special_tokens=False).ids
        assert pool.stats() == {
            "spawn_count": 0,
            "long_lane_calls": 0,
            "fast_lane_calls": 1,
            "json_offload_calls": 0,
        }
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 2. Dual-lane `spawn` unlinked-fd mmap worker + SIGKILL zero orphans
# ---------------------------------------------------------------------------


def test_dual_lane_spawn_unlinked_mmap_worker_and_sigkill_zero_orphans(tmp_path: Path) -> None:
    tok, tok_path = _make_bytelevel_bpe_tokenizer(tmp_path)
    budget = BackgroundCpuBudget()
    pool = DualLaneTokenizerPool(
        tok,
        tokenizer_json_path=tok_path,
        long_threshold_chars=1024,
        in_cap_bytes=2 * 1024 * 1024,
        out_cap_i32=256 * 1024,
        cpu_budget=budget,
    )
    try:
        short_text = "short prompt 😀 café"
        short_span = pool.encode_span(short_text)
        assert isinstance(short_span, TokenSpan)
        assert short_span.to_list() == tok.encode(short_text, add_special_tokens=False).ids
        assert pool.fast_lane_calls == 1
        assert pool.worker_pid is None  # Lazy spawn only on long lane!

        long_text = ("Hello 😀🔥🚀 日本語テスト café\n" * 600) + "LONG_TAIL"
        assert len(long_text) >= 1024
        long_span = pool.encode_span(long_text)
        assert isinstance(long_span, TokenSpan)
        assert long_span.to_list() == tok.encode(long_text, add_special_tokens=False).ids
        assert pool.long_lane_calls == 1
        pid1 = pool.worker_pid
        assert pid1 is not None
        in_path1, out_path1 = pool.last_temp_paths
        # Backing files MUST already be unlinked while worker is alive!
        assert in_path1 is not None and not os.path.exists(in_path1)
        assert out_path1 is not None and not os.path.exists(out_path1)

        # Simulate hard SIGKILL of worker -> zero orphan files AND automatic respawn!
        os.kill(pid1, signal.SIGKILL)
        for _ in range(50):
            if pool.worker_pid is None:
                break
            time.sleep(0.02)
        assert not os.path.exists(in_path1)
        assert not os.path.exists(out_path1)

        recovered = pool.encode_span(long_text)
        assert recovered.to_list() == long_span.to_list()
        pid2 = pool.worker_pid
        assert pid2 is not None and pid2 != pid1
        in_path2, out_path2 = pool.last_temp_paths
        assert in_path2 is not None and not os.path.exists(in_path2)
        assert out_path2 is not None and not os.path.exists(out_path2)

        # JSON offload via Rust jiter inside the spawn worker
        parsed = pool.parse_json_offload(json.dumps({"k": "v" * 2048}).encode("utf-8"))
        assert parsed["k"] == "v" * 2048
        assert pool.json_offload_calls == 1
        assert pool.stats()["json_offload_calls"] == 1
        assert pool.stats()["long_lane_calls"] == 2
        assert pool.stats()["fast_lane_calls"] == 1

        # P9 permit was acquired and cleanly released with zero leaks
        snap = budget.snapshot()
        assert snap.active_p9_permits == 0
        assert snap.active_io_parked == 0

        # PrefixTokenCache wired directly to DualLaneTokenizerPool across long lane + _reuse
        # (catches `span.as_numpy()` vs `span.as_array()` AttributeError!).
        ptc_shm = PrefixTokenCache(tok, shm_pool=pool)
        shm_base = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 600)
        assert len(shm_base) >= MIN_CHARS
        s1 = ptc_shm.encode_span(shm_base)
        s2 = ptc_shm.encode_span(shm_base + " trailing_suffix")
        assert isinstance(s1, TokenSpan) and isinstance(s2, TokenSpan)
        assert s2.to_list() == tok.encode(shm_base + " trailing_suffix", add_special_tokens=False).ids
        assert ptc_shm.full == 1
        assert ptc_shm.reused == 1
        assert ptc_shm.encode(shm_base + " trailing_suffix") == s2.to_list()
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 3. Zero-dep pydantic_core.from_json (jiter) & dict-key surrogate fix
# ---------------------------------------------------------------------------


def test_jiter_surrogate_matrix_and_no_orjson() -> None:
    # Banned dependency: orjson MUST NEVER be imported!
    assert "orjson" not in sys.modules

    cases_reject = [
        b'{"a":"\\uD800"}',
        b'{"a":"\\uDC00"}',
        b'{"\\uD800":"bad_key"}',
        b'{"\\uDFFF":"bad_key"}',
        b'{"nested":[{"\\uD83D":"bad"}]}',
        b'{"a":"\\u005c\\uD800"}',  # escaped backslash? wait: \\u005c is literal '\' so \uD800 is lone!
        b'{"a":"\\uD800\\uD800"}',
        b'{"a":"\\uDC00\\uD800"}',
        b'{bad \\uD800',
        b'["\\uD83D"]',
    ]
    for raw in cases_reject:
        with pytest.raises(ValueError):
            loads_json_strict(raw)

    cases_accept = [
        (b'{"a":"\\uD83D\\uDE00"}', {"a": "😀"}),
        (b'{"a":"\\\\uD800"}', {"a": "\\uD800"}),
        (b'{"emoji":"\\ud83d\\ude80","cjk":"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e"}', {"emoji": "🚀", "cjk": "日本語"}),
        (b'{"a":"ok","b":[1,2,3]}', {"a": "ok", "b": [1, 2, 3]}),
    ]
    for raw, expected in cases_accept:
        assert loads_json_strict(raw) == expected

    # Verify find_lone_surrogate catches BOTH dict keys and nested values!
    assert find_lone_surrogate({"\ud800": "ok"}) == "\ud800"
    assert find_lone_surrogate({"outer": [{"bad\udc00key": 1}]}) == "outer[0].bad\udc00key"
    assert find_lone_surrogate({"outer": {"ok": "val\ud83d"}}) == "outer.ok"
    assert find_lone_surrogate({"outer": {"ok": "😀🚀"}}) is None

    # 1 MiB backslash DoS: even count (literal '\\' * 500k + 'uD800') is valid;
    # odd count (real escaped '\uD800' lone surrogate) MUST raise ValueError fast!
    redos_even = b'{"x":"' + (b"\\" * 1_000_000) + b'uD800"}'
    redos_odd = b'{"x":"' + (b"\\" * 1_000_001) + b'uD800"}'
    t0 = time.perf_counter()
    assert len(loads_json_strict(redos_even)["x"]) == 500_005
    with pytest.raises(ValueError):
        loads_json_strict(redos_odd)
    assert (time.perf_counter() - t0) * 1000.0 < 200.0
    assert isinstance(pydantic_core.from_json(b'{"ok":true}'), dict)
    assert "orjson" not in sys.modules


# ---------------------------------------------------------------------------
# 4. encoding.py: ALL 4 real 129264 leaks fixed + real image preserved
# ---------------------------------------------------------------------------


def test_encoding_all_four_image_placeholder_leaks_sanitized() -> None:
    ph = v41_enc.IMAGE_PLACEHOLDER

    # Leak #1: tool_result content block as plain `str` (encoding.py:340)
    msgs_tr = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "content": f"raw {ph} leaked"}],
        }
    ]
    rendered_tr = v41_enc.encode_messages(msgs_tr, thinking_mode="chat")
    assert ph not in rendered_tr
    assert v41_enc.IMAGE_SANITIZE_REPLACEMENT in rendered_tr

    # Leak #2: tools schema description (encoding.py:508)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": f"Search docs containing {ph}",
                "parameters": {"type": "object", "properties": {f"q_{ph}": {"type": "string"}}},
            },
        }
    ]
    rendered_tools = v41_enc.render_tools(v41_enc.tools_from_openai_format(tools))
    assert ph not in rendered_tools

    # Leak #3: tool_calls arguments key + string value + nested value (encoding.py:523)
    tc = {
        "name": f"call_{ph}",
        "arguments": {f"arg_{ph}": f"val_{ph}", "nested": {"k": ph}},
    }
    rendered_args = v41_enc.encode_arguments_to_dsml(tc)
    assert ph not in rendered_args

    # Leak #4: response_format schema description (encoding.py:622)
    msgs_rf = [
        {
            "role": "system",
            "content": "sys",
            "response_format": {
                "type": "object",
                "description": f"Schema with {ph}",
                "properties": {"x": {"type": "string"}},
            },
        },
        {"role": "user", "content": "hi"},
    ]
    rendered_rf = v41_enc.encode_messages(msgs_rf, thinking_mode="chat")
    assert ph not in rendered_rf

    # Real image block MUST remain untouched!
    msgs_img = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": f"caption {ph}"},
            ],
        }
    ]
    rendered_img, mm = v41_enc.encode_messages(
        msgs_img, thinking_mode="chat", return_multi_modal_data=True
    )
    assert len(mm["images"]) == 1
    assert rendered_img.count(ph) == 1


# ---------------------------------------------------------------------------
# 5. vlm.py _prepared_prompt strict text-only V4.1 reuse & 1x tools conversion
# ---------------------------------------------------------------------------


def test_vlm_prepared_prompt_reuse_and_single_convert_tools() -> None:
    from omlx.engine.vlm import VLMBatchedEngine

    eng = object.__new__(VLMBatchedEngine)
    eng._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    eng._model_name = "mock-v41"
    eng._extract_request_media = lambda msgs: (msgs, msgs, [], [], [])
    eng._apply_chat_template = lambda *a, **kw: "<｜begin▁of▁sentence｜>hi"
    eng._system_prefix_ids = lambda *a, **kw: None
    eng._generation_prompt_text = lambda *a, **kw: ("", False)
    eng._inject_specprefill_system_end = lambda *a, **kw: None
    eng._loaded = True
    eng._is_diffusion_model = False

    fake_tok = SimpleNamespace(
        encode=lambda s, add_special_tokens=False: [1, 2, 3],
        backend_tokenizer=None,
    )
    eng._tokenizer = fake_tok
    eng._v41_text_tokenizer = PurePythonTextTokenizer(fake_tok, image_token_id=129264)

    tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
    fp = eng._prepared_prompt_fingerprint(None, None, tools, add_special_tokens=False)

    # 1) Valid fingerprint + zero 129264 -> reuses prepared_ids WITHOUT rendering!
    render_calls = 0

    def _boom_render(*a, **kw):
        nonlocal render_calls
        render_calls += 1
        return "rendered"

    eng._apply_chat_template = _boom_render
    res = asyncio.run(
        eng._process_chat_messages_async(
            [{"role": "user", "content": "hi"}],
            tools,
            {"_prepared_prompt": ("prompt", [10, 20, 30]), "_prepared_prompt_fp": fp},
        )
    )
    assert res[0] == [10, 20, 30]
    assert render_calls == 0

    # 2) Mismatching fingerprint -> falls back to render + tokenize!
    res2 = asyncio.run(
        eng._process_chat_messages_async(
            [{"role": "user", "content": "hi"}],
            tools,
            {"_prepared_prompt": ("prompt", [10, 20, 30]), "_prepared_prompt_fp": ("bad",)},
        )
    )
    assert render_calls == 1
    assert res2[0] == [1, 2, 3]

    # 3) Stray 129264 in prepared_ids -> MUST reject reuse!
    res3 = asyncio.run(
        eng._process_chat_messages_async(
            [{"role": "user", "content": "hi"}],
            tools,
            {"_prepared_prompt": ("prompt", [10, 129264, 30]), "_prepared_prompt_fp": fp},
        )
    )
    assert render_calls == 2
    assert res3[0] == [1, 2, 3]

    # 4) convert_tools_for_template deduplicated to EXACTLY 1x across chat()!
    async def _fake_generate(**kw):
        return SimpleNamespace(
            text="ok",
            prompt_tokens=3,
            completion_tokens=1,
            finish_reason="stop",
            tool_calls=None,
            logprobs=None,
            cached_tokens=0,
            first_token_at=None,
        )

    eng.generate = _fake_generate
    with patch("omlx.engine.vlm.convert_tools_for_template", wraps=lambda t: t) as spy:
        asyncio.run(
            eng.chat(
                [{"role": "user", "content": "hi"}],
                tools=tools,
            )
        )
        assert spy.call_count == 1

    # 5) Verify server.py-style `_attach_prepared_prompt_fp` ordering matches
    #    `chat_template_kwargs` + `is_partial=True` + `tools`!
    from omlx.server import _attach_prepared_prompt_fp

    ct_kw = {"enable_thinking": True}
    chat_kwargs: dict = {
        "tools": tools,
        "chat_template_kwargs": ct_kw,
        "is_partial": True,
        "_prepared_prompt": ("prompt", [4, 5, 6]),
    }
    _attach_prepared_prompt_fp(
        eng,
        chat_kwargs,
        tools=chat_kwargs.get("tools"),
        chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
        is_partial=chat_kwargs.get("is_partial"),
    )
    render_calls = 0
    res4 = asyncio.run(
        eng._process_chat_messages_async(
            [{"role": "user", "content": "hi"}],
            tools,
            chat_kwargs,
        )
    )
    assert res4[0] == [4, 5, 6]
    assert render_calls == 0


# ---------------------------------------------------------------------------
# 6. remove_special_tokens_preserve_whitespace (zero holdback, stop=["<|"])
# ---------------------------------------------------------------------------


def test_remove_special_tokens_preserve_whitespace_no_holdback() -> None:
    # Trailing/leading whitespace preserved (unlike clean_special_tokens .strip()!).
    assert remove_special_tokens_preserve_whitespace("  ok <|im_end|> ") == "  ok  "
    # Partial `<|` trigger stays intact so stop=["<|"] matches immediately!
    raw = "ok <|"
    cleaned = remove_special_tokens_preserve_whitespace(raw)
    assert cleaned == "ok <|"
    assert "<|" in cleaned
    # Long native V4.1 specials (> 17 chars, up to 36 chars) are never corrupted by holdback.
    long_sp = "<｜place▁holder▁for▁pointer▁replace｜>"
    assert len(long_sp) > 17
    assert remove_special_tokens_preserve_whitespace(f"a {long_sp} b") == f"a {long_sp} b"

    # Confirm vlm.py & batched.py use remove_special_tokens_preserve_whitespace (zero clean_special_tokens calls!).
    for rel in ("omlx/engine/vlm.py", "omlx/engine/batched.py"):
        src = Path(rel).read_text()
        assert "clean_special_tokens(output.output_text)" not in src
        assert src.count("remove_special_tokens_preserve_whitespace(output.output_text)") == 2


# ---------------------------------------------------------------------------
# 7. <= 4T spin-free SASAMSpinPool + 36-slot freelist + LRU-32 Trie
# ---------------------------------------------------------------------------


def test_sasam_spinpool_4t_slab36_lru32_and_ndarray_copy() -> None:
    ext = load_o3b_spec_host()
    pool = ext.SASAMSpinPool()
    assert pool.max_threads() == 4
    assert pool.active_worker_cap() == 4
    assert pool.sa_artifact_slab_capacity() == 36
    assert pool.sa_artifact_free_slots() == 36
    assert pool.max_tenants() == 32

    # Duplicate slot_id rejected via zero-alloc uint64_t seen_mask!
    with pytest.raises(ValueError):
        pool.step_batch([3, 3], [[], []], [[1, 2], [1, 2]], [6, 6])

    # Async nb::ndarray copy-before-enqueue: mutating Python array immediately after
    # submit MUST NOT corrupt the built SA/SAM artifact!
    src = np.array([100 + i for i in range(64)], dtype=np.int32)
    expected_tail = src[:16].tolist()
    pool.submit_slot_prompt_async(0, "tenant_a", src)
    src[:] = 999999  # Mutate caller buffer immediately!

    deadline = time.monotonic() + 2.0
    published = 0
    while time.monotonic() < deadline and published == 0:
        published = pool.drain_pending_publishes()
        if published == 0:
            time.sleep(0.005)
    assert published == 1
    # Staging slab is released immediately once SlotState owns moved data!
    assert pool.sa_artifact_free_slots() == 36

    res = pool.step_batch([0], [[]], [expected_tail], [6])
    assert len(res) == 1
    assert res[0].mode_a_triggered
    assert res[0].draft_tokens[:5] == [116, 117, 118, 119, 120]

    # Repeated async rebuilds must recycle all 36 staging slab slots cleanly (no leak across 50 builds!)
    for k in range(50):
        arr = np.array([200 + (k % 7) + i for i in range(32)], dtype=np.int32)
        pool.submit_slot_prompt_async(1, "tenant_a", arr)
        if k < 49 and (k & 7) == 7:
            pool.drain_pending_publishes()
    deadline_recycle = time.monotonic() + 2.0
    final_pub = 0
    while time.monotonic() < deadline_recycle and (
        final_pub == 0 or pool.sa_artifact_free_slots() < 36
    ):
        final_pub += pool.drain_pending_publishes()
        if final_pub == 0 or pool.sa_artifact_free_slots() < 36:
            time.sleep(0.005)
    assert final_pub == 1
    assert pool.sa_artifact_free_slots() == 36

    # Multi-slot same-tenant trie preservation: slot 1's async merge into "tenant_a"
    # MUST NOT wipe slot 0's earlier "tenant_a" prefix history!
    pool.set_slot_prompt(2, "tenant_a", [9000 + i for i in range(20)])
    r_multi = pool.step_batch([2], [[]], [expected_tail], [6])
    assert r_multi[0].mlen >= 16
    assert r_multi[0].draft_tokens[:5] == [116, 117, 118, 119, 120]

    # >= 48 distinct concurrent slots (0..47, max_slots=64) MUST publish without
    # deadlocking the 36-slot staging slab pool and return free_slots == 36!
    pool64 = ext.SASAMSpinPool(max_slots=64, max_threads=4)
    total_pub = 0
    for s in range(48):
        arr_s = np.array([10000 + s * 64 + i for i in range(32)], dtype=np.int32)
        pool64.submit_slot_prompt_async(s, f"slot_t_{s % 8}", arr_s)
    deadline64 = time.monotonic() + 3.0
    while time.monotonic() < deadline64 and total_pub < 48:
        total_pub += pool64.drain_pending_publishes()
        if total_pub < 48:
            time.sleep(0.005)
    assert total_pub == 48
    assert pool64.sa_artifact_free_slots() == 36

    # LRU-32 TenantPrefixTrie strictly caps tenant count across 128 distinct tenants!
    trie = ext.TenantPrefixTrie(max_depth=16, max_nodes_per_tenant=2048, max_tenants=32)
    for t in range(128):
        trie.insert_sequence(f"t_{t}", [t * 10 + i for i in range(40)])
    assert trie.tenant_count() == 32
    assert trie.max_tenants() == 32
    assert trie.query_suffix("t_0", [0, 1, 2, 3], 4).mlen == 0  # Evicted!
    csr = trie.build_flat_csr("t_127")
    assert csr.footprint_bytes() > 0

    # Legacy caller requesting max_threads=16 MUST be clamped strictly to <= 4!
    pool16 = ext.SASAMSpinPool(max_slots=32, max_threads=16)
    assert pool16.max_threads() == 4
    assert pool16.active_worker_cap() == 4
    time.sleep(0.01)
    assert pool16.parked_worker_count() == 3

    # Double-buffered UnifiedOASAM::swap_from
    sam_a = ext.UnifiedOASAM()
    sam_b = ext.UnifiedOASAM()
    for tok_id in (10, 20, 30, 40, 10, 20, 30):
        sam_b.extend(tok_id)
    assert sam_b.num_tokens() == 7
    assert sam_a.num_tokens() == 0
    sam_a.swap_from(sam_b)
    assert sam_a.num_tokens() == 7
    assert sam_b.num_tokens() == 0

    # Slab-full non-drop + coalescing: burst 48 rapid async builds on slot 2 -> newest MUST publish!
    latest_tail = None
    for k in range(48):
        arr = np.array([5000 + k * 100 + i for i in range(32)], dtype=np.int32)
        latest_tail = arr[:16].tolist()
        latest_expected = arr[16:21].tolist()
        pool.submit_slot_prompt_async(2, "tenant_burst", arr)
    deadline_b = time.monotonic() + 3.0
    got_latest = False
    while time.monotonic() < deadline_b:
        pool.drain_pending_publishes()
        r_b = pool.step_batch([2], [[]], [latest_tail], [6])
        if r_b[0].mode_a_triggered and r_b[0].draft_tokens[:5] == latest_expected:
            got_latest = True
            break
        time.sleep(0.01)
    assert got_latest, "Newest generation was dropped under slab pressure!"
    assert pool.sa_artifact_free_slots() >= 33

    # Workers are spin-free -> idle CPU near 0%
    time.sleep(0.01)
    assert pool.parked_worker_count() == 3
    cpu0 = time.process_time()
    time.sleep(0.15)
    assert (time.process_time() - cpu0) < 0.02


# ---------------------------------------------------------------------------
# 8. BatchGrammarMatcher(max_threads=1) + scalar clear_stops + SPSCEgressRing
# ---------------------------------------------------------------------------


def test_batch_grammar_1t_scalar_clear_stops_and_spsc_egress(tmp_path: Path) -> None:
    tok, _ = _make_bytelevel_bpe_tokenizer(tmp_path)
    hf_tok = _make_hf_fast_wrapper(tok)
    vocab_size = tok.get_vocab_size()
    stop_ids = sorted({int(hf_tok.eos_token_id)}) if hf_tok.eos_token_id is not None else [1]
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=vocab_size))

    # Eager TokenizerInfo -> GrammarCompiler path
    ti = create_tokenizer_info(hf_tok, model, stop_token_ids=stop_ids)
    cg = create_grammar_compiler(hf_tok, model, stop_token_ids=stop_ids, tokenizer_info=ti)
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
    )
    compiled = cg.compile_json_schema(schema)

    from omlx._torch_stub import install as install_torch_stub

    install_torch_stub()
    import xgrammar as xgr

    B = 8
    matchers = [xgr.GrammarMatcher(compiled) for _ in range(B)]
    filler = BatchGrammarBitmaskFiller(
        vocab_size, max_batch=32, ring_depth=3, stop_token_ids=stop_ids
    )
    assert filler.max_threads == 1
    assert filler.ring_depth == 3

    out_bm = filler.fill(matchers)
    assert out_bm.shape == (B, (vocab_size + 31) // 32)

    # Exact parity against serial fill_next_token_bitmask + stop clearing
    ref = np.full((B, (vocab_size + 31) // 32), -1, dtype=np.int32)
    ref_u32 = ref.view(np.uint32)
    pairs = build_stop_clear_pairs(stop_ids)
    for i, m in enumerate(matchers):
        m.fill_next_token_bitmask(ref, i)
        if not m.is_completed():
            scalar_clear_stops(ref_u32, i, pairs)
    assert np.array_equal(out_bm, ref)

    # Invalid draft prefix truncation preserves matcher state cleanly
    open_ids = hf_tok.encode('{"ok":true}', add_special_tokens=False)
    bad_id = 0
    m_trunc = xgr.GrammarMatcher(compiled)
    valid_prefix = open_ids[:2]
    acc = truncate_invalid_draft_prefix(m_trunc, valid_prefix + [bad_id])
    assert acc <= len(valid_prefix)
    assert not m_trunc.is_terminated()

    # SPSC egress ring FIFO + wrap-around + backpressure + collector integration
    ring = SPSCEgressRing(capacity=8)
    for i in range(8):
        assert ring.try_push(i, 100 + i, EGRESS_FLAG_FINISHED if i == 7 else 0)
    assert ring.full
    assert not ring.try_push(99, 999, 0)
    assert ring.stats().overflow_count == 1

    drained = []
    assert ring.drain_into(drained, max_items=4) == 4
    assert [e[0] for e in drained] == [0, 1, 2, 3]
    for i in range(8, 12):
        assert ring.try_push(i, 100 + i, EGRESS_FLAG_TOOL_CALL)
    drained2 = []
    assert ring.drain_into(drained2) == 8
    assert [e[0] for e in drained2] == list(range(4, 12))
    assert ring.empty

    # Bounds check in build_stop_clear_pairs ignores out-of-range stop_token_ids safely
    bounded = build_stop_clear_pairs([-1, 0, 31, vocab_size + 100], bitmask_width=(vocab_size + 31) // 32)
    assert len(bounded) == 2

    # Collector + SPSCEgressRing: producer defers merge until consumer drains AND handles full-ring backpressure!
    ring_bp = SPSCEgressRing(capacity=4)
    col = RequestOutputCollector(aggregate=True)
    col.attach_egress_ring(ring_bp, slot_id=5)
    for i in range(6):  # Exceeds ring capacity 4 -> MUST NOT drop tokens 4 or 5!
        col.put(
            RequestOutput(
                request_id="r1",
                prompt_tokens=4,
                new_token_ids=[40 + i],
                new_text=chr(ord("a") + i),
                output_token_ids=[40 + j for j in range(i + 1)],
                output_text="".join(chr(ord("a") + j) for j in range(i + 1)),
                completion_tokens=i + 1,
                finished=(i == 5),
            )
        )
    merged = col.get_nowait()
    assert merged is not None
    assert merged.new_token_ids == [40, 41, 42, 43, 44, 45]
    assert merged.new_text == "abcdef"
    assert merged.finished is True


def test_engine_pool_dflash_safetensors_stat_cache(tmp_path: Path) -> None:
    from omlx.engine_pool import EnginePool

    sf = tmp_path / "model.safetensors"
    sf.write_bytes(b"12345678")
    pool = object.__new__(EnginePool)
    pool._entries = {}
    pool._scheduler_config = SimpleNamespace(max_num_seqs=8)
    sz1 = pool._dflash_drafter_estimated_bytes(str(tmp_path), None)
    sz2 = pool._dflash_drafter_estimated_bytes(str(tmp_path), None)
    assert sz1 == sz2
    assert len(getattr(pool, "_safetensors_size_cache", {})) == 1
    # Update directory mtime -> cache MUST replace entry in place (still len == 1!).
    now = time.time()
    os.utime(tmp_path, (now + 5.0, now + 5.0))
    pool._dflash_drafter_estimated_bytes(str(tmp_path), None)
    assert len(getattr(pool, "_safetensors_size_cache", {})) == 1
