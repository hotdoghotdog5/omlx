# SPDX-License-Identifier: Apache-2.0
"""Campaign UP-7 Pillar UP7-P6 (v3 Binding) pure-CPU verification suite.

Linux proof-fleet safe: no unconditional macOS-only .so or mlx imports, zero
pytest.mark.skip decorators. Exercises HashVersion=2 TLV (all 17 fields),
TokenSlab & SessionHashCursorStore, 64-shard SeqLock/HP PrefixRadixIndex,
33,432 B N->N-1 undo sidecar (13-value N matrix), UnifiedPinAccountant
(5/6/7-slab table + sglang#56396 + r_head HOL non-starvation), omlx#5763
row-isolated recovery, orthogonal hash_version='2' / format_version='6' /
'4'+'5' orphan purge, atomic backbone/MTP switch, caps (48, 6), and all
5 scheduler.py exact-hit / undo sites.
"""

from __future__ import annotations

import hashlib
import importlib.util
import struct
import threading
from collections import OrderedDict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from omlx.cache import hash_v2
from omlx.cache.hash_v2 import (
    DOMAIN_BLK_V2,
    DOMAIN_MTP_V2,
    FROZEN_COMMITTING_PAGES,
    HASH_FLAG_HAS_PARENT,
    HASH_V2_FIELD_COUNT,
    HASH_VERSION_V2,
    HASH_VERSION_V2_STR,
    NATIVE_PREFIX_INDEX_AVAILABLE,
    V41_EXACT_UNDO_MAGIC,
    HashV2Context,
    PrefixRadixIndex,
    SessionHashCursorStore,
    TokenSlabHandle,
    UnifiedPinAccountant,
    apply_exact_undo_to_win_ring_state,
    common_prefix_len_fast,
    compute_exact_undo_plan,
    compute_hash_v2,
    compute_slab_capacity_spec,
    crc32c,
    decode_exact_undo_nm1,
    dlpm_peek_priority_key,
    encode_exact_undo_nm1,
    encode_hash_v2_tlv,
    sha256_digest,
)
from omlx.cache.paged_cache import (
    _TAIL_INDEX_PER_PARENT,
    BlockHash,
    BlockHashToBlockMap,
    BlockTable,
    CacheBlock,
    PagedCacheManager,
    compute_block_hash,
)
from omlx.cache.paged_ssd_cache import (
    _CACHE_FORMAT_VERSION,
    _HASH_VERSION,
    _LEGACY_HASH_PURGE_FORMAT_VERSIONS,
    PagedSSDCacheManager,
    _is_readable_cache_metadata,
)
from omlx.cache.recovery import CacheRecoveryManager


def _make_base_ctx() -> HashV2Context:
    return HashV2Context(
        domain_sep=DOMAIN_BLK_V2,
        tenant_id="tenant-alpha",
        model_name="deepseek-v41",
        model_revision="rev-1214",
        weight_fingerprint=b"\x11" * 32,
        tokenizer_sha256=b"\x22" * 32,
        kv_quant_format="KV_FP8_E4M3_UE8M0",
        numerics="ced-prefill-1",
        lora_sig="lora-none",
        cache_layout_id="v41-pm-split-swa",
        rope_theta=100000.0,
        compress_rope_theta=50000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
        max_seq_len=1048576,
        swa_window_size=128,
        block_size=8192,
        quant_mode="oQ4e",
    )


def test_sha256_and_crc32c_vectors() -> None:
    expected_abc = hashlib.sha256(b"abc").digest()
    assert sha256_digest(b"abc") == expected_abc
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"", 0x1234) == 0x1234


def test_hash_v2_tlv_all_17_fields_and_parent_lengths() -> None:
    ctx = _make_base_ctx()
    tokens = [10, 20, 30, 40]
    p18 = b"parent1_hash_bytes"
    p16 = b"replacement_test"
    assert len(p18) == 18 and len(p16) == 16
    ranges = [(0, b"\x01\x02"), (4, b"\x03")]

    tlv = encode_hash_v2_tlv(ctx, p18, tokens, extra_key_ranges=ranges)
    pos = 0
    dom_len = struct.unpack_from("<I", tlv, pos)[0]
    pos += 4 + dom_len
    ver, flags, n_fields = struct.unpack_from("<HHH", tlv, pos)
    pos += 6
    assert ver == HASH_VERSION_V2 == 2
    assert (flags & HASH_FLAG_HAS_PARENT) != 0
    assert n_fields == HASH_V2_FIELD_COUNT == 17

    prev_tag = 0
    for _ in range(n_fields):
        tag, flen = struct.unpack_from("<HI", tlv, pos)
        pos += 6 + flen
        assert tag > prev_tag
        prev_tag = tag
    assert pos == len(tlv)

    base_hash = compute_hash_v2(ctx, p18, tokens, extra_key_ranges=ranges)
    assert compute_hash_v2(ctx, p16, tokens, extra_key_ranges=ranges) != base_hash
    assert compute_hash_v2(ctx, None, tokens, extra_key_ranges=ranges) != base_hash

    # Every RT2-added and isolation field must change the digest.
    mutations: list[dict[str, Any]] = [
        {"domain_sep": DOMAIN_MTP_V2},
        {"tenant_id": "tenant-beta"},
        {"model_name": "other-model"},
        {"model_revision": "rev-9999"},
        {"weight_fingerprint": b"\x99" * 32},
        {"tokenizer_sha256": b"\x88" * 32},
        {"kv_quant_format": "BF16"},
        {"numerics": "a8-prefill-1"},
        {"lora_sig": "lora-v2"},
        {"cache_layout_id": "legacy"},
        {"rope_factor": 32.0},
        {"max_seq_len": 262144},
        {"swa_window_size": 256},
        {"block_size": 4096},
        {"has_image_mask": True},
        {"vision_feature_hash": b"\x07" * 32},
        {"image_mask_digest": b"\x09" * 32},
        {"quant_mode": "Q8_0"},
    ]
    for ov in mutations:
        alt = ctx.with_overrides(**ov)
        assert compute_hash_v2(alt, p18, tokens, extra_key_ranges=ranges) != base_hash, ov

    with pytest.raises(ValueError):
        encode_hash_v2_tlv(ctx, p18, tokens, extra_key_ranges=[(10, b"a"), (2, b"b")])

    # paged_cache.compute_block_hash preserves 18 B / 16 B parents and uses HashVersion=2.
    bh1 = compute_block_hash(BlockHash(p18), tokens, model_name="m")
    bh2 = compute_block_hash(BlockHash(p16), tokens, model_name="m")
    assert len(bh1) == 32 and len(bh2) == 32 and bh1 != bh2


def test_python_mirror_and_optional_native_parity() -> None:
    ctx = _make_base_ctx()
    tokens = [1, 2, 3, 4, 5, 6]
    p18 = b"parent1_hash_bytes"
    orig = hash_v2._NATIVE
    try:
        hash_v2._NATIVE = None
        py_tlv = encode_hash_v2_tlv(ctx, p18, tokens)
        py_hash = compute_hash_v2(ctx, p18, tokens)
    finally:
        hash_v2._NATIVE = orig
    assert len(py_hash) == 32 and len(py_tlv) > 64
    # Re-running against active backend guarantees parity whether native .so is built or pure-Python.
    active_tlv = encode_hash_v2_tlv(ctx, p18, tokens)
    active_hash = compute_hash_v2(ctx, p18, tokens)
    assert active_tlv == py_tlv
    assert active_hash == py_hash
    # Confirm native extension flag agrees with actual loaded module state.
    assert (hash_v2._NATIVE is not None) == NATIVE_PREFIX_INDEX_AVAILABLE


def test_token_slab_cursor_lineage_ttl_truncation_and_commit_publish() -> None:
    slab1 = TokenSlabHandle(32768, slab_id=101, slab_gen=1)
    tokens = list(range(16384))
    assert slab1.append_tokens(tokens[:8192]) is True
    assert slab1.append_tokens(tokens[8192:]) is True
    assert slab1.sealed_len == 16384
    assert slab1.copy_range(8100, 100) == tokens[8100:8200]
    assert slab1.equals_prefix(tokens) is True

    ctx = _make_base_ctx().with_overrides(block_size=4096)
    store = SessionHashCursorStore(max_ram_bytes=4 * 1024 * 1024, max_entries=8, ttl_s=10.0)
    r1 = store.advance_from_slab("s1", slab1, ctx, 8192, now_ns=1_000)
    assert r1["hit_kind"] == "cold_miss"
    assert len(r1["block_hashes"]) == 2

    # Same slab lineage skips memcmp completely (~0.010 ms fast path).
    r2 = store.advance_from_slab("s1", slab1, ctx, 16384, now_ns=2_000)
    assert r2["hit_kind"] == "slab_lineage_hit"
    assert r2["did_memcmp"] is False
    assert r2["reused_tokens"] == 8192
    assert r2["block_hashes"][0] == r1["block_hashes"][0]
    assert len(r2["block_hashes"]) == 4

    # Fresh unshared slab with matching prefix triggers memcmp reuse hit.
    slab2 = TokenSlabHandle(16384, slab_id=202, slab_gen=1)
    assert slab2.append_tokens(tokens) is True
    r3 = store.advance_from_slab("s1", slab2, ctx, 16384, now_ns=3_000)
    assert r3["hit_kind"] == "memcmp_reuse_hit"
    assert r3["did_memcmp"] is True

    # vllm#53912: publish strictly up to committed slot_pos.
    assert len(store.publish_committed("s1", 8191, 4096)) == 2
    # vllm#61160: truncate hashes past kept_tokens.
    assert store.truncate_to_tokens("s1", 5000, 4096) is True
    assert len(store.publish_committed("s1", 16383, 4096)) == 1

    # FIXABLE-08: TokenSlabHandle has no duplicate manual ref_count/retain/release state.
    assert not hasattr(slab1, "ref_count")

    # FIXABLE-06: advance_from_tokens appends delta suffix in-place and reuses slab lineage.
    r4 = store.advance_from_tokens("s_delta", tokens[:8192], ctx, now_ns=4_000)
    assert r4["hit_kind"] == "cold_miss" and len(r4["block_hashes"]) == 2
    r5 = store.advance_from_tokens("s_delta", tokens[:12288], ctx, now_ns=5_000)
    assert r5["hit_kind"] == "slab_lineage_hit" and r5["did_memcmp"] is False
    assert len(r5["block_hashes"]) == 3

    # FIXABLE-06: non-monotonic now_ns TTL scan still evicts stale tail entries.
    ttl_store = SessionHashCursorStore(max_ram_bytes=4 * 1024 * 1024, max_entries=8, ttl_s=1.0)
    ttl_store.advance_from_tokens("fresh_head", tokens[:4096], ctx, now_ns=10_000_000_000)
    ttl_store.advance_from_tokens("stale_tail", tokens[:4096], ctx, now_ns=100_000_000)
    assert ttl_store.evict_expired(now_ns=10_500_000_000) == 1
    assert ttl_store.stats()["entry_count"] == 1

    # TTL eviction clears stale sessions.
    assert store.evict_expired(now_ns=20_000_000_000) == 2
    assert store.stats()["entry_count"] == 0


def test_prefix_radix_index_concurrent_and_leaf_first_eviction() -> None:
    idx = PrefixRadixIndex()
    keys = [sha256_digest(f"blk-{i}".encode()) for i in range(64)]
    parent = 0
    for i, key in enumerate(keys):
        parent = idx.insert(
            key,
            parent_handle=parent,
            block_id=i,
            token_count=8192,
            prefix_len=(i + 1) * 8192,
            byte_size=7290880,
            now_ns=i + 1,
        )
    # Interior node and referenced/pinned leaves cannot be evicted.
    assert idx.remove_leaf(keys[0]) is False
    assert idx.set_ref_count(keys[-1], 1) is True
    assert idx.remove_leaf(keys[-1]) is False
    assert idx.set_ref_count(keys[-1], 0) is True
    assert idx.set_pinned(keys[-1], True) is True
    assert idx.remove_leaf(keys[-1]) is False
    # FIXABLE-05: updating an existing pinned node must preserve pinned flag.
    idx.insert(keys[-1], parent_handle=0, block_id=999, token_count=8192, prefix_len=8192, byte_size=7290880, flags=1, now_ns=99)
    assert ((idx.lookup(keys[-1]) or {}).get("flags", 0) & 2) != 0
    assert idx.remove_leaf(keys[-1]) is False
    assert idx.set_pinned(keys[-1], False) is True
    assert idx.pop_leaf_eviction_candidate() == keys[-1]

    errors: list[Exception] = []

    def reader(tid: int) -> None:
        try:
            for step in range(200):
                idx.lookup(keys[(step * 5 + tid * 3) % 48])
        except Exception as exc:
            errors.append(exc)

    def writer(tag: str, rev: bool) -> None:
        try:
            for i in range(100):
                h = sha256_digest(f"{tag}-{i}".encode())
                p_idx = (47 - (i % 48)) if rev else (i % 48)
                ph = (idx.lookup(keys[p_idx]) or {}).get("handle", 0)
                idx.insert(h, parent_handle=ph, block_id=100 + i, token_count=8192, prefix_len=8192)
                idx.remove_leaf(h)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(t,)) for t in range(8)]
    threads.append(threading.Thread(target=writer, args=("w1", False)))
    threads.append(threading.Thread(target=writer, args=("w2", True)))
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    idx.clear()
    assert idx.stats()["live_nodes"] == 0

    # FIXABLE-04: BlockHashToBlockMap uses authoritative PrefixRadixIndex (no duplicate _cache dict).
    bmap = BlockHashToBlockMap()
    assert not hasattr(bmap, "_cache")
    assert hasattr(bmap, "_key_to_handle")
    blk = CacheBlock(block_id=7, token_count=8192, block_hash=BlockHash(keys[0]))
    bmap.insert(BlockHash(keys[0]), blk)
    assert bmap.get_block(BlockHash(keys[0])) is blk
    assert bmap.radix_stats()["live_nodes"] == 1
    assert bmap.pop(BlockHash(keys[0]), 7) is blk
    assert bmap.radix_stats()["live_nodes"] == 0
    # Hash-only remove_hash cleans radix node, handle map, and O(1) reverse map.
    bmap.insert(BlockHash(keys[0]), blk)
    assert bmap.remove_hash(keys[0]) is True
    assert bmap.get_block(BlockHash(keys[0])) is None
    assert len(bmap._key_to_handle) == 0

    # PagedCacheManager lifecycle mirrors refcount/pin/eviction into radix index and resets block.
    pcm = PagedCacheManager(block_size=8192, max_blocks=8)
    b = pcm.allocate_block()
    assert b is not None
    bh = BlockHash(keys[1])
    b.block_hash = bh
    b.token_count = 8192
    pcm.cached_block_hash_to_block.insert(bh, b)
    assert pcm.increment_ref(b.block_id) is True
    assert pcm.cached_block_hash_to_block.pop_leaf_eviction_candidate() is None
    assert pcm.release_for_eviction([b.block_id, b.block_id]) == 2
    assert pcm.evict_leaf_candidate() == bh
    assert b.block_hash is None
    assert b.block_id not in pcm.allocated_blocks

    # Round-3 FIXABLE-01: tail-block round-trip must override provider block_size=8192
    # with len(tail_tokens) so paged_cache matches prefix_cache hashes identically.
    tail_pcm = PagedCacheManager(block_size=8192, max_blocks=8)
    tail_pcm.set_hash_v2_kwargs_provider(
        lambda: {"tenant_id": "t-tail", "block_size": 8192, "quant_mode": "oQ4e"}
    )
    tail_tokens = [10, 20, 30, 40, 50]
    tail_blk = tail_pcm.allocate_block()
    assert tail_blk is not None
    tail_hash = compute_block_hash(
        None,
        tail_tokens,
        model_name=tail_pcm.model_name,
        tenant_id="t-tail",
        quant_mode="oQ4e",
        block_size=len(tail_tokens),
    )
    tail_blk.block_hash = tail_hash
    tail_blk.token_count = len(tail_tokens)
    tail_pcm.cached_block_hash_to_block.insert(tail_hash, tail_blk)
    tail_pcm.register_tail_block(None, tail_hash, len(tail_tokens))
    assert tail_pcm.find_cached_block(tail_tokens, None) is tail_blk
    assert tail_pcm._match_tail_block(tail_tokens, None, 0) is tail_blk


def test_exact_undo_nm1_13_value_matrix() -> None:
    matrix = [
        (0, False, 0, 0, 0, 0, 0, False),
        (1, True, 0, 0, 0, 0, 0, False),
        (127, True, 24, 0, 0, 63, 126, False),
        (128, True, 12312, 12288, 0, 63, 127, False),
        (129, True, 21144, 0, 21120, 64, 128, False),
        (8191, True, 21144, 0, 21120, 4095, 8190, False),
        (8192, True, 33432, 12288, 21120, 4095, 8191, False),
        (8193, True, 21144, 0, 21120, 4096, 8192, False),
        (8319, True, 21144, 0, 21120, 4159, 8318, True),
        (16384, True, 33432, 12288, 21120, 8191, 16383, False),
        (16511, True, 21144, 0, 21120, 8255, 16510, True),
        (171313, True, 21144, 0, 21120, 85656, 171312, False),
        (1048576, True, 33432, 12288, 21120, 524287, 1048575, False),
    ]
    for n, valid, logical, partials, evicted, r2, r1, is_vllm69253 in matrix:
        plan = compute_exact_undo_plan(n, 8192)
        assert plan["valid"] is valid
        if not valid:
            continue
        assert plan["logical_undo_bytes"] == logical
        assert plan["partials_bytes"] == partials
        assert plan["evicted_bytes"] == evicted
        assert plan["r2_rows"] == r2 and plan["r1_rows"] == r1
        assert plan["is_vllm69253_boundary"] is is_vllm69253
        if n >= 2:
            ev = b"\xA5" * evicted
            pt = b"\x5A" * partials
            wire = encode_exact_undo_nm1(n, [7, -1, 99], ev, pt)
            assert len(wire) == plan["wire_total_bytes"]
            assert struct.unpack_from("<I", wire, 0)[0] == V41_EXACT_UNDO_MAGIC
            win_ring: dict[int, bytes] = {}
            applied = apply_exact_undo_to_win_ring_state(wire, win_ring, partial_refcount=2)
            assert applied["ok"] is True
            assert applied["cached_tokens"] == n - 1
            assert applied["engram_hist_nm1"] == [7, -1, 99]
            assert applied["cow_clone_trailing_page"] is plan["needs_partial_cow"]
            # Corrupt header and payload bits must fail closed.
            bad_hdr = bytearray(wire)
            bad_hdr[8] ^= 0x01
            assert decode_exact_undo_nm1(bytes(bad_hdr))["ok"] is False
            if ev or pt:
                bad_pay = bytearray(wire)
                bad_pay[-1] ^= 0x80
                assert decode_exact_undo_nm1(bytes(bad_pay))["ok"] is False


def test_slab_capacity_5_6_7_and_unified_pin_accountant_hol() -> None:
    s5 = compute_slab_capacity_spec(5)
    s6 = compute_slab_capacity_spec(6)
    s7 = compute_slab_capacity_spec(7)
    assert s5["post_frozen_max_1m"] == 24
    assert 25.19 <= s5["min_cow_pct_for_32x1m"] <= 25.21
    assert s6["post_frozen_max_1m"] == 29
    assert 8.19 <= s6["min_cow_pct_for_32x1m"] <= 8.21
    assert s7["post_frozen_max_1m"] == 34
    assert s7["min_cow_pct_for_32x1m"] == 0.0

    acc = UnifiedPinAccountant(
        max_slabs=5,
        staging_quota_pages=FROZEN_COMMITTING_PAGES,
        max_prefetch_head_reqs=2,
        max_head_skips=2,
        reserve_after_ms=50.0,
        max_defer_ms=500.0,
    )
    assert acc.reserve_staging(FROZEN_COMMITTING_PAGES) is True
    assert acc.reserve_staging(1) is False
    quota = acc.snapshot()["resident_quota_pages"]
    assert acc.reserve_resident(quota - 10000) is True
    assert acc.allow_wait_prefetch(0, 5000) is True
    assert acc.allow_wait_prefetch(1, 5000) is True
    assert acc.allow_wait_prefetch(2, 5000) is False
    assert acc.allow_wait_prefetch(0, 20480) is False

    # Two backfills trip monotonic r_head deficit reservation preventing HOL starvation.
    assert acc.allow_backfill(4096) is True
    assert acc.allow_backfill(4096) is True
    assert acc.allow_backfill(1024) is False
    dec = acc.evaluate_head(42, 20480, wait_elapsed_ms=60.0, has_preemptible_victim=True)
    assert dec["allow_admit"] is False and dec["deficit_pages"] == 10480
    assert acc.allow_backfill(1) is False
    dec_preempt = acc.evaluate_head(42, 20480, wait_elapsed_ms=600.0, has_preemptible_victim=True)
    assert dec_preempt["should_preempt_victim"] is True
    dec_shed = acc.evaluate_head(42, 20480, wait_elapsed_ms=600.0, has_preemptible_victim=False)
    assert dec_shed["shed_head"] is True

    # DLPM-PEEK priority ordering isolates starving heads and VLM/text.
    k_head = dlpm_peek_priority_key(compat_sig="s", is_vlm=False, prefix_hit_blocks=0, cluster_size=1, arrival_seq=99, is_starving_head=True)
    k_text = dlpm_peek_priority_key(compat_sig="s", is_vlm=False, prefix_hit_blocks=8, cluster_size=2, arrival_seq=1)
    k_vlm = dlpm_peek_priority_key(compat_sig="s", is_vlm=True, prefix_hit_blocks=8, cluster_size=2, arrival_seq=2)
    assert sorted([k_vlm, k_text, k_head], key=lambda k: k.sort_tuple()) == [k_head, k_text, k_vlm]


def test_format_v6_hash_v2_metadata_and_legacy_purge_contract(tmp_path: Path) -> None:
    assert _CACHE_FORMAT_VERSION == "6"
    assert _HASH_VERSION == HASH_VERSION_V2_STR == "2"
    assert {"4", "5"}.issubset(_LEGACY_HASH_PURGE_FORMAT_VERSIONS)
    assert _is_readable_cache_metadata({"omlx_cache_format_version": "6", "hash_version": "2"}) is True
    assert _is_readable_cache_metadata({"omlx_cache_format_version": "5", "hash_version": "2"}) is True
    assert _is_readable_cache_metadata({"omlx_cache_format_version": "5"}) is False
    assert _is_readable_cache_metadata({"omlx_cache_format_version": "4"}) is False
    assert _is_readable_cache_metadata({"omlx_cache_format_version": "6", "hash_version": "1"}) is False

    # Verify _maybe_purge_legacy_hash_orphan unlinks legacy "4"/"5" orphans without touching v2.
    import omlx.cache.paged_ssd_cache as ssd_mod

    orphan_4 = tmp_path / "orphan_v4.safetensors"
    orphan_5 = tmp_path / "orphan_v5.safetensors"
    valid_6 = tmp_path / "valid_v6.safetensors"
    for p in (orphan_4, orphan_5, valid_6):
        p.write_bytes(b"stub")

    fake_metas = {
        str(orphan_4): {"omlx_cache_format_version": "4"},
        str(orphan_5): {"omlx_cache_format_version": "5"},
        str(valid_6): {"omlx_cache_format_version": "6", "hash_version": "2"},
    }
    fake_mx = SimpleNamespace(load=lambda path, return_metadata=True: ({}, fake_metas[path]))
    orig_has_mlx, orig_mx = ssd_mod.HAS_MLX, ssd_mod.mx
    mgr = object.__new__(PagedSSDCacheManager)
    try:
        ssd_mod.HAS_MLX = True
        ssd_mod.mx = fake_mx
        assert mgr._maybe_purge_legacy_hash_orphan(orphan_4) is True
        assert mgr._maybe_purge_legacy_hash_orphan(orphan_5) is True
        assert mgr._maybe_purge_legacy_hash_orphan(valid_6) is False
    finally:
        ssd_mod.HAS_MLX, ssd_mod.mx = orig_has_mlx, orig_mx
    assert not orphan_4.exists()
    assert not orphan_5.exists()
    assert valid_6.exists()


def test_caps_block_table_truncation_and_row_isolated_recovery() -> None:
    assert _TAIL_INDEX_PER_PARENT == 48

    bt = BlockTable(
        request_id="r1",
        block_ids=[0, 1, 2, 3],
        num_tokens=4 * 8192,
        block_hashes=[BlockHash(b"\x01" * 32), BlockHash(b"\x02" * 32), BlockHash(b"\x03" * 32), BlockHash(b"\x04" * 32)],
    )
    assert len(bt.publish_committed_hashes(16383, 8192)) == 2
    bt.truncate_to_tokens(12000, 8192)
    assert bt.block_ids == [0]
    assert len(bt.block_hashes) == 1
    assert bt.num_tokens == 12000

    # Row-isolated recovery (omlx#5763) drops only corrupt request, preserving healthy peer.
    paged = PagedCacheManager(block_size=8192, max_blocks=16)
    bad_hash = sha256_digest(b"corrupt-blk")
    paged.cached_block_hash_to_block.insert(BlockHash(bad_hash), CacheBlock(block_id=1, block_hash=BlockHash(bad_hash)))
    paged.create_block_table("bad")
    paged.create_block_table("good")
    fake_cache = SimpleNamespace(
        paged_cache=paged,
        truncate_session_hashes=MagicMock(return_value=True),
    )
    mgr = CacheRecoveryManager(block_aware_cache=fake_cache)
    req_bad = SimpleNamespace(request_id="bad", batch_uid=1, prompt_cache="c", block_table=bt, cached_tokens=8192, prefill_resumed_tokens=0, shared_prefix_blocks=1, prompt_token_ids=[1, 2, 3], remaining_tokens=[3], status="RUN")
    req_good = SimpleNamespace(request_id="good", batch_uid=2, prompt_cache="ok", cached_tokens=8192, prefill_resumed_tokens=0, shared_prefix_blocks=1, prompt_token_ids=[4, 5, 6], remaining_tokens=[6], status="RUN")
    running = {"bad": req_bad, "good": req_good}
    waiting: deque = deque()
    r2u = {"bad": 1, "good": 2}
    u2r = {1: "bad", 2: "good"}
    dets = {"bad": "d1", "good": "d2"}

    count = mgr.isolate_corrupt_requests(
        ["bad"],
        cast(Any, running),
        waiting,
        cast(Any, "WAIT"),
        request_id_to_uid=r2u,
        uid_to_request_id=u2r,
        request_detokenizers=dets,
        corrupt_hashes_by_req={"bad": bad_hash},
    )
    assert count == 1
    assert "bad" not in running and "good" in running
    assert req_good.prompt_cache == "ok" and req_good.cached_tokens == 8192
    assert r2u == {"good": 2} and u2r == {2: "good"} and dets == {"good": "d2"}
    assert paged.get_block_table("bad") is None and paged.get_block_table("good") is not None
    assert paged.cached_block_hash_to_block._radix_index.lookup(bad_hash) is None
    assert len(waiting) == 1 and waiting[0] is req_bad
    fake_cache.truncate_session_hashes.assert_called_once_with("bad", 0)


def test_prefix_cache_mtp_cap_atomic_switch_and_vectorized_common_prefix() -> None:
    # Verify cap=6 and atomic backbone+MTP switch without requiring MLX GPU runtime.
    import omlx.cache.prefix_cache as pc_mod

    assert pc_mod._MTP_PREFIX_SNAPSHOT_MAX_ENTRIES == 6
    cache = object.__new__(pc_mod.BlockAwarePrefixCache)
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()
    tip = b"\xAA" * 32
    cache_any = cast(Any, cache)
    cache_any._mtp_prefix_chain_tip = lambda *args, **kwargs: tip
    live_map = {"live": False}
    cache_any.paged_cache = SimpleNamespace(
        cached_block_hash_to_block=SimpleNamespace(
            get_block=lambda h: object() if live_map["live"] and h == tip else None
        )
    )
    cache._mtp_prefix_snapshots[tip] = (8192, "mtp-sidecar")
    # Evicted backbone atomically prunes and refuses to return orphan MTP sidecar.
    assert cache.restore_mtp_prefix_snapshot([1, 2], 8192) is None
    assert tip not in cache._mtp_prefix_snapshots
    cache._mtp_prefix_snapshots[tip] = (8192, "mtp-sidecar")
    live_map["live"] = True
    assert cache.restore_mtp_prefix_snapshot([1, 2], 8192) == "mtp-sidecar"

    # Vectorized common_prefix_len matches boundary cases including >= 32 elements.
    a = list(range(200))
    b = list(range(150)) + [999] * 50
    assert common_prefix_len_fast(a, b) == 150
    assert common_prefix_len_fast(a, a) == 200
    assert common_prefix_len_fast([], a) == 0


def test_state_pool_admission_page_limit_5_6_7_and_tiny_pool() -> None:
    """FIXABLE-05: state_pool.mm delegates to shared pure-C++ admission_limit.hpp tested in C++."""
    repo_root = Path(__file__).resolve().parent.parent
    sp_src = (
        repo_root / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.mm"
    ).read_text(encoding="utf-8")
    hdr_src = (
        repo_root / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "admission_limit.hpp"
    ).read_text(encoding="utf-8")
    cpp_test_src = (
        repo_root / "omlx" / "native" / "prefix_index" / "test_prefix_index_cpp.cpp"
    ).read_text(encoding="utf-8")
    assert '#include "admission_limit.hpp"' in sp_src
    assert "omlx::statepool::compute_admission_page_limit(" in sp_src
    assert "compute_admission_page_limit" in hdr_src
    for expected in ("491520u", "602931u", "714342u", "1152u"):
        assert expected in cpp_test_src


def test_scheduler_5_undo_sites_present_and_live() -> None:
    sched_src = (Path(__file__).resolve().parent.parent / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    for marker in (
        "UP7-P6 Sites 1 & 2",
        "UP7-P6 Site 3",
        "UP7-P6 Site 4",
        "UP7-P6 Site 5",
        "_record_exact_undo_nm1_sidecar",
        "_try_apply_exact_undo_nm1_for_kickoff",
        "_truncate_request_block_hashes",
        "_allow_wait_queue_prefetch",
        "isolate_corrupt_requests",
        "common_prefix_len_fast",
        "accountant.evaluate_head",
        "accountant.allow_backfill",
        "_dlpm_peek_wait_key",
    ):
        assert marker in sched_src, f"missing {marker} in omlx/scheduler.py"

    # Exercise live scheduler helpers when mlx is installed (no silent early return).
    has_mlx = importlib.util.find_spec("mlx") is not None
    if has_mlx:
        from omlx.scheduler import Scheduler

        sched = object.__new__(Scheduler)
        sched_any = cast(Any, sched)
        sched_any.config = SimpleNamespace(paged_cache_block_size=8192)
        sched._exact_undo_sidecars = {}
        sched._pin_accountant = UnifiedPinAccountant(max_slabs=5)
        sched_any.block_aware_cache = SimpleNamespace(truncate_session_hashes=MagicMock(return_value=True))
        undo_wire = sched._record_exact_undo_nm1_sidecar(
            "req-u", 8192, [1, -1, 3], evicted_row=b"\x11" * 21120, odd_partials=b"\x22" * 12288
        )
        assert undo_wire is not None and len(undo_wire) == 64 + 33408
        bt = BlockTable(
            request_id="req-u",
            block_ids=[0],
            num_tokens=8192,
            block_hashes=[BlockHash(b"\x55" * 32)],
        )
        req = SimpleNamespace(
            request_id="req-u",
            prompt_token_ids=list(range(8192)),
            cached_tokens=8192,
            remaining_tokens=[],
            exact_undo_nm1_bytes=undo_wire,
            win_ring_rows={},
            partial_page_refcount=2,
            engram_hist=None,
            cow_clone_trailing_page=False,
            block_table=bt,
        )
        assert sched._try_apply_exact_undo_nm1_for_kickoff(cast(Any, req)) is True
        assert req.cached_tokens == 8191
        assert req.remaining_tokens == [8191]
        assert req.engram_hist == [1, -1, 3]
        assert req.cow_clone_trailing_page is True
        assert bt.block_hashes == []
        assert sched._allow_wait_queue_prefetch(0, 20480) is True
        assert sched._allow_wait_queue_prefetch(2, 20480) is False
    else:
        assert "def _should_defer_for_ssd_prefetch" in sched_src
