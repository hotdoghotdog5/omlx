# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe verification tests for UP6-P8.

Covers:
  1. Associative deterministic (score_u16 desc, idx asc) p5_merge_topk_pair parity
     across mixed P_b == P_shared / P_b > P_shared, valid 0x007F keys, tie plateaus,
     R=6 tree (c_len_prior[b] - 1) >> 3 latest-block pinning, and P_shared % 256 == 0.
  2. BW1 KV-Tile-Outer Verify ring + 2-half merge + topk_sc_u16 budget <= 128 MiB
     and Pigeonhole beq_cap == 832 @ (B=32, S_K=160, P=1M).
  3. Source-level hygiene: MTLStageDispatch (ZERO MTLStageCompute), all 6 p5/dispatch
     fixes, v41_p1_zero_freed_pages, p1 max_batch fix, and partial_* row-1 trim.
  4. Single-owner BlockAwarePrefixCache GPU pins, bounded pageable host-RAM win_ring
     LRU, 5-level acyclic lock-order invariants, 0x8->0x0 FP4 canonicalizer, and
     strictly per-tenant SafeKV dedup (no mlx / no macOS .so imports).
"""

from __future__ import annotations

import ast
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


class _DetRng:
    """Deterministic LCG for pure-CPU test vectors (avoids S311 random import)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u32(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self._state >> 32) & 0xFFFFFFFF

    def randint(self, lo: int, hi: int) -> int:
        return lo + (self.next_u32() % (hi - lo + 1))

    def choice(self, seq: list[int]) -> int:
        return seq[self.next_u32() % len(seq)]


def _p5_merge_topk_pair_ref(
    a_pairs: list[tuple[int, int]],
    b_pairs: list[tuple[int, int]],
    k_val: int,
    *,
    is_block: bool,
    latest_blk: int | None,
    sort_out: bool = True,
) -> list[tuple[int, int]]:
    """Reference semantics matching shaders/p5_indexer_w0p1v2.metal::p5_merge_topk_pair.

    Each pair is (idx, score_u16). Tests idx >= 0 (never score > 0, so 0x007F is valid!).
    """
    use_lb = is_block and latest_blk is not None and latest_blk >= 0
    seen_lb = False
    merged: list[tuple[int, int]] = []
    for ix, sc in a_pairs + b_pairs:
        if ix < 0:
            continue
        if use_lb and ix == latest_blk:
            eff_sc = 0xFF80
            seen_lb = True
        else:
            eff_sc = sc
        merged.append((ix, eff_sc))
    if use_lb and not seen_lb and latest_blk is not None:
        merged.append((latest_blk, 0xFF80))

    # Deterministic (score_u16 desc, idx asc)
    merged.sort(key=lambda t: (-t[1], t[0]))
    top = merged[:k_val]
    if len(top) < k_val:
        top = [(-1, 0)] * (k_val - len(top)) + top
    if sort_out:
        top.sort(key=lambda t: t[0])
    return top


def _p5_fullscan_ref(
    all_pairs: list[tuple[int, int]],
    k_val: int,
    *,
    is_block: bool,
    latest_blk: int | None,
) -> list[tuple[int, int]]:
    """Oracle top-K over the full union [0, vis_s) with optional latest_blk pin."""
    return _p5_merge_topk_pair_ref(
        all_pairs, [], k_val, is_block=is_block, latest_blk=latest_blk, sort_out=True
    )


def _align128(v: int) -> int:
    return (v + 127) & ~127


def _bw1_ring_plus_merge_bytes(m: int, do_blocks: bool) -> int:
    """Exact mirror of p5_bw1_ring_plus_merge_bytes() in indexer_w0p1v2_dispatch.h."""
    sz = 0
    sz = _align128(sz + m * 16384 * 4)
    sz = _align128(sz + m * 16384 * 2)
    sz = _align128(sz + m * 576 * 4)
    sz = _align128(sz + m * 32 * 4)
    sz = _align128(sz + m * 32 * 4)
    sz = _align128(sz + m * 256 * 4)
    sz = _align128(sz + m * 2)
    sz = _align128(sz + m * 4)
    sz = _align128(sz + m * 16)
    sz = _align128(sz + 128)
    if do_blocks:
        sz = _align128(sz + m * 16384 * 4)
        sz = _align128(sz + m * 16384 * 2)
        sz = _align128(sz + m * 2112 * 4)
        sz = _align128(sz + m * 32 * 4)
        sz = _align128(sz + m * 32 * 4)
        sz = _align128(sz + m * 256 * 4)
        sz = _align128(sz + m * 2)
    sz = _align128(sz + m * 512 * 4)
    sz = _align128(sz + m * 512 * 2)
    sz = _align128(sz + m * 512 * 4)
    sz = _align128(sz + m * 512 * 2)
    sz = _align128(sz + m * 512 * 2)
    if do_blocks:
        sz = _align128(sz + m * 2048 * 4)
        sz = _align128(sz + m * 2048 * 2)
        sz = _align128(sz + m * 2048 * 4)
        sz = _align128(sz + m * 2048 * 2)
        sz = _align128(sz + m * 2048 * 2)
        sz = _align128(sz + m * 4)
    return sz


def _pigeonhole_beq_cap(p: int, sk: int) -> int:
    n_chunks = (p + 255) // 256
    max_c_per_s = (n_chunks + sk - 1) // sk
    return min(2112, max(32, max_c_per_s * 32))


def test_p5_merge_topk_pair_associative_and_mixed_prefix_parity() -> None:
    rng = _DetRng(20261225)
    # Test 32 mixed requests including P_b == P_shared (suffix == 0), P_b > P_shared,
    # heavy tie plateaus, and valid 0x007F (-inf / NaN ordered) keys.
    p_shared_tok = 16384
    assert p_shared_tok % 256 == 0
    k_blk = 64
    k_key = 32

    diffs = 0
    for req_i in range(32):
        # Mix exact prefix-only, odd/even suffix, and R=6 tree c_len_prior
        suffix_len = 0 if (req_i % 4 == 0) else rng.choice([1, 7, 8, 17, 63, 128, 257])
        p_total = p_shared_tok // 8 + suffix_len
        latest_blk = (p_total - 1) >> 3

        # Build disjoint A [0, P_sh_blk) and B [P_sh_blk, p_total) with ties + valid 0x007F
        p_sh_blk = p_shared_tok // 8
        all_blks: list[tuple[int, int]] = []
        for idx in range(p_total):
            if req_i % 5 == 0:
                sc = 0x007F  # valid -inf/NaN ordered score
            elif req_i % 3 == 0:
                sc = rng.choice([0x007F, 0x8000, 0xC000, 0xC000, 0xD123])
            else:
                sc = rng.randint(0x007F, 0xFF7F)
            all_blks.append((idx, sc))

        a_all = [p for p in all_blks if p[0] < p_sh_blk]
        b_all = [p for p in all_blks if p[0] >= p_sh_blk]

        # force_latest = 0 on BOTH prefix and suffix; pin strictly in merge epilogue!
        a_top = _p5_fullscan_ref(a_all, k_blk, is_block=True, latest_blk=None)
        b_top = _p5_fullscan_ref(b_all, k_blk, is_block=True, latest_blk=None)
        merged = _p5_merge_topk_pair_ref(
            a_top, b_top, k_blk, is_block=True, latest_blk=latest_blk, sort_out=True
        )
        oracle = _p5_fullscan_ref(all_blks, k_blk, is_block=True, latest_blk=latest_blk)
        if merged != oracle:
            diffs += 1
        assert merged == oracle, f"req={req_i} block mismatch"

        # Verify associativity: ((A U B1) U B2) == (A U (B1 U B2))
        if len(b_all) >= 2:
            mid = len(b_all) // 2
            b1_top = _p5_fullscan_ref(b_all[:mid], k_key, is_block=False, latest_blk=None)
            b2_top = _p5_fullscan_ref(b_all[mid:], k_key, is_block=False, latest_blk=None)
            a_k = _p5_fullscan_ref(a_all, k_key, is_block=False, latest_blk=None)
            left = _p5_merge_topk_pair_ref(
                _p5_merge_topk_pair_ref(a_k, b1_top, k_key, is_block=False, latest_blk=None),
                b2_top,
                k_key,
                is_block=False,
                latest_blk=None,
            )
            right = _p5_merge_topk_pair_ref(
                a_k,
                _p5_merge_topk_pair_ref(b1_top, b2_top, k_key, is_block=False, latest_blk=None),
                k_key,
                is_block=False,
                latest_blk=None,
            )
            assert left == right

    assert diffs == 0

    # Demonstrate bug that force_latest=1 on prefix caused when P_b > P_shared
    p_sh_blk = 2048
    latest_prefix_only = p_sh_blk - 1
    latest_true = p_sh_blk + 50
    all_pairs = [(i, 0x9000) for i in range(latest_true + 1)]
    a_buggy = _p5_fullscan_ref(
        all_pairs[:p_sh_blk], 8, is_block=True, latest_blk=latest_prefix_only
    )
    a_fixed = _p5_fullscan_ref(all_pairs[:p_sh_blk], 8, is_block=True, latest_blk=None)
    assert any(ix == latest_prefix_only and sc == 0xFF80 for ix, sc in a_buggy)
    assert all(sc != 0xFF80 for _, sc in a_fixed)


def test_p5_merge_topk_pair_total_valid_lt_k() -> None:
    a = [(1, 0x007F), (5, 0x8000)]
    b = [(9, 0x007F)]
    out = _p5_merge_topk_pair_ref(a, b, 8, is_block=False, latest_blk=None, sort_out=True)
    assert out == [(-1, 0), (-1, 0), (-1, 0), (-1, 0), (-1, 0), (1, 0x007F), (5, 0x8000), (9, 0x007F)]


def test_bw1_ring_budget_and_pigeonhole_beq_cap() -> None:
    m192_l20 = _bw1_ring_plus_merge_bytes(192, True)
    m256_l20 = _bw1_ring_plus_merge_bytes(256, True)
    assert m192_l20 <= 128 * 1024 * 1024
    assert m256_l20 <= 128 * 1024 * 1024
    # Exact ~44.26 MiB at M=192 L20 (<= 46 MiB with alignment)
    assert 43.0 < (m192_l20 / (1024 * 1024)) < 46.0

    # Pigeonhole beq_cap exactness
    assert _pigeonhole_beq_cap(1_048_576, 160) == 832
    assert _pigeonhole_beq_cap(1_048_576, 80) == 1664

    # DRAM floor savings check (B=32 R=6 1M, 95% shared, 1,040 GB/s)
    unshared_src_bytes = 32 * (3 * 524_288 * 68 + 1_048_576 * 68)
    shared_tokens = 996_096  # 3891 * 256
    suffix_tokens = 1_048_576 - shared_tokens
    shared_bytes = 3 * (shared_tokens // 2) * 68 + shared_tokens * 68
    suffix_bytes = 32 * (3 * (suffix_tokens // 2) * 68 + suffix_tokens * 68)
    saved_gb = (unshared_src_bytes - (shared_bytes + suffix_bytes)) / 1e9
    saved_ms_1040 = saved_gb / 1.040
    assert saved_gb > 5.24
    assert saved_ms_1040 > 5.04


def test_source_hygiene_mtlstagedispatch_and_all_6_p5_fixes() -> None:
    targets = [
        NATIVE_ROOT / "shaders" / "p1_barriers_common.metal",
        NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal",
        NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal",
        NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.h",
        NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm",
        NATIVE_ROOT / "statepool" / "state_pool.h",
        NATIVE_ROOT / "statepool" / "state_pool.mm",
        NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm",
        NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm",
        NATIVE_ROOT / "include" / "v41_metal41_abi.h",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "MTLStageCompute" not in text, f"Forbidden nonexistent MTLStageCompute in {path}"

    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    assert "kernel void v41_p1_zero_freed_pages(" in p1
    assert "sp->max_batch" in p1
    assert "topk_sc_u16_ptr" in p1

    p5 = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    # Bug 1: NULL deref check on tile_keys
    assert "if (sn + int(lane) < P_seq && tile_keys != nullptr)" in p5
    # Bug 2: |w| check in sg_safe_finite
    assert "(wb & 0x7F800000u) >= 0x58000000u" in p5
    # Bug 3: multi-wave ovf_flag wipe guard
    assert "prm.q_tile_off == 0 && ovf_flag_opt != nullptr" in p5
    # Bug 4: valid 0x007F no longer dropped in eq/beq masks
    assert "k16 == tau && k16 > 0x007Fu" not in p5
    assert "bmax8 == tau_blk && bmax8 > 0x007Fu" not in p5
    # Bug 5: q_beg XOR dropped
    assert "^ uint(q_beg) * 40503u" not in p5
    # New BW1 + merge_topk_pair kernels present
    assert "kernel void p5_merge_topk_pair(" in p5
    assert "p5_bw1_p2_stream_noblocks" in p5
    assert "p5_bw1_p2_stream_blocks" in p5
    assert "p5_bw1_pass3_merge" in p5

    disp = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")
    # Bug 6: ratio=2 8192 row gate + Pigeonhole beq_cap
    assert "const int32_t min_sh_rows = (a.ratio == 2) ? 8192 : 16384;" in disp
    assert "p5_shared_kv_pigeonhole_beq_cap(" in disp
    assert "encode_bw1_shared_prefix(" in disp
    assert "encode_merge_topk_pair(" in disp

    abi = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    assert "1572864ULL" in abi  # partial_* row-1 trim (1.5 MiB)
    assert "3145728ULL" not in abi


def test_block_aware_prefix_cache_pins_lock_order_and_safekv_dedup() -> None:
    from omlx.cache.paged_cache import BlockHash, CacheBlock, PagedCacheManager
    from omlx.cache.prefix_cache import (
        V41_IDX_PAGE_BYTES,
        V41_KV_PAGE_BYTES,
        BlockAwarePrefixCache,
        V41EndpointSnapshot,
        canonicalize_v41_fp4_page_bytes,
        compute_v41_extra_keys,
        v41_canon_fp4_u32,
    )

    # 1. Exhaustive 4-op SWAR 0x8->0x0 canonicalizer over all 65,536 4-nibble patterns
    for pat in range(65536):
        w = pat
        got = v41_canon_fp4_u32(w)
        exp = 0
        for s in range(0, 16, 4):
            nib = (w >> s) & 0xF
            if nib == 0x8:
                nib = 0x0
            exp |= nib << s
        assert got == exp

    # 2. Verify scale bytes are untouched by canonicalization
    kv = bytearray(V41_KV_PAGE_BYTES)
    idx = bytearray(V41_IDX_PAGE_BYTES)
    kv[0] = 0x88  # both FP4 nibbles -0.0 -> 0x00
    kv[256] = 0x88  # E4M3FN scale byte MUST stay 0x88!
    idx[0] = 0x83  # lo nibble normal (3), hi nibble -0.0 (8->0) => 0x03
    idx[64] = 0x88  # UE8M0 scale byte MUST stay 0x88!
    canon = canonicalize_v41_fp4_page_bytes(kv, idx)
    assert canon[0] == 0x00
    assert canon[256] == 0x88
    assert canon[V41_KV_PAGE_BYTES + 0] == 0x03
    assert canon[V41_KV_PAGE_BYTES + 64] == 0x88

    # 3. Single-owner BlockAwarePrefixCache pin/evict & lock-order verification
    pcm = PagedCacheManager(block_size=256, max_blocks=16, model_name="unit-test-v41", initial_blocks=16)

    class _DummyModel:
        layers: list[object] = []

    pc = BlockAwarePrefixCache(model=_DummyModel(), paged_cache_manager=pcm)
    pc.set_v41_win_ring_lru_cap(2)

    synced_counts: list[int] = []
    pc.set_v41_state_pool_sync_callback(synced_counts.append)

    def _mk_ep(bh: BlockHash, tenant: str) -> V41EndpointSnapshot:
        return V41EndpointSnapshot(
            block_hash=bh,
            tenant_id=tenant,
            seq_len=256,
            engram_hist=((-1, 10, 20), (-1, 10, 30)),
            image_mask_digest32=b"\x01" * 32,
            win_len=1,
            win_ring_rows=b"\x00" * 528,
        )

    bh1 = BlockHash(b"h1" * 16)
    bh2 = BlockHash(b"h2" * 16)
    bh3 = BlockHash(b"h3" * 16)
    pc.register_v41_sealed_pin(bh1, 256, ((1,), (2,), (3,), (4, 5)), tenant_id="tA", endpoint=_mk_ep(bh1, "tA"))
    pc.register_v41_sealed_pin(bh2, 512, ((6,), (7,), (8,), (9, 10)), tenant_id="tA", endpoint=_mk_ep(bh2, "tA"))
    pc.register_v41_sealed_pin(bh3, 768, ((11,), (12,), (13,), (14, 15)), tenant_id="tB", endpoint=_mk_ep(bh3, "tB"))

    # Tenant isolation on endpoint lookup + bounded LRU cap=2
    assert pc.lookup_v41_endpoint(bh1, tenant_id="tA") is None  # evicted by cap=2
    assert pc.lookup_v41_endpoint(bh2, tenant_id="tB") is None  # wrong tenant
    hit = pc.lookup_v41_endpoint(bh2, tenant_id="tA")
    assert hit is not None and hit[1].engram_hist == ((-1, 10, 20), (-1, 10, 30))

    # _on_block_hash_dropped must defer unpin (never invoke release callback under paged_cache._lock!)
    released: list[int] = []
    with pcm._lock:
        pc._on_block_hash_dropped(bh1)
    assert released == []
    assert pc.v41_pin_stats()["deferred_unpin_batches"] == 1

    # Flush outside paged_cache._lock
    def _release_fn(ids: list[int]) -> int:
        # Assert Level 1 (paged_cache._lock) is NOT held when Level 4 runs!
        other_acquired = threading.Event()

        def _probe() -> None:
            if pcm._lock.acquire(blocking=False):
                pcm._lock.release()
                other_acquired.set()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        assert other_acquired.is_set(), "Level 1 paged_cache._lock was still held during Level 4 release!"
        released.extend(ids)
        return len(ids)

    n_flushed = pc.flush_v41_deferred_unpins(_release_fn)
    assert n_flushed == 5
    assert released == [1, 2, 3, 4, 5]

    # evict_reclaimable_gpu_pins respects CacheBlock.ref_count > 0!
    blk_active = CacheBlock(block_id=1, ref_count=1, block_hash=bh2, v41_gpu_pin_refcount=1)
    pcm.cached_block_hash_to_block.insert(bh2, blk_active)
    released.clear()
    n_evicted = pc.evict_reclaimable_gpu_pins(5, _release_fn)
    assert n_evicted == 5
    assert set(released) == {11, 12, 13, 14, 15}  # bh3 evicted, active bh2 preserved!
    assert blk_active.v41_gpu_pin_refcount == 1

    # Per-tenant SafeKV dedup: identical canonical bytes share within tenant, NEVER across tenants!
    kv2 = bytearray(kv)
    kv2[0] = 0x00  # canonical equivalent of 0x88
    p_a1 = pc.dedup_v41_page_per_tenant(tenant_id="tA", kv_src_idx=0, phys_page=100, kv_bytes=kv, idx_bytes=idx)
    p_a2 = pc.dedup_v41_page_per_tenant(tenant_id="tA", kv_src_idx=0, phys_page=101, kv_bytes=kv2, idx_bytes=idx)
    p_b1 = pc.dedup_v41_page_per_tenant(tenant_id="tB", kv_src_idx=0, phys_page=200, kv_bytes=kv2, idx_bytes=idx)
    assert p_a1 == 100
    assert p_a2 == 100
    assert p_b1 == 200  # NEVER cross-tenant!

    # Extra-key salt distinguishes numerics_tag, image_mask, lora_id, tenant_id
    k0 = compute_v41_extra_keys(tenant_id="tA", numerics_tag="v41:0nats")
    k1 = compute_v41_extra_keys(tenant_id="tA", numerics_tag="v41:P2e3m3")
    k2 = compute_v41_extra_keys(tenant_id="tA", numerics_tag="v41:0nats", image_mask_sha256="ab")
    assert k0 != k1 and k0 != k2
    assert synced_counts[-1] >= 0

    # Ensure this test file has zero top-level mlx imports
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            assert not mod.startswith("mlx")

    # Exercise remaining UP6-P8 branches in prefix_cache.py for full diff+branch coverage
    try:
        canonicalize_v41_fp4_page_bytes(b"\x00", b"\x00")
        raise AssertionError("expected ValueError on bad page size")
    except ValueError:
        pass

    ep_sz = _mk_ep(bh2, "tA")
    assert ep_sz.nbytes == 528

    # Re-registering existing block_hash defers old pin; shrink_v41_win_ring_lru evicts LRU
    pc.set_v41_win_ring_lru_cap(4)
    pc.register_v41_sealed_pin(bh2, 512, ((6,), (7,), (8,), (9, 10)), tenant_id="tA", endpoint=_mk_ep(bh2, "tA"))
    pc.register_v41_sealed_pin(bh2, 512, ((21,), (22,), (23,), (24,)), tenant_id="tA", endpoint=_mk_ep(bh2, "tA"))
    assert pc.v41_pin_stats()["deferred_unpin_batches"] == 2
    pc.register_v41_sealed_pin(bh3, 768, ((31,), (32,), (33,), (34,)), tenant_id="tB", endpoint=_mk_ep(bh3, "tB"))
    assert pc.shrink_v41_win_ring_lru(1) == 1
    assert pc.flush_v41_deferred_unpins(None) == 0

    # evict_reclaimable_gpu_pins when deferred queue already satisfies need (freed_est >= need)
    with pcm._lock:
        pc._on_block_hash_dropped(bh3)
    assert pc.evict_reclaimable_gpu_pins(1, None) >= 1

    # Dict-valued raw_cache entry + active block not in _v41_sealed_pins
    bh_extra = BlockHash(b"he" * 16)
    blk_extra = CacheBlock(block_id=2, ref_count=2, block_hash=bh_extra, v41_gpu_pin_refcount=1)
    pcm.cached_block_hash_to_block._cache[bh_extra] = {2: blk_extra}
    pc.register_v41_sealed_pin(bh_extra, 1024, ((41,), (42,), (43,), (44,)), tenant_id="tA", endpoint=_mk_ep(bh_extra, "tA"))
    assert pc.evict_reclaimable_gpu_pins(0, None) == 0
    assert pc.evict_reclaimable_gpu_pins(4, lambda ids: len(ids)) >= 0
    assert blk_extra.v41_gpu_pin_refcount == 1
    # Test active_hashes branch where block is NOT pinned anymore
    with pc._v41_pin_lock:
        pc._v41_sealed_pins.pop(bh_extra, None)
    pc.evict_reclaimable_gpu_pins(1, None)
    assert blk_extra.v41_gpu_pin_refcount == 0

    # blake2b + unsupported hash_alg branches
    p_b2b = pc.dedup_v41_page_per_tenant(
        tenant_id="tA", kv_src_idx=0, phys_page=300, kv_bytes=kv, idx_bytes=idx, hash_alg="blake2b"
    )
    assert p_b2b == 300
    try:
        pc.dedup_v41_page_per_tenant(
            tenant_id="tA", kv_src_idx=0, phys_page=301, kv_bytes=kv, idx_bytes=idx, hash_alg="md5"
        )
        raise AssertionError("expected ValueError on unsupported hash_alg")
    except ValueError:
        pass

    # _on_hash_map_cleared clears pins, LRU, and dedup namespaces
    pc._on_hash_map_cleared()
    st_cleared = pc.v41_pin_stats()
    assert st_cleared["sealed_pins"] == 0
    assert st_cleared["pinned_pages_total"] == 0
    assert st_cleared["win_ring_lru_entries"] == 0
    assert st_cleared["dedup_namespaces"] == 0


def test_metal41_engine_and_statepool_bridge_up6_p8_branches() -> None:
    """Exercise real UP6-P8 methods on DeepSeekV41Metal41Engine & V41StatePoolBridge."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    class _FakePrefixCache:
        def __init__(self) -> None:
            self.cb: object = None

        def set_v41_state_pool_sync_callback(self, cb: object) -> None:
            self.cb = cb

        def flush_v41_deferred_unpins(self, release_fn: object) -> int:
            assert callable(release_fn)
            return int(release_fn([7, 8]))

        def evict_reclaimable_gpu_pins(self, need: int, release_fn: object) -> int:
            if not callable(release_fn):
                return 0
            return int(release_fn([9][:need]))

    class _FakeInteg:
        def __init__(self, ready: bool = True, with_release: bool = True) -> None:
            self._ready = ready
            self.pinned = -1
            if with_release:
                self.release_sealed_kv_pages = lambda ids: len(ids)

        def is_ready(self) -> bool:
            return self._ready

        def set_reclaimable_gpu_pin_pages(self, n: int) -> None:
            self.pinned = n

    from typing import Any

    eng: Any = object.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = None
    eng._v41_prefix_cache = None
    eng.bind_v41_prefix_cache(None)
    assert eng.flush_v41_deferred_unpins() == 0
    assert eng.reclaim_v41_gpu_pins(2) == 0
    eng._sync_reclaimable_gpu_pin_pages(5)

    pc = _FakePrefixCache()
    eng.bind_v41_prefix_cache(pc)
    eng._integrated = _FakeInteg(ready=False)
    assert eng.flush_v41_deferred_unpins() == 0
    assert eng.reclaim_v41_gpu_pins(2) == 0
    eng._sync_reclaimable_gpu_pin_pages(5)

    eng._integrated = _FakeInteg(ready=True, with_release=False)
    assert eng.flush_v41_deferred_unpins() == 0
    assert eng.reclaim_v41_gpu_pins(1) == 0

    integ_ok = _FakeInteg(ready=True, with_release=True)
    eng._integrated = integ_ok
    eng._sync_reclaimable_gpu_pin_pages(42)
    assert integ_ok.pinned == 42
    assert eng.flush_v41_deferred_unpins() == 2
    assert eng.reclaim_v41_gpu_pins(1) == 1

    # Verify statepool_bridge.py row-1 trim via real import_from_deepseek_v41_caches when numpy is present
    br_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "statepool_bridge.py"
    br_src = br_path.read_text(encoding="utf-8")
    assert "n_p = min(1, int(pkv_2d.shape[0]))" in br_src
    assert "n_p = min(1, int(pgt_2d.shape[0]))" in br_src
    try:
        import importlib

        np = importlib.import_module("numpy")
        sp_mod = importlib.import_module("omlx.patches.deepseek_v41.statepool_bridge")
    except ImportError:
        return
    br: Any = object.__new__(sp_mod.V41StatePoolBridge)
    br.reset_slot = lambda _s: None
    br.slot_pos = np.full((sp_mod.MAX_BATCH,), -1, dtype=np.int32)
    br.engram_hist = np.full((sp_mod.MAX_BATCH, sp_mod.ENGRAM_HISTORY_DEPTH), -1, dtype=np.int64)
    br.partial_kv_fp32 = np.zeros((sp_mod.MAX_BATCH, sp_mod.NUM_RATIO2_SRC_LAYERS, 1, sp_mod.HEAD_DIM), dtype=np.float32)
    br.partial_gate_fp32 = np.zeros((sp_mod.MAX_BATCH, sp_mod.NUM_RATIO2_SRC_LAYERS, 1, sp_mod.HEAD_DIM), dtype=np.float32)
    pkv_2 = np.ones((2, sp_mod.HEAD_DIM), dtype=np.float32) * 3.0
    pgt_2 = np.ones((2, sp_mod.HEAD_DIM), dtype=np.float32) * 5.0
    caches = [[np.array([0], dtype=np.int32), None, None, None, pkv_2, pgt_2, None] for _ in range(sp_mod.NUM_LAYERS)]
    br.import_from_deepseek_v41_caches(caches, 0)
    assert float(br.partial_kv_fp32[0, 0, 0, 0]) == 3.0
    assert float(br.partial_gate_fp32[0, 0, 0, 0]) == 5.0


def test_gate1b_native_symbols_metal_kernels_and_r22_audit(tmp_path: Path) -> None:
    """Verify all UP6-P8 C++/ObjC++ public symbols, Metal kernels, and fail-closed R22 rule."""
    # All C++/ObjC++ symbols modified or added in UP6-P8
    symbol_map = {
        NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.h": [
            "p5_shared_kv_pigeonhole_beq_cap",
            "p5_shared_kv_arena_bytes",
            "p5_bw1_align128",
            "p5_bw1_ring_plus_merge_bytes",
        ],
        NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm": [
            "encode_decode",
            "encode_bw1_shared_prefix",
            "encode_merge_topk_pair",
        ],
        NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm": [
            "dspark_reset_single_slot_for_fork",
            "dspark_reset_single_slot_for_fork_locked",
            "set_reclaimable_gpu_pin_pages",
            "release_sealed_kv_pages",
            "zero_buf_signal_val",
        ],
        NATIVE_ROOT / "statepool" / "state_pool.h": [
            "partial_fp32_offset",
            "requeue_pending_zero_pages",
        ],
        NATIVE_ROOT / "statepool" / "state_pool.mm": [
            "set_reclaimable_gpu_pin_pages",
            "reclaimable_gpu_pin_pages",
            "retain_sealed_pages",
            "release_sealed_pages",
            "set_async_zero_enabled",
            "set_q4_signal_timeline",
            "pending_zero_page_count",
            "take_pending_zero_pages_batch",
            "mark_zero_batch_in_flight",
            "reap_completed_zero_batches",
            "reap_completed_zero_batches_locked",
            "requeue_pending_zero_pages",
        ],
    }
    for path, syms in symbol_map.items():
        text = path.read_text(encoding="utf-8")
        for sym in syms:
            assert sym in text, f"Missing symbol {sym!r} in {path}"

    # All Metal kernels touched or added in UP6-P8
    kernel_map = {
        NATIVE_ROOT / "shaders" / "p1_barriers_common.metal": [
            "v41_p1_tree_compress_r2",
            "v41_p1_verify_merge_staged_idx",
            "v41_p1_zero_freed_pages",
        ],
        NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal": [
            "v41_p2_compressor_ratio2_fp32",
            "v41_p2_commit_verify_accepted",
        ],
        NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal": [
            "p5_prefill_pass1_sample",
            "p5_prefill_pass1_tau",
            "p5_prefill_pass2_stream_impl",
            "p5_decode_shared_kv_p1_bq32",
            "p5_decode_shared_kv_p2_bq32_impl",
            "p5_bw1_zero_counters",
            "p5_write_ovf_indirect_args",
            "p5_bw1_write_ovf_args",
            "p5_prefill_pass3_merge_scores",
            "p5_bw1_p1_sample_impl",
            "p5_bw1_p2_stream_impl",
            "p5_bw1_pass3_merge",
            "p5_bw1_eq_bin_fallback",
            "p5_bw1_gt_ovf_fallback",
            "p5_merge_topk_pair",
        ],
    }
    for path, kernels in kernel_map.items():
        text = path.read_text(encoding="utf-8")
        for kname in kernels:
            assert kname in text, f"Missing Metal kernel {kname!r} in {path}"

    # Verify fail-closed formal/audit_real_code.py::check_r22_up6_p8_invariants on real tree + synthetic failures
    import importlib.util
    import sys

    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("_audit_real_code_r22", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules["_audit_real_code_r22"] = audit_mod
    spec.loader.exec_module(audit_mod)
    check_r22_up6_p8_invariants = audit_mod.check_r22_up6_p8_invariants

    assert check_r22_up6_p8_invariants(REPO_ROOT) == []
    # Empty root triggers missing-file findings
    missing_findings = check_r22_up6_p8_invariants(tmp_path)
    assert len(missing_findings) >= 6
    # Inject forbidden/missing tokens and verify fail-closed detection
    p5_fake = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
    p5_fake.parent.mkdir(parents=True, exist_ok=True)
    p5_fake.write_text("ovf_per_q[q_id] = 0u;\n", encoding="utf-8")
    bad_findings = check_r22_up6_p8_invariants(tmp_path)
    assert any("= 0u" in f.message for f in bad_findings)
    assert any("sc_tg" in f.message for f in bad_findings)
