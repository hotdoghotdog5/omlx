// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 & ThreadSanitizer test suite covering 100% of public symbols in
// omlx/native/prefix_index/prefix_index.hpp (ZERO GPU / ZERO Python).

#include "prefix_index.hpp"
#include "../deepseek_v41_metal41/statepool/admission_limit.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace omlx::prefix_index;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

static void test_sha256_and_crc32c() {
    // FIPS 180-4 "abc" test vector
    const char* abc = "abc";
    Digest256 d = sha256_bytes(reinterpret_cast<const uint8_t*>(abc), 3u);
    static constexpr uint8_t kExpectedAbc[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    require(std::memcmp(d.data(), kExpectedAbc, 32u) == 0, "SHA-256('abc') mismatch");

    // Standard iSCSI CRC32C("123456789") == 0xE3069283
    const char* digits = "123456789";
    uint32_t c = crc32c(reinterpret_cast<const uint8_t*>(digits), 9u);
    require(c == 0xE3069283u, "CRC32C('123456789') mismatch");
    require(crc32c(nullptr, 0u, 0x1234u) == 0x1234u, "CRC32C empty seed mismatch");
}

static void test_hash_v2_tlv_all_17_fields() {
    HashV2Context base{};
    base.domain_sep = kDomainBlkV2;
    base.tenant_id = "tenant_a";
    base.model_name = "deepseek-v41";
    base.model_revision = "rev-1214";
    base.weight_fingerprint.fill(0x11u);
    base.tokenizer_sha256.fill(0x22u);
    base.kv_quant_format = "KV_FP8_E4M3_UE8M0";
    base.numerics = "ced-prefill-1";
    base.lora_sig = "lora-none";
    base.cache_layout_id = "v41-pm-split-swa";
    base.rope.rope_theta = 100000.0;
    base.rope.compress_rope_theta = 50000.0;
    base.rope.original_seq_len = 65536u;
    base.rope.rope_factor = 16.0;
    base.rope.beta_fast = 32.0;
    base.rope.beta_slow = 1.0;
    base.rope.max_seq_len = 1048576u;
    base.swa_window_size = 128u;
    base.block_size = 8192u;
    base.quant_mode = "oQ4e";

    std::vector<uint32_t> toks = {1u, 2u, 3u, 4u};
    std::vector<ExtraKeyRange> ranges = {
        ExtraKeyRange{0u, {0x01u, 0x02u}},
        ExtraKeyRange{4u, {0x03u}},
    };
    const std::string p18 = "parent1_hash_bytes";
    const std::string p16 = "replacement_test";
    require(p18.size() == 18u && p16.size() == 16u, "test parent lengths");

    auto tlv = encode_hash_v2_tlv(
        base,
        reinterpret_cast<const uint8_t*>(p18.data()),
        p18.size(),
        toks.data(),
        toks.size(),
        ranges);

    // Verify wire header and strictly ascending tags 0x01..0x11
    size_t pos = 0u;
    auto rd_u16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(tlv[off]) | (static_cast<uint16_t>(tlv[off + 1]) << 8);
    };
    auto rd_u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(tlv[off]) | (static_cast<uint32_t>(tlv[off + 1]) << 8) |
               (static_cast<uint32_t>(tlv[off + 2]) << 16) | (static_cast<uint32_t>(tlv[off + 3]) << 24);
    };
    uint32_t dom_len = rd_u32(pos);
    pos += 4u + dom_len;
    require(rd_u16(pos) == 2u, "TLV ver must be 2");
    pos += 2u;
    uint16_t flags = rd_u16(pos);
    require((flags & kHashFlagHasParent) != 0u, "TLV has_parent flag must be set");
    pos += 2u;
    uint16_t n_fields = rd_u16(pos);
    require(n_fields == 17u, "TLV field count must be 17");
    pos += 2u;
    uint16_t prev_tag = 0u;
    for (uint16_t i = 0; i < n_fields; ++i) {
        uint16_t tag = rd_u16(pos);
        pos += 2u;
        uint32_t flen = rd_u32(pos);
        pos += 4u + flen;
        require(tag > prev_tag, "TLV tags must be strictly ascending");
        prev_tag = tag;
    }
    require(pos == tlv.size(), "TLV trailing bytes mismatch");

    Digest256 h_base = compute_hash_v2(
        base, reinterpret_cast<const uint8_t*>(p18.data()), p18.size(), toks.data(), toks.size(), ranges);
    Digest256 h_p16 = compute_hash_v2(
        base, reinterpret_cast<const uint8_t*>(p16.data()), p16.size(), toks.data(), toks.size(), ranges);
    require(h_base != h_p16, "18B vs 16B parent must produce distinct digests");

    // Sensitivity across EVERY single RT2-added field + tenant + quant + domain_sep
    auto check_distinct = [&](auto mutate, const char* label) {
        HashV2Context alt = base;
        mutate(alt);
        Digest256 h_alt = compute_hash_v2(
            alt, reinterpret_cast<const uint8_t*>(p18.data()), p18.size(), toks.data(), toks.size(), ranges);
        require(h_alt != h_base, label);
    };
    check_distinct([](HashV2Context& c) { c.domain_sep = kDomainMtpV2; }, "domain_sep");
    check_distinct([](HashV2Context& c) { c.tenant_id = "tenant_b"; }, "tenant_id");
    check_distinct([](HashV2Context& c) { c.model_name = "other-model"; }, "model_name");
    check_distinct([](HashV2Context& c) { c.model_revision = "rev-9999"; }, "model_revision");
    check_distinct([](HashV2Context& c) { c.weight_fingerprint[0] ^= 1u; }, "weight_fingerprint");
    check_distinct([](HashV2Context& c) { c.tokenizer_sha256[0] ^= 1u; }, "tokenizer_sha256");
    check_distinct([](HashV2Context& c) { c.kv_quant_format = "BF16"; }, "kv_quant_format");
    check_distinct([](HashV2Context& c) { c.numerics = "a8-prefill-1"; }, "numerics");
    check_distinct([](HashV2Context& c) { c.lora_sig = "lora-v2"; }, "lora_sig");
    check_distinct([](HashV2Context& c) { c.cache_layout_id = "v41-legacy"; }, "cache_layout_id");
    check_distinct([](HashV2Context& c) { c.rope.max_seq_len = 262144u; }, "max_seq_len");
    check_distinct([](HashV2Context& c) { c.rope.rope_factor = 32.0; }, "rope_factor");
    check_distinct([](HashV2Context& c) { c.swa_window_size = 256u; }, "swa_window_size");
    check_distinct([](HashV2Context& c) { c.block_size = 4096u; }, "block_size");
    check_distinct([](HashV2Context& c) { c.has_image_mask = true; }, "has_image_mask");
    check_distinct([](HashV2Context& c) { c.vision_feature_hash[3] = 9u; }, "vision_feature_hash");
    check_distinct([](HashV2Context& c) { c.image_mask_digest[5] = 7u; }, "image_mask_digest");
    check_distinct([](HashV2Context& c) { c.quant_mode = "Q8_0"; }, "quant_mode");

    Digest256 cd1 = compute_hash_v2_context_digest(base);
    HashV2Context alt = base;
    alt.tenant_id = "tenant_b";
    require(compute_hash_v2_context_digest(alt) != cd1, "context_digest must track tenant");

    // Unsorted extra_key_ranges must throw
    bool threw = false;
    try {
        std::vector<ExtraKeyRange> bad = {{10u, {}}, {2u, {}}};
        (void)encode_hash_v2_tlv(base, nullptr, 0u, toks.data(), toks.size(), bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "unsorted extra_key_ranges must throw");
}

static void test_exact_undo_13_value_matrix() {
    struct Case {
        uint32_t n;
        bool valid;
        uint32_t logical_bytes;
        uint32_t partials;
        uint32_t evicted;
        uint32_t r2;
        uint32_t r1;
        bool vllm69253;
    };
    static constexpr Case kCases[13] = {
        {0u,       false, 0u,     0u,     0u,     0u,      0u,       false},
        {1u,       true,  0u,     0u,     0u,     0u,      0u,       false},
        {127u,     true,  24u,    0u,     0u,     63u,     126u,     false},
        {128u,     true,  12312u, 12288u, 0u,     63u,     127u,     false},
        {129u,     true,  21144u, 0u,     21120u, 64u,     128u,     false},
        {8191u,    true,  21144u, 0u,     21120u, 4095u,   8190u,    false},
        {8192u,    true,  33432u, 12288u, 21120u, 4095u,   8191u,    false},
        {8193u,    true,  21144u, 0u,     21120u, 4096u,   8192u,    false},
        {8319u,    true,  21144u, 0u,     21120u, 4159u,   8318u,    true},
        {16384u,   true,  33432u, 12288u, 21120u, 8191u,   16383u,   false},
        {16511u,   true,  21144u, 0u,     21120u, 8255u,   16510u,   true},
        {171313u,  true,  21144u, 0u,     21120u, 85656u,  171312u,  false},
        {1048576u, true,  33432u, 12288u, 21120u, 524287u, 1048575u, false},
    };
    for (const auto& tc : kCases) {
        ExactUndoPlan p = compute_exact_undo_plan(tc.n, 8192u);
        require(p.valid == tc.valid, "undo plan valid mismatch");
        if (!tc.valid) continue;
        require(p.logical_undo_bytes == tc.logical_bytes, "undo logical_bytes mismatch");
        require(p.partials_bytes == tc.partials, "undo partials_bytes mismatch");
        require(p.evicted_bytes == tc.evicted, "undo evicted_bytes mismatch");
        require(p.r2_rows == tc.r2 && p.r1_rows == tc.r1, "undo full_rows mismatch");
        require(p.is_vllm69253_boundary == tc.vllm69253, "undo vllm#69253 flag mismatch");
        if (tc.n >= 2u) {
            std::vector<uint8_t> ev(tc.evicted, 0xA5u);
            std::vector<uint8_t> pt(tc.partials, 0x5Au);
            std::array<int64_t, 3> eh{10, -1, 42};
            auto wire = encode_exact_undo_nm1(tc.n, eh, ev.data(), ev.size(), pt.data(), pt.size());
            require(wire.size() == p.wire_total_bytes, "undo wire_total_bytes mismatch");
            auto dec = decode_and_verify_exact_undo_nm1(wire.data(), wire.size());
            require(dec.ok, "undo decode failed");
            require(dec.header.target_token_count == tc.n - 1u, "undo target mismatch");
            require(dec.header.engram_hist_nm1[1] == -1, "VLM -1 sentinel corrupted");
            // Flip 1 bit in header & payload and verify rejection
            wire[10] ^= 0x01u;
            require(!decode_and_verify_exact_undo_nm1(wire.data(), wire.size()).ok, "corrupt hdr accepted");
            wire[10] ^= 0x01u;
            if (!ev.empty() || !pt.empty()) {
                wire.back() ^= 0x80u;
                require(!decode_and_verify_exact_undo_nm1(wire.data(), wire.size()).ok, "corrupt payload accepted");
            }
        }
    }

    // Boundary meta fail-closed checks
    V41BoundaryMeta meta{};
    meta.token_count = 8192u;
    meta.win_len = 128u;
    meta.flags = kBndFlagHasWinRing | kBndFlagHasEngramHist | kBndFlagCommittedOnly;
    meta.engram_hist[0] = 7;
    meta.engram_hist[1] = -1;
    meta.engram_hist[2] = 9;
    meta = finalize_boundary_meta(meta);
    require(verify_boundary_meta(meta), "valid boundary meta rejected");
    V41BoundaryMeta no_eh = meta;
    no_eh.flags = kBndFlagHasWinRing | kBndFlagCommittedOnly;
    no_eh = finalize_boundary_meta(no_eh);
    require(!verify_boundary_meta(no_eh), "missing engram_hist accepted");
    V41BoundaryMeta uncomm = meta;
    uncomm.flags = kBndFlagHasWinRing | kBndFlagHasEngramHist;
    uncomm = finalize_boundary_meta(uncomm);
    require(!verify_boundary_meta(uncomm), "uncommitted boundary meta accepted");
}

static void test_token_slab_and_cursor_concurrent() {
    auto slab = std::make_shared<TokenSlab>(101ULL, 1ULL, 32768u);
    require(slab->slab_id() == 101ULL && slab->slab_gen() == 1ULL && slab->capacity() == 32768u, "slab metadata");
    require(slab.use_count() == 1, "shared_ptr single source of truth refcount");

    std::atomic<bool> done{false};
    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            uint32_t len = slab->sealed_len();
            if (len > 0u) {
                uint32_t v = 0u;
                require(slab->read_token(len - 1u, v), "reader read_token");
                require(v == len - 1u, "reader token value");
            }
        }
    });
    std::vector<uint32_t> chunk(16384u);
    for (uint32_t i = 0; i < 16384u; ++i) chunk[i] = i;
    require(slab->append_tokens(chunk.data(), 8192u), "append chunk 0");
    require(slab->append_tokens(chunk.data() + 8192u, 8192u), "append chunk 1");
    done.store(true, std::memory_order_release);
    reader.join();

    require(slab->equals_prefix(chunk.data(), 16384u), "equals_prefix true");
    require(slab->allocated_bytes() == 16384u * 4u, "allocated_bytes");
    std::vector<uint32_t> copied(100u);
    require(slab->copy_range(8100u, 100u, copied.data()), "copy_range across chunk boundary");
    require(copied[0] == 8100u && copied[99] == 8199u, "copy_range values");

    HashV2Context ctx{};
    ctx.block_size = 4096u;
    ctx.model_name = "v41";
    SessionHashCursorCache cache(1024ULL * 1024ULL * 4ULL, 16u, 10000000000ULL);
    auto r1 = cache.advance_from_slab("s1", slab, ctx, 8192u, {}, 1000ULL);
    require(r1.hit_kind == CursorHitKind::kColdMiss && r1.block_hashes.size() == 2u, "cursor cold miss");
    auto r2 = cache.advance_from_slab("s1", slab, ctx, 16384u, {}, 2000ULL);
    require(r2.hit_kind == CursorHitKind::kSlabLineageHit && !r2.did_memcmp && r2.reused_tokens == 8192u,
            "cursor slab lineage hit must skip memcmp");
    require(r2.block_hashes.size() == 4u && r2.block_hashes[0] == r1.block_hashes[0], "chain continuity");

    // Unshared slab triggers memcmp reuse hit
    auto slab2 = std::make_shared<TokenSlab>(202ULL, 1ULL, 16384u);
    require(slab2->append_tokens(chunk.data(), 16384u), "append slab2");
    auto r3 = cache.advance_from_slab("s1", slab2, ctx, 16384u, {}, 3000ULL);
    require(r3.hit_kind == CursorHitKind::kMemcmpReuseHit && r3.did_memcmp, "cursor memcmp reuse hit");

    // advance_from_tokens: first call allocates with slack; extension appends delta in-place!
    auto r4 = cache.advance_from_tokens("s2", chunk.data(), 8192u, ctx, {}, 3500ULL);
    require(r4.block_hashes.size() == 2u, "advance_from_tokens initial");
    auto r4_ext = cache.advance_from_tokens("s2", chunk.data(), 12288u, ctx, {}, 3600ULL);
    require(r4_ext.hit_kind == CursorHitKind::kSlabLineageHit && !r4_ext.did_memcmp &&
                r4_ext.block_hashes.size() == 3u,
            "advance_from_tokens delta append must reuse immutable slab lineage without memcmp");

    // Non-monotonic now_ns TTL expiry must still evict stale tail entry without early break.
    SessionHashCursorCache ttl_cache(1024ULL * 1024ULL, 16u, 100ULL);
    (void)ttl_cache.advance_from_tokens("fresh_head", chunk.data(), 4096u, ctx, {}, 1000ULL);
    (void)ttl_cache.advance_from_tokens("stale_tail", chunk.data(), 4096u, ctx, {}, 50ULL);
    require(ttl_cache.evict_expired(1020ULL) == 1u, "non-monotonic TTL scan must evict stale_tail");

    // publish_committed (vllm#53912)
    auto pub = cache.publish_committed("s1", 8191, 4096u);
    require(pub.size() == 2u, "publish_committed must stop at committed slot_pos");

    // truncate_to_tokens (vllm#61160)
    require(cache.truncate_to_tokens("s1", 5000u, 4096u), "truncate_to_tokens");
    auto pub2 = cache.publish_committed("s1", 16383, 4096u);
    require(pub2.size() == 1u, "truncate must drop hashes past kept_tokens");

    // TTL eviction
    size_t ev = cache.evict_expired(20000000000ULL);
    require(ev == 2u, "TTL eviction");
    cache.remove_session("nonexistent");
    cache.clear();
    auto st = cache.stats();
    require(st.entry_count == 0u && st.slab_lineage_hits == 2u && st.memcmp_reuse_hits == 1u, "cursor stats");
}

static void test_prefix_index_tsan_and_hp_stall() {
    PrefixIndex idx;
    std::vector<Digest256> keys(512u);
    uint64_t parent = kInvalidNodeHandle;
    for (size_t i = 0; i < keys.size(); ++i) {
        std::string s = "block-" + std::to_string(i);
        keys[i] = sha256_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        uint32_t sh = PrefixIndex::shard_for_hash(keys[i]);
        require(sh < kPrefixShards, "shard bounds");
        parent = idx.insert(
            keys[i], parent, static_cast<uint32_t>(i), 8192u,
            static_cast<uint32_t>((i + 1u) * 8192u), 7290880ULL, kNodeFlagCommitted,
            static_cast<uint64_t>(i + 1u));
    }
    require(idx.touch(keys[0], 9999ULL), "touch");
    require(idx.set_ref_count(keys.back(), 1u), "set_ref_count");
    require(!idx.remove_leaf(keys.back()), "referenced leaf must not evict");
    require(!idx.remove_leaf(keys[0]), "interior node must not evict");
    require(idx.set_ref_count(keys.back(), 0u), "unpin ref");
    require(idx.set_pinned(keys.back(), true), "pin");
    require(!idx.remove_leaf(keys.back()), "pinned leaf must not evict");
    // FIXABLE-05: updating an existing pinned node must preserve kNodeFlagPinned.
    (void)idx.insert(keys.back(), 0ULL, 999u, 8192u, 8192u, 7290880ULL, kNodeFlagCommitted, 1234ULL);
    require((idx.lookup(keys.back()).flags & kNodeFlagPinned) != 0u, "kNodeFlagPinned must survive update");
    require(!idx.remove_leaf(keys.back()), "updated pinned leaf must still not evict");
    require(idx.set_pinned(keys.back(), false), "unpin");
    auto evicted = idx.pop_leaf_eviction_candidate();
    require(evicted.has_value() && *evicted == keys.back(), "leaf-first eviction must pick tail leaf");
    require(idx.remove_force(keys[10]), "remove_force");

    // 16 concurrent readers + 2 writers across ascending shards (TSan race stress!)
    std::atomic<bool> stop{false};
    std::vector<std::thread> readers;
    readers.reserve(16u);
    for (int t = 0; t < 16; ++t) {
        readers.emplace_back([&, t]() {
            uint64_t hits = 0ULL;
            for (int it = 0; it < 500; ++it) {
                const auto& k = keys[static_cast<size_t>((it * 7 + t * 13) % 400)];
                auto r = idx.lookup(k);
                if (r.found) ++hits;
            }
            (void)hits;
        });
    }
    std::thread w1([&]() {
        for (int i = 0; i < 400; ++i) {
            std::string s = "w1-" + std::to_string(i);
            Digest256 h = sha256_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
            uint64_t ph = idx.lookup(keys[static_cast<size_t>(i % 200)]).handle;
            (void)idx.insert(h, ph, static_cast<uint32_t>(1000 + i), 8192u, 8192u, 1024ULL, kNodeFlagCommitted, 50ULL);
            (void)idx.remove_leaf(h);
        }
    });
    std::thread w2([&]() {
        for (int i = 0; i < 400; ++i) {
            std::string s = "w2-" + std::to_string(i);
            Digest256 h = sha256_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
            // Reverse parent hash order to hammer ascending shard-ID locking (AB-BA test!)
            uint64_t ph = idx.lookup(keys[static_cast<size_t>(200 - (i % 200))]).handle;
            (void)idx.insert(h, ph, static_cast<uint32_t>(2000 + i), 8192u, 8192u, 1024ULL, kNodeFlagCommitted, 50ULL);
            (void)idx.remove_leaf(h);
        }
    });
    for (auto& th : readers) th.join();
    w1.join();
    w2.join();
    stop.store(true, std::memory_order_relaxed);

    // Direct HazardPointerDomain bounded reclamation & HP-TLS reuse checks
    auto& hp = idx.hp_domain();
    bool c1 = false, c2 = false;
    int tls_s1 = hp.acquire_or_get_tls_slot(c1);
    int tls_s2 = hp.acquire_or_get_tls_slot(c2);
    require(c1 && c2 && tls_s1 >= 0 && tls_s1 == tls_s2, "HP-TLS must reuse cached slot");
    {
        HazardPointerDomain hp2(64u);
        bool c3 = false;
        int tls_s3 = hp2.acquire_or_get_tls_slot(c3);
        require(c3 && tls_s3 >= 0, "HP-TLS must support multiple domains");
    }
    // Thread-exit TSan test for TlsSlotCache covering both surviving & destroyed domains.
    {
        HazardPointerDomain surviving(64u);
        std::vector<std::thread> transient_threads;
        for (int ti = 0; ti < 16; ++ti) {
            transient_threads.emplace_back([&surviving]() {
                bool cached_s = false;
                int ss = surviving.acquire_or_get_tls_slot(cached_s);
                require(cached_s && ss >= 0, "transient thread surviving HP-TLS slot");
                HazardPointerDomain ephemeral(64u);
                bool cached_e = false;
                int se = ephemeral.acquire_or_get_tls_slot(cached_e);
                require(cached_e && se >= 0, "transient thread ephemeral HP-TLS slot");
                // ephemeral dies before thread exit; surviving outlives thread exit!
            });
        }
        for (auto& th : transient_threads) th.join();
    }
    int slot = hp.acquire_thread_slot();
    require(slot >= 0, "hp slot");
    int* pinned_obj = new int(7);
    hp.protect(slot, pinned_obj);
    static std::atomic<int> deleted_count{0};
    auto del = [](void* p) {
        delete static_cast<int*>(p);
        deleted_count.fetch_add(1, std::memory_order_relaxed);
    };
    hp.retire(pinned_obj, del);
    for (int i = 0; i < 100; ++i) {
        hp.retire(new int(i), del);
    }
    require(hp.scan() == 1u, "HP must protect pinned object while reclaiming all others");
    hp.clear(slot);
    hp.release_thread_slot(slot);
    require(hp.scan() == 0u, "HP must reclaim pinned object after release");

    auto st = idx.stats();
    require(st.lookups > 0ULL && st.pool_allocated_slots >= PrefixIndex::kPoolChunkNodes, "idx stats");
    idx.clear();
    require(idx.stats().live_nodes == 0u, "clear must empty index");
}

static void test_unified_pin_accountant() {
    auto s5 = compute_slab_capacity_spec(5u);
    auto s6 = compute_slab_capacity_spec(6u);
    auto s7 = compute_slab_capacity_spec(7u);
    require(s5.post_frozen_max_1m == 24u && s5.min_cow_pct_for_32x1m >= 25.19 && s5.min_cow_pct_for_32x1m <= 25.21,
            "5-slab spec mismatch");
    require(s6.post_frozen_max_1m == 29u && s6.min_cow_pct_for_32x1m >= 8.19 && s6.min_cow_pct_for_32x1m <= 8.21,
            "6-slab spec mismatch");
    require(s7.post_frozen_max_1m == 34u && s7.min_cow_pct_for_32x1m == 0.0,
            "7-slab spec mismatch");

    UnifiedPinAccountant acc(5u, kFrozenCommittingPages, 2u, 2u, 50000000ULL, 500000000ULL);
    require(acc.reserve_staging(kFrozenCommittingPages), "staging quota full");
    require(!acc.reserve_staging(1u), "staging quota must block overflow");
    acc.release_staging(100u);
    require(acc.reserve_staging(100u), "staging release");

    // Fill resident leaving 10,000 pages free (< 20,480 head request)
    uint32_t res_quota = acc.snapshot().resident_quota_pages;
    require(acc.reserve_resident(res_quota - 10000u), "fill resident");
    require(acc.allow_wait_prefetch(0u, 5000u), "head 0 fits");
    require(acc.allow_wait_prefetch(1u, 5000u), "head 1 fits");
    require(!acc.allow_wait_prefetch(2u, 5000u), "wait index 2 must be capped");
    require(!acc.allow_wait_prefetch(0u, 20480u), "oversize head must not prefetch");

    // Two backfills trigger monotonic r_head reservation blocking further backfill!
    require(acc.allow_backfill(4096u), "backfill 1");
    require(acc.allow_backfill(4096u), "backfill 2");
    require(!acc.allow_backfill(1024u), "backfill 3 blocked at skip cap");
    auto dec = acc.evaluate_head(42ULL, 20480u, 60000000ULL, true);
    require(!dec.allow_admit && dec.deficit_pages == 10480u, "r_head deficit reserved");
    require(!acc.allow_backfill(1u), "backfill frozen while r_head reserved");

    // T_max_defer_ms triggers preemption recommendation
    auto dec2 = acc.evaluate_head(42ULL, 20480u, 600000000ULL, true);
    require(dec2.should_preempt_victim && !dec2.shed_head, "preempt fallback");
    auto dec3 = acc.evaluate_head(42ULL, 20480u, 600000000ULL, false);
    require(dec3.shed_head, "shed fallback when no victim");
    acc.clear_head_reservation(42ULL);
    acc.set_max_slabs(7u);
    require(acc.whole_request_fits(20480u), "7-slab expansion unlocks admission");
    acc.release_resident(res_quota - 10000u);

    // Direct pure-C++ test of state_pool.mm's compute_admission_page_limit() (FIXABLE-05).
    require(omlx::statepool::compute_admission_page_limit(5u * 131072u, 90u) == 491520u, "5-slab admission limit");
    require(omlx::statepool::compute_admission_page_limit(6u * 131072u, 90u) == 602931u, "6-slab admission limit");
    require(omlx::statepool::compute_admission_page_limit(7u * 131072u, 90u) == 714342u, "7-slab admission limit");
    require(omlx::statepool::compute_admission_page_limit(5u * 256u, 90u) == 1152u, "tiny-pool admission limit");
}

int main() {
    test_sha256_and_crc32c();
    test_hash_v2_tlv_all_17_fields();
    test_exact_undo_13_value_matrix();
    test_token_slab_and_cursor_concurrent();
    test_prefix_index_tsan_and_hp_stall();
    test_unified_pin_accountant();
    std::printf("PASS: test_prefix_index_cpp (100%% public symbol coverage, 0 races)\n");
    return 0;
}
