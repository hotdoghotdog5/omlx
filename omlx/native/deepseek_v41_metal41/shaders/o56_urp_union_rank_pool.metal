// SPDX-License-Identifier: MIT
// UP1-P05 Track O: Union-Ranked Pool (URP) kernels, Metal 4.1.
//
//   o56_urp_clear_bitmap       64 TG x 256   zero one 256 KiB bitmap half
//   o56_urp_mark_union          M TG x 128   OR every valid top-K row into the bitmap
//   o56_urp_rank_256p           1 TG x 256   page ranks + nonempty-word list + indirect arguments
//   o56_urp_remap_topk          indirect     top-K row -> compact pool row
//   o56_urp_decode_union_bf16   indirect     packed 288 B KV rows -> 512 x BF16, one SIMD-group per nonempty word
//
// remap and decode write disjoint buffers and may run concurrently. Every other step needs a barrier.
// All kernels require a SIMD width of 32 (checked by O56UrpDispatcher).

#include "o56_urp_abi.h"
#include "v41_ocp_mx_common.h"

// Pages scanned for this group.
static inline uint o56_page_limit(constant O56UrpArgs& a) {
    return min(a.n_pages, kO56MaxPages);
}

// Exclusive bound on the row ids query `row` may see: the vis_lim of v41_p1_prefill_gather_topk_compact.
// mark and remap must share it. The -1 "empty" sentinel is >= this bound once reinterpreted as uint.
static inline uint o56_visible_limit(constant O56UrpArgs& a, uint row) {
    const uint seen = a.ratio > 0u ? min((a.start_pos + row + 1u) / a.ratio, a.num_pooled) : 0u;
    return min(seen, o56_page_limit(a) * kPageRows);
}

// Packed rows of a logical page, or nullptr where v41_p1_prefill_gather_topk_compact rejects the mapping.
static inline device const uchar* o56_page_rows(constant O56UrpArgs& a, uint page) {
    device const int* page_table = reinterpret_cast<device const int*>(a.page_table_ptr);
    const uint kv_src = a.kv_src_idx & 0xFFFFu;
    const uint mb_raw = a.kv_src_idx >> 16;
    const uint eff_mb = (mb_raw > 0u && mb_raw <= kMaxBatch) ? mb_raw : kMaxBatch;
    if (kv_src >= kNumKvSrcLayers || a.slot_id >= eff_mb) {
        return nullptr;
    }
    const int id = page_table[(ulong(kv_src) * eff_mb + a.slot_id) * kMaxPagesPerSeq + page];
    if (id < 0 || uint(id) >= a.n_pages_cap) {
        return nullptr;
    }
    const uint slab = a.slab_shift == 0u ? 0u : uint(id) >> (a.slab_shift & 31u);
    const uint in_slab = a.slab_shift == 0u ? uint(id) : uint(id) & a.slab_mask;
    if (slab >= kO56MaxKvSlabs || a.kv_slabs[slab] == 0ul) {
        return nullptr;
    }
    return reinterpret_cast<device const uchar*>(a.kv_slabs[slab]) + ulong(in_slab) * (kPageRows * kCompRowBytes);
}

// Marked rows of a page in the words before `word`.
static inline uint o56_rows_before_word(uint4 bits, uint word) {
    const uint4 pc = popcount(bits);
    return (word > 0u ? pc.x : 0u) + (word > 1u ? pc.y : 0u) + (word > 2u ? pc.z : 0u);
}

// Same table and expression as c_fp4x4_bf in p6_csa2_w0p2v3.metal, so every output bit matches the live unpack,
// including signed zeros and NaN scales (E4M3 codes 0x7F and 0xFF).
constant float kO56Fp4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline bfloat4 o56_fp4x4(ushort packed, float scale) {
    return bfloat4(
        bfloat(kO56Fp4E2M1[ packed        & 15u] * scale),
        bfloat(kO56Fp4E2M1[(packed >>  4) & 15u] * scale),
        bfloat(kO56Fp4E2M1[(packed >>  8) & 15u] * scale),
        bfloat(kO56Fp4E2M1[ packed >> 12       ] * scale));
}

// Clears a whole bitmap half, not just the current n_pages, so a later and longer sequence never sees stale bits.
kernel void o56_urp_clear_bitmap(
    device uint4* bitmap [[buffer(kO56BufClearTarget)]],
    uint page            [[thread_position_in_grid]]) {
    if (page < kO56MaxPages) {
        bitmap[page] = uint4(0u);
    }
}

// The load filters out the OR for words another query already completed (neighbouring queries overlap heavily).
static inline void o56_mark_word(device atomic_uint* bitmap, uint word, uint mask) {
    if (mask != 0u && (atomic_load_explicit(&bitmap[word], memory_order_relaxed) & mask) != mask) {
        atomic_fetch_or_explicit(&bitmap[word], mask, memory_order_relaxed);
    }
}

kernel void o56_urp_mark_union(
    constant O56UrpArgs& a [[buffer(kO56BufArgs)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    if (row >= a.M) {
        return;
    }
    const int4 idx = reinterpret_cast<device const int4*>(a.topk_ptr)[row * kO56RowThreads + tid];
    device atomic_uint* bitmap = reinterpret_cast<device atomic_uint*>(a.bitmap_ptr);
    const uint row_limit = o56_visible_limit(a, row);

    // Top-K rows are ascending, so a thread's four neighbours usually share a word: merge them into one atomic.
    uint word = 0u;
    uint mask = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = uint(idx[i]);
        if (r >= row_limit) {
            continue;
        }
        if ((r >> 5) != word) {
            o56_mark_word(bitmap, word, mask);
            word = r >> 5;
            mask = 0u;
        }
        mask |= 1u << (r & 31u);
    }
    o56_mark_word(bitmap, word, mask);
}

// One threadgroup walks the bitmap in 256-page tiles. Each thread owns one page per tile, so bitmap loads and rank
// stores are contiguous across the SIMD-group. Row and word counts share one uint (rows in bits 0..15, at most
// 32,768 per tile; words in bits 16..31, at most 1,024), giving one prefix sum and one barrier per tile.
// Pages the live gather would reject are erased from the bitmap here, before remap and decode read it: their rows
// leave the union and remap to kO56InvalidRow.
kernel void o56_urp_rank_256p(
    constant O56UrpArgs& a  [[buffer(kO56BufArgs)]],
    device uint* work_words [[buffer(kO56BufWorkWords)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    // Alternating halves let tile t + 1 publish while slower threads still read tile t.
    threadgroup uint sg_totals[2][kO56RankSimdgroups];

    const uint n_pages = o56_page_limit(a);
    const uint n_tiles = (n_pages + kO56RankThreads - 1u) / kO56RankThreads;
    device uint4* bitmap = reinterpret_cast<device uint4*>(a.bitmap_ptr);
    device uint* rank = reinterpret_cast<device uint*>(a.rank_ptr);

    uint rows = 0u;
    uint words = 0u;
    uint unmapped = 0u;
    for (uint t = 0u; t < n_tiles; ++t) {
        const uint page = t * kO56RankThreads + tid;
        uint4 bits = page < n_pages ? bitmap[page] : uint4(0u);
        if (any(bits != uint4(0u)) && o56_page_rows(a, page) == nullptr) {
            bitmap[page] = uint4(0u);
            bits = uint4(0u);
            ++unmapped;
        }
        const uint4 pc = popcount(bits);
        const uint4 used = select(uint4(0u), uint4(1u), bits != uint4(0u));
        const uint counts = (pc.x + pc.y + pc.z + pc.w) | ((used.x + used.y + used.z + used.w) << 16);

        const uint sg_before = simd_prefix_exclusive_sum(counts);
        const uint sg_total = simd_sum(counts);
        if (lane == 0u) {
            sg_totals[t & 1u][sg] = sg_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint before = sg_before;
        uint tile = 0u;
        for (uint s = 0u; s < kO56RankSimdgroups; ++s) {
            const uint v = sg_totals[t & 1u][s];
            before += s < sg ? v : 0u;
            tile += v;
        }

        if (page < n_pages) {
            rank[page] = rows + (before & 0xFFFFu);
            uint out = words + (before >> 16);
            for (uint w = 0u; w < kO56WordsPerPage; ++w) {
                if (used[w] != 0u) {
                    work_words[out++] = (page << 2) | w;
                }
            }
        }
        rows += tile & 0xFFFFu;
        words += tile >> 16;
    }

    const uint sg_unmapped = simd_sum(unmapped);
    if (lane == 0u) {
        sg_totals[n_tiles & 1u][sg] = sg_unmapped;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    uint bad_pages = 0u;
    for (uint s = 0u; s < kO56RankSimdgroups; ++s) {
        bad_pages += sg_totals[n_tiles & 1u][s];
    }
    rank[n_pages] = rows;

    // On overflow only the packed attention grid is nonzero: decode, remap and compact attention are all skipped.
    const uint ok = rows <= min(a.cap_rows, kO56CapRows) ? 1u : 0u;
    device O56UrpStatus* st = reinterpret_cast<device O56UrpStatus*>(a.status_ptr);
    st->n_unique = rows;
    st->overflow = 1u - ok;
    st->bad_pages = bad_pages;
    st->nonempty_words = words;
    st->decode_tgs[0] = ok * ((words + kO56DecodeWordsPerTG - 1u) / kO56DecodeWordsPerTG);
    st->decode_tgs[1] = ok;
    st->decode_tgs[2] = ok;
    st->remap_tgs[0] = ok * a.M;
    st->remap_tgs[1] = ok;
    st->remap_tgs[2] = ok;
    for (uint i = 0u; i < 3u; ++i) {
        st->attn_short_tgs[i] = ok * a.attn_short_tgs[i];
        st->attn_packed_tgs[i] = (1u - ok) * a.attn_packed_tgs[i];
    }
}

// The overflow check backs up the zeroed indirect arguments in case a caller dispatches directly.
kernel void o56_urp_remap_topk(
    constant O56UrpArgs& a [[buffer(kO56BufArgs)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    device const O56UrpStatus* st = reinterpret_cast<device const O56UrpStatus*>(a.status_ptr);
    if (st->overflow != 0u || row >= a.M || a.remap_ptr == a.topk_ptr) {
        return;
    }
    const uint at = row * kO56RowThreads + tid;
    const int4 idx = reinterpret_cast<device const int4*>(a.topk_ptr)[at];
    device const uint4* bitmap = reinterpret_cast<device const uint4*>(a.bitmap_ptr);
    device const uint* rank = reinterpret_cast<device const uint*>(a.rank_ptr);
    const uint row_limit = o56_visible_limit(a, row);

    uint4 out = uint4(kO56InvalidRow);
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = uint(idx[i]);
        if (r >= row_limit) {
            continue;
        }
        const uint page = r / kPageRows;
        const uint word = (r >> 5) & 3u;
        const uint4 bits = bitmap[page];
        const uint bit = 1u << (r & 31u);
        if ((bits[word] & bit) != 0u) {
            out[i] = rank[page] + o56_rows_before_word(bits, word) + popcount(bits[word] & (bit - 1u));
        }
    }
    reinterpret_cast<device uint4*>(a.remap_ptr)[at] = out;
}

// One SIMD-group per nonempty 32-row word bounds the work per SIMD-group at 32 rows and schedules no empty words.
// Each lane decodes 16 of the 512 dims: 8 B of FP4 and its own E4M3 scale, written as two 16 B stores.
kernel void o56_urp_decode_union_bf16(
    constant O56UrpArgs& a        [[buffer(kO56BufArgs)]],
    device const uint* work_words [[buffer(kO56BufWorkWords)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    device const O56UrpStatus* st = reinterpret_cast<device const O56UrpStatus*>(a.status_ptr);
    const uint item = tgid * kO56DecodeWordsPerTG + sg;
    if (st->overflow != 0u || item >= st->nonempty_words) {
        return;
    }
    const uint page = work_words[item] >> 2;
    const uint word = work_words[item] & 3u;
    const uint4 bits = reinterpret_cast<device const uint4*>(a.bitmap_ptr)[page];
    uint dst_row = reinterpret_cast<device const uint*>(a.rank_ptr)[page] + o56_rows_before_word(bits, word);
    device const uchar* page_rows = o56_page_rows(a, page); // never null: rank erased the unmapped pages
    device uint4* pool = reinterpret_cast<device uint4*>(a.pool_bf_ptr);

    for (uint rem = bits[word]; rem != 0u; rem &= rem - 1u) {
        device const uchar* row = page_rows + (word * 32u + ctz(rem)) * kCompRowBytes;
        const ushort4 fp4 = reinterpret_cast<device const ushort4*>(row)[lane];
        const float scale = v41_e4m3fn_to_f32(row[kHeadDim / 2u + lane]);
        const uint at = dst_row * (kO56PoolRowBytes / 16u) + lane * 2u;
        pool[at] = uint4(as_type<uint2>(o56_fp4x4(fp4.x, scale)), as_type<uint2>(o56_fp4x4(fp4.y, scale)));
        pool[at + 1u] = uint4(as_type<uint2>(o56_fp4x4(fp4.z, scale)), as_type<uint2>(o56_fp4x4(fp4.w, scale)));
        ++dst_row;
    }
}
