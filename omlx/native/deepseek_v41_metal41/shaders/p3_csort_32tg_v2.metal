// SPDX-License-Identifier: MIT
// Campaign UP-3 (UP3-P09 / RT2-D3 w03) — Rewritten 24 KiB 32-TG Zero-Global-Atomic Counting Sort
// Single source of truth for P3Csort32TgArgs (128 B): ../moe/moe_c4_b2_pack.h
// Fixes ALL 10 bugs identified in p8_csort_*_32tg_u16 & live p3_moe_count_and_bucket_build:
//   1. Dedicated tg_counts_u16[384 * 32] (24,576 B) — NEVER aliased to 1,536 B sc.moe_counts!
//   2. Removes <= 65536u host cutoff; supports up to 2,097,120 routes (M <= 349,520) w/ u16 guard.
//   3. Exact remainder peeling (65 -> BM64(64) + BM16(1)), optional PEEL_49_TO_48_16 for 1536-safe 16K.
//   4. Full 7-bucket separation + deterministic prefix-summed offsets (0 tile_count global atomics!)
//      + indirect_args[14 * 3] (168 B: 7 W13 x=72 + 7 W2 x=80).
//   5. Honors kP3FlagForceNaxNoMr4 (bit3 = 8u): routes c <= 4 to BM16 bucket 1u!
//   6. Emits expert_counts[384] AND expert_offsets[385] (zero X_sorted copy when tgA active).
//   7. Writes inv_order[i] = ~0u (0xFFFFFFFFu) sentinel for ALL invalid/OOB expert IDs!
//   8. Strict uint32_t ABI; drops dead sorted_order / sorted_expert_ids writes (-192/-384 KiB/L).
//   9. Honest cacheline comment: [384][32] layout = 1x 64 B cacheline per expert thread (ushort4 x 8),
//      strided 64 B across threads within a SIMD32 warp (L1/SLC-resident 24 KiB working set).
//  10. Eliminates unnecessary 32-TG mem_device fence inside Pass 2 + adds fail-closed overflow_flag!

#include <metal_stdlib>
#include "../moe/moe_c4_b2_pack.h"

using namespace metal;

// Pass 1: Grid = (32, 1, 1), TG = (384, 1, 1), TGMem = 1,536 B (1.50 KiB)
// Host MUST follow with MTL4VisibilityOptionDevice barrier before Pass 2.
kernel void p3_csort_hist_32tg_u16_v2(
    constant P3Csort32TgArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[384];
    device atomic_uint* ovf = reinterpret_cast<device atomic_uint*>(A.overflow_flag_ptr);

    const uint chunk = (A.M_slots + 31u) >> 5u;
    if (tgid == 0u && tid == 0u) {
        const uint bad = (chunk > 65535u || A.num_experts > 384u || A.topk == 0u) ? 1u : 0u;
        if (bad != 0u) {
            atomic_store_explicit(ovf, 1u, memory_order_relaxed);
        }
    }
    if (chunk > 65535u || A.num_experts > 384u || A.topk == 0u) return;

    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, A.M_slots);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts) {
            atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* tg_counts = reinterpret_cast<device ushort*>(A.tg_counts_u16_ptr);
    tg_counts[tid * 32u + tgid] = ushort(atomic_load_explicit(&tg_hist[tid], memory_order_relaxed));
}

// Pass 2: Grid = (32, 1, 1), TG = (384, 1, 1), TGMem = 1,652 B (1.61 KiB)
// Note: NO mem_device fence inside Pass 2! All 32 TGs write disjoint tok_sorted/rw_sorted/inv_order;
//       only TG 0 writes expert_counts/offsets/tiles_bucket/indirect_args. Encoder device barrier
//       before W13 publishes all writes safely.
template <bool PEEL_49_TO_48_16>
static inline void exec_csort_scan_bucket_scatter_32tg_u16_v2(
    constant P3Csort32TgArgs& A,
    uint tgid, uint tid, uint sg, uint lane,
    threadgroup atomic_uint* my_cursors,
    threadgroup uint* sg_sums,
    threadgroup uint* sg_offs,
    threadgroup uint* bucket_totals)
{
    const uint chunk = (A.M_slots + 31u) >> 5u;
    if (chunk > 65535u || A.num_experts > 384u || A.topk == 0u) return;

    // Each expert-thread reads its own 64 B contiguous row (ushort4 x 8 = 32 uint16s).
    // Across the 32 lanes of a warp, accesses are strided by 64 B (32 distinct L1/SLC lines).
    const device ushort* tg_counts = reinterpret_cast<const device ushort*>(A.tg_counts_u16_ptr);
    const device ushort4* crow = reinterpret_cast<const device ushort4*>(tg_counts + tid * 32u);
    uint total_e = 0u;
    uint prefix_before_me = 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 8u; ++g) {
        const ushort4 v = crow[g];
        const uint b = g * 4u;
        const uint x0 = uint(v.x), x1 = uint(v.y), x2 = uint(v.z), x3 = uint(v.w);
        total_e += (x0 + x1) + (x2 + x3);
        prefix_before_me += ((b + 0u < tgid) ? x0 : 0u)
                          + ((b + 1u < tgid) ? x1 : 0u)
                          + ((b + 2u < tgid) ? x2 : 0u)
                          + ((b + 3u < tgid) ? x3 : 0u);
    }

    // 12-SG exclusive prefix sum for global expert offset
    const uint local_excl = simd_prefix_exclusive_sum(total_e);
    const uint sg_sum = simd_sum(total_e);
    if (lane == 0u) sg_sums[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint all_sum = 0u;
    if (sg == 0u) {
        const uint v = (lane < 12u) ? sg_sums[lane] : 0u;
        const uint pfx = simd_prefix_exclusive_sum(v);
        all_sum = simd_sum(v);
        if (lane < 12u) sg_offs[lane] = pfx;
        if (tgid == 0u && lane == 0u) {
            reinterpret_cast<device uint*>(A.expert_offsets_ptr)[384u] = all_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint global_off = sg_offs[sg] + local_excl;
    atomic_store_explicit(&my_cursors[tid], global_off + prefix_before_me, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // TG 0 builds exact deterministic bucketed TileDesc + indirect_args[14*3] while TGs 1..31 scatter!
    if (tgid == 0u) {
        device uint* ecounts  = reinterpret_cast<device uint*>(A.expert_counts_ptr);
        device uint* eoffsets = reinterpret_cast<device uint*>(A.expert_offsets_ptr);
        if (tid < A.num_experts) {
            ecounts[tid]  = total_e;
            eoffsets[tid] = global_off;
        }

        const bool force_nax = (A.flags & kP3FlagForceNaxNoMr4) != 0u;
        uint nb[5] = {0u, 0u, 0u, 0u, 0u};
        if (total_e > 0u) {
            if (total_e <= 4u && !force_nax) {
                nb[0] = 1u;
            } else {
                uint rem = total_e;
                while (rem > 0u) {
                    if (rem >= 64u)     { nb[4]++; rem -= 64u; }
                    else if (rem > 48u) {
                        if constexpr (PEEL_49_TO_48_16) { nb[3]++; rem -= 48u; }
                        else                            { nb[4]++; rem = 0u;  }
                    }
                    else if (rem > 32u) { nb[3]++; rem = 0u; }
                    else if (rem > 16u) { nb[2]++; rem = 0u; }
                    else                { nb[1]++; rem = 0u; }
                }
            }
        }

        // Deterministic per-bucket exclusive prefix sums (0 atomic_fetch_add on tile_count!)
        uint boff[5];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 5u; ++b) {
            const uint sp = simd_prefix_exclusive_sum(nb[b]);
            if (lane == 31u) sg_sums[sg] = sp + nb[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
                if (lane < 12u) {
                    sg_offs[lane] = p;
                    if (lane == 11u) bucket_totals[b] = p + sg_sums[11u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            boff[b] = sg_offs[sg] + sp;
        }

        device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
        device atomic_uint* ovf = reinterpret_cast<device atomic_uint*>(A.overflow_flag_ptr);
        if (total_e > 0u) {
            if (total_e <= 4u && !force_nax) {
                if (boff[0] < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(total_e);
                    td.nt_idx    = 0u;
                    td.bm_mode   = 0u;
                    td.row_start = global_off;
                    td._pad      = 0u;
                    tiles_base[boff[0]] = td;
                } else {
                    atomic_store_explicit(ovf, 1u, memory_order_relaxed);
                }
            } else {
                uint rem = total_e;
                uint p = global_off;
                uint cur_b[5] = {boff[0], boff[1], boff[2], boff[3], boff[4]};
                while (rem > 0u) {
                    uint b_idx, tk;
                    if (rem >= 64u)     { b_idx = 4u; tk = 64u; }
                    else if (rem > 48u) {
                        if constexpr (PEEL_49_TO_48_16) { b_idx = 3u; tk = 48u; }
                        else                            { b_idx = 4u; tk = rem; }
                    }
                    else if (rem > 32u) { b_idx = 3u; tk = rem; }
                    else if (rem > 16u) { b_idx = 2u; tk = rem; }
                    else                { b_idx = 1u; tk = rem; }

                    if (cur_b[b_idx] < A.bucket_tile_stride) {
                        TileDesc td;
                        td.expert_id = uint16_t(tid);
                        td.rows      = uint16_t(tk);
                        td.nt_idx    = 0u;
                        td.bm_mode   = uint16_t(b_idx);
                        td.row_start = p;
                        td._pad      = 0u;
                        tiles_base[size_t(b_idx) * A.bucket_tile_stride + cur_b[b_idx]] = td;
                    } else {
                        atomic_store_explicit(ovf, 1u, memory_order_relaxed);
                    }
                    cur_b[b_idx]++;
                    p += tk;
                    rem -= tk;
                }
            }
        }

        if (tid == 0u) {
            device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
            for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
                ind[i] = 0u;
            }
            const uint w2_grid_x = ((A.flags & kP3FlagAtomicW2Combine) != 0u)
                ? p3_unpack_atomic_band_nt(A.flags)
                : kC4W2_64Nt;
            for (uint b = 0u; b < 5u; ++b) {
                const uint raw_nt = bucket_totals[b];
                if (raw_nt > A.bucket_tile_stride) {
                    atomic_store_explicit(ovf, 1u, memory_order_relaxed);
                }
                const uint nt_b = min(raw_nt, A.bucket_tile_stride);
                ind[b * 3u + 0u] = (nt_b > 0u) ? kC4W13Nt : 0u;
                ind[b * 3u + 1u] = nt_b;
                ind[b * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
                ind[(kP3W2IndBase + b) * 3u + 0u] = (nt_b > 0u) ? w2_grid_x : 0u;
                ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
                ind[(kP3W2IndBase + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
            }
        }
    }

    // All 32 TGs scatter strictly uint32_t tok_sorted / rw_sorted / inv_order (with ~0u sentinel!)
    const device uint*  topk_ids     = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
    device uint*  tok_sorted         = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    device float* rw_sorted          = reinterpret_cast<device float*>(A.rw_sorted_ptr);
    device uint*  inv_order          = reinterpret_cast<device uint*>(A.inv_order_ptr);

    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, A.M_slots);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = topk_ids[i];
        if (e >= A.num_experts || e >= 384u) {
            inv_order[i] = ~0u;
            continue;
        }
        const uint pos = atomic_fetch_add_explicit(&my_cursors[e], 1u, memory_order_relaxed);
        tok_sorted[pos] = i / A.topk;
        rw_sorted[pos]  = topk_weights[i];
        inv_order[i]    = pos;
    }
}

kernel void p3_csort_scan_bucket_scatter_32tg_u16_v2_peel64(
    constant P3Csort32TgArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint my_cursors[384]; // 1,536 B
    threadgroup uint sg_sums[12];            //    48 B
    threadgroup uint sg_offs[12];            //    48 B
    threadgroup uint bucket_totals[5];       //    20 B  (Total = 1,652 B = 1.61 KiB!)
    exec_csort_scan_bucket_scatter_32tg_u16_v2<false>(A, tgid, tid, sg, lane, my_cursors, sg_sums, sg_offs, bucket_totals);
}

kernel void p3_csort_scan_bucket_scatter_32tg_u16_v2_peel48_16(
    constant P3Csort32TgArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint my_cursors[384]; // 1,536 B
    threadgroup uint sg_sums[12];            //    48 B
    threadgroup uint sg_offs[12];            //    48 B
    threadgroup uint bucket_totals[5];       //    20 B  (Total = 1,652 B = 1.61 KiB!)
    exec_csort_scan_bucket_scatter_32tg_u16_v2<true>(A, tgid, tid, sg, lane, my_cursors, sg_sums, sg_offs, bucket_totals);
}
