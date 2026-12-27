// SPDX-License-Identifier: MIT
// Pillar 5: Live-Proven W0-P1v2 Metal 4.1 NAX Streaming Sparse Indexer Shaders
// Target: Apple M5 Ultra (applegpu_g17d), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)
//
// Binding v3 Specification (0.000000% deviation):
//   1. Prefill Source Layers (L2, L8, L14, L20):
//        - Exact 16.000 KiB k_bf[64][128] (2 TGs/core guaranteed)
//        - K_STEP=32 matmul2d<16, 32, 32> (mode::multiply_accumulate, float accumulators)
//        - S_K=15 (960 TGs = 6.00 exact waves at M=4096), tau in lane registers
//        - Pass 1 Prof-K 1/64 uniform-stratified hash-jittered sample -> exact tau
//        - Pass 2 strict k16 > tau + split-private gt_ring[S_K][cap] + bounded ascending eq_ring (0 cross-split races)
//        - Pass 3 exact radix merge + deterministic (k16 desc, idx asc) tie-fill + chronological sort
//        - Optional L20 block-max streaming (block_size=8, K_blk=2048, force_latest=0xFF80)
//   2. Prefill Post-Candidate Layers (L24, L28, L32, L36):
//        - Direct [M, 2048] block_idx with 544 B coalesced bursts (ZERO candidate_rows, ZERO BQ=16 union)
//        - 512-thread 2-pass 256-bin register-cached _index_select_rows_bf16_512
//   3. Decode (B=1..256, ctx=0..1M+):
//        - B=1: SK=320, 8.50 KiB per-SG union (4 TGs/core), K=32 NAX, 17-uint coalesced bursts
//               + 80-TG deterministic tie-prefix radix merge + chronological sort
//        - B>=16: K=16 12.50 KiB Indep-KV (S_K = max(1, 160//B)) OR Shared-KV BQ=64
//   4. Exact Key Sanitization & Paged Pool:
//        - bf16_ordered_exact: -0.0 -> 0x8000, true 0xFFC0 -NaN & (bits & 0x7FFF) > 0x7F80 -> 0x007F,
//          force_latest = 0xFF80, unpadded vis < K, partial 8-key tail, per-req s == 0 skip, bf16_scores=True
//        - Canonical v41_metal41_abi.h layer-major page_table[4][256][16384] (PAGE_ROWS=128)

#include "../include/v41_metal41_abi.h"
#include "../include/v41_ocp_mx_common.h"
#ifndef V41_TURBO_KV_CODEC_PREINCLUDED
#include "../include/v41_turbo_kv_codec.h"
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;
using bfloat16_t = bfloat;

// Specialization function constants (Metal 4.1 MTL4SpecializedFunctionDescriptor)
constant bool kDoBlocks    [[function_constant(0)]]; // true on L20 (kCandSrcLayer), false on L2/L8/L14
constant bool kPaged       [[function_constant(1)]]; // true for BatchedV41StatePool layer-major page_table[4][256][16384]
constant bool kFuseHist    [[function_constant(3)]]; // true to fuse Pass-1 split hi-8 histogram in decode score kernel
constant bool kHasMultiSeq [[function_constant(4)]]; // true for MultiSeqMeta boundary-isolated prefill
constant bool kHasVisArr   [[function_constant(5)]]; // true when per-request vis_per_req_opt[s] is bound (Shared-KV BQ=64)

// ============================================================================
// Parameter Structs (16-byte aligned, shared between C++20 dispatch & MSL 4.1)
// ============================================================================
struct alignas(16) P5PrefillParams {
    int32_t  S;               // Chunk query rows (cur_S <= s_tile_cap)
    int32_t  P;               // Contiguous/logical key rows available
    int32_t  before;          // Pre-chunk KV start position (single-seq mode)
    int32_t  ratio;           // Compression ratio (2 for L2/L8/L14, 1 for L20..L36)
    int32_t  n_strata;        // Pass 1 strata count (256 for 1/64 @ 1M, min(256, total_tiles))
    int32_t  n_p1_splits;     // Pass 1 split count (16)
    int32_t  S_K;             // Pass 2 split count (15 for M=4096 -> 960 TGs = 6.00 waves)
    int32_t  gt_cap;          // Split-private gt_ring capacity per (q, split) (2048)
    int32_t  eq_cap;          // Split-private eq_ring capacity per (q, split) (576)
    int32_t  K_val;           // kIdxTopK (512)
    int32_t  K_blk;           // kCandTopKBlocks (2048) on L20, 0 otherwise
    int32_t  bgt_cap;         // Split-private block gt_ring capacity (2048)
    int32_t  beq_cap;         // Split-private block eq_ring capacity (2112)
    int32_t  force_latest;    // 1 on L20 (forces latest visible 8-key block to 0xFF80)
    uint32_t kv_src_idx;      // 0..3 for {L2, L8, L14, L20}
    uint32_t slot_id;         // StatePool slot [0..255] for single-seq paged prefill
    int32_t  q_tile_off;      // Global query row offset for bounded-scratch chunking
    int32_t  tgid_y_off;      // Global MultiSeq tile offset for chunked MultiSeq dispatch
    uint32_t _pad0;
    uint32_t q_mx4_sc_off_u32; // UP6-P5: 0 = BF16 q; != 0 = split-plane MXFP4 (sc_base = (uchar*)q + off*4)
};

struct alignas(16) P5PostCandParams {
    int32_t  S;               // Query rows (M or B)
    int32_t  P;               // Logical key count (single-seq mode)
    int32_t  n_blks;          // Candidate block columns per query row (<= 2048)
    int32_t  before;          // Pre-chunk start pos (when starts_ptr is null)
    int32_t  ratio;           // Compression ratio (1 for L24/L28/L32/L36)
    int32_t  K_val;           // kIdxTopK (512)
    uint32_t kv_src_idx;      // 3 (L20 keys shared by L24..L36)
    uint32_t slot_id;         // Default single-seq slot
    uint32_t q_base_off;      // Global query row offset across chunked M > s_chunk_max
    uint32_t q_mx4_sc_off_u32;// UP6-P5: 0 = BF16 q; != 0 = split-plane MXFP4
    uint32_t _pad[2];
};
static_assert(sizeof(P5PostCandParams) == 48u, "P5PostCandParams must be 48 B");

struct alignas(16) P5DecodeParams {
    int32_t  B;               // Active decode batch size (1..256)
    int32_t  P_stride;        // Score row stride (>= max visible across batch)
    int32_t  ratio;           // Compression ratio (2 for L2/8/14, 1 for L20)
    int32_t  S_K;             // Split-K count (320 for B=1; max(1, 160/B) for B>=2)
    int32_t  K_val;           // kIdxTopK (512)
    int32_t  K_blk;           // kCandTopKBlocks (2048) on L20, 0 otherwise
    int32_t  force_latest;    // 1 on L20
    int32_t  m_tgs;           // Merge TGs per row (80 for B=1, 4 for B=32, 1 for B=256)
    uint32_t kv_src_idx;      // 0..3
    uint32_t shared_kv;       // 1 when all B requests share keys[0]
    uint32_t _pad0;           // bit 0: has_slots_opt
    uint32_t q_base_off;      // Global query/batch offset for B=65..256 <=128 MiB chunking
    uint32_t q_mx4_sc_off_u32;
    uint32_t _pad_dec[3];
};

// ============================================================================
// Exact Dequant & Key Sanitization Helpers (Overflow-Safe *16384-First)
// ============================================================================
// NaN-preserving ReLU: IEEE fmaxnm(NaN, 0.0f) returns 0.0f, which would mask OCP MX E8M0 0xFF NaNs!
// `(x < 0.0f) ? 0.0f : x` preserves NaN (`NaN < 0.0f` is false -> returns NaN -> bf16_ordered_exact == 0x007F).
inline float p5_relu_nan_safe(float x) {
    return (x < 0.0f) ? 0.0f : x;
}

inline uint p5_key_sample_rank(uint P_eff, uint samp_len, uint k_val) {
    if (samp_len == 0u || P_eff == 0u || k_val == 0u) return 1u;
    if (P_eff <= samp_len) return min(k_val, samp_len);
    // Target ~8,192 global > tau candidates (~546/split << gt_cap=1536, 42-sigma above K=512 -> 0 overflow, 0 mismatch!)
    const ulong scaled = (8192ul * ulong(samp_len) + ulong(P_eff) - 1ul) / ulong(P_eff);
    uint rank = (scaled < 64ul) ? 64u : uint(scaled);
    rank = min(rank, k_val);
    return min(rank, samp_len);
}

inline uint p5_blk_sample_rank(uint total_blocks, uint samp_blocks, uint k_blk) {
    if (samp_blocks == 0u || total_blocks == 0u || k_blk == 0u) return 1u;
    if (samp_blocks >= total_blocks) return min(k_blk, samp_blocks);
    // Target ~6,144 global > tau_blk blocks at 1M (~410/split << bgt_cap=1536, 11.3-sigma above K_blk=2048!)
    const ulong scaled = (ulong(k_blk) * ulong(samp_blocks) * 5ul + (2ul * ulong(total_blocks) - 1ul))
                       / (2ul * ulong(total_blocks));
    uint rank = (scaled < 96ul) ? 96u : uint(scaled);
    return min(rank, samp_blocks);
}

inline float p5_e8m0(uchar s) {
    return v41_ue8m0_to_f32(s);
}

inline float4 p5_fp4x4_scaled(ushort p2, float sc) {
    const uint p  = uint(p2);
    const uint lo = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint hi = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const float2 f01 = float2(as_type<half2>(((lo & 0x00080008u) << 12) | ((lo & 0x00070007u) << 9)));
    const float2 f23 = float2(as_type<half2>(((hi & 0x00080008u) << 12) | ((hi & 0x00070007u) << 9)));
    return (float4(f01.x, f01.y, f23.x, f23.y) * 16384.0f) * sc;
}

// UP6-P5: Split-plane MXFP4 idx_q in-register decode helpers (0 B extra tgmem!).
// When q_mx4_sc_off_u32 == 0u, reads legacy BF16 q directly.
// When q_mx4_sc_off_u32 != 0u, `q` points to FP4 plane [rows, 32, 64 B] (64 B aligned/head)
// and `(const device uchar*)q + ulong(q_mx4_sc_off_u32) * 4ul` points to UE8M0 plane [rows, 32, 4 B].
inline float p5_q_mx4_scale(const device bfloat16_t* q, uint q_mx4_sc_off_u32, ulong rh, uint kg) {
    if (q_mx4_sc_off_u32 == 0u) return 1.0f;
    const device uchar* sc_base = reinterpret_cast<const device uchar*>(q) + ulong(q_mx4_sc_off_u32) * 4ul;
    return p5_e8m0(sc_base[rh * 4ul + ulong(kg)]);
}

inline vec<bfloat16_t, 4> p5_load_q_x4_reg(
    const device bfloat16_t* q, uint q_mx4_sc_off_u32,
    ulong rh, int d_off, float sc_cached)
{
    if (q_mx4_sc_off_u32 == 0u) {
        return *reinterpret_cast<const device vec<bfloat16_t, 4>*>(q + rh * 128ul + ulong(d_off));
    }
    const device uchar* fp4_base = reinterpret_cast<const device uchar*>(q);
    const ushort p2 = *reinterpret_cast<const device ushort*>(fp4_base + rh * 64ul + ulong(d_off >> 1));
    return vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2, sc_cached));
}

// Exact order-preserving uint16 key for bfloat16 scores:
//   - True 0xFFC0 -NaN AND +NaN ((bits & 0x7FFF) > 0x7F80) -> 0x007F (-inf key)
//   - Both -0.0 (0x8000) and +0.0 (0x0000)                 -> 0x8000
//   - Negative finite & -inf (0xFF80 -> 0x007F)            -> ~bits
//   - Positive finite & +inf (0x7F80 -> 0xFF80)            -> bits ^ 0x8000
inline ushort bf16_ordered_exact(bfloat16_t bf) {
    const ushort bits = as_type<ushort>(bf);
    if ((bits & 0x7FFFu) > 0x7F80u) return 0x007Fu;
    if ((bits & 0x7FFFu) == 0u)     return 0x8000u;
    return (bits & 0x8000u) ? ushort(~bits) : ushort(bits ^ 0x8000u);
}

// Resolve a 68-byte packed index key pointer from either linear keys or
// canonical layer-major BatchedV41StatePool::page_table[4][sp->max_batch][16384] (NP-10: 32..256 lazy grow, PAGE_ROWS=128).
// Because kPageRows == 128 is divisible by 64, 32, and 8, every prefill 64-key tile,
// decode 32-key tile, and post-candidate 8-key block is 100% contiguous within one page!
inline const device uchar* p5_key_ptr(
    const device uchar* linear_keys,
    constant BatchedV41StatePool* sp,
    uint kv_src_idx,
    uint slot_id,
    int pos
) {
    if (pos < 0) return nullptr;
    if (!kPaged) {
        if (linear_keys == nullptr) return nullptr;
        return linear_keys + ulong(pos) * ulong(kIdxRowBytes);
    }
    if (sp == nullptr || kv_src_idx >= kNumKvSrcLayers) return nullptr;
    if (sp->max_batch == 0u || sp->max_batch > kMaxBatch || slot_id >= sp->max_batch) return nullptr;
    const uint page_idx    = uint(pos) >> 7;   // PAGE_ROWS = 128
    const uint row_in_page = uint(pos) & 127u;
    if (page_idx >= kMaxPagesPerSeq || sp->idx_slab_shift >= 32u || sp->page_table_ptr == 0ULL) return nullptr;
    const device int* pt = reinterpret_cast<const device int*>(sp->page_table_ptr);
    // page_table is dynamically allocated as int32_t[4][sp->max_batch][16384] (NP-10: 32..256 lazy grow);
    // match state_pool.mm, p1_barriers_common.metal, and p2_decode_attn_bk64.metal layer stride identically.
    const uint32_t ms_pt = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
    const ulong pt_off = (ulong(kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx);
    const int phys_page = pt[pt_off];
    if (phys_page < 0 || uint(phys_page) >= sp->n_idx_pages_cap) return nullptr;
    const uint slab_id   = (sp->idx_slab_shift > 0u) ? (uint(phys_page) >> sp->idx_slab_shift) : 0u;
    const uint slab_page = (sp->idx_slab_shift > 0u) ? (uint(phys_page) & sp->idx_slab_mask)   : uint(phys_page);
    if (slab_id >= 8u) return nullptr;
    const uint64_t slab_addr = (slab_id >= 4u)
        ? sp->idx_page_slab_ptrs_hi[slab_id - 4u]
        : sp->idx_page_slab_ptrs[slab_id];
    if (slab_addr == 0ULL) return nullptr;
    const device uchar* slab_base = reinterpret_cast<const device uchar*>(slab_addr);
    return slab_base + (ulong(slab_page) * ulong(kPageRows) + ulong(row_in_page)) * ulong(kIdxRowBytes);
}

// Compute causal visible compressed key count for query row `s`
inline int p5_query_vis(
    int s,
    int P,
    int before,
    int ratio,
    constant MultiSeqMeta* ms_meta
) {
    int q_pos;
    if (kHasMultiSeq) {
        const uint sid = uint(ms_meta->seq_id[s]);
        q_pos = ms_meta->seq_start_pos[sid] + int(ms_meta->tok_in_seq[s]);
    } else {
        q_pos = before + s;
    }
    if (q_pos < 0 || ratio <= 0) return 0;
    const int vis = (q_pos + 1) / ratio;
    return min(P, vis);
}

// NP-2 (RT1-D3-04): Bijective Ascending Chunk->Split Hash (0/100 periodic modulo-S_K resonances,
// strictly ascending chunk order per split -> preserves Pigeonhole Exactness on eq/beq rings!).
inline uint rt2_bijective_chunk_id(uint chunk_grp, uint split_id, uint S_K, uint seed) {
    uint h = (chunk_grp * 2654435761u) ^ seed;
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) % S_K;
    const uint rem = (split_id + S_K - h) % S_K;
    return chunk_grp * S_K + rem;
}

// In-TG Bitonic Sort Helper for (token_idx, score_u16) pairs (ascending int32, leading -1s first).
// Uses full threadgroup_barrier at every stage (R14 compliant).
inline void p5_tg_bitonic_sort_tok_sc(
    threadgroup int*    tok_tg,
    threadgroup ushort* sc_tg,
    uint                N_pow2,
    uint                tid,
    uint                TPG)
{
    for (uint k = 2u; k <= N_pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < N_pow2; i += TPG) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const int a = tok_tg[i];
                    const int b = tok_tg[ixj];
                    const bool asc = ((i & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        tok_tg[i] = b; tok_tg[ixj] = a;
                        const ushort sa = sc_tg[i];
                        sc_tg[i] = sc_tg[ixj]; sc_tg[ixj] = sa;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 1A. PREFILL PASS 1: Prof-K 1/64 Uniform-Stratified Hash-Jittered Sample Scorer
//     EXACT 16.000 KiB k_bf[64][128] (2 TGs/core), K_STEP=32 matmul2d<16,32,32>
// ============================================================================
kernel void p5_prefill_pass1_sample(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    constant P5PrefillParams&     prm             [[buffer(3)]],
    device ushort*                samp_scores     [[buffer(4)]],
    device ushort*                samp_bmax       [[buffer(5)]], // used when kDoBlocks
    constant BatchedV41StatePool* sp              [[buffer(6)]], // used when kPaged
    constant MultiSeqMeta*        ms_meta         [[buffer(7)]], // used when kHasMultiSeq
    const device int*             vis_per_req_opt [[buffer(8)]], // optional [S] per-request vis (Shared-KV BQ=64)
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim); // 128
    constexpr int H = int(kIdxHeads);   // 32
    const int S          = prm.S;
    const int P          = prm.P;
    const int before     = prm.before;
    const int ratio      = prm.ratio;
    const int n_strata   = prm.n_strata;
    const int n_splits   = prm.n_p1_splits;
    const int q_tile_off = prm.q_tile_off;

    const int split_id = int(tgid.x);
    int q_beg, q_end, P_seq, before_off;
    uint slot;
    if (kHasMultiSeq) {
        // Strict per-sequence 64-token tile partitioning with OOB guard: ZERO second sequence can share a TG!
        const uint g_ty   = tgid.y + uint(prm.tgid_y_off);
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        uint my_seq = 0u, my_ltile = 0u, tile_acc = 0u;
        bool found  = false;
        for (uint r = 0u; r < n_seqs; ++r) {
            const uint sl = ms_meta->seq_len[r];
            const uint nt = (sl + 63u) >> 6;
            if (g_ty < tile_acc + nt) {
                my_seq   = r;
                my_ltile = g_ty - tile_acc;
                found    = true;
                break;
            }
            tile_acc += nt;
        }
        if (!found) return;
        const int s_off = int(ms_meta->seq_offset[my_seq]);
        const int s_len = int(ms_meta->seq_len[my_seq]);
        q_beg      = s_off + int(my_ltile * 64u);
        q_end      = min(s_off + s_len, min(q_tile_off + S, q_beg + 64));
        if (q_beg >= q_end) return;
        slot       = uint(ms_meta->slot_id[my_seq]);
        before_off = ms_meta->seq_start_pos[my_seq] - s_off;
        const int end_pos = ms_meta->seq_start_pos[my_seq] + s_len - 1;
        P_seq = (end_pos >= 0 && ratio > 0) ? min(P, (end_pos + 1) / ratio) : 0;
    } else {
        q_beg      = q_tile_off + int(tgid.y) * 64;
        q_end      = min(q_tile_off + S, q_beg + 64);
        if (q_beg >= q_end) return;
        slot       = prm.slot_id;
        before_off = before - q_tile_off;
        P_seq      = P;
    }
    const int sm = q_beg + int(sg >> 1) * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    // EXACT 16,384 B (16.000 KiB) TG SRAM -> guarantees 2 TGs/core on M5 Ultra G17D!
    threadgroup bfloat16_t k_bf[64][128];

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc, execution_simdgroup> op;

    const int k_off = int(sg & 1) * 32;

    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles      = max(1, (P_seq + 63) / 64);
    const int strata_per_split = (n_strata + n_splits - 1) / n_splits;
    const int st_beg           = split_id * strata_per_split;
    const int st_end           = min(n_strata, st_beg + strata_per_split);
    const int stride           = max(1, total_tiles / max(1, n_strata));

    for (int st = st_beg; st < st_end; ++st) {
        if (st >= total_tiles || P_seq <= 0) {
            // Short sequence in heterogeneous MultiSeqMeta: fill unused strata with -inf (0x007F) so real tiles are never duplicated!
            if (sm < q_end) {
                const int samp_len  = n_strata * 64;
                const int samp_blks = n_strata * 8;
                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm) {
                    #pragma clang loop unroll(disable)
                    for (short i = 0; i < 2; ++i) {
                        const int s = sm + tm * 16 + fm + i * 8;
                        if (s >= q_end) continue;
                        const int s_loc = s - q_tile_off;
                        device ushort* dst = samp_scores + ulong(s_loc) * ulong(samp_len) + ulong(st * 64 + k_off);
                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn)
                            for (short j = 0; j < 4; ++j) dst[tn * 16 + fn + j] = 0x007Fu;
                        if (kDoBlocks && (fn & 4) == 0) {
                            device ushort* bdst = samp_bmax + ulong(s_loc) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3));
                            #pragma clang loop unroll(full)
                            for (short tn = 0; tn < 2; ++tn) bdst[(tn * 16 + fn) >> 3] = 0x007Fu;
                        }
                    }
                }
            }
            continue;
        }
        // RT1-D2-15 binding fix: drop q_beg from h_val so every 64-query tile samples identical tiles (bit-exact CED invariance!)
        const uint h_val = (stride > 1)
            ? ((uint(st) * 2654435761u) % uint(stride))
            : 0u;
        const int tile = min(total_tiles - 1, st * stride + int(h_val));
        const int tg_n = tile * 64;

        // One page-table lookup per 64-key tile when kPaged (64 divides kPageRows=128)
        const device uchar* tile_keys = (tg_n < P_seq)
            ? p5_key_ptr(keys, sp, prm.kv_src_idx, slot, tg_n)
            : nullptr;

        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        const int swz4       = (key_local & 3) << 2;
        if (key_global < P_seq && tile_keys != nullptr) {
            const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const ushort sc_pair    = *reinterpret_cast<const device ushort*>(kp + 64 + half_d * 2);
            const float sc0         = p5_e8m0(uchar(sc_pair & 0xFFu));
            const float sc1         = p5_e8m0(uchar(sc_pair >> 8));
            const device uint* p4   = reinterpret_cast<const device uint*>(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = p4[g];
                const int c0_4 = (half_d * 16 + g * 2 + 0) ^ swz4;
                const int c1_4 = (half_d * 16 + g * 2 + 1) ^ swz4;
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc0));
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc0));
            }
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = p4[4 + g];
                const int c0_4 = (half_d * 16 + 8 + g * 2 + 0) ^ swz4;
                const int c1_4 = (half_d * 16 + 8 + g * 2 + 1) ^ swz4;
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc1));
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc1));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g) {
                const int col4 = (half_d * 16 + g) ^ swz4;
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][col4 * 4]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm < q_end) {
            const int sn = tg_n + k_off;
            const short fm_swz4 = (fm & 3) << 2;
            const int q_clamp = q_end - 1;
            #pragma clang loop unroll(disable)
            for (short tm = 0; tm < 2; ++tm) {
                if (sm + tm * 16 >= q_end) break;
                const int qr0 = min(sm + tm * 16 + fm,     q_clamp);
                const int qr1 = min(sm + tm * 16 + fm + 8, q_clamp);
                float acc[16];
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    const device bfloat16_t* a0 = q + ulong(qr0) * ulong(H * D) + h * D + fn;
                    const device bfloat16_t* a1 = q + ulong(qr1) * ulong(H * D) + h * D + fn;
                    if (kHasMultiSeq) {
                        #pragma clang loop unroll(disable)
                        for (short kk = 0; kk < D; kk += 32) {
                            #pragma clang loop unroll(full)
                            for (short kh = 0; kh < 2; ++kh) {
                                const short kd = kk + kh * 16;
                                const short kb_col = (((fn + kd) >> 2) ^ fm_swz4) << 2;
                                const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a0 + kd);
                                const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a1 + kd);
                                #pragma clang loop unroll(full)
                                for (short j = 0; j < 4; ++j) {
                                    ct_a[kh * 8 + j]     = va0[j];
                                    ct_a[kh * 8 + 4 + j] = va1[j];
                                }
                                #pragma clang loop unroll(full)
                                for (short tn = 0; tn < 2; ++tn)
                                    for (short i = 0; i < 2; ++i) {
                                        const vec<bfloat16_t, 4> vb = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + tn * 16 + fm + i * 8][kb_col]);
                                        #pragma clang loop unroll(full)
                                        for (short j = 0; j < 4; ++j)
                                            ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                                    }
                            }
                            if (kk == 0) op_mul.run(ct_a, ct_b, c0);
                            else         op.run(ct_a, ct_b, c0);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (short kk = 0; kk < D; kk += 32) {
                            #pragma clang loop unroll(full)
                            for (short kh = 0; kh < 2; ++kh) {
                                const short kd = kk + kh * 16;
                                const short kb_col = (((fn + kd) >> 2) ^ fm_swz4) << 2;
                                const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a0 + kd);
                                const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a1 + kd);
                                #pragma clang loop unroll(full)
                                for (short j = 0; j < 4; ++j) {
                                    ct_a[kh * 8 + j]     = va0[j];
                                    ct_a[kh * 8 + 4 + j] = va1[j];
                                }
                                #pragma clang loop unroll(full)
                                for (short tn = 0; tn < 2; ++tn)
                                    for (short i = 0; i < 2; ++i) {
                                        const vec<bfloat16_t, 4> vb = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + tn * 16 + fm + i * 8][kb_col]);
                                        #pragma clang loop unroll(full)
                                        for (short j = 0; j < 4; ++j)
                                            ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                                    }
                            }
                            if (kk == 0) op_mul.run(ct_a, ct_b, c0);
                            else         op.run(ct_a, ct_b, c0);
                        }
                    }
                    const float w0 = w[ulong(qr0) * ulong(H) + h];
                    const float w1 = w[ulong(qr1) * ulong(H) + h];
                    #pragma clang loop unroll(full)
                    for (short tn = 0; tn < 2; ++tn)
                        for (short j = 0; j < 4; ++j) {
                            const short e0 = tn * 8 + j;
                            const short e1 = tn * 8 + 4 + j;
                            acc[e0] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e0]))) * w0));
                            acc[e1] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e1]))) * w1));
                        }
                }

                const int samp_len  = n_strata * 64;
                const int samp_blks = n_strata * 8;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int s = sm + tm * 16 + fm + i * 8;
                    if (s >= q_end) continue;
                    const int s_loc = s - q_tile_off;
                    int vis_s;
                    if ((prm._pad0 & 1u) != 0u && vis_per_req_opt != nullptr) {
                        vis_s = max(0, min(P_seq, vis_per_req_opt[s]));
                    } else {
                        const int q_pos = before_off + s;
                        vis_s = (q_pos >= 0 && ratio > 0) ? min(P_seq, (q_pos + 1) / ratio) : 0;
                    }
                    const ulong dst_base = ulong(s_loc) * ulong(samp_len) + ulong(st * 64 + k_off);
                    #pragma clang loop unroll(full)
                    for (short tn = 0; tn < 2; ++tn) {
                        ushort bmax4 = 0x007Fu;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int loc_k = tn * 16 + fn + j;
                            const int p     = sn + loc_k;
                            const ushort k16 = (p < vis_s)
                                ? bf16_ordered_exact(bfloat16_t(acc[tn * 8 + i * 4 + j]))
                                : 0x007Fu;
                            samp_scores[dst_base + ulong(loc_k)] = k16;
                            if (kDoBlocks) bmax4 = max(bmax4, k16);
                        }
                        if (kDoBlocks) {
                            const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                            if ((fn & 4) == 0) {
                                const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                                const int blk_loc = (tn * 16 + fn) >> 3;
                                const int blk_g   = (sn + tn * 16 + fn) >> 3;
                                const ulong bdst_off = ulong(s_loc) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3) + blk_loc);
                                samp_bmax[bdst_off] = (prm.force_latest && blk_g == latest_blk)
                                    ? 0xFF80u
                                    : ((blk_g <= latest_blk) ? bmax8 : 0x007Fu);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 1B. PREFILL PASS 1 TAU: Exact 2-pass 256-bin Radix Sample Rank Extractor
//     Computes exact per-sequence K_rank under MultiSeq (DEV-03), supports
//     vis_per_req under Shared-KV (DEV-04), and resets sticky ovf_flag ONCE!
// ============================================================================
struct alignas(16) P5TauParams {
    uint32_t S;          // Chunk query rows (cur_S)
    uint32_t N;          // Sample row length (n_strata * 64 or n_strata * 8)
    uint32_t K_rank;     // Precomputed rank (used when single-seq without vis_per_req)
    uint32_t P_max;      // Global P cap
    int32_t  ratio;      // Compression ratio (1 or 2)
    int32_t  q_tile_off; // Global query row offset for this chunk
    uint32_t flags;      // bit0: is_block, bit1: use_multiseq, bit2: use_vis_arr, bit3: reset_ovf_flag
    uint32_t _pad;
};

kernel void p5_prefill_pass1_tau(
    const device ushort*   samp_scores     [[buffer(0)]],
    constant P5TauParams&  prm             [[buffer(1)]],
    device ushort*         tau_out         [[buffer(2)]],
    constant MultiSeqMeta* ms_meta         [[buffer(3)]], // optional when flags & 2
    const device int*      vis_per_req_opt [[buffer(4)]], // optional when flags & 4
    device atomic_uint*    ovf_flag_opt    [[buffer(5)]], // optional when flags & 8
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    if (q_id >= prm.S) return;
    if ((prm.flags & 8u) != 0u && q_id == 0u && tid == 0u && ovf_flag_opt != nullptr) {
        atomic_store_explicit(ovf_flag_opt, 0u, memory_order_relaxed);
    }
    const uint N = prm.N;
    uint K_rank  = prm.K_rank;
    const bool is_block = (prm.flags & 1u) != 0u;
    const int g_q = prm.q_tile_off + int(q_id);
    if ((prm.flags & 2u) != 0u && ms_meta != nullptr) {
        if (g_q < 0 || uint(g_q) >= kMaxPrefillChunk) {
            if (tid == 0u) tau_out[q_id] = 0x007Fu;
            return;
        }
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        const uint sid    = uint(ms_meta->seq_id[g_q]);
        if (sid >= n_seqs) {
            if (tid == 0u) tau_out[q_id] = 0x007Fu;
            return;
        }
        const int end_pos = ms_meta->seq_start_pos[sid] + int(ms_meta->seq_len[sid]) - 1;
        const int P_seq   = (end_pos >= 0 && prm.ratio > 0)
            ? min(int(prm.P_max), (end_pos + 1) / prm.ratio)
            : 0;
        if (P_seq <= 0) {
            if (tid == 0u) tau_out[q_id] = 0x007Fu;
            return;
        }
        K_rank = is_block
            ? p5_blk_sample_rank(uint((P_seq + 7) >> 3), N, kCandTopKBlocks)
            : p5_key_sample_rank(uint(P_seq), N, kIdxTopK);
    } else if ((prm.flags & 4u) != 0u && vis_per_req_opt != nullptr) {
        const int vis_q = max(0, min(int(prm.P_max), vis_per_req_opt[g_q]));
        if (vis_q <= 0) {
            if (tid == 0u) tau_out[q_id] = 0x007Fu;
            return;
        }
    }
    K_rank = min(K_rank, N);
    if (N == 0u || K_rank == 0u) {
        if (tid == 0u) tau_out[q_id] = 0x007Fu;
        return;
    }

    const device ushort* row = samp_scores + ulong(q_id) * ulong(N);
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[4];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) {
        atomic_fetch_add_explicit(&hist[uint(row[i]) >> 8], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, target_hi = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= K_rank) { target_hi = uint(b); break; }
            acc += c;
        }
        sh[0] = target_hi;
        sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];
    const uint rem    = K_rank - sh[1];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) {
        const uint v = uint(row[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, target_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= rem) { target_lo = uint(b); break; }
            acc += c;
        }
        tau_out[q_id] = ushort((hi_bin << 8) | target_lo);
    }
}

// ============================================================================
// 1C. PREFILL PASS 2: Streaming Exact Threshold Filter
//     EXACT 16.000 KiB k_bf[64][128] (2 TGs/core), K_STEP=32 matmul2d<16,32,32>,
//     S_K=15 (960 TGs = 6.00 waves), tau in lane registers,
//     strict k16 > tau + split-private gt_ring[S_K][cap] + bounded ascending eq_ring!
//     Templated on DO_BLOCKS so L2/L8/L14 incur ZERO extra VGPRs!
// ============================================================================
struct P5PrefillPass2EqTg {
    uint eq_n[64][2];     // 512 B
    uint eq_base[64];     // 256 B
    uint beq_n[64][2];    // 512 B
    uint beq_base[64];    // 256 B
};
union P5PrefillPass2Tg {
    bfloat16_t k_bf[64][128]; // 16,384 B
    P5PrefillPass2EqTg eq;
};
static_assert(sizeof(P5PrefillPass2Tg) == 16384u, "P5PrefillPass2Tg must be exact 16,384 B");

template <bool DO_BLOCKS>
static __attribute__((noinline)) uint p5_p2_score_emit_row(
    float4 v0, float4 v1,
    int s_loc, int sn, int vis_s, uint lane, short fn,
    constant P5PrefillParams& prm, uint split_id,
    const device ushort* tau_in, const device ushort* tau_blk_in,
    device ushort* gt_ring_k, device int* gt_ring_i, device uint* gt_cnt,
    device ushort* bgt_ring_k, device int* bgt_ring_i, device uint* bgt_cnt,
    device atomic_uint* ovf_flag)
{
    uint gt_eq_mask = 0u;
    uint bmax_pair = 0x007F007Fu;
    uint bgt_beq_mask = 0u;
    const ushort tv = tau_in[s_loc];
    #pragma clang loop unroll(disable)
    for (short tn = 0; tn < 2; ++tn) {
        const float4 vt = (tn == 0) ? v0 : v1;
        ushort bmax4 = 0x007Fu;
        #pragma clang loop unroll(disable)
        for (short j = 0; j < 4; ++j) {
            const int pos = sn + tn * 16 + fn + j;
            if (pos < vis_s) {
                const ushort k16 = bf16_ordered_exact(bfloat16_t(vt[j]));
                const uint j_bit = (j == 0) ? 1u : ((j == 1) ? 2u : ((j == 2) ? 4u : 8u));
                const uint bit_m = (tn == 0) ? j_bit : (j_bit << 4u);
                if (k16 > tv) gt_eq_mask |= bit_m;
                else if (k16 == tv && k16 > 0x007Fu) gt_eq_mask |= (bit_m << 8u);
                if constexpr (DO_BLOCKS) bmax4 = max(bmax4, k16);
            }
        }
        if constexpr (DO_BLOCKS) {
            ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
            if ((fn & 4) == 0) {
                const int blk = (sn + tn * 16 + fn) >> 3;
                const int l_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                if (blk <= l_blk) {
                    if (prm.force_latest && blk == l_blk) bmax8 = 0xFF80u;
                    bmax_pair = (tn == 0)
                        ? ((bmax_pair & 0xFFFF0000u) | uint(bmax8))
                        : ((bmax_pair & 0x0000FFFFu) | (uint(bmax8) << 16u));
                    const ushort tb = tau_blk_in[s_loc];
                    const uint b_m = (tn == 0) ? 1u : 2u;
                    if (bmax8 > tb) bgt_beq_mask |= b_m;
                    else if (bmax8 == tb && bmax8 > 0x007Fu) bgt_beq_mask |= (b_m << 4u);
                }
            }
        }
    }
    const uint n_gt = popcount(gt_eq_mask & 0xFFu);
    const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
    const uint g_pair = n_gt + g_off1;
    const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
    const uint g_tot = g_pair + g_off8;
    if (g_tot > 0u) {
        uint g_base = 0u;
        if (fn == 0) {
            g_base = atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(prm.S) + ulong(s_loc)),
                g_tot, memory_order_relaxed);
            if (int(g_base + g_tot) > prm.gt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
        }
        g_base = simd_shuffle(g_base, (lane & ~9u));
        uint dst_slot = g_base + ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
        #pragma clang loop unroll(disable)
        for (short tn = 0; tn < 2; ++tn) {
            const float4 vt = (tn == 0) ? v0 : v1;
            #pragma clang loop unroll(disable)
            for (short j = 0; j < 4; ++j) {
                const uint bit_sh = uint(tn * 4 + j) & 31u;
                if ((gt_eq_mask & (1u << bit_sh)) != 0u) {
                    if (int(dst_slot) < prm.gt_cap) {
                        const ulong row_base = (ulong(s_loc) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.gt_cap);
                        gt_ring_k[row_base + dst_slot] = bf16_ordered_exact(bfloat16_t(vt[j]));
                        gt_ring_i[row_base + dst_slot] = sn + tn * 16 + fn + j;
                    }
                    dst_slot++;
                }
            }
        }
    }
    if constexpr (DO_BLOCKS) {
        const uint n_bgt = popcount(bgt_beq_mask & 3u);
        const uint bg_off1 = simd_shuffle_xor(n_bgt, 1u);
        const uint bg_pair = n_bgt + bg_off1;
        const uint bg_off8 = simd_shuffle_xor(bg_pair, 8u);
        const uint bg_tot = bg_pair + bg_off8;
        if (bg_tot > 0u) {
            uint bg_base = 0u;
            if (fn == 0) {
                bg_base = atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(prm.S) + ulong(s_loc)),
                    bg_tot, memory_order_relaxed);
                if (int(bg_base + bg_tot) > prm.bgt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
            }
            bg_base = simd_shuffle(bg_base, (lane & ~9u));
            uint dst_slot = bg_base + ((lane & 1u) ? bg_off1 : 0u) + ((lane & 8u) ? bg_off8 : 0u);
            #pragma clang loop unroll(disable)
            for (short tn = 0; tn < 2; ++tn) {
                const uint b_sh = uint(tn) & 31u;
                if ((bgt_beq_mask & (1u << b_sh)) != 0u) {
                    if (int(dst_slot) < prm.bgt_cap) {
                        const ulong brow_base = (ulong(s_loc) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                        const uint bm_sh = (uint(tn) * 16u) & 31u;
                        bgt_ring_k[brow_base + dst_slot] = ushort((bmax_pair >> bm_sh) & 0xFFFFu);
                        bgt_ring_i[brow_base + dst_slot] = (sn + tn * 16 + fn) >> 3;
                    }
                    dst_slot++;
                }
            }
        }
    }
    // bits 0..7: eq_mask, bits 8..9: beq_mask
    return ((gt_eq_mask >> 8) & 0xFFu) | (((bgt_beq_mask >> 4) & 3u) << 8);
}

template <bool DO_BLOCKS, bool HAS_MS>
static __attribute__((noinline)) void p5_p2_emit_eq_ascending(
    uint eq_pack,
    uint beq_pack,
    uint sn_and_ok,
    int  q_beg,
    int  q_end,
    constant P5PrefillParams& prm,
    uint split_id,
    uint tid,
    device int*         eq_ring_i,
    device uint*        eq_cnt,
    device atomic_uint* ovf_flag,
    device int*         beq_ring_i,
    device uint*        beq_cnt,
    threadgroup P5PrefillPass2EqTg& eq)
{
    const bool sn_ok      = (sn_and_ok & 1u) != 0u;
    const int  sn         = int(sn_and_ok >> 1);
    const uint sg         = tid >> 5;
    const uint lane       = tid & 31u;
    const short qid       = short(lane >> 2);
    const short fm        = short((qid & 4) | ((lane >> 1) & 3));
    const short fn        = short(((qid & 2) | (lane & 1)) * 4);
    const int  sm         = q_beg + int(sg >> 1) * 32;
    const int  q_tile_off = HAS_MS ? prm.q_tile_off : 0;
    const uint sg_half    = sg & 1u;
    eq.eq_n[tid >> 1][tid & 1u]  = 0u;
    eq.beq_n[tid >> 1][tid & 1u] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm < q_end && sn_ok) {
        #pragma clang loop unroll(disable)
        for (short tm = 0; tm < 2; ++tm) {
            #pragma clang loop unroll(disable)
            for (short i = 0; i < 2; ++i) {
                const int s = sm + tm * 16 + fm + i * 8;
                if (s >= q_end) continue;
                const uint r_in_tg = uint(s - q_beg);
                const uint em      = (eq_pack >> uint((tm * 2 + i) * 8)) & 0xFFu;
                const uint n_eq    = popcount(em);
                const uint e_pair  = n_eq + simd_shuffle_xor(n_eq, 1u);
                const uint e_tot   = e_pair + simd_shuffle_xor(e_pair, 8u);
                if (fn == 0) eq.eq_n[r_in_tg][sg_half] = e_tot;
                if constexpr (DO_BLOCKS) {
                    const uint bm      = (beq_pack >> uint((tm * 2 + i) * 2)) & 3u;
                    const uint n_beq   = popcount(bm);
                    const uint be_pair = n_beq + simd_shuffle_xor(n_beq, 1u);
                    const uint be_tot  = be_pair + simd_shuffle_xor(be_pair, 8u);
                    if (fn == 0) eq.beq_n[r_in_tg][sg_half] = be_tot;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const int gs = q_beg + int(tid);
        const uint tot_e = eq.eq_n[tid][0] + eq.eq_n[tid][1];
        uint eb = uint(prm.eq_cap);
        if (tot_e > 0u && gs < q_end) {
            const int s_loc = gs - q_tile_off;
            device atomic_uint* eq_p = reinterpret_cast<device atomic_uint*>(
                eq_cnt + ulong(split_id) * ulong(prm.S) + ulong(s_loc));
            if (atomic_load_explicit(eq_p, memory_order_relaxed) < uint(prm.K_val)) {
                eb = atomic_fetch_add_explicit(eq_p, tot_e, memory_order_relaxed);
                if (int(eb + tot_e) > prm.eq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
            }
        }
        eq.eq_base[tid] = eb;
        if constexpr (DO_BLOCKS) {
            const uint tot_b = eq.beq_n[tid][0] + eq.beq_n[tid][1];
            uint bb = uint(prm.beq_cap);
            if (tot_b > 0u && gs < q_end) {
                const int s_loc = gs - q_tile_off;
                device atomic_uint* beq_p = reinterpret_cast<device atomic_uint*>(
                    beq_cnt + ulong(split_id) * ulong(prm.S) + ulong(s_loc));
                if (atomic_load_explicit(beq_p, memory_order_relaxed) < uint(prm.K_blk)) {
                    bb = atomic_fetch_add_explicit(beq_p, tot_b, memory_order_relaxed);
                    if (int(bb + tot_b) > prm.beq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
                }
            }
            eq.beq_base[tid] = bb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm < q_end && sn_ok) {
        #pragma clang loop unroll(disable)
        for (short tm = 0; tm < 2; ++tm) {
            #pragma clang loop unroll(disable)
            for (short i = 0; i < 2; ++i) {
                const int s = sm + tm * 16 + fm + i * 8;
                if (s >= q_end) continue;
                const int  s_loc   = s - q_tile_off;
                const uint r_in_tg = uint(s - q_beg);
                const uint em      = (eq_pack >> uint((tm * 2 + i) * 8)) & 0xFFu;
                const uint eb      = eq.eq_base[r_in_tg];
                const uint n_eq    = popcount(em);
                const uint e_off1  = simd_shuffle_xor(n_eq, 1u);
                const uint e_pair  = n_eq + e_off1;
                const uint e_off8  = simd_shuffle_xor(e_pair, 8u);
                if (em != 0u && int(eb) < prm.eq_cap) {
                    uint dst_slot = eb + ((sg_half != 0u) ? eq.eq_n[r_in_tg][0] : 0u)
                                  + ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                    const ulong erow_base = (ulong(s_loc) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.eq_cap);
                    #pragma clang loop unroll(disable)
                    for (short tn = 0; tn < 2; ++tn)
                        #pragma clang loop unroll(disable)
                        for (short j = 0; j < 4; ++j)
                            if ((em & (1u << uint(tn * 4 + j))) != 0u) {
                                if (int(dst_slot) < prm.eq_cap) eq_ring_i[erow_base + dst_slot] = sn + tn * 16 + fn + j;
                                dst_slot++;
                            }
                }
                if constexpr (DO_BLOCKS) {
                    const uint bm      = (beq_pack >> uint((tm * 2 + i) * 2)) & 3u;
                    const uint bb      = eq.beq_base[r_in_tg];
                    const uint n_beq   = popcount(bm);
                    const uint be_off1 = simd_shuffle_xor(n_beq, 1u);
                    const uint be_pair = n_beq + be_off1;
                    const uint be_off8 = simd_shuffle_xor(be_pair, 8u);
                    if (bm != 0u && int(bb) < prm.beq_cap) {
                        uint dst_slot = bb + ((sg_half != 0u) ? eq.beq_n[r_in_tg][0] : 0u)
                                      + ((lane & 1u) ? be_off1 : 0u) + ((lane & 8u) ? be_off8 : 0u);
                        const ulong berow_base = (ulong(s_loc) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.beq_cap);
                        #pragma clang loop unroll(disable)
                        for (short tn = 0; tn < 2; ++tn)
                            if ((bm & (1u << uint(tn))) != 0u) {
                                if (int(dst_slot) < prm.beq_cap) beq_ring_i[berow_base + dst_slot] = (sn + tn * 16 + fn) >> 3;
                                dst_slot++;
                            }
                    }
                }
            }
        }
    }
}

template <bool DO_BLOCKS>
kernel void p5_prefill_pass2_stream_impl(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    const device ushort*          tau_in          [[buffer(3)]],
    const device ushort*          tau_blk_in      [[buffer(4)]], // used when DO_BLOCKS
    constant P5PrefillParams&     prm             [[buffer(5)]],
    device ushort*                gt_ring_k       [[buffer(6)]],
    device int*                   gt_ring_i       [[buffer(7)]],
    device int*                   eq_ring_i       [[buffer(8)]],
    device uint*                  gt_cnt          [[buffer(9)]],
    device uint*                  eq_cnt          [[buffer(10)]],
    device atomic_uint*           ovf_flag        [[buffer(11)]],
    device ushort*                bgt_ring_k      [[buffer(12)]], // used when DO_BLOCKS
    device int*                   bgt_ring_i      [[buffer(13)]], // used when DO_BLOCKS
    device int*                   beq_ring_i      [[buffer(14)]], // used when DO_BLOCKS
    device uint*                  bgt_cnt         [[buffer(15)]], // used when DO_BLOCKS
    device uint*                  beq_cnt         [[buffer(16)]], // used when DO_BLOCKS
    constant BatchedV41StatePool* sp              [[buffer(17)]], // used when kPaged
    constant MultiSeqMeta*        ms_meta         [[buffer(18)]], // used when kHasMultiSeq
    const device int*             vis_per_req_opt [[buffer(19)]], // optional [prm.S] per-req vis (Shared-KV BQ=64)
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim); // 128
    constexpr int H = int(kIdxHeads);   // 32
    
    // Grid.x = int(tgid.x) (0..S_K-1), Grid.y = int(tgid.y) -> nearby TGs share Q in SLC!
    int q_beg, q_end, P_seq, before_off;
    uint slot;
    if (kHasMultiSeq) {
        // Strict per-sequence 64-token tile partitioning with OOB guard: ZERO second sequence can share a TG!
        const uint g_ty   = tgid.y + uint(prm.tgid_y_off);
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        uint my_seq = 0u, my_ltile = 0u, tile_acc = 0u;
        bool found  = false;
        for (uint r = 0u; r < n_seqs; ++r) {
            const uint sl = ms_meta->seq_len[r];
            const uint nt = (sl + 63u) >> 6;
            if (g_ty < tile_acc + nt) {
                my_seq   = r;
                my_ltile = g_ty - tile_acc;
                found    = true;
                break;
            }
            tile_acc += nt;
        }
        if (!found) return;
        const int s_off = int(ms_meta->seq_offset[my_seq]);
        const int s_len = int(ms_meta->seq_len[my_seq]);
        q_beg      = s_off + int(my_ltile * 64u);
        q_end      = min(s_off + s_len, min((kHasMultiSeq ? prm.q_tile_off : 0) + prm.S, q_beg + 64));
        if (q_beg >= q_end) return;
        slot       = uint(ms_meta->slot_id[my_seq]);
        before_off = ms_meta->seq_start_pos[my_seq] - s_off;
        const int end_pos = ms_meta->seq_start_pos[my_seq] + s_len - 1;
        P_seq = (end_pos >= 0 && prm.ratio > 0) ? min(prm.P, (end_pos + 1) / prm.ratio) : 0;
    } else {
        q_beg      = int(tgid.y) * 64;
        q_end      = min(prm.S, q_beg + 64);
        if (q_beg >= q_end) return;
        slot       = prm.slot_id;
        before_off = prm.before;
        P_seq      = prm.P;
    }
    const int sm = q_beg + int(sg >> 1) * 32;

    const short fm  = short((short(lane >> 2) & 4) | ((short(lane) >> 1) & 3));
    const short fn  = short(((short(lane >> 2) & 2) | (short(lane) & 1)) * 4);

    // EXACT 16,384 B (16.000 KiB) -> 2 TGs/core guaranteed!
    // NP-2 (RT1-D3-04): union-alias dead k_bf with sg=0<1 / sg=2<3 ascending eq/beq serialization table!

    threadgroup P5PrefillPass2Tg tg;
    threadgroup auto& k_bf = tg.k_bf;

    if (tid < 64u) {
        const int gs = q_beg + int(tid);
        if (gs < q_end) {
            const int gs_loc = gs - (kHasMultiSeq ? prm.q_tile_off : 0);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(int(tgid.x)) * ulong(prm.S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(int(tgid.x)) * ulong(prm.S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            if constexpr (DO_BLOCKS) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(int(tgid.x)) * ulong(prm.S) + ulong(gs_loc)), 0u, memory_order_relaxed);
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(int(tgid.x)) * ulong(prm.S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            }
        }
    }



    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc, execution_simdgroup> op;

    bool sg_q_extreme = false;
    if constexpr (!DO_BLOCKS) {
        const int q_clamp = q_end - 1;
        #pragma clang loop unroll(disable)
        for (short tm = 0; tm < 2; ++tm) {
            #pragma clang loop unroll(disable)
            for (short i = 0; i < 2; ++i) {
                const int qr = min(sm + tm * 16 + fm + i * 8, q_clamp);
                if (prm.q_mx4_sc_off_u32 != 0u) {
                    const device uint* qsc_u = reinterpret_cast<const device uint*>(
                        reinterpret_cast<const device uchar*>(q) + ulong(prm.q_mx4_sc_off_u32) * 4ul + ulong(qr) * ulong(H) * 4ul);
                    for (int hq = 0; hq < H; ++hq) {
                        const uint sc32 = qsc_u[hq];
                        // UP6-P5: 0xAE (2^47) * FP4 4.0/6.0 >= 2^49 matches BF16 0x5800 extreme threshold!
                        if (((sc32 & 0xFFu) >= 0xAEu) || (((sc32 >> 8) & 0xFFu) >= 0xAEu) ||
                            (((sc32 >> 16) & 0xFFu) >= 0xAEu) || ((sc32 >> 24) >= 0xAEu)) {
                            sg_q_extreme = true;
                        }
                    }
                } else {
                    const device uint* qp_u = reinterpret_cast<const device uint*>(q + ulong(qr) * ulong(H * D) + ulong(fn));
                    for (int hq = 0; hq < H; ++hq) {
                        #pragma clang loop unroll(full)
                        for (int dq = 0; dq < 8; ++dq) {
                            const uint q0 = qp_u[hq * (D / 2) + dq * 8];
                            const uint q1 = qp_u[hq * (D / 2) + dq * 8 + 1];
                            if (((q0 & 0x7F80u) >= 0x5800u) || (((q0 >> 16) & 0x7F80u) >= 0x5800u) ||
                                ((q1 & 0x7F80u) >= 0x5800u) || (((q1 >> 16) & 0x7F80u) >= 0x5800u)) {
                                sg_q_extreme = true;
                            }
                        }
                    }
                }
            }
        }
        sg_q_extreme = simd_any(sg_q_extreme);
    }


    const int total_tiles  = (P_seq + 63) / 64;
    const uint n_iters     = ((uint(max(0, (total_tiles + 3) / 4)) + uint(max(1, prm.S_K)) - 1u) / uint(max(1, prm.S_K))) * 4u;

    // Fence device-memory zeroing of sp_gt_cnt / sp_eq_cnt / sp_bgt_cnt / sp_beq_cnt across all 4 SGs!
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint iter = 0u; iter < n_iters; ++iter) {
        const uint grp = iter >> 2;
        const uint s_k_u = uint(max(1, prm.S_K));
        if (!kHasVisArr && (int(grp * s_k_u) * 4 * 64 + 1) * prm.ratio - 1 > (before_off + q_end - 1)) break;
        const int chunk = int(rt2_bijective_chunk_id(grp, uint(int(tgid.x)), s_k_u, 0xA5A55A5Au ^ (uint((kHasMultiSeq ? prm.q_tile_off : 0)) * 2654435761u)));
        const int tile  = chunk * 4 + int(iter & 3u);
        if (tile >= total_tiles) continue;
        const int tg_n = tile * 64;
        if (!kHasVisArr && (tg_n + 1) * prm.ratio - 1 > (before_off + q_end - 1)) continue;

            const device uchar* tile_keys = (tg_n < P_seq)
                ? p5_key_ptr(keys, sp, prm.kv_src_idx, slot, tg_n)
                : nullptr;

            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            const int swz4       = (key_local & 3) << 2; // 0-conflict 128B TG bank swizzle (exact 16.000 KiB!)
            if (key_global < P_seq && tile_keys != nullptr) {
                const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
                const ushort sc_pair    = *reinterpret_cast<const device ushort*>(kp + 64 + half_d * 2);
                const float sc0         = p5_e8m0(uchar(sc_pair & 0xFFu));
                const float sc1         = p5_e8m0(uchar(sc_pair >> 8));
                const device uint* p4   = reinterpret_cast<const device uint*>(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = p4[g];
                    const int c0_4 = (half_d * 16 + g * 2 + 0) ^ swz4;
                    const int c1_4 = (half_d * 16 + g * 2 + 1) ^ swz4;
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc0));
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc0));
                }
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = p4[4 + g];
                    const int c0_4 = (half_d * 16 + 8 + g * 2 + 0) ^ swz4;
                    const int c1_4 = (half_d * 16 + 8 + g * 2 + 1) ^ swz4;
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc1));
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc1));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 16; ++g) {
                    const int col4 = (half_d * 16 + g) ^ swz4;
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][col4 * 4]) =
                        vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + (int(sg & 1) * 32);
            uint eq_pack  = 0u; // 4 x 8-bit slots for (tm=0..1, i=0..1)
            uint beq_pack = 0u; // 4 x 2-bit slots for (tm=0..1, i=0..1)
            if (sm < q_end && sn < P_seq && (kHasVisArr || ((sn + 1) * prm.ratio - 1 <= (before_off + min(sm + 31, q_end - 1))))) {
                bool sg_safe_finite = false;
                if constexpr (!DO_BLOCKS) {
                    bool lane_k_ext = false;
                    if (sn + int(lane) < P_seq) {
                        const device uchar* tk_e = p5_key_ptr(keys, sp, prm.kv_src_idx, slot, sn + int(lane));
                        const uint sc32 = (tk_e != nullptr) ? *reinterpret_cast<const device uint*>(tk_e + 64ul) : 0u;
                        lane_k_ext = ((sc32 & 0xFFu) >= 0xB0u) || (((sc32 >> 8) & 0xFFu) >= 0xB0u)
                                  || (((sc32 >> 16) & 0xFFu) >= 0xB0u) || ((sc32 >> 24) >= 0xB0u);
                    }
                    sg_safe_finite = !(sg_q_extreme || simd_any(lane_k_ext));
                }

                #pragma clang loop unroll(disable)
                for (short tm = 0; tm < 2; ++tm) {
                    if (sm + tm * 16 >= q_end) break;
                    const int qr0 = min(sm + tm * 16 + fm,     q_end - 1);
                    const int qr1 = min(sm + tm * 16 + fm + 8, q_end - 1);
                    float acc[16];
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

                    #pragma clang loop unroll(disable)
                    for (int h = 0; h < H; ++h) {
                        auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                        auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                        auto c0 = op.template get_destination_cooperative_tensor<
                            metal::remove_addrspace_t<decltype(ct_a)>,
                            metal::remove_addrspace_t<decltype(ct_b)>, float>();
                        const device bfloat16_t* a0 = q + ulong(qr0) * ulong(H * D) + h * D + fn;
                        const device bfloat16_t* a1 = q + ulong(qr1) * ulong(H * D) + h * D + fn;
                        #pragma clang loop unroll(disable)
                        for (short kk = 0; kk < D; kk += 32) {
                            #pragma clang loop unroll(full)
                            for (short kh = 0; kh < 2; ++kh) {
                                const short kd = kk + kh * 16;
                                const short kb_col = (((fn + kd) >> 2) ^ ((fm & 3) << 2)) << 2;
                                const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a0 + kd);
                                const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(a1 + kd);
                                #pragma clang loop unroll(full)
                                for (short j = 0; j < 4; ++j) {
                                    ct_a[kh * 8 + j]     = va0[j];
                                    ct_a[kh * 8 + 4 + j] = va1[j];
                                }
                                #pragma clang loop unroll(full)
                                for (short tn = 0; tn < 2; ++tn)
                                    for (short i = 0; i < 2; ++i) {
                                        const vec<bfloat16_t, 4> vb = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[(int(sg & 1) * 32) + tn * 16 + fm + i * 8][kb_col]);
                                        #pragma clang loop unroll(full)
                                        for (short j = 0; j < 4; ++j)
                                            ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                                    }
                            }
                            if (kk == 0) op_mul.run(ct_a, ct_b, c0);
                            else         op.run(ct_a, ct_b, c0);
                        }
                        const float w0 = w[ulong(qr0) * ulong(H) + h];
                        const float w1 = w[ulong(qr1) * ulong(H) + h];
                        if constexpr (!DO_BLOCKS) {
                            if (sg_safe_finite) {
                                #pragma clang loop unroll(full)
                                for (short tn = 0; tn < 2; ++tn)
                                    for (short j = 0; j < 4; ++j) {
                                        const short e0 = tn * 8 + j;
                                        const short e1 = tn * 8 + 4 + j;
                                        acc[e0] += float(bfloat16_t(float(bfloat16_t(max(c0[e0], 0.0f))) * w0));
                                        acc[e1] += float(bfloat16_t(float(bfloat16_t(max(c0[e1], 0.0f))) * w1));
                                    }
                            } else {
                                #pragma clang loop unroll(full)
                                for (short tn = 0; tn < 2; ++tn)
                                    for (short j = 0; j < 4; ++j) {
                                        const short e0 = tn * 8 + j;
                                        const short e1 = tn * 8 + 4 + j;
                                        acc[e0] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e0]))) * w0));
                                        acc[e1] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e1]))) * w1));
                                    }
                            }
                        } else {
                            #pragma clang loop unroll(full)
                            for (short tn = 0; tn < 2; ++tn)
                                for (short j = 0; j < 4; ++j) {
                                    const short e0 = tn * 8 + j;
                                    const short e1 = tn * 8 + 4 + j;
                                    acc[e0] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e0]))) * w0));
                                    acc[e1] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(c0[e1]))) * w1));
                                }
                        }
                    }

                    #pragma clang loop unroll(disable)
                    for (short i = 0; i < 2; ++i) {
                        const int s = sm + tm * 16 + fm + i * 8;
                        if (s >= q_end) continue;
                        const int s_loc = s - (kHasMultiSeq ? prm.q_tile_off : 0);
                        const int q_pos = before_off + s;
                        const int vis_s = kHasVisArr
                            ? max(0, min(P_seq, vis_per_req_opt[s]))
                            : ((prm.ratio == 1) ? min(P_seq, q_pos + 1)
                               : ((q_pos >= 0 && prm.ratio > 0) ? min(P_seq, (prm.ratio == 2) ? ((q_pos + 1) >> 1) : ((q_pos + 1) / prm.ratio)) : 0));
                        const uint m = p5_p2_score_emit_row<DO_BLOCKS>(
                            (i == 0) ? float4(acc[0], acc[1], acc[2], acc[3]) : float4(acc[4], acc[5], acc[6], acc[7]),
                            (i == 0) ? float4(acc[8], acc[9], acc[10], acc[11]) : float4(acc[12], acc[13], acc[14], acc[15]),
                            s_loc, sn, vis_s, lane, fn, prm, tgid.x,
                            tau_in, tau_blk_in,
                            gt_ring_k, gt_ring_i, gt_cnt,
                            bgt_ring_k, bgt_ring_i, bgt_cnt, ovf_flag);
                        const uint eq_sh = uint((tm * 2 + i) * 8) & 31u;
                        eq_pack |= ((m & 0xFFu) << eq_sh);
                        if constexpr (DO_BLOCKS) {
                            const uint beq_sh = uint((tm * 2 + i) * 2) & 31u;
                            beq_pack |= (((m >> 8) & 3u) << beq_sh);
                        }
                    }
                }
            }

            // NP-2 (RT1-D3-04): k_bf is DEAD -> union-alias tg.eq to serialize sg=0 < sg=1 & sg=2 < sg=3 ascending!
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kHasMultiSeq) {
                p5_p2_emit_eq_ascending<DO_BLOCKS, true>(
                    eq_pack, beq_pack, (uint(sn) << 1) | ((sn < P_seq) ? 1u : 0u),
                    q_beg, q_end, prm, tgid.x, tid,
                    eq_ring_i, eq_cnt, ovf_flag, beq_ring_i, beq_cnt, tg.eq);
            } else {
                p5_p2_emit_eq_ascending<DO_BLOCKS, false>(
                    eq_pack, beq_pack, (uint(sn) << 1) | ((sn < P_seq) ? 1u : 0u),
                    q_beg, q_end, prm, tgid.x, tid,
                    eq_ring_i, eq_cnt, ovf_flag, beq_ring_i, beq_cnt, tg.eq);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


#undef slot
#undef before_off
#undef P_seq
#undef sm
template [[host_name("p5_prefill_pass2_stream_noblocks")]]
kernel void p5_prefill_pass2_stream_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_prefill_pass2_stream_blocks")]]
kernel void p5_prefill_pass2_stream_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

// ============================================================================
// In-TG Bitonic Sort Helper (ascending int32, leading -1s stay first!)
// Works for power-of-two N <= 2048 (K=512 or K=2048).
// ============================================================================
inline void p5_tg_bitonic_sort_asc(threadgroup int* buf, uint N_pow2, uint tid, uint TPG) {
    for (uint k = 2u; k <= N_pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < N_pow2; i += TPG) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const int a = buf[i];
                    const int b = buf[ixj];
                    const bool asc = ((i & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        buf[i]   = b;
                        buf[ixj] = a;
                    }
                }
            }
            // Full threadgroup_barrier is MANDATORY even when j < 32 (specifically at j == 1 -> next k >= 64
            // where j jumps to k/2 >= 32 across simdgroups; using simdgroup_barrier at j == 1 leaves SGs unsynced
            // on buf[i ^ j], corrupting ~0.8% of rows at B=128/256 K=2048!).
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 1D. PREFILL PASS 3: Exact Split Radix Merge + Chronological Sort (K<=2048)
//     Outputs exact leading -1 + ascending chronological IDs directly!
// ============================================================================
struct alignas(16) P5MergeParams {
    uint32_t S;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t K_val;      // 512 (keys) or 2048 (L20 blocks)
    uint32_t sort_out;   // 1 -> bitonic sort ascending with leading -1
    uint32_t _pad0;
    uint32_t _pad1;
};

kernel void p5_prefill_pass3_merge(
    const device ushort*    gt_ring_k [[buffer(0)]],
    const device int*       gt_ring_i [[buffer(1)]],
    const device int*       eq_ring_i [[buffer(2)]],
    const device uint*      gt_cnt    [[buffer(3)]],
    const device uint*      eq_cnt    [[buffer(4)]],
    constant P5MergeParams& prm       [[buffer(5)]],
    device int*             out_idx   [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    const uint S    = prm.S;
    if (q_id >= S) return;

    const uint S_K    = prm.S_K;
    const uint gt_cap = prm.gt_cap;
    const uint eq_cap = prm.eq_cap;
    const uint K_val  = prm.K_val;
    if (S_K == 0u || S_K > 256u || K_val == 0u || K_val > 2048u) return;

    threadgroup uint        sp_g[256];
    threadgroup uint        sp_g_off[257];
    threadgroup atomic_uint hist[256];
    threadgroup uint        sh[6];
    threadgroup int         out_tg[2048]; // 8.00 KiB: holds K_val <= 2048 for chronological sort
    threadgroup int         tie_buf[512]; // 2.00 KiB: total TG SRAM = 13.0 KiB <= 16 KiB -> 2 TGs/core! (3-pass radix tail <= 256 <= 512!)

    if (tid < S_K) sp_g[tid] = min(gt_cap, gt_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < S_K; ++s) { sp_g_off[s] = acc; acc += sp_g[s]; }
        sp_g_off[S_K] = acc;
        sh[4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = sh[4];

    for (uint i = tid; i < K_val; i += 256u) out_tg[i] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong gt_qbase = ulong(q_id) * ulong(S_K) * ulong(gt_cap);
    const ulong eq_qbase = ulong(q_id) * ulong(S_K) * ulong(eq_cap);

    if (total_gt >= K_val) {
        // Hi-8 histogram
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                atomic_fetch_add_explicit(&hist[uint(rk[i]) >> 8], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { target_hi = uint(b); break; }
                acc += c;
            }
            sh[0] = target_hi;
            sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_bin = sh[0];
        const uint rem_hi = K_val - sh[1];

        // Lo-8 histogram
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { target_lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_bin << 8) | target_lo;
            sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh   = sh[2];
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (K_val - sh[3]);

        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if (v > thresh) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) out_tg[pos] = ri[i];
                } else if (v == thresh && max_ties > 0u) {
                    const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                    if (tp < 512u) tie_buf[tp] = ri[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (max_ties > 0u) {
            const uint n_ties_total = atomic_load_explicit(&hist[1], memory_order_relaxed);
            const uint cur_gt       = atomic_load_explicit(&hist[0], memory_order_relaxed);
            if (n_ties_total <= 512u) {
                if (tid == 0u) {
                    uint cur = cur_gt;
                    for (uint pick = 0u; pick < max_ties && cur < K_val && pick < n_ties_total; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < n_ties_total; ++j) {
                            if (tie_buf[j] < tie_buf[best]) best = j;
                        }
                        const int tmp = tie_buf[pick];
                        tie_buf[pick] = tie_buf[best];
                        tie_buf[best] = tmp;
                        out_tg[cur++] = tie_buf[pick];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Full 32-bit 3-pass 256-bin ascending index radix select (>> 24, >> 16, >> 8; tail <= 256 in tie_buf[2048])!
                // Zero wrap even for indices >= 2^21 (handles up to 2^32 - 1)!
                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            atomic_fetch_add_explicit(&hist[(uint(ri[i]) >> 24) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t3 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= max_ties) { t3 = b; break; }
                        acc += c;
                    }
                    sh[0] = t3;
                    sh[1] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b3   = sh[0];
                const uint rem2 = max_ties - sh[1];

                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v = uint(ri[i]);
                            if ((v >> 24) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t2 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= rem2) { t2 = b; break; }
                        acc += c;
                    }
                    sh[0] = (b3 << 8) | t2;
                    sh[1] = sh[1] + acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint hi16 = sh[0];
                const uint rem1 = max_ties - sh[1];

                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v = uint(ri[i]);
                            if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t1 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= rem1) { t1 = b; break; }
                        acc += c;
                    }
                    sh[2] = (hi16 << 8) | t1;
                    sh[3] = sh[1] + acc;
                    atomic_store_explicit(&hist[0], cur_gt, memory_order_relaxed);
                    atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint idx_hi24   = sh[2];
                const uint need_exact = max_ties - sh[3];
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v    = uint(ri[i]);
                            const uint hi24 = v >> 8;
                            if (hi24 < idx_hi24) {
                                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                                if (pos < K_val) out_tg[pos] = int(v);
                            } else if (hi24 == idx_hi24) {
                                const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                                if (tp < 512u) tie_buf[tp] = int(v);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint nt = min(512u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                    uint cur      = atomic_load_explicit(&hist[0], memory_order_relaxed);
                    for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < nt; ++j) {
                            if (tie_buf[j] < tie_buf[best]) best = j;
                        }
                        const int tmp = tie_buf[pick];
                        tie_buf[pick] = tie_buf[best];
                        tie_buf[best] = tmp;
                        out_tg[cur++] = tie_buf[pick];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint s = 0u; s < S_K; ++s) {
            const uint n      = sp_g[s];
            const uint base_o = sp_g_off[s];
            const device int* ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) out_tg[base_o + i] = ri[i];
        }
        // Prevent WAR race: all 8 SGs must finish reading sp_g[s] before tid < S_K overwrites sp_g with eq_cnt!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint need_ties = K_val - total_gt;
        if (tid < S_K) sp_g[tid] = min(eq_cap, eq_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Full 32-bit 3-pass 256-bin ascending index radix select over eq_ring (>> 24, >> 16, >> 8; tail <= 256 in tie_buf[2048])!
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
            for (uint i = tid; i < n; i += 256u) {
                atomic_fetch_add_explicit(&hist[(uint(ei[i]) >> 24) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, t3 = 256u;
            for (uint b = 0u; b < 256u; ++b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= need_ties) { t3 = b; break; }
                acc += c;
            }
            sh[0] = t3;
            sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b3 = sh[0];

        if (b3 == 256u) {
            // Fewer than need_ties equal elements total (e.g. vis < K_val) -> take all eq elements!
            if (tid == 0u) atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) out_tg[pos] = ei[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint rem2 = need_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if ((v >> 24) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[0] = (b3 << 8) | t2;
                sh[1] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[0];
            const uint rem1 = need_ties - sh[1];

            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1;
                sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24   = sh[2];
            const uint need_exact = need_ties - sh[3];
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v    = uint(ei[i]);
                    const uint hi24 = v >> 8;
                    if (hi24 < idx_hi24) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < K_val) out_tg[pos] = int(v);
                    } else if (hi24 == idx_hi24) {
                        const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                        if (tp < 512u) tie_buf[tp] = int(v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur      = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) {
                        if (tie_buf[j] < tie_buf[best]) best = j;
                    }
                    const int tmp = tie_buf[pick];
                    tie_buf[pick] = tie_buf[best];
                    tie_buf[best] = tmp;
                    out_tg[cur++] = tie_buf[pick];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (prm.sort_out != 0u) {
        uint pow2 = 1u;
        while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) out_tg[i] = 0x7FFFFFFF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_asc(out_tg, pow2, tid, 256u);
    }

    device int* out_row = out_idx + ulong(q_id) * ulong(K_val);
    for (uint i = tid; i < K_val; i += 256u) out_row[i] = out_tg[i];
}

// ============================================================================
// 2A. POST-CANDIDATE LAYERS (L24, L28, L32, L36): Direct [M, 2048] block_idx
//     544 B (136-uint) coalesced bursts per 8-key block, ZERO candidate_rows,
//     ZERO BQ=16 union, 8.50 KiB per-SG union (4 TGs/core), K=32 NAX!
// ============================================================================
kernel void p5_postcand_score_direct_nax(
    const device bfloat16_t*      q           [[buffer(0)]],
    const device uchar*           keys        [[buffer(1)]],
    const device float*           w           [[buffer(2)]],
    const device int*             block_idx   [[buffer(3)]], // [S, n_blks]
    const device int*             starts_opt  [[buffer(4)]], // optional [S] per-row start pos
    const device uint16_t*        slots_opt   [[buffer(5)]], // optional [S] per-row StatePool slot
    constant P5PostCandParams&    prm         [[buffer(6)]],
    device ushort*                scores_u16  [[buffer(7)]], // [S, n_blks * 8]
    constant BatchedV41StatePool* sp          [[buffer(8)]], // used when kPaged
    constant MultiSeqMeta*        ms_meta     [[buffer(9)]], // used when kHasMultiSeq
    uint  tid    [[thread_index_in_threadgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5; // 0..3
    const int s     = int(tgid.y);
    if (s >= prm.S) return;

    const int n_blks = prm.n_blks;
    if (n_blks <= 0) return;

    // 4 blocks/SG x 4 SGs/TG x 8 loops = 128 blocks (1024 keys) per TG when S > 4 -> 2x fewer Q reloads!
    constexpr int BLKS_PER_SG_STEP = 4;
    const int loops_per_tg = (prm.S <= 4) ? 1 : 8;
    const int tg_blk_base = int(tgid.x) * (4 * BLKS_PER_SG_STEP * loops_per_tg);
    if (tg_blk_base >= n_blks) return;

    int q_pos = prm.before + s;
    uint slot = prm.slot_id & 0xFFFFu;
    const bool has_starts_opt = ((prm.slot_id & 0x10000u) != 0u);
    const bool has_slots_opt  = ((prm.slot_id & 0x20000u) != 0u);
    if (kHasMultiSeq) {
        const uint g_s = uint(s) + prm.q_base_off;
        if (g_s >= kMaxPrefillChunk) return;
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        const uint ms_sid = uint(ms_meta->seq_id[g_s]);
        if (ms_sid >= n_seqs) return;
        q_pos = ms_meta->seq_start_pos[ms_sid] + int(ms_meta->tok_in_seq[g_s]);
        slot  = uint(ms_meta->slot_id[ms_sid]);
    }
    if (has_starts_opt) q_pos = starts_opt[s];
    if (has_slots_opt)  slot  = uint(slots_opt[s]);
    const int vis_s = (q_pos >= 0 && prm.ratio > 0) ? min(prm.P, (q_pos + 1) / prm.ratio) : 0;

    const device int*    row_blks = block_idx + ulong(s) * ulong(n_blks);
    device ushort*       sc_out   = scores_u16 + ulong(s) * ulong(n_blks * 8);

    // Per-req s == 0 skip: write -inf (0x007F) for our TG's block slice and exit immediately
    if (vis_s <= 0) {
        const int k_beg = tg_blk_base * 8;
        const int k_end = min(n_blks * 8, k_beg + 4 * BLKS_PER_SG_STEP * loops_per_tg * 8);
        for (int k = k_beg + int(tid); k < k_end; k += 128) sc_out[k] = 0x007Fu;
        return;
    }

    // 4 x (2,176 + 1,536) B = 14,848 B <= 16,384 B: stashes rk1..rk3 in TGMem (frees 12 GPRs -> 0 B AGX3 stack spill!)
    threadgroup struct {
        union {
            uint       raw[32 * 17];
            bfloat16_t bf32[32 * 32];
        } u;
        uint rk_hi[32 * 12];
    } sg_mem[4];

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    const device bfloat16_t* qs  = q + ulong(s) * ulong(32 * 128);
    const device float*      ws  = w + ulong(s) * 32ul;

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    threadgroup uint*       my_raw   = sg_mem[sg].u.raw;
    threadgroup bfloat16_t* my_bf    = sg_mem[sg].u.bf32;
    threadgroup uint*       my_rk_hi = sg_mem[sg].rk_hi;

    for (int lp = 0; lp < loops_per_tg; ++lp) {
        const int blk_tile_base = tg_blk_base + (lp * 4 + int(sg)) * BLKS_PER_SG_STEP;
        if (blk_tile_base >= n_blks) break;

        bool any_valid = false;
        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < 4; ++bi) {
            const int b_slot = blk_tile_base + bi;
            const int blk    = (b_slot < n_blks) ? row_blks[b_slot] : -1;
            threadgroup uint* dst_blk = my_raw + bi * 136; // 8 keys * 17 uint = 544 B
            if (blk >= 0 && blk * 8 < vis_s) {
                const int base_key = blk * 8;
                const device uchar* base_p = p5_key_ptr(keys, sp, prm.kv_src_idx, slot, base_key);
                if (base_p != nullptr) {
                    any_valid = true;
                    if (base_key + 8 <= vis_s) {
                        // Exact 544 B coalesced burst: 4x128B + 32B (100% single-page contiguous!)
                        const device uint* src_u = reinterpret_cast<const device uint*>(base_p);
                        dst_blk[0  + lane] = src_u[0  + lane];
                        dst_blk[32 + lane] = src_u[32 + lane];
                        dst_blk[64 + lane] = src_u[64 + lane];
                        dst_blk[96 + lane] = src_u[96 + lane];
                        if (lane < 8u) dst_blk[128 + lane] = src_u[128 + lane];
                    } else {
                        // Partial 8-key tail
                        for (int r = 0; r < 8; ++r) {
                            if (lane < 17u) {
                                dst_blk[r * 17 + lane] = (base_key + r < vis_s)
                                    ? reinterpret_cast<const device uint*>(base_p + ulong(r) * ulong(kIdxRowBytes))[lane]
                                    : 0u;
                            }
                        }
                    }
                } else {
                    dst_blk[0  + lane] = 0u;
                    dst_blk[32 + lane] = 0u;
                    dst_blk[64 + lane] = 0u;
                    dst_blk[96 + lane] = 0u;
                    if (lane < 8u) dst_blk[128 + lane] = 0u;
                }
            } else {
                dst_blk[0  + lane] = 0u;
                dst_blk[32 + lane] = 0u;
                dst_blk[64 + lane] = 0u;
                dst_blk[96 + lane] = 0u;
                if (lane < 8u) dst_blk[128 + lane] = 0u;
            }
        }

        if (!any_valid) {
            if (fm == 0) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short j = 0; j < 4; ++j) {
                        const int out_k = blk_tile_base * 8 + int(tn) * 16 + int(fn) + int(j);
                        if (out_k < n_blks * 8) sc_out[out_k] = 0x007Fu;
                    }
            }
            continue;
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint sb_u = my_raw[lane * 17u + 16u];
        const uint4 rk0 = uint4(my_raw[lane * 17u + 0u], my_raw[lane * 17u + 1u], my_raw[lane * 17u + 2u], my_raw[lane * 17u + 3u]);
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 12u; ++wi) {
            my_rk_hi[lane * 12u + wi] = my_raw[lane * 17u + 4u + wi];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for (int step = 0; step < 4; ++step) {
            const int kk   = step * 32;
            const float sc = p5_e8m0(uchar((sb_u >> uint(step * 8)) & 0xFFu));
            const uint4 rks = (step == 0)
                ? rk0
                : uint4(my_rk_hi[lane * 12u + uint((step - 1) * 4 + 0)],
                        my_rk_hi[lane * 12u + uint((step - 1) * 4 + 1)],
                        my_rk_hi[lane * 12u + uint((step - 1) * 4 + 2)],
                        my_rk_hi[lane * 12u + uint((step - 1) * 4 + 3)]);
            const uint ws4[4] = {rks.x, rks.y, rks.z, rks.w};
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = ws4[g];
                *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8)]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc));
                *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8 + 4)]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short kh = 0; kh < 2; ++kh) {
                const short kd = kk + kh * 16;
                const short ko = kh * 16;
                const vec<bfloat16_t, 4> vb00 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(0  + fm) * 32 + fn + ko]);
                const vec<bfloat16_t, 4> vb01 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(8  + fm) * 32 + fn + ko]);
                const vec<bfloat16_t, 4> vb10 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(16 + fm) * 32 + fn + ko]);
                const vec<bfloat16_t, 4> vb11 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(24 + fm) * 32 + fn + ko]);
                const vec<bfloat16_t, 4> va00 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + fm * 128 + fn + kd);
                const vec<bfloat16_t, 4> va01 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (fm + 8) * 128 + fn + kd);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[kh * 16 + 0  + j] = vb00[j];
                    ct_b[kh * 16 + 4  + j] = vb01[j];
                    ct_b[kh * 16 + 8  + j] = vb10[j];
                    ct_b[kh * 16 + 12 + j] = vb11[j];
                    ct_a[kh * 8 + j]       = va00[j];
                    ct_a[kh * 8 + 4 + j]   = va01[j];
                }
            }
            if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
            #pragma clang loop unroll(full)
            for (short kh = 0; kh < 2; ++kh) {
                const short kd = kk + kh * 16;
                const vec<bfloat16_t, 4> va10 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (16 + fm) * 128 + fn + kd);
                const vec<bfloat16_t, 4> va11 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (24 + fm) * 128 + fn + kd);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_a[kh * 8 + j]     = va10[j];
                    ct_a[kh * 8 + 4 + j] = va11[j];
                }
            }
            if (step == 0) op_mul.run(ct_a, ct_b, c1); else op.run(ct_a, ct_b, c1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float w0  = ws[fm];
        const float w8  = ws[fm + 8];
        const float w16 = ws[fm + 16];
        const float w24 = ws[fm + 24];

        // Exact _INDEX_NAX head-sum order: (t0 + t16) + (t8 + t24), written directly without sum_k[2][4]
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e0 = tn * 8 + 0 * 4 + j;
                const short e1 = tn * 8 + 1 * 4 + j;
                float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                float acc_v = a0 + a1;
                acc_v += simd_shuffle_xor(acc_v, 2u);
                acc_v += simd_shuffle_xor(acc_v, 4u);
                acc_v += simd_shuffle_xor(acc_v, 16u);
                if (fm == 0) {
                    const int loc_k = int(tn) * 16 + int(fn) + int(j);
                    const int out_k = blk_tile_base * 8 + loc_k;
                    if (out_k < n_blks * 8) {
                        const int blk = row_blks[blk_tile_base + (loc_k >> 3)];
                        const int pos = blk * 8 + (loc_k & 7);
                        const bool valid = (blk >= 0) && (pos < vis_s);
                        sc_out[out_k] = valid ? bf16_ordered_exact(bfloat16_t(acc_v)) : 0x007Fu;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2B. POST-CANDIDATE RADIX SELECT: _index_select_rows_bf16_512
//     512-thread 2-pass 256-bin register-cached select over n <= 16,384 keys,
//     reading block_idx[row, idx >> 3] directly (ZERO candidate_rows!).
// ============================================================================
struct alignas(16) P5Select512Params {
    uint32_t S;
    uint32_t n_blks;  // <= 2048 -> n = n_blks * 8 <= 16384
    uint32_t K_val;   // 512
    uint32_t _pad;
};

kernel void p5_index_select_rows_bf16_512(
    const device ushort*       scores_u16 [[buffer(0)]], // [S, n_blks * 8]
    const device int*          block_idx  [[buffer(1)]], // [S, n_blks]
    constant P5Select512Params& prm       [[buffer(2)]],
    device int*                out_idx    [[buffer(3)]], // [S, K_val]
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint TPG  = 512u;
    constexpr uint BINS = 256u;
    const uint row = tgid.x;
    if (row >= prm.S || prm.n_blks > kCandTopKBlocks) return;

    const uint n = prm.n_blks * 8u;
    const uint K = prm.K_val;
    const uint k = min(K, n);
    device int* out = out_idx + ulong(row) * ulong(K);
    if (k == 0u) {
        for (uint i = tid; i < K; i += TPG) out[i] = -1;
        return;
    }

    const device ushort* s        = scores_u16 + ulong(row) * ulong(n);
    const uint blk_row            = (prm._pad > 0u) ? (row / prm._pad) : row;
    const device int*    row_blks = block_idx  + ulong(blk_row) * ulong(prm.n_blks);

    threadgroup atomic_uint hist[BINS];
    threadgroup uint part[16];
    threadgroup uint found_bin, found_above;
    constexpr ushort kinf16 = 0x007Fu;

    const uint first = uint((ulong(n) * tid) / TPG);
    const uint last  = uint((ulong(n) * (tid + 1u)) / TPG);
    const uint cnt   = last - first;

    ushort reg_keys[32];
    for (uint j = 0u; j < cnt; ++j) reg_keys[j] = s[first + j];

    uint prefix = 0u, above = 0u;
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
        const uint shift = (p == 0u) ? 8u : 0u;
        if (tid < BINS) atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = uint(reg_keys[j]);
            if (p == 0u || (key >> 8) == prefix) {
                atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bin_id = 0u, local = 0u, incl = 0u;
        if (tid < BINS) {
            bin_id = 255u - tid;
            local  = atomic_load_explicit(hist + bin_id, memory_order_relaxed);
            incl   = simd_prefix_inclusive_sum(local);
            if (lane == 31u) part[sg] = incl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BINS) {
            uint before = incl - local;
            for (uint q = 0u; q < sg; ++q) before += part[q];
            const uint want = k - above;
            if (before < want && before + local >= want) {
                found_bin   = bin_id;
                found_above = before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ushort thresh = ushort(prefix);
    const uint ties = (thresh == kinf16) ? 0u : (k - above);
    const uint lead = (K - k) + ((thresh == kinf16) ? (k - above) : 0u);

    uint ng = 0u, ne = 0u;
    for (uint j = 0u; j < cnt; ++j) {
        ng += (reg_keys[j] > thresh);
        ne += (reg_keys[j] == thresh);
    }
    const uint ig = simd_prefix_inclusive_sum(ng);
    const uint ie = simd_prefix_inclusive_sum(ne);
    threadgroup uint pg[16], pe[16];
    if (lane == 31u) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, eb = ie - ne;
    for (uint q = 0u; q < sg; ++q) { gb += pg[q]; eb += pe[q]; }

    for (uint i = tid; i < lead; i += TPG) out[i] = -1;
    uint o = lead + gb + min(eb, ties);
    uint r = eb;
    for (uint j = 0u; j < cnt; ++j) {
        const ushort key = reg_keys[j];
        const bool take  = (key > thresh) || (key == thresh && r < ties);
        r += (key == thresh);
        if (take) {
            const uint pos = first + j;
            out[o++] = row_blks[pos >> 3] * 8 + int(pos & 7u);
        }
    }
}

// ============================================================================
// 3A. DECODE COALESCED NAX SCORER (B=1..256, ctx=0..1M+)
//     - DEC_K32=true  (B=1..15): 8.50 KiB per-SG union (4 TGs/core!), K=32 NAX
//     - DEC_K32=false (B>=16):   12.50 KiB per-SG union, K=16 NAX (zero rk[16] spill)
//     - 17-uint coalesced bursts + fused Pass-1 split hi-8 histogram in TG union
//     - Per-req s == 0 skip, vis < K unpadded, partial 8-key tail, force_latest=0xFF80
// ============================================================================
// Exact per-SG union structs (DEV-18: exact 8,704 B = 8.50 KiB for DEC_K32, 12,800 B = 12.50 KiB for DEC_K16)
template <bool DEC_K32>
struct P5DecodeSgMem;

template <>
struct P5DecodeSgMem<true> {
    union {
        uint       raw[32 * 17];
        bfloat16_t bf32[32 * 32];
    } u;
};
static_assert(sizeof(P5DecodeSgMem<true>) == 2176, "P5DecodeSgMem<true> must be 2,176 B (4x = 8,704 B = 8.50 KiB)");

template <>
struct P5DecodeSgMem<false> {
    union {
        uint       raw[32 * 17];
        bfloat16_t bf32[32 * 32];
    } u;
    bfloat16_t bf16[32 * 16];
};
static_assert(sizeof(P5DecodeSgMem<false>) == 3200, "P5DecodeSgMem<false> must be 3,200 B (4x = 12,800 B = 12.50 KiB)");

template <bool DEC_K32>
kernel void p5_decode_coalesced_nax_impl(
    const device bfloat16_t*      q           [[buffer(0)]],
    const device uchar*           keys        [[buffer(1)]], // linear keys (single or [B, P_stride, 68])
    const device float*           w           [[buffer(2)]],
    const device int*             vis_per_req [[buffer(3)]], // [B] visible compressed keys per req (0 -> skip!)
    const device uint16_t*        slots_opt   [[buffer(4)]], // [B] StatePool slots (used when kPaged)
    constant P5DecodeParams&      prm         [[buffer(5)]],
    device ushort*                scores_u16  [[buffer(6)]], // [B, P_stride]
    device ushort*                bmax_u16    [[buffer(7)]], // [B, (P_stride+7)/8] (used when kDoBlocks)
    device uint*                  split_hist  [[buffer(8)]], // [B, S_K, 256] (used when kFuseHist)
    device uint*                  split_bhist [[buffer(9)]], // [B, S_K, 256] (used when kFuseHist && kDoBlocks)
    constant BatchedV41StatePool* sp          [[buffer(10)]],// used when kPaged
    uint  tid     [[thread_index_in_threadgroup]],
    uint3 tgid    [[threadgroup_position_in_grid]],
    uint3 n_tg    [[threadgroups_per_grid]]
) {
    const uint lane     = tid & 31u;
    const uint sg       = tid >> 5; // 0..3
    const uint split_id = tgid.x;
    const uint b        = tgid.y;
    const uint S_K      = n_tg.x;
    if (int(b) >= prm.B) return;

    const int P_stride = prm.P_stride;
    const uint b_glob  = prm.q_base_off + b;
    const int visible  = min(vis_per_req[b_glob], P_stride);

    // Per-request s == 0 skip!
    if (visible <= 0) {
        if (kFuseHist) {
            const ulong sh_off = (ulong(b) * ulong(S_K) + ulong(split_id)) * 256ul;
            for (uint i = tid; i < 256u; i += 128u) {
                split_hist[sh_off + i] = 0u;
                if (kDoBlocks) split_bhist[sh_off + i] = 0u;
            }
        }
        return;
    }

    // Per-SG union:
    //   DEC_K32=true  -> EXACT 4 x 2,176 B = 8,704 B (8.50 KiB -> 4 TGs/core @ B=1!)
    //   DEC_K32=false -> EXACT 4 x 3,200 B = 12,800 B (12.50 KiB @ B>=16!)
    //   hist[8][256]  -> 8,192 B <= 8,704 B (8x contention reduction with ZERO extra TG bytes!)
    threadgroup union {
        P5DecodeSgMem<DEC_K32> sg_mem[4];
        atomic_uint hist[8][256];
    } tg;
    static_assert(sizeof(tg) == (DEC_K32 ? 8704u : 12800u), "Decode TG union size mismatch");

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    const device bfloat16_t* qb_in = q + ulong(b_glob) * (32ul * 128ul);
    const device float*      wb    = w + ulong(b_glob) * 32ul;

    constexpr int DK = DEC_K32 ? 32 : 16;
    constexpr auto desc = matmul2d_descriptor(
        16, 32, DK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int n_tiles         = (visible + 31) / 32;
    const int tiles_per_split = (n_tiles + int(S_K) - 1) / int(S_K);
    const int t_beg           = int(split_id) * tiles_per_split;
    const int t_end           = min(n_tiles, t_beg + tiles_per_split);
    const int latest_blk      = (visible - 1) >> 3;
    const int bmax_stride     = (P_stride + 7) >> 3;

    const device uchar* req_keys = (!kPaged && prm.shared_kv == 0u)
        ? (keys + ulong(b_glob) * ulong(P_stride) * ulong(kIdxRowBytes))
        : keys;
    const bool has_slots_opt = ((prm._pad0 & 1u) != 0u);
    const uint slot = (kPaged && has_slots_opt) ? uint(slots_opt[b_glob]) : b_glob;

    device ushort* sc_out = scores_u16 + ulong(b) * ulong(P_stride);
    device ushort* bm_out = kDoBlocks ? (bmax_u16 + ulong(b) * ulong(bmax_stride)) : nullptr;

    threadgroup uint*       my_raw = tg.sg_mem[sg].u.raw;
    threadgroup bfloat16_t* my_bf  = nullptr;
    if constexpr (DEC_K32) {
        my_bf = tg.sg_mem[sg].u.bf32;
    } else {
        my_bf = tg.sg_mem[sg].bf16;
    }

    for (int tile = t_beg + int(sg); tile < t_end; tile += 4) {
        const int pos_base = tile * 32;

        // 1. 100% COALESCED 17-uint burst load (17 exact 128 B cache lines; 1 page lookup!)
        const device uchar* tile_base_p = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, pos_base);
        if (tile_base_p == nullptr) {
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 17u; ++wi) my_raw[wi * 32u + lane] = 0u;
        } else if (pos_base + 32 <= visible) {
            const device uint* base_u = reinterpret_cast<const device uint*>(tile_base_p);
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 17u; ++wi) my_raw[wi * 32u + lane] = base_u[wi * 32u + lane];
        } else {
            for (int r = 0; r < 32; ++r) {
                const int rr = pos_base + r;
                if (lane < 17u) {
                    my_raw[r * 17 + lane] = (rr < visible)
                        ? reinterpret_cast<const device uint*>(tile_base_p + ulong(r) * ulong(kIdxRowBytes))[lane]
                        : 0u;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint sb_u = my_raw[lane * 17u + 16u];

        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }

        if constexpr (DEC_K32) {
            const uint4 rk0 = uint4(my_raw[lane * 17u + 0u],  my_raw[lane * 17u + 1u],  my_raw[lane * 17u + 2u],  my_raw[lane * 17u + 3u]);
            const uint4 rk1 = uint4(my_raw[lane * 17u + 4u],  my_raw[lane * 17u + 5u],  my_raw[lane * 17u + 6u],  my_raw[lane * 17u + 7u]);
            const uint4 rk2 = uint4(my_raw[lane * 17u + 8u],  my_raw[lane * 17u + 9u],  my_raw[lane * 17u + 10u], my_raw[lane * 17u + 11u]);
            const uint4 rk3 = uint4(my_raw[lane * 17u + 12u], my_raw[lane * 17u + 13u], my_raw[lane * 17u + 14u], my_raw[lane * 17u + 15u]);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(disable)
            for (int step = 0; step < 4; ++step) {
                const int kk   = step * 32;
                const float sc = p5_e8m0(uchar((sb_u >> uint(step * 8)) & 0xFFu));
                const uint4 rks = (step == 0) ? rk0 : ((step == 1) ? rk1 : ((step == 2) ? rk2 : rk3));
                const uint ws4[4] = {rks.x, rks.y, rks.z, rks.w};
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = ws4[g];
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc));
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8 + 4)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const short ko = kh * 16;
                    const vec<bfloat16_t, 4> vb00 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(0  + fm) * 32 + fn + ko]);
                    const vec<bfloat16_t, 4> vb01 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(8  + fm) * 32 + fn + ko]);
                    const vec<bfloat16_t, 4> vb10 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(16 + fm) * 32 + fn + ko]);
                    const vec<bfloat16_t, 4> vb11 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&my_bf[(24 + fm) * 32 + fn + ko]);
                    const vec<bfloat16_t, 4> va00 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb_in + fm * 128 + fn + kd);
                    const vec<bfloat16_t, 4> va01 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb_in + (fm + 8) * 128 + fn + kd);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 16 + 0  + j] = vb00[j];
                        ct_b[kh * 16 + 4  + j] = vb01[j];
                        ct_b[kh * 16 + 8  + j] = vb10[j];
                        ct_b[kh * 16 + 12 + j] = vb11[j];
                        ct_a[kh * 8 + j]       = va00[j];
                        ct_a[kh * 8 + 4 + j]   = va01[j];
                    }
                }
                op.run(ct_a, ct_b, c0);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const vec<bfloat16_t, 4> va10 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb_in + (16 + fm) * 128 + fn + kd);
                    const vec<bfloat16_t, 4> va11 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb_in + (24 + fm) * 128 + fn + kd);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_a[kh * 8 + j]     = va10[j];
                        ct_a[kh * 8 + 4 + j] = va11[j];
                    }
                }
                op.run(ct_a, ct_b, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            const threadgroup ushort* my_p2 = reinterpret_cast<const threadgroup ushort*>(&my_raw[lane * 17u]);
            #pragma clang loop unroll(disable)
            for (int step = 0; step < 8; ++step) {
                const int kk     = step * 16;
                const float sc   = p5_e8m0(uchar((sb_u >> uint((step >> 1) * 8)) & 0xFFu));
                const int p2_off = step * 4;
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 16u + uint(g * 4)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(my_p2[p2_off + g], sc));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[0  + j] = my_bf[(0  + fm) * 16 + fn + j];
                    ct_b[4  + j] = my_bf[(8  + fm) * 16 + fn + j];
                    ct_b[8  + j] = my_bf[(16 + fm) * 16 + fn + j];
                    ct_b[12 + j] = my_bf[(24 + fm) * 16 + fn + j];
                    ct_a[j]      = qb_in[fm * 128 + fn + kk + j];
                    ct_a[4 + j]  = qb_in[(fm + 8) * 128 + fn + kk + j];
                }
                op.run(ct_a, ct_b, c0);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_a[j]     = qb_in[(16 + fm) * 128 + fn + kk + j];
                    ct_a[4 + j] = qb_in[(24 + fm) * 128 + fn + kk + j];
                }
                op.run(ct_a, ct_b, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const float w0  = wb[fm];
        const float w8  = wb[fm + 8];
        const float w16 = wb[fm + 16];
        const float w24 = wb[fm + 24];

        // Exact _INDEX_NAX head-sum order: (t0 + t16) + (t8 + t24)
        float sum_k[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e0 = tn * 8 + 0 * 4 + j;
                const short e1 = tn * 8 + 1 * 4 + j;
                float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                float acc_v = a0 + a1;
                acc_v += simd_shuffle_xor(acc_v, 2u);
                acc_v += simd_shuffle_xor(acc_v, 4u);
                acc_v += simd_shuffle_xor(acc_v, 16u);
                sum_k[tn][j] = acc_v;
            }

        if (fm == 0) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int pos = pos_base + int(tn) * 16 + int(fn) + int(j);
                    const bfloat16_t bf = (pos < visible) ? bfloat16_t(sum_k[tn][j]) : bfloat16_t(-INFINITY);
                    const ushort k16    = bf16_ordered_exact(bf);
                    if (pos < visible) sc_out[pos] = k16;
                    if (kDoBlocks) bmax4 = max(bmax4, k16);
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                    if ((fn & 4) == 0) {
                        const int blk = (pos_base + int(tn) * 16 + int(fn)) >> 3;
                        if (blk <= latest_blk) {
                            bm_out[blk] = (prm.force_latest && blk == latest_blk) ? 0xFF80u : bmax8;
                        }
                    }
                }
            }
        }
    }

    // Fused Pass-1 Split Hi-8 Histogram in TG union (8-sharded + ushort4 vectorized, exact 8.50 KiB!)
    if (kFuseHist) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint i = tid; i < 2048u; i += 128u) {
            atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint shard  = tid & 7u;
        const int p_beg   = min(visible, t_beg * 32);
        const int p_end   = min(visible, t_end * 32);
        const int p_vec_e = p_beg + ((p_end - p_beg) & ~3);
        for (int p = p_beg + int(tid) * 4; p < p_vec_e; p += 512) {
            const ushort4 v = *reinterpret_cast<const device ushort4*>(sc_out + p);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.x) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.y) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.z) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.w) >> 8], 1u, memory_order_relaxed);
        }
        for (int p = p_vec_e + int(tid); p < p_end; p += 128) {
            atomic_fetch_add_explicit(&tg.hist[shard][uint(sc_out[p]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong sh_off = (ulong(b) * ulong(S_K) + ulong(split_id)) * 256ul;
        for (uint i = tid; i < 256u; i += 128u) {
            uint sum_h = 0u;
            #pragma clang loop unroll(full)
            for (uint si = 0u; si < 8u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
            split_hist[sh_off + i] = sum_h;
        }

        if (kDoBlocks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 2048u; i += 128u) {
                atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int n_vis_blks = (visible + 7) >> 3;
            const int b_beg = min(n_vis_blks, t_beg * 4);
            const int b_end = min(n_vis_blks, t_end * 4);
            const int b_vec_e = b_beg + ((b_end - b_beg) & ~3);
            for (int blk = b_beg + int(tid) * 4; blk < b_vec_e; blk += 512) {
                const ushort4 bv = *reinterpret_cast<const device ushort4*>(bm_out + blk);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.x) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.y) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.z) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.w) >> 8], 1u, memory_order_relaxed);
            }
            for (int blk = b_vec_e + int(tid); blk < b_end; blk += 128) {
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bm_out[blk]) >> 8], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 256u; i += 128u) {
                uint sum_h = 0u;
                #pragma clang loop unroll(full)
                for (uint si = 0u; si < 8u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                split_bhist[sh_off + i] = sum_h;
            }
        }
    }
}

template [[host_name("p5_decode_coalesced_nax_k32")]]
kernel void p5_decode_coalesced_nax_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device int*, const device uint16_t*, constant P5DecodeParams&,
    device ushort*, device ushort*, device uint*, device uint*,
    constant BatchedV41StatePool*, uint, uint3, uint3);

template [[host_name("p5_decode_coalesced_nax_k16")]]
kernel void p5_decode_coalesced_nax_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device int*, const device uint16_t*, constant P5DecodeParams&,
    device ushort*, device ushort*, device uint*, device uint*,
    constant BatchedV41StatePool*, uint, uint3, uint3);

// ============================================================================
// 3B. DECODE 80-TG DETERMINISTIC TIE-PREFIX RADIX MERGE (Launch 1: M1)
// ============================================================================
struct alignas(16) P5DecMergeParams {
    uint32_t B;
    uint32_t stride;     // P_stride for keys, or (P_stride+7)/8 for blocks
    uint32_t S_K;
    uint32_t K_val;      // 512 (keys) or 2048 (blocks)
    uint32_t is_block;   // 0 -> N = vis_per_req[b_glob], 1 -> N = (vis_per_req[b_glob] + 7) >> 3
    uint32_t q_base_off; // Global query/batch offset for chunked decode/verify (<=128 MiB scores_u16)
    uint32_t _pad1;
    uint32_t _pad2;
};

kernel void p5_decode_multitg_m1(
    const device ushort*       scores_u16  [[buffer(0)]],
    const device uint*         split_hist  [[buffer(1)]],
    const device int*          vis_per_req [[buffer(2)]],
    constant P5DecMergeParams& prm         [[buffer(3)]],
    device uint*               lo_hists    [[buffer(4)]], // [B, n_tgs, 256]
    device uint*               meta_out    [[buffer(5)]], // [B, 4]: hi_bin, above_hi, out_cur=0, k_eff
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]]
) {
    const uint tg_id = tgid.x;
    const uint n_tgs = n_tg.x;
    const uint b     = tgid.y;
    if (b >= prm.B) return;

    const int vis_raw = vis_per_req[prm.q_base_off + b];
    const uint N_raw = (vis_raw <= 0)
        ? 0u
        : (prm.is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint N     = min(N_raw, prm.stride);
    const uint k_eff = min(prm.K_val, N);

    if (k_eff == 0u) {
        if (tid < 256u) lo_hists[(ulong(b) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] = 0u;
        if (tg_id == 0u && tid == 0u) {
            meta_out[b * 4u + 0u] = 0u;
            meta_out[b * 4u + 1u] = 0u;
            meta_out[b * 4u + 2u] = 0u;
            meta_out[b * 4u + 3u] = 0u;
        }
        return;
    }

    const device ushort* sc_in = scores_u16 + ulong(b) * ulong(prm.stride);
    const device uint*   sh_in = split_hist + ulong(b) * ulong(prm.S_K) * 256ul;

    threadgroup atomic_uint hist[256];
    threadgroup uint sh[4];

    if (tid < 256u) {
        uint s_tot = 0u;
        for (uint s = 0u; s < prm.S_K; ++s) s_tot += sh_in[s * 256u + tid];
        atomic_store_explicit(&hist[tid], s_tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= k_eff) { t_hi = uint(bin); break; }
            acc += c;
        }
        sh[0] = t_hi;
        sh[1] = acc;
        if (tg_id == 0u) {
            meta_out[b * 4u + 0u] = t_hi;
            meta_out[b * 4u + 1u] = acc;
            meta_out[b * 4u + 2u] = 0u;
            meta_out[b * 4u + 3u] = k_eff;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk  = (N + n_tgs - 1u) / n_tgs;
    const uint c0     = min(N, tg_id * chunk);
    const uint c1     = min(N, c0 + chunk);
    const uint c0_v   = min(c1, (c0 + 3u) & ~3u);
    const uint c1_v   = max(c0_v, c1 & ~3u);
    for (uint i = c0 + tid; i < c0_v; i += 256u) {
        const uint v = uint(sc_in[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    for (uint i = c0_v + tid * 4u; i < c1_v; i += 1024u) {
        const ushort4 qv = *reinterpret_cast<const device ushort4*>(sc_in + i);
        if ((uint(qv.x) >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[uint(qv.x) & 255u], 1u, memory_order_relaxed);
        if ((uint(qv.y) >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[uint(qv.y) & 255u], 1u, memory_order_relaxed);
        if ((uint(qv.z) >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[uint(qv.z) & 255u], 1u, memory_order_relaxed);
        if ((uint(qv.w) >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[uint(qv.w) & 255u], 1u, memory_order_relaxed);
    }
    for (uint i = c1_v + tid; i < c1; i += 256u) {
        const uint v = uint(sc_in[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        lo_hists[(ulong(b) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] =
            atomic_load_explicit(&hist[tid], memory_order_relaxed);
    }
}

// ============================================================================
// 3C. DECODE 80-TG DETERMINISTIC TIE-PREFIX RADIX MERGE (Launch 2: M2)
//     100% bit-exact deterministic tie-breaking (smallest index wins!)
// ============================================================================
kernel void p5_decode_multitg_m2(
    const device ushort*       scores_u16  [[buffer(0)]],
    const device uint*         lo_hists    [[buffer(1)]],
    device uint*               meta_rw     [[buffer(2)]], // [B, 4]: meta_rw[b*4+2] is atomic out_cur
    const device int*          vis_per_req [[buffer(3)]],
    constant P5DecMergeParams& prm         [[buffer(4)]],
    device int*                out_idx     [[buffer(5)]], // [B, K_val]
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]]
) {
    const uint tg_id = tgid.x;
    const uint n_tgs = n_tg.x;
    const uint b     = tgid.y;
    if (b >= prm.B) return;

    const uint K_val = prm.K_val;
    const int vis_raw = vis_per_req[prm.q_base_off + b];
    const uint N_raw = (vis_raw <= 0)
        ? 0u
        : (prm.is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint N     = min(N_raw, prm.stride);
    const uint k_eff = min(K_val, N);
    if (k_eff == 0u) return;

    const device ushort* sc_in = scores_u16 + ulong(b) * ulong(prm.stride);
    const device uint*   lh_in = lo_hists   + ulong(b) * ulong(n_tgs) * 256ul;
    device int*          out_row   = out_idx + ulong(prm.q_base_off + b) * ulong(K_val);
    device atomic_uint*  g_out_cur = reinterpret_cast<device atomic_uint*>(meta_rw + b * 4u + 2u);

    threadgroup uint lo_tot[256];
    threadgroup uint sh[6];
    if (tid < 256u) {
        uint s = 0u;
        for (uint t = 0u; t < n_tgs; ++t) s += lh_in[t * 256u + tid];
        lo_tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint hi_bin   = meta_rw[b * 4u + 0u];
        const uint above_hi = meta_rw[b * 4u + 1u];
        const uint rem      = k_eff - above_hi;
        uint acc = 0u, t_lo = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = lo_tot[bin];
            if (acc + c >= rem) { t_lo = uint(bin); break; }
            acc += c;
        }
        const uint thresh   = (hi_bin << 8) | t_lo;
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (k_eff - (above_hi + acc));
        uint tie_prefix = 0u;
        for (uint t = 0u; t < tg_id; ++t) tie_prefix += lh_in[t * 256u + t_lo];
        const uint my_ties   = lh_in[tg_id * 256u + t_lo];
        const uint take_ties = (tie_prefix < max_ties) ? min(my_ties, max_ties - tie_prefix) : 0u;
        sh[0] = thresh;
        sh[1] = take_ties;
        sh[2] = my_ties;
        sh[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh    = sh[0];
    const uint take_ties = sh[1];
    const uint my_ties   = sh[2];

    const uint chunk = (N + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N, tg_id * chunk);
    const uint c1    = min(N, c0 + chunk);

    if (take_ties == 0u || take_ties == my_ties) {
        const uint th_eff = (take_ties > 0u) ? thresh : (thresh + 1u);
        const uint c0_v   = min(c1, (c0 + 3u) & ~3u);
        const uint c1_v   = max(c0_v, c1 & ~3u);
        for (uint i = c0 + tid; i < c0_v; i += 256u) {
            if (uint(sc_in[i]) >= th_eff) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(i);
            }
        }
        for (uint i = c0_v + tid * 4u; i < c1_v; i += 1024u) {
            const ushort4 qv = *reinterpret_cast<const device ushort4*>(sc_in + i);
            const bool m0 = uint(qv.x) >= th_eff;
            const bool m1 = uint(qv.y) >= th_eff;
            const bool m2 = uint(qv.z) >= th_eff;
            const bool m3 = uint(qv.w) >= th_eff;
            if (m0 || m1 || m2 || m3) {
                if (m0) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) out_row[p] = int(i); }
                if (m1) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) out_row[p] = int(i + 1u); }
                if (m2) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) out_row[p] = int(i + 2u); }
                if (m3) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) out_row[p] = int(i + 3u); }
            }
        }
        for (uint i = c1_v + tid; i < c1; i += 256u) {
            if (uint(sc_in[i]) >= th_eff) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(i);
            }
        }
    } else {
        // At most ONE boundary TG globally: strictly ascending 256-wide simd prefix scan!
        threadgroup uint sg_cnt[8];
        const uint lane = tid & 31u;
        const uint sg   = tid >> 5;
        for (uint base = c0; base < c1; base += 256u) {
            const uint idx = base + tid;
            const uint v   = (idx < c1) ? uint(sc_in[idx]) : 0u;
            if (idx < c1 && v > thresh) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(idx);
            }
            const uint is_eq = (idx < c1 && v == thresh) ? 1u : 0u;
            const uint lp    = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_cnt[sg] = lp + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint run = sh[3];
                for (uint s = 0u; s < 8u; ++s) {
                    const uint c = sg_cnt[s];
                    sg_cnt[s] = run;
                    run += c;
                }
                sh[3] = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_eq != 0u) {
                const uint rank = sg_cnt[sg] + lp;
                if (rank < take_ties) {
                    const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                    if (pos < K_val) out_row[pos] = int(idx);
                }
            }
            if (sh[3] >= take_ties) {
                for (uint i = base + 256u + tid; i < c1; i += 256u) {
                    if (uint(sc_in[i]) > thresh) {
                        const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                        if (pos < K_val) out_row[pos] = int(i);
                    }
                }
                break;
            }
            // DEV-09: Mandatory loop-end barrier prevents fast SG from overwriting sg_cnt[] before slow SG reads!
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3D. CHRONOLOGICAL SORT & LEADING -1 PAD (B TGs, 256 threads, K <= 2048)
// ============================================================================
kernel void p5_sort_chronological(
    device int*                out_idx [[buffer(0)]], // [B, K_val]
    const device uint*         meta_rw [[buffer(1)]], // [B, 4]: meta_rw[b*4+2] = valid written count
    constant P5DecMergeParams& prm     [[buffer(2)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint b = tgid.x;
    if (b >= prm.B) return;
    const uint K_val = prm.K_val;
    const uint cur   = min(K_val, meta_rw[b * 4u + 2u]);
    device int* row  = out_idx + ulong(prm.q_base_off + b) * ulong(K_val);

    threadgroup int buf[2048];
    uint pow2 = 1u;
    while (pow2 < K_val) pow2 <<= 1;

    for (uint i = tid; i < K_val; i += 256u) {
        buf[i] = (i < cur) ? row[i] : -1;
    }
    for (uint i = K_val + tid; i < pow2; i += 256u) buf[i] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    p5_tg_bitonic_sort_asc(buf, pow2, tid, 256u);
    for (uint i = tid; i < K_val; i += 256u) row[i] = buf[i];
}

// ============================================================================
// 3C-SC / 3D-SC: SCORE-EMITTING M2 + CHRONOLOGICAL SORT (B < 8 Verify / prod_p5)
//   Emits topk_sc_u16[q_glob, 512] / blocks_sc_u16[q_glob, 2048] alongside out_idx
//   so v41_p1_verify_merge_staged_idx eliminates 512-key serial re-score on ALL 8L!
// ============================================================================
kernel void p5_decode_multitg_m2_sc(
    const device ushort*       scores_u16  [[buffer(0)]],
    const device uint*         lo_hists    [[buffer(1)]],
    device uint*               meta_rw     [[buffer(2)]],
    const device int*          vis_per_req [[buffer(3)]],
    constant P5DecMergeParams& prm         [[buffer(4)]],
    device int*                out_idx     [[buffer(5)]],
    device ushort*             out_sc      [[buffer(6)]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]]
) {
    const uint tg_id = tgid.x;
    const uint n_tgs = n_tg.x;
    const uint b     = tgid.y;
    if (b >= prm.B) return;

    const uint K_val  = prm.K_val;
    const int vis_raw = vis_per_req[prm.q_base_off + b];
    const uint N_raw  = (vis_raw <= 0)
        ? 0u
        : (prm.is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint N      = min(N_raw, prm.stride);
    const uint k_eff  = min(K_val, N);
    if (k_eff == 0u) return;

    const device ushort* sc_in     = scores_u16 + ulong(b) * ulong(prm.stride);
    const device uint*   lh_in     = lo_hists   + ulong(b) * ulong(n_tgs) * 256ul;
    const ulong          out_off   = ulong(prm.q_base_off + b) * ulong(K_val);
    device int*          out_row   = out_idx + out_off;
    device ushort*       out_sc_r  = out_sc  + out_off;
    device atomic_uint*  g_out_cur = reinterpret_cast<device atomic_uint*>(meta_rw + b * 4u + 2u);

    threadgroup uint lo_tot[256];
    threadgroup uint sh[6];
    if (tid < 256u) {
        uint s = 0u;
        for (uint t = 0u; t < n_tgs; ++t) s += lh_in[t * 256u + tid];
        lo_tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint hi_bin   = meta_rw[b * 4u + 0u];
        const uint above_hi = meta_rw[b * 4u + 1u];
        const uint rem      = k_eff - above_hi;
        uint acc = 0u, t_lo = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = lo_tot[bin];
            if (acc + c >= rem) { t_lo = uint(bin); break; }
            acc += c;
        }
        const uint thresh   = (hi_bin << 8) | t_lo;
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (k_eff - (above_hi + acc));
        uint tie_prefix = 0u;
        for (uint t = 0u; t < tg_id; ++t) tie_prefix += lh_in[t * 256u + t_lo];
        const uint my_ties   = lh_in[tg_id * 256u + t_lo];
        const uint take_ties = (tie_prefix < max_ties) ? min(my_ties, max_ties - tie_prefix) : 0u;
        sh[0] = thresh;
        sh[1] = take_ties;
        sh[2] = my_ties;
        sh[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh    = sh[0];
    const uint take_ties = sh[1];
    const uint my_ties   = sh[2];

    const uint chunk = (N + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N, tg_id * chunk);
    const uint c1    = min(N, c0 + chunk);

    if (take_ties == 0u || take_ties == my_ties) {
        const uint th_eff = (take_ties > 0u) ? thresh : (thresh + 1u);
        const uint c0_v   = min(c1, (c0 + 3u) & ~3u);
        const uint c1_v   = max(c0_v, c1 & ~3u);
        for (uint i = c0 + tid; i < c0_v; i += 256u) {
            const ushort sv = sc_in[i];
            if (uint(sv) >= th_eff) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) { out_row[pos] = int(i); out_sc_r[pos] = sv; }
            }
        }
        for (uint i = c0_v + tid * 4u; i < c1_v; i += 1024u) {
            const ushort4 qv = *reinterpret_cast<const device ushort4*>(sc_in + i);
            const bool m0 = uint(qv.x) >= th_eff;
            const bool m1 = uint(qv.y) >= th_eff;
            const bool m2 = uint(qv.z) >= th_eff;
            const bool m3 = uint(qv.w) >= th_eff;
            if (m0 || m1 || m2 || m3) {
                if (m0) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) { out_row[p] = int(i);      out_sc_r[p] = qv.x; } }
                if (m1) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) { out_row[p] = int(i + 1u); out_sc_r[p] = qv.y; } }
                if (m2) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) { out_row[p] = int(i + 2u); out_sc_r[p] = qv.z; } }
                if (m3) { const uint p = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed); if (p < K_val) { out_row[p] = int(i + 3u); out_sc_r[p] = qv.w; } }
            }
        }
        for (uint i = c1_v + tid; i < c1; i += 256u) {
            const ushort sv = sc_in[i];
            if (uint(sv) >= th_eff) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) { out_row[pos] = int(i); out_sc_r[pos] = sv; }
            }
        }
    } else {
        threadgroup uint sg_cnt[8];
        const uint lane = tid & 31u;
        const uint sg   = tid >> 5;
        for (uint base = c0; base < c1; base += 256u) {
            const uint idx  = base + tid;
            const ushort sv = (idx < c1) ? sc_in[idx] : 0u;
            const uint v    = uint(sv);
            if (idx < c1 && v > thresh) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) { out_row[pos] = int(idx); out_sc_r[pos] = sv; }
            }
            const uint is_eq = (idx < c1 && v == thresh) ? 1u : 0u;
            const uint lp    = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_cnt[sg] = lp + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint run = sh[3];
                for (uint s = 0u; s < 8u; ++s) {
                    const uint c = sg_cnt[s];
                    sg_cnt[s] = run;
                    run += c;
                }
                sh[3] = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_eq != 0u) {
                const uint rank = sg_cnt[sg] + lp;
                if (rank < take_ties) {
                    const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                    if (pos < K_val) { out_row[pos] = int(idx); out_sc_r[pos] = sv; }
                }
            }
            if (sh[3] >= take_ties) {
                for (uint i = base + 256u + tid; i < c1; i += 256u) {
                    const ushort sv2 = sc_in[i];
                    if (uint(sv2) > thresh) {
                        const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                        if (pos < K_val) { out_row[pos] = int(i); out_sc_r[pos] = sv2; }
                    }
                }
                break;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void p5_sort_chronological_sc(
    device int*                out_idx [[buffer(0)]],
    device ushort*             out_sc  [[buffer(1)]],
    const device uint*         meta_rw [[buffer(2)]],
    constant P5DecMergeParams& prm     [[buffer(3)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint b = tgid.x;
    if (b >= prm.B) return;
    const uint K_val  = prm.K_val;
    const uint cur    = min(K_val, meta_rw[b * 4u + 2u]);
    const ulong off   = ulong(prm.q_base_off + b) * ulong(K_val);
    device int*    row_i = out_idx + off;
    device ushort* row_s = out_sc  + off;

    threadgroup int    buf_i[2048]; //  8,192 B
    threadgroup ushort buf_s[2048]; //  4,096 B (total = 12,288 B <= 16,384 B)
    uint pow2 = 1u;
    while (pow2 < K_val) pow2 <<= 1;

    for (uint i = tid; i < K_val; i += 256u) {
        buf_i[i] = (i < cur) ? row_i[i] : -1;
        buf_s[i] = (i < cur) ? row_s[i] : 0x007Fu;
    }
    for (uint i = K_val + tid; i < pow2; i += 256u) {
        buf_i[i] = 0x7FFFFFFF;
        buf_s[i] = 0x007Fu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    p5_tg_bitonic_sort_tok_sc(buf_i, buf_s, pow2, tid, 256u);
    for (uint i = tid; i < K_val; i += 256u) {
        row_i[i] = buf_i[i];
        row_s[i] = buf_s[i];
    }
}

// ============================================================================
// 3E. SHARED-KV BQ=32 HIGH-UTILIZATION STREAMER (B = 16..32, 100% Active SGs!)
//     All 4 SGs process rows [0..31] while splitting 64 keys 4-way (16 keys/SG)
//     via matmul2d<16, 16, 32> on EXACT 16.000 KiB k_bf[64][128] (2 TGs/core)!
// ============================================================================
kernel void p5_decode_shared_kv_p1_bq32(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    constant P5PrefillParams&     prm             [[buffer(3)]],
    device ushort*                samp_scores     [[buffer(4)]],
    device ushort*                samp_bmax       [[buffer(5)]],
    constant BatchedV41StatePool* sp              [[buffer(6)]],
    const device int*             vis_per_req_opt [[buffer(7)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const int S        = prm.S;
    const int P        = prm.P;
    const int before   = prm.before;
    const int ratio    = prm.ratio;
    const int n_strata = prm.n_strata;
    const int n_splits = prm.n_p1_splits;

    const int split_id = int(tgid.x);
    const int q_beg    = int(tgid.y) * 32;
    const int q_end    = min(S, q_beg + 32);

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    int vis_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = q_beg + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(q_beg, q_end - 1));
            if (sr < q_end) {
                if ((prm._pad0 & 1u) != 0u && vis_per_req_opt != nullptr) {
                    vis_reg[tm][i] = max(0, min(P, vis_per_req_opt[sr]));
                } else {
                    const int q_pos = before + sr;
                    vis_reg[tm][i] = (q_pos >= 0 && ratio > 0) ? min(P, (q_pos + 1) / ratio) : 0;
                }
            } else {
                vis_reg[tm][i] = 0;
            }
        }

    const int k_off = int(sg) * 16;
    const threadgroup bfloat16_t* kbase[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) kbase[i] = &k_bf[k_off + fm + i * 8][fn];

    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles      = max(1, (P + 63) / 64);
    const int strata_per_split = (n_strata + n_splits - 1) / n_splits;
    const int st_beg           = split_id * strata_per_split;
    const int st_end           = min(n_strata, st_beg + strata_per_split);
    const int stride           = max(1, total_tiles / max(1, n_strata));
    const int samp_len         = n_strata * 64;
    const int samp_blks        = n_strata * 8;

    for (int st = st_beg; st < st_end; ++st) {
        if (st >= total_tiles || P <= 0) {
            #pragma clang loop unroll(full)
            for (short tm = 0; tm < 2; ++tm)
                for (short i = 0; i < 2; ++i) {
                    const int s = q_beg + tm * 16 + fm + i * 8;
                    if (s >= q_end) continue;
                    device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                    for (short j = 0; j < 4; ++j) dst[fn + j] = 0x007Fu;
                    if (kDoBlocks && (fn & 4) == 0) {
                        samp_bmax[ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3) + (fn >> 3))] = 0x007Fu;
                    }
                }
            continue;
        }
        // RT1-D2-15 binding fix: drop q_beg from h_val so every query block hits identical strata!
        const uint h_val = (stride > 1) ? ((uint(st) * 2654435761u) % uint(stride)) : 0u;
        const int tile   = min(total_tiles - 1, st * stride + int(h_val));
        const int tg_n   = tile * 64;

        const device uchar* tile_keys = (tg_n < P) ? p5_key_ptr(keys, sp, prm.kv_src_idx, prm.slot_id, tg_n) : nullptr;
        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < P && tile_keys != nullptr) {
            const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const float sc0         = p5_e8m0(kp[64 + half_d * 2 + 0]);
            const float sc1         = p5_e8m0(kp[64 + half_d * 2 + 1]);
            const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sn = tg_n + k_off;
        float acc[2][8];
        #pragma clang loop unroll(full)
        for (short a = 0; a < 2; ++a)
            for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

        for (int h = 0; h < H; ++h) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
            const ulong qh_off = ulong(h * D + fn);
            #pragma clang loop unroll(disable)
            for (short kk = 0; kk < D; kk += 32) {
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * ulong(H * D) + qh_off + ulong(kd);
                    const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * ulong(H * D) + qh_off + ulong(kd);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 8 + j]     = kbase[0][kd + j];
                        ct_b[kh * 8 + 4 + j] = kbase[1][kd + j];
                        ct_a[kh * 8 + j]     = a00[j];
                        ct_a[kh * 8 + 4 + j] = a01[j];
                    }
                }
                op.run(ct_a, ct_b, c0);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * ulong(H * D) + qh_off + ulong(kd);
                    const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * ulong(H * D) + qh_off + ulong(kd);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_a[kh * 8 + j]     = a10[j];
                        ct_a[kh * 8 + 4 + j] = a11[j];
                    }
                }
                op.run(ct_a, ct_b, c1);
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const float w0 = w[ulong(qrow[0][i]) * ulong(H) + h];
                const float w1 = w[ulong(qrow[1][i]) * ulong(H) + h];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e = i * 4 + j;
                    acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                    acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                }
            }
        }

        #pragma clang loop unroll(full)
        for (short tm = 0; tm < 2; ++tm)
            for (short i = 0; i < 2; ++i) {
                const int s = q_beg + tm * 16 + fm + i * 8;
                if (s >= q_end) continue;
                const int vis_s      = vis_reg[tm][i];
                const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + fn + j;
                    const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j])) : 0x007Fu;
                    dst[fn + j] = k16;
                    if (kDoBlocks) bmax4 = max(bmax4, k16);
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                    if ((fn & 4) == 0) {
                        const int blk_g = (sn + fn) >> 3;
                        const bool valid = (blk_g <= latest_blk);
                        samp_bmax[ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3) + (fn >> 3))] =
                            (prm.force_latest && blk_g == latest_blk) ? 0xFF80u : (valid ? bmax8 : 0x007Fu);
                    }
                }
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact 16.000 KiB TG union for bq32 Pass-2: serializes sg=0 < sg=1 < sg=2 < sg=3 ascending eq/beq writes!
union P5Bq32Pass2Tg {
    bfloat16_t k_bf[64][128]; // 16,384 B
    struct {
        uint eq_n[32][4];     //    512 B
        uint eq_base[32];     //    128 B
        uint beq_n[32][4];    //    512 B
        uint beq_base[32];    //    128 B
    } eq;
};
static_assert(sizeof(P5Bq32Pass2Tg) == 16384u, "P5Bq32Pass2Tg must be exact 16,384 B");

template <bool DO_BLOCKS>
kernel void p5_decode_shared_kv_p2_bq32_impl(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    const device ushort*          tau_in          [[buffer(3)]],
    const device ushort*          tau_blk_in      [[buffer(4)]],
    constant P5PrefillParams&     prm             [[buffer(5)]],
    device ushort*                gt_ring_k       [[buffer(6)]],
    device int*                   gt_ring_i       [[buffer(7)]],
    device int*                   eq_ring_i       [[buffer(8)]],
    device uint*                  gt_cnt          [[buffer(9)]],
    device uint*                  eq_cnt          [[buffer(10)]],
    device atomic_uint*           ovf_flag        [[buffer(11)]],
    device ushort*                bgt_ring_k      [[buffer(12)]],
    device int*                   bgt_ring_i      [[buffer(13)]],
    device int*                   beq_ring_i      [[buffer(14)]],
    device uint*                  bgt_cnt         [[buffer(15)]],
    device uint*                  beq_cnt         [[buffer(16)]],
    constant BatchedV41StatePool* sp              [[buffer(17)]],
    const device int*             vis_per_req_opt [[buffer(18)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const int S      = prm.S;
    const int P      = prm.P;
    const int before = prm.before;
    const int ratio  = prm.ratio;
    const int S_K    = prm.S_K;
    const int gt_cap = prm.gt_cap;
    const int eq_cap = prm.eq_cap;
    const int K_val  = prm.K_val;

    const int split_id = int(tgid.x);
    const int q_blk    = int(tgid.y);
    const int q_beg    = q_blk * 32;
    const int q_end    = min(S, q_beg + 32);

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup P5Bq32Pass2Tg tg; // EXACT 16.000 KiB -> 2 TGs/core!

    device atomic_uint* sp_gt_cnt = reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_eq_cnt = reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(split_id) * ulong(S));
    if (tid < 32u) {
        const int gs = q_beg + int(tid);
        if (gs < q_end) {
            atomic_store_explicit(&sp_gt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_eq_cnt[gs], 0u, memory_order_relaxed);
            if constexpr (DO_BLOCKS) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(gs)), 0u, memory_order_relaxed);
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S) + ulong(gs)), 0u, memory_order_relaxed);
            }
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    ushort tau_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = q_beg + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(q_beg, q_end - 1));
            tau_reg[tm][i] = (sr < q_end) ? tau_in[sr] : 0xFFFFu;
        }

    const int k_off = int(sg) * 16;
    const threadgroup bfloat16_t* kbase[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) kbase[i] = &tg.k_bf[k_off + fm + i * 8][fn];

    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const bool has_vis_arr = ((prm._pad0 & 1u) != 0u && vis_per_req_opt != nullptr);
    const uint total_tiles  = uint((P + 63) / 64);
    const uint total_chunks = (total_tiles + 3u) / 4u;
    const uint sk_u         = max(1u, uint(S_K));
    const uint n_grps       = (total_chunks + sk_u - 1u) / sk_u;
    const uint bij_seed     = uint(P) ^ (uint(S) << 16) ^ 0xA53C9E37u;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint grp = 0u; grp < n_grps; ++grp) {
        const uint chunk = rt2_bijective_chunk_id(grp, uint(split_id), sk_u, bij_seed);
        if (chunk >= total_chunks) continue;
        const uint t0 = chunk * 4u;
        const uint t1 = min(total_tiles, t0 + 4u);
        for (uint tile = t0; tile < t1; ++tile) {
            const int tg_n = int(tile * 64u);
            const device uchar* tile_keys = (tg_n < P) ? p5_key_ptr(keys, sp, prm.kv_src_idx, prm.slot_id, tg_n) : nullptr;
            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P && tile_keys != nullptr) {
                const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
                const float sc0         = p5_e8m0(kp[64 + half_d * 2 + 0]);
                const float sc1         = p5_e8m0(kp[64 + half_d * 2 + 1]);
                const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 16; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + k_off;
            uint eq_pack  = 0u; // 4 x 4-bit masks for (tm*2 + i)
            uint beq_pack = 0u; // 4 x 1-bit masks for (tm*2 + i)

            if (sn < P) {
                float acc[2][8];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const ulong qh_off = ulong(h * D + fn);
                    #pragma clang loop unroll(disable)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * ulong(H * D) + qh_off + ulong(kd);
                            const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * ulong(H * D) + qh_off + ulong(kd);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_b[kh * 8 + j]     = kbase[0][kd + j];
                                ct_b[kh * 8 + 4 + j] = kbase[1][kd + j];
                                ct_a[kh * 8 + j]     = a00[j];
                                ct_a[kh * 8 + 4 + j] = a01[j];
                            }
                        }
                        op.run(ct_a, ct_b, c0);
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * ulong(H * D) + qh_off + ulong(kd);
                            const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * ulong(H * D) + qh_off + ulong(kd);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a[kh * 8 + j]     = a10[j];
                                ct_a[kh * 8 + 4 + j] = a11[j];
                            }
                        }
                        op.run(ct_a, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * ulong(H) + h];
                        const float w1 = w[ulong(qrow[1][i]) * ulong(H) + h];
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const short e = i * 4 + j;
                            acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                            acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                        }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int s = q_beg + tm * 16 + fm + i * 8;
                        if (s >= q_end) continue;
                        const int q_pos = before + s;
                        const int vis_s = has_vis_arr
                            ? max(0, min(P, vis_per_req_opt[s]))
                            : ((q_pos >= 0 && ratio > 0) ? min(P, (q_pos + 1) / ratio) : 0);
                        const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                        const ushort tau = tau_reg[tm][i];

                        uint gt_mask = 0u, eq_m = 0u;
                        ushort bmax4 = 0x007Fu;

                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int p = sn + fn + j;
                            if (p < vis_s) {
                                const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                if (k16 > tau) {
                                    gt_mask |= (1u << uint(j));
                                } else if (k16 == tau && k16 > 0x007Fu) {
                                    eq_m |= (1u << uint(j));
                                }
                                if constexpr (DO_BLOCKS) bmax4 = max(bmax4, k16);
                            }
                        }
                        eq_pack |= ((eq_m & 0xFu) << uint((tm * 2 + i) * 4));

                        const uint n_gt   = popcount(gt_mask);
                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&sp_gt_cnt[s], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            uint dst_slot = g_base + ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                if ((gt_mask & (1u << uint(j))) != 0u) {
                                    if (int(dst_slot) < gt_cap) {
                                        gt_ring_k[row_base + dst_slot] = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                        gt_ring_i[row_base + dst_slot] = sn + fn + j;
                                    }
                                    dst_slot++;
                                }
                            }
                        }
                        if constexpr (DO_BLOCKS) {
                            device atomic_uint* sp_bgt_cnt = reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S));
                            const ushort tau_blk = tau_blk_in[s];
                            ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                            uint n_bgt = 0u, n_beq = 0u;
                            int blk_val = -1;
                            if ((fn & 4) == 0) {
                                const int blk = (sn + fn) >> 3;
                                if (blk <= latest_blk) {
                                    if (prm.force_latest && blk == latest_blk) bmax8 = 0xFF80u;
                                    if (bmax8 > tau_blk) { n_bgt = 1u; blk_val = blk; }
                                    else if (bmax8 == tau_blk && bmax8 > 0x007Fu) { n_beq = 1u; blk_val = blk; }
                                }
                            }
                            beq_pack |= ((n_beq & 1u) << uint(tm * 2 + i));
                            const uint bg_off8 = simd_shuffle_xor(n_bgt, 8u);
                            const uint bg_tot  = n_bgt + bg_off8;
                            if (bg_tot > 0u) {
                                uint bg_base = 0u;
                                if (fn == 0) {
                                    bg_base = atomic_fetch_add_explicit(&sp_bgt_cnt[s], bg_tot, memory_order_relaxed);
                                    if (int(bg_base + bg_tot) > prm.bgt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                }
                                bg_base = simd_shuffle(bg_base, (lane & ~9u));
                                if (n_bgt != 0u) {
                                    const uint dst_slot = bg_base + ((lane & 8u) ? bg_off8 : 0u);
                                    const ulong brow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                                    if (int(dst_slot) < prm.bgt_cap) {
                                        bgt_ring_k[brow_base + dst_slot] = bmax8;
                                        bgt_ring_i[brow_base + dst_slot] = blk_val;
                                    }
                                }
                            }
                        }
                    }
            }

            // RT1-D3-04: tg.k_bf is now DEAD -> union-alias tg.eq to serialize sg=0 < sg=1 < sg=2 < sg=3 ascending!
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg.eq.eq_n[tid >> 2][tid & 3u]  = 0u;
            tg.eq.beq_n[tid >> 2][tid & 3u] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < 2u; ++tm)
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint q_in_blk = tm * 16u + uint(fm) + i * 8u;
                    if (q_beg + int(q_in_blk) >= q_end) continue;
                    const uint em_sh  = ((tm * 2u + i) * 4u) & 31u;
                    const uint em     = (eq_pack >> em_sh) & 0xFu;
                    const uint n_eq   = popcount(em);
                    const uint e_pair = n_eq + simd_shuffle_xor(n_eq, 1u);
                    const uint e_tot  = e_pair + simd_shuffle_xor(e_pair, 8u);
                    if (fn == 0) tg.eq.eq_n[q_in_blk][sg] = e_tot;
                    if constexpr (DO_BLOCKS) {
                        const uint beq_sh = (tm * 2u + i) & 31u;
                        const uint n_beq  = (beq_pack >> beq_sh) & 1u;
                        const uint be_tot = n_beq + simd_shuffle_xor(n_beq, 8u);
                        if (fn == 0) tg.eq.beq_n[q_in_blk][sg] = be_tot;
                    }
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 32u) {
                const int s = q_beg + int(tid);
                const uint tot_e = tg.eq.eq_n[tid][0] + tg.eq.eq_n[tid][1] + tg.eq.eq_n[tid][2] + tg.eq.eq_n[tid][3];
                uint eb = uint(eq_cap);
                if (tot_e > 0u && s < q_end) {
                    const uint cur = atomic_load_explicit(&sp_eq_cnt[s], memory_order_relaxed);
                    if (cur < uint(K_val)) {
                        eb = atomic_fetch_add_explicit(&sp_eq_cnt[s], tot_e, memory_order_relaxed);
                        if (int(eb + tot_e) > eq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
                    }
                }
                tg.eq.eq_base[tid] = eb;

                if constexpr (DO_BLOCKS) {
                    const uint tot_b = tg.eq.beq_n[tid][0] + tg.eq.beq_n[tid][1] + tg.eq.beq_n[tid][2] + tg.eq.beq_n[tid][3];
                    uint bb = uint(prm.beq_cap);
                    if (tot_b > 0u && s < q_end) {
                        device atomic_uint* sp_beq_cnt = reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S));
                        const uint cur = atomic_load_explicit(&sp_beq_cnt[s], memory_order_relaxed);
                        if (cur < uint(prm.K_blk)) {
                            bb = atomic_fetch_add_explicit(&sp_beq_cnt[s], tot_b, memory_order_relaxed);
                            if (int(bb + tot_b) > prm.beq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
                        }
                    }
                    tg.eq.beq_base[tid] = bb;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < 2u; ++tm)
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint q_in_blk = tm * 16u + uint(fm) + i * 8u;
                    const int s = q_beg + int(q_in_blk);
                    if (s >= q_end) continue;
                    const uint em_sh  = ((tm * 2u + i) * 4u) & 31u;
                    const uint em     = (eq_pack >> em_sh) & 0xFu;
                    const uint eb     = tg.eq.eq_base[q_in_blk];
                    const uint n_eq   = popcount(em);
                    const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                    const uint e_pair = n_eq + e_off1;
                    const uint e_off8 = simd_shuffle_xor(e_pair, 8u);
                    if (em != 0u && int(eb) < eq_cap) {
                        uint sg_off = 0u;
                        for (uint s0 = 0u; s0 < sg; ++s0) sg_off += tg.eq.eq_n[q_in_blk][s0];
                        uint dst_slot = eb + sg_off + ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                        const ulong erow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            if ((em & (1u << uint(j))) != 0u) {
                                if (int(dst_slot) < eq_cap) eq_ring_i[erow_base + dst_slot] = sn + fn + j;
                                ++dst_slot;
                            }
                        }
                    }
                    if constexpr (DO_BLOCKS) {
                        const uint beq_sh  = (tm * 2u + i) & 31u;
                        const uint n_beq   = (beq_pack >> beq_sh) & 1u;
                        const uint bb      = tg.eq.beq_base[q_in_blk];
                        const uint be_off8 = simd_shuffle_xor(n_beq, 8u);
                        if (n_beq != 0u && int(bb) < prm.beq_cap) {
                            uint sg_off = 0u;
                            for (uint s0 = 0u; s0 < sg; ++s0) sg_off += tg.eq.beq_n[q_in_blk][s0];
                            const uint dst_slot = bb + sg_off + ((lane & 8u) ? be_off8 : 0u);
                            const ulong berow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(prm.beq_cap);
                            if (int(dst_slot) < prm.beq_cap) beq_ring_i[berow_base + dst_slot] = (sn + fn) >> 3;
                        }
                    }
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("p5_decode_shared_kv_p2_bq32_noblocks")]]
kernel void p5_decode_shared_kv_p2_bq32_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_decode_shared_kv_p2_bq32_blocks")]]
kernel void p5_decode_shared_kv_p2_bq32_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);

// ============================================================================
// 4. EXACT KEY SANITIZATION HARDWARE VERIFICATION KERNEL
// ============================================================================
kernel void p5_verify_bf16_ordered_exact(
    const device ushort* raw_u16 [[buffer(0)]],
    device ushort*       out_u16 [[buffer(1)]],
    constant uint32_t&   count   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        out_u16[gid] = bf16_ordered_exact(as_type<bfloat16_t>(raw_u16[gid]));
    }
}

// ============================================================================
// 5. OPTION 3B VERIFY INDEXER BQ=16 (L2/L8/L14/L20) & VERIFY POSTCAND NAX (L24..L36)
//    - Loads each 64-key KV tile ONCE per sequence into exact 16.000 KiB k_bf[64][128]
//      and scores up to BQ=16 draft/tree queries simultaneously via matmul2d<16,16,32>.
//    - Fuses Pass-1 split hi-8 histogram in the SAME 16.000 KiB TG union (hist[16][256])
//      so downstream p5_decode_multitg_m1/m2 + p5_sort_chronological provide 100% bit-exact
//      deterministic tie-breaking (vllm#54521, smallest index wins!).
//    - Supports idx_page_slab_ptrs_hi[4] via updated p5_key_ptr (slabs 0..7) and
//      enforces idx_scores_u16 <= 128 MiB & idx_split_hist <= 1.0 MiB via chunking.
// ============================================================================
struct alignas(16) P5VerifyIndexerParams {
    uint32_t B;                   // Active sequences in this chunk (1..256)
    uint32_t total_q;             // Total verify queries in this chunk
    uint32_t R_uniform;           // Uniform R per seq when (flags & 1) == 0
    uint32_t P_stride;            // Score row stride in elements (>= max visible in chunk)
    uint32_t ratio;               // Compression ratio (2 for L2/L8/L14, 1 for L20)
    uint32_t S_K;                 // Split-K count per (seq, q_tile16) (total_q * S_K <= 1024 -> <= 1.0 MiB!)
    uint32_t K_val;               // kIdxTopK (512)
    uint32_t K_blk;               // kCandTopKBlocks (2048 on L20, 0 otherwise)
    uint32_t force_latest;        // 1 on L20 (forces latest visible 8-key block to 0xFF80)
    uint32_t kv_src_idx;          // 0..3 ({L2, L8, L14, L20})
    uint32_t max_q_tiles_per_seq; // ceil(R_max / 16)
    uint32_t flags;               // bit 0: has_seq_offsets, bit 1: has_active_slots
    uint32_t q_base_off;          // Global query offset of this chunk (for q/w/vis_per_q indexing)
    uint32_t _pad0;
    uint32_t q_mx4_sc_off_u32;    // UP6-P5: 0 = BF16 q; != 0 = split-plane MXFP4
    uint32_t _pad2;
};

struct alignas(16) P5VerifyPostCandParams {
    uint32_t B;                   // Active sequences (1..256)
    uint32_t total_q;             // Total verify queries
    uint32_t R_uniform;           // Uniform R per seq when (flags & 1) == 0
    uint32_t n_blks;              // Candidate blocks per row (<= 2048)
    uint32_t kv_src_idx;          // 3 (L20 keys shared by L24..L36)
    uint32_t max_q_tiles_per_seq; // ceil(R_max / 16) when shared_blocks, else R_max
    uint32_t flags;               // bit 0: has_seq_offsets, bit 1: has_active_slots, bit 2: shared_blocks_per_seq
    uint32_t P_max;               // Linear key row cap when !kPaged
    uint32_t q_mx4_sc_off_u32;    // UP6-P5: 0 = BF16 q; != 0 = split-plane MXFP4
    uint32_t _pad[3];
};

// Shared 16.000 KiB TG union for BQ=16 verify indexer:
//   - Scoring phase:  k_bf[64][128] bf16    = 16,384 B
//   - Fused hist:     hist[16][256] uint32  = 16,384 B (16-way sharded!)
union P5VerifyBq16TgMem {
    bfloat16_t  k_bf[64][128];
    atomic_uint hist[16][256];
};
static_assert(sizeof(P5VerifyBq16TgMem) == 16384u, "P5VerifyBq16TgMem must be exact 16,384 B");

kernel void p5_verify_indexer_bq16(
    const device bfloat16_t*        q            [[buffer(0)]],  // [total_q, 32, 128] bf16
    const device uchar*             keys         [[buffer(1)]],  // linear [B, P_stride, 68] or [P_stride, 68] when !kPaged
    const device float*             w            [[buffer(2)]],  // [total_q, 32] fp32
    const device int*               vis_per_q    [[buffer(3)]],  // [total_q] visible compressed key count per query
    const device uint32_t*          seq_offsets  [[buffer(4)]],  // [B] query start offset (when flags & 1)
    const device uint32_t*          seq_lens     [[buffer(5)]],  // [B] R_b per seq (when flags & 1)
    const device uint16_t*          active_slots [[buffer(6)]],  // [B] StatePool slot_id (when flags & 2)
    constant P5VerifyIndexerParams& prm          [[buffer(7)]],
    device ushort*                  scores_u16   [[buffer(8)]],  // [total_q, P_stride] uint16
    device ushort*                  bmax_u16     [[buffer(9)]],  // [total_q, (P_stride+7)/8] uint16 (L20)
    device uint*                    split_hist   [[buffer(10)]], // [total_q, S_K, 256] uint32
    device uint*                    split_bhist  [[buffer(11)]], // [total_q, S_K, 256] uint32 (L20)
    constant BatchedV41StatePool*   sp           [[buffer(12)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint split_id = tgid.x;
    const uint q_tile   = tgid.y;
    const uint b        = tgid.z;
    if (b >= prm.B || split_id >= prm.S_K) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint b_glob     = prm._pad0 + b; // seq_base_off stored in _pad0
    const uint seq_off    = has_ragged ? seq_offsets[b_glob] : (prm.q_base_off + b * prm.R_uniform);
    const uint R_b        = has_ragged ? seq_lens[b_glob]    : prm.R_uniform;
    const uint q_beg_loc  = q_tile * 16u;
    if (q_beg_loc >= R_b) return;
    const uint n_q        = min(16u, R_b - q_beg_loc);
    const uint q_beg      = seq_off + q_beg_loc;          // Global query index (q/w/vis_per_q)
    const uint q_beg_chk  = q_beg - prm.q_base_off;       // Chunk-local query index (scores_u16/bmax_u16/split_hist)
    const uint slot       = ((prm.flags & 2u) != 0u) ? uint(active_slots[b_glob]) : b_glob;

    // Max visible key count across the <= 16 queries in this tile
    int max_vis = 0;
    for (uint qi = 0u; qi < n_q; ++qi) {
        const int v = vis_per_q[q_beg + qi];
        if (v > max_vis) max_vis = v;
    }
    const int P_stride   = int(prm.P_stride);
    const int blk_stride = (P_stride + 7) >> 3;
    max_vis = min(max_vis, P_stride);

    threadgroup P5VerifyBq16TgMem tg;

    if (max_vis <= 0) {
        if (kFuseHist) {
            for (uint qi = 0u; qi < n_q; ++qi) {
                const ulong sh_off = (ulong(q_beg_chk + qi) * ulong(prm.S_K) + ulong(split_id)) * 256ul;
                for (uint i = tid; i < 256u; i += 128u) {
                    split_hist[sh_off + i] = 0u;
                    if (kDoBlocks) split_bhist[sh_off + i] = 0u;
                }
            }
        }
        return;
    }

    const int n_tiles   = (max_vis + 63) >> 6;
    const int S_K       = int(prm.S_K);
    const int t_per_sp  = (n_tiles + S_K - 1) / S_K;
    const int t_beg     = min(n_tiles, int(split_id) * t_per_sp);
    const int t_end     = min(n_tiles, t_beg + t_per_sp);

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const uint qr0 = q_beg + min(uint(fm), n_q - 1u);
    const uint qr1 = q_beg + min(uint(fm + 8), n_q - 1u);
    const int  k_off = int(sg) * 16;
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b_glob) * ulong(P_stride) * ulong(kIdxRowBytes))
        : nullptr;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int tg_n = tile * 64;
        const device uchar* tile_keys = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, tg_n);
        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < max_vis && tile_keys != nullptr) {
            const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const float sc0         = p5_e8m0(kp[64 + half_d * 2 + 0]);
            const float sc1         = p5_e8m0(kp[64 + half_d * 2 + 1]);
            const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + 32 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sn = tg_n + k_off;
        if (sn < max_vis) {
            float acc[8];
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) acc[e] = 0.0f;

            for (int h = 0; h < H; ++h) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) c0[e] = 0.0f;
                const ulong qh_off = ulong(h * D + int(fn));
                #pragma clang loop unroll(disable)
                for (short kk = 0; kk < D; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* a0 = q + ulong(qr0) * ulong(H * D) + qh_off + ulong(kd);
                        const device bfloat16_t* a1 = q + ulong(qr1) * ulong(H * D) + qh_off + ulong(kd);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_b[kh * 8 + j]     = tg.k_bf[k_off + fm][fn + kd + j];
                            ct_b[kh * 8 + 4 + j] = tg.k_bf[k_off + fm + 8][fn + kd + j];
                            ct_a[kh * 8 + j]     = a0[j];
                            ct_a[kh * 8 + 4 + j] = a1[j];
                        }
                    }
                    op.run(ct_a, ct_b, c0);
                }
                const float w0 = w[ulong(qr0) * ulong(H) + ulong(h)];
                const float w1 = w[ulong(qr1) * ulong(H) + ulong(h)];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc[0 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[0 + j]))) * w0));
                    acc[4 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * w1));
                }
            }

            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint q_loc = uint(fm) + uint(i) * 8u;
                if (q_loc >= n_q) continue;
                const uint q_glob = q_beg + q_loc;
                const uint q_chk  = q_beg_chk + q_loc;
                const int  vis_q  = min(P_stride, vis_per_q[q_glob]);
                const int  latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;
                device ushort* sc_row = scores_u16 + ulong(q_chk) * ulong(P_stride);
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + int(fn) + int(j);
                    if (p < vis_q) {
                        const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[i * 4 + j]));
                        sc_row[p] = k16;
                        if (kDoBlocks) bmax4 = max(bmax4, k16);
                    }
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                    if ((fn & 4) == 0) {
                        const int blk = (sn + int(fn)) >> 3;
                        if (blk <= latest_blk) {
                            device ushort* bm_row = bmax_u16 + ulong(q_chk) * ulong(blk_stride);
                            bm_row[blk] = (prm.force_latest != 0u && blk == latest_blk) ? 0xFF80u : bmax8;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused Pass-1 Split Hi-8 Histogram in the SAME 16.000 KiB TG union (hist[16][256])!
    if (kFuseHist) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint shard = tid & 15u;
        for (uint qi = 0u; qi < n_q; ++qi) {
            const uint q_glob = q_beg + qi;
            const uint q_chk  = q_beg_chk + qi;
            const int  vis_q  = max(0, min(P_stride, vis_per_q[q_glob]));
            const int  p_beg  = min(vis_q, t_beg * 64);
            const int  p_end  = min(vis_q, t_end * 64);

            for (uint i = tid; i < 4096u; i += 128u) {
                atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device ushort* sc_row = scores_u16 + ulong(q_chk) * ulong(P_stride);
            const int p_vec_e = p_beg + ((p_end - p_beg) & ~3);
            for (int p = p_beg + int(tid) * 4; p < p_vec_e; p += 512) {
                const ushort4 v = *reinterpret_cast<const device ushort4*>(sc_row + p);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.x) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.y) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.z) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.w) >> 8], 1u, memory_order_relaxed);
            }
            for (int p = p_vec_e + int(tid); p < p_end; p += 128) {
                atomic_fetch_add_explicit(&tg.hist[shard][uint(sc_row[p]) >> 8], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong sh_off = (ulong(q_chk) * ulong(prm.S_K) + ulong(split_id)) * 256ul;
            for (uint i = tid; i < 256u; i += 128u) {
                uint sum_h = 0u;
                #pragma clang loop unroll(full)
                for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                split_hist[sh_off + i] = sum_h;
            }

            if (kDoBlocks) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 4096u; i += 128u) {
                    atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int n_vis_blks = (vis_q + 7) >> 3;
                const int b_beg = min(n_vis_blks, t_beg * 8);
                const int b_end = min(n_vis_blks, t_end * 8);
                const int b_vec_e = b_beg + ((b_end - b_beg) & ~3);
                const device ushort* bm_row = bmax_u16 + ulong(q_chk) * ulong(blk_stride);
                for (int blk = b_beg + int(tid) * 4; blk < b_vec_e; blk += 512) {
                    const ushort4 bv = *reinterpret_cast<const device ushort4*>(bm_row + blk);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.x) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.y) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.z) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.w) >> 8], 1u, memory_order_relaxed);
                }
                for (int blk = b_vec_e + int(tid); blk < b_end; blk += 128) {
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bm_row[blk]) >> 8], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 256u; i += 128u) {
                    uint sum_h = 0u;
                    #pragma clang loop unroll(full)
                    for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                    split_bhist[sh_off + i] = sum_h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Post-Candidate Verify NAX (L24, L28, L32, L36):
//   - Grid: (ceil(n_blks / 8), max_q_tiles_per_seq, B), 128 thr (4 SGs), 16.000 KiB k_bf[64][128]
//   - Loads 8 candidate 8-key blocks (64 keys) ONCE into k_bf[64][128] and scores up to 16 queries
//     of sequence b (when flags & 4: shared block_idx[B, n_blks]) or 1 query (when (flags & 4) == 0:
//     per-query block_idx[total_q, n_blks]) via matmul2d<16, 16, 32>.
//   - Downstream reuses p5_index_select_rows_bf16_512 (exact deterministic top-512 + chronological sort!).
kernel void p5_verify_postcand_nax(
    const device bfloat16_t*         q            [[buffer(0)]],  // [total_q, 32, 128] bf16
    const device uchar*              keys         [[buffer(1)]],  // linear [B, P_max, 68] when !kPaged
    const device float*              w            [[buffer(2)]],  // [total_q, 32] fp32
    const device int*                block_idx    [[buffer(3)]],  // [B, n_blks] if shared else [total_q, n_blks]
    const device int*                vis_per_q    [[buffer(4)]],  // [total_q] visible compressed key count
    const device uint32_t*           seq_offsets  [[buffer(5)]],  // [B] query start offset (when flags & 1)
    const device uint32_t*           seq_lens     [[buffer(6)]],  // [B] R_b per seq (when flags & 1)
    const device uint16_t*           active_slots [[buffer(7)]],  // [B] StatePool slot_id (when flags & 2)
    constant P5VerifyPostCandParams& prm          [[buffer(8)]],
    device ushort*                   scores_u16   [[buffer(9)]],  // [total_q, n_blks * 8] uint16
    constant BatchedV41StatePool*    sp           [[buffer(10)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const int  blk_tile  = int(tgid.x);
    const uint q_tile    = tgid.y;
    const uint b         = tgid.z;
    const int  n_blks    = int(prm.n_blks);
    const int  blk_base  = blk_tile * 8;
    if (b >= prm.B || blk_base >= n_blks) return;

    const bool has_ragged    = ((prm.flags & 1u) != 0u);
    const bool shared_blocks = ((prm.flags & 4u) != 0u);
    const uint seq_off       = has_ragged ? seq_offsets[b] : (b * prm.R_uniform);
    const uint R_b           = has_ragged ? seq_lens[b]    : prm.R_uniform;
    const uint q_per_tile    = shared_blocks ? 16u : 1u;
    const uint q_beg_loc     = q_tile * q_per_tile;
    if (q_beg_loc >= R_b) return;
    const uint n_q           = min(q_per_tile, R_b - q_beg_loc);
    const uint q_beg         = seq_off + q_beg_loc;
    const uint slot          = ((prm.flags & 2u) != 0u) ? uint(active_slots[b]) : b;

    int max_vis = 0;
    for (uint qi = 0u; qi < n_q; ++qi) {
        const int v = vis_per_q[q_beg + qi];
        if (v > max_vis) max_vis = v;
    }
    if (!kPaged) max_vis = min(max_vis, int(prm.P_max));

    const device int* row_blks = shared_blocks
        ? (block_idx + ulong(b) * ulong(n_blks))
        : (block_idx + ulong(q_beg) * ulong(n_blks));

    if (max_vis <= 0) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            device ushort* sc_row = scores_u16 + ulong(q_beg + qi) * ulong(n_blks * 8);
            if (tid < 64u) {
                const int out_k = blk_base * 8 + int(tid);
                if (out_k < n_blks * 8) sc_row[out_k] = 0x007Fu;
            }
        }
        return;
    }

    threadgroup bfloat16_t k_bf[64][128]; // Exact 16.000 KiB -> 2 TGs/core!
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;

    // Dequantize 8 candidate 8-key blocks (64 keys) into k_bf[64][128]
    const int key_local = int(tid >> 1);    // 0..63
    const int half_d    = int(tid & 1);     // 0..1 (64 dims each)
    const int bi        = key_local >> 3;   // 0..7 block within tile
    const int rk        = key_local & 7;    // 0..7 key within block
    const int b_slot    = blk_base + bi;
    const int blk       = (b_slot < n_blks) ? row_blks[b_slot] : -1;
    const ulong abs_k_u = (blk >= 0) ? (ulong(uint(blk)) * 8ul + ulong(uint(rk))) : ulong(~0ul);
    const device uchar* kp = (blk >= 0 && max_vis > 0 && abs_k_u < ulong(uint(max_vis)))
        ? p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, int(abs_k_u))
        : nullptr;

    if (kp != nullptr) {
        const float sc0         = p5_e8m0(kp[64 + half_d * 2 + 0]);
        const float sc1         = p5_e8m0(kp[64 + half_d * 2 + 1]);
        const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + half_d * 32);
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g)
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g)
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
    } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 16; ++g)
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) =
                vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const uint qr0   = q_beg + min(uint(fm), n_q - 1u);
    const uint qr1   = q_beg + min(uint(fm + 8), n_q - 1u);
    const int  k_off = int(sg) * 16;

    float acc[8];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 8; ++e) acc[e] = 0.0f;

    for (int h = 0; h < H; ++h) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 8; ++e) c0[e] = 0.0f;
        const ulong qh_off = ulong(h * D + int(fn));
        #pragma clang loop unroll(disable)
        for (short kk = 0; kk < D; kk += 32) {
            #pragma clang loop unroll(full)
            for (short kh = 0; kh < 2; ++kh) {
                const short kd = kk + kh * 16;
                const device bfloat16_t* a0 = q + ulong(qr0) * ulong(H * D) + qh_off + ulong(kd);
                const device bfloat16_t* a1 = q + ulong(qr1) * ulong(H * D) + qh_off + ulong(kd);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[kh * 8 + j]     = k_bf[k_off + fm][fn + kd + j];
                    ct_b[kh * 8 + 4 + j] = k_bf[k_off + fm + 8][fn + kd + j];
                    ct_a[kh * 8 + j]     = a0[j];
                    ct_a[kh * 8 + 4 + j] = a1[j];
                }
            }
            op.run(ct_a, ct_b, c0);
        }
        const float w0 = w[ulong(qr0) * ulong(H) + ulong(h)];
        const float w1 = w[ulong(qr1) * ulong(H) + ulong(h)];
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            acc[0 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[0 + j]))) * w0));
            acc[4 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * w1));
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint q_loc = uint(fm) + uint(i) * 8u;
        if (q_loc >= n_q) continue;
        const uint q_glob = q_beg + q_loc;
        const int  vis_q  = (!kPaged) ? min(int(prm.P_max), vis_per_q[q_glob]) : vis_per_q[q_glob];
        device ushort* sc_row = scores_u16 + ulong(q_glob) * ulong(n_blks * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            const int loc_k = k_off + int(fn) + int(j);
            const int out_k = blk_base * 8 + loc_k;
            if (out_k < n_blks * 8) {
                const int b_i = row_blks[blk_base + (loc_k >> 3)];
                const ulong k_u = (b_i >= 0) ? (ulong(uint(b_i)) * 8ul + ulong(uint(loc_k & 7))) : ulong(~0ul);
                sc_row[out_k] = (b_i >= 0 && vis_q > 0 && k_u < ulong(uint(vis_q)))
                    ? bf16_ordered_exact(bfloat16_t(acc[i * 4 + j]))
                    : 0x007Fu;
            }
        }
    }
}

// ============================================================================
// TB-2 OPT-IN --opt-in-idx-turbo2 ROTATED-DOMAIN INDEXER SCORER (0 B SPILL!)
//   Reads SoA-128 2-bit Lloyd-Max indexer keys (32 B data + 2 B FP16 norm, 4,352 B/page)
//   across ALL 8 slabs (idx_page_slab_ptrs[4] + idx_page_slab_ptrs_hi[4]) directly in
//   rotated domain (rotates Q via 1-SG RHT-128 once per head -- ZERO key inverse-FWHT!).
//   Grid: (ceil(P / 32), B, 1), tpg = (32, 1, 1), 0 B AGX3 stack spill.
// ============================================================================
kernel void p5_turbo2_score_soa128(
    constant V41TurboIdxScoreArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    const uint k_base = tgid.x * 32u;
    if (b >= a.B || k_base >= a.P) return;

    const uint vis_b = (a.vis_per_req_ptr != 0ULL)
        ? min(a.P, uint(max(0, reinterpret_cast<device const int32_t*>(a.vis_per_req_ptr)[b])))
        : a.P;
    if (k_base >= vis_b) return;
    const uint p_stride = (a.P_stride > 0u) ? a.P_stride : a.P;

    const uint32_t eff_mb = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    device const uint16_t* active_slots = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
    const uint slot_id = (active_slots != nullptr) ? uint(active_slots[b]) : b;
    device const int32_t* pt_slot = (a.paged != 0u && a.page_table_ptr != 0ULL &&
                                     a.kv_src_idx < kNumKvSrcLayers && slot_id < eff_mb)
        ? (reinterpret_cast<device const int32_t*>(a.page_table_ptr)
           + (uint64_t(a.kv_src_idx) * eff_mb + slot_id) * kMaxPagesPerSeq)
        : nullptr;

    threadgroup float tg_k[32 * 128]; // 16.0 KiB exact TGMem for 32 rotated keys (<= 16 KiB VAL=1 safe!)
    const uint n_valid = min(32u, vis_b - k_base);

    // Phase 1: Unpack 32 SoA-128 2-bit keys directly into rotated-domain tg_k (ZERO key inv-FWHT!)
    #pragma clang loop unroll(disable)
    for (uint ki = 0u; ki < n_valid; ++ki) {
        const uint pos = k_base + ki;
        const uint lpage = pos >> 7;
        const uint row_in_pg = pos & 127u;
        int32_t phys = int32_t(lpage);
        if (a.paged != 0u) {
            phys = (pt_slot != nullptr && lpage < kMaxPagesPerSeq) ? pt_slot[lpage] : -1;
        }
        bool ok = (phys >= 0 && uint32_t(phys) < a.n_idx_pages_cap && a.idx_slab_shift < 32u);
        uint slab_id = 0u;
        uint pg_in_slb = 0u;
        if (ok) {
            slab_id   = (a.idx_slab_shift > 0u) ? (uint32_t(phys) >> a.idx_slab_shift) : 0u;
            pg_in_slb = (a.idx_slab_shift > 0u) ? (uint32_t(phys) & a.idx_slab_mask)   : uint32_t(phys);
            ok = (slab_id < 8u && a.idx_slabs[slab_id] != 0ULL);
        }
        if (ok) {
            device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.idx_slabs[slab_id]);
            device const uint32_t* data_u32 = reinterpret_cast<device const uint32_t*>(
                slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, kIdxTurbo2DataRowBytes));
            const float norm_f = float(*reinterpret_cast<device const half*>(
                slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, kIdxTurbo2DataRowBytes)));
            const uint w0 = data_u32[(lane < 16u) ? 0u : 1u];
            const uint w1 = data_u32[(lane < 16u) ? 2u : 3u];
            const uint w2 = data_u32[(lane < 16u) ? 4u : 5u];
            const uint w3 = data_u32[(lane < 16u) ? 6u : 7u];
            const uint sh = (lane & 15u) * 2u;
            const uint c0 = (w0 >> (sh & 31u)) & 3u;
            const uint c1 = (w1 >> (sh & 31u)) & 3u;
            const uint c2 = (w2 >> (sh & 31u)) & 3u;
            const uint c3 = (w3 >> (sh & 31u)) & 3u;
            if (a.unbiased != 0u) {
                tg_k[ki * 128u + 0u * 32u + lane] = kTurbo2UnbLut128[c0] * norm_f;
                tg_k[ki * 128u + 1u * 32u + lane] = kTurbo2UnbLut128[c1] * norm_f;
                tg_k[ki * 128u + 2u * 32u + lane] = kTurbo2UnbLut128[c2] * norm_f;
                tg_k[ki * 128u + 3u * 32u + lane] = kTurbo2UnbLut128[c3] * norm_f;
            } else {
                tg_k[ki * 128u + 0u * 32u + lane] = kTurbo2Lut128[c0] * norm_f;
                tg_k[ki * 128u + 1u * 32u + lane] = kTurbo2Lut128[c1] * norm_f;
                tg_k[ki * 128u + 2u * 32u + lane] = kTurbo2Lut128[c2] * norm_f;
                tg_k[ki * 128u + 3u * 32u + lane] = kTurbo2Lut128[c3] * norm_f;
            }
        } else {
            tg_k[ki * 128u + 0u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 1u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 2u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 3u * 32u + lane] = 0.0f;
        }
    }

    // Phase 2: Accumulate sum_{h=0..31} bf16(ReLU(bf16(R(q_h) . k_rot)) * w_h) -> bf16_ordered_exact
    device const bfloat16_t* q_b = reinterpret_cast<device const bfloat16_t*>(a.q_ptr)
        + uint64_t(b) * uint64_t(kIdxHeads * kIdxHeadDim);
    device const float* w_b = reinterpret_cast<device const float*>(a.w_ptr)
        + uint64_t(b) * uint64_t(kIdxHeads);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_scores_u16)
        + uint64_t(b) * uint64_t(p_stride);

    float acc_lane = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint h = 0u; h < kIdxHeads; ++h) {
        device const bfloat16_t* qh = q_b + uint64_t(h) * kIdxHeadDim;
        float q0 = float(qh[0u * 32u + lane]);
        float q1 = float(qh[1u * 32u + lane]);
        float q2 = float(qh[2u * 32u + lane]);
        float q3 = float(qh[3u * 32u + lane]);
        v41_turbo_rht128_fwd_sg(q0, q1, q2, q3, lane);
        const float wh = w_b[h];
        #pragma clang loop unroll(disable)
        for (uint ki = 0u; ki < n_valid; ++ki) {
            const float dp = q0 * tg_k[ki * 128u + 0u * 32u + lane]
                           + q1 * tg_k[ki * 128u + 1u * 32u + lane]
                           + q2 * tg_k[ki * 128u + 2u * 32u + lane]
                           + q3 * tg_k[ki * 128u + 3u * 32u + lane];
            const float s_tot = simd_sum(dp);
            if (lane == ki) {
                const float r_bf = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(s_tot))) * wh));
                acc_lane += r_bf;
            }
        }
    }
    if (lane < n_valid) {
        out_row[k_base + lane] = bf16_ordered_exact(bfloat16_t(acc_lane));
    }
}

// Companion 1-split hi-8 histogram + optional L20 block-max builder feeding exact p5_decode_multitg_m1/m2/sort_chron!
// Grid: (B, 1, 1), tpg = (256, 1, 1), 2.0 KiB TGMem, 0 B AGX3 stack spill.
kernel void p5_turbo2_build_hist_bmax(
    constant V41TurboIdxScoreArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint b = tgid;
    if (b >= a.B || a.out_scores_u16 == 0ULL || a.split_hist_ptr == 0ULL) return;
    const uint p_stride = (a.P_stride > 0u) ? a.P_stride : a.P;
    const uint vis_b = (a.vis_per_req_ptr != 0ULL)
        ? min(a.P, uint(max(0, reinterpret_cast<device const int32_t*>(a.vis_per_req_ptr)[b])))
        : a.P;
    device const uint16_t* sc_row = reinterpret_cast<device const uint16_t*>(a.out_scores_u16)
        + uint64_t(b) * uint64_t(p_stride);
    device uint32_t* sh_out = reinterpret_cast<device uint32_t*>(a.split_hist_ptr)
        + uint64_t(b) * 256ULL;

    threadgroup atomic_uint tg_hist[256];
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < vis_b; p += 256u) {
        const uint hi = uint(sc_row[p]) >> 8;
        atomic_fetch_add_explicit(&tg_hist[hi], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh_out[tid] = atomic_load_explicit(&tg_hist[tid], memory_order_relaxed);

    if (a.do_blocks != 0u && a.bmax_u16_ptr != 0ULL && a.split_bhist_ptr != 0ULL) {
        const uint blk_stride = (p_stride + 7u) >> 3;
        const uint n_blks_vis = (vis_b + 7u) >> 3;
        const uint latest_blk = (vis_b > 0u) ? ((vis_b - 1u) >> 3) : 0u;
        device uint16_t* bm_row = reinterpret_cast<device uint16_t*>(a.bmax_u16_ptr)
            + uint64_t(b) * uint64_t(blk_stride);
        device uint32_t* sbh_out = reinterpret_cast<device uint32_t*>(a.split_bhist_ptr)
            + uint64_t(b) * 256ULL;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint blk = tid; blk < n_blks_vis; blk += 256u) {
            uint16_t mx = 0x007Fu;
            if (a.force_latest != 0u && blk == latest_blk) {
                mx = 0xFF80u;
            } else {
                const uint base_p = blk << 3;
                const uint lim_p  = min(vis_b, base_p + 8u);
                for (uint p = base_p; p < lim_p; ++p) {
                    mx = max(mx, sc_row[p]);
                }
            }
            bm_row[blk] = mx;
            atomic_fetch_add_explicit(&tg_hist[uint(mx) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sbh_out[tid] = atomic_load_explicit(&tg_hist[tid], memory_order_relaxed);
    }
}

// Opt-in --opt-in-idx-turbo2 post-candidate scorer (L24/28/32/36) over candidate blocks [B, n_blks]
// Reads SoA-128 across ALL 8 slabs (lo[4]+hi[4]), writes [B, n_blks*8] uint16 for p5_index_select_rows_bf16_512!
// Grid: (ceil(n_blks / 4), B, 1), tpg = (32, 1, 1), exact 16,384 B TGMem (scalar valid_mask), 0 B AGX3 stack spill.
kernel void p5_turbo2_postcand_soa128(
    constant V41TurboIdxScoreArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    const uint blk_base = tgid.x * 4u;
    if (b >= a.B || blk_base >= a.n_blks || a.block_idx_ptr == 0ULL) return;

    const uint vis_b = (a.vis_per_req_ptr != 0ULL)
        ? min(a.P, uint(max(0, reinterpret_cast<device const int32_t*>(a.vis_per_req_ptr)[b])))
        : a.P;
    const uint n_blks_tg = min(4u, a.n_blks - blk_base);
    const uint n_keys = n_blks_tg * 8u;
    device const int32_t* blk_row = reinterpret_cast<device const int32_t*>(a.block_idx_ptr)
        + uint64_t(b) * uint64_t(a.n_blks);
    const uint32_t eff_mb = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    device const uint16_t* active_slots = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
    const uint slot_id = (active_slots != nullptr) ? uint(active_slots[b]) : b;
    device const int32_t* pt_slot = (a.paged != 0u && a.page_table_ptr != 0ULL &&
                                     a.kv_src_idx < kNumKvSrcLayers && slot_id < eff_mb)
        ? (reinterpret_cast<device const int32_t*>(a.page_table_ptr)
           + (uint64_t(a.kv_src_idx) * eff_mb + slot_id) * kMaxPagesPerSeq)
        : nullptr;

    threadgroup float tg_k[32 * 128];
    uint32_t valid_mask = 0u;

    #pragma clang loop unroll(disable)
    for (uint ki = 0u; ki < n_keys; ++ki) {
        const uint bi = blk_base + (ki >> 3);
        const int32_t blk_id = blk_row[bi];
        const int32_t pos = (blk_id >= 0) ? (blk_id * 8 + int32_t(ki & 7u)) : -1;
        bool ok = (pos >= 0 && uint32_t(pos) < vis_b && a.idx_slab_shift < 32u);
        uint slab_id = 0u, pg_in_slb = 0u, row_in_pg = 0u;
        if (ok) {
            const uint lpage = uint32_t(pos) >> 7;
            row_in_pg = uint32_t(pos) & 127u;
            int32_t phys = int32_t(lpage);
            if (a.paged != 0u) {
                phys = (pt_slot != nullptr && lpage < kMaxPagesPerSeq) ? pt_slot[lpage] : -1;
            }
            ok = (phys >= 0 && uint32_t(phys) < a.n_idx_pages_cap);
            if (ok) {
                slab_id   = (a.idx_slab_shift > 0u) ? (uint32_t(phys) >> a.idx_slab_shift) : 0u;
                pg_in_slb = (a.idx_slab_shift > 0u) ? (uint32_t(phys) & a.idx_slab_mask)   : uint32_t(phys);
                ok = (slab_id < 8u && a.idx_slabs[slab_id] != 0ULL);
            }
        }
        if (ok) valid_mask |= (1u << (ki & 31u));
        if (ok) {
            device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.idx_slabs[slab_id]);
            device const uint32_t* data_u32 = reinterpret_cast<device const uint32_t*>(
                slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, kIdxTurbo2DataRowBytes));
            const float norm_f = float(*reinterpret_cast<device const half*>(
                slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, kIdxTurbo2DataRowBytes)));
            const uint w0 = data_u32[(lane < 16u) ? 0u : 1u];
            const uint w1 = data_u32[(lane < 16u) ? 2u : 3u];
            const uint w2 = data_u32[(lane < 16u) ? 4u : 5u];
            const uint w3 = data_u32[(lane < 16u) ? 6u : 7u];
            const uint sh = (lane & 15u) * 2u;
            if (a.unbiased != 0u) {
                tg_k[ki * 128u + 0u * 32u + lane] = kTurbo2UnbLut128[(w0 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 1u * 32u + lane] = kTurbo2UnbLut128[(w1 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 2u * 32u + lane] = kTurbo2UnbLut128[(w2 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 3u * 32u + lane] = kTurbo2UnbLut128[(w3 >> (sh & 31u)) & 3u] * norm_f;
            } else {
                tg_k[ki * 128u + 0u * 32u + lane] = kTurbo2Lut128[(w0 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 1u * 32u + lane] = kTurbo2Lut128[(w1 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 2u * 32u + lane] = kTurbo2Lut128[(w2 >> (sh & 31u)) & 3u] * norm_f;
                tg_k[ki * 128u + 3u * 32u + lane] = kTurbo2Lut128[(w3 >> (sh & 31u)) & 3u] * norm_f;
            }
        } else {
            tg_k[ki * 128u + 0u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 1u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 2u * 32u + lane] = 0.0f;
            tg_k[ki * 128u + 3u * 32u + lane] = 0.0f;
        }
    }

    device const bfloat16_t* q_b = reinterpret_cast<device const bfloat16_t*>(a.q_ptr)
        + uint64_t(b) * uint64_t(kIdxHeads * kIdxHeadDim);
    device const float* w_b = reinterpret_cast<device const float*>(a.w_ptr)
        + uint64_t(b) * uint64_t(kIdxHeads);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_scores_u16)
        + uint64_t(b) * uint64_t(a.n_blks * 8u);

    float acc_lane = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint h = 0u; h < kIdxHeads; ++h) {
        device const bfloat16_t* qh = q_b + uint64_t(h) * kIdxHeadDim;
        float q0 = float(qh[0u * 32u + lane]);
        float q1 = float(qh[1u * 32u + lane]);
        float q2 = float(qh[2u * 32u + lane]);
        float q3 = float(qh[3u * 32u + lane]);
        v41_turbo_rht128_fwd_sg(q0, q1, q2, q3, lane);
        const float wh = w_b[h];
        #pragma clang loop unroll(disable)
        for (uint ki = 0u; ki < n_keys; ++ki) {
            const float dp = q0 * tg_k[ki * 128u + 0u * 32u + lane]
                           + q1 * tg_k[ki * 128u + 1u * 32u + lane]
                           + q2 * tg_k[ki * 128u + 2u * 32u + lane]
                           + q3 * tg_k[ki * 128u + 3u * 32u + lane];
            const float s_tot = simd_sum(dp);
            if (lane == ki) {
                const float r_bf = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(s_tot))) * wh));
                acc_lane += r_bf;
            }
        }
    }
    if (lane < n_keys) {
        out_row[blk_base * 8u + lane] = (((valid_mask >> (lane & 31u)) & 1u) != 0u)
            ? bf16_ordered_exact(bfloat16_t(acc_lane))
            : ushort(0x007Fu);
    }
}


// ============================================================================
// 6. NP-2 STREAMING VERIFY (Prof-K B>=8) + ZERO-SYNC GPU-INDIRECT FALLBACK
//    + qmask-CLUSTERED HEAD-TILED POST-CAND (matmul2d<16,32,32> / 16x16x32)
//    + blk_id-KEYED ORDER-INVARIANT select_512 (4,296 B TGMem, topk_sc_u16)
// ============================================================================
struct alignas(16) P5StreamVerifyParams {
    uint32_t B;                   // Active sequences in this wave/chunk
    uint32_t total_q_chunk;       // Total queries in this wave/chunk
    uint32_t R_uniform;           // Uniform R per seq when (flags & 1) == 0
    uint32_t q_base_off;          // Global query offset for wave/chunk (active & != 0!)
    uint32_t P_max;               // Max visible compressed key count across wave/chunk
    uint32_t n_strata;            // Pass-1 strata count (<= 16)
    uint32_t n_p1_splits;         // Pass-1 split count
    uint32_t S_K;                 // Pass-2 streaming split count (1..16)
    uint32_t gt_cap;              // >tau per-split ring capacity
    uint32_t eq_cap;              // ==tau per-split ring capacity (576 >= 512+64-1)
    uint32_t K_val;               // kIdxTopK (512)
    uint32_t K_blk;               // kCandTopKBlocks (2048)
    uint32_t bgt_cap;             // >tau_blk per-split ring capacity
    uint32_t beq_cap;             // ==tau_blk per-split ring capacity (2112 >= 2048+8-1)
    uint32_t force_latest;        // 1 on L20
    uint32_t kv_src_idx;          // 0..3 ({L2, L8, L14, L20})
    uint32_t flags;               // bit0=has_ragged, bit1=has_active_slots, bit2=use_bijective_hash
    uint32_t hash_seed;           // Seed for rt2_bijective_chunk_id
    uint32_t fb_sk;               // GPU-indirect fallback scorer SK
    uint32_t seq_base_off;        // Global sequence offset for wave/chunk
};
static_assert(sizeof(P5StreamVerifyParams) == 80u, "P5StreamVerifyParams must be 80 B");

struct alignas(16) P5TauV3Params {
    uint32_t S;
    uint32_t N;
    uint32_t P_max;
    uint32_t q_base_off;
    uint32_t flags;               // bit0=is_block, bit1=reset_ovf
    uint32_t _pad[3];
};
static_assert(sizeof(P5TauV3Params) == 32u, "P5TauV3Params must be 32 B");

struct alignas(16) P5MergeV3Params {
    uint32_t S;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t K_val;
    uint32_t sort_out;
    uint32_t q_base_off;
    uint32_t _pad0;
};
static_assert(sizeof(P5MergeV3Params) == 32u, "P5MergeV3Params must be 32 B");

struct alignas(16) P5OvfIndirectConfig {
    uint32_t score_gx;
    uint32_t score_gy;
    uint32_t score_gz;
    uint32_t m1_gx;
    uint32_t m1_gy;
    uint32_t m2_gx;
    uint32_t m2_gy;
    uint32_t sort_gx;
    uint32_t do_blocks;
    uint32_t _pad[3];
};
static_assert(sizeof(P5OvfIndirectConfig) == 48u, "P5OvfIndirectConfig must be 48 B");

struct P5IndirectArgs {
    uint32_t x;
    uint32_t y;
    uint32_t z;
};

struct alignas(16) P5QmaskGroupDesc {
    uint32_t q_start_loc;         // Chunk-local starting query index [0..S)
    uint32_t q_count;             // Number of queries in this group (1..16)
    uint32_t slot_id;             // StatePool slot_id for paged lookup (or linear seq idx)
    uint32_t P_seq;               // Max visible key count for this group (<= P)
};
static_assert(sizeof(P5QmaskGroupDesc) == 16u, "P5QmaskGroupDesc must be 16 B");

struct alignas(16) P5UnionParams {
    uint32_t B;
    uint32_t R_uniform;
    uint32_t S;
    uint32_t P;
    uint32_t n_blks;
    uint32_t max_u_blks;
    uint32_t num_groups;
    uint32_t group_size;          // Max group_size (1..16); per-group count in grp_desc[grp] when flags&1
    uint32_t u_thresh;
    uint32_t kv_src_idx;
    uint32_t q_base_off;
    uint32_t flags;               // bit0=use_grp_desc, bit1=shared_blocks_per_grp
};
static_assert(sizeof(P5UnionParams) == 48u, "P5UnionParams must be 48 B");

struct alignas(16) P5Select512V3Params {
    uint32_t S;
    uint32_t n_blks;
    uint32_t K_val;
    uint32_t q_base_off;
    uint32_t flags;               // bit0=has_q_blk_ctr, bit1=emit_topk_sc, bit2=shared_blocks
    uint32_t R_uniform;
    uint32_t block_q_base_off;    // Global row offset into block_idx (0 when packed per-chunk)
    uint32_t _pad0;
};
static_assert(sizeof(P5Select512V3Params) == 32u, "P5Select512V3Params must be 32 B");

// ============================================================================
// 6A. Prof-K Streaming Verify Pass 1A: Sample Scorer (Head-Tiled 16x32x32,
//     kDoBlocks, kPaged, kFuseHist, q_base_off + seq_base_off active, drop-q_beg h_val)
// ============================================================================
kernel void p5_verify_pass1_sample(
    const device bfloat16_t*         q             [[buffer(0)]],
    const device uchar*              keys_lin      [[buffer(1)]],
    const device float*              w             [[buffer(2)]],
    const device int*                vis_per_q     [[buffer(3)]],
    const device uint32_t*           seq_offsets   [[buffer(4)]],
    const device uint32_t*           seq_lens      [[buffer(5)]],
    const device uint16_t*           active_slots  [[buffer(6)]],
    constant P5StreamVerifyParams&   prm           [[buffer(7)]],
    device ushort*                   samp_scores   [[buffer(8)]],
    device ushort*                   samp_bmax     [[buffer(9)]],
    device atomic_uint*              samp_hi_hist  [[buffer(10)]],
    device atomic_uint*              samp_bhi_hist [[buffer(11)]],
    constant BatchedV41StatePool*    sp            [[buffer(12)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint split_id = tgid.x;
    const uint b        = tgid.y;
    if (b >= prm.B || split_id >= prm.n_p1_splits) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint b_glob     = prm.seq_base_off + b;
    const uint q0_loc     = has_ragged ? (seq_offsets[b_glob] - prm.q_base_off) : (b * prm.R_uniform);
    const uint R_b        = has_ragged ? seq_lens[b_glob] : prm.R_uniform;
    if (R_b == 0u || q0_loc >= prm.total_q_chunk) return;
    const uint slot = ((prm.flags & 2u) != 0u) ? uint(active_slots[b_glob]) : b_glob;

    int max_vis = 0;
    for (uint r = 0u; r < R_b; ++r) {
        if (q0_loc + r < prm.total_q_chunk) {
            max_vis = max(max_vis, vis_per_q[prm.q_base_off + q0_loc + r]);
        }
    }
    const int  P_seq         = min(int(prm.P_max), max_vis);
    const uint n_strata      = prm.n_strata;
    const uint samp_len      = n_strata * 64u;
    const uint samp_blks     = n_strata * 8u;
    const int  total_tiles   = max(1, (P_seq + 63) >> 6);
    const uint strata_per_sp = (n_strata + prm.n_p1_splits - 1u) / prm.n_p1_splits;
    const uint st_beg        = split_id * strata_per_sp;
    const uint st_end        = min(n_strata, st_beg + strata_per_sp);
    const uint stride        = max(1u, uint(total_tiles) / max(1u, n_strata));

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16,384 B

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const device uchar* lin_seq = (!kPaged && keys_lin != nullptr)
        ? (keys_lin + ulong(b_glob) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;
    const uint k_off = (sg & 1u) * 32u;

    for (uint st = st_beg; st < st_end; ++st) {
        if (int(st) >= total_tiles || P_seq <= 0) {
            for (uint r = (sg >> 1); r < R_b; r += 2u) {
                const uint q_loc = q0_loc + r;
                if (q_loc >= prm.total_q_chunk) break;
                if (fm == 0) {
                    device ushort* dst = samp_scores + ulong(q_loc) * ulong(samp_len) + ulong(st * 64u + k_off);
                    for (short tn = 0; tn < 2; ++tn)
                        for (short j = 0; j < 4; ++j) {
                            dst[tn * 16 + fn + j] = 0x007Fu;
                            if (kFuseHist) atomic_fetch_add_explicit(&samp_hi_hist[ulong(q_loc) * 256ul + 0u], 1u, memory_order_relaxed);
                        }
                    if (kDoBlocks && (fn & 4) == 0) {
                        device ushort* bdst = samp_bmax + ulong(q_loc) * ulong(samp_blks) + ulong(st * 8u + (k_off >> 3));
                        for (short tn = 0; tn < 2; ++tn) {
                            bdst[(tn * 16 + fn) >> 3] = 0x007Fu;
                            if (kFuseHist) atomic_fetch_add_explicit(&samp_bhi_hist[ulong(q_loc) * 256ul + 0u], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            continue;
        }
        // RT1-D2-15 binding fix: drop q_beg from h_val!
        const uint h_val = (stride > 1u) ? ((st * 2654435761u) % stride) : 0u;
        const int  tile  = min(total_tiles - 1, int(st * stride + h_val));
        const int  tg_n  = tile * 64;

        const device uchar* tile_keys = (tg_n < P_seq)
            ? p5_key_ptr(lin_seq, sp, prm.kv_src_idx, slot, tg_n)
            : nullptr;

        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < P_seq && tile_keys != nullptr) {
            const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const ushort sc_pair   = *reinterpret_cast<const device ushort*>(kp + 64 + half_d * 2);
            const float sc0        = p5_e8m0(uchar(sc_pair & 0xFFu));
            const float sc1        = p5_e8m0(uchar(sc_pair >> 8));
            const device uint* p4  = reinterpret_cast<const device uint*>(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = p4[g];
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 8 + 0]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc0));
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 8 + 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc0));
            }
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = p4[4 + g];
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 8 + 0]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc1));
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 8 + 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc1));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sn = tg_n + int(k_off);
        for (uint r = (sg >> 1); r < R_b; r += 2u) {
            const uint q_loc = q0_loc + r;
            if (q_loc >= prm.total_q_chunk) break;
            const uint q_glob = prm.q_base_off + q_loc;
            const int  vis_q  = max(0, min(P_seq, vis_per_q[q_glob]));
            const int  latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;

            const device bfloat16_t* qs = q + ulong(q_glob) * ulong(H * D);
            const device float*      ws = w + ulong(q_glob) * ulong(H);

            float4 acc_lo = float4(0.0f), acc_hi = float4(0.0f);
            #pragma clang loop unroll(full)
            for (int hh = 0; hh < 2; ++hh) {
                const int h_base = hh * 16;
                #pragma clang loop unroll(disable)
                for (int step = 0; step < 4; ++step) {
                    const short kk = short(step * 32);
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const vec<bfloat16_t, 4> vb00 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 0  + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb01 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 8  + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb10 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 16 + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb11 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 24 + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> va00 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm) * 128 + fn + kd);
                        const vec<bfloat16_t, 4> va01 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm + 8) * 128 + fn + kd);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_b[kh * 16 + 0  + j] = vb00[j];
                            ct_b[kh * 16 + 4  + j] = vb01[j];
                            ct_b[kh * 16 + 8  + j] = vb10[j];
                            ct_b[kh * 16 + 12 + j] = vb11[j];
                            ct_a[kh * 8 + j]       = va00[j];
                            ct_a[kh * 8 + 4 + j]   = va01[j];
                        }
                    }
                    if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
                }
                const float wa = ws[h_base + fm], wb = ws[h_base + fm + 8];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc_lo[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[j]))) * wa))
                               + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * wb));
                    acc_hi[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[8 + j]))) * wa))
                               + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[12 + j]))) * wb));
                }
            }

            device ushort* dst = samp_scores + ulong(q_loc) * ulong(samp_len) + ulong(st * 64u + k_off);
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float acc_v = (tn == 0) ? acc_lo[j] : acc_hi[j];
                    acc_v += simd_shuffle_xor(acc_v, ushort(2));
                    acc_v += simd_shuffle_xor(acc_v, ushort(4));
                    acc_v += simd_shuffle_xor(acc_v, ushort(16));
                    const int loc_k  = tn * 16 + fn + j;
                    const int p      = sn + loc_k;
                    const ushort k16 = (p < vis_q) ? bf16_ordered_exact(bfloat16_t(acc_v)) : 0x007Fu;
                    if (fm == 0) {
                        dst[loc_k] = k16;
                        if (kFuseHist) {
                            atomic_fetch_add_explicit(&samp_hi_hist[ulong(q_loc) * 256ul + ulong(uint(k16) >> 8)], 1u, memory_order_relaxed);
                        }
                        if (kDoBlocks) bmax4 = max(bmax4, k16);
                    }
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, ushort(1)));
                    if (fm == 0 && (fn & 4) == 0) {
                        const int blk_g = (sn + tn * 16 + fn) >> 3;
                        const ushort bv = (prm.force_latest != 0u && blk_g == latest_blk)
                            ? 0xFF80u
                            : ((blk_g <= latest_blk) ? bmax8 : 0x007Fu);
                        samp_bmax[ulong(q_loc) * ulong(samp_blks) + ulong(st * 8u + (k_off >> 3) + uint((tn * 16 + fn) >> 3))] = bv;
                        if (kFuseHist) {
                            atomic_fetch_add_explicit(&samp_bhi_hist[ulong(q_loc) * 256ul + ulong(uint(bv) >> 8)], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 6B. Prof-K Pass 1B: Exact Tau Extraction (Uses Fused Hi-8 Hist When kFuseHist)
// ============================================================================
kernel void p5_verify_pass1_tau(
    const device ushort*     samp_scores  [[buffer(0)]],
    device uint*             samp_hi_hist [[buffer(1)]],
    const device int*        vis_per_q    [[buffer(2)]],
    constant P5TauV3Params&  prm          [[buffer(3)]],
    device ushort*           tau_out      [[buffer(4)]],
    device atomic_uint*      ovf_flag_opt [[buffer(5)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_loc = tgid.x;
    if (q_loc >= prm.S) return;
    if ((prm.flags & 4u) != 0u) {
        if (tid < 256u) {
            samp_hi_hist[ulong(q_loc) * 256ul + ulong(tid)] = 0u;
        }
        return;
    }
    if ((prm.flags & 2u) != 0u && q_loc == 0u && tid == 0u && ovf_flag_opt != nullptr) {
        atomic_store_explicit(ovf_flag_opt, 0u, memory_order_relaxed);
    }
    const uint N     = prm.N;
    const int  vis_q = max(0, min(int(prm.P_max), vis_per_q[prm.q_base_off + q_loc]));
    if (N == 0u || vis_q <= 0) {
        if (tid == 0u) tau_out[q_loc] = 0x007Fu;
        return;
    }
    const bool is_block = ((prm.flags & 1u) != 0u);
    const uint vis_u    = uint(vis_q);
    const uint K_rank   = is_block
        ? p5_blk_sample_rank((vis_u + 7u) >> 3, N, kCandTopKBlocks)
        : p5_key_sample_rank(vis_u, N, kIdxTopK);

    const device ushort* row = samp_scores + ulong(q_loc) * ulong(N);
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[4];

    if (kFuseHist) {
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], samp_hi_hist[ulong(q_loc) * 256ul + ulong(tid)], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < N; i += 256u) {
            atomic_fetch_add_explicit(&hist[uint(row[i]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint acc = 0u, target_hi = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= K_rank) { target_hi = uint(b); break; }
            acc += c;
        }
        sh[0] = target_hi;
        sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];
    const uint rem    = K_rank - sh[1];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) {
        const uint v = uint(row[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, target_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= rem) { target_lo = uint(b); break; }
            acc += c;
        }
        tau_out[q_loc] = ushort((hi_bin << 8) | target_lo);
    }
}

// ============================================================================
// 6C. Prof-K Pass 2: Streaming Verify (EXACT 16,384 B TGMem Union!)
//     - Head-Tiled matmul2d<16,16,32> x2 (0% M-pad waste across R=1..16!)
//     - rt2_bijective_chunk_id (0 periodic modulo-S_K resonance)
//     - Ascending sg_half=0 < sg_half=1 eq/beq serialization via union
//     - Pigeonhole Exactness: ovf_flag |= 1u on gt/bgt_ovf, |= 2u ONLY on base+tot > cap!
// ============================================================================
union P5StreamVerifyPass2Tg {
    bfloat16_t k_bf[64][128]; // 16,384 B
    struct {
        uint eq_n[16][2];     //    128 B
        uint eq_base[16];     //     64 B
        uint beq_n[16][2];    //    128 B
        uint beq_base[16];    //     64 B
    } eq;
};
static_assert(sizeof(P5StreamVerifyPass2Tg) == 16384u, "P5StreamVerifyPass2Tg must be exact 16,384 B");

kernel void p5_verify_pass2_stream(
    const device bfloat16_t*         q            [[buffer(0)]],
    const device uchar*              keys_lin     [[buffer(1)]],
    const device float*              w            [[buffer(2)]],
    const device int*                vis_per_q    [[buffer(3)]],
    const device uint32_t*           seq_offsets  [[buffer(4)]],
    const device uint32_t*           seq_lens     [[buffer(5)]],
    const device uint16_t*           active_slots [[buffer(6)]],
    const device ushort*             tau_in       [[buffer(7)]],
    const device ushort*             tau_blk_in   [[buffer(8)]],
    constant P5StreamVerifyParams&   prm          [[buffer(9)]],
    device ushort*                   gt_ring_k    [[buffer(10)]],
    device int*                      gt_ring_i    [[buffer(11)]],
    device int*                      eq_ring_i    [[buffer(12)]],
    device uint*                     gt_cnt       [[buffer(13)]],
    device uint*                     eq_cnt       [[buffer(14)]],
    device atomic_uint*              ovf_flag     [[buffer(15)]],
    device ushort*                   bgt_ring_k   [[buffer(16)]],
    device int*                      bgt_ring_i   [[buffer(17)]],
    device int*                      beq_ring_i   [[buffer(18)]],
    device uint*                     bgt_cnt      [[buffer(19)]],
    device uint*                     beq_cnt      [[buffer(20)]],
    constant BatchedV41StatePool*    sp           [[buffer(21)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint split_id = tgid.x;
    const uint b        = tgid.y;
    if (b >= prm.B || split_id >= prm.S_K) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint b_glob     = prm.seq_base_off + b;
    const uint q0_loc     = has_ragged ? (seq_offsets[b_glob] - prm.q_base_off) : (b * prm.R_uniform);
    const uint R_b        = min(16u, has_ragged ? seq_lens[b_glob] : prm.R_uniform);
    if (R_b == 0u || q0_loc >= prm.total_q_chunk) return;
    const uint slot = ((prm.flags & 2u) != 0u) ? uint(active_slots[b_glob]) : b_glob;
    const uint S    = prm.total_q_chunk;
    const uint S_K  = prm.S_K;

    if (tid < R_b) {
        const uint ql = q0_loc + tid;
        if (ql < S) {
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(ql)), 0u, memory_order_relaxed);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(split_id) * ulong(S) + ulong(ql)), 0u, memory_order_relaxed);
            if (kDoBlocks) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(ql)), 0u, memory_order_relaxed);
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S) + ulong(ql)), 0u, memory_order_relaxed);
            }
        }
    }

    int max_vis = 0;
    for (uint r = 0u; r < R_b; ++r) {
        if (q0_loc + r < S) max_vis = max(max_vis, vis_per_q[prm.q_base_off + q0_loc + r]);
    }
    const int P_seq = min(int(prm.P_max), max_vis);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (P_seq <= 0) return;

    threadgroup P5StreamVerifyPass2Tg tg;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc_mul = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const device uchar* lin_seq = (!kPaged && keys_lin != nullptr)
        ? (keys_lin + ulong(b_glob) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;
    const uint sg_half = sg & 1u;
    const uint sg_pair = sg >> 1;
    const uint k_off   = sg_half * 32u;

    const uint total_tiles  = uint((P_seq + 63) >> 6);
    const uint total_chunks = (total_tiles + 3u) >> 2;
    const uint n_grps       = (total_chunks + S_K - 1u) / S_K;
    const bool use_bij      = ((prm.flags & 4u) != 0u);

    for (uint grp = 0u; grp < n_grps; ++grp) {
        const uint chunk = use_bij
            ? rt2_bijective_chunk_id(grp, split_id, S_K, prm.hash_seed)
            : (grp * S_K + split_id);
        if (chunk >= total_chunks) continue;
        const uint t0 = chunk * 4u;
        const uint t1 = min(total_tiles, t0 + 4u);

        for (uint tile = t0; tile < t1; ++tile) {
            const int tg_n = int(tile * 64u);
            const device uchar* tile_keys = (tg_n < P_seq)
                ? p5_key_ptr(lin_seq, sp, prm.kv_src_idx, slot, tg_n)
                : nullptr;

            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P_seq && tile_keys != nullptr) {
                const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
                const ushort sc_pair   = *reinterpret_cast<const device ushort*>(kp + 64 + half_d * 2);
                const float sc0        = p5_e8m0(uchar(sc_pair & 0xFFu));
                const float sc1        = p5_e8m0(uchar(sc_pair >> 8));
                const device uint* p4  = reinterpret_cast<const device uint*>(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = p4[g];
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 8 + 0]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc0));
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 8 + 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc0));
                }
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = p4[4 + g];
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + 32 + g * 8 + 0]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc1));
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + 32 + g * 8 + 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc1));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 16; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + int(k_off);
            uint eq_pack0 = 0u, eq_pack1 = 0u, beq_pack = 0u;
            uint r_slot = 0u;

            for (uint r = sg_pair; r < R_b; r += 2u, ++r_slot) {
                const uint q_loc = q0_loc + r;
                if (q_loc >= S) break;
                const uint q_glob = prm.q_base_off + q_loc;
                const int  vis_q  = max(0, min(P_seq, vis_per_q[q_glob]));
                if (sn >= vis_q) continue;

                const device bfloat16_t* qs = q + ulong(q_glob) * ulong(H * D);
                const device float*      ws = w + ulong(q_glob) * ulong(H);

                const ushort tau     = tau_in[q_loc];
                const ushort tau_blk = kDoBlocks ? tau_blk_in[q_loc] : 0xFFFFu;
                const int latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;

                uint eq_mask = 0u, beq_mask = 0u;
                #pragma clang loop unroll(disable)
                for (short tn = 0; tn < 2; ++tn) {
                    const uint k_base16 = k_off + uint(tn) * 16u;
                    float4 acc4 = float4(0.0f);
                    #pragma clang loop unroll(disable)
                    for (int hh = 0; hh < 2; ++hh) {
                        const int h_base = hh * 16;
                        #pragma clang loop unroll(disable)
                        for (int step = 0; step < 4; ++step) {
                            const short kk = short(step * 32);
                            #pragma clang loop unroll(full)
                            for (short kh = 0; kh < 2; ++kh) {
                                const short kd = kk + kh * 16;
                                const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_base16 + uint(fm)][fn + kd]);
                                const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_base16 + 8u + uint(fm)][fn + kd]);
                                const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm) * 128 + fn + kd);
                                const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm + 8) * 128 + fn + kd);
                                #pragma clang loop unroll(full)
                                for (short j = 0; j < 4; ++j) {
                                    ct_b[kh * 8 + j]     = vb0[j];
                                    ct_b[kh * 8 + 4 + j] = vb1[j];
                                    ct_a[kh * 8 + j]     = va0[j];
                                    ct_a[kh * 8 + 4 + j] = va1[j];
                                }
                            }
                            if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
                        }
                        const float wa = ws[h_base + fm], wb = ws[h_base + fm + 8];
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            acc4[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[j]))) * wa))
                                     + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * wb));
                        }
                    }

                    uint gt_m4 = 0u;
                    ushort4 k16_4 = ushort4(0x007Fu);
                    ushort bmax4 = 0x007Fu;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        float acc_v = acc4[j];
                        acc_v += simd_shuffle_xor(acc_v, ushort(2));
                        acc_v += simd_shuffle_xor(acc_v, ushort(4));
                        acc_v += simd_shuffle_xor(acc_v, ushort(16));
                        const int p = sn + tn * 16 + fn + j;
                        ushort k16 = 0x007Fu;
                        if (fm == 0 && p < vis_q) {
                            k16 = bf16_ordered_exact(bfloat16_t(acc_v));
                            if (k16 > tau) gt_m4 |= (1u << uint(j));
                            else if (k16 == tau && k16 > 0x007Fu) eq_mask |= (1u << uint(tn * 4 + j));
                            if (kDoBlocks) bmax4 = max(bmax4, k16);
                        }
                        k16_4[j] = k16;
                    }

                    ushort bmax8 = kDoBlocks ? max(bmax4, simd_shuffle_xor(bmax4, ushort(1))) : 0x007Fu;
                    if (fm == 0) {
                        const uint n_gt   = popcount(gt_m4);
                        const uint g_off1 = simd_shuffle_xor(n_gt, ushort(1));
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, ushort(8));
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(
                                    reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(q_loc)),
                                    g_tot, memory_order_relaxed);
                                if (g_base + g_tot > prm.gt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            uint dst_slot = g_base + ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(q_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.gt_cap);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j)
                                if ((gt_m4 & (1u << uint(j))) != 0u) {
                                    if (dst_slot < prm.gt_cap) {
                                        gt_ring_k[row_base + dst_slot] = k16_4[j];
                                        gt_ring_i[row_base + dst_slot] = sn + tn * 16 + fn + j;
                                    }
                                    ++dst_slot;
                                }
                        }
                        if (kDoBlocks) {
                            uint n_bgt = 0u;
                            int blk_val = -1;
                            if ((fn & 4) == 0) {
                                const int blk = (sn + tn * 16 + fn) >> 3;
                                if (blk <= latest_blk) {
                                    if (prm.force_latest != 0u && blk == latest_blk) bmax8 = 0xFF80u;
                                    if (bmax8 > tau_blk) { n_bgt = 1u; blk_val = blk; }
                                    else if (bmax8 == tau_blk && bmax8 > 0x007Fu) beq_mask |= (1u << uint(tn));
                                }
                            }
                            const uint bg_off8 = simd_shuffle_xor(n_bgt, ushort(8));
                            const uint bg_tot  = n_bgt + bg_off8;
                            if (bg_tot > 0u) {
                                uint bg_base = 0u;
                                if (fn == 0) {
                                    bg_base = atomic_fetch_add_explicit(
                                        reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(q_loc)),
                                        bg_tot, memory_order_relaxed);
                                    if (bg_base + bg_tot > prm.bgt_cap) atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                }
                                bg_base = simd_shuffle(bg_base, (lane & ~9u));
                                if (n_bgt != 0u) {
                                    const uint dst_slot = bg_base + ((lane & 8u) ? bg_off8 : 0u);
                                    const ulong brow_base = (ulong(q_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                                    if (dst_slot < prm.bgt_cap) {
                                        bgt_ring_k[brow_base + dst_slot] = bmax8;
                                        bgt_ring_i[brow_base + dst_slot] = blk_val;
                                    }
                                }
                            }
                        }
                    }
                }
                if (fm == 0) {
                    if (r_slot < 4u) eq_pack0 |= ((eq_mask & 0xFFu) << (r_slot * 8u));
                    else             eq_pack1 |= ((eq_mask & 0xFFu) << ((r_slot - 4u) * 8u));
                    if (kDoBlocks)   beq_pack |= ((beq_mask & 3u) << (r_slot * 2u));
                }
            }

            // k_bf is now DEAD -> union-alias tg.eq to serialize sg_half=0 < sg_half=1 ascending!
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                tg.eq.eq_n[tid][0] = 0u; tg.eq.eq_n[tid][1] = 0u;
                tg.eq.beq_n[tid][0] = 0u; tg.eq.beq_n[tid][1] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (fm == 0) {
                uint rs = 0u;
                for (uint r = sg_pair; r < R_b; r += 2u, ++rs) {
                    const uint em     = (rs < 4u) ? ((eq_pack0 >> (rs * 8u)) & 0xFFu) : ((eq_pack1 >> ((rs - 4u) * 8u)) & 0xFFu);
                    const uint n_eq   = popcount(em);
                    const uint e_pair = n_eq + simd_shuffle_xor(n_eq, ushort(1));
                    const uint e_tot  = e_pair + simd_shuffle_xor(e_pair, ushort(8));
                    if (fn == 0) tg.eq.eq_n[r][sg_half] = e_tot;
                    if (kDoBlocks) {
                        const uint bm      = (beq_pack >> (rs * 2u)) & 3u;
                        const uint n_beq   = popcount(bm);
                        const uint be_pair = n_beq + simd_shuffle_xor(n_beq, ushort(1));
                        const uint be_tot  = be_pair + simd_shuffle_xor(be_pair, ushort(8));
                        if (fn == 0) tg.eq.beq_n[r][sg_half] = be_tot;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < R_b) {
                const uint ql    = q0_loc + tid;
                const uint tot_e = tg.eq.eq_n[tid][0] + tg.eq.eq_n[tid][1];
                uint eb = prm.eq_cap;
                if (tot_e > 0u && ql < S) {
                    device atomic_uint* eq_p = reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(split_id) * ulong(S) + ulong(ql));
                    const uint cur = atomic_load_explicit(eq_p, memory_order_relaxed);
                    if (cur < prm.K_val) {
                        eb = atomic_fetch_add_explicit(eq_p, tot_e, memory_order_relaxed);
                        if (eb + tot_e > prm.eq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
                    }
                }
                tg.eq.eq_base[tid] = eb;

                if (kDoBlocks) {
                    const uint tot_b = tg.eq.beq_n[tid][0] + tg.eq.beq_n[tid][1];
                    uint bb = prm.beq_cap;
                    if (tot_b > 0u && ql < S) {
                        device atomic_uint* beq_p = reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S) + ulong(ql));
                        const uint cur = atomic_load_explicit(beq_p, memory_order_relaxed);
                        if (cur < prm.K_blk) {
                            bb = atomic_fetch_add_explicit(beq_p, tot_b, memory_order_relaxed);
                            if (bb + tot_b > prm.beq_cap) atomic_fetch_or_explicit(ovf_flag, 2u, memory_order_relaxed);
                        }
                    }
                    tg.eq.beq_base[tid] = bb;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (fm == 0) {
                uint rs = 0u;
                for (uint r = sg_pair; r < R_b; r += 2u, ++rs) {
                    const uint ql = q0_loc + r;
                    if (ql >= S) break;
                    const uint em     = (rs < 4u) ? ((eq_pack0 >> (rs * 8u)) & 0xFFu) : ((eq_pack1 >> ((rs - 4u) * 8u)) & 0xFFu);
                    const uint eb     = tg.eq.eq_base[r];
                    const uint n_eq   = popcount(em);
                    const uint e_off1 = simd_shuffle_xor(n_eq, ushort(1));
                    const uint e_pair = n_eq + e_off1;
                    const uint e_off8 = simd_shuffle_xor(e_pair, ushort(8));
                    if (em != 0u && eb < prm.eq_cap) {
                        uint dst_slot = eb + ((sg_half != 0u) ? tg.eq.eq_n[r][0] : 0u)
                                      + ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                        const ulong erow_base = (ulong(ql) * ulong(S_K) + ulong(split_id)) * ulong(prm.eq_cap);
                        for (short tn = 0; tn < 2; ++tn)
                            for (short j = 0; j < 4; ++j)
                                if ((em & (1u << uint(tn * 4 + j))) != 0u) {
                                    if (dst_slot < prm.eq_cap) eq_ring_i[erow_base + dst_slot] = sn + tn * 16 + fn + j;
                                    ++dst_slot;
                                }
                    }
                    if (kDoBlocks) {
                        const uint bm      = (beq_pack >> (rs * 2u)) & 3u;
                        const uint bb      = tg.eq.beq_base[r];
                        const uint n_beq   = popcount(bm);
                        const uint be_off1 = simd_shuffle_xor(n_beq, ushort(1));
                        const uint be_pair = n_beq + be_off1;
                        const uint be_off8 = simd_shuffle_xor(be_pair, ushort(8));
                        if (bm != 0u && bb < prm.beq_cap) {
                            uint dst_slot = bb + ((sg_half != 0u) ? tg.eq.beq_n[r][0] : 0u)
                                          + ((lane & 1u) ? be_off1 : 0u) + ((lane & 8u) ? be_off8 : 0u);
                            const ulong berow_base = (ulong(ql) * ulong(S_K) + ulong(split_id)) * ulong(prm.beq_cap);
                            for (short tn = 0; tn < 2; ++tn)
                                if ((bm & (1u << uint(tn))) != 0u) {
                                    if (dst_slot < prm.beq_cap) beq_ring_i[berow_base + dst_slot] = (sn + tn * 16 + fn) >> 3;
                                    ++dst_slot;
                                }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 6D. Prof-K Pass 3 Merge (<= 16,384 B TGMem! Emits BOTH out_idx AND out_sc!)
//     - Keys (K_MAX=512):   out_tg[512] + out_sc[512] + union(sp_g_off[257], tie_buf[256]) = 6,172 B!
//     - Blocks (K_MAX=2048): out_tg[2048] + out_sc[2048] + union(sp_g_off[257], tie_buf[256]) = 15,388 B!
//     (Mathematically exact: after 3-pass 24-bit prefix radix select, <= 256 unique uint32 indices share pref_hi!)
// ============================================================================
template <uint K_MAX>
struct P5Pass3Tg {
    uint        sp_g[256];       // 1,024 B
    union {
        uint    sp_g_off[257];   // 1,028 B
        int     tie_buf[256];    // 1,024 B (used only when total_gt >= K_val OR after sp_g_off consumed!)
    } aux;
    atomic_uint hist[256];       // 1,024 B
    uint        sh[6];           //    24 B
    int         out_tg[K_MAX];   // 4 * K_MAX
    ushort      out_sc[K_MAX];   // 2 * K_MAX
};
static_assert(sizeof(P5Pass3Tg<512u>)  <= 16384u, "P5Pass3Tg<512> must fit <= 16,384 B");
static_assert(sizeof(P5Pass3Tg<2048u>) <= 16384u, "P5Pass3Tg<2048> must fit <= 16,384 B");

template <uint K_MAX>
static inline void p5_verify_pass3_merge_impl(
    const device ushort*        gt_ring_k,
    const device int*           gt_ring_i,
    const device int*           eq_ring_i,
    const device uint*          gt_cnt,
    const device uint*          eq_cnt,
    const device ushort*        tau_in,
    constant P5MergeV3Params&   prm,
    device int*                 out_idx,
    device ushort*              out_sc_dev,
    threadgroup P5Pass3Tg<K_MAX>& tg,
    uint tid,
    uint q_id)
{
    const uint S      = prm.S;
    const uint S_K    = prm.S_K;
    const uint gt_cap = prm.gt_cap;
    const uint eq_cap = prm.eq_cap;
    const uint K_val  = prm.K_val;
    if (q_id >= S || S_K == 0u || S_K > 256u || K_val == 0u || K_val > K_MAX) return;

    threadgroup auto& sp_g   = tg.sp_g;
    threadgroup auto& hist   = tg.hist;
    threadgroup auto& sh     = tg.sh;
    threadgroup auto& out_tg = tg.out_tg;
    threadgroup auto& out_sc = tg.out_sc;

    if (tid < S_K) sp_g[tid] = min(gt_cap, gt_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < S_K; ++s) { tg.aux.sp_g_off[s] = acc; acc += sp_g[s]; }
        tg.aux.sp_g_off[S_K] = acc;
        sh[4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = sh[4];

    for (uint i = tid; i < K_val; i += 256u) {
        out_tg[i] = -1;
        out_sc[i] = 0x007Fu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong gt_qbase = ulong(q_id) * ulong(S_K) * ulong(gt_cap);
    const ulong eq_qbase = ulong(q_id) * ulong(S_K) * ulong(eq_cap);
    const ushort tau_q   = (tau_in != nullptr) ? tau_in[q_id] : 0x007Fu;

    if (total_gt >= K_val) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) atomic_fetch_add_explicit(&hist[uint(rk[i]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { target_hi = uint(b); break; }
                acc += c;
            }
            sh[0] = target_hi; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_bin = sh[0];
        const uint rem_hi = K_val - sh[1];

        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { target_lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_bin << 8) | target_lo;
            sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh   = sh[2];
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (K_val - sh[3]);

        // sp_g_off is unused in total_gt >= K_val branch -> tg.aux.tie_buf[256] is safe!
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if (v > thresh) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) {
                        out_tg[pos] = ri[i];
                        out_sc[pos] = ushort(v);
                    }
                } else if (v == thresh && max_ties > 0u) {
                    const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                    if (tp < 256u) tg.aux.tie_buf[tp] = ri[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (max_ties > 0u) {
            const uint n_ties_total = atomic_load_explicit(&hist[1], memory_order_relaxed);
            const uint cur_gt       = atomic_load_explicit(&hist[0], memory_order_relaxed);
            if (n_ties_total <= 256u) {
                if (tid == 0u) {
                    uint cur = cur_gt;
                    for (uint pick = 0u; pick < max_ties && cur < K_val && pick < n_ties_total; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < n_ties_total; ++j) if (tg.aux.tie_buf[j] < tg.aux.tie_buf[best]) best = j;
                        const int tmp = tg.aux.tie_buf[pick]; tg.aux.tie_buf[pick] = tg.aux.tie_buf[best]; tg.aux.tie_buf[best] = tmp;
                        out_tg[cur] = tg.aux.tie_buf[pick];
                        out_sc[cur] = ushort(thresh);
                        ++cur;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Full 32-bit 3-pass ascending radix select over ties == thresh (<= 256 unique indices share 24-bit prefix!)
                uint pref_hi = 0u, acc_below = 0u;
                for (uint pass = 0u; pass < 3u; ++pass) {
                    const uint shift = (3u - pass) * 8u;
                    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint s = 0u; s < S_K; ++s) {
                        const uint n = sp_g[s];
                        const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                        const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                        for (uint i = tid; i < n; i += 256u) {
                            if (uint(rk[i]) == thresh) {
                                const uint v = uint(ri[i]);
                                if (pass == 0u || (v >> ((shift + 8u) & 31u)) == pref_hi)
                                    atomic_fetch_add_explicit(&hist[(v >> (shift & 31u)) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u, tb = 255u;
                        const uint want = max_ties - acc_below;
                        for (uint b = 0u; b < 256u; ++b) {
                            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                            if (acc + c >= want) { tb = b; break; }
                            acc += c;
                        }
                        sh[0] = (pref_hi << 8) | tb;
                        sh[1] = acc_below + acc;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pref_hi = sh[0]; acc_below = sh[1];
                }
                if (tid == 0u) {
                    atomic_store_explicit(&hist[0], cur_gt, memory_order_relaxed);
                    atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint need_exact = max_ties - acc_below;
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v   = uint(ri[i]);
                            const uint h24 = v >> 8;
                            if (h24 < pref_hi) {
                                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                                if (pos < K_val) { out_tg[pos] = int(v); out_sc[pos] = ushort(thresh); }
                            } else if (h24 == pref_hi) {
                                const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                                if (tp < 256u) tg.aux.tie_buf[tp] = int(v);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint nt = min(256u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                    uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                    for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < nt; ++j) if (tg.aux.tie_buf[j] < tg.aux.tie_buf[best]) best = j;
                        const int tmp = tg.aux.tie_buf[pick]; tg.aux.tie_buf[pick] = tg.aux.tie_buf[best]; tg.aux.tie_buf[best] = tmp;
                        out_tg[cur] = tg.aux.tie_buf[pick];
                        out_sc[cur] = ushort(thresh);
                        ++cur;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint s = 0u; s < S_K; ++s) {
            const uint n      = sp_g[s];
            const uint base_o = tg.aux.sp_g_off[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                out_tg[base_o + i] = ri[i];
                out_sc[base_o + i] = rk[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // sp_g_off is now dead -> tg.aux.tie_buf[256] is safe to reuse below!
        const uint need_ties = K_val - total_gt;
        if (tid < S_K) sp_g[tid] = min(eq_cap, eq_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pref_hi = 0u, acc_below = 0u;
        bool under_fill = false;
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (3u - pass) * 8u;
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if (pass == 0u || (v >> ((shift + 8u) & 31u)) == pref_hi)
                        atomic_fetch_add_explicit(&hist[(v >> (shift & 31u)) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, tb = 256u;
                const uint want = need_ties - acc_below;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= want) { tb = b; break; }
                    acc += c;
                }
                sh[0] = tb;
                sh[1] = acc_below + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sh[0] == 256u) { under_fill = true; break; }
            pref_hi   = (pref_hi << 8) | sh[0];
            acc_below = sh[1];
        }

        if (under_fill) {
            if (tid == 0u) atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = ei[i]; out_sc[pos] = tau_q; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid == 0u) {
                atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint need_exact = need_ties - acc_below;
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v   = uint(ei[i]);
                    const uint h24 = v >> 8;
                    if (h24 < pref_hi) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < K_val) { out_tg[pos] = int(v); out_sc[pos] = tau_q; }
                    } else if (h24 == pref_hi) {
                        const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                        if (tp < 256u) tg.aux.tie_buf[tp] = int(v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(256u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tg.aux.tie_buf[j] < tg.aux.tie_buf[best]) best = j;
                    const int tmp = tg.aux.tie_buf[pick]; tg.aux.tie_buf[pick] = tg.aux.tie_buf[best]; tg.aux.tie_buf[best] = tmp;
                    out_tg[cur] = tg.aux.tie_buf[pick];
                    out_sc[cur] = tau_q;
                    ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (prm.sort_out != 0u) {
        uint pow2 = 1u;
        while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) {
            out_tg[i] = 0x7FFFFFFF;
            out_sc[i] = 0x007Fu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_tok_sc(out_tg, out_sc, pow2, tid, 256u);
    }

    const uint q_glob = prm.q_base_off + q_id;
    device int*    dst_i = out_idx    + ulong(q_glob) * ulong(K_val);
    device ushort* dst_s = out_sc_dev + ulong(q_glob) * ulong(K_val);
    for (uint i = tid; i < K_val; i += 256u) {
        dst_i[i] = out_tg[i];
        dst_s[i] = out_sc[i];
    }
}

kernel void p5_verify_pass3_merge_keys(
    const device ushort*       gt_ring_k   [[buffer(0)]],
    const device int*          gt_ring_i   [[buffer(1)]],
    const device int*          eq_ring_i   [[buffer(2)]],
    const device uint*         gt_cnt      [[buffer(3)]],
    const device uint*         eq_cnt      [[buffer(4)]],
    const device ushort*       tau_in      [[buffer(5)]],
    constant P5MergeV3Params&  prm         [[buffer(6)]],
    device int*                out_idx     [[buffer(7)]],
    device ushort*             topk_sc_u16 [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup P5Pass3Tg<512u> tg;
    p5_verify_pass3_merge_impl<512u>(gt_ring_k, gt_ring_i, eq_ring_i, gt_cnt, eq_cnt, tau_in, prm, out_idx, topk_sc_u16, tg, tid, tgid.x);
}

kernel void p5_verify_pass3_merge_blocks(
    const device ushort*       gt_ring_k     [[buffer(0)]],
    const device int*          gt_ring_i     [[buffer(1)]],
    const device int*          eq_ring_i     [[buffer(2)]],
    const device uint*         gt_cnt        [[buffer(3)]],
    const device uint*         eq_cnt        [[buffer(4)]],
    const device ushort*       tau_in        [[buffer(5)]],
    constant P5MergeV3Params&  prm           [[buffer(6)]],
    device int*                out_idx       [[buffer(7)]],
    device ushort*             blocks_sc_u16 [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup P5Pass3Tg<2048u> tg;
    p5_verify_pass3_merge_impl<2048u>(gt_ring_k, gt_ring_i, eq_ring_i, gt_cnt, eq_cnt, tau_in, prm, out_idx, blocks_sc_u16, tg, tid, tgid.x);
}

// ============================================================================
// 6E. Zero-CPU-Sync GPU-Indirect Overflow Fallback (Preserves NP-1 2-Deep CB!)
// ============================================================================
kernel void p5_write_ovf_indirect_args(
    const device uint32_t*          ovf_flag [[buffer(0)]],
    constant P5OvfIndirectConfig&   cfg      [[buffer(1)]],
    device P5IndirectArgs*          out_args [[buffer(2)]], // [7]: score, m1, m2, sort, bm1, bm2, bsort
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const bool fired  = (ovf_flag[0] != 0u);
    const bool fb_blk = fired && (cfg.do_blocks != 0u);
    out_args[0] = fired  ? P5IndirectArgs{cfg.score_gx, cfg.score_gy, cfg.score_gz} : P5IndirectArgs{0u, 0u, 0u};
    out_args[1] = fired  ? P5IndirectArgs{cfg.m1_gx,    cfg.m1_gy,    1u}           : P5IndirectArgs{0u, 0u, 0u};
    out_args[2] = fired  ? P5IndirectArgs{cfg.m2_gx,    cfg.m2_gy,    1u}           : P5IndirectArgs{0u, 0u, 0u};
    out_args[3] = fired  ? P5IndirectArgs{cfg.sort_gx,  1u,           1u}           : P5IndirectArgs{0u, 0u, 0u};
    out_args[4] = fb_blk ? P5IndirectArgs{cfg.m1_gx,    cfg.m1_gy,    1u}           : P5IndirectArgs{0u, 0u, 0u};
    out_args[5] = fb_blk ? P5IndirectArgs{cfg.m2_gx,    cfg.m2_gy,    1u}           : P5IndirectArgs{0u, 0u, 0u};
    out_args[6] = fb_blk ? P5IndirectArgs{cfg.sort_gx,  1u,           1u}           : P5IndirectArgs{0u, 0u, 0u};
}

union P5VerifyFallbackTgMem {
    bfloat16_t  k_bf[32][128];  //  8,192 B
    atomic_uint hist[16][256];  // 16,384 B
};
static_assert(sizeof(P5VerifyFallbackTgMem) == 16384u, "P5VerifyFallbackTgMem must be exact 16,384 B");

kernel void p5_verify_fallback_score_fusehist(
    const device bfloat16_t*         q            [[buffer(0)]],
    const device uchar*              keys_lin     [[buffer(1)]],
    const device float*              w            [[buffer(2)]],
    const device int*                vis_per_q    [[buffer(3)]],
    const device uint32_t*           seq_offsets  [[buffer(4)]],
    const device uint32_t*           seq_lens     [[buffer(5)]],
    const device uint16_t*           active_slots [[buffer(6)]],
    constant P5StreamVerifyParams&   prm          [[buffer(7)]],
    device ushort*                   scores_u16   [[buffer(8)]],
    device ushort*                   bmax_u16     [[buffer(9)]],
    device uint*                     split_hist   [[buffer(10)]],
    device uint*                     split_bhist  [[buffer(11)]],
    constant BatchedV41StatePool*    sp           [[buffer(12)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint sk_id = tgid.x;
    const uint b     = tgid.y;
    const uint SK    = prm.fb_sk;
    if (b >= prm.B || sk_id >= SK) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint b_glob     = prm.seq_base_off + b;
    const uint q0_loc     = has_ragged ? (seq_offsets[b_glob] - prm.q_base_off) : (b * prm.R_uniform);
    const uint R_b        = has_ragged ? seq_lens[b_glob] : prm.R_uniform;
    if (R_b == 0u || q0_loc >= prm.total_q_chunk) return;
    const uint slot = ((prm.flags & 2u) != 0u) ? uint(active_slots[b_glob]) : b_glob;

    const uint P_stride   = prm.P_max;
    const uint blk_stride = (P_stride + 7u) >> 3;
    int max_vis = 0;
    for (uint r = 0u; r < R_b; ++r)
        if (q0_loc + r < prm.total_q_chunk) max_vis = max(max_vis, vis_per_q[prm.q_base_off + q0_loc + r]);
    max_vis = min(max_vis, int(P_stride));

    threadgroup P5VerifyFallbackTgMem tg;
    const uint n_tiles = uint((max(0, max_vis) + 31) >> 5);
    const uint t_beg   = (n_tiles * sk_id) / SK;
    const uint t_end   = (n_tiles * (sk_id + 1u)) / SK;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const device uchar* lin_seq = (!kPaged && keys_lin != nullptr)
        ? (keys_lin + ulong(b_glob) * ulong(P_stride) * ulong(kIdxRowBytes))
        : nullptr;

    for (uint t = t_beg; t < t_end; ++t) {
        const uint k_base = t * 32u;
        const device uchar* tile_ptr = p5_key_ptr(lin_seq, sp, prm.kv_src_idx, slot, int(k_base));
        const uint k_loc = tid >> 2;
        const uint d_grp = tid & 3u;
        if (tile_ptr != nullptr && int(k_base + k_loc) < max_vis) {
            const device uchar* kp  = tile_ptr + ulong(k_loc) * ulong(kIdxRowBytes);
            const float sc          = p5_e8m0(kp[64u + d_grp]);
            const device ushort* pk = reinterpret_cast<const device ushort*>(kp + d_grp * 16u);
            for (uint g = 0u; g < 8u; ++g)
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(pk[g], sc));
        } else {
            for (uint g = 0u; g < 8u; ++g)
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < R_b; r += 4u) {
            const uint q_loc = q0_loc + r;
            if (q_loc >= prm.total_q_chunk) break;
            const uint q_glob = prm.q_base_off + q_loc;
            const int  vis_q  = max(0, min(int(P_stride), vis_per_q[q_glob]));
            if (int(k_base) >= vis_q) continue;
            const int latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;

            const device bfloat16_t* qs = q + ulong(q_glob) * ulong(H * D);
            const device float*      ws = w + ulong(q_glob) * ulong(H);

            float4 acc_lo = float4(0.0f), acc_hi = float4(0.0f);
            #pragma clang loop unroll(full)
            for (int hh = 0; hh < 2; ++hh) {
                const int h_base = hh * 16;
                #pragma clang loop unroll(disable)
                for (int step = 0; step < 4; ++step) {
                    const short kk = short(step * 32);
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const vec<bfloat16_t, 4> vb00 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[0  + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb01 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[8  + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb10 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[16 + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> vb11 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[24 + uint(fm)][fn + kd]);
                        const vec<bfloat16_t, 4> va00 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm) * 128 + fn + kd);
                        const vec<bfloat16_t, 4> va01 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm + 8) * 128 + fn + kd);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_b[kh * 16 + 0  + j] = vb00[j]; ct_b[kh * 16 + 4  + j] = vb01[j];
                            ct_b[kh * 16 + 8  + j] = vb10[j]; ct_b[kh * 16 + 12 + j] = vb11[j];
                            ct_a[kh * 8 + j]       = va00[j]; ct_a[kh * 8 + 4 + j]   = va01[j];
                        }
                    }
                    if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
                }
                const float wa = ws[h_base + fm], wb = ws[h_base + fm + 8];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc_lo[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[j]))) * wa))
                               + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * wb));
                    acc_hi[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[8 + j]))) * wa))
                               + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[12 + j]))) * wb));
                }
            }

            device ushort* sc_row = scores_u16 + ulong(q_loc) * ulong(P_stride);
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float acc_v = (tn == 0) ? acc_lo[j] : acc_hi[j];
                    acc_v += simd_shuffle_xor(acc_v, ushort(2));
                    acc_v += simd_shuffle_xor(acc_v, ushort(4));
                    acc_v += simd_shuffle_xor(acc_v, ushort(16));
                    const uint k_pos = k_base + uint(tn) * 16u + uint(fn) + uint(j);
                    const ushort k16 = (int(k_pos) < vis_q) ? bf16_ordered_exact(bfloat16_t(acc_v)) : 0x007Fu;
                    if (fm == 0 && k_pos < P_stride) {
                        sc_row[k_pos] = k16;
                        if (kDoBlocks) bmax4 = max(bmax4, k16);
                    }
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, ushort(1)));
                    if (fm == 0 && (fn & 4) == 0) {
                        const int blk = int(k_base + uint(tn) * 16u + uint(fn)) >> 3;
                        if (blk <= latest_blk) {
                            bmax_u16[ulong(q_loc) * ulong(blk_stride) + ulong(blk)] =
                                (prm.force_latest != 0u && blk == latest_blk) ? 0xFF80u : bmax8;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kFuseHist) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint shard = tid & 15u;
        for (uint r = 0u; r < R_b; ++r) {
            const uint q_loc = q0_loc + r;
            if (q_loc >= prm.total_q_chunk) break;
            const int vis_q = max(0, min(int(P_stride), vis_per_q[prm.q_base_off + q_loc]));
            const int p_beg = min(vis_q, int(t_beg * 32u));
            const int p_end = min(vis_q, int(t_end * 32u));
            for (uint i = tid; i < 4096u; i += 128u) atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device ushort* sc_row = scores_u16 + ulong(q_loc) * ulong(P_stride);
            for (int p = p_beg + int(tid); p < p_end; p += 128)
                atomic_fetch_add_explicit(&tg.hist[shard][uint(sc_row[p]) >> 8], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong sh_off = (ulong(q_loc) * ulong(SK) + ulong(sk_id)) * 256ul;
            for (uint i = tid; i < 256u; i += 128u) {
                uint sum_h = 0u;
                for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                split_hist[sh_off + i] = sum_h;
            }
            if (kDoBlocks) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 4096u; i += 128u) atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int n_vb  = (vis_q + 7) >> 3;
                const int b_beg = min(n_vb, int(t_beg * 4u));
                const int b_end = min(n_vb, int(t_end * 4u));
                const device ushort* bm_row = bmax_u16 + ulong(q_loc) * ulong(blk_stride);
                for (int blk = b_beg + int(tid); blk < b_end; blk += 128)
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bm_row[blk]) >> 8], 1u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 256u; i += 128u) {
                    uint sum_h = 0u;
                    for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                    split_bhist[sh_off + i] = sum_h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 6F. rt2_p5_build_union_qmask_clustered_t1 (EXACT 16,384 B TGMem <= 16 KiB!)
//     1/2/3-pass 6-bit MSD radix clustering (R<=6, R=7..12, R=13..16)
//     + distinct_mask_cnt > 400 fallback flag (mode=2 -> 16x16x32 4blk_skip!)
// ============================================================================
struct Rt2P5GateClusterTgMem {
    union {
        atomic_uint present[4096];    // 16,384 B (131,072 blocks = 1M ctx)
        struct {
            atomic_uint qm_hist[64];  //    256 B
            uint        qm_off[65];   //    260 B
            uint        hi_off[65];   //    260 B
            uint        mid_off[65];  //    260 B
            uint        sg_sums[8];   //     32 B
            uint        total_u;      //      4 B
        } r;
    } u;
};
static_assert(sizeof(Rt2P5GateClusterTgMem) == 16384u, "Rt2P5GateClusterTgMem must be exact 16,384 B");

static inline void rt2_radix_cluster_range(
    const device int*       in_blk,
    const device ushort*    in_qm,
    device int*             out_blk,
    device ushort*          out_qm,
    uint                    beg,
    uint                    end,
    uint                    shift,
    uint                    mask,
    uint                    tid,
    uint                    lane,
    uint                    sg,
    threadgroup Rt2P5GateClusterTgMem& tg)
{
    const uint n = end - beg;
    if (tid < 64u) atomic_store_explicit(&tg.u.r.qm_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256u) {
        const uint bin = (uint(in_qm[beg + i]) >> (shift & 31u)) & mask;
        atomic_fetch_add_explicit(&tg.u.r.qm_hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        const uint c    = atomic_load_explicit(&tg.u.r.qm_hist[tid], memory_order_relaxed);
        const uint excl = simd_prefix_exclusive_sum(c);
        const uint tot  = simd_sum(c);
        if (lane == 0u) tg.u.r.sg_sums[sg] = tot;
        tg.u.r.qm_off[tid] = excl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) tg.u.r.qm_off[tid] += tg.u.r.sg_sums[0];
    if (tid == 0u) tg.u.r.qm_off[64] = n;
    if (tid < 64u) atomic_store_explicit(&tg.u.r.qm_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256u) {
        const ushort qm = in_qm[beg + i];
        const uint bin  = (uint(qm) >> (shift & 31u)) & mask;
        const uint pos  = beg + tg.u.r.qm_off[bin] + atomic_fetch_add_explicit(&tg.u.r.qm_hist[bin], 1u, memory_order_relaxed);
        if (pos < end) {
            out_blk[pos] = in_blk[beg + i];
            out_qm[pos]  = qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

kernel void rt2_p5_build_union_qmask_clustered_t1(
    const device int*               block_idx         [[buffer(0)]],
    device atomic_uint*             qm_pair_slc       [[buffer(1)]],
    device int*                     u_blk_tmp         [[buffer(2)]],
    device ushort*                  u_qm_tmp          [[buffer(3)]],
    device int*                     u_blk_ids         [[buffer(4)]],
    device ushort*                  u_qmask           [[buffer(5)]],
    device uint*                    u_cnt             [[buffer(6)]],
    device uchar*                   group_mode        [[buffer(7)]],
    device uint*                    distinct_mask_cnt [[buffer(8)]],
    const device P5QmaskGroupDesc*  grp_desc          [[buffer(9)]],
    constant P5UnionParams&         prm               [[buffer(10)]],
    device uint*                    q_blk_ctr         [[buffer(11)]],
    uint grp  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (grp >= prm.num_groups) return;
    const uint tid          = sg * 32u + lane;
    const bool use_desc     = ((prm.flags & 1u) != 0u);
    const bool shared_blks  = ((prm.flags & 2u) != 0u);
    const uint s_base       = use_desc ? grp_desc[grp].q_start_loc : (grp * prm.group_size);
    const uint s_cnt        = use_desc ? min(16u, grp_desc[grp].q_count)
                                       : min(prm.group_size, (s_base < prm.S) ? (prm.S - s_base) : 0u);
    if (q_blk_ctr != nullptr) {
        for (uint ql = tid; ql < s_cnt; ql += 256u) {
            if (s_base + ql < prm.S) q_blk_ctr[s_base + ql] = 0u;
        }
    }
    const uint p_grp        = use_desc ? min(prm.P, grp_desc[grp].P_seq) : prm.P;
    const uint max_key_blks = min((p_grp + 7u) >> 3, 131072u);
    const uint n_words      = (max_key_blks + 31u) >> 5;
    if (s_cnt == 0u || max_key_blks == 0u) {
        if (tid == 0u) { u_cnt[grp] = 0u; group_mode[grp] = 0u; distinct_mask_cnt[grp] = 0u; }
        return;
    }

    threadgroup Rt2P5GateClusterTgMem tg;
    for (uint i = tid; i < n_words; i += 256u) atomic_store_explicit(&tg.u.present[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = shared_blks ? prm.n_blks : (s_cnt * prm.n_blks);
    for (uint i = tid; i < total; i += 256u) {
        const uint ql = shared_blks ? 0u : (i / prm.n_blks);
        const uint bi = shared_blks ? i  : (i - ql * prm.n_blks);
        const ulong row_idx = shared_blks ? ulong(grp) : ulong(prm.q_base_off + s_base + ql);
        const int blk = block_idx[row_idx * ulong(prm.n_blks) + ulong(bi)];
        if (blk >= 0 && uint(blk) < max_key_blks) {
            const uint ub = uint(blk);
            atomic_fetch_or_explicit(&tg.u.present[ub >> 5], 1u << (ub & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* u_cnt_atom = reinterpret_cast<device atomic_uint*>(u_cnt + grp);
    if (tid == 0u) atomic_store_explicit(u_cnt_atom, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint local_cnt = 0u;
    for (uint i = tid; i < n_words; i += 256u) local_cnt += popcount(atomic_load_explicit(&tg.u.present[i], memory_order_relaxed));
    local_cnt = simd_sum(local_cnt);
    if (lane == 0u) atomic_fetch_add_explicit(u_cnt_atom, local_cnt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint U = atomic_load_explicit(u_cnt_atom, memory_order_relaxed);
    if (U == 0u || U > prm.u_thresh || U > prm.max_u_blks) {
        if (tid == 0u) { u_cnt[grp] = 0u; group_mode[grp] = 0u; distinct_mask_cnt[grp] = 0u; }
        return;
    }

    const uint n_pairs = (min((prm.P + 7u) >> 3, 131072u) + 1u) >> 1;
    device atomic_uint* qmp = qm_pair_slc + ulong(grp) * ulong(n_pairs);
    for (uint w = tid; w < n_words; w += 256u) {
        const uint bits = atomic_load_explicit(&tg.u.present[w], memory_order_relaxed);
        if (bits != 0u) {
            const uint p_base = w << 4;
            for (uint k = 0u; k < 16u; ++k)
                if ((bits & (3u << (k * 2u))) != 0u && (p_base + k) < n_pairs)
                    atomic_store_explicit(&qmp[p_base + k], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint all_mask = (s_cnt >= 16u) ? 0xFFFFu : ((1u << (s_cnt & 31u)) - 1u);
    for (uint i = tid; i < total; i += 256u) {
        const uint ql = shared_blks ? 0u : (i / prm.n_blks);
        const uint bi = shared_blks ? i  : (i - ql * prm.n_blks);
        const ulong row_idx = shared_blks ? ulong(grp) : ulong(prm.q_base_off + s_base + ql);
        const int blk = block_idx[row_idx * ulong(prm.n_blks) + ulong(bi)];
        if (blk >= 0 && uint(blk) < max_key_blks) {
            const uint ub   = uint(blk);
            const uint qbit = shared_blks ? all_mask : (1u << (ql & 31u));
            atomic_fetch_or_explicit(&qmp[ub >> 1], qbit << ((ub & 1u) ? 16u : 0u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const ulong g_off = ulong(grp) * ulong(prm.max_u_blks);
    device int*    tmp_b = u_blk_tmp + g_off;
    device ushort* tmp_q = u_qm_tmp  + g_off;
    device int*    dst_b = u_blk_ids + g_off;
    device ushort* dst_q = u_qmask   + g_off;

    uint run = 0u;
    for (uint w_base = 0u; w_base < n_words; w_base += 256u) {
        const uint w       = w_base + tid;
        const uint bits    = (w < n_words) ? atomic_load_explicit(&tg.u.present[w], memory_order_relaxed) : 0u;
        const uint c       = popcount(bits);
        const uint sg_excl = simd_prefix_exclusive_sum(c);
        const uint sg_tot  = simd_sum(c);
        if (lane == 0u) dst_b[sg] = int(sg_tot);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint tg_excl = 0u;
        for (uint k = 0u; k < sg; ++k) tg_excl += uint(dst_b[k]);
        uint pos = run + tg_excl + sg_excl;
        uint m = bits;
        while (m != 0u) {
            const uint bit = uint(ctz(m));
            m &= (m - 1u);
            const uint blk = (w << 5) + bit;
            if (blk < max_key_blks && pos < U) {
                const uint packed = atomic_load_explicit(&qmp[blk >> 1], memory_order_relaxed);
                tmp_b[pos] = int(blk);
                tmp_q[pos] = ushort((blk & 1u) ? (packed >> 16) : (packed & 0xFFFFu));
                ++pos;
            }
        }
        for (uint k = 0u; k < 8u; ++k) run += uint(dst_b[k]);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Exact-qmask 1/2/3-level MSD 6-bit radix clustering
    if (s_cnt <= 6u) {
        rt2_radix_cluster_range(tmp_b, tmp_q, dst_b, dst_q, 0u, U, 0u, 63u, tid, lane, sg, tg);
    } else if (s_cnt <= 12u) {
        rt2_radix_cluster_range(tmp_b, tmp_q, dst_b, dst_q, 0u, U, 6u, 63u, tid, lane, sg, tg);
        if (tid <= 64u) tg.u.r.hi_off[tid] = tg.u.r.qm_off[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hb = 0u; hb < 64u; ++hb) {
            const uint b0 = tg.u.r.hi_off[hb];
            const uint b1 = tg.u.r.hi_off[hb + 1u];
            if (b1 - b0 <= 1u) continue;
            rt2_radix_cluster_range(dst_b, dst_q, tmp_b, tmp_q, b0, b1, 0u, 63u, tid, lane, sg, tg);
            for (uint i = b0 + tid; i < b1; i += 256u) { dst_b[i] = tmp_b[i]; dst_q[i] = tmp_q[i]; }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    } else {
        rt2_radix_cluster_range(tmp_b, tmp_q, dst_b, dst_q, 0u, U, 12u, 15u, tid, lane, sg, tg);
        if (tid <= 16u) tg.u.r.hi_off[tid] = tg.u.r.qm_off[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b12 = 0u; b12 < 16u; ++b12) {
            const uint h0 = tg.u.r.hi_off[b12];
            const uint h1 = tg.u.r.hi_off[b12 + 1u];
            if (h1 - h0 <= 1u) continue;
            rt2_radix_cluster_range(dst_b, dst_q, tmp_b, tmp_q, h0, h1, 6u, 63u, tid, lane, sg, tg);
            if (tid <= 64u) tg.u.r.mid_off[tid] = h0 + tg.u.r.qm_off[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b6 = 0u; b6 < 64u; ++b6) {
                const uint m0 = tg.u.r.mid_off[b6];
                const uint m1 = tg.u.r.mid_off[b6 + 1u];
                if (m1 - m0 <= 1u) {
                    if (m1 > m0 && tid == 0u) { dst_b[m0] = tmp_b[m0]; dst_q[m0] = tmp_q[m0]; }
                    continue;
                }
                rt2_radix_cluster_range(tmp_b, tmp_q, dst_b, dst_q, m0, m1, 0u, 63u, tid, lane, sg, tg);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    uint local_dm = 0u;
    for (uint i = tid; i < U; i += 256u) {
        if (i == 0u || dst_q[i] != dst_q[i - 1u]) ++local_dm;
    }
    local_dm = simd_sum(local_dm);
    if (lane == 0u) tg.u.r.sg_sums[sg] = local_dm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint d_tot = 0u;
        for (uint k = 0u; k < 8u; ++k) d_tot += tg.u.r.sg_sums[k];
        u_cnt[grp] = U;
        distinct_mask_cnt[grp] = d_tot;
        group_mode[grp] = (s_cnt > 6u && d_tot > 400u) ? 2u : 1u;
    }
}

// ============================================================================
// 6G. Head-Tiled Union Post-Cand Scorers (matmul2d<16,32,32> + 16x16x32 Fallback)
//     EXACT 8,256 B TGMem! NEVER uses illegal matmul2d<16,8,32>!
//     Binds per-query vis_per_q[s] capped to c_len_prior!
// ============================================================================
struct P5HeadTiledUnionTgMem {
    bfloat16_t          k_bf[32][128]; // 8,192 B
    const device uchar* blk_ptrs[4];   //    32 B
    int                 blk_ids[4];    //    16 B
    ushort              blk_qmask[4];  //     8 B
    uint                _pad[2];       //     8 B
};
static_assert(sizeof(P5HeadTiledUnionTgMem) == 8256u, "P5HeadTiledUnionTgMem must be 8,256 B");

kernel void rt2_p5_verify_postcand_headtiled_union_n32(
    const device bfloat16_t*        q          [[buffer(0)]],
    const device uchar*             keys_lin   [[buffer(1)]],
    const device float*             w          [[buffer(2)]],
    const device int*               u_blk_ids  [[buffer(3)]],
    const device ushort*            u_qmask    [[buffer(4)]],
    const device uint*              u_cnt      [[buffer(5)]],
    const device uchar*             group_mode [[buffer(6)]],
    const device P5QmaskGroupDesc*  grp_desc   [[buffer(7)]],
    const device int*               vis_per_q  [[buffer(8)]], // CAPPED to c_len_prior!
    constant BatchedV41StatePool*   sp         [[buffer(9)]],
    device ushort*                  out_scores [[buffer(10)]],
    device int*                     out_blks   [[buffer(11)]],
    device atomic_uint*             q_blk_ctr  [[buffer(12)]],
    constant P5UnionParams&         prm        [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint grp = tgid.y;
    if (grp >= prm.num_groups || group_mode[grp] != 1u) return;
    const uint U      = u_cnt[grp];
    const uint u_base = tgid.x * 4u;
    if (u_base >= U) return;

    const bool use_desc = ((prm.flags & 1u) != 0u);
    const uint s_base   = use_desc ? grp_desc[grp].q_start_loc : (grp * prm.group_size);
    const uint s_cnt    = use_desc ? min(16u, grp_desc[grp].q_count)
                                   : min(prm.group_size, (s_base < prm.S) ? (prm.S - s_base) : 0u);
    const uint slot_id  = use_desc ? grp_desc[grp].slot_id : grp;
    const uint p_grp    = use_desc ? min(prm.P, grp_desc[grp].P_seq) : prm.P;

    const uint tid = sg * 32u + lane;
    threadgroup P5HeadTiledUnionTgMem tg;

    if (tid < 4u) {
        const uint ui = u_base + tid;
        if (ui < U) {
            const int bid     = u_blk_ids[ulong(grp) * ulong(prm.max_u_blks) + ulong(ui)];
            tg.blk_ids[tid]   = bid;
            tg.blk_qmask[tid] = u_qmask[ulong(grp) * ulong(prm.max_u_blks) + ulong(ui)];
            const device uchar* lin_seq = (!kPaged && keys_lin != nullptr)
                ? (keys_lin + ulong(slot_id) * ulong(prm.P) * ulong(kIdxRowBytes))
                : nullptr;
            tg.blk_ptrs[tid] = (bid >= 0 && uint(bid) * 8u < p_grp)
                ? p5_key_ptr(lin_seq, sp, prm.kv_src_idx, slot_id, bid * 8)
                : nullptr;
        } else {
            tg.blk_ids[tid] = -1; tg.blk_qmask[tid] = 0u; tg.blk_ptrs[tid] = nullptr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_loc    = tid >> 2;
    const uint d_grp    = tid & 3u;
    const uint b_loc    = k_loc >> 3;
    const uint k_in_blk = k_loc & 7u;
    const device uchar* bptr = tg.blk_ptrs[b_loc];
    if (bptr != nullptr && uint(tg.blk_ids[b_loc]) * 8u + k_in_blk < p_grp) {
        const device uchar* kp  = bptr + ulong(k_in_blk) * ulong(kIdxRowBytes);
        const float sc          = p5_e8m0(kp[64u + d_grp]);
        const device ushort* pk = reinterpret_cast<const device ushort*>(kp + d_grp * 16u);
        for (uint g = 0u; g < 8u; ++g)
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(pk[g], sc));
    } else {
        for (uint g = 0u; g < 8u; ++g)
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_or = uint(tg.blk_qmask[0] | tg.blk_qmask[1] | tg.blk_qmask[2] | tg.blk_qmask[3]);
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (uint q_loc = sg; q_loc < s_cnt; q_loc += 4u) {
        const uint s = s_base + q_loc;
        if (s >= prm.S) break;
        if ((tile_or & (1u << q_loc)) == 0u) continue;
        const uint q_glob = prm.q_base_off + s;
        const uint vis_s  = uint(max(0, min(int(p_grp), vis_per_q[q_glob])));

        const device bfloat16_t* qs = q + ulong(q_glob) * ulong(kIdxHeads * kIdxHeadDim);
        const device float*      ws = w + ulong(q_glob) * ulong(kIdxHeads);

        float4 acc_lo = float4(0.0f), acc_hi = float4(0.0f);
        #pragma clang loop unroll(full)
        for (int hh = 0; hh < 2; ++hh) {
            const int h_base = hh * 16;
            #pragma clang loop unroll(disable)
            for (int step = 0; step < 4; ++step) {
                const short kk = short(step * 32);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const vec<bfloat16_t, 4> vb00 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[0  + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> vb01 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[8  + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> vb10 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[16 + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> vb11 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[24 + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> va00 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm) * 128 + fn + kd);
                    const vec<bfloat16_t, 4> va01 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (h_base + fm + 8) * 128 + fn + kd);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 16 + 0  + j] = vb00[j]; ct_b[kh * 16 + 4  + j] = vb01[j];
                        ct_b[kh * 16 + 8  + j] = vb10[j]; ct_b[kh * 16 + 12 + j] = vb11[j];
                        ct_a[kh * 8 + j]       = va00[j]; ct_a[kh * 8 + 4 + j]   = va01[j];
                    }
                }
                if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
            }
            const float wa = ws[h_base + fm], wb = ws[h_base + fm + 8];
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                acc_lo[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[j]))) * wa))
                           + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * wb));
                acc_hi[j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[8 + j]))) * wa))
                           + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[12 + j]))) * wb));
            }
        }

        uint bs0 = 0xFFFFFFFFu, bs1 = 0xFFFFFFFFu, bs2 = 0xFFFFFFFFu, bs3 = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint bl = 0u; bl < 4u; ++bl) {
            uint bs = 0xFFFFFFFFu;
            if (lane == 0u && ((uint(tg.blk_qmask[bl]) & (1u << q_loc)) != 0u) && tg.blk_ids[bl] >= 0) {
                const uint sl = atomic_fetch_add_explicit(&q_blk_ctr[s], 1u, memory_order_relaxed);
                if (sl < prm.n_blks) {
                    bs = sl;
                    out_blks[ulong(s) * ulong(prm.n_blks) + ulong(sl)] = tg.blk_ids[bl];
                }
            }
            const uint bsb = simd_broadcast_first(bs);
            if (bl == 0u) bs0 = bsb; else if (bl == 1u) bs1 = bsb; else if (bl == 2u) bs2 = bsb; else bs3 = bsb;
        }

        device ushort* sc_out = out_scores + ulong(s) * ulong(prm.n_blks * 8u);
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float acc_v = (tn == 0) ? acc_lo[j] : acc_hi[j];
                acc_v += simd_shuffle_xor(acc_v, ushort(2));
                acc_v += simd_shuffle_xor(acc_v, ushort(4));
                acc_v += simd_shuffle_xor(acc_v, ushort(16));
                if (fm == 0) {
                    const uint loc_k = uint(tn) * 16u + uint(fn) + uint(j);
                    const uint bl    = loc_k >> 3;
                    const uint sl    = (bl == 0u) ? bs0 : ((bl == 1u) ? bs1 : ((bl == 2u) ? bs2 : bs3));
                    if (sl < prm.n_blks) {
                        const bool valid = (uint(tg.blk_ids[bl]) * 8u + (loc_k & 7u)) < vis_s;
                        sc_out[sl * 8u + (loc_k & 7u)] = valid ? bf16_ordered_exact(bfloat16_t(acc_v)) : 0x007Fu;
                    }
                }
            }
    }
}

kernel void rt2_p5_verify_postcand_4blk_skip_n16(
    const device bfloat16_t*        q          [[buffer(0)]],
    const device uchar*             keys_lin   [[buffer(1)]],
    const device float*             w          [[buffer(2)]],
    const device int*               u_blk_ids  [[buffer(3)]],
    const device ushort*            u_qmask    [[buffer(4)]],
    const device uint*              u_cnt      [[buffer(5)]],
    const device uchar*             group_mode [[buffer(6)]],
    const device P5QmaskGroupDesc*  grp_desc   [[buffer(7)]],
    const device int*               vis_per_q  [[buffer(8)]],
    constant BatchedV41StatePool*   sp         [[buffer(9)]],
    device ushort*                  out_scores [[buffer(10)]],
    device int*                     out_blks   [[buffer(11)]],
    device atomic_uint*             q_blk_ctr  [[buffer(12)]],
    constant P5UnionParams&         prm        [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint grp = tgid.y;
    if (grp >= prm.num_groups || group_mode[grp] != 2u) return;
    const uint U      = u_cnt[grp];
    const uint u_base = tgid.x * 4u;
    if (u_base >= U) return;

    const bool use_desc = ((prm.flags & 1u) != 0u);
    const uint s_base   = use_desc ? grp_desc[grp].q_start_loc : (grp * prm.group_size);
    const uint s_cnt    = use_desc ? min(16u, grp_desc[grp].q_count)
                                   : min(prm.group_size, (s_base < prm.S) ? (prm.S - s_base) : 0u);
    const uint slot_id  = use_desc ? grp_desc[grp].slot_id : grp;
    const uint p_grp    = use_desc ? min(prm.P, grp_desc[grp].P_seq) : prm.P;

    const uint tid = sg * 32u + lane;
    threadgroup P5HeadTiledUnionTgMem tg;

    if (tid < 4u) {
        const uint ui = u_base + tid;
        if (ui < U) {
            const int bid     = u_blk_ids[ulong(grp) * ulong(prm.max_u_blks) + ulong(ui)];
            tg.blk_ids[tid]   = bid;
            tg.blk_qmask[tid] = u_qmask[ulong(grp) * ulong(prm.max_u_blks) + ulong(ui)];
            const device uchar* lin_seq = (!kPaged && keys_lin != nullptr)
                ? (keys_lin + ulong(slot_id) * ulong(prm.P) * ulong(kIdxRowBytes))
                : nullptr;
            tg.blk_ptrs[tid] = (bid >= 0 && uint(bid) * 8u < p_grp)
                ? p5_key_ptr(lin_seq, sp, prm.kv_src_idx, slot_id, bid * 8)
                : nullptr;
        } else {
            tg.blk_ids[tid] = -1; tg.blk_qmask[tid] = 0u; tg.blk_ptrs[tid] = nullptr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_loc    = tid >> 2;
    const uint d_grp    = tid & 3u;
    const uint b_loc    = k_loc >> 3;
    const uint k_in_blk = k_loc & 7u;
    const device uchar* bptr = tg.blk_ptrs[b_loc];
    if (bptr != nullptr && uint(tg.blk_ids[b_loc]) * 8u + k_in_blk < p_grp) {
        const device uchar* kp  = bptr + ulong(k_in_blk) * ulong(kIdxRowBytes);
        const float sc          = p5_e8m0(kp[64u + d_grp]);
        const device ushort* pk = reinterpret_cast<const device ushort*>(kp + d_grp * 16u);
        for (uint g = 0u; g < 8u; ++g)
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(pk[g], sc));
    } else {
        for (uint g = 0u; g < 8u; ++g)
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[k_loc][d_grp * 32u + g * 4u]) =
                vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_or = uint(tg.blk_qmask[0] | tg.blk_qmask[1] | tg.blk_qmask[2] | tg.blk_qmask[3]);
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc_mul = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (uint q_loc = sg; q_loc < s_cnt; q_loc += 4u) {
        const uint s = s_base + q_loc;
        if (s >= prm.S) break;
        if ((tile_or & (1u << q_loc)) == 0u) continue;
        const uint q_glob = prm.q_base_off + s;
        const uint vis_s  = uint(max(0, min(int(p_grp), vis_per_q[q_glob])));
        const device bfloat16_t* qs = q + ulong(q_glob) * ulong(kIdxHeads * kIdxHeadDim);
        const device float*      ws = w + ulong(q_glob) * ulong(kIdxHeads);
        device ushort* sc_out = out_scores + ulong(s) * ulong(prm.n_blks * 8u);

        for (uint half_t = 0u; half_t < 2u; ++half_t) {
            const uint b0   = half_t * 2u;
            const uint b1   = b0 + 1u;
            const bool own0 = ((uint(tg.blk_qmask[b0]) & (1u << q_loc)) != 0u) && tg.blk_ids[b0] >= 0;
            const bool own1 = ((uint(tg.blk_qmask[b1]) & (1u << q_loc)) != 0u) && tg.blk_ids[b1] >= 0;
            if (!own0 && !own1) continue;

            #pragma clang loop unroll(disable)
            for (int step = 0; step < 4; ++step) {
                const short kk = short(step * 32);
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[b0 * 8u + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[b0 * 8u + 8u + uint(fm)][fn + kd]);
                    const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + fm * 128 + fn + kd);
                    const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (fm + 8) * 128 + fn + kd);
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 8 + j] = vb0[j]; ct_b[kh * 8 + 4 + j] = vb1[j];
                        ct_a[kh * 8 + j] = va0[j]; ct_a[kh * 8 + 4 + j] = va1[j];
                    }
                }
                if (step == 0) op_mul.run(ct_a, ct_b, c0); else op.run(ct_a, ct_b, c0);
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const vec<bfloat16_t, 4> va2 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (16 + fm) * 128 + fn + kd);
                    const vec<bfloat16_t, 4> va3 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qs + (24 + fm) * 128 + fn + kd);
                    for (short j = 0; j < 4; ++j) { ct_a[kh * 8 + j] = va2[j]; ct_a[kh * 8 + 4 + j] = va3[j]; }
                }
                if (step == 0) op_mul.run(ct_a, ct_b, c1); else op.run(ct_a, ct_b, c1);
            }

            uint b_slot[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
            for (uint bl = 0u; bl < 2u; ++bl) {
                uint bs = 0xFFFFFFFFu;
                const bool own = (bl == 0u) ? own0 : own1;
                if (lane == 0u && own) {
                    const uint sl = atomic_fetch_add_explicit(&q_blk_ctr[s], 1u, memory_order_relaxed);
                    if (sl < prm.n_blks) {
                        bs = sl;
                        out_blks[ulong(s) * ulong(prm.n_blks) + ulong(sl)] = tg.blk_ids[b0 + bl];
                    }
                }
                b_slot[bl] = simd_broadcast_first(bs);
            }

            const float w0 = ws[fm], w8 = ws[fm + 8], w16 = ws[fm + 16], w24 = ws[fm + 24];
            for (short j = 0; j < 4; ++j) {
                const short e0 = j, e1 = 4 + j;
                float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                float acc_v = a0 + a1;
                acc_v += simd_shuffle_xor(acc_v, ushort(2));
                acc_v += simd_shuffle_xor(acc_v, ushort(4));
                acc_v += simd_shuffle_xor(acc_v, ushort(16));
                if (fm == 0) {
                    const uint loc_k = uint(fn) + uint(j);
                    const uint bl    = loc_k >> 3;
                    const uint sl    = b_slot[bl];
                    if (sl < prm.n_blks) {
                        const bool valid = (uint(tg.blk_ids[b0 + bl]) * 8u + (loc_k & 7u)) < vis_s;
                        sc_out[sl * 8u + (loc_k & 7u)] = valid ? bf16_ordered_exact(bfloat16_t(acc_v)) : 0x007Fu;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6H. rt2_p5_index_select_rows_bf16_512_blkid_det (EXACT 4,296 B TGMem!)
//     Order-invariant (k16 desc, token_idx asc) tie-break + chronological sort
//     + optional topk_sc_u16[M, 512] emission (R10-clean via flags bits!)
// ============================================================================
kernel void rt2_p5_index_select_rows_bf16_512_blkid_det(
    const device ushort*         scores_u16  [[buffer(0)]],
    const device int*            block_idx   [[buffer(1)]],
    const device uint*           q_blk_ctr   [[buffer(2)]],
    constant P5Select512V3Params& prm        [[buffer(3)]],
    device int*                  out_idx     [[buffer(4)]],
    device ushort*               topk_sc_u16 [[buffer(5)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint TPG  = 512u;
    constexpr uint BINS = 256u;
    const uint row = tgid.x;
    if (row >= prm.S || prm.n_blks > kCandTopKBlocks || prm.K_val != 512u) return;

    const bool has_ctr  = ((prm.flags & 1u) != 0u);
    const bool emit_sc  = ((prm.flags & 2u) != 0u);
    const bool sh_blks  = ((prm.flags & 4u) != 0u);
    const uint eff_blks = has_ctr ? min(prm.n_blks, q_blk_ctr[row]) : prm.n_blks;
    const uint n        = eff_blks * 8u;
    const uint K        = 512u;
    const uint k        = min(K, n);
    const uint q_glob   = prm.q_base_off + row;
    device int*    out_i = out_idx     + ulong(q_glob) * ulong(K);
    device ushort* out_s = topk_sc_u16 + ulong(q_glob) * ulong(K);
    if (k == 0u) {
        out_i[tid] = -1;
        if (emit_sc) out_s[tid] = 0x007Fu;
        return;
    }

    const device ushort* s = scores_u16 + ulong(row) * ulong(prm.n_blks * 8u);
    const uint blk_row_idx = sh_blks
        ? (row / max(1u, prm.R_uniform))
        : (prm.block_q_base_off + row);
    const device int* row_blks = block_idx + ulong(blk_row_idx) * ulong(prm.n_blks);

    threadgroup atomic_uint hist[BINS]; // 1,024 B
    threadgroup uint part[16];          //    64 B
    threadgroup uint pg[16];            //    64 B
    threadgroup uint pe[16];            //    64 B
    threadgroup uint found_bin;         //     4 B
    threadgroup uint found_above;       //     4 B
    threadgroup int    out_tok[512];    // 2,048 B
    threadgroup ushort out_sc[512];     // 1,024 B (total = 4,296 B!)

    const uint first = uint((ulong(n) * tid) / TPG);
    const uint last  = uint((ulong(n) * (tid + 1u)) / TPG);
    const uint cnt   = last - first;

    ushort reg_keys[32];
    for (uint j = 0u; j < cnt; ++j) reg_keys[j] = s[first + j];

    uint prefix = 0u, above = 0u;
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
        const uint shift = (p == 0u) ? 8u : 0u;
        if (tid < BINS) atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = uint(reg_keys[j]);
            if (p == 0u || (key >> 8) == prefix) {
                atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bin_id = 0u, local = 0u, incl = 0u;
        if (tid < BINS) {
            bin_id = 255u - tid;
            local  = atomic_load_explicit(hist + bin_id, memory_order_relaxed);
            incl   = simd_prefix_inclusive_sum(local);
            if (lane == 31u) part[sg] = incl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BINS) {
            uint before = incl - local;
            for (uint q = 0u; q < sg; ++q) before += part[q];
            const uint want = k - above;
            if (before < want && before + local >= want) {
                found_bin   = bin_id;
                found_above = before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr ushort kinf16 = 0x007Fu;
    const ushort thresh = ushort(prefix);
    const uint ties = (thresh == kinf16) ? 0u : (k - above);
    const uint lead = (K - k) + ((thresh == kinf16) ? (k - above) : 0u);

    uint ng = 0u, ne = 0u;
    for (uint j = 0u; j < cnt; ++j) {
        ng += (reg_keys[j] > thresh);
        ne += (reg_keys[j] == thresh);
    }
    const uint ig = simd_prefix_inclusive_sum(ng);
    const uint ie = simd_prefix_inclusive_sum(ne);
    if (lane == 31u) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, ne_total = 0u;
    for (uint q = 0u; q < sg; ++q) gb += pg[q];
    for (uint q = 0u; q < 16u; ++q) ne_total += pe[q];

    out_tok[tid] = -1;
    out_sc[tid]  = kinf16;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o = lead + gb;
    for (uint j = 0u; j < cnt; ++j) {
        if (reg_keys[j] > thresh) {
            const uint pos = first + j;
            const int  blk = row_blks[pos >> 3];
            if (blk >= 0 && o < K) {
                out_tok[o] = blk * 8 + int(pos & 7u);
                out_sc[o]  = reg_keys[j];
            }
            ++o;
        }
    }

    if (ties > 0u) {
        uint tok_prefix = 0u;
        uint tie_below  = 0u;
        const bool need_radix = (ne_total > ties);
        if (need_radix) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint shift = (3u - pass) * 8u;
                if (tid < BINS) atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < cnt; ++j) {
                    if (reg_keys[j] == thresh) {
                        const uint pos = first + j;
                        const int  blk = row_blks[pos >> 3];
                        if (blk >= 0) {
                            const uint tok = (uint(blk) << 3) | (pos & 7u);
                            if (pass == 0u || (tok >> ((shift + 8u) & 31u)) == tok_prefix) {
                                atomic_fetch_add_explicit(hist + ((tok >> (shift & 31u)) & 255u), 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint local = 0u, incl = 0u;
                if (tid < BINS) {
                    local = atomic_load_explicit(hist + tid, memory_order_relaxed);
                    incl  = simd_prefix_inclusive_sum(local);
                    if (lane == 31u) part[sg] = incl;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < BINS) {
                    uint before = incl - local;
                    for (uint q = 0u; q < sg; ++q) before += part[q];
                    const uint want = ties - tie_below;
                    if (before < want && before + local >= want) {
                        found_bin   = tid;
                        found_above = before;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tok_prefix = (tok_prefix << 8) | found_bin;
                tie_below += found_above;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid == 0u) atomic_store_explicit(&hist[0], lead + above, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < cnt; ++j) {
            if (reg_keys[j] == thresh) {
                const uint pos = first + j;
                const int  blk = row_blks[pos >> 3];
                if (blk >= 0) {
                    const uint tok = (uint(blk) << 3) | (pos & 7u);
                    if (!need_radix || tok <= tok_prefix) {
                        const uint slot = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (slot < K) {
                            out_tok[slot] = int(tok);
                            out_sc[slot]  = thresh;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p5_tg_bitonic_sort_tok_sc(out_tok, out_sc, K, tid, TPG);
    out_i[tid] = out_tok[tid];
    if (emit_sc) out_s[tid] = out_sc[tid];
}

constant bool kEnableB3WposProbe  [[function_constant(6)]]; // UP6-P9 / D4-W0-1: hardened PO-D4-05 v3 B3 R&D probe (strictly OFF by default!)
// === UP6-P9 BW1 & MERGE HELPERS ===
static inline void p5_tg_bitonic_sort_pair_asc(
    threadgroup int*    idx_tg,
    threadgroup ushort* sc_tg,
    uint n, uint tid, uint tpg
) {
    for (uint k = 2u; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < n; i += tpg) {
                const uint ixj = i ^ j;
                if (ixj > i && ixj < n) {
                    const int vi = idx_tg[i];
                    const int vj = idx_tg[ixj];
                    const bool asc = ((i & k) == 0u);
                    if ((asc && vi > vj) || (!asc && vi < vj)) {
                        idx_tg[i]   = vj;
                        idx_tg[ixj] = vi;
                        if (sc_tg != nullptr) {
                            const ushort si = sc_tg[i];
                            sc_tg[i]        = sc_tg[ixj];
                            sc_tg[ixj]      = si;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline ushort p5_bw1_exact_key_score(
    const device uchar*      kp,
    const device bfloat16_t* q_row,
    const device float*      w_row,
    threadgroup bfloat16_t   tg_k[128],
    threadgroup float        tg_h[32],
    uint tid
) {
    if (tid < 128u) {
        const uchar qb = kp[tid >> 1];
        const uint nib = (tid & 1u) ? (qb >> 4) : (qb & 0xFu);
        const float sc = p5_e8m0(kp[64u + (tid >> 5)]);
        const float sign = (nib & 8u) ? -1.0f : 1.0f;
        const uint m = nib & 7u;
        const float mag = (m == 0u) ? 0.0f : (m == 1u ? 0.5f : (m == 2u ? 1.0f : (m == 3u ? 1.5f : (m == 4u ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f))))));
        tg_k[tid] = bfloat16_t(sign * mag * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float dot = 0.0f;
        const device bfloat16_t* qh = q_row + ulong(tid) * 128ul;
        for (uint kk = 0u; kk < 128u; kk += 32u) {
            float c = 0.0f;
            for (uint d = 0u; d < 32u; ++d) {
                c += float(qh[kk + d]) * float(tg_k[kk + d]);
            }
            dot += c;
        }
        tg_h[tid] = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(dot))) * w_row[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort out = 0x007Fu;
    if (tid == 0u) {
        float h_sum = 0.0f;
        for (uint h = 0u; h < 32u; ++h) h_sum += tg_h[h];
        out = bf16_ordered_exact(bfloat16_t(h_sum));
    }
    return out;
}

static inline void p5_bw1_load_k_tile_swz4(
    threadgroup bfloat16_t k_bf[64][128],
    const device uchar*    tile_keys,
    int tg_n, int P_end, uint tid
) {
    const int key_local  = int(tid >> 1);
    const int half_d     = int(tid & 1);
    const int key_global = tg_n + key_local;
    const int swz4       = (key_local & 3) << 2;
    if (key_global < P_end && tile_keys != nullptr) {
        const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
        const ushort sc_pair   = *reinterpret_cast<const device ushort*>(kp + 64 + half_d * 2);
        const float sc0        = p5_e8m0(uchar(sc_pair & 0xFFu));
        const float sc1        = p5_e8m0(uchar(sc_pair >> 8));
        const device uint* p4  = reinterpret_cast<const device uint*>(kp + half_d * 32);
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint w32 = p4[g];
            const int c0_4 = (half_d * 16 + g * 2 + 0) ^ swz4;
            const int c1_4 = (half_d * 16 + g * 2 + 1) ^ swz4;
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc0));
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc0));
        }
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint w32 = p4[4 + g];
            const int c0_4 = (half_d * 16 + 8 + g * 2 + 0) ^ swz4;
            const int c1_4 = (half_d * 16 + 8 + g * 2 + 1) ^ swz4;
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c0_4 * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc1));
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][c1_4 * 4]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc1));
        }
    } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 16; ++g) {
            const int col4 = (half_d * 16 + g) ^ swz4;
            *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][col4 * 4]) =
                vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
    }
}

// ----------------------------------------------------------------------------
// Zero-sync BW1 counter/hist/ovf clear (MTLStageDispatch ONLY, zero Blit!)
// ----------------------------------------------------------------------------
kernel void p5_bw1_zero_counters(
    device uint* buf   [[buffer(0)]],
    constant uint& n_u [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n_u) buf[tid] = 0u;
}

// ----------------------------------------------------------------------------
// Zero-sync indirect dispatch argument writers (NO CPU stall on NP-1 2-deep CBs!)
// ----------------------------------------------------------------------------


kernel void p5_bw1_write_ovf_args(
    const device uint* ovf_per_q    [[buffer(0)]],
    constant uint&     M            [[buffer(1)]],
    device uint*       eq_ind_args  [[buffer(2)]], // [3] uint for p5_bw1_eq_bin_fallback
    device uint*       gt_ind_args  [[buffer(3)]], // [3] uint for p5_bw1_gt_ovf_fallback
    constant uint&     is_block     [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint gt_bit = (is_block != 0u) ? 2u : 1u;
    const uint eq_bit = (is_block != 0u) ? 8u : 4u;
    bool any_eq = false, any_gt = false;
    for (uint q = 0u; q < M; ++q) {
        const uint f = ovf_per_q[q];
        if ((f & eq_bit) != 0u) any_eq = true;
        if ((f & gt_bit) != 0u) any_gt = true;
    }
    eq_ind_args[0] = any_eq ? M : 0u; eq_ind_args[1] = any_eq ? 1u : 0u; eq_ind_args[2] = any_eq ? 1u : 0u;
    gt_ind_args[0] = any_gt ? M : 0u; gt_ind_args[1] = any_gt ? 1u : 0u; gt_ind_args[2] = any_gt ? 1u : 0u;
}

// ----------------------------------------------------------------------------
// Pass 3 variant for R=1 shared-KV emitting aligned [S, K_val] uint16 scores!
// ----------------------------------------------------------------------------
kernel void p5_prefill_pass3_merge_scores(
    const device ushort*    gt_ring_k  [[buffer(0)]],
    const device int*       gt_ring_i  [[buffer(1)]],
    const device int*       eq_ring_i  [[buffer(2)]],
    const device uint*      gt_cnt     [[buffer(3)]],
    const device uint*      eq_cnt     [[buffer(4)]],
    constant P5MergeParams& prm        [[buffer(5)]],
    device int*             out_idx    [[buffer(6)]],
    device ushort*          out_scores [[buffer(7)]],
    const device ushort*    tau_in     [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    const uint S    = prm.S;
    if (q_id >= S) return;

    const uint S_K    = prm.S_K;
    const uint gt_cap = prm.gt_cap;
    const uint eq_cap = prm.eq_cap;
    const uint K_val  = prm.K_val;
    if (S_K == 0u || S_K > 256u || K_val == 0u || K_val > 2048u) return;

    const ushort tau = (tau_in != nullptr) ? tau_in[q_id] : 0x007Fu;
    device int*    out_row = out_idx + ulong(q_id) * ulong(K_val);
    device ushort* sc_row  = out_scores + ulong(q_id) * ulong(K_val);

    threadgroup uint        sp_g[256];
    threadgroup uint        sh[6];
    threadgroup atomic_uint h_ctr[2];
    threadgroup union {
        uint                sp_g_off[257];
        atomic_uint         hist[256];
        int                 tie_buf[512];
    } scratch_u;
    threadgroup uint*        sp_g_off = scratch_u.sp_g_off;
    threadgroup atomic_uint* hist     = scratch_u.hist;
    threadgroup int*         tie_buf  = scratch_u.tie_buf;
    threadgroup int         out_tg[2048];
    threadgroup ushort      sc_tg[2048];

    if (tid < S_K) sp_g[tid] = min(gt_cap, gt_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < S_K; ++s) { sp_g_off[s] = acc; acc += sp_g[s]; }
        sp_g_off[S_K] = acc;
        sh[4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = sh[4];

    for (uint i = tid; i < K_val; i += 256u) { out_tg[i] = -1; sc_tg[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong gt_qbase = ulong(q_id) * ulong(S_K) * ulong(gt_cap);
    const ulong eq_qbase = ulong(q_id) * ulong(S_K) * ulong(eq_cap);

    if (total_gt >= K_val) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u)
                atomic_fetch_add_explicit(&hist[uint(rk[i]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { hi = uint(b); break; }
                acc += c;
            }
            sh[0] = hi; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_byte = sh[0];
        const uint rem_hi  = K_val - sh[1];
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint kv = uint(rk[i]);
                if ((kv >> 8) == hi_byte) atomic_fetch_add_explicit(&hist[kv & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_byte << 8) | lo; sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh = sh[2];
        const uint max_ties = K_val - sh[3];
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const ushort kv = rk[i];
                if (uint(kv) > thresh) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = ri[i]; sc_tg[pos] = kv; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sh[5] = min(K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cur_gt = sh[5];
        if (max_ties > 0u && cur_gt < K_val) {
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                for (uint i = tid; i < n; i += 256u) {
                    if (uint(rk[i]) == thresh) atomic_fetch_add_explicit(&hist[(uint(ri[i]) >> 24) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t3 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= max_ties) { t3 = b; break; }
                    acc += c;
                }
                sh[0] = t3; sh[1] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b3 = sh[0];
            const uint rem2 = max_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                for (uint i = tid; i < n; i += 256u) {
                    if (uint(rk[i]) == thresh && ((uint(ri[i]) >> 24) & 255u) == b3)
                        atomic_fetch_add_explicit(&hist[(uint(ri[i]) >> 16) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[2] = (b3 << 8) | t2; sh[3] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[2];
            const uint rem1 = max_ties - sh[3];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                for (uint i = tid; i < n; i += 256u) {
                    if (uint(rk[i]) == thresh && (uint(ri[i]) >> 16) == hi16)
                        atomic_fetch_add_explicit(&hist[(uint(ri[i]) >> 8) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1; sh[3] = sh[1] + acc;
                atomic_store_explicit(&h_ctr[0], cur_gt, memory_order_relaxed);
                atomic_store_explicit(&h_ctr[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = max_ties - sh[3];
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                for (uint i = tid; i < n; i += 256u) {
                    if (uint(rk[i]) == thresh) {
                        const uint v = uint(ri[i]);
                        const uint hi24 = v >> 8;
                        if (hi24 < idx_hi24) {
                            const uint pos = atomic_fetch_add_explicit(&h_ctr[0], 1u, memory_order_relaxed);
                            if (pos < K_val) { out_tg[pos] = int(v); sc_tg[pos] = ushort(thresh); }
                        } else if (hi24 == idx_hi24) {
                            const uint tp = atomic_fetch_add_explicit(&h_ctr[1], 1u, memory_order_relaxed);
                            if (tp < 512u) tie_buf[tp] = int(v);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&h_ctr[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&h_ctr[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur] = tie_buf[pick];
                    sc_tg[cur] = ushort(thresh);
                    ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const uint base_o = sp_g_off[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) { out_tg[base_o + i] = ri[i]; sc_tg[base_o + i] = rk[i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint need_ties = K_val - total_gt;
        if (tid < S_K) sp_g[tid] = min(eq_cap, eq_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
            for (uint i = tid; i < n; i += 256u)
                atomic_fetch_add_explicit(&hist[(uint(ei[i]) >> 24) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, t3 = 256u;
            for (uint b = 0u; b < 256u; ++b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= need_ties) { t3 = b; break; }
                acc += c;
            }
            sh[0] = t3; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b3 = sh[0];
        if (b3 == 256u) {
            if (tid == 0u) atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = ei[i]; sc_tg[pos] = tau; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint rem2 = need_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if (((v >> 24) & 255u) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[2] = (b3 << 8) | t2; sh[3] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[2];
            const uint rem1 = need_ties - sh[3];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1; sh[3] = sh[1] + acc;
                atomic_store_explicit(&h_ctr[0], total_gt, memory_order_relaxed);
                atomic_store_explicit(&h_ctr[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = need_ties - sh[3];
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    const uint hi24 = v >> 8;
                    if (hi24 < idx_hi24) {
                        const uint pos = atomic_fetch_add_explicit(&h_ctr[0], 1u, memory_order_relaxed);
                        if (pos < K_val) { out_tg[pos] = int(v); sc_tg[pos] = tau; }
                    } else if (hi24 == idx_hi24) {
                        const uint tp = atomic_fetch_add_explicit(&h_ctr[1], 1u, memory_order_relaxed);
                        if (tp < 512u) tie_buf[tp] = int(v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&h_ctr[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&h_ctr[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur] = tie_buf[pick];
                    sc_tg[cur] = tau;
                    ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (prm.sort_out != 0u) {
        uint pow2 = 1u; while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) { out_tg[i] = 0x7FFFFFFF; sc_tg[i] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_pair_asc(out_tg, sc_tg, pow2, tid, 256u);
    }
    for (uint i = tid; i < K_val; i += 256u) { out_row[i] = out_tg[i]; sc_row[i] = sc_tg[i]; }
}

// ----------------------------------------------------------------------------
// BW1 KV-Tile-Outer Pass 1A: Read each strata tile ONCE across all M queries!
// Grid: (n_p1_splits, 1, 1), tpg: (128, 1, 1)
// ----------------------------------------------------------------------------
template <bool DO_BLOCKS>
kernel void p5_bw1_p1_sample_impl(
    const device bfloat16_t*      q           [[buffer(0)]],
    const device uchar*           keys        [[buffer(1)]],
    const device float*           w           [[buffer(2)]],
    constant P5Bw1Params&         prm         [[buffer(3)]],
    device ushort*                samp_scores [[buffer(4)]], // [M, n_strata*64]
    device ushort*                samp_bmax   [[buffer(5)]], // [M, n_strata*8]
    constant BatchedV41StatePool* sp          [[buffer(6)]],
    const device int*             vis_per_q   [[buffer(7)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const int M           = int(prm.M);
    const int P_beg       = int(prm.P_beg);
    const int P_end       = int(prm.P_end);
    const int P_span      = max(0, P_end - P_beg);
    const int total_tiles = (P_span + 63) / 64;
    const int n_strata    = int(prm.n_strata);
    const int stride      = (n_strata > 0) ? max(1, total_tiles / n_strata) : 1;
    const int samp_len    = n_strata * 64;
    const int samp_blks   = n_strata * 8;
    const int n_qblks     = (M + 31) / 32;
    const int k_off       = int(sg) * 16;

    const short qid   = short(lane >> 2);
    const short fm    = short((qid & 4) | ((lane >> 1) & 3));
    const short fn    = short(((qid & 2) | (lane & 1)) * 4);
    const short fm_s4 = (fm & 3) << 2;

    threadgroup bfloat16_t k_bf[64][128]; // 16.000 KiB swz4!

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (int st = int(tgid.x); st < n_strata; st += int(prm.n_p1_splits)) {
        const uint h_val = (stride > 1) ? ((uint(st) * 2654435761u) % uint(stride)) : 0u;
        const int  tile  = (total_tiles > 0) ? min(total_tiles - 1, st * stride + int(h_val)) : 0;
        const int  tg_n  = P_beg + tile * 64;
        const device uchar* tile_keys = (st < total_tiles && tg_n < P_end)
            ? p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, tg_n)
            : nullptr;
        p5_bw1_load_k_tile_swz4(k_bf, tile_keys, tg_n, P_end, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int qb = 0; qb < n_qblks; ++qb) {
            const int q_beg = qb * 32;
            const int q_end = min(M, q_beg + 32);
            const int sn    = tg_n + k_off;
            if (st >= total_tiles || sn >= P_end) {
                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int s = q_beg + tm * 16 + fm + i * 8;
                        if (s >= q_end) continue;
                        device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                        for (short j = 0; j < 4; ++j) dst[fn + j] = 0x007Fu;
                        if constexpr (DO_BLOCKS) {
                            if ((fn & 4) == 0)
                                samp_bmax[ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3) + (fn >> 3))] = 0x007Fu;
                        }
                    }
                continue;
            }
            int qrow[2][2];
            #pragma clang loop unroll(full)
            for (short tm = 0; tm < 2; ++tm)
                for (short i = 0; i < 2; ++i)
                    qrow[tm][i] = min(q_beg + tm * 16 + fm + i * 8, max(q_beg, q_end - 1));

            float acc[2][8];
            #pragma clang loop unroll(full)
            for (short a = 0; a < 2; ++a)
                for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

            for (int h = 0; h < H; ++h) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                const ulong qh_off = ulong(h * D + fn);
                #pragma clang loop unroll(disable)
                for (short kk = 0; kk < D; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const short kb_col = (((fn + kd) >> 2) ^ fm_s4) << 2;
                        const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * ulong(H * D) + qh_off + ulong(kd);
                        const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * ulong(H * D) + qh_off + ulong(kd);
                        const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + fm][kb_col]);
                        const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + fm + 8][kb_col]);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_b[kh * 8 + j]     = vb0[j];
                            ct_b[kh * 8 + 4 + j] = vb1[j];
                            ct_a[kh * 8 + j]     = a00[j];
                            ct_a[kh * 8 + 4 + j] = a01[j];
                        }
                    }
                    op.run(ct_a, ct_b, c0);
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * ulong(H * D) + qh_off + ulong(kd);
                        const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * ulong(H * D) + qh_off + ulong(kd);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_a[kh * 8 + j]     = a10[j];
                            ct_a[kh * 8 + 4 + j] = a11[j];
                        }
                    }
                    op.run(ct_a, ct_b, c1);
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const float w0 = w[ulong(qrow[0][i]) * ulong(H) + h];
                    const float w1 = w[ulong(qrow[1][i]) * ulong(H) + h];
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const short e = i * 4 + j;
                        acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                        acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (short tm = 0; tm < 2; ++tm)
                for (short i = 0; i < 2; ++i) {
                    const int s = q_beg + tm * 16 + fm + i * 8;
                    if (s >= q_end) continue;
                    const int vis_s = ((prm.flags & 2u) != 0u && vis_per_q != nullptr)
                        ? max(0, min(P_end, vis_per_q[s])) : P_end;
                    const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                    device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                    ushort bmax4 = 0x007Fu;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const int p = sn + fn + j;
                        const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j])) : 0x007Fu;
                        dst[fn + j] = k16;
                        if constexpr (DO_BLOCKS) bmax4 = max(bmax4, k16);
                    }
                    if constexpr (DO_BLOCKS) {
                        const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                        if ((fn & 4) == 0) {
                            const int blk_g = (sn + fn) >> 3;
                            const bool valid = (blk_g <= latest_blk);
                            samp_bmax[ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3) + (fn >> 3))] =
                                ((prm.flags & 1u) != 0u && blk_g == latest_blk) ? 0xFF80u : (valid ? bmax8 : 0x007Fu);
                        }
                    }
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("p5_bw1_p1_sample_noblocks")]]
kernel void p5_bw1_p1_sample_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*, constant P5Bw1Params&,
    device ushort*, device ushort*, constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);
template [[host_name("p5_bw1_p1_sample_blocks")]]
kernel void p5_bw1_p1_sample_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*, constant P5Bw1Params&,
    device ushort*, device ushort*, constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);

// ----------------------------------------------------------------------------
// BW1 KV-Tile-Outer Pass 2: Load k_bf[64][128] ONCE per tile across ALL M queries!
// Per-query global gt_ring/bgt_ring (cap=16,384) + 256-bin eq_idx_hist/beq_idx_hist.
// Grid: (S_K=160, 1, 1), tpg: (128, 1, 1) -> 1.00 exact wave on M5 Ultra!
// ----------------------------------------------------------------------------
template <bool DO_BLOCKS>
kernel void p5_bw1_p2_stream_impl(
    const device bfloat16_t*      q            [[buffer(0)]],
    const device uchar*           keys         [[buffer(1)]],
    const device float*           w            [[buffer(2)]],
    const device ushort*          tau_in       [[buffer(3)]],
    const device ushort*          tau_blk_in   [[buffer(4)]],
    constant P5Bw1Params&         prm          [[buffer(5)]],
    device ushort*                gt_ring_k    [[buffer(6)]],
    device int*                   gt_ring_i    [[buffer(7)]],
    device int*                   eq_ring_i    [[buffer(8)]],
    device atomic_uint*           gt_cnt       [[buffer(9)]],  // [M * 32] 128 B cacheline-padded!
    device atomic_uint*           eq_cnt       [[buffer(10)]], // [M * 32]
    device atomic_uint*           eq_idx_hist  [[buffer(11)]], // [M * 256]
    device atomic_uint*           ovf_per_q    [[buffer(12)]], // [M]
    device ushort*                bgt_ring_k   [[buffer(13)]],
    device int*                   bgt_ring_i   [[buffer(14)]],
    device int*                   beq_ring_i   [[buffer(15)]],
    device atomic_uint*           bgt_cnt      [[buffer(16)]], // [M * 32]
    device atomic_uint*           beq_cnt      [[buffer(17)]], // [M * 32]
    device atomic_uint*           beq_idx_hist [[buffer(18)]], // [M * 256]
    constant BatchedV41StatePool* sp           [[buffer(19)]],
    const device int*             vis_per_q    [[buffer(20)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const int M           = int(prm.M);
    const int P_beg       = int(prm.P_beg);
    const int P_end       = int(prm.P_end);
    const int P_span      = max(0, P_end - P_beg);
    const int total_tiles = (P_span + 63) / 64;
    const int n_qblks     = (M + 31) / 32;
    const int S_K         = int(prm.S_K);
    const int gt_cap      = int(prm.gt_cap);
    const int eq_cap      = int(prm.eq_cap);
    const int k_off       = int(sg) * 16;
    const uint hist_shift = (prm.flags >> 8) & 31u;
    const bool has_vis    = ((prm.flags & 2u) != 0u && vis_per_q != nullptr);

    const short qid   = short(lane >> 2);
    const short fm    = short((qid & 4) | ((lane >> 1) & 3));
    const short fn    = short(((qid & 2) | (lane & 1)) * 4);
    const short fm_s4 = (fm & 3) << 2;

    threadgroup bfloat16_t k_bf[64][128]; // 16.000 KiB swz4!

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (int tile = int(tgid.x); tile < total_tiles; tile += S_K) {
        const int tg_n = P_beg + tile * 64;
        const device uchar* tile_keys = (tg_n < P_end)
            ? p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, tg_n)
            : nullptr;
        p5_bw1_load_k_tile_swz4(k_bf, tile_keys, tg_n, P_end, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sn = tg_n + k_off;
        if (sn < P_end) {
            for (int qb = 0; qb < n_qblks; ++qb) {
                const int q_beg = qb * 32;
                const int q_end = min(M, q_beg + 32);
                int qrow[2][2];
                ushort tau_reg[2][2];
                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int sr = q_beg + tm * 16 + fm + i * 8;
                        qrow[tm][i] = min(sr, max(q_beg, q_end - 1));
                        tau_reg[tm][i] = (sr < q_end) ? tau_in[sr] : 0xFFFFu;
                    }

                float acc[2][8];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const ulong qh_off = ulong(h * D + fn);
                    #pragma clang loop unroll(disable)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const short kb_col = (((fn + kd) >> 2) ^ fm_s4) << 2;
                            const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * ulong(H * D) + qh_off + ulong(kd);
                            const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * ulong(H * D) + qh_off + ulong(kd);
                            const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + fm][kb_col]);
                            const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + fm + 8][kb_col]);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_b[kh * 8 + j]     = vb0[j];
                                ct_b[kh * 8 + 4 + j] = vb1[j];
                                ct_a[kh * 8 + j]     = a00[j];
                                ct_a[kh * 8 + 4 + j] = a01[j];
                            }
                        }
                        op.run(ct_a, ct_b, c0);
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * ulong(H * D) + qh_off + ulong(kd);
                            const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * ulong(H * D) + qh_off + ulong(kd);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a[kh * 8 + j]     = a10[j];
                                ct_a[kh * 8 + 4 + j] = a11[j];
                            }
                        }
                        op.run(ct_a, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * ulong(H) + h];
                        const float w1 = w[ulong(qrow[1][i]) * ulong(H) + h];
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const short e = i * 4 + j;
                            acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                            acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                        }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int s = q_beg + tm * 16 + fm + i * 8;
                        if (s >= q_end) continue;
                        const int vis_s = has_vis ? max(0, min(P_end, vis_per_q[s])) : P_end;
                        const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                        const ushort tau = tau_reg[tm][i];
                        uint gt_mask = 0u, eq_mask = 0u;
                        ushort bmax4 = 0x007Fu;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int p = sn + fn + j;
                            if (p < vis_s) {
                                const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                if (k16 > tau) gt_mask |= (1u << uint(j));
                                else if (k16 == tau) eq_mask |= (1u << uint(j));
                                if constexpr (DO_BLOCKS) bmax4 = max(bmax4, k16);
                            }
                        }
                        const uint n_gt   = popcount(gt_mask);
                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_off8 = simd_shuffle_xor(n_gt + g_off1, 8u);
                        const uint g_tot  = (n_gt + g_off1) + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&gt_cnt[uint(s) * 32u], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) atomic_fetch_or_explicit(&ovf_per_q[s], 1u, memory_order_relaxed);
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            uint dst = g_base + ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong rb = ulong(s) * ulong(gt_cap);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                if ((gt_mask & (1u << uint(j))) != 0u) {
                                    if (int(dst) < gt_cap) {
                                        gt_ring_k[rb + dst] = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                        gt_ring_i[rb + dst] = sn + fn + j;
                                    }
                                    ++dst;
                                }
                            }
                        }
                        const uint n_eq   = popcount(eq_mask);
                        const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                        const uint e_off8 = simd_shuffle_xor(n_eq + e_off1, 8u);
                        const uint e_tot  = (n_eq + e_off1) + e_off8;
                        if (e_tot > 0u) {
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                if ((eq_mask & (1u << uint(j))) != 0u) {
                                    const uint p_rel = uint((sn + fn + j) - P_beg);
                                    const uint sh_safe = hist_shift & 31u;
                                    const uint bin = min(255u, p_rel >> sh_safe);
                                    atomic_fetch_add_explicit(&eq_idx_hist[uint(s) * 256u + bin], 1u, memory_order_relaxed);
                                }
                            }
                            uint e_base = 0u;
                            if (fn == 0) {
                                e_base = atomic_fetch_add_explicit(&eq_cnt[uint(s) * 32u], e_tot, memory_order_relaxed);
                                if (int(e_base + e_tot) > eq_cap) atomic_fetch_or_explicit(&ovf_per_q[s], 4u, memory_order_relaxed);
                            }
                            e_base = simd_shuffle(e_base, (lane & ~9u));
                            uint dst = e_base + ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                            const ulong erb = ulong(s) * ulong(eq_cap);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                if ((eq_mask & (1u << uint(j))) != 0u) {
                                    if (int(dst) < eq_cap) eq_ring_i[erb + dst] = sn + fn + j;
                                    ++dst;
                                }
                            }
                        }
                        if constexpr (DO_BLOCKS) {
                            const ushort tau_blk = tau_blk_in[s];
                            ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                            uint n_bgt = 0u, n_beq = 0u;
                            int blk_val = -1;
                            if ((fn & 4) == 0) {
                                const int blk = (sn + fn) >> 3;
                                if (blk <= latest_blk) {
                                    if ((prm.flags & 1u) != 0u && blk == latest_blk) bmax8 = 0xFF80u;
                                    if (bmax8 > tau_blk) { n_bgt = 1u; blk_val = blk; }
                                    else if (bmax8 == tau_blk) { n_beq = 1u; blk_val = blk; }
                                }
                            }
                            const uint bg_off8 = simd_shuffle_xor(n_bgt, 8u);
                            const uint bg_tot  = n_bgt + bg_off8;
                            if (bg_tot > 0u) {
                                uint bg_base = 0u;
                                if (fn == 0) {
                                    bg_base = atomic_fetch_add_explicit(&bgt_cnt[uint(s) * 32u], bg_tot, memory_order_relaxed);
                                    if (int(bg_base + bg_tot) > int(prm.bgt_cap)) atomic_fetch_or_explicit(&ovf_per_q[s], 2u, memory_order_relaxed);
                                }
                                bg_base = simd_shuffle(bg_base, (lane & ~9u));
                                if (n_bgt != 0u) {
                                    const uint dst = bg_base + ((lane & 8u) ? bg_off8 : 0u);
                                    const ulong brb = ulong(s) * ulong(prm.bgt_cap);
                                    if (int(dst) < int(prm.bgt_cap)) {
                                        bgt_ring_k[brb + dst] = bmax8;
                                        bgt_ring_i[brb + dst] = blk_val;
                                    }
                                }
                            }
                            const uint be_off8 = simd_shuffle_xor(n_beq, 8u);
                            const uint be_tot  = n_beq + be_off8;
                            if (be_tot > 0u) {
                                if (n_beq != 0u) {
                                    const uint b_rel = uint(blk_val - (P_beg >> 3));
                                    const uint bsh_safe = ((hist_shift >= 3u) ? (hist_shift - 3u) : 0u) & 31u;
                                    const uint bbin = min(255u, b_rel >> bsh_safe);
                                    atomic_fetch_add_explicit(&beq_idx_hist[uint(s) * 256u + bbin], 1u, memory_order_relaxed);
                                }
                                uint be_base = 0u;
                                if (fn == 0) {
                                    be_base = atomic_fetch_add_explicit(&beq_cnt[uint(s) * 32u], be_tot, memory_order_relaxed);
                                    if (int(be_base + be_tot) > int(prm.beq_cap)) atomic_fetch_or_explicit(&ovf_per_q[s], 8u, memory_order_relaxed);
                                }
                                be_base = simd_shuffle(be_base, (lane & ~9u));
                                if (n_beq != 0u) {
                                    const uint dst = be_base + ((lane & 8u) ? be_off8 : 0u);
                                    const ulong berb = ulong(s) * ulong(prm.beq_cap);
                                    if (int(dst) < int(prm.beq_cap)) beq_ring_i[berb + dst] = blk_val;
                                }
                            }
                        }
                    }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("p5_bw1_p2_stream_noblocks")]]
kernel void p5_bw1_p2_stream_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5Bw1Params&,
    device ushort*, device int*, device int*, device atomic_uint*, device atomic_uint*, device atomic_uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device atomic_uint*, device atomic_uint*, device atomic_uint*,
    constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);
template [[host_name("p5_bw1_p2_stream_blocks")]]
kernel void p5_bw1_p2_stream_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5Bw1Params&,
    device ushort*, device int*, device int*, device atomic_uint*, device atomic_uint*, device atomic_uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device atomic_uint*, device atomic_uint*, device atomic_uint*,
    constant BatchedV41StatePool*, const device int*, uint, uint, uint, uint3);

// ----------------------------------------------------------------------------
// BW1 Pass 3 Merge: Per-query global ring -> exact sorted top-K + uint16 scores!
// 14.06 KiB TGMem <= 16 KiB (2 TGs/core!). Emits ovf_desc[q] if eq/gt overflow.
// ----------------------------------------------------------------------------
kernel void p5_bw1_pass3_merge(
    const device ushort*    gt_ring_k    [[buffer(0)]],
    const device int*       gt_ring_i    [[buffer(1)]],
    const device int*       eq_ring_i    [[buffer(2)]],
    const device uint*      gt_cnt       [[buffer(3)]], // [M * 32]
    const device uint*      eq_cnt       [[buffer(4)]], // [M * 32]
    const device uint*      eq_idx_hist  [[buffer(5)]], // [M * 256]
    device uint*            ovf_per_q    [[buffer(6)]], // [M]
    device uint4*           ovf_desc     [[buffer(7)]], // [M] {need_ties, cur_gt, tbin, tau}
    const device ushort*    tau_in       [[buffer(8)]],
    constant P5MergeParams& prm          [[buffer(9)]],
    device int*             out_idx      [[buffer(10)]],
    device ushort*          out_scores   [[buffer(11)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    if (q_id >= prm.S) return;
    const uint gt_cap = prm.gt_cap;
    const uint eq_cap = prm.eq_cap;
    const uint K_val  = prm.K_val;
    if (K_val == 0u || K_val > 2048u) return;

    const uint raw_gt = gt_cnt[q_id * 32u];
    const uint raw_eq = eq_cnt[q_id * 32u];
    const uint n_gt   = min(gt_cap, raw_gt);
    const uint n_eq   = min(eq_cap, raw_eq);
    const ushort tau  = (tau_in != nullptr) ? tau_in[q_id] : 0x007Fu;
    const ulong gt_rb = ulong(q_id) * ulong(gt_cap);
    const ulong eq_rb = ulong(q_id) * ulong(eq_cap);
    device int*    out_row = out_idx + ulong(q_id) * ulong(K_val);
    device ushort* sc_row  = out_scores + ulong(q_id) * ulong(K_val);

    const bool is_block   = ((prm._pad0 & 2u) != 0u);
    const uint gt_bit     = is_block ? 2u : 1u;
    const uint eq_bit     = is_block ? 8u : 4u;
    const uint clear_mask = gt_bit | eq_bit;

    threadgroup atomic_uint hist[256];
    threadgroup uint        sh[6];
    threadgroup int         out_tg[2048];
    threadgroup ushort      sc_tg[2048];
    threadgroup int         tie_buf[512];

    for (uint i = tid; i < K_val; i += 256u) { out_tg[i] = -1; sc_tg[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (raw_gt > gt_cap) {
        if (tid == 0u) ovf_per_q[q_id] = (ovf_per_q[q_id] & ~eq_bit) | gt_bit;
        return; // Repaired bit-exact by p5_bw1_gt_ovf_fallback
    }

    if (n_gt >= K_val) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_gt; i += 256u)
            atomic_fetch_add_explicit(&hist[uint(gt_ring_k[gt_rb + i]) >> 8], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { hi = uint(b); break; }
                acc += c;
            }
            sh[0] = hi; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_byte = sh[0];
        const uint rem_hi  = K_val - sh[1];
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_gt; i += 256u) {
            const uint kv = uint(gt_ring_k[gt_rb + i]);
            if ((kv >> 8) == hi_byte) atomic_fetch_add_explicit(&hist[kv & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_byte << 8) | lo; sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh = sh[2];
        const uint max_ties = K_val - sh[3];
        for (uint i = tid; i < n_gt; i += 256u) {
            const ushort kv = gt_ring_k[gt_rb + i];
            if (uint(kv) > thresh) {
                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                if (pos < K_val) { out_tg[pos] = gt_ring_i[gt_rb + i]; sc_tg[pos] = kv; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sh[5] = min(K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cur_gt = sh[5];
        if (max_ties > 0u && cur_gt < K_val) {
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n_gt; i += 256u) {
                if (uint(gt_ring_k[gt_rb + i]) == thresh)
                    atomic_fetch_add_explicit(&hist[(uint(gt_ring_i[gt_rb + i]) >> 24) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t3 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= max_ties) { t3 = b; break; }
                    acc += c;
                }
                sh[0] = t3; sh[1] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b3 = sh[0];
            const uint rem2 = max_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n_gt; i += 256u) {
                const uint v = uint(gt_ring_i[gt_rb + i]);
                if (uint(gt_ring_k[gt_rb + i]) == thresh && ((v >> 24) & 255u) == b3)
                    atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[2] = (b3 << 8) | t2; sh[3] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[2];
            const uint rem1 = max_ties - sh[3];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n_gt; i += 256u) {
                const uint v = uint(gt_ring_i[gt_rb + i]);
                if (uint(gt_ring_k[gt_rb + i]) == thresh && (v >> 16) == hi16)
                    atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1; sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], cur_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = max_ties - sh[3];
            for (uint i = tid; i < n_gt; i += 256u) {
                if (uint(gt_ring_k[gt_rb + i]) == thresh) {
                    const uint v = uint(gt_ring_i[gt_rb + i]);
                    const uint hi24 = v >> 8;
                    if (hi24 < idx_hi24) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < K_val) { out_tg[pos] = int(v); sc_tg[pos] = ushort(thresh); }
                    } else if (hi24 == idx_hi24) {
                        const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                        if (tp < 512u) tie_buf[tp] = int(v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur] = tie_buf[pick]; sc_tg[cur] = ushort(thresh); ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Clear ONLY this pass's bits (NEVER wipe L20 block bits 2u/8u during key pass!)
        if (tid == 0u) ovf_per_q[q_id] &= ~clear_mask;
    } else {
        for (uint i = tid; i < n_gt; i += 256u) {
            out_tg[i] = gt_ring_i[gt_rb + i];
            sc_tg[i]  = gt_ring_k[gt_rb + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint need_ties = K_val - n_gt;
        if (raw_eq > eq_cap) {
            // Exact eq_idx_hist/beq_idx_hist overflow! Locate target bin tbin for zero-sync fallback kernel.
            if (tid == 0u) {
                uint acc = 0u, tbin = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = eq_idx_hist[uint(q_id) * 256u + b];
                    if (acc + c >= need_ties) { tbin = b; break; }
                    acc += c;
                }
                ovf_desc[q_id] = uint4(need_ties, n_gt, tbin, uint(tau));
                ovf_per_q[q_id] |= eq_bit;
            }
            // Persist already-found gt entries + scores so fallback only fills [n_gt..K_val)!
            for (uint i = tid; i < K_val; i += 256u) { out_row[i] = out_tg[i]; sc_row[i] = sc_tg[i]; }
            return;
        }
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_eq; i += 256u)
            atomic_fetch_add_explicit(&hist[(uint(eq_ring_i[eq_rb + i]) >> 24) & 255u], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, t3 = 256u;
            for (uint b = 0u; b < 256u; ++b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= need_ties) { t3 = b; break; }
                acc += c;
            }
            sh[0] = t3; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b3 = sh[0];
        if (b3 == 256u) {
            for (uint i = tid; i < n_eq; i += 256u) {
                const uint pos = n_gt + i;
                if (pos < K_val) { out_tg[pos] = eq_ring_i[eq_rb + i]; sc_tg[pos] = tau; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint rem2 = need_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n_eq; i += 256u) {
                const uint v = uint(eq_ring_i[eq_rb + i]);
                if (((v >> 24) & 255u) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[2] = (b3 << 8) | t2; sh[3] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[2];
            const uint rem1 = need_ties - sh[3];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n_eq; i += 256u) {
                const uint v = uint(eq_ring_i[eq_rb + i]);
                if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1; sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], n_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = need_ties - sh[3];
            for (uint i = tid; i < n_eq; i += 256u) {
                const uint v = uint(eq_ring_i[eq_rb + i]);
                const uint hi24 = v >> 8;
                if (hi24 < idx_hi24) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = int(v); sc_tg[pos] = tau; }
                } else if (hi24 == idx_hi24) {
                    const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                    if (tp < 512u) tie_buf[tp] = int(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur] = tie_buf[pick]; sc_tg[cur] = tau; ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) ovf_per_q[q_id] &= ~clear_mask;
    }

    if (prm.sort_out != 0u) {
        uint pow2 = 1u; while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) { out_tg[i] = 0x7FFFFFFF; sc_tg[i] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_pair_asc(out_tg, sc_tg, pow2, tid, 256u);
    }
    for (uint i = tid; i < K_val; i += 256u) { out_row[i] = out_tg[i]; sc_row[i] = sc_tg[i]; }
}

// ----------------------------------------------------------------------------
// BW1 Exact Zero-Sync Fallbacks (ONLY executed when indirect args != 0!)
// ----------------------------------------------------------------------------
kernel void p5_bw1_eq_bin_fallback(
    const device bfloat16_t*      q            [[buffer(0)]],
    const device uchar*           keys         [[buffer(1)]],
    const device float*           w            [[buffer(2)]],
    const device uint*            eq_idx_hist  [[buffer(3)]],
    const device uint*            ovf_per_q    [[buffer(4)]],
    const device uint4*           ovf_desc     [[buffer(5)]],
    constant P5Bw1Params&         prm          [[buffer(6)]],
    constant BatchedV41StatePool* sp           [[buffer(7)]],
    const device int*             vis_per_q    [[buffer(8)]],
    device int*                   out_idx      [[buffer(9)]],
    device ushort*                out_scores   [[buffer(10)]],
    constant uint&                is_block     [[buffer(11)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    if (q_id >= prm.M) return;
    const bool blk_mode = (is_block != 0u);
    const uint eq_bit   = blk_mode ? 8u : 4u;
    if ((ovf_per_q[q_id] & eq_bit) == 0u) return;

    const uint4 desc = ovf_desc[q_id]; // {need_ties, cur_gt, tbin, tau}
    const uint K_val = blk_mode ? prm.K_blk : prm.K_val;
    if (K_val == 0u || K_val > 2048u) return;
    const uint tbin  = desc.z;
    const ushort tau = ushort(desc.w);
    const uint raw_hsh = (prm.flags >> 8) & 31u;
    const uint hist_shift = blk_mode ? ((raw_hsh >= 3u) ? (raw_hsh - 3u) : 0u) : raw_hsh;
    const uint vis_q = ((prm.flags & 2u) != 0u && vis_per_q != nullptr)
        ? uint(max(0, min(int(prm.P_end), vis_per_q[q_id]))) : prm.P_end;
    const int latest_blk = (vis_q > 0u) ? int((vis_q - 1u) >> 3) : -1;

    device int*    out_row = out_idx + ulong(q_id) * ulong(K_val);
    device ushort* sc_row  = out_scores + ulong(q_id) * ulong(K_val);
    const device bfloat16_t* q_row = q + ulong(q_id) * 4096ul;
    const device float*      w_row = w + ulong(q_id) * 32ul;

    threadgroup int        out_tg[2048];
    threadgroup ushort     sc_tg[2048];
    threadgroup bfloat16_t tg_k[128];
    threadgroup float      tg_h[32];
    threadgroup uint       tg_cur[1];

    for (uint i = tid; i < K_val; i += 256u) { out_tg[i] = out_row[i]; sc_tg[i] = sc_row[i]; }
    if (tid == 0u) tg_cur[0] = desc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!blk_mode) {
        for (uint b = 0u; b <= tbin && tg_cur[0] < K_val; ++b) {
            if (eq_idx_hist[q_id * 256u + b] == 0u) continue;
            const uint p0 = prm.P_beg + (b << (hist_shift & 31u));
            const uint p1 = min(vis_q, p0 + (1u << (hist_shift & 31u)));
            for (uint p = p0; p < p1 && tg_cur[0] < K_val; ++p) {
                const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(p));
                if (!kp) continue;
                const ushort sc16 = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
                if (tid == 0u && sc16 == tau) {
                    const uint pos = tg_cur[0];
                    if (pos < K_val) { out_tg[pos] = int(p); sc_tg[pos] = tau; tg_cur[0] = pos + 1u; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (latest_blk >= 0) {
        const uint blk_beg_base = prm.P_beg >> 3;
        const uint blk_end_excl = uint(latest_blk + 1);
        for (uint b = 0u; b <= tbin && tg_cur[0] < K_val; ++b) {
            if (eq_idx_hist[q_id * 256u + b] == 0u) continue;
            const uint b0 = blk_beg_base + (b << (hist_shift & 31u));
            const uint b1 = min(blk_end_excl, b0 + (1u << (hist_shift & 31u)));
            for (uint blk = b0; blk < b1 && tg_cur[0] < K_val; ++blk) {
                ushort bmax8 = 0x007Fu;
                if ((prm.flags & 1u) != 0u && int(blk) == latest_blk) {
                    bmax8 = 0xFF80u;
                } else {
                    const uint kp0 = blk * 8u;
                    const uint kp1 = min(vis_q, kp0 + 8u);
                    for (uint p = kp0; p < kp1; ++p) {
                        const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(p));
                        if (!kp) continue;
                        const ushort sc16 = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
                        if (tid == 0u) bmax8 = max(bmax8, sc16);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (tid == 0u && bmax8 == tau) {
                    const uint pos = tg_cur[0];
                    if (pos < K_val) { out_tg[pos] = int(blk); sc_tg[pos] = tau; tg_cur[0] = pos + 1u; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    uint pow2 = 1u; while (pow2 < K_val) pow2 <<= 1;
    for (uint i = K_val + tid; i < pow2; i += 256u) { out_tg[i] = 0x7FFFFFFF; sc_tg[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p5_tg_bitonic_sort_pair_asc(out_tg, sc_tg, pow2, tid, 256u);
    for (uint i = tid; i < K_val; i += 256u) { out_row[i] = out_tg[i]; sc_row[i] = sc_tg[i]; }
}

// Rare adversarial gt overflow fallback (Chernoff < 10^-1374!): exact 2-pass score scan
// over [P_beg, vis_q) with zero CPU sync, strictly ascending tie-breaking!
kernel void p5_bw1_gt_ovf_fallback(
    const device bfloat16_t*      q            [[buffer(0)]],
    const device uchar*           keys         [[buffer(1)]],
    const device float*           w            [[buffer(2)]],
    const device uint*            ovf_per_q    [[buffer(3)]],
    constant P5Bw1Params&         prm          [[buffer(4)]],
    constant BatchedV41StatePool* sp           [[buffer(5)]],
    const device int*             vis_per_q    [[buffer(6)]],
    device int*                   out_idx      [[buffer(7)]],
    device ushort*                out_scores   [[buffer(8)]],
    constant uint&                is_block     [[buffer(9)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    if (q_id >= prm.M) return;
    const bool blk_mode = (is_block != 0u);
    const uint gt_bit   = blk_mode ? 2u : 1u;
    if ((ovf_per_q[q_id] & gt_bit) == 0u) return;

    const uint K_val = blk_mode ? prm.K_blk : prm.K_val;
    if (K_val == 0u || K_val > 2048u) return;
    const uint vis_q = ((prm.flags & 2u) != 0u && vis_per_q != nullptr)
        ? uint(max(0, min(int(prm.P_end), vis_per_q[q_id]))) : prm.P_end;
    const int latest_blk = (vis_q > 0u) ? int((vis_q - 1u) >> 3) : -1;
    const uint item_beg = blk_mode ? (prm.P_beg >> 3) : prm.P_beg;
    const uint item_end = blk_mode ? uint(max(0, latest_blk + 1)) : vis_q;

    device int*    out_row = out_idx + ulong(q_id) * ulong(K_val);
    device ushort* sc_row  = out_scores + ulong(q_id) * ulong(K_val);
    const device bfloat16_t* q_row = q + ulong(q_id) * 4096ul;
    const device float*      w_row = w + ulong(q_id) * 32ul;

    threadgroup atomic_uint hist[256];
    threadgroup bfloat16_t  tg_k[128];
    threadgroup float       tg_h[32];
    threadgroup int         out_tg[2048];
    threadgroup ushort      sc_tg[2048];
    threadgroup uint        sh[6];

    for (uint i = tid; i < K_val; i += 256u) { out_tg[i] = -1; sc_tg[i] = 0u; }
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact score histogram pass 1 (hi byte)
    for (uint it = item_beg; it < item_end; ++it) {
        ushort kv = 0x007Fu;
        if (!blk_mode) {
            const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(it));
            if (!kp) continue;
            kv = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
        } else if ((prm.flags & 1u) != 0u && int(it) == latest_blk) {
            kv = 0xFF80u;
        } else {
            const uint kp0 = it * 8u;
            const uint kp1 = min(vis_q, kp0 + 8u);
            for (uint p = kp0; p < kp1; ++p) {
                const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(p));
                if (!kp) continue;
                const ushort sc16 = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
                if (tid == 0u) kv = max(kv, sc16);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid == 0u) atomic_fetch_add_explicit(&hist[uint(kv) >> 8], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint acc = 0u, hi = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= K_val) { hi = uint(b); break; }
            acc += c;
        }
        sh[0] = hi; sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_byte = sh[0];
    const uint rem_hi  = K_val - sh[1];

    // Pass 2 (lo byte)
    for (uint it = item_beg; it < item_end; ++it) {
        ushort kv = 0x007Fu;
        if (!blk_mode) {
            const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(it));
            if (!kp) continue;
            kv = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
        } else if ((prm.flags & 1u) != 0u && int(it) == latest_blk) {
            kv = 0xFF80u;
        } else {
            const uint kp0 = it * 8u;
            const uint kp1 = min(vis_q, kp0 + 8u);
            for (uint p = kp0; p < kp1; ++p) {
                const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(p));
                if (!kp) continue;
                const ushort sc16 = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
                if (tid == 0u) kv = max(kv, sc16);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid == 0u && (uint(kv) >> 8) == hi_byte)
            atomic_fetch_add_explicit(&hist[uint(kv) & 255u], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint acc = 0u, lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= rem_hi) { lo = uint(b); break; }
            acc += c;
        }
        sh[2] = (hi_byte << 8) | lo; sh[3] = sh[1] + acc; sh[4] = 0u; sh[5] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh = sh[2];
    const uint max_ties = K_val - sh[3];

    // Pass 3: Emit >thresh first, then ascending tie indices up to K_val (guaranteed exact!)
    for (uint it = item_beg; it < item_end; ++it) {
        ushort kv = 0x007Fu;
        if (!blk_mode) {
            const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(it));
            if (!kp) continue;
            kv = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
        } else if ((prm.flags & 1u) != 0u && int(it) == latest_blk) {
            kv = 0xFF80u;
        } else {
            const uint kp0 = it * 8u;
            const uint kp1 = min(vis_q, kp0 + 8u);
            for (uint p = kp0; p < kp1; ++p) {
                const device uchar* kp = p5_key_ptr(keys, sp, prm.kv_src_idx, prm.shared_slot, int(p));
                if (!kp) continue;
                const ushort sc16 = p5_bw1_exact_key_score(kp, q_row, w_row, tg_k, tg_h, tid);
                if (tid == 0u) kv = max(kv, sc16);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid == 0u) {
            if (uint(kv) > thresh) {
                const uint pos = sh[4]++;
                if (pos < K_val) { out_tg[pos] = int(it); sc_tg[pos] = kv; }
            } else if (uint(kv) == thresh && sh[5] < max_ties) {
                const uint pos = (K_val - max_ties) + sh[5]++;
                if (pos < K_val) { out_tg[pos] = int(it); sc_tg[pos] = kv; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint pow2 = 1u; while (pow2 < K_val) pow2 <<= 1;
    for (uint i = K_val + tid; i < pow2; i += 256u) { out_tg[i] = 0x7FFFFFFF; sc_tg[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p5_tg_bitonic_sort_pair_asc(out_tg, sc_tg, pow2, tid, 256u);
    for (uint i = tid; i < K_val; i += 256u) { out_row[i] = out_tg[i]; sc_row[i] = sc_tg[i]; }
}

// ----------------------------------------------------------------------------
// Associative Deterministic Disjoint Top-K Pair Merge (A < P_shared_elem <= B)
// Key: (score_u16 desc, idx asc), valid 0x007F safe (tests idx >= 0!).
// Pins latest_blk = (c_len_prior[b] - 1) >> 3 to 0xFF80u in epilogue when L20!
// TGMem = 11,328 B (11.06 KiB <= 16 KiB -> 2 TGs/core!).
// ----------------------------------------------------------------------------
kernel void p5_merge_topk_pair(
    const device int*           idx_a       [[buffer(0)]], // [M, K_val]
    const device ushort*        sc_a        [[buffer(1)]], // [M, K_val]
    const device int*           idx_b       [[buffer(2)]], // [M, K_val]
    const device ushort*        sc_b        [[buffer(3)]], // [M, K_val]
    const device int*           latest_blk  [[buffer(4)]], // optional [M] (L20 pin)
    constant P5MergePairParams& prm         [[buffer(5)]],
    device int*                 out_idx     [[buffer(6)]], // [M, K_val]
    device ushort*              out_scores  [[buffer(7)]], // [M, K_val] (always written as scratch/output!)
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    const uint K_val = prm.K_val;
    if (q_id >= prm.M || K_val == 0u || K_val > 2048u) return;

    const ulong rb = ulong(q_id) * ulong(K_val);
    const device int*    a_i = idx_a + rb;
    const device ushort* a_s = sc_a + rb;
    const device int*    b_i = idx_b + rb;
    const device ushort* b_s = sc_b + rb;
    device int*          o_i = out_idx + rb;
    device ushort*       o_s = out_scores + rb;

    const bool use_latest = (prm.is_block != 0u) && ((prm.flags & 1u) != 0u) && (latest_blk != nullptr);
    const int  lb = use_latest ? latest_blk[q_id] : -1;

    threadgroup atomic_uint hist[256];
    threadgroup uint        sh[8];
    threadgroup int         out_tg[2048]; // 8.00 KiB
    threadgroup ushort      sc_tg[2048];  // 4.00 KiB (race-free bitonic sort!)
    threadgroup int         tie_buf[512]; // 2.00 KiB (total 15.03 KiB <= 16 KiB!)

    // Count valid entries across A ⊔ B and check whether latest_blk is already present
    uint lc = 0u, lseen = 0u;
    for (uint i = tid; i < 2u * K_val; i += 256u) {
        const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
        if (ix >= 0) {
            ++lc;
            if (use_latest && ix == lb) lseen = 1u;
        }
    }
    const uint sg_c = simd_sum(lc);
    const uint sg_s = simd_sum(lseen);
    if ((tid & 31u) == 0u) {
        if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) {
        atomic_fetch_add_explicit(&hist[0], sg_c, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[1], sg_s, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint seen_lb = (atomic_load_explicit(&hist[1], memory_order_relaxed) != 0u) ? 1u : 0u;
    const uint add_lb  = (use_latest && lb >= 0 && seen_lb == 0u) ? 1u : 0u;
    const uint total_v = atomic_load_explicit(&hist[0], memory_order_relaxed) + add_lb;

    for (uint i = tid; i < K_val; i += 256u) { out_tg[i] = -1; sc_tg[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total_v <= K_val) {
        if (tid == 0u) atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 2u * K_val; i += 256u) {
            const int    ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
            const ushort sc = (i < K_val) ? a_s[i] : b_s[i - K_val];
            if (ix >= 0) {
                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                if (pos < K_val) {
                    out_tg[pos] = ix;
                    sc_tg[pos] = (use_latest && ix == lb) ? ushort(0xFF80u) : sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && add_lb != 0u) {
            const uint pos = atomic_load_explicit(&hist[0], memory_order_relaxed);
            if (pos < K_val) { out_tg[pos] = lb; sc_tg[pos] = ushort(0xFF80u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // 2-pass descending 256-bin score radix select over A ⊔ B (+ optional synthetic latest_blk)
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 2u * K_val; i += 256u) {
            const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
            if (ix >= 0) {
                const ushort sc = (use_latest && ix == lb) ? ushort(0xFF80u)
                    : ((i < K_val) ? a_s[i] : b_s[i - K_val]);
                atomic_fetch_add_explicit(&hist[uint(sc) >> 8], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0u && add_lb != 0u)
            atomic_fetch_add_explicit(&hist[0xFFu], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { hi = uint(b); break; }
                acc += c;
            }
            sh[0] = hi; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_byte = sh[0];
        const uint rem_hi  = K_val - sh[1];
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 2u * K_val; i += 256u) {
            const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
            if (ix >= 0) {
                const uint sc = uint((use_latest && ix == lb) ? ushort(0xFF80u)
                    : ((i < K_val) ? a_s[i] : b_s[i - K_val]));
                if ((sc >> 8) == hi_byte) atomic_fetch_add_explicit(&hist[sc & 255u], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0u && add_lb != 0u && hi_byte == 0xFFu)
            atomic_fetch_add_explicit(&hist[0x80u], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_byte << 8) | lo; sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh = sh[2];
        const uint max_ties = K_val - sh[3];

        // Emit all eff_sc > thresh
        for (uint i = tid; i < 2u * K_val; i += 256u) {
            const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
            if (ix >= 0) {
                const ushort sc = (use_latest && ix == lb) ? ushort(0xFF80u)
                    : ((i < K_val) ? a_s[i] : b_s[i - K_val]);
                if (uint(sc) > thresh) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = ix; sc_tg[pos] = sc; }
                }
            }
        }
        if (tid == 0u && add_lb != 0u && 0xFF80u > thresh) {
            const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
            if (pos < K_val) { out_tg[pos] = lb; sc_tg[pos] = ushort(0xFF80u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sh[5] = min(K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cur_gt = sh[5];

        if (max_ties > 0u && cur_gt < K_val) {
            // 3-pass ascending 256-bin index radix select over eff_sc == thresh
            const bool syn_tie = (add_lb != 0u && 0xFF80u == thresh);
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 2u * K_val; i += 256u) {
                const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
                if (ix >= 0) {
                    const uint sc = uint((use_latest && ix == lb) ? ushort(0xFF80u)
                        : ((i < K_val) ? a_s[i] : b_s[i - K_val]));
                    if (sc == thresh) atomic_fetch_add_explicit(&hist[(uint(ix) >> 24) & 255u], 1u, memory_order_relaxed);
                }
            }
            if (tid == 0u && syn_tie) atomic_fetch_add_explicit(&hist[(uint(lb) >> 24) & 255u], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t3 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= max_ties) { t3 = b; break; }
                    acc += c;
                }
                sh[0] = t3; sh[1] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b3 = sh[0];
            const uint rem2 = max_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 2u * K_val; i += 256u) {
                const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
                if (ix >= 0) {
                    const uint sc = uint((use_latest && ix == lb) ? ushort(0xFF80u)
                        : ((i < K_val) ? a_s[i] : b_s[i - K_val]));
                    if (sc == thresh && ((uint(ix) >> 24) & 255u) == b3)
                        atomic_fetch_add_explicit(&hist[(uint(ix) >> 16) & 255u], 1u, memory_order_relaxed);
                }
            }
            if (tid == 0u && syn_tie && ((uint(lb) >> 24) & 255u) == b3)
                atomic_fetch_add_explicit(&hist[(uint(lb) >> 16) & 255u], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[2] = (b3 << 8) | t2; sh[3] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[2];
            const uint rem1 = max_ties - sh[3];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 2u * K_val; i += 256u) {
                const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
                if (ix >= 0) {
                    const uint sc = uint((use_latest && ix == lb) ? ushort(0xFF80u)
                        : ((i < K_val) ? a_s[i] : b_s[i - K_val]));
                    if (sc == thresh && (uint(ix) >> 16) == hi16)
                        atomic_fetch_add_explicit(&hist[(uint(ix) >> 8) & 255u], 1u, memory_order_relaxed);
                }
            }
            if (tid == 0u && syn_tie && (uint(lb) >> 16) == hi16)
                atomic_fetch_add_explicit(&hist[(uint(lb) >> 8) & 255u], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1; sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], cur_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = max_ties - sh[3];
            for (uint i = tid; i < 2u * K_val; i += 256u) {
                const int ix = (i < K_val) ? a_i[i] : b_i[i - K_val];
                if (ix >= 0) {
                    const uint sc = uint((use_latest && ix == lb) ? ushort(0xFF80u)
                        : ((i < K_val) ? a_s[i] : b_s[i - K_val]));
                    if (sc == thresh) {
                        const uint hi24 = uint(ix) >> 8;
                        if (hi24 < idx_hi24) {
                            const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                            if (pos < K_val) { out_tg[pos] = ix; sc_tg[pos] = ushort(thresh); }
                        } else if (hi24 == idx_hi24) {
                            const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                            if (tp < 512u) tie_buf[tp] = ix;
                        }
                    }
                }
            }
            if (tid == 0u && syn_tie) {
                const uint hi24 = uint(lb) >> 8;
                if (hi24 < idx_hi24) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) { out_tg[pos] = lb; sc_tg[pos] = ushort(thresh); }
                } else if (hi24 == idx_hi24) {
                    const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                    if (tp < 512u) tie_buf[tp] = lb;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(512u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur] = tie_buf[pick]; sc_tg[cur] = ushort(thresh); ++cur;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (prm.sort_out != 0u) {
        uint pow2 = 1u; while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) { out_tg[i] = 0x7FFFFFFF; sc_tg[i] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_pair_asc(out_tg, sc_tg, pow2, tid, 256u);
    }
    for (uint i = tid; i < K_val; i += 256u) { o_i[i] = out_tg[i]; o_s[i] = sc_tg[i]; }
}

// 5. HARDENED PO-D4-05 v3: B3_wpos_only & B3_tri_acrown Opt-In R&D Probe (D4-W0-1)
//    Strictly OFF by default via function_constant(6) kEnableB3WposProbe!
//    Fixes ALL 4 RT1-patch bugs (RT2-D4 w04.md):
//      (1) Multiplies gamma_128*(...) by sum_h w_hi[h] (fixes w_0=1024 32x violation!)
//      (2) Floor-log2 safe box e_q + e_k + e_w <= 108 + !isfinite -> 0xFF80u (fixes 115->+Inf!)
//      (3) Certified lambda_max(G) = min(Gershgorin, tr(G), tr(G^8)^{1/8}) w/ scale normalization
//          (fixes false Krylov residual bound lambda_k + ||Gv_k - lambda_k v_k||_2!)
//      (4) Rotation-invariant ||q_F||_2 * ||m_0F_q||_2, FTZ-safe 2^-126 subnormal floor,
//          widened 0.9921f negative guard, and 10.0 KiB split ROM (r=1 j_cut=8: 4 KiB +
//          r=2 j_cut=12: 6 KiB).
// ============================================================================
constant float    kPoD405v3PosGuard   = 1.0079f;
constant float    kPoD405v3NegGuard   = 0.9921f;
constant float    kPoD405v3Gamma31    = (31.0f / 16777216.0f) / (1.0f - (31.0f / 16777216.0f));
constant float    kPoD405v3Gamma128   = (128.0f / 16777216.0f) / (1.0f - (128.0f / 16777216.0f));
constant float    kPoD405v3EtaFtz     = 1.17549435e-38f; // exact 2^-126 FTZ-safe subnormal floor
constant int32_t  kPoD405v3MaxExpSum  = 108;
constant uint32_t kPoD405v3RomBytesR1 = 4096u;  // r=1, j_cut=8  (4.0 KiB)
constant uint32_t kPoD405v3RomBytesR2 = 6144u;  // r=2, j_cut=12 (6.0 KiB) -> 10.0 KiB total

struct alignas(16) P5D4W01B3ProbeParams {
    uint32_t n_blocks;       // Number of B_blk=64 blocks to bound
    uint32_t mode;           // 0 = B3_wpos_only (0.5x FMAs), 1 = B3_tri_acrown (secant + 6-step gamma PGD)
    uint32_t ratio;          // 1 (j_cut=8, 4 KiB ROM) or 2 (j_cut=12, 6 KiB ROM)
    uint32_t rom_bytes;      // Must equal kPoD405v3RomBytesR1 (r=1) or kPoD405v3RomBytesR2 (r=2)
    float    tau_f32;        // Candidate threshold (strict UB < tau => skippable)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct alignas(16) P5PoD405v3BlockMeta {
    float    R_S;            // bf16_ceil(max_t ||k_{t,S} - m_{S,q}||_2)
    float    R_F;            // bf16_ceil(max_t ||k_{t,F} - R_rom(dt) * m_{0,F,q}||_2)
    int32_t  e_k_max;        // Max unbiased floor-log2 exponent over all k in block
    uint32_t has_extreme;    // 1 if any NaN/Inf/E8M0==0xFF in block
};

static inline int32_t po_d4_05_v3_floor_log2(float x) {
    const float ax = fabs(x);
    if (!isfinite(ax)) return 128;
    if (ax == 0.0f) return -127;
    const uint bits = as_type<uint>(ax);
    const int32_t exp_raw = int32_t((bits >> 23) & 0xFFu);
    if (exp_raw == 0) {
        // Subnormal: exact floor(log2) via clz
        const uint mant = bits & 0x7FFFFFu;
        return -126 - int32_t(clz(mant) - 8u);
    }
    return exp_raw - 127;
}

static inline bool po_d4_05_v3_exp_safe(int32_t e_q, int32_t e_k, int32_t e_w, uint32_t has_extreme) {
    if (has_extreme != 0u) return false;
    if (e_q > 127 || e_k > 127 || e_w > 127) return false;
    return (e_q + e_k + e_w) <= kPoD405v3MaxExpSum;
}

static inline ushort po_d4_05_v3_bf16_ceil(float x) {
    if (!isfinite(x)) return (isnan(x) || x > 0.0f) ? 0x7F80u : 0xFF80u;
    if (x == 0.0f) return 0x0000u;
    const uint bits = as_type<uint>(x);
    const uint sign = bits & 0x80000000u;
    const ushort top = ushort(bits >> 16);
    if ((bits & 0xFFFFu) == 0u) return top;
    if (sign == 0u) {
        // Positive: round magnitude up toward +inf
        const uint next_top = uint(top) + 1u;
        return (next_top >= 0x7F80u) ? 0x7F80u : ushort(next_top);
    }
    // Negative: truncate magnitude toward +inf
    return top;
}

// Certified spectral norm squared upper bound for 32x32 symmetric PSD G:
//   lambda_max(G) <= min(Gershgorin, tr(G), tr(G^8)^{1/8})
// Normalizes by Gershgorin scale before squaring to prevent FP32 overflow/underflow.
// Runs across 1 SIMD group (32 lanes, lane == row h).
static inline float po_d4_05_v3_certified_lambda_max_32(
    threadgroup float* g0, // [32*32] input Gram matrix (overwritten as scratch!)
    threadgroup float* g1, // [32*32] scratch
    uint lane)
{
    float gersh = 0.0f;
    for (uint j = 0u; j < 32u; ++j) gersh += fabs(g0[lane * 32u + j]);
    const float gersh_max = simd_max(gersh);
    const float tr_g = simd_sum(g0[lane * 32u + lane]);
    float best = min(gersh_max, tr_g);
    if (!isfinite(best) || best <= 0.0f) return (!isfinite(best)) ? INFINITY : 0.0f;

    const float inv_s = 1.0f / gersh_max;
    for (uint j = 0u; j < 32u; ++j) g0[lane * 32u + j] *= inv_s;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3 squarings: G_n -> G_n^2 -> G_n^4 -> G_n^8
    for (uint sq = 0u; sq < 3u; ++sq) {
        threadgroup const float* src = ((sq & 1u) == 0u) ? g0 : g1;
        threadgroup float*       dst = ((sq & 1u) == 0u) ? g1 : g0;
        for (uint j = 0u; j < 32u; ++j) {
            float acc = 0.0f;
            for (uint k = 0u; k < 32u; ++k) {
                acc += src[lane * 32u + k] * src[k * 32u + j];
            }
            dst[lane * 32u + j] = acc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float tr_g8 = simd_sum(g1[lane * 32u + lane]);
    if (isfinite(tr_g8) && tr_g8 > 0.0f) {
        const float eig_p8 = pow(tr_g8, 0.125f) * gersh_max;
        if (isfinite(eig_p8)) best = min(best, eig_p8);
    }
    return best;
}

static inline float po_d4_05_v3_error_term(
    float t_abs_sum,
    float w_hi_gamma128_term_sum,
    float w_hi_max)
{
    return kPoD405v3Gamma31 * t_abs_sum
         + kPoD405v3Gamma128 * w_hi_gamma128_term_sum
         + 32.0f * (1.0f + w_hi_max) * kPoD405v3EtaFtz;
}

// Opt-in D4-W0-1 R&D probe kernel (32 threads = 1 SG per block, lane == head h in 0..31).
// STRICTLY OFF by default: returns 0xFF80u / skip=0 immediately when kEnableB3WposProbe is false.
kernel void p5_d4_w0_1_b3_wpos_probe(
    const device bfloat16_t*       q_in       [[buffer(0)]], // [32, 128] (dims 0..63 NoPE S, 64..127 RoPE F)
    const device float*            w_in       [[buffer(1)]], // [32] signed weights w_h
    const device bfloat16_t*       m0_q_in    [[buffer(2)]], // [n_blocks, 128] quantized block centroids
    const device P5PoD405v3BlockMeta* meta_in [[buffer(3)]], // [n_blocks] R_S, R_F, e_k_max, has_extreme
    const device float*            rot_rom    [[buffer(4)]], // 10.0 KiB split ROM (r=1 j_cut=8 / r=2 j_cut=12)
    constant P5D4W01B3ProbeParams& prm        [[buffer(5)]],
    device ushort*                 out_ub_u16 [[buffer(6)]], // [n_blocks] ordered BF16 upper bound key
    device uchar*                  out_skip   [[buffer(7)]], // [n_blocks] 1 iff strictly skippable
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint blk = tgid;
    if (blk >= prm.n_blocks) return;

    const bool b3_probe_on = is_function_constant_defined(kEnableB3WposProbe) && kEnableB3WposProbe;
    if (!b3_probe_on) {
        if (lane == 0u) {
            out_ub_u16[blk] = 0xFF80u;
            out_skip[blk]   = 0u;
        }
        return;
    }

    const uint expected_rom = (prm.ratio == 1u) ? kPoD405v3RomBytesR1 : kPoD405v3RomBytesR2;
    if (prm.rom_bytes < expected_rom || rot_rom == nullptr) {
        if (lane == 0u) {
            out_ub_u16[blk] = 0xFF80u;
            out_skip[blk]   = 0u;
        }
        return;
    }

    const P5PoD405v3BlockMeta bm = meta_in[blk];
    const uint h = lane; // 0..31
    const float w_raw = w_in[h];
    const float w_g   = (w_raw >= 0.0f) ? (w_raw * kPoD405v3PosGuard) : (w_raw * kPoD405v3NegGuard);
    const float w_hi  = kPoD405v3PosGuard * fabs(w_raw);
    const float w_hi_max = simd_max(w_hi);

    // Unbiased floor-log2 exponents for overflow guard (<= 108!)
    const uint j_cut = (prm.ratio == 1u) ? 8u : 12u; // Exact 4,096 B (r=1) / 6,144 B (r=2) split ROM
    int32_t e_q_h = -127;
    float q_norm_s_sq = 0.0f, q_norm_f_sq = 0.0f, q_tail_f_sq = 0.0f;
    float m_norm_f_sq = 0.0f, m_tail_f_sq = 0.0f, dot_s = 0.0f, abs_dot_s = 0.0f;
    const device bfloat16_t* qh = q_in + ulong(h) * 128ul;
    const device bfloat16_t* m0 = m0_q_in + ulong(blk) * 128ul;

    for (uint d = 0u; d < 64u; ++d) {
        const float qv = float(qh[d]);
        const float mv = float(m0[d]);
        e_q_h = max(e_q_h, po_d4_05_v3_floor_log2(qv));
        q_norm_s_sq += qv * qv;
        dot_s += qv * mv;
        abs_dot_s += fabs(qv) * fabs(mv);
    }
    for (uint d = 64u; d < 128u; ++d) {
        const float qv = float(qh[d]);
        const float mv = float(m0[d]);
        e_q_h = max(e_q_h, po_d4_05_v3_floor_log2(qv));
        q_norm_f_sq += qv * qv;
        m_norm_f_sq += mv * mv;
        if ((d - 64u) >= (j_cut * 2u)) {
            q_tail_f_sq += qv * qv;
            m_tail_f_sq += mv * mv;
        }
    }

    const int32_t e_q_max = simd_max(e_q_h);
    const int32_t e_w_max = simd_max(po_d4_05_v3_floor_log2(w_raw));
    if (!po_d4_05_v3_exp_safe(e_q_max, bm.e_k_max, e_w_max, bm.has_extreme)) {
        if (lane == 0u) {
            out_ub_u16[blk] = 0xFF80u;
            out_skip[blk]   = 0u;
        }
        return;
    }

    const float q_norm_s = sqrt(q_norm_s_sq);
    const float q_norm_f = sqrt(q_norm_f_sq);
    const float m_norm_f = sqrt(m_norm_f_sq);
    const float tail_cs  = sqrt(q_tail_f_sq * m_tail_f_sq);
    const float d_h      = q_norm_s * bm.R_S + q_norm_f * bm.R_F;

    // Evaluate worst-case rotated centroid dot_f(dt) over dt in [0..63] using exact split ROM
    // (rot_rom stores 64 x j_cut x 2 FP32 (cos, sin) pairs: 4,096 B for r=1, 6,144 B for r=2)
    float dot_f_max = -INFINITY;
    float dot_f_min =  INFINITY;
    for (uint dt = 0u; dt < 64u; ++dt) {
        float df = 0.0f;
        const device float* cs_row = rot_rom + ulong(dt) * ulong(j_cut * 2u);
        for (uint j = 0u; j < j_cut; ++j) {
            const float c_dt = cs_row[j * 2u + 0u];
            const float s_dt = cs_row[j * 2u + 1u];
            const float m0_x = float(m0[64u + j * 2u + 0u]);
            const float m0_y = float(m0[64u + j * 2u + 1u]);
            const float rm_x = m0_x * c_dt - m0_y * s_dt;
            const float rm_y = m0_x * s_dt + m0_y * c_dt;
            df += float(qh[64u + j * 2u + 0u]) * rm_x + float(qh[64u + j * 2u + 1u]) * rm_y;
        }
        dot_f_max = max(dot_f_max, df + tail_cs);
        dot_f_min = min(dot_f_min, df - tail_cs);
    }
    const float c_h_hi = dot_s + dot_f_max;
    const float c_h_lo = dot_s + dot_f_min;
    const float c_h_mid = 0.5f * (c_h_hi + c_h_lo);
    const float d_h_eff = d_h + 0.5f * (c_h_hi - c_h_lo);

    // Corrected PO-D4-05 v3 error term (with sum_h w_hi[h] multiplier + rotated ||q_F||*||m_0F_q|| + FTZ 2^-126!)
    const float t_abs_sum = simd_sum(w_hi * (max(c_h_hi, 0.0f) + d_h));
    const float g128_sum  = simd_sum(w_hi * (abs_dot_s + q_norm_f * m_norm_f + d_h));
    const float err_env   = po_d4_05_v3_error_term(t_abs_sum, g128_sum, w_hi_max);

    // Scratch TG memory for 32x32 Gram matrix (8,192 B + 512 B vecs = 8,704 B total!)
    threadgroup float g0[1024];
    threadgroup float g1[1024];
    threadgroup float q_acc_s[64];
    threadgroup float q_acc_f[64];

    // Effective per-head linear weight alpha_h and bias beta_h:
    //   mode 0: B3_wpos_only (0.5x FMAs: only w_raw > 0 heads active; S_- <= 0 dropped!)
    //           ReLU(c + q*r) <= ReLU(c_hi) + 0.5*(q*r) + 0.5*|q*r|
    //   mode 1: B3_tri_acrown (Dead-Zero / Always-Active / Crossing + CROWN chord + 6-step gamma PGD on C_-)
    float alpha_h = 0.0f;
    float beta_h  = 0.0f;
    float ub_alg  = 0.0f;
    if (prm.mode == 0u) {
        if (w_raw > 0.0f) {
            alpha_h = 0.5f * w_g;
            beta_h  = w_g * max(c_h_hi, 0.0f);
        }
    } else {
        if (c_h_hi + d_h <= 0.0f) {
            // Dead-Zero across entire block: ReLU == 0
            alpha_h = 0.0f; beta_h = 0.0f;
        } else if (c_h_lo - d_h >= 0.0f) {
            // Always-Active across entire block: ReLU(x) == x (exact linear cancellation!)
            alpha_h = w_g; beta_h = 0.0f;
        } else if (w_raw > 0.0f) {
            // Crossing C_+: CROWN optimal secant chord on [c_h_mid - d_h_eff, c_h_mid + d_h_eff]
            const float slope = (d_h_eff > 0.0f) ? clamp((c_h_mid + d_h_eff) / (2.0f * d_h_eff), 0.0f, 1.0f) : 0.5f;
            alpha_h = w_g * slope;
            beta_h  = w_g * ((d_h_eff > 0.0f) ? max(0.0f, (d_h_eff * d_h_eff - c_h_mid * c_h_mid) / (2.0f * d_h_eff)) : 0.0f);
        } else {
            // Crossing C_-: initialize gamma_h = 1[c_h_mid > 0]
            alpha_h = w_g * ((c_h_mid > 0.0f) ? 1.0f : 0.0f);
            beta_h  = 0.0f;
        }
    }

    // Store linear combination vector for S and F dims
    for (uint d = 0u; d < 64u; ++d) {
        const float vs = simd_sum(alpha_h * float(qh[d]));
        const float vf = simd_sum(alpha_h * float(qh[64u + d]));
        if (lane == 0u) {
            q_acc_s[d] = vs;
            q_acc_f[d] = vf;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Optional 6-step projected gradient descent over gamma_h in [0, 1] on C_- heads (B3_tri_acrown)
    if (prm.mode == 1u) {
        const bool is_cneg = (w_raw < 0.0f && c_h_hi + d_h > 0.0f && c_h_lo - d_h < 0.0f);
        float gamma_h = (c_h_mid > 0.0f) ? 1.0f : 0.0f;
        for (uint it = 0u; it < 6u; ++it) {
            float gs = 0.0f, gf = 0.0f, ns_sq = 0.0f, nf_sq = 0.0f;
            for (uint d = 0u; d < 64u; ++d) {
                ns_sq += q_acc_s[d] * q_acc_s[d];
                nf_sq += q_acc_f[d] * q_acc_f[d];
                gs += float(qh[d]) * q_acc_s[d];
                gf += float(qh[64u + d]) * q_acc_f[d];
            }
            const float inv_ns = (ns_sq > 0.0f) ? rsqrt(ns_sq) : 0.0f;
            const float inv_nf = (nf_sq > 0.0f) ? rsqrt(nf_sq) : 0.0f;
            if (is_cneg) {
                const float grad = w_g * (gs * inv_ns * bm.R_S + gf * inv_nf * bm.R_F);
                const float step = 0.5f / float(it + 1u);
                gamma_h = clamp(gamma_h - step * ((grad > 0.0f) ? 1.0f : ((grad < 0.0f) ? -1.0f : 0.0f)), 0.0f, 1.0f);
                alpha_h = w_g * gamma_h;
            }
            for (uint d = 0u; d < 64u; ++d) {
                const float vs = simd_sum(alpha_h * float(qh[d]));
                const float vf = simd_sum(alpha_h * float(qh[64u + d]));
                if (lane == 0u) {
                    q_acc_s[d] = vs;
                    q_acc_f[d] = vf;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float qeff_s_sq = 0.0f, qeff_f_sq = 0.0f;
    for (uint d = 0u; d < 64u; ++d) {
        qeff_s_sq += q_acc_s[d] * q_acc_s[d];
        qeff_f_sq += q_acc_f[d] * q_acc_f[d];
    }

    if (prm.mode == 0u) {
        // Sound B3_wpos_only: sum_{H_+} w_g*ReLU(c_h_hi) + 0.5*(||sum w_g q|| + sqrt(sum w_g)*sigma_max)*R
        ub_alg = simd_sum(beta_h) + sqrt(qeff_s_sq) * bm.R_S + sqrt(qeff_f_sq) * bm.R_F;
        // Add certified spectral residual bound for the 0.5*|w_g|*|q*r| term on H_+
        const float wt_h = (w_raw > 0.0f) ? sqrt(w_g) : 0.0f;
        const float wl1  = simd_sum((w_raw > 0.0f) ? w_g : 0.0f);
        for (uint j = 0u; j < 32u; ++j) {
            const float wt_j = simd_shuffle(wt_h, j);
            float gs = 0.0f;
            if (wt_h > 0.0f && wt_j > 0.0f) {
                const device bfloat16_t* qj = q_in + ulong(j) * 128ul;
                for (uint d = 0u; d < 64u; ++d) gs += float(qh[d]) * float(qj[d]);
            }
            g0[h * 32u + j] = (wt_h * wt_j) * gs;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float lmax_s = po_d4_05_v3_certified_lambda_max_32(g0, g1, lane);

        for (uint j = 0u; j < 32u; ++j) {
            const float wt_j = simd_shuffle(wt_h, j);
            float gf = 0.0f;
            if (wt_h > 0.0f && wt_j > 0.0f) {
                const device bfloat16_t* qj = q_in + ulong(j) * 128ul;
                for (uint d = 64u; d < 128u; ++d) gf += float(qh[d]) * float(qj[d]);
            }
            g0[h * 32u + j] = (wt_h * wt_j) * gf;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float lmax_f = po_d4_05_v3_certified_lambda_max_32(g0, g1, lane);

        ub_alg += 0.5f * sqrt(wl1) * (sqrt(max(lmax_s, 0.0f)) * bm.R_S + sqrt(max(lmax_f, 0.0f)) * bm.R_F) * 1.0001f;
    } else {
        // Sound B3_tri_acrown: max over c_h in [c_h_lo, c_h_hi] of alpha_h * c_h + beta_h + ||q_eff|| * R
        const float lin_hi = (alpha_h >= 0.0f) ? (alpha_h * c_h_hi) : (alpha_h * c_h_lo);
        ub_alg = simd_sum(lin_hi + beta_h) + sqrt(qeff_s_sq) * bm.R_S + sqrt(qeff_f_sq) * bm.R_F;
    }

    const float ub_total = ub_alg + err_env;
    if (lane == 0u) {
        if (!isfinite(ub_total)) {
            out_ub_u16[blk] = 0xFF80u;
            out_skip[blk]   = 0u;
        } else {
            const ushort bf_bits = po_d4_05_v3_bf16_ceil(ub_total);
            const ushort ord_key = bf16_ordered_exact(as_type<bfloat16_t>(bf_bits));
            out_ub_u16[blk] = ord_key;
            out_skip[blk]   = (as_type<float>(uint(bf_bits) << 16) < prm.tau_f32) ? 1u : 0u;
        }
    }
}
// ============================================================================
// DEV-01D RESTORED P5 KERNELS (20 kernels from demo/camp-{up1,up2,up3,up7})
// ============================================================================

// UP2-P8 FTZ-safe FP4x4 scale helper & Split-SoA paged key resolver
inline float4 p5_fp4x4_scaled_ftz_safe(ushort p2, uchar sc_u8) {
    const uint p  = uint(p2);
    const uint lo = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint hi = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const float2 f01 = float2(as_type<half2>(((lo & 0x00080008u) << 12) | ((lo & 0x00070007u) << 9)));
    const float2 f23 = float2(as_type<half2>(((hi & 0x00080008u) << 12) | ((hi & 0x00070007u) << 9)));
    if (sc_u8 <= 240u) {
        const float sc_fused = as_type<float>((uint(sc_u8) + 14u) << 23);
        return float4(f01.x, f01.y, f23.x, f23.y) * sc_fused;
    }
    const float sc = p5_e8m0(sc_u8);
    return (float4(f01.x, f01.y, f23.x, f23.y) * 16384.0f) * sc;
}

struct P5KeyPtr {
    const device uchar* fp4;
    const device uchar* sc;
    uint fp4_stride;
    uint sc_stride;
};

inline P5KeyPtr p5_key_ptrs(
    const device uchar* linear_keys,
    constant BatchedV41StatePool* sp,
    uint kv_src_idx,
    uint slot_id,
    int pos
) {
    P5KeyPtr out{nullptr, nullptr, kIdxRowBytes, kIdxRowBytes};
    if (pos < 0) return out;
    if (!kPaged) {
        if (linear_keys == nullptr) return out;
        out.fp4 = linear_keys + ulong(pos) * ulong(kIdxRowBytes);
        out.sc  = out.fp4 + ulong(kIdxFp4Bytes);
        return out;
    }
    if (sp == nullptr || kv_src_idx >= kNumKvSrcLayers) return out;
    if (sp->max_batch == 0u || sp->max_batch > kMaxBatch || slot_id >= sp->max_batch) return out;
    const uint page_idx    = uint(pos) >> 7;   // PAGE_ROWS = 128
    const uint row_in_page = uint(pos) & 127u;
    if (page_idx >= kMaxPagesPerSeq || sp->idx_slab_shift >= 32u || sp->page_table_ptr == 0ULL) return out;
    const device int* pt = reinterpret_cast<const device int*>(sp->page_table_ptr);
    const uint32_t ms_pt = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
    const ulong pt_off = (ulong(kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx);
    const int phys_page = pt[pt_off];
    if (phys_page < 0 || uint(phys_page) >= sp->n_idx_pages_cap) return out;
    const uint slab_id   = (sp->idx_slab_shift > 0u) ? (uint(phys_page) >> sp->idx_slab_shift) : 0u;
    const uint slab_page = (sp->idx_slab_shift > 0u) ? (uint(phys_page) & sp->idx_slab_mask)   : uint(phys_page);
    if (slab_id >= kIdxMaxSlabs) return out;
    const uint64_t slab_addr = (slab_id >= 4u)
        ? sp->idx_page_slab_ptrs_hi[slab_id - 4u]
        : sp->idx_page_slab_ptrs[slab_id];
    if (slab_addr == 0ULL) return out;
    const device uchar* pg_base = reinterpret_cast<const device uchar*>(slab_addr)
                                + ulong(slab_page) * ulong(kIdxPageBytes);
    out.fp4        = pg_base + ulong(kIdxSoaFp4Off) + ulong(row_in_page) * ulong(kIdxFp4Bytes);
    out.sc         = pg_base + ulong(kIdxSoaScaleOff) + ulong(row_in_page) * ulong(kIdxScaleBytes);
    out.fp4_stride = kIdxFp4Bytes;
    out.sc_stride  = kIdxScaleBytes;
    return out;
}

// UP3-P5 5-bit overflow & underflow bitmask + disjoint force_latest sentinel
constant uint kP5OvfGt        = 1u << 0; // 1: key gt_ring overflow
constant uint kP5OvfEq        = 1u << 1; // 2: key eq_ring overflow
constant uint kP5OvfBgt       = 1u << 2; // 4: L20 block bgt_ring overflow
constant uint kP5OvfBeq       = 1u << 3; // 8: L20 block beq_ring overflow
constant uint kP5OvfUnderflow = 1u << 4; // 16: Pass 3 total_gt + total_eq < min(K_val, vis_s)
constant ushort kP5ForceLatestSentinel = 0xFFFFu;

// ============================================================================
// 5. UP1-P08 W0-2 HEAD-TO-HEAD SUB-BYTE / INT8 NAX INDEXER KERNELS
//    Env-selectable via OMLX_V41_P5_MODE={bf16,ki8,fp4_tgmem} until W0-2 winner locked:
//      (A) Track O KI8: exact 8 KiB int8_t k_i8[64][128] tile + unscaled int8xint8->int32
//          (immune to Xcode 27.3:9442-9450 scaled truncation on macOS 27.2.1!) +
//          automatic BF16 fallback for misfit keys, sc==0xFF NaN, non-exact Q, & L14.
//      (B) Track G TGMem-inline _v2 fp4xfp4: stages (16,32,128) inside TGMem tensor_inline
//          (3,264 B tight / 12,288 B pad128 < 16 KiB), 0 B DRAM bloat (kIdxRowBytes=68 B!).
// ============================================================================

constant int8_t c_p5_e2m1_x2_i8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline int8_t p5_e2m1_x2_i8(uint nib) {
    return c_p5_e2m1_x2_i8[nib & 0xFu];
}

inline float p5_dot_bf16_q_fp4_k_exact(
    const device bfloat16_t* q_row,
    const device uchar* kp
) {
    float acc = 0.0f;
    // Check OCP MX E8M0 NaN sentinel across all 4 groups
    const uint sc32 = *reinterpret_cast<const device uint*>(kp + 64ul);
    if (((sc32 & 0xFFu) == 0xFFu) || (((sc32 >> 8) & 0xFFu) == 0xFFu) ||
        (((sc32 >> 16) & 0xFFu) == 0xFFu) || ((sc32 >> 24) == 0xFFu)) {
        return NAN;
    }
    for (int g = 0; g < 4; ++g) {
        const float sc = p5_e8m0(uchar((sc32 >> (g * 8)) & 0xFFu));
        const device ushort* pk = reinterpret_cast<const device ushort*>(kp + g * 16);
        const int d0 = g * 32;
        for (int i = 0; i < 8; ++i) {
            const float4 kf = p5_fp4x4_scaled(pk[i], sc);
            acc += float(q_row[d0 + i * 4 + 0]) * kf.x;
            acc += float(q_row[d0 + i * 4 + 1]) * kf.y;
            acc += float(q_row[d0 + i * 4 + 2]) * kf.z;
            acc += float(q_row[d0 + i * 4 + 3]) * kf.w;
        }
    }
    return acc;
}

// Scale an exact int32 dot product by 2^exp2_val without premature FTZ/overflow.
inline float p5_scale_i32_pow2(int32_t acc_i32, int exp2_val) {
    return metal::ldexp(float(acc_i32), exp2_val);
}

// Quantize a single float group of 32 elements to MXFP4 E2M1 + UE8M0 inside TGMem.
// Returns true if all 32 inputs are finite; false if any NaN/Inf is present.
inline bool p5_quant_q_group32_to_fp4(
    const device bfloat16_t* q_g,
    threadgroup uchar* dst_16b,
    threadgroup uchar& dst_sc,
    uint lane
) {
    // Called cooperatively by 32 lanes (each handles 1 element).
    const float x = float(q_g[lane]);
    const bool ok = isfinite(x);
    if (simd_any(!ok)) {
        if (lane == 0u) dst_sc = 0xFFu;
        if (lane < 16u) dst_16b[lane] = 0u;
        return false;
    }
    const float amax = simd_max(fabs(x));
    uchar e_u8 = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        int exp_f = 0;
        const float mant = metal::frexp(amax, exp_f); // amax = mant * 2^exp_f, mant in [0.5, 1)
        // E2M1 max magnitude = 6.0 = 1.5 * 2^2; choose smallest power-of-2 s >= amax / 6.0
        int e_unb = exp_f - 3; // s = 2^(exp_f - 3) => amax/s in [4, 8)
        if (mant * 8.0f > 6.0f) e_unb += 1;
        e_unb = clamp(e_unb, -127, 127);
        e_u8 = uchar(e_unb + 127);
        inv_s = metal::ldexp(1.0f, -e_unb);
    } else {
        e_u8 = 127u;
        inv_s = 0.0f;
    }
    const float v = fabs(x) * inv_s;
    uint mag = 0u;
    if      (v <= 0.25f) mag = 0u;
    else if (v <  0.75f) mag = 1u;
    else if (v <= 1.25f) mag = 2u;
    else if (v <  1.75f) mag = 3u;
    else if (v <= 2.50f) mag = 4u;
    else if (v <  3.50f) mag = 5u;
    else if (v <= 5.00f) mag = 6u;
    else                 mag = 7u;
    const uint nib = (signbit(x) ? 8u : 0u) | mag;
    const uint nib_hi = simd_shuffle_xor(nib, 1u);
    if ((lane & 1u) == 0u) {
        dst_16b[lane >> 1] = uchar(nib | (nib_hi << 4));
    }
    if (lane == 0u) dst_sc = e_u8;
    return true;
}

// Track O KI8 Prefill Pass 2: exact 8 KiB int8_t k_i8[64][128] tile + unscaled int8xint8->int32
// with automatic per-tile / per-key / per-query BF16 fallback (0-diff exactness guarantee!).
template <bool DO_BLOCKS>
kernel void p5_prefill_pass2_ki8_impl(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    const device ushort*          tau_in          [[buffer(3)]],
    const device ushort*          tau_blk_in      [[buffer(4)]],
    constant P5PrefillParams&     prm             [[buffer(5)]],
    device ushort*                gt_ring_k       [[buffer(6)]],
    device int*                   gt_ring_i       [[buffer(7)]],
    device int*                   eq_ring_i       [[buffer(8)]],
    device uint*                  gt_cnt          [[buffer(9)]],
    device uint*                  eq_cnt          [[buffer(10)]],
    device atomic_uint*           ovf_flag        [[buffer(11)]],
    device ushort*                bgt_ring_k      [[buffer(12)]],
    device int*                   bgt_ring_i      [[buffer(13)]],
    device int*                   beq_ring_i      [[buffer(14)]],
    device uint*                  bgt_cnt         [[buffer(15)]],
    device uint*                  beq_cnt         [[buffer(16)]],
    constant BatchedV41StatePool* sp              [[buffer(17)]],
    constant MultiSeqMeta*        ms_meta         [[buffer(18)]],
    const device int*             vis_per_req_opt [[buffer(19)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim); // 128
    constexpr int H = int(kIdxHeads);   // 32
    const int S          = prm.S;
    const int P          = prm.P;
    const int before     = prm.before;
    const int ratio      = prm.ratio;
    const int S_K        = prm.S_K;
    const int gt_cap     = prm.gt_cap;
    const int eq_cap     = prm.eq_cap;
    const int K_val      = prm.K_val;
    const int q_tile_off = kHasMultiSeq ? prm.q_tile_off : 0;

    const int split_id = int(tgid.x);
    const int q_blk    = int(tgid.y);
    int q_beg, q_end, P_seq, before_off;
    uint slot;
    if (kHasMultiSeq) {
        const uint g_ty   = tgid.y + uint(prm.tgid_y_off);
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        uint my_seq = 0u, my_ltile = 0u, tile_acc = 0u;
        bool found  = false;
        for (uint r = 0u; r < n_seqs; ++r) {
            const uint sl = ms_meta->seq_len[r];
            const uint nt = (sl + 63u) >> 6;
            if (g_ty < tile_acc + nt) {
                my_seq   = r;
                my_ltile = g_ty - tile_acc;
                found    = true;
                break;
            }
            tile_acc += nt;
        }
        if (!found) return;
        const int s_off = int(ms_meta->seq_offset[my_seq]);
        const int s_len = int(ms_meta->seq_len[my_seq]);
        q_beg      = s_off + int(my_ltile * 64u);
        q_end      = min(s_off + s_len, min(q_tile_off + S, q_beg + 64));
        if (q_beg >= q_end) return;
        slot       = uint(ms_meta->slot_id[my_seq]);
        before_off = ms_meta->seq_start_pos[my_seq] - s_off;
        const int end_pos = ms_meta->seq_start_pos[my_seq] + s_len - 1;
        P_seq = (end_pos >= 0 && ratio > 0) ? min(P, (end_pos + 1) / ratio) : 0;
    } else {
        q_beg      = q_blk * 64;
        q_end      = min(S, q_beg + 64);
        if (q_beg >= q_end) return;
        slot       = prm.slot_id;
        before_off = before;
        P_seq      = P;
    }

    // EXACT 8.000 KiB key tile (half of BF16 k_bf[64][128]!) + shared 4.000 KiB stage buffer
    // (reused across q_i8[2*16*128] during matmul2d and out_i32[2*16*32] during staggered drain).
    // Total static TGMem = 8,192 + 4,096 + 128 + 32 + 20 = 12,468 B <= 16,384 B (2 TG/core M5 Ultra!).
    threadgroup int8_t  k_i8[64 * 128];       // 8,192 B (128-B row aligned)
    alignas(16) threadgroup int32_t stage_i32[2 * 16 * 32]; // 4,096 B shared q_i8 / out_i32
    threadgroup int8_t* q_i8 = reinterpret_cast<threadgroup int8_t*>(stage_i32);
    threadgroup int     q_exp_tg[2 * 16];
    threadgroup uchar   q_ok_tg[2 * 16];
    threadgroup atomic_uint k_emin_ag;
    threadgroup atomic_uint k_emax_ag;
    threadgroup atomic_uint k_misfit_lo;
    threadgroup atomic_uint k_misfit_hi;
    threadgroup int     k_tile_emin;

    if (tid < 64u) {
        const int gs = q_beg + int(tid);
        if (gs < q_end) {
            const int gs_loc = gs - q_tile_off;
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            if constexpr (DO_BLOCKS) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            }
        }
    }

    // Unscaled int8 x int8 -> int32 (100% immune to Xcode 27.3:9442-9450 scaled truncation on macOS 27.2.1!)
    constexpr auto desc_i8 = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_i8_acc = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_i8, execution_simdgroup> op_i8_mul;
    matmul2d<desc_i8_acc, execution_simdgroup> op_i8_acc;

    const int row_half = int(sg >> 1); // 0..1
    const int k_half   = int(sg & 1);  // 0..1 (32 keys per SG)
    const int k_off    = k_half * 32;
    const int total_tiles  = (P_seq + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        if (!kHasVisArr && (t0 * 64 + 1) * ratio - 1 > (before_off + q_end - 1)) break;

        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            if (!kHasVisArr && (tg_n + 1) * ratio - 1 > (before_off + q_end - 1)) break;

            const device uchar* tile_keys = (tg_n < P_seq)
                ? p5_key_ptr(keys, sp, prm.kv_src_idx, slot, tg_n)
                : nullptr;

            // Step 1: Compute tile-wide [k_emin, k_emax] and misfit mask (e_g==0xFF or spread>3)
            if (tid == 0u) {
                atomic_store_explicit(&k_emin_ag, 255u, memory_order_relaxed);
                atomic_store_explicit(&k_emax_ag, 0u, memory_order_relaxed);
                atomic_store_explicit(&k_misfit_lo, 0u, memory_order_relaxed);
                atomic_store_explicit(&k_misfit_hi, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 64u) {
                const int key_global = tg_n + int(tid);
                if (key_global < P_seq && tile_keys != nullptr) {
                    const uint sc32 = *reinterpret_cast<const device uint*>(
                        tile_keys + ulong(tid) * ulong(kIdxRowBytes) + 64ul);
                    const uint e0 = sc32 & 0xFFu;
                    const uint e1 = (sc32 >> 8) & 0xFFu;
                    const uint e2 = (sc32 >> 16) & 0xFFu;
                    const uint e3 = sc32 >> 24;
                    const bool has_nan = (e0 == 0xFFu) || (e1 == 0xFFu) || (e2 == 0xFFu) || (e3 == 0xFFu);
                    if (has_nan) {
                        if (tid < 32u) atomic_fetch_or_explicit(&k_misfit_lo, 1u << (tid & 31u), memory_order_relaxed);
                        else           atomic_fetch_or_explicit(&k_misfit_hi, 1u << ((tid - 32u) & 31u), memory_order_relaxed);
                    } else {
                        const uint mn = min(min(e0, e1), min(e2, e3));
                        const uint mx = max(max(e0, e1), max(e2, e3));
                        atomic_fetch_min_explicit(&k_emin_ag, mn, memory_order_relaxed);
                        atomic_fetch_max_explicit(&k_emax_ag, mx, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint t_emin = atomic_load_explicit(&k_emin_ag, memory_order_relaxed);
            const uint t_emax = atomic_load_explicit(&k_emax_ag, memory_order_relaxed);
            if (tid == 0u) {
                k_tile_emin = (t_emin <= t_emax) ? int(t_emin) : 127;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int emin_base = k_tile_emin;

            // Step 2: Pack lossless int8_t k_i8[64][128] = 2 * E2M1 << (e_g - emin_base) in [-96,+96]
            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P_seq && tile_keys != nullptr) {
                const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
                const uint sc32 = *reinterpret_cast<const device uint*>(kp + 64ul);
                const uint e_lo = (half_d == 0) ? (sc32 & 0xFFu)        : ((sc32 >> 16) & 0xFFu);
                const uint e_hi = (half_d == 0) ? ((sc32 >> 8) & 0xFFu) : (sc32 >> 24);
                const bool k_ok = (e_lo != 0xFFu) && (e_hi != 0xFFu) &&
                                  (int(e_lo) >= emin_base) && (int(e_lo) - emin_base <= 3) &&
                                  (int(e_hi) >= emin_base) && (int(e_hi) - emin_base <= 3);
                if (!k_ok) {
                    if (key_local < 32) atomic_fetch_or_explicit(&k_misfit_lo, 1u << (uint(key_local) & 31u), memory_order_relaxed);
                    else                atomic_fetch_or_explicit(&k_misfit_hi, 1u << (uint(key_local - 32) & 31u), memory_order_relaxed);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 64; ++i) k_i8[key_local * 128 + half_d * 64 + i] = int8_t(0);
                } else {
                    const uint s0 = uint(int(e_lo) - emin_base);
                    const uint s1 = uint(int(e_hi) - emin_base);
                    const device uchar* pk = kp + half_d * 32;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 16; ++i) {
                        const uchar b = pk[i];
                        k_i8[key_local * 128 + half_d * 64 + i * 2 + 0] = int8_t(p5_e2m1_x2_i8(b & 0xFu) << (s0 & 3u));
                        k_i8[key_local * 128 + half_d * 64 + i * 2 + 1] = int8_t(p5_e2m1_x2_i8(b >> 4)   << (s0 & 3u));
                    }
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 16; ++i) {
                        const uchar b = pk[16 + i];
                        k_i8[key_local * 128 + half_d * 64 + 32 + i * 2 + 0] = int8_t(p5_e2m1_x2_i8(b & 0xFu) << (s1 & 3u));
                        k_i8[key_local * 128 + half_d * 64 + 32 + i * 2 + 1] = int8_t(p5_e2m1_x2_i8(b >> 4)   << (s1 & 3u));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 64; ++i) k_i8[key_local * 128 + half_d * 64 + i] = int8_t(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint misfit_mask_sg = (k_half == 0)
                ? atomic_load_explicit(&k_misfit_lo, memory_order_relaxed)
                : atomic_load_explicit(&k_misfit_hi, memory_order_relaxed);
            const int sn = tg_n + k_off;

            auto tK_sub = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
                k_i8 + k_off * 128, dextents<int, 2>(128, 32));
            auto tQ_sub = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
                q_i8 + row_half * (16 * 128), dextents<int, 2>(128, 16));
            auto tO_sub = tensor<threadgroup int32_t, extents<int, 32, 16>, tensor_inline>(
                stage_i32 + row_half * (16 * 32), extents<int, 32, 16>());

            // Process 4 tiles of 16 query rows (64 rows total): row_half owns 2 x 16 = 32 rows.
            // Keep ALL 4 SGs executing every threadgroup_barrier uniformly (no early break on partial query tails!).
            for (int tm = 0; tm < 2; ++tm) {
                const int qr_beg = q_beg + row_half * 32 + tm * 16;
                const bool sg_active = (qr_beg < q_end);
                const int n_qrows = sg_active ? min(16, q_end - qr_beg) : 0;

                // Explicit scalar registers (16 floats -> 0 B stack alloca!)
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
                const int my_key_g = sn + int(lane);
                const bool my_key_valid = sg_active && (my_key_g < P_seq) && (tile_keys != nullptr);
                const bool my_key_misfit = ((misfit_mask_sg >> (lane & 31u)) & 1u) != 0u;

                for (int h = 0; h < H; ++h) {
                    // Encode Q[qr_beg..qr_beg+15, h] into q_i8[row_half] cooperatively (only k_half == 0 writes!)
                    if (k_half == 0 && sg_active) {
                        for (int r = 0; r < 16; ++r) {
                            const int qr = qr_beg + min(r, n_qrows - 1);
                            const device bfloat16_t* qp = q + ulong(qr) * ulong(H * D) + ulong(h * D);
                            uint4 bits4 = uint4(
                                uint(as_type<ushort>(qp[lane * 4 + 0])),
                                uint(as_type<ushort>(qp[lane * 4 + 1])),
                                uint(as_type<ushort>(qp[lane * 4 + 2])),
                                uint(as_type<ushort>(qp[lane * 4 + 3])));
                            bool lane_ok = true;
                            int l_min_p = 100000;
                            int l_max_msb = -100000;
                            #pragma clang loop unroll(full)
                            for (int j = 0; j < 4; ++j) {
                                const uint bj = bits4[j];
                                const uint ae = bj & 0x7FFFu;
                                if ((ae & 0x7F80u) == 0x7F80u) {
                                    lane_ok = false; // NaN / Inf -> BF16 fallback
                                } else if (ae != 0u) {
                                    const uint e = (bj >> 7) & 0xFFu;
                                    if (e == 0u) {
                                        lane_ok = false; // subnormal -> BF16 fallback
                                    } else {
                                        const uint m = 0x80u | (bj & 0x7Fu);
                                        const int tz = int(ctz(m));
                                        const int vp = int(e) - 134 + tz;
                                        const int mp = int(e) - 127;
                                        l_min_p   = min(l_min_p, vp);
                                        l_max_msb = max(l_max_msb, mp);
                                    }
                                }
                            }
                            const bool row_fin = !simd_any(!lane_ok);
                            const int min_p    = simd_min(l_min_p);
                            const int max_msb  = simd_max(l_max_msb);
                            const bool all_z   = (min_p > max_msb);
                            const int spr      = all_z ? 0 : (max_msb - min_p);
                            const bool row_ok  = row_fin && (all_z || (spr <= 6));
                            if (row_ok) {
                                threadgroup int8_t* dst = q_i8 + (row_half * 16 + r) * 128 + int(lane) * 4;
                                #pragma clang loop unroll(full)
                                for (int j = 0; j < 4; ++j) {
                                    const uint bj = bits4[j];
                                    const uint ae = bj & 0x7FFFu;
                                    int8_t qv = 0;
                                    if (ae != 0u) {
                                        const int e = int((bj >> 7) & 0xFFu);
                                        const int m = int(0x80u | (bj & 0x7Fu));
                                        const int sh = (e - 134) - min_p; // >= -7
                                        const uint sh_u = uint((sh >= 0) ? sh : -sh) & 31u;
                                        const int mag = (sh >= 0) ? (m << sh_u) : (m >> sh_u);
                                        qv = int8_t((bj & 0x8000u) ? -mag : mag);
                                    }
                                    dst[j] = qv;
                                }
                            }
                            if (lane == 0u) {
                                q_ok_tg[row_half * 16 + r]  = row_ok ? 1u : 0u;
                                q_exp_tg[row_half * 16 + r] = all_z ? 0 : min_p;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Run unscaled int8 x int8 -> int32 across K = 128 (4 x BK=32) into register c_i32
                    auto sQ0 = tQ_sub.slice<32, 16>(0, 0);
                    auto sK0 = tK_sub.slice<32, 32>(0, 0);
                    auto c_i32 = op_i8_mul.template get_destination_cooperative_tensor<decltype(sQ0), decltype(sK0), int32_t>();
                    if (sg_active) {
                        op_i8_mul.run(sQ0, sK0, c_i32);
                        #pragma clang loop unroll(full)
                        for (int kk = 32; kk < 128; kk += 32) {
                            auto sQ = tQ_sub.slice<32, 16>(kk, 0);
                            auto sK = tK_sub.slice<32, 32>(kk, 0);
                            op_i8_acc.run(sQ, sK, c_i32);
                        }
                    }
                    // All 4 SGs finished reading q_i8; safely reuse stage_i32 as out_i32[2][16][32]!
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Staggered drain: k_half==0 then k_half==1 so SG pairs never alias stage_i32.
                    for (int kh_drain = 0; kh_drain < 2; ++kh_drain) {
                        if (sg_active && k_half == kh_drain) {
                            c_i32.store(tO_sub);
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            // Lane `lane` (0..31) owns key column `sn + lane` across all 16 query rows!
                            const device uchar* my_kp = my_key_valid
                                ? (tile_keys + ulong(k_off + int(lane)) * ulong(kIdxRowBytes))
                                : nullptr;
                            for (int r = 0; r < n_qrows; ++r) {
                                const int qr = qr_beg + r;
                                const bool use_i8 = (q_ok_tg[row_half * 16 + r] != 0u) && !my_key_misfit;
                                float dot_f = 0.0f;
                                if (my_key_valid) {
                                    if (use_i8) {
                                        const int32_t d_i32 = stage_i32[row_half * (16 * 32) + r * 32 + int(lane)];
                                        dot_f = p5_scale_i32_pow2(d_i32, q_exp_tg[row_half * 16 + r] + emin_base - 128);
                                    } else {
                                        dot_f = p5_dot_bf16_q_fp4_k_exact(q + ulong(qr) * ulong(H * D) + ulong(h * D), my_kp);
                                    }
                                }
                                const float wh = w[ulong(qr) * ulong(H) + ulong(h)];
                                const float inc = float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(dot_f))) * wh));
                                switch (r) {
                                    case  0: a0  += inc; break; case  1: a1  += inc; break;
                                    case  2: a2  += inc; break; case  3: a3  += inc; break;
                                    case  4: a4  += inc; break; case  5: a5  += inc; break;
                                    case  6: a6  += inc; break; case  7: a7  += inc; break;
                                    case  8: a8  += inc; break; case  9: a9  += inc; break;
                                    case 10: a10 += inc; break; case 11: a11 += inc; break;
                                    case 12: a12 += inc; break; case 13: a13 += inc; break;
                                    case 14: a14 += inc; break; case 15: a15 += inc; break;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                // Staggered drain of a0..a15 through stage_i32 (reused as float[2][16][32])
                // so accumulators stay 100% in scalar registers (0 B stack spill!) and ring-emit stays compact.
                threadgroup float* stage_f = reinterpret_cast<threadgroup float*>(stage_i32);
                for (int kh_emit = 0; kh_emit < 2; ++kh_emit) {
                    if (sg_active && k_half == kh_emit) {
                        const int sb = row_half * (16 * 32) + int(lane);
                        stage_f[sb +  0 * 32] = a0;  stage_f[sb +  1 * 32] = a1;
                        stage_f[sb +  2 * 32] = a2;  stage_f[sb +  3 * 32] = a3;
                        stage_f[sb +  4 * 32] = a4;  stage_f[sb +  5 * 32] = a5;
                        stage_f[sb +  6 * 32] = a6;  stage_f[sb +  7 * 32] = a7;
                        stage_f[sb +  8 * 32] = a8;  stage_f[sb +  9 * 32] = a9;
                        stage_f[sb + 10 * 32] = a10; stage_f[sb + 11 * 32] = a11;
                        stage_f[sb + 12 * 32] = a12; stage_f[sb + 13 * 32] = a13;
                        stage_f[sb + 14 * 32] = a14; stage_f[sb + 15 * 32] = a15;
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        // Emit > tau and == tau into split-private rings (identical contract to BF16 Pass 2!)
                        for (int r = 0; r < n_qrows; ++r) {
                            const int s = qr_beg + r;
                            const int s_loc = s - q_tile_off;
                            const int q_pos = before_off + s;
                            const int vis_s = kHasVisArr
                                ? max(0, min(P_seq, vis_per_req_opt[s]))
                                : ((ratio == 1) ? min(P_seq, q_pos + 1)
                                   : ((q_pos >= 0 && ratio > 0) ? min(P_seq, (ratio == 2) ? ((q_pos + 1) >> 1) : ((q_pos + 1) / ratio)) : 0));
                            const ushort tau = tau_in[s_loc];
                            const int p = sn + int(lane);
                            const float sc_r = stage_f[row_half * (16 * 32) + r * 32 + int(lane)];
                            const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(sc_r)) : 0x007Fu;
                    const uint is_gt = (p < vis_s && k16 > tau) ? 1u : 0u;
                    const uint is_eq = (p < vis_s && k16 == tau && k16 > 0x007Fu) ? 1u : 0u;

                    const uint g_off = simd_prefix_exclusive_sum(is_gt);
                    const uint g_tot = simd_sum(is_gt);
                    if (g_tot > 0u) {
                        uint g_base = 0u;
                        if (lane == 0u) {
                            g_base = atomic_fetch_add_explicit(
                                reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(s_loc)),
                                g_tot, memory_order_relaxed);
                            if (gt_cap <= 0 || g_base > uint(gt_cap) || g_tot > uint(gt_cap) - g_base) {
                                atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                            }
                        }
                        g_base = simd_broadcast_first(g_base);
                        if (is_gt != 0u) {
                            const uint dst = g_base + g_off;
                            if (int(dst) < gt_cap) {
                                const ulong rb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                                gt_ring_k[rb + dst] = k16;
                                gt_ring_i[rb + dst] = p;
                            }
                        }
                    }

                    const uint e_off = simd_prefix_exclusive_sum(is_eq);
                    const uint e_tot = simd_sum(is_eq);
                    if (e_tot > 0u) {
                        uint e_base = uint(eq_cap);
                        if (lane == 0u) {
                            device atomic_uint* eq_p = reinterpret_cast<device atomic_uint*>(
                                eq_cnt + ulong(split_id) * ulong(S) + ulong(s_loc));
                            if (atomic_load_explicit(eq_p, memory_order_relaxed) < uint(K_val)) {
                                e_base = atomic_fetch_add_explicit(eq_p, e_tot, memory_order_relaxed);
                                if (eq_cap <= 0 || e_base > uint(eq_cap) || e_tot > uint(eq_cap) - e_base) {
                                    atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                }
                            }
                        }
                        e_base = simd_broadcast_first(e_base);
                        if (is_eq != 0u && int(e_base) < eq_cap) {
                            const uint dst = e_base + e_off;
                            if (int(dst) < eq_cap) {
                                const ulong eb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                eq_ring_i[eb + dst] = p;
                            }
                        }
                    }

                    if constexpr (DO_BLOCKS) {
                        const ushort tau_blk = tau_blk_in[s_loc];
                        const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                        ushort bmax8 = max(k16, simd_shuffle_xor(k16, 1u));
                        bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 2u));
                        bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 4u));
                        const bool blk_rep = ((lane & 7u) == 0u);
                        const int blk = p >> 3;
                        if (prm.force_latest && blk == latest_blk) bmax8 = 0xFF80u;
                        const uint is_bgt = (blk_rep && blk <= latest_blk && bmax8 > tau_blk) ? 1u : 0u;
                        const uint is_beq = (blk_rep && blk <= latest_blk && bmax8 == tau_blk && bmax8 > 0x007Fu) ? 1u : 0u;

                        const uint bg_off = simd_prefix_exclusive_sum(is_bgt);
                        const uint bg_tot = simd_sum(is_bgt);
                        if (bg_tot > 0u) {
                            uint bg_base = 0u;
                            if (lane == 0u) {
                                bg_base = atomic_fetch_add_explicit(
                                    reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(s_loc)),
                                    bg_tot, memory_order_relaxed);
                                if (prm.bgt_cap <= 0 || bg_base > uint(prm.bgt_cap) || bg_tot > uint(prm.bgt_cap) - bg_base) {
                                    atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                }
                            }
                            bg_base = simd_broadcast_first(bg_base);
                            if (is_bgt != 0u) {
                                const uint dst = bg_base + bg_off;
                                if (int(dst) < prm.bgt_cap) {
                                    const ulong brb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                                    bgt_ring_k[brb + dst] = bmax8;
                                    bgt_ring_i[brb + dst] = blk;
                                }
                            }
                        }

                        const uint be_off = simd_prefix_exclusive_sum(is_beq);
                        const uint be_tot = simd_sum(is_beq);
                        if (be_tot > 0u) {
                            uint be_base = uint(prm.beq_cap);
                            if (lane == 0u) {
                                device atomic_uint* beq_p = reinterpret_cast<device atomic_uint*>(
                                    beq_cnt + ulong(split_id) * ulong(S) + ulong(s_loc));
                                if (atomic_load_explicit(beq_p, memory_order_relaxed) < uint(prm.K_blk)) {
                                    be_base = atomic_fetch_add_explicit(beq_p, be_tot, memory_order_relaxed);
                                    if (prm.beq_cap <= 0 || be_base > uint(prm.beq_cap) || be_tot > uint(prm.beq_cap) - be_base) {
                                        atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                    }
                                }
                            }
                            be_base = simd_broadcast_first(be_base);
                            if (is_beq != 0u && int(be_base) < prm.beq_cap) {
                                const uint dst = be_base + be_off;
                                if (int(dst) < prm.beq_cap) {
                                    const ulong beb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.beq_cap);
                                    beq_ring_i[beb + dst] = blk;
                                }
                            }
                        }
                    }
                }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("p5_prefill_pass2_ki8_noblocks")]]
kernel void p5_prefill_pass2_ki8_impl<false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_prefill_pass2_ki8_blocks")]]
kernel void p5_prefill_pass2_ki8_impl<true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

// Track G TGMem-Inline _v2 fp4xfp4 Prefill Pass 2:
// Stages (M=16, N=32, K=128) FP4 + UE8M0 inside TGMem tensor_inline (0 B DRAM bloat, kIdxRowBytes=68 B!).
// PAD128=false -> tight 3,264 B (+ 2,048 B out + 48 B nan = 5,360 B)
// PAD128=true  -> 128-B row-aligned data (256 FP4 elems/row) + 8-B scale rows
//                 (2,048+128+4,096+256+2,048+48 = 8,624 B < 16,384 B); uses
//                 dextents(256, M/N) + .slice<128, M/N>(0, 0) so BOTH extent/32
//                 and stride/32 equal 8 B/row unambiguously!
template <bool DO_BLOCKS, bool PAD128>
kernel void p5_prefill_pass2_fp4_tgmem_impl(
    const device bfloat16_t*      q               [[buffer(0)]],
    const device uchar*           keys            [[buffer(1)]],
    const device float*           w               [[buffer(2)]],
    const device ushort*          tau_in          [[buffer(3)]],
    const device ushort*          tau_blk_in      [[buffer(4)]],
    constant P5PrefillParams&     prm             [[buffer(5)]],
    device ushort*                gt_ring_k       [[buffer(6)]],
    device int*                   gt_ring_i       [[buffer(7)]],
    device int*                   eq_ring_i       [[buffer(8)]],
    device uint*                  gt_cnt          [[buffer(9)]],
    device uint*                  eq_cnt          [[buffer(10)]],
    device atomic_uint*           ovf_flag        [[buffer(11)]],
    device ushort*                bgt_ring_k      [[buffer(12)]],
    device int*                   bgt_ring_i      [[buffer(13)]],
    device int*                   beq_ring_i      [[buffer(14)]],
    device uint*                  bgt_cnt         [[buffer(15)]],
    device uint*                  beq_cnt         [[buffer(16)]],
    constant BatchedV41StatePool* sp              [[buffer(17)]],
    constant MultiSeqMeta*        ms_meta         [[buffer(18)]],
    const device int*             vis_per_req_opt [[buffer(19)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim); // 128
    constexpr int H = int(kIdxHeads);   // 32
    constexpr int kDataStrideB = PAD128 ? 128 : 64;
    constexpr int kScStrideB   = PAD128 ? 8   : 4;

    const int S          = prm.S;
    const int P          = prm.P;
    const int before     = prm.before;
    const int ratio      = prm.ratio;
    const int S_K        = prm.S_K;
    const int gt_cap     = prm.gt_cap;
    const int eq_cap     = prm.eq_cap;
    const int K_val      = prm.K_val;
    const int q_tile_off = kHasMultiSeq ? prm.q_tile_off : 0;

    const int split_id = int(tgid.x);
    const int q_blk    = int(tgid.y);
    int q_beg, q_end, P_seq, before_off;
    uint slot;
    if (kHasMultiSeq) {
        const uint g_ty   = tgid.y + uint(prm.tgid_y_off);
        const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
        uint my_seq = 0u, my_ltile = 0u, tile_acc = 0u;
        bool found  = false;
        for (uint r = 0u; r < n_seqs; ++r) {
            const uint sl = ms_meta->seq_len[r];
            const uint nt = (sl + 63u) >> 6;
            if (g_ty < tile_acc + nt) {
                my_seq   = r;
                my_ltile = g_ty - tile_acc;
                found    = true;
                break;
            }
            tile_acc += nt;
        }
        if (!found) return;
        const int s_off = int(ms_meta->seq_offset[my_seq]);
        const int s_len = int(ms_meta->seq_len[my_seq]);
        q_beg      = s_off + int(my_ltile * 64u);
        q_end      = min(s_off + s_len, min(q_tile_off + S, q_beg + 64));
        if (q_beg >= q_end) return;
        slot       = uint(ms_meta->slot_id[my_seq]);
        before_off = ms_meta->seq_start_pos[my_seq] - s_off;
        const int end_pos = ms_meta->seq_start_pos[my_seq] + s_len - 1;
        P_seq = (end_pos >= 0 && ratio > 0) ? min(P, (end_pos + 1) / ratio) : 0;
    } else {
        q_beg      = q_blk * 64;
        q_end      = min(S, q_beg + 64);
        if (q_beg >= q_end) return;
        slot       = prm.slot_id;
        before_off = before;
        P_seq      = P;
    }

    alignas(16) threadgroup uchar q_data[16 * kDataStrideB];
    threadgroup uchar q_sc[16 * kScStrideB];
    alignas(16) threadgroup uchar k_data[32 * kDataStrideB];
    threadgroup uchar k_sc[32 * kScStrideB];
    threadgroup float s_out[16 * 32]; // 2,048 B -> total 5,360 B (tight) / 8,624 B (pad128) <= 16,384 B!
    threadgroup uchar q_nan_tg[16];
    threadgroup uchar k_nan_tg[32];

    if (tid < 64u) {
        const int gs = q_beg + int(tid);
        if (gs < q_end) {
            const int gs_loc = gs - q_tile_off;
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(eq_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            if constexpr (DO_BLOCKS) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(beq_cnt + ulong(split_id) * ulong(S) + ulong(gs_loc)), 0u, memory_order_relaxed);
            }
        }
    }

    using tg_mx_t = tensor_blockwise<tensor_plane_scales, threadgroup metal_fp8_ue8m0_format, 32, 1>;
    constexpr auto desc_fp4 = matmul2d_descriptor(
        16, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_fp4, execution_simdgroups<4>> op_fp4;

    const int total_tiles  = (P_seq + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        if (!kHasVisArr && (t0 * 64 + 1) * ratio - 1 > (before_off + q_end - 1)) break;

        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            if (!kHasVisArr && (tg_n + 1) * ratio - 1 > (before_off + q_end - 1)) break;
            const device uchar* tile_keys = (tg_n < P_seq)
                ? p5_key_ptr(keys, sp, prm.kv_src_idx, slot, tg_n)
                : nullptr;

            // Two 32-key sub-tiles per 64-key tile (preserving kIdxRowBytes=68 B in DRAM!)
            for (int kh = 0; kh < 2; ++kh) {
                const int sn = tg_n + kh * 32;
                if (tid < 32u) {
                    const int kl = int(tid);
                    const int kg = sn + kl;
                    if (kg < P_seq && tile_keys != nullptr) {
                        const device uchar* kp = tile_keys + ulong(kh * 32 + kl) * ulong(kIdxRowBytes);
                        for (int b = 0; b < 64; ++b) k_data[kl * kDataStrideB + b] = kp[b];
                        if constexpr (PAD128) {
                            for (int b = 64; b < 128; ++b) k_data[kl * kDataStrideB + b] = 0u;
                            for (int b = 4; b < kScStrideB; ++b) k_sc[kl * kScStrideB + b] = 127u;
                        }
                        const uchar e0 = kp[64], e1 = kp[65], e2 = kp[66], e3 = kp[67];
                        k_sc[kl * kScStrideB + 0] = e0;
                        k_sc[kl * kScStrideB + 1] = e1;
                        k_sc[kl * kScStrideB + 2] = e2;
                        k_sc[kl * kScStrideB + 3] = e3;
                        k_nan_tg[kl] = ((e0 == 0xFFu) || (e1 == 0xFFu) || (e2 == 0xFFu) || (e3 == 0xFFu)) ? 1u : 0u;
                    } else {
                        for (int b = 0; b < kDataStrideB; ++b) k_data[kl * kDataStrideB + b] = 0u;
                        for (int b = 0; b < kScStrideB; ++b)   k_sc[kl * kScStrideB + b] = 127u;
                        k_nan_tg[kl] = 0u;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int qr_beg = q_beg; qr_beg < q_end; qr_beg += 16) {
                    const int n_qrows = min(16, q_end - qr_beg);
                    float acc_r[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // 4 rows/SG in registers (-2,048 B TGMem!)

                    for (int h = 0; h < H; ++h) {
                        // Cooperatively quantize Q[16, 128] -> MXFP4 E2M1 + UE8M0 inside TGMem (4 SGs x 4 rows)
                        for (int r = int(sg); r < 16; r += 4) {
                            bool row_ok = true;
                            if (r < n_qrows) {
                                const device bfloat16_t* qp = q + ulong(qr_beg + r) * ulong(H * D) + ulong(h * D);
                                for (int g = 0; g < 4; ++g) {
                                    const bool g_ok = p5_quant_q_group32_to_fp4(
                                        qp + g * 32,
                                        q_data + r * kDataStrideB + g * 16,
                                        q_sc[r * kScStrideB + g],
                                        lane);
                                    row_ok = row_ok && g_ok;
                                }
                                if constexpr (PAD128) {
                                    if (lane < 32u) {
                                        q_data[r * kDataStrideB + 64u + lane]       = 0u;
                                        q_data[r * kDataStrideB + 96u + lane]       = 0u;
                                    }
                                    if (lane >= 4u && lane < uint(kScStrideB)) q_sc[r * kScStrideB + lane] = 127u;
                                }
                            } else {
                                if (lane < 16u) {
                                    q_data[r * kDataStrideB + lane +  0u] = 0u;
                                    q_data[r * kDataStrideB + lane + 16u] = 0u;
                                    q_data[r * kDataStrideB + lane + 32u] = 0u;
                                    q_data[r * kDataStrideB + lane + 48u] = 0u;
                                    if constexpr (PAD128) {
                                        q_data[r * kDataStrideB + lane +  64u] = 0u;
                                        q_data[r * kDataStrideB + lane +  80u] = 0u;
                                        q_data[r * kDataStrideB + lane +  96u] = 0u;
                                        q_data[r * kDataStrideB + lane + 112u] = 0u;
                                    }
                                }
                                if (lane < uint(kScStrideB)) q_sc[r * kScStrideB + lane] = 127u;
                            }
                            if (lane == 0u) q_nan_tg[r] = row_ok ? 0u : 1u;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        // Stage TGMem tensor_inline FP4xFP4 (0 B DRAM bloat!)
                        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
                            s_out, dextents<int, 2>(32, 16));
                        if constexpr (PAD128) {
                            auto tQ_full = tensor<threadgroup metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, tg_mx_t>(
                                q_data, dextents<int, 2>(256, 16), tg_mx_t(q_sc));
                            auto tK_full = tensor<threadgroup metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, tg_mx_t>(
                                k_data, dextents<int, 2>(256, 32), tg_mx_t(k_sc));
                            auto tQ = tQ_full.slice<128, 16>(0, 0);
                            auto tK = tK_full.slice<128, 32>(0, 0);
                            op_fp4.run(tQ, tK, tS);
                        } else {
                            auto tQ = tensor<threadgroup metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, tg_mx_t>(
                                q_data, dextents<int, 2>(128, 16), tg_mx_t(q_sc));
                            auto tK = tensor<threadgroup metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline, tg_mx_t>(
                                k_data, dextents<int, 2>(128, 32), tg_mx_t(k_sc));
                            op_fp4.run(tQ, tK, tS);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (int ri = 0; ri < 4; ++ri) {
                            const int r = int(sg) + ri * 4;
                            if (r < n_qrows) {
                                const float wh = w[ulong(qr_beg + r) * ulong(H) + ulong(h)];
                                const float d_raw = (q_nan_tg[r] != 0u || k_nan_tg[lane] != 0u)
                                    ? NAN
                                    : s_out[r * 32 + int(lane)];
                                acc_r[ri] += float(bfloat16_t(float(bfloat16_t(p5_relu_nan_safe(d_raw))) * wh));
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    // Emit > tau and == tau into split-private rings
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r = int(sg) + ri * 4;
                        if (r >= n_qrows) continue;
                        const int s = qr_beg + r;
                        const int s_loc = s - q_tile_off;
                        const int q_pos = before_off + s;
                        const int vis_s = kHasVisArr
                            ? max(0, min(P_seq, vis_per_req_opt[s]))
                            : ((ratio == 1) ? min(P_seq, q_pos + 1)
                               : ((q_pos >= 0 && ratio > 0) ? min(P_seq, (ratio == 2) ? ((q_pos + 1) >> 1) : ((q_pos + 1) / ratio)) : 0));
                        const ushort tau = tau_in[s_loc];
                        const int p = sn + int(lane);
                        const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(acc_r[ri])) : 0x007Fu;
                        const uint is_gt = (p < vis_s && k16 > tau) ? 1u : 0u;
                        const uint is_eq = (p < vis_s && k16 == tau && k16 > 0x007Fu) ? 1u : 0u;

                        const uint g_off = simd_prefix_exclusive_sum(is_gt);
                        const uint g_tot = simd_sum(is_gt);
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (lane == 0u) {
                                g_base = atomic_fetch_add_explicit(
                                    reinterpret_cast<device atomic_uint*>(gt_cnt + ulong(split_id) * ulong(S) + ulong(s_loc)),
                                    g_tot, memory_order_relaxed);
                                if (gt_cap <= 0 || g_base > uint(gt_cap) || g_tot > uint(gt_cap) - g_base) {
                                    atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                }
                            }
                            g_base = simd_broadcast_first(g_base);
                            if (is_gt != 0u) {
                                const uint dst = g_base + g_off;
                                if (int(dst) < gt_cap) {
                                    const ulong rb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                                    gt_ring_k[rb + dst] = k16;
                                    gt_ring_i[rb + dst] = p;
                                }
                            }
                        }

                        const uint e_off = simd_prefix_exclusive_sum(is_eq);
                        const uint e_tot = simd_sum(is_eq);
                        if (e_tot > 0u) {
                            uint e_base = uint(eq_cap);
                            if (lane == 0u) {
                                device atomic_uint* eq_p = reinterpret_cast<device atomic_uint*>(
                                    eq_cnt + ulong(split_id) * ulong(S) + ulong(s_loc));
                                if (atomic_load_explicit(eq_p, memory_order_relaxed) < uint(K_val)) {
                                    e_base = atomic_fetch_add_explicit(eq_p, e_tot, memory_order_relaxed);
                                    if (eq_cap <= 0 || e_base > uint(eq_cap) || e_tot > uint(eq_cap) - e_base) {
                                        atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                    }
                                }
                            }
                            e_base = simd_broadcast_first(e_base);
                            if (is_eq != 0u && int(e_base) < eq_cap) {
                                const uint dst = e_base + e_off;
                                if (int(dst) < eq_cap) {
                                    const ulong eb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                    eq_ring_i[eb + dst] = p;
                                }
                            }
                        }

                        if constexpr (DO_BLOCKS) {
                            const ushort tau_blk = tau_blk_in[s_loc];
                            const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                            ushort bmax8 = max(k16, simd_shuffle_xor(k16, 1u));
                            bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 2u));
                            bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 4u));
                            const bool blk_rep = ((lane & 7u) == 0u);
                            const int blk = p >> 3;
                            if (prm.force_latest && blk == latest_blk) bmax8 = 0xFF80u;
                            const uint is_bgt = (blk_rep && blk <= latest_blk && bmax8 > tau_blk) ? 1u : 0u;
                            const uint is_beq = (blk_rep && blk <= latest_blk && bmax8 == tau_blk && bmax8 > 0x007Fu) ? 1u : 0u;

                            const uint bg_off = simd_prefix_exclusive_sum(is_bgt);
                            const uint bg_tot = simd_sum(is_bgt);
                            if (bg_tot > 0u) {
                                uint bg_base = 0u;
                                if (lane == 0u) {
                                    bg_base = atomic_fetch_add_explicit(
                                        reinterpret_cast<device atomic_uint*>(bgt_cnt + ulong(split_id) * ulong(S) + ulong(s_loc)),
                                        bg_tot, memory_order_relaxed);
                                    if (prm.bgt_cap <= 0 || bg_base > uint(prm.bgt_cap) || bg_tot > uint(prm.bgt_cap) - bg_base) {
                                        atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                    }
                                }
                                bg_base = simd_broadcast_first(bg_base);
                                if (is_bgt != 0u) {
                                    const uint dst = bg_base + bg_off;
                                    if (int(dst) < prm.bgt_cap) {
                                        const ulong brb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                                        bgt_ring_k[brb + dst] = bmax8;
                                        bgt_ring_i[brb + dst] = blk;
                                    }
                                }
                            }

                            const uint be_off = simd_prefix_exclusive_sum(is_beq);
                            const uint be_tot = simd_sum(is_beq);
                            if (be_tot > 0u) {
                                uint be_base = uint(prm.beq_cap);
                                if (lane == 0u) {
                                    device atomic_uint* beq_p = reinterpret_cast<device atomic_uint*>(
                                        beq_cnt + ulong(split_id) * ulong(S) + ulong(s_loc));
                                    if (atomic_load_explicit(beq_p, memory_order_relaxed) < uint(prm.K_blk)) {
                                        be_base = atomic_fetch_add_explicit(beq_p, be_tot, memory_order_relaxed);
                                        if (prm.beq_cap <= 0 || be_base > uint(prm.beq_cap) || be_tot > uint(prm.beq_cap) - be_base) {
                                            atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);
                                        }
                                    }
                                }
                                be_base = simd_broadcast_first(be_base);
                                if (is_beq != 0u && int(be_base) < prm.beq_cap) {
                                    const uint dst = be_base + be_off;
                                    if (int(dst) < prm.beq_cap) {
                                        const ulong beb = (ulong(s_loc) * ulong(S_K) + ulong(split_id)) * ulong(prm.beq_cap);
                                        beq_ring_i[beb + dst] = blk;
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

template [[host_name("p5_prefill_pass2_fp4_tgmem_noblocks")]]
kernel void p5_prefill_pass2_fp4_tgmem_impl<false, false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_prefill_pass2_fp4_tgmem_blocks")]]
kernel void p5_prefill_pass2_fp4_tgmem_impl<true, false>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_prefill_pass2_fp4_tgmem_pad128_noblocks")]]
kernel void p5_prefill_pass2_fp4_tgmem_impl<false, true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

template [[host_name("p5_prefill_pass2_fp4_tgmem_pad128_blocks")]]
kernel void p5_prefill_pass2_fp4_tgmem_impl<true, true>(
    const device bfloat16_t*, const device uchar*, const device float*,
    const device ushort*, const device ushort*, constant P5PrefillParams&,
    device ushort*, device int*, device int*, device uint*, device uint*, device atomic_uint*,
    device ushort*, device int*, device int*, device uint*, device uint*,
    constant BatchedV41StatePool*, constant MultiSeqMeta*, const device int*, uint, uint, uint, uint3);

// ============================================================================
// 6. UP2-P8 v3 CROWN-JEWEL P5 VERIFY KERNELS (Statically Proven in RT2-D3!)
//    (a) p5_v3_verify_hq_dbuf32_k32:
//        - Cooperative double-buffered k_bf[2][32][128] = 16,384 B (union hist[16][256])
//        - Grid: (S_K, B, 1) | tpg = 32 * R_CHUNK (R_CHUNK in 2..8; tile R > 8!)
//        - 1x FP4->BF16 decode (11.07 ms hidden under 46.0 ms NAX!), 0 key shuffles,
//          100% M=32 NAX fill, 0 cross-B leakage, FTZ-safe sc_u8<=240 fold,
//          full a5226866 sp->max_batch / kDoBlocks / kFuseHist / ragged / <=128 MiB guard!
//    (b) p5_v3_verify_postcand_soa_4tg:
//        - Dedicated Split-SoA post-candidate verify (int32_t* cblks, cb>=0, pg<max_pages,
//          0x007Fu invalid emit, 8-slab hi[4], sp->max_batch, FTZ-safe decode).
//    (c) p5_v3_walkfirst_reg16k_scalar_noalloca:
//        - Explicit-scalar uint32_t p0..p15 (0 allocas in -O2 AIR!), 8-shard hist[8][256],
//          1-pass prefix-sum tie emit (2 barriers vs 96!), ovf_out, leading -1,
//          tau > 0x007Fu, simd_vote::vote_t, 0x007Fu check on vis <= 512.
//    (d) p5_write_ovf_indirect_args:
//        - Zero-sync GPU indirect dispatch args writer for Option B overflow fallback.
// ============================================================================
struct alignas(16) P5V3VerifyHqParams {
    uint32_t B;
    uint32_t R_uniform;
    uint32_t r_chunk_base;    // supports R > 8 by tiling R in chunks of <= 8!
    uint32_t r_chunk_len;     // active chunk length (2..8)
    uint32_t P_stride;
    uint32_t S_K;
    uint32_t kv_src_idx;
    uint32_t flags;           // bit 0: ragged seq_offsets/lens; bit 1: active_slots[b]
    uint32_t force_latest;    // L20 force_latest=1 -> 0xFF80u
    uint32_t scores_cap_rows; // hard OOB guard vs sc.idx_scores_u16 (128 MiB / (P_stride*2))
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(P5V3VerifyHqParams) == 48u, "P5V3VerifyHqParams must be 48 B");

union alignas(16) P5V3DbufTg {
    bfloat16_t  k_bf[2][32][128]; // 16,384 B (double-buffered 32-key tile, 2 TGs/core!)
    atomic_uint hist[16][256];    // 16,384 B (16-sharded hi-8 histogram post-score!)
};
static_assert(sizeof(P5V3DbufTg) == 16384u, "P5V3DbufTg must be exact 16,384 B!");

static inline void p5_v3_stage_tile32(
    threadgroup bfloat16_t dst[32][128],
    const device uchar* req_keys,
    constant BatchedV41StatePool* sp,
    uint kv_src_idx,
    uint slot_id,
    int  pos_base,
    int  max_vis,
    uint tid,
    uint tpg)
{
    const P5KeyPtr tk = p5_key_ptrs(req_keys, sp, kv_src_idx, slot_id, pos_base);
    // 32 keys * 128 dims / 4 = 1,024 fp4x4 units -> cooperative across tpg (64..256 thr)!
    for (uint u = tid; u < 1024u; u += tpg) {
        const uint k_loc = u >> 5;   // 0..31
        const uint g4    = u & 31u;  // 0..31 (4 dims each -> 128 dims)
        const uint grp32 = g4 >> 3;  // 0..3 (32-dim scale block)
        if (tk.fp4 != nullptr && pos_base + int(k_loc) < max_vis) {
            const uchar sc_u8 = tk.sc[ulong(k_loc) * ulong(tk.sc_stride) + ulong(grp32)];
            const ushort nib4 = *reinterpret_cast<const device ushort*>(
                tk.fp4 + ulong(k_loc) * ulong(tk.fp4_stride) + ulong(g4) * 2ul);
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&dst[k_loc][g4 * 4u]) =
                vec<bfloat16_t, 4>(p5_fp4x4_scaled_ftz_safe(nib4, sc_u8));
        } else {
            *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&dst[k_loc][g4 * 4u]) =
                vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
    }
}

kernel void p5_v3_verify_hq_dbuf32_k32(
    const device bfloat16_t*      q            [[buffer(0)]],
    const device uchar*           keys         [[buffer(1)]],
    const device float*           w            [[buffer(2)]],
    const device int32_t*         vis_per_q    [[buffer(3)]],
    const device uint32_t*        seq_offsets  [[buffer(4)]],
    const device uint32_t*        seq_lens     [[buffer(5)]],
    const device uint16_t*        active_slots [[buffer(6)]],
    constant P5V3VerifyHqParams&  prm          [[buffer(7)]],
    device ushort*                scores_u16   [[buffer(8)]],
    device ushort*                bmax_u16     [[buffer(9)]],
    device uint*                  split_hist   [[buffer(10)]],
    device uint*                  split_bhist  [[buffer(11)]],
    constant BatchedV41StatePool* sp           [[buffer(12)]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tpg_v [[threads_per_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]])
{
    const uint tpg      = tpg_v.x;
    const uint split_id = tgid.x;
    const uint b        = tgid.y;
    if (b >= prm.B || split_id >= prm.S_K) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint seq_off    = has_ragged ? seq_offsets[b] : (b * prm.R_uniform);
    const uint R_b        = has_ragged ? seq_lens[b]    : prm.R_uniform;
    if (prm.r_chunk_base >= R_b) return;
    const uint n_q   = min(prm.r_chunk_len, R_b - prm.r_chunk_base);
    const uint q_beg = seq_off + prm.r_chunk_base;
    const uint slot  = ((prm.flags & 2u) != 0u) ? uint(active_slots[b]) : b;

    // Hard OOB safety against 128 MiB idx_scores_u16 cap (chunk callers must keep q_glob < scores_cap_rows)
    if (prm.scores_cap_rows > 0u && q_beg + n_q > prm.scores_cap_rows) return;

    const int P_stride   = int(prm.P_stride);
    const int blk_stride = (P_stride + 7) >> 3;
    int max_vis = 0;
    for (uint qi = 0u; qi < n_q; ++qi) max_vis = max(max_vis, vis_per_q[q_beg + qi]);
    max_vis = min(max_vis, P_stride);

    if (max_vis <= 0) {
        if (kFuseHist) {
            for (uint qi = 0u; qi < n_q; ++qi) {
                const ulong sh_off = (ulong(q_beg + qi) * ulong(prm.S_K) + ulong(split_id)) * 256ul;
                for (uint i = tid; i < 256u; i += tpg) {
                    split_hist[sh_off + i] = 0u;
                    if (kDoBlocks) split_bhist[sh_off + i] = 0u;
                }
            }
        }
        return;
    }

    const int n_tiles  = (max_vis + 31) >> 5;
    const int S_K      = int(prm.S_K);
    const int t_per_sp = (n_tiles + S_K - 1) / S_K;
    const int t_beg    = min(n_tiles, int(split_id) * t_per_sp);
    const int t_end    = min(n_tiles, t_beg + t_per_sp);
    if (t_beg >= t_end) {
        if (kFuseHist) {
            for (uint qi = 0u; qi < n_q; ++qi) {
                const ulong sh_off = (ulong(q_beg + qi) * ulong(prm.S_K) + ulong(split_id)) * 256ul;
                for (uint i = tid; i < 256u; i += tpg) {
                    split_hist[sh_off + i] = 0u;
                    if (kDoBlocks) split_bhist[sh_off + i] = 0u;
                }
            }
        }
        return;
    }

    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b) * ulong(P_stride) * ulong(kIdxRowBytes))
        : nullptr;

    threadgroup P5V3DbufTg tg;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const bool sg_active = (sg < n_q);
    const uint q_glob = q_beg + min(sg, n_q - 1u);
    const int vis_q   = min(P_stride, vis_per_q[q_glob]);
    const int latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;
    const device bfloat16_t* qb = q + ulong(q_glob) * ulong(kIdxHeads * kIdxHeadDim);
    const device float*      wb = w + ulong(q_glob) * ulong(kIdxHeads);
    device ushort*           sc_out = scores_u16 + ulong(q_glob) * ulong(P_stride);
    device ushort*           bm_out = kDoBlocks ? (bmax_u16 + ulong(q_glob) * ulong(blk_stride)) : nullptr;
    const float w0 = wb[fm], w8 = wb[fm + 8], w16 = wb[fm + 16], w24 = wb[fm + 24];

    // Prologue: load tile t_beg into buffer 0
    uint buf = 0u;
    p5_v3_stage_tile32(tg.k_bf[buf], req_keys, sp, prm.kv_src_idx, slot, t_beg << 5, max_vis, tid, tpg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int tile = t_beg; tile < t_end; ++tile) {
        const uint next_buf = buf ^ 1u;
        const int pos_base = tile << 5;

        // Overlap tile+1 cooperative decode with tile NAX matmul2d (1 bar/tile!)
        if (tile + 1 < t_end) {
            p5_v3_stage_tile32(tg.k_bf[next_buf], req_keys, sp, prm.kv_src_idx, slot, (tile + 1) << 5, max_vis, tid, tpg);
        }

        if (sg_active && pos_base < vis_q) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }

            #pragma clang loop unroll(disable)
            for (uint kk = 0u; kk < kIdxHeadDim; kk += 32u) {
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const uint kd = kk + uint(kh) * 16u;
                    const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[buf][0  + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[buf][8  + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb2 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[buf][16 + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb3 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&tg.k_bf[buf][24 + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm) * 128u + kd + uint(fn));
                    const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 8) * 128u + kd + uint(fn));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 16 + 0  + j] = vb0[j];
                        ct_b[kh * 16 + 4  + j] = vb1[j];
                        ct_b[kh * 16 + 8  + j] = vb2[j];
                        ct_b[kh * 16 + 12 + j] = vb3[j];
                        ct_a[kh * 8 + j]       = va0[j];
                        ct_a[kh * 8 + 4 + j]   = va1[j];
                    }
                }
                op.run(ct_a, ct_b, c0);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const uint kd = kk + uint(kh) * 16u;
                    const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 16) * 128u + kd + uint(fn));
                    const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 24) * 128u + kd + uint(fn));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_a[kh * 8 + j]     = va0[j];
                        ct_a[kh * 8 + 4 + j] = va1[j];
                    }
                }
                op.run(ct_a, ct_b, c1);
            }

            float sum_k[2][4];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e0 = tn * 8 + j;
                    const short e1 = tn * 8 + 4 + j;
                    float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                             + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                    float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                             + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                    float acc_v = a0 + a1;
                    acc_v += simd_shuffle_xor(acc_v, 2u);
                    acc_v += simd_shuffle_xor(acc_v, 4u);
                    acc_v += simd_shuffle_xor(acc_v, 16u);
                    sum_k[tn][j] = acc_v;
                }
            }
            if (fm == 0) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    ushort bmax4 = 0x007Fu;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const int pos = pos_base + int(tn) * 16 + int(fn) + int(j);
                        const ushort k16 = (pos < vis_q) ? bf16_ordered_exact(bfloat16_t(sum_k[tn][j])) : 0x007Fu;
                        if (pos < vis_q) sc_out[pos] = k16;
                        if (kDoBlocks) bmax4 = max(bmax4, k16);
                    }
                    if (kDoBlocks) {
                        const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                        if ((fn & 4) == 0) {
                            const int blk = (pos_base + int(tn) * 16 + int(fn)) >> 3;
                            if (blk <= latest_blk) {
                                bm_out[blk] = (prm.force_latest != 0u && blk == latest_blk) ? 0xFF80u : bmax8;
                            }
                        }
                    }
                }
            }
        }
        buf = next_buf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kFuseHist) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint shard = tid & 15u;
        for (uint qi = 0u; qi < n_q; ++qi) {
            const uint q_g = q_beg + qi;
            const int  v_q = max(0, min(P_stride, vis_per_q[q_g]));
            const int  p_b = min(v_q, t_beg << 5);
            const int  p_e = min(v_q, t_end << 5);
            for (uint i = tid; i < 4096u; i += tpg) {
                atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device ushort* sr = scores_u16 + ulong(q_g) * ulong(P_stride);
            const int p_vec_e = p_b + ((p_e - p_b) & ~3);
            for (int p = p_b + int(tid) * 4; p < p_vec_e; p += int(tpg) * 4) {
                const ushort4 v = *reinterpret_cast<const device ushort4*>(sr + p);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.x) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.y) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.z) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.w) >> 8], 1u, memory_order_relaxed);
            }
            for (int p = p_vec_e + int(tid); p < p_e; p += int(tpg)) {
                atomic_fetch_add_explicit(&tg.hist[shard][uint(sr[p]) >> 8], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong sh_off = (ulong(q_g) * ulong(prm.S_K) + ulong(split_id)) * 256ul;
            for (uint i = tid; i < 256u; i += tpg) {
                uint tot = 0u;
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 16u; ++s) tot += atomic_load_explicit(&tg.hist[s][i], memory_order_relaxed);
                split_hist[sh_off + i] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kDoBlocks) {
                const int n_b = (v_q + 7) >> 3;
                const int b_b = min(n_b, p_b >> 3);
                const int b_e = min(n_b, (p_e + 7) >> 3);
                for (uint i = tid; i < 4096u; i += tpg) {
                    atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device ushort* br = bmax_u16 + ulong(q_g) * ulong(blk_stride);
                const int b_vec_e = b_b + ((b_e - b_b) & ~3);
                for (int bk = b_b + int(tid) * 4; bk < b_vec_e; bk += int(tpg) * 4) {
                    const ushort4 bv = *reinterpret_cast<const device ushort4*>(br + bk);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.x) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.y) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.z) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.w) >> 8], 1u, memory_order_relaxed);
                }
                for (int bk = b_vec_e + int(tid); bk < b_e; bk += int(tpg)) {
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(br[bk]) >> 8], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 256u; i += tpg) {
                    uint tot = 0u;
                    #pragma clang loop unroll(full)
                    for (uint s = 0u; s < 16u; ++s) tot += atomic_load_explicit(&tg.hist[s][i], memory_order_relaxed);
                    split_bhist[sh_off + i] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 6B. p5_v3_verify_postcand_soa_4tg (Dedicated Split-SoA Post-Candidate Verify)
//     - Explicit int32_t* cblks (cb >= 0 && uint(cb) < n_blks_max, pg < kMaxPagesPerSeq)
//     - Invalid/negative/OOB candidate entries emit 0x007Fu (never OOB read!)
//     - Grid: (n_tgs_q, R_max, B) -> n_tgs_q TGs per active query (0 wasted B-padding TGs!)
//     - tpg = 128 (4 SGs), EXACT 16,384 B k_bf[64][128] (2 TGs/core!)
// ============================================================================
struct alignas(16) P5V3PostCandSoa4tgParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t n_blks;
    uint32_t n_blks_max;   // hard upper bound on candidate block index (0 -> kMaxPagesPerSeq * 16)
    uint32_t kv_src_idx;   // 3 (L20 keys)
    uint32_t flags;        // bit 0: ragged seq_offsets/lens; bit 1: active_slots[b]; bit 2: shared_blocks[B, n_blks]
    uint32_t P_max;        // Linear key row cap when !kPaged
    uint32_t max_pages;    // Page table cap (<= kMaxPagesPerSeq)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(P5V3PostCandSoa4tgParams) == 48u, "P5V3PostCandSoa4tgParams must be 48 B");

kernel void p5_v3_verify_postcand_soa_4tg(
    const device bfloat16_t*          q            [[buffer(0)]],
    const device uchar*               keys         [[buffer(1)]],
    const device float*               w            [[buffer(2)]],
    const device int32_t*             cblks        [[buffer(3)]],
    const device int32_t*             vis_per_q    [[buffer(4)]],
    const device uint32_t*            seq_offsets  [[buffer(5)]],
    const device uint32_t*            seq_lens     [[buffer(6)]],
    const device uint16_t*            active_slots [[buffer(7)]],
    constant P5V3PostCandSoa4tgParams& prm         [[buffer(8)]],
    device ushort*                    scores_u16   [[buffer(9)]],
    constant BatchedV41StatePool*     sp           [[buffer(10)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]])
{
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint split_id   = tgid.x;
    const uint n_splits   = max(n_tg.x, 1u);
    const uint q_loc      = tgid.y;
    const uint b_idx      = tgid.z;
    const int  n_blks     = int(prm.n_blks);
    if (b_idx >= prm.B || n_blks <= 0) return;

    const bool has_ragged    = ((prm.flags & 1u) != 0u);
    const bool shared_blocks = ((prm.flags & 4u) != 0u);
    const uint seq_off       = has_ragged ? seq_offsets[b_idx] : (b_idx * prm.R_uniform);
    const uint R_b           = has_ragged ? seq_lens[b_idx]    : prm.R_uniform;
    if (q_loc >= R_b) return;
    const uint q_glob        = seq_off + q_loc;
    if (q_glob >= prm.total_q) return;
    const uint slot          = ((prm.flags & 2u) != 0u) ? uint(active_slots[b_idx]) : b_idx;
    const uint max_pg        = (prm.max_pages > 0u && prm.max_pages <= kMaxPagesPerSeq) ? prm.max_pages : kMaxPagesPerSeq;
    const uint n_blks_cap    = (prm.n_blks_max > 0u) ? prm.n_blks_max : (max_pg * 16u);

    const int vis_q = (!kPaged) ? min(int(prm.P_max), vis_per_q[q_glob]) : vis_per_q[q_glob];
    const device int32_t* row_blks = shared_blocks
        ? (cblks + ulong(b_idx) * ulong(n_blks))
        : (cblks + ulong(q_glob) * ulong(n_blks));
    device ushort* sc_row = scores_u16 + ulong(q_glob) * ulong(n_blks * 8);

    const int total_tiles  = (n_blks + 7) >> 3;
    const int tiles_per_tg = (total_tiles + int(n_splits) - 1) / int(n_splits);
    const int t_beg        = int(split_id) * tiles_per_tg;
    const int t_end        = min(total_tiles, t_beg + tiles_per_tg);
    if (t_beg >= t_end) return;

    if (vis_q <= 0) {
        for (int tile = t_beg; tile < t_end; ++tile) {
            const int out_base = tile * 64;
            if (tid < 64u && out_base + int(tid) < n_blks * 8) {
                sc_row[out_base + int(tid)] = 0x007Fu;
            }
        }
        return;
    }

    threadgroup bfloat16_t k_bf[64][128]; // Exact 16,384 B -> 2 TGs/core!
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b_idx) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const device bfloat16_t* qb = q + ulong(q_glob) * ulong(H * D);
    const device float*      wb = w + ulong(q_glob) * ulong(H);
    const float w0 = wb[fm], w8 = wb[fm + 8], w16 = wb[fm + 16], w24 = wb[fm + 24];

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int blk_base  = tile * 8;
        const int key_local = int(tid >> 1);  // 0..63
        const int half_d    = int(tid & 1);   // 0..1
        const int bi        = key_local >> 3; // 0..7
        const int rk        = key_local & 7;  // 0..7
        const int b_slot    = blk_base + bi;
        const int32_t cb    = (b_slot < n_blks) ? row_blks[b_slot] : -1;
        const bool cb_ok    = (cb >= 0) && (uint32_t(cb) < n_blks_cap);
        const uint32_t pg   = cb_ok ? (uint32_t(cb) >> 4) : max_pg; // 16 blocks of 8 keys = 128-row page!
        const ulong abs_k_u = (cb_ok && pg < max_pg) ? (ulong(uint32_t(cb)) * 8ul + ulong(uint(rk))) : ulong(~0ul);
        const P5KeyPtr kp   = (cb_ok && pg < max_pg && abs_k_u < ulong(uint(vis_q)))
            ? p5_key_ptrs(req_keys, sp, prm.kv_src_idx, slot, int(abs_k_u))
            : P5KeyPtr{nullptr, nullptr, kIdxRowBytes, kIdxRowBytes};

        if (kp.fp4 != nullptr) {
            const uchar sc0_u8      = kp.sc[half_d * 2 + 0];
            const uchar sc1_u8      = kp.sc[half_d * 2 + 1];
            const device ushort* p2 = reinterpret_cast<const device ushort*>(kp.fp4 + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled_ftz_safe(p2[g], sc0_u8));
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled_ftz_safe(p2[8 + g], sc1_u8));
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 SGs split the 64 keys into 2x 32-key halves (sg 0,1 share half 0; sg 2,3 share half 1 -> 2 waves? No: 4 SGs x 16 keys? Wait: each SG processes 32 keys for sg < 2, or 16 keys each!)
        // Use sg 0..1 to score keys 0..31 & 32..63 via M=32 NAX, keeping 100% M=32 fill!
        if (sg < 2u) {
            const int k_off = int(sg) * 32;
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }

            #pragma clang loop unroll(disable)
            for (uint kk = 0u; kk < uint(D); kk += 32u) {
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const uint kd = kk + uint(kh) * 16u;
                    const vec<bfloat16_t, 4> vb0 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 0  + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb1 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 8  + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb2 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 16 + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> vb3 = *reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&k_bf[k_off + 24 + fm][kd + uint(fn)]);
                    const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm) * 128u + kd + uint(fn));
                    const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 8) * 128u + kd + uint(fn));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[kh * 16 + 0  + j] = vb0[j];
                        ct_b[kh * 16 + 4  + j] = vb1[j];
                        ct_b[kh * 16 + 8  + j] = vb2[j];
                        ct_b[kh * 16 + 12 + j] = vb3[j];
                        ct_a[kh * 8 + j]       = va0[j];
                        ct_a[kh * 8 + 4 + j]   = va1[j];
                    }
                }
                op.run(ct_a, ct_b, c0);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const uint kd = kk + uint(kh) * 16u;
                    const vec<bfloat16_t, 4> va0 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 16) * 128u + kd + uint(fn));
                    const vec<bfloat16_t, 4> va1 = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qb + uint(fm + 24) * 128u + kd + uint(fn));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_a[kh * 8 + j]     = va0[j];
                        ct_a[kh * 8 + 4 + j] = va1[j];
                    }
                }
                op.run(ct_a, ct_b, c1);
            }

            float sum_k[2][4];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e0 = tn * 8 + j;
                    const short e1 = tn * 8 + 4 + j;
                    float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                             + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                    float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                             + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                    float acc_v = a0 + a1;
                    acc_v += simd_shuffle_xor(acc_v, 2u);
                    acc_v += simd_shuffle_xor(acc_v, 4u);
                    acc_v += simd_shuffle_xor(acc_v, 16u);
                    sum_k[tn][j] = acc_v;
                }
            }
            if (fm == 0) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const int loc_k = k_off + int(tn) * 16 + int(fn) + int(j);
                        const int out_k = blk_base * 8 + loc_k;
                        if (out_k < n_blks * 8) {
                            const int32_t cb_o = row_blks[blk_base + (loc_k >> 3)];
                            const bool ok_o = (cb_o >= 0) && (uint32_t(cb_o) < n_blks_cap) && ((uint32_t(cb_o) >> 4) < max_pg);
                            const ulong k_u = ok_o ? (ulong(uint32_t(cb_o)) * 8ul + ulong(uint(loc_k & 7))) : ulong(~0ul);
                            sc_row[out_k] = (ok_o && k_u < ulong(uint(vis_q)))
                                ? bf16_ordered_exact(bfloat16_t(sum_k[tn][j]))
                                : 0x007Fu;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 6C. p5_v3_walkfirst_reg16k_scalar_noalloca (P <= 16,384, ZERO ALLOCA IN -O2 AIR!)
//     - Explicit scalar uint32_t p0..p15 (NO arrays -> 0 stack allocas!)
//     - 8-shard hist[8][256] (8,192 B, shard = tid & 7u)
//     - Contiguous [tid*32 .. tid*32+31] ownership -> 1-pass prefix-sum tie emit
//       (2 barriers vs 96 barriers! Exact smallest-index-wins!)
//     - Explicit ovf_out[q_row]=1 on vis > 16384 (no silent no-op!)
//     - 0x007Fu NaN check on vis <= 512 + tau > 0x007Fu guard + leading -1
// ============================================================================
struct alignas(16) P5V3WalkfirstParams {
    uint32_t total_q;
    uint32_t P_stride;
    uint32_t K_val;
    uint32_t max_vis_cap; // 16384u
    uint32_t _pad[4];
};
static_assert(sizeof(P5V3WalkfirstParams) == 32u, "P5V3WalkfirstParams must be 32 B");

static inline void p5_wf_load_pair_hi(
    const device ushort* sc, uint base_idx, int32_t vis,
    threadgroup atomic_uint* hist_shard, thread uint32_t& pk_out)
{
    const uint i0 = base_idx;
    const uint i1 = base_idx + 1u;
    const ushort k0 = (int32_t(i0) < vis) ? sc[i0] : 0x007Fu;
    const ushort k1 = (int32_t(i1) < vis) ? sc[i1] : 0x007Fu;
    if (int32_t(i0) < vis) atomic_fetch_add_explicit(&hist_shard[k0 >> 8], 1u, memory_order_relaxed);
    if (int32_t(i1) < vis) atomic_fetch_add_explicit(&hist_shard[k1 >> 8], 1u, memory_order_relaxed);
    pk_out = uint32_t(k0) | (uint32_t(k1) << 16);
}

static inline void p5_wf_lo_pair(
    uint32_t pk, uint base_idx, int32_t vis, uint th,
    threadgroup atomic_uint* hist_shard)
{
    const uint i0 = base_idx;
    const uint i1 = base_idx + 1u;
    const ushort k0 = ushort(pk & 0xFFFFu);
    const ushort k1 = ushort(pk >> 16);
    if (int32_t(i0) < vis && (k0 >> 8) == th) atomic_fetch_add_explicit(&hist_shard[k0 & 0xFFu], 1u, memory_order_relaxed);
    if (int32_t(i1) < vis && (k1 >> 8) == th) atomic_fetch_add_explicit(&hist_shard[k1 & 0xFFu], 1u, memory_order_relaxed);
}

static inline void p5_wf_gt_pair(
    uint32_t pk, uint base_idx, int32_t vis, ushort tau, uint K_val,
    threadgroup atomic_uint* emit_cnt, threadgroup int32_t* out_buf)
{
    const uint i0 = base_idx;
    const uint i1 = base_idx + 1u;
    const ushort k0 = ushort(pk & 0xFFFFu);
    const ushort k1 = ushort(pk >> 16);
    if (int32_t(i0) < vis && k0 > tau && k0 > 0x007Fu) {
        const uint pos = atomic_fetch_add_explicit(emit_cnt, 1u, memory_order_relaxed);
        if (pos < K_val) out_buf[pos] = int32_t(i0);
    }
    if (int32_t(i1) < vis && k1 > tau && k1 > 0x007Fu) {
        const uint pos = atomic_fetch_add_explicit(emit_cnt, 1u, memory_order_relaxed);
        if (pos < K_val) out_buf[pos] = int32_t(i1);
    }
}

static inline uint p5_wf_cnt_eq_pair(uint32_t pk, uint base_idx, int32_t vis, ushort tau) {
    const uint i0 = base_idx;
    const uint i1 = base_idx + 1u;
    const ushort k0 = ushort(pk & 0xFFFFu);
    const ushort k1 = ushort(pk >> 16);
    return ((int32_t(i0) < vis && k0 == tau) ? 1u : 0u)
         + ((int32_t(i1) < vis && k1 == tau) ? 1u : 0u);
}

static inline void p5_wf_emit_eq_pair(
    uint32_t pk, uint base_idx, int32_t vis, ushort tau, uint K_val,
    thread uint& dst, threadgroup int32_t* out_buf)
{
    const uint i0 = base_idx;
    const uint i1 = base_idx + 1u;
    const ushort k0 = ushort(pk & 0xFFFFu);
    const ushort k1 = ushort(pk >> 16);
    if (int32_t(i0) < vis && k0 == tau) {
        if (dst < K_val) out_buf[dst] = int32_t(i0);
        ++dst;
    }
    if (int32_t(i1) < vis && k1 == tau) {
        if (dst < K_val) out_buf[dst] = int32_t(i1);
        ++dst;
    }
}

kernel void p5_v3_walkfirst_reg16k_scalar_noalloca(
    const device ushort*         scores_u16 [[buffer(0)]],
    const device int32_t*        vis_per_q  [[buffer(1)]],
    constant P5V3WalkfirstParams& prm       [[buffer(2)]],
    device int32_t*              topk_out   [[buffer(3)]],
    device uint32_t*             ovf_out    [[buffer(4)]],
    device atomic_uint*          ovf_any    [[buffer(5)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint q_row = tgid.y;
    if (q_row >= prm.total_q) return;
    const uint K = prm.K_val;
    const int32_t vis = vis_per_q[q_row];
    device int32_t* out_tk = topk_out + ulong(q_row) * ulong(K);
    const device ushort* sc_in = scores_u16 + ulong(q_row) * ulong(prm.P_stride);

    threadgroup atomic_uint hist[8][256]; // 8,192 B (8-shard contention reduction!)
    threadgroup uint32_t    pref[16];     //    64 B
    threadgroup uint32_t    tau_hi_tg, rem_after_hi_tg, tau_lo_tg;
    threadgroup atomic_uint emit_cnt;
    threadgroup int32_t     out_buf[512]; // 2,048 B (total TGMem = 10,320 B <= 16,384 B!)

    // Small-vis path (vis <= 512): filter out 0x007Fu NaN/invalid keys to leading -1s!
    if (vis <= int32_t(K)) {
        if (tid == 0u && ovf_out != nullptr) ovf_out[q_row] = 0u;
        const bool is_valid = (int32_t(tid) < vis) && (sc_in[tid] > 0x007Fu);
        const uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(is_valid)));
        if (lane == 0u) pref[sg] = popcount(mask);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = 0u;
            for (uint s = 0u; s < 16u; ++s) { uint c = pref[s]; pref[s] = run; run += c; }
            atomic_store_explicit(&emit_cnt, run, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint v_tot = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
        const uint lead  = K - v_tot;
        // Disjoint writes: [0..lead-1] get -1, [lead..K-1] get compacted valid indices (0 cross-SG race!)
        if (tid < lead) {
            out_tk[tid] = -1;
        }
        if (is_valid) {
            const uint rank = pref[sg] + popcount(mask & ((1u << lane) - 1u));
            out_tk[lead + rank] = int32_t(tid);
        }
        return;
    }

    // Explicit overflow flag (NEVER silently return stale output!)
    const int32_t cap = int32_t((prm.max_vis_cap > 0u && prm.max_vis_cap <= kP5WalkfirstMaxVis)
                                ? prm.max_vis_cap : kP5WalkfirstMaxVis);
    if (vis > cap || vis > int32_t(prm.P_stride)) {
        if (tid == 0u) {
            if (ovf_out != nullptr) ovf_out[q_row] = 1u;
            if (ovf_any != nullptr) atomic_store_explicit(ovf_any, 1u, memory_order_relaxed);
        }
        return;
    }
    if (tid == 0u && ovf_out != nullptr) ovf_out[q_row] = 0u;

    const uint shard = tid & 7u;
    const uint base  = tid * 32u;
    out_buf[tid] = -1;
    for (uint i = tid; i < 2048u; i += 512u) {
        atomic_store_explicit(&hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        tau_hi_tg = 0u; rem_after_hi_tg = K; tau_lo_tg = 0u;
        atomic_store_explicit(&emit_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Explicit scalar uint32_t p0..p15 -> ZERO stack allocas in -O2 AIR!
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15;
    p5_wf_load_pair_hi(sc_in, base +  0u, vis, hist[shard], p0);
    p5_wf_load_pair_hi(sc_in, base +  2u, vis, hist[shard], p1);
    p5_wf_load_pair_hi(sc_in, base +  4u, vis, hist[shard], p2);
    p5_wf_load_pair_hi(sc_in, base +  6u, vis, hist[shard], p3);
    p5_wf_load_pair_hi(sc_in, base +  8u, vis, hist[shard], p4);
    p5_wf_load_pair_hi(sc_in, base + 10u, vis, hist[shard], p5);
    p5_wf_load_pair_hi(sc_in, base + 12u, vis, hist[shard], p6);
    p5_wf_load_pair_hi(sc_in, base + 14u, vis, hist[shard], p7);
    p5_wf_load_pair_hi(sc_in, base + 16u, vis, hist[shard], p8);
    p5_wf_load_pair_hi(sc_in, base + 18u, vis, hist[shard], p9);
    p5_wf_load_pair_hi(sc_in, base + 20u, vis, hist[shard], p10);
    p5_wf_load_pair_hi(sc_in, base + 22u, vis, hist[shard], p11);
    p5_wf_load_pair_hi(sc_in, base + 24u, vis, hist[shard], p12);
    p5_wf_load_pair_hi(sc_in, base + 26u, vis, hist[shard], p13);
    p5_wf_load_pair_hi(sc_in, base + 28u, vis, hist[shard], p14);
    p5_wf_load_pair_hi(sc_in, base + 30u, vis, hist[shard], p15);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 8-shard reduction into hist[0][0..255]
    if (tid < 256u) {
        uint tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) tot += atomic_load_explicit(&hist[s][tid], memory_order_relaxed);
        atomic_store_explicit(&hist[0][tid], tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, th = 0u, rem = K;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = atomic_load_explicit(&hist[0][bin], memory_order_relaxed);
            if (acc + c >= K) { th = uint(bin); rem = K - acc; break; }
            acc += c;
        }
        tau_hi_tg = th; rem_after_hi_tg = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 2048u; i += 512u) {
        atomic_store_explicit(&hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint th = tau_hi_tg;
    p5_wf_lo_pair(p0,  base +  0u, vis, th, hist[shard]); p5_wf_lo_pair(p1,  base +  2u, vis, th, hist[shard]);
    p5_wf_lo_pair(p2,  base +  4u, vis, th, hist[shard]); p5_wf_lo_pair(p3,  base +  6u, vis, th, hist[shard]);
    p5_wf_lo_pair(p4,  base +  8u, vis, th, hist[shard]); p5_wf_lo_pair(p5,  base + 10u, vis, th, hist[shard]);
    p5_wf_lo_pair(p6,  base + 12u, vis, th, hist[shard]); p5_wf_lo_pair(p7,  base + 14u, vis, th, hist[shard]);
    p5_wf_lo_pair(p8,  base + 16u, vis, th, hist[shard]); p5_wf_lo_pair(p9,  base + 18u, vis, th, hist[shard]);
    p5_wf_lo_pair(p10, base + 20u, vis, th, hist[shard]); p5_wf_lo_pair(p11, base + 22u, vis, th, hist[shard]);
    p5_wf_lo_pair(p12, base + 24u, vis, th, hist[shard]); p5_wf_lo_pair(p13, base + 26u, vis, th, hist[shard]);
    p5_wf_lo_pair(p14, base + 28u, vis, th, hist[shard]); p5_wf_lo_pair(p15, base + 30u, vis, th, hist[shard]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        uint tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) tot += atomic_load_explicit(&hist[s][tid], memory_order_relaxed);
        atomic_store_explicit(&hist[0][tid], tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, tl = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = atomic_load_explicit(&hist[0][bin], memory_order_relaxed);
            if (acc + c >= rem_after_hi_tg) { tl = uint(bin); break; }
            acc += c;
        }
        tau_lo_tg = tl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort tau = ushort((th << 8) | tau_lo_tg);
    p5_wf_gt_pair(p0,  base +  0u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p1,  base +  2u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p2,  base +  4u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p3,  base +  6u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p4,  base +  8u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p5,  base + 10u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p6,  base + 12u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p7,  base + 14u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p8,  base + 16u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p9,  base + 18u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p10, base + 20u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p11, base + 22u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p12, base + 24u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p13, base + 26u, vis, tau, K, &emit_cnt, out_buf);
    p5_wf_gt_pair(p14, base + 28u, vis, tau, K, &emit_cnt, out_buf); p5_wf_gt_pair(p15, base + 30u, vis, tau, K, &emit_cnt, out_buf);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1-pass prefix-sum tie emit (2 barriers total vs 96! Exact smallest-index-wins via contiguous [tid*32..tid*32+31]!)
    const uint gt_emitted = atomic_load_explicit(&emit_cnt, memory_order_relaxed);
    if (tau > 0x007Fu && gt_emitted < K) {
        const uint eq_cnt =
            p5_wf_cnt_eq_pair(p0,  base +  0u, vis, tau) + p5_wf_cnt_eq_pair(p1,  base +  2u, vis, tau) +
            p5_wf_cnt_eq_pair(p2,  base +  4u, vis, tau) + p5_wf_cnt_eq_pair(p3,  base +  6u, vis, tau) +
            p5_wf_cnt_eq_pair(p4,  base +  8u, vis, tau) + p5_wf_cnt_eq_pair(p5,  base + 10u, vis, tau) +
            p5_wf_cnt_eq_pair(p6,  base + 12u, vis, tau) + p5_wf_cnt_eq_pair(p7,  base + 14u, vis, tau) +
            p5_wf_cnt_eq_pair(p8,  base + 16u, vis, tau) + p5_wf_cnt_eq_pair(p9,  base + 18u, vis, tau) +
            p5_wf_cnt_eq_pair(p10, base + 20u, vis, tau) + p5_wf_cnt_eq_pair(p11, base + 22u, vis, tau) +
            p5_wf_cnt_eq_pair(p12, base + 24u, vis, tau) + p5_wf_cnt_eq_pair(p13, base + 26u, vis, tau) +
            p5_wf_cnt_eq_pair(p14, base + 28u, vis, tau) + p5_wf_cnt_eq_pair(p15, base + 30u, vis, tau);
        const uint sg_eq_excl = simd_prefix_exclusive_sum(eq_cnt);
        if (lane == 31u) pref[sg] = sg_eq_excl + eq_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = gt_emitted;
            for (uint s = 0u; s < 16u; ++s) { uint c = pref[s]; pref[s] = run; run += c; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = pref[sg] + sg_eq_excl;
        if (dst < K && eq_cnt > 0u) {
            p5_wf_emit_eq_pair(p0,  base +  0u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p1,  base +  2u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p2,  base +  4u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p3,  base +  6u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p4,  base +  8u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p5,  base + 10u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p6,  base + 12u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p7,  base + 14u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p8,  base + 16u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p9,  base + 18u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p10, base + 20u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p11, base + 22u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p12, base + 24u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p13, base + 26u, vis, tau, K, dst, out_buf);
            p5_wf_emit_eq_pair(p14, base + 28u, vis, tau, K, dst, out_buf); p5_wf_emit_eq_pair(p15, base + 30u, vis, tau, K, dst, out_buf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Chronological ascending bitonic sort (leading -1s since -1 < 0 <= idx!)
    for (uint k = 2u; k <= K; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const int32_t a_v = out_buf[tid];
                const int32_t b_v = out_buf[ixj];
                const bool asc = ((tid & k) == 0u);
                if ((asc && a_v > b_v) || (!asc && a_v < b_v)) {
                    out_buf[tid] = b_v; out_buf[ixj] = a_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    out_tk[tid] = out_buf[tid];
}

// ============================================================================
// 2C. UP3-P1 / RT2-D1-13: Short-Context Exact Top-512 + Chronological Bitonic Sort
//     For P <= 16,384 && total_tiles <= 256 (stride == 1 && h_val == 0 guaranteed!):
//       - Reads samp_scores [S, samp_len] directly (skips Pass 1B tau, Pass 2, Pass 3!)
//       - 2.00 KiB TGMem out_tg[512] reusing p5_tg_bitonic_sort_asc (R14!)
//       - Strict R3 64-bit ulong strides & R6 exact bf16_ordered_exact tie-breaking
//       - Output: leading -1 pads + strictly ascending key IDs (0/512 diffs vs pass3_merge!)
// ============================================================================
struct alignas(16) P5ShortCtxSelectParams {
    uint32_t S;         // Query rows in this chunk
    uint32_t samp_len;  // n_strata * 64 <= 16,384
    uint32_t K_val;     // 512
    uint32_t _pad;
};

kernel void p5_short_ctx_select_sort_512(
    const device ushort*             scores_u16 [[buffer(0)]], // [S, samp_len]
    constant P5ShortCtxSelectParams& prm        [[buffer(1)]],
    device int*                      out_idx    [[buffer(2)]], // [S, 512] sorted asc, leading -1
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint TPG  = 512u;
    constexpr uint BINS = 256u;
    constexpr uint K    = 512u;
    const uint row = tgid.x;
    if (row >= prm.S || prm.K_val != K) return;

    const uint n = prm.samp_len;
    device int* out = out_idx + ulong(row) * ulong(K);
    if (n == 0u || n > 16384u) {
        out[tid] = -1;
        return;
    }

    const uint k = min(K, n);
    const device ushort* s = scores_u16 + ulong(row) * ulong(n);

    threadgroup atomic_uint hist[BINS];
    threadgroup uint part[16];
    threadgroup uint found_bin, found_above;
    threadgroup int  out_tg[512]; // Exact 2.00 KiB TGMem!
    constexpr ushort kinf16 = 0x007Fu;

    const uint first = uint((ulong(n) * tid) / TPG);
    const uint last  = uint((ulong(n) * (tid + 1u)) / TPG);
    const uint cnt   = last - first;

    ushort reg_keys[32];
    for (uint j = 0u; j < cnt; ++j) reg_keys[j] = s[first + j];

    uint prefix = 0u, above = 0u;
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
        const uint shift = (p == 0u) ? 8u : 0u;
        if (tid < BINS) atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = uint(reg_keys[j]);
            if (p == 0u || (key >> 8) == prefix) {
                atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bin_id = 0u, local = 0u, incl = 0u;
        if (tid < BINS) {
            bin_id = 255u - tid;
            local  = atomic_load_explicit(hist + bin_id, memory_order_relaxed);
            incl   = simd_prefix_inclusive_sum(local);
            if (lane == 31u) part[sg] = incl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BINS) {
            uint before = incl - local;
            for (uint q = 0u; q < sg; ++q) before += part[q];
            const uint want = k - above;
            if (before < want && before + local >= want) {
                found_bin   = bin_id;
                found_above = before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ushort thresh = ushort(prefix);
    const uint ties = (thresh == kinf16) ? 0u : (k - above);
    const uint lead = (K - k) + ((thresh == kinf16) ? (k - above) : 0u);

    uint ng = 0u, ne = 0u;
    for (uint j = 0u; j < cnt; ++j) {
        ng += (reg_keys[j] > thresh);
        ne += (reg_keys[j] == thresh);
    }
    const uint ig = simd_prefix_inclusive_sum(ng);
    const uint ie = simd_prefix_inclusive_sum(ne);
    threadgroup uint pg[16], pe[16];
    if (lane == 31u) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, eb = ie - ne;
    for (uint q = 0u; q < sg; ++q) { gb += pg[q]; eb += pe[q]; }

    if (tid < lead) out_tg[tid] = -1;
    uint o = lead + gb + min(eb, ties);
    uint r = eb;
    for (uint j = 0u; j < cnt; ++j) {
        const ushort key = reg_keys[j];
        const bool take  = (key > thresh) || (key == thresh && r < ties);
        r += (key == thresh);
        if (take) {
            out_tg[o++] = int(first + j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Ascending chronological sort (leading -1s stay at front; reuses R14 helper!)
    p5_tg_bitonic_sort_asc(out_tg, 512u, tid, TPG);
    out[tid] = out_tg[tid];
}

struct alignas(16) P5FillBlocksParams {
    int32_t  S;
    int32_t  P;
    int32_t  before;
    int32_t  ratio;
    int32_t  q_tile_off;
    uint32_t K_blk;
    uint32_t flags; // bit0: has_multiseq
    uint32_t _pad;
};

// UP3-P5a: Bypass L20 block competition when V_q <= 16,384 (<= 2,048 8-key blocks)
// Emits leading -1s followed by ascending valid block IDs [0 .. latest_blk].
kernel void p5_fill_identity_blocks(
    constant P5FillBlocksParams& prm     [[buffer(0)]],
    constant MultiSeqMeta*       ms_meta [[buffer(1)]],
    device int*                  out_blk [[buffer(2)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint s = tgid.x;
    if (int(s) >= prm.S) return;
    int q_pos = prm.before + int(s);
    if ((prm.flags & 1u) != 0u && ms_meta != nullptr) {
        const uint g_s = uint(prm.q_tile_off) + s;
        if (g_s < kMaxPrefillChunk) {
            const uint n_seqs = min(ms_meta->num_seqs, kMaxBatch);
            const uint sid = uint(ms_meta->seq_id[g_s]);
            if (sid < n_seqs) {
                q_pos = ms_meta->seq_start_pos[sid] + int(ms_meta->tok_in_seq[g_s]);
            } else {
                q_pos = -1;
            }
        } else {
            q_pos = -1;
        }
    }
    const int vis_s = (q_pos >= 0 && prm.ratio > 0) ? min(prm.P, (q_pos + 1) / prm.ratio) : 0;
    const uint n_blks = (vis_s > 0) ? min(prm.K_blk, uint((vis_s + 7) >> 3)) : 0u;
    const uint lead_neg = prm.K_blk - n_blks;
    device int* row = out_blk + ulong(s) * ulong(prm.K_blk);
    for (uint i = tid; i < prm.K_blk; i += 256u) {
        row[i] = (i < lead_neg) ? -1 : int(i - lead_neg);
    }
}

struct alignas(16) P5TauPubParams {
    uint32_t n_items;
    uint32_t idx_shift; // 5 for V_q <= 2M, 6 for V_q <= 4M
    uint32_t slot_mask;
    uint32_t _pad;
};

// Opt-in legal MSL 4.1 32-bit coherent(device) atomic_uint tau_tile_pub
// (Zero atomic_ulong load UB! Default Track A uses static tau_hyb + retained eq_ring.)
kernel void v41_p5_tau_tile_pub_u32(
    device coherent(device) atomic_uint* tau_tile_pub [[buffer(0)]],
    const device ushort*                 local_k16    [[buffer(1)]],
    const device uint*                   local_idx    [[buffer(2)]],
    constant P5TauPubParams&             prm          [[buffer(3)]],
    device uint*                         out_pub      [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= prm.n_items) return;
    const uint slot = tid & prm.slot_mask;
    const uint idx_shift = prm.idx_shift & 31u;
    const uint tile_hi = local_idx[tid] >> idx_shift;
    const uint packed = (uint(local_k16[tid]) << 16) | (0xFFFFu - min(tile_hi, 0xFFFFu));
    (void)atomic_fetch_max_explicit(&tau_tile_pub[slot], packed, memory_order_relaxed, mem_flags::mem_device);
    const uint seen = atomic_load_explicit(&tau_tile_pub[slot], memory_order_relaxed, mem_flags::mem_device);
    if (out_pub != nullptr) out_pub[tid] = seen;
}

struct alignas(16) P5TopkCheckParams {
    uint32_t rows;
    uint32_t k_val;
    uint32_t max_valid_exclusive; // P (0 -> skip upper-bound check)
    uint32_t _pad;
};

// V41_DEBUG_TOPK_CHECK validator: verifies leading -1s followed by strictly ascending IDs
// in [0, max_valid_exclusive). Fail-closed: sum(err_cnt) == 0u required!
kernel void v41_ci_validate_topk_asc(
    const device int*           topk_asc [[buffer(0)]],
    constant P5TopkCheckParams& prm      [[buffer(1)]],
    device atomic_uint*         err_cnt  [[buffer(2)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint r = tgid.x;
    if (r >= prm.rows || prm.k_val == 0u) return;
    const device int* row = topk_asc + ulong(r) * ulong(prm.k_val);
    uint local_err = 0u;
    for (uint i = tid; i < prm.k_val; i += 256u) {
        const int cur = row[i];
        if (cur < -1) {
            local_err += 1u;
        } else if (cur >= 0 && prm.max_valid_exclusive > 0u && uint(cur) >= prm.max_valid_exclusive) {
            local_err += 1u;
        }
        if (i + 1u < prm.k_val) {
            const int nxt = row[i + 1u];
            if (cur >= 0) {
                // After a valid index, next MUST be strictly greater (no -1 hole, no duplicate, no inversion!)
                if (nxt <= cur) local_err += 1u;
            }
        }
    }
    const uint sg_err = simd_sum(local_err);
    if ((tid & 31u) == 0u && sg_err > 0u) {
        atomic_fetch_add_explicit(err_cnt, sg_err, memory_order_relaxed);
    }
}

// ----------------------------------------------------------------------------
// UP3-P5b Dual-Shift Exact MXFP4 Q x MXFP4 K -> INT8 x INT8 -> INT32 (v3)
// Exact 8,480 B TGMem, ldexp(1.0f, int(emax) - 131), RT2 exact FTZ theorem,
// va_4a4b + sparse q_lo/k_lo + q_lo intersect k_lo raw-nibble guard,
// char4 TG stores, 1 hoisted get_multidimensional_index, full P5 epilogue!
// ----------------------------------------------------------------------------
constant int8_t c_p5_ds_fp4_x2_i8[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline char4 p5_ds_unpack_fp4x4_shift_l(ushort nib4, int sh) {
    const uint sh_u = uint(sh) & 31u;
    const int mul = int(1u << sh_u);
    return char4(
        int8_t(int(c_p5_ds_fp4_x2_i8[(nib4      ) & 15u]) * mul),
        int8_t(int(c_p5_ds_fp4_x2_i8[(nib4 >>  4) & 15u]) * mul),
        int8_t(int(c_p5_ds_fp4_x2_i8[(nib4 >>  8) & 15u]) * mul),
        int8_t(int(c_p5_ds_fp4_x2_i8[(nib4 >> 12) & 15u]) * mul));
}

static inline bool p5_ds_fp4_byte_both_even(uchar b) {
    const uint n0 = b & 15u;
    const uint n1 = b >> 4;
    return ((n0 & 5u) != 1u) && ((n1 & 5u) != 1u);
}

static inline void p5_ds_update_max_x2(uchar b, thread int& max_abs, thread int& max_pos) {
    const int v0 = int(c_p5_ds_fp4_x2_i8[b & 15u]);
    const int v1 = int(c_p5_ds_fp4_x2_i8[b >> 4]);
    max_abs = max(max_abs, max(abs(v0), abs(v1)));
    max_pos = max(max_pos, max(v0, v1));
}

constant uint kP5DsFlagEmitP5   = 1u << 0;
constant uint kP5DsFlagEmitBlk  = 1u << 1;
constant uint kP5DsFlagEmitDiag = 1u << 2;
constant uint kP5DsFlagEmitOvf  = 1u << 3;
constant uint kP5DsFlagOutSum   = 1u << 4;

struct alignas(16) DualShiftV3Params {
    uint32_t M;
    uint32_t P;
    uint32_t flags;        // kP5DsFlagEmitP5 | kP5DsFlagEmitBlk | kP5DsFlagEmitDiag | kP5DsFlagEmitOvf | kP5DsFlagOutSum
    uint32_t S_K;
    uint32_t n_tiles;
    uint32_t q_emax_min;   // Global min q_emax across tile (RT2 exact FTZ theorem)
    uint32_t q_emax_max;   // Global max q_emax across tile (RT2 exact overflow theorem)
    uint32_t max_k_lo_cap; // Max sparse k_lo rows patched inline before BF16 fallback (<= 4)
};

struct alignas(16) LoGroupPatch {
    uint32_t row_or_key; // local m [0..31] for q_lo, local k [0..63] for k_lo
    uint32_t grp;        // group [0..3]
    int32_t  dg;         // emax + bias - e_g (>= 4)
    uint32_t _pad;
    int8_t   vec_i8[32]; // (2*E2M1) << 3 in [-96, +96]
};

struct alignas(16) P5SpecDiagCounters {
    uint32_t de_k_hist[16];
    uint32_t de_q_hist[16];
    uint32_t qlo_klo_patch_macs;
    uint32_t total_mac_groups;
    uint32_t pos_only_h_act[3];
    uint32_t bound1_bm32_pruned;
    uint32_t bound1_bm32_total;
    uint32_t _pad;
};

static inline int p5_ds_dot_i8_32(const threadgroup int8_t* a, const device int8_t* b) {
    int acc = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; i += 4u) {
        const char4 va = *reinterpret_cast<const threadgroup char4*>(a + i);
        const char4 vb = *reinterpret_cast<const device char4*>(b + i);
        acc += int(va.x) * int(vb.x) + int(va.y) * int(vb.y)
             + int(va.z) * int(vb.z) + int(va.w) * int(vb.w);
    }
    return acc;
}

static inline float p5_ds_apply_lo_patches(
    float dot_exact,
    uint m_loc,
    uint k_loc,
    uint k_base,
    uint klo_cnt_t,
    const threadgroup uint* k_lo_meta,
    const threadgroup int8_t* k_i8,
    const device int8_t* q_ptr,
    const device uchar* k_raw,
    uint n_qlo,
    uint o_qlo,
    const device LoGroupPatch* q_lo_buf,
    thread uint& local_patch_macs)
{
    if (klo_cnt_t > 0u) {
        const device int8_t* q_row_ptr = q_ptr + ulong(m_loc) * 128ul;
        for (uint p = 0u; p < klo_cnt_t; ++p) {
            const uint meta = k_lo_meta[p];
            if ((meta >> 16) == k_loc) {
                const uint gp = (meta >> 8) & 3u;
                const int dg_k = int(meta & 0xFFu);
                const uint k_abs_p = k_base + k_loc;
                const device uchar* kp = k_raw + ulong(k_abs_p) * 68ul + gp * 16u;
                int c_klo = 0;
                #pragma clang loop unroll(disable)
                for (uint b = 0u; b < 16u; ++b) {
                    const uchar byte = kp[b];
                    c_klo += int(q_row_ptr[gp * 32u + b * 2u + 0u]) * (int(c_p5_ds_fp4_x2_i8[byte & 15u]) << 3);
                    c_klo += int(q_row_ptr[gp * 32u + b * 2u + 1u]) * (int(c_p5_ds_fp4_x2_i8[byte >> 4])  << 3);
                }
                dot_exact += ldexp(float(c_klo), -dg_k);
                local_patch_macs += 1u;
            }
        }
    }
    if (n_qlo > 0u) {
        for (uint p = 0u; p < n_qlo; ++p) {
            const device LoGroupPatch& lp = q_lo_buf[o_qlo + p];
            if (lp.row_or_key == m_loc) {
                int k_dg_ov = -1;
                for (uint kp_i = 0u; kp_i < klo_cnt_t; ++kp_i) {
                    const uint meta = k_lo_meta[kp_i];
                    if ((meta >> 16) == k_loc && ((meta >> 8) & 3u) == lp.grp) {
                        k_dg_ov = int(meta & 0xFFu);
                    }
                }
                if (k_dg_ov < 0) {
                    const int c_qlo = p5_ds_dot_i8_32(k_i8 + k_loc * 128u + lp.grp * 32u, lp.vec_i8);
                    dot_exact += ldexp(float(c_qlo), -lp.dg);
                } else {
                    const device uchar* kp = k_raw + ulong(k_base + k_loc) * 68ul + lp.grp * 16u;
                    int c_both = 0;
                    #pragma clang loop unroll(disable)
                    for (uint b = 0u; b < 16u; ++b) {
                        const uchar byte = kp[b];
                        c_both += int(lp.vec_i8[b * 2u + 0u]) * (int(c_p5_ds_fp4_x2_i8[byte & 15u]) << 3);
                        c_both += int(lp.vec_i8[b * 2u + 1u]) * (int(c_p5_ds_fp4_x2_i8[byte >> 4])  << 3);
                    }
                    dot_exact += ldexp(float(c_both), -(lp.dg + k_dg_ov));
                }
                local_patch_macs += 1u;
            }
        }
    }
    return dot_exact;
}

kernel void v41_p5_dual_shift_v3_exact(
    const device int8_t*        q_i8_t          [[buffer(0)]],
    const device uchar*         q_ok_t          [[buffer(1)]],
    const device uchar*         k_raw           [[buffer(2)]],
    const device float*         w_eff_t         [[buffer(3)]],
    const device uint*          q_lo_off        [[buffer(4)]],
    const device uint*          q_lo_cnt        [[buffer(5)]],
    const device LoGroupPatch*  q_lo_buf        [[buffer(6)]],
    device atomic_uint*         fb_tiles        [[buffer(7)]],
    device float*               out_sum         [[buffer(8)]],
    constant DualShiftV3Params& prm             [[buffer(9)]],
    const device ushort*        tau_in          [[buffer(10)]],
    const device ushort*        tau_blk_in      [[buffer(11)]],
    device ushort*              gt_ring_k       [[buffer(12)]],
    device int*                 gt_ring_i       [[buffer(13)]],
    device int*                 eq_ring_i       [[buffer(14)]],
    device atomic_uint*         gt_cnt          [[buffer(15)]],
    device atomic_uint*         eq_cnt          [[buffer(16)]],
    device atomic_uint*         ovf_flag        [[buffer(17)]],
    device ushort*              bgt_ring_k      [[buffer(18)]],
    device int*                 bgt_ring_i      [[buffer(19)]],
    device int*                 beq_ring_i      [[buffer(20)]],
    device atomic_uint*         bgt_cnt         [[buffer(21)]],
    device atomic_uint*         beq_cnt         [[buffer(22)]],
    device atomic_uint*         blk_max_scratch [[buffer(23)]],
    constant P5PrefillParams&   p5_prm          [[buffer(24)]],
    device P5SpecDiagCounters*  diag_out        [[buffer(25)]],
    uint2                       tgid            [[threadgroup_position_in_grid]],
    uint                        sg              [[simdgroup_index_in_threadgroup]],
    uint                        lane            [[thread_index_in_simdgroup]])
{
    // Exact 12,592 B (12.30 KiB <= 16.000 KiB, 2 TGs/core!) TGMem with 2 KiB c_stage + 2 KiB acc_tg
    threadgroup int8_t      k_i8[64 * 128] __attribute__((aligned(16))); // 8,192 B
    alignas(16) threadgroup int32_t c_stage_i32[16 * 32];                // 2,048 B
    alignas(16) threadgroup float   acc_tg[16 * 32];                     // 2,048 B
    threadgroup float       k_sc[64];                                    //   256 B
    threadgroup atomic_uint n_k_lo;                                      //     4 B
    threadgroup atomic_uint tile_k_fail;                                 //     4 B
    threadgroup atomic_uint tile_k_emax_min;                             //     4 B
    threadgroup atomic_uint tg_any_q_fail;                               //     4 B
    threadgroup uint        k_lo_meta[4];                                //    16 B

    const uint split_id = tgid.x;
    const uint q_base = tgid.y * 64u;
    if (prm.M == 0u || prm.P == 0u || q_base >= prm.M) return;

    const uint tid = sg * 32u + lane;
    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint q_tile_id = (q_base + sg_m) >> 5;
    const uint m_valid_sg = (q_base + sg_m < prm.M) ? min(32u, prm.M - (q_base + sg_m)) : 0u;
    const bool emit_ovf  = ((prm.flags & kP5DsFlagEmitOvf) != 0u);
    const bool emit_p5   = ((prm.flags & kP5DsFlagEmitP5) != 0u) && emit_ovf;
    const bool emit_blk  = emit_p5 && ((prm.flags & kP5DsFlagEmitBlk) != 0u);
    const bool emit_diag = ((prm.flags & kP5DsFlagEmitDiag) != 0u);
    const bool emit_sum  = ((prm.flags & kP5DsFlagOutSum) != 0u);
    const uint tg_linear = tgid.y * max(1u, prm.S_K) + split_id;
    device atomic_uint* tg_bmax = emit_blk ? (blk_max_scratch + ulong(tg_linear) * 512ul) : nullptr;

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    const int min_k_exp_ok = max(5, 136 - int(prm.q_emax_min));
    const int max_k_exp_ok = min(248, 367 - int(prm.q_emax_max));
    const uint n_q_tiles_h = (prm.M + 31u) >> 5;
    float sink_acc = 0.0f;

    for (uint tile = split_id; tile < prm.n_tiles; tile += prm.S_K) {
        if (tid == 0u) {
            atomic_store_explicit(&n_k_lo, 0u, memory_order_relaxed);
            atomic_store_explicit(&tile_k_fail, 0u, memory_order_relaxed);
            atomic_store_explicit(&tile_k_emax_min, 255u, memory_order_relaxed);
            atomic_store_explicit(&tg_any_q_fail, 0u, memory_order_relaxed);
        }
        if (emit_blk) {
            for (uint i = tid; i < 512u; i += 128u) {
                atomic_store_explicit(&tg_bmax[i], 0x007Fu, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const uint k_base = tile * 64u;
        const uint r = tid >> 1;
        const uint half_g = tid & 1u;
        const uint k_abs = k_base + r;
        threadgroup int8_t* dst_row = k_i8 + r * 128u;

        if (k_abs >= prm.P) {
            if (half_g == 0u) k_sc[r] = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                *reinterpret_cast<threadgroup uint32_t*>(dst_row + half_g * 64u + i * 4u) = 0u;
            }
        } else {
            const device uchar* kr = k_raw + ulong(k_abs) * 68ul;
            const uchar e0 = kr[64], e1 = kr[65], e2 = kr[66], e3 = kr[67];
            const uchar emax = max(max(e0, e1), max(e2, e3));
            const uchar emin = min(min(e0, e1), min(e2, e3));
            const int de_max = int(emax) - int(emin);

            if (emit_diag && half_g == 0u) {
                const uint dbin = min(15u, uint(max(0, de_max)));
                atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->de_k_hist[dbin]), 1u, memory_order_relaxed);
            }

            const bool exp_safe = (int(emax) >= min_k_exp_ok) && (int(emax) <= max_k_exp_ok);
            int k_bias = 0;
            bool k_va_even4 = false;

            if (exp_safe && de_max == 4) {
                int gm_abs = 0, gm_pos = -128;
                bool g4_even = true;
                for (uint g = 0u; g < 4u; ++g) {
                    const uchar eg = (g == 0u) ? e0 : ((g == 1u) ? e1 : ((g == 2u) ? e2 : e3));
                    const device uchar* nb = kr + g * 16u;
                    if (eg == emax) {
                        for (uint b = 0u; b < 16u; ++b) p5_ds_update_max_x2(nb[b], gm_abs, gm_pos);
                    } else if (int(emax) - int(eg) == 4) {
                        for (uint b = 0u; b < 16u; ++b) g4_even = g4_even && p5_ds_fp4_byte_both_even(nb[b]);
                    }
                }
                if (gm_abs <= 8 && gm_pos <= 6 && int(emax) >= 6) {
                    k_bias = -1;
                } else if (g4_even) {
                    k_va_even4 = true;
                }
            }

            if (half_g == 0u) {
                // Exact emax == 0 scale: 2^-127 / 16 = 2^-131 for ALL emax in [0, 254]!
                const int sc_e = int(emax) + k_bias - 131;
                k_sc[r] = (emax == 0xFFu) ? NAN : ((emax == 0u) ? ldexp(1.0f, -131) : ldexp(1.0f, sc_e));
                if (!exp_safe && emax != 0xFFu) {
                    atomic_store_explicit(&tile_k_fail, 1u, memory_order_relaxed);
                } else if (emax != 0xFFu) {
                    atomic_fetch_min_explicit(&tile_k_emax_min, uint(max(0, int(emax) + k_bias)), memory_order_relaxed);
                }
            }

            for (uint g_loc = 0u; g_loc < 2u; ++g_loc) {
                const uint g = half_g * 2u + g_loc;
                const uchar eg = (g == 0u) ? e0 : ((g == 1u) ? e1 : ((g == 2u) ? e2 : e3));
                const int de = int(emax) - int(eg);
                const device ushort* nibs16 = reinterpret_cast<const device ushort*>(kr + g * 16u);
                threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(dst_row + g * 32u);

                if (de <= 3) {
                    const int sh = (3 + (k_bias == -1 ? 1 : 0)) - de;
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 8u; ++w) dst4[w] = p5_ds_unpack_fp4x4_shift_l(nibs16[w], sh);
                } else if (k_bias == -1 && de == 4) {
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 8u; ++w) dst4[w] = p5_ds_unpack_fp4x4_shift_l(nibs16[w], 0);
                } else if (k_va_even4 && de == 4) {
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 8u; ++w) {
                        const ushort u = nibs16[w];
                        dst4[w] = char4(
                            int8_t(c_p5_ds_fp4_x2_i8[(u      ) & 15u] >> 1),
                            int8_t(c_p5_ds_fp4_x2_i8[(u >>  4) & 15u] >> 1),
                            int8_t(c_p5_ds_fp4_x2_i8[(u >>  8) & 15u] >> 1),
                            int8_t(c_p5_ds_fp4_x2_i8[(u >> 12) & 15u] >> 1));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 8u; ++w) dst4[w] = char4(0);
                    if (exp_safe) {
                        const uint slot = atomic_fetch_add_explicit(&n_k_lo, 1u, memory_order_relaxed);
                        if (slot < min(prm.max_k_lo_cap, 4u)) {
                            k_lo_meta[slot] = (r << 16) | (g << 8) | (uint(de) & 0xFFu);
                        } else {
                            atomic_store_explicit(&tile_k_fail, 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tile_k_fail, memory_order_relaxed) != 0u) {
            if (tid == 0u) {
                atomic_fetch_add_explicit(fb_tiles, 1u, memory_order_relaxed);
                if (emit_ovf) {
                    atomic_fetch_or_explicit(ovf_flag, kP5OvfUnderflow, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const uint klo_cnt_t = atomic_load_explicit(&n_k_lo, memory_order_relaxed);
        const uint k_emax_min_t = atomic_load_explicit(&tile_k_emax_min, memory_order_relaxed);
        auto tK_full = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
            k_i8 + sg_n * 128u, dextents<int, 2>(128, 32));
        auto tC_stage = tensor<threadgroup int32_t, extents<int, 32, 16>, tensor_inline>(
            c_stage_i32, extents<int, 32, 16>());

        uint local_patch_macs = 0u;
        uint local_total_macs = 0u;
        bool sg_q_fail = false;

        // Process sg=0..3 one SG at a time so c_i32 is never live across barriers (0 B spill!)
        #pragma clang loop unroll(disable)
        for (uint sg_turn = 0u; sg_turn < 4u; ++sg_turn) {
            if (sg == sg_turn) {
                #pragma clang loop unroll(disable)
                for (uint tm = 0u; tm < 2u; ++tm) {
                    const uint tm_off = tm * 16u;
                    const uint m_valid_tm = (m_valid_sg > tm_off) ? min(16u, m_valid_sg - tm_off) : 0u;
                    if (m_valid_tm == 0u || sg_q_fail) continue;
                    for (uint r = 0u; r < 16u; ++r) acc_tg[r * 32u + lane] = 0.0f;
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma clang loop unroll(disable)
                    for (uint h = 0u; h < 32u; ++h) {
                        const uint th_idx = h * n_q_tiles_h + q_tile_id;
                        const uint n_qlo = q_lo_cnt[th_idx];
                        if ((q_ok_t[th_idx] & 1u) == 0u) {
                            sg_q_fail = true;
                            break;
                        }
                        const device float* wh_tile = w_eff_t + ulong(h) * ulong(prm.M) + ulong(q_base + sg_m);
                        bool w_bad = false;
                        if (lane < m_valid_sg) {
                            const float we = wh_tile[lane];
                            if (we != 0.0f) {
                                const uint w_exp = (as_type<uint>(we) >> 23) & 0xFFu;
                                if (w_exp < 1u || w_exp > 232u || (int(w_exp) + int(k_emax_min_t) < 132)) {
                                    w_bad = true;
                                }
                            }
                        }
                        if (simd_any(w_bad)) {
                            sg_q_fail = true;
                            break;
                        }
                        const device float* wh_row = wh_tile + tm_off;
                        const device int8_t* q_tile_ptr = q_i8_t + (ulong(h) * ulong(prm.M) + ulong(q_base + sg_m)) * 128ul;
                        const device int8_t* q_ptr = q_tile_ptr + ulong(tm_off) * 128ul;
                        {
                            auto c_i32 = op_mul.template get_destination_cooperative_tensor<
                                tensor<device int8_t, extents<int, 32, 16>, tensor_inline>,
                                tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>,
                                int32_t>();
                            auto tQ_full = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
                                const_cast<device int8_t*>(q_ptr), dextents<int, 2>(128, 16));
                            auto sQ0 = tQ_full.slice<32, 16>(0, 0);
                            auto sK0 = tK_full.slice<32, 32>(0, 0);
                            op_mul.run(sQ0, sK0, c_i32);
                            #pragma clang loop unroll(disable)
                            for (int kk = 32; kk < 128; kk += 32) {
                                auto sQk = tQ_full.slice<32, 16>(kk, 0);
                                auto sKk = tK_full.slice<32, 32>(kk, 0);
                                op_acc.run(sQk, sKk, c_i32);
                            }
                            c_i32.store(tC_stage);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        const uint o_qlo = (n_qlo > 0u) ? q_lo_off[th_idx] : 0u;
                        const uint k_loc = sg_n + lane;
                        const bool has_patch = (klo_cnt_t > 0u || n_qlo > 0u);
                        for (uint r = 0u; r < m_valid_tm; ++r) {
                            float dot_exact = float(c_stage_i32[r * 32u + lane]);
                            if (has_patch) {
                                dot_exact = p5_ds_apply_lo_patches(
                                    dot_exact, tm_off + r, k_loc, k_base,
                                    klo_cnt_t, k_lo_meta, k_i8, q_tile_ptr, k_raw,
                                    n_qlo, o_qlo, q_lo_buf, local_patch_macs);
                            }
                            const float r_val = p5_relu_nan_safe(dot_exact);
                            acc_tg[r * 32u + lane] += float(bfloat16_t(float(bfloat16_t(r_val)) * wh_row[r]));
                            local_total_macs += 4u;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    if (!sg_q_fail) {
                        const uint k_loc = sg_n + lane;
                        const float k_scale_l = k_sc[k_loc];
                        const uint k_abs_e = k_base + k_loc;
                        for (uint r = 0u; r < m_valid_tm; ++r) {
                            const uint m_loc = sg_m + tm_off + r;
                            const float sc_val = acc_tg[r * 32u + lane] * k_scale_l;
                            sink_acc += sc_val;
                            if (emit_p5) {
                                const uint s_loc = q_base + m_loc;
                                const int q_pos = p5_prm.before + int(s_loc);
                                const int vis_s = (q_pos >= 0 && p5_prm.ratio > 0)
                                    ? min(int(prm.P), (q_pos + 1) / p5_prm.ratio)
                                    : 0;
                                if (int(k_abs_e) < vis_s) {
                                    const ushort k16 = bf16_ordered_exact(bfloat16_t(sc_val));
                                    const ushort tau = tau_in[s_loc];
                                    if (emit_blk) {
                                        atomic_fetch_max_explicit(&tg_bmax[m_loc * 8u + (k_loc >> 3)], uint(k16), memory_order_relaxed);
                                    }
                                    if (k16 > tau) {
                                        device atomic_uint* gc = gt_cnt + ulong(split_id) * ulong(p5_prm.S) + ulong(s_loc);
                                        const uint dst = atomic_fetch_add_explicit(gc, 1u, memory_order_relaxed);
                                        if (int(dst) < p5_prm.gt_cap) {
                                            const ulong rb = (ulong(s_loc) * ulong(p5_prm.S_K) + ulong(split_id)) * ulong(p5_prm.gt_cap);
                                            gt_ring_k[rb + dst] = k16;
                                            gt_ring_i[rb + dst] = int(k_abs_e);
                                        } else {
                                            atomic_fetch_or_explicit(ovf_flag, kP5OvfGt, memory_order_relaxed);
                                        }
                                    } else if (k16 == tau && k16 > 0x007Fu) {
                                        device atomic_uint* ec = eq_cnt + ulong(split_id) * ulong(p5_prm.S) + ulong(s_loc);
                                        if (atomic_load_explicit(ec, memory_order_relaxed) < uint(p5_prm.eq_cap)) {
                                            const uint dst = atomic_fetch_add_explicit(ec, 1u, memory_order_relaxed);
                                            if (int(dst) < p5_prm.eq_cap) {
                                                const ulong rb = (ulong(s_loc) * ulong(p5_prm.S_K) + ulong(split_id)) * ulong(p5_prm.eq_cap);
                                                eq_ring_i[rb + dst] = int(k_abs_e);
                                            } else {
                                                atomic_fetch_or_explicit(ovf_flag, kP5OvfEq, memory_order_relaxed);
                                            }
                                        } else {
                                            atomic_fetch_or_explicit(ovf_flag, kP5OvfEq, memory_order_relaxed);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (m_valid_sg > 0u && sg_q_fail) {
            if (lane == 0u) {
                atomic_fetch_add_explicit(fb_tiles, 1u, memory_order_relaxed);
                atomic_store_explicit(&tg_any_q_fail, 1u, memory_order_relaxed);
                if (emit_ovf) {
                    atomic_fetch_or_explicit(ovf_flag, kP5OvfUnderflow, memory_order_relaxed);
                }
            }
        } else if (m_valid_sg > 0u) {
            if (emit_diag && (local_patch_macs > 0u || local_total_macs > 0u)) {
                const uint pm = simd_sum(local_patch_macs);
                const uint tm_sum = simd_sum(local_total_macs);
                if (lane == 0u) {
                    if (pm > 0u) atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->qlo_klo_patch_macs), pm, memory_order_relaxed);
                    if (tm_sum > 0u) atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->total_mac_groups), tm_sum, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (emit_blk && atomic_load_explicit(&tg_any_q_fail, memory_order_relaxed) == 0u) {
            for (uint i = tid; i < 512u; i += 128u) {
                const uint m_loc = i >> 3;
                const uint b_loc = i & 7u;
                const uint s_loc = q_base + m_loc;
                if (s_loc >= prm.M) continue;
                const int q_pos = p5_prm.before + int(s_loc);
                const int vis_s = (q_pos >= 0 && p5_prm.ratio > 0)
                    ? min(int(prm.P), (q_pos + 1) / p5_prm.ratio)
                    : 0;
                const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                const int blk_g = int((k_base >> 3) + b_loc);
                if (blk_g > latest_blk) continue;
                ushort bmax8 = ushort(atomic_load_explicit(&tg_bmax[i], memory_order_relaxed));
                if (p5_prm.force_latest != 0 && blk_g == latest_blk) bmax8 = kP5ForceLatestSentinel;
                const ushort tau_blk = tau_blk_in[s_loc];
                if (bmax8 > tau_blk) {
                    device atomic_uint* bc = bgt_cnt + ulong(split_id) * ulong(p5_prm.S) + ulong(s_loc);
                    const uint dst = atomic_fetch_add_explicit(bc, 1u, memory_order_relaxed);
                    if (int(dst) < p5_prm.bgt_cap) {
                        const ulong rb = (ulong(s_loc) * ulong(p5_prm.S_K) + ulong(split_id)) * ulong(p5_prm.bgt_cap);
                        bgt_ring_k[rb + dst] = bmax8;
                        bgt_ring_i[rb + dst] = blk_g;
                    } else {
                        atomic_fetch_or_explicit(ovf_flag, kP5OvfBgt, memory_order_relaxed);
                    }
                } else if (bmax8 == tau_blk && bmax8 > 0x007Fu) {
                    device atomic_uint* bec = beq_cnt + ulong(split_id) * ulong(p5_prm.S) + ulong(s_loc);
                    if (atomic_load_explicit(bec, memory_order_relaxed) < uint(p5_prm.beq_cap)) {
                        const uint dst = atomic_fetch_add_explicit(bec, 1u, memory_order_relaxed);
                        if (int(dst) < p5_prm.beq_cap) {
                            const ulong rb = (ulong(s_loc) * ulong(p5_prm.S_K) + ulong(split_id)) * ulong(p5_prm.beq_cap);
                            beq_ring_i[rb + dst] = blk_g;
                        } else {
                            atomic_fetch_or_explicit(ovf_flag, kP5OvfBeq, memory_order_relaxed);
                        }
                    } else {
                        atomic_fetch_or_explicit(ovf_flag, kP5OvfBeq, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    sink_acc = simd_sum(sink_acc);
    if (emit_sum && lane == 0u && (q_base + sg) < prm.M) {
        out_sum[ulong(split_id) * ulong(prm.M) + ulong(q_base + sg)] = sink_acc;
    }
}

struct alignas(16) P5SpecDiagParams {
    uint32_t M;
    uint32_t P;
    uint32_t H;
    uint32_t _pad;
};

// UP3-P6 strictly opt-in P5-SPEC telemetry kernel:
// logs de_k/de_q hist, pos_only H_act={8,12,16}, and Bound 1 BM=32 prune counters.
// MISA-Exact & Bound 3A remain permanently pruned (0.0 s in Track A)!
kernel void v41_p5_spec_diag_sample(
    const device uchar*        k_raw        [[buffer(0)]],
    const device uchar*        q_e4         [[buffer(1)]], // optional [M, 32, 4] UE8M0
    const device float*        w_f32        [[buffer(2)]], // optional [M, 32]
    const device ushort*       tau_in       [[buffer(3)]], // optional [M] (Bound 1 BM=32 min-tau eval)
    constant P5SpecDiagParams& prm          [[buffer(4)]],
    device P5SpecDiagCounters* diag_out     [[buffer(5)]],
    const device ushort*       bound1_ub_in [[buffer(6)]], // optional [ceil(M/32)] Bound 1 BM=32 upper bound
    uint tid [[thread_position_in_grid]])
{
    if (diag_out == nullptr) return;
    if (tid < prm.P && k_raw != nullptr) {
        const device uchar* kr = k_raw + ulong(tid) * 68ul;
        const uchar e0 = kr[64], e1 = kr[65], e2 = kr[66], e3 = kr[67];
        const uchar emax = max(max(e0, e1), max(e2, e3));
        const uchar emin = min(min(e0, e1), min(e2, e3));
        const uint dbin = min(15u, uint(int(emax) - int(emin)));
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->de_k_hist[dbin]), 1u, memory_order_relaxed);
    }
    if (tid < prm.M) {
        if (q_e4 != nullptr) {
            for (uint h = 0u; h < prm.H; ++h) {
                const device uchar* qe = q_e4 + (ulong(tid) * ulong(prm.H) + ulong(h)) * 4ul;
                const uchar emax = max(max(qe[0], qe[1]), max(qe[2], qe[3]));
                const uchar emin = min(min(qe[0], qe[1]), min(qe[2], qe[3]));
                const uint dbin = min(15u, uint(int(emax) - int(emin)));
                atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->de_q_hist[dbin]), 1u, memory_order_relaxed);
            }
        }
        if (w_f32 != nullptr) {
            uint pos_cnt = 0u;
            const device float* wr = w_f32 + ulong(tid) * ulong(prm.H);
            for (uint h = 0u; h < prm.H; ++h) {
                if (wr[h] > 0.0f) pos_cnt += 1u;
            }
            if (pos_cnt <= 8u)       atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->pos_only_h_act[0]), 1u, memory_order_relaxed);
            else if (pos_cnt <= 12u) atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->pos_only_h_act[1]), 1u, memory_order_relaxed);
            else if (pos_cnt <= 16u) atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->pos_only_h_act[2]), 1u, memory_order_relaxed);
        }
        if (tau_in != nullptr && bound1_ub_in != nullptr && (tid & 31u) == 0u) {
            const uint t_end = min(prm.M, tid + 32u);
            ushort min_tau = 0xFFFFu;
            for (uint r = tid; r < t_end; ++r) {
                min_tau = min(min_tau, tau_in[r]);
            }
            atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->bound1_bm32_total), 1u, memory_order_relaxed);
            if (bound1_ub_in[tid >> 5] < min_tau) {
                atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&diag_out->bound1_bm32_pruned), 1u, memory_order_relaxed);
            }
        }
    }
}

// GPU-only utility clear kernel (eliminates in-CB CPU std::memset races & cross-layer accumulation!)
// Grid: (ceil(count / 256), 1, 1), tpg: (256, 1, 1)
kernel void p5_zero_u32(
    device uint*       dst   [[buffer(0)]],
    constant uint&     count [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        dst[gid] = 0u;
    }
}

// ============================================================================
// UP7-P10 Path A: Ragged CSR scores_u16 + Commutative Atomic hist_tot[total_q, 256]
//   - Eliminates S_K(0)<=139 (hist_tot = 192/256/512 KiB, strictly S_K-independent!)
//   - Fits 1x1M + 31x5K in 13.82 MiB (15.54 MiB w/ bmax), up to 10x1M + 22x5K <= 128 MiB!
// ============================================================================
struct alignas(16) P5VerifyCsrPathAParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t ratio;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t force_latest;
    uint32_t kv_src_idx;
    uint32_t max_q_tiles_per_seq;
    uint32_t flags; // bit 0: has_seq_offsets, bit 1: has_active_slots
    uint32_t P_max;
    uint32_t _pad[6];
};
static_assert(sizeof(P5VerifyCsrPathAParams) == 64u, "P5VerifyCsrPathAParams must be 64 B");

struct alignas(16) P5VerifyPathBStreamParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t bgt_cap;
    uint32_t n_tiles32;
    uint32_t n_blk_words;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t force_latest;
    uint32_t chunk_tiles; // 1 when S_K > 64 (pushes gt_cap<chunk 91->361!), else 4
    uint32_t seed;
    uint32_t flags;       // bit 0: has_seq_offsets, bit 1: has_active_slots
    uint32_t P_max;
    uint32_t start_t32;   // FIXABLE-02: P_shared >> 5 when K-outer already scored [0, P_shared), else 0
    uint32_t _pad[3];
};
static_assert(sizeof(P5VerifyPathBStreamParams) == 80u, "P5VerifyPathBStreamParams must be 80 B");

struct alignas(16) P5HierPass3Params {
    uint32_t S;
    uint32_t S_K;
    uint32_t G_groups;     // ceil(S_K / 256)
    uint32_t gt_cap;
    uint32_t K_val;
    uint32_t n_bmp_words;  // n_tiles32 (keys) or n_blk_words (blocks)
    uint32_t force_latest;
    uint32_t is_block;
    uint32_t group_id;     // used only when dispatching Pass 3A per group
    uint32_t _pad[3];
};
static_assert(sizeof(P5HierPass3Params) == 48u, "P5HierPass3Params must be 48 B");

struct alignas(16) P5VerifyPrefixGroupedParams {
    uint32_t P_shared;     // multiple of 128 (exact page/tile/block boundary!)
    uint32_t M_grp;        // sum_b R_b (0% SG tail imbalance when M_grp % 4 == 0!)
    uint32_t S_K_sh;       // e.g. 160
    uint32_t gt_cap;       // per-query gt ring capacity (12K..16K)
    uint32_t bgt_cap;      // per-query bgt ring capacity (L20)
    uint32_t n_tiles32;    // vis_max / 32 (non-atomic eq_bmp stride)
    uint32_t n_blk_words;  // ceil(n_blks_max / 32) (beq_bmp stride)
    uint32_t max_batch;    // runtime R16 stride
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t leader_slot;  // verified same-tenant leader StatePool slot
    uint32_t force_latest;
    uint32_t flags;        // bit 0: has_seq_offsets (unused when q_to_seq passed)
    uint32_t pathb_sk;     // FIXABLE-02: Path B S_K stride (writes directly into split_id=0; 0 -> stride=1)
};
static_assert(sizeof(P5VerifyPrefixGroupedParams) == 64u, "P5VerifyPrefixGroupedParams must be 64 B");

// FIXABLE-02: Single-dispatch stratified sample -> exact conservative tau_u16 / tau_blk_u16
// for Path B + K-outer (zero zeroed tau_u16, zero extra device sample buffers!).
// Grid: (total_q, 1, 1), tpg: (256, 1, 1)
kernel void p5_verify_pathb_sample_tau(
    const device bfloat16_t*            q            [[buffer(0)]],
    const device uchar*                 keys         [[buffer(1)]],
    const device float*                 w            [[buffer(2)]],
    const device int*                   vis_per_q    [[buffer(3)]],
    const device uint32_t*              seq_offsets  [[buffer(4)]],
    const device uint32_t*              seq_lens     [[buffer(5)]],
    const device uint16_t*              active_slots [[buffer(6)]],
    device ushort*                      tau_u16      [[buffer(7)]],
    device ushort*                      tau_blk_u16  [[buffer(8)]],
    constant P5VerifyPathBStreamParams& prm          [[buffer(9)]],
    constant BatchedV41StatePool*       sp           [[buffer(10)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint q_glob = tgid;
    if (q_glob >= prm.total_q) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    uint b = 0u;
    if (has_ragged) {
        for (uint bi = 0u; bi < prm.B; ++bi) {
            const uint off = seq_offsets[bi];
            const uint len = seq_lens[bi];
            if (q_glob >= off && q_glob < off + len) {
                b = bi;
                break;
            }
        }
    } else {
        const uint r_uni = max(1u, prm.total_q / max(1u, prm.B));
        b = min(prm.B - 1u, q_glob / r_uni);
    }
    const uint slot = ((prm.flags & 2u) != 0u) ? uint(active_slots[b]) : b;
    int vis_q = vis_per_q[q_glob];
    if (!kPaged) vis_q = min(vis_q, int(prm.P_max));
    if (vis_q <= 0) {
        if (tid == 0u) {
            tau_u16[q_glob] = 0x007Fu;
            if (kDoBlocks) tau_blk_u16[q_glob] = 0x007Fu;
        }
        return;
    }

    // Sample up to 256 uniformly strided keys in [0, vis_q)
    const uint n_samp = min(uint(vis_q), 256u);
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;
    const device bfloat16_t* q_row = q + ulong(q_glob) * ulong(kIdxHeads * kIdxHeadDim);
    const device float* w_row = w + ulong(q_glob) * ulong(kIdxHeads);

    threadgroup atomic_uint hi_hist[256];
    threadgroup atomic_uint lo_hist[256];
    threadgroup uint sh[2];

    if (tid < 256u) {
        atomic_store_explicit(&hi_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&lo_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort my_k16 = 0x007Fu;
    if (tid < n_samp) {
        const uint k_idx = uint((ulong(tid) * ulong(vis_q)) / ulong(n_samp));
        const device uchar* kp = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, int(k_idx));
        if (kp != nullptr) {
            float acc = 0.0f;
            for (uint h = 0u; h < kIdxHeads; ++h) {
                const device bfloat16_t* qh = q_row + ulong(h * kIdxHeadDim);
                float dot = 0.0f;
                for (uint qc = 0u; qc < 4u; ++qc) {
                    const float sc = p5_e8m0(kp[64u + qc]);
                    const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + qc * 16u);
                    for (uint g = 0u; g < 8u; ++g) {
                        const float4 fv = p5_fp4x4_scaled(p2[g], sc);
                        const uint d0 = qc * 32u + g * 4u;
                        dot += float(qh[d0 + 0u]) * fv.x + float(qh[d0 + 1u]) * fv.y +
                               float(qh[d0 + 2u]) * fv.z + float(qh[d0 + 3u]) * fv.w;
                    }
                }
                acc += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(dot))) * w_row[h]));
            }
            my_k16 = bf16_ordered_exact(bfloat16_t(acc));
        }
        atomic_fetch_add_explicit(&hi_hist[uint(my_k16) >> 8], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Conservative sample rank targeting ~3x K_val global candidates (well within gt_cap!)
    const uint k_rank_raw = uint((ulong(prm.K_val) * ulong(n_samp) * 3ULL + ulong(vis_q) - 1ULL) / ulong(max(1, vis_q)));
    const uint k_rank = max(1u, min(n_samp, k_rank_raw));

    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint c = atomic_load_explicit(&hi_hist[bi], memory_order_relaxed);
            if (acc + c >= k_rank) { t_hi = uint(bi); break; }
            acc += c;
        }
        sh[0] = t_hi; sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];
    const uint rem_hi = (k_rank > sh[1]) ? (k_rank - sh[1]) : 0u;

    if (tid < n_samp && (uint(my_k16) >> 8) == hi_bin) {
        atomic_fetch_add_explicit(&lo_hist[uint(my_k16) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, t_lo = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint c = atomic_load_explicit(&lo_hist[bi], memory_order_relaxed);
            if (acc + c >= rem_hi) { t_lo = uint(bi); break; }
            acc += c;
        }
        const ushort tau_val = max(ushort(0x007Fu), ushort((hi_bin << 8) | t_lo));
        tau_u16[q_glob] = tau_val;
    }
    if (!kDoBlocks) return;

    // Exact block-max (max-of-8) stratified sampling on L20 so tau_blk_u16 never
    // inherits a single-key threshold that could drop valid top-K_blk blocks!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_blk = uint((vis_q + 7) >> 3);
    const uint n_blk_samp = min(n_blk, 256u);
    if (tid < 256u) {
        atomic_store_explicit(&hi_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&lo_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort my_bmax16 = 0x007Fu;
    if (tid < n_blk_samp) {
        const uint blk_idx = uint((ulong(tid) * ulong(n_blk)) / ulong(n_blk_samp));
        const int k0 = int(blk_idx << 3);
        const int k1 = min(vis_q, k0 + 8);
        ushort bmax = 0x007Fu;
        for (int k_idx = k0; k_idx < k1; ++k_idx) {
            const device uchar* kp = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, k_idx);
            if (kp == nullptr) continue;
            float acc = 0.0f;
            for (uint h = 0u; h < kIdxHeads; ++h) {
                const device bfloat16_t* qh = q_row + ulong(h * kIdxHeadDim);
                float dot = 0.0f;
                for (uint qc = 0u; qc < 4u; ++qc) {
                    const float sc = p5_e8m0(kp[64u + qc]);
                    const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + qc * 16u);
                    for (uint g = 0u; g < 8u; ++g) {
                        const float4 fv = p5_fp4x4_scaled(p2[g], sc);
                        const uint d0 = qc * 32u + g * 4u;
                        dot += float(qh[d0 + 0u]) * fv.x + float(qh[d0 + 1u]) * fv.y +
                               float(qh[d0 + 2u]) * fv.z + float(qh[d0 + 3u]) * fv.w;
                    }
                }
                acc += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(dot))) * w_row[h]));
            }
            bmax = max(bmax, bf16_ordered_exact(bfloat16_t(acc)));
        }
        my_bmax16 = bmax;
        atomic_fetch_add_explicit(&hi_hist[uint(my_bmax16) >> 8], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Conservative 2x sample rank for K_blk blocks (handles both i.i.d. and correlated blocks!)
    const uint kb_rank_raw = uint((ulong(prm.K_blk) * ulong(n_blk_samp) * 2ULL + ulong(max(1u, n_blk)) - 1ULL) / ulong(max(1u, n_blk)));
    const uint kb_rank = max(1u, min(n_blk_samp, kb_rank_raw));

    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint c = atomic_load_explicit(&hi_hist[bi], memory_order_relaxed);
            if (acc + c >= kb_rank) { t_hi = uint(bi); break; }
            acc += c;
        }
        sh[0] = t_hi; sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin_b = sh[0];
    const uint rem_hi_b = (kb_rank > sh[1]) ? (kb_rank - sh[1]) : 0u;

    if (tid < n_blk_samp && (uint(my_bmax16) >> 8) == hi_bin_b) {
        atomic_fetch_add_explicit(&lo_hist[uint(my_bmax16) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, t_lo = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint c = atomic_load_explicit(&lo_hist[bi], memory_order_relaxed);
            if (acc + c >= rem_hi_b) { t_lo = uint(bi); break; }
            acc += c;
        }
        tau_blk_u16[q_glob] = max(ushort(0x007Fu), ushort((hi_bin_b << 8) | t_lo));
    }
}

kernel void p5_verify_indexer_csr_atomic_hist_bq16(
    const device bfloat16_t*          q             [[buffer(0)]],
    const device uchar*               keys          [[buffer(1)]],
    const device float*               w             [[buffer(2)]],
    const device int*                 vis_per_q     [[buffer(3)]],
    const device uint32_t*            seq_offsets   [[buffer(4)]],
    const device uint32_t*            seq_lens      [[buffer(5)]],
    const device uint16_t*            active_slots  [[buffer(6)]],
    const device uint64_t*            score_row_base[[buffer(7)]],  // [B] element offset into scores_u16
    const device uint64_t*            bmax_row_base [[buffer(8)]],  // [B] element offset into bmax_u16
    const device uint32_t*            seq_p_stride  [[buffer(9)]],  // [B] P_b stride per seq
    const device uint32_t*            seq_sk        [[buffer(10)]], // [B] convex S_K(b)
    constant P5VerifyCsrPathAParams&  prm           [[buffer(11)]],
    device ushort*                    scores_u16    [[buffer(12)]], // ragged CSR <= 128 MiB
    device ushort*                    bmax_u16      [[buffer(13)]], // ragged CSR (L20)
    device atomic_uint*               hist_tot      [[buffer(14)]], // [total_q, 256] (S_K-independent!)
    device atomic_uint*               bhist_tot     [[buffer(15)]], // [total_q, 256] (L20)
    constant BatchedV41StatePool*     sp            [[buffer(16)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    constexpr int D = int(kIdxHeadDim);
    constexpr int H = int(kIdxHeads);
    const uint split_id = tgid.x;
    const uint q_tile   = tgid.y;
    const uint b        = tgid.z;
    if (b >= prm.B) return;
    const uint sk_b = seq_sk[b];
    if (sk_b == 0u || split_id >= sk_b) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint seq_off    = has_ragged ? seq_offsets[b] : (b * (prm.total_q / max(1u, prm.B)));
    const uint R_b        = has_ragged ? seq_lens[b]    : (prm.total_q / max(1u, prm.B));
    const uint q_beg_loc  = q_tile * 16u;
    if (q_beg_loc >= R_b) return;
    const uint n_q        = min(16u, R_b - q_beg_loc);
    const uint q_beg      = seq_off + q_beg_loc;
    const uint slot       = ((prm.flags & 2u) != 0u) ? uint(active_slots[b]) : b;
    const int  P_stride   = int(seq_p_stride[b]);
    if (P_stride <= 0) return;
    const int  blk_stride = (P_stride + 7) >> 3;
    const uint64_t sc_b_base = score_row_base[b];
    const uint64_t bm_b_base = bmax_row_base[b];

    int max_vis = 0;
    for (uint qi = 0u; qi < n_q; ++qi) {
        const int v = vis_per_q[q_beg + qi];
        if (v > max_vis) max_vis = v;
    }
    max_vis = min(max_vis, P_stride);
    if (max_vis <= 0) return;

    threadgroup P5VerifyBq16TgMem tg;

    const int n_tiles  = (max_vis + 63) >> 6;
    const int S_K      = int(sk_b);
    const int t_per_sp = (n_tiles + S_K - 1) / S_K;
    const int t_beg    = min(n_tiles, int(split_id) * t_per_sp);
    const int t_end    = min(n_tiles, t_beg + t_per_sp);
    if (t_beg >= t_end) return;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0   = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const uint qr0 = q_beg + min(uint(fm), n_q - 1u);
    const uint qr1 = q_beg + min(uint(fm + 8), n_q - 1u);
    const int  k_off = int(sg) * 16;
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int tg_n = tile * 64;
        const device uchar* tile_keys = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, tg_n);
        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < max_vis && tile_keys != nullptr) {
            const device uchar* kp  = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const float sc0         = p5_e8m0(kp[64 + half_d * 2 + 0]);
            const float sc1         = p5_e8m0(kp[64 + half_d * 2 + 1]);
            const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + 32 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&tg.k_bf[key_local][half_d * 64 + g * 4]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sn = tg_n + k_off;
        if (sn < max_vis) {
            float acc[8];
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) acc[e] = 0.0f;

            for (int h = 0; h < H; ++h) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) c0[e] = 0.0f;
                const ulong qh_off = ulong(h * D + int(fn));
                #pragma clang loop unroll(disable)
                for (short kk = 0; kk < D; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* a0 = q + ulong(qr0) * ulong(H * D) + qh_off + ulong(kd);
                        const device bfloat16_t* a1 = q + ulong(qr1) * ulong(H * D) + qh_off + ulong(kd);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_b[kh * 8 + j]     = tg.k_bf[k_off + fm][fn + kd + j];
                            ct_b[kh * 8 + 4 + j] = tg.k_bf[k_off + fm + 8][fn + kd + j];
                            ct_a[kh * 8 + j]     = a0[j];
                            ct_a[kh * 8 + 4 + j] = a1[j];
                        }
                    }
                    op.run(ct_a, ct_b, c0);
                }
                const float w0 = w[ulong(qr0) * ulong(H) + ulong(h)];
                const float w1 = w[ulong(qr1) * ulong(H) + ulong(h)];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc[0 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[0 + j]))) * w0));
                    acc[4 + j] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[4 + j]))) * w1));
                }
            }

            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint q_loc = uint(fm) + uint(i) * 8u;
                if (q_loc >= n_q) continue;
                const uint q_glob = q_beg + q_loc;
                const uint q_in_b = q_beg_loc + q_loc;
                const int  vis_q  = min(P_stride, vis_per_q[q_glob]);
                const int  latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;
                device ushort* sc_row = scores_u16 + sc_b_base + ulong(q_in_b) * ulong(P_stride);
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + int(fn) + int(j);
                    if (p < vis_q) {
                        const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[i * 4 + j]));
                        sc_row[p] = k16;
                        if (kDoBlocks) bmax4 = max(bmax4, k16);
                    }
                }
                if (kDoBlocks) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                    if ((fn & 4) == 0) {
                        const int blk = (sn + int(fn)) >> 3;
                        if (blk <= latest_blk) {
                            device ushort* bm_row = bmax_u16 + bm_b_base + ulong(q_in_b) * ulong(blk_stride);
                            bm_row[blk] = (prm.force_latest != 0u && blk == latest_blk) ? 0xFF80u : bmax8;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Commutative atomic accumulation into S_K-independent hist_tot[total_q, 256]
    // (192 KiB @ B=32,R=6; 256 KiB @ R=8; 512 KiB @ R=16; 0 split_hist scaling!)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint shard = tid & 15u;
    for (uint qi = 0u; qi < n_q; ++qi) {
        const uint q_glob = q_beg + qi;
        const uint q_in_b = q_beg_loc + qi;
        const int  vis_q  = max(0, min(P_stride, vis_per_q[q_glob]));
        const int  p_beg  = min(vis_q, t_beg * 64);
        const int  p_end  = min(vis_q, t_end * 64);
        if (p_beg < p_end) {
            for (uint i = tid; i < 4096u; i += 128u) {
                atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device ushort* sc_row = scores_u16 + sc_b_base + ulong(q_in_b) * ulong(P_stride);
            const int p_vec_e = p_beg + ((p_end - p_beg) & ~3);
            for (int p = p_beg + int(tid) * 4; p < p_vec_e; p += 512) {
                const ushort4 v = *reinterpret_cast<const device ushort4*>(sc_row + p);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.x) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.y) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.z) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(v.w) >> 8], 1u, memory_order_relaxed);
            }
            for (int p = p_vec_e + int(tid); p < p_end; p += 128) {
                atomic_fetch_add_explicit(&tg.hist[shard][uint(sc_row[p]) >> 8], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong h_off = ulong(q_glob) * 256ul;
            for (uint i = tid; i < 256u; i += 128u) {
                uint sum_h = 0u;
                #pragma clang loop unroll(full)
                for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                if (sum_h != 0u) {
                    atomic_fetch_add_explicit(&hist_tot[h_off + i], sum_h, memory_order_relaxed);
                }
            }
        }
        if (kDoBlocks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int n_vis_blks = (vis_q + 7) >> 3;
            const int b_beg = min(n_vis_blks, t_beg * 8);
            const int b_end = min(n_vis_blks, t_end * 8);
            if (b_beg < b_end) {
                for (uint i = tid; i < 4096u; i += 128u) {
                    atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device ushort* bm_row = bmax_u16 + bm_b_base + ulong(q_in_b) * ulong(blk_stride);
                const int b_vec_e = b_beg + ((b_end - b_beg) & ~3);
                for (int blk = b_beg + int(tid) * 4; blk < b_vec_e; blk += 512) {
                    const ushort4 bv = *reinterpret_cast<const device ushort4*>(bm_row + blk);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.x) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.y) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.z) >> 8], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.w) >> 8], 1u, memory_order_relaxed);
                }
                for (int blk = b_vec_e + int(tid); blk < b_end; blk += 128) {
                    atomic_fetch_add_explicit(&tg.hist[shard][uint(bm_row[blk]) >> 8], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const ulong bh_off = ulong(q_glob) * 256ul;
                for (uint i = tid; i < 256u; i += 128u) {
                    uint sum_h = 0u;
                    #pragma clang loop unroll(full)
                    for (uint si = 0u; si < 16u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                    if (sum_h != 0u) {
                        atomic_fetch_add_explicit(&bhist_tot[bh_off + i], sum_h, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void p5_decode_multitg_m1_csr(
    const device ushort*       scores_u16     [[buffer(0)]],
    const device uint*         hist_tot       [[buffer(1)]], // [total_q, 256] (S_K-independent!)
    const device int*          vis_per_q      [[buffer(2)]],
    const device uint64_t*     q_row_base     [[buffer(3)]], // [total_q] exact ragged row offset
    const device uint32_t*     q_row_stride   [[buffer(4)]], // [total_q] P_b (or ceil(P_b/8) when is_block)
    constant P5DecMergeParams& prm            [[buffer(5)]],
    device uint*               lo_hists       [[buffer(6)]],
    device uint*               meta_out       [[buffer(7)]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]]
) {
    const uint tg_id = tgid.x;
    const uint n_tgs = n_tg.x;
    const uint q     = tgid.y;
    if (q >= prm.B) return;

    const int vis_raw = vis_per_q[q];
    const uint N = (vis_raw <= 0)
        ? 0u
        : (prm.is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint k_eff = min(prm.K_val, N);
    if (k_eff == 0u) {
        if (tid < 256u) lo_hists[(ulong(q) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] = 0u;
        if (tg_id == 0u && tid == 0u) {
            meta_out[q * 4u + 0u] = 0u;
            meta_out[q * 4u + 1u] = 0u;
            meta_out[q * 4u + 2u] = 0u;
            meta_out[q * 4u + 3u] = 0u;
        }
        return;
    }

    const uint N_eff = min(N, q_row_stride[q]);
    const device ushort* sc_in = scores_u16 + q_row_base[q];
    const device uint*   ht_in = hist_tot + ulong(q) * 256ul;

    threadgroup atomic_uint hist[256];
    threadgroup uint sh[2];

    if (tid < 256u) atomic_store_explicit(&hist[tid], ht_in[tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= k_eff) { t_hi = uint(bin); break; }
            acc += c;
        }
        sh[0] = t_hi;
        sh[1] = acc;
        if (tg_id == 0u) {
            meta_out[q * 4u + 0u] = t_hi;
            meta_out[q * 4u + 1u] = acc;
            meta_out[q * 4u + 2u] = 0u;
            meta_out[q * 4u + 3u] = k_eff;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = (N_eff + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N_eff, tg_id * chunk);
    const uint c1    = min(N_eff, c0 + chunk);
    for (uint i = c0 + tid; i < c1; i += 256u) {
        const uint v = uint(sc_in[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        lo_hists[(ulong(q) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] =
            atomic_load_explicit(&hist[tid], memory_order_relaxed);
    }
}

kernel void p5_decode_multitg_m2_csr(
    const device ushort*       scores_u16   [[buffer(0)]],
    const device uint*         lo_hists     [[buffer(1)]],
    device uint*               meta_rw      [[buffer(2)]],
    const device int*          vis_per_q    [[buffer(3)]],
    const device uint64_t*     q_row_base   [[buffer(4)]],
    const device uint32_t*     q_row_stride [[buffer(5)]],
    constant P5DecMergeParams& prm          [[buffer(6)]],
    device int*                out_idx      [[buffer(7)]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 n_tg  [[threadgroups_per_grid]]
) {
    const uint tg_id = tgid.x;
    const uint n_tgs = n_tg.x;
    const uint q     = tgid.y;
    if (q >= prm.B) return;

    const uint K_val = prm.K_val;
    const int vis_raw = vis_per_q[q];
    const uint N_raw = (vis_raw <= 0)
        ? 0u
        : (prm.is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint N = min(N_raw, q_row_stride[q]);
    const uint k_eff = min(K_val, N);
    if (k_eff == 0u) return;

    const device ushort* sc_in = scores_u16 + q_row_base[q];
    const device uint*   lh_in = lo_hists + ulong(q) * ulong(n_tgs) * 256ul;
    device int*          out_row   = out_idx + ulong(q) * ulong(K_val);
    device atomic_uint*  g_out_cur = reinterpret_cast<device atomic_uint*>(meta_rw + q * 4u + 2u);

    threadgroup uint lo_tot[256];
    threadgroup uint sh[4];
    if (tid < 256u) {
        uint s = 0u;
        for (uint t = 0u; t < n_tgs; ++t) s += lh_in[t * 256u + tid];
        lo_tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint hi_bin   = meta_rw[q * 4u + 0u];
        const uint above_hi = meta_rw[q * 4u + 1u];
        const uint rem      = k_eff - above_hi;
        uint acc = 0u, t_lo = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = lo_tot[bin];
            if (acc + c >= rem) { t_lo = uint(bin); break; }
            acc += c;
        }
        const uint thresh   = (hi_bin << 8) | t_lo;
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (k_eff - (above_hi + acc));
        uint tie_prefix = 0u;
        for (uint t = 0u; t < tg_id; ++t) tie_prefix += lh_in[t * 256u + t_lo];
        const uint my_ties   = lh_in[tg_id * 256u + t_lo];
        const uint take_ties = (tie_prefix < max_ties) ? min(my_ties, max_ties - tie_prefix) : 0u;
        sh[0] = thresh;
        sh[1] = take_ties;
        sh[2] = my_ties;
        sh[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh    = sh[0];
    const uint take_ties = sh[1];
    const uint my_ties   = sh[2];

    const uint chunk = (N + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N, tg_id * chunk);
    const uint c1    = min(N, c0 + chunk);

    if (take_ties == 0u || take_ties == my_ties) {
        const uint th_eff = (take_ties > 0u) ? thresh : (thresh + 1u);
        for (uint i = c0 + tid; i < c1; i += 256u) {
            if (uint(sc_in[i]) >= th_eff) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(i);
            }
        }
    } else {
        threadgroup uint sg_cnt[8];
        const uint lane = tid & 31u;
        const uint sg   = tid >> 5;
        for (uint base = c0; base < c1; base += 256u) {
            const uint idx = base + tid;
            const uint v   = (idx < c1) ? uint(sc_in[idx]) : 0u;
            if (idx < c1 && v > thresh) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(idx);
            }
            const uint is_eq = (idx < c1 && v == thresh) ? 1u : 0u;
            const uint lp    = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_cnt[sg] = lp + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint run = sh[3];
                for (uint s = 0u; s < 8u; ++s) {
                    const uint c = sg_cnt[s];
                    sg_cnt[s] = run;
                    run += c;
                }
                sh[3] = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_eq != 0u) {
                const uint rank = sg_cnt[sg] + lp;
                if (rank < take_ties) {
                    const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                    if (pos < K_val) out_row[pos] = int(idx);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// UP7-P10 Path B: Bijective Murmur Stream + Non-Atomic eq_bmp + Packed beq_bmp
//                 + 2-Pass Hierarchical pass3_merge (S_K > 256!) + Per-Query ovf_flag[M]
// ============================================================================
kernel void p5_verify_pathb_stream_bmp(
    const device bfloat16_t*          q            [[buffer(0)]],
    const device uchar*               keys         [[buffer(1)]],
    const device float*               w            [[buffer(2)]],
    const device int*                 vis_per_q    [[buffer(3)]],
    const device ushort*              tau_u16      [[buffer(4)]],
    const device ushort*              tau_blk_u16  [[buffer(5)]],
    const device uint32_t*            seq_offsets  [[buffer(6)]],
    const device uint32_t*            seq_lens     [[buffer(7)]],
    const device uint16_t*            active_slots [[buffer(8)]],
    device ushort*                    gt_k         [[buffer(9)]],  // [total_q, S_K, gt_cap]
    device int32_t*                   gt_i         [[buffer(10)]], // [total_q, S_K, gt_cap]
    device atomic_uint*               gt_cnt       [[buffer(11)]], // [S_K, total_q]
    device uint32_t*                  eq_bmp       [[buffer(12)]], // [total_q, n_tiles32] NON-ATOMIC!
    device ushort*                    bgt_k        [[buffer(13)]], // [total_q, S_K, bgt_cap]
    device int32_t*                   bgt_i        [[buffer(14)]], // [total_q, S_K, bgt_cap]
    device atomic_uint*               bgt_cnt      [[buffer(15)]], // [S_K, total_q]
    device atomic_uint*               beq_bmp      [[buffer(16)]], // [total_q, n_blk_words] packed!
    device atomic_uint*               ovf_flag     [[buffer(17)]], // [total_q] per-query overflow!
    constant P5VerifyPathBStreamParams& prm        [[buffer(18)]],
    constant BatchedV41StatePool*     sp           [[buffer(19)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint3 tgid   [[threadgroup_position_in_grid]]
) {
    const uint split_id = tgid.x;
    const uint b        = tgid.y;
    if (b >= prm.B || split_id >= prm.S_K || tid >= 128u) return;

    const bool has_ragged = ((prm.flags & 1u) != 0u);
    const uint seq_off    = has_ragged ? seq_offsets[b] : (b * (prm.total_q / max(1u, prm.B)));
    const uint R_b        = has_ragged ? seq_lens[b]    : (prm.total_q / max(1u, prm.B));
    const uint slot       = ((prm.flags & 2u) != 0u) ? uint(active_slots[b]) : b;

    int max_vis = 0;
    for (uint r = 0u; r < R_b; ++r) max_vis = max(max_vis, vis_per_q[seq_off + r]);
    if (!kPaged) max_vis = min(max_vis, int(prm.P_max));
    if (max_vis <= 0) return;

    const uint n_t32_total = min(prm.n_tiles32, uint((max_vis + 31) >> 5));
    const uint t32_start   = min(n_t32_total, prm.start_t32);
    const uint t32_rem     = n_t32_total - t32_start;
    if (t32_rem == 0u) return;
    const uint ct = max(1u, prm.chunk_tiles); // 1 when S_K > 64 -> gt_cap<chunk 91->361!
    const uint total_chunks = (t32_rem + ct - 1u) / ct;
    const uint n_grps = (total_chunks + prm.S_K - 1u) / prm.S_K;
    const device uchar* req_keys = (!kPaged)
        ? (keys + ulong(b) * ulong(prm.P_max) * ulong(kIdxRowBytes))
        : nullptr;

    threadgroup bfloat16_t k_bf[32][128]; // 8.000 KiB TGMem!

    for (uint grp = 0u; grp < n_grps; ++grp) {
        const uint cid = rt2_bijective_chunk_id(grp, split_id, prm.S_K, prm.seed);
        if (cid >= total_chunks) continue;
        const uint t_beg = t32_start + cid * ct;
        const uint t_end = min(n_t32_total, t_beg + ct);
        for (uint t32 = t_beg; t32 < t_end; ++t32) {
            const uint k_base = t32 << 5;
            const device uchar* tile_keys = p5_key_ptr(req_keys, sp, prm.kv_src_idx, slot, int(k_base));
            const int key_local = int(tid >> 2);
            const int q_chunk   = int(tid & 3);
            const int k_glob    = int(k_base) + key_local;
            if (k_glob < max_vis && tile_keys != nullptr) {
                const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
                const float sc = p5_e8m0(kp[64 + q_chunk]);
                const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + q_chunk * 16);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][q_chunk * 32 + g * 4]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][q_chunk * 32 + g * 4]) =
                        vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = sg; r < R_b; r += 4u) {
                const uint q_glob = seq_off + r;
                const int  vis_q  = vis_per_q[q_glob];
                const int  latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;
                const ushort tau = tau_u16[q_glob];
                const device bfloat16_t* q_row = q + ulong(q_glob) * ulong(kIdxHeads * kIdxHeadDim);
                const device float* w_row = w + ulong(q_glob) * ulong(kIdxHeads);
                float acc = 0.0f;
                const int k_idx = int(k_base) + int(lane);
                const bool valid_k = (k_idx < vis_q);
                if (valid_k) {
                    for (uint h = 0u; h < kIdxHeads; ++h) {
                        const device bfloat16_t* qh = q_row + ulong(h * kIdxHeadDim);
                        float dot = 0.0f;
                        for (uint d = 0u; d < kIdxHeadDim; ++d) {
                            dot += float(qh[d]) * float(k_bf[lane][d]);
                        }
                        acc += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(dot))) * w_row[h]));
                    }
                }
                const ushort k16 = valid_k ? bf16_ordered_exact(bfloat16_t(acc)) : 0x007Fu;
                const uint gt_bit = (valid_k && k16 > tau) ? (1u << (lane & 31u)) : 0u;
                const uint eq_bit = (valid_k && k16 == tau && k16 > 0x007Fu) ? (1u << (lane & 31u)) : 0u;
                const uint gt_word = simd_or(gt_bit);
                const uint eq_word = simd_or(eq_bit);
                // Plain non-atomic store: disjoint (q_glob, t32) ownership across ALL threadgroups!
                if (lane == 0u && eq_word != 0u) {
                    eq_bmp[ulong(q_glob) * ulong(prm.n_tiles32) + ulong(t32)] = eq_word;
                }
                if (gt_word != 0u) {
                    const uint n_gt = popcount(gt_word);
                    uint base = 0u;
                    if (lane == 0u) {
                        base = atomic_fetch_add_explicit(&gt_cnt[ulong(split_id) * ulong(prm.total_q) + ulong(q_glob)],
                                                         n_gt, memory_order_relaxed);
                        if (base + n_gt > prm.gt_cap) {
                            atomic_fetch_or_explicit(&ovf_flag[q_glob], 1u, memory_order_relaxed);
                        }
                    }
                    base = simd_broadcast_first(base);
                    if (gt_bit != 0u) {
                        const uint slot_g = base + popcount(gt_word & ((1u << (lane & 31u)) - 1u));
                        if (slot_g < prm.gt_cap) {
                            const ulong row_base = (ulong(q_glob) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.gt_cap);
                            gt_k[row_base + slot_g] = k16;
                            gt_i[row_base + slot_g] = k_idx;
                        }
                    }
                }
                if (kDoBlocks) {
                    const ushort tau_blk = tau_blk_u16[q_glob];
                    ushort bmax8 = k16;
                    bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 1u));
                    bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 2u));
                    bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 4u));
                    const bool blk_rep = ((lane & 7u) == 0u);
                    const int blk = k_idx >> 3;
                    const bool valid_b = blk_rep && (blk <= latest_blk);
                    if (valid_b && prm.force_latest != 0u && blk == latest_blk) {
                        bmax8 = 0xFF80u;
                    }
                    const uint bg_bit = (valid_b && bmax8 > tau_blk) ? (1u << (lane & 31u)) : 0u;
                    const uint be_bit = (valid_b && bmax8 == tau_blk && bmax8 > 0x007Fu) ? (1u << (lane & 31u)) : 0u;
                    const uint bg_word = simd_or(bg_bit);
                    if (bg_word != 0u) {
                        const uint n_bg = popcount(bg_word);
                        uint bbase = 0u;
                        if (lane == 0u) {
                            bbase = atomic_fetch_add_explicit(&bgt_cnt[ulong(split_id) * ulong(prm.total_q) + ulong(q_glob)],
                                                              n_bg, memory_order_relaxed);
                            if (bbase + n_bg > prm.bgt_cap) {
                                atomic_fetch_or_explicit(&ovf_flag[q_glob], 2u, memory_order_relaxed);
                            }
                        }
                        bbase = simd_broadcast_first(bbase);
                        if (bg_bit != 0u) {
                            const uint slot_bg = bbase + popcount(bg_word & ((1u << (lane & 31u)) - 1u));
                            if (slot_bg < prm.bgt_cap) {
                                const ulong brow_base = (ulong(q_glob) * ulong(prm.S_K) + ulong(split_id)) * ulong(prm.bgt_cap);
                                bgt_k[brow_base + slot_bg] = bmax8;
                                bgt_i[brow_base + slot_bg] = blk;
                            }
                        }
                    }
                    if (be_bit != 0u) {
                        const uint bw = uint(blk) >> 5;
                        const uint bb = uint(blk) & 31u;
                        if (bw < prm.n_blk_words) {
                            atomic_fetch_or_explicit(&beq_bmp[ulong(q_glob) * ulong(prm.n_blk_words) + ulong(bw)],
                                                     (1u << bb), memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Pass 3A: Hierarchical group reduction (G = ceil(S_K / 256), <= 256 splits/group, 13.03 KiB TGMem!)
kernel void p5_pass3_hier_merge_3a(
    const device ushort*       gt_ring_k [[buffer(0)]],
    const device int32_t*      gt_ring_i [[buffer(1)]],
    const device uint*         gt_cnt    [[buffer(2)]],
    device ushort*             grp_out_k [[buffer(3)]], // [S, G_groups, K_val]
    device int32_t*            grp_out_i [[buffer(4)]], // [S, G_groups, K_val]
    device uint*               grp_cnt   [[buffer(5)]], // [S, G_groups]
    constant P5HierPass3Params& prm      [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint g    = tgid.x;
    const uint q_id = tgid.y;
    if (g >= prm.G_groups || q_id >= prm.S || prm.K_val == 0u || prm.K_val > 2048u) return;

    const uint s0    = g * 256u;
    const uint s_len = min(256u, (prm.S_K > s0) ? (prm.S_K - s0) : 0u);
    if (s_len == 0u) {
        if (tid == 0u) grp_cnt[ulong(q_id) * ulong(prm.G_groups) + ulong(g)] = 0u;
        return;
    }

    threadgroup uint        sp_g[256];
    threadgroup atomic_uint hist[256];
    threadgroup uint        sh[6];
    threadgroup int         out_tg[2048];
    threadgroup ushort      out_tk[2048];

    if (tid < s_len) {
        sp_g[tid] = min(prm.gt_cap, gt_cnt[ulong(s0 + tid) * ulong(prm.S) + ulong(q_id)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < s_len; ++s) acc += sp_g[s];
        sh[4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = sh[4];
    const uint take_k   = min(total_gt, prm.K_val);
    const ulong gt_qbase = ulong(q_id) * ulong(prm.S_K) * ulong(prm.gt_cap);
    const ulong out_base = (ulong(q_id) * ulong(prm.G_groups) + ulong(g)) * ulong(prm.K_val);

    if (tid == 0u) grp_cnt[ulong(q_id) * ulong(prm.G_groups) + ulong(g)] = take_k;
    if (total_gt == 0u) return;

    if (total_gt <= prm.K_val) {
        if (tid == 0u) sh[5] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < s_len; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint p = atomic_fetch_add_explicit(
                    reinterpret_cast<threadgroup atomic_uint*>(&sh[5]), 1u, memory_order_relaxed);
                if (p < take_k) { grp_out_k[out_base + p] = rk[i]; grp_out_i[out_base + p] = ri[i]; }
            }
        }
        return;
    }

    // Hi-8 / Lo-8 threshold radix select over group's <= 256 splits
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < s_len; ++s) {
        const uint n = sp_g[s];
        const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
        for (uint i = tid; i < n; i += 256u) {
            atomic_fetch_add_explicit(&hist[uint(rk[i]) >> 8], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= prm.K_val) { t_hi = uint(b); break; }
            acc += c;
        }
        sh[0] = t_hi; sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];
    const uint rem_hi = prm.K_val - sh[1];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < s_len; ++s) {
        const uint n = sp_g[s];
        const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
        for (uint i = tid; i < n; i += 256u) {
            const uint v = uint(rk[i]);
            if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, t_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= rem_hi) { t_lo = uint(b); break; }
            acc += c;
        }
        sh[2] = (hi_bin << 8) | t_lo;
        sh[3] = sh[1] + acc;
        atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh   = sh[2];
    const uint max_ties = prm.K_val - sh[3];

    // Emit strictly-greater entries (> thresh) in parallel
    for (uint s = 0u; s < s_len; ++s) {
        const uint n = sp_g[s];
        const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
        const device int*    ri = gt_ring_i + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
        for (uint i = tid; i < n; i += 256u) {
            const uint v = uint(rk[i]);
            if (v > thresh) {
                const uint p = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                if (p < prm.K_val) { out_tk[p] = ushort(v); out_tg[p] = ri[i]; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sh[4] = min(prm.K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = sh[4];

    // Deterministic 4-pass 8-bit MSB->LSB radix cutoff over ALL (v == thresh) ties:
    // ZERO atomic-arrival truncation even when >512 ties exist!
    if (max_ties > 0u && cur < prm.K_val) {
        uint prefix_mask = 0u;
        uint prefix_val  = 0u;
        uint rem_ties    = min(max_ties, prm.K_val - cur);
        for (int pass = 3; pass >= 0; --pass) {
            const uint shift = uint(pass * 8) & 31u;
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < s_len; ++s) {
                const uint n = sp_g[s];
                const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
                const device int*    ri = gt_ring_i + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
                for (uint i = tid; i < n; i += 256u) {
                    if (uint(rk[i]) == thresh && ri[i] >= 0) {
                        const uint ui = uint(ri[i]);
                        if ((ui & prefix_mask) == prefix_val) {
                            atomic_fetch_add_explicit(&hist[(ui >> (shift & 31u)) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint pick_bin = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem_ties) { pick_bin = b; break; }
                    acc += c;
                }
                sh[0] = pick_bin;
                sh[1] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val |= (sh[0] << (shift & 31u));
            prefix_mask |= (0xFFu << (shift & 31u));
            rem_ties -= sh[1];
        }
        const uint idx_cut = prefix_val;
        if (tid == 0u) {
            atomic_store_explicit(&hist[0], cur, memory_order_relaxed);
            atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < s_len; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s0 + s) * ulong(prm.gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                if (uint(rk[i]) == thresh && ri[i] >= 0) {
                    const uint ui = uint(ri[i]);
                    if (ui < idx_cut) {
                        const uint p = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (p < prm.K_val) { out_tk[p] = ushort(thresh); out_tg[p] = int(ui); }
                    } else if (ui == idx_cut && rem_ties > 0u) {
                        const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                        if (tp < rem_ties) {
                            const uint p = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                            if (p < prm.K_val) { out_tk[p] = ushort(thresh); out_tg[p] = int(ui); }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = min(prm.K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
    }
    if (tid == 0u) {
        grp_cnt[ulong(q_id) * ulong(prm.G_groups) + ulong(g)] = cur;
        sh[4] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // FIXABLE-04: Read threadgroup sh[4] instead of device grp_cnt across mem_threadgroup barrier!
    const uint final_n = sh[4];
    for (uint i = tid; i < final_n; i += 256u) {
        grp_out_k[out_base + i] = out_tk[i];
        grp_out_i[out_base + i] = out_tg[i];
    }
}

// Pass 3B: Parallel 256-thread Hi-8/Lo-8 radix threshold select + deterministic 4-pass
// 8-bit MSB->LSB index tie cutoff + ascending eq_bmp/beq_bmp fill + parallel bitonic sort!
// (ZERO O(K^2 * G * K) single-thread loop / GPU watchdog hang risk!)
kernel void p5_pass3_hier_merge_3b(
    const device ushort*       grp_in_k  [[buffer(0)]], // [S, G_groups, K_val]
    const device int32_t*      grp_in_i  [[buffer(1)]], // [S, G_groups, K_val]
    const device uint*         grp_cnt   [[buffer(2)]], // [S, G_groups]
    const device uint32_t*     eq_bmp    [[buffer(3)]], // [S, n_bmp_words]
    const device int*          vis_per_q [[buffer(4)]], // [S]
    device int32_t*            out_idx   [[buffer(5)]], // [S, K_val]
    constant P5HierPass3Params& prm      [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint q_id = tgid.x;
    if (q_id >= prm.S || prm.K_val == 0u || prm.K_val > 2048u) return;

    const int vis_q = max(0, vis_per_q[q_id]);
    const int latest_blk = (prm.is_block != 0u && prm.force_latest != 0u && vis_q > 0)
        ? ((vis_q - 1) >> 3) : -1;
    const uint G = prm.G_groups;

    threadgroup atomic_uint hist[256];
    threadgroup uint        sh[6];
    threadgroup int         out_tg[2048];
    threadgroup uint        n_sel_tg[1];

    for (uint i = tid; i < 2048u; i += 256u) {
        out_tg[i] = 0x7FFFFFFF;
    }
    if (tid == 0u) {
        uint tot = 0u;
        for (uint g = 0u; g < G; ++g) {
            tot += min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
        }
        sh[4] = tot;
        uint init_cur = 0u;
        if (latest_blk >= 0) {
            out_tg[0] = latest_blk;
            init_cur = 1u;
        }
        sh[5] = init_cur;
        atomic_store_explicit(&hist[0], init_cur, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_rem = (prm.K_val > sh[5]) ? (prm.K_val - sh[5]) : 0u;
    const uint total_cand = sh[4];
    uint cur = sh[5];

    if (total_cand > 0u && k_rem > 0u) {
        if (total_cand <= k_rem) {
            for (uint g = 0u; g < G; ++g) {
                const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                for (uint p = tid; p < gn; p += 256u) {
                    const int32_t ci = grp_in_i[gb + p];
                    if (ci >= 0 && ci != latest_blk) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < prm.K_val) out_tg[pos] = ci;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cur = min(prm.K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
        } else {
            // Hi-8 histogram (256-thread parallel)
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = 0u; g < G; ++g) {
                const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                for (uint p = tid; p < gn; p += 256u) {
                    const int32_t ci = grp_in_i[gb + p];
                    if (ci >= 0 && ci != latest_blk) {
                        atomic_fetch_add_explicit(&hist[uint(grp_in_k[gb + p]) >> 8], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t_hi = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= k_rem) { t_hi = uint(b); break; }
                    acc += c;
                }
                sh[0] = t_hi; sh[1] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi_bin = sh[0];
            const uint rem_hi = (k_rem > sh[1]) ? (k_rem - sh[1]) : 0u;

            // Lo-8 histogram (256-thread parallel)
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = 0u; g < G; ++g) {
                const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                for (uint p = tid; p < gn; p += 256u) {
                    const int32_t ci = grp_in_i[gb + p];
                    const uint v = uint(grp_in_k[gb + p]);
                    if (ci >= 0 && ci != latest_blk && (v >> 8) == hi_bin) {
                        atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t_lo = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem_hi) { t_lo = uint(b); break; }
                    acc += c;
                }
                sh[2] = (hi_bin << 8) | t_lo;
                sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], cur, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint thresh   = sh[2];
            const uint max_ties = (k_rem > sh[3]) ? (k_rem - sh[3]) : 0u;

            // Emit strictly-greater entries (v > thresh)
            for (uint g = 0u; g < G; ++g) {
                const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                for (uint p = tid; p < gn; p += 256u) {
                    const int32_t ci = grp_in_i[gb + p];
                    if (ci >= 0 && ci != latest_blk && uint(grp_in_k[gb + p]) > thresh) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < prm.K_val) out_tg[pos] = ci;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) sh[4] = min(prm.K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cur = sh[4];

            // Deterministic 4-pass 8-bit MSB->LSB radix cutoff over (v == thresh) ties
            if (max_ties > 0u && cur < prm.K_val) {
                uint prefix_mask = 0u;
                uint prefix_val  = 0u;
                uint rem_ties    = min(max_ties, prm.K_val - cur);
                for (int pass = 3; pass >= 0; --pass) {
                    const uint shift = uint(pass * 8) & 31u;
                    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint g = 0u; g < G; ++g) {
                        const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                        const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                        for (uint p = tid; p < gn; p += 256u) {
                            const int32_t ci = grp_in_i[gb + p];
                            if (ci >= 0 && ci != latest_blk && uint(grp_in_k[gb + p]) == thresh) {
                                const uint ui = uint(ci);
                                if ((ui & prefix_mask) == prefix_val) {
                                    atomic_fetch_add_explicit(&hist[(ui >> (shift & 31u)) & 255u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u, pick_bin = 255u;
                        for (uint b = 0u; b < 256u; ++b) {
                            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                            if (acc + c >= rem_ties) { pick_bin = b; break; }
                            acc += c;
                        }
                        sh[0] = pick_bin;
                        sh[1] = acc;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix_val |= (sh[0] << (shift & 31u));
                    prefix_mask |= (0xFFu << (shift & 31u));
                    rem_ties -= sh[1];
                }
                const uint idx_cut = prefix_val;
                if (tid == 0u) {
                    atomic_store_explicit(&hist[0], cur, memory_order_relaxed);
                    atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint g = 0u; g < G; ++g) {
                    const uint gn = min(prm.K_val, grp_cnt[ulong(q_id) * ulong(G) + ulong(g)]);
                    const ulong gb = (ulong(q_id) * ulong(G) + ulong(g)) * ulong(prm.K_val);
                    for (uint p = tid; p < gn; p += 256u) {
                        const int32_t ci = grp_in_i[gb + p];
                        if (ci >= 0 && ci != latest_blk && uint(grp_in_k[gb + p]) == thresh) {
                            const uint ui = uint(ci);
                            if (ui < idx_cut) {
                                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                                if (pos < prm.K_val) out_tg[pos] = int(ui);
                            } else if (ui == idx_cut && rem_ties > 0u) {
                                const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                                if (tp < rem_ties) {
                                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                                    if (pos < prm.K_val) out_tg[pos] = int(ui);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cur = min(prm.K_val, atomic_load_explicit(&hist[0], memory_order_relaxed));
            }
        }
    }

    // Fill remaining slots strictly ascending from non-atomic eq_bmp / packed beq_bmp!
    if (cur < prm.K_val && tid == 0u) {
        const device uint32_t* bmp_row = eq_bmp + ulong(q_id) * ulong(prm.n_bmp_words);
        for (uint w = 0u; w < prm.n_bmp_words && cur < prm.K_val; ++w) {
            uint32_t bits = bmp_row[w];
            while (bits != 0u && cur < prm.K_val) {
                const uint bi = uint(ctz(bits));
                const int32_t idx = int32_t(w * 32u + bi);
                bits &= (bits - 1u);
                if (idx != latest_blk) {
                    out_tg[cur++] = idx;
                }
            }
        }
        n_sel_tg[0] = cur;
    } else if (tid == 0u) {
        n_sel_tg[0] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread bitonic sort ascending over 2048 ints (11 stages, ~1 us on M5 Ultra!)
    for (uint k_step = 2u; k_step <= 2048u; k_step <<= 1) {
        for (uint j_step = k_step >> 1; j_step > 0u; j_step >>= 1) {
            for (uint pair_id = tid; pair_id < 1024u; pair_id += 256u) {
                const uint lo_mask = j_step - 1u;
                const uint i = ((pair_id & ~lo_mask) << 1) | (pair_id & lo_mask);
                const uint ixj = i ^ j_step;
                const int a = out_tg[i];
                const int b = out_tg[ixj];
                const bool asc = ((i & k_step) == 0u);
                if ((asc && a > b) || (!asc && a < b)) {
                    out_tg[i] = b;
                    out_tg[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Emit leading -1 pad followed by chronological ascending indices
    const uint n_sel = n_sel_tg[0];
    const uint pad = (prm.K_val > n_sel) ? (prm.K_val - n_sel) : 0u;
    device int32_t* dst = out_idx + ulong(q_id) * ulong(prm.K_val);
    for (uint i = tid; i < pad; i += 256u) dst[i] = -1;
    for (uint i = tid; i < n_sel; i += 256u) dst[pad + i] = out_tg[i];
}

// ============================================================================
// UP7-P10 Wave 3 (W0-P10-PREFIX Gated): Two-Region K-outer Prefix-Grouped Verify P5
//   - k_bf[32][128] = 8.000 KiB TGMem, 1x FP4->BF16 dequant across ALL M_grp queries!
//   - P_shared % 128 == 0, same-tenant phys_page_id equality, vis_b >= P_shared!
//   - Shares gt_ring + non-atomic eq_bmp + packed beq_bmp (54-84 MiB <= 107.06 MiB live ring)!
//   - Zero R16 violations (routes all paged loads through p5_key_ptr w/ leader_slot!).
// ============================================================================
kernel void p5_verify_prefix_grouped_kouter_headtiled_k32(
    const device bfloat16_t*             q_grp     [[buffer(0)]],
    const device uchar*                  k_shared  [[buffer(1)]],
    const device float*                  w_grp     [[buffer(2)]],
    const device int*                    vis_per_q [[buffer(3)]],
    const device ushort*                 tau_u16   [[buffer(4)]],
    const device ushort*                 tau_blk   [[buffer(5)]],
    device ushort*                       gt_k      [[buffer(6)]],  // [M_grp, gt_cap]
    device int32_t*                      gt_i      [[buffer(7)]],  // [M_grp, gt_cap]
    device atomic_uint*                  gt_cnt    [[buffer(8)]],  // [M_grp]
    device uint32_t*                     eq_bmp    [[buffer(9)]],  // [M_grp, n_tiles32] NON-ATOMIC!
    device ushort*                       bgt_k     [[buffer(10)]], // [M_grp, bgt_cap]
    device int32_t*                      bgt_i     [[buffer(11)]], // [M_grp, bgt_cap]
    device atomic_uint*                  bgt_cnt   [[buffer(12)]], // [M_grp]
    device atomic_uint*                  beq_bmp   [[buffer(13)]], // [M_grp, n_blk_words]
    device atomic_uint*                  ovf_flag  [[buffer(14)]], // [M_grp]
    constant P5VerifyPrefixGroupedParams& P        [[buffer(15)]],
    constant BatchedV41StatePool*        sp        [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.S_K_sh || tid >= 128u || P.max_batch == 0u || (P.P_shared & 127u) != 0u) return;
    const uint n_t32_sh = P.P_shared >> 5;
    threadgroup bfloat16_t k_bf[32][128]; // exact 8.000 KiB TGMem!

    for (uint t32 = tgid; t32 < n_t32_sh; t32 += P.S_K_sh) {
        const uint k_base = t32 << 5;
        const device uchar* tile_keys = p5_key_ptr(k_shared, sp, P.kv_src_idx, P.leader_slot, int(k_base));
        const int key_local = int(tid >> 2);
        const int q_chunk   = int(tid & 3);
        if (tile_keys != nullptr) {
            const device uchar* kp = tile_keys + ulong(key_local) * ulong(kIdxRowBytes);
            const float sc = p5_e8m0(kp[64 + q_chunk]);
            const device ushort* p2 = reinterpret_cast<const device ushort*>(kp + q_chunk * 16);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][q_chunk * 32 + g * 4]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][q_chunk * 32 + g * 4]) =
                    vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 0% SG tail imbalance when M_grp % 4 == 0!
        for (uint q = sg; q < P.M_grp; q += 4u) {
            const int vis_q = vis_per_q[q];
            if (vis_q < int(P.P_shared)) continue; // vis_lim checked before grouping!
            const int latest_blk = (vis_q > 0) ? ((vis_q - 1) >> 3) : -1;
            const ushort tau = tau_u16[q];
            const device bfloat16_t* q_row = q_grp + ulong(q) * ulong(kIdxHeads * kIdxHeadDim);
            const device float* w_row = w_grp + ulong(q) * ulong(kIdxHeads);
            float acc = 0.0f;
            for (uint h = 0u; h < kIdxHeads; ++h) {
                const device bfloat16_t* qh = q_row + ulong(h * kIdxHeadDim);
                float dot = 0.0f;
                for (uint d = 0u; d < kIdxHeadDim; ++d) {
                    dot += float(qh[d]) * float(k_bf[lane][d]);
                }
                acc += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(dot))) * w_row[h]));
            }
            const ushort k16 = bf16_ordered_exact(bfloat16_t(acc));
            const uint eq_bit = (k16 == tau && k16 > 0x007Fu) ? (1u << (lane & 31u)) : 0u;
            const uint gt_bit = (k16 > tau) ? (1u << (lane & 31u)) : 0u;
            const uint eq_word = simd_or(eq_bit);
            const uint gt_word = simd_or(gt_bit);
            if (lane == 0u && eq_word != 0u) {
                eq_bmp[ulong(q) * ulong(P.n_tiles32) + ulong(t32)] = eq_word;
            }
            if (gt_word != 0u) {
                const uint n_gt = popcount(gt_word);
                uint base = 0u;
                if (lane == 0u) {
                    base = atomic_fetch_add_explicit(&gt_cnt[q], n_gt, memory_order_relaxed);
                    if (base + n_gt > P.gt_cap) {
                        atomic_fetch_or_explicit(&ovf_flag[q], 1u, memory_order_relaxed);
                    }
                }
                base = simd_broadcast_first(base);
                if (gt_bit != 0u) {
                    const uint slot_g = base + popcount(gt_word & ((1u << (lane & 31u)) - 1u));
                    if (slot_g < P.gt_cap) {
                        // FIXABLE-02: Unified layout w/ Path B ([total_q, pathb_sk, gt_cap] at split_id=0)
                        const uint sk_stride = (P.pathb_sk > 0u) ? P.pathb_sk : 1u;
                        const ulong row_base = ulong(q) * ulong(sk_stride) * ulong(P.gt_cap);
                        gt_k[row_base + slot_g] = k16;
                        gt_i[row_base + slot_g] = int32_t(k_base + lane);
                    }
                }
            }
            if (kDoBlocks) {
                const ushort tb = tau_blk[q];
                ushort bmax8 = k16;
                bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 1u));
                bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 2u));
                bmax8 = max(bmax8, simd_shuffle_xor(bmax8, 4u));
                const bool blk_rep = ((lane & 7u) == 0u);
                const int blk = int(k_base + lane) >> 3;
                if (blk_rep && P.force_latest != 0u && blk == latest_blk) {
                    bmax8 = 0xFF80u;
                }
                const uint bg_bit = (blk_rep && bmax8 > tb) ? (1u << (lane & 31u)) : 0u;
                const uint be_bit = (blk_rep && bmax8 == tb && bmax8 > 0x007Fu) ? (1u << (lane & 31u)) : 0u;
                const uint bg_word = simd_or(bg_bit);
                if (bg_word != 0u) {
                    const uint n_bg = popcount(bg_word);
                    uint bbase = 0u;
                    if (lane == 0u) {
                        bbase = atomic_fetch_add_explicit(&bgt_cnt[q], n_bg, memory_order_relaxed);
                        if (bbase + n_bg > P.bgt_cap) {
                            atomic_fetch_or_explicit(&ovf_flag[q], 2u, memory_order_relaxed);
                        }
                    }
                    bbase = simd_broadcast_first(bbase);
                    if (bg_bit != 0u) {
                        const uint slot_bg = bbase + popcount(bg_word & ((1u << (lane & 31u)) - 1u));
                        if (slot_bg < P.bgt_cap) {
                            // FIXABLE-02: Unified layout w/ Path B ([total_q, pathb_sk, bgt_cap] at split_id=0)
                            const uint sk_stride = (P.pathb_sk > 0u) ? P.pathb_sk : 1u;
                            const ulong brow_base = ulong(q) * ulong(sk_stride) * ulong(P.bgt_cap);
                            bgt_k[brow_base + slot_bg] = bmax8;
                            bgt_i[brow_base + slot_bg] = blk;
                        }
                    }
                }
                if (be_bit != 0u) {
                    const uint bw = uint(blk) >> 5;
                    const uint bb = uint(blk) & 31u;
                    if (bw < P.n_blk_words) {
                        atomic_fetch_or_explicit(&beq_bmp[ulong(q) * ulong(P.n_blk_words) + ulong(bw)],
                                                 (1u << bb), memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
