// SPDX-License-Identifier: MIT
// Pillar 7: Metal 4.1 Dispatch & Residency Engine for Unified SplitZip-12b Head/Embed & ECF4 Engram
// Canonical ABI: ../include/v41_metal41_abi.h (zero hand-mirrored structs).

#pragma once

#include "../include/v41_metal41_abi.h"
#include "ecf4_engram_pack.h"
#include "engram_designb_pack.h"
#include "splitzip12_pack.h"
#include "tb3_engram_codecs.h"

#include <cstdint>
#include <mutex>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace omlx::v41::codecs {

// Host-side uniform parameter structs matching shaders/p7_head_embed_engram.metal exactly.
inline constexpr uint32_t kP7FlagGuardM           = (1u << 0); // dynamic dextents(P.N, P.B) / row < P.B guard
inline constexpr uint32_t kP7FlagEmitSparseTopK   = (1u << 1);
inline constexpr uint32_t kP7FlagEmitBitmaskApply = (1u << 2);
inline constexpr uint32_t kP7FlagSkipSumExp       = (1u << 3);
inline constexpr uint32_t kP7FlagEmitInvalidTok   = (1u << 4);
inline constexpr uint32_t kP7FlagUse128x32EscIdx  = (1u << 5);

struct alignas(16) P7HeadParamsHost {
    uint32_t B;
    uint32_t B_pad;
    uint32_t N;
    uint32_t K;
    uint32_t exp_base;
    uint32_t n_blocks;
    uint32_t flags;   // offset 24 (was _pad1): kP7Flag*
    uint32_t top_k;   // offset 28 (was _pad2): 0 = full logits, 1..256 = fused sparse top-K
};
static_assert(sizeof(P7HeadParamsHost) == 32, "P7HeadParamsHost must be 32 B");
static_assert(offsetof(P7HeadParamsHost, flags) == 24, "P7HeadParamsHost::flags offset 24");
static_assert(offsetof(P7HeadParamsHost, top_k) == 28, "P7HeadParamsHost::top_k offset 28");

// Selects canonical B_pad matching fail-closed single-weight-pass SZ12 PSOs:
//   1..16 -> B, 17..32 -> 32, 33..64 -> 64, 65..96 -> 96, 97..128 -> 128,
//   129..160 -> 160, 161..192 -> 192, 193..256 -> 256, >256 -> align_up(B, 128).
inline uint32_t select_sz12_dram_b_pad(uint32_t B) {
    if (B <= 16u)  return B;
    if (B <= 32u)  return 32u;
    if (B <= 64u)  return 64u;
    if (B <= 96u)  return 96u;
    if (B <= 128u) return 128u;
    if (B <= 160u) return 160u;
    if (B <= 192u) return 192u;
    if (B <= 256u) return 256u;
    return ((B + 127u) / 128u) * 128u;
}

// UP1-P03 (RT2-D5 RT1-D5-15): eliminate 3x (65..96), 5x (129..160), 7x (193..224)
// lm_head weight reads across all 256/256 batch sizes (1x read on every B in 1..256!).
inline constexpr uint32_t pad_lm_head_b(uint32_t b) noexcept {
    if (b <= 16u) return b;
    if (b <= 32u) return 32u;
    return (b + 63u) & ~63u;
}

struct alignas(16) P7T0ShortlistParamsHost {
    uint32_t M;
    uint32_t M_pad;
    uint32_t N;
    uint32_t K;
    uint32_t exp_base;
    uint32_t n_blocks;
    uint32_t K_cand;
    float    tau;
};
static_assert(sizeof(P7T0ShortlistParamsHost) == 32, "P7T0ShortlistParamsHost must be 32 B");

struct alignas(16) P7EmbedParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t exp_base;
};
static_assert(sizeof(P7EmbedParamsHost) == 16, "P7EmbedParamsHost must be 16 B");

struct alignas(16) P7EngramHashParamsHost {
    uint32_t B_or_M;
    uint32_t vocab_size;
    uint32_t pad_id;
    uint32_t has_image_mask;
    uint32_t update_history;
    uint32_t table_rows;
    uint32_t max_slots; // NP-10 runtime max_slots (0 => kMaxBatch)
    uint32_t _pad1;
};
static_assert(sizeof(P7EngramHashParamsHost) == 32, "P7EngramHashParamsHost must be 32 B");

struct alignas(16) P7Tans2sParamsHost {
    uint32_t n_total_rows;
    uint32_t esc_sym;
    uint32_t _p0;
    uint32_t _p1;
};
static_assert(sizeof(P7Tans2sParamsHost) == 16, "P7Tans2sParamsHost must be 16 B");

struct alignas(16) P7Tans2sMultiSlabDescHost {
    uint64_t sign_slabs[7];
    uint64_t stream_slabs[7];
    uint64_t sb128_slabs[7];
    uint64_t u16_slabs[7];
    uint32_t row_bounds[8];
    uint32_t n_total_rows;
    uint32_t num_slabs;
    uint32_t esc_sym;
    uint32_t _p0;
};
static_assert(sizeof(P7Tans2sMultiSlabDescHost) == 272, "P7Tans2sMultiSlabDescHost must be 272 B");

struct alignas(16) P7Huff8EmbedParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t _p0;
    uint32_t _p1;
};
static_assert(sizeof(P7Huff8EmbedParamsHost) == 16, "P7Huff8EmbedParamsHost must be 16 B");

struct alignas(16) P7Fp6NzParamsHost {
    uint32_t n_total_rows;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};
static_assert(sizeof(P7Fp6NzParamsHost) == 16, "P7Fp6NzParamsHost must be 16 B");

struct alignas(16) P7Fp6NzMultiSlabDescHost {
    uint64_t pk6_slabs[7];
    uint64_t sc2b_slabs[7];
    uint32_t row_bounds[8];
    uint32_t n_total_rows;
    uint32_t num_slabs;
    uint32_t _p0;
    uint32_t _p1;
};
static_assert(sizeof(P7Fp6NzMultiSlabDescHost) == 160, "P7Fp6NzMultiSlabDescHost must be 160 B");

struct alignas(16) P7EngramGatherParamsHost {
    uint32_t n_total_rows;
    uint32_t table_idx;
    uint32_t scale_lo;
    uint32_t scale_hi;
};
static_assert(sizeof(P7EngramGatherParamsHost) == 16, "P7EngramGatherParamsHost must be 16 B");

struct alignas(16) P7Ecf4MultiSlabDescHost {
    uint64_t sm4_slabs[7];
    uint64_t huff_slabs[7];
    uint64_t sb64_slabs[7];
    uint64_t u15_slabs[7];
    uint64_t scales_1bit_slabs[7];
    uint32_t row_bounds[8];
    uint32_t n_total_rows;
    uint32_t num_slabs;
    uint32_t scale_lo;
    uint32_t scale_hi;
};
static_assert(sizeof(P7Ecf4MultiSlabDescHost) == 328 || sizeof(P7Ecf4MultiSlabDescHost) == 336,
              "P7Ecf4MultiSlabDescHost size check");

struct alignas(16) P7DesignBMultiSlabDescHost {
    uint64_t blocks_slabs[7];
    uint64_t ovf_offsets_buf;
    uint64_t ovf_pool_buf;
    uint64_t lut_buf;
    uint32_t row_bounds[8];
    uint32_t n_total_rows;
    uint32_t num_slabs;
    uint32_t k_rows;
    uint32_t mulhi_magic;
};
static_assert(sizeof(P7DesignBMultiSlabDescHost) == 128, "P7DesignBMultiSlabDescHost must be 128 B");

struct alignas(16) P7EngramGateParamsHost {
    uint32_t M;
    uint32_t hc_mult;
    uint32_t dim;
    uint32_t has_image_mask;
    float eps;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(P7EngramGateParamsHost) == 32, "P7EngramGateParamsHost must be 32 B");

// Selects Pillar 7 lm_head execution regime:
//   skip_lm_head == true -> kLmHeadSkip
//   int8_mode != 0       -> kLmHeadInt8Gemv (B<=16) / kLmHeadInt8Nax (B>=17)
//   int8_mode == 0       -> kLmHeadSplitZip12Gemv (B<=16) / kLmHeadSplitZip12NaxTile (B>=17)
inline V41LmHeadMode select_lm_head_mode(
    uint32_t batch_size,
    bool skip_lm_head,
    uint32_t int8_mode = kLmHeadInt8Off) {
    if (skip_lm_head || batch_size == 0u) {
        return kLmHeadSkip;
    }
    if (int8_mode != kLmHeadInt8Off) {
        return (batch_size <= 16u) ? kLmHeadInt8Gemv : kLmHeadInt8Nax;
    }
    return (batch_size <= 16u) ? kLmHeadSplitZip12Gemv : kLmHeadSplitZip12NaxTile;
}

// Canonical default Engram mode per PREFERENCES_LOCKED_v12/v13 & BASELINE_LOCKED_option3b §2:
// RAM ECF4 (`kEngramEcf4BitPackRam`) by default, with explicit SSD opt-out (`kEngramHybridSsd`)
// and automatic Un-map-Before-Grow SSD spill when KV pressure crosses the threshold.
inline V41EngramMode default_engram_mode() {
    return kEngramEcf4BitPackRam;
}

// Native C++20 `pread` + `F_NOCACHE` disk-streamed Engram reader for unpacked `.safetensors`
// tables (default v4 posture: stream Engram/ngram from disk with zero unified-memory cache
// bloat, promoting ECF4_BitPack into RAM only if E2E profiling proves >0.5 ms B=1 or >2.0 ms M=2048).
class DiskStreamEngramReader {
public:
    DiskStreamEngramReader() = default;
    ~DiskStreamEngramReader();

    DiskStreamEngramReader(const DiskStreamEngramReader&) = delete;
    DiskStreamEngramReader& operator=(const DiskStreamEngramReader&) = delete;
    DiskStreamEngramReader(DiskStreamEngramReader&&) = delete;
    DiskStreamEngramReader& operator=(DiskStreamEngramReader&&) = delete;

    // Opens a `.safetensors` shard with O_RDONLY + F_NOCACHE=1 and parses `weight_key`
    // (`[num_rows, 256]` F8_E4M3) & `scale_key` (`[num_rows, 8]` F8_E8M0).
    bool open(
        const std::string& safetensors_path,
        const std::string& weight_key,
        const std::string& scale_key,
        std::string* err_out = nullptr);

    void close();
    bool is_open() const noexcept { return fd_ >= 0; }
    uint64_t num_rows() const noexcept { return num_rows_; }
    uint32_t row_dim() const noexcept { return row_dim_; }
    const std::string& path() const noexcept { return path_; }

    // UP3-P2 (RT2-D4-17): Decoupled `w_page = row >> 6` + `s_page = row >> 11` F_NOCACHE pread
    // (NEVER coupled kMaxGapRows=2,048!) with persistent 16T NEON pool, exact E8M0 sc==0 -> 0x00400000u,
    // and reusable 48 MiB aligned staging buffer.
    static constexpr uint32_t kWeightRowsPer16KPageShift = 6u;   // 64 x 256 B = 16 KiB
    static constexpr uint32_t kScaleRowsPer16KPageShift  = 11u;  // 2048 x 8 B = 16 KiB
    static constexpr uint32_t kPersistentPoolThreads     = 16u;
    static constexpr size_t   kReusableStageBytes        = 48ULL << 20; // 48 MiB reusable staging buffer
    static constexpr size_t   kWorkerScratchBytes        = 256ULL << 10; // 16 x 16 KiB pages per persistent worker
    bool gather_rows_bf16(
        const uint32_t* row_ids,
        uint32_t n_rows,
        uint16_t* out_bf16,
        double* elapsed_ms_out = nullptr,
        std::string* err_out = nullptr) const;

    // NP-7: Async 2-deep double-buffered SSD Engram prefetch (`engram_ssd_offload=True`).
    static constexpr uint32_t kAsyncPrefetchSlots = 2u;

    bool submit_async_prefetch(
        uint32_t slot_idx,
        const uint32_t* row_ids,
        uint32_t n_rows,
        std::string* err_out = nullptr);

    bool wait_async_prefetch_into(
        uint32_t slot_idx,
        uint16_t* out_bf16,
        uint32_t expected_rows,
        double* elapsed_ms_out = nullptr,
        std::string* err_out = nullptr);

    bool has_async_prefetch(uint32_t slot_idx) const noexcept;
    void cancel_all_async_prefetches();
    void cancel_async_prefetch(uint32_t slot_idx);

    // Optional RAM-pinned scale table cache (reduces SSD I/O by 44%: 2.655 -> 1.488 GiB/table).
    bool pin_scales_in_ram(std::string* err_out = nullptr);
    bool has_pinned_scales() const noexcept { return !pinned_scales_.empty(); }

private:
    struct AsyncPrefetchState;
    void ensure_pool_and_stage() const;
    void shutdown_pool() const;
    int fd_ = -1;
    std::string path_;
    uint64_t file_size_ = 0;
    uint64_t data_base_ = 0;
    uint64_t weight_offset_ = 0;
    uint64_t scale_offset_ = 0;
    uint64_t num_rows_ = 0;
    uint32_t row_dim_ = 256u;
    uint32_t scale_cols_ = 8u;
    mutable std::mutex async_state_mu_;
    AsyncPrefetchState* async_state_ = nullptr;
    std::vector<uint8_t> pinned_scales_;
    mutable std::mutex gather_mu_;
    mutable void* stage_buf_ = nullptr;
    mutable size_t stage_cap_ = 0u;
    mutable void* worker_scratch_buf_ = nullptr;
    mutable struct EngramWorkerPool* pool_ = nullptr;
};

#ifdef __OBJC__

struct P7HeadInt8Psos {
    id<MTLComputePipelineState> gemv_b1 = nil;
    id<MTLComputePipelineState> gemv_b2 = nil;
    id<MTLComputePipelineState> gemv_b3 = nil;
    id<MTLComputePipelineState> gemv_b4 = nil;
    id<MTLComputePipelineState> gemv_b5 = nil;
    id<MTLComputePipelineState> gemv_b6 = nil;
    id<MTLComputePipelineState> gemv_b8 = nil;
    id<MTLComputePipelineState> gemv_b16 = nil;
    id<MTLComputePipelineState> gemv_var = nil;
    id<MTLComputePipelineState> nax_32x64_dram = nil;
    id<MTLComputePipelineState> nax_64x64_dram = nil;
    id<MTLComputePipelineState> nax_128x64_dram = nil;
    id<MTLComputePipelineState> bm128_64_asym_8sg_dram = nil;
    id<MTLComputePipelineState> bm128_8sg_2iter_dram = nil;
    id<MTLComputePipelineState> bm64_8sg_mt1_fused = nil;
    id<MTLComputePipelineState> bm64_8sg_mt2_fused = nil;
    id<MTLComputePipelineState> bm64_8sg_mt3_fused = nil;
    id<MTLComputePipelineState> bm64_8sg_mt4_fused = nil;
    id<MTLComputePipelineState> bm128_8sg_1iter_fused = nil;
    id<MTLComputePipelineState> bm128_64_asym_8sg_fused = nil;
    id<MTLComputePipelineState> bm128_8sg_2iter_fused = nil;
};

struct P7MetalPipelines {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> head_gemv_b1 = nil;
    id<MTLComputePipelineState> head_gemv_b2 = nil;
    id<MTLComputePipelineState> head_gemv_b3 = nil;
    id<MTLComputePipelineState> head_gemv_b4 = nil;
    id<MTLComputePipelineState> head_gemv_b5 = nil;
    id<MTLComputePipelineState> head_gemv_b6 = nil;
    id<MTLComputePipelineState> head_gemv_b8 = nil;
    id<MTLComputePipelineState> head_gemv_b16 = nil;
    id<MTLComputePipelineState> head_gemv_var = nil;
    id<MTLComputePipelineState> head_nax_32x64 = nil;
    id<MTLComputePipelineState> head_nax_64x64 = nil;
    id<MTLComputePipelineState> head_nax_64x64_tail256 = nil; // NP-6: 2-dispatch Wx=2 M=257..320 tail!
    id<MTLComputePipelineState> head_nax_128x64 = nil;
    // NP-6: 0 B spill streaming exact SZ12 GEMV (M=1..12; b16 permanently pruned!)
    std::array<id<MTLComputePipelineState>, 13> head_gemv_argmax_lse{}; // indices 1..12
    id<MTLComputePipelineState> head_bm64_8sg_mt1_fused = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt2_fused = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt3_fused = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt4_fused = nil;
    id<MTLComputePipelineState> head_bm128_8sg_1iter_fused = nil;
    id<MTLComputePipelineState> head_bm128_64_asym_8sg_fused = nil;
    id<MTLComputePipelineState> head_bm128_8sg_2iter_fused = nil;
    id<MTLComputePipelineState> head_bm64_32_asym_8sg_dram = nil;
    id<MTLComputePipelineState> head_bm128_32_asym_8sg_dram = nil;
    id<MTLComputePipelineState> head_bm128_64_asym_8sg_dram = nil;
    id<MTLComputePipelineState> head_bm128_8sg_2iter_dram = nil;
    id<MTLComputePipelineState> head_bm64_bn64_fused_topk = nil;
    id<MTLComputePipelineState> head_fused_topk_merge = nil;
    id<MTLComputePipelineState> head_argmax_lse_final = nil;
    // UP4-P10: Grammar-masked fused SZ12 argmax+LSE PSOs (16 KiB TGMem, 0 B spill)
    id<MTLComputePipelineState> head_bm64_8sg_mt1_fused_masked = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt2_fused_masked = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt3_fused_masked = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt4_fused_masked = nil;
    id<MTLComputePipelineState> head_bm128_8sg_1iter_fused_masked = nil;
    id<MTLComputePipelineState> head_bm128_64_asym_8sg_fused_masked = nil;
    id<MTLComputePipelineState> head_bm128_8sg_2iter_fused_masked = nil;
    // UP5-P4: Streaming Shannon entropy H_1 fused SZ12 argmax+LSE PSOs (16 KiB TGMem, 0 B spill)
    id<MTLComputePipelineState> head_bm64_8sg_mt1_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt2_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt3_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt4_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm128_8sg_1iter_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm128_64_asym_8sg_fused_h1 = nil;
    id<MTLComputePipelineState> head_bm128_8sg_2iter_fused_h1 = nil;
    id<MTLComputePipelineState> head_argmax_lse_h1_final = nil;
    // UP5-P2: Pure-integer RNE _dram_bf16 SplitZip-12b lm_head twins
    id<MTLComputePipelineState> head_gemv_var_dram_bf16 = nil;
    id<MTLComputePipelineState> head_bm64_8sg_mt4_dram_bf16 = nil;
    id<MTLComputePipelineState> head_bm64_8sg_2iter_dram_bf16 = nil;

    // NP-6: T=0 greedy K=32 zero-Z_tail56 256/256-thr top-4 NAX shortlist + fail-closed SZ12 fallback (0 B spill!)
    id<MTLComputePipelineState> t0_quant_act_i8_g32 = nil;
    id<MTLComputePipelineState> t0_quant_act_i8_g64 = nil;
    id<MTLComputePipelineState> t0_quant_act_i8_g128 = nil;
    id<MTLComputePipelineState> t0_sum_act_fp16_g32 = nil;
    id<MTLComputePipelineState> t0_sum_act_fp16_g64 = nil;
    id<MTLComputePipelineState> t0_sum_act_fp16_g128 = nil;
    id<MTLComputePipelineState> t0_q4_gemv_b1_g32 = nil;
    id<MTLComputePipelineState> t0_q4_gemv_b1_g64 = nil;
    id<MTLComputePipelineState> t0_q4_gemv_b1_g128 = nil;
    id<MTLComputePipelineState> t0_bm16_bn128_g32 = nil;
    id<MTLComputePipelineState> t0_bm16_bn128_g64 = nil;
    id<MTLComputePipelineState> t0_bm16_bn128_g128 = nil;
    id<MTLComputePipelineState> t0_bm32_g32_mc1 = nil;
    id<MTLComputePipelineState> t0_bm64_g32_mc1 = nil;
    id<MTLComputePipelineState> t0_bm32_g64_mc1 = nil;
    id<MTLComputePipelineState> t0_bm64_g64_mc1 = nil;
    id<MTLComputePipelineState> t0_bm64_g64_mc2_seq = nil;
    id<MTLComputePipelineState> t0_bm64_g64_mc3_seq = nil;
    id<MTLComputePipelineState> t0_bm32_g128_mc1 = nil;
    id<MTLComputePipelineState> t0_bm64_g128_mc1 = nil;
    id<MTLComputePipelineState> t0_bm64_g128_mc2_seq = nil;
    id<MTLComputePipelineState> t0_bm64_g128_mc3_seq = nil;
    id<MTLComputePipelineState> t0_global_top32_merge = nil;
    id<MTLComputePipelineState> t0_stage2_sz12_rescore32 = nil;
    id<MTLComputePipelineState> t0_cand32_argmax = nil;
    id<MTLComputePipelineState> t0_margin_fail_sz12_block_max = nil;
    id<MTLComputePipelineState> t0_margin_fail_sz12_row_reduce = nil;

    // UP6-P10: Escape-free INT8 T>0 lm_head PSO sets
    P7HeadInt8Psos head_q80{};
    P7HeadInt8Psos head_int8_g64{};
    P7HeadInt8Psos head_int8_row{};

    id<MTLComputePipelineState> embed_gather_sz12 = nil;
    id<MTLComputePipelineState> engram_hash_decode = nil;
    id<MTLComputePipelineState> engram_hash_prefill = nil;
    id<MTLComputePipelineState> engram_hash_verify_tree = nil;
    id<MTLComputePipelineState> engram_hist_commit = nil;
    id<MTLComputePipelineState> engram_gather_ecf4 = nil;
    id<MTLComputePipelineState> engram_gather_ecf4_multislab = nil;
    id<MTLComputePipelineState> engram_gather_ecf4_multislab_aq = nil;
    id<MTLComputePipelineState> engram_gather_designb_tans12_2s = nil;
    id<MTLComputePipelineState> engram_gather_ecf8 = nil;
    id<MTLComputePipelineState> engram_gather_tans12_2s_single = nil;
    id<MTLComputePipelineState> engram_gather_tans12_2s_multislab = nil;
    id<MTLComputePipelineState> engram_gather_tans12_2s_par_single = nil;
    id<MTLComputePipelineState> engram_gather_tans12_2s_par_multislab = nil;
    id<MTLComputePipelineState> embed_gather_huff8_u8len = nil;
    id<MTLComputePipelineState> engram_gather_fp6_nz_single = nil;
    id<MTLComputePipelineState> engram_gather_fp6_nz_multislab = nil;
    id<MTLComputePipelineState> engram_gate_add = nil;
    id<MTLComputePipelineState> engram_gate_add_vec4 = nil;
    id<MTLComputePipelineState> engram_gate_add_splitd = nil;

    // TB-3 strictly opt-in Engram unpack PSOs (0 B AGX3 spill; invoked only when opted in).
    id<MTLComputePipelineState> tb3_engram_gather_fp6_e2m3_nz = nil;
    id<MTLComputePipelineState> tb3_engram_gather_fp6_sc127 = nil;
    id<MTLComputePipelineState> tb3_engram_gather_q5_g256 = nil;
    id<MTLComputePipelineState> tb3_engram_gather_q4_g64 = nil;
    id<MTLComputePipelineState> tb3_engram_gather_m5eng_pq = nil;
    id<MTLComputePipelineState> tb3_engram_gather_fp6_e2m3_nz_slabs = nil;
    id<MTLComputePipelineState> tb3_engram_gather_fp6_sc127_slabs = nil;
    id<MTLComputePipelineState> tb3_engram_gather_q5_g256_slabs = nil;
    id<MTLComputePipelineState> tb3_engram_gather_q4_g64_slabs = nil;
    id<MTLComputePipelineState> tb3_engram_gather_m5eng_pq_slabs = nil;

    bool init(
        id<MTLDevice> dev,
        const std::string& shader_path,
        const std::string& abi_header_path,
        std::string* err_out = nullptr);
};

struct P7SplitZip12DeviceBuffers {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint8_t exp_base = kSplitZip12ExpBase;
    bool has_tile_index = false;
    uint64_t footprint_bytes = 0;
    uint32_t tile_esc_off_count = 0;

    id<MTLBuffer> sm_u8 = nil;
    id<MTLBuffer> exp4_pk = nil;
    id<MTLBuffer> row_esc_off = nil;
    id<MTLBuffer> esc_pos = nil;
    id<MTLBuffer> esc_bf = nil;
    id<MTLBuffer> tile_esc_off = nil;
    id<MTLBuffer> tile_esc_val = nil;

    bool upload(id<MTLDevice> dev, const SplitZip12Packed& packed);
    void populate_head_ptrs(ModelGlobalWeightPtrs& dst) const;
    void populate_embed_ptrs(ModelGlobalWeightPtrs& dst) const;
};

// NP-6: Resident GPU buffers for T=0 K=32 signed int4b [-8..7] shortlist (g32 / g64 / g128)
// Co-resident in Set 12 (and shared directly with p9_draft_head_int4b_* in unified Options C/B/A!).
struct P7T0ShortlistDeviceBuffers {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t group_size = 0;
    uint32_t n_groups = 0;
    uint32_t g_pad = 0;
    uint64_t footprint_bytes = 0;

    id<MTLBuffer> w_int4b = nil;
    id<MTLBuffer> sw_kmaj = nil;
    id<MTLBuffer> bw_kmaj = nil;
    id<MTLBuffer> bw_rmaj = nil;

    bool is_ready() const noexcept {
        return group_size != 0u && w_int4b != nil && sw_kmaj != nil && bw_kmaj != nil && bw_rmaj != nil;
    }
    bool upload(id<MTLDevice> dev, const Int4bShortlistPacked& packed);
    void reset();
};

struct P7T0ShortlistScratchAddrs {
    uint64_t qa_i8 = 0;           // [256, 5120] int8 (1.25 MiB)
    uint64_t sa_kmaj = 0;         // [160, 256] float (160 KiB)
    uint64_t sx_rmaj = 0;         // [256, 192] half  (96 KiB)
    uint64_t tile_top_val = 0;    // [256, 2020 * 5] float (9.86 MiB: top-4 + block_v5 plane)
    uint64_t tile_top_idx = 0;    // [256, 2020 * 4] uint32 (7.89 MiB)
    uint64_t cand_ids = 0;        // [256, 32] uint32 (32 KiB)
    uint64_t cand_logits = 0;     // [256, 32] float  (32 KiB)
    uint64_t margin_out = 0;      // [256] float      (1 KiB)
    uint64_t margin_fail = 0;     // [256] uint32     (1 KiB)
    uint64_t fail_row_ids = 0;    // [256] uint32     (1 KiB)
    uint64_t fail_ind_args = 0;   // [6] uint32       (24 B; indirect grid args for fail-closed SZ12!)
    uint64_t fallback_blk_val = 0;// [256, 2020] float (reuses head_blk_max_val!)
    uint64_t fallback_blk_idx = 0;// [256, 2020] uint32 (reuses head_blk_max_idx!)
};


// UP6-P10: Escape-free INT8 T>0 lm_head device buffers (Q8_0 g32 FP16 primary, g64 FP16, per-row FP32).
struct P7LmHeadInt8DeviceBuffers {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t mode = kLmHeadInt8Off;
    uint32_t group_size = 0;
    uint64_t footprint_bytes = 0;

    id<MTLBuffer> q_i8 = nil;
    id<MTLBuffer> scales = nil;

    bool is_ready() const noexcept { return q_i8 != nil && scales != nil && mode != kLmHeadInt8Off; }
    bool upload(id<MTLDevice> dev, const LmHeadInt8Packed& packed);
    void populate_head_ptrs(ModelGlobalWeightPtrs& dst) const;
    void reset();
};

struct P7EcfEngramDeviceBuffers {
    uint32_t num_rows = 0;
    uint8_t mode = kEngramEcf4BitPackRam;
    uint8_t scale_lo = 119u;
    uint8_t scale_hi = 120u;
    uint64_t footprint_bytes = 0;
    HuffLut huff_lut{};

    id<MTLBuffer> sm4_table = nil;
    id<MTLBuffer> huff_stream = nil;
    id<MTLBuffer> sb64_offsets = nil;
    id<MTLBuffer> u15_deltas = nil;
    id<MTLBuffer> scales_1bit = nil;
    id<MTLBuffer> huff_lut_buf = nil;

    bool upload(id<MTLDevice> dev, const EcfEngramPacked& packed);
    void populate_table_ptrs(ModelGlobalWeightPtrs& dst, uint32_t table_idx) const;
};

// Multi-slab chunked ECF4_BitPack Engram storage (DEV-01):
//   - Streams <= 3 GiB raw row chunks via F_NOCACHE pread (ZERO 530 GiB OOM!)
//   - Packs into 7 superblock-64-aligned slabs where EVERY table slab is <= 11.30 GiB
//     (paired L1 + L14 = 22.60 GiB/set < kMaxSetBytes = 23 GiB #4211 across Sets 13..19!).
struct P7EcfEngramMultiSlabBuffers {
    struct SlabBufs {
        uint32_t row_start = 0;
        uint32_t row_count = 0;
        uint64_t total_bytes = 0;
        id<MTLBuffer> sm4_table = nil;
        id<MTLBuffer> huff_stream = nil;
        id<MTLBuffer> sb64_offsets = nil;
        id<MTLBuffer> u15_deltas = nil;
        id<MTLBuffer> scales_1bit = nil;
    };

    uint32_t num_rows = 0;
    uint32_t num_slabs = 0;
    uint8_t  mode = kEngramEcf4BitPackRam;
    uint8_t  scale_lo = 119u;
    uint8_t  scale_hi = 120u;
    uint64_t total_footprint_bytes = 0;
    uint64_t max_slab_bytes = 0;
    HuffLut  huff_lut{};
    id<MTLBuffer> huff_lut_buf = nil;
    std::array<SlabBufs, kEngramTotalResidencySets> slabs{};
    std::array<uint32_t, kEngramTotalResidencySets + 1u> row_bounds{};
    int      stream_fd = -1;
    uint64_t stream_w_off = 0;
    uint64_t stream_s_off = 0;
    std::string stream_path;

    P7EcfEngramMultiSlabBuffers() = default;
    ~P7EcfEngramMultiSlabBuffers() { finish_streaming_from_disk(); }
    P7EcfEngramMultiSlabBuffers(const P7EcfEngramMultiSlabBuffers&) = delete;
    P7EcfEngramMultiSlabBuffers& operator=(const P7EcfEngramMultiSlabBuffers&) = delete;
    P7EcfEngramMultiSlabBuffers(P7EcfEngramMultiSlabBuffers&& o) noexcept
        : num_rows(o.num_rows),
          num_slabs(o.num_slabs),
          mode(o.mode),
          scale_lo(o.scale_lo),
          scale_hi(o.scale_hi),
          total_footprint_bytes(o.total_footprint_bytes),
          max_slab_bytes(o.max_slab_bytes),
          huff_lut(o.huff_lut),
          huff_lut_buf(o.huff_lut_buf),
          slabs(std::move(o.slabs)),
          row_bounds(o.row_bounds),
          stream_fd(o.stream_fd),
          stream_w_off(o.stream_w_off),
          stream_s_off(o.stream_s_off),
          stream_path(std::move(o.stream_path)) {
        o.num_rows = 0u;
        o.num_slabs = 0u;
        o.total_footprint_bytes = 0ULL;
        o.max_slab_bytes = 0ULL;
        o.huff_lut_buf = nil;
        for (auto& sl : o.slabs) sl = SlabBufs{};
        o.row_bounds.fill(0u);
        o.stream_fd = -1;
        o.stream_w_off = 0ULL;
        o.stream_s_off = 0ULL;
    }
    P7EcfEngramMultiSlabBuffers& operator=(P7EcfEngramMultiSlabBuffers&& o) noexcept {
        if (this != &o) {
            finish_streaming_from_disk();
            num_rows = o.num_rows;
            num_slabs = o.num_slabs;
            mode = o.mode;
            scale_lo = o.scale_lo;
            scale_hi = o.scale_hi;
            total_footprint_bytes = o.total_footprint_bytes;
            max_slab_bytes = o.max_slab_bytes;
            huff_lut = o.huff_lut;
            huff_lut_buf = o.huff_lut_buf;
            slabs = std::move(o.slabs);
            row_bounds = o.row_bounds;
            stream_fd = o.stream_fd;
            stream_w_off = o.stream_w_off;
            stream_s_off = o.stream_s_off;
            stream_path = std::move(o.stream_path);
            o.num_rows = 0u;
            o.num_slabs = 0u;
            o.total_footprint_bytes = 0ULL;
            o.max_slab_bytes = 0ULL;
            o.huff_lut_buf = nil;
            for (auto& sl : o.slabs) sl = SlabBufs{};
            o.row_bounds.fill(0u);
            o.stream_fd = -1;
            o.stream_w_off = 0ULL;
            o.stream_s_off = 0ULL;
        }
        return *this;
    }

    bool is_ready() const noexcept { return num_slabs > 0u && huff_lut_buf != nil; }

    // Pack in-memory host FP8+UE8M0 table into 7 superblock-64-aligned slabs (for small/medium parity tests).
    bool upload_from_host_chunked(
        id<MTLDevice> dev,
        const uint8_t* w_fp8,
        const uint8_t* s8_ue8m0,
        uint32_t n_rows,
        uint8_t slo = 119u,
        uint8_t shi = 120u,
        uint32_t num_threads = 16u,
        std::string* err_out = nullptr);

    // Interleaved slab-by-slab disk streaming API so callers can wire Set 13+s (L1[s]+L14[s] <= 23 GiB)
    // immediately after each slab pair, keeping unwired StorageModeShared RAM strictly <= 23 GiB!
    bool prepare_streaming_from_disk(
        id<MTLDevice> dev,
        const std::string& safetensors_path,
        const std::string& weight_key,
        const std::string& scale_key,
        uint8_t slo = 0u,
        uint8_t shi = 0u,
        std::string* err_out = nullptr);
    bool upload_streaming_slab_from_disk(
        id<MTLDevice> dev,
        uint32_t slab_idx,
        uint32_t num_threads = 16u,
        std::string* err_out = nullptr);
    void finish_streaming_from_disk();

    // Stream directly from unpacked `.safetensors` shard via 16T F_NOCACHE pread in <= 512 MiB chunks
    // into 7 x <= 11.50 GiB ECF4 slabs, freeing each raw chunk immediately (ZERO 530 GiB OOM!).
    bool upload_streaming_from_disk(
        id<MTLDevice> dev,
        const std::string& safetensors_path,
        const std::string& weight_key,
        const std::string& scale_key,
        uint8_t slo = 119u,
        uint8_t shi = 120u,
        uint32_t num_threads = 16u,
        std::string* err_out = nullptr);

    void populate_table_ptrs(ModelGlobalWeightPtrs& dst, uint32_t table_idx) const;
    void populate_multislab_desc(P7Ecf4MultiSlabDescHost& desc, uint32_t n_total_rows) const;
    std::vector<id<MTLBuffer>> slab_buffers(uint32_t slab_idx) const;
    void reset();
};

// Track B (TB-3) multi-slab RAM Engram container (<= 23 GiB/set across 1/5/6 slabs per codec).
struct P7Tb3EngramMultiSlabBuffers {
    struct Slab {
        uint32_t row_start = 0u;
        uint32_t row_count = 0u;
        id<MTLBuffer> data0 = nil; // fp6_pk / q5_pk / q4_pk / pq_codes
        id<MTLBuffer> data1 = nil; // row_sc2 / sb_bf16 / nil (for fp6_sc127 or pq)
    };

    uint32_t codec_mode = kTb3EngramCodecNone;
    uint32_t pq_code_bytes = 16u;
    uint32_t num_rows = 0u;
    uint32_t num_slabs = 0u;
    std::vector<uint32_t> row_bounds;
    Slab slabs[kTb3MaxEngramSlabs]{};
    id<MTLBuffer> pq_cb0 = nil;
    id<MTLBuffer> pq_cb1 = nil;
    std::vector<uint16_t> host_cb0;
    std::vector<uint16_t> host_cb1;

    int stream_fd = -1;
    uint64_t stream_w_off = 0ULL;
    uint64_t stream_s_off = 0ULL;
    std::string stream_path;

    P7Tb3EngramMultiSlabBuffers() = default;
    ~P7Tb3EngramMultiSlabBuffers() { finish_streaming_from_disk(); }
    P7Tb3EngramMultiSlabBuffers(const P7Tb3EngramMultiSlabBuffers&) = delete;
    P7Tb3EngramMultiSlabBuffers& operator=(const P7Tb3EngramMultiSlabBuffers&) = delete;
    P7Tb3EngramMultiSlabBuffers(P7Tb3EngramMultiSlabBuffers&& other) noexcept
        : codec_mode(other.codec_mode),
          pq_code_bytes(other.pq_code_bytes),
          num_rows(other.num_rows),
          num_slabs(other.num_slabs),
          row_bounds(std::move(other.row_bounds)),
          pq_cb0(other.pq_cb0),
          pq_cb1(other.pq_cb1),
          host_cb0(std::move(other.host_cb0)),
          host_cb1(std::move(other.host_cb1)),
          stream_fd(other.stream_fd),
          stream_w_off(other.stream_w_off),
          stream_s_off(other.stream_s_off),
          stream_path(std::move(other.stream_path)) {
        for (uint32_t s = 0u; s < kTb3MaxEngramSlabs; ++s) {
            slabs[s] = std::move(other.slabs[s]);
            other.slabs[s] = Slab{};
        }
        other.codec_mode = kTb3EngramCodecNone;
        other.num_rows = 0u;
        other.num_slabs = 0u;
        other.pq_cb0 = nil;
        other.pq_cb1 = nil;
        other.stream_fd = -1;
        other.stream_w_off = 0ULL;
        other.stream_s_off = 0ULL;
    }
    P7Tb3EngramMultiSlabBuffers& operator=(P7Tb3EngramMultiSlabBuffers&& other) noexcept {
        if (this != &other) {
            finish_streaming_from_disk();
            codec_mode = other.codec_mode;
            pq_code_bytes = other.pq_code_bytes;
            num_rows = other.num_rows;
            num_slabs = other.num_slabs;
            row_bounds = std::move(other.row_bounds);
            for (uint32_t s = 0u; s < kTb3MaxEngramSlabs; ++s) {
                slabs[s] = std::move(other.slabs[s]);
                other.slabs[s] = Slab{};
            }
            pq_cb0 = other.pq_cb0;
            pq_cb1 = other.pq_cb1;
            host_cb0 = std::move(other.host_cb0);
            host_cb1 = std::move(other.host_cb1);
            stream_fd = other.stream_fd;
            stream_w_off = other.stream_w_off;
            stream_s_off = other.stream_s_off;
            stream_path = std::move(other.stream_path);
            other.codec_mode = kTb3EngramCodecNone;
            other.num_rows = 0u;
            other.num_slabs = 0u;
            other.pq_cb0 = nil;
            other.pq_cb1 = nil;
            other.stream_fd = -1;
            other.stream_w_off = 0ULL;
            other.stream_s_off = 0ULL;
        }
        return *this;
    }

    bool is_ready() const noexcept {
        if (codec_mode == kTb3EngramCodecNone || num_rows == 0u || num_slabs == 0u) return false;
        for (uint32_t s = 0u; s < num_slabs; ++s) {
            if (!slabs[s].data0) return false;
        }
        return true;
    }

    bool prepare_streaming_from_disk(
        id<MTLDevice> dev,
        const std::string& safetensors_path,
        const std::string& weight_key,
        const std::string& scale_key,
        uint32_t mode,
        uint32_t pq_bytes = 16u,
        std::string* err_out = nullptr);
    bool upload_streaming_slab_from_disk(
        id<MTLDevice> dev,
        uint32_t slab_idx,
        uint32_t num_threads = 16u,
        std::string* err_out = nullptr);
    void finish_streaming_from_disk();

    bool upload_from_host(
        id<MTLDevice> dev,
        const uint8_t* w_fp8,
        const uint8_t* s8_ue8m0,
        uint32_t n_rows,
        uint32_t mode,
        uint32_t pq_bytes = 16u,
        uint32_t num_threads = 16u,
        std::string* err_out = nullptr);

    void populate_slab_desc(P7Tb3EngramSlabDesc& desc, uint32_t n_total_rows) const;
    std::vector<id<MTLBuffer>> slab_buffers(uint32_t slab_idx) const;
    uint64_t total_allocated_bytes() const noexcept;
    void reset();
};


// UP6-P12 Design B (16 KiB Self-Indexed SB-AoS) device storage:
//   - 7 K-row-aligned primary slab buffers per layer (14 primary buffers across L1 + L14!)
//   - Per-layer DesignBTansLut buffer (+~16 KiB/layer)
//   - Optional whole-block overflow pool buffers (ovf_offsets_buf + ovf_pool_buf)
struct P7DesignBEngramDeviceBuffers {
    uint32_t num_rows = 0;
    uint32_t num_slabs = 0;
    uint32_t k_rows = 76u;
    uint32_t mulhi_magic = kDesignBMulhiK76;
    uint64_t total_primary_bytes = 0;
    uint64_t total_ovf_bytes = 0;
    id<MTLBuffer> lut_buf = nil;
    id<MTLBuffer> ovf_offsets_buf = nil;
    id<MTLBuffer> ovf_pool_buf = nil;
    std::array<id<MTLBuffer>, kEngramTotalResidencySets> blocks_slabs{};
    std::array<uint32_t, kEngramTotalResidencySets + 1u> row_bounds{};

    bool is_ready() const noexcept { return num_slabs > 0u && lut_buf != nil; }
    bool upload_from_packed(id<MTLDevice> dev, const DesignBEngramPacked& packed);
    void populate_desc(P7DesignBMultiSlabDescHost& desc, uint32_t n_total_rows) const;
    std::vector<id<MTLBuffer>> primary_buffers() const;
    void reset();
};

// UP6-P12 configurable tpg in {4, 8, 16, 32} Design B gather dispatcher.
void encode_p7_engram_gather_designb_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows,
    uint32_t tpg = 4u);

// Direct encoder helpers for Pillar 1 / production callers (zero CPU sync inside encode):
// Returns false (fail-closed!) on invalid B_pad or missing PSO (NEVER falls through to 32x64 grid_y=3/5!).
bool encode_p7_lm_head(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7SplitZip12DeviceBuffers& head,
    id<MTLBuffer> x_bf16,
    id<MTLBuffer> y_fp32,
    uint32_t B,
    uint32_t B_pad,
    uint32_t flags = 0u);

void encode_p7_embed_gather(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7SplitZip12DeviceBuffers& embed,
    id<MTLBuffer> token_ids_i32,
    id<MTLBuffer> out_bf16,
    uint32_t M);

void encode_p7_engram_gather(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7EcfEngramDeviceBuffers& table,
    id<MTLBuffer> row_ids_u32,
    id<MTLBuffer> out_bf16,
    uint32_t n_total_rows,
    uint32_t table_idx);

void encode_p7_engram_gate_add(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    id<MTLBuffer> h_bf16,
    id<MTLBuffer> kv_bf16,
    id<MTLBuffer> qw_bf16,
    id<MTLBuffer> kw_bf16,
    id<MTLBuffer> image_mask_u8,
    id<MTLBuffer> out_bf16,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim,
    float eps,
    bool has_image_mask);

// ============================================================================
// CALLER-OWNED METAL 4.1 (MTL4ComputeCommandEncoder + MTL4ArgumentTable) ENCODERS
// Zero per-call Metal 3 buffer allocations, zero per-call CB creation, zero CPU sync!
// ============================================================================
[[nodiscard]] bool encode_p7_lm_head_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t y_fp32_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t B_pad,
    uint32_t N,
    bool force_sz12 = false);

// UP2-P7 Fused SZ12 T>0 top-K (BM=64, BN=64, 16,384 B union + 20 regs/thr + SLC-hot device local_topk[K])
// plus cross-tgid_x merge kernel reducing [grid_x, B_pad, 4, K] -> [B, K] + exact df64 (tok, max, LSE).
bool encode_p7_lm_head_fused_topk_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t dev_topk_keys_gpu_addr,
    uint64_t dev_topk_ids_gpu_addr,
    uint64_t dev_row_state_gpu_addr,
    uint64_t grammar_bitmask_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t grid_x = 80u,
    uint64_t out_topk_keys_gpu_addr = 0ULL,
    uint64_t out_topk_ids_gpu_addr = 0ULL,
    uint64_t out_tok_gpu_addr = 0ULL,
    uint64_t out_max_gpu_addr = 0ULL,
    uint64_t out_lse_gpu_addr = 0ULL,
    uint64_t merge_params_gpu_addr = 0ULL);

// 5-regime zero-spill hybrid SplitZip-12b lm_head + fused (argmax, LSE) encoder (NP-3: 1 <= B <= 512!):
//   - M=1..64:    bm64_8sg_mt1_fused (16 KiB)
//   - M=65..128:  bm128_8sg_1iter_fused (32 KiB) or bm64_8sg_mt2_fused (16 KiB when MTL_SHADER_VALIDATION enabled)
//   - M=129..192: bm128_64_asym_8sg_fused (32 KiB) or bm64_8sg_mt3_fused (16 KiB when MTL_SHADER_VALIDATION enabled)
//   - M=193..256: bm128_8sg_2iter_fused (32 KiB) or bm64_8sg_mt4_fused (16 KiB when MTL_SHADER_VALIDATION enabled)
//   - M=257..512: 2x256 chunked fused SZ12 argmax+LSE (chunk0 [0..255] + chunk1 [256..B-1] using distinct
//                 params_chunk0_gpu_addr / params_chunk1_gpu_addr / params_gpu_addr, 1 device barrier, 1 final reduce!)
// Preconditions (enforced; returns false on violation):
//   - 1 <= B <= 512, N > 0 && (N % 64) == 0, and x_bf16 buffer MUST be zero-padded to ceil(B / 64) * 64 rows.
//   - When B > 256, caller MUST provide distinct params_chunk0_gpu_addr and params_chunk1_gpu_addr (and K > 0).
bool encode_p7_lm_head_fused_argmax_lse_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t blk_max_val_gpu_addr,
    uint64_t blk_max_idx_gpu_addr,
    uint64_t blk_sum_exp_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    bool force_16k_fallback = false,
    uint64_t params_chunk0_gpu_addr = 0ULL,
    uint64_t params_chunk1_gpu_addr = 0ULL,
    uint32_t K = kDim,
    bool force_sz12 = false,
    uint64_t grammar_bitmask_gpu_addr = 0ULL);

// UP5-P2: Pure-integer RNE _dram_bf16 SplitZip-12b lm_head twins for Wave 33E
// (B<=16: gemv_var_dram_bf16, B=17..256: bm64_8sg_mt4_dram_bf16, B=257..512: bm64_8sg_2iter_dram_bf16)
bool encode_p7_lm_head_dram_bf16_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t y_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N);

// UP5-P4: Fused SplitZip-12b lm_head emitting (argmax, max, lse, H_1, Up5TargetEntropyOut)
// for 1 <= B <= 512 (automatically executes 2x256 chunked passes when 256 < B <= 512!).
bool encode_p7_lm_head_fused_argmax_lse_h1_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t blk_max_val_gpu_addr,
    uint64_t blk_max_idx_gpu_addr,
    uint64_t blk_sum_exp_gpu_addr,
    uint64_t blk_sum_u_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t out_h1_gpu_addr,
    uint64_t out_entropy_gpu_addr,
    uint64_t params_chunk0_gpu_addr,
    uint64_t params_chunk1_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t hidden_k = kDim,
    bool force_16k_fallback = false);

// NP-6: T=0 greedy K=32 zero-Z_tail56 256/256-thr top-4 NAX shortlist + tau=2.0 indirect fail-closed SZ12!
// Hard-guarded by caller to T=0 greedy ONLY (never T>0, top_p<1, min_p>0, top_k>32, prompt_logprobs, grammar!).
// For g32, requires B <= 64 (g32 mc2/mc3 permanently pruned!).
bool encode_p7_lm_head_t0_k32_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    const P7T0ShortlistDeviceBuffers& t0_bufs,
    const P7T0ShortlistScratchAddrs& sc,
    uint64_t x_bf16_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint32_t* dispatches_added_out = nullptr,
    bool force_sz12 = false);

void encode_p7_embed_gather_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t token_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M);

void encode_p7_engram_gather_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint32_t table_idx,
    uint64_t sm4_gpu_addr,
    uint64_t huff_stream_gpu_addr,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t n_total_rows);

void encode_p7_engram_gather_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows);

// NP-10 Metal 4.1 encoders: Canon-Mag-tANS12_2s / 2s_Par, Huff8 32-stream embed, FP6_E2M3_nz
void encode_p7_engram_gather_tans12_2s_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    bool parallel_2t,
    uint64_t row_ids_gpu_addr,
    uint64_t tans_lut_gpu_addr,
    uint64_t mag_bf16_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows);

void encode_p7_embed_gather_huff8_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t token_ids_gpu_addr,
    uint64_t sm_u8_gpu_addr,
    uint64_t huff_stream_gpu_addr,
    uint64_t row_off_f_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M);

void encode_p7_engram_gather_fp6_nz_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t mag_bf16_lut128_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows);

void encode_p7_engram_gather_multislab_aq_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows);

void encode_p7_engram_gate_add_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t h_io_gpu_addr,
    uint64_t kv_gpu_addr,
    uint64_t qw_gpu_addr,
    uint64_t kw_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim = kDim,
    uint64_t splitd_scratch_gpu_addr = 0ULL,
    uint64_t text_idx_gpu_addr = 0ULL);

void encode_p7_engram_hash_decode_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t active_slots_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B);

void encode_p7_engram_hash_prefill_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M);

void encode_p7_engram_hash_verify_tree_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t slot_hdrs_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M);

void encode_p7_engram_hist_commit_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t num_seqs);

// Safe chunked Metal 4.1 copy (<= kMaxBlitChunkBytes = 2 GiB per macOS 27.2.1 >4 GiB bug).
void encode_p7_chunked_copy_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint64_t total_bytes);

// Safe chunked Metal 3 blit copy (<= kMaxBlitChunkBytes = 2 GiB per macOS 27.2.1 >4 GiB driver bug).
void encode_p7_chunked_blit_copy(
    id<MTLBlitCommandEncoder> blit,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint64_t total_bytes);

// TB-3 strictly opt-in multi-slab Engram gather encoder for 40L integrated CBs.
void encode_p7_tb3_engram_gather_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint32_t codec_mode,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows);

// TB-3 strictly opt-in multi-slab Engram gather GPU verification runner (exercises all 5 *_slabs PSOs).
bool run_p7_tb3_engram_multislab_gpu_verify(
    const std::string& shader_path,
    const std::string& abi_header_path,
    uint32_t codec_mode,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const uint32_t* row_ids,
    uint32_t n_query,
    uint32_t pq_code_bytes,
    std::vector<uint16_t>& out_gpu_bf16,
    std::vector<uint16_t>& out_cpu_bf16,
    double* out_gpu_ms,
    std::string* err_out);

// TB-3 strictly opt-in Metal 4.1 Engram GPU gather verification runner (fp6_e2m3_nz, fp6_sc127,
// q5_g256, q4_g64, m5eng_pq). Returns true on success and populates out_bf16[n_query * 256].
bool run_p7_tb3_engram_gather_gpu(
    const std::string& shader_path,
    const std::string& abi_header_path,
    uint32_t codec_mode,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const uint32_t* row_ids,
    uint32_t n_query,
    uint32_t pq_code_bytes,
    std::vector<uint16_t>& out_gpu_bf16,
    std::vector<uint16_t>& out_cpu_bf16,
    double* out_gpu_ms,
    std::string* err_out);

#endif // __OBJC__

} // namespace omlx::v41::codecs

// ============================================================================
// C ABI (for libomlx_v41_p7_codecs.dylib / Python ctypes production callers)
// ============================================================================
extern "C" {

typedef struct V41P7Context V41P7Context;
typedef struct V41P7SplitZip12Handle V41P7SplitZip12Handle;
typedef struct V41P7EngramHandle V41P7EngramHandle;

V41P7Context* v41_p7_ctx_create(const char* shader_path, const char* abi_header_path);
void v41_p7_ctx_destroy(V41P7Context* ctx);
const char* v41_p7_ctx_last_error(const V41P7Context* ctx);

V41P7SplitZip12Handle* v41_p7_head_create(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint8_t exp_base,
    int build_tile_index);
void v41_p7_head_destroy(V41P7SplitZip12Handle* h);
uint64_t v41_p7_head_footprint_bytes(const V41P7SplitZip12Handle* h);
uint32_t v41_p7_head_tile_esc_off_count(const V41P7SplitZip12Handle* h);

int v41_p7_head_forward(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    float* y_fp32_out,
    double* out_gpu_ms);

// Direct Metal 4.1 (MTL4CommandQueue + MTL4CommandBuffer + MTL4ComputeCommandEncoder + MTL4ArgumentTable)
// verification entrypoint exercising encode_p7_lm_head_mtl4 live on silicon (zero Metal 3 encoder).
int v41_p7_verify_mtl4_head_dispatch(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    float* y_fp32_out);

// Direct A/B verification on live Metal 4.1 silicon: Raw BF16 NAX vs Unified SplitZip-12b Inline-tgmem NAX.
int v41_p7_head_ab_verify_nax(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint8_t exp_base,
    int bench_iters,
    double* out_raw_ms,
    double* out_sz12_ms,
    double* out_max_abs_err,
    double* out_exact_pct);

int v41_p7_embed_gather(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* embed,
    const int32_t* token_ids,
    uint32_t M,
    uint16_t* out_bf16,
    double* out_gpu_ms);

V41P7EngramHandle* v41_p7_engram_create(
    V41P7Context* ctx,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t mode,
    uint8_t scale_lo,
    uint8_t scale_hi);
void v41_p7_engram_destroy(V41P7EngramHandle* h);
uint64_t v41_p7_engram_footprint_bytes(const V41P7EngramHandle* h);

int v41_p7_engram_gather(
    V41P7Context* ctx,
    const V41P7EngramHandle* table,
    const uint32_t* row_ids,
    uint32_t n_total_rows,
    uint32_t table_idx,
    uint16_t* out_bf16,
    double* out_gpu_ms);

int v41_p7_engram_ngram_hash_decode(
    V41P7Context* ctx,
    const int32_t* input_ids,
    const uint16_t* active_slots,
    int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t B,
    uint32_t table_rows,
    uint32_t update_history,
    uint32_t* out_row_ids);

int v41_p7_engram_ngram_hash_prefill(
    V41P7Context* ctx,
    const int32_t* input_ids,
    const MultiSeqMeta* meta,
    int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t table_rows,
    uint32_t update_history,
    uint32_t* out_row_ids);

int v41_p7_engram_gate_add(
    V41P7Context* ctx,
    const uint16_t* h_bf16,
    const uint16_t* kv_bf16,
    const uint16_t* qw_bf16,
    const uint16_t* kw_bf16,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim,
    float eps,
    uint16_t* out_bf16,
    double* out_gpu_ms);

// Self-test helper verifying HybridEngramController atomic rollback on callback failure (returns 0 on PASS).
int v41_p7_test_hybrid_controller_rollback(void);

// Option 3B 4-regime zero-spill hybrid SplitZip-12b fused (argmax, LSE) entrypoint (M=1..256;
// M=1..12 uses NP-6 0 B spill streaming gemv_b{1..12}_argmax_lse; M=13..256 uses NAX;
// Option 3B 5-regime zero-spill hybrid SplitZip-12b fused (argmax, LSE) entrypoint (1 <= B <= 512;
// also supports force_16k_fallback=1 to verify MTL_SHADER_VALIDATION=1 16 KiB fallback path!).
int v41_p7_head_fused_argmax_lse(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    uint32_t force_16k_fallback,
    uint32_t* out_tok,
    float* out_max,
    float* out_lse,
    double* out_gpu_ms);

// NP-6: T=0 greedy K=32 zero-Z_tail56 shortlist C ABI handle + live GPU dispatch verification!
typedef struct V41P7T0ShortlistHandle V41P7T0ShortlistHandle;

V41P7T0ShortlistHandle* v41_p7_t0_shortlist_create(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t group_size);
void v41_p7_t0_shortlist_destroy(V41P7T0ShortlistHandle* h);
uint64_t v41_p7_t0_shortlist_footprint_bytes(const V41P7T0ShortlistHandle* h);

int v41_p7_head_t0_k32_forward(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head_sz12,
    const V41P7T0ShortlistHandle* t0_shortlist,
    const uint16_t* x_bf16,
    uint32_t B,
    float tau,
    uint32_t* out_tok,
    float* out_max,
    uint32_t* out_margin_fail,
    double* out_gpu_ms);

// Option 3B Tree-Ancestor Verify GPU NgramHash on {L1, L14} Engram using V41VerifyStageSlotHeader::parent_idx.
int v41_p7_engram_ngram_hash_verify_tree(
    V41P7Context* ctx,
    const V41VerifyStageSlotHeader* slot_hdrs,
    uint32_t num_slots,
    const MultiSeqMeta* meta,
    const int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t table_rows,
    uint32_t* out_row_ids);

} // extern "C"
