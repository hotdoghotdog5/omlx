// SPDX-License-Identifier: MIT
// Pillar 3: Metal 4.1 Concurrent Specialized PSO MoE Dispatcher (Regimes A, B, C)
// Production C++20 / ObjC++ Engine API + C ABI for libomlx_v41_p3_moe.dylib.

#pragma once

#include "../include/v41_metal41_abi.h"
#include "moe_c4_b2_pack.h"
#include "tb3_moe_q3_g64.h"
#include "moe_tb2_pack.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#ifdef __OBJC__
namespace omlx::v41::moe {

// UP6-P4 K-outer BK=1 dynamic activation-gated MoE runtime configuration.
// STRICT Track-A / Track-B isolation:
//   - opt_in_moe_w32_skip defaults to false (Track A: tau_layer forced to 0.0f; Tier-0 exact Hq==0 only!).
//   - L0..L2 & L38..L39 ALWAYS stay in live N-outer B2 (v41_p4_layer_allows_kouter == false).
struct MoeSparseConfig {
    bool     opt_in_moe_w32_skip = false; // Track B --opt-in-moe-w32-skip (OFF by default!)
    bool     tier0_hq_zero       = true;  // Track A lossless exact Hq == 0 skip
    bool     use_split_w13_nax   = false; // Optional secondary 2-stage W1(BK=512)+W3 dual-ptr
    float    tau_layer           = 0.0f;  // Strictly clamped to 0.0f unless opt_in_moe_w32_skip == true
    uint32_t m_cap_max           = 2u;    // Hard-clamped <= 2u (m_e >= 3 -> dense NAX on K-outer W2!)
    uint32_t n_split_mode        = kP4NSplit160tg6sgFused; // 0=160tg_6sg_fused, 1=20_1CL_120tg
    uint64_t sparse_ptrs_gpu     = 0ull;  // Device address of MoeSparsePtrs (128 B)
    void*    sparse_ptrs_cpu     = nullptr; // Host-writable StorageModeShared pointer to MoeSparsePtrs
};

// GPU virtual addresses for Pillar 3 per-layer scratch buffers (allocated in RuntimeScratch slab).
struct MoeScratchAddrs {
    uint64_t x_sorted_gpu;        // [M_slots + 64, 5120] bf16
    uint64_t hq_gpu;              // [M_slots + 64, 2304] bf16
    uint64_t y_sorted_gpu;        // [M_slots + 64, 5120] bf16
    uint64_t expert_counts_gpu;   // [384] uint32
    uint64_t expert_offsets_gpu;  // [384] uint32
    uint64_t expert_cursor_gpu;   // [384] uint32
    uint64_t tok_sorted_gpu;      // [M_slots] uint32
    uint64_t rw_sorted_gpu;       // [M_slots] float
    uint64_t inv_order_gpu;       // [M_slots] uint32
    uint64_t tiles_bucket_gpu;    // [7 * kP3MaxTilesPerBucket] TileDesc
    uint64_t indirect_args_gpu;   // [14 * 3] uint32
    uint64_t dispatch_args_gpu;   // P3MoeDispatchArgs or P3B1DispatchArgs (192 B per slot, host-written)
    void*    dispatch_args_cpu;   // Host pointer to dispatch_args_gpu (StorageModeShared)
    uint32_t dispatch_args_slots = 1u; // Number of 192 B P3MoeDispatchArgs slots backed (>= B_n for TB-4 N-band)
    // Regime A (B=1) concurrent routed + K-halved shared scratch
    uint64_t b1_out_routed_gpu;   // [5120] float
    uint64_t b1_sh_part_g_gpu;    // [2, 2304] float
    uint64_t b1_sh_part_u_gpu;    // [2, 2304] float
    uint64_t b1_sh_w2_part_gpu;   // [2, 5120] float
    uint64_t hq_active_mask_gpu = 0ull; // UP6-P5: optional [M_slots_padded, 72] uint32 (288 B/row, 0 atomics, 0 pre-zero)
    // UP2-P3 optional zero-ABI-churn side-channel scratch (all default-initialized; 0 = disabled)
    uint64_t counts_32_gpu      = 0ull; // [384 * 32] atomic_uint (49,152 B single buffer)
    uint64_t ext_tiles_gpu      = 0ull; // [2 * kP3MaxTilesPerBucket] TileDesc (BM8, BM64_tail64)
    uint64_t ext_ind_gpu        = 0ull; // [kP3ExtNumIndirectSlots * 3] uint32 (120 B)
    uint64_t ext_args_gpu       = 0ull; // P3MoeExtArgs (128 B, host-written)
    void*    ext_args_cpu       = nullptr;
    uint64_t mhc_h_old_gpu      = 0ull;
    uint64_t mhc_post_in_gpu    = 0ull;
    uint64_t mhc_comb_in_gpu    = 0ull;
    uint64_t mhc_h_new_gpu      = 0ull;
    uint64_t mhc_pre_in_gpu     = 0ull;
    uint64_t mhc_norm_w_gpu     = 0ull;
    uint64_t mhc_x_out_gpu      = 0ull;
    uint64_t mhc_xq_out_gpu     = 0ull;
    uint32_t ext_flags          = 0u;
    uint32_t two_bn64_min_nt_b  = kP3TwoBn64MinNtBDefault;
    float    mhc_norm_eps       = 1e-6f;
    uint32_t mhc_flags          = 0u;
    bool     counts_32_ready    = false;
    uint8_t  b2_flags_ext       = 0u;   // byte3 of c4_exp_base (e.g. kP3BaseExtW3Base120 for L39.w3)
};

// UP3-P8: B2-folded g64+BF16 (and opt-in g128+BF16) INT8 NAX scratch addresses
struct MoeInt8ScratchAddrs {
    uint64_t x_i8_gpu         = 0ull; // [M_max, 5120] int8_t
    uint64_t x_sc_gpu         = 0ull; // [M_max, 5120/gs] bfloat
    uint64_t hq_i8_gpu        = 0ull; // [M_slots + 64, 2304] int8_t
    uint64_t hq_sc_gpu        = 0ull; // [M_slots + 64, 2304/gs] bfloat
    uint64_t stage_a_args_gpu = 0ull; // P3Int8StageAArgs (64 B, host-written)
    void*    stage_a_args_cpu = nullptr;
    uint64_t nax_args_gpu     = 0ull; // P3Int8NaxArgs (192 B, host-written)
    void*    nax_args_cpu     = nullptr;
};

// Production Metal 4.1 Pillar 3 MoE Dispatcher.
// Compiles p3_moe_c4_b2_nax.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe,
// and encodes Regimes A (B=1), B (B=2..256), and C (M=257..8192) into any active
// MTL4ComputeCommandEncoder with zero CPU sync and barrier-free concurrent buckets.
class MoeDispatcher {
public:
    MoeDispatcher();
    ~MoeDispatcher();

    MoeDispatcher(const MoeDispatcher&) = delete;
    MoeDispatcher& operator=(const MoeDispatcher&) = delete;

    // Compile p3_moe_c4_b2_nax.metal live from disk (resolving v41_metal41_abi.h & moe_c4_b2_pack.h)
    // with MTLLanguageVersion4_1 and MTLMathModeSafe, and build 31 legacy core PSOs plus
    // 8 NP-4 bucket 5/6 (BM16_fast, W13_mr1/W2_mr1) PSOs and ext/fp32 verification PSOs.
    bool init(id<MTLDevice> device, const std::string& metal41_root_dir, std::string& out_error);

    // Encode Regime A (B=1): C4/B2 W13 + 12-SG W2+Combine CONCURRENT with K-halved shared_w13 (144 TGs)
    // & fused-SwiGLU shared_w2 (320 TGs) inside the caller's active MTL4ComputeCommandEncoder.
    void encode_b1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint64_t x_gpu,
        uint64_t chosen_gpu,
        uint64_t rw_gpu,
        uint64_t out_gpu,
        bool run_shared_concurrent,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK,
        uint32_t num_experts = kNumExperts) const;

    // Split B=1 pipeline helpers for Gate||Shared overlap + fused Shared+Routed final_add (ZERO p3_b1_final_add!):
    //   1) prepare_b1_args(...) populates scratch.dispatch_args_cpu with has_shared = 2u
    //   2) encode_b1_shared_w13(...) runs CONCURRENT with P8 Gate Stage A
    //   3) encode_b1_shared_w2(...)  runs CONCURRENT with P8 Gate Stage B (hides Top-K 100% for free!)
    //   4) encode_b1_routed_fused_add(...) runs Routed W13 -> bar -> Routed W2 + fused Shared final_add!
    void prepare_b1_args(
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint64_t x_gpu,
        uint64_t chosen_gpu,
        uint64_t rw_gpu,
        uint64_t out_gpu,
        uint32_t has_shared_mode,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK,
        uint32_t num_experts = kNumExperts) const;

    void encode_b1_shared_w13(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const MoeScratchAddrs& scratch) const;

    void encode_b1_shared_w2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const MoeScratchAddrs& scratch) const;

    void encode_b1_routed_fused_add(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t topk = kTopK) const;

    void encode_b1_w13_only(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t topk = kTopK) const;

    void encode_b1_w2_160tg_6sg_fused_add(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t topk = kTopK) const;

    // UP2-P01: Full-K shared B=1 & 320-TG / 640-TG high-occupancy routed W2 B=1 helpers
    void encode_b1_shared_w13_fullk_288tg(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const MoeScratchAddrs& scratch) const;

    void encode_b1_shared_w2_fullk_160tg(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const MoeScratchAddrs& scratch) const;

    void encode_b1_w2_320tg_fused_add(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t topk = kTopK) const;

    void encode_b1_w2_640tg_fused_add(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t topk = kTopK) const;

    // UP6-P4 K-outer W2 (L3..L37) B=1 decode dispatchers (NO k_split=27!):
    //   - Primary: N_split_160tg_6sg_fused (0 B partials, 0 extra bar, has_shared==2u/3u)
    //   - Die-proof fallback: N_split_20_1CL_120tg (128 B CL/row, BF16 partials + reduce)
    // Strict Track-A/Track-B isolation: nonzero tau_layer requires cfg.opt_in_moe_w32_skip == true!
    // L0..L2 & L38..L39 automatically fall back to live N-outer B2.
    void encode_kouter_b1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        const MoeSparsePtrs& sparse_ptrs,
        const MoeSparseConfig& cfg,
        uint64_t x_gpu,
        uint64_t chosen_gpu,
        uint64_t rw_gpu,
        uint64_t out_gpu,
        uint32_t has_shared_mode = 2u,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK,
        uint32_t num_experts = kNumExperts) const;

    // UP6-P4 K-outer W2 (L3..L37) batched decode/prefill dispatcher:
    //   - B>1 / B=32: M_cap(beta) hard-capped strictly to m_e in {1,2} (m_e >= 3 -> dense NAX!)
    //   - M=4096 prefill: legal (64,128,32,8) K-outer W2 NAX (<= 32 KiB TGMem, 0 B spill)
    //   - Optional dual-pointer exec_w13_split_nax (W1 BK=512 = 65 exact CLs) if cfg.use_split_w13_nax
    void encode_kouter_batched(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        const MoeSparsePtrs& sparse_ptrs,
        const MoeSparseConfig& cfg,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu = 0ull,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK) const;

    // Encode Regime B (B=2..256) or Regime C (M=257..8192):
    // Supports unified 7-bucket indirect MoE ABI (MR4, BM16_std, BM32, BM48, BM64, BM16_fast, W2_mr1),
    // Direct Zero-Sort M_slots <= 96 MoE (w/ unique_topk_per_tok guard & BM16_fast/std fallback for c>=5),
    // zero-barrier O3B-P2 pipelined SharedW2 (Phase A: Part || W13, Phase B: reduce || W2),
    // and force_nax_no_mr4 (bit3 = kP3FlagForceNaxNoMr4) for NP-5 CED exact invariance!
    void encode_batched(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu = 0ull,
        float swiglu_limit = 10.0f,
        bool poison_inv = false,
        uint32_t topk = kTopK,
        bool allow_direct_m16 = true,
        bool unique_topk_per_tok = true,
        bool opt_in_nondet_moe_combine = false,
        uint32_t forced_atomic_bands = 0u,
        bool force_nax_no_mr4 = false,
        uint32_t pad_bk_w = 64u,
        bool mxfp8_y_sorted_waiver = false) const;

    // Returns exact number of MoE GPU dispatches encoded (excluding emit_shared_w2_fn).
    uint32_t encode_batched_with_shared_w2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu,
        const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
        float swiglu_limit = 10.0f,
        bool poison_inv = false,
        uint32_t topk = kTopK,
        bool allow_direct_m16 = true,
        bool unique_topk_per_tok = true,
        bool opt_in_nondet_moe_combine = false,
        uint32_t forced_atomic_bands = 0u,
        bool force_nax_no_mr4 = false,
        uint32_t pad_bk_w = 64u,
        const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_post_w2_fused_combine_fn = nullptr,
        bool mxfp8_y_sorted_waiver = false) const;

    // Encode per-op W13 FP32 verification (same 5 concurrent buckets, raw FP32 W1 & W3 [M_slots, 2, 2304])
    void encode_w13_fp32_verify(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t h_sorted_fp32_gpu,
        uint64_t out_fp32_gpu,
        uint32_t topk = kTopK) const;

    // Encode per-op W2 FP32 verification (same 5 concurrent buckets, float output before bf16 rounding)
    void encode_w2_fp32_verify(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t hq_unsorted_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t y_sorted_fp32_gpu,
        uint64_t out_fp32_gpu,
        uint32_t topk = kTopK) const;

    // Helper: copy Shared buffer -> Private buffer strictly chunked <= kMaxBlitChunkBytes (2 GiB)
    // to guard against macOS 27.2.1 >4 GiB blit silent zeroing.
    static id<MTLBuffer> copy_to_private_chunked(
        id<MTLDevice> device,
        id<MTLCommandQueue> blit_queue,
        id<MTLBuffer> src);

    uint32_t num_psos_compiled() const { return num_psos_; }
    uint32_t num_psos_total_compiled() const { return num_psos_total_; }
    id<MTLBuffer> fallback_ext_args_buf() const noexcept { return fallback_ext_args_buf_; }
    void register_internal_allocations(id<MTLResidencySet> rset) const {
        if (fallback_ext_args_buf_ != nil && rset != nil) {
            [rset addAllocation:fallback_ext_args_buf_];
        }
    }
    uint32_t num_int8_psos_compiled() const { return num_int8_psos_; }

    // UP1-P08 Track B env-gated TGMem-transient B2->int8_t (OMLX_V41_P3_B2_TGMEM_I8=1)
    bool b2_tgmem_i8_enabled() const { return use_b2_tgmem_i8_; }
    void set_b2_tgmem_i8_enabled(bool enabled) { use_b2_tgmem_i8_ = enabled; }

    // UP1-P12: Cooperative CPU(SME2p1)+GPU(NAX) layer body & deferred combine
    void encode_coop_layer_moe(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu,
        uint64_t cpu_mask_gpu,
        uint64_t doorbell_gpu,
        uint64_t doorbell_args_gpu,
        void*    doorbell_args_cpu,
        uint32_t step_seq,
        const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK,
        bool unique_topk_per_tok = true) const;

    void encode_coop_combine_top6(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t dispatch_args_gpu,
        uint32_t B) const;

    // UP3-P8: B2-folded g64+BF16 (and opt-in g128+BF16) INT8 NAX batched prefill dispatcher
    void encode_batched_int8_nax(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        const MoeInt8ScratchAddrs& i8_scratch,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_bf16_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu = 0ull,
        bool pre_quantized_x_i8 = false,
        uint32_t i8_flags = 0u,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK) const;

    // TB-3 strictly opt-in MoE 3-bit affine g64 Metal 4.1 NAX & tile-unpack dispatch helpers.
    void encode_tb3_q3_g64_unpack(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu,
        uint32_t Nt,
        uint32_t Kt) const;

    void encode_tb3_q3_g64_nax_w13(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu,
        uint32_t M) const;

    void encode_tb3_q3_g64_nax_w2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu,
        uint32_t M) const;

    // Full grouped counting-sort GPU-indirect q3_g64 MoE dispatch (works for ALL B>=1, ZERO CPU sync).
    void encode_tb3_q3_g64_batched_with_shared_w2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer,
        const MoeScratchAddrs& scratch,
        uint64_t grouped_args_gpu,
        uint8_t* grouped_args_cpu,
        uint32_t B,
        uint32_t num_experts,
        uint64_t x_gpu,
        uint64_t topk_ids_gpu,
        uint64_t topk_weights_gpu,
        uint64_t out_gpu,
        uint64_t shared_out_gpu,
        const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
        float swiglu_limit = 10.0f,
        uint32_t topk = kTopK) const;
    id<MTLComputePipelineState> pso_slc_thrash_ro() const { return pso_slc_thrash_ro_; }
    id<MTLComputePipelineState> pso_slc_thrash_dirty() const { return pso_slc_thrash_dirty_; }

    // UP6-TB2 Track B opt-in controls (strictly OFF by default!)
    void set_tb2_options(bool opt_in_p11_7b, bool opt_in_p11_h2_lut, bool opt_in_p12_11b_mid) {
        tb2_p11_7b_enabled_      = opt_in_p11_7b;
        tb2_p11_h2_lut_enabled_  = opt_in_p11_h2_lut;
        tb2_p12_11b_mid_enabled_ = opt_in_p12_11b_mid;
    }
    bool tb2_p11_7b_enabled() const { return tb2_p11_7b_enabled_; }
    bool tb2_p11_h2_lut_enabled() const { return tb2_p11_h2_lut_enabled_; }
    bool tb2_p12_11b_mid_enabled() const { return tb2_p12_11b_mid_enabled_; }

private:
    id<MTLComputePipelineState> pso_count_bucket_    = nil;
    id<MTLComputePipelineState> pso_count_bucket_coop_= nil;
    id<MTLComputePipelineState> pso_ring_doorbell_   = nil;
    id<MTLComputePipelineState> pso_direct_m16_build_= nil;
    id<MTLComputePipelineState> pso_scatter_         = nil;
    id<MTLComputePipelineState> pso_scatter_gather_x_= nil;
    id<MTLComputePipelineState> pso_combine_         = nil;
    id<MTLComputePipelineState> pso_slc_thrash_ro_   = nil;
    id<MTLComputePipelineState> pso_slc_thrash_dirty_= nil;

    // Regime A (B=1): [mode 0=C4 fast, 1=B2_14S2, 2=C4 ext, 3=B2_RegBM_M2_O1, 4=B1_RegBM_M2_O1, 5=B2_BaseNt, 6=B2_BaseRow2Bit]
    id<MTLComputePipelineState> pso_b1_w13_[7]    = {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_b1_w2_12sg_[7]= {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_b1_w2_160_[7] = {nil, nil, nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_b1_sh_w13_    = nil;
    id<MTLComputePipelineState> pso_b1_sh_w2_     = nil;
    id<MTLComputePipelineState> pso_b1_final_add_ = nil;
    // UP2-P01: Full-K shared B=1 & 320-TG / 640-TG routed W2 B=1 ([0]=C4, [1]=B2, [2]=C4_ext)
    id<MTLComputePipelineState> pso_b1_sh_w13_fullk_ = nil;
    id<MTLComputePipelineState> pso_b1_sh_w2_fullk_  = nil;
    id<MTLComputePipelineState> pso_b1_w2_320_[3]    = {nil, nil, nil};
    id<MTLComputePipelineState> pso_b1_w2_640_[3]    = {nil, nil, nil};

    // Regime B & C: [mode 0..6][bucket 0..9 = kP3NumBuckets]
    id<MTLComputePipelineState> pso_w13_[7][kP3NumBuckets]      = {{nil}};
    id<MTLComputePipelineState> pso_w2_[7][kP3NumBuckets]       = {{nil}};
    id<MTLComputePipelineState> pso_w2_atomic_[5][kP3NumBuckets]= {{nil}};
    // UP6-P3: padded BK=64 warp-coalesced remap PSOs [b2_m: 0=b2, 1=basent, 2=baser][pad: 0=66, 1=68, 2=72][bm: 0=32, 1=48, 2=64]
    id<MTLComputePipelineState> pso_w13_pad_[3][3][3]           = {{{nil}}};
    id<MTLComputePipelineState> pso_w2_pad_[3][3][3]            = {{{nil}}};
    // UP6-TB3: MXFP8 y_sorted waiver W2 PSOs [mode: 0=c4, 1=b2, 2=c4_ext][bucket: 0..4]
    id<MTLComputePipelineState> pso_w2_mxfp8_[3][5]             = {{nil}};
    // NP-7 (RT1-D2-19): B2_rf2x_naive strictly at M >= 8192 burst (BM=64, bucket 4; pruned at M=4096)
    id<MTLComputePipelineState> pso_w13_b2_64_rf2x_             = nil;
    id<MTLComputePipelineState> pso_w2_b2_64_rf2x_              = nil;
    id<MTLComputePipelineState> pso_w13_fp32_[7][kP3NumBuckets] = {{nil}};
    id<MTLComputePipelineState> pso_w2_fp32_[7][kP3NumBuckets]  = {{nil}};
    id<MTLComputePipelineState> pso_atomic_zero_band_ = nil;
    id<MTLComputePipelineState> pso_atomic_cast_band_ = nil;
    id<MTLComputePipelineState> pso_scatter_hq_     = nil;
    id<MTLComputePipelineState> pso_poison_inv_     = nil;
    id<MTLComputePipelineState> pso_unsort_w13_fp32_= nil;
    id<MTLComputePipelineState> pso_combine_fp32_   = nil;

    // UP1-P06/P07/P08/P10: HyTiS W13, Direct-X W13, B2->i8 TGMem, D4-3 & SoA MXFP8
    id<MTLComputePipelineState> pso_w13_hytis_bulk_[3][4] = {{nil}};
    id<MTLComputePipelineState> pso_w13_hytis_res_[3]     = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_dx_[3][2]         = {{nil}};
    id<MTLComputePipelineState> pso_w13_b2_i8_[5]         = {nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_b2_i8_[5]          = {nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_d43_[3]           = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_d43_soa_[3]       = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_optc_soa_[3]       = {nil, nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_d43_verify_map_ = nil;

    // UP2-P02 & UP2-P03: MR2, Persistent W2, 32-TG hist/scan_scatter, BM8, tail64_nsg8, 2x(BN=64), bf4, bf16xi8, fused mHC combine
    id<MTLComputePipelineState> pso_hist_32tg_              = nil;
    id<MTLComputePipelineState> pso_scan_scatter_32tg_      = nil;
    id<MTLComputePipelineState> pso_combine_mhc_post_only_  = nil;
    id<MTLComputePipelineState> pso_combine_mhc_norm_only_  = nil;
    [[maybe_unused]] id<MTLComputePipelineState> pso_w13_mr2_[3]             = {nil, nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_mr2_[3]              = {nil, nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_persist_mr1_[3]      = {nil, nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_persist_mixed_c4_[3] = {nil, nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_persist_mixed_c8_[3] = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_bm8_bk32_[3]        = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_bm8_bk32_[3]         = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_bm8_bk64_[3]        = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_bm8_bk64_[3]         = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_tail64_nsg8_[3]     = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_tail64_nsg8_[3]      = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_2bn64_[3][3]        = {{nil}};
    id<MTLComputePipelineState> pso_w2_2bn64_[3][3]         = {{nil}};
    id<MTLComputePipelineState> pso_w13_bf4_[3][3]          = {{nil}};
    id<MTLComputePipelineState> pso_w2_bf4_[3][3]           = {{nil}};
    id<MTLComputePipelineState> pso_w13_bm32_bk32_[3]       = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_bm32_bk32_[3]        = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w13_bf16_i8_[3]         = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_bf16_i8_[3]          = {nil, nil, nil};
    id<MTLComputePipelineState> pso_w2_bf16_i8_bfstage_[3]  = {nil, nil, nil};
    id<MTLBuffer> fallback_ext_args_buf_                    = nil;

    // UP3-P8: B2-folded g64+BF16 (+ opt-in g128+BF16) INT8 NAX PSOs
    id<MTLComputePipelineState> pso_i8_stage_a_g64_     = nil;
    id<MTLComputePipelineState> pso_i8_stage_a_g128_    = nil;
    id<MTLComputePipelineState> pso_i8_w13_bk64_[4]     = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w2_bk64_[4]      = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w13_bk32_tga_[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w2_bk32_tga_[4]  = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w13_g128_[4]     = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w2_g128_[4]      = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_i8_w13_mreuse2_     = nil;
    id<MTLComputePipelineState> pso_i8_w13_mr4_         = nil;
    id<MTLComputePipelineState> pso_i8_w2_mr4_          = nil;

    // TB-3 strictly opt-in q3_g64 PSOs (0 B AGX3 spill; invoked only when --opt-in-moe-q3-g64).
    id<MTLComputePipelineState> pso_tb3_q3_unpack_       = nil;
    id<MTLComputePipelineState> pso_tb3_q3_nax_w13_      = nil;
    id<MTLComputePipelineState> pso_tb3_q3_nax_w2_       = nil;
    id<MTLComputePipelineState> pso_tb3_q3_scatter_all_  = nil;
    id<MTLComputePipelineState> pso_tb3_q3_build_tiles_  = nil;
    id<MTLComputePipelineState> pso_tb3_q3_w13_grouped_  = nil;
    id<MTLComputePipelineState> pso_tb3_q3_w2_grouped_   = nil;


    // UP6-P4 K-outer W2 + base_nt_1b + 14K2 PSOs ([0]=Track-A Tier-0 Hq==0, [1]=Track-B opt-in tau>0)
    id<MTLComputePipelineState> pso_p4_b1_160tg_[2]     = {nil, nil};
    id<MTLComputePipelineState> pso_p4_b1_120tg_[2]     = {nil, nil};
    id<MTLComputePipelineState> pso_p4_b1_reduce_bf16_  = nil;
    id<MTLComputePipelineState> pso_p4_count_bucket_    = nil;
    id<MTLComputePipelineState> pso_p4_w2_m2_[2]        = {nil, nil};
    id<MTLComputePipelineState> pso_p4_w2_nax_[4]       = {nil, nil, nil, nil}; // BM 16,32,48,64
    [[maybe_unused]] id<MTLComputePipelineState> pso_p4_w2_nax_fp32_[4]  = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_p4_w13_split_b2_[4] = {nil, nil, nil, nil}; // BM 16,32,48,64
    id<MTLComputePipelineState> pso_p4_active_k_        = nil;


    // UP6-TB2 Track B Opt-In PSOs (strictly OFF by default):
    //   P11-7b: [0] = simd_shuffle(kP11_lut, q/r), [1] = constant half2[128]
    //   P12-11b: Zero-Stitch 60-CL Split-Plane (7,680 B exact)
    id<MTLComputePipelineState> pso_b1_w13_tb2_p11_[2]     = {nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_b1_w2_tb2_p11_160_[2]  = {nil, nil};
    id<MTLComputePipelineState> pso_b1_w13_tb2_p12_        = nil;
    [[maybe_unused]] id<MTLComputePipelineState> pso_b1_w2_tb2_p12_160_     = nil;
    [[maybe_unused]] id<MTLComputePipelineState> pso_w13_mr4_tb2_p11_[2]    = {nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_mr4_tb2_p11_[2]     = {nil, nil};
    [[maybe_unused]] id<MTLComputePipelineState> pso_w13_mr4_tb2_p12_       = nil;
    [[maybe_unused]] id<MTLComputePipelineState> pso_w2_mr4_tb2_p12_        = nil;

    bool     tb2_p11_7b_enabled_      = false;
    bool     tb2_p11_h2_lut_enabled_  = false;
    bool     tb2_p12_11b_mid_enabled_ = false;
    bool     use_b2_tgmem_i8_         = false;
    uint32_t num_psos_       = 0u;
    uint32_t num_psos_total_ = 0u;
    uint32_t num_int8_psos_  = 0u;
};

// TB-3 strictly opt-in q3_g64 grouped counting-sort GPU-indirect verification runner (exercises
// p3_tb3_q3_g64_scatter_all_x, p3_tb3_q3_g64_build_m16_tiles, w13_grouped, w2_grouped, combine).
bool run_tb3_q3_g64_grouped_gpu_verify(
    const std::string& metal41_root_dir,
    uint32_t B,
    uint32_t num_experts,
    uint32_t topk,
    const uint16_t* w1_bf16,
    const uint16_t* w3_bf16,
    const uint16_t* w2_bf16,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_weights,
    float swiglu_limit,
    double& out_rel_l2,
    double& out_max_abs_err,
    double& out_gpu_ms,
    std::string& out_error);

// TB-3 strictly opt-in q3_g64 Metal 4.1 GPU verification runner (tile unpack + NAX W13/W2).
bool run_tb3_q3_g64_gpu_verify(
    const std::string& metal41_root_dir,
    bool is_w2,
    uint32_t M,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    const float* rw,
    float swiglu_limit,
    uint64_t& out_unpack_bit_mismatches,
    double& out_nax_rel_l2,
    double& out_nax_max_abs_err,
    double& out_gpu_ms,
    std::string& out_error);

} // namespace omlx::v41::moe
#endif // __OBJC__

// ============================================================================
// C ABI FOR PYTHON / RUNTIME CALLERS (libomlx_v41_p3_moe.dylib)
// ============================================================================
#ifdef __cplusplus
extern "C" {
#endif

typedef struct V41P3Context V41P3Context;

struct V41P3ScaleStatsC {
    uint64_t total_scales;
    uint64_t c4_outside_count;
    uint64_t b2_escape_count;
    uint8_t  min_sc;
    uint8_t  max_sc;
    uint8_t  distinct_count;
    uint8_t  tgbf16_safe_2_252;
    uint8_t  recommended_mode; // 0=C4, 1=B2
    uint8_t  _pad[3];
};

struct V41P3BenchResultC {
    double   median_1l_ms;
    double   min_1l_ms;
    double   median_40l_ms;
    double   min_40l_ms;
    double   effective_gbps;
    double   effective_tflops;
    uint32_t unique_experts;
    uint32_t status; // 0 = OK
};

V41P3Context* v41_p3_create(const char* metal41_root_dir, char* err_buf, size_t err_buf_len);
void          v41_p3_destroy(V41P3Context* ctx);
uint32_t      v41_p3_pso_count(const V41P3Context* ctx);
uint32_t      v41_p3_pso_total_count(const V41P3Context* ctx);

void v41_p3_analyze_scales(
    const uint8_t* scales,
    size_t count,
    uint8_t c4_exp_base,
    uint8_t high_kv_mode,
    struct V41P3ScaleStatsC* out_stats);

uint64_t v41_p3_pack_w13_c4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base);

uint64_t v41_p3_pack_w2_c4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base);

void v41_p3_unpack_w13_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t c4_exp_base);

void v41_p3_unpack_w2_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t c4_exp_base);

uint64_t v41_p3_pack_w13_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes);

uint64_t v41_p3_pack_w2_b2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes);

// O3B-P6: Pack B2 tiles + 14S2 2-level Sparse Expert-to-Row Directory (B2SparseDirHeader + B2SparseRowEntry)
uint64_t v41_p3_pack_w13_b2_sparse_dir(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes);

uint64_t v41_p3_pack_w2_b2_sparse_dir(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes);

// UP2-P3 parameterized B2 scale_base helpers (base in [2..249], L36..L39.W2 opt_b2_base = 120)
uint8_t v41_p3_select_optimal_b2_base(
    const uint8_t* scales,
    size_t count,
    uint8_t min_base,
    uint8_t max_base);

uint64_t v41_p3_pack_w13_b2_sparse_dir_base(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes,
    uint8_t scale_base);

uint64_t v41_p3_pack_w2_b2_sparse_dir_base(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes,
    uint8_t scale_base);

void v41_p3_unpack_w13_b2_base(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t scale_base);

void v41_p3_unpack_w2_b2_base(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t scale_base);

// UP2-P3 full-featured single-layer GPU runner (drives ext_flags, 2xBN64, BM8, BM32_BK32,
// BM64_tail64 NSG=8, D3_bf4, bf16xi8, scan_scatter_32tg, counts_32 zeroing, & combine+mhc_post_only).
int v41_p3_run_single_layer_up2(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint32_t ext_flags,
    uint32_t two_bn64_min_nt_b,
    uint8_t allow_direct_m16,
    uint8_t unique_topk_per_tok,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    const uint16_t* mhc_h_old_bf16,
    const float*    mhc_post_in,
    const float*    mhc_comb_in,
    uint16_t* out_bf16,
    uint16_t* out_mhc_h_new_bf16,
    uint32_t* out_counts32_u32, // optional [384 * 32] readback to prove 48 KiB zeroing
    double* out_gpu_ms);

// Extended Option 3B single-layer runner: supports arbitrary topk (e.g. 3 for DSpark MTP / 6 for target),
// split C4 bases (c4_exp_base_w13 != c4_exp_base_w2), Direct Zero-Sort M<=16 toggle, and 14S2/14B2 CSR blobs.
int v41_p3_run_single_layer_ext(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,       // 0=C4, 1=B2
    uint8_t c4_exp_base_w13,  // e.g. 113 target or 109 MTP
    uint8_t c4_exp_base_w2,   // 0 => same as w13; e.g. 112 MTP L2
    uint8_t allow_direct_m16, // 1=Direct Zero-Sort M<=16, 0=force 5-bucket counting sort
    uint8_t use_b1_160tg,     // 1=use 160-TG 6-SG W2 at B=1, 0=12-SG W2
    float swiglu_limit,
    const uint16_t* x_bf16,   // [B, 5120]
    const uint32_t* topk_ids, // [B, topk]
    const float* topk_w,      // [B, topk]
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16, // optional [B, 5120] fused add in batched combine
    uint16_t* out_bf16,       // [B, 5120]
    double* out_gpu_ms);

void v41_p3_free_buf(void* ptr);

void v41_p3_unpack_w13_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8);

void v41_p3_unpack_w2_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8);

// Execute a full single MoE layer on Metal 4.1 GPU (Regime A B=1 or Regime B/C B=2..8192)
// in C4 (scale_mode=0) or B2 (scale_mode=1) and return BF16 output [B, 5120] as uint16_t.
// Optional shared expert weights (when B==1 and shared_w1_fp8 != nullptr) run concurrently!
int v41_p3_run_single_layer(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,       // 0=C4, 1=B2
    uint8_t c4_exp_base,      // default 113
    float swiglu_limit,       // default 10.0f
    const uint16_t* x_bf16,   // [B, 5120]
    const uint32_t* topk_ids, // [B, 6]
    const float* topk_w,      // [B, 6]
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint8_t*  sh_w1_fp8, const uint8_t* sh_s1_2d,
    const uint8_t*  sh_w3_fp8, const uint8_t* sh_s3_2d,
    const uint8_t*  sh_w2_fp8, const uint8_t* sh_s2_2d,
    uint16_t* out_bf16,       // [B, 5120]
    double* out_gpu_ms);

// Per-op FP32 W13 verification across all 5 concurrent MTL4 buckets (MR4 + BM16/32/48/64)
// outputting exact FP32 [B * 6, 2, 2304] (W1 gate + W3 up) before SwiGLU/bf16 rounding to prove RelL2 <= 1e-6 vs FP64.
int v41_p3_run_w13_fp32(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,
    uint8_t c4_exp_base,
    const uint16_t* x_bf16,    // [B, 5120]
    const uint32_t* topk_ids,  // [B, 6]
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    float* out_fp32);          // [B * 6, 2, 2304]

// Per-op FP32 W2 verification across all 5 concurrent MTL4 buckets (MR4 + BM16/32/48/64)
// outputting exact FP32 combined [B, 5120] before bf16 rounding to prove RelL2 <= 1e-6 vs FP64.
int v41_p3_run_w2_fp32(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,
    uint8_t c4_exp_base,
    const uint16_t* hq_bf16,  // [B * 6, 2304]
    const uint32_t* topk_ids, // [B, 6]
    const uint32_t* w2_tiles, size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,   size_t w2_csr_bytes,
    float* out_fp32);

// Cold-40L pipelined B=1 benchmark (4.379 GB C4 Routed + 1.417 GB 2D Shared = 5.796 GB >> SLC)
int v41_p3_bench_b1_cold40l(
    V41P3Context* ctx,
    uint8_t with_shared_concurrent,
    struct V41P3BenchResultC* out_res);

// Full 384-expert Zipfian benchmark for B=256, M=2048, M=4096, M=8192
// using Zero-CPU-Sync GPU counting-sort + barrier-free concurrent MTL4 specialized PSOs.
// Always uses 14S2 sparse dir for B2 mode (scale_mode in {1, 4, 5}).
int v41_p3_bench_zipfian(
    V41P3Context* ctx,
    uint32_t B,
    double zipf_alpha,
    uint8_t scale_mode, // 0=C4, 1=B2 fixed, 4=B2 base_nt, 5=B2 base_r
    uint32_t seed,
    struct V41P3BenchResultC* out_res);

// TB-4 Opt-In Atomic W2 single-layer runner (OFF when opt_in_nondet_moe_combine == 0)
int v41_p3_run_single_layer_tb4(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint8_t allow_direct_m16,
    uint8_t opt_in_nondet_moe_combine, // 0 = deterministic Track A, 1 = TB-4 atomic W2
    uint32_t forced_atomic_bands,      // 0 = auto (1 for M<=1024, 2 for M<=4096, 4 for M<=8192)
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    uint16_t* out_bf16,
    double* out_gpu_ms,
    uint32_t* out_bands_used);

// TB-4 Live Cold-SLC-Flushed Randomized Interleaved A/B Benchmark (Deterministic vs B_n=1 vs B_n=2)
struct V41P3Tb4SlcAbResultC {
    double   det_median_ms;
    double   det_min_ms;
    double   atomic_b1_median_ms;
    double   atomic_b1_min_ms;
    double   atomic_b2_median_ms;
    double   atomic_b2_min_ms;
    double   b1_rmse;
    double   b1_max_abs;
    double   b1_rel_l2;
    double   b2_rmse;
    double   b2_max_abs;
    double   b2_rel_l2;
    uint64_t det_repeat_bit_diffs;
    uint32_t auto_bands;
    uint32_t status; // 0 = OK
};

int v41_p3_bench_atomic_w2_slc_ab(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    float swiglu_limit,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    uint32_t seed,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    struct V41P3Tb4SlcAbResultC* out_res);

// Extended FIFO-D2-1 shootout harness: 14S2 B2, PAD_BK in {64, 66, 68, 72},
// and clean read-only vs dirty 96 MiB SLC thrash (0=none, 1=readonly_96mb, 2=dirty_96mb).
int v41_p3_bench_zipfian_ex(
    V41P3Context* ctx,
    uint32_t B,
    double zipf_alpha,
    uint8_t scale_mode,
    uint32_t pad_bk_w,
    uint32_t slc_thrash_mode,
    uint32_t seed,
    struct V41P3BenchResultC* out_res);

// UP6-P4 C ABI helpers (pure-CPU safe, zero GPU init required!)
int     v41_p4_c_layer_allows_kouter(uint32_t layer_idx);
uint8_t v41_p4_po_d2_4_ceil_e4m3fn(double x);
float   v41_p4_po_d2_4_bound(float abs_h_pre, float sc_aq, uint8_t col_norm_fp8);
uint64_t v41_p4_pack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* w2_fp4,
    const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    uint8_t* out_col_norms_fp8,
    uint8_t** out_14k2_ptr,
    size_t* out_14k2_bytes,
    uint32_t** out_base_nt_ptr,
    size_t* out_base_nt_words);
int v41_p4_unpack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    const uint8_t* in_scales,
    const uint8_t* in_14k2_blob,
    uint8_t* out_w2_fp4,
    uint8_t* out_s2_u8);

// UP6-TB2 Track B Opt-In C ABI packers/unpackers & PO-D2-5 self-check (strictly OFF by default)
int v41_p3_tb2_verify_po_d2_5(void);

uint64_t v41_p3_pack_w13_p11_7b(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    uint8_t use_spare_codes);

uint64_t v41_p3_pack_w2_p11_7b(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    uint8_t use_spare_codes);

void v41_p3_unpack_w13_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    uint8_t use_spare_codes);

void v41_p3_unpack_w2_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    uint8_t use_spare_codes);

uint64_t v41_p3_pack_w13_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    const uint8_t* spare_320_nibs);

uint64_t v41_p3_pack_w2_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    const uint8_t* spare_320_nibs);

void v41_p3_unpack_w13_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    const uint8_t* spare_320_nibs);

void v41_p3_unpack_w2_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    const uint8_t* spare_320_nibs);

#ifdef __cplusplus
}
#endif
