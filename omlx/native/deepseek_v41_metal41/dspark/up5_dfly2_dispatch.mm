// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 DFlash2 / DFly2 Dispatcher Implementation.

#include "up5_dfly2_dispatch.h"
#include "dspark_pack.h"
#include "../runtime/metal41_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace omlx::v41::up5 {

// ============================================================================
// 1. PURE C++20 HELPERS
// ============================================================================

Up5WavePlan compute_up5_wave_plan(
    uint32_t total_b,
    uint32_t block_size_w,
    uint64_t verify_pool_bf_bytes,
    Up5Dfly2Mode mode,
    bool flowprefill_ckpt_disjoint) noexcept
{
    Up5WavePlan plan{};
    if (!flowprefill_ckpt_disjoint) {
        plan.error = "NP-7 FlowPrefill checkpoint must be disjoint outside Set 24 decode union";
        return plan;
    }
    if (total_b == 0u || block_size_w == 0u) {
        plan.error = "total_b and block_size_w must be >= 1";
        return plan;
    }
    if (mode == kUp5Dfly2Mode2ALegacyAff8HC && block_size_w > kUp5Dfly2LegacyMaxW) {
        plan.error = "DFly2-B6 Mode 2A guard: block_size_w must be <= 16";
        return plan;
    }
    plan.max_b_wave = up5_max_b_wave(verify_pool_bf_bytes);
    if (plan.max_b_wave == 0u) {
        plan.error = "verify_pool_bf_bytes too small (< 655360 B per sequence)";
        return plan;
    }
    // Enforce 2x512 wave-chunking ceiling when B * W > 512!
    const uint32_t row_cap_b = std::max<uint32_t>(1u, kUp5Dfly2WaveMaxChunkRows / block_size_w);
    const uint32_t b_per_wave = std::min<uint32_t>(plan.max_b_wave, row_cap_b);
    uint32_t off = 0u;
    while (off < total_b) {
        const uint32_t cnt = std::min<uint32_t>(b_per_wave, total_b - off);
        plan.chunks.push_back(Up5WaveChunk{off, cnt, cnt * block_size_w});
        off += cnt;
    }
    plan.ok = true;
    return plan;
}

V41InlineRopeParams build_up5_inline_rope_160k_params() noexcept {
    // Reuse canonical repo YaRN 160000 / 65536 / 16 builder (eliminating swapped theta/orig_seq_len bug!).
    return omlx::v41::dspark::build_inline_yarn_rope_params(
        /*rope_theta=*/10000.0f,
        /*compress_rope_theta=*/160000.0f,
        /*original_seq_len=*/65536u,
        /*rope_factor=*/16.0f,
        /*beta_fast=*/32.0f,
        /*beta_slow=*/1.0f);
}

Up5MhcCallSpec build_up5_mhc_call_spec(
    uint32_t m_rows,
    bool is_prefill,
    uint32_t layer_idx,
    bool is_ffn,
    bool is_separate_final_norm,
    bool post,
    bool need_x,
    bool do_quant) noexcept
{
    Up5MhcCallSpec spec{};
    // Construct MhcRegime directly (0 edits to p8!).
    // CRITICAL (RT2-D3-04):
    //   kUp5P8FlagSkipFinalPost (8u) MUST be passed ONLY on the separate post-L2 final_norm call!
    //   NEVER pass 8u on l=2 mHC_ffn (destroys fp/fo/fc!).
    spec.regime = ::v41::p8::select_mhc_regime(
        m_rows, is_prefill, layer_idx, is_ffn, /*skip_logits=*/false);
    spec.regime.post = post && !is_separate_final_norm;
    spec.regime.need_x = need_x;
    spec.regime.skip_final_post = is_separate_final_norm;

    uint32_t flags = 0u;
    if (spec.regime.post) flags |= kUp5P8FlagPost;
    if (spec.regime.need_x) flags |= kUp5P8FlagNeedX;
    if (do_quant) flags |= kUp5P8FlagDoQuant;
    if (is_separate_final_norm) {
        flags |= kUp5P8FlagSkipFinalPost;
    }
    spec.p8_flags = flags;
    return spec;
}

bool validate_up5_dispatch_mode(
    Up5Dfly2Mode mode,
    uint32_t block_size_w,
    float inv_temp,
    float alpha_eff,
    uint32_t cap_taps,
    std::string& error_out)
{
    if (block_size_w == 0u) {
        error_out = "block_size_w must be >= 1";
        return false;
    }
    if (mode == kUp5Dfly2Mode2ALegacyAff8HC && block_size_w > kUp5Dfly2LegacyMaxW) {
        error_out = "Mode 2A (DFly2-B6 legacy Aff8 HC) requires block_size_w <= 16";
        return false;
    }
    if (mode == kUp5Dfly2Mode1CPostHeadDblastShortlist && inv_temp > 0.0f && alpha_eff < 1.30f) {
        error_out = "RT2-D1-07: DBLAST-SL banned for untruncated T > 0 when alpha_eff < 1.30";
        return false;
    }
    if (mode == kUp5Dfly2Mode1BDLoop && cap_taps == 0u) {
        error_out = "Mode 1B D-Loop requires cap_taps >= 1";
        return false;
    }
    return true;
}

// ============================================================================
// 2. METAL 4.1 DISPATCHER IMPLEMENTATION
// ============================================================================

#ifdef __OBJC__

struct Up5Dfly2Dispatcher::Impl {
    bool initialized = false;
    bool pool_bf_dirty = false;
    id<MTLDevice> device = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLResidencySet> residency_set = nil;
    id<MTLLibrary> lib = nil;
    id<MTLBuffer> dummy_buf = nil;          // R10 non-nil 64 B dummy buffer
    id<MTLBuffer> weight_ptrs_buf = nil;    // 768 B Up5Dfly2WeightPtrsV2
    id<MTLBuffer> rope_160k_buf = nil;      // V41InlineRopeParams (160000/65536/16)
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    uint64_t safe_addr(uint64_t addr) const {
        return (addr != 0ULL) ? addr : static_cast<uint64_t>(dummy_buf.gpuAddress);
    }

    id<MTLComputePipelineState> get_pso(const std::string& name, std::string& error_out) const {
        auto it = psos.find(name);
        if (it == psos.end() || it->second == nil) {
            error_out = "Up5Dfly2Dispatcher: missing pipeline " + name;
            return nil;
        }
        return it->second;
    }
};

Up5Dfly2Dispatcher::Up5Dfly2Dispatcher() : impl_(std::make_unique<Impl>()) {}
Up5Dfly2Dispatcher::~Up5Dfly2Dispatcher() = default;

Up5Dfly2InitReport Up5Dfly2Dispatcher::init(
    const std::string& shader_path,
    id<MTLDevice> device,
    id<MTL4Compiler> compiler,
    id<MTLResidencySet> target_residency_set)
{
    Up5Dfly2InitReport rep{};
    if (device == nil) {
        rep.error = "Up5Dfly2Dispatcher::init: nil MTLDevice";
        return rep;
    }
    std::ifstream ifs(shader_path);
    if (!ifs.is_open()) {
        rep.error = "Up5Dfly2Dispatcher::init: cannot open shader " + shader_path;
        return rep;
    }
    const std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::string expanded_src;
    std::string inc_err;
    const std::string base_dir = std::filesystem::path(shader_path).parent_path().string();
    if (!::v41::Metal41Runtime::preprocess_metal_includes(src, base_dir, expanded_src, inc_err)) {
        rep.error = "Up5Dfly2Dispatcher::init: include expansion failed: " + inc_err;
        return rep;
    }
    NSString* ns_src = [NSString stringWithUTF8String:expanded_src.c_str()];
    if (ns_src == nil) {
        rep.error = "Up5Dfly2Dispatcher::init: invalid UTF-8 expanded shader source";
        return rep;
    }

    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;

    NSError* err = nil;
    id<MTLLibrary> lib = nil;
    if (compiler != nil) {
        MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
        ld.name = @"p9_up5_dfly2_q4_draft";
        ld.source = ns_src;
        ld.options = opts;
        lib = [compiler newLibraryWithDescriptor:ld error:&err];
    } else {
        lib = [device newLibraryWithSource:ns_src options:opts error:&err];
    }
    if (lib == nil) {
        rep.error = std::string("Up5Dfly2Dispatcher::init: Metal compile failed: ")
                  + (err ? err.localizedDescription.UTF8String : "unknown");
        return rep;
    }

    impl_->device = device;
    impl_->compiler = compiler;
    impl_->residency_set = target_residency_set;
    impl_->lib = lib;

    // R10 non-nil dummy buffer + Up5Dfly2WeightPtrsV2 (768 B) + inline 160K RoPE buffer
    impl_->dummy_buf = [device newBufferWithLength:128 options:MTLResourceStorageModeShared];
    impl_->weight_ptrs_buf = [device newBufferWithLength:sizeof(Up5Dfly2WeightPtrsV2)
                                                 options:MTLResourceStorageModeShared];
    impl_->rope_160k_buf = [device newBufferWithLength:sizeof(V41InlineRopeParams)
                                               options:MTLResourceStorageModeShared];
    if (impl_->dummy_buf == nil || impl_->weight_ptrs_buf == nil || impl_->rope_160k_buf == nil) {
        rep.error = "Up5Dfly2Dispatcher::init: failed to allocate ABI/dummy buffers";
        return rep;
    }
    std::memset(impl_->dummy_buf.contents, 0, 128);
    std::memset(impl_->weight_ptrs_buf.contents, 0, sizeof(Up5Dfly2WeightPtrsV2));
    const V41InlineRopeParams rp = build_up5_inline_rope_160k_params();
    std::memcpy(impl_->rope_160k_buf.contents, &rp, sizeof(rp));

    if (target_residency_set != nil) {
        [target_residency_set addAllocation:impl_->dummy_buf];
        [target_residency_set addAllocation:impl_->weight_ptrs_buf];
        [target_residency_set addAllocation:impl_->rope_160k_buf];
        [target_residency_set commit];
    }

    static const char* kKernelNames[] = {
        "p9_up5_dfly2_abi_smoke",
        "p9_up5_dfly2_block_gate_tanh",
        "p9_up5_dense_aff8_g64",
        "p9_up5_dense_aff8_g64_gemv",
        "p9_up5_dfly2_block_attn_bm32_v2",
        "p9_up5_dfly2_block_attn_bm16_v2_ds64",
        "p9_up5_dfly2_block_attn_bm16_v2_ds32",
        "p9_up5_dfly2_acorr_bm16_v2_ds64",
        "p9_up5_dfly2_acorr_bm16_v2_ds32",
        "p9_up5_dfly2_rmsnorm_bf16",
        "p9_up5_dfly2_save_anc_and_fuse_bf16",
        "p9_up5_dfly2_post_head_c3star_lc",
        "p9_up5_dfly2_dblast_k4_online_lse",
    };

    for (const char* kname : kKernelNames) {
        NSString* ns_k = [NSString stringWithUTF8String:kname];
        id<MTLComputePipelineState> pso = nil;
        if (compiler != nil) {
            MTL4LibraryFunctionDescriptor* fdesc = [MTL4LibraryFunctionDescriptor new];
            fdesc.library = lib;
            fdesc.name = ns_k;
            MTL4ComputePipelineDescriptor* pdesc = [MTL4ComputePipelineDescriptor new];
            pdesc.computeFunctionDescriptor = fdesc;
            pso = [compiler newComputePipelineStateWithDescriptor:pdesc compilerTaskOptions:nil error:&err];
        } else {
            id<MTLFunction> fn = [lib newFunctionWithName:ns_k];
            if (fn != nil) {
                pso = [device newComputePipelineStateWithFunction:fn error:&err];
            }
        }
        if (pso == nil) {
            rep.error = std::string("Up5Dfly2Dispatcher::init: PSO failed for ") + kname
                      + ": " + (err ? err.localizedDescription.UTF8String : "not found");
            return rep;
        }
        impl_->psos[kname] = pso;
        rep.kernel_count += 1u;
        const uint64_t tg_sz = static_cast<uint64_t>(pso.staticThreadgroupMemoryLength);
        rep.max_static_tgmem_bytes = std::max(rep.max_static_tgmem_bytes, tg_sz);
        if (tg_sz > 16384ULL) {
            rep.error = std::string("Up5Dfly2Dispatcher::init: kernel ") + kname
                      + " exceeds 16,384 B TGMem limit (" + std::to_string(tg_sz) + " B)";
            return rep;
        }
    }

    impl_->initialized = true;
    rep.ok = true;
    return rep;
}

void Up5Dfly2Dispatcher::reset() noexcept {
    impl_->initialized = false;
    impl_->pool_bf_dirty = false;
    impl_->psos.clear();
    impl_->lib = nil;
    impl_->dummy_buf = nil;
    impl_->weight_ptrs_buf = nil;
    impl_->rope_160k_buf = nil;
    impl_->residency_set = nil;
    impl_->compiler = nil;
    impl_->device = nil;
}

bool Up5Dfly2Dispatcher::is_initialized() const noexcept { return impl_->initialized; }
id<MTLBuffer> Up5Dfly2Dispatcher::dummy_buffer() const { return impl_->dummy_buf; }
id<MTLBuffer> Up5Dfly2Dispatcher::weight_ptrs_buffer() const { return impl_->weight_ptrs_buf; }
id<MTLBuffer> Up5Dfly2Dispatcher::inline_rope_160k_buffer() const { return impl_->rope_160k_buf; }

id<MTLComputePipelineState> Up5Dfly2Dispatcher::pipeline(const std::string& name) const {
    auto it = impl_->psos.find(name);
    return (it == impl_->psos.end()) ? nil : it->second;
}

bool Up5Dfly2Dispatcher::set_weight_ptrs_v2(const Up5Dfly2WeightPtrsV2& ptrs, std::string& error_out) {
    if (!impl_->initialized || impl_->weight_ptrs_buf == nil) {
        error_out = "Up5Dfly2Dispatcher::set_weight_ptrs_v2: not initialized";
        return false;
    }
    if (ptrs.dfly2_mode == static_cast<uint32_t>(kUp5Dfly2Mode2ALegacyAff8HC) &&
        ptrs.block_size > kUp5Dfly2LegacyMaxW) {
        error_out = "DFly2-B6 Mode 2A guard: block_size must be <= 16";
        return false;
    }
    if ((ptrs.flags & kUp5FlagDsparkFbOk) != 0u && ptrs.cap_taps < 3u) {
        error_out = "DSpark 3-tap fallback forbidden when cap_taps < 3";
        return false;
    }
    std::memcpy(impl_->weight_ptrs_buf.contents, &ptrs, sizeof(Up5Dfly2WeightPtrsV2));
    return true;
}

bool Up5Dfly2Dispatcher::pool_bf_dirty() const noexcept { return impl_->pool_bf_dirty; }
void Up5Dfly2Dispatcher::set_pool_bf_dirty(bool dirty) noexcept { impl_->pool_bf_dirty = dirty; }

bool Up5Dfly2Dispatcher::bind_step_scratch(
    id<MTL4ArgumentTable> at,
    uint64_t step_scratch_gpu_addr,
    uint32_t buffer_index,
    std::string& error_out)
{
    if (!impl_->initialized || at == nil) {
        error_out = "bind_step_scratch: dispatcher or argument table nil";
        return false;
    }
    if (step_scratch_gpu_addr != 0ULL && (step_scratch_gpu_addr & 127ULL) != 0ULL) {
        error_out = "bind_step_scratch: Up5Dfly2StepScratch must be 128-B aligned";
        return false;
    }
    [at setAddress:impl_->safe_addr(step_scratch_gpu_addr) atIndex:buffer_index];
    return true;
}

bool Up5Dfly2Dispatcher::encode_block_gate_tanh(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    uint32_t num_heads,
    uint32_t b_wave,
    std::string& error_out)
{
    id<MTLComputePipelineState> pso = impl_->get_pso("p9_up5_dfly2_block_gate_tanh", error_out);
    if (pso == nil || enc4 == nil || at == nil || num_heads == 0u || b_wave == 0u) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    [enc4 dispatchThreadgroups:MTLSizeMake(num_heads, b_wave, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool Up5Dfly2Dispatcher::encode_dense_aff8_g64(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    uint32_t M,
    uint32_t N,
    bool swiglu_pair,
    std::string& error_out)
{
    if (enc4 == nil || at == nil || M == 0u || N == 0u) {
        error_out = "encode_dense_aff8_g64: invalid args";
        return false;
    }
    const bool use_gemv = (!swiglu_pair && M <= 8u);
    id<MTLComputePipelineState> pso = impl_->get_pso(
        use_gemv ? "p9_up5_dense_aff8_g64_gemv" : "p9_up5_dense_aff8_g64", error_out);
    if (pso == nil) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    if (use_gemv) {
        [enc4 dispatchThreadgroups:MTLSizeMake(N, M, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const MTLSize grid = MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1);
        [enc4 dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
}

bool Up5Dfly2Dispatcher::encode_block_attn_v2(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    uint32_t num_heads,
    uint32_t d_splits,
    uint32_t b_wave,
    uint32_t n_q,
    bool is_acorr,
    bool prefer_ds32,
    std::string& error_out)
{
    if (enc4 == nil || at == nil || num_heads == 0u || b_wave == 0u) {
        error_out = "encode_block_attn_v2: invalid args";
        return false;
    }
    if (d_splits != 1u && d_splits != 2u && d_splits != 4u) {
        error_out = "encode_block_attn_v2: D-split must be 1, 2, or 4 (Split-K acorr forbidden!)";
        return false;
    }
    const char* kname = nullptr;
    if (is_acorr) {
        kname = prefer_ds32 ? "p9_up5_dfly2_acorr_bm16_v2_ds32" : "p9_up5_dfly2_acorr_bm16_v2_ds64";
    } else if (n_q > 16u) {
        kname = "p9_up5_dfly2_block_attn_bm32_v2";
    } else {
        kname = prefer_ds32 ? "p9_up5_dfly2_block_attn_bm16_v2_ds32" : "p9_up5_dfly2_block_attn_bm16_v2_ds64";
    }
    id<MTLComputePipelineState> pso = impl_->get_pso(kname, error_out);
    if (pso == nil) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    [enc4 dispatchThreadgroups:MTLSizeMake(num_heads, d_splits, b_wave)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool Up5Dfly2Dispatcher::encode_save_anc_and_fuse(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    uint32_t M,
    std::string& error_out)
{
    id<MTLComputePipelineState> pso = impl_->get_pso("p9_up5_dfly2_save_anc_and_fuse_bf16", error_out);
    if (pso == nil || enc4 == nil || at == nil || M == 0u) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool Up5Dfly2Dispatcher::encode_rmsnorm_bf16(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    uint32_t M,
    std::string& error_out)
{
    id<MTLComputePipelineState> pso = impl_->get_pso("p9_up5_dfly2_rmsnorm_bf16", error_out);
    if (pso == nil || enc4 == nil || at == nil || M == 0u) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool Up5Dfly2Dispatcher::encode_post_head(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint64_t params_gpu_addr,
    const Up5PostHeadParams& p,
    std::string& error_out)
{
    if (enc4 == nil || at == nil || p.M == 0u) {
        error_out = "encode_post_head: invalid args";
        return false;
    }
    const auto mode = static_cast<Up5Dfly2Mode>(p.mode);
    if (mode == kUp5Dfly2Mode1CPostHeadDblastShortlist && p.inv_temp > 0.0f && p.alpha_eff < 1.30f) {
        error_out = "RT2-D1-07: DBLAST-SL banned when T > 0 and alpha_eff < 1.30";
        return false;
    }
    const bool is_dblast = (mode == kUp5Dfly2Mode1CPostHeadDblastK4 ||
                            mode == kUp5Dfly2Mode1CPostHeadDblastShortlist);
    id<MTLComputePipelineState> pso = impl_->get_pso(
        is_dblast ? "p9_up5_dfly2_dblast_k4_online_lse" : "p9_up5_dfly2_post_head_c3star_lc",
        error_out);
    if (pso == nil) return false;
    [enc4 setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(params_gpu_addr) atIndex:0];
    [enc4 setArgumentTable:at];
    if (is_dblast) {
        [enc4 dispatchThreadgroups:MTLSizeMake(p.M, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const uint32_t col_blks = (p.rank + 255u) / 256u;
        [enc4 dispatchThreadgroups:MTLSizeMake(col_blks, p.M, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

#endif // __OBJC__

} // namespace omlx::v41::up5
