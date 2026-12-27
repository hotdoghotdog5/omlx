// SPDX-License-Identifier: MIT
// Isolated Native Metal 4.1 wo_b LoRA Dispatcher & Fail-Closed PEFT Safetensors Loader
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#pragma once

#include "../include/v41_metal41_abi.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTL4Compiler;
@protocol MTL4ComputeCommandEncoder;
@protocol MTL4ArgumentTable;
@protocol MTLBuffer;
#endif

namespace omlx::v41::p4 {

// Exact mirror of P4WoBLoraParams in shaders/p4_wo_b_lora.metal (64 B exact).
struct alignas(16) P4WoBLoraParamsHost {
    uint64_t x_ptr;
    uint64_t a_ptr;
    uint64_t b_ptr;
    uint64_t mid_ptr;
    uint64_t y_ptr;
    uint32_t M;
    uint32_t R;
    uint32_t K;
    uint32_t N;
    float    scale;
    uint32_t _pad0;
};
static_assert(sizeof(P4WoBLoraParamsHost) == 64u, "P4WoBLoraParamsHost must be 64 B");

struct WoBLoraLoadReport {
    bool ok = false;
    std::string error;
    std::string adapter_dir;
    uint32_t rank = 0u;
    float alpha = 0.0f;
    float scale = 0.0f;
    uint32_t num_layers = 0u;
    std::vector<uint32_t> layers;
    uint64_t bytes = 0ULL;
};

struct WoBLoraInfo {
    bool loaded = false;
    std::string adapter_dir;
    uint32_t rank = 0u;
    float alpha = 0.0f;
    float scale = 0.0f;
    uint32_t num_layers = 0u;
    std::vector<uint32_t> layers;
    uint64_t bytes = 0ULL;
};

class WoBLoraDispatcher {
public:
    static constexpr uint32_t kWoBK = 8192u;
    static constexpr uint32_t kWoBN = 5120u;
    static constexpr uint32_t kMaxRank = 128u;
    static constexpr uint32_t kSmallMThreshold = 32u;

    WoBLoraDispatcher() = default;
    ~WoBLoraDispatcher();

    WoBLoraDispatcher(const WoBLoraDispatcher&) = delete;
    WoBLoraDispatcher& operator=(const WoBLoraDispatcher&) = delete;

#ifdef __OBJC__
    bool init_pipelines(
        id<MTLDevice> device,
        id<MTL4Compiler> compiler,
        const std::string& shader_path,
        std::string& err_out);

    // Fail-closed loader for PEFT adapter_config.json + adapter_model.safetensors.
    // Converts F32 -> BF16 RNE on CPU and allocates per-layer lora_A/lora_B buffers.
    // Caller must wait for queue4 idle before calling and rebuild Set 12 residency afterward.
    WoBLoraLoadReport load_adapter(
        id<MTLDevice> device,
        const std::string& adapter_dir,
        uint32_t model_num_layers);

    // Populates params struct so caller can push it into ArgRingBump before encoding.
    bool fill_params(
        uint32_t layer_idx,
        uint32_t M,
        uint64_t x_gpu_addr,
        uint64_t y_gpu_addr,
        uint64_t mid_gpu_addr,
        uint64_t mid_bytes_cap,
        P4WoBLoraParamsHost& params_out,
        std::string& err_out) const;

    // Encodes Pass A (wo_a_out @ A^T -> mid_f32) + device barrier + Pass B (y += scale * mid @ B^T).
    // Caller must emit a device barrier after base encode_p4(kWoB) before calling this method.
    bool dispatch_with_params_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint32_t M,
        uint64_t params_gpu_addr,
        std::string& err_out) const;

    std::vector<id<MTLBuffer>> owned_residency_buffers() const;
#endif

    void clear() noexcept;
    void shutdown() noexcept;

    bool has_layer(uint32_t layer_idx) const noexcept {
        return loaded_ && layer_idx < kNumLayers && layer_present_[layer_idx];
    }

    bool is_loaded() const noexcept { return loaded_; }
    uint32_t rank() const noexcept { return rank_; }
    float scale() const noexcept { return scale_; }
    WoBLoraInfo info() const;

private:
    bool pipelines_ready_ = false;
    bool loaded_ = false;
    std::string adapter_dir_;
    uint32_t rank_ = 0u;
    float alpha_ = 0.0f;
    float scale_ = 0.0f;
    uint32_t num_layers_ = 0u;
    uint64_t total_bytes_ = 0ULL;
    std::array<bool, kNumLayers> layer_present_{};
    std::vector<uint32_t> active_layers_;

#ifdef __OBJC__
    id<MTLLibrary> lib_ = nil;
    id<MTLComputePipelineState> pso_a_small_ = nil;
    id<MTLComputePipelineState> pso_a_tiled_ = nil;
    id<MTLComputePipelineState> pso_b_small_ = nil;
    id<MTLComputePipelineState> pso_b_tiled_ = nil;
    std::array<id<MTLBuffer>, kNumLayers> buf_a_{};
    std::array<id<MTLBuffer>, kNumLayers> buf_b_{};
#endif
};

} // namespace omlx::v41::p4
