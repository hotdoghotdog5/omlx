// SPDX-License-Identifier: MIT
// Segregated Track B TB-4: Real Native Dual-ANE T4 (L20..L39) Late-Dense Engine
// Implements B_scaled_fp16_tok_ch FP16 1x1 conv execution split across physical
// Apple M5 Ultra ANE dies 1 and 2 via AppleNeuralEngine.framework + zero-copy IOSurface.
// STRICTLY OFF BY DEFAULT; auto-OFF under CED; a8_prefill permanently rejected.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef __cplusplus

#if defined(__OBJC__)
@protocol MTLBuffer;
@protocol MTLDevice;
#endif

#include "tb4_ane_late_dense_math.h"

namespace v41::tb4 {

struct DualAneBenchResult {
    bool ok = false;
    std::string error;
    uint32_t M = 0u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t seq_bucket = 0u;
    uint32_t non_finite_count = 0u;
    double compile_ms = 0.0;
    double eval_median_ms = 0.0;
    double eval_min_ms = 0.0;
    double ane0_eval_ms = 0.0;
    double ane1_eval_ms = 0.0;
    double rmse_vs_f32 = 0.0;
    double max_abs_vs_f32 = 0.0;
    double rel_l2_vs_f32 = 0.0;
};

class DualAneT4Engine {
public:
    DualAneT4Engine();
    ~DualAneT4Engine();

    DualAneT4Engine(const DualAneT4Engine&) = delete;
    DualAneT4Engine& operator=(const DualAneT4Engine&) = delete;

    // Dynamically loads AppleNeuralEngine.framework and verifies private classes exist.
    // Returns false (with exact reason in err_out) if unavailable — never fabricates active state.
    bool ensure_runtime_ready(std::string& err_out);

    // Executes out_bf16[M, N] = B_scaled_fp16_tok_ch(x_bf16[M, K], W_mxfp8[N, K]) on Dual-ANE dies 1 & 2.
    // Compiles and caches per-(layer_idx, op_id, seq_bucket) split-N FP16 MIL models lazily on first use.
    bool run_linear_bf16(
        uint32_t layer_idx,
        uint32_t op_id,
        const uint16_t* x_bf16,
        const uint8_t* w_fp8,
        const uint8_t* w_s2d,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint16_t* out_bf16,
        std::string& err_out,
        double* out_ane0_ms = nullptr,
        double* out_ane1_ms = nullptr,
        double* out_overlap_ms = nullptr,
        bool* out_dual_die_overlap = nullptr);

    // Executes shared_w1 + shared_w3 on Dual-ANE dies 1 & 2, followed by exact clamped SwiGLU
    // (min(g, lim) * silu * clamp(u, -lim, lim)) + group-32 MXFP8 BF16 act_quant rounding.
    bool run_swiglu_pair_bf16(
        uint32_t layer_idx,
        const uint16_t* x_bf16,
        const uint8_t* w1_fp8,
        const uint8_t* w1_s2d,
        const uint8_t* w3_fp8,
        const uint8_t* w3_s2d,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        float swiglu_limit,
        uint16_t* out_mid_bf16,
        std::string& err_out);

#if defined(__OBJC__)
    // Safe StorageModeShared check wrapper for Metal buffers owned by IntegratedForwardEngine.
    bool run_linear_mtl_shared(
        uint32_t layer_idx,
        uint32_t op_id,
        id<MTLBuffer> x_buf,
        id<MTLBuffer> w_buf,
        id<MTLBuffer> s2d_buf,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        id<MTLBuffer> out_buf,
        std::string& err_out);

    bool run_swiglu_pair_mtl_shared(
        uint32_t layer_idx,
        id<MTLBuffer> x_buf,
        id<MTLBuffer> w1_buf,
        id<MTLBuffer> s1_buf,
        id<MTLBuffer> w3_buf,
        id<MTLBuffer> s3_buf,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        float swiglu_limit,
        id<MTLBuffer> out_mid_buf,
        std::string& err_out);
#endif

    // Unloads all compiled ANE programs and releases all IOSurfaces & temp staging directories.
    void shutdown() noexcept;

    uint64_t compiled_pair_count() const noexcept;
    uint64_t total_eval_pairs() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace v41::tb4

extern "C" {
#endif

// C ABI hooks for pure-CPU parity tests and FIFO live Dual-ANE T4 verification.
int v41_tb4_ane_available(void);

void v41_tb4_dequant_mxfp8_to_f32(
    const uint8_t* w_fp8,
    const uint8_t* scales_u8,
    uint32_t N,
    uint32_t K,
    uint8_t scales_is_2d,
    float* out_f32);

float v41_tb4_round_e4m3_act_quant_host(float a, float sc_f);

float v41_tb4_safe_target_act_peak(uint32_t K, float max_w_row_l1);

void v41_tb4_swiglu_quant_host(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    uint32_t M,
    uint32_t N,
    float swiglu_limit,
    uint16_t* out_mid_bf16);

struct V41Tb4AneBenchResultC {
    uint32_t status;           // 0 = OK
    uint32_t seq_bucket;
    uint32_t non_finite_count;
    uint32_t dies_used;        // Measured concurrent overlap count: 2 if overlapped, else 1
    double   compile_ms;
    double   eval_median_ms;
    double   eval_min_ms;
    double   ane0_eval_ms;
    double   ane1_eval_ms;
    double   eval_overlap_ms;
    double   rmse_vs_f32;
    double   max_abs_vs_f32;
    double   rel_l2_vs_f32;
};

int v41_tb4_ane_t4_bench_linear(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    struct V41Tb4AneBenchResultC* out_res,
    char* err_buf,
    size_t err_buf_cap);

int v41_tb4_ane_t4_bench_swiglu_pair(
    const uint16_t* x_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_s2d,
    const uint8_t* w3_fp8,
    const uint8_t* w3_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float swiglu_limit,
    struct V41Tb4AneBenchResultC* out_res,
    char* err_buf,
    size_t err_buf_cap);

#ifdef __cplusplus
} // extern "C"
#endif
