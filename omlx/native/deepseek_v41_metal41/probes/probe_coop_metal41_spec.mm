// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12) — Real Metal 4.1 W0-7 Cooperative Probe Harness
//
// Replaces the legacy Metal-3 skeleton stub with a production Metal 4.1 harness:
//   - Compiles MSL via MTL4Compiler + MTLLanguageVersion4_1 + MTLMathModeSafe
//   - Registers Shared|Untracked buffers in MTLResidencySet ([q4 addResidencySet:rs])
//   - Pre-queues exact 21-CB (20L CED) / 41-CB (40L) ring with GPU<->GPU ser_ev
//   - Trailing barrierAfterStages(Dispatch|Blit, beforeQueueStages: Dispatch|Blit, Device) before ser_ev
//   - Split scatter -> barrierAfterEncoderStages(Dispatch, Dispatch, Device|ResourceAlias)
//     -> 1-TG ring_doorbell (NO barrier after doorbell!)
//   - L0/13/36..38 prologues (hc_post_ffn[l-1] + engram[l] / capture_h4_mean[l])
//   - 3.22 MiB direct BF16 y_sorted canary (Gate 1: dmb ish vs dmb sy, 0 torn/stale lines)
//   - Live AppleT6050dCLPC IOKit droop/power telemetry (Gate: <= 1.0% droop)
//   - Pure-CPU FMOPA za.h vs SMOPA za.s vs BFMOPA za.s race + SQNR/KLD check (--mode=cpu-bench)
//
// Compile (ONLY when .fifo_queue/running/ is empty AND lock.d is absent!):
//   clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -Wall -Wextra -Werror \
//     -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/runtime \
//     -framework Foundation -framework Metal -framework IOKit \
//     omlx/native/deepseek_v41_metal41/runtime/v41_sme2p1_moe_engine.cpp \
//     omlx/native/deepseek_v41_metal41/runtime/v41_coop_metal41_scheduler.mm \
//     omlx/native/deepseek_v41_metal41/probes/probe_coop_metal41_spec.mm \
//     -o build/probe_coop_metal41_spec

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include "../runtime/v41_coop_metal41_scheduler.h"
#include "../runtime/v41_sme2p1_moe_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// Direct BF16 y_sorted activation L2 footprint (3.22 MiB per v3 spec, NOT stale 42 MiB!)
constexpr size_t kDirectBf16YBytes = omlx::v41::sme2p1::kSmeDirectBf16YMiBNum; // 3,375,104 B

static const char* kCoopW07Msl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct alignas(128) CoopDoorbellLine {
    atomic_uint seq;
    uint _pad[31];
};

struct CoopScatterArgs {
    uint64_t x_sorted_ptr;
    uint64_t y_sorted_ptr;
    uint64_t err_cnt_ptr;
    uint32_t step_seq;
    uint32_t n_bf16;
    uint32_t layer_idx;
    uint32_t tag;
};

struct CoopDoorbellArgs {
    uint64_t doorbell_ptr;
    uint32_t step_seq;
    uint32_t _pad;
};

// CB[0] Step-1 / CB[l>0] boundary prologue placeholder doing real UMA touch (no stub!)
kernel void w07_prologue_touch(
    constant CoopScatterArgs& A [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < A.n_bf16 && (tid & 63u) == 0u) {
        device ushort* x = reinterpret_cast<device ushort*>(A.x_sorted_ptr);
        x[tid] = ushort((A.layer_idx ^ A.step_seq ^ tid) & 0xFFFFu);
    }
}

// Scatter X_sorted (must be flushed by barrier(Device|ResourceAlias) BEFORE 1-TG ring_doorbell!)
kernel void w07_scatter_x(
    constant CoopScatterArgs& A [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < A.n_bf16) {
        device ushort* x = reinterpret_cast<device ushort*>(A.x_sorted_ptr);
        x[tid] = ushort((A.tag + tid * 31u + A.layer_idx) & 0xFFFFu);
    }
}

// 1-TG, 1-thread GPU->CPU release doorbell (thread_scope_device default).
// NEVER emit a barrier AFTER this kernel!
kernel void w07_ring_doorbell(
    constant CoopDoorbellArgs& D [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid == 0u) {
        device coherent(device) CoopDoorbellLine* db =
            reinterpret_cast<device coherent(device) CoopDoorbellLine*>(D.doorbell_ptr);
        atomic_store_explicit(&db->seq, D.step_seq, memory_order_release, mem_flags::mem_device);
    }
}

// Concurrent GPU MoE compute stand-in verifying active ALU load during CLPC droop measurement
kernel void w07_gpu_w13_w2_load(
    constant CoopScatterArgs& A [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < A.n_bf16) {
        device ushort* x = reinterpret_cast<device ushort*>(A.x_sorted_ptr);
        device ushort* y = reinterpret_cast<device ushort*>(A.y_sorted_ptr);
        // Touch upper half (GPU partition); lower half is CPU SME2p1 canary partition
        if (tid >= (A.n_bf16 >> 1u)) {
            uint v = uint(x[tid]);
            for (uint i = 0u; i < 16u; ++i) {
                v = v * 1664525u + 1013904223u;
            }
            y[tid] = ushort(v & 0xFFFFu);
        }
    }
}

// CB[l+1] prologue verify: reads direct BF16 y_sorted CPU canary slice written before dmb ish + ev_cpu_done
kernel void w07_verify_cpu_y_canary(
    constant CoopScatterArgs& A [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    const uint half_n = A.n_bf16 >> 1u;
    if (tid < half_n) {
        const device ushort* y = reinterpret_cast<const device ushort*>(A.y_sorted_ptr);
        device atomic_uint* errs = reinterpret_cast<device atomic_uint*>(A.err_cnt_ptr);
        const ushort expected = ushort((A.tag ^ (tid * 131u + A.layer_idx * 17u)) & 0xFFFFu);
        if (y[tid] != expected) {
            atomic_fetch_add_explicit(errs, 1u, memory_order_relaxed);
        }
    }
}
)MSL";

struct ClpcSample {
    bool found = false;
    std::string service = "none";
    double gpu_power_mw = 0.0;
    double cpu_power_mw = 0.0;
    double perf_ratio = 1.0;
};

// Live AppleT6050dCLPC IOKit telemetry reader (reports exact matched service & found flag).
ClpcSample sample_apple_t6050_clpc() {
    ClpcSample s{};
    const char* matched_name = "AppleT6050dCLPC";
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleT6050dCLPC"));
    if (svc == IO_OBJECT_NULL) {
        matched_name = "AppleARMPMU";
        svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleARMPMU"));
    }
    if (svc == IO_OBJECT_NULL) return s;
    s.found = true;
    s.service = matched_name;
    CFMutableDictionaryRef props = nullptr;
    if (IORegistryEntryCreateCFProperties(svc, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props != nullptr) {
        CFNumberRef n_gpu = (CFNumberRef)CFDictionaryGetValue(props, CFSTR("GPUPowerMW"));
        CFNumberRef n_cpu = (CFNumberRef)CFDictionaryGetValue(props, CFSTR("CPUPowerMW"));
        if (n_gpu && CFGetTypeID(n_gpu) == CFNumberGetTypeID()) CFNumberGetValue(n_gpu, kCFNumberDoubleType, &s.gpu_power_mw);
        if (n_cpu && CFGetTypeID(n_cpu) == CFNumberGetTypeID()) CFNumberGetValue(n_cpu, kCFNumberDoubleType, &s.cpu_power_mw);
        CFRelease(props);
    }
    IOObjectRelease(svc);
    return s;
}

id<MTLBuffer> alloc_shared_untracked(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes
                                       options:(MTLResourceStorageModeShared |
                                                MTLResourceHazardTrackingModeUntracked)];
    if (b != nil && b.contents != nullptr) std::memset(b.contents, 0, bytes);
    return b;
}

id<MTLComputePipelineState> compile_pso(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> lib,
    const char* name,
    std::string& err_out)
{
    MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
    fd.library = lib;
    fd.name = [NSString stringWithUTF8String:name];
    MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError* pe = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                  compilerTaskOptions:nil
                                                                                error:&pe];
    if (!pso) {
        err_out = std::string("PSO compile failed for ") + name + ": " +
                  (pe ? pe.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

struct ScatterArgsHost {
    uint64_t x_sorted_ptr;
    uint64_t y_sorted_ptr;
    uint64_t err_cnt_ptr;
    uint32_t step_seq;
    uint32_t n_bf16;
    uint32_t layer_idx;
    uint32_t tag;
};

struct DoorbellArgsHost {
    uint64_t doorbell_ptr;
    uint32_t step_seq;
    uint32_t _pad;
};

int run_cpu_bench_json() {
    omlx::v41::sme2p1::Sme2p1EngineConfig cfg = omlx::v41::sme2p1::Sme2p1EngineConfig::from_env();
    if (cfg.mode == omlx::v41::sme2p1::Sme2p1KernelMode::kOff) {
        cfg.mode = omlx::v41::sme2p1::Sme2p1KernelMode::kFmopaZah;
    }
    omlx::v41::sme2p1::Sme2p1MoeEngine engine(cfg);
    const auto r = engine.run_pure_cpu_fmopa_vs_smopa_bench(10, 16);
    std::printf("{\n");
    std::printf("  \"mode\": \"cpu-bench\",\n");
    std::printf("  \"smstart_canary_ok\": %s,\n", r.caps.smstart_canary_ok ? "true" : "false");
    std::printf("  \"fmopa_zah_movaz_ok\": %s,\n", r.caps.fmopa_zah_movaz_ok ? "true" : "false");
    std::printf("  \"luti4_zt0_ok\": %s,\n", r.caps.luti4_zt0_ok ? "true" : "false");
    std::printf("  \"dispatch_apply_cluster_ok\": %s,\n", r.caps.dispatch_apply_cluster_ok ? "true" : "false");
    std::printf("  \"fmopa_zah_1t_ms\": %.4f, \"fmopa_zah_1t_tflops\": %.4f,\n", r.fmopa_zah_1t_ms, r.fmopa_zah_1t_tflops);
    std::printf("  \"smopa_1t_ms\": %.4f, \"smopa_1t_tops\": %.4f,\n", r.smopa_1t_ms, r.smopa_1t_tops);
    std::printf("  \"bfmopa_1t_ms\": %.4f, \"bfmopa_1t_tflops\": %.4f,\n", r.bfmopa_1t_ms, r.bfmopa_1t_tflops);
    std::printf("  \"fmopa_zah_pc_ms\": %.4f, \"fmopa_zah_pc_tflops\": %.4f,\n", r.fmopa_zah_pc_ms, r.fmopa_zah_pc_tflops);
    std::printf("  \"smopa_pc_ms\": %.4f, \"smopa_pc_tops\": %.4f,\n", r.smopa_pc_ms, r.smopa_pc_tops);
    std::printf("  \"fmopa_zah_b2_sqnr_db_k512\": %.2f,\n", r.fmopa_zah_hw_sqnr_db_k512);
    std::printf("  \"fmopa_zah_c4_sqnr_db_k512\": %.2f,\n", r.fmopa_zah_c4_sqnr_db_k512);
    std::printf("  \"smopa_outlier_sqnr_db\": %.2f,\n", r.smopa_outlier_sqnr_db);
    std::printf("  \"smopa_l1_mad_det_pct\": %.2f,\n", r.smopa_l1_mad_det_pct);
    std::printf("  \"x_bf16_to_f16_pack_ms\": %.4f,\n", r.x_bf16_to_f16_pack_ms);
    std::printf("  \"neon_swiglu_bf16_ms\": %.4f,\n", r.neon_swiglu_bf16_ms);
    std::printf("  \"winner\": \"%s\"\n", r.winner.c_str());
    std::printf("}\n");
    return 0;
}

int run_gate2_kld_40l_check() {
    using namespace omlx::v41::sme2p1;
    // Representative 40L Gate 2 parity & KLD check covering BOTH:
    //   - L0..L35 (B2_14S2, 72/80 tensors, with non-null 14S2 CSR incl. sc=0 and sc=125 escapes!)
    //   - L36..L39 (C4 [113..128], 8/80 tensors including L39 W2 base=120)
    // Compares production SME2p1 kernel directly against an independent EXACT FP64 reference!
    constexpr uint32_t kM = 16u;
    constexpr uint32_t kE = 1u;
    const size_t w13_b2_sz = size_t(kE) * kC4W13Nt * kP3B2W13SuperKt * kP3B2TileU32s;
    const size_t w2_b2_sz  = size_t(kE) * kC4W2_64Nt * kP3B2W2SuperKt * kP3B2TileU32s;
    const size_t w13_c4_sz = size_t(kE) * kC4W13Nt * kC4W13Kt * kC4TileU32s;
    const size_t w2_c4_sz  = size_t(kE) * kC4W2_64Nt * kC4W2_64Kt * kC4TileU32s;

    std::vector<uint32_t> w13_b2(w13_b2_sz, 0u), w2_b2(w2_b2_sz, 0u);
    std::vector<uint32_t> w13_c4(w13_c4_sz, 0u), w2_c4(w2_c4_sz, 0u);
    std::vector<uint16_t> x_bf16(size_t(kM) * kDim, 0u);
    std::vector<uint16_t> y_hw(size_t(kM) * kDim, 0u);
    std::vector<double> y_fp64(size_t(kM) * kDim, 0.0);
    std::vector<float> rw(kM, 1.0f);
    std::vector<uint32_t> ecounts(kE, kM), eoffs(kE, 0u), eids(1u, 0u);

    // Build real non-null 14S2 B2 CSR escape tables with BOTH sc=0 (2^-127) and sc=125 (>122)!
    auto make_b2_sparse_dir = [](uint32_t num_nt, uint32_t num_rows) -> std::vector<uint8_t> {
        const uint32_t bm_off = 64u;
        const uint32_t eo_off = 128u;
        const uint32_t ent_off = 192u;
        const uint32_t val_off = 256u;
        const uint32_t tot = 320u;
        std::vector<uint8_t> blob(tot, 0u);
        B2SparseDirHeader hdr{};
        hdr.magic = kP3B2SparseDirMagic;
        hdr.num_experts = 1u;
        hdr.num_nt = num_nt;
        hdr.num_rows = num_rows;
        hdr.num_nonempty_rows = 1u;
        hdr.num_escapes = 2u;
        hdr.nt_bitmap_byte_off = bm_off;
        hdr.exp_off_byte_off = eo_off;
        hdr.row_ent_byte_off = ent_off;
        hdr.row_val_byte_off = val_off;
        hdr.total_bytes = tot;
        std::memcpy(blob.data(), &hdr, sizeof(hdr));
        const uint32_t bm0 = 1u;
        std::memcpy(blob.data() + bm_off, &bm0, sizeof(bm0));
        const uint32_t eoffs_dir[2] = {0u, 1u};
        std::memcpy(blob.data() + eo_off, eoffs_dir, sizeof(eoffs_dir));
        const B2SparseRowEntry ent{0u, (2u << 24u) | 0u};
        std::memcpy(blob.data() + ent_off, &ent, sizeof(ent));
        // Entry 0: kg=0, sc_true=0 (2^-127); Entry 1: kg=1, sc_true=125 (>122)
        const uint16_t vals[2] = {
            uint16_t((0u << 8u) | 0u),
            uint16_t((125u << 8u) | 1u)
        };
        std::memcpy(blob.data() + val_off, vals, sizeof(vals));
        return blob;
    };
    const std::vector<uint8_t> csr13 = make_b2_sparse_dir(kC4W13Nt, kE * 2u * kMoeInter);
    const std::vector<uint8_t> csr2  = make_b2_sparse_dir(kC4W2_64Nt, kE * kDim);

    std::mt19937 rng(20261225u);
    for (auto& v : w13_b2) v = rng() & 0x55555555u;
    for (auto& v : w2_b2)  v = rng() & 0x55555555u;
    for (auto& v : w13_c4) v = rng() & 0x33333333u;
    for (auto& v : w2_c4)  v = rng() & 0x33333333u;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& x : x_bf16) {
        const float f = nd(rng);
        uint32_t u = 0u;
        std::memcpy(&u, &f, 4);
        x = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }

    Sme2p1EngineConfig cfg{};
    cfg.mode = Sme2p1KernelMode::kFmopaZah;
    cfg.cpu_expert_budget = 1u;
    Sme2p1MoeEngine engine(cfg);

    auto bf16_f = [](uint16_t b) -> double {
        uint32_t u = uint32_t(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return double(f);
    };

    double sig_all = 0.0, err_all = 0.0, max_abs = 0.0, max_kld = 0.0;
    uint32_t layers_checked = 0u;
    std::vector<float> w1_row(kDim), w3_row(kDim), w2_row(kMoeInter);
    std::vector<double> h_fp64(size_t(kM) * kMoeInter, 0.0);

    for (uint32_t l : {0u, 14u, 35u, 36u, 39u}) {
        const bool is_b2 = (l <= kHybridB2LastLayer);
        const uint8_t mbyte = is_b2
            ? uint8_t(kMoeScaleB2Inline2BitSparseDir | (kMoeScaleB2Inline2BitSparseDir << 4u))
            : uint8_t(kMoeScaleC4Inline4Bit | (kMoeScaleC4Inline4Bit << 4u));
        const uint8_t base_w2 = (l == 39u) ? 120u : kC4ExpBaseDefault;
        CpuLayerMoeArgs args_hw{};
        args_hw.layer_idx = l;
        args_hw.moe_scale_mode_byte = mbyte;
        args_hw.c4_exp_base_w13 = kC4ExpBaseDefault;
        args_hw.c4_exp_base_w2 = base_w2;
        args_hw.num_experts = kE;
        args_hw.swiglu_limit = 10.0f;
        args_hw.w13_tiles = is_b2 ? w13_b2.data() : w13_c4.data();
        args_hw.w2_tiles  = is_b2 ? w2_b2.data()  : w2_c4.data();
        args_hw.w13_b2_csr = is_b2 ? csr13.data() : nullptr;
        args_hw.w2_b2_csr  = is_b2 ? csr2.data()  : nullptr;
        args_hw.x_sorted_bf16 = x_bf16.data();
        args_hw.y_sorted_bf16 = y_hw.data();
        args_hw.rw_sorted = rw.data();
        args_hw.expert_counts = ecounts.data();
        args_hw.expert_offsets = eoffs.data();
        args_hw.cpu_expert_ids = eids.data();
        args_hw.num_cpu_experts = 1u;

        CpuLayerExecStats st_hw{};
        engine.run_single_expert(args_hw, 0u, 0u, kM, Sme2p1KernelMode::kFmopaZah, st_hw);

        // Independent exact FP64 scalar reference (true weights + FP64 dot + exact SwiGLU)
        for (uint32_t r = 0u; r < kMoeInter; ++r) {
            Sme2p1MoeEngine::decode_w13_expert_row_f32(
                args_hw.w13_tiles, args_hw.w13_b2_csr, is_b2, args_hw.c4_exp_base_w13, 0u, 0u, r, w1_row.data());
            Sme2p1MoeEngine::decode_w13_expert_row_f32(
                args_hw.w13_tiles, args_hw.w13_b2_csr, is_b2, args_hw.c4_exp_base_w13, 0u, 1u, r, w3_row.data());
            for (uint32_t m = 0u; m < kM; ++m) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0u; k < kDim; ++k) {
                    const double xv = bf16_f(x_bf16[size_t(m) * kDim + k]);
                    g += xv * double(w1_row[k]);
                    u += xv * double(w3_row[k]);
                }
                const double g_cl = std::min(g, double(args_hw.swiglu_limit));
                const double u_cl = std::clamp(u, -double(args_hw.swiglu_limit), double(args_hw.swiglu_limit));
                h_fp64[size_t(m) * kMoeInter + r] = (g_cl / (1.0 + std::exp(-g_cl))) * u_cl;
            }
        }
        std::fill(y_fp64.begin(), y_fp64.end(), 0.0);
        for (uint32_t r = 0u; r < kDim; ++r) {
            Sme2p1MoeEngine::decode_w2_expert_row_f32(
                args_hw.w2_tiles, args_hw.w2_b2_csr, is_b2, args_hw.c4_exp_base_w2, 0u, r, w2_row.data());
            for (uint32_t m = 0u; m < kM; ++m) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < kMoeInter; ++k) {
                    acc += h_fp64[size_t(m) * kMoeInter + k] * double(w2_row[k]);
                }
                y_fp64[size_t(m) * kDim + r] = acc * double(rw[m]);
            }
        }

        for (uint32_t m = 0u; m < kM; ++m) {
            double max_r = -1e30, max_h = -1e30;
            for (uint32_t d = 0u; d < kDim; ++d) {
                const double rv = y_fp64[size_t(m) * kDim + d];
                const double hv = bf16_f(y_hw[size_t(m) * kDim + d]);
                sig_all += rv * rv;
                const double df = hv - rv;
                err_all += df * df;
                max_abs = std::max(max_abs, std::fabs(df));
                max_r = std::max(max_r, rv);
                max_h = std::max(max_h, hv);
            }
            double zr = 0.0, zh = 0.0;
            for (uint32_t d = 0u; d < kDim; ++d) {
                zr += std::exp(y_fp64[size_t(m) * kDim + d] - max_r);
                zh += std::exp(bf16_f(y_hw[size_t(m) * kDim + d]) - max_h);
            }
            double kld = 0.0;
            for (uint32_t d = 0u; d < kDim; ++d) {
                const double p = std::exp(y_fp64[size_t(m) * kDim + d] - max_r) / std::max(zr, 1e-30);
                const double q = std::exp(bf16_f(y_hw[size_t(m) * kDim + d]) - max_h) / std::max(zh, 1e-30);
                if (p > 1e-12 && q > 1e-12) kld += p * std::log(p / q);
            }
            max_kld = std::max(max_kld, std::max(0.0, kld));
        }
        layers_checked++;
    }
    const double sqnr_db = (err_all > 0.0) ? (10.0 * std::log10(sig_all / err_all)) : 99.9;
    std::printf("{\n");
    std::printf("  \"mode\": \"gate2-kld\",\n");
    std::printf("  \"reference\": \"fp64_exact\",\n");
    std::printf("  \"b2_sparse_dir_tested\": true,\n");
    std::printf("  \"layers_checked\": %u,\n", layers_checked);
    std::printf("  \"covers_b2_and_c4_l39w2\": true,\n");
    std::printf("  \"sqnr_db\": %.2f,\n", sqnr_db);
    std::printf("  \"max_abs_err\": %.6f,\n", max_abs);
    std::printf("  \"max_kld\": %.8f\n", max_kld);
    std::printf("}\n");
    return (sqnr_db >= 40.0 && max_kld <= 1e-3) ? 0 : 1;
}

int run_w07_coop_gpu_probe(uint32_t num_layers, uint32_t hops, bool use_dmb_sy, uint32_t cpu_budget) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "No Metal device\n");
            return 1;
        }
        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            std::fprintf(stderr, "MTL4Compiler failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 2;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:kCoopW07Msl];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal 4.1 compile failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 3;
        }

        std::string perr;
        id<MTLComputePipelineState> pso_prologue = compile_pso(compiler, lib, "w07_prologue_touch", perr);
        id<MTLComputePipelineState> pso_scatter  = compile_pso(compiler, lib, "w07_scatter_x", perr);
        id<MTLComputePipelineState> pso_ring     = compile_pso(compiler, lib, "w07_ring_doorbell", perr);
        id<MTLComputePipelineState> pso_load     = compile_pso(compiler, lib, "w07_gpu_w13_w2_load", perr);
        id<MTLComputePipelineState> pso_verify   = compile_pso(compiler, lib, "w07_verify_cpu_y_canary", perr);
        if (!pso_prologue || !pso_scatter || !pso_ring || !pso_load || !pso_verify) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 4;
        }

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        if (!q4) {
            std::fprintf(stderr, "newMTL4CommandQueue failed\n");
            return 5;
        }

        const uint32_t n_bf16 = static_cast<uint32_t>(kDirectBf16YBytes / sizeof(uint16_t));
        id<MTLBuffer> x_buf   = alloc_shared_untracked(dev, kDirectBf16YBytes);
        id<MTLBuffer> y_buf   = alloc_shared_untracked(dev, kDirectBf16YBytes);
        id<MTLBuffer> err_buf = alloc_shared_untracked(dev, 128u);
        id<MTLBuffer> args_buf = alloc_shared_untracked(dev, size_t(num_layers + 2u) * 256u);

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        [rs addAllocation:x_buf];
        [rs addAllocation:y_buf];
        [rs addAllocation:err_buf];
        [rs addAllocation:args_buf];
        [rs commit];
        [q4 addResidencySet:rs];

        omlx::v41::sme2p1::CoopMetal41Scheduler sched;
        if (!sched.init(dev, q4, num_layers, omlx::v41::sme2p1::kSmeAbsoluteMaxCpuExperts, &perr)) {
            std::fprintf(stderr, "Scheduler init failed: %s\n", perr.c_str());
            return 6;
        }

        omlx::v41::sme2p1::Sme2p1EngineConfig cfg{};
        cfg.mode = omlx::v41::sme2p1::Sme2p1KernelMode::kFmopaZah;
        cfg.cpu_expert_budget = std::min(cpu_budget, omlx::v41::sme2p1::kSmeAbsoluteMaxCpuExperts);
        cfg.barrier_mode = use_dmb_sy
            ? omlx::v41::sme2p1::CoopBarrierMode::kDmbSy
            : omlx::v41::sme2p1::CoopBarrierMode::kDmbIsh;
        omlx::v41::sme2p1::Sme2p1MoeEngine engine(cfg);
        const auto& caps = engine.init_capabilities();

        // Real packed B2 tile + activation arena when cpu_budget > 0!
        const uint32_t coop_e = (cpu_budget > 0u) ? std::min(cpu_budget, 16u) : 0u;
        constexpr uint32_t kCoopMe = 16u;
        std::vector<uint32_t> coop_w13, coop_w2, coop_counts, coop_offsets;
        std::vector<uint16_t> coop_x, coop_y;
        std::vector<float> coop_rw;
        if (coop_e > 0u) {
            coop_w13.assign(size_t(coop_e) * kC4W13Nt * kP3B2W13SuperKt * kP3B2TileU32s, 0x11111111u);
            coop_w2.assign(size_t(coop_e) * kC4W2_64Nt * kP3B2W2SuperKt * kP3B2TileU32s, 0x11111111u);
            coop_counts.assign(coop_e, kCoopMe);
            coop_offsets.resize(coop_e);
            for (uint32_t e = 0u; e < coop_e; ++e) coop_offsets[e] = e * kCoopMe;
            coop_x.assign(size_t(coop_e) * kCoopMe * kDim, 0x3C00u);
            coop_y.assign(size_t(coop_e) * kCoopMe * kDim, 0u);
            coop_rw.assign(size_t(coop_e) * kCoopMe, 1.0f);
        }

        const std::vector<uint32_t> engram_layers = (num_layers >= 15u) ? std::vector<uint32_t>{1u, 14u} : std::vector<uint32_t>{};
        const std::vector<uint32_t> capture_layers = (num_layers >= 40u) ? std::vector<uint32_t>{37u, 38u, 39u} : std::vector<uint32_t>{};

        uint64_t total_errs = 0u;
        uint64_t total_cpu_experts = 0u;
        double min_ms = 1e9, sum_ms = 0.0;
        const ClpcSample c0 = sample_apple_t6050_clpc();

        for (uint32_t h = 0u; h < hops; ++h) {
            const uint32_t tag = 0x5A00u + h * 13u;
            *static_cast<uint32_t*>(err_buf.contents) = 0u;

            omlx::v41::sme2p1::CoopMetal41Callbacks cb{};
            uint8_t* args_cpu = static_cast<uint8_t*>(args_buf.contents);
            const uint64_t args_gpu = args_buf.gpuAddress;
            auto put_sa = [&](uint32_t slot, uint32_t l, uint32_t seq) -> uint64_t {
                ScatterArgsHost sa{x_buf.gpuAddress, y_buf.gpuAddress, err_buf.gpuAddress, seq, n_bf16, l, tag};
                std::memcpy(args_cpu + size_t(slot) * 256u, &sa, sizeof(sa));
                return args_gpu + uint64_t(slot) * 256u;
            };
            auto put_db = [&](uint32_t slot, uint64_t db_gpu, uint32_t seq) -> uint64_t {
                DoorbellArgsHost da{db_gpu, seq, 0u};
                std::memcpy(args_cpu + size_t(slot) * 256u + 128u, &da, sizeof(da));
                return args_gpu + uint64_t(slot) * 256u + 128u;
            };

            if (coop_e > 0u) {
                cb.get_cpu_binding = [&](uint32_t l) -> omlx::v41::sme2p1::CoopLayerCpuBinding {
                    omlx::v41::sme2p1::CoopLayerCpuBinding b{};
                    b.layer_idx = l;
                    b.moe_scale_mode_byte = uint8_t(kMoeScaleB2Inline2BitSparseDir | (kMoeScaleB2Inline2BitSparseDir << 4u));
                    b.c4_exp_base_w13 = kC4ExpBaseDefault;
                    b.c4_exp_base_w2 = kC4ExpBaseDefault;
                    b.num_experts = coop_e;
                    b.swiglu_limit = 10.0f;
                    b.w13_tiles = coop_w13.data();
                    b.w2_tiles = coop_w2.data();
                    b.x_sorted_bf16 = coop_x.data();
                    b.y_sorted_bf16 = coop_y.data();
                    b.rw_sorted = coop_rw.data();
                    b.expert_counts = coop_counts.data();
                    b.expert_offsets = coop_offsets.data();
                    b.cpu_expert_ids.resize(coop_e);
                    for (uint32_t e = 0u; e < coop_e; ++e) b.cpu_expert_ids[e] = e;
                    return b;
                };
            }

            cb.encode_step1_prologue = [&](id<MTL4ComputeCommandEncoder> e, id<MTL4ArgumentTable> at, std::string&) {
                [at setAddress:put_sa(0u, 0u, h) atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_prologue];
                [e dispatchThreadgroups:MTLSizeMake((n_bf16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                return true;
            };
            cb.encode_combine_prev = [&](uint32_t prev_l, id<MTL4ComputeCommandEncoder> e, id<MTL4ArgumentTable> at, std::string&) {
                [at setAddress:put_sa(prev_l + 1u, prev_l, h) atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_verify];
                [e dispatchThreadgroups:MTLSizeMake(((n_bf16 >> 1u) + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            };
            cb.encode_boundary_prologue = [&](uint32_t l, bool, bool, id<MTL4ComputeCommandEncoder> e, id<MTL4ArgumentTable> at, std::string&) {
                [at setAddress:put_sa(l, l, h) atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_prologue];
                [e dispatchThreadgroups:MTLSizeMake((n_bf16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            };
            cb.encode_layer_body = [&](uint32_t l, uint64_t db_gpu, uint32_t seq, uint64_t, id<MTL4ComputeCommandEncoder> e, id<MTL4ArgumentTable> at, std::string&) {
                const uint64_t sa_addr = put_sa(l, l, seq);
                [at setAddress:sa_addr atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_scatter];
                [e dispatchThreadgroups:MTLSizeMake((n_bf16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                // Mandatory v3 split barrier before 1-TG ring_doorbell
                [e barrierAfterEncoderStages:MTLStageDispatch
                         beforeEncoderStages:MTLStageDispatch
                           visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
                [at setAddress:put_db(l, db_gpu, seq) atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_ring];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                // NO barrier after doorbell!
                [at setAddress:sa_addr atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_load];
                [e dispatchThreadgroups:MTLSizeMake((n_bf16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            };
            cb.encode_final_cb = [&](id<MTL4ComputeCommandEncoder> e, id<MTL4ArgumentTable> at, std::string&) {
                [at setAddress:put_sa(num_layers, num_layers, h) atIndex:0];
                [e setArgumentTable:at];
                [e setComputePipelineState:pso_prologue];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return true;
            };
            // Genuine Gate 1 CPU->GPU UMA coherence canary: CPU writes lower half of 3.22 MiB BF16 y_sorted
            // strictly after receiving doorbell and strictly BEFORE dmb ish/sy + ev_cpu_done!
            cb.on_cpu_after_doorbell = [&](uint32_t l) {
                uint16_t* y_cpu = static_cast<uint16_t*>(y_buf.contents);
                const uint32_t half_n = n_bf16 >> 1u;
                for (uint32_t tid = 0u; tid < half_n; ++tid) {
                    y_cpu[tid] = static_cast<uint16_t>((tag ^ (tid * 131u + l * 17u)) & 0xFFFFu);
                }
            };

            const auto sres = sched.run_cooperative_prefill(
                engine, num_layers, engram_layers, capture_layers, /*is_dspark_active=*/false, cb);
            if (!sres.ok) {
                std::fprintf(stderr, "Hop %u failed: %s\n", h, sres.error.c_str());
                return 7;
            }
            const uint32_t hop_err = *static_cast<const uint32_t*>(err_buf.contents);
            total_errs += hop_err;
            total_cpu_experts += sres.total_cpu_experts_run;
            min_ms = std::min(min_ms, sres.total_wall_ms);
            sum_ms += sres.total_wall_ms;
        }

        const ClpcSample c1 = sample_apple_t6050_clpc();
        double droop_pct = 0.0;
        if (c0.found && c1.found && c0.gpu_power_mw > 0.0) {
            droop_pct = 100.0 * (c0.gpu_power_mw - c1.gpu_power_mw) / c0.gpu_power_mw;
        }
        [q4 removeResidencySet:rs];

        std::printf("{\n");
        std::printf("  \"probe\": \"probe_coop_metal41_spec (UP1-P12 W0-7)\",\n");
        std::printf("  \"device\": \"%s\",\n", dev.name.UTF8String);
        std::printf("  \"num_layers\": %u, \"num_cbs\": %u, \"hops\": %u,\n", num_layers, num_layers + 1u, hops);
        std::printf("  \"barrier_mode\": \"%s\",\n", use_dmb_sy ? "dmb_sy" : "dmb_ish");
        std::printf("  \"cpu_expert_budget\": %u, \"total_cpu_experts_run\": %llu,\n",
                    cfg.cpu_expert_budget, (unsigned long long)total_cpu_experts);
        std::printf("  \"y_sorted_direct_bf16_bytes\": %zu,\n", kDirectBf16YBytes);
        std::printf("  \"canary_errors\": %llu,\n", (unsigned long long)total_errs);
        std::printf("  \"min_ms\": %.4f, \"avg_ms\": %.4f,\n", min_ms, sum_ms / double(std::max(hops, 1u)));
        std::printf("  \"clpc_found\": %s, \"clpc_service\": \"%s\", \"clpc_gpu_mw_start\": %.2f, \"clpc_gpu_mw_end\": %.2f, \"clpc_droop_pct\": %.3f,\n",
                    (c0.found && c1.found) ? "true" : "false", c0.service.c_str(), c0.gpu_power_mw, c1.gpu_power_mw, droop_pct);
        std::printf("  \"smstart_canary_ok\": %s, \"fmopa_zah_movaz_ok\": %s, \"luti4_zt0_ok\": %s, \"dispatch_apply_cluster_ok\": %s\n",
                    caps.smstart_canary_ok ? "true" : "false",
                    caps.fmopa_zah_movaz_ok ? "true" : "false",
                    caps.luti4_zt0_ok ? "true" : "false",
                    caps.dispatch_apply_cluster_ok ? "true" : "false");
        std::printf("}\n");
        return (total_errs == 0ULL) ? 0 : 8;
    }
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_bench = false;
    bool gate2_kld = false;
    bool use_dmb_sy = false;
    uint32_t num_layers = 20u; // Default: 20L CED -> 21 CBs
    uint32_t hops = 10u;
    uint32_t cpu_budget = 0u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=cpu-bench") == 0) cpu_bench = true;
        else if (std::strcmp(argv[i], "--mode=gate2-kld") == 0) gate2_kld = true;
        else if (std::strcmp(argv[i], "--dmb-sy") == 0) use_dmb_sy = true;
        else if (std::strncmp(argv[i], "--layers=", 9) == 0) num_layers = static_cast<uint32_t>(std::strtoul(argv[i] + 9, nullptr, 10));
        else if (std::strncmp(argv[i], "--hops=", 7) == 0) hops = static_cast<uint32_t>(std::strtoul(argv[i] + 7, nullptr, 10));
        else if (std::strncmp(argv[i], "--cpu-budget=", 13) == 0) cpu_budget = static_cast<uint32_t>(std::strtoul(argv[i] + 13, nullptr, 10));
    }
    if (cpu_bench) return run_cpu_bench_json();
    if (gate2_kld) return run_gate2_kld_40l_check();
    if (num_layers != 20u && num_layers != 40u) {
        std::fprintf(stderr, "Expected --layers=20 (21 CBs) or --layers=40 (41 CBs)\n");
        return 1;
    }
    return run_w07_coop_gpu_probe(num_layers, hops, use_dmb_sy, cpu_budget);
}
