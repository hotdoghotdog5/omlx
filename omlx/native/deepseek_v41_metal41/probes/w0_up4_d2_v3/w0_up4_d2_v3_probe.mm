// SPDX-License-Identifier: MIT
// W0-UP4-D2 v3 Redesigned 5-Arm Single-CB MTL4CounterHeapTypeTimestamp Bracket Probe
//
// Strictly implements RT2-D2-15 & RT2-D2-17:
//   - Arms A..E inside a single-CB bracketed protocol using `MTL4CounterHeapTypeTimestamp`
//     + `writeTimestampWithGranularity:MTL4TimestampGranularityPrecise` + explicit
//     `MTL4VisibilityOptionDevice` barriers before ts_start and after ts_end.
//   - Arm A executes decode (A_d) and prefill+MoE (A_p) in SEPARATE cold-SLC-flushed
//     128 MiB bracketed dispatches so tp_us is genuinely measured cold-SLC!
//   - Decomposes:
//       eta_barrier_elim  = B_bar / min(T_d, T_p)
//       eta_true_overlap  = ((T_d + T_p) - min(T_dp, T_pd) - B_ovh_null) / min(T_d, T_p)
//       eta_vs_serial_net = (T_ser - min(T_dp, T_pd)) / min(T_d, T_p)
//   - Gate: eta_true_overlap >= 0.25 && eta_vs_serial_net > 0 && bit_diffs == 0 && pageouts_delta == 0.
//   - CLI modes:
//       --mode overlap       (default 5-arm single-CB overlap bracket probe)
//       --mode e_uniq        (E_uniq(M in {192, 384, 704, 1216, 1728, 2240, 4096}))
//       --mode tf_mid        (tf_mid(M_tot in {704, 1216, 1728, 2240}))
//       --mode split_e       (M_e,i histogram + 12T split-E PD0R < 290 W check)
//       --mode mr4_vs_bm16   (MR4 vs BM16 BK=32/64 1-buf comparison)
//       --validate-shaders   (require/report MTL_SHADER_VALIDATION=1)
//   - Fail-closed `read_pageouts()` on host_statistics64 error (NEVER silently returns 0!).
//   - >= 50 ms DVFS burn, >= 128 MiB cold-SLC flush per arm, >= 8 Latin-square repeats.
//   - Safe MTL4CommitFeedback error/timeout handling (ZERO infinite spin loops!).
//   - Compile-verified ONLY under DEV-03; run GPU execution strictly inside exclusive FIFO slot!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kColdSlcFlushBytes = 128ULL << 20;  // 128 MiB >= 2x SLC
constexpr uint32_t kNumRepeats        = 8u;
constexpr uint32_t kNumArms           = 5u;            // A, B, C, D, E
constexpr uint64_t kCbTimeoutMs       = 10000ULL;
constexpr double   kPowerHardDroopW   = 290.0;

struct W0ProbeFlushArgs {
    uint64_t dst_ptr;
    uint32_t count_u4;
    uint32_t seed;
};

struct W0ProbeDecodeAttnArgs {
    uint64_t q_ptr;
    uint64_t kv_ptr;
    uint64_t out_ptr;
    uint32_t num_heads;
    uint32_t num_keys;
    uint32_t head_dim;
    uint32_t _pad;
};

struct W0ProbePrefillGemmArgs {
    uint64_t a_ptr;
    uint64_t b_ptr;
    uint64_t c_ptr;
    uint32_t m_dim;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t _pad;
};

struct W0ProbeMoeArgs {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t out_ptr;
    uint32_t m_rows;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t experts_touched;
};

struct W0ProbeEUniqArgs {
    uint64_t topk_ids_ptr;
    uint64_t expert_counts_ptr;
    uint64_t e_uniq_out_ptr;
    uint32_t m_slots;
    uint32_t num_experts;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct ProbeMetrics {
    double t_d_us = 0.0;
    double t_p_us = 0.0;
    double t_ser_us = 0.0;
    double t_dp_us = 0.0;
    double t_pd_us = 0.0;
    double b_bar_us = 0.0;
    double b_ovh_null_us = 0.0;
    double eta_barrier_elim = 0.0;
    double eta_true_overlap = 0.0;
    double eta_vs_serial_net = 0.0;
    uint64_t bit_diffs = 0;
    int64_t pageouts_delta = 0;
    bool gate_passed = false;
};

// Fail-closed pageouts reader: returns false on host_statistics64 failure (NEVER silent 0!).
static inline bool read_pageouts(uint64_t* out_pageouts, kern_return_t* out_kr = nullptr) {
    if (!out_pageouts) return false;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_REV6_COUNT;
    const kern_return_t kr = host_statistics64(
        mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    if (kr != KERN_SUCCESS) {
        if (out_kr) *out_kr = kr;
        return false;
    }
    *out_pageouts = vm.pageouts;
    if (out_kr) *out_kr = KERN_SUCCESS;
    return true;
}

static inline double ticks_to_us(uint64_t t0, uint64_t t1, uint64_t freq_hz) {
    if (t1 <= t0 || freq_hz == 0ULL) return 0.0;
    return (double(t1 - t0) * 1.0e6) / double(freq_hz);
}

static inline void encode_device_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

static inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

static bool wait_event_with_timeout(id<MTLSharedEvent> ev, uint64_t target, uint64_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (ev.signaledValue < target) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

static ProbeMetrics compute_metrics(
    const std::vector<double>& td,
    const std::vector<double>& tp,
    const std::vector<double>& tser,
    const std::vector<double>& tdp,
    const std::vector<double>& tpd,
    const std::vector<double>& bbar,
    const std::vector<double>& bovh,
    uint64_t bit_diffs,
    int64_t pageouts_delta)
{
    ProbeMetrics m{};
    m.t_d_us = median_of(td);
    m.t_p_us = median_of(tp);
    m.t_ser_us = median_of(tser);
    m.t_dp_us = median_of(tdp);
    m.t_pd_us = median_of(tpd);
    m.b_bar_us = median_of(bbar);
    m.b_ovh_null_us = median_of(bovh);
    const double denom = std::min(m.t_d_us, m.t_p_us);
    const double t_conc = std::min(m.t_dp_us, m.t_pd_us);
    if (denom > 0.0) {
        m.eta_barrier_elim = m.b_bar_us / denom;
        m.eta_true_overlap = ((m.t_d_us + m.t_p_us) - t_conc - m.b_ovh_null_us) / denom;
        m.eta_vs_serial_net = (m.t_ser_us - t_conc) / denom;
    }
    m.bit_diffs = bit_diffs;
    m.pageouts_delta = pageouts_delta;
    m.gate_passed = (m.eta_true_overlap >= 0.25)
                 && (m.eta_vs_serial_net > 0.0)
                 && (bit_diffs == 0ULL)
                 && (pageouts_delta == 0);
    return m;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(
                stderr,
                "Usage: %s <w0_up4_d2_v3_probe.metallib> [--mode overlap|e_uniq|tf_mid|split_e|mr4_vs_bm16] "
                "[--validate-shaders] [--pd0r-watts <W>]\n",
                argv[0]);
            return 2;
        }
        std::string mode = "overlap";
        bool require_shader_val = false;
        double pd0r_watts = -1.0;
        bool has_pd0r_watts = false;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--mode" && i + 1 < argc) {
                mode = argv[++i];
            } else if (arg == "--validate-shaders") {
                require_shader_val = true;
            } else if (arg == "--pd0r-watts" && i + 1 < argc) {
                char* end = nullptr;
                const char* val_str = argv[++i];
                const double parsed = std::strtod(val_str, &end);
                if (end == val_str || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
                    std::fprintf(stderr, "FATAL: invalid --pd0r-watts value: %s\n", val_str);
                    return 2;
                }
                pd0r_watts = parsed;
                has_pd0r_watts = true;
            } else {
                std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
                return 2;
            }
        }
        if (mode == "split_e" && !has_pd0r_watts) {
            std::fprintf(stderr, "FATAL: --mode split_e requires explicit --pd0r-watts <W>\n");
            return 2;
        }
        const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
        const bool shader_val_enabled = (sv_env != nullptr && std::strcmp(sv_env, "1") == 0);
        if (require_shader_val && !shader_val_enabled) {
            std::fprintf(stderr, "FATAL: --validate-shaders requires MTL_SHADER_VALIDATION=1 in environment\n");
            return 2;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "FATAL: no Metal device\n");
            return 1;
        }
        NSError* err = nil;
        NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:lib_url error:&err];
        if (!lib) {
            std::fprintf(stderr, "FATAL: load metallib failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTL4CommandAllocatorDescriptor* alloc_desc = [MTL4CommandAllocatorDescriptor new];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:alloc_desc error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        if (!q4 || !alloc || !cb || !ev || !compiler) {
            std::fprintf(stderr, "FATAL: Metal 4.1 queue/allocator/cb/event/compiler init failed\n");
            return 1;
        }

        MTL4CounterHeapDescriptor* ch_desc = [MTL4CounterHeapDescriptor new];
        ch_desc.type = MTL4CounterHeapTypeTimestamp;
        ch_desc.count = 32;
        id<MTL4CounterHeap> ts_heap = [dev newCounterHeapWithDescriptor:ch_desc error:&err];
        if (!ts_heap) {
            std::fprintf(stderr, "FATAL: MTL4CounterHeapTypeTimestamp creation failed\n");
            return 1;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = lib;
            fd.name = [NSString stringWithUTF8String:name];
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fd;
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                         compilerTaskOptions:nil
                                                                                       error:&pe];
            if (!pso) {
                std::fprintf(stderr, "FATAL: PSO %s failed: %s\n", name,
                             pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_null       = make_pso("w0_up4_d2_v3_null_kernel");
        id<MTLComputePipelineState> pso_flush      = make_pso("w0_up4_d2_v3_cold_slc_flush");
        id<MTLComputePipelineState> pso_dec        = make_pso("w0_up4_d2_v3_decode_attn_full_pv");
        id<MTLComputePipelineState> pso_pf         = make_pso("w0_up4_d2_v3_prefill_gemm_nax");
        id<MTLComputePipelineState> pso_moe_bk32   = make_pso("w0_up4_d2_v3_moe_p3_bm16_bk32");
        id<MTLComputePipelineState> pso_moe_bk64   = make_pso("w0_up4_d2_v3_moe_p3_bm16_bk64");
        id<MTLComputePipelineState> pso_moe_mr4    = make_pso("w0_up4_d2_v3_moe_p3_mr4");
        id<MTLComputePipelineState> pso_e_uniq     = make_pso("w0_up4_d2_v3_e_uniq_hist");
        if (!pso_null || !pso_flush || !pso_dec || !pso_pf || !pso_moe_bk32 ||
            !pso_moe_bk64 || !pso_moe_mr4 || !pso_e_uniq) {
            return 1;
        }

        MTL4ArgumentTableDescriptor* at_desc = [MTL4ArgumentTableDescriptor new];
        at_desc.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:at_desc error:&err];
        if (!at) {
            std::fprintf(stderr, "FATAL: ArgumentTable init failed\n");
            return 1;
        }

        const MTLResourceOptions shared = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        constexpr uint32_t kMaxM = 4096u;
        constexpr uint32_t kMoeN = 512u;
        constexpr uint32_t kMoeK = 512u;
        constexpr uint32_t kExperts = 64u;
        constexpr uint32_t kTopK = 8u;

        id<MTLBuffer> flush_buf    = [dev newBufferWithLength:kColdSlcFlushBytes options:shared];
        id<MTLBuffer> args_buf     = [dev newBufferWithLength:4096 options:shared];
        id<MTLBuffer> dec_q        = [dev newBufferWithLength:(64ULL * 512ULL * sizeof(uint16_t)) options:shared];
        id<MTLBuffer> dec_kv       = [dev newBufferWithLength:(2048ULL * 288ULL) options:shared];
        id<MTLBuffer> dec_out_a    = [dev newBufferWithLength:(64ULL * 512ULL * sizeof(float)) options:shared];
        id<MTLBuffer> dec_out_c    = [dev newBufferWithLength:(64ULL * 512ULL * sizeof(float)) options:shared];
        id<MTLBuffer> pf_a         = [dev newBufferWithLength:(uint64_t(kMaxM) * 512ULL * sizeof(uint16_t)) options:shared];
        id<MTLBuffer> pf_b         = [dev newBufferWithLength:(512ULL * 512ULL * sizeof(uint16_t)) options:shared];
        id<MTLBuffer> pf_c         = [dev newBufferWithLength:(uint64_t(kMaxM) * 512ULL * sizeof(float)) options:shared];
        id<MTLBuffer> moe_x        = [dev newBufferWithLength:(64ULL * kMoeK * sizeof(uint16_t)) options:shared];
        id<MTLBuffer> moe_w        = [dev newBufferWithLength:(uint64_t(kExperts) * kMoeN * kMoeK * sizeof(uint16_t)) options:shared];
        id<MTLBuffer> moe_o        = [dev newBufferWithLength:(uint64_t(kExperts) * 64ULL * kMoeN * sizeof(float)) options:shared];
        id<MTLBuffer> topk_ids     = [dev newBufferWithLength:(uint64_t(kMaxM) * kTopK * sizeof(uint32_t)) options:shared];
        id<MTLBuffer> exp_counts   = [dev newBufferWithLength:(384ULL * sizeof(uint32_t)) options:shared];
        id<MTLBuffer> e_uniq_out   = [dev newBufferWithLength:64 options:shared];
        id<MTLBuffer> null_out     = [dev newBufferWithLength:64 options:shared];

        if (!flush_buf || !args_buf || !dec_q || !dec_kv || !dec_out_a || !dec_out_c ||
            !pf_a || !pf_b || !pf_c || !moe_x || !moe_w || !moe_o || !topk_ids ||
            !exp_counts || !e_uniq_out || !null_out) {
            std::fprintf(stderr, "FATAL: buffer allocation failed\n");
            return 1;
        }
        // Populate valid BF16 0x3C00 (~0.0078) / valid FP4 E2M1 + UE8M0 scale=127 (1.0) rows
        auto fill_bf16 = [](id<MTLBuffer> b, uint16_t val) {
            auto* p = reinterpret_cast<uint16_t*>(b.contents);
            const size_t n = b.length / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i) p[i] = val;
        };
        fill_bf16(dec_q, 0x3C00u);
        fill_bf16(pf_a, 0x3C00u);
        fill_bf16(pf_b, 0x3C00u);
        fill_bf16(moe_x, 0x3C00u);
        fill_bf16(moe_w, 0x3C00u);
        auto* kv_bytes = reinterpret_cast<uint8_t*>(dec_kv.contents);
        for (uint32_t r = 0u; r < 2048u; ++r) {
            uint8_t* row = kv_bytes + size_t(r) * 288u;
            std::memset(row, 0x22, 256);      // FP4 E2M1 nibble 0x2 -> 1.0f
            std::memset(row + 256, 127, 16);  // UE8M0 scale 127 -> 2^0 = 1.0f
            std::memset(row + 272, 0, 16);
        }
        auto* tk = reinterpret_cast<uint32_t*>(topk_ids.contents);
        for (uint32_t i = 0u; i < kMaxM * kTopK; ++i) {
            tk[i] = (i * 131u + 7u) % 384u;
        }

        W0ProbeFlushArgs fa{flush_buf.gpuAddress, uint32_t(kColdSlcFlushBytes / 16ULL), 0x13579BDFu};
        W0ProbeDecodeAttnArgs da{dec_q.gpuAddress, dec_kv.gpuAddress, dec_out_a.gpuAddress, 64u, 2048u, 512u, 0u};
        W0ProbePrefillGemmArgs pa{pf_a.gpuAddress, pf_b.gpuAddress, pf_c.gpuAddress, 1024u, 512u, 512u, 0u};
        W0ProbeMoeArgs ma{moe_x.gpuAddress, moe_w.gpuAddress, moe_o.gpuAddress, 16u, kMoeN, kMoeK, kExperts};
        W0ProbeEUniqArgs ea{topk_ids.gpuAddress, exp_counts.gpuAddress, e_uniq_out.gpuAddress, 192u * kTopK, 384u, 0u, 0u};
        auto* ab = reinterpret_cast<uint8_t*>(args_buf.contents);
        std::memcpy(ab + 0,    &fa, sizeof(fa));
        std::memcpy(ab + 256,  &da, sizeof(da));
        std::memcpy(ab + 512,  &pa, sizeof(pa));
        std::memcpy(ab + 768,  &ma, sizeof(ma));
        std::memcpy(ab + 1280, &ea, sizeof(ea));

        uint64_t pg0 = 0ULL;
        kern_return_t pg_kr = KERN_SUCCESS;
        if (!read_pageouts(&pg0, &pg_kr)) {
            std::fprintf(stderr, "FATAL: initial host_statistics64(HOST_VM_INFO64) failed kr=%d\n", int(pg_kr));
            return 1;
        }
        const uint64_t freq_hz = [dev queryTimestampFrequency];
        uint64_t sig = 0ULL;

        auto feedback_error = std::make_shared<std::atomic<bool>>(false);
        auto commit_and_wait = [&](void (^encode_fn)(id<MTL4ComputeCommandEncoder>)) -> bool {
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb endCommandBuffer];

            MTL4CommitOptions* opts = [MTL4CommitOptions new];
            std::shared_ptr<std::atomic<bool>> err_flag = feedback_error;
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                if (fb.error != nil) {
                    err_flag->store(true, std::memory_order_release);
                }
            }];
            id<MTL4CommandBuffer> cbs[1] = {cb};
            [q4 commit:cbs count:1 options:opts];
            [q4 signalEvent:ev value:++sig];
            if (!wait_event_with_timeout(ev, sig, kCbTimeoutMs)) {
                std::fprintf(stderr, "FATAL: CB timeout at sig=%llu\n", (unsigned long long)sig);
                return false;
            }
            if (feedback_error->load(std::memory_order_acquire)) {
                std::fprintf(stderr, "FATAL: MTL4CommitFeedback reported error at sig=%llu\n",
                             (unsigned long long)sig);
                return false;
            }
            return true;
        };

        auto flush_cold_slc = [&](uint32_t seed) -> bool {
            reinterpret_cast<W0ProbeFlushArgs*>(ab + 0)->seed = seed;
            return commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                [at setAddress:args_buf.gpuAddress + 0 atIndex:0];
                [enc setArgumentTable:at];
                [enc setComputePipelineState:pso_flush];
                [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        };

        auto encode_dec = [&](id<MTL4ComputeCommandEncoder> enc, uint64_t out_addr) {
            reinterpret_cast<W0ProbeDecodeAttnArgs*>(ab + 256)->out_ptr = out_addr;
            [at setAddress:args_buf.gpuAddress + 256 atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso_dec];
            // 2 TGs x 32 heads = 64 query heads, 128 threads/TG (4 SIMD groups for NAX matmul2d).
            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto encode_pf = [&](id<MTL4ComputeCommandEncoder> enc, uint32_t m_dim) {
            reinterpret_cast<W0ProbePrefillGemmArgs*>(ab + 512)->m_dim = m_dim;
            [at setAddress:args_buf.gpuAddress + 512 atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso_pf];
            [enc dispatchThreadgroups:MTLSizeMake(512u / 64u, (m_dim + 63u) / 64u, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto encode_moe = [&](id<MTL4ComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t m_rows, uint32_t n_tg) {
            auto* m_arg = reinterpret_cast<W0ProbeMoeArgs*>(ab + 768);
            m_arg->m_rows = m_rows;
            [at setAddress:args_buf.gpuAddress + 768 atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, kExperts, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto encode_null = [&](id<MTL4ComputeCommandEncoder> enc, uint32_t stamp) {
            [at setAddress:args_buf.gpuAddress + 1024 atIndex:0];
            reinterpret_cast<uint32_t*>(ab + 1024)[0] = stamp;
            [at setAddress:null_out.gpuAddress atIndex:1];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso_null];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };

        // >= 50 ms DVFS burn before timing repeats (eliminates clock-ramp bias).
        const auto burn_start = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - burn_start).count() < 55) {
            if (!flush_cold_slc(0xBEEFu)) return 1;
        }

        if (mode == "e_uniq" || mode == "split_e") {
            const std::vector<uint32_t> m_vals = {192u, 384u, 704u, 1216u, 1728u, 2240u, 4096u};
            const bool power_ok = has_pd0r_watts && (pd0r_watts < kPowerHardDroopW);
            std::printf("{\"probe\":\"W0-UP4-D2-v3\",\"mode\":\"%s\",\"shader_validation\":%s,\"pd0r_watts\":%.2f,\"pd0r_lt_290w\":%s,\"samples\":[",
                        mode.c_str(), shader_val_enabled ? "true" : "false", pd0r_watts, power_ok ? "true" : "false");
            for (size_t idx = 0; idx < m_vals.size(); ++idx) {
                const uint32_t mv = m_vals[idx];
                reinterpret_cast<W0ProbeEUniqArgs*>(ab + 1280)->m_slots = mv * kTopK;
                if (!flush_cold_slc(0xE000u + mv)) return 1;
                const bool ok = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                    [at setAddress:args_buf.gpuAddress + 1280 atIndex:0];
                    [enc setArgumentTable:at];
                    [enc setComputePipelineState:pso_e_uniq];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                if (!ok) return 1;
                const uint32_t e_uniq = *reinterpret_cast<const uint32_t*>(e_uniq_out.contents);
                const auto* cnt = reinterpret_cast<const uint32_t*>(exp_counts.contents);
                uint32_t max_mei = 0u, le4 = 0u, gt4 = 0u;
                for (uint32_t e = 0u; e < 384u; ++e) {
                    max_mei = std::max(max_mei, cnt[e]);
                    if (cnt[e] > 0u && cnt[e] <= 4u) ++le4;
                    else if (cnt[e] > 4u) ++gt4;
                }
                const bool split_e_allowed = (mv >= 1728u && mv <= 2240u && power_ok);
                std::printf("%s{\"M\":%u,\"E_uniq\":%u,\"M_e_max\":%u,\"small_le4\":%u,\"nax_gt4\":%u,\"split_e_allowed\":%s}",
                            idx ? "," : "", mv, e_uniq, max_mei, le4, gt4, split_e_allowed ? "true" : "false");
            }
            std::printf("]}\n");
            return (mode == "split_e" && !power_ok) ? 1 : 0;
        }

        if (mode == "tf_mid") {
            const std::vector<uint32_t> m_tots = {704u, 1216u, 1728u, 2240u};
            std::printf("{\"probe\":\"W0-UP4-D2-v3\",\"mode\":\"tf_mid\",\"shader_validation\":%s,\"samples\":[",
                        shader_val_enabled ? "true" : "false");
            for (size_t idx = 0; idx < m_tots.size(); ++idx) {
                const uint32_t mt = m_tots[idx];
                std::vector<double> samples_us;
                for (uint32_t r = 0u; r < kNumRepeats; ++r) {
                    if (!flush_cold_slc(0xF000u + mt + r)) return 1;
                    [ts_heap invalidateCounterRange:NSMakeRange(0, 4)];
                    const bool ok = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
                        encode_pf(enc, mt);
                        encode_moe(enc, pso_moe_bk64, 16u, kMoeN / 64u);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    });
                    if (!ok) return 1;
                    NSData* data = [ts_heap resolveCounterRange:NSMakeRange(0, 2)];
                    if (!data || data.length < 2 * sizeof(MTL4TimestampHeapEntry)) return 1;
                    const auto* ts = reinterpret_cast<const MTL4TimestampHeapEntry*>(data.bytes);
                    samples_us.push_back(ticks_to_us(ts[0].timestamp, ts[1].timestamp, freq_hz));
                }
                std::printf("%s{\"M_tot\":%u,\"tf_mid_us\":%.3f}", idx ? "," : "", mt, median_of(samples_us));
            }
            std::printf("]}\n");
            return 0;
        }

        if (mode == "mr4_vs_bm16") {
            auto bench_moe = [&](id<MTLComputePipelineState> pso, uint32_t m_rows, uint32_t n_tg) -> double {
                std::vector<double> s;
                for (uint32_t r = 0u; r < kNumRepeats; ++r) {
                    if (!flush_cold_slc(0xC000u + r * 8u + m_rows)) return -1.0;
                    [ts_heap invalidateCounterRange:NSMakeRange(0, 4)];
                    const bool ok = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
                        encode_moe(enc, pso, m_rows, n_tg);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    });
                    if (!ok) return -1.0;
                    NSData* data = [ts_heap resolveCounterRange:NSMakeRange(0, 2)];
                    if (!data || data.length < 2 * sizeof(MTL4TimestampHeapEntry)) return -1.0;
                    const auto* ts = reinterpret_cast<const MTL4TimestampHeapEntry*>(data.bytes);
                    s.push_back(ticks_to_us(ts[0].timestamp, ts[1].timestamp, freq_hz));
                }
                return median_of(s);
            };
            const double mr4_us  = bench_moe(pso_moe_mr4,  4u,  kMoeN / 128u);
            const double bk32_us = bench_moe(pso_moe_bk32, 16u, kMoeN / 64u);
            const double bk64_us = bench_moe(pso_moe_bk64, 16u, kMoeN / 64u);
            if (mr4_us < 0.0 || bk32_us < 0.0 || bk64_us < 0.0) return 1;
            std::printf(
                "{\"probe\":\"W0-UP4-D2-v3\",\"mode\":\"mr4_vs_bm16\",\"shader_validation\":%s,"
                "\"mr4_us\":%.3f,\"bm16_bk32_1buf_us\":%.3f,\"bm16_bk64_1buf_us\":%.3f}\n",
                shader_val_enabled ? "true" : "false", mr4_us, bk32_us, bk64_us);
            return 0;
        }

        // Default mode: 5-arm Latin-square single-CB bracketed overlap probe.
        std::vector<double> td_us, tp_us, tser_us, tdp_us, tpd_us, bbar_us, bovh_us;
        uint64_t bit_diffs = 0ULL;

        for (uint32_t r = 0u; r < kNumRepeats; ++r) {
            for (uint32_t step = 0u; step < kNumArms; ++step) {
                const uint32_t arm = (r + step) % kNumArms;
                if (arm == 0u) {
                    // Arm A_d: cold-SLC flush -> isolated decode
                    if (!flush_cold_slc(0xA000u + r * 32u + 0u)) return 1;
                    [ts_heap invalidateCounterRange:NSMakeRange(0, 4)];
                    const bool ok_d = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
                        encode_dec(enc, dec_out_a.gpuAddress);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    });
                    if (!ok_d) return 1;
                    NSData* dd = [ts_heap resolveCounterRange:NSMakeRange(0, 2)];
                    if (!dd || dd.length < 2 * sizeof(MTL4TimestampHeapEntry)) return 1;
                    const auto* tsd = reinterpret_cast<const MTL4TimestampHeapEntry*>(dd.bytes);
                    td_us.push_back(ticks_to_us(tsd[0].timestamp, tsd[1].timestamp, freq_hz));

                    // Mandatory cold-SLC 128 MiB flush + barrier BETWEEN Arm A_d and Arm A_p!
                    if (!flush_cold_slc(0xA000u + r * 32u + 1u)) return 1;
                    [ts_heap invalidateCounterRange:NSMakeRange(0, 4)];
                    const bool ok_p = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
                        encode_pf(enc, 1024u);
                        encode_moe(enc, pso_moe_bk64, 16u, kMoeN / 64u);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    });
                    if (!ok_p) return 1;
                    NSData* dp = [ts_heap resolveCounterRange:NSMakeRange(0, 2)];
                    if (!dp || dp.length < 2 * sizeof(MTL4TimestampHeapEntry)) return 1;
                    const auto* tsp = reinterpret_cast<const MTL4TimestampHeapEntry*>(dp.bytes);
                    tp_us.push_back(ticks_to_us(tsp[0].timestamp, tsp[1].timestamp, freq_hz));
                    continue;
                }

                if (!flush_cold_slc(0xA000u + r * 32u + arm * 2u)) return 1;
                [ts_heap invalidateCounterRange:NSMakeRange(0, 16)];
                const bool ok = commit_and_wait(^(id<MTL4ComputeCommandEncoder> enc) {
                    encode_device_barrier(enc);
                    [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
                    if (arm == 1u) {
                        // Arm B: serial decode -> barrier -> prefill (+ MoE)
                        encode_dec(enc, dec_out_a.gpuAddress);
                        encode_device_barrier(enc);
                        encode_pf(enc, 1024u);
                        encode_moe(enc, pso_moe_bk64, 16u, kMoeN / 64u);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    } else if (arm == 2u) {
                        // Arm C: unbarriered decode -> prefill (+ MoE)
                        encode_dec(enc, dec_out_c.gpuAddress);
                        encode_pf(enc, 1024u);
                        encode_moe(enc, pso_moe_bk64, 16u, kMoeN / 64u);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    } else if (arm == 3u) {
                        // Arm D: unbarriered prefill (+ MoE) -> decode
                        encode_pf(enc, 1024u);
                        encode_moe(enc, pso_moe_bk64, 16u, kMoeN / 64u);
                        encode_dec(enc, dec_out_c.gpuAddress);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                    } else {
                        // Arm E: barrier-drain + null-kernel overhead calibration
                        encode_dec(enc, dec_out_a.gpuAddress);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
                        encode_null(enc, r);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:2];
                        encode_null(enc, r + 1u);
                        encode_null(enc, r + 2u);
                        encode_device_barrier(enc);
                        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:3];
                    }
                });
                if (!ok) return 1;

                NSData* data = [ts_heap resolveCounterRange:NSMakeRange(0, 4)];
                if (!data || data.length < 4 * sizeof(MTL4TimestampHeapEntry)) {
                    std::fprintf(stderr, "FATAL: resolveCounterRange failed\n");
                    return 1;
                }
                const auto* ts = reinterpret_cast<const MTL4TimestampHeapEntry*>(data.bytes);
                if (arm == 1u) {
                    tser_us.push_back(ticks_to_us(ts[0].timestamp, ts[1].timestamp, freq_hz));
                } else if (arm == 2u) {
                    tdp_us.push_back(ticks_to_us(ts[0].timestamp, ts[1].timestamp, freq_hz));
                    const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(dec_out_a.contents);
                    const uint8_t* c_bytes = reinterpret_cast<const uint8_t*>(dec_out_c.contents);
                    for (size_t i = 0; i < dec_out_a.length; ++i) {
                        if (a_bytes[i] != c_bytes[i]) ++bit_diffs;
                    }
                } else if (arm == 3u) {
                    tpd_us.push_back(ticks_to_us(ts[0].timestamp, ts[1].timestamp, freq_hz));
                } else {
                    bbar_us.push_back(ticks_to_us(ts[1].timestamp, ts[2].timestamp, freq_hz));
                    bovh_us.push_back(ticks_to_us(ts[2].timestamp, ts[3].timestamp, freq_hz));
                }
            }
        }

        uint64_t pg1 = 0ULL;
        if (!read_pageouts(&pg1, &pg_kr)) {
            std::fprintf(stderr, "FATAL: final host_statistics64(HOST_VM_INFO64) failed kr=%d\n", int(pg_kr));
            return 1;
        }
        const int64_t pageouts_delta = int64_t(pg1) - int64_t(pg0);
        const ProbeMetrics m = compute_metrics(
            td_us, tp_us, tser_us, tdp_us, tpd_us, bbar_us, bovh_us, bit_diffs, pageouts_delta);

        std::printf(
            "{\"probe\":\"W0-UP4-D2-v3\",\"mode\":\"overlap\",\"shader_validation\":%s,"
            "\"t_d_us\":%.3f,\"t_p_us\":%.3f,\"t_ser_us\":%.3f,"
            "\"t_dp_us\":%.3f,\"t_pd_us\":%.3f,\"b_bar_us\":%.3f,\"b_ovh_null_us\":%.3f,"
            "\"eta_barrier_elim\":%.6f,\"eta_true_overlap\":%.6f,\"eta_vs_serial_net\":%.6f,"
            "\"bit_diffs\":%llu,\"pageouts_delta\":%lld,\"gate_passed\":%s}\n",
            shader_val_enabled ? "true" : "false",
            m.t_d_us, m.t_p_us, m.t_ser_us, m.t_dp_us, m.t_pd_us, m.b_bar_us, m.b_ovh_null_us,
            m.eta_barrier_elim, m.eta_true_overlap, m.eta_vs_serial_net,
            (unsigned long long)m.bit_diffs, (long long)m.pageouts_delta,
            m.gate_passed ? "true" : "false");
        return m.gate_passed ? 0 : 1;
    }
}
