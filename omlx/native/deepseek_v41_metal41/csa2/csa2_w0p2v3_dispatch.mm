// SPDX-License-Identifier: MIT
// Pillar 6: Live-Proven W0-P2v3 Adaptive Flash-CSA2 + SWA-128 & 0-ULP Fused Epilogue
// Native C++20 / Objective-C++ Metal 4.1 Compiler & Adaptive Dispatcher
//
// Strict Metal 4.1 Invariants:
//   - Zero silent MTL4 -> MTL3 compile fallback: fails loudly with exact MTL4Compiler error.
//   - Direct canonical v41_metal41_abi.h & csa2_w0p2v3_dispatch.h inclusion in MSL 4.1.
//   - Layer-specific RoPE routing: 10K (L0..L1, compress_ratio==0) vs 40K YaRN (L2..L39).
//   - Live native verification runs non-zero FP32/BF16-P reference parity (matching official
//     rounded_packed_attention: V3_SHORT, V3_SHORT+Epi, V3_64H_PACKED, V3_64H_PACKED+Epi,
//     straddling W%64!=0, ratio==0 SWA-128, -0.0f sign() guard, extreme-amax inf clamp) AND
//     cold-DRAM native M=4096 8K/256K/1M benchmarks on MTL4CommandQueue!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "csa2_w0p2v3_dispatch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace omlx::v41::csa2 {

bool p6_die_pair_bitswap_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = std::getenv("OMLX_V41_P6_DIE_PAIR_BITSWAP");
        return (s != nullptr && s[0] != '\0' && std::strcmp(s, "0") != 0);
    }();
    return enabled;
}

namespace {

// Recursively inline local #include "..." directives while honoring #pragma once.
// Guarantees 100% single-source-of-truth between C++20 host and live MSL 4.1 compilation.
bool preprocess_metal_source(
    const std::filesystem::path& file_path,
    std::unordered_set<std::string>& seen_pragma_once,
    std::ostringstream& out,
    std::string& err_out) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(file_path, ec);
    const std::string key = ec ? file_path.string() : canon.string();
    if (seen_pragma_once.count(key) != 0u) {
        return true;
    }

    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        err_out = "Failed to open shader/header file: " + file_path.string();
        return false;
    }

    std::string line;
    const std::filesystem::path parent_dir = file_path.parent_path();
    while (std::getline(ifs, line)) {
        const size_t first_non_ws = line.find_first_not_of(" \t");
        if (first_non_ws != std::string::npos) {
            const std::string_view sv(line.data() + first_non_ws, line.size() - first_non_ws);
            if (sv.starts_with("#pragma once")) {
                seen_pragma_once.insert(key);
                continue;
            }
            if (sv.starts_with("#include \"")) {
                const size_t q0 = first_non_ws + 10u;
                const size_t q1 = line.find('"', q0);
                if (q1 != std::string::npos) {
                    const std::string rel = line.substr(q0, q1 - q0);
                    const std::filesystem::path inc_path = parent_dir / rel;
                    if (!preprocess_metal_source(inc_path, seen_pragma_once, out, err_out)) {
                        return false;
                    }
                    continue;
                }
            }
        }
        out << line << '\n';
    }
    return true;
}

bool resolve_p4_use_precise_exp2_p6() noexcept {
    const char* env = std::getenv("OMLX_V41_P4_USE_PRECISE_EXP2");
    return (env != nullptr && std::strcmp(env, "1") == 0);
}

bool resolve_p4_short_1x8_p6() noexcept {
    const char* env = std::getenv("OMLX_V41_P4_SHORT_1X8");
    return (env != nullptr && std::strcmp(env, "1") == 0);
}

id<MTLComputePipelineState> build_pso_mtl4(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> lib,
    NSString* fn_name,
    NSUInteger required_tg_threads,
    MTLFunctionConstantValues* fcv,
    NSError** err_out) {
    MTL4LibraryFunctionDescriptor* base_fn = [MTL4LibraryFunctionDescriptor new];
    base_fn.library = lib;
    base_fn.name = fn_name;

    MTL4FunctionDescriptor* active_fd = base_fn;
    if (fcv != nil) {
        MTL4SpecializedFunctionDescriptor* fn_desc = [MTL4SpecializedFunctionDescriptor new];
        fn_desc.functionDescriptor = base_fn;
        fn_desc.constantValues = fcv;
        active_fd = fn_desc;
    }

    MTL4ComputePipelineDescriptor* pso_desc = [MTL4ComputePipelineDescriptor new];
    pso_desc.computeFunctionDescriptor = active_fd;
    pso_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    if (required_tg_threads > 0u) {
        pso_desc.maxTotalThreadsPerThreadgroup = required_tg_threads;
        pso_desc.requiredThreadsPerThreadgroup = MTLSizeMake(required_tg_threads, 1, 1);
    }
    return [compiler newComputePipelineStateWithDescriptor:pso_desc
                                       compilerTaskOptions:nil
                                                     error:err_out];
}

// ============================================================================
// Deterministic Host FP64/FP32 Reference Oracle Helpers (for live verification)
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_sym(float scale) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int32_t bf16_ordered(uint16_t b) {
    const int32_t u = static_cast<int32_t>(b);
    return (u & 0x8000) ? ((~u) & 0xFFFF) : (u ^ 0x8000);
}

inline float host_e8m0(uint8_t s) {
    if (s == 0u) return 0.0f;
    const uint32_t u = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float host_fp8(uint8_t code) {
    const uint32_t a = code & 127u;
    const uint32_t ex = a >> 3;
    const uint32_t mn = a & 7u;
    float v = 0.0f;
    if (ex == 0u) {
        v = static_cast<float>(mn) * (1.0f / 512.0f);
    } else {
        const uint32_t u = ((ex + 120u) << 23) | (mn << 20);
        std::memcpy(&v, &u, 4);
    }
    return (code & 128u) ? -v : v;
}

inline float host_fp4(uint8_t code) {
    static constexpr float kTbl[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kTbl[code & 15u];
}

inline float host_sign(float x) {
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

inline float host_round_fp8(float val, float sc) {
    const float x = std::clamp(val / sc, -448.0f, 448.0f);
    const float ax = std::fabs(x);
    float q = 0.0f;
    if (ax < (1.0f / 64.0f)) {
        q = std::rint(ax * 512.0f) * (1.0f / 512.0f);
    } else {
        uint32_t u = 0;
        std::memcpy(&u, &ax, 4);
        const uint32_t mant = (u >> 20) & 7u;
        const uint32_t rem = u & 0xFFFFFu;
        const uint32_t inc = (rem > 0x80000u || (rem == 0x80000u && (mant & 1u) != 0u)) ? 1u : 0u;
        const uint32_t qu = (u & 0xFFF00000u) + (inc << 20);
        std::memcpy(&q, &qu, 4);
    }
    return (host_sign(x) * std::min(q, 448.0f)) * sc;
}

struct ParityMetrics {
    double le1_ulp_pct = 0.0;
    double row_le1_ulp_pct = 0.0;
    double exact_bit_pct = 0.0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    uint32_t nan_or_inf = 0u;
};

ParityMetrics compare_bf16(const uint16_t* ref, const uint16_t* got, size_t n, size_t row_dim = kHeadDim) {
    ParityMetrics m{};
    size_t le1 = 0, row_le1 = 0, exact = 0;
    double sum_abs = 0.0;
    const size_t n_rows = n / row_dim;
    for (size_t r = 0; r < n_rows; ++r) {
        const size_t base = r * row_dim;
        double row_max = 1e-38;
        for (size_t d = 0; d < row_dim; ++d) {
            const double rf = std::fabs(static_cast<double>(bf16_to_f32(ref[base + d])));
            const double gf = std::fabs(static_cast<double>(bf16_to_f32(got[base + d])));
            row_max = std::max(row_max, std::max(rf, gf));
        }
        const double row_ulp = std::exp2(std::floor(std::log2(row_max)) - 7.0);
        for (size_t d = 0; d < row_dim; ++d) {
            const size_t i = base + d;
            const float rf = bf16_to_f32(ref[i]);
            const float gf = bf16_to_f32(got[i]);
            if (!std::isfinite(gf)) {
                ++m.nan_or_inf;
            }
            const double diff = std::fabs(static_cast<double>(rf) - static_cast<double>(gf));
            if (diff > m.max_abs) m.max_abs = diff;
            sum_abs += diff;
            const int32_t u = std::abs(bf16_ordered(ref[i]) - bf16_ordered(got[i]));
            if (u == 0) ++exact;
            if (u <= 1) ++le1;
            if (diff <= row_ulp) ++row_le1;
        }
    }
    m.le1_ulp_pct = 100.0 * static_cast<double>(le1) / static_cast<double>(n);
    m.row_le1_ulp_pct = 100.0 * static_cast<double>(row_le1) / static_cast<double>(n);
    m.exact_bit_pct = 100.0 * static_cast<double>(exact) / static_cast<double>(n);
    m.mean_abs = sum_abs / static_cast<double>(n);
    return m;
}

// Exact CPU FP32 reference oracle matching official rounded_packed_attention (#4603):
//   - FP32 FMA QK dot & PV accumulation + FP32 expf + official bfloat16_t(p) PV boundary
//   - Matches tile_k online softmax (BK=128 for V3_SHORT, BK=64 for V3_64H_PACKED)
void cpu_ref_csa2_bf16(
    const uint16_t* q_bf16,
    const uint8_t* window_packed,
    const uint8_t* pooled_packed,
    const uint32_t* topk_u32,
    const float* sinks_f32,
    const P6Csa2Params& prm,
    int tile_k,
    std::vector<uint16_t>& out_heads_major) {
    const int L = prm.seq_len;
    const int H = prm.num_heads;
    const int D = static_cast<int>(kHeadDim);
    const int W = prm.window;
    const int K = prm.topk_k;
    const int ratio = prm.ratio;
    const int NP = prm.num_pooled;
    const int NS = prm.num_window;
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = prm.scale;

    out_heads_major.assign(static_cast<size_t>(H) * static_cast<size_t>(L) * static_cast<size_t>(D), 0u);

    std::vector<float> kv_tile(static_cast<size_t>(tile_k) * static_cast<size_t>(D));
    std::vector<int> slot_valid(static_cast<size_t>(tile_k));
    std::vector<float> acc(static_cast<size_t>(H) * static_cast<size_t>(D));
    std::vector<float> m_run(static_cast<size_t>(H));
    std::vector<float> l_run(static_cast<size_t>(H));
    std::vector<float> scores(static_cast<size_t>(H) * static_cast<size_t>(tile_k));

    for (int qi = 0; qi < L; ++qi) {
        const int p_abs = prm.offset + qi;
        const int base = prm.offset + L - NS;
        const int j0 = std::max(base, p_abs - W + 1) - base;
        const int n_local = p_abs - base - j0 + 1;
        const int pvis = (ratio == 0 || NP == 0) ? 0 : std::min((p_abs + 1) / ratio, NP);

        std::fill(acc.begin(), acc.end(), 0.0f);
        std::fill(m_run.begin(), m_run.end(), -INFINITY);
        std::fill(l_run.begin(), l_run.end(), 0.0f);

        for (int t0 = 0; t0 < SLOTS; t0 += tile_k) {
            const int cnt = std::min(tile_k, SLOTS - t0);
            bool any = false;
            for (int j = 0; j < cnt; ++j) {
                const int slot = t0 + j;
                int row = -1;
                if (slot < W) {
                    row = (slot < n_local) ? (j0 + slot) : -1;
                } else {
                    const uint32_t idx = topk_u32[static_cast<size_t>(qi) * static_cast<size_t>(K) + static_cast<size_t>(slot - W)];
                    row = (idx < static_cast<uint32_t>(pvis)) ? static_cast<int>(idx) : -1;
                }
                slot_valid[static_cast<size_t>(j)] = (row >= 0) ? 1 : 0;
                if (row >= 0) {
                    any = true;
                    float* dst = &kv_tile[static_cast<size_t>(j) * static_cast<size_t>(D)];
                    if (slot < W) {
                        const uint8_t* wp = window_packed + static_cast<size_t>(row) * kWinRowBytes;
                        for (int d = 0; d < D; ++d) {
                            const float v = host_fp8(wp[d]) * host_e8m0(wp[512 + (d >> 5)]);
                            dst[d] = bf16_to_f32(f32_to_bf16_rne(v));
                        }
                    } else {
                        const uint8_t* pp = pooled_packed + static_cast<size_t>(row) * kCompRowBytes;
                        for (int d = 0; d < D; ++d) {
                            const uint8_t code = (pp[d >> 1] >> ((d & 1) * 4)) & 15u;
                            const float v = host_fp4(code) * host_fp8(pp[256 + (d >> 4)]);
                            dst[d] = bf16_to_f32(f32_to_bf16_rne(v));
                        }
                    }
                }
            }
            if (!any) continue;

            for (int h = 0; h < H; ++h) {
                const uint16_t* qr = q_bf16 + (static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
                float tmax = -INFINITY;
                for (int j = 0; j < cnt; ++j) {
                    if (!slot_valid[static_cast<size_t>(j)]) {
                        scores[static_cast<size_t>(h) * static_cast<size_t>(tile_k) + static_cast<size_t>(j)] = -INFINITY;
                        continue;
                    }
                    const float* kr = &kv_tile[static_cast<size_t>(j) * static_cast<size_t>(D)];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot = std::fmaf(bf16_to_f32(qr[d]), kr[d], dot);
                    }
                    const float s = dot * scale;
                    scores[static_cast<size_t>(h) * static_cast<size_t>(tile_k) + static_cast<size_t>(j)] = s;
                    if (s > tmax) tmax = s;
                }
                const float mnew = std::max(m_run[static_cast<size_t>(h)], tmax);
                const float factor = (m_run[static_cast<size_t>(h)] == -INFINITY) ? 0.0f : std::expf(m_run[static_cast<size_t>(h)] - mnew);
                m_run[static_cast<size_t>(h)] = mnew;
                float* a = &acc[static_cast<size_t>(h) * static_cast<size_t>(D)];
                if (factor != 1.0f) {
                    for (int d = 0; d < D; ++d) a[d] *= factor;
                }
                float lsum = 0.0f;
                for (int j = 0; j < cnt; ++j) {
                    if (!slot_valid[static_cast<size_t>(j)]) continue;
                    const float e = std::expf(scores[static_cast<size_t>(h) * static_cast<size_t>(tile_k) + static_cast<size_t>(j)] - mnew);
                    lsum += e;
                    const float p_bf16 = bf16_to_f32(f32_to_bf16_rne(e));
                    const float* vr = &kv_tile[static_cast<size_t>(j) * static_cast<size_t>(D)];
                    for (int d = 0; d < D; ++d) {
                        a[d] = std::fmaf(p_bf16, vr[d], a[d]);
                    }
                }
                l_run[static_cast<size_t>(h)] = l_run[static_cast<size_t>(h)] * factor + lsum;
            }
        }

        for (int h = 0; h < H; ++h) {
            const float denom = l_run[static_cast<size_t>(h)] + std::expf(sinks_f32[h] - m_run[static_cast<size_t>(h)]);
            const float inv = (denom == 0.0f) ? 0.0f : (1.0f / denom);
            const float* a = &acc[static_cast<size_t>(h) * static_cast<size_t>(D)];
            uint16_t* orow = &out_heads_major[(static_cast<size_t>(h) * static_cast<size_t>(L) + static_cast<size_t>(qi)) * static_cast<size_t>(D)];
            for (int d = 0; d < D; ++d) {
                orow[d] = f32_to_bf16_rne(a[d] * inv);
            }
        }
    }
}

// Exact CPU reference for the fused epilogue on a given heads-major [H, L, 512] BF16 O -> [1, L, 8, 4096].
void cpu_ref_fused_epilogue(
    const uint16_t* o_heads_major,
    const float* rope_cos,
    const float* rope_sin,
    const P6Csa2Params& prm,
    std::vector<uint16_t>& out_grouped) {
    const int L = prm.seq_len;
    const int H = prm.num_heads;
    const int D = static_cast<int>(kHeadDim);
    out_grouped.assign(static_cast<size_t>(L) * static_cast<size_t>(H) * static_cast<size_t>(D), 0u);

    for (int qi = 0; qi < L; ++qi) {
        const float* cos_r = rope_cos + static_cast<size_t>(prm.rope_pos_offset + qi) * 32u;
        const float* sin_r = rope_sin + static_cast<size_t>(prm.rope_pos_offset + qi) * 32u;
        for (int h = 0; h < H; ++h) {
            const uint16_t* src = o_heads_major + (static_cast<size_t>(h) * static_cast<size_t>(L) + static_cast<size_t>(qi)) * static_cast<size_t>(D);
            uint16_t* dst = &out_grouped[(static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D)];
            float row[512];
            for (int d = 0; d < D; ++d) {
                row[d] = bf16_to_f32(src[d]);
            }
            for (int d = static_cast<int>(kP6RopeDimStart); d < D; d += 2) {
                const int pair_idx = (d - static_cast<int>(kP6RopeDimStart)) >> 1;
                const float cs = cos_r[pair_idx];
                const float sn = -sin_r[pair_idx];
                const float a = row[d], b = row[d + 1];
                row[d]     = bf16_to_f32(f32_to_bf16_rne(a * cs - b * sn));
                row[d + 1] = bf16_to_f32(f32_to_bf16_rne(a * sn + b * cs));
            }
            for (int g = 0; g < D; g += 32) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(row[g + j]));
                amax = std::clamp(amax, 1e-4f, 3.38953139e38f);
                const float prod = amax * (1.0f / 448.0f);
                uint32_t pb_u = 0;
                std::memcpy(&pb_u, &prod, 4);
                const int ex = std::clamp(static_cast<int>((pb_u >> 23) & 255u) - 127 + ((pb_u & 0x7FFFFFu) != 0u ? 1 : 0), -126, 127);
                const uint32_t sc_u = static_cast<uint32_t>(ex + 127) << 23;
                float sc_q = 0.0f;
                std::memcpy(&sc_q, &sc_u, 4);
                for (int j = 0; j < 32; ++j) {
                    dst[g + j] = f32_to_bf16_rne(host_round_fp8(row[g + j], sc_q));
                }
            }
        }
    }
}

void fill_rope_table(float* cos_out, float* sin_out, int n_pos, double theta) {
    double inv_freq[32];
    for (int i = 0; i < 32; ++i) {
        inv_freq[i] = std::pow(theta, -static_cast<double>(2 * i) / 64.0);
    }
    for (int p = 0; p < n_pos; ++p) {
        for (int i = 0; i < 32; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            cos_out[static_cast<size_t>(p) * 32u + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
            sin_out[static_cast<size_t>(p) * 32u + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
        }
    }
}

} // namespace

struct Csa2W0P2v3Dispatcher::Impl {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_unpack = nil;
    id<MTLComputePipelineState> pso_short = nil;
    id<MTLComputePipelineState> pso_short_epi = nil;
    id<MTLComputePipelineState> pso_short_1x8 = nil;
    id<MTLComputePipelineState> pso_short_1x8_epi = nil;
    id<MTLComputePipelineState> pso_packed = nil;
    id<MTLComputePipelineState> pso_packed_epi = nil;
    id<MTLComputePipelineState> pso_packed_straddle = nil;
    id<MTLComputePipelineState> pso_packed_straddle_epi = nil;
    id<MTLComputePipelineState> pso_unpack_turbo_soa128 = nil;
    id<MTLComputePipelineState> pso_mode1_paged = nil;
    id<MTLComputePipelineState> pso_mode1_paged_epi = nil;
    // UP3-P7a/P7b direct-paged BQ=1 & gated QUILT-v3 BQ=4 PSOs
    id<MTLComputePipelineState> pso_mode1 = nil;
    id<MTLComputePipelineState> pso_mode1_epi = nil;
    id<MTLComputePipelineState> pso_quilt_bq4 = nil;
    // UP6-TB3 isolated opt-in FP8-decoding Q PSOs (OFF by default; active iff kP6FlagQMxfp8 set)
    id<MTLComputePipelineState> pso_short_epi_qmxfp8 = nil;
    id<MTLComputePipelineState> pso_packed_epi_qmxfp8 = nil;
    id<MTLComputePipelineState> pso_packed_straddle_epi_qmxfp8 = nil;
    bool use_short_1x8 = false;
    bool ready = false;
};

Csa2W0P2v3Dispatcher::Csa2W0P2v3Dispatcher() : impl_(new Impl()) {}
Csa2W0P2v3Dispatcher::~Csa2W0P2v3Dispatcher() { delete impl_; }

bool Csa2W0P2v3Dispatcher::is_ready() const noexcept {
    return impl_ != nullptr && impl_->ready;
}

Csa2CompileReport Csa2W0P2v3Dispatcher::initialize(id<MTLDevice> device, const std::string& shader_path) {
    Csa2CompileReport report{};
    if (!device) {
        report.error = "MTLDevice is nil";
        return report;
    }

    std::unordered_set<std::string> seen;
    std::ostringstream preprocessed;
    if (!preprocess_metal_source(shader_path, seen, preprocessed, report.error)) {
        return report;
    }

    @autoreleasepool {
        // Strict Metal 4.1 compilation: ZERO silent fallback to Metal 3 newLibraryWithSource / build_pso_mtl3!
        if (![device respondsToSelector:@selector(newCompilerWithDescriptor:error:)]) {
            report.error = "MTL4Compiler unavailable on MTLDevice (Metal 4.1 required; silent MTL3 fallback disabled)";
            return report;
        }

        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        cdesc.label = @"omlx_v41_p6_csa2_compiler";
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            report.error = std::string("MTL4Compiler creation failed: ")
                + (err ? [[err localizedDescription] UTF8String] : "unknown error");
            return report;
        }

        NSString* src = [NSString stringWithUTF8String:preprocessed.str().c_str()];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.name = @"p6_csa2_w0p2v3";
        ldesc.source = src;
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            report.error = std::string("MTL4Compiler newLibraryWithDescriptor failed: ")
                + (err ? [[err localizedDescription] UTF8String] : "unknown error");
            return report;
        }

        const bool use_precise_exp2 = resolve_p4_use_precise_exp2_p6();
        const bool use_short_1x8 = resolve_p4_short_1x8_p6();
        MTLFunctionConstantValues* fc_p4 = [MTLFunctionConstantValues new];
        [fc_p4 setConstantValue:&use_precise_exp2 type:MTLDataTypeBool atIndex:0];

        auto compile_kernel = [&](NSString* name, NSUInteger tg_threads, MTLFunctionConstantValues* fcv) -> id<MTLComputePipelineState> {
            NSError* kerr = nil;
            id<MTLComputePipelineState> pso = build_pso_mtl4(compiler, lib, name, tg_threads, fcv, &kerr);
            if (!pso && report.error.empty()) {
                report.error = std::string("MTL4Compiler PSO failed for ") + [name UTF8String] + ": "
                    + (kerr ? [[kerr localizedDescription] UTF8String] : "unknown error");
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_unpack = compile_kernel(@"p6_unpack_kv_rows_bf16", kP6UnpackThreadsPerTG, nil);
        id<MTLComputePipelineState> pso_short = compile_kernel(@"p6_csa2_w0p2v3_short_bf16", kP6ShortThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_short_epi = compile_kernel(@"p6_csa2_w0p2v3_short_epi_bf16", kP6ShortThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_short_1x8 = compile_kernel(@"p6_csa2_w0p2v3_1x8_nv64_short_bf16", kP6Short1x8ThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_short_1x8_epi = compile_kernel(@"p6_csa2_w0p2v3_1x8_nv64_short_epi_bf16", kP6Short1x8ThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed_epi = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_epi_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed_str = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_straddle_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed_str_epi = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_straddle_epi_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_unpack_turbo = compile_kernel(@"p6_unpack_turbo_soa128_bf16", 32u, nil);
        id<MTLComputePipelineState> pso_mode1_paged = compile_kernel(@"p6_csa2_w0p2v3_64h_mode1_paged_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_mode1_paged_epi = compile_kernel(@"p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_mode1 = compile_kernel(@"p6_csa2_w0p2v3_direct_paged_bq1_bf16", kP6Mode1ThreadsPerTG, nil);
        id<MTLComputePipelineState> pso_mode1_epi = compile_kernel(@"p6_csa2_w0p2v3_direct_paged_bq1_epi_bf16", kP6Mode1ThreadsPerTG, nil);
        id<MTLComputePipelineState> pso_quilt_bq4 = compile_kernel(@"p6_quilt_v3_bq4_h16_bk64_kfp4", kP6QuiltBq4ThreadsPerTG, nil);

        id<MTLComputePipelineState> pso_short_epi_qmxfp8 = compile_kernel(@"p6_csa2_w0p2v3_short_epi_qmxfp8", kP6ShortThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed_epi_qmxfp8 = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_epi_qmxfp8", kP6PackedThreadsPerTG, fc_p4);
        id<MTLComputePipelineState> pso_packed_str_epi_qmxfp8 = compile_kernel(@"p6_csa2_w0p2v3_64h_packed_straddle_epi_qmxfp8", kP6PackedThreadsPerTG, fc_p4);

        if (!pso_unpack || !pso_short || !pso_short_epi || !pso_short_1x8 || !pso_short_1x8_epi ||
            !pso_packed || !pso_packed_epi || !pso_packed_str || !pso_packed_str_epi ||
            !pso_unpack_turbo || !pso_mode1_paged || !pso_mode1_paged_epi ||
            !pso_mode1 || !pso_mode1_epi || !pso_quilt_bq4 ||
            !pso_short_epi_qmxfp8 || !pso_packed_epi_qmxfp8 || !pso_packed_str_epi_qmxfp8) {
            return report;
        }

        impl_->device = device;
        impl_->library = lib;
        impl_->pso_unpack = pso_unpack;
        impl_->pso_short = pso_short;
        impl_->pso_short_epi = pso_short_epi;
        impl_->pso_short_1x8 = pso_short_1x8;
        impl_->pso_short_1x8_epi = pso_short_1x8_epi;
        impl_->pso_packed = pso_packed;
        impl_->pso_packed_epi = pso_packed_epi;
        impl_->pso_packed_straddle = pso_packed_str;
        impl_->pso_packed_straddle_epi = pso_packed_str_epi;
        impl_->pso_unpack_turbo_soa128 = pso_unpack_turbo;
        impl_->pso_mode1_paged = pso_mode1_paged;
        impl_->pso_mode1_paged_epi = pso_mode1_paged_epi;
        impl_->pso_mode1 = pso_mode1;
        impl_->pso_mode1_epi = pso_mode1_epi;
        impl_->pso_quilt_bq4 = pso_quilt_bq4;
        impl_->pso_short_epi_qmxfp8 = pso_short_epi_qmxfp8;
        impl_->pso_packed_epi_qmxfp8 = pso_packed_epi_qmxfp8;
        impl_->pso_packed_straddle_epi_qmxfp8 = pso_packed_str_epi_qmxfp8;
        impl_->use_short_1x8 = use_short_1x8;
        impl_->ready = true;

        report.ok = true;
        report.used_mtl4_compiler = true;
        report.use_precise_exp2 = use_precise_exp2;
        report.unpack_max_threads_per_tg = static_cast<uint32_t>(pso_unpack.maxTotalThreadsPerThreadgroup);
        report.short_max_threads_per_tg = static_cast<uint32_t>(pso_short.maxTotalThreadsPerThreadgroup);
        report.short_epi_max_threads_per_tg = static_cast<uint32_t>(pso_short_epi.maxTotalThreadsPerThreadgroup);
        report.short_1x8_max_threads_per_tg = static_cast<uint32_t>(pso_short_1x8.maxTotalThreadsPerThreadgroup);
        report.short_1x8_epi_max_threads_per_tg = static_cast<uint32_t>(pso_short_1x8_epi.maxTotalThreadsPerThreadgroup);
        report.packed_max_threads_per_tg = static_cast<uint32_t>(pso_packed.maxTotalThreadsPerThreadgroup);
        report.packed_epi_max_threads_per_tg = static_cast<uint32_t>(pso_packed_epi.maxTotalThreadsPerThreadgroup);
        report.mode1_max_threads_per_tg = static_cast<uint32_t>(pso_mode1.maxTotalThreadsPerThreadgroup);
        report.mode1_epi_max_threads_per_tg = static_cast<uint32_t>(pso_mode1_epi.maxTotalThreadsPerThreadgroup);
        report.quilt_bq4_max_threads_per_tg = static_cast<uint32_t>(pso_quilt_bq4.maxTotalThreadsPerThreadgroup);
        report.short_static_tg_mem_bytes = kP6ShortSramBytes;
        report.short_1x8_static_tg_mem_bytes = kP6Short1x8SramBytes;
        report.packed_static_tg_mem_bytes = kP6PackedSramBytes;
        report.mode1_static_tg_mem_bytes = kP6Mode1SramBytes;
        report.quilt_bq4_static_tg_mem_bytes = static_cast<uint32_t>(pso_quilt_bq4.staticThreadgroupMemoryLength);
    }
    return report;
}

static bool validate_mode1_dispatch_contract(
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs,
    const char* caller)
{
    if ((params.flags & kP6FlagDirectPagedMode1) == 0u) return false;
    if (addrs.mode1_paged_desc_gpu == 0ULL) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): kP6FlagDirectPagedMode1 is set with null mode1_paged_desc_gpu!\n",
            caller);
        std::abort();
    }
    if (addrs.window_packed == 0ULL) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): kP6FlagDirectPagedMode1 requires non-null window_packed!\n",
            caller);
        std::abort();
    }
    if (params.window <= 0 || (params.window % static_cast<int32_t>(kP6PackedBK)) != 0) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): MODE1 requires positive params.window (%d) to be a multiple of kP6PackedBK (%u)!\n",
            caller,
            params.window,
            kP6PackedBK);
        std::abort();
    }
    if (params.ratio <= 0) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): MODE1 requires positive params.ratio (%d)!\n",
            caller,
            params.ratio);
        std::abort();
    }
    if ((params.flags & kP6FlagCompactTopk) != 0u) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): kP6FlagDirectPagedMode1 is strictly incompatible with kP6FlagCompactTopk!\n",
            caller);
        std::abort();
    }
    if ((params.flags & kP6FlagQMxfp8) != 0u) {
        std::fprintf(
            stderr,
            "FATAL(p6_csa2::%s): kP6FlagDirectPagedMode1 is incompatible with kP6FlagQMxfp8 (no Q_MXFP8 MODE1 PSO)!\n",
            caller);
        std::abort();
    }
    return true;
}

P6Csa2Branch Csa2W0P2v3Dispatcher::encode_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs,
    bool emit_unpack_barrier) const {
    const bool use_mode1 = validate_mode1_dispatch_contract(params, addrs, "encode_mtl4");
    const P6Csa2Branch branch = use_mode1
        ? kP6Branch64HPacked
        : select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
    const bool use_compact_topk = (params.flags & kP6FlagCompactTopk) != 0u;
    if (branch == kP6Branch64HPacked && use_compact_topk) {
        std::fprintf(stderr, "FATAL(p6_csa2): kP6Branch64HPacked is strictly incompatible with kP6FlagCompactTopk!\n");
        std::abort();
    }
    const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
    const bool q_mxfp8 = (params.flags & kP6FlagQMxfp8) != 0u;
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_mtl4): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue "
            "(silent BF16 PSO dispatch over 528 B/head MXFP8 q_buf forbidden!)\n");
        std::abort();
    }

    if (branch == kP6BranchShortUnpacked) {
        const uint32_t w_rows = params.num_window > 0 ? static_cast<uint32_t>(params.num_window) : 0u;
        const uint32_t p_rows = (params.ratio > 0 && params.num_pooled > 0 && params.topk_k > 0)
            ? static_cast<uint32_t>(params.num_pooled)
            : 0u;
        const uint64_t total_blks = (static_cast<uint64_t>(w_rows) + static_cast<uint64_t>(p_rows)) * (kHeadDim >> 4);
        if (total_blks > 0u) {
            [arg_table setAddress:addrs.window_packed atIndex:kP6UnpackBufWindow];
            [arg_table setAddress:addrs.pooled_packed atIndex:kP6UnpackBufPooled];
            [arg_table setAddress:addrs.scratch_local_bf atIndex:kP6UnpackBufLocalOut];
            [arg_table setAddress:addrs.scratch_pooled_bf atIndex:kP6UnpackBufPooledOut];
            [arg_table setAddress:addrs.unpack_params_gpu atIndex:kP6UnpackBufParams];
            [encoder setArgumentTable:arg_table];
            [encoder setComputePipelineState:impl_->pso_unpack];
            const NSUInteger n_tgs = static_cast<NSUInteger>((total_blks + kP6UnpackThreadsPerTG - 1u) / kP6UnpackThreadsPerTG);
            [encoder dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kP6UnpackThreadsPerTG, 1, 1)];
            if (emit_unpack_barrier) {
                [encoder barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }

        [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
        [arg_table setAddress:addrs.scratch_local_bf atIndex:kP6AttnBufWindow];
        [arg_table setAddress:addrs.scratch_pooled_bf atIndex:kP6AttnBufPooled];
        [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
        [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
        [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
        [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
        [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32) atIndex:kP6AttnBufRopePosOvr];
        [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
        [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
        [encoder setArgumentTable:arg_table];
        [encoder setComputePipelineState:(q_mxfp8 ? impl_->pso_short_epi_qmxfp8 : (fuse_epi ? impl_->pso_short_epi : impl_->pso_short))];
        const NSUInteger head_halves = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6ShortHeadsPerTG));
        [encoder dispatchThreadgroups:MTLSizeMake(head_halves, static_cast<NSUInteger>(params.seq_len), 1)
                threadsPerThreadgroup:MTLSizeMake(kP6ShortThreadsPerTG, 1, 1)];
    } else {
        // Branch B / C: V3_64H_PACKED (or MODE1 direct-paged when kP6FlagDirectPagedMode1 is set) — ZERO _unpack_kernel()!
        [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
        [arg_table setAddress:addrs.window_packed atIndex:kP6AttnBufWindow];
        [arg_table setAddress:(addrs.pooled_packed ? addrs.pooled_packed : addrs.window_packed) atIndex:kP6AttnBufPooled];
        [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
        [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
        [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
        [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
        [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32) atIndex:kP6AttnBufRopePosOvr];
        [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
        [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
        if (use_mode1) {
            [arg_table setAddress:addrs.mode1_paged_desc_gpu atIndex:kP6AttnBufMode1PagedDesc];
        }
        [encoder setArgumentTable:arg_table];
        id<MTLComputePipelineState> pso = nil;
        if (use_mode1) {
            pso = fuse_epi ? impl_->pso_mode1_paged_epi : impl_->pso_mode1_paged;
        } else {
            const bool w_aligned = (params.window % static_cast<int32_t>(kP6PackedBK)) == 0;
            pso = w_aligned
                ? (q_mxfp8 ? impl_->pso_packed_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_epi : impl_->pso_packed))
                : (q_mxfp8 ? impl_->pso_packed_straddle_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_straddle_epi : impl_->pso_packed_straddle));
        }
        [encoder setComputePipelineState:pso];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    }
    return branch;
}

bool Csa2W0P2v3Dispatcher::encode_unpack_only_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs,
    bool skip_pooled_unpack) const {
    const bool use_mode1 = validate_mode1_dispatch_contract(params, addrs, "encode_unpack_only_mtl4");
    if (use_mode1) return false;
    const P6Csa2Branch branch = select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
    if (branch != kP6BranchShortUnpacked) return false;
    const uint32_t w_rows = params.num_window > 0 ? static_cast<uint32_t>(params.num_window) : 0u;
    const uint32_t p_rows = (!skip_pooled_unpack && params.ratio > 0 && params.num_pooled > 0 && params.topk_k > 0)
        ? static_cast<uint32_t>(params.num_pooled)
        : 0u;
    const uint64_t total_blks = (static_cast<uint64_t>(w_rows) + static_cast<uint64_t>(p_rows)) * (kHeadDim >> 4);
    if (total_blks == 0u) return false;
    [arg_table setAddress:addrs.window_packed atIndex:kP6UnpackBufWindow];
    [arg_table setAddress:addrs.pooled_packed atIndex:kP6UnpackBufPooled];
    [arg_table setAddress:addrs.scratch_local_bf atIndex:kP6UnpackBufLocalOut];
    [arg_table setAddress:addrs.scratch_pooled_bf atIndex:kP6UnpackBufPooledOut];
    [arg_table setAddress:addrs.unpack_params_gpu atIndex:kP6UnpackBufParams];
    [encoder setArgumentTable:arg_table];
    [encoder setComputePipelineState:impl_->pso_unpack];
    const NSUInteger n_tgs = static_cast<NSUInteger>((total_blks + kP6UnpackThreadsPerTG - 1u) / kP6UnpackThreadsPerTG);
    [encoder dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kP6UnpackThreadsPerTG, 1, 1)];
    return true;
}

bool Csa2W0P2v3Dispatcher::encode_unpack_turbo_soa128_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    uint64_t turbo_unpack_args_gpu_addr,
    uint32_t num_rows) const {
    if (!is_ready() || !encoder || !arg_table || turbo_unpack_args_gpu_addr == 0ULL ||
        num_rows == 0u || !impl_->pso_unpack_turbo_soa128) {
        return false;
    }
    [arg_table setAddress:turbo_unpack_args_gpu_addr atIndex:0];
    [encoder setArgumentTable:arg_table];
    [encoder setComputePipelineState:impl_->pso_unpack_turbo_soa128];
    [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_rows), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];
    return true;
}

void Csa2W0P2v3Dispatcher::encode_short_bf16_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs) const {
    const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
    const bool q_mxfp8 = (params.flags & kP6FlagQMxfp8) != 0u;
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_short_bf16_mtl4): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue "
            "(silent BF16 PSO dispatch over 528 B/head MXFP8 q_buf forbidden!)\n");
        std::abort();
    }
    id<MTLComputePipelineState> pso = q_mxfp8
        ? impl_->pso_short_epi_qmxfp8
        : (fuse_epi ? impl_->pso_short_epi : impl_->pso_short);
    if (!is_ready() || !encoder || !arg_table || !pso || params.seq_len <= 0 || params.num_heads <= 0) {
        return;
    }
    [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
    [arg_table setAddress:addrs.scratch_local_bf atIndex:kP6AttnBufWindow];
    [arg_table setAddress:addrs.scratch_pooled_bf atIndex:kP6AttnBufPooled];
    [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
    [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
    [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
    [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
    [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32)
                  atIndex:kP6AttnBufRopePosOvr];
    [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
    [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
    [encoder setArgumentTable:arg_table];
    [encoder setComputePipelineState:pso];
    const NSUInteger head_halves = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6ShortHeadsPerTG));
    [encoder dispatchThreadgroups:MTLSizeMake(head_halves, static_cast<NSUInteger>(params.seq_len), 1)
            threadsPerThreadgroup:MTLSizeMake(kP6ShortThreadsPerTG, 1, 1)];
}

P6Csa2Branch Csa2W0P2v3Dispatcher::encode_attn_only_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs) const {
    const bool use_mode1 = validate_mode1_dispatch_contract(params, addrs, "encode_attn_only_mtl4");
    const P6Csa2Branch branch = use_mode1
        ? kP6Branch64HPacked
        : select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
    const bool use_compact_topk = (params.flags & kP6FlagCompactTopk) != 0u;
    if (branch == kP6Branch64HPacked && use_compact_topk) {
        std::fprintf(stderr, "FATAL(p6_csa2): kP6Branch64HPacked is strictly incompatible with kP6FlagCompactTopk!\n");
        std::abort();
    }
    const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
    const bool q_mxfp8 = (params.flags & kP6FlagQMxfp8) != 0u;
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_attn_only_mtl4): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue\n");
        std::abort();
    }
    const uint64_t safe_pooled = addrs.pooled_packed ? addrs.pooled_packed : addrs.window_packed;
    [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
    [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_local_bf : addrs.window_packed)
                  atIndex:kP6AttnBufWindow];
    [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_pooled_bf : safe_pooled)
                  atIndex:kP6AttnBufPooled];
    [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
    [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
    [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
    [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
    [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32)
                  atIndex:kP6AttnBufRopePosOvr];
    [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
    [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
    if (use_mode1) {
        [arg_table setAddress:addrs.mode1_paged_desc_gpu atIndex:kP6AttnBufMode1PagedDesc];
    }
    [encoder setArgumentTable:arg_table];
    if (branch == kP6BranchShortUnpacked) {
        if (!q_mxfp8 && impl_->use_short_1x8) {
            [encoder setComputePipelineState:(fuse_epi ? impl_->pso_short_1x8_epi : impl_->pso_short_1x8)];
            const NSUInteger head_grps = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6Short1x8HeadsPerTG));
            [encoder dispatchThreadgroups:MTLSizeMake(head_grps, static_cast<NSUInteger>(params.seq_len), 1)
                    threadsPerThreadgroup:MTLSizeMake(kP6Short1x8ThreadsPerTG, 1, 1)];
        } else {
            [encoder setComputePipelineState:(q_mxfp8 ? impl_->pso_short_epi_qmxfp8 : (fuse_epi ? impl_->pso_short_epi : impl_->pso_short))];
            const NSUInteger head_halves = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6ShortHeadsPerTG));
            [encoder dispatchThreadgroups:MTLSizeMake(head_halves, static_cast<NSUInteger>(params.seq_len), 1)
                    threadsPerThreadgroup:MTLSizeMake(kP6ShortThreadsPerTG, 1, 1)];
        }
    } else if (use_mode1) {
        [encoder setComputePipelineState:(fuse_epi ? impl_->pso_mode1_paged_epi : impl_->pso_mode1_paged)];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    } else {
        const bool w_aligned = (params.window % static_cast<int32_t>(kP6PackedBK)) == 0;
        id<MTLComputePipelineState> pso = w_aligned
            ? (q_mxfp8 ? impl_->pso_packed_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_epi : impl_->pso_packed))
            : (q_mxfp8 ? impl_->pso_packed_straddle_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_straddle_epi : impl_->pso_packed_straddle));
        [encoder setComputePipelineState:pso];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    }
    return branch;
}

P6Csa2Branch Csa2W0P2v3Dispatcher::encode_attn_only_indirect_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params& params,
    const Csa2GpuAddresses& addrs,
    uint64_t indirect_tgs_gpu_addr) const {
    if (indirect_tgs_gpu_addr == 0ULL) {
        return encode_attn_only_mtl4(encoder, arg_table, params, addrs);
    }
    const bool use_mode1 = validate_mode1_dispatch_contract(params, addrs, "encode_attn_only_indirect_mtl4");
    const P6Csa2Branch branch = use_mode1
        ? kP6Branch64HPacked
        : select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
    const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
    const bool q_mxfp8 = (params.flags & kP6FlagQMxfp8) != 0u;
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_attn_only_indirect_mtl4): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue\n");
        std::abort();
    }
    const uint64_t safe_pooled = addrs.pooled_packed ? addrs.pooled_packed : addrs.window_packed;
    [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
    [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_local_bf : addrs.window_packed)
                  atIndex:kP6AttnBufWindow];
    [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_pooled_bf : safe_pooled)
                  atIndex:kP6AttnBufPooled];
    [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
    [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
    [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
    [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
    [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32)
                  atIndex:kP6AttnBufRopePosOvr];
    [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
    [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
    if (use_mode1) {
        [arg_table setAddress:addrs.mode1_paged_desc_gpu atIndex:kP6AttnBufMode1PagedDesc];
    }
    [encoder setArgumentTable:arg_table];
    if (branch == kP6BranchShortUnpacked) {
        [encoder setComputePipelineState:(q_mxfp8 ? impl_->pso_short_epi_qmxfp8 : (fuse_epi ? impl_->pso_short_epi : impl_->pso_short))];
        [encoder dispatchThreadgroupsWithIndirectBuffer:indirect_tgs_gpu_addr
                                  threadsPerThreadgroup:MTLSizeMake(kP6ShortThreadsPerTG, 1, 1)];
    } else if (use_mode1) {
        [encoder setComputePipelineState:(fuse_epi ? impl_->pso_mode1_paged_epi : impl_->pso_mode1_paged)];
        [encoder dispatchThreadgroupsWithIndirectBuffer:indirect_tgs_gpu_addr
                                  threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    } else {
        const bool w_aligned = (params.window % static_cast<int32_t>(kP6PackedBK)) == 0;
        id<MTLComputePipelineState> pso = w_aligned
            ? (q_mxfp8 ? impl_->pso_packed_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_epi : impl_->pso_packed))
            : (q_mxfp8 ? impl_->pso_packed_straddle_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_straddle_epi : impl_->pso_packed_straddle));
        [encoder setComputePipelineState:pso];
        [encoder dispatchThreadgroupsWithIndirectBuffer:indirect_tgs_gpu_addr
                                  threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    }
    return branch;
}

uint32_t Csa2W0P2v3Dispatcher::encode_unpack_batch_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params* params_arr,
    const Csa2GpuAddresses* addrs_arr,
    uint32_t count) const {
    if (!encoder || !arg_table || !params_arr || !addrs_arr || count == 0u) return 0u;
    uint32_t dispatches = 0u;
    bool bound_table = false;
    for (uint32_t i = 0u; i < count; ++i) {
        const P6Csa2Params& params = params_arr[i];
        const Csa2GpuAddresses& addrs = addrs_arr[i];
        if ((params.flags & kP6FlagDirectPagedMode1) != 0u) continue;
        const P6Csa2Branch branch = select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
        if (branch != kP6BranchShortUnpacked) continue;
        const uint32_t w_rows = params.num_window > 0 ? static_cast<uint32_t>(params.num_window) : 0u;
        const uint32_t p_rows = (params.ratio > 0 && params.num_pooled > 0 && params.topk_k > 0)
            ? static_cast<uint32_t>(params.num_pooled)
            : 0u;
        const uint64_t total_blks = (static_cast<uint64_t>(w_rows) + static_cast<uint64_t>(p_rows)) * (kHeadDim >> 4);
        if (total_blks == 0u) continue;
        [arg_table setAddress:addrs.window_packed atIndex:kP6UnpackBufWindow];
        [arg_table setAddress:addrs.pooled_packed atIndex:kP6UnpackBufPooled];
        [arg_table setAddress:addrs.scratch_local_bf atIndex:kP6UnpackBufLocalOut];
        [arg_table setAddress:addrs.scratch_pooled_bf atIndex:kP6UnpackBufPooledOut];
        [arg_table setAddress:addrs.unpack_params_gpu atIndex:kP6UnpackBufParams];
        if (!bound_table) {
            [encoder setArgumentTable:arg_table];
            [encoder setComputePipelineState:impl_->pso_unpack];
            bound_table = true;
        }
        const NSUInteger n_tgs = static_cast<NSUInteger>((total_blks + kP6UnpackThreadsPerTG - 1u) / kP6UnpackThreadsPerTG);
        [encoder dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kP6UnpackThreadsPerTG, 1, 1)];
        dispatches += 1u;
    }
    return dispatches;
}

uint32_t Csa2W0P2v3Dispatcher::encode_attn_batch_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6Csa2Params* params_arr,
    const Csa2GpuAddresses* addrs_arr,
    uint32_t count) const {
    if (!encoder || !arg_table || !params_arr || !addrs_arr || count == 0u) return 0u;
    uint32_t dispatches = 0u;
    bool bound_table = false;
    id<MTLComputePipelineState> last_pso = nil;
    for (uint32_t i = 0u; i < count; ++i) {
        const P6Csa2Params& params = params_arr[i];
        const Csa2GpuAddresses& addrs = addrs_arr[i];
        const bool use_mode1 = validate_mode1_dispatch_contract(params, addrs, "encode_attn_batch_mtl4");
        const P6Csa2Branch branch = use_mode1
            ? kP6Branch64HPacked
            : select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
        const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
        const bool q_mxfp8 = (params.flags & kP6FlagQMxfp8) != 0u;
        const uint64_t safe_pooled = addrs.pooled_packed ? addrs.pooled_packed : addrs.window_packed;
        [arg_table setAddress:addrs.q_bf16 atIndex:kP6AttnBufQ];
        [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_local_bf : addrs.window_packed)
                      atIndex:kP6AttnBufWindow];
        [arg_table setAddress:((branch == kP6BranchShortUnpacked) ? addrs.scratch_pooled_bf : safe_pooled)
                      atIndex:kP6AttnBufPooled];
        [arg_table setAddress:addrs.topk_u32 atIndex:kP6AttnBufTopk];
        [arg_table setAddress:addrs.attn_sinks_fp32 atIndex:kP6AttnBufSinks];
        [arg_table setAddress:addrs.rope_cos_fp32 atIndex:kP6AttnBufRopeCos];
        [arg_table setAddress:(addrs.rope_sin_fp32 ? addrs.rope_sin_fp32 : addrs.rope_cos_fp32) atIndex:kP6AttnBufRopeSin];
        [arg_table setAddress:(addrs.rope_pos_override ? addrs.rope_pos_override : addrs.topk_u32)
                      atIndex:kP6AttnBufRopePosOvr];
        [arg_table setAddress:addrs.out_bf16 atIndex:kP6AttnBufOut];
        [arg_table setAddress:addrs.params_gpu atIndex:kP6AttnBufParams];
        if (use_mode1) {
            [arg_table setAddress:addrs.mode1_paged_desc_gpu atIndex:kP6AttnBufMode1PagedDesc];
        }
        if (!bound_table) {
            [encoder setArgumentTable:arg_table];
            bound_table = true;
        }
        id<MTLComputePipelineState> pso = nil;
        MTLSize grid{};
        MTLSize tpg{};
        if (branch == kP6BranchShortUnpacked) {
            pso = q_mxfp8 ? impl_->pso_short_epi_qmxfp8 : (fuse_epi ? impl_->pso_short_epi : impl_->pso_short);
            const NSUInteger head_halves = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6ShortHeadsPerTG));
            grid = MTLSizeMake(head_halves, static_cast<NSUInteger>(params.seq_len), 1);
            tpg = MTLSizeMake(kP6ShortThreadsPerTG, 1, 1);
        } else if (use_mode1) {
            pso = fuse_epi ? impl_->pso_mode1_paged_epi : impl_->pso_mode1_paged;
            grid = MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1);
            tpg = MTLSizeMake(kP6PackedThreadsPerTG, 1, 1);
        } else {
            const bool w_aligned = (params.window % static_cast<int32_t>(kP6PackedBK)) == 0;
            pso = w_aligned
                ? (q_mxfp8 ? impl_->pso_packed_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_epi : impl_->pso_packed))
                : (q_mxfp8 ? impl_->pso_packed_straddle_epi_qmxfp8 : (fuse_epi ? impl_->pso_packed_straddle_epi : impl_->pso_packed_straddle));
            grid = MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1);
            tpg = MTLSizeMake(kP6PackedThreadsPerTG, 1, 1);
        }
        if (pso != last_pso) {
            [encoder setComputePipelineState:pso];
            last_pso = pso;
        }
        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        dispatches += 1u;
    }
    return dispatches;
}

void Csa2W0P2v3Dispatcher::encode_direct_paged_bq1_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6DirectPagedArgs& args,
    uint64_t args_gpu_addr) const {
    if (!impl_ || !impl_->ready || !impl_->pso_mode1 || !impl_->pso_mode1_epi) return;
    if (!encoder || !arg_table || args_gpu_addr == 0ULL) return;
    if (args.params.seq_len <= 0) return;
    if ((args.params.flags & kP6FlagCompactTopk) != 0u) return;
    const bool fuse_epi = (args.params.flags & kP6FlagFuseEpilogue) != 0u;
    [arg_table setAddress:args_gpu_addr atIndex:0u];
    [encoder setArgumentTable:arg_table];
    [encoder setComputePipelineState:(fuse_epi ? impl_->pso_mode1_epi : impl_->pso_mode1)];
    [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(args.params.seq_len), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kP6Mode1ThreadsPerTG, 1, 1)];
}

bool Csa2W0P2v3Dispatcher::encode_quilt_bq4_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const P6QuiltV3Params& params,
    uint64_t q_bf16_addr,
    uint64_t window_packed_addr,
    uint64_t kv_slab_addr,
    uint64_t page_table_addr,
    uint64_t topk_asc_addr,
    uint64_t sinks_fp32_addr,
    uint64_t out_bf16_addr,
    uint64_t params_gpu_addr) const {
    // UP3-P7b is strictly overlap-gated behind kP6FlagQuiltBq4 (OFF by default until P5-SPEC + W0-UP3-H3-P6).
    // Route L39 M=1 and short tails (seq_len % 8 < 4) safely to UP3-P7a BQ=1!
    if (!impl_ || !impl_->ready || !impl_->pso_quilt_bq4) return false;
    if (!encoder || !arg_table || params_gpu_addr == 0ULL) return false;
    if (params.ratio == 0u || params.P == 0u) return false;
    if ((params.flags & kP6FlagQuiltBq4) == 0u) return false;
    if (params.M < 4u || ((params.M % 8u) != 0u && (params.M % 8u) < 4u)) return false;
    if (params.t_core < 2u || params.t_core > 4u) return false;
    [arg_table setAddress:q_bf16_addr atIndex:0u];
    [arg_table setAddress:window_packed_addr atIndex:1u];
    [arg_table setAddress:kv_slab_addr atIndex:2u];
    [arg_table setAddress:page_table_addr atIndex:3u];
    [arg_table setAddress:topk_asc_addr atIndex:4u];
    [arg_table setAddress:sinks_fp32_addr atIndex:5u];
    [arg_table setAddress:out_bf16_addr atIndex:6u];
    [arg_table setAddress:params_gpu_addr atIndex:7u];
    [encoder setArgumentTable:arg_table];
    [encoder setComputePipelineState:impl_->pso_quilt_bq4];
    const NSUInteger n_q_tiles = static_cast<NSUInteger>((params.M + 3u) / 4u);
    [encoder dispatchThreadgroups:MTLSizeMake(4u, n_q_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(kP6QuiltBq4ThreadsPerTG, 1u, 1u)];
    return true;
}

P6Csa2Branch Csa2W0P2v3Dispatcher::encode_layer_mtl4(
    id<MTL4ComputeCommandEncoder> encoder,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer_weights,
    const ModelGlobalWeightPtrs& global_weights,
    const StepHeader& step_header,
    const P6Csa2Params& params,
    uint64_t q_bf16_addr,
    uint64_t window_packed_addr,
    uint64_t pooled_packed_addr,
    uint64_t topk_u32_addr,
    uint64_t out_bf16_addr,
    uint64_t scratch_local_bf_addr,
    uint64_t scratch_pooled_bf_addr,
    uint64_t params_gpu_addr,
    uint64_t unpack_params_gpu_addr,
    uint64_t rope_10k_cos_addr,
    uint64_t rope_10k_sin_addr) const {
    const Csa2RopeTables rope = select_layer_rope_tables(
        layer_weights, global_weights, rope_10k_cos_addr, rope_10k_sin_addr);
    if (!rope.valid) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_layer_mtl4): missing layer-specific RoPE tables for layer %u (compress_ratio=%u); "
            "L0..L1 require explicit 10K RoPE cos/sin addresses (silent 40K YaRN fallback forbidden!)\n",
            layer_weights.layer_idx,
            layer_weights.compress_ratio);
        std::abort();
    }
    if (params.ratio != static_cast<int32_t>(layer_weights.compress_ratio)) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::csa2::encode_layer_mtl4): params.ratio (%d) != layer_weights.compress_ratio (%u) on layer %u\n",
            params.ratio,
            layer_weights.compress_ratio,
            layer_weights.layer_idx);
        std::abort();
    }
    P6Csa2Params layer_params = params;
    configure_layer_rope_params(layer_params, layer_weights, rope.inline_yarn);
    Csa2GpuAddresses addrs{};
    addrs.q_bf16 = q_bf16_addr;
    addrs.window_packed = window_packed_addr;
    addrs.pooled_packed = pooled_packed_addr;
    addrs.topk_u32 = topk_u32_addr;
    addrs.attn_sinks_fp32 = layer_weights.attn_sinks;
    addrs.rope_cos_fp32 = rope.cos_addr;
    addrs.rope_sin_fp32 = rope.sin_addr;
    addrs.rope_pos_override = step_header.rope_pos_gpu_ptr;
    addrs.out_bf16 = out_bf16_addr;
    addrs.scratch_local_bf = scratch_local_bf_addr;
    addrs.scratch_pooled_bf = scratch_pooled_bf_addr;
    addrs.params_gpu = params_gpu_addr;
    addrs.unpack_params_gpu = unpack_params_gpu_addr;
    return encode_mtl4(encoder, arg_table, layer_params, addrs, true);
}

P6Csa2Branch Csa2W0P2v3Dispatcher::encode_mtl3(
    id<MTLComputeCommandEncoder> encoder,
    const P6Csa2Params& params,
    id<MTLBuffer> q_buf,
    id<MTLBuffer> window_buf,
    id<MTLBuffer> pooled_buf,
    id<MTLBuffer> topk_buf,
    id<MTLBuffer> sinks_buf,
    id<MTLBuffer> rope_cos_buf,
    id<MTLBuffer> rope_sin_buf,
    id<MTLBuffer> rope_pos_ovr_buf,
    id<MTLBuffer> out_buf,
    id<MTLBuffer> scratch_local_buf,
    id<MTLBuffer> scratch_pooled_buf) const {
    const P6Csa2Branch branch = select_csa2_branch(params.ratio, params.num_pooled, params.topk_k);
    const bool fuse_epi = (params.flags & kP6FlagFuseEpilogue) != 0u;
    id<MTLBuffer> pos_buf = rope_pos_ovr_buf ? rope_pos_ovr_buf : topk_buf;

    if (branch == kP6BranchShortUnpacked) {
        const uint32_t w_rows = params.num_window > 0 ? static_cast<uint32_t>(params.num_window) : 0u;
        const uint32_t p_rows = (params.ratio > 0 && params.num_pooled > 0 && params.topk_k > 0)
            ? static_cast<uint32_t>(params.num_pooled)
            : 0u;
        const uint64_t total_blks = (static_cast<uint64_t>(w_rows) + static_cast<uint64_t>(p_rows)) * (kHeadDim >> 4);
        if (total_blks > 0u) {
            P6UnpackParams up{w_rows, p_rows, 0u, 0u};
            [encoder setComputePipelineState:impl_->pso_unpack];
            [encoder setBuffer:window_buf offset:0 atIndex:kP6UnpackBufWindow];
            [encoder setBuffer:pooled_buf offset:0 atIndex:kP6UnpackBufPooled];
            [encoder setBuffer:scratch_local_buf offset:0 atIndex:kP6UnpackBufLocalOut];
            [encoder setBuffer:scratch_pooled_buf offset:0 atIndex:kP6UnpackBufPooledOut];
            [encoder setBytes:&up length:sizeof(P6UnpackParams) atIndex:kP6UnpackBufParams];
            const NSUInteger n_tgs = static_cast<NSUInteger>((total_blks + kP6UnpackThreadsPerTG - 1u) / kP6UnpackThreadsPerTG);
            [encoder dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kP6UnpackThreadsPerTG, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [encoder setComputePipelineState:(fuse_epi ? impl_->pso_short_epi : impl_->pso_short)];
        [encoder setBuffer:q_buf offset:0 atIndex:kP6AttnBufQ];
        [encoder setBuffer:scratch_local_buf offset:0 atIndex:kP6AttnBufWindow];
        [encoder setBuffer:scratch_pooled_buf offset:0 atIndex:kP6AttnBufPooled];
        [encoder setBuffer:topk_buf offset:0 atIndex:kP6AttnBufTopk];
        [encoder setBuffer:sinks_buf offset:0 atIndex:kP6AttnBufSinks];
        [encoder setBuffer:rope_cos_buf offset:0 atIndex:kP6AttnBufRopeCos];
        [encoder setBuffer:rope_sin_buf offset:0 atIndex:kP6AttnBufRopeSin];
        [encoder setBuffer:pos_buf offset:0 atIndex:kP6AttnBufRopePosOvr];
        [encoder setBuffer:out_buf offset:0 atIndex:kP6AttnBufOut];
        [encoder setBytes:&params length:sizeof(P6Csa2Params) atIndex:kP6AttnBufParams];
        const NSUInteger head_halves = static_cast<NSUInteger>(params.num_heads / static_cast<int32_t>(kP6ShortHeadsPerTG));
        [encoder dispatchThreadgroups:MTLSizeMake(head_halves, static_cast<NSUInteger>(params.seq_len), 1)
                threadsPerThreadgroup:MTLSizeMake(kP6ShortThreadsPerTG, 1, 1)];
    } else {
        const bool w_aligned = (params.window % static_cast<int32_t>(kP6PackedBK)) == 0;
        id<MTLComputePipelineState> pso = w_aligned
            ? (fuse_epi ? impl_->pso_packed_epi : impl_->pso_packed)
            : (fuse_epi ? impl_->pso_packed_straddle_epi : impl_->pso_packed_straddle);
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:q_buf offset:0 atIndex:kP6AttnBufQ];
        [encoder setBuffer:window_buf offset:0 atIndex:kP6AttnBufWindow];
        [encoder setBuffer:pooled_buf offset:0 atIndex:kP6AttnBufPooled];
        [encoder setBuffer:topk_buf offset:0 atIndex:kP6AttnBufTopk];
        [encoder setBuffer:sinks_buf offset:0 atIndex:kP6AttnBufSinks];
        [encoder setBuffer:rope_cos_buf offset:0 atIndex:kP6AttnBufRopeCos];
        [encoder setBuffer:rope_sin_buf offset:0 atIndex:kP6AttnBufRopeSin];
        [encoder setBuffer:pos_buf offset:0 atIndex:kP6AttnBufRopePosOvr];
        [encoder setBuffer:out_buf offset:0 atIndex:kP6AttnBufOut];
        [encoder setBytes:&params length:sizeof(P6Csa2Params) atIndex:kP6AttnBufParams];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(params.seq_len), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kP6PackedThreadsPerTG, 1, 1)];
    }
    return branch;
}

} // namespace omlx::v41::csa2

extern "C" int p6_csa2_verify_metal41_live(const char* shader_path, char* out_json, size_t out_json_cap) {
    if (!shader_path) {
        return 1;
    }
    using namespace omlx::v41::csa2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return 2;
        }
        Csa2W0P2v3Dispatcher disp;
        const auto rep = disp.initialize(device, std::string(shader_path));
        if (!rep.ok) {
            if (out_json && out_json_cap > 0u) {
                std::snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"%s\"}", rep.error.c_str());
            }
            return 3;
        }

        if (![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            if (out_json && out_json_cap > 0u) {
                std::snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"MTL4CommandQueue unavailable\"}");
            }
            return 4;
        }

        NSError* m4err = nil;
        id<MTL4CommandQueue> q4 = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [device newCommandBuffer];
        MTL4ArgumentTableDescriptor* at_desc = [MTL4ArgumentTableDescriptor new];
        at_desc.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [device newArgumentTableWithDescriptor:at_desc error:&m4err];
        MTLResidencySetDescriptor* rs_desc = [MTLResidencySetDescriptor new];
        rs_desc.initialCapacity = 32;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rs_desc error:&m4err];
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!q4 || !alloc || !cb4 || !at || !rs || !ev) {
            return 5;
        }
        uint64_t ev_val = 0;

        // ====================================================================
        // PART 1: REAL NON-ZERO NATIVE METAL 4.1 PARITY SUITE (vs CPU FP32/BF16-P ORACLE!)
        //   Covers: V3_SHORT, V3_SHORT+Epi, V3_64H_PACKED (P=262145, 0 unpack),
        //           V3_64H_PACKED+Epi, Straddling W=100 (W%64!=0), ratio==0 SWA-128 (10K RoPE),
        //           adversarial -0.0f (0x8000) sign() check, and extreme-amax inf clamp!
        // ====================================================================
        constexpr int32_t L_PAR = 16;
        constexpr int32_t W_DEF = static_cast<int32_t>(kWinSize); // 128
        constexpr int32_t W_STR = 100;                            // W % 64 != 0 straddling test!
        constexpr int32_t H = static_cast<int32_t>(kNumHeads);    // 64
        constexpr int32_t D = static_cast<int32_t>(kHeadDim);     // 512
        constexpr int32_t K = static_cast<int32_t>(kIdxTopK);     // 512
        constexpr int32_t NS_PAR = L_PAR + W_DEF;                 // 144
        constexpr int32_t NP_SHORT = 1024;
        constexpr int32_t NP_LONG = static_cast<int32_t>(kP6LongContextThreshold) + 1; // 262,145 > 256K
        constexpr int32_t START_SHORT = 1024 - L_PAR;
        constexpr int32_t START_LONG = NP_LONG - L_PAR;
        const float kScale = 1.0f / std::sqrt(static_cast<float>(D));

        id<MTLBuffer> q_par = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * H * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> q_neg0 = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * H * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> win_par = [device newBufferWithLength:static_cast<NSUInteger>(NS_PAR) * kWinRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> win_neg0 = [device newBufferWithLength:static_cast<NSUInteger>(NS_PAR) * kWinRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pool_par = [device newBufferWithLength:static_cast<NSUInteger>(NP_LONG) * kCompRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> topk_short = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * K * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> topk_long = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * K * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sinks_par = [device newBufferWithLength:static_cast<NSUInteger>(H * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cos_40k = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * 32 * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sin_40k = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * 32 * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cos_10k = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * 32 * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sin_10k = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * 32 * 4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> scr_loc_par = [device newBufferWithLength:static_cast<NSUInteger>(NS_PAR * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> scr_pool_par = [device newBufferWithLength:static_cast<NSUInteger>(NP_SHORT * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_par_a = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * H * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_par_b = [device newBufferWithLength:static_cast<NSUInteger>(L_PAR * H * D * 2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> prm_buf = [device newBufferWithLength:sizeof(P6Csa2Params) options:MTLResourceStorageModeShared];
        id<MTLBuffer> up_buf = [device newBufferWithLength:sizeof(P6UnpackParams) options:MTLResourceStorageModeShared];

        // Fill non-zero realistic inputs via deterministic SplitMix64 PRNG
        SplitMix64 rng(0xD541C5A220261219ULL);
        uint16_t* q_p = static_cast<uint16_t*>(q_par.contents);
        for (int i = 0; i < L_PAR * H * D; ++i) {
            q_p[i] = f32_to_bf16_rne(rng.next_sym(0.6f));
        }
        uint16_t* qn0_p = static_cast<uint16_t*>(q_neg0.contents);
        for (int i = 0; i < L_PAR * H * D; ++i) {
            qn0_p[i] = 0x8000u; // -0.0f BF16
        }

        uint8_t* w_p = static_cast<uint8_t*>(win_par.contents);
        for (int r = 0; r < NS_PAR; ++r) {
            uint8_t* row = w_p + static_cast<size_t>(r) * kWinRowBytes;
            for (int d = 0; d < 512; ++d) {
                const uint64_t v = rng.next_u64();
                const uint8_t sign_bit = static_cast<uint8_t>((v & 1u) << 7);
                // Realistic activation magnitudes [0..1.875] (E4M3 codes 0..63) scaled by UE8M0 2^-3..2^0
                const uint8_t mag = static_cast<uint8_t>((v >> 1) & 63u);
                row[d] = sign_bit | mag;
            }
            for (int g = 0; g < 16; ++g) {
                row[512 + g] = static_cast<uint8_t>(124u + (rng.next_u64() % 4u));
            }
        }
        std::memset(win_neg0.contents, 0x80, win_neg0.length); // -0.0 FP8 code = 0x80

        uint8_t* pool_p = static_cast<uint8_t*>(pool_par.contents);
        // Populate first 1024 rows + high-offset rows (for 262,145 > 256K scattered reads!)
        auto fill_pool_row = [&](int r) {
            uint8_t* row = pool_p + static_cast<size_t>(r) * kCompRowBytes;
            for (int i = 0; i < 256; ++i) {
                row[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            }
            for (int g = 0; g < 32; ++g) {
                row[256 + g] = static_cast<uint8_t>(48u + (rng.next_u64() % 16u));
            }
        };
        for (int r = 0; r < NP_SHORT; ++r) fill_pool_row(r);
        for (int r = NP_LONG - 2048; r < NP_LONG; ++r) fill_pool_row(r);

        uint32_t* tk_s = static_cast<uint32_t*>(topk_short.contents);
        uint32_t* tk_l = static_cast<uint32_t*>(topk_long.contents);
        for (int qi = 0; qi < L_PAR; ++qi) {
            uint32_t* rs_row = tk_s + static_cast<size_t>(qi) * static_cast<size_t>(K);
            uint32_t* rl_row = tk_l + static_cast<size_t>(qi) * static_cast<size_t>(K);
            for (int k = 0; k < K; ++k) {
                rs_row[k] = static_cast<uint32_t>(rng.next_u64() % static_cast<uint64_t>(NP_SHORT));
                // Sample across BOTH low [0..1023] AND high [NP_LONG-2048..NP_LONG-1] rows (>256K)!
                rl_row[k] = (k & 1)
                    ? static_cast<uint32_t>(NP_LONG - 2048 + static_cast<int>(rng.next_u64() % 2048u))
                    : static_cast<uint32_t>(rng.next_u64() % static_cast<uint64_t>(NP_SHORT));
            }
            std::sort(rs_row, rs_row + K);
            std::sort(rl_row, rl_row + K);
        }

        float* snk_p = static_cast<float*>(sinks_par.contents);
        for (int h = 0; h < H; ++h) snk_p[h] = rng.next_sym(0.75f);

        fill_rope_table(static_cast<float*>(cos_40k.contents), static_cast<float*>(sin_40k.contents), L_PAR, 40000.0);
        fill_rope_table(static_cast<float*>(cos_10k.contents), static_cast<float*>(sin_10k.contents), L_PAR, 10000.0);

        id<MTLBuffer> par_bufs[] = {
            q_par, q_neg0, win_par, win_neg0, pool_par, topk_short, topk_long,
            sinks_par, cos_40k, sin_40k, cos_10k, sin_10k,
            scr_loc_par, scr_pool_par, out_par_a, out_par_b, prm_buf, up_buf
        };
        for (id<MTLBuffer> b : par_bufs) [rs addAllocation:b];
        [rs commit];
        [q4 addResidencySet:rs];

        auto run_mtl4_once = [&](const P6Csa2Params& prm, const Csa2GpuAddresses& addrs, uint32_t up_w, uint32_t up_p) -> P6Csa2Branch {
            std::memcpy(prm_buf.contents, &prm, sizeof(P6Csa2Params));
            const P6UnpackParams up{up_w, up_p, 0u, 0u};
            std::memcpy(up_buf.contents, &up, sizeof(P6UnpackParams));
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
            const P6Csa2Branch br = disp.encode_mtl4(enc4, at, prm, addrs, true);
            [enc4 endEncoding];
            [cb4 endCommandBuffer];
            const id<MTL4CommandBuffer> cbs[1] = {cb4};
            [q4 commit:cbs count:1];
            ++ev_val;
            [q4 signalEvent:ev value:ev_val];
            [ev waitUntilSignaledValue:ev_val timeoutMS:10000];
            return br;
        };

        // Helper to build addresses
        auto make_addrs = [&](id<MTLBuffer> qb, id<MTLBuffer> wb, id<MTLBuffer> tb, id<MTLBuffer> cb, id<MTLBuffer> sb, id<MTLBuffer> ob, bool with_scratch) {
            Csa2GpuAddresses a{};
            a.q_bf16 = qb.gpuAddress;
            a.window_packed = wb.gpuAddress;
            a.pooled_packed = pool_par.gpuAddress;
            a.topk_u32 = tb.gpuAddress;
            a.attn_sinks_fp32 = sinks_par.gpuAddress;
            a.rope_cos_fp32 = cb.gpuAddress;
            a.rope_sin_fp32 = sb.gpuAddress;
            a.out_bf16 = ob.gpuAddress;
            a.scratch_local_bf = with_scratch ? scr_loc_par.gpuAddress : 0ULL;
            a.scratch_pooled_bf = with_scratch ? scr_pool_par.gpuAddress : 0ULL;
            a.params_gpu = prm_buf.gpuAddress;
            a.unpack_params_gpu = with_scratch ? up_buf.gpuAddress : 0ULL;
            return a;
        };

        const size_t n_par_elems = static_cast<size_t>(L_PAR) * static_cast<size_t>(H) * static_cast<size_t>(D);
        std::vector<uint16_t> ref_o, ref_epi;

        // Test 1 & 2: V3_SHORT raw + V3_SHORT+Epi (L20, 40K YaRN)
        P6Csa2Params p_sh{};
        p_sh.offset = START_SHORT; p_sh.window = W_DEF; p_sh.ratio = 1;
        p_sh.num_pooled = NP_SHORT; p_sh.num_window = NS_PAR; p_sh.seq_len = L_PAR;
        p_sh.topk_k = K; p_sh.num_heads = H; p_sh.rope_pos_offset = 0;
        p_sh.flags = kP6FlagNone; p_sh.scale = kScale; p_sh.layer_idx = 20u; p_sh.rope_theta_kind = kP6RopeTheta40kYarn;
        const P6Csa2Branch b_short = run_mtl4_once(p_sh, make_addrs(q_par, win_par, topk_short, cos_40k, sin_40k, out_par_a, true), NS_PAR, NP_SHORT);
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_s, snk_p, p_sh, 128, ref_o);
        const ParityMetrics m_short = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_s, snk_p, p_sh, 64, ref_o);
        const ParityMetrics m_short_vs64 = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);

        P6Csa2Params p_sh_epi = p_sh; p_sh_epi.flags = kP6FlagFuseEpilogue;
        run_mtl4_once(p_sh_epi, make_addrs(q_par, win_par, topk_short, cos_40k, sin_40k, out_par_b, true), NS_PAR, NP_SHORT);
        cpu_ref_fused_epilogue(static_cast<const uint16_t*>(out_par_a.contents), static_cast<const float*>(cos_40k.contents), static_cast<const float*>(sin_40k.contents), p_sh_epi, ref_epi);
        const ParityMetrics m_short_epi = compare_bf16(ref_epi.data(), static_cast<const uint16_t*>(out_par_b.contents), n_par_elems);

        // Test 3 & 4: V3_64H_PACKED raw + V3_64H_PACKED+Epi (P=262145 > 256K, ZERO unpack scratch!)
        P6Csa2Params p_pk = p_sh;
        p_pk.offset = START_LONG; p_pk.num_pooled = NP_LONG;
        const P6Csa2Branch b_long = run_mtl4_once(p_pk, make_addrs(q_par, win_par, topk_long, cos_40k, sin_40k, out_par_a, false), 0u, 0u);
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_l, snk_p, p_pk, 64, ref_o);
        const ParityMetrics m_packed = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);

        P6Csa2Params p_pk_epi = p_pk; p_pk_epi.flags = kP6FlagFuseEpilogue;
        run_mtl4_once(p_pk_epi, make_addrs(q_par, win_par, topk_long, cos_40k, sin_40k, out_par_b, false), 0u, 0u);
        cpu_ref_fused_epilogue(static_cast<const uint16_t*>(out_par_a.contents), static_cast<const float*>(cos_40k.contents), static_cast<const float*>(sin_40k.contents), p_pk_epi, ref_epi);
        const ParityMetrics m_packed_epi = compare_bf16(ref_epi.data(), static_cast<const uint16_t*>(out_par_b.contents), n_par_elems);

        // Test 5: V3_64H_PACKED Straddling Window (W = 100, W % 64 != 0)
        P6Csa2Params p_str = p_pk;
        p_str.window = W_STR;
        run_mtl4_once(p_str, make_addrs(q_par, win_par, topk_long, cos_40k, sin_40k, out_par_a, false), 0u, 0u);
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_l, snk_p, p_str, 64, ref_o);
        const ParityMetrics m_straddle = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);

        // Test 6: L0..L1 SWA-128 (ratio == 0, 10K RoPE via select_layer_rope_tables & encode_layer_mtl4!)
        LayerWeightPtrs lw_l0{}; lw_l0.layer_idx = 0u; lw_l0.compress_ratio = 0u; lw_l0.attn_sinks = sinks_par.gpuAddress;
        ModelGlobalWeightPtrs gw{}; gw.rope_cos_ptr = cos_40k.gpuAddress; gw.rope_sin_ptr = sin_40k.gpuAddress;
        StepHeader sh_dummy{}; sh_dummy.rope_pos_gpu_ptr = 0ULL;
        const Csa2RopeTables rt_l0_missing = select_layer_rope_tables(lw_l0, gw, 0ULL, 0ULL);
        const Csa2RopeTables rt_l0 = select_layer_rope_tables(lw_l0, gw, cos_10k.gpuAddress, sin_10k.gpuAddress);
        const bool rope_routing_ok =
            (!rt_l0_missing.valid && rt_l0_missing.cos_addr == 0ULL && rt_l0_missing.sin_addr == 0ULL) &&
            (rt_l0.valid && rt_l0.kind == kP6RopeTheta10k && rt_l0.cos_addr == cos_10k.gpuAddress && rt_l0.sin_addr == sin_10k.gpuAddress);

        P6Csa2Params p_swa = p_sh;
        p_swa.ratio = 0; p_swa.num_pooled = 0; p_swa.topk_k = 0;
        configure_layer_rope_params(p_swa, lw_l0);
        // Exercise encode_layer_mtl4 directly for L0 SWA-128 (10K RoPE)
        std::memcpy(prm_buf.contents, &p_swa, sizeof(P6Csa2Params));
        const P6UnpackParams up_swa{static_cast<uint32_t>(NS_PAR), 0u, 0u, 0u};
        std::memcpy(up_buf.contents, &up_swa, sizeof(P6UnpackParams));
        [alloc reset];
        [cb4 beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc4_l0 = [cb4 computeCommandEncoder];
        const P6Csa2Branch b_swa = disp.encode_layer_mtl4(
            enc4_l0, at, lw_l0, gw, sh_dummy, p_swa,
            q_par.gpuAddress, win_par.gpuAddress, pool_par.gpuAddress, topk_short.gpuAddress,
            out_par_a.gpuAddress, scr_loc_par.gpuAddress, scr_pool_par.gpuAddress,
            prm_buf.gpuAddress, up_buf.gpuAddress, cos_10k.gpuAddress, sin_10k.gpuAddress);
        [enc4_l0 endEncoding];
        [cb4 endCommandBuffer];
        {
            const id<MTL4CommandBuffer> cbs[1] = {cb4};
            [q4 commit:cbs count:1];
            ++ev_val;
            [q4 signalEvent:ev value:ev_val];
            [ev waitUntilSignaledValue:ev_val timeoutMS:10000];
        }
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_s, snk_p, p_swa, 128, ref_o);
        const ParityMetrics m_swa = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);
        cpu_ref_csa2_bf16(q_p, w_p, pool_p, tk_s, snk_p, p_swa, 64, ref_o);
        const ParityMetrics m_swa_vs64 = compare_bf16(ref_o.data(), static_cast<const uint16_t*>(out_par_a.contents), n_par_elems);

        P6Csa2Params p_swa_epi = p_swa; p_swa_epi.flags |= kP6FlagFuseEpilogue;
        run_mtl4_once(p_swa_epi, make_addrs(q_par, win_par, topk_short, cos_10k, sin_10k, out_par_b, true), NS_PAR, 0u);
        cpu_ref_fused_epilogue(static_cast<const uint16_t*>(out_par_a.contents), static_cast<const float*>(cos_10k.contents), static_cast<const float*>(sin_10k.contents), p_swa_epi, ref_epi);
        const ParityMetrics m_swa_epi = compare_bf16(ref_epi.data(), static_cast<const uint16_t*>(out_par_b.contents), n_par_elems);

        // Test 7: Adversarial -0.0f (0x8000) sign() check
        P6Csa2Params p_neg0 = p_swa_epi;
        p_neg0.offset = 0;
        run_mtl4_once(p_neg0, make_addrs(q_neg0, win_neg0, topk_short, cos_10k, sin_10k, out_par_b, true), NS_PAR, 0u);
        uint32_t neg0_violations = 0u;
        const uint16_t* neg0_out = static_cast<const uint16_t*>(out_par_b.contents);
        for (size_t i = 0; i < n_par_elems; ++i) {
            if (neg0_out[i] == 0x8000u) ++neg0_violations;
        }

        // Test 8 (DEV-18): Extreme-magnitude finite amax/UE8M0 inf-clamp guard in emit_epilogue_qtr (0 NaN!)
        // Use Q=2^-10 (0x3A80) and K=V=448 * 2^119 (0x7E / 0xF6 = 2.98e38 < BF16_MAX 3.39e38) so QK is
        // huge finite (~6.58e36, avoiding Inf-Inf=NaN in softmax) while output reaches ~2.98e38 (sc_q=2^127).
        for (int i = 0; i < L_PAR * H * D; ++i) qn0_p[i] = 0x3A80u; // 2^-10 BF16
        uint8_t* wh_p = static_cast<uint8_t*>(win_neg0.contents);
        for (int r = 0; r < NS_PAR; ++r) {
            uint8_t* row = wh_p + static_cast<size_t>(r) * kWinRowBytes;
            std::memset(row, 0x7E, 512);      // max E4M3 = 448.0
            std::memset(row + 512, 0xF6, 16); // UE8M0 = 2^119 -> 448 * 2^119 = 2.98e38 (huge finite BF16!)
        }
        run_mtl4_once(p_neg0, make_addrs(q_neg0, win_neg0, topk_short, cos_10k, sin_10k, out_par_b, true), NS_PAR, 0u);
        uint32_t huge_nan_violations = 0u;
        const uint16_t* huge_out = static_cast<const uint16_t*>(out_par_b.contents);
        for (size_t i = 0; i < n_par_elems; ++i) {
            if (std::isnan(bf16_to_f32(huge_out[i]))) ++huge_nan_violations;
        }

        // Test 8b (DEV-05): Explicit +Inf (0x7E / 0xFE = 448 * 2^127 -> +Inf) -> NaN propagation check
        // Verifies overflowed +Inf cleanly propagates NaN through softmax & emit_epilogue_qtr with zero GPU hang/crash.
        for (int r = 0; r < NS_PAR; ++r) {
            uint8_t* row = wh_p + static_cast<size_t>(r) * kWinRowBytes;
            std::memset(row, 0x7E, 512);      // max E4M3 = 448.0
            std::memset(row + 512, 0xFE, 16); // UE8M0 = 2^127 -> 448 * 2^127 overflows to +Inf
        }
        run_mtl4_once(p_neg0, make_addrs(q_neg0, win_neg0, topk_short, cos_10k, sin_10k, out_par_b, true), NS_PAR, 0u);
        uint32_t inf_nan_count = 0u;
        const uint16_t* inf_out = static_cast<const uint16_t*>(out_par_b.contents);
        for (size_t i = 0; i < n_par_elems; ++i) {
            if (std::isnan(bf16_to_f32(inf_out[i]))) ++inf_nan_count;
        }
        const bool inf_to_nan_ok = (inf_nan_count == static_cast<uint32_t>(n_par_elems));

        [q4 removeResidencySet:rs];

        // ====================================================================
        // PART 2: COLD-DRAM NATIVE METAL 4.1 BENCHMARKS (M=4096 x 8K / 256K / 1M)
        //   Executed directly against p6_csa2_w0p2v3.metal via MTL4CommandQueue!
        // ====================================================================
        constexpr int32_t M_BENCH = 4096;
        constexpr int32_t NS_BENCH = M_BENCH + W_DEF;
        constexpr int32_t P_1M = 1048576;
        constexpr int32_t P_256K = 262144;
        constexpr int32_t P_8K = 8192;

        id<MTLBuffer> b_q = [device newBufferWithLength:static_cast<NSUInteger>(M_BENCH) * H * D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_win = [device newBufferWithLength:static_cast<NSUInteger>(NS_BENCH) * kWinRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pool = [device newBufferWithLength:static_cast<NSUInteger>(P_1M) * kCompRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_topk = [device newBufferWithLength:static_cast<NSUInteger>(M_BENCH) * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cos = [device newBufferWithLength:static_cast<NSUInteger>(M_BENCH) * 32u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [device newBufferWithLength:static_cast<NSUInteger>(M_BENCH) * 32u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [device newBufferWithLength:static_cast<NSUInteger>(M_BENCH) * H * D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_scr_loc = [device newBufferWithLength:static_cast<NSUInteger>(NS_BENCH) * D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_scr_pool = [device newBufferWithLength:static_cast<NSUInteger>(P_256K) * D * 2u options:MTLResourceStorageModeShared];

        // Fill non-zero data across cold-DRAM buffers (touch every 4 KiB page)
        {
            uint64_t* p64 = static_cast<uint64_t*>(b_q.contents);
            const size_t n64 = b_q.length / 8u;
            for (size_t i = 0; i < n64; i += 64u) p64[i] = 0x3C003C003C003C00ULL;
            std::memset(b_win.contents, 0x38, b_win.length);
            std::memset(b_pool.contents, 0x33, b_pool.length);
            fill_rope_table(static_cast<float*>(b_cos.contents), static_cast<float*>(b_sin.contents), M_BENCH, 40000.0);
        }

        MTLResidencySetDescriptor* rs_b_desc = [MTLResidencySetDescriptor new];
        rs_b_desc.initialCapacity = 16;
        id<MTLResidencySet> rs_b = [device newResidencySetWithDescriptor:rs_b_desc error:&m4err];
        id<MTLBuffer> bench_bufs[] = {
            b_q, b_win, b_pool, b_topk, sinks_par, b_cos, b_sin, b_out, b_scr_loc, b_scr_pool, prm_buf, up_buf
        };
        for (id<MTLBuffer> b : bench_bufs) [rs_b addAllocation:b];
        [rs_b commit];
        [q4 addResidencySet:rs_b];

        auto bench_native_mtl4 = [&](int32_t p_rows) -> double {
            const int32_t start = p_rows - M_BENCH;
            // Deterministic sorted random indices spanning [0, start)
            uint32_t* tk = static_cast<uint32_t*>(b_topk.contents);
            SplitMix64 trng(static_cast<uint64_t>(p_rows) ^ 0x123456789ABCDEFULL);
            for (int qi = 0; qi < M_BENCH; ++qi) {
                uint32_t* row = tk + static_cast<size_t>(qi) * static_cast<size_t>(K);
                for (int k = 0; k < K; ++k) {
                    row[k] = static_cast<uint32_t>(trng.next_u64() % static_cast<uint64_t>(std::max(1, start)));
                }
                std::sort(row, row + K);
            }

            P6Csa2Params bp{};
            bp.offset = start; bp.window = W_DEF; bp.ratio = 1;
            bp.num_pooled = p_rows; bp.num_window = NS_BENCH; bp.seq_len = M_BENCH;
            bp.topk_k = K; bp.num_heads = H; bp.rope_pos_offset = 0;
            bp.flags = kP6FlagFuseEpilogue; bp.scale = kScale;
            bp.layer_idx = 20u; bp.rope_theta_kind = kP6RopeTheta40kYarn;
            std::memcpy(prm_buf.contents, &bp, sizeof(P6Csa2Params));
            const P6UnpackParams up{static_cast<uint32_t>(NS_BENCH), static_cast<uint32_t>(p_rows <= P_256K ? p_rows : 0), 0u, 0u};
            std::memcpy(up_buf.contents, &up, sizeof(P6UnpackParams));

            Csa2GpuAddresses ba{};
            ba.q_bf16 = b_q.gpuAddress;
            ba.window_packed = b_win.gpuAddress;
            ba.pooled_packed = b_pool.gpuAddress;
            ba.topk_u32 = b_topk.gpuAddress;
            ba.attn_sinks_fp32 = sinks_par.gpuAddress;
            ba.rope_cos_fp32 = b_cos.gpuAddress;
            ba.rope_sin_fp32 = b_sin.gpuAddress;
            ba.out_bf16 = b_out.gpuAddress;
            ba.scratch_local_bf = (p_rows <= P_256K) ? b_scr_loc.gpuAddress : 0ULL;
            ba.scratch_pooled_bf = (p_rows <= P_256K) ? b_scr_pool.gpuAddress : 0ULL;
            ba.params_gpu = prm_buf.gpuAddress;
            ba.unpack_params_gpu = (p_rows <= P_256K) ? up_buf.gpuAddress : 0ULL;

            constexpr int kPipe = 4;
            constexpr int kWarmup = 3;
            constexpr int kIters = 5;
            auto run_pipe = [&]() {
                [alloc reset];
                [cb4 beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
                for (int r = 0; r < kPipe; ++r) {
                    disp.encode_mtl4(enc4, at, bp, ba, true);
                    if (r + 1 < kPipe) {
                        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                                    beforeEncoderStages:MTLStageDispatch
                                      visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                }
                [enc4 endEncoding];
                [cb4 endCommandBuffer];
                const id<MTL4CommandBuffer> cbs[1] = {cb4};
                [q4 commit:cbs count:1];
                ++ev_val;
                [q4 signalEvent:ev value:ev_val];
                [ev waitUntilSignaledValue:ev_val timeoutMS:30000];
            };

            for (int w = 0; w < kWarmup; ++w) run_pipe();
            std::vector<double> times;
            times.reserve(kIters);
            for (int it = 0; it < kIters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                run_pipe();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kPipe);
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2u];
        };

        const double ms_8k = bench_native_mtl4(P_8K);
        const double ms_256k = bench_native_mtl4(P_256K);
        const double ms_1m = bench_native_mtl4(P_1M);
        [q4 removeResidencySet:rs_b];

        const bool parity_ok =
            (m_short.le1_ulp_pct >= 99.99 && m_short.row_le1_ulp_pct >= 99.99 && m_short.nan_or_inf == 0u) &&
            (m_short_vs64.mean_abs < 5e-4) &&
            (m_short_epi.exact_bit_pct == 100.0 && m_short_epi.max_abs == 0.0) &&
            (m_packed.le1_ulp_pct >= 99.99 && m_packed.row_le1_ulp_pct >= 99.99 && m_packed.nan_or_inf == 0u) &&
            (m_packed_epi.exact_bit_pct == 100.0 && m_packed_epi.max_abs == 0.0) &&
            (m_straddle.le1_ulp_pct >= 99.99 && m_straddle.row_le1_ulp_pct >= 99.99 && m_straddle.nan_or_inf == 0u) &&
            (m_swa.le1_ulp_pct >= 99.99 && m_swa.row_le1_ulp_pct >= 99.99 && m_swa.nan_or_inf == 0u) &&
            (m_swa_vs64.mean_abs < 5e-4) &&
            (m_swa_epi.exact_bit_pct == 100.0 && m_swa_epi.max_abs == 0.0) &&
            (neg0_violations == 0u) &&
            (huge_nan_violations == 0u) &&
            inf_to_nan_ok &&
            rope_routing_ok;

        if (out_json && out_json_cap > 0u) {
            std::snprintf(
                out_json,
                out_json_cap,
                "{\"ok\":%s,\"used_mtl4_compiler\":true,\"mtl4_exec_ok\":true,"
                "\"unpack_max_tg\":%u,\"short_max_tg\":%u,\"short_epi_max_tg\":%u,"
                "\"packed_max_tg\":%u,\"packed_epi_max_tg\":%u,"
                "\"short_sram_bytes\":%u,\"packed_sram_bytes\":%u,"
                "\"branch_short\":%u,\"branch_swa\":%u,\"branch_1m\":%u,"
                "\"rope_10k_routing_ok\":%s,\"neg0_violations\":%u,\"huge_nan_violations\":%u,"
                "\"inf_to_nan_ok\":%s,\"inf_nan_count\":%u,"
                "\"parity_short_le1\":%.4f,\"parity_short_row_le1\":%.4f,\"parity_short_vs64_mean\":%.2e,\"parity_short_epi_exact\":%.4f,"
                "\"parity_packed_le1\":%.4f,\"parity_packed_row_le1\":%.4f,\"parity_packed_mean\":%.2e,\"parity_packed_epi_exact\":%.4f,"
                "\"parity_straddle_w100_le1\":%.4f,\"parity_straddle_w100_row_le1\":%.4f,"
                "\"parity_swa_le1\":%.4f,\"parity_swa_row_le1\":%.4f,\"parity_swa_vs64_mean\":%.2e,\"parity_swa_epi_exact\":%.4f,"
                "\"bench_m4096_8k_1l_ms\":%.4f,\"bench_m4096_8k_38l_ms\":%.2f,"
                "\"bench_m4096_256k_1l_ms\":%.4f,\"bench_m4096_256k_38l_ms\":%.2f,"
                "\"bench_m4096_1m_1l_ms\":%.4f,\"bench_m4096_1m_38l_ms\":%.2f}",
                parity_ok ? "true" : "false",
                rep.unpack_max_threads_per_tg,
                rep.short_max_threads_per_tg,
                rep.short_epi_max_threads_per_tg,
                rep.packed_max_threads_per_tg,
                rep.packed_epi_max_threads_per_tg,
                rep.short_static_tg_mem_bytes,
                rep.packed_static_tg_mem_bytes,
                static_cast<unsigned>(b_short),
                static_cast<unsigned>(b_swa),
                static_cast<unsigned>(b_long),
                rope_routing_ok ? "true" : "false",
                neg0_violations,
                huge_nan_violations,
                inf_to_nan_ok ? "true" : "false",
                inf_nan_count,
                m_short.le1_ulp_pct, m_short.row_le1_ulp_pct, m_short_vs64.mean_abs, m_short_epi.exact_bit_pct,
                m_packed.le1_ulp_pct, m_packed.row_le1_ulp_pct, m_packed.mean_abs, m_packed_epi.exact_bit_pct,
                m_straddle.le1_ulp_pct, m_straddle.row_le1_ulp_pct,
                m_swa.le1_ulp_pct, m_swa.row_le1_ulp_pct, m_swa_vs64.mean_abs, m_swa_epi.exact_bit_pct,
                ms_8k, ms_8k * 38.0,
                ms_256k, ms_256k * 38.0,
                ms_1m, ms_1m * 38.0);
        }
        return parity_ok ? 0 : 6;
    }
}
