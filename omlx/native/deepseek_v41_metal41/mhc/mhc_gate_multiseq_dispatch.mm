// SPDX-License-Identifier: MIT
// Pillar 8 Native Metal 4.1 Dispatcher Implementation:
//   - Live-Proven W0-P3v2 Pure-GPU mHC (simdgroup_matrix<float,8,8>, <=10.50 KiB SRAM, Split-D decode)
//   - Exact FP32 GPU Gate (0/4096 top-6 mismatch) + <15 us GPU Counting Sort & TileDesc Emission
//   - Native MultiSeqMeta Boundary-Isolated Prefill (NgramHash, FP32 Compressor, SWA-128 + win_ring guard)
//   - Adaptive Prefill Chunking (M=8192 uncontended / M=4096 default / SLOWeave 256..2048 when decoding)

#import "mhc_gate_multiseq_dispatch.h"
#include "../include/v41_m41_pso_utils.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

namespace v41::p8 {

namespace {

inline bool is_index_source_layer(uint32_t layer_idx) noexcept {
    switch (layer_idx) {
        case 2u:
        case 8u:
        case 14u:
        case 20u:
        case 24u:
        case 28u:
        case 32u:
        case 36u:
            return true;
        default:
            return false;
    }
}

inline uint16_t float_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_float(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float cpu_scale_by_ue8m0_inv(float a, int sc_e) noexcept {
    #pragma clang fp contract(off)
    if (sc_e > 127) return std::numeric_limits<float>::quiet_NaN();
    const int ce = std::clamp(sc_e, -127, 127);
    const int e1 = std::min(ce, 126);
    const uint32_t s1_bits = static_cast<uint32_t>(127 - e1) << 23;
    float s1 = 0.0f;
    std::memcpy(&s1, &s1_bits, 4);
    const float s2 = (ce == 127) ? 0.5f : 1.0f;
    return (a * s1) * s2;
}

inline float cpu_scale_inv_ftz_safe(float a, int sc_e) noexcept {
    return cpu_scale_by_ue8m0_inv(a, sc_e);
}

inline float cpu_round_fp8_val_exp(float a, int sc_e, float scale_f) noexcept {
    #pragma clang fp contract(off)
    if (std::isnan(a) || std::isnan(scale_f) || sc_e > 127) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float sc_v = std::clamp(cpu_scale_inv_ftz_safe(a, sc_e), -448.0f, 448.0f);
    const float b = std::min(std::fabs(sc_v), 448.0f);
    uint32_t b_bits = 0u;
    std::memcpy(&b_bits, &b, 4);
    const int e = std::max(static_cast<int>((b_bits >> 23) & 255u) - 127 - 3, -9);
    const uint32_t step_bits = static_cast<uint32_t>(e + 127) << 23;
    const uint32_t inv_step_bits = static_cast<uint32_t>(127 - e) << 23;
    float step = 0.0f, inv_step = 0.0f;
    std::memcpy(&step, &step_bits, 4);
    std::memcpy(&inv_step, &inv_step_bits, 4);
    const float sgn = (sc_v > 0.0f) ? 1.0f : ((sc_v < 0.0f) ? -1.0f : 0.0f);
    return sgn * std::min(std::nearbyintf(b * inv_step) * step, 448.0f) * scale_f;
}

inline void cpu_quantize_group32_mxfp8(const float* in_32, uint16_t* out_bf16_32) noexcept {
    #pragma clang fp contract(off)
    float amax = 1e-4f;
    for (uint32_t k = 0u; k < 32u; ++k) {
        amax = std::max(amax, std::fabs(in_32[k]));
    }
    const float scaled = amax * (1.0f / 448.0f);
    uint32_t pb = 0u;
    std::memcpy(&pb, &scaled, 4);
    const int e = std::clamp(
        static_cast<int>((pb >> 23) & 255u) - 127 + static_cast<int>((pb & 0x7FFFFFu) != 0u),
        -126, 127);
    const uint32_t sc_bits = static_cast<uint32_t>(e + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &sc_bits, 4);
    for (uint32_t k = 0u; k < 32u; ++k) {
        out_bf16_32[k] = float_to_bf16_bits(cpu_round_fp8_val_exp(in_32[k], e, sc));
    }
}

inline uint8_t cpu_float_to_fp8_e4m3fn(float a, int sc_e) noexcept {
    #pragma clang fp contract(off)
    uint32_t a_bits = 0u;
    std::memcpy(&a_bits, &a, 4);
    const uint32_t sign_bit = (a_bits & 0x80000000u) ? 0x80u : 0u;
    if (std::isnan(a)) return static_cast<uint8_t>(sign_bit | 0x7Fu);
    const float sc_v = std::clamp(cpu_scale_inv_ftz_safe(a, sc_e), -448.0f, 448.0f);
    const float b = std::min(std::fabs(sc_v), 448.0f);
    uint32_t b_bits = 0u;
    std::memcpy(&b_bits, &b, 4);
    const int e = std::max(static_cast<int>((b_bits >> 23) & 255u) - 127 - 3, -9);
    const uint32_t step_bits = static_cast<uint32_t>(e + 127) << 23;
    const uint32_t inv_step_bits = static_cast<uint32_t>(127 - e) << 23;
    float step = 0.0f, inv_step = 0.0f;
    std::memcpy(&step, &step_bits, 4);
    std::memcpy(&inv_step, &inv_step_bits, 4);
    const float q = std::min(std::nearbyintf(b * inv_step) * step, 448.0f);
    if (q == 0.0f) return static_cast<uint8_t>(sign_bit);
    if (q < (1.0f / 64.0f)) {
        const uint32_t man = static_cast<uint32_t>(std::nearbyintf(q * 512.0f));
        return static_cast<uint8_t>(sign_bit | (man & 7u));
    }
    uint32_t qb = 0u;
    std::memcpy(&qb, &q, 4);
    const uint32_t q_exp = ((qb >> 23) & 255u) - 120u;
    const uint32_t q_man = (qb >> 20) & 7u;
    return static_cast<uint8_t>(sign_bit | (q_exp << 3) | q_man);
}

inline float cpu_fp8_e4m3fn_to_float(uint8_t bits) noexcept {
    const uint32_t s = (uint32_t(bits) >> 7) & 1u;
    const uint32_t e = (uint32_t(bits) >> 3) & 0xFu;
    const uint32_t m = uint32_t(bits) & 0x7u;
    if (e == 0xFu && m == 0x7u) {
        const uint32_t nan_bits = (s << 31) | 0x7FC00000u;
        float nf = 0.0f;
        std::memcpy(&nf, &nan_bits, 4);
        return nf;
    }
    float v = 0.0f;
    if (e == 0u) {
        v = float(m) * (1.0f / 512.0f);
    } else {
        const uint32_t eb = (e + 120u) << 23;
        float scale = 0.0f;
        std::memcpy(&scale, &eb, 4);
        v = (1.0f + float(m) * 0.125f) * scale;
    }
    return (s != 0u) ? -v : v;
}

inline void cpu_pack_row512_winring_fp8(
    const uint16_t* in_bf16_512,
    uint8_t*        out_row_528,
    uint16_t*       out_decoded_bf16_512) noexcept
{
    #pragma clang fp contract(off)
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint32_t base_d = g << 5;
        float amax = 1e-4f;
        float vals[32];
        for (uint32_t k = 0u; k < 32u; ++k) {
            vals[k] = bf16_bits_to_float(in_bf16_512[base_d + k]);
            amax = std::max(amax, std::fabs(vals[k]));
        }
        const float scaled = amax * (1.0f / 448.0f);
        uint32_t pb = 0u;
        std::memcpy(&pb, &scaled, 4);
        const int e = std::clamp(
            static_cast<int>((pb >> 23) & 255u) - 127 + static_cast<int>((pb & 0x7FFFFFu) != 0u),
            -126, 127);
        const uint8_t sc_byte = static_cast<uint8_t>(e + 127);
        out_row_528[512u + g] = sc_byte;
        const uint32_t sc_bits = uint32_t(sc_byte) << 23;
        float sc_f = 0.0f;
        std::memcpy(&sc_f, &sc_bits, 4);
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint8_t fp8_b = cpu_float_to_fp8_e4m3fn(vals[k], e);
            out_row_528[base_d + k] = fp8_b;
            if (out_decoded_bf16_512) {
                out_decoded_bf16_512[base_d + k] =
                    float_to_bf16_bits(cpu_fp8_e4m3fn_to_float(fp8_b) * sc_f);
            }
        }
    }
}

// Preprocess #include "..." directives relative to shader directory so live
// newLibraryWithSource: compiles standalone without needing external search paths.
// Deduplicates #pragma once headers via canonical path set.
bool load_shader_with_includes_impl(
    const std::string& path,
    std::string& out_src,
    std::string* err_out,
    std::set<std::string>& seen_pragma_once,
    int depth)
{
    if (depth > 8) {
        if (err_out) *err_out = "Include depth exceeded while loading shader";
        return false;
    }
    const std::string canon = std::filesystem::weakly_canonical(path).string();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
    std::string dir;
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        dir = path.substr(0, slash + 1);
    }

    std::string line;
    std::ostringstream oss;
    while (std::getline(ifs, line)) {
        // Strip & deduplicate #pragma once from included headers (top-level translation unit)
        if (depth > 0 && line.find("#pragma once") != std::string::npos) {
            if (!seen_pragma_once.insert(canon).second) {
                out_src.clear();
                return true;
            }
            continue;
        }
        const size_t inc_pos = line.find("#include \"");
        if (inc_pos != std::string::npos) {
            const size_t start = inc_pos + 10;
            const size_t end = line.find('"', start);
            if (end != std::string::npos) {
                const std::string rel = line.substr(start, end - start);
                const std::string full = dir + rel;
                std::string nested;
                if (!load_shader_with_includes_impl(full, nested, err_out, seen_pragma_once, depth + 1)) {
                    return false;
                }
                if (!nested.empty()) {
                    oss << "// --- BEGIN INCLUDED: " << rel << " ---\n"
                        << nested
                        << "\n// --- END INCLUDED: " << rel << " ---\n";
                }
                continue;
            }
        }
        oss << line << '\n';
    }
    out_src = oss.str();
    return true;
}

bool load_shader_with_includes(const std::string& path, std::string& out_src, std::string* err_out) {
    std::set<std::string> seen;
    return load_shader_with_includes_impl(path, out_src, err_out, seen, 0);
}

} // namespace

// ============================================================================
// PURE C++20 REGIME & ADAPTIVE CHUNK SELECTORS
// ============================================================================

MoeTopkRoutingPlan resolve_moe_topk_routing(
    uint32_t base_topk,
    bool     is_prefill,
    bool     is_verify_req,
    bool     opt_in_moe_k5_unnorm,
    bool     opt_in_moe_k5_specdec) noexcept
{
    MoeTopkRoutingPlan plan{base_topk, 0u, false};
    if (!opt_in_moe_k5_unnorm || base_topk != kTopK) {
        return plan;
    }
    // Default Track B (v3 RT1-D2-22): activate ONLY on R=1 decode (!is_prefill && !is_verify_req).
    // SpecDec verify (is_verify_req) requires secondary opt-in opt_in_moe_k5_specdec
    // (per W0-TB1-TAU m_acc_cond >= 0.9522/0.9578 gate).
    // Pure prefill (is_prefill && !is_verify_req) ALWAYS stays at k=6.
    const bool allow_step = (!is_prefill && !is_verify_req) || (is_verify_req && opt_in_moe_k5_specdec);
    if (!allow_step) {
        return plan;
    }
    plan.emit_topk     = 5u;
    plan.norm_ref_topk = kTopK;
    plan.tb1_active    = true;
    return plan;
}

MhcRegime select_mhc_regime(
    uint32_t m_or_b,
    bool     is_prefill,
    uint32_t layer_idx,
    bool     is_ffn,
    bool     skip_logits,
    bool     ced_exact_invariance) noexcept
{
    MhcRegime r{};
    // POST=0 on L0_attn, L1_attn, L14_attn (3/80 sublayers)
    r.post = is_ffn || !(layer_idx == 0u || layer_idx == 1u || layer_idx == 14u);
    // NEED_X=0 on the 32/80 non-indexer Attn sublayers (all 40 FFN + 8 indexer Attn need BF16 x)
    r.need_x = is_ffn || is_index_source_layer(layer_idx);
    // Dead L39 hc_post_ffn skip when skip_logits==true
    r.skip_final_post = (is_ffn && layer_idx == (kNumLayers - 1u) && skip_logits);

    if (ced_exact_invariance) {
        // NP-5 <=1M CED Exact Invariance: unify BD=256 (N_TILES=20) across ALL M>=1
        // so L23_post..L39 (M=2033..128) & straddling a_l<=64 match Full 40L M=4096/8192 bit-for-bit!
        r.use_decode_k1_b1 = false;
        r.use_splitd_k2 = false;
        r.decode_splits = 0u;
        r.bd = 256u;
        r.rm_step = (m_or_b <= 512u || m_or_b > 4096u) ? 32u : 64u;
    } else if (is_prefill && m_or_b > 64u) {
        r.use_decode_k1_b1 = false;
        r.use_splitd_k2 = false;
        r.decode_splits = 0u;
        if (m_or_b <= 512u) {
            // NP-5 Better Wheel 1B (cold-SLC A/B proven -9.66 ms/80L @ M=192, -1.58 ms/80L @ M=256):
            // BD=512, RM=32 (2x TGs vs 512x64, identical N_TILES=10 reduction tree -> 0-bit diff & 0.000000 KLD!)
            r.bd = 512u;
            r.rm_step = 32u;
        } else if (m_or_b <= 2048u) {
            // Live-proven W0-P3v2 @ 2K: BD=512 RM=64 (29.23 ms, 2.31x)
            r.bd = 512u;
            r.rm_step = 64u;
        } else if (m_or_b <= 4096u) {
            // Live-proven prod_p8_2pass @ 4K: BD=256 RM=64 (830-838 GB/s; 1-pass & slc_tiled pruned!)
            r.bd = 256u;
            r.rm_step = 64u;
        } else {
            // Live-proven W0-P3v2 @ 8K: BD=256 RM=32 (113.86 ms)
            r.bd = 256u;
            r.rm_step = 32u;
        }
    } else {
        // High-occupancy Split-D regimes (Option 3B: BD=32 for BOTH decode & small-M verify/prefill M<=64!)
        r.use_splitd_k2 = true;
        if (m_or_b <= 16u) {
            r.use_decode_k1_b1 = true;
            r.bd = 32u;
            r.rm_step = 1u;
            r.decode_splits = (m_or_b == 1u) ? 80u : 8u;
            r.rm_dec = select_mhc_rm_dec(m_or_b);
        } else if (m_or_b <= 64u) {
            r.use_decode_k1_b1 = false;
            r.bd = 32u;
            r.rm_step = 32u;
            r.decode_splits = 8u;
            r.rm_dec = 1u;
        } else {
            r.use_decode_k1_b1 = false;
            r.bd = 128u;
            r.rm_step = 32u;
            r.decode_splits = 2u;
            r.rm_dec = 1u;
        }
    }
    r.n_tiles = kDim / r.bd;
    return r;
}

void split_fp32_to_ozaki3_bf16(const float* src, uint16_t* dst_3planes, size_t n) noexcept {
    if (!src || !dst_3planes || n == 0u) return;
    uint16_t* p0 = dst_3planes;
    uint16_t* p1 = dst_3planes + n;
    uint16_t* p2 = dst_3planes + 2u * n;
    for (size_t i = 0u; i < n; ++i) {
        const float w = src[i];
        if (!std::isfinite(w)) {
            p0[i] = float_to_bf16_bits(w);
            p1[i] = 0u;
            p2[i] = 0u;
            continue;
        }
        const uint16_t b0 = float_to_bf16_bits(w);
        const float    s0 = bf16_bits_to_float(b0);
        const float    r1 = w - s0;
        const uint16_t b1 = float_to_bf16_bits(r1);
        const float    s1 = bf16_bits_to_float(b1);
        const float    r2 = r1 - s1;
        const uint16_t b2 = float_to_bf16_bits(r2);
        p0[i] = b0;
        p1[i] = b1;
        p2[i] = b2;
    }
}

uint32_t select_adaptive_prefill_chunk(
    bool     decode_active,
    uint64_t active_kv_bytes,
    uint32_t remaining_tokens,
    bool     multi_seq,
    double   tpot_budget_ms,
    double   est_ms_per_tok,
    bool     mode1_ready) noexcept
{
    const uint64_t kThrottleBytes = static_cast<uint64_t>(kAdaptiveM8192KvThrottleGiB) << 30; // 40 GiB

    uint32_t cap = kDefaultPrefillChunk; // 4096 default
    if (decode_active) {
        // SLOWeave adaptive chunking in [256..2048] for 50..150 ms TPOT budget
        const double clamped_budget = std::clamp(tpot_budget_ms, 50.0, 150.0);
        const double rate = std::max(est_ms_per_tok, 0.05);
        uint32_t target = static_cast<uint32_t>(clamped_budget / rate);
        // Quantize to clean 256-token boundary inside [256, 2048]
        target = (target / 256u) * 256u;
        cap = std::clamp(target, 256u, 2048u);
    } else if (active_kv_bytes <= kThrottleBytes && (!multi_seq || mode1_ready)) {
        // UP3-P4 (B16): Unlock M=8192 for multi-seq strictly gated on MODE1 readiness.
        cap = kMaxPrefillChunk; // 8192
    } else {
        cap = kDefaultPrefillChunk; // 4096
    }
    return (remaining_tokens > 0u) ? std::min(cap, remaining_tokens) : cap;
}

bool build_multiseq_meta(
    MultiSeqMeta&   out_meta,
    const uint32_t* seq_lens,
    const int32_t*  seq_start_pos,
    const uint16_t* slot_ids,
    const uint8_t*  emit_logit_mask,
    uint32_t        num_seqs,
    uint32_t        chunk_cap,
    bool            skip_logits,
    bool            has_image_tokens) noexcept
{
    if (num_seqs == 0u || num_seqs > kMaxBatch || chunk_cap > kMaxPrefillChunk) {
        return false;
    }
    std::memset(&out_meta, 0, sizeof(MultiSeqMeta));
    uint32_t total = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const uint32_t len = seq_lens[s];
        if (slot_ids[s] >= kMaxBatch) {
            return false;
        }
        if (total + len > chunk_cap) {
            return false;
        }
        out_meta.slot_id[s]         = slot_ids[s];
        out_meta.seq_offset[s]      = total;
        out_meta.seq_len[s]         = len;
        out_meta.seq_start_pos[s]   = seq_start_pos[s];
        out_meta.emit_logit_mask[s] = skip_logits ? 0u : (emit_logit_mask ? emit_logit_mask[s] : 1u);
        for (uint32_t t = 0u; t < len; ++t) {
            out_meta.seq_id[total + t]     = static_cast<uint16_t>(s);
            out_meta.tok_in_seq[total + t] = static_cast<uint16_t>(t);
        }
        total += len;
    }
    out_meta.num_seqs     = num_seqs;
    out_meta.total_tokens = total;
    out_meta.chunk_cap    = chunk_cap;
    out_meta.flags        = (skip_logits ? 1u : 0u) | (has_image_tokens ? 2u : 0u);
    return true;
}

// ============================================================================
// METAL 4.1 DISPATCHER IMPLEMENTATION
// ============================================================================

struct MhcGateMultiSeqDispatcher::Impl {
    id<MTLDevice>  device = nil;
    id<MTLLibrary> lib    = nil;
    id<MTLBuffer>  zero_capture_buf = nil; // 32 B zeroed P8MhcCaptureArgs for capture_active==false

    // Key: (post, bd, rm_step, use_fma)
    std::map<std::tuple<bool, int, int, bool>, id<MTLComputePipelineState>> pso_k1_sgmm;
    std::map<std::tuple<bool, int, int, bool>, id<MTLComputePipelineState>> pso_k1_nax_oz3;
    // Key: (post, rm_dec, use_fma) — rm_dec in {1, 2, 4, 8, 16}
    std::map<std::tuple<bool, int, bool>, id<MTLComputePipelineState>> pso_k1_dec;
    std::map<std::tuple<bool, int, bool>, id<MTLComputePipelineState>> pso_k1_dec_oz3;
    // Key: (bd, need_x, do_quant)
    std::map<std::tuple<int, bool, bool>, id<MTLComputePipelineState>> pso_k2_pref;
    // UP3-P8 Mode B: fused g64+BF16 INT8 Stage A inside k2_prefill
    std::map<std::tuple<int, bool, bool>, id<MTLComputePipelineState>> pso_k2_pref_g64bf16;
    // Key: (splits, need_x, do_quant)
    std::map<std::tuple<int, bool, bool>, id<MTLComputePipelineState>> pso_k2_dec;
    // Key: (post, need_x) — split-overlap B=1 20-TG norm & A0 1-TG 1024T
    std::map<std::tuple<bool, bool>, id<MTLComputePipelineState>> pso_b1_norm_20tg;
    std::map<std::tuple<bool, bool>, id<MTLComputePipelineState>> pso_b1_norm_1tg_1024;
    // UP2-P5 A2a (80-TG BD=64) & A2b (160-TG BD=32): key (use_a2b, post, need_x, do_quant)
    std::map<std::tuple<bool, bool, bool, bool>, id<MTLComputePipelineState>> pso_1pass_a2;
    // UP2-P5 D4-P3 split-overlap batched: key (post, need_x, do_quant)
    std::map<std::tuple<bool, bool, bool>, id<MTLComputePipelineState>> pso_d4p3_norm;
    id<MTLComputePipelineState> pso_d4p3_fn          = nil;
    id<MTLComputePipelineState> pso_d4p3_sinkhorn    = nil;
    id<MTLComputePipelineState> pso_b1_reset_bar_ps  = nil;
    id<MTLComputePipelineState> pso_b1_fn_gemv_96tg  = nil;
    id<MTLComputePipelineState> pso_b1_sinkhorn_only = nil;

    id<MTLComputePipelineState> pso_post_only       = nil;
    id<MTLComputePipelineState> pso_gate_sgmm       = nil;
    id<MTLComputePipelineState> pso_gate_sgmm_m16   = nil;
    id<MTLComputePipelineState> pso_gate_dec        = nil;
    id<MTLComputePipelineState> pso_gate_dec_b1     = nil;
    id<MTLComputePipelineState> pso_gate_nax_oz3     = nil;
    id<MTLComputePipelineState> pso_gate_nax_m16_oz3 = nil;
    id<MTLComputePipelineState> pso_gate_dec_b1_oz3  = nil;
    std::map<int, id<MTLComputePipelineState>> pso_gate_dec_oz3_rm;
    id<MTLComputePipelineState> pso_gate_sgmm_bf16     = nil;
    id<MTLComputePipelineState> pso_gate_sgmm_m16_bf16 = nil;
    id<MTLComputePipelineState> pso_gate_dec_bf16      = nil;
    id<MTLComputePipelineState> pso_gate_dec_b1_bf16   = nil;
    id<MTLComputePipelineState> pso_gate_ab_bf16_fused = nil;
    id<MTLComputePipelineState> pso_gate_bf16_rm4      = nil;
    id<MTLComputePipelineState> pso_gate_bf16_rm8      = nil;
    id<MTLComputePipelineState> pso_gate_bf16_nax_bm16 = nil;
    id<MTLComputePipelineState> pso_gate_bf16_nax      = nil;
    id<MTLComputePipelineState> pso_gate_bf16_bn4      = nil;
    id<MTLComputePipelineState> pso_gate_bf16_bn8      = nil;
    id<MTLComputePipelineState> pso_gate_bf16_bn16     = nil;
    id<MTLComputePipelineState> pso_gate_topk          = nil;
    id<MTLComputePipelineState> pso_gateb_direct_m16_1sg_target = nil;
    id<MTLComputePipelineState> pso_gateb_direct_m16_1sg_mtp    = nil;
    id<MTLComputePipelineState> pso_gate_f2b_1row   = nil;
    id<MTLComputePipelineState> pso_gate_f2b_16row  = nil;
    id<MTLComputePipelineState> pso_gate_f2b_32row  = nil;
    id<MTLComputePipelineState> pso_csort_zero      = nil;
    id<MTLComputePipelineState> pso_csort_hist      = nil;
    id<MTLComputePipelineState> pso_csort_scan      = nil;
    id<MTLComputePipelineState> pso_csort_scatter   = nil;
    id<MTLComputePipelineState> pso_csort_hist32u16    = nil;
    id<MTLComputePipelineState> pso_csort_scnscat32u16 = nil;
    id<MTLComputePipelineState> pso_ms_ngram        = nil;
    id<MTLComputePipelineState> pso_ms_hist_upd     = nil;
    id<MTLComputePipelineState> pso_ms_comp_r2      = nil;
    id<MTLComputePipelineState> pso_ms_swa128       = nil;
    id<MTLComputePipelineState> pso_ms_swa128_b     = nil;
    id<MTLComputePipelineState> pso_ms_write_ring   = nil;
    id<MTLComputePipelineState> pso_ms_emit_last    = nil;
    // UP3-P9 (RT2-D3-15): P-A1-slim (16.00 KiB static TGMem, 2 TGs/core, deterministic 20/80-bin Kahan)
    id<MTLComputePipelineState> pso_pa1_slim_20bin  = nil;
    id<MTLComputePipelineState> pso_pa1_slim_80bin  = nil;
    id<MTLComputePipelineState> pso_k2_pref_nbins   = nil;
};

MhcGateMultiSeqDispatcher::MhcGateMultiSeqDispatcher() : impl_(new Impl()) {}
MhcGateMultiSeqDispatcher::~MhcGateMultiSeqDispatcher() { delete impl_; }

bool MhcGateMultiSeqDispatcher::initialize(id<MTLDevice> device, const char* shader_path, std::string* err_out) {
    if (!device || !shader_path) {
        if (err_out) *err_out = "Null device or shader_path";
        return false;
    }
    @autoreleasepool {
        std::string source_str;
        if (!load_shader_with_includes(shader_path, source_str, err_out)) {
            return false;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            if (err_out) {
                *err_out = err ? std::string([[err localizedDescription] UTF8String])
                               : "Failed to create MTL4Compiler";
            }
            return false;
        }
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:source_str.c_str()];
        ldesc.options = opts;
        ldesc.name = @"p8_mhc_gate_w0p3v2";
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            if (err_out) {
                *err_out = err ? std::string([[err localizedDescription] UTF8String])
                               : "Unknown Metal 4.1 compile failure";
            }
            return false;
        }
        impl_->device = device;
        impl_->lib = lib;
        impl_->zero_capture_buf = [device newBufferWithLength:sizeof(P8MhcCaptureArgs)
                                                      options:MTLResourceStorageModeShared];
        if (!impl_->zero_capture_buf) {
            if (err_out) *err_out = "Failed to allocate zero_capture_buf";
            return false;
        }
        std::memset(impl_->zero_capture_buf.contents, 0, sizeof(P8MhcCaptureArgs));
        pso_count_ = 0;

        if (const char* env_oz = std::getenv("OMLX_V41_P8_OZAKI3")) {
            ozaki3_mode_ = (env_oz[0] == '1' || env_oz[0] == 't' || env_oz[0] == 'T' ||
                            env_oz[0] == 'y' || env_oz[0] == 'Y');
        } else {
            ozaki3_mode_ = false;
        }
        if (const char* env_swa = std::getenv("OMLX_V41_P8_SWA_WHEEL")) {
            swa_wheel_b_ = (env_swa[0] == 'b' || env_swa[0] == 'B' || env_swa[0] == '1');
        } else {
            swa_wheel_b_ = false;
        }

        auto build_pso = [&](const char* name, MTLFunctionConstantValues* fc, NSUInteger req_tpg = 0u, NSUInteger max_tpg = 0u) -> id<MTLComputePipelineState> {
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = omlx::v41::v41_build_mtl4_pso(
                compiler, lib, name, fc, req_tpg, max_tpg, NO, &pe);
            if (!pso) {
                if (err_out) {
                    *err_out = std::string("MTL4 PSO compile failed for ") + name +
                               (pe ? (": " + std::string([[pe localizedDescription] UTF8String])) : "");
                }
                return nil;
            }
            pso_count_++;
            return pso;
        };

        auto make_mhc_fc = [](bool post, int bd, int rm_step, bool use_fma, bool need_x, bool do_quant, int splits, int rm_dec) {
            MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&post     type:MTLDataTypeBool atIndex:kP8FcPost];
            [fc setConstantValue:&bd       type:MTLDataTypeInt  atIndex:kP8FcBd];
            [fc setConstantValue:&rm_step  type:MTLDataTypeInt  atIndex:kP8FcRmStep];
            [fc setConstantValue:&use_fma  type:MTLDataTypeBool atIndex:kP8FcUseFma];
            [fc setConstantValue:&need_x   type:MTLDataTypeBool atIndex:kP8FcNeedX];
            [fc setConstantValue:&do_quant type:MTLDataTypeBool atIndex:kP8FcDoQuant];
            [fc setConstantValue:&splits   type:MTLDataTypeInt  atIndex:kP8FcSplits];
            [fc setConstantValue:&rm_dec   type:MTLDataTypeInt  atIndex:kP8FcRmDec];
            return fc;
        };

        auto make_gate_fc = [](int rm_gate) {
            MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&rm_gate type:MTLDataTypeInt atIndex:kP8FcGateRmDec];
            return fc;
        };

        // Pre-specialize all v3 W0-P3v2 K1 SGMM + UP1-P09 Ozaki-3 NAX regimes:
        //   (BD=512,RM=64 @ 2K), (BD=512,RM=32 @ M=65..512 bit-exact), (BD=256,RM=64 @ 4K), (BD=256,RM=32 @ 8K),
        //   (BD=32,RM=32 @ B=32), (BD=128,RM=32 @ B=256) x POST in {false, true}
        const std::pair<int, int> k1_shapes[] = {
            {512, 64}, {512, 32}, {256, 64}, {256, 32}, {32, 32}, {128, 32}
        };
        for (const auto& [bd, rm] : k1_shapes) {
            for (bool post : {false, true}) {
                auto fc = make_mhc_fc(post, bd, rm, true, true, true, 1, 1);
                auto pso = build_pso("p8_mhc_k1_sgmm", fc);
                if (!pso) return false;
                impl_->pso_k1_sgmm[{post, bd, rm, true}] = pso;
                auto pso_oz = build_pso("p8_mhc_k1_nax_oz3", fc);
                if (!pso_oz) return false;
                impl_->pso_k1_nax_oz3[{post, bd, rm, true}] = pso_oz;
            }
        }
        // Decode K1 (BD=32, RM_DEC in {1, 2, 4, 8, 16}) x POST in {false, true} (FP32 + Ozaki-3)
        for (int rm_dec : {1, 2, 4, 8, 16}) {
            for (bool post : {false, true}) {
                auto fc = make_mhc_fc(post, 32, 32, true, true, true, 80, rm_dec);
                auto pso = build_pso("p8_mhc_k1_decode_b1", fc);
                if (!pso) return false;
                impl_->pso_k1_dec[{post, rm_dec, true}] = pso;
                auto pso_oz = build_pso("p8_mhc_k1_decode_b1_oz3", fc);
                if (!pso_oz) return false;
                impl_->pso_k1_dec_oz3[{post, rm_dec, true}] = pso_oz;
            }
        }
        // Prefill K2 x BD in {32, 128, 256, 512} x NEED_X in {false, true} x DO_QUANT=true
        for (int bd : {32, 128, 256, 512}) {
            for (bool need_x : {false, true}) {
                auto fc = make_mhc_fc(true, bd, 64, true, need_x, true, 1, 1);
                auto pso = build_pso("p8_mhc_k2_prefill", fc);
                if (!pso) return false;
                impl_->pso_k2_pref[{bd, need_x, true}] = pso;
                if (bd == 256 || bd == 512) {
                    auto pso_b = build_pso("p8_mhc_k2_prefill_g64bf16", fc);
                    if (!pso_b) return false;
                    impl_->pso_k2_pref_g64bf16[{bd, need_x, true}] = pso_b;
                }
            }
        }
        // Decode Split-D K2 x SPLITS in {80, 8, 2} x NEED_X in {false, true}
        for (int splits : {80, 8, 2}) {
            for (bool need_x : {false, true}) {
                auto fc = make_mhc_fc(true, 32, 32, true, need_x, true, splits, 1);
                auto pso = build_pso("p8_mhc_k2_decode_splitd", fc);
                if (!pso) return false;
                impl_->pso_k2_dec[{splits, need_x, true}] = pso;
            }
        }
        // Split-overlap B=1 20-TG norm & UP2-P5 A0 1-TG 1024T x POST x NEED_X
        for (bool post : {false, true}) {
            for (bool need_x : {false, true}) {
                auto fc_no = make_mhc_fc(post, 64, 1, true, need_x, true, 20, 1);
                auto pso_n20 = build_pso("p8_mhc_b1_norm_20tg", fc_no);
                if (!pso_n20) return false;
                impl_->pso_b1_norm_20tg[{post, need_x}] = pso_n20;

                auto fc_a0 = make_mhc_fc(post, 64, 1, true, need_x, true, 1, 1);
                auto pso_a0 = build_pso("p8_mhc_b1_norm_1tg_1024", fc_a0);
                if (!pso_a0) return false;
                impl_->pso_b1_norm_1tg_1024[{post, need_x}] = pso_a0;
            }
        }
        // UP2-P5 A2a (80-TG BD=64) & A2b (160-TG BD=32) 1-pass persistent mHC
        for (bool use_a2b : {false, true}) {
            const char* kname = use_a2b ? "p8_mhc_1pass_a2b_160tg" : "p8_mhc_1pass_a2a_80tg";
            const int bd = use_a2b ? 32 : 64;
            const int splits = use_a2b ? 160 : 80;
            for (bool post : {false, true}) {
                for (bool need_x : {false, true}) {
                    auto fc_a2 = make_mhc_fc(post, bd, 1, true, need_x, true, splits, 1);
                    auto pso_a2 = build_pso(kname, fc_a2);
                    if (!pso_a2) return false;
                    impl_->pso_1pass_a2[{use_a2b, post, need_x, true}] = pso_a2;
                }
            }
        }
        // UP2-P5 D4-P3 split-overlap batched mHC (M=2..256)
        for (bool post : {false, true}) {
            for (bool need_x : {false, true}) {
                auto fc_d4 = make_mhc_fc(post, 64, 1, true, need_x, true, 1, 1);
                auto pso_d4 = build_pso("p8_mhc_d4p3_norm_only_batched", fc_d4);
                if (!pso_d4) return false;
                impl_->pso_d4p3_norm[{post, need_x, true}] = pso_d4;
            }
        }
        if (!(impl_->pso_d4p3_fn          = build_pso("p8_mhc_d4p3_fn_gemm_batched", nil))) return false;
        if (!(impl_->pso_d4p3_sinkhorn    = build_pso("p8_mhc_d4p3_sinkhorn_batched", nil))) return false;
        if (!(impl_->pso_b1_reset_bar_ps  = build_pso("p8_mhc_b1_reset_bar_ps", nil))) return false;
        if (!(impl_->pso_b1_fn_gemv_96tg  = build_pso("p8_mhc_b1_fn_gemv_96tg", nil))) return false;
        if (!(impl_->pso_b1_sinkhorn_only = build_pso("p8_mhc_b1_sinkhorn_only", nil))) return false;

        // UP1-P09 Ozaki-3 Gate decode row-tiled PSOs: RM_GATE in {4, 8, 16}
        for (int rm_gate : {4, 8, 16}) {
            auto gfc = make_gate_fc(rm_gate);
            auto pso_goz = build_pso("p8_gate_fp32_logits_decode_oz3", gfc);
            if (!pso_goz) return false;
            impl_->pso_gate_dec_oz3_rm[rm_gate] = pso_goz;
        }

        // Non-specialized kernels
        if (!(impl_->pso_post_only          = build_pso("p8_mhc_post_only", nil))) return false;
        if (!(impl_->pso_gate_sgmm          = build_pso("p8_gate_fp32_logits_sgmm", nil))) return false;
        if (!(impl_->pso_gate_sgmm_m16      = build_pso("p8_gate_fp32_logits_sgmm_m16", nil))) return false;
        if (!(impl_->pso_gate_dec           = build_pso("p8_gate_fp32_logits_decode", nil))) return false;
        if (!(impl_->pso_gate_dec_b1        = build_pso("p8_gate_fp32_logits_decode_b1", nil))) return false;
        if (!(impl_->pso_gate_nax_oz3       = build_pso("p8_gate_fp32_logits_nax_oz3", nil))) return false;
        if (!(impl_->pso_gate_nax_m16_oz3   = build_pso("p8_gate_fp32_logits_nax_m16_oz3", nil))) return false;
        if (!(impl_->pso_gate_dec_b1_oz3    = build_pso("p8_gate_fp32_logits_decode_b1_oz3", nil))) return false;
        if (!(impl_->pso_gate_sgmm_bf16     = build_pso("p8_gate_bf16_logits_sgmm", nil))) return false;
        if (!(impl_->pso_gate_sgmm_m16_bf16 = build_pso("p8_gate_bf16_logits_sgmm_m16", nil))) return false;
        if (!(impl_->pso_gate_dec_bf16      = build_pso("p8_gate_bf16_logits_decode", nil))) return false;
        if (!(impl_->pso_gate_dec_b1_bf16   = build_pso("p8_gate_bf16_logits_decode_b1", nil))) return false;
        if (!(impl_->pso_gate_ab_bf16_fused = build_pso("p8_gate_ab_bf16_fused", nil))) return false;
        if (!(impl_->pso_gate_bf16_rm4      = build_pso("p8_gate_bf16_batched_rm4", nil))) return false;
        if (!(impl_->pso_gate_bf16_rm8      = build_pso("p8_gate_bf16_batched_rm8", nil))) return false;
        if (!(impl_->pso_gate_bf16_nax_bm16 = build_pso("p8_gate_bf16_nax_bm16", nil))) return false;
        if (!(impl_->pso_gate_bf16_nax      = build_pso("p8_gate_bf16_nax", nil))) return false;
        if (!(impl_->pso_gate_bf16_bn4      = build_pso("p8_gate_bf16_sk1_bm16_bn4", nil))) return false;
        if (!(impl_->pso_gate_bf16_bn8      = build_pso("p8_gate_bf16_sk1_bm16_bn8", nil))) return false;
        if (!(impl_->pso_gate_bf16_bn16     = build_pso("p8_gate_bf16_sk1_bm16_bn16", nil))) return false;
        if (!(impl_->pso_gate_topk          = build_pso("p8_gate_fp32_topk", nil))) return false;
        if (!(impl_->pso_gateb_direct_m16_1sg_target = build_pso("p8_gateb_direct_m16_1sg_target_512", nil))) return false;
        if (!(impl_->pso_gateb_direct_m16_1sg_mtp    = build_pso("p8_gateb_direct_m16_1sg_mtp_512", nil))) return false;
        if (!(impl_->pso_gate_f2b_1row      = build_pso("p8_gate_f2b_a_plus_b_1row", nil))) return false;
        if (!(impl_->pso_gate_f2b_16row     = build_pso("p8_gate_f2b_a_plus_b_16row", nil))) return false;
        if (!(impl_->pso_gate_f2b_32row     = build_pso("p8_gate_f2b_a_plus_b_32row", nil))) return false;
        if (!(impl_->pso_csort_zero         = build_pso("p8_csort_zero_counts", nil))) return false;
        if (!(impl_->pso_csort_hist         = build_pso("p8_csort_histogram", nil))) return false;
        if (!(impl_->pso_csort_scan         = build_pso("p8_csort_prefix_scan_and_tiles", nil))) return false;
        if (!(impl_->pso_csort_scatter      = build_pso("p8_csort_scatter", nil))) return false;
        if (!(impl_->pso_csort_hist32u16    = build_pso("p8_csort_hist_32tg_u16", nil))) return false;
        if (!(impl_->pso_csort_scnscat32u16 = build_pso("p8_csort_scan_scatter_32tg_u16", nil))) return false;
        if (!(impl_->pso_ms_ngram           = build_pso("p8_multiseq_ngram_hash", nil))) return false;
        if (!(impl_->pso_ms_hist_upd        = build_pso("p8_multiseq_update_engram_hist", nil))) return false;
        if (!(impl_->pso_ms_comp_r2         = build_pso("p8_multiseq_compressor_r2", nil))) return false;
        if (!(impl_->pso_ms_swa128          = build_pso("p8_multiseq_swa128_winring", nil))) return false;
        if (!(impl_->pso_ms_swa128_b        = build_pso("p8_multiseq_swa128_winring_b", nil))) return false;
        if (!(impl_->pso_ms_write_ring      = build_pso("p8_multiseq_write_winring", nil))) return false;
        if (!(impl_->pso_ms_emit_last       = build_pso("p8_multiseq_emit_last_tokens", nil))) return false;
        if (!(impl_->pso_pa1_slim_20bin     = build_pso("k_pa1_slim_union_16k_20bin", nil))) return false;
        if (!(impl_->pso_pa1_slim_80bin     = build_pso("k_pa1_slim_80bin_16k", nil))) return false;
        if (!(impl_->pso_k2_pref_nbins      = build_pso("p8_mhc_k2_prefill_nbins", nil))) return false;

        initialized_ = true;
        return true;
    }
}

bool MhcGateMultiSeqDispatcher::encode_mhc_fused(
    id<MTLComputeCommandEncoder> enc,
    const MhcRegime&             regime,
    uint32_t                     m_or_b,
    id<MTLBuffer>                h_old,
    id<MTLBuffer>                sub_in,
    id<MTLBuffer>                post_in,
    id<MTLBuffer>                comb_in,
    id<MTLBuffer>                pre_in,
    id<MTLBuffer>                fn_w,
    id<MTLBuffer>                norm_w,
    id<MTLBuffer>                scale_w,
    id<MTLBuffer>                base_w,
    id<MTLBuffer>                h_new,
    id<MTLBuffer>                pre_bf16,
    id<MTLBuffer>                partial_buf,
    id<MTLBuffer>                pre_out,
    id<MTLBuffer>                post_out,
    id<MTLBuffer>                comb_out,
    id<MTLBuffer>                x_out,
    id<MTLBuffer>                xq_out,
    float                        norm_eps,
    float                        hc_eps) const
{
    if (!initialized_ || !enc || m_or_b == 0u) return false;

    P8MhcParams P{};
    P.m_rows         = m_or_b;
    P.d_dim          = kDim;
    P.n_tiles        = regime.n_tiles;
    P.sinkhorn_iters = kHcSinkhornIters;
    P.norm_eps       = norm_eps;
    P.hc_eps         = hc_eps;
    P.flags          = (regime.post ? 1u : 0u) | (regime.need_x ? 2u : 0u) | 4u
                     | (regime.skip_final_post ? 8u : 0u);

    // Stage 1: K1 (in-place h_io!)
    id<MTLBuffer> h_io = (h_new != nil) ? h_new : h_old;
    if (regime.use_decode_k1_b1) {
        auto it = impl_->pso_k1_dec.find({regime.post, 1, true});
        if (it == impl_->pso_k1_dec.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:h_io        offset:0 atIndex:0];
        [enc setBuffer:sub_in      offset:0 atIndex:1];
        [enc setBuffer:post_in     offset:0 atIndex:2];
        [enc setBuffer:comb_in     offset:0 atIndex:3];
        [enc setBuffer:pre_in      offset:0 atIndex:4];
        [enc setBuffer:fn_w        offset:0 atIndex:5];
        [enc setBuffer:pre_bf16    offset:0 atIndex:6];
        [enc setBuffer:partial_buf offset:0 atIndex:7];
        [enc setBytes:&P length:sizeof(P) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(m_or_b, regime.n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        auto it = impl_->pso_k1_sgmm.find({regime.post, int(regime.bd), int(regime.rm_step), true});
        if (it == impl_->pso_k1_sgmm.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:h_io        offset:0 atIndex:0];
        [enc setBuffer:sub_in      offset:0 atIndex:1];
        [enc setBuffer:post_in     offset:0 atIndex:2];
        [enc setBuffer:comb_in     offset:0 atIndex:3];
        [enc setBuffer:pre_in      offset:0 atIndex:4];
        [enc setBuffer:fn_w        offset:0 atIndex:5];
        [enc setBuffer:pre_bf16    offset:0 atIndex:6];
        [enc setBuffer:partial_buf offset:0 atIndex:7];
        [enc setBytes:&P length:sizeof(P) atIndex:8];
        const uint32_t m_tgs = (m_or_b + regime.rm_step - 1u) / regime.rm_step;
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, regime.n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stage 2: K2
    if (regime.use_splitd_k2) {
        auto it = impl_->pso_k2_dec.find({int(regime.decode_splits), regime.need_x, true});
        if (it == impl_->pso_k2_dec.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:partial_buf offset:0 atIndex:0];
        [enc setBuffer:pre_bf16    offset:0 atIndex:1];
        [enc setBuffer:norm_w      offset:0 atIndex:2];
        [enc setBuffer:scale_w     offset:0 atIndex:3];
        [enc setBuffer:base_w      offset:0 atIndex:4];
        [enc setBuffer:pre_out     offset:0 atIndex:5];
        [enc setBuffer:post_out    offset:0 atIndex:6];
        [enc setBuffer:comb_out    offset:0 atIndex:7];
        [enc setBuffer:x_out       offset:0 atIndex:8];
        [enc setBuffer:xq_out      offset:0 atIndex:9];
        [enc setBytes:&P length:sizeof(P) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(regime.decode_splits, m_or_b, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        auto it = impl_->pso_k2_pref.find({int(regime.bd), regime.need_x, true});
        if (it == impl_->pso_k2_pref.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:partial_buf offset:0 atIndex:0];
        [enc setBuffer:pre_bf16    offset:0 atIndex:1];
        [enc setBuffer:norm_w      offset:0 atIndex:2];
        [enc setBuffer:scale_w     offset:0 atIndex:3];
        [enc setBuffer:base_w      offset:0 atIndex:4];
        [enc setBuffer:pre_out     offset:0 atIndex:5];
        [enc setBuffer:post_out    offset:0 atIndex:6];
        [enc setBuffer:comb_out    offset:0 atIndex:7];
        [enc setBuffer:x_out       offset:0 atIndex:8];
        [enc setBuffer:xq_out      offset:0 atIndex:9];
        [enc setBytes:&P length:sizeof(P) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(m_or_b, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_post_only(
    id<MTLComputeCommandEncoder> enc,
    uint32_t                     m_or_b,
    bool                         skip_final_post,
    id<MTLBuffer>                h_old,
    id<MTLBuffer>                sub_in,
    id<MTLBuffer>                post_in,
    id<MTLBuffer>                comb_in,
    id<MTLBuffer>                h_new) const
{
    if (!initialized_ || !enc) return false;
    // Dead L39 hc_post_ffn skip when skip_logits==true!
    if (skip_final_post || m_or_b == 0u) return true;
    return encode_mhc_post_only_raw_flags(enc, m_or_b, 0u, h_old, sub_in, post_in, comb_in, h_new);
}

bool MhcGateMultiSeqDispatcher::encode_mhc_post_only_raw_flags(
    id<MTLComputeCommandEncoder> enc,
    uint32_t                     m_or_b,
    uint32_t                     flags,
    id<MTLBuffer>                h_old,
    id<MTLBuffer>                sub_in,
    id<MTLBuffer>                post_in,
    id<MTLBuffer>                comb_in,
    id<MTLBuffer>                h_new) const
{
    if (!initialized_ || !enc || m_or_b == 0u) return false;
    P8MhcParams P{};
    P.m_rows = m_or_b;
    P.d_dim  = kDim;
    P.flags  = flags;
    id<MTLBuffer> h_io = (h_new != nil) ? h_new : h_old;
    [enc setComputePipelineState:impl_->pso_post_only];
    [enc setBuffer:h_io    offset:0 atIndex:0];
    [enc setBuffer:sub_in  offset:0 atIndex:1];
    [enc setBuffer:post_in offset:0 atIndex:2];
    [enc setBuffer:comb_in offset:0 atIndex:3];
    [enc setBytes:&P length:sizeof(P) atIndex:4];
    const uint32_t total_vec4 = (m_or_b * kDim) >> 2;
    [enc dispatchThreads:MTLSizeMake(total_vec4, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_fp32(
    id<MTLComputeCommandEncoder> enc,
    const P8GateParams&          params,
    id<MTLBuffer>                x_bf16,
    id<MTLBuffer>                gate_weight_fp32,
    id<MTLBuffer>                gate_bias_fp32,
    id<MTLBuffer>                gate_bias_vl_fp32,
    id<MTLBuffer>                image_mask_u8,
    id<MTLBuffer>                logits_scratch_fp32,
    id<MTLBuffer>                out_topk_idx_i32,
    id<MTLBuffer>                out_topk_weights_fp32,
    bool                         gate_weight_is_bf16) const
{
    if (!initialized_ || !enc || params.m_rows == 0u ||
        params.d_dim == 0u || params.n_experts == 0u || params.topk == 0u) return false;
    const bool need_d32_align = (params.m_rows > 32u);
    if (need_d32_align ? ((params.d_dim & 31u) != 0u) : ((params.d_dim & 3u) != 0u)) return false;
    if (gate_weight_is_bf16 && (params.d_dim & 7u) != 0u) return false;

    if (params.m_rows == 1u) {
        [enc setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_dec_b1_bf16 : impl_->pso_gate_dec_b1)];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_fp32    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        [enc setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_dec_bf16 : impl_->pso_gate_dec)];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_fp32    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, params.m_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 64u) {
        [enc setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_sgmm_m16_bf16 : impl_->pso_gate_sgmm_m16)];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_fp32    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_sgmm_bf16 : impl_->pso_gate_sgmm)];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_fp32    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:impl_->pso_gate_topk];
    [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:0];
    [enc setBuffer:gate_bias_fp32      offset:0 atIndex:1];
    [enc setBuffer:(gate_bias_vl_fp32 ? gate_bias_vl_fp32 : gate_bias_fp32) offset:0 atIndex:2];
    [enc setBuffer:(image_mask_u8 ? image_mask_u8 : gate_bias_fp32)         offset:0 atIndex:3];
    [enc setBuffer:out_topk_idx_i32      offset:0 atIndex:4];
    [enc setBuffer:out_topk_weights_fp32 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(params.m_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_counting_sort(
    id<MTLComputeCommandEncoder> enc,
    const P8CountingSortParams&  params,
    id<MTLBuffer>                flat_expert_ids_i32,
    id<MTLBuffer>                flat_weights_fp32,
    id<MTLBuffer>                expert_counts_u32,
    id<MTLBuffer>                expert_offsets_u32,
    id<MTLBuffer>                expert_cursors_u32,
    id<MTLBuffer>                sorted_order_i32,
    id<MTLBuffer>                inverse_order_i32,
    id<MTLBuffer>                sorted_expert_ids_i32,
    id<MTLBuffer>                sorted_tok_ids_i32,
    id<MTLBuffer>                sorted_weights_fp32,
    id<MTLBuffer>                tile_descs_buf,
    id<MTLBuffer>                tile_count_u32) const
{
    if (!initialized_ || !enc || params.num_routes == 0u) return false;

    // 2-kernel L1-cached transposed uint16 32-TG zero-global-atomic counting sort + TileDesc (< 15 us!)
    if (params.num_experts == kNumExperts
        && params.num_routes <= 65536u
        && expert_counts_u32.length >= size_t(32u) * 384u * 2u) {
        [enc setComputePipelineState:impl_->pso_csort_hist32u16];
        [enc setBuffer:flat_expert_ids_i32 offset:0 atIndex:0];
        [enc setBuffer:expert_counts_u32   offset:0 atIndex:1];
        [enc setBuffer:tile_count_u32      offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];

        [enc setComputePipelineState:impl_->pso_csort_scnscat32u16];
        [enc setBuffer:flat_expert_ids_i32   offset:0 atIndex:0];
        [enc setBuffer:flat_weights_fp32     offset:0 atIndex:1];
        [enc setBuffer:expert_counts_u32     offset:0 atIndex:2];
        [enc setBuffer:expert_offsets_u32    offset:0 atIndex:3];
        [enc setBuffer:sorted_order_i32      offset:0 atIndex:4];
        [enc setBuffer:inverse_order_i32     offset:0 atIndex:5];
        [enc setBuffer:sorted_expert_ids_i32 offset:0 atIndex:6];
        [enc setBuffer:sorted_tok_ids_i32    offset:0 atIndex:7];
        [enc setBuffer:sorted_weights_fp32   offset:0 atIndex:8];
        [enc setBuffer:tile_descs_buf        offset:0 atIndex:9];
        [enc setBuffer:tile_count_u32        offset:0 atIndex:10];
        [enc setBytes:&params length:sizeof(params) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        return true;
    }

    // 1. Zero 384 counts + tile_count
    [enc setComputePipelineState:impl_->pso_csort_zero];
    [enc setBuffer:expert_counts_u32 offset:0 atIndex:0];
    [enc setBuffer:tile_count_u32    offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(params.num_experts, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(std::min(params.num_experts, 256u), 1, 1)];

    // 2. TG-local histogram -> global atomic merge
    [enc setComputePipelineState:impl_->pso_csort_hist];
    [enc setBuffer:flat_expert_ids_i32 offset:0 atIndex:0];
    [enc setBuffer:expert_counts_u32   offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    const uint32_t hist_tgs = std::clamp((params.num_routes + 1023u) / 1024u, 1u, 64u);
    [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3. Single-TG 384-thread exclusive prefix scan + TileDesc emission
    [enc setComputePipelineState:impl_->pso_csort_scan];
    [enc setBuffer:expert_counts_u32  offset:0 atIndex:0];
    [enc setBuffer:expert_offsets_u32 offset:0 atIndex:1];
    [enc setBuffer:expert_cursors_u32 offset:0 atIndex:2];
    [enc setBuffer:tile_descs_buf     offset:0 atIndex:3];
    [enc setBuffer:tile_count_u32     offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];

    // 4. Coalesced scatter
    [enc setComputePipelineState:impl_->pso_csort_scatter];
    [enc setBuffer:flat_expert_ids_i32   offset:0 atIndex:0];
    [enc setBuffer:flat_weights_fp32     offset:0 atIndex:1];
    [enc setBuffer:expert_cursors_u32    offset:0 atIndex:2];
    [enc setBuffer:sorted_order_i32      offset:0 atIndex:3];
    [enc setBuffer:inverse_order_i32     offset:0 atIndex:4];
    [enc setBuffer:sorted_expert_ids_i32 offset:0 atIndex:5];
    [enc setBuffer:sorted_tok_ids_i32    offset:0 atIndex:6];
    [enc setBuffer:sorted_weights_fp32   offset:0 atIndex:7];
    [enc setBytes:&params length:sizeof(params) atIndex:8];
    [enc dispatchThreads:MTLSizeMake(params.num_routes, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_fused_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint32_t                      m_or_b,
    uint64_t                      h_io_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      fn_w_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      pre_bf16_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr,
    uint32_t                      b1_fused_gen) const
{
    if (!initialized_ || !enc4 || !arg_table || m_or_b == 0u) return false;
    (void)b1_fused_gen;

    // Stage 1: K1 (in-place h_io!)
    [arg_table setAddress:h_io_addr        atIndex:0];
    [arg_table setAddress:sub_in_addr      atIndex:1];
    [arg_table setAddress:post_in_addr     atIndex:2];
    [arg_table setAddress:comb_in_addr     atIndex:3];
    [arg_table setAddress:pre_in_addr      atIndex:4];
    [arg_table setAddress:fn_w_addr        atIndex:5];
    [arg_table setAddress:pre_bf16_addr    atIndex:6];
    [arg_table setAddress:partial_buf_addr atIndex:7];
    [arg_table setAddress:params_gpu_addr  atIndex:8];
    [enc4 setArgumentTable:arg_table];

    if (regime.use_decode_k1_b1) {
        auto it = impl_->pso_k1_dec.find({regime.post, 1, true});
        if (it == impl_->pso_k1_dec.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake(m_or_b, regime.n_tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        auto it = impl_->pso_k1_sgmm.find({regime.post, int(regime.bd), int(regime.rm_step), true});
        if (it == impl_->pso_k1_sgmm.end()) return false;
        [enc4 setComputePipelineState:it->second];
        const uint32_t m_tgs = (m_or_b + regime.rm_step - 1u) / regime.rm_step;
        [enc4 dispatchThreadgroups:MTLSizeMake(m_tgs, regime.n_tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Explicit device-visibility barrier between K1 (writes partial_buf & pre_bf16) and K2 (reads them)
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    // Stage 2: K2
    [arg_table setAddress:partial_buf_addr atIndex:0];
    [arg_table setAddress:pre_bf16_addr    atIndex:1];
    [arg_table setAddress:norm_w_addr      atIndex:2];
    [arg_table setAddress:scale_w_addr     atIndex:3];
    [arg_table setAddress:base_w_addr      atIndex:4];
    [arg_table setAddress:pre_out_addr     atIndex:5];
    [arg_table setAddress:post_out_addr    atIndex:6];
    [arg_table setAddress:comb_out_addr    atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [enc4 setArgumentTable:arg_table];

    if (regime.use_splitd_k2) {
        auto it = impl_->pso_k2_dec.find({int(regime.decode_splits), regime.need_x, true});
        if (it == impl_->pso_k2_dec.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake(regime.decode_splits, m_or_b, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        auto it = impl_->pso_k2_pref.find({int(regime.bd), regime.need_x, true});
        if (it == impl_->pso_k2_pref.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake(m_or_b, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_b1_norm_20tg_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint64_t                      h_io_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table) return false;
    auto it = impl_->pso_b1_norm_20tg.find({regime.post, regime.need_x});
    if (it == impl_->pso_b1_norm_20tg.end()) return false;
    [arg_table setAddress:h_io_addr        atIndex:0];
    [arg_table setAddress:sub_in_addr      atIndex:1];
    [arg_table setAddress:post_in_addr     atIndex:2];
    [arg_table setAddress:comb_in_addr     atIndex:3];
    [arg_table setAddress:pre_in_addr      atIndex:4];
    [arg_table setAddress:norm_w_addr      atIndex:5];
    [arg_table setAddress:partial_buf_addr atIndex:6];
    [arg_table setAddress:x_out_addr       atIndex:7];
    [arg_table setAddress:xq_out_addr      atIndex:8];
    [arg_table setAddress:params_gpu_addr  atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:it->second];
    [enc4 dispatchThreadgroups:MTLSizeMake(20, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_b1_fn_gemv_96tg_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint64_t                      h_in_addr,
    uint64_t                      fn_w_addr,
    uint64_t                      partial_buf_addr) const
{
    if (!initialized_ || !enc4 || !arg_table) return false;
    [arg_table setAddress:h_in_addr        atIndex:0];
    [arg_table setAddress:fn_w_addr        atIndex:1];
    [arg_table setAddress:partial_buf_addr atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_b1_fn_gemv_96tg];
    [enc4 dispatchThreadgroups:MTLSizeMake(96, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_b1_sinkhorn_only_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table) return false;
    [arg_table setAddress:scale_w_addr     atIndex:0];
    [arg_table setAddress:base_w_addr      atIndex:1];
    [arg_table setAddress:partial_buf_addr atIndex:2];
    [arg_table setAddress:pre_out_addr     atIndex:3];
    [arg_table setAddress:post_out_addr    atIndex:4];
    [arg_table setAddress:comb_out_addr    atIndex:5];
    [arg_table setAddress:params_gpu_addr  atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_b1_sinkhorn_only];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_b1_reset_bar_ps_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint64_t                      partial_buf_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || partial_buf_addr == 0ULL) return false;
    [arg_table setAddress:partial_buf_addr atIndex:0];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_b1_reset_bar_ps];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_stage_a_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_fp32_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      params_gpu_addr,
    bool                          gate_weight_is_bf16) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u ||
        params.d_dim == 0u || params.n_experts == 0u || params.topk == 0u) return false;
    const bool need_d32_align = (params.m_rows > 32u);
    if (need_d32_align ? ((params.d_dim & 31u) != 0u) : ((params.d_dim & 3u) != 0u)) return false;
    if (gate_weight_is_bf16 && (params.d_dim & 7u) != 0u) return false;

    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:gate_weight_fp32_addr    atIndex:1];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:2];
    [arg_table setAddress:params_gpu_addr          atIndex:3];
    [enc4 setArgumentTable:arg_table];

    if (params.m_rows == 1u) {
        [enc4 setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_dec_b1_bf16 : impl_->pso_gate_dec_b1)];
        [enc4 dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        [enc4 setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_dec_bf16 : impl_->pso_gate_dec)];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, params.m_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 64u) {
        [enc4 setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_sgmm_m16_bf16 : impl_->pso_gate_sgmm_m16)];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc4 setComputePipelineState:(gate_weight_is_bf16 ? impl_->pso_gate_sgmm_bf16 : impl_->pso_gate_sgmm)];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_stage_b_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u) return false;

    [arg_table setAddress:logits_scratch_fp32_addr atIndex:0];
    [arg_table setAddress:gate_bias_fp32_addr      atIndex:1];
    [arg_table setAddress:(gate_bias_vl_fp32_addr ? gate_bias_vl_fp32_addr : gate_bias_fp32_addr) atIndex:2];
    [arg_table setAddress:(image_mask_u8_addr ? image_mask_u8_addr : gate_bias_fp32_addr)         atIndex:3];
    [arg_table setAddress:out_topk_idx_i32_addr      atIndex:4];
    [arg_table setAddress:out_topk_weights_fp32_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr            atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_gate_topk];
    [enc4 dispatchThreadgroups:MTLSizeMake(params.m_rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_fp32_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_fp32_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr,
    bool                          gate_weight_is_bf16) const
{
    if (!encode_gate_stage_a_mtl4(
            enc4, arg_table, params, x_bf16_addr, gate_weight_fp32_addr,
            logits_scratch_fp32_addr, params_gpu_addr, gate_weight_is_bf16)) {
        return false;
    }
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
    return encode_gate_stage_b_mtl4(
        enc4, arg_table, params, logits_scratch_fp32_addr,
        gate_bias_fp32_addr, gate_bias_vl_fp32_addr, image_mask_u8_addr,
        out_topk_idx_i32_addr, out_topk_weights_fp32_addr, params_gpu_addr);
}

uint32_t MhcGateMultiSeqDispatcher::encode_gate_f2b_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_fp32_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      done_counters_u32_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr,
    bool                          ced_exact_invariance) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u ||
        params.d_dim == 0u || params.n_experts == 0u || params.topk == 0u) return 0u;
    const bool need_d32_align = ced_exact_invariance || (params.m_rows > 32u);
    const bool f2b_shape_ok = need_d32_align ? ((params.d_dim & 31u) == 0u) : ((params.d_dim & 3u) == 0u);
    const uint64_t m_rows64 = uint64_t(params.m_rows);
    const uint64_t f2b_tiles = ced_exact_invariance
        ? ((m_rows64 + 31ULL) >> 5)
        : ((params.m_rows <= 32u) ? m_rows64
           : ((params.m_rows <= 256u) ? ((m_rows64 + 15ULL) >> 4) : ((m_rows64 + 31ULL) >> 5)));
    if (done_counters_u32_addr == 0ULL || params.n_experts > 384u || params.topk > 6u ||
        !f2b_shape_ok || f2b_tiles > 1024ULL) {
        if (ced_exact_invariance) {
            return 0u; // Fail closed: never silently fall back to non-CED-exact 2-stage path!
        }
        return encode_gate_fp32_mtl4(
            enc4, arg_table, params,
            x_bf16_addr, gate_weight_fp32_addr, gate_bias_fp32_addr, gate_bias_vl_fp32_addr,
            image_mask_u8_addr, logits_scratch_fp32_addr,
            out_topk_idx_i32_addr, out_topk_weights_fp32_addr, params_gpu_addr) ? 2u : 0u;
    }

    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:gate_weight_fp32_addr    atIndex:1];
    [arg_table setAddress:gate_bias_fp32_addr      atIndex:2];
    [arg_table setAddress:(gate_bias_vl_fp32_addr ? gate_bias_vl_fp32_addr : gate_bias_fp32_addr) atIndex:3];
    [arg_table setAddress:(image_mask_u8_addr ? image_mask_u8_addr : gate_bias_fp32_addr)         atIndex:4];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:5];
    [arg_table setAddress:done_counters_u32_addr   atIndex:6];
    [arg_table setAddress:out_topk_idx_i32_addr    atIndex:7];
    [arg_table setAddress:out_topk_weights_fp32_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr          atIndex:9];
    [enc4 setArgumentTable:arg_table];

    if (ced_exact_invariance) {
        // Uniform BM=32 BN=32 SGMM + 1-SG/row top-k across all M for 0-ULP CED invariance!
        [enc4 setComputePipelineState:impl_->pso_gate_f2b_32row];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        [enc4 setComputePipelineState:impl_->pso_gate_f2b_1row];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, params.m_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 256u) {
        [enc4 setComputePipelineState:impl_->pso_gate_f2b_16row];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc4 setComputePipelineState:impl_->pso_gate_f2b_32row];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1u;
}

bool MhcGateMultiSeqDispatcher::encode_counting_sort_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8CountingSortParams&   params,
    uint64_t                      flat_expert_ids_i32_addr,
    uint64_t                      flat_weights_fp32_addr,
    uint64_t                      expert_counts_u32_addr,
    uint64_t                      expert_offsets_u32_addr,
    uint64_t                      expert_cursors_u32_addr,
    uint64_t                      sorted_order_i32_addr,
    uint64_t                      inverse_order_i32_addr,
    uint64_t                      sorted_expert_ids_i32_addr,
    uint64_t                      sorted_tok_ids_i32_addr,
    uint64_t                      sorted_weights_fp32_addr,
    uint64_t                      tile_descs_buf_addr,
    uint64_t                      tile_count_u32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.num_routes == 0u) return false;
    (void)expert_cursors_u32_addr;

    if (params.num_experts == kNumExperts && params.num_routes <= 65536u) {
        [arg_table setAddress:flat_expert_ids_i32_addr atIndex:0];
        [arg_table setAddress:expert_counts_u32_addr   atIndex:1];
        [arg_table setAddress:tile_count_u32_addr      atIndex:2];
        [arg_table setAddress:params_gpu_addr          atIndex:3];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:impl_->pso_csort_hist32u16];
        [enc4 dispatchThreadgroups:MTLSizeMake(32, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];

        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:flat_expert_ids_i32_addr   atIndex:0];
        [arg_table setAddress:flat_weights_fp32_addr     atIndex:1];
        [arg_table setAddress:expert_counts_u32_addr     atIndex:2];
        [arg_table setAddress:expert_offsets_u32_addr    atIndex:3];
        [arg_table setAddress:sorted_order_i32_addr      atIndex:4];
        [arg_table setAddress:inverse_order_i32_addr     atIndex:5];
        [arg_table setAddress:sorted_expert_ids_i32_addr atIndex:6];
        [arg_table setAddress:sorted_tok_ids_i32_addr    atIndex:7];
        [arg_table setAddress:sorted_weights_fp32_addr   atIndex:8];
        [arg_table setAddress:tile_descs_buf_addr        atIndex:9];
        [arg_table setAddress:tile_count_u32_addr        atIndex:10];
        [arg_table setAddress:params_gpu_addr            atIndex:11];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:impl_->pso_csort_scnscat32u16];
        [enc4 dispatchThreadgroups:MTLSizeMake(32, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        return true;
    }

    // General path for arbitrary num_experts (e.g. unit test models with E=8/16 or >65536 routes)
    [arg_table setAddress:expert_counts_u32_addr atIndex:0];
    [arg_table setAddress:tile_count_u32_addr    atIndex:1];
    [arg_table setAddress:params_gpu_addr        atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_csort_zero];
    [enc4 dispatchThreadgroups:MTLSizeMake((params.num_experts + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:flat_expert_ids_i32_addr atIndex:0];
    [arg_table setAddress:expert_counts_u32_addr   atIndex:1];
    [arg_table setAddress:params_gpu_addr          atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_csort_hist];
    const uint32_t hist_tgs = std::clamp((params.num_routes + 1023u) / 1024u, 1u, 64u);
    [enc4 dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:expert_counts_u32_addr  atIndex:0];
    [arg_table setAddress:expert_offsets_u32_addr atIndex:1];
    [arg_table setAddress:expert_cursors_u32_addr atIndex:2];
    [arg_table setAddress:tile_descs_buf_addr     atIndex:3];
    [arg_table setAddress:tile_count_u32_addr     atIndex:4];
    [arg_table setAddress:params_gpu_addr         atIndex:5];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_csort_scan];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:flat_expert_ids_i32_addr   atIndex:0];
    [arg_table setAddress:flat_weights_fp32_addr     atIndex:1];
    [arg_table setAddress:expert_cursors_u32_addr    atIndex:2];
    [arg_table setAddress:sorted_order_i32_addr      atIndex:3];
    [arg_table setAddress:inverse_order_i32_addr     atIndex:4];
    [arg_table setAddress:sorted_expert_ids_i32_addr atIndex:5];
    [arg_table setAddress:sorted_tok_ids_i32_addr    atIndex:6];
    [arg_table setAddress:sorted_weights_fp32_addr   atIndex:7];
    [arg_table setAddress:params_gpu_addr            atIndex:8];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_csort_scatter];
    [enc4 dispatchThreadgroups:MTLSizeMake((params.num_routes + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_post_only_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_or_b,
    bool                          skip_final_post,
    uint64_t                      h_io_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table) return false;
    if (skip_final_post || m_or_b == 0u) return true;
    [arg_table setAddress:h_io_addr       atIndex:0];
    [arg_table setAddress:sub_in_addr     atIndex:1];
    [arg_table setAddress:post_in_addr    atIndex:2];
    [arg_table setAddress:comb_in_addr    atIndex:3];
    [arg_table setAddress:params_gpu_addr atIndex:4];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_post_only];
    const uint32_t total_vec4 = (m_or_b * kDim) >> 2;
    [enc4 dispatchThreadgroups:MTLSizeMake((total_vec4 + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_compressor_r2_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8MultiSeqCompParams&   params,
    uint32_t                      num_seqs,
    uint64_t                      kv_in_fp32_addr,
    uint64_t                      gate_in_fp32_addr,
    uint64_t                      meta_buf_addr,
    uint64_t                      partial_kv_fp32_addr,
    uint64_t                      partial_gate_fp32_addr,
    uint64_t                      comp_kv_out_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || num_seqs == 0u || params.head_dim == 0u) return false;
    [arg_table setAddress:kv_in_fp32_addr        atIndex:0];
    [arg_table setAddress:gate_in_fp32_addr      atIndex:1];
    [arg_table setAddress:meta_buf_addr          atIndex:2];
    [arg_table setAddress:partial_kv_fp32_addr   atIndex:3];
    [arg_table setAddress:partial_gate_fp32_addr atIndex:4];
    [arg_table setAddress:comp_kv_out_fp32_addr  atIndex:5];
    [arg_table setAddress:params_gpu_addr        atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_ms_comp_r2];
    const uint32_t tg_x = std::min(params.head_dim, 128u);
    [enc4 dispatchThreadgroups:MTLSizeMake((params.head_dim + tg_x - 1u) / tg_x, num_seqs, 1)
         threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_ngram_hash_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8MultiSeqNgramParams&  params,
    uint32_t                      total_tokens,
    uint64_t                      tok_ids_i32_addr,
    uint64_t                      img_mask_u8_addr,
    uint64_t                      meta_buf_addr,
    uint64_t                      engram_hist_i64_addr,
    uint64_t                      token_map_u32_addr,
    uint64_t                      head_mults_u64_addr,
    uint64_t                      head_mods_u32_addr,
    uint64_t                      head_offs_u32_addr,
    uint64_t                      out_hashes_u32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || total_tokens == 0u) return false;
    [arg_table setAddress:tok_ids_i32_addr atIndex:0];
    [arg_table setAddress:(img_mask_u8_addr ? img_mask_u8_addr : tok_ids_i32_addr) atIndex:1];
    [arg_table setAddress:meta_buf_addr        atIndex:2];
    [arg_table setAddress:engram_hist_i64_addr atIndex:3];
    [arg_table setAddress:token_map_u32_addr   atIndex:4];
    [arg_table setAddress:head_mults_u64_addr  atIndex:5];
    [arg_table setAddress:head_mods_u32_addr   atIndex:6];
    [arg_table setAddress:head_offs_u32_addr   atIndex:7];
    [arg_table setAddress:out_hashes_u32_addr  atIndex:8];
    [arg_table setAddress:params_gpu_addr      atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_ms_ngram];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, total_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(params.n_heads_total, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_update_engram_hist_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      num_seqs,
    uint64_t                      tok_ids_i32_addr,
    uint64_t                      img_mask_u8_addr,
    uint64_t                      meta_buf_addr,
    uint64_t                      token_map_u32_addr,
    uint64_t                      engram_hist_i64_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || num_seqs == 0u) return false;
    [arg_table setAddress:tok_ids_i32_addr atIndex:0];
    [arg_table setAddress:(img_mask_u8_addr ? img_mask_u8_addr : tok_ids_i32_addr) atIndex:1];
    [arg_table setAddress:meta_buf_addr        atIndex:2];
    [arg_table setAddress:token_map_u32_addr   atIndex:3];
    [arg_table setAddress:engram_hist_i64_addr atIndex:4];
    [arg_table setAddress:params_gpu_addr      atIndex:5];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_ms_hist_upd];
    const uint32_t tg = std::min(num_seqs, 64u);
    [enc4 dispatchThreadgroups:MTLSizeMake((num_seqs + tg - 1u) / tg, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_ngram_hash(
    id<MTLComputeCommandEncoder> enc,
    const P8MultiSeqNgramParams& params,
    uint32_t                     total_tokens,
    id<MTLBuffer>                tok_ids_i32,
    id<MTLBuffer>                img_mask_u8,
    id<MTLBuffer>                meta_buf,
    id<MTLBuffer>                engram_hist_i64,
    id<MTLBuffer>                token_map_u32,
    id<MTLBuffer>                head_mults_u64,
    id<MTLBuffer>                head_mods_u32,
    id<MTLBuffer>                head_offs_u32,
    id<MTLBuffer>                out_hashes_u32) const
{
    if (!initialized_ || !enc || total_tokens == 0u) return false;
    [enc setComputePipelineState:impl_->pso_ms_ngram];
    [enc setBuffer:tok_ids_i32     offset:0 atIndex:0];
    [enc setBuffer:(img_mask_u8 ? img_mask_u8 : tok_ids_i32) offset:0 atIndex:1];
    [enc setBuffer:meta_buf        offset:0 atIndex:2];
    [enc setBuffer:engram_hist_i64 offset:0 atIndex:3];
    [enc setBuffer:token_map_u32   offset:0 atIndex:4];
    [enc setBuffer:head_mults_u64  offset:0 atIndex:5];
    [enc setBuffer:head_mods_u32   offset:0 atIndex:6];
    [enc setBuffer:head_offs_u32   offset:0 atIndex:7];
    [enc setBuffer:out_hashes_u32  offset:0 atIndex:8];
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    [enc dispatchThreads:MTLSizeMake(params.n_heads_total, total_tokens, 1)
   threadsPerThreadgroup:MTLSizeMake(params.n_heads_total, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_update_engram_hist(
    id<MTLComputeCommandEncoder> enc,
    const P8MultiSeqNgramParams& params,
    uint32_t                     num_seqs,
    id<MTLBuffer>                tok_ids_i32,
    id<MTLBuffer>                img_mask_u8,
    id<MTLBuffer>                meta_buf,
    id<MTLBuffer>                token_map_u32,
    id<MTLBuffer>                engram_hist_i64) const
{
    if (!initialized_ || !enc || num_seqs == 0u) return false;
    [enc setComputePipelineState:impl_->pso_ms_hist_upd];
    [enc setBuffer:tok_ids_i32     offset:0 atIndex:0];
    [enc setBuffer:(img_mask_u8 ? img_mask_u8 : tok_ids_i32) offset:0 atIndex:1];
    [enc setBuffer:meta_buf        offset:0 atIndex:2];
    [enc setBuffer:token_map_u32   offset:0 atIndex:3];
    [enc setBuffer:engram_hist_i64 offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(num_seqs, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(std::min(num_seqs, 64u), 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_compressor_r2(
    id<MTLComputeCommandEncoder> enc,
    const P8MultiSeqCompParams&  params,
    uint32_t                     num_seqs,
    id<MTLBuffer>                kv_in_fp32,
    id<MTLBuffer>                gate_in_fp32,
    id<MTLBuffer>                meta_buf,
    id<MTLBuffer>                partial_kv_fp32,
    id<MTLBuffer>                partial_gate_fp32,
    id<MTLBuffer>                comp_kv_out_fp32) const
{
    if (!initialized_ || !enc || num_seqs == 0u) return false;
    [enc setComputePipelineState:impl_->pso_ms_comp_r2];
    [enc setBuffer:kv_in_fp32        offset:0 atIndex:0];
    [enc setBuffer:gate_in_fp32      offset:0 atIndex:1];
    [enc setBuffer:meta_buf          offset:0 atIndex:2];
    [enc setBuffer:partial_kv_fp32   offset:0 atIndex:3];
    [enc setBuffer:partial_gate_fp32 offset:0 atIndex:4];
    [enc setBuffer:comp_kv_out_fp32  offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreads:MTLSizeMake(params.head_dim, num_seqs, 1)
   threadsPerThreadgroup:MTLSizeMake(std::min(params.head_dim, 128u), 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_swa128_winring(
    id<MTLComputeCommandEncoder> enc,
    const P8MultiSeqSwaParams&   params,
    uint32_t                     total_tokens,
    id<MTLBuffer>                q_bf16,
    id<MTLBuffer>                kv_bf16,
    id<MTLBuffer>                meta_buf,
    id<MTLBuffer>                o_bf16,
    id<MTLBuffer>                win_ring_bf16) const
{
    if (!initialized_ || !enc || total_tokens == 0u) return false;
    // Pass 1: SWA-128 attention (READ-ONLY on win_ring -> supports prior-chunk reads with zero hazard!)
    if (swa_wheel_b_ && impl_->pso_ms_swa128_b) {
        [enc setComputePipelineState:impl_->pso_ms_swa128_b];
        [enc setBuffer:q_bf16        offset:0 atIndex:0];
        [enc setBuffer:kv_bf16       offset:0 atIndex:1];
        [enc setBuffer:meta_buf      offset:0 atIndex:2];
        [enc setBuffer:o_bf16        offset:0 atIndex:3];
        [enc setBuffer:win_ring_bf16 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_heads, total_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc setComputePipelineState:impl_->pso_ms_swa128];
        [enc setBuffer:q_bf16        offset:0 atIndex:0];
        [enc setBuffer:kv_bf16       offset:0 atIndex:1];
        [enc setBuffer:meta_buf      offset:0 atIndex:2];
        [enc setBuffer:o_bf16        offset:0 atIndex:3];
        [enc setBuffer:win_ring_bf16 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(params.n_heads, total_tokens, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min(params.n_heads, 64u), 1, 1)];
    }

    // Pass 2: Race-guarded circular win_ring write (runs strictly AFTER Pass 1!)
    [enc setComputePipelineState:impl_->pso_ms_write_ring];
    [enc setBuffer:kv_bf16       offset:0 atIndex:0];
    [enc setBuffer:meta_buf      offset:0 atIndex:1];
    [enc setBuffer:win_ring_bf16 offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(total_tokens, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(std::min(total_tokens, 256u), 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_multiseq_emit_last_tokens(
    id<MTLComputeCommandEncoder> enc,
    uint32_t                     num_seqs,
    uint32_t                     dim,
    id<MTLBuffer>                h_in_bf16,
    id<MTLBuffer>                meta_buf,
    id<MTLBuffer>                h_out_bf16,
    id<MTLBuffer>                out_seq_map_u32) const
{
    if (!initialized_ || !enc || num_seqs == 0u || dim == 0u) return false;
    [enc setComputePipelineState:impl_->pso_ms_emit_last];
    [enc setBuffer:h_in_bf16       offset:0 atIndex:0];
    [enc setBuffer:meta_buf        offset:0 atIndex:1];
    [enc setBuffer:h_out_bf16      offset:0 atIndex:2];
    [enc setBuffer:out_seq_map_u32 offset:0 atIndex:3];
    [enc setBytes:&dim length:sizeof(dim) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(dim, num_seqs, 1)
   threadsPerThreadgroup:MTLSizeMake(std::min(dim, 256u), 1, 1)];
    return true;
}

// ----------------------------------------------------------------------------
// Restored UP1-P09 / UP2-P1,P2,P5,P10 / UP3-P8,P9 fast-path encoders
// ----------------------------------------------------------------------------

bool MhcGateMultiSeqDispatcher::encode_mhc_fused_oz3(
    id<MTLComputeCommandEncoder> enc,
    const MhcRegime&             regime,
    uint32_t                     m_or_b,
    id<MTLBuffer>                h_old,
    id<MTLBuffer>                sub_in,
    id<MTLBuffer>                post_in,
    id<MTLBuffer>                comb_in,
    id<MTLBuffer>                pre_in,
    id<MTLBuffer>                fn_oz3,
    id<MTLBuffer>                norm_w,
    id<MTLBuffer>                scale_w,
    id<MTLBuffer>                base_w,
    id<MTLBuffer>                h_new,
    id<MTLBuffer>                pre_bf16,
    id<MTLBuffer>                partial_buf,
    id<MTLBuffer>                pre_out,
    id<MTLBuffer>                post_out,
    id<MTLBuffer>                comb_out,
    id<MTLBuffer>                x_out,
    id<MTLBuffer>                xq_out,
    float                        norm_eps,
    float                        hc_eps) const
{
    if (!initialized_ || !enc || m_or_b == 0u) return false;
    P8MhcParams P{};
    P.m_rows         = m_or_b;
    P.d_dim          = kDim;
    P.n_tiles        = regime.n_tiles;
    P.sinkhorn_iters = kHcSinkhornIters;
    P.norm_eps       = norm_eps;
    P.hc_eps         = hc_eps;
    P.flags          = (regime.post ? 1u : 0u) | (regime.need_x ? 2u : 0u) | 4u
                     | (regime.skip_final_post ? 8u : 0u);

    id<MTLBuffer> h_dst = (h_new != nil) ? h_new : h_old;
    if (regime.use_decode_k1_b1) {
        const uint32_t rm_dec = select_mhc_rm_dec(m_or_b);
        auto it = impl_->pso_k1_dec_oz3.find({regime.post, int(rm_dec), true});
        if (it == impl_->pso_k1_dec_oz3.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:h_old       offset:0 atIndex:0];
        [enc setBuffer:sub_in      offset:0 atIndex:1];
        [enc setBuffer:post_in     offset:0 atIndex:2];
        [enc setBuffer:comb_in     offset:0 atIndex:3];
        [enc setBuffer:pre_in      offset:0 atIndex:4];
        [enc setBuffer:fn_oz3      offset:0 atIndex:5];
        [enc setBuffer:h_dst       offset:0 atIndex:6];
        [enc setBuffer:pre_bf16    offset:0 atIndex:7];
        [enc setBuffer:partial_buf offset:0 atIndex:8];
        [enc setBytes:&P length:sizeof(P) atIndex:9];
        const uint32_t b_tgs = (m_or_b + rm_dec - 1u) / rm_dec;
        [enc dispatchThreadgroups:MTLSizeMake(b_tgs, regime.n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        auto it = impl_->pso_k1_nax_oz3.find({regime.post, int(regime.bd), int(regime.rm_step), true});
        if (it == impl_->pso_k1_nax_oz3.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:h_old       offset:0 atIndex:0];
        [enc setBuffer:sub_in      offset:0 atIndex:1];
        [enc setBuffer:post_in     offset:0 atIndex:2];
        [enc setBuffer:comb_in     offset:0 atIndex:3];
        [enc setBuffer:pre_in      offset:0 atIndex:4];
        [enc setBuffer:fn_oz3      offset:0 atIndex:5];
        [enc setBuffer:h_dst       offset:0 atIndex:6];
        [enc setBuffer:pre_bf16    offset:0 atIndex:7];
        [enc setBuffer:partial_buf offset:0 atIndex:8];
        [enc setBytes:&P length:sizeof(P) atIndex:9];
        const uint32_t m_tgs = (m_or_b + regime.rm_step - 1u) / regime.rm_step;
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, regime.n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (regime.use_splitd_k2) {
        auto it = impl_->pso_k2_dec.find({int(regime.decode_splits), regime.need_x, true});
        if (it == impl_->pso_k2_dec.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:partial_buf offset:0 atIndex:0];
        [enc setBuffer:pre_bf16    offset:0 atIndex:1];
        [enc setBuffer:norm_w      offset:0 atIndex:2];
        [enc setBuffer:scale_w     offset:0 atIndex:3];
        [enc setBuffer:base_w      offset:0 atIndex:4];
        [enc setBuffer:pre_out     offset:0 atIndex:5];
        [enc setBuffer:post_out    offset:0 atIndex:6];
        [enc setBuffer:comb_out    offset:0 atIndex:7];
        [enc setBuffer:x_out       offset:0 atIndex:8];
        [enc setBuffer:xq_out      offset:0 atIndex:9];
        [enc setBytes:&P length:sizeof(P) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(regime.decode_splits, m_or_b, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        auto it = impl_->pso_k2_pref.find({int(regime.bd), regime.need_x, true});
        if (it == impl_->pso_k2_pref.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:partial_buf offset:0 atIndex:0];
        [enc setBuffer:pre_bf16    offset:0 atIndex:1];
        [enc setBuffer:norm_w      offset:0 atIndex:2];
        [enc setBuffer:scale_w     offset:0 atIndex:3];
        [enc setBuffer:base_w      offset:0 atIndex:4];
        [enc setBuffer:pre_out     offset:0 atIndex:5];
        [enc setBuffer:post_out    offset:0 atIndex:6];
        [enc setBuffer:comb_out    offset:0 atIndex:7];
        [enc setBuffer:x_out       offset:0 atIndex:8];
        [enc setBuffer:xq_out      offset:0 atIndex:9];
        [enc setBytes:&P length:sizeof(P) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(m_or_b, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_fp32_oz3(
    id<MTLComputeCommandEncoder> enc,
    const P8GateParams&          params,
    id<MTLBuffer>                x_bf16,
    id<MTLBuffer>                w_oz3,
    id<MTLBuffer>                gate_bias_fp32,
    id<MTLBuffer>                gate_bias_vl_fp32,
    id<MTLBuffer>                image_mask_u8,
    id<MTLBuffer>                logits_scratch_fp32,
    id<MTLBuffer>                out_topk_idx_i32,
    id<MTLBuffer>                out_topk_weights_fp32) const
{
    if (!initialized_ || !enc || params.m_rows == 0u) return false;
    if (params.m_rows == 1u) {
        [enc setComputePipelineState:impl_->pso_gate_dec_b1_oz3];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:w_oz3               offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        const uint32_t rm_gate = select_gate_rm_dec(params.m_rows);
        auto it = impl_->pso_gate_dec_oz3_rm.find(int(rm_gate));
        if (it == impl_->pso_gate_dec_oz3_rm.end()) return false;
        [enc setComputePipelineState:it->second];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:w_oz3               offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + rm_gate - 1u) / rm_gate, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 64u) {
        [enc setComputePipelineState:impl_->pso_gate_nax_m16_oz3];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:w_oz3               offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:impl_->pso_gate_nax_oz3];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:w_oz3               offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:impl_->pso_gate_topk];
    [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:0];
    [enc setBuffer:gate_bias_fp32      offset:0 atIndex:1];
    [enc setBuffer:(gate_bias_vl_fp32 ? gate_bias_vl_fp32 : gate_bias_fp32) offset:0 atIndex:2];
    [enc setBuffer:(image_mask_u8 ? image_mask_u8 : gate_bias_fp32)         offset:0 atIndex:3];
    [enc setBuffer:out_topk_idx_i32      offset:0 atIndex:4];
    [enc setBuffer:out_topk_weights_fp32 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(params.m_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_fused_oz3_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint32_t                      m_or_b,
    uint64_t                      h_old_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      fn_oz3_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      h_new_addr,
    uint64_t                      pre_bf16_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_or_b == 0u) return false;
    [arg_table setAddress:h_old_addr       atIndex:0];
    [arg_table setAddress:sub_in_addr      atIndex:1];
    [arg_table setAddress:post_in_addr     atIndex:2];
    [arg_table setAddress:comb_in_addr     atIndex:3];
    [arg_table setAddress:pre_in_addr      atIndex:4];
    [arg_table setAddress:fn_oz3_addr      atIndex:5];
    [arg_table setAddress:h_new_addr       atIndex:6];
    [arg_table setAddress:pre_bf16_addr    atIndex:7];
    [arg_table setAddress:partial_buf_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr  atIndex:9];
    [enc4 setArgumentTable:arg_table];

    if (regime.use_decode_k1_b1) {
        const uint32_t rm_dec = select_mhc_rm_dec(m_or_b);
        auto it = impl_->pso_k1_dec_oz3.find({regime.post, int(rm_dec), true});
        if (it == impl_->pso_k1_dec_oz3.end()) return false;
        [enc4 setComputePipelineState:it->second];
        const uint32_t b_tgs = (m_or_b + rm_dec - 1u) / rm_dec;
        [enc4 dispatchThreadgroups:MTLSizeMake(b_tgs, regime.n_tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        auto it = impl_->pso_k1_nax_oz3.find({regime.post, int(regime.bd), int(regime.rm_step), true});
        if (it == impl_->pso_k1_nax_oz3.end()) return false;
        [enc4 setComputePipelineState:it->second];
        const uint32_t m_tgs = (m_or_b + regime.rm_step - 1u) / regime.rm_step;
        [enc4 dispatchThreadgroups:MTLSizeMake(m_tgs, regime.n_tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:partial_buf_addr atIndex:0];
    [arg_table setAddress:pre_bf16_addr    atIndex:1];
    [arg_table setAddress:norm_w_addr      atIndex:2];
    [arg_table setAddress:scale_w_addr     atIndex:3];
    [arg_table setAddress:base_w_addr      atIndex:4];
    [arg_table setAddress:pre_out_addr     atIndex:5];
    [arg_table setAddress:post_out_addr    atIndex:6];
    [arg_table setAddress:comb_out_addr    atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [enc4 setArgumentTable:arg_table];

    if (regime.use_splitd_k2) {
        auto it = impl_->pso_k2_dec.find({int(regime.decode_splits), regime.need_x, true});
        if (it == impl_->pso_k2_dec.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake(regime.decode_splits, m_or_b, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        auto it = impl_->pso_k2_pref.find({int(regime.bd), regime.need_x, true});
        if (it == impl_->pso_k2_pref.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake(m_or_b, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_stage_a_oz3_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      w_oz3_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u) return false;
    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:w_oz3_addr               atIndex:1];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:2];
    [arg_table setAddress:params_gpu_addr          atIndex:3];
    [enc4 setArgumentTable:arg_table];

    if (params.m_rows == 1u) {
        [enc4 setComputePipelineState:impl_->pso_gate_dec_b1_oz3];
        [enc4 dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        const uint32_t rm_gate = select_gate_rm_dec(params.m_rows);
        auto it = impl_->pso_gate_dec_oz3_rm.find(int(rm_gate));
        if (it == impl_->pso_gate_dec_oz3_rm.end()) return false;
        [enc4 setComputePipelineState:it->second];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + rm_gate - 1u) / rm_gate, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 64u) {
        [enc4 setComputePipelineState:impl_->pso_gate_nax_m16_oz3];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc4 setComputePipelineState:impl_->pso_gate_nax_oz3];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_fp32_oz3_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      w_oz3_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!encode_gate_stage_a_oz3_mtl4(
            enc4, arg_table, params, x_bf16_addr, w_oz3_addr,
            logits_scratch_fp32_addr, params_gpu_addr)) {
        return false;
    }
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
    return encode_gate_stage_b_mtl4(
        enc4, arg_table, params, logits_scratch_fp32_addr,
        gate_bias_fp32_addr, gate_bias_vl_fp32_addr, image_mask_u8_addr,
        out_topk_idx_i32_addr, out_topk_weights_fp32_addr, params_gpu_addr);
}

bool MhcGateMultiSeqDispatcher::encode_gate_bf16(
    id<MTLComputeCommandEncoder> enc,
    const P8GateParams&          params,
    id<MTLBuffer>                x_bf16,
    id<MTLBuffer>                gate_weight_bf16,
    id<MTLBuffer>                gate_bias_fp32,
    id<MTLBuffer>                gate_bias_vl_fp32,
    id<MTLBuffer>                image_mask_u8,
    id<MTLBuffer>                logits_scratch_fp32,
    id<MTLBuffer>                out_topk_idx_i32,
    id<MTLBuffer>                out_topk_weights_fp32) const
{
    if (!initialized_ || !enc || params.m_rows == 0u) return false;
    if (params.m_rows == 1u) {
        [enc setComputePipelineState:impl_->pso_gate_dec_b1_bf16];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_bf16    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 4u) {
        [enc setComputePipelineState:impl_->pso_gate_bf16_rm4];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_bf16    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 16u) {
        [enc setComputePipelineState:impl_->pso_gate_bf16_rm8];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_bf16    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        [enc setComputePipelineState:impl_->pso_gate_bf16_nax_bm16];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_bf16    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:impl_->pso_gate_bf16_nax];
        [enc setBuffer:x_bf16              offset:0 atIndex:0];
        [enc setBuffer:gate_weight_bf16    offset:0 atIndex:1];
        [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:impl_->pso_gate_topk];
    [enc setBuffer:logits_scratch_fp32 offset:0 atIndex:0];
    [enc setBuffer:gate_bias_fp32      offset:0 atIndex:1];
    [enc setBuffer:(gate_bias_vl_fp32 ? gate_bias_vl_fp32 : gate_bias_fp32) offset:0 atIndex:2];
    [enc setBuffer:(image_mask_u8 ? image_mask_u8 : gate_bias_fp32)         offset:0 atIndex:3];
    [enc setBuffer:out_topk_idx_i32      offset:0 atIndex:4];
    [enc setBuffer:out_topk_weights_fp32 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(params.m_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_bf16_stage_a_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_bf16_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u) return false;
    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:gate_weight_bf16_addr    atIndex:1];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:2];
    [arg_table setAddress:params_gpu_addr          atIndex:3];
    [enc4 setArgumentTable:arg_table];

    if (params.m_rows == 1u) {
        [enc4 setComputePipelineState:impl_->pso_gate_dec_b1_bf16];
        [enc4 dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 4u) {
        [enc4 setComputePipelineState:impl_->pso_gate_bf16_rm4];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + 3u) / 4u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 16u) {
        [enc4 setComputePipelineState:impl_->pso_gate_bf16_rm8];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + 7u) / 8u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (params.m_rows <= 32u) {
        [enc4 setComputePipelineState:impl_->pso_gate_bf16_nax_bm16];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 15u) / 16u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc4 setComputePipelineState:impl_->pso_gate_bf16_nax];
        [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 31u) / 32u, (params.m_rows + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_bf16_e128_stage_a_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_bf16_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows == 0u) return false;
    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:gate_weight_bf16_addr    atIndex:1];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:2];
    [arg_table setAddress:params_gpu_addr          atIndex:3];
    [enc4 setArgumentTable:arg_table];

    const GateE128Regime reg = select_e128_gate_regime(params.m_rows, params.n_experts);
    switch (reg) {
        case GateE128Regime::kDecode:
            [enc4 setComputePipelineState:impl_->pso_gate_dec_bf16];
            [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, params.m_rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        case GateE128Regime::kBf16Sk1Bm16Bn4:
            [enc4 setComputePipelineState:impl_->pso_gate_bf16_bn4];
            [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 3u) / 4u, (params.m_rows + 15u) / 16u, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        case GateE128Regime::kBf16Sk1Bm16Bn8:
            [enc4 setComputePipelineState:impl_->pso_gate_bf16_bn8];
            [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 7u) / 8u, (params.m_rows + 15u) / 16u, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        case GateE128Regime::kBf16Sk1Bm16Bn16:
            [enc4 setComputePipelineState:impl_->pso_gate_bf16_bn16];
            [enc4 dispatchThreadgroups:MTLSizeMake((params.n_experts + 15u) / 16u, (params.m_rows + 15u) / 16u, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
    }
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_ab_bf16_fused_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_bf16_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      done_cnt_layer_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || params.m_rows != 1u || done_cnt_layer_addr == 0ULL) {
        return false;
    }
    [arg_table setAddress:x_bf16_addr              atIndex:0];
    [arg_table setAddress:gate_weight_bf16_addr    atIndex:1];
    [arg_table setAddress:logits_scratch_fp32_addr atIndex:2];
    [arg_table setAddress:done_cnt_layer_addr      atIndex:3];
    [arg_table setAddress:gate_bias_fp32_addr      atIndex:4];
    [arg_table setAddress:(gate_bias_vl_fp32_addr ? gate_bias_vl_fp32_addr : gate_bias_fp32_addr) atIndex:5];
    [arg_table setAddress:(image_mask_u8_addr ? image_mask_u8_addr : gate_bias_fp32_addr)         atIndex:6];
    [arg_table setAddress:out_topk_idx_i32_addr      atIndex:7];
    [arg_table setAddress:out_topk_weights_fp32_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr            atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_gate_ab_bf16_fused];
    [enc4 dispatchThreadgroups:MTLSizeMake(params.n_experts, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_gate_bf16_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_bf16_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!encode_gate_bf16_stage_a_mtl4(
            enc4, arg_table, params, x_bf16_addr, gate_weight_bf16_addr,
            logits_scratch_fp32_addr, params_gpu_addr)) {
        return false;
    }
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
    return encode_gate_stage_b_mtl4(
        enc4, arg_table, params, logits_scratch_fp32_addr,
        gate_bias_fp32_addr, gate_bias_vl_fp32_addr, image_mask_u8_addr,
        out_topk_idx_i32_addr, out_topk_weights_fp32_addr, params_gpu_addr);
}

bool MhcGateMultiSeqDispatcher::encode_gate_bf16_e128_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const P8GateParams&           params,
    uint64_t                      x_bf16_addr,
    uint64_t                      gate_weight_bf16_addr,
    uint64_t                      gate_bias_fp32_addr,
    uint64_t                      gate_bias_vl_fp32_addr,
    uint64_t                      image_mask_u8_addr,
    uint64_t                      logits_scratch_fp32_addr,
    uint64_t                      out_topk_idx_i32_addr,
    uint64_t                      out_topk_weights_fp32_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!encode_gate_bf16_e128_stage_a_mtl4(
            enc4, arg_table, params, x_bf16_addr, gate_weight_bf16_addr,
            logits_scratch_fp32_addr, params_gpu_addr)) {
        return false;
    }
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
    return encode_gate_stage_b_mtl4(
        enc4, arg_table, params, logits_scratch_fp32_addr,
        gate_bias_fp32_addr, gate_bias_vl_fp32_addr, image_mask_u8_addr,
        out_topk_idx_i32_addr, out_topk_weights_fp32_addr, params_gpu_addr);
}

bool MhcGateMultiSeqDispatcher::encode_gateb_direct_m16_1sg_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint64_t                      p3_dispatch_args_gpu_addr,
    uint64_t                      fused_gateb_args_gpu_addr,
    bool                          is_mtp) const
{
    if (!initialized_ || !enc4 || !arg_table || p3_dispatch_args_gpu_addr == 0ull || fused_gateb_args_gpu_addr == 0ull) {
        return false;
    }
    id<MTLComputePipelineState> pso = is_mtp
        ? impl_->pso_gateb_direct_m16_1sg_mtp
        : impl_->pso_gateb_direct_m16_1sg_target;
    if (!pso) return false;
    [arg_table setAddress:p3_dispatch_args_gpu_addr atIndex:0];
    [arg_table setAddress:fused_gateb_args_gpu_addr atIndex:1];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:pso];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_b1_norm_1tg_1024_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint64_t                      h_old_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      h_new_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr,
    bool                          capture_active,
    uint64_t                      capture_args_addr) const
{
    if (!initialized_ || !enc4 || !arg_table) return false;
    auto it = impl_->pso_b1_norm_1tg_1024.find({regime.post, regime.need_x});
    if (it == impl_->pso_b1_norm_1tg_1024.end()) return false;
    const uint64_t cap_addr = (capture_active && capture_args_addr != 0ULL)
        ? capture_args_addr
        : impl_->zero_capture_buf.gpuAddress;
    [arg_table setAddress:h_old_addr       atIndex:0];
    [arg_table setAddress:sub_in_addr      atIndex:1];
    [arg_table setAddress:post_in_addr     atIndex:2];
    [arg_table setAddress:comb_in_addr     atIndex:3];
    [arg_table setAddress:pre_in_addr      atIndex:4];
    [arg_table setAddress:norm_w_addr      atIndex:5];
    [arg_table setAddress:h_new_addr       atIndex:6];
    [arg_table setAddress:partial_buf_addr atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [arg_table setAddress:cap_addr         atIndex:11];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:it->second];
    [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_1pass_a2_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    bool                          use_a2b_160tg,
    bool                          post,
    bool                          need_x,
    bool                          do_quant,
    uint64_t                      args_gpu_addr,
    uint64_t                      bar_buf_addr,
    bool                          capture_active,
    uint64_t                      capture_args_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || args_gpu_addr == 0ULL || bar_buf_addr == 0ULL) return false;
    auto it = impl_->pso_1pass_a2.find({use_a2b_160tg, post, need_x, do_quant});
    if (it == impl_->pso_1pass_a2.end()) return false;
    const uint64_t cap_addr = (capture_active && capture_args_addr != 0ULL)
        ? capture_args_addr
        : impl_->zero_capture_buf.gpuAddress;
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [arg_table setAddress:cap_addr      atIndex:1];
    [arg_table setAddress:bar_buf_addr  atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:it->second];
    const uint32_t n_tgs = use_a2b_160tg ? 160u : 80u;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_d4p3_norm_only_batched_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint32_t                      m_rows,
    uint64_t                      h_old_addr,
    uint64_t                      sub_in_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      h_new_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr,
    bool                          capture_active,
    uint64_t                      capture_args_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || m_rows > 256u) return false;
    auto it = impl_->pso_d4p3_norm.find({regime.post, regime.need_x, true});
    if (it == impl_->pso_d4p3_norm.end()) return false;
    const uint64_t cap_addr = (capture_active && capture_args_addr != 0ULL)
        ? capture_args_addr
        : impl_->zero_capture_buf.gpuAddress;
    [arg_table setAddress:h_old_addr       atIndex:0];
    [arg_table setAddress:sub_in_addr      atIndex:1];
    [arg_table setAddress:post_in_addr     atIndex:2];
    [arg_table setAddress:comb_in_addr     atIndex:3];
    [arg_table setAddress:pre_in_addr      atIndex:4];
    [arg_table setAddress:norm_w_addr      atIndex:5];
    [arg_table setAddress:h_new_addr       atIndex:6];
    [arg_table setAddress:partial_buf_addr atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [arg_table setAddress:cap_addr         atIndex:11];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:it->second];
    [enc4 dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_d4p3_fn_gemm_batched_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_rows,
    uint64_t                      h_in_addr,
    uint64_t                      fn_w_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || m_rows > 256u) return false;
    [arg_table setAddress:h_in_addr        atIndex:0];
    [arg_table setAddress:fn_w_addr        atIndex:1];
    [arg_table setAddress:partial_buf_addr atIndex:2];
    [arg_table setAddress:params_gpu_addr  atIndex:3];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_d4p3_fn];
    [enc4 dispatchThreadgroups:MTLSizeMake(96u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_d4p3_sinkhorn_batched_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_rows,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || m_rows > 256u) return false;
    [arg_table setAddress:scale_w_addr     atIndex:0];
    [arg_table setAddress:base_w_addr      atIndex:1];
    [arg_table setAddress:partial_buf_addr atIndex:2];
    [arg_table setAddress:pre_out_addr     atIndex:3];
    [arg_table setAddress:post_out_addr    atIndex:4];
    [arg_table setAddress:comb_out_addr    atIndex:5];
    [arg_table setAddress:params_gpu_addr  atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_d4p3_sinkhorn];
    [enc4 dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_k2_prefill_g64bf16_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    const MhcRegime&              regime,
    uint32_t                      m_rows,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_bf16_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      x_i8_out_addr,
    uint64_t                      x_sc_out_addr,
    uint64_t                      params_gpu_addr,
    uint32_t                      params_flags) const
{
    if (!initialized_ || !enc4 || !arg_table || regime.use_splitd_k2) return false;
    if (m_rows == 0u || x_i8_out_addr == 0ull || x_sc_out_addr == 0ull ||
        params_gpu_addr == 0ull || (params_flags & kMhcFlagK2Int8G64Bf16) == 0u) {
        return false;
    }
    auto it = impl_->pso_k2_pref_g64bf16.find({int(regime.bd), regime.need_x, true});
    if (it == impl_->pso_k2_pref_g64bf16.end()) return false;
    [arg_table setAddress:partial_buf_addr atIndex:0];
    [arg_table setAddress:pre_bf16_addr    atIndex:1];
    [arg_table setAddress:norm_w_addr      atIndex:2];
    [arg_table setAddress:scale_w_addr     atIndex:3];
    [arg_table setAddress:base_w_addr      atIndex:4];
    [arg_table setAddress:pre_out_addr     atIndex:5];
    [arg_table setAddress:post_out_addr    atIndex:6];
    [arg_table setAddress:comb_out_addr    atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [arg_table setAddress:x_i8_out_addr    atIndex:11];
    [arg_table setAddress:x_sc_out_addr    atIndex:12];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:it->second];
    [enc4 dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_pa1_slim_20bin_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_rows,
    uint64_t                      woa_out_addr,
    uint64_t                      wob_w_addr,
    uint64_t                      wob_s2d_addr,
    uint64_t                      h_old_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      fn_w_addr,
    uint64_t                      h_new_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || !impl_->pso_pa1_slim_20bin) return false;
    [arg_table setAddress:woa_out_addr     atIndex:0];
    [arg_table setAddress:wob_w_addr       atIndex:1];
    [arg_table setAddress:wob_s2d_addr     atIndex:2];
    [arg_table setAddress:h_old_addr       atIndex:3];
    [arg_table setAddress:post_in_addr     atIndex:4];
    [arg_table setAddress:comb_in_addr     atIndex:5];
    [arg_table setAddress:pre_in_addr      atIndex:6];
    [arg_table setAddress:fn_w_addr        atIndex:7];
    [arg_table setAddress:h_new_addr       atIndex:8];
    [arg_table setAddress:pre_out_addr     atIndex:9];
    [arg_table setAddress:partial_buf_addr atIndex:10];
    [arg_table setAddress:params_gpu_addr  atIndex:11];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_pa1_slim_20bin];
    [enc4 dispatchThreadgroups:MTLSizeMake((m_rows + 63u) / 64u, 20u, 1u)
         threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_pa1_slim_80bin_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_rows,
    uint64_t                      woa_out_addr,
    uint64_t                      wob_w_addr,
    uint64_t                      wob_s2d_addr,
    uint64_t                      h_old_addr,
    uint64_t                      post_in_addr,
    uint64_t                      comb_in_addr,
    uint64_t                      pre_in_addr,
    uint64_t                      fn_w_addr,
    uint64_t                      h_new_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      partial_buf_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || !impl_->pso_pa1_slim_80bin) return false;
    [arg_table setAddress:woa_out_addr     atIndex:0];
    [arg_table setAddress:wob_w_addr       atIndex:1];
    [arg_table setAddress:wob_s2d_addr     atIndex:2];
    [arg_table setAddress:h_old_addr       atIndex:3];
    [arg_table setAddress:post_in_addr     atIndex:4];
    [arg_table setAddress:comb_in_addr     atIndex:5];
    [arg_table setAddress:pre_in_addr      atIndex:6];
    [arg_table setAddress:fn_w_addr        atIndex:7];
    [arg_table setAddress:h_new_addr       atIndex:8];
    [arg_table setAddress:pre_out_addr     atIndex:9];
    [arg_table setAddress:partial_buf_addr atIndex:10];
    [arg_table setAddress:params_gpu_addr  atIndex:11];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_pa1_slim_80bin];
    [enc4 dispatchThreadgroups:MTLSizeMake((m_rows + 63u) / 64u, 80u, 1u)
         threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    return true;
}

bool MhcGateMultiSeqDispatcher::encode_mhc_k2_prefill_nbins_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable>         arg_table,
    uint32_t                      m_rows,
    uint64_t                      partial_buf_addr,
    uint64_t                      pre_bf16_addr,
    uint64_t                      norm_w_addr,
    uint64_t                      scale_w_addr,
    uint64_t                      base_w_addr,
    uint64_t                      pre_out_addr,
    uint64_t                      post_out_addr,
    uint64_t                      comb_out_addr,
    uint64_t                      x_out_addr,
    uint64_t                      xq_out_addr,
    uint64_t                      params_gpu_addr) const
{
    if (!initialized_ || !enc4 || !arg_table || m_rows == 0u || !impl_->pso_k2_pref_nbins) return false;
    [arg_table setAddress:partial_buf_addr atIndex:0];
    [arg_table setAddress:pre_bf16_addr    atIndex:1];
    [arg_table setAddress:norm_w_addr      atIndex:2];
    [arg_table setAddress:scale_w_addr     atIndex:3];
    [arg_table setAddress:base_w_addr      atIndex:4];
    [arg_table setAddress:pre_out_addr     atIndex:5];
    [arg_table setAddress:post_out_addr    atIndex:6];
    [arg_table setAddress:comb_out_addr    atIndex:7];
    [arg_table setAddress:x_out_addr       atIndex:8];
    [arg_table setAddress:xq_out_addr      atIndex:9];
    [arg_table setAddress:params_gpu_addr  atIndex:10];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:impl_->pso_k2_pref_nbins];
    [enc4 dispatchThreadgroups:MTLSizeMake(m_rows, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    return true;
}

} // namespace v41::p8

// ============================================================================
// C-ABI LIVE SILICON VERIFICATION ENTRY POINTS
// ============================================================================

extern "C" int v41_p8_compile_verify_live(const char* shader_path, uint32_t* out_pso_count, char* err_buf, size_t err_buf_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "MTLCreateSystemDefaultDevice() returned nil");
            return 1;
        }
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "%s", err.c_str());
            return 2;
        }
        if (out_pso_count) *out_pso_count = disp.compiled_pso_count();
        return 0;
    }
}

extern "C" int v41_p8_run_multiseq_parity_live(
    const char* shader_path,
    uint64_t*   out_ngram_mm,
    uint64_t*   out_hist_mm,
    double*     out_comp_err,
    double*     out_pkv_err,
    double*     out_pg_err,
    uint64_t*   out_swa_mm,
    uint64_t*   out_ring_mm,
    uint64_t*   out_emit_mm)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            std::fprintf(stderr, "P8 init error: %s\n", err.c_str());
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // 16 heterogeneous odd & even sequences with odd start_pos, >128 length (tests win_ring race guard!),
        // image_mask resets, and mixed emit_logit_mask!
        const std::vector<uint32_t> seq_lens = {5, 6, 17, 37, 63, 64, 127, 129, 255, 257, 33, 41, 13, 2, 1, 99};
        const std::vector<int32_t>  starts   = {0, 0,  5,  0,  1, 12,   0,  13,   0,   7,  0,  3,  0, 1, 0,  9};
        const uint32_t S = static_cast<uint32_t>(seq_lens.size());
        std::vector<uint16_t> slots(S);
        std::vector<uint8_t> emit_mask(S);
        uint32_t M_tot = 0u;
        for (uint32_t s = 0u; s < S; ++s) {
            slots[s] = static_cast<uint16_t>(s * 3u + 1u);
            emit_mask[s] = static_cast<uint8_t>((s % 3u) != 1u ? 1u : 0u);
            M_tot += seq_lens[s];
        }

        MultiSeqMeta packed_meta{};
        if (!v41::p8::build_multiseq_meta(
                packed_meta, seq_lens.data(), starts.data(), slots.data(), emit_mask.data(),
                S, kDefaultPrefillChunk, false, true)) {
            return 3;
        }

        std::mt19937 rng(2026);
        std::vector<int32_t> h_toks(M_tot);
        std::vector<uint8_t> h_imask(M_tot, 0u);
        for (uint32_t s = 0u; s < S; ++s) {
            const uint32_t off = packed_meta.seq_offset[s];
            for (uint32_t t = 0u; t < seq_lens[s]; ++t) {
                h_toks[off + t] = static_cast<int32_t>(rng() % 100000u);
                if (t == 3u && (s % 4u == 2u)) h_imask[off + t] = 1u;
            }
        }
        std::vector<uint32_t> h_tmap(kVocabSize);
        for (size_t i = 0; i < h_tmap.size(); ++i) h_tmap[i] = static_cast<uint32_t>((i * 2654435761u) % 65536u);
        // Canonical shared mults[4] (matching engram.py) with bit 63 set on mult[1] to exercise signed floor-mod!
        std::vector<uint64_t> h_mults(4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            h_mults[d] = (static_cast<uint64_t>(rng()) << 32) | static_cast<uint64_t>(rng()) | 1ULL;
        }
        h_mults[1] |= (1ULL << 63);
        std::vector<uint32_t> h_mods(kEngramTotalHeads), h_offs(kEngramTotalHeads);
        uint32_t roff = 0u;
        for (uint32_t h = 0u; h < kEngramTotalHeads; ++h) {
            h_mods[h] = 100003u + h * 16u;
            h_offs[h] = roff;
            roff += h_mods[h];
        }
        std::vector<int64_t> h_ehist(kMaxBatch * 3u);
        for (auto& v : h_ehist) v = static_cast<int64_t>(rng() % 65536u);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<float> h_kv_f32(size_t(M_tot) * kHeadDim), h_g_f32(size_t(M_tot) * kHeadDim);
        std::vector<float> h_pkv_init(kMaxBatch * kHeadDim), h_pg_init(kMaxBatch * kHeadDim);
        for (auto& v : h_kv_f32)   v = fdist(rng);
        for (auto& v : h_g_f32)    v = fdist(rng);
        for (auto& v : h_pkv_init) v = fdist(rng);
        for (auto& v : h_pg_init)  v = fdist(rng);

        constexpr uint32_t kTestHeads = 8u;
        constexpr uint32_t kTestHd    = 64u;
        std::vector<uint16_t> h_Q_bf(size_t(M_tot) * kTestHeads * kTestHd);
        std::vector<uint16_t> h_KV_bf(size_t(M_tot) * kTestHd);
        std::vector<uint16_t> h_H_bf(size_t(M_tot) * kTestHd);
        std::vector<uint16_t> h_ring_init(size_t(kMaxBatch) * kWinSize * kTestHd);
        for (auto& v : h_Q_bf)      v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);
        for (auto& v : h_KV_bf)     v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);
        for (auto& v : h_H_bf)      v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);
        for (auto& v : h_ring_init) v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);

        auto make_buf = [&](const void* data, size_t len) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(len, 16) options:MTLResourceStorageModeShared];
            if (data && len > 0) std::memcpy(b.contents, data, len);
            else std::memset(b.contents, 0, b.length);
            return b;
        };

        constexpr uint32_t kMaxComp = 256u;
        auto run_pass = [&](const MultiSeqMeta& meta,
                            const std::vector<int32_t>& toks,
                            const std::vector<uint8_t>& imask,
                            const std::vector<float>& kv_in,
                            const std::vector<float>& g_in,
                            const std::vector<uint16_t>& Q_bf,
                            const std::vector<uint16_t>& KV_bf,
                            const std::vector<uint16_t>& H_bf,
                            std::vector<uint32_t>& out_hash,
                            std::vector<int64_t>& out_hist,
                            std::vector<float>& out_comp,
                            std::vector<float>& out_pkv,
                            std::vector<float>& out_pg,
                            std::vector<uint16_t>& out_swa,
                            std::vector<uint16_t>& out_ring,
                            std::vector<uint16_t>& out_emit,
                            std::vector<uint32_t>& emit_map) {
            const uint32_t M = meta.total_tokens;
            const uint32_t NS = meta.num_seqs;
            emit_map.assign(NS, 0xFFFFFFFFu);
            uint32_t n_emit = 0u;
            for (uint32_t s = 0u; s < NS; ++s) {
                if (meta.emit_logit_mask[s] != 0u) emit_map[s] = n_emit++;
            }

            id<MTLBuffer> bMeta  = make_buf(&meta, sizeof(MultiSeqMeta));
            id<MTLBuffer> bTok   = make_buf(toks.data(), toks.size() * 4);
            id<MTLBuffer> bIm    = make_buf(imask.data(), imask.size());
            id<MTLBuffer> bHist  = make_buf(h_ehist.data(), h_ehist.size() * 8);
            id<MTLBuffer> bTmap  = make_buf(h_tmap.data(), h_tmap.size() * 4);
            id<MTLBuffer> bMult  = make_buf(h_mults.data(), h_mults.size() * 8);
            id<MTLBuffer> bMod   = make_buf(h_mods.data(), h_mods.size() * 4);
            id<MTLBuffer> bOff   = make_buf(h_offs.data(), h_offs.size() * 4);
            id<MTLBuffer> bHOut  = make_buf(nullptr, size_t(M) * kEngramTotalHeads * 4);
            id<MTLBuffer> bKvIn  = make_buf(kv_in.data(), kv_in.size() * 4);
            id<MTLBuffer> bGIn   = make_buf(g_in.data(), g_in.size() * 4);
            id<MTLBuffer> bPkv   = make_buf(h_pkv_init.data(), h_pkv_init.size() * 4);
            id<MTLBuffer> bPg    = make_buf(h_pg_init.data(), h_pg_init.size() * 4);
            id<MTLBuffer> bCOut  = make_buf(nullptr, size_t(kMaxBatch) * kMaxComp * kHeadDim * 4);
            id<MTLBuffer> bQ     = make_buf(Q_bf.data(), Q_bf.size() * 2);
            id<MTLBuffer> bKV    = make_buf(KV_bf.data(), KV_bf.size() * 2);
            id<MTLBuffer> bO     = make_buf(nullptr, Q_bf.size() * 2);
            id<MTLBuffer> bRing  = make_buf(h_ring_init.data(), h_ring_init.size() * 2);
            id<MTLBuffer> bHIn   = make_buf(H_bf.data(), H_bf.size() * 2);
            id<MTLBuffer> bHEmit = make_buf(nullptr, size_t(std::max(1u, n_emit)) * kTestHd * 2);
            id<MTLBuffer> bEMap  = make_buf(emit_map.data(), emit_map.size() * 4);

            P8MultiSeqNgramParams np{2u, kVocabSize, kEngramTotalHeads, 1u, 0u, 0u, 0u, 0u};
            P8MultiSeqCompParams  cp{kHeadDim, kMaxComp, 0u, 2u};
            P8MultiSeqSwaParams   sp{kTestHeads, kTestHd, kWinSize, 1.0f / std::sqrt(float(kTestHd)), 0u, 0u, {0u}, 0u};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_multiseq_ngram_hash(enc, np, M, bTok, bIm, bMeta, bHist, bTmap, bMult, bMod, bOff, bHOut);
            disp.encode_multiseq_update_engram_hist(enc, np, NS, bTok, bIm, bMeta, bTmap, bHist);
            disp.encode_multiseq_compressor_r2(enc, cp, NS, bKvIn, bGIn, bMeta, bPkv, bPg, bCOut);
            disp.encode_multiseq_swa128_winring(enc, sp, M, bQ, bKV, bMeta, bO, bRing);
            disp.encode_multiseq_emit_last_tokens(enc, NS, kTestHd, bHIn, bMeta, bHEmit, bEMap);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            out_hash.assign((uint32_t*)bHOut.contents, (uint32_t*)bHOut.contents + size_t(M) * kEngramTotalHeads);
            out_hist.assign((int64_t*)bHist.contents, (int64_t*)bHist.contents + kMaxBatch * 3u);
            out_comp.assign((float*)bCOut.contents, (float*)bCOut.contents + size_t(kMaxBatch) * kMaxComp * kHeadDim);
            out_pkv.assign((float*)bPkv.contents, (float*)bPkv.contents + kMaxBatch * kHeadDim);
            out_pg.assign((float*)bPg.contents, (float*)bPg.contents + kMaxBatch * kHeadDim);
            out_swa.assign((uint16_t*)bO.contents, (uint16_t*)bO.contents + Q_bf.size());
            out_ring.assign((uint16_t*)bRing.contents, (uint16_t*)bRing.contents + size_t(kMaxBatch) * kWinSize * kTestHd);
            out_emit.assign((uint16_t*)bHEmit.contents, (uint16_t*)bHEmit.contents + size_t(n_emit) * kTestHd);
        };

        std::vector<uint32_t> p_hash, p_emap;
        std::vector<int64_t>  p_hist;
        std::vector<float>    p_comp, p_pkv, p_pg;
        std::vector<uint16_t> p_swa, p_ring, p_emit;
        run_pass(packed_meta, h_toks, h_imask, h_kv_f32, h_g_f32, h_Q_bf, h_KV_bf, h_H_bf,
                 p_hash, p_hist, p_comp, p_pkv, p_pg, p_swa, p_ring, p_emit, p_emap);

        uint64_t ngram_mm = 0, hist_mm = 0, swa_mm = 0, ring_mm = 0, emit_mm = 0;
        double comp_err = 0.0, pkv_err = 0.0, pg_err = 0.0;

        for (uint32_t s = 0u; s < S; ++s) {
            const uint32_t off  = packed_meta.seq_offset[s];
            const uint32_t len  = packed_meta.seq_len[s];
            const uint32_t slot = packed_meta.slot_id[s];
            MultiSeqMeta solo_meta{};
            const uint16_t s_slot = static_cast<uint16_t>(slot);
            const uint8_t  s_emit = packed_meta.emit_logit_mask[s];
            v41::p8::build_multiseq_meta(solo_meta, &len, &starts[s], &s_slot, &s_emit, 1u, kDefaultPrefillChunk, false, true);

            std::vector<int32_t>  stoks(h_toks.begin() + off, h_toks.begin() + off + len);
            std::vector<uint8_t>  sim(h_imask.begin() + off, h_imask.begin() + off + len);
            std::vector<float>    skv(h_kv_f32.begin() + size_t(off) * kHeadDim, h_kv_f32.begin() + size_t(off + len) * kHeadDim);
            std::vector<float>    sg(h_g_f32.begin() + size_t(off) * kHeadDim, h_g_f32.begin() + size_t(off + len) * kHeadDim);
            std::vector<uint16_t> sQ(h_Q_bf.begin() + size_t(off) * kTestHeads * kTestHd, h_Q_bf.begin() + size_t(off + len) * kTestHeads * kTestHd);
            std::vector<uint16_t> sKV(h_KV_bf.begin() + size_t(off) * kTestHd, h_KV_bf.begin() + size_t(off + len) * kTestHd);
            std::vector<uint16_t> sH(h_H_bf.begin() + size_t(off) * kTestHd, h_H_bf.begin() + size_t(off + len) * kTestHd);

            std::vector<uint32_t> sh, semap;
            std::vector<int64_t>  shist;
            std::vector<float>    sc, spkv, spg;
            std::vector<uint16_t> sswa, sring, semit;
            run_pass(solo_meta, stoks, sim, skv, sg, sQ, sKV, sH,
                     sh, shist, sc, spkv, spg, sswa, sring, semit, semap);

            for (size_t i = 0; i < size_t(len) * kEngramTotalHeads; ++i) {
                if (p_hash[size_t(off) * kEngramTotalHeads + i] != sh[i]) ngram_mm++;
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (p_hist[slot * 3u + k] != shist[slot * 3u + k]) hist_mm++;
            }
            for (size_t i = 0; i < size_t(len) * kTestHeads * kTestHd; ++i) {
                if (p_swa[size_t(off) * kTestHeads * kTestHd + i] != sswa[i]) swa_mm++;
            }
            const uint32_t r_start = static_cast<uint32_t>(starts[s]) >> 1;
            const uint32_t r_end   = static_cast<uint32_t>(starts[s] + static_cast<int32_t>(len)) >> 1;
            for (uint32_t r = r_start; r < r_end; ++r) {
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    const size_t idx = (size_t(slot) * kMaxComp + r) * kHeadDim + d;
                    comp_err = std::max(comp_err, std::fabs(double(p_comp[idx]) - double(sc[idx])));
                }
            }
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                const size_t idx = size_t(slot) * kHeadDim + d;
                pkv_err = std::max(pkv_err, std::fabs(double(p_pkv[idx]) - double(spkv[idx])));
                pg_err  = std::max(pg_err,  std::fabs(double(p_pg[idx])  - double(spg[idx])));
            }
            for (size_t j = 0; j < size_t(kWinSize) * kTestHd; ++j) {
                const size_t idx = size_t(slot) * kWinSize * kTestHd + j;
                if (p_ring[idx] != sring[idx]) ring_mm++;
            }
            if (s_emit != 0u) {
                const uint32_t p_out_r = p_emap[s];
                for (uint32_t d = 0u; d < kTestHd; ++d) {
                    if (p_emit[size_t(p_out_r) * kTestHd + d] != semit[d]) emit_mm++;
                }
            }
        }

        if (out_ngram_mm) *out_ngram_mm = ngram_mm;
        if (out_hist_mm)  *out_hist_mm  = hist_mm;
        if (out_comp_err) *out_comp_err = comp_err;
        if (out_pkv_err)  *out_pkv_err  = pkv_err;
        if (out_pg_err)   *out_pg_err   = pg_err;
        if (out_swa_mm)   *out_swa_mm   = swa_mm;
        if (out_ring_mm)  *out_ring_mm  = ring_mm;
        if (out_emit_mm)  *out_emit_mm  = emit_mm;
        return 0;
    }
}

extern "C" int v41_p8_run_gate_csort_live(
    const char* shader_path,
    uint32_t    m_rows,
    uint32_t*   out_top6_mismatches,
    double*     out_weight_max_err,
    uint32_t*   out_csort_mismatches,
    double*     out_csort_median_us,
    double*     out_gate_median_ms)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            std::fprintf(stderr, "P8 init error: %s\n", err.c_str());
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        std::mt19937 rng(42);
        std::normal_distribution<float> ndist(0.0f, 0.25f);
        std::vector<uint16_t> h_x(size_t(m_rows) * kDim);
        std::vector<float>    h_w(size_t(kNumExperts) * kDim);
        std::vector<float>    h_b(kNumExperts), h_bvl(kNumExperts);
        std::vector<uint8_t>  h_im(m_rows, 0u);
        for (auto& v : h_x)   v = v41::p8::float_to_bf16_bits(ndist(rng));
        for (auto& v : h_w)   v = ndist(rng) * 0.05f;
        for (auto& v : h_b)   v = ndist(rng) * 0.1f;
        for (auto& v : h_bvl) v = ndist(rng) * 0.1f;
        for (uint32_t i = 0u; i < m_rows; i += 17u) h_im[i] = 1u;

        auto make_buf = [&](const void* data, size_t len) {
            const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(len, 16) options:opts];
            if (data && len > 0) std::memcpy(b.contents, data, len);
            else std::memset(b.contents, 0, b.length);
            return b;
        };

        id<MTLBuffer> bX     = make_buf(h_x.data(), h_x.size() * 2);
        id<MTLBuffer> bW     = make_buf(h_w.data(), h_w.size() * 4);
        id<MTLBuffer> bB     = make_buf(h_b.data(), h_b.size() * 4);
        id<MTLBuffer> bBVL   = make_buf(h_bvl.data(), h_bvl.size() * 4);
        id<MTLBuffer> bIM    = make_buf(h_im.data(), h_im.size());
        id<MTLBuffer> bLog   = make_buf(nullptr, size_t(m_rows) * kNumExperts * 4);
        id<MTLBuffer> bIdx   = make_buf(nullptr, size_t(m_rows) * kTopK * 4);
        id<MTLBuffer> bOutW  = make_buf(nullptr, size_t(m_rows) * kTopK * 4);

        const uint32_t num_routes = m_rows * kTopK;
        const uint32_t max_tiles = num_routes + kNumExperts;
        id<MTLBuffer> bCounts  = make_buf(nullptr, 32u * kNumExperts * 4u);
        id<MTLBuffer> bOffsets = make_buf(nullptr, (kNumExperts + 1u) * 4);
        id<MTLBuffer> bCursors = make_buf(nullptr, kNumExperts * 4);
        id<MTLBuffer> bSOrd    = make_buf(nullptr, size_t(num_routes) * 4);
        id<MTLBuffer> bIOrd    = make_buf(nullptr, size_t(num_routes) * 4);
        id<MTLBuffer> bSExp    = make_buf(nullptr, size_t(num_routes) * 4);
        id<MTLBuffer> bSTok    = make_buf(nullptr, size_t(num_routes) * 4);
        id<MTLBuffer> bSW      = make_buf(nullptr, size_t(num_routes) * 4);
        id<MTLBuffer> bTiles   = make_buf(nullptr, size_t(max_tiles) * sizeof(TileDesc));
        id<MTLBuffer> bTCount  = make_buf(nullptr, 16);

        P8GateParams gp{};
        gp.m_rows         = m_rows;
        gp.d_dim          = kDim;
        gp.n_experts      = kNumExperts;
        gp.topk           = kTopK;
        gp.score_func     = kGateScoreSigmoid;
        gp.norm_topk_prob = 1u;
        gp.has_vl_bias    = 1u;
        gp.gate_temp      = 1.0f;
        gp.route_scale    = 2.5f;
        gp.norm_eps       = 1e-20f;

        P8CountingSortParams cp{num_routes, kNumExperts, kTopK, max_tiles};

        // Run Gate + Counting Sort once for correctness
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_gate_fp32(enc, gp, bX, bW, bB, bBVL, bIM, bLog, bIdx, bOutW, /*gate_weight_is_bf16=*/false);
            disp.encode_counting_sort(enc, cp, bIdx, bOutW, bCounts, bOffsets, bCursors,
                                      bSOrd, bIOrd, bSExp, bSTok, bSW, bTiles, bTCount);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Exact FP64 multi-threaded reference check across all m_rows (16 threads -> <1 s!)
        const int32_t* gpu_idx = (const int32_t*)bIdx.contents;
        const float*   gpu_w   = (const float*)bOutW.contents;
        const float*   gpu_log = (const float*)bLog.contents;
        constexpr uint32_t kNumThreads = 16u;
        std::vector<uint32_t> thr_mm(kNumThreads, 0u);
        std::vector<double>   thr_werr(kNumThreads, 0.0);
        std::vector<double>   thr_lerr(kNumThreads, 0.0);
        std::vector<std::thread> workers;
        for (uint32_t t = 0u; t < kNumThreads; ++t) {
            const uint32_t r_beg = (m_rows * t) / kNumThreads;
            const uint32_t r_end = (m_rows * (t + 1u)) / kNumThreads;
            workers.emplace_back([&, t, r_beg, r_end]() {
                std::vector<float> scores(kNumExperts), keys(kNumExperts);
                std::vector<uint32_t> order_ref(kNumExperts);
                uint32_t local_mm = 0u;
                double local_werr = 0.0, local_lerr = 0.0;
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    const uint16_t* xr = h_x.data() + size_t(r) * kDim;
                    for (uint32_t e = 0u; e < kNumExperts; ++e) {
                        const float* we = h_w.data() + size_t(e) * kDim;
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < kDim; ++k) {
                            acc += double(v41::p8::bf16_bits_to_float(xr[k])) * double(we[k]);
                        }
                        const float ref_logit = float(acc);
                        local_lerr = std::max(local_lerr, std::fabs(double(gpu_log[size_t(r) * kNumExperts + e]) - double(ref_logit)));
                        const float raw = ref_logit / gp.gate_temp;
                        const float sc = 1.0f / (1.0f + std::exp(-raw));
                        scores[e] = sc;
                        keys[e] = sc + (h_im[r] ? h_bvl[e] : h_b[e]);
                        order_ref[e] = e;
                    }
                    std::partial_sort(order_ref.begin(), order_ref.begin() + kTopK, order_ref.end(),
                        [&](uint32_t a, uint32_t b) {
                            if (keys[a] != keys[b]) return keys[a] > keys[b];
                            return a < b;
                        });
                    double wsum = 0.0;
                    for (uint32_t k = 0u; k < kTopK; ++k) wsum += scores[order_ref[k]];
                    bool set_diff = false;
                    for (uint32_t k = 0u; k < kTopK; ++k) {
                        const int32_t ge = gpu_idx[r * kTopK + k];
                        bool found = false;
                        for (uint32_t j = 0u; j < kTopK; ++j) {
                            if (ge == int32_t(order_ref[j])) {
                                found = true;
                                const double rw = double(scores[order_ref[j]]) / (wsum + 1e-20) * double(gp.route_scale);
                                local_werr = std::max(local_werr, std::fabs(double(gpu_w[r * kTopK + k]) - rw));
                                break;
                            }
                        }
                        if (!found) set_diff = true;
                    }
                    if (set_diff) local_mm++;
                }
                thr_mm[t] = local_mm;
                thr_werr[t] = local_werr;
                thr_lerr[t] = local_lerr;
            });
        }
        for (auto& w : workers) w.join();
        uint32_t top6_mm = 0u;
        double w_max_err = 0.0, log_max_err = 0.0;
        for (uint32_t t = 0u; t < kNumThreads; ++t) {
            top6_mm += thr_mm[t];
            w_max_err = std::max(w_max_err, thr_werr[t]);
            log_max_err = std::max(log_max_err, thr_lerr[t]);
        }
        std::fprintf(stderr, "Gate FP32 max_logit_err=%.3e top6_mm=%u/%u w_max_err=%.3e\n",
                     log_max_err, top6_mm, m_rows, w_max_err);

        // Verify Counting Sort invariants
        const uint32_t* offs = (const uint32_t*)bOffsets.contents;
        const int32_t*  sord = (const int32_t*)bSOrd.contents;
        const int32_t*  iord = (const int32_t*)bIOrd.contents;
        const int32_t*  sexp = (const int32_t*)bSExp.contents;
        const int32_t*  stok = (const int32_t*)bSTok.contents;
        const float*    sw   = (const float*)bSW.contents;
        uint32_t csort_mm = 0u;
        if (offs[kNumExperts] != num_routes) csort_mm++;
        for (uint32_t i = 0u; i < num_routes; ++i) {
            const int32_t orig = sord[i];
            if (orig < 0 || uint32_t(orig) >= num_routes) { csort_mm++; continue; }
            if (iord[orig] != int32_t(i)) csort_mm++;
            if (sexp[i] != gpu_idx[orig]) csort_mm++;
            if (stok[i] != int32_t(orig / int32_t(kTopK))) csort_mm++;
            if (sw[i] != gpu_w[orig]) csort_mm++;
            if (i > 0u && sexp[i] < sexp[i - 1u]) csort_mm++;
        }
        // Verify TileDesc coverage sums exactly to num_routes and no reg8 mode exists
        const uint32_t n_tiles = ((const uint32_t*)bTCount.contents)[0];
        const TileDesc* tds = (const TileDesc*)bTiles.contents;
        uint32_t tile_rows_sum = 0u;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            tile_rows_sum += tds[t].rows;
            if (tds[t].bm_mode > 4u) csort_mm++;
        }
        if (tile_rows_sum != num_routes) csort_mm++;

        // Hot-clock warmup before timing Gate & Counting Sort (>= 100 ms GPU settle after 16-thread CPU parity)
        {
            const auto t_warm0 = std::chrono::steady_clock::now();
            for (int w = 0; w < 64; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < 10; ++r) {
                    disp.encode_gate_fp32(enc, gp, bX, bW, bB, bBVL, bIM, bLog, bIdx, bOutW, /*gate_weight_is_bf16=*/false);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm0).count();
                if (w >= 5 && elapsed_ms >= 100.0) break;
            }
        }

        // Benchmark Counting Sort (batched 40x inside 1 CB to measure pure GPU time without CB overhead!)
        auto bench_csort = [&]() {
            constexpr int kReps = 40;
            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < kReps; ++r) {
                    disp.encode_counting_sort(enc, cp, bIdx, bOutW, bCounts, bOffsets, bCursors,
                                              bSOrd, bIOrd, bSExp, bSTok, bSW, bTiles, bTCount);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<double> us;
            for (int it = 0; it < 7; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < kReps; ++r) {
                    disp.encode_counting_sort(enc, cp, bIdx, bOutW, bCounts, bOffsets, bCursors,
                                              bSOrd, bIOrd, bSExp, bSTok, bSW, bTiles, bTCount);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                us.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / double(kReps));
            }
            std::sort(us.begin(), us.end());
            return us[us.size() / 2];
        };

        auto bench_gate = [&]() {
            constexpr int kReps = 10;
            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < kReps; ++r) {
                    disp.encode_gate_fp32(enc, gp, bX, bW, bB, bBVL, bIM, bLog, bIdx, bOutW, /*gate_weight_is_bf16=*/false);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<double> ms;
            for (int it = 0; it < 5; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < kReps; ++r) {
                    disp.encode_gate_fp32(enc, gp, bX, bW, bB, bBVL, bIM, bLog, bIdx, bOutW, /*gate_weight_is_bf16=*/false);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3 / double(kReps));
            }
            std::sort(ms.begin(), ms.end());
            return ms[ms.size() / 2];
        };

        if (out_top6_mismatches)  *out_top6_mismatches  = top6_mm;
        if (out_weight_max_err)   *out_weight_max_err   = w_max_err;
        if (out_csort_mismatches) *out_csort_mismatches = csort_mm;
        if (out_csort_median_us)  *out_csort_median_us  = bench_csort();
        if (out_gate_median_ms)   *out_gate_median_ms   = bench_gate();
        return 0;
    }
}

extern "C" int v41_p8_run_mhc_live(
    const char* shader_path,
    uint32_t    m_rows,
    uint32_t*   out_neg0_ok,
    uint32_t*   out_h_exact,
    double*     out_pre_max_err,
    double*     out_post_max_err,
    double*     out_comb_max_err,
    double*     out_xq_exact_pct,
    double*     out_real_mix_80l_ms)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            std::fprintf(stderr, "P8 init error: %s\n", err.c_str());
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        auto make_buf = [&](const void* data, size_t len) {
            const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(len, 16) options:opts];
            if (data && len > 0) std::memcpy(b.contents, data, len);
            else std::memset(b.contents, 0, b.length);
            return b;
        };

        const auto reg_p1_x1 = v41::p8::select_mhc_regime(m_rows, true, 2u, true, true);
        const auto reg_p1_x0 = v41::p8::select_mhc_regime(m_rows, true, 3u, false, true);
        const auto reg_p0_x0 = v41::p8::select_mhc_regime(m_rows, true, 0u, false, true);
        const auto reg_p0_x1 = v41::p8::select_mhc_regime(m_rows, true, 14u, false, true);

        std::mt19937 rng(7);
        std::normal_distribution<float> ndist(0.0f, 0.5f);
        std::vector<uint16_t> h_old(size_t(m_rows) * 4u * kDim);
        std::vector<uint16_t> h_sub(size_t(m_rows) * kDim);
        std::vector<float>    h_post(size_t(m_rows) * 4u);
        std::vector<float>    h_comb(size_t(m_rows) * 16u);
        std::vector<float>    h_pre(size_t(m_rows) * 4u);
        std::vector<float>    h_fn(24u * 4u * kDim);
        std::vector<float>    h_scale = {0.1f, 0.1f, 0.1f};
        std::vector<float>    h_base(24u);
        std::vector<uint16_t> h_nw(kDim);
        for (auto& v : h_old)  v = v41::p8::float_to_bf16_bits(ndist(rng));
        for (auto& v : h_sub)  v = v41::p8::float_to_bf16_bits(ndist(rng));
        for (auto& v : h_post) v = std::fabs(ndist(rng));
        for (auto& v : h_comb) v = 0.25f;
        for (auto& v : h_pre)  v = 0.25f;
        for (auto& v : h_fn)   v = ndist(rng) * 0.04f;
        for (auto& v : h_base) v = ndist(rng) * 0.1f;
        for (auto& v : h_nw)   v = v41::p8::float_to_bf16_bits(1.0f + ndist(rng) * 0.1f);

        id<MTLBuffer> bH0    = make_buf(h_old.data(), h_old.size() * 2);
        id<MTLBuffer> bH1    = make_buf(nullptr, h_old.size() * 2);
        id<MTLBuffer> bSub   = make_buf(h_sub.data(), h_sub.size() * 2);
        id<MTLBuffer> bPost  = make_buf(h_post.data(), h_post.size() * 4);
        id<MTLBuffer> bComb  = make_buf(h_comb.data(), h_comb.size() * 4);
        id<MTLBuffer> bPre   = make_buf(h_pre.data(), h_pre.size() * 4);
        id<MTLBuffer> bFn    = make_buf(h_fn.data(), h_fn.size() * 4);
        id<MTLBuffer> bNW    = make_buf(h_nw.data(), h_nw.size() * 2);
        id<MTLBuffer> bSc    = make_buf(h_scale.data(), 12);
        id<MTLBuffer> bBase  = make_buf(h_base.data(), 96);
        const size_t part_tiles = std::max<size_t>(size_t(m_rows) * reg_p1_x1.n_tiles, size_t(64u) * 160u);
        const size_t cap_rows   = std::max<size_t>(m_rows, 64u);
        id<MTLBuffer> bPbf   = make_buf(nullptr, cap_rows * kDim * 2);
        id<MTLBuffer> bPart  = make_buf(nullptr, part_tiles * 26u * 4);
        id<MTLBuffer> bPreO  = make_buf(nullptr, cap_rows * 4u * 4);
        id<MTLBuffer> bPostO = make_buf(nullptr, cap_rows * 4u * 4);
        id<MTLBuffer> bCombO = make_buf(nullptr, cap_rows * 16u * 4);
        id<MTLBuffer> bXO    = make_buf(nullptr, cap_rows * kDim * 2);
        id<MTLBuffer> bXqO   = make_buf(nullptr, cap_rows * kDim * 2);

        // 1. Adversarial -0.0f (0x8000) check
        {
            const uint32_t M64 = std::min<uint32_t>(m_rows, 64u);
            std::vector<uint16_t> neg0_h(M64 * 4u * kDim, 0x8000u);
            std::vector<uint16_t> neg0_s(M64 * kDim, 0x8000u);
            id<MTLBuffer> bnH0 = make_buf(neg0_h.data(), neg0_h.size() * 2);
            id<MTLBuffer> bnS  = make_buf(neg0_s.data(), neg0_s.size() * 2);
            id<MTLBuffer> bnH1 = make_buf(neg0_h.data(), neg0_h.size() * 2);
            id<MTLBuffer> bnXq = make_buf(nullptr, neg0_s.size() * 2);
            const auto reg64 = v41::p8::select_mhc_regime(M64, true, 2u, true, true);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_mhc_fused(enc, reg64, M64, bnH0, bnS, bPost, bComb, bPre,
                                  bFn, bNW, bSc, bBase, bnH1, bPbf, bPart, bPreO, bPostO, bCombO, bXO, bnXq);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint16_t* xq_ptr = (const uint16_t*)bnXq.contents;
            bool clean = true;
            for (size_t i = 0; i < M64 * kDim; ++i) {
                if (xq_ptr[i] != 0x0000u) { clean = false; break; }
            }
            if (out_neg0_ok) *out_neg0_ok = clean ? 1u : 0u;
        }

        // 2. Single-step run & REAL element-by-element CPU FP64/FP32 reference comparison across ALL m_rows!
        //    Verifies EVERY element of h_new, pre_out, post_out, comb_out (20-iter Sinkhorn), and xq_out (MXFP8).
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            std::memcpy(bH1.contents, bH0.contents, bH0.length);
            disp.encode_mhc_fused(enc, reg_p1_x1, m_rows, bH1, bSub, bPost, bComb, bPre,
                                  bFn, bNW, bSc, bBase, bH1, bPbf, bPart, bPreO, bPostO, bCombO, bXO, bXqO);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint16_t* gpu_h1   = (const uint16_t*)bH1.contents;
            const float*    gpu_pre  = (const float*)bPreO.contents;
            const float*    gpu_post = (const float*)bPostO.contents;
            const float*    gpu_comb = (const float*)bCombO.contents;
            const uint16_t* gpu_xq   = (const uint16_t*)bXqO.contents;

            constexpr uint32_t kNumThreads = 16u;
            std::vector<uint64_t> thr_h_mm(kNumThreads, 0ull);
            std::vector<uint64_t> thr_xq_exact(kNumThreads, 0ull);
            std::vector<double>   thr_comb_err(kNumThreads, 0.0);
            std::vector<double>   thr_pre_err(kNumThreads, 0.0);
            std::vector<double>   thr_post_err(kNumThreads, 0.0);
            std::vector<std::thread> workers;

            for (uint32_t t = 0u; t < kNumThreads; ++t) {
                const uint32_t r_beg = (m_rows * t) / kNumThreads;
                const uint32_t r_end = (m_rows * (t + 1u)) / kNumThreads;
                workers.emplace_back([&, t, r_beg, r_end]() {
                    #pragma clang fp contract(off)
                    uint64_t local_h_mm = 0ull;
                    uint64_t local_xq_ex = 0ull;
                    double local_comb_err = 0.0;
                    double local_pre_err = 0.0;
                    double local_post_err = 0.0;

                    std::vector<float> hn_f(4u * kDim);
                    std::vector<float> pre_f(kDim);
                    std::vector<float> x_f(kDim);
                    uint16_t xq_ref_grp[32];

                    for (uint32_t r = r_beg; r < r_end; ++r) {
                        double h_sq = 0.0;
                        double p_sq = 0.0;
                        for (uint32_t d = 0u; d < kDim; ++d) {
                            const float res[4] = {
                                v41::p8::bf16_bits_to_float(h_old[(size_t(r) * 4u + 0u) * kDim + d]),
                                v41::p8::bf16_bits_to_float(h_old[(size_t(r) * 4u + 1u) * kDim + d]),
                                v41::p8::bf16_bits_to_float(h_old[(size_t(r) * 4u + 2u) * kDim + d]),
                                v41::p8::bf16_bits_to_float(h_old[(size_t(r) * 4u + 3u) * kDim + d]),
                            };
                            const float sv = v41::p8::bf16_bits_to_float(h_sub[size_t(r) * kDim + d]);
                            float f_s[4];
                            for (uint32_t s = 0u; s < 4u; ++s) {
                                float sm = 0.0f;
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    sm = std::fma(h_comb[r * 16u + k * 4u + s], res[k], sm);
                                }
                                const float prod = h_post[r * 4u + s] * sv;
                                const uint16_t ref_b = v41::p8::float_to_bf16_bits(prod + sm);
                                if (gpu_h1[(size_t(r) * 4u + s) * kDim + d] != ref_b) {
                                    local_h_mm++;
                                }
                                const float hv = v41::p8::bf16_bits_to_float(ref_b);
                                f_s[s] = hv;
                                hn_f[size_t(s) * kDim + d] = hv;
                                h_sq += double(hv) * double(hv);
                            }
                            const float pf = f_s[0] * h_pre[r * 4u + 0u]
                                           + f_s[1] * h_pre[r * 4u + 1u]
                                           + f_s[2] * h_pre[r * 4u + 2u]
                                           + f_s[3] * h_pre[r * 4u + 3u];
                            const uint16_t pb = v41::p8::float_to_bf16_bits(pf);
                            const float pbf = v41::p8::bf16_bits_to_float(pb);
                            pre_f[d] = pbf;
                            p_sq += double(pbf) * double(pbf);
                        }

                        // Exact FP64 fn projection + pre/post + 20-iter Sinkhorn comb_out reference
                        const double inv_h = 1.0 / std::sqrt(h_sq / double(4u * kDim) + 1e-20);
                        double proj[24];
                        for (uint32_t j = 0u; j < 24u; ++j) {
                            const float* fn_j = h_fn.data() + size_t(j) * 4u * kDim;
                            double acc = 0.0;
                            for (uint32_t idx = 0u; idx < 4u * kDim; ++idx) {
                                acc += double(hn_f[idx]) * double(fn_j[idx]);
                            }
                            proj[j] = acc * inv_h;
                        }
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const double z0 = proj[c] * double(h_scale[0]) + double(h_base[c]);
                            const double ref_pre = 1.0 / (1.0 + std::exp(-z0)) + 1e-6;
                            local_pre_err = std::max(local_pre_err, std::fabs(double(gpu_pre[r * 4u + c]) - ref_pre));
                            const double z1 = proj[4u + c] * double(h_scale[1]) + double(h_base[4u + c]);
                            const double ref_post = 2.0 / (1.0 + std::exp(-z1));
                            local_post_err = std::max(local_post_err, std::fabs(double(gpu_post[r * 4u + c]) - ref_post));
                        }
                        double mat[16];
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            double rmax = -1e300;
                            double lg[4];
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                lg[cc] = proj[8u + rr * 4u + cc] * double(h_scale[2]) + double(h_base[8u + rr * 4u + cc]);
                                rmax = std::max(rmax, lg[cc]);
                            }
                            double esum = 0.0;
                            double ev[4];
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                ev[cc] = std::exp(lg[cc] - rmax);
                                esum += ev[cc];
                            }
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                mat[rr * 4u + cc] = (ev[cc] / esum) + 1e-6;
                            }
                        }
                        for (uint32_t it = 0u; it < kHcSinkhornIters; ++it) {
                            if (it > 0u) {
                                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                                    double tot = 1e-6;
                                    for (uint32_t cc = 0u; cc < 4u; ++cc) tot += mat[rr * 4u + cc];
                                    for (uint32_t cc = 0u; cc < 4u; ++cc) mat[rr * 4u + cc] /= tot;
                                }
                            }
                            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                                double tot = 1e-6;
                                for (uint32_t rr = 0u; rr < 4u; ++rr) tot += mat[rr * 4u + cc];
                                for (uint32_t rr = 0u; rr < 4u; ++rr) mat[rr * 4u + cc] /= tot;
                            }
                        }
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            local_comb_err = std::max(local_comb_err, std::fabs(double(gpu_comb[r * 16u + j]) - mat[j]));
                        }

                        // Exact pre-norm + group-32 MXFP8 xq_out reference across ALL 5120 elements
                        const float inv_rms = static_cast<float>(1.0 / std::sqrt(p_sq / double(kDim) + 1e-20));
                        for (uint32_t d = 0u; d < kDim; ++d) {
                            const float xv = (pre_f[d] * inv_rms) * v41::p8::bf16_bits_to_float(h_nw[d]);
                            x_f[d] = v41::p8::bf16_bits_to_float(v41::p8::float_to_bf16_bits(xv));
                        }
                        const uint16_t* gpu_xq_row = gpu_xq + size_t(r) * kDim;
                        for (uint32_t g = 0u; g < kDim / 32u; ++g) {
                            v41::p8::cpu_quantize_group32_mxfp8(x_f.data() + g * 32u, xq_ref_grp);
                            for (uint32_t k = 0u; k < 32u; ++k) {
                                if (gpu_xq_row[g * 32u + k] == xq_ref_grp[k]) {
                                    local_xq_ex++;
                                }
                            }
                        }
                    }
                    thr_h_mm[t]     = local_h_mm;
                    thr_xq_exact[t] = local_xq_ex;
                    thr_comb_err[t] = local_comb_err;
                    thr_pre_err[t]  = local_pre_err;
                    thr_post_err[t] = local_post_err;
                });
            }
            for (auto& w : workers) w.join();

            uint64_t total_h_mm = 0ull, total_xq_ex = 0ull;
            double comb_max_err = 0.0, pre_max_err = 0.0, post_max_err = 0.0;
            for (uint32_t t = 0u; t < kNumThreads; ++t) {
                total_h_mm   += thr_h_mm[t];
                total_xq_ex  += thr_xq_exact[t];
                comb_max_err  = std::max(comb_max_err, thr_comb_err[t]);
                pre_max_err   = std::max(pre_max_err, thr_pre_err[t]);
                post_max_err  = std::max(post_max_err, thr_post_err[t]);
            }
            const double xq_exact_pct =
                100.0 * double(total_xq_ex) / double(size_t(m_rows) * size_t(kDim));
            std::fprintf(stderr,
                         "mHC M=%u REAL full-grid parity: h_mm=%llu pre_err=%.3e post_err=%.3e comb_err=%.3e xq_exact=%.6f%%\n",
                         m_rows, (unsigned long long)total_h_mm, pre_max_err, post_max_err, comb_max_err, xq_exact_pct);
            if (out_h_exact)      *out_h_exact      = (total_h_mm == 0ull) ? 1u : 0u;
            if (out_pre_max_err)  *out_pre_max_err  = pre_max_err;
            if (out_post_max_err) *out_post_max_err = post_max_err;
            if (out_comb_max_err) *out_comb_max_err = comb_max_err;
            if (out_xq_exact_pct) *out_xq_exact_pct = xq_exact_pct;
        }

        // Hot-clock GPU warmup (prevents cold-clock DVFS skew after 16-thread CPU parity check!)
        // Sustain >= 150 ms of GPU work so M5 Ultra GPU clocks settle at peak P-state before timing.
        {
            const auto t_warm0 = std::chrono::steady_clock::now();
            for (int w = 0; w < 64; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int s = 0; s < 16; ++s) {
                    disp.encode_mhc_fused(enc, reg_p1_x1, m_rows, bH0, bSub, bPost, bComb, bPre,
                                          bFn, bNW, bSc, bBase, bH1, bPbf, bPart, bPreO, bPostO, bCombO, bXO, bXqO);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm0).count();
                if (w >= 5 && elapsed_ms >= 150.0) break;
            }
        }

        // 3. Chained 16-step GPU timing for the real 80-sublayer model mix (47 P1X1 + 30 P1X0 + 2 P0X0 + 1 P0X1 + 2 post_only)
        auto bench_regime = [&](const v41::p8::MhcRegime& reg, int n_steps) {
            auto run_once = [&]() {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                id<MTLBuffer> cur = bH0, nxt = bH1;
                for (int s = 0; s < n_steps; ++s) {
                    disp.encode_mhc_fused(enc, reg, m_rows, cur, bSub, bPost, bComb, bPre,
                                          bFn, bNW, bSc, bBase, nxt, bPbf, bPart, bPreO, bPostO, bCombO, bXO, bXqO);
                    if (reg.post) std::swap(cur, nxt);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / double(n_steps);
            };
            run_once();
            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) ts.push_back(run_once());
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        auto bench_post = [&](int n_steps) {
            auto run_once = [&]() {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                id<MTLBuffer> cur = bH0, nxt = bH1;
                for (int s = 0; s < n_steps; ++s) {
                    disp.encode_mhc_post_only(enc, m_rows, false, cur, bSub, bPost, bComb, nxt);
                    std::swap(cur, nxt);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / double(n_steps);
            };
            run_once();
            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) ts.push_back(run_once());
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        const int n_steps = (m_rows >= 8192u) ? 8 : 16;
        const double t_p1_x1 = bench_regime(reg_p1_x1, n_steps);
        const double t_p1_x0 = bench_regime(reg_p1_x0, n_steps);
        const double t_p0_x0 = bench_regime(reg_p0_x0, n_steps);
        const double t_p0_x1 = bench_regime(reg_p0_x1, n_steps);
        const double t_post  = bench_post(n_steps);
        // Real 80-sublayer mix with skip_logits=True (L39 hc_post_ffn skipped!):
        //   47 x (POST=1, NEED_X=1) + 30 x (POST=1, NEED_X=0) + 2 x (POST=0, NEED_X=0: L0/L1)
        //   + 1 x (POST=0, NEED_X=1: L14_attn) + 2 x standalone hc_post_ffn (L0/L13)
        const double real_mix_ms =
            47.0 * t_p1_x1 + 30.0 * t_p1_x0 + 2.0 * t_p0_x0 + 1.0 * t_p0_x1 + 2.0 * t_post;
        std::fprintf(stderr, "mHC M=%u breakdown: p1x1=%.4f p1x0=%.4f p0x0=%.4f p0x1=%.4f post=%.4f -> mix=%.2fms\n",
                     m_rows, t_p1_x1, t_p1_x0, t_p0_x0, t_p0_x1, t_post, real_mix_ms);
        if (out_real_mix_80l_ms) *out_real_mix_80l_ms = real_mix_ms;
        return 0;
    }
}

extern "C" int v41_p8_run_mhc_skip_final_post_live(
    const char* shader_path,
    uint32_t*   out_prefill_skip_ok,
    uint32_t*   out_decode_skip_ok,
    uint32_t*   out_post_only_skip_ok)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            std::fprintf(stderr, "P8 init error: %s\n", err.c_str());
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto make_buf = [&](const void* data, size_t len) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(len, 16) options:MTLResourceStorageModeShared];
            if (data && len > 0) std::memcpy(b.contents, data, len);
            else std::memset(b.contents, 0, b.length);
            return b;
        };

        auto test_mode = [&](uint32_t m_rows, bool is_prefill) -> bool {
            const auto reg_ref  = v41::p8::select_mhc_regime(m_rows, is_prefill, 39u, true, false);
            const auto reg_skip = v41::p8::select_mhc_regime(m_rows, is_prefill, 39u, true, true);
            if (!reg_skip.skip_final_post || reg_ref.skip_final_post) return false;

            std::mt19937 rng(is_prefill ? 101 : 202);
            std::normal_distribution<float> ndist(0.0f, 0.5f);
            std::vector<uint16_t> h_old(size_t(m_rows) * 4u * kDim);
            std::vector<uint16_t> h_sub(size_t(m_rows) * kDim);
            std::vector<float>    h_post(size_t(m_rows) * 4u);
            std::vector<float>    h_comb(size_t(m_rows) * 16u, 0.25f);
            std::vector<float>    h_pre(size_t(m_rows) * 4u, 0.25f);
            std::vector<float>    h_fn(24u * 4u * kDim);
            std::vector<float>    h_scale = {0.1f, 0.1f, 0.1f};
            std::vector<float>    h_base(24u);
            std::vector<uint16_t> h_nw(kDim);
            for (auto& v : h_old)  v = v41::p8::float_to_bf16_bits(ndist(rng));
            for (auto& v : h_sub)  v = v41::p8::float_to_bf16_bits(ndist(rng));
            for (auto& v : h_post) v = std::fabs(ndist(rng));
            for (auto& v : h_fn)   v = ndist(rng) * 0.04f;
            for (auto& v : h_base) v = ndist(rng) * 0.1f;
            for (auto& v : h_nw)   v = v41::p8::float_to_bf16_bits(1.0f + ndist(rng) * 0.1f);

            const float kSentinel = -777.0f;
            std::vector<float> sent_pre(size_t(m_rows) * 4u, kSentinel);
            std::vector<float> sent_post(size_t(m_rows) * 4u, kSentinel);
            std::vector<float> sent_comb(size_t(m_rows) * 16u, kSentinel);

            id<MTLBuffer> bH0   = make_buf(h_old.data(), h_old.size() * 2);
            id<MTLBuffer> bSub  = make_buf(h_sub.data(), h_sub.size() * 2);
            id<MTLBuffer> bPost = make_buf(h_post.data(), h_post.size() * 4);
            id<MTLBuffer> bComb = make_buf(h_comb.data(), h_comb.size() * 4);
            id<MTLBuffer> bPre  = make_buf(h_pre.data(), h_pre.size() * 4);
            id<MTLBuffer> bFn   = make_buf(h_fn.data(), h_fn.size() * 4);
            id<MTLBuffer> bNW   = make_buf(h_nw.data(), h_nw.size() * 2);
            id<MTLBuffer> bSc   = make_buf(h_scale.data(), 12);
            id<MTLBuffer> bBase = make_buf(h_base.data(), 96);

            id<MTLBuffer> bH1_ref  = make_buf(h_old.data(), h_old.size() * 2);
            id<MTLBuffer> bPbf_ref = make_buf(nullptr, size_t(m_rows) * kDim * 2);
            id<MTLBuffer> bPt_ref  = make_buf(nullptr, size_t(m_rows) * reg_ref.n_tiles * 26u * 4);
            id<MTLBuffer> bPre_r   = make_buf(sent_pre.data(), sent_pre.size() * 4);
            id<MTLBuffer> bPost_r  = make_buf(sent_post.data(), sent_post.size() * 4);
            id<MTLBuffer> bComb_r  = make_buf(sent_comb.data(), sent_comb.size() * 4);
            id<MTLBuffer> bX_ref   = make_buf(nullptr, size_t(m_rows) * kDim * 2);
            id<MTLBuffer> bXq_ref  = make_buf(nullptr, size_t(m_rows) * kDim * 2);

            id<MTLBuffer> bH1_sk   = make_buf(h_old.data(), h_old.size() * 2);
            id<MTLBuffer> bPbf_sk  = make_buf(nullptr, size_t(m_rows) * kDim * 2);
            id<MTLBuffer> bPt_sk   = make_buf(nullptr, size_t(m_rows) * reg_skip.n_tiles * 26u * 4);
            id<MTLBuffer> bPre_sk  = make_buf(sent_pre.data(), sent_pre.size() * 4);
            id<MTLBuffer> bPost_sk = make_buf(sent_post.data(), sent_post.size() * 4);
            id<MTLBuffer> bComb_sk = make_buf(sent_comb.data(), sent_comb.size() * 4);
            id<MTLBuffer> bX_sk    = make_buf(nullptr, size_t(m_rows) * kDim * 2);
            id<MTLBuffer> bXq_sk   = make_buf(nullptr, size_t(m_rows) * kDim * 2);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_mhc_fused(enc, reg_ref, m_rows, bH0, bSub, bPost, bComb, bPre,
                                  bFn, bNW, bSc, bBase, bH1_ref, bPbf_ref, bPt_ref,
                                  bPre_r, bPost_r, bComb_r, bX_ref, bXq_ref);
            disp.encode_mhc_fused(enc, reg_skip, m_rows, bH0, bSub, bPost, bComb, bPre,
                                  bFn, bNW, bSc, bBase, bH1_sk, bPbf_sk, bPt_sk,
                                  bPre_sk, bPost_sk, bComb_sk, bX_sk, bXq_sk);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            // 1. Dead L39 pre_out/post_out/comb_out must remain untouched at kSentinel when skip_final_post=true!
            const float* pre_s  = (const float*)bPre_sk.contents;
            const float* post_s = (const float*)bPost_sk.contents;
            const float* comb_s = (const float*)bComb_sk.contents;
            for (size_t i = 0; i < sent_pre.size(); ++i)  if (pre_s[i]  != kSentinel) return false;
            for (size_t i = 0; i < sent_post.size(); ++i) if (post_s[i] != kSentinel) return false;
            for (size_t i = 0; i < sent_comb.size(); ++i) if (comb_s[i] != kSentinel) return false;
            // And ref run MUST have overwritten comb_r (sanity check that test isn't vacuous!)
            const float* comb_r = (const float*)bComb_r.contents;
            if (comb_r[0] == kSentinel) return false;

            // 2. Live L39 MoE inputs h_new, x_out, xq_out must be 100% bit-exact identical to ref!
            if (std::memcmp(bH1_ref.contents, bH1_sk.contents, h_old.size() * 2) != 0) return false;
            if (std::memcmp(bX_ref.contents,  bX_sk.contents,  size_t(m_rows) * kDim * 2) != 0) return false;
            if (std::memcmp(bXq_ref.contents, bXq_sk.contents, size_t(m_rows) * kDim * 2) != 0) return false;
            return true;
        };

        // Test prefill (M=64 -> k1_sgmm + k2_prefill), decode B=1 (k1_decode_b1 + k2_decode_splitd),
        // and decode B=32 (k1_sgmm + k2_decode_splitd)
        const bool pref_ok = test_mode(64u, true);
        const bool dec_ok  = test_mode(1u, false) && test_mode(32u, false);

        // Test BOTH host early-return AND actual GPU-dispatched p8_mhc_post_only shader with P.flags = 8u
        // plus non-vacuous P.flags = 0u verification!
        bool post_only_ok = true;
        {
            constexpr uint32_t M4 = 4u;
            std::vector<uint16_t> h0(M4 * 4u * kDim, 0x3F80u);
            std::vector<uint16_t> sub(M4 * kDim, 0x3F80u);
            std::vector<float> po(M4 * 4u, 1.0f), co(M4 * 16u, 0.25f);
            std::vector<uint16_t> h1_sent(M4 * 4u * kDim, 0xBEEFu);
            id<MTLBuffer> bH0       = make_buf(h0.data(), h0.size() * 2);
            id<MTLBuffer> bS        = make_buf(sub.data(), sub.size() * 2);
            id<MTLBuffer> bP        = make_buf(po.data(), po.size() * 4);
            id<MTLBuffer> bC        = make_buf(co.data(), co.size() * 4);
            id<MTLBuffer> bH1_host  = make_buf(h1_sent.data(), h1_sent.size() * 2);
            id<MTLBuffer> bH1_gpu8  = make_buf(h1_sent.data(), h1_sent.size() * 2);
            id<MTLBuffer> bH1_gpu0  = make_buf(h0.data(), h0.size() * 2);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            // A. Host early-return skip
            disp.encode_mhc_post_only(enc, M4, true, bH0, bS, bP, bC, bH1_host);
            // B. Actual GPU kernel dispatch with P.flags = 8u -> exercises shader `if ((P.flags & 8u) != 0u) return;`
            disp.encode_mhc_post_only_raw_flags(enc, M4, 8u, bH0, bS, bP, bC, bH1_gpu8);
            // C. Non-vacuous GPU kernel dispatch with P.flags = 0u -> must overwrite 0xBEEF with 2.0f (0x4000)!
            disp.encode_mhc_post_only_raw_flags(enc, M4, 0u, bH0, bS, bP, bC, bH1_gpu0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint16_t* out_host = (const uint16_t*)bH1_host.contents;
            const uint16_t* out_gpu8 = (const uint16_t*)bH1_gpu8.contents;
            const uint16_t* out_gpu0 = (const uint16_t*)bH1_gpu0.contents;
            for (size_t i = 0; i < h1_sent.size(); ++i) {
                if (out_host[i] != 0xBEEFu || out_gpu8[i] != 0xBEEFu || out_gpu0[i] != 0x4000u) {
                    post_only_ok = false;
                    break;
                }
            }
        }

        if (out_prefill_skip_ok)   *out_prefill_skip_ok   = pref_ok ? 1u : 0u;
        if (out_decode_skip_ok)    *out_decode_skip_ok    = dec_ok ? 1u : 0u;
        if (out_post_only_skip_ok) *out_post_only_skip_ok = post_only_ok ? 1u : 0u;
        return 0;
    }
}

extern "C" int v41_p8_run_multiseq_chunked_winring_live(
    const char* shader_path,
    uint64_t*   out_chunked_bf16_swa_mm,
    uint64_t*   out_chunked_fp8_swa_mm,
    uint64_t*   out_fp8_ring_byte_mm,
    uint64_t*   out_signed_ngram_mm,
    uint32_t*   out_gate_temp0_ok)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string err;
        if (!disp.initialize(dev, shader_path, &err)) {
            std::fprintf(stderr, "P8 init error: %s\n", err.c_str());
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto make_buf = [&](const void* data, size_t len) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(len, 16) options:MTLResourceStorageModeShared];
            if (data && len > 0) std::memcpy(b.contents, data, len);
            else std::memset(b.contents, 0, b.length);
            return b;
        };

        // 8 heterogeneous sequences split across 2 chunks:
        // chunk 1 lengths include <128, ==128, and >128 (testing race guard AND prior-chunk win_ring reads!)
        const std::vector<uint32_t> c1_lens = {19, 64, 128, 150, 200, 33, 129, 7};
        const std::vector<uint32_t> c2_lens = {41, 130, 65,  50, 140, 99,  15, 135};
        const uint32_t S = static_cast<uint32_t>(c1_lens.size());
        std::vector<uint32_t> full_lens(S);
        std::vector<int32_t>  z_starts(S, 0), c2_starts(S);
        std::vector<uint16_t> slots(S);
        std::vector<uint8_t>  emit_all(S, 1u);
        uint32_t M_full = 0u, M_c1 = 0u, M_c2 = 0u;
        for (uint32_t s = 0u; s < S; ++s) {
            full_lens[s] = c1_lens[s] + c2_lens[s];
            c2_starts[s] = static_cast<int32_t>(c1_lens[s]);
            slots[s]     = static_cast<uint16_t>(s * 5u + 2u);
            M_full += full_lens[s];
            M_c1   += c1_lens[s];
            M_c2   += c2_lens[s];
        }

        MultiSeqMeta meta_full{}, meta_c1{}, meta_c2{};
        if (!v41::p8::build_multiseq_meta(meta_full, full_lens.data(), z_starts.data(), slots.data(), emit_all.data(), S, kDefaultPrefillChunk, false, false) ||
            !v41::p8::build_multiseq_meta(meta_c1,   c1_lens.data(),   z_starts.data(), slots.data(), emit_all.data(), S, kDefaultPrefillChunk, false, false) ||
            !v41::p8::build_multiseq_meta(meta_c2,   c2_lens.data(),   c2_starts.data(), slots.data(), emit_all.data(), S, kDefaultPrefillChunk, false, false)) {
            return 3;
        }
        id<MTLBuffer> bMetaFull = make_buf(&meta_full, sizeof(MultiSeqMeta));
        id<MTLBuffer> bMetaC1   = make_buf(&meta_c1,   sizeof(MultiSeqMeta));
        id<MTLBuffer> bMetaC2   = make_buf(&meta_c2,   sizeof(MultiSeqMeta));

        uint64_t fp8_ring_byte_mm = 0ull;
        auto run_chunked_vs_single = [&](bool use_fp8_ring, uint32_t n_heads, uint32_t hd, uint32_t layer_idx) -> uint64_t {
            std::mt19937 rng(use_fp8_ring ? 9001 : 8001);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::vector<uint16_t> Q_full(size_t(M_full) * n_heads * hd);
            // ALWAYS generate RAW unquantized BF16 KV! In FP8 mode, chunk 1 is quantized
            // inside the GPU p8_multiseq_write_winring kernel (NOT pre-quantized on CPU)!
            std::vector<uint16_t> KV_raw_full(size_t(M_full) * hd);
            for (auto& v : Q_full)      v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);
            for (auto& v : KV_raw_full) v = v41::p8::float_to_bf16_bits(fdist(rng) * 0.5f);

            std::vector<uint16_t> Q_c1(size_t(M_c1) * n_heads * hd), KV_c1(size_t(M_c1) * hd);
            std::vector<uint16_t> Q_c2(size_t(M_c2) * n_heads * hd), KV_c2(size_t(M_c2) * hd);
            // For the single-chunk reference in FP8 mode: chunk 1 tokens are replaced ONLY in the
            // reference with CPU-packed-and-decoded FP8+UE8M0 (matching what chunk 2 reads from win_ring),
            // while chunk 2 tokens remain raw BF16!
            std::vector<uint16_t> KV_ref_for_c2 = KV_raw_full;
            std::vector<uint8_t>  expected_c1_ring;
            uint64_t raw_vs_fp8_diffs = 0ull;
            if (use_fp8_ring) {
                expected_c1_ring.assign(size_t(kMaxBatch) * size_t(kWinSize) * size_t(kWinRowBytes), 0u);
            }
            for (uint32_t s = 0u; s < S; ++s) {
                const uint32_t f_off  = meta_full.seq_offset[s];
                const uint32_t c1_off = meta_c1.seq_offset[s];
                const uint32_t c2_off = meta_c2.seq_offset[s];
                std::memcpy(Q_c1.data() + size_t(c1_off) * n_heads * hd,
                            Q_full.data() + size_t(f_off) * n_heads * hd,
                            size_t(c1_lens[s]) * n_heads * hd * 2);
                std::memcpy(KV_c1.data() + size_t(c1_off) * hd,
                            KV_raw_full.data() + size_t(f_off) * hd,
                            size_t(c1_lens[s]) * hd * 2);
                std::memcpy(Q_c2.data() + size_t(c2_off) * n_heads * hd,
                            Q_full.data() + size_t(f_off + c1_lens[s]) * n_heads * hd,
                            size_t(c2_lens[s]) * n_heads * hd * 2);
                std::memcpy(KV_c2.data() + size_t(c2_off) * hd,
                            KV_raw_full.data() + size_t(f_off + c1_lens[s]) * hd,
                            size_t(c2_lens[s]) * hd * 2);
                if (use_fp8_ring) {
                    const uint32_t slot = slots[s];
                    uint8_t packed_row[kWinRowBytes];
                    for (uint32_t t = 0u; t < c1_lens[s]; ++t) {
                        const uint16_t* raw_row = KV_raw_full.data() + size_t(f_off + t) * hd;
                        uint16_t* dec_row = KV_ref_for_c2.data() + size_t(f_off + t) * hd;
                        v41::p8::cpu_pack_row512_winring_fp8(raw_row, packed_row, dec_row);
                        for (uint32_t d = 0u; d < hd; ++d) {
                            if (raw_row[d] != dec_row[d]) raw_vs_fp8_diffs++;
                        }
                        if (t + kWinSize >= c1_lens[s]) {
                            const uint32_t ring_slot = t & (kWinSize - 1u);
                            std::memcpy(
                                expected_c1_ring.data() + (size_t(slot) * size_t(kWinSize) + size_t(ring_slot)) * size_t(kWinRowBytes),
                                packed_row,
                                kWinRowBytes);
                        }
                    }
                }
            }
            // Non-triviality check: raw BF16 KV MUST genuinely differ from FP8-quantized form!
            if (use_fp8_ring && raw_vs_fp8_diffs == 0ull) return 999999ull;

            const size_t ring_bytes = use_fp8_ring
                ? (size_t(layer_idx + 1u) * size_t(kMaxBatch) * size_t(kWinSize) * size_t(kWinRowBytes))
                : (size_t(kMaxBatch) * size_t(kWinSize) * size_t(hd) * 2u);

            id<MTLBuffer> bQFull     = make_buf(Q_full.data(), Q_full.size() * 2);
            id<MTLBuffer> bKVRawFull = make_buf(KV_raw_full.data(), KV_raw_full.size() * 2);
            id<MTLBuffer> bKVRefC2   = make_buf(KV_ref_for_c2.data(), KV_ref_for_c2.size() * 2);
            id<MTLBuffer> bOFullC1   = make_buf(nullptr, Q_full.size() * 2);
            id<MTLBuffer> bOFullC2   = make_buf(nullptr, Q_full.size() * 2);
            id<MTLBuffer> bRFull     = make_buf(nullptr, ring_bytes);

            id<MTLBuffer> bQC1    = make_buf(Q_c1.data(), Q_c1.size() * 2);
            id<MTLBuffer> bKVC1   = make_buf(KV_c1.data(), KV_c1.size() * 2);
            id<MTLBuffer> bOC1    = make_buf(nullptr, Q_c1.size() * 2);
            id<MTLBuffer> bQC2    = make_buf(Q_c2.data(), Q_c2.size() * 2);
            id<MTLBuffer> bKVC2   = make_buf(KV_c2.data(), KV_c2.size() * 2);
            id<MTLBuffer> bOC2    = make_buf(nullptr, Q_c2.size() * 2);
            id<MTLBuffer> bRChunk = make_buf(nullptr, ring_bytes);

            P8MultiSeqSwaParams sp{n_heads, hd, kWinSize, 1.0f / std::sqrt(float(hd)),
                                   layer_idx, use_fp8_ring ? 1u : 0u, {0u}, 0u};

            // Run Chunk 1 first and inspect GPU-quantized canonical win_ring bytes before Chunk 2 overwrites them!
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                disp.encode_multiseq_swa128_winring(enc, sp, M_full, bQFull, bKVRawFull, bMetaFull, bOFullC1, bRFull);
                disp.encode_multiseq_swa128_winring(enc, sp, M_full, bQFull, bKVRefC2,   bMetaFull, bOFullC2, bRFull);
                disp.encode_multiseq_swa128_winring(enc, sp, M_c1,   bQC1,   bKVC1,      bMetaC1,   bOC1,     bRChunk);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            if (use_fp8_ring) {
                const uint8_t* gpu_layer_ring =
                    (const uint8_t*)bRChunk.contents + size_t(layer_idx) * size_t(kMaxBatch) * size_t(kWinSize) * size_t(kWinRowBytes);
                for (uint32_t s = 0u; s < S; ++s) {
                    const uint32_t slot = slots[s];
                    const uint32_t n_check = std::min(c1_lens[s], kWinSize);
                    const uint32_t t_beg = c1_lens[s] - n_check;
                    for (uint32_t t = t_beg; t < c1_lens[s]; ++t) {
                        const uint32_t ring_slot = t & (kWinSize - 1u);
                        const size_t off = (size_t(slot) * size_t(kWinSize) + size_t(ring_slot)) * size_t(kWinRowBytes);
                        for (uint32_t b = 0u; b < kWinRowBytes; ++b) {
                            if (gpu_layer_ring[off + b] != expected_c1_ring[off + b]) {
                                fp8_ring_byte_mm++;
                            }
                        }
                    }
                }
            }

            // Now run Chunk 2 reading prior-chunk tokens from GPU-written win_ring!
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                disp.encode_multiseq_swa128_winring(enc, sp, M_c2, bQC2, bKVC2, bMetaC2, bOC2, bRChunk);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const uint16_t* o_ref_c1 = (const uint16_t*)bOFullC1.contents;
            const uint16_t* o_ref_c2 = (const uint16_t*)bOFullC2.contents;
            const uint16_t* o_c1     = (const uint16_t*)bOC1.contents;
            const uint16_t* o_c2     = (const uint16_t*)bOC2.contents;
            uint64_t mm = 0ull;
            for (uint32_t s = 0u; s < S; ++s) {
                const uint32_t f_off  = meta_full.seq_offset[s];
                const uint32_t c1_off = meta_c1.seq_offset[s];
                const uint32_t c2_off = meta_c2.seq_offset[s];
                for (size_t i = 0; i < size_t(c1_lens[s]) * n_heads * hd; ++i) {
                    if (o_ref_c1[size_t(f_off) * n_heads * hd + i] != o_c1[size_t(c1_off) * n_heads * hd + i]) mm++;
                }
                for (size_t i = 0; i < size_t(c2_lens[s]) * n_heads * hd; ++i) {
                    if (o_ref_c2[size_t(f_off + c1_lens[s]) * n_heads * hd + i] != o_c2[size_t(c2_off) * n_heads * hd + i]) mm++;
                }
            }
            return mm;
        };

        // 1. Chunked BF16 win_ring parity vs single-chunk prefill
        const uint64_t bf16_mm = run_chunked_vs_single(false, 4u, 64u, 0u);
        // 2. Chunked canonical win_ring[40][256][128][528 B] FP8+UE8M0 parity (layer_idx=17, HD=512!)
        const uint64_t fp8_mm  = run_chunked_vs_single(true,  4u, kHeadDim, 17u);

        // 3. Adversarial bit-63-set signed int64 floor-mod NgramHash check (canonical mults[4]!)
        uint64_t signed_ngram_mm = 0ull;
        {
            const uint32_t M_ng = 32u;
            const uint32_t seq_len = M_ng;
            const int32_t  st_pos  = 0;
            const uint16_t sl      = 0u;
            const uint8_t  em      = 1u;
            MultiSeqMeta ng_meta{};
            v41::p8::build_multiseq_meta(ng_meta, &seq_len, &st_pos, &sl, &em, 1u, kDefaultPrefillChunk, false, false);
            std::vector<int32_t>  toks(M_ng);
            std::vector<uint8_t>  im(M_ng, 0u);
            std::vector<uint32_t> tmap(kVocabSize);
            for (uint32_t i = 0u; i < kVocabSize; ++i) tmap[i] = i;
            for (uint32_t i = 0u; i < M_ng; ++i) toks[i] = int32_t(1000u + i * 37u);
            // Multipliers with bit 63 set -> guaranteed negative int64_t products / XORs!
            const uint64_t mults[4] = {
                0x9E3779B97F4A7C15ULL,
                0xBF58476D1CE4E5B9ULL,
                0x94D049BB133111EBULL,
                0xD6E8FEB86659FD93ULL
            };
            std::vector<uint32_t> mods(kEngramTotalHeads), offs(kEngramTotalHeads);
            uint32_t roff = 0u;
            for (uint32_t h = 0u; h < kEngramTotalHeads; ++h) {
                mods[h] = 100003u + h * 18u;
                offs[h] = roff;
                roff += mods[h];
            }
            std::vector<int64_t> ehist(kMaxBatch * 3u, -1LL);
            id<MTLBuffer> bM    = make_buf(&ng_meta, sizeof(MultiSeqMeta));
            id<MTLBuffer> bTok  = make_buf(toks.data(), toks.size() * 4);
            id<MTLBuffer> bIm   = make_buf(im.data(), im.size());
            id<MTLBuffer> bHist = make_buf(ehist.data(), ehist.size() * 8);
            id<MTLBuffer> bTmap = make_buf(tmap.data(), tmap.size() * 4);
            id<MTLBuffer> bMult = make_buf(mults, sizeof(mults));
            id<MTLBuffer> bMod  = make_buf(mods.data(), mods.size() * 4);
            id<MTLBuffer> bOff  = make_buf(offs.data(), offs.size() * 4);
            id<MTLBuffer> bOut  = make_buf(nullptr, size_t(M_ng) * kEngramTotalHeads * 4);

            P8MultiSeqNgramParams np{2u, kVocabSize, kEngramTotalHeads, 0u, 0u, 0u, 0u, 0u};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_multiseq_ngram_hash(enc, np, M_ng, bTok, bIm, bM, bHist, bTmap, bMult, bMod, bOff, bOut);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint32_t* gpu_h = (const uint32_t*)bOut.contents;
            for (uint32_t i = 0u; i < M_ng; ++i) {
                for (uint32_t h = 0u; h < kEngramTotalHeads; ++h) {
                    const uint32_t ngram_n = 2u + (h / 8u);
                    uint64_t acc_u = 0ULL;
                    for (uint32_t d = 0u; d < ngram_n; ++d) {
                        const uint64_t v = (d <= i) ? uint64_t(tmap[toks[i - d]]) : uint64_t(np.pad_id);
                        acc_u ^= (v * mults[d]);
                    }
                    int64_t s_acc = 0LL;
                    std::memcpy(&s_acc, &acc_u, sizeof(s_acc));
                    const int64_t s_mod = int64_t(mods[h]);
                    int64_t rem = s_acc % s_mod;
                    if (rem < 0LL) rem += s_mod;
                    const uint32_t ref_h = offs[h] + uint32_t(rem);
                    if (gpu_h[size_t(i) * kEngramTotalHeads + h] != ref_h) {
                        signed_ngram_mm++;
                    }
                }
            }
        }

        // 4. gate_temp == 0.0f guard check (must produce finite non-NaN weights and valid expert IDs!)
        bool gate_temp0_ok = true;
        {
            constexpr uint32_t M8 = 8u;
            std::vector<uint16_t> gx(M8 * kDim, v41::p8::float_to_bf16_bits(0.125f));
            std::vector<float> gw(size_t(kNumExperts) * kDim, 0.01f);
            std::vector<float> gb(kNumExperts, 0.0f);
            std::vector<uint8_t> gim(M8, 0u);
            id<MTLBuffer> bX   = make_buf(gx.data(), gx.size() * 2);
            id<MTLBuffer> bW   = make_buf(gw.data(), gw.size() * 4);
            id<MTLBuffer> bB   = make_buf(gb.data(), gb.size() * 4);
            id<MTLBuffer> bIM  = make_buf(gim.data(), gim.size());
            id<MTLBuffer> bLog = make_buf(nullptr, size_t(M8) * kNumExperts * 4);
            id<MTLBuffer> bIdx = make_buf(nullptr, size_t(M8) * kTopK * 4);
            id<MTLBuffer> bOut = make_buf(nullptr, size_t(M8) * kTopK * 4);
            P8GateParams gp{};
            gp.m_rows = M8; gp.d_dim = kDim; gp.n_experts = kNumExperts; gp.topk = kTopK;
            gp.score_func = kGateScoreSigmoid; gp.norm_topk_prob = 1u; gp.has_vl_bias = 0u;
            gp.gate_temp = 0.0f; gp.route_scale = 2.5f; gp.norm_eps = 1e-20f;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_gate_fp32(enc, gp, bX, bW, bB, bB, bIM, bLog, bIdx, bOut, /*gate_weight_is_bf16=*/false);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const int32_t* idx_p = (const int32_t*)bIdx.contents;
            const float*   w_p   = (const float*)bOut.contents;
            for (uint32_t i = 0u; i < M8 * kTopK; ++i) {
                if (idx_p[i] < 0 || idx_p[i] >= int32_t(kNumExperts) || !std::isfinite(w_p[i])) {
                    gate_temp0_ok = false;
                    break;
                }
            }
        }

        if (out_chunked_bf16_swa_mm) *out_chunked_bf16_swa_mm = bf16_mm;
        if (out_chunked_fp8_swa_mm)  *out_chunked_fp8_swa_mm  = fp8_mm;
        if (out_fp8_ring_byte_mm)    *out_fp8_ring_byte_mm    = fp8_ring_byte_mm;
        if (out_signed_ngram_mm)     *out_signed_ngram_mm     = signed_ngram_mm;
        if (out_gate_temp0_ok)       *out_gate_temp0_ok       = gate_temp0_ok ? 1u : 0u;
        return 0;
    }
}

extern "C" void v41_p8_query_mhc_regime(
    uint32_t  m_or_b,
    uint32_t  is_prefill,
    uint32_t  layer_idx,
    uint32_t  is_ffn,
    uint32_t  skip_logits,
    uint32_t* out_bd,
    uint32_t* out_rm_step,
    uint32_t* out_decode_splits,
    uint32_t* out_use_splitd_k2,
    uint32_t* out_use_decode_k1_b1)
{
    const auto reg = v41::p8::select_mhc_regime(
        m_or_b, is_prefill != 0u, layer_idx, is_ffn != 0u, skip_logits != 0u);
    if (out_bd)               *out_bd               = reg.bd;
    if (out_rm_step)          *out_rm_step          = reg.rm_step;
    if (out_decode_splits)    *out_decode_splits    = reg.decode_splits;
    if (out_use_splitd_k2)    *out_use_splitd_k2    = reg.use_splitd_k2 ? 1u : 0u;
    if (out_use_decode_k1_b1) *out_use_decode_k1_b1 = reg.use_decode_k1_b1 ? 1u : 0u;
}
