// SPDX-License-Identifier: MIT
// Option 3B Pillar O3B-P3: Native Metal 4.1 q4 1214-Native DSpark MTP Dispatcher Implementation
//
// Compiles p9_dspark_q4_mtp.metal via MTL4Compiler (MTLLanguageVersion4_1 + MTLMathModeSafe),
// manages DsparkWeightPtrs (Set 12 co-residency default 15.76-16.11 GiB << 23.0 GiB, Slot 31 opt-in),
// runs Strict 1-CB 3-slot rotating V41CycleReadout[3] ring (<= 900 us CPU gap SLA),
// and provides the live-verified libmlx.dylib zero-copy interop bridge (-DNDEBUG mandatory!).

#import "dspark_q4_dispatch.h"

#if !__has_feature(objc_arc)
#error "dspark_q4_dispatch.mm must be compiled with ARC (-fobjc-arc) to guarantee strong retention of Metal 4.1 & MLX bridge objects"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#ifdef V41_ENABLE_MLX_BRIDGE
#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#endif

namespace omlx::v41::dspark {

namespace {

inline double steady_now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline double steady_now_ms() {
    return steady_now_us() * 1e-3;
}

bool expand_metal_includes_recursive(
    const std::string& source,
    const std::string& cur_dir,
    std::unordered_set<std::string>& seen_once,
    std::ostringstream& out,
    int depth,
    std::string& error_out)
{
    if (depth > 16) {
        error_out = "include depth > 16 while preprocessing p9_dspark_q4_mtp.metal";
        return false;
    }
    std::istringstream iss(source);
    std::string line;
    while (std::getline(iss, line)) {
        const size_t first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first, 8, "#include") == 0) {
            const size_t q1 = line.find('"', first + 8);
            const size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                const std::string rel = line.substr(q1 + 1, q2 - q1 - 1);
                const std::filesystem::path inc_path =
                    std::filesystem::weakly_canonical(std::filesystem::path(cur_dir) / rel);
                const std::string canonical = inc_path.string();
                if (seen_once.count(canonical) > 0) {
                    out << "// [pragma once skipped] " << rel << "\n";
                    continue;
                }
                std::ifstream ifs(inc_path);
                if (!ifs.is_open()) {
                    error_out = "failed to resolve #include \"" + rel + "\" -> " + canonical;
                    return false;
                }
                std::ostringstream inc_ss;
                inc_ss << ifs.rdbuf();
                const std::string inc_src = inc_ss.str();
                if (inc_src.find("#pragma once") != std::string::npos) {
                    seen_once.insert(canonical);
                }
                out << "// --- begin include: " << canonical << " ---\n";
                if (!expand_metal_includes_recursive(
                        inc_src, inc_path.parent_path().string(), seen_once, out, depth + 1, error_out)) {
                    return false;
                }
                out << "// --- end include: " << canonical << " ---\n";
                continue;
            }
        }
        if (first != std::string::npos && line.compare(first, 12, "#pragma once") == 0) {
            continue;
        }
        out << line << "\n";
    }
    return true;
}

id<MTLBuffer> alloc_shared_untracked(id<MTLDevice> dev, size_t bytes, const void* init_data = nullptr) {
    const size_t sz = std::max<size_t>(bytes, 256u);
    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:opts];
    if (buf == nil) return nil;
    if (init_data != nullptr && bytes > 0) {
        std::memcpy(buf.contents, init_data, bytes);
    } else if (bytes > 0) {
        std::memset(buf.contents, 0, bytes);
    }
    if (sz > bytes) {
        std::memset(static_cast<uint8_t*>(buf.contents) + bytes, 0, sz - bytes);
    }
    return buf;
}

constexpr const char* kP9KernelNames[] = {
    "o56_p9x_finish",
    "o56_p9x_scan",
    "p9_draft_head_argmax_lse_final",
    "p9_draft_head_int4b_g128_bm32_bn64_5acc",
    "p9_draft_head_int4b_g128_bm64_bn32_3acc",
    "p9_draft_head_int4b_g128_bm64_bn64_3acc",
    "p9_draft_head_int4b_g128_gemv",
    "p9_draft_head_int4b_g32_gemv",
    "p9_draft_head_int4b_g64_gemv",
    "p9_draft_head_int4b_shared_g128_bm64_bn64_3acc",
    "p9_draft_head_int4b_shared_g32_bm64_bn64_3acc",
    "p9_draft_head_int4b_shared_g64_bm64_bn64_3acc",
    "p9_draft_head_mxfp4_g32_bm64_bn64_3acc",
    "p9_draft_head_mxfp4_g32_gemv",
    "p9_draft_head_mxfp4_g32_singlepass",
    "p9_draft_head_q4_g32_bm64_bn64_3acc",
    "p9_draft_head_q4_g32_gemv",
    "p9_draft_head_q4_g32_singlepass",
    "p9_dspark_advance_ctx_pos",
    "p9_dspark_append_context",
    "p9_dspark_attn_mid_norm_rope_quant",
    "p9_dspark_confidence_head",
    "p9_dspark_mxfp8_bm32_sk1_ind",
    "p9_dspark_mxfp8_bm32_skn_ind",
    "p9_dspark_mxfp8_bm64_sk1_ind",
    "p9_dspark_mxfp8_bm64_skn_ind",
    "p9_dspark_mxfp8_splitk_reduce_ind",
    "p9_dspark_sliding_window_attn_nax",
    "p9_dspark_sliding_window_attn_sk4",
    "p9_dspark_sliding_window_attn_sk4_reduce",
    "p9_dspark_swa_5x_bm16_nax",
    "p9_dspark_verify_reject_sample",
    "p9_dspark_verify_reject_sample_sparse",
    "p9_f32_to_f16_clamped",
    "p9_filter_logits_row",
    "p9_filter_logits_row_f16",
    "p9_filter_logits_row_masked",
    "p9_filter_v2_tier0_blockmax",
    "p9_filter_v2_tier1_merge_sample",
    "p9_filter_v2_tier1_splitv_topk",
    "p9_filter_v2_tier2_bstar_verify",
    "p9_filter_v2_tier2_final_apply",
    "p9_filter_v2_tier2_pass1_stats",
    "p9_filter_v2_tier2_radix_select",
    "p9_markov_q8_persistent_chain_160tg",
    "p9_markov_q8_persistent_chain_b12_160tg",
    "p9_mk8_argmax_lse_final",
    "p9_mk8_gather_embed",
    "p9_mk8_stoch_final",
    "p9_mk_q8_gemv_b12_fused",
    "p9_mk_q8_gemv_b12_stoch",
    "p9_mk_q8_nax_32x128_8sg_16k_fused",
    "p9_mk_q8_nax_32x128_8sg_16k_stoch",
    "p9_mk_q8_nax_32x128_8sg_factored_fused",
    "p9_mk_q8_nax_32x128_8sg_factored_stoch",
    "p9_mk_q8_streamk_bk32_160tg",
    "p9_mk_q8_streamk_fixup",
    "p9_mtp_q3_g64_gemv",
    "p9_philox4x32_10_sample_u01",
    "p9_radik_topp_finish",
    "p9_radik_topp_select",
    "p9_row_lse_df64",
    "p9_tg_k25_finish",
    "p9_tg_k25_scan",
    "p9_tier1_dfa_advance_state",
    "p9_tier1_dfa_fill_bitmask",
    "p9_treespark_hsd_verify_commit",
    "p9_up5_filter_logits_row_fast",
    "p9_up5_option_d1_sz12_topk_s1",
    "p9_up5_wave33e_s1_bf16",
    "p9_up5_wave33e_s1_bf16_bias",
    "p9_up5_wave33e_s1_bf16_bitonic1k",
    "p9_up5_wave33e_s1_f32",
    "p9_up5_wave33e_s1_f32_bitonic1k",
    "p9_up5_wave33e_s2",
};

} // namespace

P01SamplerMode select_up1_p01_sampler_mode() {
    const char* env = std::getenv("OMLX_UP1_P01_SAMPLER");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "track_g_k25") == 0) return P01SamplerMode::TrackGK25Challenger;
        if (std::strcmp(env, "legacy") == 0) return P01SamplerMode::LegacyFilter;
    }
    return P01SamplerMode::O56ExactV3;
}

void split_ln_min_p_df(float min_p, float& out_hi, float& out_lo) {
    if (!(min_p > 0.0f && min_p <= 1.0f)) {
        out_hi = -INFINITY;
        out_lo = 0.0f;
        return;
    }
    const double lp = std::log(double(min_p));
    out_hi = static_cast<float>(lp);
    out_lo = static_cast<float>(lp - double(out_hi));
}

struct DsparkQ4Dispatcher::Impl {
    bool ready = false;
    bool owns_queue = false;
    bool owns_compiler = false;
    bool owns_event = false;
    bool owns_rset = false;
    bool quarantined_on_timeout = false;
    uint32_t active_slot = 0u;
    uint32_t in_flight_count = 0u;
    std::array<bool, kNumDescriptorSlots> slot_in_flight{};
    std::array<uint64_t, kNumDescriptorSlots> slot_signal_val{};
    std::array<std::atomic<uint64_t>, kNumDescriptorSlots> slot_completed_cycle_id{};
    std::array<std::atomic<bool>, kNumDescriptorSlots> slot_has_completed{};
    std::array<std::atomic<bool>, kNumDescriptorSlots> slot_has_external_cb{};
    std::array<double, kNumDescriptorSlots> slot_commit_us{};

    DsparkResidencyPolicy policy{};
    DsparkWeightPtrs weights{};
    DsparkRingTelemetry telemetry{};
    uint64_t attached_dspark_bytes = 0ULL;

    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue4 = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLSharedEvent> shared_event = nil;
    id<MTLResidencySet> residency_set = nil;
    id<MTLLibrary> p9_lib = nil;

    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    // 3-slot Strict 1-CB rotating ring resources
    std::array<id<MTL4CommandAllocator>, kNumDescriptorSlots> cmd_allocs{};
    std::array<id<MTL4CommandBuffer>, kNumDescriptorSlots> cmd_bufs{};
    std::array<id<MTL4ArgumentTable>, kNumDescriptorSlots> arg_tables{};

    uint64_t event_val = 0ULL;
    ExternalQ4CommitAndWaitFn external_q4_commit_cb;
    ExternalQ4CommitAsyncFn   external_q4_commit_async_cb;
    ExternalQ4WaitSignalFn    external_q4_wait_signal_cb;
    ExternalQ4DrainFn         external_q4_drain_cb;
    ExternalSetReleaseFn      external_set_release_cb;
    HeartbeatPauseFn          hb_pause_cb;
    HeartbeatPauseFn          hb_resume_cb;
    mutable std::mutex        hb_cb_mu; // leaf lock solely to copy L0 callbacks before invoking unlocked
    std::function<bool()>     runtime_is_closing_fn;
    CounterResolveHook        counter_resolve_hook;
    double   last_cb_complete_us = 0.0;
    bool     has_completed_cycle = false;

    // Resident runtime buffers
    id<MTLBuffer> dummy_buf = nil;             // 256 B R10 guard (zero NULL arg addresses!)
    id<MTLBuffer> inline_rope_buf = nil;       // 384 B V41InlineRopeParams
    id<MTLBuffer> ctx_ring_buf = nil;          // 3 * max_slots * 128 * 512 * 2 B (96.00 MiB @ max_slots=256)
    id<MTLBuffer> ctx_pos_buf = nil;           // int32_t[256]
    id<MTLBuffer> philox_seeds_buf = nil;      // uint64_t[256]
    id<MTLBuffer> readout_ring_buf = nil;      // V41CycleReadout[3] (3 * 8,704 B = 26,112 B)

    // Internal MarkovHead scratch buffers ringed to [3] for hazard-free 2-deep execution (NP-1 RT1-D1-09!)
    static constexpr uint32_t kMkParamsRingCapacity = 128u; // per-CB bump ring: up to 128 Markov steps / CB
    std::array<uint32_t, kNumDescriptorSlots> mk_params_cursors{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_x_pad_bufs{};          // [3][32, 256] BF16
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_val_bufs{};        // [3][32, 1010] FP32
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_idx_bufs{};        // [3][32, 1010] uint32
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_se_bufs{};         // [3][32, 1010] FP32
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_gmax_bufs{};       // [3][32, 1010] FP32 (T>0)
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_gidx_bufs{};       // [3][32, 1010] uint32 (T>0)
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_blk_sval_bufs{};       // [3][32, 1010] FP32 (T>0)
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mk_params_ring_bufs{};    // [3][128 * 256 B] per-CB bump-allocated P9MarkovParams

    // Resident packed weights (attached to Set 12 default or opt-in Slot 31)
    id<MTLBuffer> mk_embed_buf = nil;          // [129280, 256] BF16
    id<MTLBuffer> mk_q8_w_buf = nil;           // [129280, 256] uint8 (33.54 MiB total w/ sb)
    id<MTLBuffer> mk_q8_sb_buf = nil;          // [129280, 4] bfloat2
    id<MTLBuffer> draft_q4_w_buf = nil;        // [129280, 2560] uint8
    id<MTLBuffer> draft_q4_sb_buf = nil;       // [129280, 160] bfloat2 (Q4 affine g32)
    id<MTLBuffer> draft_mx4_w_buf = nil;       // [129280, 2560] uint8
    id<MTLBuffer> draft_mx4_s_buf = nil;       // [129280, 160] UE8M0 (MXFP4 g32)
    id<MTLBuffer> draft_i4_g128_w_buf = nil;   // [129280, 2560] uint8 (UP6-P11 int4b_g128)
    id<MTLBuffer> draft_i4_g128_sb_buf = nil;  // [129280, 40] bfloat2 (UP6-P11 int4b_g128)
    id<MTLBuffer> mtp_q3_w_buf = nil;          // Stage C Q3 g64 packed weights
    id<MTLBuffer> mtp_q3_meta_buf = nil;       // Stage C Q3 g64 (sc_e4m3fn, zp_u8)
    id<MTLBuffer> conf_proj_w_buf = nil;       // [5376] BF16

    // UP2-P7 lazy-allocated p9_filter_logits_v2 scratch buffers (0 B Set 12 overhead until called)
    static constexpr uint32_t kP9V2MaxRows       = 256u;
    static constexpr uint32_t kP9V2MaxShardSlots = 2048u;
    static constexpr uint32_t kP9V2SparseMaxRows = 512u;
    id<MTLBuffer> v2_row_states_buf  = nil;
    id<MTLBuffer> v2_shard_keys_buf  = nil;
    id<MTLBuffer> v2_shard_ids_buf   = nil;
    id<MTLBuffer> v2_shard_stats_buf = nil;
    id<MTLBuffer> v2_radix_hist_buf  = nil;
    id<MTLBuffer> v2_sparse_ids_buf  = nil;
    id<MTLBuffer> v2_sparse_z_buf    = nil;
    id<MTLBuffer> v2_sparse_cnt_buf  = nil;

    // UP1-P07 optional 5.0000 MiB Stream-K partial buffer
    id<MTLBuffer> mk_streamk_part_buf = nil;

    // UP1-P01 o56_p9x_exact_v3 / Track G K<=25 / Path 2 RadiK scratch buffers
    id<MTLBuffer> o56_c_vals_buf          = nil;
    id<MTLBuffer> o56_c_ids_buf           = nil;
    id<MTLBuffer> o56_c_hdr_buf           = nil;
    id<MTLBuffer> o56_sp_target_buf       = nil;
    id<MTLBuffer> o56_sp_draft_buf        = nil;
    id<MTLBuffer> radik_status_target_buf = nil;
    id<MTLBuffer> radik_status_draft_buf  = nil;
    id<MTLBuffer> radik_zmax_target_buf   = nil;
    id<MTLBuffer> radik_zmax_draft_buf    = nil;

    // Tier-1 GPU-native DFA bitmask table (<= 256 states = 3.945 MiB, lazily allocated)
    uint32_t dfa_num_states = 0u;
    uint32_t dfa_num_edges = 0u;
    id<MTLBuffer> dfa_bitmasks_buf       = nil;
    id<MTLBuffer> dfa_row_offsets_buf    = nil;
    id<MTLBuffer> dfa_trans_tok_buf      = nil;
    id<MTLBuffer> dfa_trans_next_buf     = nil;
    id<MTLBuffer> dfa_default_next_buf   = nil;
    id<MTLBuffer> dfa_accepting_buf      = nil;
    id<MTLBuffer> dfa_slot_states_buf    = nil;
    id<MTLBuffer> dfa_active_bitmask_buf = nil;

    struct ScopedHbPause {
        HeartbeatPauseFn resume;
        explicit ScopedHbPause(Impl* self) {
            HeartbeatPauseFn pause_fn;
            HeartbeatPauseFn resume_fn;
            if (self != nullptr) {
                std::lock_guard<std::mutex> lk(self->hb_cb_mu);
                pause_fn = self->hb_pause_cb;
                resume_fn = self->hb_resume_cb;
            }
            if (pause_fn && resume_fn) {
                pause_fn();
                resume = std::move(resume_fn);
            }
        }
        ~ScopedHbPause() {
            if (resume) {
                resume();
            }
        }
        ScopedHbPause(const ScopedHbPause&) = delete;
        ScopedHbPause& operator=(const ScopedHbPause&) = delete;
    };

    std::vector<id<MTLAllocation>> owned_allocs;
    ExternalResidencyMutatorFn ext_residency_mutator;
    std::mutex* external_rs_mu = nullptr;
    mutable std::mutex mu;
    std::mutex resize_mu;  // Serializes full resize_max_slots including unlocked ext_residency_mutator callback.

    uint64_t safe_addr(uint64_t addr) const {
        return (addr != 0ULL) ? addr : static_cast<uint64_t>(dummy_buf.gpuAddress);
    }

    bool has_complete_external_async_cbs() const noexcept {
        return static_cast<bool>(external_q4_commit_async_cb) &&
               static_cast<bool>(external_q4_wait_signal_cb) &&
               static_cast<bool>(external_q4_drain_cb);
    }

    bool drain_all_cycles_locked(uint64_t timeout_ms, bool& was_quarantined_flag, std::string& error_out) {
        if (quarantined_on_timeout) {
            error_out = "drain_all_cycles: dispatcher quarantined";
            return false;
        }
        const bool has_ext_commit =
            static_cast<bool>(external_q4_commit_cb) ||
            static_cast<bool>(external_q4_commit_async_cb);
        if (has_ext_commit && !external_q4_drain_cb) {
            quarantined_on_timeout = true;
            was_quarantined_flag = true;
            error_out = "drain_all_cycles: external commit callback set without external_q4_drain_cb";
            return false;
        }
        if (external_q4_drain_cb) {
            std::string derr;
            if (!external_q4_drain_cb(timeout_ms, derr)) {
                quarantined_on_timeout = true;
                was_quarantined_flag = true;
                error_out = derr.empty() ? "drain_all_cycles: external q4 drain timed out" : derr;
                return false;
            }
            slot_in_flight.fill(false);
            in_flight_count = 0u;
            return true;
        }
        uint64_t max_sig = (in_flight_count > 0u) ? event_val : 0ULL;
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            if (slot_in_flight[s] && slot_signal_val[s] > max_sig) {
                max_sig = slot_signal_val[s];
            }
        }
        if (max_sig > 0ULL && shared_event != nil) {
            if (![shared_event waitUntilSignaledValue:max_sig timeoutMS:timeout_ms]) {
                quarantined_on_timeout = true;
                was_quarantined_flag = true;
                error_out = "drain_all_cycles: shared_event wait timed out";
                return false;
            }
        }
        slot_in_flight.fill(false);
        in_flight_count = 0u;
        return true;
    }

    bool attach_locked(id<MTLAllocation> alloc, uint64_t bytes, std::string& error_out) {
        if (alloc == nil) {
            error_out = "attach_locked: nil MTLAllocation";
            return false;
        }
        const uint64_t base_bytes = policy.co_resident_in_set12 ? policy.set12_base_target_bytes : 0ULL;
        if (base_bytes > kMaxSetBytes || attached_dspark_bytes > kMaxSetBytes - base_bytes ||
            bytes > kMaxSetBytes - base_bytes - attached_dspark_bytes) {
            error_out = "ResidencySet overflow guard: projected bytes exceed kMaxSetBytes (" +
                        std::to_string(kMaxSetBytes) + " = 23 GiB)";
            return false;
        }
        // NP-10: When attached to ResidencyArena (owns_rset == false), route mutation strictly
        // through transition_mu -> HeartbeatPauseGuard -> GPU drain -> set_mu[residency_set_id]!
        if (!owns_rset && ext_residency_mutator) {
            id<MTLBuffer> as_buf = [alloc conformsToProtocol:@protocol(MTLBuffer)]
                ? static_cast<id<MTLBuffer>>(alloc) : nil;
            auto cb = ext_residency_mutator;
            const uint32_t sid = policy.residency_set_id;
            mu.unlock();
            const bool ok = cb(
                sid,
                [&](id<MTLResidencySet> rs, std::vector<id<MTLBuffer>>& bufs, uint64_t& total_bytes, std::string& mut_err) -> bool {
                    if (bytes > kMaxSetBytes || total_bytes > kMaxSetBytes - bytes) {
                        mut_err = "HARD GUARD (#4211): Set " + std::to_string(sid) + " exceeds kMaxSetBytes (23 GiB)";
                        return false;
                    }
                    [rs addAllocation:alloc];
                    [rs commit];
                    [rs requestResidency];
                    if (as_buf != nil) bufs.push_back(as_buf);
                    total_bytes += bytes;
                    return true;
                },
                error_out);
            mu.lock();
            if (!ok) return false;
            attached_dspark_bytes += bytes;
            owned_allocs.push_back(alloc);
            return true;
        }
        if (external_rs_mu != nullptr && policy.co_resident_in_set12) {
            std::lock_guard<std::mutex> slk(*external_rs_mu);
            [residency_set addAllocation:alloc];
            [residency_set commit];
            [residency_set requestResidency];
        } else {
            [residency_set addAllocation:alloc];
            [residency_set commit];
            [residency_set requestResidency];
        }
        attached_dspark_bytes += bytes;
        owned_allocs.push_back(alloc);
        return true;
    }

    void release_resources_locked() {
        if (residency_set != nil && owns_rset) {
            if (external_set_release_cb) {
                (void)external_set_release_cb(residency_set, attached_dspark_bytes);
            } else {
                [residency_set endResidency];
                [residency_set removeAllAllocations];
                [residency_set commit];
                if (queue4 != nil) {
                    [queue4 removeResidencySet:residency_set];
                }
            }
        }
        owned_allocs.clear();
        attached_dspark_bytes = 0ULL;
        mk_params_cursors.fill(0u);
        slot_in_flight.fill(false);
        slot_signal_val.fill(0ULL);
        slot_commit_us.fill(0.0);
        in_flight_count = 0u;
        active_slot = 0u;
        psos.clear();
        p9_lib = nil;
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            cmd_bufs[s] = nil;
            cmd_allocs[s] = nil;
            arg_tables[s] = nil;
            mk_x_pad_bufs[s] = nil;
            mk_blk_val_bufs[s] = nil;
            mk_blk_idx_bufs[s] = nil;
            mk_blk_se_bufs[s] = nil;
            mk_blk_gmax_bufs[s] = nil;
            mk_blk_gidx_bufs[s] = nil;
            mk_blk_sval_bufs[s] = nil;
            mk_params_ring_bufs[s] = nil;
        }
        dummy_buf = nil;
        inline_rope_buf = nil;
        ctx_ring_buf = nil;
        ctx_pos_buf = nil;
        v2_row_states_buf = nil;
        v2_shard_keys_buf = nil;
        v2_shard_ids_buf = nil;
        v2_shard_stats_buf = nil;
        v2_radix_hist_buf = nil;
        v2_sparse_ids_buf = nil;
        v2_sparse_z_buf = nil;
        v2_sparse_cnt_buf = nil;
        mk_streamk_part_buf = nil;
        o56_c_vals_buf = nil;
        o56_c_ids_buf = nil;
        o56_c_hdr_buf = nil;
        o56_sp_target_buf = nil;
        o56_sp_draft_buf = nil;
        radik_status_target_buf = nil;
        radik_status_draft_buf = nil;
        radik_zmax_target_buf = nil;
        radik_zmax_draft_buf = nil;
        dfa_num_states = 0u;
        dfa_num_edges = 0u;
        dfa_bitmasks_buf = nil;
        dfa_row_offsets_buf = nil;
        dfa_trans_tok_buf = nil;
        dfa_trans_next_buf = nil;
        dfa_default_next_buf = nil;
        dfa_accepting_buf = nil;
        dfa_slot_states_buf = nil;
        dfa_active_bitmask_buf = nil;
        philox_seeds_buf = nil;
        readout_ring_buf = nil;
        mk_embed_buf = nil;
        mk_q8_w_buf = nil;
        mk_q8_sb_buf = nil;
        draft_q4_w_buf = nil;
        draft_q4_sb_buf = nil;
        draft_mx4_w_buf = nil;
        draft_mx4_s_buf = nil;
        draft_i4_g128_w_buf = nil;
        draft_i4_g128_sb_buf = nil;
        mtp_q3_w_buf = nil;
        mtp_q3_meta_buf = nil;
        conf_proj_w_buf = nil;
        if (owns_rset) residency_set = nil;
        if (owns_event) shared_event = nil;
        if (owns_compiler) compiler = nil;
        if (owns_queue) queue4 = nil;
        owns_rset = false;
        owns_event = false;
        owns_compiler = false;
        owns_queue = false;
        device = nil;
    }

    // Process-lifetime quarantine store for timed-out Dispatchers: intentionally heap-allocated
    // (never destroyed even during process teardown) so ARC never frees GPU-in-flight Metal 4.1 resources.
    static std::mutex& quarantine_mutex() {
        static auto* m = new std::mutex();
        return *m;
    }
    static std::vector<std::unique_ptr<Impl>>& quarantine_store() {
        static auto* v = new std::vector<std::unique_ptr<Impl>>();
        return *v;
    }
};

DsparkQ4Dispatcher::DsparkQ4Dispatcher() : impl_(std::make_unique<Impl>()) {}

DsparkQ4Dispatcher::~DsparkQ4Dispatcher() {
    close();
}

DsparkPipelineReport DsparkQ4Dispatcher::init(
    const std::string& shader_path,
    const DsparkResidencyPolicy& policy,
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    id<MTL4Compiler> compiler,
    id<MTLSharedEvent> shared_event,
    id<MTLResidencySet> target_residency_set)
{
    DsparkPipelineReport rep{};
    @autoreleasepool {
        if (!impl_) {
            rep.error = "dispatcher has been quarantined after a GPU timeout";
            return rep;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (impl_->ready) {
            rep.ok = true;
            rep.kernel_count = static_cast<uint32_t>(impl_->psos.size());
            return rep;
        }
        if (impl_->quarantined_on_timeout) {
            rep.error = "dispatcher is quarantined after a GPU timeout";
            return rep;
        }

        if (policy.max_slots == 0u || policy.max_slots > kMaxBatch) {
            rep.error = "policy.max_slots must be in [1, " + std::to_string(kMaxBatch) + "]";
            return rep;
        }
        if (policy.ctx_ring_len == 0u || policy.ctx_ring_len > kDsparkCtxRingLen ||
            (policy.ctx_ring_len & (policy.ctx_ring_len - 1u)) != 0u) {
            rep.error = "ctx_ring_len must be a power of two in [1, " + std::to_string(kDsparkCtxRingLen) + "]";
            return rep;
        }
        const uint32_t expected_set_id =
            policy.co_resident_in_set12 ? kDenseHeadDsparkSetId : kDrafterSetId;
        if (policy.residency_set_id != expected_set_id) {
            rep.error = "inconsistent residency policy: co_resident_in_set12=" +
                        std::string(policy.co_resident_in_set12 ? "true" : "false") +
                        " requires residency_set_id=" + std::to_string(expected_set_id) +
                        " (got " + std::to_string(policy.residency_set_id) + ")";
            return rep;
        }

        impl_->policy = policy;

        // Roll back any partially created Metal objects / residency set attachment if init() fails.
        bool init_committed = false;
        struct InitRollbackGuard {
            DsparkQ4Dispatcher::Impl* impl;
            bool* committed;
            ~InitRollbackGuard() {
                if (!*committed) {
                    impl->release_resources_locked();
                }
            }
        } rollback_guard{impl_.get(), &init_committed};

        impl_->device = (device != nil) ? device : MTLCreateSystemDefaultDevice();
        if (impl_->device == nil) {
            rep.error = "MTLCreateSystemDefaultDevice returned nil";
            return rep;
        }

        NSError* err = nil;
        if (queue4 != nil) {
            impl_->queue4 = queue4;
            impl_->owns_queue = false;
        } else {
            impl_->queue4 = [impl_->device newMTL4CommandQueue];
            impl_->owns_queue = true;
        }
        if (impl_->queue4 == nil) {
            rep.error = "failed to create MTL4CommandQueue";
            return rep;
        }

        if (compiler != nil) {
            impl_->compiler = compiler;
            impl_->owns_compiler = false;
        } else {
            MTL4CompilerDescriptor* cd = [MTL4CompilerDescriptor new];
            cd.label = @"v41_dspark_p9_compiler";
            impl_->compiler = [impl_->device newCompilerWithDescriptor:cd error:&err];
            impl_->owns_compiler = true;
        }
        if (impl_->compiler == nil) {
            rep.error = err ? err.localizedDescription.UTF8String : "failed to create MTL4Compiler";
            return rep;
        }

        if (shared_event != nil) {
            impl_->shared_event = shared_event;
            impl_->owns_event = false;
        } else {
            impl_->shared_event = [impl_->device newSharedEvent];
            impl_->owns_event = true;
        }
        if (impl_->shared_event == nil) {
            rep.error = "failed to create MTLSharedEvent";
            return rep;
        }

        if (target_residency_set != nil) {
            impl_->residency_set = target_residency_set;
            impl_->owns_rset = false;
        } else {
            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.label = policy.co_resident_in_set12 ? @"v41_set12_dspark" : @"v41_slot31_dspark";
            rsd.initialCapacity = 64;
            impl_->residency_set = [impl_->device newResidencySetWithDescriptor:rsd error:&err];
            impl_->owns_rset = true;
            if (impl_->residency_set == nil) {
                rep.error = err ? err.localizedDescription.UTF8String : "failed to create MTLResidencySet";
                return rep;
            }
            // UP5-P5 Fix #1 (RT2-D5-15): Remove duplicate [queue4 addResidencySet:] in
            // engine-hosted mode — ResidencyArena::reserve_external_set_slot() owns attachment
            // strictly once (with addResidencySet: BEFORE requestResidency). Only attach directly
            // in standalone self-owned queue mode (no ResidencyArena).
            if (impl_->owns_queue) {
                [impl_->queue4 addResidencySet:impl_->residency_set];
            }
        }

        // 1. Read & preprocess p9_dspark_q4_mtp.metal (resolving canonical #include "../include/..." headers)
        std::ifstream ifs(shader_path);
        if (!ifs.is_open()) {
            rep.error = "unable to open p9 shader: " + shader_path;
            return rep;
        }
        std::ostringstream raw_ss;
        raw_ss << ifs.rdbuf();
        std::unordered_set<std::string> seen;
        std::ostringstream exp_ss;
        const std::string base_dir = std::filesystem::path(shader_path).parent_path().string();
        if (!expand_metal_includes_recursive(raw_ss.str(), base_dir, seen, exp_ss, 0, rep.error)) {
            return rep;
        }
        const std::string expanded = exp_ss.str();

        // 2. Compile via MTL4Compiler under MTLLanguageVersion4_1 + MTLMathModeSafe
        const double t0 = steady_now_ms();
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
        ld.name = @"p9_dspark_q4_mtp";
        ld.source = [NSString stringWithUTF8String:expanded.c_str()];
        ld.options = opts;

        impl_->p9_lib = [impl_->compiler newLibraryWithDescriptor:ld error:&err];
        if (impl_->p9_lib == nil) {
            rep.error = err ? err.localizedDescription.UTF8String : "MTL4Compiler failed on p9_dspark_q4_mtp.metal";
            return rep;
        }

        uint64_t max_tgmem = 0ULL;
        for (const char* kname : kP9KernelNames) {
            MTL4LibraryFunctionDescriptor* fnd = [MTL4LibraryFunctionDescriptor new];
            fnd.library = impl_->p9_lib;
            fnd.name = [NSString stringWithUTF8String:kname];

            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.label = [NSString stringWithUTF8String:kname];
            pd.computeFunctionDescriptor = fnd;
            const bool tpg_mul32 = (std::strcmp(kname, "p9_tier1_dfa_advance_state") != 0);
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = tpg_mul32 ? YES : NO;

            err = nil;
            id<MTLComputePipelineState> pso = [impl_->compiler newComputePipelineStateWithDescriptor:pd
                                                                                 compilerTaskOptions:nil
                                                                                               error:&err];
            if (pso == nil) {
                rep.error = std::string("failed to build PSO ") + kname + ": " +
                            (err ? err.localizedDescription.UTF8String : "unknown");
                return rep;
            }
            const uint64_t tg_b = static_cast<uint64_t>(pso.staticThreadgroupMemoryLength);
            if (tg_b > max_tgmem) max_tgmem = tg_b;
            impl_->psos[kname] = pso;
        }
        rep.compile_ms = steady_now_ms() - t0;
        rep.kernel_count = static_cast<uint32_t>(impl_->psos.size());
        rep.max_static_tgmem_bytes = max_tgmem;

        // 3. Allocate 3-slot Strict 1-CB rotating command allocators, buffers, and argument tables
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            impl_->cmd_allocs[s] = [impl_->device newCommandAllocator];
            impl_->cmd_bufs[s] = [impl_->device newCommandBuffer];
            MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = kV41MaxBufferBindCount;
            err = nil;
            impl_->arg_tables[s] = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
            if (impl_->cmd_allocs[s] == nil || impl_->cmd_bufs[s] == nil || impl_->arg_tables[s] == nil) {
                rep.error = "failed to allocate Strict 1-CB 3-slot ring objects";
                return rep;
            }
        }

        // 4. Allocate resident runtime buffers (dummy, inline YaRN RoPE, DSparkContextCache(128), readout ring, Markov scratch)
        const V41InlineRopeParams rope_params = build_inline_yarn_rope_params();
        const uint64_t ctx_ring_bytes =
            uint64_t(kDsparkNumLayers) * uint64_t(policy.max_slots) *
            uint64_t(policy.ctx_ring_len) * uint64_t(kHeadDim) * sizeof(uint16_t);
        const uint64_t readout_bytes = uint64_t(kNumDescriptorSlots) * sizeof(V41CycleReadout);
        const uint64_t mk_blk_bytes = uint64_t(kP9DsparkMaxReadoutB) * uint64_t(kP9VocabNumBlocks) * sizeof(float);

        impl_->dummy_buf        = alloc_shared_untracked(impl_->device, 256u);
        impl_->inline_rope_buf  = alloc_shared_untracked(impl_->device, sizeof(V41InlineRopeParams), &rope_params);
        impl_->ctx_ring_buf     = alloc_shared_untracked(impl_->device, ctx_ring_bytes);
        impl_->ctx_pos_buf      = alloc_shared_untracked(impl_->device, size_t(policy.max_slots) * sizeof(int32_t));
        impl_->philox_seeds_buf = alloc_shared_untracked(impl_->device, size_t(policy.max_slots) * sizeof(uint64_t));
        impl_->readout_ring_buf = alloc_shared_untracked(impl_->device, readout_bytes);

        const uint64_t mk_x_pad_bytes = 32ULL * uint64_t(kP9DsparkMarkovRank) * sizeof(uint16_t);
        const uint64_t mk_params_bytes = uint64_t(Impl::kMkParamsRingCapacity) * 256ULL;
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            impl_->mk_x_pad_bufs[s]       = alloc_shared_untracked(impl_->device, mk_x_pad_bytes);
            impl_->mk_blk_val_bufs[s]     = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_blk_idx_bufs[s]     = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_blk_se_bufs[s]      = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_blk_gmax_bufs[s]    = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_blk_gidx_bufs[s]    = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_blk_sval_bufs[s]    = alloc_shared_untracked(impl_->device, mk_blk_bytes);
            impl_->mk_params_ring_bufs[s] = alloc_shared_untracked(impl_->device, mk_params_bytes);
            impl_->mk_params_cursors[s]   = 0u;
        }

        // Initialize deterministic non-zero Philox seeds per slot
        auto* seeds = static_cast<uint64_t*>(impl_->philox_seeds_buf.contents);
        for (uint32_t sl = 0u; sl < policy.max_slots; ++sl) {
            seeds[sl] = 0x9E3779B97F4A7C15ULL ^ (uint64_t(sl + 1u) * 0xBF58476D1CE4E5B9ULL);
        }

        std::vector<std::pair<id<MTLBuffer>, uint64_t>> init_bufs = {
            {impl_->dummy_buf, 256u},
            {impl_->inline_rope_buf, sizeof(V41InlineRopeParams)},
            {impl_->ctx_ring_buf, ctx_ring_bytes},
            {impl_->ctx_pos_buf, uint64_t(policy.max_slots) * sizeof(int32_t)},
            {impl_->philox_seeds_buf, uint64_t(policy.max_slots) * sizeof(uint64_t)},
            {impl_->readout_ring_buf, readout_bytes},
        };
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            init_bufs.push_back({impl_->mk_x_pad_bufs[s], mk_x_pad_bytes});
            init_bufs.push_back({impl_->mk_blk_val_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_blk_idx_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_blk_se_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_blk_gmax_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_blk_gidx_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_blk_sval_bufs[s], mk_blk_bytes});
            init_bufs.push_back({impl_->mk_params_ring_bufs[s], mk_params_bytes});
        }
        if (p9_enable_streamk_env()) {
            impl_->mk_streamk_part_buf = alloc_shared_untracked(impl_->device, kP9MkQ8StreamKPartialBytes);
            init_bufs.push_back({impl_->mk_streamk_part_buf, kP9MkQ8StreamKPartialBytes});
        }
        const uint64_t o56_c_vals_bytes   = uint64_t(kP9O56MaxRows) * uint64_t(kO56MaxChunks) * uint64_t(kO56KMax) * sizeof(float);
        const uint64_t o56_c_ids_bytes    = uint64_t(kP9O56MaxRows) * uint64_t(kO56MaxChunks) * uint64_t(kO56KMax) * sizeof(uint32_t);
        const uint64_t o56_c_hdr_bytes    = uint64_t(kP9O56MaxRows) * uint64_t(kO56MaxChunks) * sizeof(O56ChunkHdr);
        const uint64_t o56_sp_tgt_bytes   = uint64_t(kP9O56MaxRows) * sizeof(O56SparseSupport64);
        const uint64_t o56_sp_drf_bytes   = uint64_t(kP9DsparkMaxReadoutB) * 8ULL * sizeof(O56SparseSupport64);
        const uint64_t radik_st_tgt_bytes = uint64_t(kP9O56MaxRows) * sizeof(P9RadikStatus);
        const uint64_t radik_st_drf_bytes = uint64_t(kP9DsparkMaxReadoutB) * 8ULL * sizeof(P9RadikStatus);
        const uint64_t radik_zm_tgt_bytes = uint64_t(kP9O56MaxRows) * sizeof(float);
        const uint64_t radik_zm_drf_bytes = uint64_t(kP9DsparkMaxReadoutB) * 8ULL * sizeof(float);
        impl_->o56_c_vals_buf          = alloc_shared_untracked(impl_->device, o56_c_vals_bytes);
        impl_->o56_c_ids_buf           = alloc_shared_untracked(impl_->device, o56_c_ids_bytes);
        impl_->o56_c_hdr_buf           = alloc_shared_untracked(impl_->device, o56_c_hdr_bytes);
        impl_->o56_sp_target_buf       = alloc_shared_untracked(impl_->device, o56_sp_tgt_bytes);
        impl_->o56_sp_draft_buf        = alloc_shared_untracked(impl_->device, o56_sp_drf_bytes);
        impl_->radik_status_target_buf = alloc_shared_untracked(impl_->device, radik_st_tgt_bytes);
        impl_->radik_status_draft_buf  = alloc_shared_untracked(impl_->device, radik_st_drf_bytes);
        impl_->radik_zmax_target_buf   = alloc_shared_untracked(impl_->device, radik_zm_tgt_bytes);
        impl_->radik_zmax_draft_buf    = alloc_shared_untracked(impl_->device, radik_zm_drf_bytes);
        init_bufs.push_back({impl_->o56_c_vals_buf, o56_c_vals_bytes});
        init_bufs.push_back({impl_->o56_c_ids_buf, o56_c_ids_bytes});
        init_bufs.push_back({impl_->o56_c_hdr_buf, o56_c_hdr_bytes});
        init_bufs.push_back({impl_->o56_sp_target_buf, o56_sp_tgt_bytes});
        init_bufs.push_back({impl_->o56_sp_draft_buf, o56_sp_drf_bytes});
        init_bufs.push_back({impl_->radik_status_target_buf, radik_st_tgt_bytes});
        init_bufs.push_back({impl_->radik_status_draft_buf, radik_st_drf_bytes});
        init_bufs.push_back({impl_->radik_zmax_target_buf, radik_zm_tgt_bytes});
        init_bufs.push_back({impl_->radik_zmax_draft_buf, radik_zm_drf_bytes});
        for (const auto& [b, sz] : init_bufs) {
            if (b == nil || !impl_->attach_locked(b, sz, rep.error)) {
                if (rep.error.empty()) rep.error = "failed to allocate/attach runtime DSpark buffer";
                return rep;
            }
        }

        // 5. Populate canonical DsparkWeightPtrs (512 B)
        std::memset(&impl_->weights, 0, sizeof(impl_->weights));
        impl_->weights.dspark_ctx_ring_ptr    = static_cast<uint64_t>(impl_->ctx_ring_buf.gpuAddress);
        impl_->weights.dspark_ctx_pos_ptr     = static_cast<uint64_t>(impl_->ctx_pos_buf.gpuAddress);
        impl_->weights.philox_seed_ptr        = static_cast<uint64_t>(impl_->philox_seeds_buf.gpuAddress);
        impl_->weights.cycle_readout_ring_ptr = static_cast<uint64_t>(impl_->readout_ring_buf.gpuAddress);
        impl_->weights.num_mtp_layers         = kDsparkNumLayers;
        impl_->weights.num_mtp_experts        = policy.mtp_num_experts[0];
        impl_->weights.dspark_num_experts_per_layer[0] = static_cast<uint16_t>(policy.mtp_num_experts[0]);
        impl_->weights.dspark_num_experts_per_layer[1] = static_cast<uint16_t>(policy.mtp_num_experts[1]);
        impl_->weights.dspark_num_experts_per_layer[2] = static_cast<uint16_t>(policy.mtp_num_experts[2]);
        impl_->weights.dspark_num_experts_per_layer[3] = 0u;
        impl_->weights.mtp_topk               = kDsparkTopK;
        impl_->weights.ctx_ring_len           = policy.ctx_ring_len;
        impl_->weights.max_tokens_tn          = policy.max_tokens_tn;
        impl_->weights.residency_set_id       = policy.residency_set_id;
        impl_->weights.draft_head_mode        = policy.draft_head_mode;
        impl_->weights.flags =
            (policy.co_resident_in_set12 ? 1u : 0u) |
            (1u << 1) | // bit1: ALWAYS update DSparkContextCache(128) on K=0 bypass!
            (policy.use_mxfp4_draft_head ? 0u : (1u << 2));
        impl_->weights.mtp_c4_base_w13[0] = kDsparkMtp0C4BaseW13;
        impl_->weights.mtp_c4_base_w13[1] = kDsparkMtp1C4BaseW13;
        impl_->weights.mtp_c4_base_w13[2] = kDsparkMtp2C4BaseW13;
        impl_->weights.mtp_c4_base_w2[0]  = kDsparkMtp0C4BaseW2;
        impl_->weights.mtp_c4_base_w2[1]  = kDsparkMtp1C4BaseW2;
        impl_->weights.mtp_c4_base_w2[2]  = kDsparkMtp2C4BaseW2;

        impl_->ready = true;
        init_committed = true;
        rep.ok = true;
        return rep;
    }
}

bool DsparkQ4Dispatcher::upload_q8_markov_weights(
    const DsparkQ8AffineG64Packed& q8_head,
    const uint16_t* mk_embed_bf16,
    uint32_t vocab_size,
    uint32_t markov_rank,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_q8_markov_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready || !mk_embed_bf16) {
            error_out = "upload_q8_markov_weights: dispatcher not ready or null embed ptr";
            return false;
        }
        const uint64_t emb_bytes = uint64_t(vocab_size) * uint64_t(markov_rank) * sizeof(uint16_t);
        const uint64_t w_bytes = uint64_t(q8_head.q8_w.size());
        const uint64_t sb_bytes = uint64_t(q8_head.q8_sb.size()) * sizeof(uint16_t);

        id<MTLBuffer> b_emb = alloc_shared_untracked(impl_->device, emb_bytes, mk_embed_bf16);
        id<MTLBuffer> b_w   = alloc_shared_untracked(impl_->device, w_bytes, q8_head.q8_w.data());
        id<MTLBuffer> b_sb  = alloc_shared_untracked(impl_->device, sb_bytes, q8_head.q8_sb.data());
        if (b_emb == nil || b_w == nil || b_sb == nil) {
            error_out = "upload_q8_markov_weights: buffer allocation failed";
            return false;
        }
        if (!impl_->attach_locked(b_emb, emb_bytes, error_out) ||
            !impl_->attach_locked(b_w, w_bytes, error_out) ||
            !impl_->attach_locked(b_sb, sb_bytes, error_out)) {
            return false;
        }
        impl_->mk_embed_buf = b_emb;
        impl_->mk_q8_w_buf  = b_w;
        impl_->mk_q8_sb_buf = b_sb;
        impl_->weights.q8_markov_head_w = static_cast<uint64_t>(b_w.gpuAddress);
        impl_->weights.q8_markov_head_s = static_cast<uint64_t>(b_sb.gpuAddress);
        impl_->weights.q8_markov_head_b = static_cast<uint64_t>(b_sb.gpuAddress); // interleaved bfloat2
        return true;
    }
}

bool DsparkQ4Dispatcher::upload_q4_draft_head_weights(
    const DsparkQ4AffineG32Packed& q4_head,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_q4_draft_head_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready) {
            error_out = "upload_q4_draft_head_weights: dispatcher not ready";
            return false;
        }
        const uint64_t w_bytes = uint64_t(q4_head.q4_w.size());
        const uint64_t sb_bytes = uint64_t(q4_head.q4_sb.size()) * sizeof(uint16_t);
        id<MTLBuffer> b_w  = alloc_shared_untracked(impl_->device, w_bytes, q4_head.q4_w.data());
        id<MTLBuffer> b_sb = alloc_shared_untracked(impl_->device, sb_bytes, q4_head.q4_sb.data());
        if (b_w == nil || b_sb == nil) {
            error_out = "upload_q4_draft_head_weights: buffer allocation failed";
            return false;
        }
        if (!impl_->attach_locked(b_w, w_bytes, error_out) ||
            !impl_->attach_locked(b_sb, sb_bytes, error_out)) {
            return false;
        }
        impl_->draft_q4_w_buf  = b_w;
        impl_->draft_q4_sb_buf = b_sb;
        impl_->weights.q4_draft_head_w = static_cast<uint64_t>(b_w.gpuAddress);
        impl_->weights.q4_draft_head_s = static_cast<uint64_t>(b_sb.gpuAddress);
        impl_->weights.q4_draft_head_b = static_cast<uint64_t>(b_sb.gpuAddress);
        impl_->weights.flags |= (1u << 2);
        return true;
    }
}

bool DsparkQ4Dispatcher::upload_mxfp4_draft_head_weights(
    const DsparkMxfp4G32Packed& mx4_head,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_mxfp4_draft_head_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready) {
            error_out = "upload_mxfp4_draft_head_weights: dispatcher not ready";
            return false;
        }
        const uint64_t w_bytes = uint64_t(mx4_head.fp4_w.size());
        const uint64_t s_bytes = uint64_t(mx4_head.scales_ue8m0.size());
        id<MTLBuffer> b_w = alloc_shared_untracked(impl_->device, w_bytes, mx4_head.fp4_w.data());
        id<MTLBuffer> b_s = alloc_shared_untracked(impl_->device, s_bytes, mx4_head.scales_ue8m0.data());
        if (b_w == nil || b_s == nil) {
            error_out = "upload_mxfp4_draft_head_weights: buffer allocation failed";
            return false;
        }
        if (!impl_->attach_locked(b_w, w_bytes, error_out) ||
            !impl_->attach_locked(b_s, s_bytes, error_out)) {
            return false;
        }
        impl_->draft_mx4_w_buf = b_w;
        impl_->draft_mx4_s_buf = b_s;
        impl_->weights.q4_draft_head_w = static_cast<uint64_t>(b_w.gpuAddress);
        impl_->weights.q4_draft_head_s = static_cast<uint64_t>(b_s.gpuAddress);
        impl_->weights.q4_draft_head_b = 0ULL; // MXFP4 has no affine bias (dummy_buf used at bind time!)
        impl_->weights.flags &= ~(1u << 2);
        return true;
    }
}

bool DsparkQ4Dispatcher::upload_int4b_g128_draft_head_weights(
    const DsparkInt4bG128Packed& i4_head,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_int4b_g128_draft_head_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready) {
            error_out = "upload_int4b_g128_draft_head_weights: dispatcher not ready";
            return false;
        }
        const uint64_t w_bytes = uint64_t(i4_head.q4_w.size());
        const uint64_t sb_bytes = uint64_t(i4_head.q4_sb.size()) * sizeof(uint16_t);
        id<MTLBuffer> b_w  = alloc_shared_untracked(impl_->device, w_bytes, i4_head.q4_w.data());
        id<MTLBuffer> b_sb = alloc_shared_untracked(impl_->device, sb_bytes, i4_head.q4_sb.data());
        if (b_w == nil || b_sb == nil) {
            error_out = "upload_int4b_g128_draft_head_weights: buffer allocation failed";
            return false;
        }
        if (!impl_->attach_locked(b_w, w_bytes, error_out) ||
            !impl_->attach_locked(b_sb, sb_bytes, error_out)) {
            return false;
        }
        impl_->draft_i4_g128_w_buf  = b_w;
        impl_->draft_i4_g128_sb_buf = b_sb;
        impl_->weights.q4_draft_head_w = static_cast<uint64_t>(b_w.gpuAddress);
        impl_->weights.q4_draft_head_s = static_cast<uint64_t>(b_sb.gpuAddress);
        impl_->weights.q4_draft_head_b = static_cast<uint64_t>(b_sb.gpuAddress);
        impl_->weights.draft_head_mode = kDraftHeadInt4bG128FullVocab;
        impl_->weights.flags |= (1u << 2);
        return true;
    }
}

bool DsparkQ4Dispatcher::upload_mtp_q3_stage_c_weights(
    const DsparkQ3G64AffineOptClipPacked& q3_mat,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_mtp_q3_stage_c_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready) {
            error_out = "upload_mtp_q3_stage_c_weights: dispatcher not ready";
            return false;
        }
        const uint64_t w_bytes = uint64_t(q3_mat.q3_w.size()) * sizeof(uint32_t);
        const uint64_t m_bytes = uint64_t(q3_mat.q3_meta.size());
        id<MTLBuffer> b_w = alloc_shared_untracked(impl_->device, w_bytes, q3_mat.q3_w.data());
        id<MTLBuffer> b_m = alloc_shared_untracked(impl_->device, m_bytes, q3_mat.q3_meta.data());
        if (b_w == nil || b_m == nil) {
            error_out = "upload_mtp_q3_stage_c_weights: buffer allocation failed";
            return false;
        }
        if (!impl_->attach_locked(b_w, w_bytes, error_out) ||
            !impl_->attach_locked(b_m, m_bytes, error_out)) {
            return false;
        }
        impl_->mtp_q3_w_buf = b_w;
        impl_->mtp_q3_meta_buf = b_m;
        return true;
    }
}

bool DsparkQ4Dispatcher::upload_confidence_head_weights(
    const uint16_t* conf_proj_bf16,
    uint32_t in_dim,
    std::string& error_out)
{
    @autoreleasepool {
        if (!impl_) {
            error_out = "upload_confidence_head_weights: dispatcher quarantined";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->ready || !conf_proj_bf16 || in_dim != kP9DsparkConfInDim) {
            error_out = "upload_confidence_head_weights: invalid args (expected in_dim=5376)";
            return false;
        }
        const uint64_t bytes = uint64_t(in_dim) * sizeof(uint16_t);
        id<MTLBuffer> b = alloc_shared_untracked(impl_->device, bytes, conf_proj_bf16);
        if (b == nil || !impl_->attach_locked(b, bytes, error_out)) {
            if (error_out.empty()) error_out = "upload_confidence_head_weights: allocation failed";
            return false;
        }
        impl_->conf_proj_w_buf = b;
        impl_->weights.conf_head_proj_w = static_cast<uint64_t>(b.gpuAddress);
        return true;
    }
}

bool DsparkQ4Dispatcher::attach_allocation(id<MTLAllocation> alloc, uint64_t bytes, std::string& error_out) {
    if (!impl_) {
        error_out = "attach_allocation: dispatcher quarantined";
        return false;
    }
    Impl::ScopedHbPause hb_pause(impl_.get());
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready) {
        error_out = "attach_allocation: dispatcher not ready";
        return false;
    }
    return impl_->attach_locked(alloc, bytes, error_out);
}

bool DsparkQ4Dispatcher::upload_tier1_dfa_table(
    uint32_t num_states,
    const uint32_t* state_bitmasks_u32,
    size_t state_bitmasks_words,
    const uint32_t* row_offsets_u32,
    size_t row_offsets_count,
    const uint32_t* trans_tok_ids_u32,
    const uint16_t* trans_next_states_u16,
    size_t num_edges,
    const uint16_t* default_next_u16,
    size_t default_next_count,
    const uint8_t* accepting_u8,
    size_t accepting_count,
    std::string& error_out)
{
    if (!impl_ || !impl_->ready) {
        error_out = "DsparkQ4Dispatcher not initialized";
        return false;
    }
    if (num_states == 0u || num_states > kP9Tier1DfaMaxStates) {
        error_out = "Tier-1 GPU DFA requires 1 <= num_states <= 256 (got " + std::to_string(num_states) + ")";
        return false;
    }
    const size_t min_mask_words = size_t(num_states) * size_t(kP9GrammarWordsPerRow);
    if (state_bitmasks_u32 == nullptr || state_bitmasks_words < min_mask_words ||
        row_offsets_u32 == nullptr || row_offsets_count < size_t(num_states) + 1u ||
        default_next_u16 == nullptr || default_next_count < size_t(num_states) ||
        accepting_u8 == nullptr || accepting_count < size_t(num_states)) {
        error_out = "Invalid/undersized Tier-1 GPU DFA input arrays";
        return false;
    }
    if (num_edges > size_t(UINT32_MAX)) {
        error_out = "Tier-1 GPU DFA num_edges exceeds UINT32_MAX";
        return false;
    }
    if (num_edges > 0u && (trans_tok_ids_u32 == nullptr || trans_next_states_u16 == nullptr)) {
        error_out = "Tier-1 GPU DFA CSR edge arrays must be non-null when num_edges > 0";
        return false;
    }
    for (uint32_t s = 0u; s < num_states; ++s) {
        const uint32_t lo = row_offsets_u32[s];
        const uint32_t hi = row_offsets_u32[s + 1u];
        if (lo > hi || size_t(hi) > num_edges) {
            error_out = "Tier-1 GPU DFA row_offsets_u32 must be monotonic and <= num_edges";
            return false;
        }
        for (uint32_t e = lo; hi > lo && e < hi - 1u; ++e) {
            if (trans_tok_ids_u32[e] >= trans_tok_ids_u32[e + 1u]) {
                error_out = "Tier-1 GPU DFA trans_tok_ids_u32 must be strictly ascending per state";
                return false;
            }
        }
    }

    Impl::ScopedHbPause hb_pause(impl_.get());
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto detach_buf = [&](id<MTLBuffer> old_buf, uint64_t old_len) {
        if (old_buf == nil) return;
        id<MTLAllocation> old_alloc = old_buf;
        if (impl_->residency_set != nil) {
            [impl_->residency_set removeAllocation:old_alloc];
            [impl_->residency_set commit];
        }
        auto it = std::find(impl_->owned_allocs.begin(), impl_->owned_allocs.end(), old_alloc);
        if (it != impl_->owned_allocs.end()) {
            impl_->owned_allocs.erase(it);
        }
        impl_->attached_dspark_bytes = (impl_->attached_dspark_bytes >= old_len)
            ? (impl_->attached_dspark_bytes - old_len)
            : 0ULL;
    };

    struct DfaBufSpec {
        id<MTLBuffer> __strong* slot;
        size_t bytes;
        const void* src;
        size_t src_bytes;
    };

    const size_t copy_mask_bytes = std::min(state_bitmasks_words * sizeof(uint32_t), size_t(kP9Tier1DfaBitmaskBytes));
    const size_t row_off_bytes = (size_t(kP9Tier1DfaMaxStates) + 1u) * sizeof(uint32_t);
    const size_t tok_bytes = std::max<size_t>(num_edges * sizeof(uint32_t), 256u);
    const size_t nxt_bytes = std::max<size_t>(num_edges * sizeof(uint16_t), 256u);
    const size_t def_bytes = size_t(kP9Tier1DfaMaxStates) * sizeof(uint16_t);
    const size_t acc_bytes = size_t(kP9Tier1DfaMaxStates) * sizeof(uint8_t);
    const size_t slot_st_bytes = size_t(kMaxBatch) * sizeof(uint32_t);
    const size_t active_mask_bytes = size_t(kP9DsparkMaxReadoutB) * size_t(kP9GrammarWordsPerRow) * sizeof(uint32_t);

    const std::array<DfaBufSpec, 8> specs = {{
        {&impl_->dfa_bitmasks_buf, kP9Tier1DfaBitmaskBytes, state_bitmasks_u32, copy_mask_bytes},
        {&impl_->dfa_row_offsets_buf, row_off_bytes, row_offsets_u32, (size_t(num_states) + 1u) * sizeof(uint32_t)},
        {&impl_->dfa_trans_tok_buf, tok_bytes, trans_tok_ids_u32, num_edges * sizeof(uint32_t)},
        {&impl_->dfa_trans_next_buf, nxt_bytes, trans_next_states_u16, num_edges * sizeof(uint16_t)},
        {&impl_->dfa_default_next_buf, def_bytes, default_next_u16, size_t(num_states) * sizeof(uint16_t)},
        {&impl_->dfa_accepting_buf, acc_bytes, accepting_u8, size_t(num_states) * sizeof(uint8_t)},
        {&impl_->dfa_slot_states_buf, slot_st_bytes, nullptr, 0u},
        {&impl_->dfa_active_bitmask_buf, active_mask_bytes, nullptr, 0u},
    }};

    std::array<id<MTLBuffer>, specs.size()> pending_bufs{};
    std::array<uint64_t, specs.size()> pending_bytes{};
    auto rollback_pending = [&](size_t count) {
        for (size_t j = 0; j < count; ++j) {
            if (pending_bufs[j] != nil) {
                detach_buf(pending_bufs[j], pending_bytes[j]);
                pending_bufs[j] = nil;
            }
        }
        if (impl_->dfa_num_states == 0u) {
            impl_->dfa_num_edges = 0u;
        }
    };
    for (size_t i = 0; i < specs.size(); ++i) {
        id<MTLBuffer> cur = *specs[i].slot;
        if (cur == nil || cur.length < specs[i].bytes) {
            id<MTLBuffer> nb = alloc_shared_untracked(impl_->device, specs[i].bytes, nullptr);
            if (nb == nil) {
                error_out = "Failed allocating Tier-1 GPU DFA Metal buffer";
                rollback_pending(i);
                return false;
            }
            const uint64_t nb_bytes = uint64_t(nb.length);
            if (!impl_->attach_locked(nb, nb_bytes, error_out)) {
                rollback_pending(i);
                return false;
            }
            pending_bufs[i] = nb;
            pending_bytes[i] = nb_bytes;
        }
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        if (pending_bufs[i] != nil) {
            id<MTLBuffer> old_buf = *specs[i].slot;
            if (old_buf != nil) {
                detach_buf(old_buf, uint64_t(old_buf.length));
            }
            *specs[i].slot = pending_bufs[i];
            pending_bufs[i] = nil;
        }
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        id<MTLBuffer> slot = *specs[i].slot;
        std::memset(slot.contents, 0, slot.length);
        if (specs[i].src != nullptr && specs[i].src_bytes > 0u) {
            std::memcpy(slot.contents, specs[i].src, std::min(specs[i].src_bytes, size_t(slot.length)));
        }
    }
    auto* def_ptr = static_cast<uint16_t*>(impl_->dfa_default_next_buf.contents);
    for (uint32_t s = num_states; s < kP9Tier1DfaMaxStates; ++s) {
        def_ptr[s] = kP9Tier1DfaNoEdge;
    }
    impl_->dfa_num_states = num_states;
    impl_->dfa_num_edges = static_cast<uint32_t>(num_edges);
    return true;
}

void DsparkQ4Dispatcher::clear_tier1_dfa_table() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->dfa_num_states = 0u;
    impl_->dfa_num_edges = 0u;
}

bool DsparkQ4Dispatcher::has_tier1_dfa_table() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->dfa_num_states > 0u && impl_->dfa_bitmasks_buf != nil;
}

uint32_t DsparkQ4Dispatcher::tier1_dfa_num_states() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->dfa_num_states;
}

uint64_t DsparkQ4Dispatcher::tier1_dfa_bitmask_bytes() const noexcept {
    return uint64_t(kP9Tier1DfaBitmaskBytes);
}

bool DsparkQ4Dispatcher::set_tier1_dfa_slot_states(
    const uint16_t* active_slots,
    const uint32_t* states,
    size_t count,
    std::string& error_out)
{
    if (!impl_ || impl_->dfa_slot_states_buf == nil) {
        error_out = "Tier-1 GPU DFA slot state buffer not allocated";
        return false;
    }
    if (count > 0u && (active_slots == nullptr || states == nullptr)) {
        error_out = "set_tier1_dfa_slot_states: null pointer";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto* dst = static_cast<uint32_t*>(impl_->dfa_slot_states_buf.contents);
    for (size_t i = 0u; i < count; ++i) {
        if (active_slots[i] >= kMaxBatch) {
            error_out = "set_tier1_dfa_slot_states: slot_id out of range";
            return false;
        }
        dst[active_slots[i]] = states[i];
    }
    return true;
}

bool DsparkQ4Dispatcher::read_tier1_dfa_slot_states(
    const uint16_t* active_slots,
    size_t count,
    std::vector<uint32_t>& states_out,
    std::string& error_out) const
{
    states_out.clear();
    if (!impl_ || impl_->dfa_slot_states_buf == nil) {
        error_out = "Tier-1 GPU DFA slot state buffer not allocated";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto* src = static_cast<const uint32_t*>(impl_->dfa_slot_states_buf.contents);
    states_out.resize(count);
    for (size_t i = 0u; i < count; ++i) {
        if (active_slots[i] >= kMaxBatch) {
            error_out = "read_tier1_dfa_slot_states: slot_id out of range";
            states_out.clear();
            return false;
        }
        states_out[i] = src[active_slots[i]];
    }
    return true;
}

uint64_t DsparkQ4Dispatcher::tier1_dfa_slot_states_gpu_addr() const noexcept {
    if (!impl_ || impl_->dfa_slot_states_buf == nil) return 0ULL;
    return static_cast<uint64_t>(impl_->dfa_slot_states_buf.gpuAddress);
}

uint64_t DsparkQ4Dispatcher::tier1_dfa_active_bitmask_gpu_addr() const noexcept {
    if (!impl_ || impl_->dfa_active_bitmask_buf == nil) return 0ULL;
    return static_cast<uint64_t>(impl_->dfa_active_bitmask_buf.gpuAddress);
}

bool DsparkQ4Dispatcher::encode_tier1_dfa_fill_bitmask(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t slot_ids_addr,
    uint64_t out_bitmask_addr,
    const P9Tier1DfaStepParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->dfa_num_states == 0u || impl_->dfa_slot_states_buf == nil ||
        impl_->dfa_bitmasks_buf == nil || out_bitmask_addr == 0ULL ||
        slot_ids_addr == 0ULL || params_gpu_addr == 0ULL ||
        params.B == 0u || params.B > kP9DsparkMaxReadoutB) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_tier1_dfa_fill_bitmask"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:impl_->dfa_slot_states_buf.gpuAddress atIndex:0];
    [at setAddress:slot_ids_addr atIndex:1];
    [at setAddress:impl_->dfa_bitmasks_buf.gpuAddress atIndex:2];
    [at setAddress:out_bitmask_addr atIndex:3];
    [at setAddress:params_gpu_addr atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(params.B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_tier1_dfa_advance_state(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t slot_ids_addr,
    uint64_t out_tok_addr,
    const P9Tier1DfaStepParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->dfa_num_states == 0u || impl_->dfa_slot_states_buf == nil ||
        impl_->dfa_bitmasks_buf == nil || impl_->dfa_row_offsets_buf == nil ||
        impl_->dfa_trans_tok_buf == nil || impl_->dfa_trans_next_buf == nil ||
        impl_->dfa_default_next_buf == nil || slot_ids_addr == 0ULL ||
        out_tok_addr == 0ULL || params_gpu_addr == 0ULL || params.B == 0u) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_tier1_dfa_advance_state"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:impl_->dfa_slot_states_buf.gpuAddress atIndex:0];
    [at setAddress:slot_ids_addr atIndex:1];
    [at setAddress:out_tok_addr atIndex:2];
    [at setAddress:impl_->dfa_bitmasks_buf.gpuAddress atIndex:3];
    [at setAddress:impl_->dfa_row_offsets_buf.gpuAddress atIndex:4];
    [at setAddress:impl_->dfa_trans_tok_buf.gpuAddress atIndex:5];
    [at setAddress:impl_->dfa_trans_next_buf.gpuAddress atIndex:6];
    [at setAddress:impl_->dfa_default_next_buf.gpuAddress atIndex:7];
    [at setAddress:params_gpu_addr atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(params.B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_o56_p9x_exact(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t gmask_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    uint64_t out_sp_addr,
    const O56P9Params& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.num_rows > kP9O56MaxRows ||
        params.V == 0u || (params.sample_markov != 0u && params.step >= params.k_steps) ||
        params.top_k == 0u || params.top_k > kO56KMax ||
        logits_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        out_sp_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    const uint32_t S = (params.V + kO56ChunkSize - 1u) / kO56ChunkSize;
    if (S == 0u || S > kO56MaxChunks) return false;
    id<MTLComputePipelineState> p_scan = impl_->psos["o56_p9x_scan"];
    id<MTLComputePipelineState> p_fin  = impl_->psos["o56_p9x_finish"];
    if (p_scan == nil || p_fin == nil) return false;

    [enc setComputePipelineState:p_scan];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:1];
    [at setAddress:impl_->o56_c_vals_buf.gpuAddress atIndex:2];
    [at setAddress:impl_->o56_c_ids_buf.gpuAddress atIndex:3];
    [at setAddress:impl_->o56_c_hdr_buf.gpuAddress atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(S, params.num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_fin];
    [at setAddress:impl_->o56_c_vals_buf.gpuAddress atIndex:0];
    [at setAddress:impl_->o56_c_ids_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->o56_c_hdr_buf.gpuAddress atIndex:2];
    [at setAddress:logits_addr atIndex:3];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:4];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:5];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:6];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:7];
    [at setAddress:out_tok_addr atIndex:8];
    [at setAddress:out_lse_addr atIndex:9];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:10];
    [at setAddress:out_sp_addr atIndex:11];
    [at setAddress:params_gpu_addr atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_tg_k25_exact(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t gmask_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    uint64_t out_sp_addr,
    const O56P9Params& params,
    uint64_t params_gpu_addr)
{
    assert(kTrackGK25SV * params.top_k <= 2048u);
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.num_rows > kP9O56MaxRows ||
        params.V == 0u || (params.sample_markov != 0u && params.step >= params.k_steps) ||
        params.top_k == 0u || params.top_k > kTrackGK25MaxK ||
        (kTrackGK25SV * params.top_k) > 2048u ||
        logits_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        out_sp_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> p_scan = impl_->psos["p9_tg_k25_scan"];
    id<MTLComputePipelineState> p_fin  = impl_->psos["p9_tg_k25_finish"];
    if (p_scan == nil || p_fin == nil) return false;

    [enc setComputePipelineState:p_scan];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:1];
    [at setAddress:impl_->o56_c_vals_buf.gpuAddress atIndex:2];
    [at setAddress:impl_->o56_c_ids_buf.gpuAddress atIndex:3];
    [at setAddress:impl_->o56_c_hdr_buf.gpuAddress atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(kTrackGK25SV, params.num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_fin];
    [at setAddress:impl_->o56_c_vals_buf.gpuAddress atIndex:0];
    [at setAddress:impl_->o56_c_ids_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->o56_c_hdr_buf.gpuAddress atIndex:2];
    [at setAddress:logits_addr atIndex:3];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:4];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:5];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:6];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:7];
    [at setAddress:out_tok_addr atIndex:8];
    [at setAddress:out_lse_addr atIndex:9];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:10];
    [at setAddress:out_sp_addr atIndex:11];
    [at setAddress:params_gpu_addr atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_radik_topp_exact(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t gmask_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    const P9RadikParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.num_rows > kP9O56MaxRows ||
        params.V == 0u || (params.sample_markov != 0u && params.step >= params.k_steps) ||
        logits_addr == 0ULL || out_tok_addr == 0ULL ||
        out_lse_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    const bool is_draft = (params.sample_markov != 0u);
    if (is_draft && uint64_t(params.step + 1u) * uint64_t(params.num_rows) > uint64_t(kP9DsparkMaxReadoutB) * 8ULL) {
        return false;
    }
    id<MTLBuffer> st_buf = is_draft ? impl_->radik_status_draft_buf : impl_->radik_status_target_buf;
    id<MTLBuffer> zm_buf = is_draft ? impl_->radik_zmax_draft_buf : impl_->radik_zmax_target_buf;
    if (st_buf == nil || zm_buf == nil) return false;
    const uint64_t slot_off = is_draft ? (uint64_t(params.step) * uint64_t(params.num_rows)) : 0ULL;
    const uint64_t st_addr = st_buf.gpuAddress + slot_off * sizeof(P9RadikStatus);
    const uint64_t zm_addr = zm_buf.gpuAddress + slot_off * sizeof(float);

    id<MTLComputePipelineState> p_sel = impl_->psos["p9_radik_topp_select"];
    id<MTLComputePipelineState> p_fin = impl_->psos["p9_radik_topp_finish"];
    if (p_sel == nil || p_fin == nil) return false;

    [enc setComputePipelineState:p_sel];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:1];
    [at setAddress:st_addr atIndex:2];
    [at setAddress:zm_addr atIndex:3];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_fin];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->safe_addr(gmask_addr) atIndex:1];
    [at setAddress:st_addr atIndex:2];
    [at setAddress:zm_addr atIndex:3];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:4];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:5];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:6];
    [at setAddress:out_tok_addr atIndex:7];
    [at setAddress:out_lse_addr atIndex:8];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:9];
    [at setAddress:params_gpu_addr atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_verify_reject_sample_sparse(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t draft_tokens_addr,
    uint64_t target_sp_addr,
    uint64_t draft_sp_addr,
    uint64_t seq_offsets_addr,
    uint64_t active_slots_addr,
    uint64_t slot_pos_before_addr,
    uint64_t conf_logits_step0_addr,
    uint64_t accepted_nodes_addr,
    uint64_t accepted_counts_addr,
    uint64_t next_draft_seed_tok_addr,
    const P9VerifyRejectParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.B == 0u ||
        target_sp_addr == 0ULL || draft_sp_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_verify_reject_sample_sparse"];
    if (pso == nil) return false;
    auto* ring = static_cast<V41CycleReadout*>(impl_->readout_ring_buf.contents);
    ring[params.cycle_slot % kNumDescriptorSlots].status_flags = 0u;

    [enc setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(draft_tokens_addr) atIndex:0];
    [at setAddress:target_sp_addr atIndex:1];
    [at setAddress:draft_sp_addr atIndex:2];
    [at setAddress:impl_->safe_addr(seq_offsets_addr) atIndex:3];
    [at setAddress:impl_->safe_addr(active_slots_addr) atIndex:4];
    [at setAddress:impl_->safe_addr(slot_pos_before_addr) atIndex:5];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:6];
    [at setAddress:impl_->safe_addr(conf_logits_step0_addr) atIndex:7];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:8];
    [at setAddress:impl_->safe_addr(accepted_nodes_addr) atIndex:9];
    [at setAddress:impl_->safe_addr(accepted_counts_addr) atIndex:10];
    [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:11];
    [at setAddress:impl_->safe_addr(next_draft_seed_tok_addr) atIndex:12];
    [at setAddress:params_gpu_addr atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(params.B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::has_o56_uncertified_rows(bool is_draft, uint32_t row_count) const {
    if (!impl_) return false;
    id<MTLBuffer> buf = is_draft ? impl_->o56_sp_draft_buf : impl_->o56_sp_target_buf;
    if (buf == nil) return false;
    const uint32_t max_r = is_draft ? (kP9DsparkMaxReadoutB * 8u) : kP9O56MaxRows;
    const uint32_t n = std::min(row_count, max_r);
    const auto* sp = static_cast<const O56SparseSupport64*>(buf.contents);
    for (uint32_t i = 0u; i < n; ++i) {
        if ((sp[i].flags & kO56FlagUncertified) != 0u) return true;
    }
    return false;
}

bool DsparkQ4Dispatcher::has_radik_uncertified_rows(uint32_t row_count, bool is_draft) const {
    if (!impl_) return false;
    id<MTLBuffer> buf = is_draft ? impl_->radik_status_draft_buf : impl_->radik_status_target_buf;
    if (buf == nil) return false;
    const uint32_t max_r = is_draft ? (kP9DsparkMaxReadoutB * 8u) : kP9O56MaxRows;
    const uint32_t n = std::min(row_count, max_r);
    const auto* st = static_cast<const P9RadikStatus*>(buf.contents);
    for (uint32_t i = 0u; i < n; ++i) {
        if ((st[i].flags & kO56FlagUncertified) != 0u || st[i].overflow_count != 0u) return true;
    }
    return false;
}

void DsparkQ4Dispatcher::clear_p01_status_buffers(bool clear_draft) {
    if (!impl_ || impl_->in_flight_count > 0u) return;
    if (impl_->o56_sp_target_buf != nil) {
        auto* sp = static_cast<O56SparseSupport64*>(impl_->o56_sp_target_buf.contents);
        for (uint32_t i = 0u; i < kP9O56MaxRows; ++i) {
            sp[i].flags = 0u;
            sp[i].count = 0u;
        }
    }
    if (clear_draft && impl_->o56_sp_draft_buf != nil) {
        auto* sp = static_cast<O56SparseSupport64*>(impl_->o56_sp_draft_buf.contents);
        for (uint32_t i = 0u; i < kP9DsparkMaxReadoutB * 8u; ++i) {
            sp[i].flags = 0u;
            sp[i].count = 0u;
        }
    }
    if (impl_->radik_status_target_buf != nil) {
        std::memset(impl_->radik_status_target_buf.contents, 0, impl_->radik_status_target_buf.length);
    }
    if (impl_->radik_status_draft_buf != nil) {
        std::memset(impl_->radik_status_draft_buf.contents, 0, impl_->radik_status_draft_buf.length);
    }
}

id<MTLBuffer> DsparkQ4Dispatcher::o56_target_support_buffer() const {
    return impl_ ? impl_->o56_sp_target_buf : nil;
}

id<MTLBuffer> DsparkQ4Dispatcher::o56_draft_support_buffer() const {
    return impl_ ? impl_->o56_sp_draft_buf : nil;
}

id<MTLBuffer> DsparkQ4Dispatcher::radik_status_buffer() const {
    return impl_ ? impl_->radik_status_target_buf : nil;
}

id<MTLBuffer> DsparkQ4Dispatcher::radik_draft_status_buffer() const {
    return impl_ ? impl_->radik_status_draft_buf : nil;
}

// ---- Low-level Metal 4.1 Encoders (R10: ZERO NULL MTL4ArgumentTable addresses;
//      all mandatory & flag-enabled addresses explicitly validated non-zero!) ----

bool DsparkQ4Dispatcher::encode_append_context(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t kv_raw_gpu_addr,
    uint64_t kv_norm_w_gpu_addr,
    uint64_t slot_ids_gpu_addr,
    uint64_t row_offsets_gpu_addr,
    const P9AppendCtxParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.B == 0u || params.max_rows_per_slot == 0u ||
        kv_raw_gpu_addr == 0ULL || slot_ids_gpu_addr == 0ULL ||
        row_offsets_gpu_addr == 0ULL || params_gpu_addr == 0ULL ||
        (params.skip_norm_rope_quant == 0u && kv_norm_w_gpu_addr == 0ULL)) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_append_context"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:kv_raw_gpu_addr atIndex:0];
    // kv_norm_w_gpu_addr is genuinely unused only when skip_norm_rope_quant != 0u (R10 dummy_buf guard)
    [at setAddress:impl_->safe_addr(kv_norm_w_gpu_addr) atIndex:1];
    [at setAddress:impl_->inline_rope_buf.gpuAddress atIndex:2];
    [at setAddress:impl_->ctx_ring_buf.gpuAddress atIndex:3];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:4];
    [at setAddress:slot_ids_gpu_addr atIndex:5];
    [at setAddress:row_offsets_gpu_addr atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(params.max_rows_per_slot, params.B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_advance_ctx_pos(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t slot_ids_gpu_addr,
    uint64_t row_offsets_gpu_addr,
    const P9AppendCtxParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.B == 0u ||
        slot_ids_gpu_addr == 0ULL || row_offsets_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_advance_ctx_pos"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:0];
    [at setAddress:slot_ids_gpu_addr atIndex:1];
    [at setAddress:row_offsets_gpu_addr atIndex:2];
    [at setAddress:params_gpu_addr atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((params.B + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_attn_mid_norm_rope_quant(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t qa_in_addr,
    uint64_t kv_in_addr,
    uint64_t q_norm_w_addr,
    uint64_t kv_norm_w_addr,
    uint64_t tok_pos_addr,
    uint64_t qr_out_addr,
    uint64_t draft_kv_out_addr,
    const P9AttnMidParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.t_n == 0u || params.t_n > kDsparkMaxTokensTn ||
        qa_in_addr == 0ULL || kv_in_addr == 0ULL || q_norm_w_addr == 0ULL ||
        kv_norm_w_addr == 0ULL || tok_pos_addr == 0ULL || qr_out_addr == 0ULL ||
        draft_kv_out_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_attn_mid_norm_rope_quant"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:qa_in_addr atIndex:0];
    [at setAddress:kv_in_addr atIndex:1];
    [at setAddress:q_norm_w_addr atIndex:2];
    [at setAddress:kv_norm_w_addr atIndex:3];
    [at setAddress:impl_->inline_rope_buf.gpuAddress atIndex:4];
    [at setAddress:tok_pos_addr atIndex:5];
    [at setAddress:qr_out_addr atIndex:6];
    [at setAddress:draft_kv_out_addr atIndex:7];
    [at setAddress:params_gpu_addr atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(params.t_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_sliding_window_attn(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t q_in_addr,
    uint64_t draft_kv_addr,
    uint64_t attn_sink_addr,
    uint64_t slot_ids_addr,
    uint64_t tok_to_batch_addr,
    uint64_t tok_pos_addr,
    uint64_t row_offsets_addr,
    uint64_t oq_out_addr,
    const P9SlidingAttnParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.t_n == 0u || params.t_n > kDsparkMaxTokensTn ||
        q_in_addr == 0ULL || draft_kv_addr == 0ULL || attn_sink_addr == 0ULL ||
        slot_ids_addr == 0ULL || tok_to_batch_addr == 0ULL || tok_pos_addr == 0ULL ||
        row_offsets_addr == 0ULL || oq_out_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    const bool use_swa_5x = (params.B >= kDsparkSwa5xMinB) && (params.t_n == params.B * kDraftMaxNeural);
    id<MTLComputePipelineState> pso = impl_->psos[
        use_swa_5x ? "p9_dspark_swa_5x_bm16_nax" : "p9_dspark_sliding_window_attn_nax"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:q_in_addr atIndex:0];
    [at setAddress:impl_->ctx_ring_buf.gpuAddress atIndex:1];
    [at setAddress:draft_kv_addr atIndex:2];
    [at setAddress:attn_sink_addr atIndex:3];
    [at setAddress:impl_->inline_rope_buf.gpuAddress atIndex:4];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:5];
    [at setAddress:slot_ids_addr atIndex:6];
    [at setAddress:tok_to_batch_addr atIndex:7];
    [at setAddress:tok_pos_addr atIndex:8];
    [at setAddress:row_offsets_addr atIndex:9];
    [at setAddress:oq_out_addr atIndex:10];
    [at setAddress:params_gpu_addr atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(4, use_swa_5x ? params.B : params.t_n, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_draft_head_q4_g32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t x_addr,
    uint64_t out_logits_addr,
    uint64_t blk_val_addr,
    uint64_t blk_idx_addr,
    uint64_t blk_se_addr,
    uint64_t out_argmax_addr,
    uint64_t out_lse_addr,
    const P9DraftHeadParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->draft_q4_w_buf == nil || impl_->draft_q4_sb_buf == nil ||
        params.M == 0u || params.M > kP9DsparkDraftMaxM || params.n_blocks == 0u ||
        x_addr == 0ULL || blk_val_addr == 0ULL || blk_idx_addr == 0ULL || blk_se_addr == 0ULL ||
        out_argmax_addr == 0ULL || out_lse_addr == 0ULL || params_gpu_addr == 0ULL ||
        (params.emit_logits != 0u && out_logits_addr == 0ULL)) {
        return false;
    }
    id<MTLComputePipelineState> p_gemv  =
        impl_->psos[(params.M <= 16u && params.n_blocks == kP9VocabNumBlocks)
                        ? "p9_draft_head_q4_g32_gemv"
                        : "p9_draft_head_q4_g32_bm64_bn64_3acc"];
    id<MTLComputePipelineState> p_final = impl_->psos["p9_draft_head_argmax_lse_final"];
    if (p_gemv == nil || p_final == nil) return false;

    [enc setComputePipelineState:p_gemv];
    [at setAddress:x_addr atIndex:0];
    [at setAddress:impl_->draft_q4_w_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->draft_q4_sb_buf.gpuAddress atIndex:2];
    // out_logits_addr is genuinely unused only when emit_logits == 0u
    [at setAddress:impl_->safe_addr(out_logits_addr) atIndex:3];
    [at setAddress:blk_val_addr atIndex:4];
    [at setAddress:blk_idx_addr atIndex:5];
    [at setAddress:blk_se_addr atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_final];
    [at setAddress:blk_val_addr atIndex:0];
    [at setAddress:blk_idx_addr atIndex:1];
    [at setAddress:blk_se_addr atIndex:2];
    [at setAddress:out_argmax_addr atIndex:3];
    [at setAddress:out_lse_addr atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_draft_head_mxfp4_g32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t x_addr,
    uint64_t out_logits_addr,
    uint64_t blk_val_addr,
    uint64_t blk_idx_addr,
    uint64_t blk_se_addr,
    uint64_t out_argmax_addr,
    uint64_t out_lse_addr,
    const P9DraftHeadParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->draft_mx4_w_buf == nil || impl_->draft_mx4_s_buf == nil ||
        params.M == 0u || params.M > kP9DsparkDraftMaxM || params.n_blocks == 0u ||
        x_addr == 0ULL || blk_val_addr == 0ULL || blk_idx_addr == 0ULL || blk_se_addr == 0ULL ||
        out_argmax_addr == 0ULL || out_lse_addr == 0ULL || params_gpu_addr == 0ULL ||
        (params.emit_logits != 0u && out_logits_addr == 0ULL)) {
        return false;
    }
    id<MTLComputePipelineState> p_gemv  =
        impl_->psos[(params.M <= 16u && params.n_blocks == kP9VocabNumBlocks)
                        ? "p9_draft_head_mxfp4_g32_gemv"
                        : "p9_draft_head_mxfp4_g32_bm64_bn64_3acc"];
    id<MTLComputePipelineState> p_final = impl_->psos["p9_draft_head_argmax_lse_final"];
    if (p_gemv == nil || p_final == nil) return false;

    [enc setComputePipelineState:p_gemv];
    [at setAddress:x_addr atIndex:0];
    [at setAddress:impl_->draft_mx4_w_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->draft_mx4_s_buf.gpuAddress atIndex:2];
    // out_logits_addr is genuinely unused only when emit_logits == 0u
    [at setAddress:impl_->safe_addr(out_logits_addr) atIndex:3];
    [at setAddress:blk_val_addr atIndex:4];
    [at setAddress:blk_idx_addr atIndex:5];
    [at setAddress:blk_se_addr atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_final];
    [at setAddress:blk_val_addr atIndex:0];
    [at setAddress:blk_idx_addr atIndex:1];
    [at setAddress:blk_se_addr atIndex:2];
    [at setAddress:out_argmax_addr atIndex:3];
    [at setAddress:out_lse_addr atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_draft_head_int4b_shared(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint32_t group_size,
    uint64_t w_int4b_addr,
    uint64_t sw_kmaj_addr,
    uint64_t bw_kmaj_addr,
    uint64_t x_addr,
    uint64_t out_logits_addr,
    uint64_t blk_val_addr,
    uint64_t blk_idx_addr,
    uint64_t blk_se_addr,
    uint64_t out_argmax_addr,
    uint64_t out_lse_addr,
    const P9DraftHeadParams& params,
    uint64_t params_gpu_addr)
{
    const bool use_bm64 = (params.M > 16u);
    const uint32_t expected_blocks = use_bm64 ? (params.N / kP9VocabBlockN64) : kP9VocabNumBlocks;
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        (group_size != 32u && group_size != 64u && group_size != 128u) ||
        w_int4b_addr == 0ULL || sw_kmaj_addr == 0ULL || bw_kmaj_addr == 0ULL ||
        params.M == 0u || params.M > kP9DsparkDraftMaxM || params.n_blocks != expected_blocks ||
        x_addr == 0ULL || blk_val_addr == 0ULL || blk_idx_addr == 0ULL || blk_se_addr == 0ULL ||
        out_argmax_addr == 0ULL || out_lse_addr == 0ULL || params_gpu_addr == 0ULL ||
        (params.emit_logits != 0u && out_logits_addr == 0ULL)) {
        return false;
    }
    const char* kname = use_bm64
        ? ((group_size == 32u) ? "p9_draft_head_int4b_shared_g32_bm64_bn64_3acc"
         : ((group_size == 64u) ? "p9_draft_head_int4b_shared_g64_bm64_bn64_3acc"
                                : "p9_draft_head_int4b_shared_g128_bm64_bn64_3acc"))
        : ((group_size == 32u) ? "p9_draft_head_int4b_g32_gemv"
         : ((group_size == 64u) ? "p9_draft_head_int4b_g64_gemv"
                                : "p9_draft_head_int4b_g128_gemv"));
    id<MTLComputePipelineState> p_gemv  = impl_->psos[kname];
    id<MTLComputePipelineState> p_final = impl_->psos["p9_draft_head_argmax_lse_final"];
    if (p_gemv == nil || p_final == nil) return false;

    [enc setComputePipelineState:p_gemv];
    [at setAddress:x_addr atIndex:0];
    [at setAddress:w_int4b_addr atIndex:1];
    [at setAddress:sw_kmaj_addr atIndex:2];
    [at setAddress:bw_kmaj_addr atIndex:3];
    [at setAddress:impl_->safe_addr(out_logits_addr) atIndex:4];
    [at setAddress:blk_val_addr atIndex:5];
    [at setAddress:blk_idx_addr atIndex:6];
    [at setAddress:blk_se_addr atIndex:7];
    [at setAddress:params_gpu_addr atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_final];
    [at setAddress:blk_val_addr atIndex:0];
    [at setAddress:blk_idx_addr atIndex:1];
    [at setAddress:blk_se_addr atIndex:2];
    [at setAddress:out_argmax_addr atIndex:3];
    [at setAddress:out_lse_addr atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_draft_head_int4b_g128(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t x_addr,
    uint64_t out_logits_addr,
    uint64_t blk_val_addr,
    uint64_t blk_idx_addr,
    uint64_t blk_se_addr,
    uint64_t out_argmax_addr,
    uint64_t out_lse_addr,
    const P9DraftHeadParams& params,
    uint64_t params_gpu_addr,
    uint32_t tile_kind)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->draft_i4_g128_w_buf == nil || impl_->draft_i4_g128_sb_buf == nil ||
        params.M == 0u || params.M > kP9DsparkDraftMaxM || params.n_blocks == 0u ||
        x_addr == 0ULL || blk_val_addr == 0ULL || blk_idx_addr == 0ULL || blk_se_addr == 0ULL ||
        out_argmax_addr == 0ULL || out_lse_addr == 0ULL || params_gpu_addr == 0ULL ||
        (params.emit_logits != 0u && out_logits_addr == 0ULL)) {
        return false;
    }
    const char* kname = "p9_draft_head_int4b_g128_bm64_bn64_3acc";
    if (tile_kind == kDraftTileBM64BN32_3Acc) {
        kname = "p9_draft_head_int4b_g128_bm64_bn32_3acc";
    } else if (tile_kind == kDraftTileBM32BN64_5Acc) {
        kname = "p9_draft_head_int4b_g128_bm32_bn64_5acc";
    }
    id<MTLComputePipelineState> p_gemm  = impl_->psos[kname];
    id<MTLComputePipelineState> p_final = impl_->psos["p9_draft_head_argmax_lse_final"];
    if (p_gemm == nil || p_final == nil) return false;

    [enc setComputePipelineState:p_gemm];
    [at setAddress:x_addr atIndex:0];
    [at setAddress:impl_->draft_i4_g128_w_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->draft_i4_g128_sb_buf.gpuAddress atIndex:2];
    [at setAddress:impl_->safe_addr(out_logits_addr) atIndex:3];
    [at setAddress:blk_val_addr atIndex:4];
    [at setAddress:blk_idx_addr atIndex:5];
    [at setAddress:blk_se_addr atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:p_final];
    [at setAddress:blk_val_addr atIndex:0];
    [at setAddress:blk_idx_addr atIndex:1];
    [at setAddress:blk_se_addr atIndex:2];
    [at setAddress:out_argmax_addr atIndex:3];
    [at setAddress:out_lse_addr atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

void DsparkQ4Dispatcher::reset_markov_params_cursor(uint32_t slot) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const uint32_t s = slot % kNumDescriptorSlots;
    impl_->active_slot = s;
    impl_->mk_params_cursors[s] = 0u;
}

bool DsparkQ4Dispatcher::encode_f32_to_f16_clamped(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t src_f32_addr,
    uint64_t dst_f16_addr,
    const P9F32ToF16Params& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.count == 0u || src_f32_addr == 0ULL || dst_f16_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_f32_to_f16_clamped"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:src_f32_addr atIndex:0];
    [at setAddress:dst_f16_addr atIndex:1];
    [at setAddress:params_gpu_addr atIndex:2];
    const uint32_t tgs = (params.count + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_mtp_q3_g64_gemv(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t x_f32_addr,
    uint64_t y_f32_addr,
    const P9MtpQ3GemvParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->mtp_q3_w_buf == nil || impl_->mtp_q3_meta_buf == nil ||
        params.M == 0u || params.N == 0u || params.K == 0u || (params.K % 64u) != 0u ||
        x_f32_addr == 0ULL || y_f32_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_mtp_q3_g64_gemv"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:x_f32_addr atIndex:0];
    [at setAddress:impl_->mtp_q3_w_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->mtp_q3_meta_buf.gpuAddress atIndex:2];
    [at setAddress:y_f32_addr atIndex:3];
    [at setAddress:params_gpu_addr atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((params.N + 7u) / 8u, params.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_markov_q8_chain(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t base_pl_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    uint64_t mk_embed_hist_addr,
    uint32_t B,
    uint32_t k_steps,
    bool is_stochastic,
    float inv_temp,
    uint64_t cycle_id,
    bool save_embed_hist,
    bool force_nax_for_b12,
    uint64_t slot_ids_addr,
    bool write_combined_logits,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint32_t min_tokens_to_keep,
    uint32_t vocab_size)
{
    const uint32_t eff_V = (vocab_size > 0u) ? vocab_size : kVocabSize;
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        impl_->mk_q8_w_buf == nil || impl_->mk_q8_sb_buf == nil || impl_->mk_embed_buf == nil ||
        B == 0u || B > kP9DsparkMaxReadoutB || k_steps == 0u || k_steps > kDraftMaxNeural ||
        base_pl_addr == 0ULL || cur_tok_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        (save_embed_hist && mk_embed_hist_addr == 0ULL) ||
        (is_stochastic && (out_logp_addr == 0ULL || slot_ids_addr == 0ULL))) {
        return false;
    }
    const bool use_filtered_stoch =
        is_stochastic &&
        ((top_p > 0.0f && top_p < 1.0f) || (top_k > 0u && top_k < eff_V) || (min_p > 0.0f && min_p <= 1.0f));
    const uint32_t slot = impl_->active_slot % kNumDescriptorSlots;
    const uint32_t slots_needed = use_filtered_stoch ? (2u * k_steps) : k_steps;
    if (impl_->mk_params_cursors[slot] + slots_needed > Impl::kMkParamsRingCapacity) {
        return false;
    }

    id<MTLComputePipelineState> p_gather = impl_->psos["p9_mk8_gather_embed"];
    id<MTLComputePipelineState> p_main = nil;
    id<MTLComputePipelineState> p_final = nil;
    if (is_stochastic) {
        // UP2-P10: Restore B <= 2 T > 0 Q8 GEMV fast path alongside NAX MarkovHead
        p_main  = (B <= 2u && !force_nax_for_b12)
            ? impl_->psos["p9_mk_q8_gemv_b12_stoch"]
            : impl_->psos["p9_mk_q8_nax_32x128_8sg_16k_stoch"];
        // Standardize base_pl uniformly on FP32 float* (restores NP-9 -1/EmptyMask BOS-0 protection!)
        p_final = impl_->psos[use_filtered_stoch ? "p9_filter_logits_row" : "p9_mk8_stoch_final"];
    } else if (B <= 2u && !force_nax_for_b12) {
        p_main  = impl_->psos["p9_mk_q8_gemv_b12_fused"];
        p_final = impl_->psos["p9_mk8_argmax_lse_final"];
    } else {
        p_main  = impl_->psos["p9_mk_q8_nax_32x128_8sg_16k_fused"];
        p_final = impl_->psos["p9_mk8_argmax_lse_final"];
    }
    if (p_gather == nil || p_main == nil || p_final == nil) return false;

    const uint32_t base_slot = impl_->mk_params_cursors[slot];
    impl_->mk_params_cursors[slot] += slots_needed;

    id<MTLBuffer> mk_x_pad_buf = impl_->mk_x_pad_bufs[slot];
    id<MTLBuffer> mk_blk_val_buf = impl_->mk_blk_val_bufs[slot];
    id<MTLBuffer> mk_blk_idx_buf = impl_->mk_blk_idx_bufs[slot];
    id<MTLBuffer> mk_blk_se_buf = impl_->mk_blk_se_bufs[slot];
    id<MTLBuffer> mk_blk_gmax_buf = impl_->mk_blk_gmax_bufs[slot];
    id<MTLBuffer> mk_blk_gidx_buf = impl_->mk_blk_gidx_bufs[slot];
    id<MTLBuffer> mk_blk_sval_buf = impl_->mk_blk_sval_bufs[slot];
    id<MTLBuffer> mk_params_ring_buf = impl_->mk_params_ring_bufs[slot];

    uint8_t* params_cpu = static_cast<uint8_t*>(mk_params_ring_buf.contents);
    const uint64_t params_gpu_base = static_cast<uint64_t>(mk_params_ring_buf.gpuAddress);

    for (uint32_t s = 0u; s < k_steps; ++s) {
        P9MarkovParams mp{};
        mp.B               = B;
        mp.N               = kVocabSize;
        mp.K               = kP9DsparkMarkovRank;
        mp.step            = s;
        mp.k_steps         = k_steps;
        mp.n_blocks        = kP9VocabNumBlocks;
        mp.save_embed_hist = save_embed_hist ? 1u : 0u;
        // Filtered stochastic ALWAYS needs combined logits written back to base_pl!
        mp.is_stochastic   = is_stochastic ? ((write_combined_logits || use_filtered_stoch) ? 3u : 1u) : 0u;
        mp.inv_temp        = is_stochastic ? inv_temp : 1.0f;
        mp.max_slots       = impl_->policy.max_slots;
        mp.cycle_id        = cycle_id;
        const size_t p_idx = size_t(base_slot + (use_filtered_stoch ? (2u * s) : s));
        std::memcpy(params_cpu + p_idx * 256u, &mp, sizeof(mp));
        const uint64_t pa = params_gpu_base + uint64_t(p_idx) * 256ULL;

        // 1. Gather prev token embedding into X_pad[32, 256]
        [enc setComputePipelineState:p_gather];
        [at setAddress:cur_tok_addr atIndex:0];
        [at setAddress:impl_->mk_embed_buf.gpuAddress atIndex:1];
        [at setAddress:mk_x_pad_buf.gpuAddress atIndex:2];
        // mk_embed_hist_addr is genuinely unused only when !save_embed_hist
        [at setAddress:impl_->safe_addr(mk_embed_hist_addr) atIndex:3];
        [at setAddress:pa atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 2. Full-vocab Q8 g64 MarkovHead + base_pl + block reduction
        [enc setComputePipelineState:p_main];
        [at setAddress:mk_x_pad_buf.gpuAddress atIndex:0];
        [at setAddress:impl_->mk_q8_w_buf.gpuAddress atIndex:1];
        [at setAddress:impl_->mk_q8_sb_buf.gpuAddress atIndex:2];
        [at setAddress:base_pl_addr atIndex:3];
        if (is_stochastic) {
            [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:4];
            [at setAddress:slot_ids_addr atIndex:5];
            [at setAddress:mk_blk_val_buf.gpuAddress atIndex:6];
            [at setAddress:mk_blk_se_buf.gpuAddress atIndex:7];
            [at setAddress:mk_blk_gmax_buf.gpuAddress atIndex:8];
            [at setAddress:mk_blk_gidx_buf.gpuAddress atIndex:9];
            [at setAddress:mk_blk_sval_buf.gpuAddress atIndex:10];
            [at setAddress:pa atIndex:11];
        } else {
            [at setAddress:mk_blk_val_buf.gpuAddress atIndex:4];
            [at setAddress:mk_blk_idx_buf.gpuAddress atIndex:5];
            [at setAddress:mk_blk_se_buf.gpuAddress atIndex:6];
            [at setAddress:pa atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(kP9VocabNumBlocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 3. Final block reduction OR exact in-place top_p/min_p/top_k filter + Philox sample!
        [enc setComputePipelineState:p_final];
        if (use_filtered_stoch) {
            P9FilterLogitsParams fp{};
            fp.cycle_id           = cycle_id;
            fp.num_rows           = B;
            fp.V                  = eff_V;
            fp.step               = s;
            fp.k_steps            = k_steps;
            fp.top_k              = top_k;
            fp.min_tokens_to_keep = std::max<uint32_t>(1u, min_tokens_to_keep);
            fp.max_slots          = impl_->policy.max_slots;
            fp.sample_markov      = 1u;
            fp.inv_temp           = inv_temp;
            fp.top_p              = top_p;
            fp.min_p              = min_p;
            fp.flags              = kP9FilterFlagWriteReadoutEmptyMask;
            fp.cycle_slot         = slot;
            const size_t fp_idx = p_idx + 1u;
            std::memcpy(params_cpu + fp_idx * 256u, &fp, sizeof(fp));
            const uint64_t fpa = params_gpu_base + uint64_t(fp_idx) * 256ULL;
            [at setAddress:base_pl_addr atIndex:0];
            [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
            [at setAddress:slot_ids_addr atIndex:2];
            [at setAddress:cur_tok_addr atIndex:3];
            [at setAddress:out_tok_addr atIndex:4];
            [at setAddress:out_lse_addr atIndex:5];
            [at setAddress:out_logp_addr atIndex:6];
            [at setAddress:fpa atIndex:7];
            [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:8];
            [at setAddress:impl_->dummy_buf.gpuAddress atIndex:9];
            [at setAddress:impl_->dummy_buf.gpuAddress atIndex:10];
        } else if (is_stochastic) {
            [at setAddress:mk_blk_val_buf.gpuAddress atIndex:0];
            [at setAddress:mk_blk_se_buf.gpuAddress atIndex:1];
            [at setAddress:mk_blk_gmax_buf.gpuAddress atIndex:2];
            [at setAddress:mk_blk_gidx_buf.gpuAddress atIndex:3];
            [at setAddress:mk_blk_sval_buf.gpuAddress atIndex:4];
            [at setAddress:cur_tok_addr atIndex:5];
            [at setAddress:out_tok_addr atIndex:6];
            [at setAddress:out_lse_addr atIndex:7];
            [at setAddress:out_logp_addr atIndex:8];
            [at setAddress:pa atIndex:9];
        } else {
            [at setAddress:mk_blk_val_buf.gpuAddress atIndex:0];
            [at setAddress:mk_blk_idx_buf.gpuAddress atIndex:1];
            [at setAddress:mk_blk_se_buf.gpuAddress atIndex:2];
            [at setAddress:cur_tok_addr atIndex:3];
            [at setAddress:out_tok_addr atIndex:4];
            [at setAddress:out_lse_addr atIndex:5];
            [at setAddress:pa atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }
    return true;
}

bool DsparkQ4Dispatcher::encode_filter_logits_row(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    const P9FilterLogitsParams& params,
    uint64_t params_gpu_addr,
    uint64_t grammar_bitmask_addr,
    uint64_t grammar_row_active_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.V == 0u ||
        logits_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    if ((params.flags & kP9FilterFlagApplyBitmask) != 0u && grammar_bitmask_addr == 0ULL) {
        return false;
    }
    if ((params.flags & kP9FilterFlagUseRowActive) != 0u && grammar_row_active_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_filter_logits_row"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:2];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:3];
    [at setAddress:out_tok_addr atIndex:4];
    [at setAddress:out_lse_addr atIndex:5];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:8];
    [at setAddress:impl_->safe_addr(grammar_bitmask_addr) atIndex:9];
    [at setAddress:impl_->safe_addr(grammar_row_active_addr) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_filter_logits_v2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    uint64_t grammar_bitmask_addr,
    uint64_t blk_max_raw_addr,
    uint64_t blk_se_raw_addr,
    const P9FilterLogitsParams& params,
    const P9FilterV2ExtParams& ext,
    uint64_t params_gpu_addr,
    uint64_t ext_gpu_addr,
    uint64_t sparse_ids_addr,
    uint64_t sparse_z_addr,
    uint64_t sparse_cnt_addr,
    uint32_t* out_mode)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.num_rows > Impl::kP9V2MaxRows || params.V == 0u ||
        logits_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        params_gpu_addr == 0ULL || ext_gpu_addr == 0ULL) {
        return false;
    }

    // Lazily allocate & attach v2 scratch buffers on first invocation (zero Set 12 impact when unused)
    if (impl_->v2_row_states_buf == nil) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->v2_row_states_buf == nil) {
            const uint64_t v2_row_bytes   = uint64_t(Impl::kP9V2MaxRows) * sizeof(P9FilterV2RowState);
            const uint64_t v2_skey_bytes  = uint64_t(Impl::kP9V2MaxShardSlots) * 256ULL * sizeof(uint32_t);
            const uint64_t v2_sstat_bytes = uint64_t(Impl::kP9V2MaxShardSlots) * 4ULL * sizeof(float);
            const uint64_t v2_rhist_bytes = uint64_t(Impl::kP9V2MaxRows) * 1024ULL * sizeof(uint32_t);
            const uint64_t v2_sp_bytes    = uint64_t(Impl::kP9V2SparseMaxRows) * uint64_t(kP9MaxSparseK) * sizeof(uint32_t);
            const uint64_t v2_spcnt_bytes = uint64_t(Impl::kP9V2SparseMaxRows) * sizeof(uint32_t);
            impl_->v2_row_states_buf  = alloc_shared_untracked(impl_->device, v2_row_bytes);
            impl_->v2_shard_keys_buf  = alloc_shared_untracked(impl_->device, v2_skey_bytes);
            impl_->v2_shard_ids_buf   = alloc_shared_untracked(impl_->device, v2_skey_bytes);
            impl_->v2_shard_stats_buf = alloc_shared_untracked(impl_->device, v2_sstat_bytes);
            impl_->v2_radix_hist_buf  = alloc_shared_untracked(impl_->device, v2_rhist_bytes);
            impl_->v2_sparse_ids_buf  = alloc_shared_untracked(impl_->device, v2_sp_bytes);
            impl_->v2_sparse_z_buf    = alloc_shared_untracked(impl_->device, v2_sp_bytes);
            impl_->v2_sparse_cnt_buf  = alloc_shared_untracked(impl_->device, v2_spcnt_bytes);
            if (impl_->v2_sparse_cnt_buf != nil && impl_->v2_sparse_cnt_buf.contents != nullptr) {
                auto* cnt_p = static_cast<uint32_t*>(impl_->v2_sparse_cnt_buf.contents);
                for (uint32_t i = 0u; i < Impl::kP9V2SparseMaxRows; ++i) cnt_p[i] = kSparseOverflowSentinel;
            }
            const std::pair<id<MTLBuffer>, uint64_t> bufs[] = {
                {impl_->v2_row_states_buf, v2_row_bytes},
                {impl_->v2_shard_keys_buf, v2_skey_bytes},
                {impl_->v2_shard_ids_buf, v2_skey_bytes},
                {impl_->v2_shard_stats_buf, v2_sstat_bytes},
                {impl_->v2_radix_hist_buf, v2_rhist_bytes},
                {impl_->v2_sparse_ids_buf, v2_sp_bytes},
                {impl_->v2_sparse_z_buf, v2_sp_bytes},
                {impl_->v2_sparse_cnt_buf, v2_spcnt_bytes},
            };
            std::string aerr;
            for (const auto& [b, sz] : bufs) {
                if (b == nil || !impl_->attach_locked(b, sz, aerr)) {
                    impl_->v2_row_states_buf = nil;
                    return false;
                }
            }
        }
    }

    const uint64_t sp_ids = (sparse_ids_addr != 0ULL) ? sparse_ids_addr : static_cast<uint64_t>(impl_->v2_sparse_ids_buf.gpuAddress);
    const uint64_t sp_z   = (sparse_z_addr   != 0ULL) ? sparse_z_addr   : static_cast<uint64_t>(impl_->v2_sparse_z_buf.gpuAddress);
    const uint64_t sp_cnt = (sparse_cnt_addr != 0ULL) ? sparse_cnt_addr : static_cast<uint64_t>(impl_->v2_sparse_cnt_buf.gpuAddress);
    const uint64_t bm_addr = impl_->safe_addr(grammar_bitmask_addr);

    const bool force_t1 = (params.flags & kP9FilterFlagForceTier1) != 0u;
    const bool force_t2 = (params.flags & kP9FilterFlagForceTier2) != 0u;
    const bool can_k_fast = (params.top_k >= 1u && params.top_k <= kP9Tier1MaxTopK &&
                             params.min_tokens_to_keep <= kP9Tier1MaxTopK);
    const bool can_tier0 = can_k_fast && !force_t1 && !force_t2 &&
                           ((params.flags & kP9FilterFlagValidUnscaledBlkStats) != 0u) &&
                           (blk_max_raw_addr != 0ULL && blk_se_raw_addr != 0ULL) &&
                           (ext.n_blocks > 0u && ext.n_blocks <= kP9Tier0MaxBlocks2048) &&
                           (ext.blk_n == 64u || ext.blk_n == 128u);
    const bool can_tier1 = can_k_fast && !force_t2 &&
                           (ext.n_splits >= 1u && ext.n_splits <= kP9Tier1MaxSplits) &&
                           (uint64_t(params.num_rows) * uint64_t(ext.n_splits) <= Impl::kP9V2MaxShardSlots);

    if (can_tier0) {
        id<MTLComputePipelineState> pso = impl_->psos["p9_filter_v2_tier0_blockmax"];
        if (pso == nil) return false;
        if (out_mode) *out_mode = kP9FilterModeTier0;
        [enc setComputePipelineState:pso];
        [at setAddress:logits_addr atIndex:0];
        [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
        [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:2];
        [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:3];
        [at setAddress:out_tok_addr atIndex:4];
        [at setAddress:out_lse_addr atIndex:5];
        [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:6];
        [at setAddress:params_gpu_addr atIndex:7];
        [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:8];
        [at setAddress:bm_addr atIndex:9];
        [at setAddress:blk_max_raw_addr atIndex:10];
        [at setAddress:blk_se_raw_addr atIndex:11];
        [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:12];
        [at setAddress:sp_ids atIndex:13];
        [at setAddress:sp_z atIndex:14];
        [at setAddress:sp_cnt atIndex:15];
        [at setAddress:ext_gpu_addr atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    if (can_tier1) {
        id<MTLComputePipelineState> p1 = impl_->psos["p9_filter_v2_tier1_splitv_topk"];
        id<MTLComputePipelineState> p2 = impl_->psos["p9_filter_v2_tier1_merge_sample"];
        if (p1 == nil || p2 == nil) return false;
        if (out_mode) *out_mode = kP9FilterModeTier1;
        [enc setComputePipelineState:p1];
        [at setAddress:logits_addr atIndex:0];
        [at setAddress:impl_->v2_shard_keys_buf.gpuAddress atIndex:1];
        [at setAddress:impl_->v2_shard_ids_buf.gpuAddress atIndex:2];
        [at setAddress:impl_->v2_shard_stats_buf.gpuAddress atIndex:3];
        [at setAddress:bm_addr atIndex:4];
        [at setAddress:params_gpu_addr atIndex:5];
        [at setAddress:ext_gpu_addr atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ext.n_splits, params.num_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:p2];
        [at setAddress:logits_addr atIndex:0];
        [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
        [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:2];
        [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:3];
        [at setAddress:out_tok_addr atIndex:4];
        [at setAddress:out_lse_addr atIndex:5];
        [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:6];
        [at setAddress:params_gpu_addr atIndex:7];
        [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:8];
        [at setAddress:impl_->v2_shard_keys_buf.gpuAddress atIndex:10];
        [at setAddress:impl_->v2_shard_ids_buf.gpuAddress atIndex:11];
        [at setAddress:impl_->v2_shard_stats_buf.gpuAddress atIndex:12];
        [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:13];
        [at setAddress:sp_ids atIndex:14];
        [at setAddress:sp_z atIndex:15];
        [at setAddress:sp_cnt atIndex:16];
        [at setAddress:ext_gpu_addr atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }

    // Tier 2: Complete 4-stage 2^40 radix + df64 inv_z40 + Cody-Waite deg-10 df64_exp
    id<MTLComputePipelineState> t2_p1 = impl_->psos["p9_filter_v2_tier2_pass1_stats"];
    id<MTLComputePipelineState> t2_rx = impl_->psos["p9_filter_v2_tier2_radix_select"];
    id<MTLComputePipelineState> t2_bs = impl_->psos["p9_filter_v2_tier2_bstar_verify"];
    id<MTLComputePipelineState> t2_fn = impl_->psos["p9_filter_v2_tier2_final_apply"];
    if (t2_p1 == nil || t2_rx == nil || t2_bs == nil || t2_fn == nil) return false;
    if (out_mode) *out_mode = kP9FilterModeTier2;

    [enc setComputePipelineState:t2_p1];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:bm_addr atIndex:1];
    [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:2];
    [at setAddress:params_gpu_addr atIndex:3];
    [at setAddress:ext_gpu_addr atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:t2_rx];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:bm_addr atIndex:1];
    [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:2];
    [at setAddress:impl_->v2_radix_hist_buf.gpuAddress atIndex:3];
    [at setAddress:params_gpu_addr atIndex:4];
    [at setAddress:ext_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:t2_bs];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:bm_addr atIndex:1];
    [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:2];
    [at setAddress:params_gpu_addr atIndex:3];
    [at setAddress:ext_gpu_addr atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:t2_fn];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:2];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:3];
    [at setAddress:out_tok_addr atIndex:4];
    [at setAddress:out_lse_addr atIndex:5];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:6];
    [at setAddress:params_gpu_addr atIndex:7];
    [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:8];
    [at setAddress:bm_addr atIndex:9];
    [at setAddress:impl_->v2_row_states_buf.gpuAddress atIndex:10];
    [at setAddress:sp_ids atIndex:11];
    [at setAddress:sp_z atIndex:12];
    [at setAddress:sp_cnt atIndex:13];
    [at setAddress:ext_gpu_addr atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

id<MTLBuffer> DsparkQ4Dispatcher::v2_sparse_ids_buffer() const { return impl_ ? impl_->v2_sparse_ids_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::v2_sparse_z_buffer() const { return impl_ ? impl_->v2_sparse_z_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::v2_sparse_cnt_buffer() const { return impl_ ? impl_->v2_sparse_cnt_buf : nil; }

bool DsparkQ4Dispatcher::encode_up5_filter_logits_row_fast(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t slot_ids_addr,
    uint64_t cur_tok_addr,
    uint64_t out_tok_addr,
    uint64_t out_lse_addr,
    uint64_t out_logp_addr,
    uint64_t out_sparse_ids_addr,
    uint64_t out_sparse_vals_addr,
    uint64_t out_sparse_cnt_addr,
    uint64_t raw_lse_in_addr,
    const Up5FilterLogitsFastParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.num_rows == 0u || params.V == 0u ||
        logits_addr == 0ULL || out_tok_addr == 0ULL || out_lse_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    if (params.emit_sparse != 0u &&
        (params.sparse_cap == 0u || out_sparse_ids_addr == 0ULL ||
         out_sparse_vals_addr == 0ULL || out_sparse_cnt_addr == 0ULL)) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_up5_filter_logits_row_fast"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:1];
    [at setAddress:impl_->safe_addr(slot_ids_addr) atIndex:2];
    [at setAddress:impl_->safe_addr(cur_tok_addr) atIndex:3];
    [at setAddress:out_tok_addr atIndex:4];
    [at setAddress:out_lse_addr atIndex:5];
    [at setAddress:impl_->safe_addr(out_logp_addr) atIndex:6];
    [at setAddress:impl_->safe_addr(out_sparse_ids_addr) atIndex:7];
    [at setAddress:impl_->safe_addr(out_sparse_vals_addr) atIndex:8];
    [at setAddress:impl_->safe_addr(out_sparse_cnt_addr) atIndex:9];
    [at setAddress:impl_->safe_addr(raw_lse_in_addr) atIndex:10];
    [at setAddress:params_gpu_addr atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_up5_wave33e_s1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_f32_addr,
    uint64_t logits_bf16_addr,
    uint64_t bias_f32_addr,
    uint64_t part_m_addr,
    uint64_t part_s_addr,
    uint64_t part_su_addr,
    uint64_t part_flags_addr,
    uint64_t part_vals_addr,
    uint64_t part_ids_addr,
    const Up5Wave33EParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.M == 0u || params.V == 0u || params.n_chunks == 0u ||
        part_m_addr == 0ULL || part_s_addr == 0ULL || part_su_addr == 0ULL ||
        part_flags_addr == 0ULL || part_vals_addr == 0ULL || part_ids_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    const bool use_bf16 = (params.flags & kUp5Wave33EFlagUseBf16) != 0u;
    const bool has_bias = (params.flags & kUp5Wave33EFlagHasBias) != 0u;
    const bool bitonic_1k = (params.flags & kUp5Wave33EFlagBitonic1K) != 0u;
    const char* kname = "p9_up5_wave33e_s1_f32";
    if (bitonic_1k) {
        kname = use_bf16 ? "p9_up5_wave33e_s1_bf16_bitonic1k" : "p9_up5_wave33e_s1_f32_bitonic1k";
    } else if (use_bf16) {
        kname = has_bias ? "p9_up5_wave33e_s1_bf16_bias" : "p9_up5_wave33e_s1_bf16";
    }
    id<MTLComputePipelineState> pso = impl_->psos[kname];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(logits_f32_addr) atIndex:0];
    [at setAddress:impl_->safe_addr(logits_bf16_addr) atIndex:1];
    [at setAddress:impl_->safe_addr(bias_f32_addr) atIndex:2];
    [at setAddress:part_m_addr atIndex:3];
    [at setAddress:part_s_addr atIndex:4];
    [at setAddress:part_su_addr atIndex:5];
    [at setAddress:part_flags_addr atIndex:6];
    [at setAddress:part_vals_addr atIndex:7];
    [at setAddress:part_ids_addr atIndex:8];
    [at setAddress:params_gpu_addr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_chunks, params.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_up5_wave33e_s2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t part_m_addr,
    uint64_t part_s_addr,
    uint64_t part_su_addr,
    uint64_t part_flags_addr,
    uint64_t part_vals_addr,
    uint64_t part_ids_addr,
    uint64_t out_ent_addr,
    uint64_t out_vals_addr,
    uint64_t out_ids_addr,
    uint64_t out_lp_addr,
    const Up5Wave33EParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.M == 0u || params.n_chunks == 0u ||
        part_m_addr == 0ULL || part_s_addr == 0ULL || part_su_addr == 0ULL ||
        part_flags_addr == 0ULL || part_vals_addr == 0ULL || part_ids_addr == 0ULL ||
        out_ent_addr == 0ULL || out_vals_addr == 0ULL || out_ids_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_up5_wave33e_s2"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:part_m_addr atIndex:0];
    [at setAddress:part_s_addr atIndex:1];
    [at setAddress:part_su_addr atIndex:2];
    [at setAddress:part_flags_addr atIndex:3];
    [at setAddress:part_vals_addr atIndex:4];
    [at setAddress:part_ids_addr atIndex:5];
    [at setAddress:out_ent_addr atIndex:6];
    [at setAddress:out_vals_addr atIndex:7];
    [at setAddress:out_ids_addr atIndex:8];
    [at setAddress:impl_->safe_addr(out_lp_addr) atIndex:9];
    [at setAddress:params_gpu_addr atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(params.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_up5_option_d1_sz12_topk_s1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t x_bf16_addr,
    uint64_t sm_u8_addr,
    uint64_t exp4_pk_addr,
    uint64_t tile_esc_off_addr,
    uint64_t tile_esc_val_addr,
    uint64_t part_m_addr,
    uint64_t part_s_addr,
    uint64_t part_su_addr,
    uint64_t part_flags_addr,
    uint64_t heap_vals_addr,
    uint64_t heap_ids_addr,
    const Up5Wave33EParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        params.M == 0u || params.V == 0u || params.K_dim == 0u || params.n_chunks == 0u ||
        x_bf16_addr == 0ULL || sm_u8_addr == 0ULL || exp4_pk_addr == 0ULL ||
        tile_esc_off_addr == 0ULL || tile_esc_val_addr == 0ULL ||
        part_m_addr == 0ULL || part_s_addr == 0ULL || part_su_addr == 0ULL ||
        part_flags_addr == 0ULL || heap_vals_addr == 0ULL || heap_ids_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_up5_option_d1_sz12_topk_s1"];
    if (pso == nil) return false;
    const uint32_t m_halves = (params.M > 256u) ? 2u : 1u;
    [enc setComputePipelineState:pso];
    [at setAddress:x_bf16_addr atIndex:0];
    [at setAddress:sm_u8_addr atIndex:1];
    [at setAddress:exp4_pk_addr atIndex:2];
    [at setAddress:tile_esc_off_addr atIndex:3];
    [at setAddress:tile_esc_val_addr atIndex:4];
    [at setAddress:part_m_addr atIndex:5];
    [at setAddress:part_s_addr atIndex:6];
    [at setAddress:part_su_addr atIndex:7];
    [at setAddress:part_flags_addr atIndex:8];
    [at setAddress:heap_vals_addr atIndex:9];
    [at setAddress:heap_ids_addr atIndex:10];
    [at setAddress:params_gpu_addr atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(params.n_chunks, m_halves, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_row_lse_df64(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t logits_addr,
    uint64_t out_lse_df64_addr,
    const P9RowLseDf64Params& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.num_rows == 0u ||
        params.V == 0u || logits_addr == 0ULL || out_lse_df64_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_row_lse_df64"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:logits_addr atIndex:0];
    [at setAddress:out_lse_df64_addr atIndex:1];
    [at setAddress:params_gpu_addr atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(params.num_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_treespark_hsd_verify_commit(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t tree_tokens_addr,
    uint64_t tree_parents_addr,
    uint64_t tree_spine_first_addr,
    uint64_t tree_graft_det_addr,
    uint64_t target_lse_addr,
    uint64_t target_logits_addr,
    uint64_t draft_lse_addr,
    uint64_t draft_logits_addr,
    uint64_t seq_offsets_addr,
    uint64_t active_slots_addr,
    uint64_t slot_pos_before_addr,
    uint64_t accepted_nodes_addr,
    uint64_t accepted_counts_addr,
    uint64_t next_draft_seed_tok_addr,
    const P9TreeSparkHsdParams& params,
    uint64_t params_gpu_addr,
    uint64_t prev_draft_refs_addr,
    uint64_t row_specs_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.B == 0u ||
        params.V == 0u || params.ctx_ring_len == 0u ||
        tree_tokens_addr == 0ULL || tree_parents_addr == 0ULL ||
        tree_spine_first_addr == 0ULL || tree_graft_det_addr == 0ULL ||
        target_lse_addr == 0ULL || target_logits_addr == 0ULL ||
        seq_offsets_addr == 0ULL || active_slots_addr == 0ULL ||
        slot_pos_before_addr == 0ULL || accepted_nodes_addr == 0ULL ||
        accepted_counts_addr == 0ULL || next_draft_seed_tok_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_treespark_hsd_verify_commit"];
    if (pso == nil) return false;

    auto* ring = static_cast<V41CycleReadout*>(impl_->readout_ring_buf.contents);
    ring[params.cycle_slot % kNumDescriptorSlots].status_flags = 0u;

    [enc setComputePipelineState:pso];
    [at setAddress:tree_tokens_addr atIndex:0];
    [at setAddress:tree_parents_addr atIndex:1];
    [at setAddress:tree_spine_first_addr atIndex:2];
    [at setAddress:tree_graft_det_addr atIndex:3];
    [at setAddress:target_lse_addr atIndex:4];
    [at setAddress:target_logits_addr atIndex:5];
    [at setAddress:impl_->safe_addr(draft_lse_addr) atIndex:6];
    [at setAddress:impl_->safe_addr(draft_logits_addr) atIndex:7];
    [at setAddress:seq_offsets_addr atIndex:8];
    [at setAddress:active_slots_addr atIndex:9];
    [at setAddress:slot_pos_before_addr atIndex:10];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:11];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:12];
    [at setAddress:accepted_nodes_addr atIndex:13];
    [at setAddress:accepted_counts_addr atIndex:14];
    [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:15];
    [at setAddress:next_draft_seed_tok_addr atIndex:16];
    [at setAddress:params_gpu_addr atIndex:17];
    [at setAddress:impl_->safe_addr(prev_draft_refs_addr) atIndex:18];
    [at setAddress:impl_->safe_addr(row_specs_addr) atIndex:19];
    [enc dispatchThreadgroups:MTLSizeMake(params.B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

uint32_t DsparkQ4Dispatcher::encode_dspark_mxfp8_indirect(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t args_gpu_addr,
    uint64_t gemm_indirect_addr,
    uint64_t reduce_indirect_addr,
    uint32_t bm,
    uint32_t sk)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil ||
        args_gpu_addr == 0ULL || gemm_indirect_addr == 0ULL) {
        return 0u;
    }
    if (bm != 32u && bm != 64u) {
        return 0u;
    }
    const bool split_k = (sk > 1u);
    const char* kname = (bm == 32u)
        ? (split_k ? "p9_dspark_mxfp8_bm32_skn_ind" : "p9_dspark_mxfp8_bm32_sk1_ind")
        : (split_k ? "p9_dspark_mxfp8_bm64_skn_ind" : "p9_dspark_mxfp8_bm64_sk1_ind");
    id<MTLComputePipelineState> pso = impl_->psos[kname];
    id<MTLComputePipelineState> red_pso = split_k ? impl_->psos["p9_dspark_mxfp8_splitk_reduce_ind"] : nil;
    if (pso == nil || (split_k && (red_pso == nil || reduce_indirect_addr == 0ULL))) {
        return 0u;
    }

    [at setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:at];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroupsWithIndirectBuffer:gemm_indirect_addr
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (!split_k) return 1u;

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [enc setComputePipelineState:red_pso];
    [enc dispatchThreadgroupsWithIndirectBuffer:reduce_indirect_addr
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 2u;
}

bool DsparkQ4Dispatcher::encode_confidence_head(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t hidden_h_addr,
    uint64_t mk_embed_addr,
    uint64_t out_logits_addr,
    uint64_t out_probs_addr,
    const P9ConfHeadParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || impl_->conf_proj_w_buf == nil ||
        params.B == 0u || params.K == 0u ||
        hidden_h_addr == 0ULL || mk_embed_addr == 0ULL ||
        out_logits_addr == 0ULL || out_probs_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_confidence_head"];
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [at setAddress:hidden_h_addr atIndex:0];
    [at setAddress:mk_embed_addr atIndex:1];
    [at setAddress:impl_->conf_proj_w_buf.gpuAddress atIndex:2];
    [at setAddress:out_logits_addr atIndex:3];
    [at setAddress:out_probs_addr atIndex:4];
    [at setAddress:params_gpu_addr atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(params.B * params.K, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_verify_reject_sample(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t draft_tokens_addr,
    uint64_t target_argmax_addr,
    uint64_t target_lse_addr,
    uint64_t target_logits_addr,
    uint64_t draft_lse_addr,
    uint64_t draft_logits_addr,
    uint64_t seq_offsets_addr,
    uint64_t active_slots_addr,
    uint64_t slot_pos_before_addr,
    uint64_t conf_logits_unused_addr,
    uint64_t accepted_nodes_addr,
    uint64_t accepted_counts_addr,
    uint64_t next_draft_seed_tok_addr,
    const P9VerifyRejectParams& params,
    uint64_t params_gpu_addr,
    uint64_t grammar_bitmask_addr,
    uint64_t grammar_row_active_addr,
    uint64_t empty_mask_rows_out_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.B == 0u ||
        params.ctx_ring_len == 0u ||
        seq_offsets_addr == 0ULL || active_slots_addr == 0ULL ||
        slot_pos_before_addr == 0ULL || conf_logits_unused_addr == 0ULL ||
        accepted_counts_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    if ((params.flags & kP9VerifyFlagGrammarMask) != 0u && empty_mask_rows_out_addr == 0ULL) {
        return false;
    }
    if (params.needs_kernel1b == 0u) {
        if (params.V == 0u || draft_tokens_addr == 0ULL || accepted_nodes_addr == 0ULL || next_draft_seed_tok_addr == 0ULL) {
            return false;
        }
        if (params.is_stochastic == 0u) {
            if (target_argmax_addr == 0ULL) return false;
        } else {
            if (target_lse_addr == 0ULL || target_logits_addr == 0ULL ||
                draft_lse_addr == 0ULL || draft_logits_addr == 0ULL) {
                return false;
            }
        }
        if ((params.flags & kP9VerifyFlagGrammarMask) != 0u &&
            (grammar_bitmask_addr == 0ULL || grammar_row_active_addr == 0ULL)) {
            return false;
        }
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_dspark_verify_reject_sample"];
    if (pso == nil) return false;

    [enc setComputePipelineState:pso];
    [at setAddress:impl_->safe_addr(draft_tokens_addr) atIndex:0];
    [at setAddress:impl_->safe_addr(target_argmax_addr) atIndex:1];
    [at setAddress:impl_->safe_addr(target_lse_addr) atIndex:2];
    [at setAddress:impl_->safe_addr(target_logits_addr) atIndex:3];
    [at setAddress:impl_->safe_addr(draft_lse_addr) atIndex:4];
    [at setAddress:impl_->safe_addr(draft_logits_addr) atIndex:5];
    [at setAddress:seq_offsets_addr atIndex:6];
    [at setAddress:active_slots_addr atIndex:7];
    [at setAddress:slot_pos_before_addr atIndex:8];
    [at setAddress:impl_->ctx_pos_buf.gpuAddress atIndex:9];
    [at setAddress:conf_logits_unused_addr atIndex:10];
    [at setAddress:impl_->philox_seeds_buf.gpuAddress atIndex:11];
    [at setAddress:impl_->safe_addr(accepted_nodes_addr) atIndex:12];
    [at setAddress:accepted_counts_addr atIndex:13];
    [at setAddress:impl_->readout_ring_buf.gpuAddress atIndex:14];
    [at setAddress:impl_->safe_addr(next_draft_seed_tok_addr) atIndex:15];
    [at setAddress:params_gpu_addr atIndex:16];
    [at setAddress:impl_->safe_addr(grammar_bitmask_addr) atIndex:17];
    [at setAddress:impl_->safe_addr(grammar_row_active_addr) atIndex:18];
    [at setAddress:impl_->safe_addr(empty_mask_rows_out_addr) atIndex:19];
    [enc dispatchThreadgroups:MTLSizeMake(params.B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool DsparkQ4Dispatcher::encode_philox_sample(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> at,
    uint64_t out_u01_addr,
    uint64_t out_raw_u32_addr,
    const P9PhiloxSampleParams& params,
    uint64_t params_gpu_addr)
{
    if (!impl_ || !impl_->ready || enc == nil || at == nil || params.count == 0u ||
        out_u01_addr == 0ULL || out_raw_u32_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    id<MTLComputePipelineState> pso = impl_->psos["p9_philox4x32_10_sample_u01"];
    if (pso == nil) return false;
    const uint32_t n_threads = (params.count + 3u) / 4u;
    const uint32_t n_tgs = (n_threads + 255u) / 256u;
    [enc setComputePipelineState:pso];
    [at setAddress:out_u01_addr atIndex:0];
    [at setAddress:out_raw_u32_addr atIndex:1];
    [at setAddress:params_gpu_addr atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

// ---- Strict 1-CB 3-Slot Rotating Ring (NEVER pre-commits CB[t+1]!) ----

bool DsparkQ4Dispatcher::begin_strict_1cb_cycle(
    uint64_t cycle_id,
    CycleHandle& out_handle,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "begin_strict_1cb_cycle: dispatcher quarantined";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->quarantined_on_timeout) {
        error_out = "begin_strict_1cb_cycle: dispatcher not ready or quarantined";
        return false;
    }
    if (impl_->in_flight_count > 0u) {
        error_out = "Strict 1-CB violation: previous CB is still in flight (use begin_2deep_serial_cycle for 2-deep!)";
        return false;
    }
    const uint32_t slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);
    id<MTL4CommandAllocator> alloc = impl_->cmd_allocs[slot];
    id<MTL4CommandBuffer> cb = impl_->cmd_bufs[slot];
    id<MTL4ArgumentTable> at = impl_->arg_tables[slot];

    impl_->active_slot = slot;
    impl_->mk_params_cursors[slot] = 0u;
    if (impl_->readout_ring_buf != nil && impl_->readout_ring_buf.contents != nullptr) {
        auto* ring = static_cast<V41CycleReadout*>(impl_->readout_ring_buf.contents);
        ring[slot].status_flags = 0u;
    }

    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setArgumentTable:at];

    out_handle.cycle_id = cycle_id;
    out_handle.slot = slot;
    out_handle.signal_val = 0ULL;
    out_handle.cb = cb;
    out_handle.enc = enc;
    out_handle.at = at;
    return true;
}

bool DsparkQ4Dispatcher::commit_and_wait_strict_1cb_cycle(
    CycleHandle& handle,
    uint64_t timeout_ms,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "commit_and_wait_strict_1cb_cycle: dispatcher quarantined";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->quarantined_on_timeout || handle.cb == nil || handle.enc == nil) {
        error_out = "commit_and_wait_strict_1cb_cycle: invalid handle or quarantined";
        return false;
    }
    const uint32_t slot = handle.slot % kNumDescriptorSlots;
    if (impl_->slot_in_flight[slot]) {
        error_out = "commit_and_wait_strict_1cb_cycle: slot already in flight";
        return false;
    }
    const bool any_ext_cb = static_cast<bool>(impl_->external_q4_commit_cb) ||
                            static_cast<bool>(impl_->external_q4_commit_async_cb) ||
                            static_cast<bool>(impl_->external_q4_wait_signal_cb) ||
                            static_cast<bool>(impl_->external_q4_drain_cb);
    if (any_ext_cb && !impl_->external_q4_commit_cb &&
        !(impl_->external_q4_commit_async_cb && impl_->external_q4_wait_signal_cb)) {
        error_out = "commit_and_wait_strict_1cb_cycle: incomplete external q4 callback configuration";
        return false;
    }
    // NP-1 (RT1-D1-06 + W0-C): Emit producer-side cross-CB visibility barrier (Dispatch | Blit)!
    constexpr MTLStages kAllComputeAndBlit = MTLStageDispatch | MTLStageBlit;
    [handle.enc barrierAfterStages:kAllComputeAndBlit
                 beforeQueueStages:kAllComputeAndBlit
                 visibilityOptions:MTL4VisibilityOptionDevice];
    if (impl_->counter_resolve_hook) {
        impl_->counter_resolve_hook(handle.cycle_id, slot, handle.enc, handle.cb, false);
    }
    [handle.enc endEncoding];
    if (impl_->counter_resolve_hook) {
        impl_->counter_resolve_hook(handle.cycle_id, slot, nil, handle.cb, true);
    }
    [handle.cb endCommandBuffer];

    // Measure inter-CB CPU gap right before commit (must stay <= 900 us for GPUPH P13 lock!)
    const double t_commit_us = steady_now_us();
    if (impl_->has_completed_cycle) {
        const double gap_us = std::max(0.0, t_commit_us - impl_->last_cb_complete_us);
        impl_->telemetry.last_cpu_gap_us = gap_us;
        if (gap_us > impl_->telemetry.max_cpu_gap_us) impl_->telemetry.max_cpu_gap_us = gap_us;
        if (gap_us > kStrict1CbCpuGapSlaUs) ++impl_->telemetry.sla_900us_violations;
    }

    impl_->slot_in_flight[slot] = true;
    impl_->in_flight_count += 1u;
    BOOL ok = NO;
    std::string ext_err;
    if (impl_->external_q4_commit_cb) {
        uint64_t ext_sig = 0ULL;
        ok = impl_->external_q4_commit_cb(handle.cb, timeout_ms, ext_sig, ext_err) ? YES : NO;
        impl_->slot_signal_val[slot] = ext_sig;
    } else if (impl_->external_q4_commit_async_cb && impl_->external_q4_wait_signal_cb) {
        const uint64_t ext_sig = impl_->external_q4_commit_async_cb(handle.cb);
        impl_->slot_signal_val[slot] = ext_sig;
        if (ext_sig == 0ULL) {
            ok = NO;
            ext_err = "commit_and_wait_strict_1cb_cycle: external_q4_commit_async_cb returned signal 0";
        } else {
            ok = impl_->external_q4_wait_signal_cb(ext_sig, timeout_ms, ext_err) ? YES : NO;
        }
    } else {
        id<MTL4CommandBuffer> cbs[1] = {handle.cb};
        [impl_->queue4 commit:cbs count:1];
        ++impl_->event_val;
        impl_->slot_signal_val[slot] = impl_->event_val;
        [impl_->queue4 signalEvent:impl_->shared_event value:impl_->event_val];
        ok = [impl_->shared_event waitUntilSignaledValue:impl_->event_val timeoutMS:timeout_ms];
    }
    const double t_done_us = steady_now_us();
    impl_->telemetry.last_gpu_wait_ms = (t_done_us - t_commit_us) * 1e-3;
    handle.enc = nil;
    handle.cb = nil;
    handle.at = nil;

    if (!ok) {
        impl_->quarantined_on_timeout = true;
        was_quarantined_ = true;
        error_out = ext_err.empty()
            ? "MTLSharedEvent wait timed out on Strict 1-CB cycle (quarantined)"
            : ext_err;
        return false;
    }
    impl_->slot_has_external_cb[slot].store(
        static_cast<bool>(impl_->external_q4_commit_cb) || static_cast<bool>(impl_->external_q4_commit_async_cb),
        std::memory_order_release);
    impl_->slot_completed_cycle_id[slot].store(handle.cycle_id, std::memory_order_release);
    impl_->slot_has_completed[slot].store(true, std::memory_order_release);
    impl_->slot_in_flight[slot] = false;
    if (impl_->in_flight_count > 0u) impl_->in_flight_count -= 1u;
    impl_->last_cb_complete_us = t_done_us;
    impl_->has_completed_cycle = true;
    ++impl_->telemetry.total_cycles;
    return true;
}

bool DsparkQ4Dispatcher::begin_2deep_serial_cycle(
    uint64_t cycle_id,
    CycleHandle& out_handle,
    uint64_t timeout_ms,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "begin_2deep_serial_cycle: dispatcher quarantined";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->quarantined_on_timeout) {
        error_out = "begin_2deep_serial_cycle: dispatcher not ready or quarantined";
        return false;
    }
    if ((impl_->external_q4_commit_cb || impl_->external_q4_commit_async_cb ||
         impl_->external_q4_wait_signal_cb || impl_->external_q4_drain_cb) &&
        !impl_->has_complete_external_async_cbs()) {
        error_out = "begin_2deep_serial_cycle: incomplete external q4 async callback configuration";
        return false;
    }
    // Tier-1 2-deep ring allows up to 2 in-flight CBs across 3 slots [0..2].
    if (impl_->in_flight_count >= 2u) {
        error_out = "begin_2deep_serial_cycle: max 2 CBs already in flight; call wait_cycle_slot() first";
        return false;
    }
    const uint32_t slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);
    if (impl_->slot_in_flight[slot]) {
        // Reclaim slot strictly AFTER alloc_ev.signaledValue >= slot_signal_val[slot]
        const uint64_t sig = impl_->slot_signal_val[slot];
        std::string werr;
        bool ok = true;
        if (impl_->external_q4_wait_signal_cb) {
            ok = impl_->external_q4_wait_signal_cb(sig, timeout_ms, werr);
        } else if (impl_->external_q4_commit_cb || impl_->external_q4_commit_async_cb) {
            ok = false;
            werr = "begin_2deep_serial_cycle: external commit callback set without external_q4_wait_signal_cb";
        } else if (impl_->shared_event != nil && sig > 0ULL) {
            ok = [impl_->shared_event waitUntilSignaledValue:sig timeoutMS:timeout_ms] ? true : false;
        }
        if (!ok) {
            impl_->quarantined_on_timeout = true;
            was_quarantined_ = true;
            error_out = werr.empty() ? "begin_2deep_serial_cycle: slot reclaim wait timed out" : werr;
            return false;
        }
        const double t_done_us = steady_now_us();
        impl_->telemetry.last_gpu_wait_ms = std::max(0.0, (t_done_us - impl_->slot_commit_us[slot]) * 1e-3);
        impl_->slot_in_flight[slot] = false;
        if (impl_->in_flight_count > 0u) impl_->in_flight_count -= 1u;
        impl_->last_cb_complete_us = t_done_us;
        impl_->has_completed_cycle = true;
        ++impl_->telemetry.total_cycles;
    }

    id<MTL4CommandAllocator> alloc = impl_->cmd_allocs[slot];
    id<MTL4CommandBuffer> cb = impl_->cmd_bufs[slot];
    id<MTL4ArgumentTable> at = impl_->arg_tables[slot];

    impl_->active_slot = slot;
    impl_->mk_params_cursors[slot] = 0u;
    if (impl_->readout_ring_buf != nil && impl_->readout_ring_buf.contents != nullptr) {
        auto* ring = static_cast<V41CycleReadout*>(impl_->readout_ring_buf.contents);
        ring[slot].status_flags = 0u;
    }

    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setArgumentTable:at];

    out_handle.cycle_id = cycle_id;
    out_handle.slot = slot;
    out_handle.signal_val = 0ULL;
    out_handle.cb = cb;
    out_handle.enc = enc;
    out_handle.at = at;
    return true;
}

bool DsparkQ4Dispatcher::commit_2deep_serial_cycle(
    CycleHandle& handle,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "commit_2deep_serial_cycle: dispatcher quarantined";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->quarantined_on_timeout || handle.cb == nil || handle.enc == nil) {
        error_out = "commit_2deep_serial_cycle: invalid handle or not ready";
        return false;
    }
    const uint32_t slot = handle.slot % kNumDescriptorSlots;
    if (impl_->slot_in_flight[slot]) {
        error_out = "commit_2deep_serial_cycle: slot already in flight";
        return false;
    }
    if ((impl_->external_q4_commit_cb || impl_->external_q4_commit_async_cb ||
         impl_->external_q4_wait_signal_cb || impl_->external_q4_drain_cb) &&
        !impl_->has_complete_external_async_cbs()) {
        error_out = "commit_2deep_serial_cycle: incomplete external q4 async callback configuration";
        return false;
    }
    // NP-1 (RT1-D1-06 + W0-C + v25): Serialize CB[t+1] behind CB[t] via producer-side
    // barrierAfterStages:(MTLStageDispatch | MTLStageBlit) beforeQueueStages:(MTLStageDispatch | MTLStageBlit)
    // visibilityOptions:MTL4VisibilityOptionDevice -- ZERO GPU waitForEvent:!
    constexpr MTLStages kAllComputeAndBlit = MTLStageDispatch | MTLStageBlit;
    [handle.enc barrierAfterStages:kAllComputeAndBlit
                 beforeQueueStages:kAllComputeAndBlit
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [handle.enc endEncoding];
    [handle.cb endCommandBuffer];

    const double t_commit_us = steady_now_us();
    impl_->slot_commit_us[slot] = t_commit_us;
    uint64_t sig = 0ULL;
    if (impl_->external_q4_commit_async_cb) {
        sig = impl_->external_q4_commit_async_cb(handle.cb);
        if (sig == 0ULL) {
            handle.signal_val = 0ULL;
            handle.enc = nil;
            handle.cb = nil;
            handle.at = nil;
            error_out = "commit_2deep_serial_cycle: external_q4_commit_async_cb returned signal 0";
            return false;
        }
    } else {
        id<MTL4CommandBuffer> cbs[1] = {handle.cb};
        [impl_->queue4 commit:cbs count:1];
        sig = ++impl_->event_val;
        [impl_->queue4 signalEvent:impl_->shared_event value:sig];
    }
    impl_->slot_signal_val[slot] = sig;
    impl_->slot_in_flight[slot] = true;
    impl_->in_flight_count += 1u;
    handle.signal_val = sig;
    handle.enc = nil;
    handle.cb = nil;
    handle.at = nil;
    return true;
}

bool DsparkQ4Dispatcher::wait_cycle_slot(uint32_t slot, uint64_t timeout_ms, std::string& error_out) {
    if (!impl_) {
        error_out = "wait_cycle_slot: dispatcher quarantined";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const uint32_t s = slot % kNumDescriptorSlots;
    if (!impl_->slot_in_flight[s]) return true;
    const uint64_t sig = impl_->slot_signal_val[s];
    std::string werr;
    bool ok = true;
    if (impl_->external_q4_wait_signal_cb) {
        ok = impl_->external_q4_wait_signal_cb(sig, timeout_ms, werr);
    } else if (impl_->external_q4_commit_cb || impl_->external_q4_commit_async_cb) {
        ok = false;
        werr = "wait_cycle_slot: external commit callback set without external_q4_wait_signal_cb";
    } else if (impl_->shared_event != nil && sig > 0ULL) {
        ok = [impl_->shared_event waitUntilSignaledValue:sig timeoutMS:timeout_ms] ? true : false;
    }
    if (!ok) {
        impl_->quarantined_on_timeout = true;
        was_quarantined_ = true;
        error_out = werr.empty() ? "wait_cycle_slot timed out (quarantined)" : werr;
        return false;
    }
    const double t_done_us = steady_now_us();
    impl_->telemetry.last_gpu_wait_ms = std::max(0.0, (t_done_us - impl_->slot_commit_us[s]) * 1e-3);
    impl_->slot_in_flight[s] = false;
    if (impl_->in_flight_count > 0u) impl_->in_flight_count -= 1u;
    impl_->last_cb_complete_us = t_done_us;
    impl_->has_completed_cycle = true;
    ++impl_->telemetry.total_cycles;
    return true;
}

bool DsparkQ4Dispatcher::drain_all_cycles(uint64_t timeout_ms, std::string& error_out) {
    if (!impl_) return true;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->drain_all_cycles_locked(timeout_ms, was_quarantined_, error_out);
}

uint32_t DsparkQ4Dispatcher::in_flight_cb_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->in_flight_count;
}

uint64_t DsparkQ4Dispatcher::slot_signal_value(uint32_t slot) const {
    if (!impl_) return 0ULL;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->slot_signal_val[slot % kNumDescriptorSlots];
}

bool DsparkQ4Dispatcher::snapshot_readout_if_fenced(uint64_t cycle_id, V41CycleReadout& out_ro) const {
    out_ro = V41CycleReadout{};
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->readout_ring_buf == nil) return false;
    const uint32_t slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);
    if (!impl_->slot_has_completed[slot].load(std::memory_order_acquire)) return false;
    const uint64_t done_cycle = impl_->slot_completed_cycle_id[slot].load(std::memory_order_acquire);
    if (done_cycle != cycle_id) return false;
    const uint64_t sig = impl_->slot_signal_val[slot];
    const bool is_ext = impl_->slot_has_external_cb[slot].load(std::memory_order_acquire);
    if (sig > 0ULL && !is_ext && impl_->shared_event != nil && impl_->shared_event.signaledValue < sig) {
        return false;
    }
    const auto* ring = static_cast<const V41CycleReadout*>(impl_->readout_ring_buf.contents);
    std::memcpy(&out_ro, ring + slot, sizeof(V41CycleReadout));
    return true;
}

V41CycleReadout DsparkQ4Dispatcher::read_cycle_readout(uint64_t cycle_id) const {
    V41CycleReadout ro{};
    if (!impl_) return ro;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->readout_ring_buf == nil) return ro;
    const uint32_t slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);
    const auto* ring = static_cast<const V41CycleReadout*>(impl_->readout_ring_buf.contents);
    std::memcpy(&ro, ring + slot, sizeof(V41CycleReadout));
    return ro;
}

void DsparkQ4Dispatcher::reset_slot_state(uint32_t slot_id, uint64_t philox_seed) {
    if (!impl_) return;
    // NP-1 (RT2-w02 Race #8): Hold impl_->mu continuously across drain + mutation (zero TOCTOU).
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::string drain_err;
    if (!impl_->drain_all_cycles_locked(5000ULL, was_quarantined_, drain_err)) {
        return;
    }
    if (!impl_->ready || slot_id >= kMaxBatch) return;
    auto* pos = static_cast<int32_t*>(impl_->ctx_pos_buf.contents);
    auto* seeds = static_cast<uint64_t*>(impl_->philox_seeds_buf.contents);
    pos[slot_id] = 0;
    seeds[slot_id] = philox_seed;
}

id<MTLDevice> DsparkQ4Dispatcher::device() const { return impl_ ? impl_->device : nil; }
id<MTL4CommandQueue> DsparkQ4Dispatcher::queue4() const { return impl_ ? impl_->queue4 : nil; }
id<MTLSharedEvent> DsparkQ4Dispatcher::shared_event() const { return impl_ ? impl_->shared_event : nil; }
id<MTLResidencySet> DsparkQ4Dispatcher::residency_set() const { return impl_ ? impl_->residency_set : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::dummy_buffer() const { return impl_ ? impl_->dummy_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::inline_rope_buffer() const { return impl_ ? impl_->inline_rope_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::ctx_ring_buffer() const { return impl_ ? impl_->ctx_ring_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::ctx_pos_buffer() const { return impl_ ? impl_->ctx_pos_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::philox_seeds_buffer() const { return impl_ ? impl_->philox_seeds_buf : nil; }
id<MTLBuffer> DsparkQ4Dispatcher::cycle_readout_ring_buffer() const { return impl_ ? impl_->readout_ring_buf : nil; }

void DsparkQ4Dispatcher::set_external_q4_commit_callback(ExternalQ4CommitAndWaitFn cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->external_q4_commit_cb = std::move(cb);
}

void DsparkQ4Dispatcher::set_external_q4_async_callbacks(
    ExternalQ4CommitAsyncFn commit_async_cb,
    ExternalQ4WaitSignalFn wait_signal_cb,
    ExternalQ4DrainFn drain_cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const bool has_c = static_cast<bool>(commit_async_cb);
    const bool has_w = static_cast<bool>(wait_signal_cb);
    const bool has_d = static_cast<bool>(drain_cb);
    if ((has_c || has_w || has_d) && !(has_c && has_w && has_d)) {
        impl_->external_q4_commit_async_cb = nullptr;
        impl_->external_q4_wait_signal_cb = nullptr;
        impl_->external_q4_drain_cb = nullptr;
        return;
    }
    impl_->external_q4_commit_async_cb = std::move(commit_async_cb);
    impl_->external_q4_wait_signal_cb = std::move(wait_signal_cb);
    impl_->external_q4_drain_cb = std::move(drain_cb);
}

void DsparkQ4Dispatcher::set_runtime_closing_query(std::function<bool()> is_closing_fn) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->runtime_is_closing_fn = std::move(is_closing_fn);
}

void DsparkQ4Dispatcher::reset_readout_status_flags(uint64_t cycle_id) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || impl_->readout_ring_buf == nil) return;
    const uint32_t slot = static_cast<uint32_t>(cycle_id % kNumDescriptorSlots);
    auto* ring = static_cast<V41CycleReadout*>(impl_->readout_ring_buf.contents);
    ring[slot].status_flags = 0u;
}

void DsparkQ4Dispatcher::set_external_q4_drain_callback(ExternalQ4DrainFn cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->external_q4_drain_cb = std::move(cb);
}

void DsparkQ4Dispatcher::set_external_set_release_callback(ExternalSetReleaseFn cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->external_set_release_cb = std::move(cb);
}

void DsparkQ4Dispatcher::set_residency_mutation_guards(HeartbeatPauseFn pause_fn, HeartbeatPauseFn resume_fn) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->hb_cb_mu);
    impl_->hb_pause_cb = std::move(pause_fn);
    impl_->hb_resume_cb = std::move(resume_fn);
}

void DsparkQ4Dispatcher::set_counter_resolve_hook(CounterResolveHook hook) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->counter_resolve_hook = std::move(hook);
}

std::vector<id<MTLBuffer>> DsparkQ4Dispatcher::owned_residency_buffers() const {
    std::vector<id<MTLBuffer>> out;
    if (!impl_) return out;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto add = [&](id<MTLBuffer> b) {
        if (b != nil) out.push_back(b);
    };
    add(impl_->dummy_buf);
    add(impl_->inline_rope_buf);
    add(impl_->ctx_ring_buf);
    add(impl_->ctx_pos_buf);
    add(impl_->philox_seeds_buf);
    add(impl_->readout_ring_buf);
    add(impl_->v2_row_states_buf);
    add(impl_->v2_shard_keys_buf);
    add(impl_->v2_shard_ids_buf);
    add(impl_->v2_shard_stats_buf);
    add(impl_->v2_radix_hist_buf);
    add(impl_->v2_sparse_ids_buf);
    add(impl_->v2_sparse_z_buf);
    add(impl_->v2_sparse_cnt_buf);
    for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
        add(impl_->mk_x_pad_bufs[s]);
        add(impl_->mk_blk_val_bufs[s]);
        add(impl_->mk_blk_idx_bufs[s]);
        add(impl_->mk_blk_se_bufs[s]);
        add(impl_->mk_blk_gmax_bufs[s]);
        add(impl_->mk_blk_gidx_bufs[s]);
        add(impl_->mk_blk_sval_bufs[s]);
        add(impl_->mk_params_ring_bufs[s]);
    }
    add(impl_->mk_embed_buf);
    add(impl_->mk_q8_w_buf);
    add(impl_->mk_q8_sb_buf);
    add(impl_->draft_q4_w_buf);
    add(impl_->draft_q4_sb_buf);
    add(impl_->draft_mx4_w_buf);
    add(impl_->draft_mx4_s_buf);
    add(impl_->draft_i4_g128_w_buf);
    add(impl_->draft_i4_g128_sb_buf);
    add(impl_->mtp_q3_w_buf);
    add(impl_->mtp_q3_meta_buf);
    add(impl_->conf_proj_w_buf);
    add(impl_->mk_streamk_part_buf);
    add(impl_->o56_c_vals_buf);
    add(impl_->o56_c_ids_buf);
    add(impl_->o56_c_hdr_buf);
    add(impl_->o56_sp_target_buf);
    add(impl_->o56_sp_draft_buf);
    add(impl_->radik_status_target_buf);
    add(impl_->radik_status_draft_buf);
    add(impl_->radik_zmax_target_buf);
    add(impl_->radik_zmax_draft_buf);
    add(impl_->dfa_bitmasks_buf);
    add(impl_->dfa_row_offsets_buf);
    add(impl_->dfa_trans_tok_buf);
    add(impl_->dfa_trans_next_buf);
    add(impl_->dfa_default_next_buf);
    add(impl_->dfa_accepting_buf);
    add(impl_->dfa_slot_states_buf);
    add(impl_->dfa_active_bitmask_buf);
    return out;
}

void DsparkQ4Dispatcher::bind_residency_set(id<MTLResidencySet> rs) {
    if (!impl_ || rs == nil) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->owns_rset && impl_->residency_set != nil && impl_->residency_set != rs) {
        [impl_->queue4 removeResidencySet:impl_->residency_set];
        [impl_->residency_set removeAllAllocations];
        [impl_->residency_set commit];
        [impl_->residency_set endResidency];
    }
    impl_->residency_set = rs;
    impl_->owns_rset = false;
}

void DsparkQ4Dispatcher::set_residency_mutator_callback(ExternalResidencyMutatorFn cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->ext_residency_mutator = std::move(cb);
}

uint32_t DsparkQ4Dispatcher::max_slots() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->policy.max_slots;
}

bool DsparkQ4Dispatcher::resize_max_slots(uint32_t target_slots, std::string& error_out) {
    if (!impl_ || target_slots == 0u || target_slots > kMaxBatch) {
        error_out = "DsparkQ4Dispatcher::resize_max_slots: invalid target_slots";
        return false;
    }
    std::lock_guard<std::mutex> resize_lk(impl_->resize_mu);
    std::unique_lock<std::mutex> lk(impl_->mu);
    const uint32_t cur_ms = impl_->policy.max_slots;
    if (target_slots == cur_ms) return true;
    if (!impl_->ctx_ring_buf || !impl_->ctx_pos_buf || !impl_->philox_seeds_buf) {
        error_out = "DsparkQ4Dispatcher::resize_max_slots: existing context buffers are nil";
        return false;
    }

    const uint64_t new_ring_bytes =
        uint64_t(kDsparkNumLayers) * uint64_t(target_slots) *
        uint64_t(impl_->policy.ctx_ring_len) * uint64_t(kHeadDim) * sizeof(uint16_t);
    const uint64_t new_pos_bytes = uint64_t(target_slots) * sizeof(int32_t);
    const uint64_t new_seed_bytes = uint64_t(target_slots) * sizeof(uint64_t);
    id<MTLBuffer> nRing = alloc_shared_untracked(impl_->device, new_ring_bytes);
    id<MTLBuffer> nPos  = alloc_shared_untracked(impl_->device, new_pos_bytes);
    id<MTLBuffer> nSeed = alloc_shared_untracked(impl_->device, new_seed_bytes);
    if (!nRing || !nPos || !nSeed || !nRing.contents || !nPos.contents || !nSeed.contents) {
        error_out = "DsparkQ4Dispatcher::resize_max_slots: Metal allocation failed";
        return false;
    }
    if (!impl_->ctx_ring_buf.contents || !impl_->ctx_pos_buf.contents || !impl_->philox_seeds_buf.contents) {
        error_out = "DsparkQ4Dispatcher::resize_max_slots: existing buffer contents are null";
        return false;
    }
    const uint32_t copy_s = std::min(cur_ms, target_slots);
    const size_t slot_ring_bytes = size_t(impl_->policy.ctx_ring_len) * kHeadDim * sizeof(uint16_t);
    std::memset(nRing.contents, 0, new_ring_bytes);
    const uint8_t* old_r = static_cast<const uint8_t*>(impl_->ctx_ring_buf.contents);
    uint8_t* new_r = static_cast<uint8_t*>(nRing.contents);
    for (uint32_t l = 0u; l < kDsparkNumLayers; ++l) {
        std::memcpy(new_r + size_t(l) * target_slots * slot_ring_bytes,
                    old_r + size_t(l) * cur_ms * slot_ring_bytes,
                    size_t(copy_s) * slot_ring_bytes);
    }
    std::memset(nPos.contents, 0, new_pos_bytes);
    std::memcpy(nPos.contents, impl_->ctx_pos_buf.contents, size_t(copy_s) * sizeof(int32_t));
    auto* nseeds = static_cast<uint64_t*>(nSeed.contents);
    for (uint32_t sl = 0u; sl < target_slots; ++sl) {
        nseeds[sl] = 0x9E3779B97F4A7C15ULL ^ (uint64_t(sl + 1u) * 0xBF58476D1CE4E5B9ULL);
    }
    std::memcpy(nseeds, impl_->philox_seeds_buf.contents, size_t(copy_s) * sizeof(uint64_t));

    id<MTLBuffer> old_ring = impl_->ctx_ring_buf;
    id<MTLBuffer> old_pos  = impl_->ctx_pos_buf;
    id<MTLBuffer> old_seed = impl_->philox_seeds_buf;
    const uint64_t old_bytes = uint64_t(old_ring.length) + uint64_t(old_pos.length) + uint64_t(old_seed.length);
    const uint64_t new_bytes = uint64_t(nRing.length) + uint64_t(nPos.length) + uint64_t(nSeed.length);
    auto mut_fn = [&](id<MTLResidencySet> rs, std::vector<id<MTLBuffer>>& bufs, uint64_t& total_bytes, std::string& mut_err) -> bool {
        const uint64_t kept_bytes = (total_bytes >= old_bytes) ? (total_bytes - old_bytes) : 0ULL;
        if (new_bytes > kMaxSetBytes || kept_bytes > kMaxSetBytes - new_bytes) {
            mut_err = "HARD GUARD (#4211): DSpark resize exceeds kMaxSetBytes (23 GiB)";
            return false;
        }
        const uint64_t proj = kept_bytes + new_bytes;
        [rs addAllocation:nRing];
        [rs addAllocation:nPos];
        [rs addAllocation:nSeed];
        [rs removeAllocation:old_ring];
        [rs removeAllocation:old_pos];
        [rs removeAllocation:old_seed];
        [rs commit];
        [rs requestResidency];
        for (id<MTLBuffer> ob : {old_ring, old_pos, old_seed}) {
            auto it = std::find(bufs.begin(), bufs.end(), ob);
            if (it != bufs.end()) bufs.erase(it);
        }
        bufs.push_back(nRing); bufs.push_back(nPos); bufs.push_back(nSeed);
        total_bytes = proj;
        return true;
    };
    if (!impl_->owns_rset && impl_->ext_residency_mutator) {
        auto cb = impl_->ext_residency_mutator;
        const uint32_t sid = impl_->policy.residency_set_id;
        lk.unlock();
        const bool ok = cb(sid, mut_fn, error_out);
        lk.lock();
        if (!ok) return false;
    } else if (impl_->residency_set != nil) {
        std::vector<id<MTLBuffer>> dummy_vec;
        uint64_t dummy_total = impl_->attached_dspark_bytes;
        if (!mut_fn(impl_->residency_set, dummy_vec, dummy_total, error_out)) return false;
    }
    auto replace_owned = [&](id<MTLAllocation> o, id<MTLAllocation> n) {
        auto it = std::find(impl_->owned_allocs.begin(), impl_->owned_allocs.end(), o);
        if (it != impl_->owned_allocs.end()) *it = n;
        else impl_->owned_allocs.push_back(n);
    };
    replace_owned(old_ring, nRing);
    replace_owned(old_pos, nPos);
    replace_owned(old_seed, nSeed);
    impl_->ctx_ring_buf = nRing;
    impl_->ctx_pos_buf = nPos;
    impl_->philox_seeds_buf = nSeed;
    impl_->attached_dspark_bytes = (impl_->attached_dspark_bytes >= old_bytes)
        ? (impl_->attached_dspark_bytes - old_bytes + new_bytes) : new_bytes;
    impl_->policy.max_slots = target_slots;
    impl_->weights.dspark_ctx_ring_ptr = static_cast<uint64_t>(nRing.gpuAddress);
    impl_->weights.dspark_ctx_pos_ptr  = static_cast<uint64_t>(nPos.gpuAddress);
    impl_->weights.philox_seed_ptr     = static_cast<uint64_t>(nSeed.gpuAddress);
    return true;
}

id<MTLComputePipelineState> DsparkQ4Dispatcher::pipeline(const std::string& name) const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->psos.find(name);
    return (it != impl_->psos.end()) ? it->second : nil;
}

bool DsparkQ4Dispatcher::is_ready() const { return impl_ && impl_->ready; }
bool DsparkQ4Dispatcher::is_quarantined() const {
    if (was_quarantined_) return true;
    return impl_ && impl_->quarantined_on_timeout;
}
size_t DsparkQ4Dispatcher::quarantined_instance_count() {
    std::lock_guard<std::mutex> qlock(Impl::quarantine_mutex());
    return Impl::quarantine_store().size();
}
const DsparkWeightPtrs& DsparkQ4Dispatcher::weight_ptrs() const {
    static const DsparkWeightPtrs kEmpty{};
    return impl_ ? impl_->weights : kEmpty;
}
void DsparkQ4Dispatcher::set_conf_logits_ring_ptr(uint64_t gpu_addr) {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->weights.conf_logits_ring_ptr = gpu_addr;
    }
}
void DsparkQ4Dispatcher::set_mtp_num_experts_per_layer(const std::array<uint32_t, kDsparkNumLayers>& mtp_ne) {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->policy.mtp_num_experts = mtp_ne;
        impl_->weights.num_mtp_experts = mtp_ne[0];
        impl_->weights.dspark_num_experts_per_layer[0] = mtp_ne[0];
        impl_->weights.dspark_num_experts_per_layer[1] = mtp_ne[1];
        impl_->weights.dspark_num_experts_per_layer[2] = mtp_ne[2];
        impl_->weights.dspark_num_experts_per_layer[3] = 0u;
    }
}
const DsparkResidencyPolicy& DsparkQ4Dispatcher::policy() const {
    static const DsparkResidencyPolicy kEmpty{};
    return impl_ ? impl_->policy : kEmpty;
}
DsparkRingTelemetry DsparkQ4Dispatcher::ring_telemetry() const {
    if (!impl_) return DsparkRingTelemetry{};
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->telemetry;
}
uint64_t DsparkQ4Dispatcher::set12_projected_bytes() const {
    if (!impl_) return 0ULL;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return (impl_->policy.co_resident_in_set12 ? impl_->policy.set12_base_target_bytes : 0ULL) +
           impl_->attached_dspark_bytes;
}

void DsparkQ4Dispatcher::set_set12_base_target_bytes(uint64_t bytes) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->policy.set12_base_target_bytes = bytes;
}

void DsparkQ4Dispatcher::set_external_residency_set_mutex(std::mutex* rs_mu) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->external_rs_mu = rs_mu;
}

void DsparkQ4Dispatcher::close() {
    @autoreleasepool {
        if (!impl_) return;
        bool pin_to_quarantine = false;
        {
            std::lock_guard<std::mutex> lock(impl_->mu);
            if (!impl_->ready && impl_->device == nil && !impl_->quarantined_on_timeout) return;

            // NP-1 (RT2-w02 Race #9): Unconditional q4 idle wait BEFORE tearing down residency set /
            // allocators -- EVEN WHEN external_q4_commit_cb is set!
            if (!impl_->quarantined_on_timeout) {
                std::string derr;
                if (!impl_->drain_all_cycles_locked(5000ULL, was_quarantined_, derr)) {
                    impl_->quarantined_on_timeout = true;
                }
            }

            if (impl_->quarantined_on_timeout) {
                was_quarantined_ = true;
                impl_->ready = false;
                pin_to_quarantine = true;
            } else {
                impl_->release_resources_locked();
                impl_->ready = false;
            }
        }
        if (pin_to_quarantine) {
            // Pin impl_ into process-lifetime quarantine so ~DsparkQ4Dispatcher() NEVER releases
            // GPU-in-flight Metal 4.1 buffers, allocators, or residency sets under ARC!
            std::lock_guard<std::mutex> qlock(Impl::quarantine_mutex());
            Impl::quarantine_store().push_back(std::move(impl_));
        }
    }
}

#ifdef V41_ENABLE_MLX_BRIDGE
mlx::core::array V41MlxZeroCopyBridge::wrap_mtl_buffer_zero_copy(
    id<MTLBuffer> mtl_buf,
    mlx::core::Shape shape,
    mlx::core::Dtype dtype,
    void (*on_release_hook)(void*))
{
    if (mtl_buf == nil) {
        throw std::invalid_argument("V41MlxZeroCopyBridge::wrap_mtl_buffer_zero_copy: mtl_buf must not be nil");
    }
    void* retained = (__bridge_retained void*)mtl_buf;
    mlx::core::allocator::Data data(
        mlx::core::allocator::Buffer(retained),
        [on_release_hook](mlx::core::allocator::Buffer b) {
            void* p = b.ptr();
            if (on_release_hook != nullptr) {
                on_release_hook(p);
            }
            if (p != nullptr) {
                CFRelease(p);
            }
        });
    return mlx::core::array(std::move(data), std::move(shape), dtype);
}

void V41MlxZeroCopyBridge::encode_mlx_wait_for_q4_event(
    mlx::core::Stream mlx_stream,
    id<MTLSharedEvent> q4_ev,
    uint64_t signal_value)
{
    if (q4_ev == nil) {
        throw std::invalid_argument("V41MlxZeroCopyBridge::encode_mlx_wait_for_q4_event: q4_ev must not be nil");
    }
    auto& mlx_enc = mlx::core::metal::get_command_encoder(mlx_stream);
    mlx_enc.end_encoding(false);
    id<MTLCommandBuffer> mlx_cb = (__bridge id<MTLCommandBuffer>)mlx_enc.get_command_buffer();
    if (mlx_cb == nil) {
        throw std::runtime_error("V41MlxZeroCopyBridge::encode_mlx_wait_for_q4_event: MLX command buffer is nil");
    }
    // MLX uses commandBufferWithUnretainedReferences (RT2-D3-06 Trap 2!):
    // strongly retain q4_ev via completion handler block until mlx_cb completes!
    id<MTLSharedEvent> strong_ev = q4_ev;
    [mlx_cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull) {
        (void)strong_ev;
    }];
    [mlx_cb encodeWaitForEvent:q4_ev value:signal_value];
}
#endif // V41_ENABLE_MLX_BRIDGE

} // namespace omlx::v41::dspark
