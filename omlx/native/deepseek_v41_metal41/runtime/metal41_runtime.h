// SPDX-License-Identifier: MIT
// Pillar 1: Native C++20/ObjC++ Metal 4.1 Direct-Dispatch Runtime
// Manages MTLDevice, MTL4CommandQueue, MTL4Compiler/MTL4Archive PSO cache,
// ResidencyArena (25 <= 32 sets), and live Metal 4.1 verification primitives.

#pragma once

#include "../include/v41_metal41_abi.h"
#include "mmap_arena_loader.h"
#include "residency_arena.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41 {

struct CompileMetrics {
    bool ok = false;
    std::string error;
    std::string library_name;
    double compile_ms = 0.0;
    bool used_math_mode_safe = true;
    bool verified_device_new_library = false;
};

struct PipelineBuildOptions {
    uint32_t required_tg_x = 0u;
    uint32_t required_tg_y = 0u;
    uint32_t required_tg_z = 0u;
    uint32_t max_total_threads_per_tg = 0u;
    bool disable_contention_relief = true; // consistent with moe_dispatch & mhc_gate_multiseq_dispatch
    bool disable_shader_validation = true; // release default; overridden if MTL_SHADER_VALIDATION=1
    bool optimize_for_persistent_kernel = false;
};

struct PipelineMetrics {
    bool ok = false;
    std::string error;
    std::string pipeline_name;
    double build_ms = 0.0;
    uint32_t max_total_threads_per_tg = 0;
    uint32_t thread_execution_width = 0;
    uint64_t static_threadgroup_memory_bytes = 0;
    bool persistent = false;
    bool loaded_from_archive = false;
    bool contention_relief_disabled = false;
    bool shader_validation_disabled = false;
};

struct PrngStreamBenchResult {
    bool ok = false;
    std::string error;
    uint64_t total_bytes = 0;
    uint32_t num_slabs = 0;
    uint32_t dispatches = 40;
    uint32_t num_tgs = 4096;
    uint32_t tg_size = 256;
    double gpu_med_ms = 0.0;
    double gpu_min_ms = 0.0;
    double wall_med_ms = 0.0;
    double gpu_med_gbs = 0.0;
    double gpu_peak_gbs = 0.0;
    double wall_med_gbs = 0.0;
    bool nonzero = false;
};

struct CoherentBarrierBenchResult {
    bool ok = false;
    std::string error;
    uint32_t num_tgs = 160;
    uint32_t n_rounds = 560;
    uint32_t payload_bytes = 16384;
    double gpu_med_ms = 0.0;
    double wall_med_ms = 0.0;
    double us_per_step = 0.0;
    bool cross_die_exact = false;
    uint32_t matched = 0;
    uint32_t expected = 0;
};

struct Gt4GiBCanaryResult {
    bool ok = false;
    std::string error;
    uint64_t buffer_bytes = 0;
    uint64_t canary_offset = 0;
    uint32_t mtl4_copy_chunks = 0;
    uint32_t mtl4_fill_chunks = 0;
    uint32_t mtl3_copy_chunks = 0;
    uint32_t mtl3_fill_chunks = 0;
    uint32_t mtl4_copy_cpu_val = 0;
    uint32_t mtl4_copy_gpu_val = 0;
    uint32_t mtl4_fill_cpu_val = 0;
    uint32_t mtl4_fill_gpu_val = 0;
    uint32_t mtl3_copy_cpu_val = 0;
    uint32_t mtl3_fill_cpu_val = 0;
    bool mtl4_copy_pass = false;
    bool mtl4_fill_pass = false;
    bool mtl3_copy_pass = false;
    bool mtl3_fill_pass = false;
};

struct MultiQueueCoexistResult {
    bool ok = false;
    std::string error;
    uint32_t q4_sets = 0;
    uint32_t q3_sets = 0;
    uint32_t total_active_sets = 0;
    bool pass_no_sigabrt = false;
};

// ============================================================================
// UP4-P2: TSan-Proven alignas(128) FeedbackRing<1024> Atomic Seqlock
// Zero raw-`this` capture, zero waitUntilSignaledValue: vs GCD feedbackQueue race,
// GPUStartTime==0.0 poison rejection, and sticky kTimeoutPending/kTimeoutFatal quarantine.
// ============================================================================

inline constexpr size_t kFeedbackRingSize = 1024u;
inline constexpr size_t kFeedbackRingMask = kFeedbackRingSize - 1u;

inline constexpr uint32_t kFeedbackFlagValidTiming  = 1u << 0;
inline constexpr uint32_t kFeedbackFlagPoisonTiming = 1u << 1;
inline constexpr uint32_t kFeedbackFlagGpuError     = 1u << 2;
inline constexpr uint32_t kFeedbackFlagStaleDropped = 1u << 3;

enum class Q4FaultState : int32_t {
    kHealthy = 0,
    kTimeoutPending = 1,
    kTimeoutFatal = 2,
};

enum class FeedbackReadStatus : uint8_t {
    Ok = 0,
    NotReady = 1,
    Overwritten = 2,
    TornRetry = 3,
};

struct alignas(128) FeedbackSlot {
    std::atomic<uint64_t> seq_ver{0};
    std::atomic<uint64_t> gpu_start_bits{0};
    std::atomic<uint64_t> gpu_end_bits{0};
    std::atomic<uint64_t> checksum{0};
    std::atomic<int64_t> error_code{0};
    std::atomic<uint32_t> meta_m{0};         // Token count (0 if unspecified; NEVER commit_count!)
    std::atomic<uint32_t> meta_g{0};         // Layer count / group size
    std::atomic<uint32_t> flags{0};
    std::atomic<uint32_t> commit_count{0};   // Number of committed CBs in this feedback entry
    std::atomic<uint32_t> meta_cb_kind{0};   // omlx::v41::CbKind
    std::atomic<uint32_t> meta_ctx_tokens{0};
    std::atomic<uint32_t> meta_batch{0};
    uint8_t pad[60]{};
};
static_assert(sizeof(FeedbackSlot) == 128u);
static_assert(alignof(FeedbackSlot) == 128u);
static_assert(std::is_standard_layout_v<FeedbackSlot>);
static_assert(std::is_trivially_destructible_v<FeedbackSlot>);

struct CommitFeedbackMeta {
    uint32_t meta_m = 0u;                  // Token count (0 if unspecified)
    uint32_t meta_g = 0u;                  // Layer count / group size
    uint32_t meta_cb_kind = kCbKindAux;    // omlx::v41::CbKind
    uint32_t meta_ctx_tokens = 0u;
    uint32_t meta_batch = 0u;
    uint32_t extra_flags = 0u;
};

struct FeedbackSample {
    uint64_t seq = 0;
    double gpu_start_s = 0.0;
    double gpu_end_s = 0.0;
    double gpu_dur_ms = 0.0;
    int64_t error_code = 0;
    uint32_t meta_m = 0;
    uint32_t meta_g = 0;
    uint32_t flags = 0;
    uint32_t commit_count = 0;
    uint32_t meta_cb_kind = kCbKindAux;
    uint32_t meta_ctx_tokens = 0;
    uint32_t meta_batch = 0;
    bool valid_timing = false;
};

struct FeedbackStats {
    int32_t fault_state = 0;
    int64_t fatal_error_code = 0;
    uint64_t max_published = 0;
    uint64_t drain_cursor = 1;
    uint64_t stale_ooo_count = 0;
    uint64_t overwritten_count = 0;
    uint64_t poison_rejected_count = 0;
    uint64_t skipped_gap_count = 0;
    size_t ring_size = kFeedbackRingSize;
};

inline constexpr int64_t kFeedbackGapSkipDeadlineNs = 5'000'000LL;  // RT2-D4-07: 5 ms gap-skip

template <size_t N = kFeedbackRingSize>
class FeedbackRing {
public:
    static_assert(N >= 2u && (N & (N - 1u)) == 0u, "FeedbackRing size must be power of 2");
    static constexpr size_t kMask = N - 1u;

    uint64_t alloc_seq() noexcept {
        return next_feedback_seq_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    }

    static uint64_t compute_checksum(
        uint64_t seq,
        uint64_t start_bits,
        uint64_t end_bits,
        int64_t err,
        uint32_t m,
        uint32_t g,
        uint32_t fl,
        uint32_t commit_count = 0u,
        uint32_t cb_kind = 0u,
        uint32_t ctx_tokens = 0u,
        uint32_t batch = 0u) noexcept {
        return start_bits ^ end_bits ^ (seq * 0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(err) * 0xBF58476D1CE4E5B9ULL) ^
               (static_cast<uint64_t>(m) << 32) ^ static_cast<uint64_t>(g) ^
               (static_cast<uint64_t>(fl) << 16) ^
               (static_cast<uint64_t>(commit_count) * 0x94D049BB133111EBULL) ^
               (static_cast<uint64_t>(cb_kind) << 40) ^
               (static_cast<uint64_t>(ctx_tokens) * 0xD6E8FEB86659FD93ULL) ^
               (static_cast<uint64_t>(batch) << 48);
    }

    static bool is_valid_gpu_interval(double gpu_start_s, double gpu_end_s) noexcept {
        return (gpu_start_s > 0.0) && (gpu_end_s > gpu_start_s) &&
               std::isfinite(gpu_start_s) && std::isfinite(gpu_end_s);
    }

    void publish_with_meta(
        uint64_t seq,
        double gpu_start_s,
        double gpu_end_s,
        int64_t error_code,
        uint32_t commit_count,
        const CommitFeedbackMeta& meta) noexcept {
        if (seq == 0ULL) {
            return;
        }
        if (error_code != 0) {
            mark_timeout_fatal(error_code);
        }

        uint32_t flags = meta.extra_flags;
        if (error_code != 0) {
            flags |= kFeedbackFlagGpuError;
        }
        double s_store = gpu_start_s;
        double e_store = gpu_end_s;
        if (is_valid_gpu_interval(gpu_start_s, gpu_end_s)) {
            flags |= kFeedbackFlagValidTiming;
        } else {
            flags |= kFeedbackFlagPoisonTiming;
            s_store = 0.0;
            e_store = 0.0;
            poison_rejected_count_.fetch_add(1ULL, std::memory_order_relaxed);
        }

        FeedbackSlot& sl = slots_[seq & kMask];
        // Stale out-of-order guard: never overwrite a newer sequence number!
        if ((sl.seq_ver.load(std::memory_order_relaxed) >> 1) >= seq) {
            stale_ooo_count_.fetch_add(1ULL, std::memory_order_relaxed);
            return;
        }

        const uint64_t sb = std::bit_cast<uint64_t>(s_store);
        const uint64_t eb = std::bit_cast<uint64_t>(e_store);
        const uint64_t chk = compute_checksum(
            seq, sb, eb, error_code, meta.meta_m, meta.meta_g, flags,
            commit_count, meta.meta_cb_kind, meta.meta_ctx_tokens, meta.meta_batch);

        // Odd version marks write in progress.
        sl.seq_ver.store((seq << 1) | 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        sl.gpu_start_bits.store(sb, std::memory_order_relaxed);
        sl.gpu_end_bits.store(eb, std::memory_order_relaxed);
        sl.checksum.store(chk, std::memory_order_relaxed);
        sl.error_code.store(error_code, std::memory_order_relaxed);
        sl.meta_m.store(meta.meta_m, std::memory_order_relaxed);
        sl.meta_g.store(meta.meta_g, std::memory_order_relaxed);
        sl.flags.store(flags, std::memory_order_relaxed);
        sl.commit_count.store(commit_count, std::memory_order_relaxed);
        sl.meta_cb_kind.store(meta.meta_cb_kind, std::memory_order_relaxed);
        sl.meta_ctx_tokens.store(meta.meta_ctx_tokens, std::memory_order_relaxed);
        sl.meta_batch.store(meta.meta_batch, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        // Even version publishes completed entry.
        sl.seq_ver.store(seq << 1, std::memory_order_relaxed);
        cas_max(max_published_, seq);
    }

    void publish(
        uint64_t seq,
        double gpu_start_s,
        double gpu_end_s,
        int64_t error_code,
        uint32_t meta_m,
        uint32_t meta_g,
        uint32_t extra_flags = 0u) noexcept {
        CommitFeedbackMeta meta{};
        meta.meta_m = meta_m;
        meta.meta_g = meta_g;
        meta.extra_flags = extra_flags;
        publish_with_meta(seq, gpu_start_s, gpu_end_s, error_code, 1u, meta);
    }

    FeedbackReadStatus try_read(uint64_t want, FeedbackSample& out, uint64_t& obs_seq) const noexcept {
        if (want == 0ULL) {
            return FeedbackReadStatus::NotReady;
        }
        const FeedbackSlot& sl = slots_[want & kMask];
        const uint64_t v1 = sl.seq_ver.load(std::memory_order_acquire);
        if (v1 == 0ULL || (v1 & 1ULL) != 0ULL) {
            return FeedbackReadStatus::NotReady;
        }
        const uint64_t s1 = v1 >> 1;
        if (s1 < want) {
            return FeedbackReadStatus::NotReady;
        }
        if (s1 > want) {
            obs_seq = s1;
            return FeedbackReadStatus::Overwritten;
        }

        const uint64_t sb = sl.gpu_start_bits.load(std::memory_order_relaxed);
        const uint64_t eb = sl.gpu_end_bits.load(std::memory_order_relaxed);
        const uint64_t chk = sl.checksum.load(std::memory_order_relaxed);
        const int64_t err = sl.error_code.load(std::memory_order_relaxed);
        const uint32_t m = sl.meta_m.load(std::memory_order_relaxed);
        const uint32_t g = sl.meta_g.load(std::memory_order_relaxed);
        const uint32_t fl = sl.flags.load(std::memory_order_relaxed);
        const uint32_t cc = sl.commit_count.load(std::memory_order_relaxed);
        const uint32_t cb_kind = sl.meta_cb_kind.load(std::memory_order_relaxed);
        const uint32_t ctx_tokens = sl.meta_ctx_tokens.load(std::memory_order_relaxed);
        const uint32_t batch = sl.meta_batch.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t v2 = sl.seq_ver.load(std::memory_order_relaxed);
        if (v1 != v2) {
            return FeedbackReadStatus::TornRetry;
        }
        if (chk != compute_checksum(s1, sb, eb, err, m, g, fl, cc, cb_kind, ctx_tokens, batch)) {
            return FeedbackReadStatus::TornRetry;
        }

        const double gs = std::bit_cast<double>(sb);
        const double ge = std::bit_cast<double>(eb);
        const bool valid_t =
            ((fl & kFeedbackFlagValidTiming) != 0u) &&
            ((fl & kFeedbackFlagPoisonTiming) == 0u) &&
            is_valid_gpu_interval(gs, ge);
        out.seq = s1;
        out.gpu_start_s = valid_t ? gs : 0.0;
        out.gpu_end_s = valid_t ? ge : 0.0;
        out.gpu_dur_ms = valid_t ? ((ge - gs) * 1000.0) : 0.0;
        out.error_code = err;
        out.meta_m = m;
        out.meta_g = g;
        out.flags = fl;
        out.commit_count = cc;
        out.meta_cb_kind = cb_kind;
        out.meta_ctx_tokens = ctx_tokens;
        out.meta_batch = batch;
        out.valid_timing = valid_t;
        return FeedbackReadStatus::Ok;
    }

    size_t drain(
        size_t max_samples,
        std::vector<FeedbackSample>& out,
        int64_t now_ns_override = -1) noexcept {
        std::lock_guard<std::mutex> drain_lock(drain_mu_);
        out.clear();
        if (max_samples == 0u) {
            return 0u;
        }
        out.reserve(max_samples);
        uint64_t cursor = drain_cursor_.load(std::memory_order_acquire);
        const uint64_t max_pub = max_published_.load(std::memory_order_acquire);
        size_t torn_budget = 64u;
        auto get_now_ns = [&]() noexcept -> int64_t {
            if (now_ns_override >= 0) {
                return now_ns_override;
            }
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        while (out.size() < max_samples && cursor <= max_pub) {
            FeedbackSample sample{};
            uint64_t obs = 0ULL;
            const auto st = try_read(cursor, sample, obs);
            if (st == FeedbackReadStatus::Ok) {
                if (gap_wait_seq_ == cursor) {
                    gap_wait_seq_ = 0ULL;
                }
                out.push_back(sample);
                ++cursor;
            } else if (st == FeedbackReadStatus::Overwritten) {
                if (obs > cursor) {
                    overwritten_count_.fetch_add(obs - cursor, std::memory_order_relaxed);
                    cursor = obs;
                } else {
                    ++cursor;
                }
                gap_wait_seq_ = 0ULL;
            } else if (st == FeedbackReadStatus::TornRetry) {
                if (torn_budget == 0u) {
                    break;
                }
                --torn_budget;
            } else {
                if (max_pub > cursor && (max_pub - cursor) > (N / 2u)) {
                    overwritten_count_.fetch_add(1ULL, std::memory_order_relaxed);
                    ++cursor;
                    gap_wait_seq_ = 0ULL;
                } else if (max_pub > cursor) {
                    const int64_t now_ns = get_now_ns();
                    if (gap_wait_seq_ != cursor) {
                        gap_wait_seq_ = cursor;
                        gap_wait_start_ns_ = now_ns;
                        break;
                    }
                    if ((now_ns - gap_wait_start_ns_) >= kFeedbackGapSkipDeadlineNs) {
                        skipped_gap_count_.fetch_add(1ULL, std::memory_order_relaxed);
                        ++cursor;
                        gap_wait_seq_ = 0ULL;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        drain_cursor_.store(cursor, std::memory_order_release);
        return out.size();
    }

    void mark_timeout_pending() noexcept {
        int32_t cur = fault_state_.load(std::memory_order_acquire);
        while (cur < static_cast<int32_t>(Q4FaultState::kTimeoutPending)) {
            if (fault_state_.compare_exchange_weak(
                    cur,
                    static_cast<int32_t>(Q4FaultState::kTimeoutPending),
                    std::memory_order_release,
                    std::memory_order_acquire)) {
                break;
            }
        }
    }

    void mark_timeout_fatal(int64_t error_code) noexcept {
        if (error_code != 0) {
            int64_t expected = 0;
            fatal_error_code_.compare_exchange_strong(
                expected, error_code, std::memory_order_release, std::memory_order_relaxed);
        }
        fault_state_.store(static_cast<int32_t>(Q4FaultState::kTimeoutFatal), std::memory_order_release);
    }

    Q4FaultState fault_state() const noexcept {
        return static_cast<Q4FaultState>(fault_state_.load(std::memory_order_acquire));
    }

    uint64_t max_published() const noexcept {
        return max_published_.load(std::memory_order_acquire);
    }

    uint64_t drain_cursor() const noexcept {
        return drain_cursor_.load(std::memory_order_acquire);
    }

    uint64_t stale_ooo_count() const noexcept {
        return stale_ooo_count_.load(std::memory_order_relaxed);
    }

    uint64_t overwritten_count() const noexcept {
        return overwritten_count_.load(std::memory_order_relaxed);
    }

    uint64_t poison_rejected_count() const noexcept {
        return poison_rejected_count_.load(std::memory_order_relaxed);
    }

    uint64_t skipped_gap_count() const noexcept {
        return skipped_gap_count_.load(std::memory_order_relaxed);
    }

    FeedbackStats stats() const noexcept {
        FeedbackStats s{};
        s.fault_state = fault_state_.load(std::memory_order_acquire);
        s.fatal_error_code = fatal_error_code_.load(std::memory_order_acquire);
        s.max_published = max_published_.load(std::memory_order_acquire);
        s.drain_cursor = drain_cursor_.load(std::memory_order_acquire);
        s.stale_ooo_count = stale_ooo_count_.load(std::memory_order_relaxed);
        s.overwritten_count = overwritten_count_.load(std::memory_order_relaxed);
        s.poison_rejected_count = poison_rejected_count_.load(std::memory_order_relaxed);
        s.skipped_gap_count = skipped_gap_count_.load(std::memory_order_relaxed);
        s.ring_size = N;
        return s;
    }

private:
    static void cas_max(std::atomic<uint64_t>& dst, uint64_t v) noexcept {
        uint64_t cur = dst.load(std::memory_order_relaxed);
        while (v > cur &&
               !dst.compare_exchange_weak(
                   cur, v, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    FeedbackSlot slots_[N]{};
    std::atomic<uint64_t> next_feedback_seq_{0};
    std::atomic<uint64_t> max_published_{0};
    std::atomic<uint64_t> drain_cursor_{1};
    std::atomic<uint64_t> stale_ooo_count_{0};
    std::atomic<uint64_t> overwritten_count_{0};
    std::atomic<uint64_t> poison_rejected_count_{0};
    std::atomic<uint64_t> skipped_gap_count_{0};
    mutable std::mutex drain_mu_;
    uint64_t gap_wait_seq_ = 0ULL;
    int64_t gap_wait_start_ns_ = 0LL;
    std::atomic<int32_t> fault_state_{static_cast<int32_t>(Q4FaultState::kHealthy)};
    std::atomic<int64_t> fatal_error_code_{0};
};

using FeedbackSharedState = FeedbackRing<kFeedbackRingSize>;

class Metal41Runtime {
public:
    explicit Metal41Runtime(const std::string& archive_path = "");
    ~Metal41Runtime();

    Metal41Runtime(const Metal41Runtime&) = delete;
    Metal41Runtime& operator=(const Metal41Runtime&) = delete;

    bool is_ready() const;
    std::string init_error() const;

    // Lightweight static query for default Metal device name (zero queue/compiler allocation).
    static std::string default_device_name();

    std::string device_name() const;
    uint64_t recommended_max_working_set_bytes() const;
    uint64_t current_allocated_bytes() const;

    // Preprocess local #include "..." directives relative to base_dir so runtime
    // MSL 4.1 compilation shares v41_metal41_abi.h with zero hand-mirrored structs.
    static bool preprocess_metal_includes(
        const std::string& source,
        const std::string& base_dir,
        std::string& expanded_out,
        std::string& error_out);

    // Compile a .metal file via MTL4Compiler under MTLLanguageVersion4_1 + MTLMathModeSafe.
    // also_verify_device_library defaults to false to avoid redundant double compilation in production.
    CompileMetrics compile_metal_file(
        const std::string& file_path,
        const std::string& lib_name,
        bool math_mode_safe = true,
        bool also_verify_device_library = false);

    CompileMetrics compile_metal_source(
        const std::string& source,
        const std::string& lib_name,
        const std::string& include_base_dir,
        bool math_mode_safe = true,
        bool also_verify_device_library = false);

    // Build and cache a named compute PSO via MTL4Compiler (using loaded MTL4Archive if available).
    PipelineMetrics create_pipeline(
        const std::string& lib_name,
        const std::string& func_name,
        const std::string& pso_name = "",
        bool persistent = false);

    PipelineMetrics create_pipeline(
        const std::string& lib_name,
        const std::string& func_name,
        const std::string& pso_name,
        bool persistent,
        const PipelineBuildOptions& opts);

    // Persist captured PSO binaries via MTL4PipelineDataSetSerializer -> MTL4Archive file.
    bool save_pipeline_archive(const std::string& archive_path, std::string& error_out);
    bool load_pipeline_archive(const std::string& archive_path, std::string& error_out);
    bool has_loaded_archive() const;

    ResidencyArena& arena();
    const ResidencyArena& arena() const;

    // Live silicon verification & benchmark helpers (Pillar 1 A/B criteria).
    PrngStreamBenchResult benchmark_prng_stream(
        uint64_t total_bytes,
        uint32_t num_slabs = 10u,
        uint32_t num_tgs = 4096u,
        uint32_t tg_size = 256u,
        int warmup = 2,
        int iters = 6);

    CoherentBarrierBenchResult benchmark_coherent_barriers(
        uint32_t num_tgs = 160u,
        uint32_t n_rounds = 560u,
        uint32_t payload_bytes = 16384u,
        int warmup = 2,
        int iters = 6);

    Gt4GiBCanaryResult verify_gt4gib_copy_fill_canaries(
        uint64_t buffer_bytes = (5ULL << 30));

    MultiQueueCoexistResult verify_multiqueue_coexistence(
        uint32_t q4_sets = 32u,
        uint32_t q3_sets = 10u);

    // Load a real unpacked .safetensors shard via 16T F_NOCACHE pread (<= 4 GiB chunks)
    // returning an RAII LoadedChunkHandle that keeps buffers retained & resident on q4 (DEV-02).
    bool load_safetensors_nocache(
        const std::string& path,
        const std::vector<std::string>& tensor_filter,
        uint64_t max_chunk_bytes,
        int32_t target_slab_id,
        V41SlabRole role,
        std::shared_ptr<LoadedChunkHandle>& handle_out,
        std::string& error_out);

    // Live Metal 4.1 GPU readback of a uint32 at `byte_offset` inside a retained LoadedChunkHandle.
    bool gpu_read_u32_from_handle(
        const LoadedChunkHandle& handle,
        size_t buf_index,
        uint64_t byte_offset,
        uint32_t& val_out,
        std::string& error_out);

    // Execute GPU page-touch on a mapped slab in ResidencyArena (returns XOR checksum + mincore %).
    bool gpu_touch_slab(
        uint32_t slab_id,
        uint32_t& xor_checksum_out,
        double& mincore_after_pct_out,
        double& elapsed_ms_out,
        std::string& error_out);

    // Track and drain in-flight q4 command buffers (used by ResidencyArena / StatePool fences).
    void record_queue4_signal(uint64_t signal_val);
    uint64_t last_queue4_signal() const noexcept;
    // Monotonically incremented on every Metal41Runtime construction (model reload resets shared_event to 0!).
    uint64_t runtime_epoch() const noexcept;
    bool wait_for_queue4_signal(
        uint64_t signal_val, uint64_t timeout_ms = 10000ULL, std::string* error_out = nullptr) const;
    uint64_t signaled_event_value() const;
    bool wait_for_queue4_idle(uint64_t timeout_ms = 10000ULL, std::string* error_out = nullptr) const;

    // UP4-P2: Lock-free cursor drain of per-commit MTL4CommitOptions feedback samples.
    // Eliminates waitUntilSignaledValue: vs GCD feedbackQueue race.
    std::vector<FeedbackSample> drain_commit_feedback(size_t max_samples = 64u) const;
    FeedbackStats feedback_stats() const;
    Q4FaultState q4_fault_state() const noexcept;
    void record_q4_timeout_pending() noexcept;
    void record_q4_timeout_fatal(int64_t error_code) noexcept;

    // Auto-resolve Cryptex Metal 4.1 compiler binary (`TOOLCHAINS=` / `xcodebuild -showComponent MetalToolchain`
    // / cryptexd mount scan). Returns absolute path to `metal` binary or empty string if unavailable.
    static std::string resolve_cryptex_metal_compiler_path(std::string* toolchain_id_out = nullptr);

    // Deterministic SHA-256 hex digest covering all 9 Option 3B shaders (p1..p8 + p9_dspark_q4_mtp.metal
    // when present) plus canonical ABI/dispatch headers for `.mtlarc` binary archive cache validation.
    static std::string compute_shader_bundle_sha256(
        const std::string& native_root_dir,
        uint32_t* hashed_shader_count_out = nullptr,
        std::string* error_out = nullptr);

    // Count of runtimes quarantined in close() due to q4 drain timeout (DEV-04 safety metric).
    static uint64_t quarantined_runtime_count() noexcept;

    // UP4-P4 Strict Lock-Order Hierarchy (13-level DAG):
    //   L0_q4_gpu_gate (pure C++, acquired BEFORE GIL & forward_mu)
    //     -> ... -> L5.5_q4_commit_mu (leaf around queue4 commits & residency-set mutations;
    //                NEVER held across wait_for_queue4_idle() or arena->close()!).
    static std::mutex& q4_gpu_gate_mutex() noexcept;
    static std::unique_lock<std::mutex> lock_q4_gpu_gate() noexcept;
    bool is_closing() const noexcept;

    // Execute a queue4/residency mutation strictly under Leaf Level 5.5 q4_commit_mu.
    // Returns false without running `fn` if runtime is closing or uninitialized.
    bool with_q4_commit_lock(const std::function<void()>& fn) const;

    // Release all Metal pipelines, libraries, residency sets, and buffers deterministically.
    // On q4 drain timeout (DEV-04), quarantines live GPU objects and skips destructive release.
    void close();

#ifdef __OBJC__
    id<MTLDevice> device() const;
    id<MTL4CommandQueue> queue4() const;
    id<MTLCommandQueue> queue3() const;
    id<MTL4Compiler> compiler() const;
    id<MTLSharedEvent> shared_event() const;
    id<MTLFence> overlap_fence() const;
    id<MTLComputePipelineState> get_pipeline(const std::string& pso_name) const;
    uint64_t next_event_value();

    // Leaf Level 5.5 q4 commit wrapper (no event signal). Returns false if closing/not ready.
    bool commit_q4_locked(
        id<MTL4CommandBuffer> const* cbs,
        size_t count,
        MTL4CommitOptions* options = nil);

    // Atomically waits on shared_event >= wait_event_val, commits command buffers to q4, signals
    // the next event value, and records last_q4_signal_val under q4_commit_mu (UP1-P13 2-CB L14).
    uint64_t wait_commit_and_signal_q4(
        uint64_t wait_event_val,
        id<MTL4CommandBuffer> const* cbs,
        size_t count,
        MTL4CommitOptions* options = nil);

    // Atomically waits for wait_event_val on shared_event (when > 0), commits command buffers to q4,
    // allocates the next event value, signals shared_event, and records last_q4_signal_val under
    // q4_commit_mu (eliminates concurrent commit/signal races and orders split CBs on GPU).
    // Returns 0ULL immediately (fail-closed) when q4_fault_state() == Q4FaultState::kTimeoutFatal.
    uint64_t commit_and_signal_q4(
        id<MTL4CommandBuffer> const* cbs,
        size_t count,
        MTL4CommitOptions* options = nil,
        uint64_t wait_event_val = 0ULL,
        const CommitFeedbackMeta* meta = nullptr);

    // Unconditionally waits for q4 idle BEFORE calling [cmd_alloc reset] (prevents allocator reuse races).
    // Returns false and SKIPS [cmd_alloc reset] if wait_for_queue4_idle times out.
    bool reset_command_allocator_safe(
        id<MTL4CommandAllocator> cmd_alloc,
        uint64_t timeout_ms = 10000ULL,
        std::string* error_out = nullptr) const;

    // UP3-P2 (RT2-D5-03) + UP3-P10d: Per-slot Arm B intra-chunk allocator fence tracking (replaces global drain mid-chunk!).
    // Keeps kNumDescriptorSlots == 3u unchanged; uses separate kArmBIntraStepAllocSlots (5u).
    void record_arm_b_slot_signal(uint32_t slot, uint64_t signal_val) noexcept;
    bool reset_command_allocator_after_fence(
        id<MTL4CommandAllocator> cmd_alloc,
        uint64_t slot_fence_val,
        uint64_t timeout_ms = 10000ULL,
        std::string* error_out = nullptr) const;
    bool wait_for_arm_b_slot(
        uint32_t slot,
        uint64_t timeout_ms = 10000ULL,
        std::string* error_out = nullptr) const;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace v41
