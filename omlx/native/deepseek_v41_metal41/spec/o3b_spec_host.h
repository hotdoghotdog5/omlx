// SPDX-License-Identifier: MIT
// Option 3B v3 Host Speculative Engine (O3B-P4 + O3B-P5):
//   1. CPU C++20 IEEE-754 FP64 Prefix-Clamped Sign-Split Tree HSD + RRSw + spines=1
//      (L1 < 1e-12, ~1.08 us, duplicate/zero/NaN guards, S=512 + exact_flag==0 fallback)
//   2. C++20 Reversed Static SA (SA-IS + O(1) bkt_start + r-l==1 fast path) +
//      8K Unified Open-Addressed SAM (Layout B, 1.063 MiB/slot) +
//      Tenant-Scoped Prefix Trie + Persistent SpinPool (1T..16T + 25 us guard)
//   3. Temp-Split (T=0 vs T>0) 2-Scalar Online Platt + Two-Tier 2D (R_cap, M) KKT
//      AdaptiveSpecController (K=0 bypass with update_dspark_ring=true, R_max=6,
//      M-tile snap, sum(R_i)<=192 @ B>=16) + Signed Continuous-Time DRR.
#pragma once

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace o3b::spec {

inline constexpr int32_t kVocabSize = 129280;
inline constexpr int32_t kSamMaxLen = 8192;
inline constexpr int32_t kSamMaxStates = 2 * kSamMaxLen + 2; // 16,386 (< 2^15)
inline constexpr uint32_t kSamHashSize = 65536;              // load <= 0.375
inline constexpr uint32_t kSamHashMask = kSamHashSize - 1;
inline constexpr uint32_t kSamEmptyKey = 0xFFFFFFFFu;

// UP4-P9 (RT2-D5-05 / RT2-D5-06) binding host constants:
inline constexpr int32_t kDefaultSasamMaxThreads = 4;
inline constexpr int32_t kDefaultSasamDeadlineUs = 250;
inline constexpr size_t kSAArtifactSlabSlots = 36; // 32 live slots + 4 in-flight async rebuilds
inline constexpr size_t kDefaultMaxTenants = 32;   // LRU-32 cap (fixes 876 MiB unbounded leak)

// UP7-P10 Wave 2 (NP-8 x FC[9]) constants — exact RT2-D1-20/21 specifications
inline constexpr size_t kRlsNumBBins = 8;
inline constexpr size_t kRlsNumCtxBinsU = 5;
inline constexpr double kMoePriorCeMsPerExp = 0.723974; // c_e_v3 / 0.99292 GB/s
inline constexpr double kMoeCeClampLo = 0.35;
inline constexpr double kMoeCeClampHi = 2.00;
inline constexpr double kMoeDefaultGamma = 0.985;
inline constexpr double kMoeDefaultRidgeLambda = 0.5;
inline constexpr double kW0Up7CliffMinDeltaMs = 0.25;
inline constexpr size_t kBatchMask384Layers = 40;
inline constexpr size_t kBatchMask384StrideU32 = 32; // 12 active + 20 pad = 128 B/layer
inline constexpr size_t kBatchMask384ActiveU32 = 12;
inline constexpr size_t kBatchMask384Bytes =
    kBatchMask384Layers * kBatchMask384StrideU32 * sizeof(uint32_t); // 5,120 B
inline constexpr size_t kBatchMask384Ring3Bytes =
    kBatchMask384Bytes * 3; // 15,360 B (15.00 KiB)

inline constexpr int32_t kWaterfillCapB16 = 192;
inline constexpr int32_t kDefaultRMax = 6;
inline constexpr int32_t kMaxSpinThreads = 16;
inline constexpr int32_t kHierPlattMaxDepth = 8;
inline constexpr double  kHierPlattTauPrior = 16.0;
inline constexpr double  kHierPlattNeffDecay = 0.995;
inline constexpr double  kHierPlattAMin = 0.25;
inline constexpr double  kHierPlattAMax = 3.0;
inline constexpr double  kHierPlattBMin = -3.0;
inline constexpr double  kHierPlattBMax = 3.0;
inline constexpr double  kHierPlattDeltaMax = 1.0;
inline constexpr int32_t kRlsNumBatchBins = 8;
inline constexpr int32_t kRlsNumCtxBins = 5;
inline constexpr int32_t kRlsNumCells = kRlsNumBatchBins * kRlsNumCtxBins; // 40 cells
inline constexpr int32_t kRlsNumKnots = 8;
inline constexpr int32_t kDefaultK0HysteresisLowEce = 1;
inline constexpr int32_t kDefaultK0ProbeInterval = 8;
inline constexpr int32_t kDraftMaxNeural = 5;
inline constexpr int32_t kRMaxNeural = kDraftMaxNeural + 1;
inline constexpr int32_t kModeAMinMatchLen = 10;
inline constexpr double kModeAPempMin = 0.85;
inline constexpr int32_t kModeAWideMatchLen = 24;
inline constexpr int32_t kModeAProbeK = 5;
inline constexpr int32_t kModeAWideMaxK = 11;    // R_i <= 12 (B >= 5)
inline constexpr int32_t kModeAWideMaxK64 = 63;  // NP-9: R_i <= 64 unlocked for B=1..4!
inline constexpr int32_t kModeAQuietMissLimit = 4;
inline constexpr int32_t kModeAQuietCycles = 8;

// NP-9 Chunked Immutable-Epoch SAM + SA constants (RT2-D5 proven 1.5131 GiB for 32 x 4M!)
inline constexpr uint32_t kSam64KTailCap = 65536u;
inline constexpr uint32_t kSam64KMaxStates = 2u * kSam64KTailCap + 2u; // 131,074 (< 2^18)
inline constexpr uint32_t kSam64KMaxEdges = 3u * kSam64KTailCap;       // 196,608
inline constexpr uint32_t kSam64KHtabSize = 1u << 19;                  // 524,288 (load <= 0.375)
inline constexpr uint32_t kSam64KHtabMask = kSam64KHtabSize - 1u;
inline constexpr uint32_t kEpoch256KPayload = 262144u;                 // 256K payload tokens/epoch
inline constexpr uint32_t kEpochHaloLen = 256u;                        // 256-tok overlap halo (100% retention!)
inline constexpr uint64_t kSamCapBytesHighSlabs = 2ULL * 1024ULL * 1024ULL * 1024ULL; // <= 2.0 GiB @ >=4 KV slabs
inline constexpr uint64_t kSamCapBytesLowSlabs  = 4ULL * 1024ULL * 1024ULL * 1024ULL; // <= 4.0 GiB @ <=3 KV slabs
inline constexpr int32_t kRMaxModeA = kModeAWideMaxK + 1;
inline constexpr double kDefaultCycleMsSloRatio = 1.15;
inline constexpr double kDefaultLowPItlSloRatio = 1.15;
inline constexpr int32_t kSamAsyncRebuildTrigger = kSamMaxLen - 1024; // 7,168 (< 8,192)
inline constexpr int32_t kSamAsyncRebuildKeep = 4096;

// UP2-P11 EcoSpec W0-D5-TRACE gate & budget constants
inline constexpr double kEcoSpecStdDu40LMin = 0.60;
inline constexpr double kEcoSpecRPredMin = 0.45;
inline constexpr int32_t kEcoSpecFilteredMaxTopK = 64;
inline constexpr size_t kEcoSpecGateTopKSnapshotBytes = 40u * 32u * 48u; // 61,440 B = 60.0 KiB
inline constexpr bool kEcoSpecTier1DeferredToTrack2 = true; // 5.0625 MiB strictly Track II / Post-Sparrow-Tab36

// ============================================================================
// 1. CPU C++20 IEEE-754 FP64 Tree HSD + RRSw + spines=1
// ============================================================================

double neumaier_sum_fp64(const double* data, size_t n);

std::vector<double> sign_split_residual_fp64(
    const std::vector<double>& P,
    const std::vector<double>& Q,
    double log_rho);

// Exact CPU FP64 filtered categorical distribution matching mlx_lm / omlx make_sampler:
//   1) top_p on unscaled softmax probabilities (rank 0 always kept, keep rank r iff mass_above < top_p)
//   2) min_p on unscaled logits (keep z >= z_max + log(min_p) or r < min_tokens_to_keep)
//   3) top_k (keep top_k highest logits, tie-break token id ascending)
//   4) temperature scaling (1/T) & exact FP64 softmax over surviving support.
std::vector<double> filter_logits_probs_fp64(
    const std::vector<double>& logits,
    double temperature,
    double top_p = 1.0,
    int32_t top_k = 0,
    double min_p = 0.0,
    int32_t min_tokens_to_keep = 1);

struct SparseFilterResult {
    std::vector<int32_t> ids;
    std::vector<double> probs;
    bool empty_failclosed = false;
    bool used_fp64_fallback = false;
};

// UP1-P01 Design A v2: O(V) 256-bin descending float-order radix histogram +
// degree-7 Cody-Waite exp_neg (flush < -88.722839f to 0.0f) + FP64 Neumaier raw_sum +
// 1e-5 boundary certifier + signed int32/NaN/+Inf/T=0/subnormal-T guards.
SparseFilterResult filter_logits_probs_f32_v2(
    const float* logits,
    const uint8_t* mask_bits,
    uint32_t V,
    double temperature,
    double top_p = 1.0,
    int32_t top_k = 0,
    double min_p = 0.0,
    int32_t min_tokens_to_keep = 1,
    bool fail_closed_empty = false);

// Exact 1-step analytical L1 error & expected acceptance rate of speculative rejection
// with target P_filt (filtered by temp/top_p/top_k/min_p) and draft Q_filt.
std::pair<double, double> filtered_rejection_exact_l1_fp64(
    const std::vector<double>& target_logits,
    const std::vector<double>& draft_logits,
    double temperature,
    double top_p = 1.0,
    int32_t top_k = 0,
    double min_p = 0.0,
    int32_t min_tokens_to_keep = 1,
    bool filter_draft = true);

// Monte Carlo rejection sampler (100K-draw chi-squared lossless proof on CPU)
std::vector<int32_t> filtered_rejection_sample_batch_cpu(
    const std::vector<double>& target_logits,
    const std::vector<double>& draft_logits,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    int32_t min_tokens_to_keep,
    bool filter_draft,
    int32_t num_draws,
    uint64_t seed);

struct TreeHSDVerifyOutput {
    std::vector<int32_t> accepted_nodes;
    int32_t bonus_token = 0;
    int32_t stop_node = 0;
    bool used_dense_fallback = false;
    int32_t duplicate_siblings_blocked = 0;
    bool graft_terminated = false;
    bool dropped_root_qprime = false;
    bool spine_truncated_qprime = false;
    bool saw_det_fork_sibling = false;
    bool sam_graft_accepted = false;
};

struct SparseTargetSupport {
    std::vector<int32_t> ids;
    std::vector<double> probs;
    uint8_t exact_flag = 1;
    std::vector<double> dense_fallback_probs; // populated ONLY when exact_flag == 0
};

struct TreeSparkBatchVerifyOutput {
    std::vector<std::vector<int32_t>> accepted_nodes;
    std::vector<int32_t> accepted_counts;
    std::vector<std::vector<int32_t>> emitted_tokens;
    std::vector<int32_t> dense_fallback_rows;
    std::vector<int32_t> duplicate_siblings_blocked;
};

// Extract compact FP64 sparse top-S target support directly from raw FP32 logits
// (ZERO full [M, V] float64 cast — eliminates the 529.53 MB allocation in TreeSpark!).
SparseTargetSupport extract_sparse_target_support_fp32(
    const float* logits_fp32,
    size_t vocab_v,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<int32_t>& extra_ids = {},
    double tail_mass_tol = 1e-7);

// 1-CB C++ batch TreeSpark verifier: extracts sparse support directly from FP32 logits
// (NO 530 MB FP64 cast!), hoists ONE mt19937_64 RNG across all B rows, and runs linear
// O(|P|+|Q|) Tree HSD in C++!
TreeSparkBatchVerifyOutput treespark_verify_batch_fp32(
    const float* logits_fp32,
    size_t num_rows,
    size_t vocab_v,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<std::vector<int32_t>>& tree_token_ids,
    const std::vector<std::vector<int32_t>>& tree_parents,
    const std::vector<std::vector<uint8_t>>& is_spine_first,
    const std::vector<std::vector<uint8_t>>& is_graft_det,
    const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
    const std::vector<std::vector<std::vector<double>>>& draft_probs,
    const std::vector<std::vector<uint8_t>>& exact_flags,
    const std::vector<std::vector<double>>& u_draws,
    uint64_t seed = 2026ULL,
    bool allow_subprob_q_prime = false,
    bool is_block_verification = false);

struct EcoSpecGateDecision {
    bool enabled = false;
    std::string mode = "disabled"; // "disabled" | "t0_post_draw" | "unfiltered_predraw_dcut" | "filtered_zero_z_qprime"
    bool w0_trace_passed = false;
    bool net_win_passed = false;
    double verify_saving_ratio = 0.0;
    double cost_ratio = 0.0;
    size_t gate_topk_snapshot_bytes = kEcoSpecGateTopKSnapshotBytes;
    bool tier1_deferred_to_track2 = kEcoSpecTier1DeferredToTrack2;
    std::string reason;
};

EcoSpecGateDecision evaluate_ecospec_gate(
    double temperature,
    int32_t top_k,
    bool has_w0_trace,
    double std_du_40l,
    double r_pred,
    double delta_t_verify_ms,
    double t_cycle_ms,
    double delta_e_tau,
    double e_tau,
    double t_keep_ms);

struct TreeHSDExact2StepResult {
    double l1_tree_hsd = 0.0;
    double l1_token_rrsw = 0.0;
    double ev_tokens_tree_hsd = 0.0;
    double ev_tokens_token_rrsw = 0.0;
};

// Exact analytical 2-step joint marginal check for Tree HSD + RRSw + spines=1
TreeHSDExact2StepResult tree_hsd_verify_exact_2step(
    const std::vector<double>& P0,
    const std::vector<double>& Q0,
    const std::vector<std::vector<double>>& P1,
    const std::vector<std::vector<double>>& Q1);

// General multi-depth Tree HSD + RRSw + spines=1 verifier on compact S=512 support
// with per-row dense fallback when exact_flags[u] == 0.
// Supports exact Token-wise Zero-Z sub-probability q' (ALL 5 UP2-P11 sites fixed!) when
// allow_subprob_q_prime == true, while EXPLICITLY BANNING mixed L>=2 sub-probability
// Block-Verification HSD (proven max TVD = 0.1580!).
TreeHSDVerifyOutput tree_hsd_verify_step(
    const std::vector<int32_t>& token_ids,
    const std::vector<int32_t>& parents,
    const std::vector<uint8_t>& is_spine_first,
    const std::vector<uint8_t>& is_graft_det,
    const std::vector<std::vector<int32_t>>& target_ids,
    const std::vector<std::vector<double>>& target_probs,
    const std::vector<std::vector<int32_t>>& draft_ids,
    const std::vector<std::vector<double>>& draft_probs,
    const std::vector<uint8_t>& exact_flags,
    const std::unordered_map<int32_t, std::vector<double>>& dense_fallback_P,
    const std::vector<double>& u_draws,
    uint64_t seed,
    bool allow_subprob_q_prime = false,
    bool is_block_verification = false,
    const std::vector<uint8_t>& is_dropped_qprime = {},
    const std::vector<uint8_t>& truncated_after_node = {});

// NP-1 (RT1-D1-12): Fast C++20 TreeSpark T>0 FP64 softmax + sparse top-S support + dense fallback
// + Tree HSD batch verifier (replaces 189-379 MiB Python float64 upcast + .tolist() cliff at metal41_engine.py:1914!)
std::vector<TreeHSDVerifyOutput> treespark_verify_batch_logits_fp32(
    const float* logits_ptr,
    size_t total_rows,
    size_t vocab_size,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<std::vector<int32_t>>& tree_token_ids,
    const std::vector<std::vector<int32_t>>& tree_parents,
    const std::vector<std::vector<uint8_t>>& is_spine_first,
    const std::vector<std::vector<uint8_t>>& is_graft_det,
    const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
    const std::vector<std::vector<std::vector<double>>>& draft_probs,
    const std::vector<std::vector<uint8_t>>& exact_flags,
    const std::vector<std::unordered_map<int32_t, std::vector<double>>>& dense_fallback_P,
    const std::vector<std::vector<double>>& u_draws,
    uint64_t seed = 2026);

// ============================================================================
// 2. C++20 Reversed Static SA + 8K Unified Open-Addressed SAM + Tenant Trie + SpinPool
// ============================================================================

struct SAQueryResult {
    int32_t mlen = 0;
    int32_t l = 0;
    int32_t r = 0;
    int32_t cont_tok = -1;
    double p_emp = 0.0;
    std::vector<int32_t> draft_tokens;
};

class ReversedStaticSA {
public:
    int32_t L = 0;
    std::vector<int32_t> rev;
    std::vector<int32_t> sa;
    std::vector<int32_t> bkt_start; // [kVocabSize + 1], O(1) d=0 bucket

    void build(const std::vector<int32_t>& fwd_tokens);
    void clear();
    SAQueryResult query(
        const int32_t* tail,
        int32_t tail_len,
        int32_t max_d = 32,
        int32_t max_cont = 16) const;
};

struct SAMQueryResult {
    int32_t mlen = 0;
    int32_t cont_tok = -1;
    std::vector<int32_t> draft_tokens;
};

// Layout B: Unified Open-Addressed uint32_t Key Table (1.063 MiB/slot, 65,536 slots)
class UnifiedOASAM {
public:
    struct Node {
        int32_t link;
        int32_t len;
        int32_t endpos;
        int32_t clone_head;
    };
    struct HashSlot {
        uint32_t key;
        int32_t to;
    };
    struct CloneEdge {
        int32_t tok;
        int32_t next;
    };

    UnifiedOASAM();
    ~UnifiedOASAM();
    UnifiedOASAM(const UnifiedOASAM&) = delete;
    UnifiedOASAM& operator=(const UnifiedOASAM&) = delete;
    UnifiedOASAM(UnifiedOASAM&&) noexcept;
    UnifiedOASAM& operator=(UnifiedOASAM&&) noexcept;
    void reset_fast();
    void swap_from(UnifiedOASAM& other) noexcept;
    void extend(int32_t tok);
    void poll_async_rebuild();
    bool async_rebuild_in_flight() const;
    int32_t async_rebuild_count() const;
    SAMQueryResult query_earlier(
        const int32_t* tail,
        int32_t tlen,
        int32_t max_cont = 16) const;
    size_t footprint_bytes() const;
    int32_t num_tokens() const { return static_cast<int32_t>(tokens_.size()); }
    int32_t num_states() const { return sz_; }

private:
    struct AsyncRebuildState;
    static inline uint32_t pack_key(int32_t s, int32_t tok) {
        return (static_cast<uint32_t>(s) << 17) | static_cast<uint32_t>(tok);
    }
    static inline uint32_t hash_key(uint32_t k) {
        k ^= k >> 16;
        k *= 0x7feb352du;
        k ^= k >> 15;
        k *= 0x846ca68bu;
        k ^= k >> 16;
        return k;
    }

    int32_t find_edge(int32_t s, int32_t tok) const;
    void insert_new_edge(int32_t s, int32_t tok, int32_t to);
    void update_edge(int32_t s, int32_t tok, int32_t to);
    void extend_core(int32_t tok);
    void start_async_rebuild();
    void finish_async_rebuild(bool wait);
    void cancel_async_rebuild();

    std::vector<Node> nodes_;
    std::vector<HashSlot> htab_;
    std::vector<uint32_t> touched_htab_;
    std::vector<CloneEdge> cedges_;
    std::vector<int32_t> tokens_;
    int32_t sz_ = 1;
    int32_t last_ = 0;
    std::unique_ptr<AsyncRebuildState> async_rebuild_;
};

// Strictly tenant-scoped suffix/prefix trie (0 cross-tenant leaks, LRU-32 bounded!)
struct FlatCSRTrie {
    std::vector<int32_t> tok;
    std::vector<int32_t> next_tok;
    std::vector<uint32_t> hits;
    std::vector<uint32_t> first_child;
    std::vector<uint32_t> num_children;
    std::vector<int32_t> edge_tok;
    std::vector<int32_t> edge_dst;
    int32_t max_depth = 32;

    size_t footprint_bytes() const {
        return tok.size() * sizeof(int32_t)
            + next_tok.size() * sizeof(int32_t)
            + hits.size() * sizeof(uint32_t)
            + first_child.size() * sizeof(uint32_t)
            + num_children.size() * sizeof(uint32_t)
            + edge_tok.size() * sizeof(int32_t)
            + edge_dst.size() * sizeof(int32_t);
    }
};

class TenantPrefixTrie {
public:
    struct TrieMatch {
        int32_t mlen = 0;
        std::vector<int32_t> draft_tokens;
    };

    explicit TenantPrefixTrie(
        int32_t max_depth = 32,
        size_t max_nodes_per_tenant = 65536,
        size_t max_tenants = kDefaultMaxTenants);
    void insert_sequence(const std::string& tenant_id, const std::vector<int32_t>& tokens);
    // O(1) move-adopt of a pre-built single-tenant trie staged on a background builder thread.
    void adopt_staged_tenant(const std::string& tenant_id, TenantPrefixTrie& staged);
    TrieMatch query_suffix(
        const std::string& tenant_id,
        const int32_t* tail,
        int32_t tlen,
        int32_t max_cont = 16) const;
    FlatCSRTrie build_flat_csr(const std::string& tenant_id) const;
    void evict_tenant(const std::string& tenant_id);
    void clear_all();
    size_t tenant_count() const { return tenants_.size(); }
    size_t max_tenants() const { return max_tenants_; }
    size_t memory_bytes() const;

private:
    struct TrieNode {
        int32_t tok = -1;
        int32_t next_tok = -1;
        uint32_t hits = 0;
    };
    struct EdgeSlot {
        uint64_t key = 0xFFFFFFFFFFFFFFFFull; // (uint64_t(parent) << 32) | uint32_t(tok); requires parent >= 0 && tok >= 0
        int32_t  child = -1;
        static uint64_t pack_key(int32_t parent, int32_t tok) {
            assert(parent >= 0 && tok >= 0);
            if (parent < 0 || tok < 0) {
                throw std::invalid_argument("TenantPrefixTrie::EdgeSlot::pack_key requires parent >= 0 && tok >= 0");
            }
            return (static_cast<uint64_t>(static_cast<uint32_t>(parent)) << 32) |
                   static_cast<uint32_t>(tok);
        }
    };
    struct TenantStore {
        std::vector<TrieNode> nodes;
        std::vector<EdgeSlot> edges;
        size_t edge_count = 0;
        std::list<std::string>::iterator lru_it;
        TenantStore() {
            nodes.emplace_back();
            edges.resize(64);
        }
        int32_t find_edge(int32_t parent, int32_t tok) const;
        void insert_edge(int32_t parent, int32_t tok, int32_t child);
    };

    void touch_lru(const std::string& tenant_id, TenantStore& store);

    int32_t max_depth_;
    size_t max_nodes_per_tenant_;
    size_t max_tenants_;
    std::list<std::string> lru_order_;
    std::unordered_map<std::string, TenantStore> tenants_;
};

// ============================================================================
// NP-9: 64K 8B Bit-Packed Mutable OA SAM (8.50 MiB/tenant) +
//       Frozen 256K Immutable Reversed-SA (Layout F1, 9.980 B/tok, 256-tok halo) +
//       Global Adaptive LRU Manager (<= 2.0 GiB @ >=4 KV slabs, <= 4.0 GiB @ <=3 slabs,
//       async SA-IS, O(1) eviction, mandatory authenticated tenant_id!)
// ============================================================================

class MutableTailOASAM64 {
public:
    struct Node {
        int32_t link;
        int32_t len;
        int32_t endpos;
        int32_t clone_head;
    };
    struct CloneEdge {
        int32_t tok;
        int32_t next;
    };

    MutableTailOASAM64();
    void reset_fast();
    void extend(uint32_t tok);
    SAMQueryResult query_earlier(
        const int32_t* tail,
        int32_t tlen,
        int32_t max_cont = 63) const;
    size_t footprint_bytes() const;
    size_t num_tokens() const { return tokens_.size(); }
    int32_t num_states() const { return sz_; }
    const std::vector<uint32_t>& tokens() const { return tokens_; }

private:
    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static inline uint64_t pack_key35(int32_t s, uint32_t tok) {
        return (static_cast<uint64_t>(s) << 17) | static_cast<uint64_t>(tok);
    }
    static inline uint64_t pack_slot53(uint64_t key35, int32_t to) {
        return (key35 << 18) | static_cast<uint64_t>(to);
    }
    static inline uint32_t slot_idx(uint64_t key35) {
        return static_cast<uint32_t>(splitmix64(key35)) & kSam64KHtabMask;
    }

    int32_t find_edge(int32_t s, uint32_t tok) const;
    void insert_new_edge(int32_t s, uint32_t tok, int32_t to);
    void update_edge(int32_t s, uint32_t tok, int32_t to);

    std::vector<Node> nodes_;
    std::vector<uint64_t> htab_packed_;
    std::vector<uint32_t> touched_;
    std::vector<CloneEdge> cedges_;
    std::vector<uint32_t> tokens_;
    int32_t sz_ = 1;
    int32_t last_ = 0;
};

struct FrozenEpochSA256K {
    uint64_t epoch_id = 0;
    uint64_t parent_epoch_id = 0;
    bool is_interim = false;
    std::string tenant_id;
    uint32_t payload_len = 0;
    uint32_t halo_len = 0;
    std::vector<uint32_t> tokens;     // [halo + payload]
    std::vector<uint32_t> sa;         // reversed suffix array indices
    std::vector<uint32_t> bkt1_start; // Layout F1: [kVocabSize + 1] (505 KiB)
    double build_ms = 0.0;

    size_t exact_bytes() const {
        return tokens.size() * sizeof(uint32_t)
             + sa.size() * sizeof(uint32_t)
             + bkt1_start.size() * sizeof(uint32_t);
    }
    inline uint32_t rev_tok(uint32_t rev_pos) const {
        return tokens[tokens.size() - 1u - rev_pos];
    }

    static FrozenEpochSA256K build(
        uint64_t ep_id,
        const std::string& tid,
        const std::vector<uint32_t>& fwd_with_halo,
        uint32_t halo_len);

    SAMQueryResult query(
        const int32_t* tail,
        int32_t tlen,
        int32_t max_d = 256,
        int32_t max_cont = 63) const;
};

struct ChunkedSAMStats {
    uint64_t cap_bytes = kSamCapBytesHighSlabs;
    uint32_t active_kv_slabs = 4u;
    uint64_t mutable_bytes = 0;
    uint64_t frozen_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t max_total_bytes_seen = 0;
    size_t tenant_count = 0;
    size_t frozen_epoch_count = 0;
    uint64_t total_evictions = 0;
    size_t pending_async_builds = 0;
    double last_sais_build_ms = 0.0;
    double last_evict_us = 0.0;
    uint32_t epoch_payload_tokens = kEpoch256KPayload;
    uint32_t halo_tokens = kEpochHaloLen;
};

class ChunkedEpochSAMManager {
public:
    explicit ChunkedEpochSAMManager(
        uint32_t active_kv_slabs = 4u,
        uint32_t epoch_payload_tokens = kEpoch256KPayload,
        uint32_t halo_tokens = kEpochHaloLen);
    ~ChunkedEpochSAMManager();

    ChunkedEpochSAMManager(const ChunkedEpochSAMManager&) = delete;
    ChunkedEpochSAMManager& operator=(const ChunkedEpochSAMManager&) = delete;

    // Adaptive cap: <= 2.0 GiB @ >=4 KV slabs, <= 4.0 GiB @ <=3 KV slabs.
    void set_active_kv_slabs(uint32_t active_kv_slabs);
    void set_global_cap_bytes(uint64_t cap_bytes);

    // Mandatory authenticated tenant_id (empty throws std::invalid_argument!).
    void ingest_tokens(
        const std::string& tenant_id,
        const std::vector<int32_t>& tokens,
        bool async_build = true);

    SAMQueryResult query(
        const std::string& tenant_id,
        const int32_t* tail,
        int32_t tlen,
        int32_t max_cont = 63);

    // Fast shared-lock check used by SASAMSpinPool to skip redundant workspace queries
    // when 100% of this tenant's tokens already fit inside the slot's local SA + 8K SAM.
    bool has_extra_history_for_slot(
        const std::string& tenant_id,
        uint64_t slot_total_tokens) const;

    // O(1) per-epoch eviction for vm_watchdog memory pressure relief (avail_clean < floor + 2 GiB).
    uint64_t evict_for_pressure(uint64_t target_free_bytes);
    bool evict_oldest_epoch();
    void evict_tenant(const std::string& tenant_id);
    void clear_all();
    void wait_async_builds();

    ChunkedSAMStats stats() const;

private:
    struct TenantWorkspace;
    struct LruEntry {
        std::shared_ptr<TenantWorkspace> ws;
        size_t tenant_vec_idx = 0;
        FrozenEpochSA256K epoch;
    };
    using LruList = std::list<LruEntry>;

    // Lock order (strictly acyclic): map_mu_ < ws->ws_mu < lru_mu_; build_mu_ is leaf.
    struct TenantWorkspace {
        std::mutex ws_mu;
        std::unique_ptr<MutableTailOASAM64> mutable_tail;
        std::vector<uint32_t> staging;
        std::vector<uint32_t> last_halo;
        std::vector<LruList::iterator> epochs; // guarded by lru_mu_
        uint64_t staging_bytes_tracked = 0;    // guarded by lru_mu_
        uint64_t last_completed_parent_epoch_id = 0; // guarded by lru_mu_
        uint64_t current_parent_epoch_id = 0;
        size_t staging_interim_cursor = 0;
        std::atomic<uint64_t> generation{0};
        std::atomic<uint64_t> total_ingested{0};
        std::atomic<bool> has_frozen_epochs{false};
    };

    struct PendingBuild {
        std::shared_ptr<TenantWorkspace> ws;
        uint64_t epoch_id = 0;
        uint64_t parent_epoch_id = 0;
        bool is_interim = false;
        uint64_t tenant_gen = 0;
        std::string tenant_id;
        std::vector<uint32_t> fwd_with_halo;
        uint32_t halo_len = 0;
    };

    void async_worker_loop();
    std::shared_ptr<TenantWorkspace> find_workspace(const std::string& tenant_id) const;
    std::shared_ptr<TenantWorkspace> get_or_create_workspace(const std::string& tenant_id);
    void insert_frozen_locked(
        const std::shared_ptr<TenantWorkspace>& ws,
        FrozenEpochSA256K&& ep,
        uint64_t expected_gen);
    void remove_interim_for_parent_locked(TenantWorkspace& ws, uint64_t parent_epoch_id);
    bool evict_oldest_locked(uint64_t* freed_bytes_out = nullptr);
    void enforce_cap_locked();

    uint32_t active_kv_slabs_;
    uint32_t epoch_payload_tokens_;
    uint32_t halo_tokens_;
    uint64_t cap_bytes_;

    mutable std::shared_mutex map_mu_;
    std::unordered_map<std::string, std::shared_ptr<TenantWorkspace>> tenants_;
    mutable std::mutex lru_mu_;
    LruList lru_;
    std::atomic<uint64_t> next_epoch_id_{1};
    uint64_t used_mutable_bytes_ = 0;
    uint64_t used_frozen_bytes_ = 0;
    uint64_t max_total_bytes_seen_ = 0;
    uint64_t total_evictions_ = 0;
    double last_sais_build_ms_ = 0.0;
    double last_evict_us_ = 0.0;

    mutable std::mutex build_mu_;
    std::condition_variable build_cv_;
    std::condition_variable build_idle_cv_;
    std::deque<PendingBuild> build_queue_;
    bool build_in_progress_ = false;
    bool stop_worker_ = false;
    std::thread build_worker_;
};

struct SASAMSlotResult {
    int32_t slot_id = 0;
    int32_t mlen = 0;
    int32_t sa_range = 0;
    double p_emp = 0.0;
    bool mode_a_triggered = false;
    bool widened = false;
    int32_t proposed_k = 0;
    int32_t proposed_r = 6;
    bool timed_out = false;
    bool update_dspark_ring = true; // ALWAYS true in v3!
    std::vector<int32_t> draft_tokens;
};

class SASAMSpinPool {
public:
    static constexpr int32_t kMaxSuperPoolThreads = 8; // UP7-P11 (RT2-D5-16/23): 16 -> 8
    static constexpr double kInlineSlotUsCrossover = 1.75;
    static constexpr double kPreWakeMaxSigmaUs = 100.0;

    explicit SASAMSpinPool(
        int32_t max_slots = 32,
        int32_t max_threads = kDefaultSasamMaxThreads,
        size_t max_tenants = kDefaultMaxTenants);
    ~SASAMSpinPool();

    SASAMSpinPool(const SASAMSpinPool&) = delete;
    SASAMSpinPool& operator=(const SASAMSpinPool&) = delete;

    void set_slot_prompt(
        int32_t slot_id,
        const std::string& tenant_id,
        const std::vector<int32_t>& prompt_tokens);
    // Async copy-before-enqueue builder using fixed 36-slot SAArtifact slab freelist.
    // Published single-owner by drain_pending_publishes() in step_batch() prologue.
    void submit_slot_prompt_async(
        int32_t slot_id,
        const std::string& tenant_id,
        const int32_t* data,
        size_t count);
    size_t drain_pending_publishes();
    void clear_slot(int32_t slot_id);
    void evict_tenant(const std::string& tenant_id);

    // Record verification outcome for Mode A streak / quiet-backoff state machine
    void observe_slot_outcome(int32_t slot_id, int32_t drafted_k, int32_t accepted_k, bool was_mode_a);

    // UP7-P11 (RT2-D5-16): GPU step duration jitter tracker gating pre-wake strictly on sigma <= 100 us.
    void observe_gpu_step_duration_us(double duration_us) noexcept;
    double gpu_step_sigma_us() const noexcept;
    bool should_pre_wake() const noexcept;
    int32_t pre_wake_workers(int32_t desired_threads);
    double ema_slot_us() const noexcept { return ema_slot_us_.load(std::memory_order_acquire); }
    uint64_t inline_batch_count() const noexcept { return inline_batches_.load(std::memory_order_acquire); }
    uint64_t parallel_batch_count() const noexcept { return parallel_batches_.load(std::memory_order_acquire); }
    int32_t last_effective_threads() const noexcept { return last_eff_threads_.load(std::memory_order_acquire); }

    // Pre-wake active parked workers ahead of GPU fence completion without bumping epoch_.
    void pre_wake(int32_t active_workers = 0) noexcept;

    // Zero-alloc external parallel dispatch reusing per-worker Dekker barrier (UP5-P3)
    void dispatch_external(
        int32_t num_items,
        int32_t active_workers,
        void (*fn)(int32_t item, void* ctx),
        void* ctx) noexcept;

    // Parallel batch lookup + online SAM extend + Mode A gating + canonical p_emp-aware waterfill
    std::vector<SASAMSlotResult> step_batch(
        const std::vector<int32_t>& slot_ids,
        const std::vector<std::vector<int32_t>>& new_tokens,
        const std::vector<std::vector<int32_t>>& tails,
        const std::vector<int32_t>& base_r,
        int32_t deadline_us = kDefaultSasamDeadlineUs,
        const std::vector<std::string>& request_uids = {},
        const std::vector<double>& slot_alphas = {},
        const std::vector<double>& trim_deficits = {},
        bool apply_waterfill_trim = true);

    size_t sam_slot_footprint_bytes() const;
    size_t tenant_count() const { return tenant_trie_.tenant_count(); }
    size_t max_tenants() const { return tenant_trie_.max_tenants(); }
    size_t trie_memory_bytes() const { return tenant_trie_.memory_bytes(); }
    size_t pending_publish_count() const;
    size_t sa_artifact_free_slots() const;
    size_t sa_artifact_slab_capacity() const { return kSAArtifactSlabSlots; }
    int32_t max_threads() const { return max_threads_; }
    int32_t active_worker_cap() const { return std::min(max_threads_, kDefaultSasamMaxThreads); }
    int32_t parked_worker_count() const;
    int32_t parked_worker_count_in_subset(int32_t eff_threads) const;
    uint64_t completed_epochs() const { return epoch_.load(std::memory_order_acquire); }

    // NP-9 Chunked Immutable-Epoch SAM+SA controls (adaptive <=2 GiB / <=4 GiB cap + vm_watchdog eviction)
    void set_active_kv_slabs(uint32_t active_kv_slabs) { chunked_mgr_.set_active_kv_slabs(active_kv_slabs); }
    void set_sam_global_cap_bytes(uint64_t cap_bytes) { chunked_mgr_.set_global_cap_bytes(cap_bytes); }
    uint64_t evict_sam_for_pressure(uint64_t target_free_bytes) { return chunked_mgr_.evict_for_pressure(target_free_bytes); }
    void wait_sam_async_builds() { chunked_mgr_.wait_async_builds(); }
    ChunkedSAMStats chunked_sam_stats() const { return chunked_mgr_.stats(); }

private:
    struct SAArtifact {
        ReversedStaticSA sa;
        UnifiedOASAM sam_staging;
        TenantPrefixTrie staged_trie{32, 65536, 1};
        std::string tenant_id;
        int32_t slot_id = -1;
        uint64_t generation = 0;
        uint64_t prompt_len = 0;
        bool in_use = false;
    };
    struct PendingBuildTask {
        int32_t slot_id = -1;
        uint64_t generation = 0;
        std::string tenant_id;
        std::vector<int32_t> prompt_copy; // C++-owned copy made BEFORE enqueue!
    };
    // Per-worker 128 B cacheline-isolated Dekker sync block (eliminates done_cnt_ cross-epoch race
    // and Apple Silicon 128 B false sharing across 1T..16T / UltraFusion!).
    struct alignas(128) WorkerSync {
        std::atomic<uint64_t> target_epoch{0};
        std::atomic<uint64_t> done_epoch{0};
        std::atomic<uint64_t> pre_wake_gen{0};
        std::atomic<uint8_t> parked{0};
        std::mutex mu;
        std::condition_variable cv;
    };

    struct SlotState {
        std::string tenant_id;
        ReversedStaticSA sa;
        UnifiedOASAM sam;
        uint64_t generation = 0;
        int32_t miss_streak = 0;
        int32_t quiet_remaining = 0;
        int32_t last_drafted_k = 0;
        int32_t last_accepted_k = 0;
        bool last_was_mode_a = false;
        uint64_t slot_total_tokens = 0;
    };

    void worker_loop(int32_t worker_idx);
    void builder_loop();
    void run_active_slots();
    void run_cur_job_items();
    void wake_worker(int32_t worker_idx, uint64_t target_epoch, bool is_pre_wake);
    int32_t acquire_slab_locked();
    void release_slab_locked(int32_t idx);

    int32_t max_slots_;
    int32_t max_threads_;
    std::vector<SlotState> slots_;
    TenantPrefixTrie tenant_trie_;
    ChunkedEpochSAMManager chunked_mgr_;

    // Fixed 36-slot SAArtifact slab freelist + single-owner pending_publish_ drain (zero QSBR!)
    mutable std::mutex publish_mu_;
    std::condition_variable free_slab_cv_;
    std::array<SAArtifact, kSAArtifactSlabSlots> sa_slab_;
    std::vector<int32_t> free_slab_indices_;
    std::vector<int32_t> pending_publish_;

    // Dedicated joinable async builder thread (stops cleanly before members destruct)
    std::mutex builder_mu_;
    std::condition_variable builder_cv_;
    std::queue<PendingBuildTask> build_queue_;
    std::atomic<bool> builder_stop_{false};
    std::thread builder_thread_;

    // Cacheline-isolated per-worker Dekker-safe sync blocks + persistent worker threads
    std::array<WorkerSync, kMaxSpinThreads> worker_sync_{};
    std::vector<std::thread> workers_;
    alignas(128) std::atomic<bool> stop_{false};
    alignas(128) std::atomic<uint64_t> epoch_{0};
    alignas(128) std::atomic<int32_t> next_item_{0};

    // Adaptive inline / jitter telemetry (RT2-D5-16)
    std::atomic<double> ema_slot_us_{1.0};
    std::atomic<uint64_t> inline_batches_{0};
    std::atomic<uint64_t> parallel_batches_{0};
    std::atomic<int32_t> last_eff_threads_{1};
    mutable std::mutex gpu_stat_mu_;
    double gpu_mean_us_ = 0.0;
    double gpu_m2_us_ = 0.0;
    uint64_t gpu_samples_ = 0;

    // Immutable-per-epoch batch descriptor written strictly before per-worker target_epoch release
    struct BatchJob {
        int32_t active_workers = 1;
        int32_t batch_size = 0;
        bool is_external = false;
        void (*ext_fn)(int32_t, void*) = nullptr;
        void* ext_ctx = nullptr;
        std::chrono::steady_clock::time_point deadline{};
        const std::vector<int32_t>* slot_ids = nullptr;
        const std::vector<std::vector<int32_t>>* new_tokens = nullptr;
        const std::vector<std::vector<int32_t>>* tails = nullptr;
        const std::vector<int32_t>* base_r = nullptr;
        std::vector<SASAMSlotResult>* results = nullptr;
    };
    alignas(128) BatchJob cur_job_{};
    mutable std::mutex dispatch_mu_;
};

// ============================================================================
// 2B. UP7-P10 Wave 1: RFC 7693 BLAKE2b-64 + Canonical p_emp-Aware Waterfill Trim
//     (`(p_marg asc, -trim_deficit_uid[uid], blake2b_u64(uid))`, omlx#4089 safe!)
// ============================================================================

// Computes little-endian uint64_t digest matching Python hashlib.blake2b(uid, digest_size=8).
uint64_t blake2b_u64(std::string_view data) noexcept;

struct CanonicalWaterfillItem {
    uint64_t uid_hash = 0;
    double alpha = 0.78;
    double p_emp = 0.90;
    double trim_deficit = 0.0;
    int32_t r_alloc = 1;
    bool is_mode_a = false;
    bool widened = false;
};

// Min-heap canonical waterfill trim (< 500 ns @ B=32, 100% permutation-invariant).
// Returns total tokens trimmed across all items.
int32_t canonical_waterfill_trim(
    std::vector<CanonicalWaterfillItem>& items,
    int32_t m_cap);

// Convenience wrapper taking raw string request UIDs (hashing via blake2b_u64).
std::pair<std::vector<int32_t>, std::vector<uint8_t>> canonical_waterfill_trim_uids(
    const std::vector<std::string>& uids,
    const std::vector<int32_t>& r_alloc,
    const std::vector<uint8_t>& is_mode_a,
    const std::vector<double>& alphas,
    const std::vector<double>& p_emps,
    const std::vector<double>& trim_deficits,
    int32_t m_cap);

// ============================================================================
// 2C. UP7-P10 Wave 2: FC[9] batch_mask384[40][32] Popcount + NP-8 Coupled 40-Cell RLS
// ============================================================================

// Exact popcount over batch_mask384[40][32] (12 active + 20 pad u32 per layer, 5,120 B).
uint32_t batch_mask384_popcount(const uint8_t* data, size_t n_bytes);

// CPU post-alloc_ev readback owner helper: computes exact E_t and zeroes the ring slot.
uint32_t batch_mask384_popcount_and_clear(uint8_t* data, size_t n_bytes);

struct alignas(8) CoupledRls2DCell {
    double alpha = 1.0;
    double beta = 1.0;
    double p00 = 2.0;
    double p01 = 0.0;
    double p11 = 2.0;
    std::array<double, kRlsNumKnots> r_knot{}; // {16,32,48,64,96,128,160,192} additive residual ms
    uint64_t lut_epoch = 0;
    uint64_t updates = 0;
    double gamma = kMoeDefaultGamma; // [0.97, 0.99]
    double s_mm = 0.5;
    double s_me = 0.0;
    double s_ee = 0.5;
    double s_my = 0.5;
    double s_ey = 0.0;
    double n_eff = 0.5;
};
static_assert(sizeof(CoupledRls2DCell) == 176, "NP-8 CoupledRls2DCell must be exactly 176 B");
static_assert(sizeof(std::array<CoupledRls2DCell, kRlsNumCells>) == 7040, "NP-8 40-cell coupled grid must be 7,040 B (6.875 KiB)");

// Prior-initialized, ridge-regularized wide-clamp RLS for MoE expert slope c_e_hat
// (sigma_eta == 0 exact batch_mask384 path; EB-EIV-RLS fallback when sigma_eta > 0).
class MoEExpertSlopeRLS {
public:
    explicit MoEExpertSlopeRLS(
        double prior_ce = kMoePriorCeMsPerExp,
        double prior_beta = 0.32,
        double clamp_lo = kMoeCeClampLo,
        double clamp_hi = kMoeCeClampHi,
        double gamma = kMoeDefaultGamma,
        double ridge_lambda = kMoeDefaultRidgeLambda);

    void reset(uint64_t lut_epoch = 0);
    void observe(double m_centered, double e_centered, double y_ms, double sigma_eta = 0.0);
    double predict_delta_ms(double e_delta) const noexcept { return ce_hat_ * e_delta; }

    double ce_hat() const noexcept { return ce_hat_; }
    double beta_hat() const noexcept { return beta_hat_; }
    double prior_ce() const noexcept { return prior_ce_; }
    double clamp_lo() const noexcept { return clamp_lo_; }
    double clamp_hi() const noexcept { return clamp_hi_; }
    double gamma() const noexcept { return gamma_; }
    uint64_t lut_epoch() const noexcept { return lut_epoch_; }
    uint64_t updates() const noexcept { return updates_; }
    bool used_eiv_fallback() const noexcept { return used_eiv_fallback_; }

private:
    double prior_ce_;
    double prior_beta_;
    double clamp_lo_;
    double clamp_hi_;
    double gamma_;
    double lambda_;
    double s_mm_ = 0.0;
    double s_me_ = 0.0;
    double s_ee_ = 0.0;
    double s_my_ = 0.0;
    double s_ey_ = 0.0;
    double n_eff_ = 0.0;
    double beta_hat_ = 0.0;
    double ce_hat_ = 0.0;
    uint64_t lut_epoch_ = 0;
    uint64_t updates_ = 0;
    bool used_eiv_fallback_ = false;
};

// ============================================================================
// 3. NP-8: HierPlatt + 40-Cell 2D-RLS LUT + Renewal-Reward Dinkelbach + Signed DRR
// ============================================================================

struct HierPlattStats {
    double a_global = 1.0;
    double b_global = 0.0;
    std::vector<double> da;
    std::vector<double> db;
    std::vector<double> n_eff;
    double rolling_abs_err = 0.0;
    double ops_ece_ewma = 0.0;
    int32_t obs_count = 0;
    bool regime_shift_boost = false;
    bool ece_fallback_active = false;
};

class TempSplitOnlinePlatt {
public:
    TempSplitOnlinePlatt();

    // Multi-depth hierarchical empirical-Bayes calibration (depth=0 backwards-compatible default)
    double calibrate(double raw_conf, bool is_stochastic, int32_t depth = 0) const;

    // Update global (a_g, b_g) + depth residual (da[d], db[d]) with:
    //   - tau_prior = 16.0, n_eff decay = 0.995
    //   - a in [0.25, 3.0], b in [-3.0, 3.0], |da|, |db| <= 1.0
    //   - 16-obs rolling |mean(y - p)| > 0.20 regime-shift lr boost (0.05 -> 0.15)
    //   - OPS / calibeating binned ECE monitor + static_K* ECE fallback guard
    void update(
        double raw_conf,
        bool accepted,
        bool is_stochastic,
        double lr = 0.05,
        int32_t depth = 0);

    std::pair<double, double> params(bool is_stochastic) const;
    std::pair<double, double> depth_params(bool is_stochastic, int32_t depth) const;
    void set_params(bool is_stochastic, double a, double b);
    void reset(bool is_stochastic);
    void reset_all();

    bool is_ece_fallback_active(bool is_stochastic) const;
    bool is_regime_shift_boost_active(bool is_stochastic) const;
    double ops_ece(bool is_stochastic) const;
    double rolling_abs_err(bool is_stochastic) const;
    HierPlattStats stats(bool is_stochastic) const;

    void fit_binned(
        const std::vector<double>& mean_raw,
        const std::vector<double>& emp_acc,
        const std::vector<double>& weights,
        bool is_stochastic);
    double compute_ece(
        const std::vector<double>& mean_raw,
        const std::vector<double>& emp_acc,
        const std::vector<double>& weights,
        bool is_stochastic) const;

private:
    struct BranchState {
        double a_g = 1.0;
        double b_g = 0.0;
        double da[kHierPlattMaxDepth] = {0.0};
        double db[kHierPlattMaxDepth] = {0.0};
        double n_eff[kHierPlattMaxDepth] = {0.0};

        // 16-obs rolling ring buffer for |mean(y - p)| regime-shift boost (> 0.20 -> lr 0.05 -> 0.15)
        double err_ring[16] = {0.0};
        int32_t err_ring_pos = 0;
        int32_t err_ring_count = 0;
        double rolling_abs_err = 0.0;
        bool regime_shift_boost = false;

        // Lightweight 10-bin OPS / calibeating residual monitor (Gupta & Ramdas 2023)
        double ops_bin_pred[10] = {0.0};
        double ops_bin_obs[10] = {0.0};
        double ops_bin_w[10] = {0.0};
        double ops_ece_ewma = 0.0;
        int32_t total_obs = 0;
        bool ece_fallback_active = false;
    };

    const BranchState& state(bool is_stochastic) const { return is_stochastic ? st_tpos_ : st_t0_; }
    BranchState& state(bool is_stochastic) { return is_stochastic ? st_tpos_ : st_t0_; }

    BranchState st_t0_{};
    BranchState st_tpos_{};
};

// NP-8 (RT1-D5-08): 40-cell (8 B_bins x 5 ctx_bins) 2-parameter EWMA-RLS + 8-knot residual LUT
// Exact host RAM = 40 * 176 B = 7,040 B (7.04 KiB), < 0.1 us/cycle!
struct Rls2DCell {
    double alpha_r1 = 1.0;          // 8 B: separate K=0 (R=1) scalar EWMA
    double alpha = 1.0;             // 8 B: verify intercept multiplier
    double beta = 1.0;              // 8 B: verify slope dT/dM multiplier
    double p00 = 0.25;              // 8 B: 2x2 RLS covariance P
    double p01 = 0.0;               // 8 B
    double p10 = 0.0;               // 8 B
    double p11 = 0.25;              // 8 B
    double r_knot[kRlsNumKnots] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}; // 64 B: 8-knot residual ratios
    float  n_knot[kRlsNumKnots] = {};                                       // 32 B: per-knot effective observation counts
    float  rel_err_ewma = 0.0f;     // 4 B: rolling 16-cycle |y - y_hat|/y
    uint32_t obs_count = 0u;        // 4 B
    uint32_t pad0 = 0u;             // 4 B
    uint32_t pad1 = 0u;             // 4 B
    uint64_t pad2 = 0ull;           // 8 B
};
static_assert(sizeof(Rls2DCell) == 176, "NP-8 Rls2DCell must be exactly 176 B (40 cells = 7,040 B / 7.04 KiB)");
static_assert(kRlsNumCells * sizeof(Rls2DCell) == 7040, "40-cell 2D-RLS LUT must be exactly 7,040 B");

struct Rls2DCellSnapshot {
    double alpha_r1 = 1.0;
    double alpha = 1.0;
    double beta = 1.0;
    double trace_p = 0.5;
    double rel_err_ewma = 0.0;
    uint32_t obs_count = 0u;
    std::vector<double> r_knot;
    std::vector<double> n_knot;
};

struct KKTPlanResult {
    std::vector<int32_t> r_per_req;
    std::vector<bool>    use_fixed_m_swap; // NP-8 (RT1-D5-04): joint MCKP fixed_M_N6_swap decision (0 double-count)
    int32_t m_total = 0;
    int32_t r_cap = 1;
    int32_t max_k = 0;
    bool k0_bypass = false;
    bool update_dspark_ring = true; // ALWAYS true in v3!
    bool used_static_k_fallback = false;
    double expected_tps = 0.0;
    double expected_tokens = 0.0;
    double dinkelbach_obj = 0.0;
    double lambda_hat = 0.0;
    double predicted_cycle_ms = 0.0;
    double predicted_cycle_ms_r6 = 0.0;
    double predicted_low_p_itl_ms = 0.0;
    bool slo_clamped = false;
};

class AdaptiveSpecController {
public:
    explicit AdaptiveSpecController(
        int32_t r_max = kDefaultRMax,
        int32_t k0_hysteresis_cycles = kDefaultK0HysteresisLowEce,
        int32_t k0_probe_interval = kDefaultK0ProbeInterval);

    TempSplitOnlinePlatt& platt() { return platt_; }
    const TempSplitOnlinePlatt& platt() const { return platt_; }

    static bool is_m_tile_snap(int32_t m, int32_t b_times_rcap);
    static double decode_r1_ms(int32_t batch_size);
    static double decode_r1_ms_2d(int32_t batch_size, int32_t ctx_len);
    static double verify_ms_post_o3b(int32_t m_total);
    static int32_t batch_bin_index(int32_t batch_size);
    static int32_t ctx_bin_index(int32_t ctx_len);
    static size_t rls_lut_bytes() { return kRlsNumCells * sizeof(Rls2DCell); }
    static double verify_ms_2d(int32_t m_total, int32_t ctx_len);
    static double draft_q4_ms(
        int32_t batch_size,
        int32_t k_depth,
        bool is_stochastic = false,
        bool has_sampling_filters = false);

    // Predict R=1 or verify latency using 40-cell 2D-RLS + 8-knot residual LUT
    double predict_r1_ms(int32_t batch_size, int32_t ctx_len = 0) const;
    double predict_verify_ms(int32_t batch_size, int32_t m_total, int32_t ctx_len = 0) const;

    // Online latency calibration: updates 40-cell 2D-RLS (and legacy scalar EMA mirror for compatibility)
    void observe_verify_ms(int32_t m_total, bool is_k0, double elapsed_ms);
    void observe_verify_ms_2d(int32_t batch_size, int32_t m_total, int32_t ctx_len, bool is_k0, double elapsed_ms);

    // Renewal-Reward Dinkelbach cycle observation: updates separate E_ewma[tau_c] / E_ewma[T_c]
    // + CUSUM regime-shift boost (NEVER EWMA(tau/T)!)
    void observe_cycle_reward(double realized_tokens, double cycle_ms, int32_t batch_size, int32_t ctx_len = 0);

    // Trigger lut_epoch reset post-NP-3 / NP-4 / lm_head regime change
    void bump_lut_epoch();
    void set_lut_epoch(uint64_t lut_epoch);
    uint64_t lut_epoch() const noexcept { return lut_epoch_; }

    // UP7-P10 Wave 2: NP-8 40-cell (8 B x 5 ctx, 7,040 B) coupled estimator + W0-UP7-CLIFFS gate
    static size_t b_bin_index(int32_t batch_size) noexcept;
    static double e_lut_baseline(int32_t batch_size, int32_t m_total) noexcept;
    double delta_cliff_ms(int32_t m_total) const noexcept;
    bool cliffs_verified() const noexcept { return cliffs_verified_; }
    void set_verified_hero_cliffs(
        const std::vector<std::pair<int32_t, double>>& cliffs,
        const std::vector<double>& p_values);
    void clear_verified_hero_cliffs();

    double predict_coupled_ms(
        int32_t batch_size,
        int32_t m_total,
        int32_t max_ctx,
        double e_t,
        double e_lut = -1.0) const;
    void observe_coupled(
        int32_t batch_size,
        int32_t m_total,
        int32_t max_ctx,
        double e_t,
        double elapsed_ms,
        double sigma_eta = 0.0,
        uint64_t lut_epoch = 0,
        double e_lut = -1.0);
    const CoupledRls2DCell& rls_cell(size_t b_bin, size_t ctx_bin) const;
    const MoEExpertSlopeRLS& moe_rls() const noexcept { return moe_rls_; }
    size_t rls_grid_bytes() const noexcept { return sizeof(coupled_rls_cells_); }

    double r1_ema_scale() const { return r1_ema_scale_; }
    double verify_ema_scale() const { return verify_ema_scale_; }
    double lambda_hat() const { return reward_bins_[last_reward_bin_].lambda_hat; }
    double lambda_hat_for_batch(int32_t batch_size) const {
        return reward_bins_[batch_bin_index(batch_size)].lambda_hat;
    }
    double rls_gamma() const { return rls_gamma_; }
    void set_rls_gamma(double gamma);
    bool cusum_shift_active() const { return reward_bins_[last_reward_bin_].cusum_shift_active; }
    bool cusum_shift_active_for_batch(int32_t batch_size) const {
        return reward_bins_[batch_bin_index(batch_size)].cusum_shift_active;
    }
    Rls2DCellSnapshot rls_cell_snapshot(int32_t batch_size, int32_t ctx_len = 0) const;
    void reset_ema();

    // Tier 1 + Tier 2 Renewal-Reward Dinkelbach 2D (R_cap, M) MCKP planner (scalar alphas)
    KKTPlanResult plan_batch(
        const std::vector<double>& alphas,
        bool is_stochastic,
        bool use_m_tile_snap = true,
        int32_t r_max_override = 0,
        int32_t ctx_len = 0,
        bool allow_fixed_m_swap = false);

    // Renewal-Reward Dinkelbach 2D (R_cap, M) MCKP planner directly from multi-depth raw confs
    // via HierPlatt (depth-specific p_step[i][d] with static_K* ECE fallback!)

    // UP2-P11 2D (B, M, ctx) roofline planner enforcing kDraftMaxNeural=5u (r_max_neural=6)
    // vs Mode A r_max_mode_a=12 with cycle_ms <= 1.15 * cycle_ms_r6 + explicit low_p_itl ceiling!
    KKTPlanResult plan_batch_2d(
        const std::vector<double>& alphas,
        int32_t ctx_len,
        const std::vector<uint8_t>& mode_a_eligible = {},
        bool is_stochastic = false,
        bool has_sampling_filters = false,
        bool use_m_tile_snap = true,
        double cycle_ms_slo_ratio = kDefaultCycleMsSloRatio,
        double low_p_itl_cap_ms = 0.0,
        double low_p_itl_slo_ratio = kDefaultLowPItlSloRatio);

    // Plan directly from per-request ConfidenceHead raw sigmoids using Temp-Split Platt
    KKTPlanResult plan_from_confs(
        const std::vector<std::vector<double>>& per_req_raw_confs,
        bool is_stochastic,
        bool use_m_tile_snap = true,
        int32_t r_max_override = 0,
        int32_t ctx_len = 0,
        bool allow_fixed_m_swap = false);

    // Renewal-Reward Dinkelbach planner given explicit per-request per-depth survival probs p_step[i][d]
    KKTPlanResult plan_from_depth_probs(
        const std::vector<std::vector<double>>& per_req_depth_probs,
        bool is_stochastic,
        bool use_m_tile_snap = true,
        int32_t r_max_override = 0,
        int32_t ctx_len = 0,
        bool allow_fixed_m_swap = false);

    int32_t k0_streak() const { return k0_streak_; }
    int32_t k0_bypass_cycles() const { return k0_bypass_cycles_; }
    int32_t k0_hysteresis_cycles() const { return k0_hysteresis_cycles_; }
    int32_t k0_probe_interval() const { return k0_probe_interval_; }
    void reset_hysteresis() { k0_streak_ = 0; k0_bypass_cycles_ = 0; }

private:
    void init_rls_cells();
    void reset_rls_cells_for_epoch(uint64_t epoch);
    static double interp_r_knot(const std::array<double, kRlsNumKnots>& knots, int32_t m_total) noexcept;
    static void update_r_knot(std::array<double, kRlsNumKnots>& knots, int32_t m_total, double residual_ms, double lr) noexcept;
    KKTPlanResult plan_from_depth_probs_internal(
        const std::vector<std::vector<double>>& per_req_depth_probs,
        bool is_stochastic,
        bool use_m_tile_snap,
        int32_t r_max_override,
        int32_t ctx_len,
        bool allow_fixed_m_swap,
        bool use_static_k_fallback);

    int32_t r_max_;
    int32_t k0_hysteresis_cycles_;
    int32_t k0_probe_interval_;
    int32_t k0_streak_ = 0;
    int32_t k0_bypass_cycles_ = 0;
    double r1_ema_scale_ = 1.0;
    double verify_ema_scale_ = 1.0;

    // Per-batch-bin Renewal-Reward Dinkelbach state: separate numerator/denominator EWMAs (alpha=0.04) + CUSUM
    // (Prevents cross-B contamination when batch size jumps between B=32 and B=1!)
    struct RewardState {
        double ew_tau = 0.0;
        double ew_ms = 0.0;
        double lambda_hat = 0.0; // tokens / ms
        bool   lambda_initialized = false;
        double cusum_pos = 0.0;
        double cusum_neg = 0.0;
        bool   cusum_shift_active = false;
    };
    RewardState reward_bins_[kRlsNumBatchBins]{};
    int32_t last_reward_bin_ = 0;

    // 40-cell 2D-RLS LUT (7,040 B)
    double rls_gamma_ = 0.98;
    uint64_t lut_epoch_ = 0u;
    Rls2DCell rls_cells_[kRlsNumCells];

    // UP7-P10 Wave 2: 40-cell coupled RLS grid (7,040 B) + MoE expert slope RLS + hero cliffs
    std::array<CoupledRls2DCell, kRlsNumCells> coupled_rls_cells_{};
    MoEExpertSlopeRLS moe_rls_{kMoePriorCeMsPerExp, 0.0};
    bool cliffs_verified_ = false;
    std::vector<std::pair<int32_t, double>> verified_hero_cliffs_;

    TempSplitOnlinePlatt platt_;
};

// UP4-P2: Unit-Invariant Anti-Windup SymmetricSignedDRR ([-Q_b, +Q_b]).
class SymmetricSignedDRR {
public:
    explicit SymmetricSignedDRR(
        double decode_share_target = 1.0 / 3.0,
        double t_max_prefill_wait_ms = 1500.0,
        double q_b_ms = 220.0,
        double itl_slo_ms = 100.0,
        double rescale_ratio_threshold = 1.5);

    bool should_run_prefill(
        double prefill_wait_ms = 0.0,
        double decode_wait_ms = 0.0,
        bool contended = true) const;
    void on_prefill_chunk(double chunk_ms, bool contended = true, bool vetoed = false);
    void on_decode_step(double decode_ms, bool contended = true, bool vetoed = false);
    void on_hybrid_step(
        double t_gpu_ms,
        double t_dec_hat_ms,
        bool contended = true,
        bool vetoed = false);
    void set_decode_share_target(double new_target);
    void reset();

    double pf_credit_ms() const { return pf_credit_ms_; }
    double total_prefill_ms() const { return total_prefill_ms_; }
    double total_decode_ms() const { return total_decode_ms_; }
    double realized_decode_share() const;
    double decode_share_target() const { return decode_share_target_; }
    double t_max_prefill_wait_ms() const { return t_max_prefill_wait_ms_; }
    double q_b_ms() const { return q_b_ms_; }
    double itl_slo_ms() const { return itl_slo_ms_; }
    double c_max_ms() const;
    uint64_t clips() const { return clips_; }
    uint64_t rescale_events() const { return rescale_events_; }
    bool share_clamped_by_itl_slo(double t_cyc_ms) const;

private:
    void clamp_credit_(bool is_shift);

    double decode_share_target_;
    double t_max_prefill_wait_ms_;
    double q_b_ms_;
    double itl_slo_ms_;
    double rescale_ratio_threshold_;
    double pf_credit_ms_ = 0.0;
    double ewma_dec_ms_ = 0.0;
    double ewma_pf_ms_ = 0.0;
    double total_prefill_ms_ = 0.0;
    double total_decode_ms_ = 0.0;
    uint64_t clips_ = 0;
    uint64_t rescale_events_ = 0;
};

// Legacy-named wrapper hardened with UP4-P2 SymmetricSignedDRR anti-windup ([-220, +220] ms).
class SignedContinuousDRR {
public:
    explicit SignedContinuousDRR(
        double decode_share_target = 1.0 / 3.0,
        double t_max_prefill_wait_ms = 1500.0,
        double q_b_ms = 220.0);

    bool should_run_prefill(
        double prefill_wait_ms = 0.0,
        double decode_wait_ms = 0.0,
        bool contended = true) const;
    void on_prefill_chunk(double chunk_ms, bool contended = true);
    void on_decode_step(double decode_ms, bool contended = true);
    void on_hybrid_step(double t_gpu_ms, double t_dec_hat_ms, bool contended = true);
    void reset();

    double pf_credit_ms() const { return impl_.pf_credit_ms(); }
    double total_prefill_ms() const { return impl_.total_prefill_ms(); }
    double total_decode_ms() const { return impl_.total_decode_ms(); }
    double realized_decode_share() const { return impl_.realized_decode_share(); }
    double decode_share_target() const { return impl_.decode_share_target(); }
    double t_max_prefill_wait_ms() const { return impl_.t_max_prefill_wait_ms(); }
    double q_b_ms() const { return impl_.q_b_ms(); }
    double c_max_ms() const { return impl_.c_max_ms(); }
    uint64_t clips() const { return impl_.clips(); }

private:
    SymmetricSignedDRR impl_;
};

// ============================================================================
// 4. UP7-P4 / RT2-D3-06: Exact Double-Double lse_dd TreeSpark Fallback
//    (0.000 MiB full [M, V] FP64 alloc; 0.000 nats incl. eps=1e-7..0)
// ============================================================================

struct DoubleDouble {
    double hi = 0.0;
    double lo = 0.0;
    double value() const { return hi + lo; }
};

struct TreeSparkLseDdSampleResult {
    int32_t token = -1;
    double z_mass = 0.0;
    double lse_hi = 0.0;
    double lse_lo = 0.0;
    bool used_dense_fallback = false;
};

// Computes exact unshifted double-double LSE(logits * inv_temp) over one FP32 row.
DoubleDouble compute_unshifted_lse_dd(
    const float* logits,
    size_t vocab_size,
    double inv_temp);

// Cancellation-free sparse Z_d identity + exact 2-pass streaming residual/bonus draw.
// When draft_logits == nullptr, performs 1-pass bonus sampling with early exit at cdf >= u_draw.
TreeSparkLseDdSampleResult treespark_hsd_verify_row_lse_dd(
    const float* tgt_logits,
    const float* drf_logits,
    size_t vocab_size,
    double inv_temp,
    double u_draw,
    double w_d = 1.0,
    const int32_t* excl_tokens = nullptr,
    size_t excl_count = 0,
    double lse_t_hi = 0.0,
    double lse_t_lo = 0.0,
    bool has_lse_t = false,
    double lse_d_hi = 0.0,
    double lse_d_lo = 0.0,
    bool has_lse_d = false);

// Batched C++20 step_plan_and_feedback (<= 2 Python/C++ crossings per decode step).
KKTPlanResult step_plan_and_feedback(
    AdaptiveSpecController& controller,
    const std::vector<double>& obs_raw_confs,
    const std::vector<int32_t>& obs_accepted,
    const std::vector<int32_t>& obs_proposed,
    bool obs_is_stochastic,
    const std::vector<std::vector<double>>& next_per_req_raw_confs,
    bool next_is_stochastic,
    bool use_m_tile_snap = true,
    int32_t r_max_override = 0);

} // namespace o3b::spec
