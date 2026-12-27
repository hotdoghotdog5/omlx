// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P6: Zero-Latency Lock-Free SPSC Telemetry,
// Framed 1..3 x 1,024 B SoA Replay Records, Fail-Closed replay_eligibility_mask,
// Strict Tenant Whitelist, APFS 16 KiB-Aligned F_NOCACHE/F_RDAHEAD Direct Writer,
// and QOS_CLASS_BACKGROUND E-Core Flusher.
//
// Additive header: ZERO edits to frozen include/v41_metal41_abi.h (R8).
// Compiled strictly with -std=c++20 -Wall -Wextra -Werror -Wpadded.

#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace omlx::v41::up5 {

// ============================================================================
// 1. CONSTANTS, MODES, & ELIGIBILITY BITMASK (v3 PILLAR UP5-P6)
// ============================================================================

inline constexpr uint8_t  kUp5TelemetrySchemaVer       = 2u;
inline constexpr uint32_t kUp5ReplayMagic              = 0x35505255u; // "URP5" LE
inline constexpr uint32_t kUp5TokenStreamMagic         = 0x35545255u; // "URT5" LE

// Power-of-two ring capacities (Mode 0 = 0 B, Mode 1 = 4 MiB, Mode 2 = 4 + 8 = 12 MiB)
inline constexpr uint64_t kUp5MetricsRingMode0Bytes    = 0ULL;
inline constexpr uint64_t kUp5MetricsRingCap           = (1ULL << 15); // 32,768 * 128 B = 4.0 MiB
inline constexpr uint64_t kUp5ReplayRingCap            = (1ULL << 13); //  8,192 * 1,024 B = 8.0 MiB
static_assert((kUp5MetricsRingCap & (kUp5MetricsRingCap - 1ULL)) == 0ULL,
              "kUp5MetricsRingCap must be power of two");
static_assert((kUp5ReplayRingCap & (kUp5ReplayRingCap - 1ULL)) == 0ULL,
              "kUp5ReplayRingCap must be power of two");

// Replay framing & SoA slot geometry
inline constexpr uint32_t kUp5ReplayFrameHdrBytes      = 16u;
inline constexpr uint32_t kUp5ReplayFrameBodyBytes     = 1008u; // 1,024 - 16 (divisible by 8)
inline constexpr uint32_t kUp5ReplayMetaBytes          = 168u;
inline constexpr uint32_t kUp5ReplaySlotSoaBytes       = 38u;   // 4+16+2+2+8+2+2+1+1 = 38 B/slot
inline constexpr uint32_t kUp5ReplayMaxSlots           = 64u;
inline constexpr uint32_t kUp5ReplayMaxChunksPerRecord = 3u;
inline constexpr uint32_t kUp5ReplayTopM               = 4u;
inline constexpr uint32_t kUp5TokenStreamMaxTokens     = 240u;

// Additive confidence-logits ring geometry (mirrors RT2-D5-18; keeps v41_metal41_abi.h untouched)
inline constexpr uint32_t kUp5ConfLogitsRingSlots      = 3u;
inline constexpr uint32_t kUp5ConfLogitsMaxB           = 32u;
inline constexpr uint32_t kUp5ConfLogitsMaxK           = 32u;
inline constexpr uint32_t kUp5ConfLogitsSlotBytes      = kUp5ConfLogitsMaxB * kUp5ConfLogitsMaxK * 4u; // 4,096 B
inline constexpr uint32_t kUp5ConfLogitsRingTotalBytes = kUp5ConfLogitsRingSlots * kUp5ConfLogitsSlotBytes; // 12 KiB
inline constexpr uint32_t kUp5ConfProbsTotalBytes      = kUp5ConfLogitsMaxB * kUp5ConfLogitsMaxK * 4u; // 4 KiB
static_assert(kUp5ConfLogitsRingTotalBytes == 12288u, "up5_conf_logits_ring must be 12 KiB");
static_assert(kUp5ConfProbsTotalBytes == 4096u, "up5_conf_probs must be 4 KiB");

// APFS direct I/O alignment & default disk quotas
inline constexpr size_t   kUp5ApfsDirectIoAlign        = 16384u; // 16 KiB XNU cluster_io DMA alignment
inline constexpr size_t   kUp5DefaultWriteBufBytes     = 65536u; // 64 KiB (4 x 16 KiB)
inline constexpr uint64_t kUp5DefaultShardMaxBytes     = 64ULL * 1024ULL * 1024ULL;       // 64 MiB
inline constexpr uint64_t kUp5DefaultDiskQuotaBytes    = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB
inline constexpr uint64_t kUp5DefaultMinFreeBytes      = 10ULL * 1024ULL * 1024ULL * 1024ULL; // 10 GiB

// Timing source identifiers
inline constexpr uint8_t  kUp5TimingSrcNone            = 0u;
inline constexpr uint8_t  kUp5TimingSrcHostSteady      = 1u;
inline constexpr uint8_t  kUp5TimingSrcMtl4CounterGpu  = 2u;
inline constexpr uint8_t  kUp5TimingSrcMtl4CounterCpu  = 3u;

// Telemetry operating modes
enum class Up5TelemetryMode : uint8_t {
    Off              = 0u, // 0 B allocated (default)
    Metrics          = 1u, // 4.0 MiB pageable POT metrics ring (mlock=false)
    MetricsAndReplay = 2u, // 4.0 MiB metrics + 8.0 MiB replay pageable POT rings (mlock=false)
};

// Fail-closed Mode 2 replay_eligibility_mask bits
inline constexpr uint32_t kUp5EligTextOnly             = (1u << 0); // image_mask all 0, inputs_embeds empty
inline constexpr uint32_t kUp5EligNoGrammar            = (1u << 1); // grammar FSM inactive
inline constexpr uint32_t kUp5EligNoPenalties          = (1u << 2); // needs_kernel1b==0, penalties==0
inline constexpr uint32_t kUp5EligTenantWhitelisted    = (1u << 3); // exact-match whitelist (no '*')
inline constexpr uint32_t kUp5EligNoPiiHit             = (1u << 4); // whole-session PII scan clean
inline constexpr uint32_t kUp5EligNoPrefixCacheDiverg  = (1u << 5); // no CED_PARTIAL / unpinned prefix
inline constexpr uint32_t kUp5EligPinnedQuantAndMap    = (1u << 6); // target_quant_id!=0 && token_map_ver!=0
inline constexpr uint32_t kUp5EligTargetLogitsAvail    = (1u << 7); // informational (0 on T=0 pre-Wave 33E)
inline constexpr uint32_t kUp5EligNeuralDraftSource    = (1u << 8); // tag bit: dfly2/dflash2/dspark
inline constexpr uint32_t kUp5EligNoMhcVlBiasActive    = (1u << 9); // target has_vl_bias==0 (40/40 1214 layers carry bias_vl!)

// ALL required bits (0,1,2,3,4,5,6,9) MUST be 1 for offline OPD replay inclusion.
inline constexpr uint32_t kUp5EligRequiredMask =
    kUp5EligTextOnly |
    kUp5EligNoGrammar |
    kUp5EligNoPenalties |
    kUp5EligTenantWhitelisted |
    kUp5EligNoPiiHit |
    kUp5EligNoPrefixCacheDiverg |
    kUp5EligPinnedQuantAndMap |
    kUp5EligNoMhcVlBiasActive;
static_assert(kUp5EligRequiredMask == 0x0000027Fu, "kUp5EligRequiredMask must equal 0x027F");

// ============================================================================
// 2. -Wpadded-CLEAN ARM64 AAPCS64 WIRE STRUCTS
// ============================================================================

struct alignas(128) Up5MetricsEvent {
    uint64_t cycle_id;                // offset   0
    uint64_t ts_mono_ns;              // offset   8
    uint32_t draft_us;                // offset  16
    uint32_t verify_us;               // offset  20
    uint32_t cpu_gap_us;              // offset  24
    uint32_t crc32c;                  // offset  28
    uint16_t batch_size_b;            // offset  32
    uint16_t m_total;                 // offset  34
    uint16_t e_unique_x16;            // offset  36
    uint16_t mean_tau_x256;           // offset  38
    uint16_t temp_fp16;               // offset  40
    uint16_t top_p_fp16;              // offset  42
    uint16_t min_p_fp16;              // offset  44
    uint16_t top_k;                   // offset  46
    uint16_t mode_flags;              // offset  48
    uint16_t entropy_decile_mask;     // offset  50
    uint16_t top1_prob_decile_mask;   // offset  52
    uint8_t  ctx_bucket;              // offset  54 (encodes max_ctx_bucket for p=9 RLS)
    uint8_t  draft_source;            // offset  55
    uint8_t  domain_segment;          // offset  56
    uint8_t  k_max_proposed;          // offset  57
    uint8_t  r_break_min;             // offset  58
    uint8_t  platt_pred_decile;       // offset  59
    uint8_t  k0_reason;               // offset  60
    uint8_t  timing_src;              // offset  61
    uint8_t  schema_ver;              // offset  62 (= kUp5TelemetrySchemaVer = 2)
    uint8_t  _pad0;                   // offset  63 (explicit 1 B spare)
    uint8_t  acc_hist_32[32];         // offset  64..95
    uint8_t  r_break_hist_32[32];     // offset  96..127
};
static_assert(sizeof(Up5MetricsEvent) == 128 && alignof(Up5MetricsEvent) == 128,
              "Up5MetricsEvent must be exact 128 B aligned to 128 B");
static_assert(std::is_standard_layout_v<Up5MetricsEvent>, "Up5MetricsEvent standard_layout");
static_assert(std::is_trivially_copyable_v<Up5MetricsEvent>, "Up5MetricsEvent trivially_copyable");
static_assert(offsetof(Up5MetricsEvent, acc_hist_32) == 64, "acc_hist_32 offset 64");
static_assert(offsetof(Up5MetricsEvent, r_break_hist_32) == 96, "r_break_hist_32 offset 96");

struct Up5ReplayFrameHdr {
    uint32_t magic;                   // offset  0 (kUp5ReplayMagic or kUp5TokenStreamMagic)
    uint32_t crc32c;                  // offset  4 (CRC32C over [0..3], [8..15], body[0..1007])
    uint32_t frame_seq;               // offset  8
    uint8_t  record_chunks;           // offset 12 (1..3)
    uint8_t  chunk_idx;               // offset 13 (0..record_chunks-1)
    uint8_t  n_slots;                 // offset 14 (1..64 replay; 0..240 token stream)
    uint8_t  schema_ver;              // offset 15 (= 2)
};
static_assert(sizeof(Up5ReplayFrameHdr) == 16 && alignof(Up5ReplayFrameHdr) == 4,
              "Up5ReplayFrameHdr must be exact 16 B");
static_assert(std::is_standard_layout_v<Up5ReplayFrameHdr> &&
              std::is_trivially_copyable_v<Up5ReplayFrameHdr>,
              "Up5ReplayFrameHdr must be POD-like");

struct alignas(128) Up5ReplayChunk1K {
    Up5ReplayFrameHdr hdr;                         // offset  0..15
    uint8_t           body[kUp5ReplayFrameBodyBytes]; // offset 16..1023
};
static_assert(sizeof(Up5ReplayChunk1K) == 1024 && alignof(Up5ReplayChunk1K) == 128,
              "Up5ReplayChunk1K must be exact 1024 B aligned to 128 B");
static_assert(std::is_standard_layout_v<Up5ReplayChunk1K> &&
              std::is_trivially_copyable_v<Up5ReplayChunk1K>,
              "Up5ReplayChunk1K must be POD-like");

struct Up5ReplayMeta {
    uint64_t session_id;                  // offset   0
    uint64_t cycle_id;                    // offset   8
    uint64_t prefix_hash_lo;              // offset  16
    uint64_t prefix_hash_hi;              // offset  24
    uint64_t rng_seed;                    // offset  32
    uint64_t rng_counter;                 // offset  40
    uint64_t target_quant_id;             // offset  48
    uint64_t grammar_schema_id;           // offset  56
    uint8_t  drafter_sha256[32];          // offset  64..95 (full 256-bit SHA-256)
    uint32_t anchor_pos;                  // offset  96
    uint32_t replay_eligibility_mask;     // offset 100
    int32_t  target_bonus_token;          // offset 104
    float    target_r_break_lse;          // offset 108
    float    target_r_break_entropy;      // offset 112 (NaN sentinel on T=0 pre-Wave 33E)
    float    target_r_break_rejected_logp;// offset 116 (NaN sentinel on T=0 pre-Wave 33E)
    float    target_r_break_bonus_logp;   // offset 120
    float    draft_r_break_rejected_logp; // offset 124
    float    temp;                        // offset 128
    float    top_p;                       // offset 132
    float    min_p;                       // offset 136
    uint32_t top_k;                       // offset 140
    uint16_t min_tokens_to_keep;          // offset 144
    uint16_t token_map_ver;               // offset 146
    uint16_t n_accepted;                  // offset 148
    uint16_t r_break_idx;                 // offset 150
    uint8_t  engram_mode;                 // offset 152
    uint8_t  ced_mode;                    // offset 153
    uint8_t  prefix_hit_flags;            // offset 154
    uint8_t  penalty_flags;               // offset 155
    uint8_t  top_l_count;                 // offset 156 (MUST be 0 on serving hot path!)
    uint8_t  domain_segment;              // offset 157
    uint8_t  timing_src;                  // offset 158
    uint8_t  flags;                       // offset 159
    uint32_t draft_us;                    // offset 160
    uint32_t verify_us;                   // offset 164
};
static_assert(sizeof(Up5ReplayMeta) == kUp5ReplayMetaBytes && alignof(Up5ReplayMeta) == 8,
              "Up5ReplayMeta must be exact 168 B aligned to 8 B");
static_assert(std::is_standard_layout_v<Up5ReplayMeta> &&
              std::is_trivially_copyable_v<Up5ReplayMeta>,
              "Up5ReplayMeta must be POD-like");

template <uint32_t N>
struct Up5ReplaySlotSoA {
    uint32_t draft_tokens[N];                  // 4N
    uint32_t draft_topm_ids[N * kUp5ReplayTopM]; // 16N
    uint16_t draft_conf_raw_fp16[N];           // 2N
    uint16_t draft_entropy_fp16[N];            // 2N
    uint16_t draft_topm_probs_fp16[N * kUp5ReplayTopM]; // 8N
    uint16_t draft_topm_tail_mass_fp16[N];     // 2N
    uint16_t target_acc_logp_fp16[N];          // 2N
    int8_t   tree_parents[N];                  // N
    uint8_t  draft_slot_source[N];             // N
};
static_assert(sizeof(Up5ReplaySlotSoA<16>) == 16 * kUp5ReplaySlotSoaBytes, "SoA<16> size");
static_assert(sizeof(Up5ReplaySlotSoA<32>) == 32 * kUp5ReplaySlotSoaBytes, "SoA<32> size");
static_assert(sizeof(Up5ReplaySlotSoA<48>) == 48 * kUp5ReplaySlotSoaBytes, "SoA<48> size");
static_assert(sizeof(Up5ReplaySlotSoA<64>) == 64 * kUp5ReplaySlotSoaBytes, "SoA<64> size");

struct alignas(128) Up5TokenStreamChunk {
    Up5ReplayFrameHdr hdr;                                // offset   0..15
    uint64_t          session_id;                         // offset  16..23
    uint64_t          target_quant_id;                    // offset  24..31
    uint32_t          chunk_seq;                          // offset  32..35
    uint32_t          first_pos;                          // offset  36..39
    uint32_t          replay_eligibility_mask;            // offset  40..43
    uint16_t          token_count;                        // offset  44..45 (<= 240)
    uint16_t          token_map_ver;                      // offset  46..47
    uint8_t           engram_mode;                        // offset  48
    uint8_t           flags;                              // offset  49
    uint8_t           _pad0[14];                          // offset  50..63
    uint32_t          tokens[kUp5TokenStreamMaxTokens];   // offset  64..1023 (960 B)
};
static_assert(sizeof(Up5TokenStreamChunk) == 1024 && alignof(Up5TokenStreamChunk) == 128,
              "Up5TokenStreamChunk must be exact 1024 B aligned to 128 B");
static_assert(std::is_standard_layout_v<Up5TokenStreamChunk> &&
              std::is_trivially_copyable_v<Up5TokenStreamChunk>,
              "Up5TokenStreamChunk must be POD-like");

struct alignas(128) Up5SpscRingHeader {
    // Cacheline 0 (producer-owned + drop counters)
    std::atomic<uint64_t> producer_head;        // offset   0
    uint64_t              producer_cached_tail; // offset   8
    std::atomic<uint64_t> dropped_events;       // offset  16
    std::atomic<uint64_t> dropped_chunks;       // offset  24
    uint8_t               _pad_head[96];        // offset  32..127
    // Cacheline 1 (consumer-owned)
    std::atomic<uint64_t> consumer_tail;        // offset 128
    uint64_t              consumer_cached_head; // offset 136
    uint8_t               _pad_tail[112];       // offset 144..255
    // Cacheline 2 (immutable metadata)
    uint64_t              slots_addr;           // offset 256
    uint64_t              capacity;             // offset 264 (strictly power of two)
    uint64_t              mask;                 // offset 272 (capacity - 1)
    uint32_t              slot_bytes;           // offset 280
    uint32_t              schema_ver;           // offset 284
    uint8_t               _pad_meta[96];        // offset 288..383
};
static_assert(sizeof(Up5SpscRingHeader) == 384 && alignof(Up5SpscRingHeader) == 128,
              "Up5SpscRingHeader must be exact 384 B (3x128 B)");
static_assert(offsetof(Up5SpscRingHeader, consumer_tail) == 128, "consumer_tail cacheline 1");
static_assert(offsetof(Up5SpscRingHeader, slots_addr) == 256, "slots_addr cacheline 2");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "uint64_t atomic must be lock-free on this target");

// Helper: exact framed chunk count for a replay record of n_slots in [1..64]
inline constexpr uint8_t up5_replay_chunk_count(uint32_t n_slots) noexcept {
    if (n_slots == 0u || n_slots > kUp5ReplayMaxSlots) {
        return 0u;
    }
    const uint32_t payload = kUp5ReplayMetaBytes + n_slots * kUp5ReplaySlotSoaBytes;
    return static_cast<uint8_t>((payload + kUp5ReplayFrameBodyBytes - 1u) / kUp5ReplayFrameBodyBytes);
}
static_assert(up5_replay_chunk_count(16u) == 1u, "K=16 fits 1 x 1,024 B chunk");
static_assert(up5_replay_chunk_count(32u) == 2u, "K=32 fits 2 x 1,024 B chunks");
static_assert(up5_replay_chunk_count(48u) == 2u, "N=48 fits 2 x 1,024 B chunks");
static_assert(up5_replay_chunk_count(64u) == 3u, "N=64 fits 3 x 1,024 B chunks");

// ============================================================================
// 3. CRC32C, FP16 CONVERSION, & ELIGIBILITY / WHITELIST HELPERS
// ============================================================================

uint32_t up5_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept;
uint32_t up5_crc32c(const void* data, size_t len) noexcept;
uint32_t up5_metrics_event_crc32c(const Up5MetricsEvent& ev) noexcept;
uint32_t up5_replay_chunk_crc32c(const Up5ReplayChunk1K& chunk) noexcept;
bool     up5_verify_metrics_event_crc(const Up5MetricsEvent& ev) noexcept;
bool     up5_verify_replay_chunk_crc(const Up5ReplayChunk1K& chunk) noexcept;
uint16_t up5_f32_to_f16_rne(float value) noexcept;

// Runtime SoA view passed to encode_replay_record (avoids padding warnings via explicit ordering).
struct Up5ReplaySlotView {
    const uint32_t* draft_tokens;
    const uint32_t* draft_topm_ids;             // [n_slots * 4]
    const uint16_t* draft_conf_raw_fp16;        // [n_slots]
    const uint16_t* draft_entropy_fp16;         // [n_slots]
    const uint16_t* draft_topm_probs_fp16;      // [n_slots * 4]
    const uint16_t* draft_topm_tail_mass_fp16;  // [n_slots]
    const uint16_t* target_acc_logp_fp16;       // [n_slots]
    const int8_t*   tree_parents;               // [n_slots]
    const uint8_t*  draft_slot_source;          // [n_slots]
    uint32_t        n_slots;
    uint32_t        _pad0;
};

// Encodes Up5ReplayMeta + SoA slots into 1..3 framed Up5ReplayChunk1K chunks.
// Fails closed if top_l_count != 0, n_slots not in [1..64], or any view pointer is null.
bool up5_encode_replay_chunks(
    const Up5ReplayMeta& meta,
    const Up5ReplaySlotView& slots,
    uint32_t frame_seq,
    Up5ReplayChunk1K out_chunks[kUp5ReplayMaxChunksPerRecord],
    uint8_t& out_chunk_count,
    std::string& error_out) noexcept;

// Decodes 1..3 framed Up5ReplayChunk1K chunks back into meta + raw SoA bytes.
bool up5_decode_replay_chunks(
    const Up5ReplayChunk1K* chunks,
    uint8_t chunk_count,
    Up5ReplayMeta& out_meta,
    std::vector<uint8_t>& out_soa_bytes,
    std::string& error_out);

// Strict explicit tenant whitelist (NO '*' / '?' wildcards, NO whitespace/control/comma).
class Up5TenantWhitelist {
public:
    Up5TenantWhitelist() = default;

    // Fails closed if any entry is empty, contains '*', '?', ',', whitespace, or control chars.
    bool add_tenant(const std::string& tenant_id, std::string& error_out);
    bool load_csv(const std::string& csv, std::string& error_out);
    bool is_allowed(const std::string& tenant_id) const noexcept;
    size_t size() const noexcept { return allowed_.size(); }
    void clear() noexcept { allowed_.clear(); }

private:
    std::unordered_set<std::string> allowed_;
};

// Explicit input flags for fail-closed Mode 2 eligibility evaluation.
// NOTE: ALL 40/40 live DeepSeek-V4.1-Flash-1214 target layers have NON-ZERO gate.bias_vl!
struct Up5EligibilityInputs {
    uint64_t    target_quant_id;
    std::string tenant_id;
    uint16_t    token_map_ver;
    bool        has_image_mask;
    bool        has_inputs_embeds;
    bool        has_active_grammar;
    bool        has_penalties;
    bool        has_kernel1b;
    bool        has_ced_partial;
    bool        has_unpinned_prefix_cache;
    bool        has_vl_bias_active;
    bool        has_target_logits_avail;
    bool        is_neural_draft_source;
    bool        pii_clean_verified;
    uint8_t     _pad0[3];
};

uint32_t up5_compute_replay_eligibility_mask(
    const Up5EligibilityInputs& in,
    const Up5TenantWhitelist& whitelist) noexcept;

inline constexpr bool up5_is_replay_eligible(uint32_t mask) noexcept {
    return (mask & kUp5EligRequiredMask) == kUp5EligRequiredMask;
}

// ============================================================================
// 4. LOCK-FREE PAGEABLE SPSC RING (mlock=false, POWER-OF-TWO ONLY)
// ============================================================================

template <typename T>
class Up5SpscRing {
public:
    static_assert(alignof(T) == 128 && (sizeof(T) % 128) == 0,
                  "Ring slot type must be 128 B aligned and a multiple of 128 B");

    Up5SpscRing() = default;
    ~Up5SpscRing() { release(); }

    Up5SpscRing(const Up5SpscRing&) = delete;
    Up5SpscRing& operator=(const Up5SpscRing&) = delete;

    // Allocates pageable (mlock=false!) memory via 128 B posix_memalign.
    bool init(uint64_t capacity, std::string& error_out);
    void release() noexcept;

    bool     is_allocated() const noexcept { return slots_ != nullptr; }
    uint64_t capacity() const noexcept { return hdr_.capacity; }
    uint64_t allocated_bytes() const noexcept { return allocated_bytes_; }
    uint64_t dropped_events() const noexcept {
        return hdr_.dropped_events.load(std::memory_order_relaxed);
    }
    uint64_t dropped_chunks() const noexcept {
        return hdr_.dropped_chunks.load(std::memory_order_relaxed);
    }
    uint64_t head() const noexcept {
        return hdr_.producer_head.load(std::memory_order_acquire);
    }
    uint64_t tail() const noexcept {
        return hdr_.consumer_tail.load(std::memory_order_acquire);
    }

    // Non-blocking producer API (single producer thread only).
    bool try_push_one(const T& item) noexcept {
        return try_push_many(&item, 1ULL);
    }

    // Atomically publishes `count` contiguous slots (or drops ALL `count` on full).
    bool try_push_many(const T* items, uint64_t count) noexcept {
        if (slots_ == nullptr || items == nullptr || count == 0ULL || count > hdr_.capacity) {
            return false;
        }
        const uint64_t cur_head = hdr_.producer_head.load(std::memory_order_relaxed);
        const uint64_t cap = hdr_.capacity;
        uint64_t free_slots = cap - (cur_head - hdr_.producer_cached_tail);
        if (free_slots < count) {
            hdr_.producer_cached_tail = hdr_.consumer_tail.load(std::memory_order_acquire);
            free_slots = cap - (cur_head - hdr_.producer_cached_tail);
            if (free_slots < count) {
                hdr_.dropped_events.fetch_add(1ULL, std::memory_order_relaxed);
                hdr_.dropped_chunks.fetch_add(count, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t mask = hdr_.mask;
        for (uint64_t i = 0ULL; i < count; ++i) {
            slots_[(cur_head + i) & mask] = items[i];
        }
        hdr_.producer_head.store(cur_head + count, std::memory_order_release);
        return true;
    }

    // Non-blocking consumer API (single consumer thread only).
    uint64_t pop_batch(T* out, uint64_t max_count) noexcept {
        if (slots_ == nullptr || out == nullptr || max_count == 0ULL) {
            return 0ULL;
        }
        const uint64_t cur_tail = hdr_.consumer_tail.load(std::memory_order_relaxed);
        uint64_t avail = hdr_.consumer_cached_head - cur_tail;
        if (avail == 0ULL) {
            hdr_.consumer_cached_head = hdr_.producer_head.load(std::memory_order_acquire);
            avail = hdr_.consumer_cached_head - cur_tail;
            if (avail == 0ULL) {
                return 0ULL;
            }
        }
        const uint64_t n = (avail < max_count) ? avail : max_count;
        const uint64_t mask = hdr_.mask;
        for (uint64_t i = 0ULL; i < n; ++i) {
            out[i] = slots_[(cur_tail + i) & mask];
        }
        hdr_.consumer_tail.store(cur_tail + n, std::memory_order_release);
        return n;
    }

private:
    Up5SpscRingHeader hdr_{};
    T*                slots_ = nullptr;
    uint64_t          allocated_bytes_ = 0ULL;
    [[maybe_unused]] uint8_t _pad_ring_[112]{};
};

// Explicit instantiations implemented in up5_spsc_telemetry.cpp
extern template class Up5SpscRing<Up5MetricsEvent>;
extern template class Up5SpscRing<Up5ReplayChunk1K>;

// ============================================================================
// 5. APFS 16 KiB-ALIGNED F_NOCACHE/F_RDAHEAD DIRECT SHARD WRITER
// ============================================================================

struct Up5ShardWriterConfig {
    std::string output_dir;
    uint64_t    max_dir_bytes       = kUp5DefaultDiskQuotaBytes;
    uint64_t    min_free_bytes      = kUp5DefaultMinFreeBytes;
    uint64_t    max_shard_bytes     = kUp5DefaultShardMaxBytes;
    size_t      write_buf_bytes     = kUp5DefaultWriteBufBytes; // multiple of 16 KiB
    bool        require_non_symlink = true;
    uint8_t     _pad0[7]{};
};

class Up5DirectShardWriter {
public:
    Up5DirectShardWriter() = default;
    ~Up5DirectShardWriter() { close_shard(); release_buffer(); }

    Up5DirectShardWriter(const Up5DirectShardWriter&) = delete;
    Up5DirectShardWriter& operator=(const Up5DirectShardWriter&) = delete;

    // Resolves base_dir via realpath(), checks symlink policy, allocates 16 KiB-aligned buffer.
    bool init(const Up5ShardWriterConfig& cfg, std::string& error_out);

    // Opens a fresh owner-only (0600) shard using O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC
    // and pairs F_NOCACHE=1 with F_RDAHEAD=0 (<= 260 chars apart).
    bool open_shard(const std::string& filename, std::string& error_out);

    // Buffers bytes and flushes full 16 KiB-aligned blocks via direct I/O.
    bool append_bytes(const void* data, size_t len, std::string& error_out);

    // Flushes padded final 16 KiB block, truncates to exact logical size, and closes fd.
    bool close_shard(std::string* error_out = nullptr);

    bool        is_open() const noexcept { return fd_ >= 0; }
    uint64_t    logical_bytes_written() const noexcept { return shard_logical_bytes_; }
    uint64_t    dir_bytes_used() const noexcept { return dir_bytes_used_; }
    uint64_t    quota_drops() const noexcept { return quota_drops_; }
    const std::string& resolved_dir() const noexcept { return resolved_dir_; }
    const std::string& current_path() const noexcept { return current_path_; }

private:
    bool flush_aligned_block(size_t n_bytes, std::string& error_out);
    bool check_quota_for(uint64_t add_bytes, std::string& error_out);
    void release_buffer() noexcept;

    Up5ShardWriterConfig cfg_{};
    std::string          resolved_dir_;
    std::string          current_path_;
    uint8_t*             aligned_buf_ = nullptr;
    size_t               buf_cap_ = 0u;
    size_t               buf_used_ = 0u;
    int                  fd_ = -1;
    [[maybe_unused]] uint8_t _pad0[4]{};
    uint64_t             shard_logical_bytes_ = 0ULL;
    uint64_t             shard_aligned_bytes_ = 0ULL;
    uint64_t             dir_bytes_used_ = 0ULL;
    uint64_t             quota_drops_ = 0ULL;
};

// ============================================================================
// 6. FULL TELEMETRY SESSION WITH QOS_CLASS_BACKGROUND E-CORE FLUSHER
// ============================================================================

struct Up5TelemetryConfig {
    Up5ShardWriterConfig writer{};
    std::string          tenant_whitelist_csv;
    uint32_t             flush_interval_ms = 20u;
    Up5TelemetryMode     mode = Up5TelemetryMode::Off;
    uint8_t              _pad0[3]{};
};

class Up5TelemetrySession {
public:
    Up5TelemetrySession();
    ~Up5TelemetrySession();

    Up5TelemetrySession(const Up5TelemetrySession&) = delete;
    Up5TelemetrySession& operator=(const Up5TelemetrySession&) = delete;

    // Mode 0 allocates 0 B and spawns 0 threads.
    // Mode 1 allocates 4.0 MiB pageable POT ring (mlock=false).
    // Mode 2 allocates 4.0 + 8.0 = 12.0 MiB pageable POT rings (mlock=false).
    bool start(const Up5TelemetryConfig& cfg, std::string& error_out);
    void stop() noexcept;

    Up5TelemetryMode mode() const noexcept { return mode_; }
    uint64_t total_allocated_bytes() const noexcept {
        return metrics_ring_.allocated_bytes() + replay_ring_.allocated_bytes();
    }
    uint64_t dropped_metrics_events() const noexcept { return metrics_ring_.dropped_events(); }
    uint64_t dropped_replay_events() const noexcept { return replay_ring_.dropped_events(); }
    uint64_t dropped_replay_chunks() const noexcept { return replay_ring_.dropped_chunks(); }
    uint64_t dropped_ineligible() const noexcept {
        return dropped_ineligible_.load(std::memory_order_relaxed);
    }
    uint64_t flushed_metrics_events() const noexcept {
        return flushed_metrics_.load(std::memory_order_relaxed);
    }
    uint64_t flushed_replay_chunks() const noexcept {
        return flushed_replay_chunks_.load(std::memory_order_relaxed);
    }
    uint64_t flusher_errors() const noexcept {
        return flusher_errors_.load(std::memory_order_relaxed);
    }
    uint32_t last_worker_qos_applied() const noexcept {
        return worker_qos_applied_.load(std::memory_order_acquire);
    }

    // Non-blocking hot-path emit (computes CRC32C and pushes to metrics ring).
    bool try_push_metrics(Up5MetricsEvent& ev) noexcept;

    // Fail-closed Mode 2 emit: checks eligibility mask + top_l_count==0 before encoding/pushing.
    bool try_push_replay_record(
        const Up5ReplayMeta& meta,
        const Up5ReplaySlotView& slots,
        const Up5EligibilityInputs& elig);

    // Non-blocking token stream emit (uses same 8.0 MiB POT replay ring, distinguished by magic).
    bool try_push_token_stream(
        const Up5TokenStreamChunk& chunk,
        const Up5EligibilityInputs& elig) noexcept;

    // Direct access for tests / zero-flusher inspection.
    Up5SpscRing<Up5MetricsEvent>&  metrics_ring() noexcept { return metrics_ring_; }
    Up5SpscRing<Up5ReplayChunk1K>& replay_ring() noexcept { return replay_ring_; }

private:
    struct ColdState;

    void flusher_loop();
    void drain_once(Up5DirectShardWriter& metrics_writer,
                    Up5DirectShardWriter& replay_writer,
                    uint64_t& metrics_shard_idx,
                    uint64_t& replay_shard_idx);

    Up5SpscRing<Up5MetricsEvent>  metrics_ring_{};
    Up5SpscRing<Up5ReplayChunk1K> replay_ring_{};
    std::atomic<uint64_t>         replay_frame_seq_{1ULL};
    std::atomic<uint64_t>         dropped_ineligible_{0ULL};
    std::atomic<uint64_t>         flushed_metrics_{0ULL};
    std::atomic<uint64_t>         flushed_replay_chunks_{0ULL};
    std::atomic<uint64_t>         flusher_errors_{0ULL};
    std::unique_ptr<ColdState>    cold_{};
    std::atomic<uint32_t>         worker_qos_applied_{0u};
    std::atomic<bool>             stop_flag_{false};
    bool                          writer_enabled_ = false;
    Up5TelemetryMode              mode_ = Up5TelemetryMode::Off;
    [[maybe_unused]] uint8_t      _pad0[73]{};
};
static_assert(sizeof(Up5SpscRing<Up5MetricsEvent>) == 512 &&
              alignof(Up5SpscRing<Up5MetricsEvent>) == 128,
              "Up5SpscRing<Up5MetricsEvent> must be exact 512 B");
static_assert(sizeof(Up5SpscRing<Up5ReplayChunk1K>) == 512 &&
              alignof(Up5SpscRing<Up5ReplayChunk1K>) == 128,
              "Up5SpscRing<Up5ReplayChunk1K> must be exact 512 B");
static_assert(sizeof(Up5TelemetrySession) == 1152 &&
              alignof(Up5TelemetrySession) == 128,
              "Up5TelemetrySession must be exact 1152 B (9x128 B)");

} // namespace omlx::v41::up5
