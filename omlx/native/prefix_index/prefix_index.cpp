// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P6 (v3 Final Binding Spec): native C++20 implementation.

#include "prefix_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace omlx::prefix_index {

namespace {

// ============================================================================
// Little-endian serialization helpers
// ============================================================================

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

inline void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL));
    }
}

inline void append_f64_le(std::vector<uint8_t>& out, double d) {
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &d, sizeof(bits));
    append_u64_le(out, bits);
}

inline void write_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_i64_le(uint8_t* dst, int64_t v) noexcept {
    uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFFULL);
    }
}

inline uint16_t read_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline int64_t read_i64_le(const uint8_t* src) noexcept {
    uint64_t u = 0ULL;
    for (int i = 0; i < 8; ++i) {
        u |= (static_cast<uint64_t>(src[i]) << (i * 8));
    }
    return static_cast<int64_t>(u);
}

inline void append_tlv_field(std::vector<uint8_t>& out, uint16_t tag, const uint8_t* data, size_t len) {
    if (len > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("HashVersion=2 TLV field exceeds uint32_t max length");
    }
    append_u16_le(out, tag);
    append_u32_le(out, static_cast<uint32_t>(len));
    if (len > 0u) {
        out.insert(out.end(), data, data + len);
    }
}

inline void append_tlv_str(std::vector<uint8_t>& out, uint16_t tag, const std::string& s) {
    append_tlv_field(out, tag, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline void append_tlv_u32(std::vector<uint8_t>& out, uint16_t tag, uint32_t v) {
    uint8_t buf[4];
    write_u32_le(buf, v);
    append_tlv_field(out, tag, buf, sizeof(buf));
}

inline uint64_t hash_u64_from_digest(const Digest256& d) noexcept {
    uint64_t h = 0ULL;
    std::memcpy(&h, d.data(), sizeof(h));
    // Mix via SplitMix64 finalizer for uniform shard & bucket distribution
    h += 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

inline uint64_t load_u64_le_bytes(const uint8_t* p) noexcept {
    uint64_t v = 0ULL;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

#if !defined(__APPLE__)
// Pure C++20 FIPS 180-4 SHA-256 fallback for Linux CPU CI portability.
inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

Digest256 sha256_portable(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t* blk) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kRound[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t off = 0u;
    while (len - off >= 64u) {
        compress(data + off);
        off += 64u;
    }
    uint8_t tail[128] = {};
    size_t rem = len - off;
    if (rem > 0u) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    size_t pad_len = (rem < 56u) ? 64u : 128u;
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFULL);
    }
    compress(tail);
    if (pad_len == 128u) {
        compress(tail + 64u);
    }
    Digest256 out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return out;
}
#endif

#if !defined(__ARM_FEATURE_CRC32)
constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}

static constexpr auto kCrc32cTable = make_crc32c_table();
#endif

void encode_common_ctx_fields(std::vector<uint8_t>& out, const HashV2Context& ctx) {
    append_tlv_str(out, 0x01u, ctx.tenant_id);
    append_tlv_str(out, 0x02u, ctx.model_name);
    append_tlv_str(out, 0x03u, ctx.model_revision);
    append_tlv_field(out, 0x04u, ctx.weight_fingerprint.data(), ctx.weight_fingerprint.size());
    append_tlv_field(out, 0x05u, ctx.tokenizer_sha256.data(), ctx.tokenizer_sha256.size());
    append_tlv_str(out, 0x06u, ctx.kv_quant_format);
    append_tlv_str(out, 0x07u, ctx.numerics);
    append_tlv_str(out, 0x08u, ctx.lora_sig);
    append_tlv_str(out, 0x09u, ctx.cache_layout_id);

    // 0x0A: rope_scaling + max_seq_len (48 B exact LE)
    std::vector<uint8_t> rope_bytes;
    rope_bytes.reserve(48u);
    append_f64_le(rope_bytes, ctx.rope.rope_theta);
    append_f64_le(rope_bytes, ctx.rope.compress_rope_theta);
    append_u32_le(rope_bytes, ctx.rope.original_seq_len);
    append_f64_le(rope_bytes, ctx.rope.rope_factor);
    append_f64_le(rope_bytes, ctx.rope.beta_fast);
    append_f64_le(rope_bytes, ctx.rope.beta_slow);
    append_u32_le(rope_bytes, ctx.rope.max_seq_len);
    append_tlv_field(out, 0x0Au, rope_bytes.data(), rope_bytes.size());

    append_tlv_u32(out, 0x0Bu, ctx.swa_window_size);
    append_tlv_u32(out, 0x0Cu, ctx.block_size);

    // 0x0D: VLM has_image_mask (1 B) + vision_feature_hash (32 B) + image_mask_digest (32 B)
    std::vector<uint8_t> vlm_bytes;
    vlm_bytes.reserve(65u);
    append_u8(vlm_bytes, ctx.has_image_mask ? 1u : 0u);
    vlm_bytes.insert(vlm_bytes.end(), ctx.vision_feature_hash.begin(), ctx.vision_feature_hash.end());
    vlm_bytes.insert(vlm_bytes.end(), ctx.image_mask_digest.begin(), ctx.image_mask_digest.end());
    append_tlv_field(out, 0x0Du, vlm_bytes.data(), vlm_bytes.size());
}

std::vector<uint8_t> encode_extra_key_ranges(const std::vector<ExtraKeyRange>& ranges) {
    std::vector<uint8_t> payload;
    append_u32_le(payload, static_cast<uint32_t>(ranges.size()));
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (i > 0 && ranges[i].start < ranges[i - 1].start) {
            throw std::invalid_argument("extra_key_ranges must be sorted ascending by start");
        }
        append_u32_le(payload, ranges[i].start);
        if (ranges[i].canonical_keys_bytes.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("extra_key_range entry exceeds uint32_t max length");
        }
        append_u32_le(payload, static_cast<uint32_t>(ranges[i].canonical_keys_bytes.size()));
        payload.insert(
            payload.end(),
            ranges[i].canonical_keys_bytes.begin(),
            ranges[i].canonical_keys_bytes.end());
    }
    return payload;
}

} // namespace

// ============================================================================
// SHA-256 & CRC32C
// ============================================================================

Digest256 sha256_bytes(const uint8_t* data, size_t len) noexcept {
    Digest256 out{};
    const uint8_t* safe_ptr = (data != nullptr) ? data : reinterpret_cast<const uint8_t*>("");
#if defined(__APPLE__)
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    size_t off = 0u;
    constexpr size_t kMaxChunk = 1u << 30; // CC_LONG is uint32_t
    while (off < len) {
        size_t chunk = std::min(len - off, kMaxChunk);
        CC_SHA256_Update(&ctx, safe_ptr + off, static_cast<CC_LONG>(chunk));
        off += chunk;
    }
    CC_SHA256_Final(out.data(), &ctx);
#else
    out = sha256_portable(safe_ptr, len);
#endif
    return out;
}

uint32_t crc32c(const uint8_t* data, size_t len, uint32_t seed) noexcept {
    if (data == nullptr || len == 0u) {
        return seed;
    }
    uint32_t crc = ~seed;
    size_t i = 0u;
#if defined(__ARM_FEATURE_CRC32)
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, data + i, sizeof(w));
        crc = __crc32cd(crc, w);
        i += 8u;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        ++i;
    }
#else
    while (i < len) {
        crc = kCrc32cTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
#endif
    return ~crc;
}

// ============================================================================
// Canonical TLV HashVersion=2
// ============================================================================

std::vector<uint8_t> encode_hash_v2_tlv(
    const HashV2Context& ctx,
    const uint8_t* parent_hash_ptr,
    size_t parent_hash_len,
    const uint32_t* token_ids_ptr,
    size_t token_count,
    const std::vector<ExtraKeyRange>& extra_key_ranges) {
    uint16_t effective_flags = ctx.flags;
    if (parent_hash_len > 0u) {
        effective_flags |= kHashFlagHasParent;
    } else {
        effective_flags &= static_cast<uint16_t>(~kHashFlagHasParent);
    }
    if (ctx.has_image_mask) {
        effective_flags |= kHashFlagHasImageMask;
    }

    std::vector<uint8_t> out;
    out.reserve(256u + parent_hash_len + token_count * 4u);

    // Header: [domain_sep_len:u32 | domain_sep] [ver:u16=2] [flags:u16] [field_count:u16=17]
    if (ctx.domain_sep.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("domain_sep exceeds uint32_t max length");
    }
    append_u32_le(out, static_cast<uint32_t>(ctx.domain_sep.size()));
    out.insert(out.end(), ctx.domain_sep.begin(), ctx.domain_sep.end());
    append_u16_le(out, kHashVersionV2);
    append_u16_le(out, effective_flags);
    append_u16_le(out, kHashV2FieldCount);

    // Tags 0x01..0x0D
    encode_common_ctx_fields(out, ctx);

    // Tag 0x0E: extra_key_ranges (sorted ascending)
    std::vector<uint8_t> ek_bytes = encode_extra_key_ranges(extra_key_ranges);
    append_tlv_field(out, 0x0Eu, ek_bytes.data(), ek_bytes.size());

    // Tag 0x0F: parent_hash (parent_len:u32 + raw parent_bytes; preserves 0 B, 18 B, 16 B, 32 B!)
    if (parent_hash_len > 0u && parent_hash_ptr == nullptr) {
        throw std::invalid_argument("parent_hash_ptr is null with non-zero length");
    }
    append_tlv_field(out, 0x0Fu, parent_hash_ptr, parent_hash_len);

    // Tag 0x10: token_ids (n_tok:u32 + tok_u32[n_tok] LE)
    if (token_count > 0u && token_ids_ptr == nullptr) {
        throw std::invalid_argument("token_ids_ptr is null with non-zero token_count");
    }
    if (token_count > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("token_count exceeds uint32_t max");
    }
    std::vector<uint8_t> tok_bytes;
    tok_bytes.reserve(4u + token_count * 4u);
    append_u32_le(tok_bytes, static_cast<uint32_t>(token_count));
    for (size_t i = 0; i < token_count; ++i) {
        append_u32_le(tok_bytes, token_ids_ptr[i]);
    }
    append_tlv_field(out, 0x10u, tok_bytes.data(), tok_bytes.size());

    // Tag 0x11: quant_mode
    append_tlv_str(out, 0x11u, ctx.quant_mode);

    return out;
}

Digest256 compute_hash_v2(
    const HashV2Context& ctx,
    const uint8_t* parent_hash_ptr,
    size_t parent_hash_len,
    const uint32_t* token_ids_ptr,
    size_t token_count,
    const std::vector<ExtraKeyRange>& extra_key_ranges) {
    std::vector<uint8_t> tlv = encode_hash_v2_tlv(
        ctx, parent_hash_ptr, parent_hash_len, token_ids_ptr, token_count, extra_key_ranges);
    return sha256_bytes(tlv.data(), tlv.size());
}

Digest256 compute_hash_v2_context_digest(const HashV2Context& ctx) {
    std::vector<uint8_t> out;
    out.reserve(256u);
    append_u32_le(out, static_cast<uint32_t>(ctx.domain_sep.size()));
    out.insert(out.end(), ctx.domain_sep.begin(), ctx.domain_sep.end());
    append_u16_le(out, kHashVersionV2);
    append_u16_le(out, ctx.flags);
    encode_common_ctx_fields(out, ctx);
    append_tlv_str(out, 0x11u, ctx.quant_mode);
    return sha256_bytes(out.data(), out.size());
}

// ============================================================================
// Exact N->N-1 Undo Sidecar
// ============================================================================

ExactUndoPlan compute_exact_undo_plan(uint32_t n, uint32_t block_size) noexcept {
    ExactUndoPlan plan{};
    plan.n = n;
    if (n == 0u) {
        plan.valid = false;
        return plan;
    }
    plan.valid = true;
    plan.tip = n - 1u;
    plan.tip_is_odd = ((plan.tip & 1u) != 0u);
    plan.tip_win_len = std::min(plan.tip, kV41WinSize);
    plan.partials_bytes = plan.tip_is_odd ? kV41OddPartialBytes : 0u;
    if (n >= 129u) {
        plan.evicted_bytes = kV41EvictedRowBytes;
        plan.evicted_abs_pos = n - 129u;
        plan.evicted_ring_slot = (n - 129u) & 127u;
    } else {
        plan.evicted_bytes = 0u;
        plan.evicted_abs_pos = 0xFFFFFFFFu;
        plan.evicted_ring_slot = 0xFFFFFFFFu;
    }
    if (n == 1u) {
        // Empty tip state (feed tok[0])
        plan.logical_undo_bytes = 0u;
        plan.wire_total_bytes = 0u;
    } else {
        const uint32_t payload = plan.evicted_bytes + plan.partials_bytes;
        plan.logical_undo_bytes = payload + kV41EngramHistBytes;
        plan.wire_total_bytes = static_cast<uint32_t>(sizeof(V41ExactUndoHeader)) + payload;
    }
    plan.r2_rows = plan.tip / 2u;
    plan.r1_rows = plan.tip;
    plan.trailing_r2_page = plan.r2_rows / 128u;
    plan.trailing_r1_page = plan.r1_rows / 128u;
    plan.needs_partial_cow = (plan.r2_rows % 128u != 0u) || (plan.r1_rows % 128u != 0u);
    if (block_size > 0u && n > kV41WinSize) {
        plan.is_vllm69253_boundary = (((n - kV41WinSize + 1u) % block_size) == 0u);
    }
    return plan;
}

V41BoundaryMeta finalize_boundary_meta(V41BoundaryMeta meta) noexcept {
    meta.magic = kV41WinRingSnapMagic;
    meta.schema_ver = kV41SwaSchemaVer;
    uint8_t raw[64];
    std::memset(raw, 0, sizeof(raw));
    write_u32_le(raw + 0, meta.magic);
    write_u16_le(raw + 4, meta.schema_ver);
    write_u16_le(raw + 6, meta.flags);
    write_u32_le(raw + 8, meta.token_count);
    write_u16_le(raw + 12, meta.win_len);
    write_u16_le(raw + 14, meta.reserved_u16);
    for (int i = 0; i < 3; ++i) {
        write_i64_le(raw + 16 + i * 8, meta.engram_hist[i]);
    }
    for (int i = 0; i < 8; ++i) {
        raw[40 + i] = static_cast<uint8_t>((meta.win_ring_seg_off >> (i * 8)) & 0xFFULL);
        raw[48 + i] = static_cast<uint8_t>((meta.undo_seg_off >> (i * 8)) & 0xFFULL);
    }
    write_u32_le(raw + 56, meta.win_ring_crc32c);
    meta.meta_crc32c = crc32c(raw, 60u);
    return meta;
}

bool verify_boundary_meta(const V41BoundaryMeta& meta) noexcept {
    if (meta.magic != kV41WinRingSnapMagic || meta.schema_ver != kV41SwaSchemaVer) {
        return false;
    }
    if (meta.token_count > 0u && ((meta.flags & kBndFlagHasEngramHist) == 0u)) {
        return false; // Fail-closed: engram_hist mandatory when token_count > 0
    }
    if ((meta.flags & kBndFlagCommittedOnly) == 0u) {
        return false; // vllm#53912: committed-only publish
    }
    if (meta.win_len > std::min(meta.token_count, kV41WinSize)) {
        return false;
    }
    V41BoundaryMeta expected = finalize_boundary_meta(meta);
    return expected.meta_crc32c == meta.meta_crc32c;
}

std::vector<uint8_t> encode_exact_undo_nm1(
    uint32_t source_n,
    const std::array<int64_t, 3>& engram_hist_nm1,
    const uint8_t* evicted_row_ptr,
    size_t evicted_row_len,
    const uint8_t* odd_partials_ptr,
    size_t odd_partials_len) {
    const ExactUndoPlan plan = compute_exact_undo_plan(source_n);
    if (!plan.valid || source_n < 2u) {
        throw std::invalid_argument("source_n must be >= 2 for N->N-1 undo record");
    }
    if (evicted_row_len != plan.evicted_bytes) {
        throw std::invalid_argument("evicted_row_len does not match exact plan for source_n");
    }
    if (odd_partials_len != plan.partials_bytes) {
        throw std::invalid_argument("odd_partials_len does not match exact plan for source_n");
    }
    if (evicted_row_len > 0u && evicted_row_ptr == nullptr) {
        throw std::invalid_argument("evicted_row_ptr is null");
    }
    if (odd_partials_len > 0u && odd_partials_ptr == nullptr) {
        throw std::invalid_argument("odd_partials_ptr is null");
    }

    const size_t payload_bytes = evicted_row_len + odd_partials_len;
    std::vector<uint8_t> buf(sizeof(V41ExactUndoHeader) + payload_bytes, 0u);
    if (evicted_row_len > 0u) {
        std::memcpy(buf.data() + sizeof(V41ExactUndoHeader), evicted_row_ptr, evicted_row_len);
    }
    if (odd_partials_len > 0u) {
        std::memcpy(
            buf.data() + sizeof(V41ExactUndoHeader) + evicted_row_len,
            odd_partials_ptr,
            odd_partials_len);
    }

    uint16_t flags = 0u;
    if (evicted_row_len > 0u) flags |= kUndoFlagHasEvictedRow;
    if (odd_partials_len > 0u) flags |= kUndoFlagHasOddPartials;

    const uint32_t payload_crc = crc32c(buf.data() + sizeof(V41ExactUndoHeader), payload_bytes);
    uint8_t* hdr = buf.data();
    write_u32_le(hdr + 0, kV41ExactUndoMagic);
    write_u16_le(hdr + 4, kV41SwaSchemaVer);
    write_u16_le(hdr + 6, flags);
    write_u32_le(hdr + 8, source_n);
    write_u32_le(hdr + 12, source_n - 1u);
    write_u32_le(hdr + 16, plan.evicted_abs_pos);
    write_u32_le(hdr + 20, plan.evicted_ring_slot);
    for (int i = 0; i < 3; ++i) {
        write_i64_le(hdr + 24 + i * 8, engram_hist_nm1[i]);
    }
    write_u32_le(hdr + 48, static_cast<uint32_t>(payload_bytes));
    write_u32_le(hdr + 52, payload_crc);
    write_u32_le(hdr + 56, 0u);
    write_u32_le(hdr + 60, crc32c(hdr, 60u));
    return buf;
}

DecodedExactUndo decode_and_verify_exact_undo_nm1(
    const uint8_t* buf,
    size_t buf_len) noexcept {
    DecodedExactUndo res{};
    if (buf == nullptr || buf_len < sizeof(V41ExactUndoHeader)) {
        res.error = "buffer shorter than V41ExactUndoHeader (64 B)";
        return res;
    }
    V41ExactUndoHeader hdr{};
    hdr.magic = read_u32_le(buf + 0);
    hdr.schema_ver = read_u16_le(buf + 4);
    hdr.flags = read_u16_le(buf + 6);
    hdr.source_token_count = read_u32_le(buf + 8);
    hdr.target_token_count = read_u32_le(buf + 12);
    hdr.evicted_abs_pos = read_u32_le(buf + 16);
    hdr.evicted_ring_slot = read_u32_le(buf + 20);
    for (int i = 0; i < 3; ++i) {
        hdr.engram_hist_nm1[i] = read_i64_le(buf + 24 + i * 8);
    }
    hdr.payload_bytes = read_u32_le(buf + 48);
    hdr.payload_crc32c = read_u32_le(buf + 52);
    hdr.reserved_u32 = read_u32_le(buf + 56);
    hdr.hdr_crc32c = read_u32_le(buf + 60);

    if (hdr.magic != kV41ExactUndoMagic) {
        res.error = "bad V41ExactUndoHeader magic";
        return res;
    }
    if (hdr.schema_ver != kV41SwaSchemaVer) {
        res.error = "unsupported V41ExactUndoHeader schema_ver";
        return res;
    }
    if (crc32c(buf, 60u) != hdr.hdr_crc32c) {
        res.error = "V41ExactUndoHeader CRC32C mismatch";
        return res;
    }
    if (hdr.source_token_count < 2u || hdr.target_token_count != hdr.source_token_count - 1u) {
        res.error = "invalid source/target token count in undo header";
        return res;
    }
    const ExactUndoPlan plan = compute_exact_undo_plan(hdr.source_token_count);
    const uint32_t expected_payload = plan.evicted_bytes + plan.partials_bytes;
    if (hdr.payload_bytes != expected_payload) {
        res.error = "payload_bytes does not match exact undo plan";
        return res;
    }
    if (buf_len != sizeof(V41ExactUndoHeader) + expected_payload) {
        res.error = "buffer length mismatch against header payload_bytes";
        return res;
    }
    if (hdr.evicted_abs_pos != plan.evicted_abs_pos || hdr.evicted_ring_slot != plan.evicted_ring_slot) {
        res.error = "evicted row position/slot mismatch";
        return res;
    }
    const uint16_t expected_flags =
        static_cast<uint16_t>((plan.evicted_bytes > 0u ? kUndoFlagHasEvictedRow : 0u) |
                              (plan.partials_bytes > 0u ? kUndoFlagHasOddPartials : 0u));
    if (hdr.flags != expected_flags) {
        res.error = "undo flags mismatch";
        return res;
    }
    const uint8_t* payload_ptr = buf + sizeof(V41ExactUndoHeader);
    if (crc32c(payload_ptr, expected_payload) != hdr.payload_crc32c) {
        res.error = "V41ExactUndoHeader payload CRC32C mismatch";
        return res;
    }

    res.header = hdr;
    if (plan.evicted_bytes > 0u) {
        res.evicted_row_bytes.assign(payload_ptr, payload_ptr + plan.evicted_bytes);
    }
    if (plan.partials_bytes > 0u) {
        res.odd_partials_bytes.assign(
            payload_ptr + plan.evicted_bytes,
            payload_ptr + plan.evicted_bytes + plan.partials_bytes);
    }
    res.ok = true;
    return res;
}

// ============================================================================
// Immutable Append-Only Refcounted TokenSlab
// ============================================================================

TokenSlab::TokenSlab(uint64_t slab_id, uint64_t slab_gen, uint32_t capacity_tokens)
    : slab_id_(slab_id),
      slab_gen_(slab_gen),
      capacity_(capacity_tokens),
      num_chunks_(static_cast<uint32_t>((uint64_t(capacity_tokens) + kTokenSlabChunkTokens - 1u) / kTokenSlabChunkTokens)),
      chunks_(std::make_unique<std::atomic<uint32_t*>[]>(std::max<uint32_t>(1u, num_chunks_))) {
    const uint32_t n = std::max<uint32_t>(1u, num_chunks_);
    for (uint32_t i = 0; i < n; ++i) {
        chunks_[i].store(nullptr, std::memory_order_relaxed);
    }
}

TokenSlab::~TokenSlab() {
    const uint32_t n = std::max<uint32_t>(1u, num_chunks_);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t* p = chunks_[i].load(std::memory_order_relaxed);
        delete[] p;
    }
}

bool TokenSlab::append_tokens(const uint32_t* tokens, size_t count) noexcept {
    if (count == 0u) {
        return true;
    }
    if (tokens == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(writer_mu_);
    const uint32_t cur = sealed_len_.load(std::memory_order_relaxed);
    if (count > static_cast<size_t>(capacity_ - cur)) {
        return false;
    }
    size_t written = 0u;
    uint32_t pos = cur;
    while (written < count) {
        const uint32_t ci = pos / static_cast<uint32_t>(kTokenSlabChunkTokens);
        const uint32_t off = pos % static_cast<uint32_t>(kTokenSlabChunkTokens);
        uint32_t* chunk = chunks_[ci].load(std::memory_order_relaxed);
        if (chunk == nullptr) {
            try {
                chunk = new uint32_t[kTokenSlabChunkTokens]();
            } catch (...) {
                return false;
            }
            chunks_[ci].store(chunk, std::memory_order_release);
        }
        const size_t avail = kTokenSlabChunkTokens - off;
        const size_t take = std::min(count - written, avail);
        std::memcpy(chunk + off, tokens + written, take * sizeof(uint32_t));
        written += take;
        pos += static_cast<uint32_t>(take);
    }
    sealed_len_.store(cur + static_cast<uint32_t>(count), std::memory_order_release);
    return true;
}

bool TokenSlab::read_token(uint32_t index, uint32_t& out) const noexcept {
    if (index >= sealed_len_.load(std::memory_order_acquire)) {
        return false;
    }
    const uint32_t ci = index / static_cast<uint32_t>(kTokenSlabChunkTokens);
    const uint32_t off = index % static_cast<uint32_t>(kTokenSlabChunkTokens);
    const uint32_t* chunk = chunks_[ci].load(std::memory_order_acquire);
    if (chunk == nullptr) {
        return false;
    }
    out = chunk[off];
    return true;
}

bool TokenSlab::copy_range(uint32_t offset, uint32_t count, uint32_t* dst) const noexcept {
    if (count == 0u) {
        return true;
    }
    if (dst == nullptr) {
        return false;
    }
    const uint32_t len = sealed_len_.load(std::memory_order_acquire);
    if (offset > len || count > len - offset) {
        return false;
    }
    uint32_t pos = offset;
    uint32_t copied = 0u;
    while (copied < count) {
        const uint32_t ci = pos / static_cast<uint32_t>(kTokenSlabChunkTokens);
        const uint32_t off = pos % static_cast<uint32_t>(kTokenSlabChunkTokens);
        const uint32_t* chunk = chunks_[ci].load(std::memory_order_acquire);
        if (chunk == nullptr) {
            return false;
        }
        const uint32_t avail = static_cast<uint32_t>(kTokenSlabChunkTokens) - off;
        const uint32_t take = std::min(count - copied, avail);
        std::memcpy(dst + copied, chunk + off, static_cast<size_t>(take) * sizeof(uint32_t));
        copied += take;
        pos += take;
    }
    return true;
}

bool TokenSlab::equals_prefix(const uint32_t* other, uint32_t len) const noexcept {
    if (len == 0u) {
        return true;
    }
    if (other == nullptr) {
        return false;
    }
    if (len > sealed_len_.load(std::memory_order_acquire)) {
        return false;
    }
    uint32_t pos = 0u;
    while (pos < len) {
        const uint32_t ci = pos / static_cast<uint32_t>(kTokenSlabChunkTokens);
        const uint32_t* chunk = chunks_[ci].load(std::memory_order_acquire);
        if (chunk == nullptr) {
            return false;
        }
        const uint32_t take = std::min(len - pos, static_cast<uint32_t>(kTokenSlabChunkTokens));
        if (std::memcmp(chunk, other + pos, static_cast<size_t>(take) * sizeof(uint32_t)) != 0) {
            return false;
        }
        pos += take;
    }
    return true;
}

size_t TokenSlab::allocated_bytes() const noexcept {
    size_t n_alloc = 0u;
    const uint32_t n = std::max<uint32_t>(1u, num_chunks_);
    for (uint32_t i = 0; i < n; ++i) {
        if (chunks_[i].load(std::memory_order_acquire) != nullptr) {
            ++n_alloc;
        }
    }
    return n_alloc * kTokenSlabChunkTokens * sizeof(uint32_t);
}

// ============================================================================
// Bounded LRU/TTL/RAM SessionHashCursorCache
// ============================================================================

SessionHashCursorCache::SessionHashCursorCache(
    size_t max_ram_bytes,
    size_t max_entries,
    uint64_t ttl_ns)
    : max_ram_bytes_(max_ram_bytes),
      max_entries_(std::max<size_t>(1u, max_entries)),
      ttl_ns_(ttl_ns) {
    stats_.max_ram_bytes = max_ram_bytes_;
    stats_.max_entries = max_entries_;
    stats_.ttl_ns = ttl_ns_;
}

size_t SessionHashCursorCache::compute_entry_bytes(const Entry& e) noexcept {
    size_t b = 128u + e.session_id.size() + e.block_hashes.size() * kSha256Bytes;
    if (e.slab != nullptr) {
        b += static_cast<size_t>(e.hashed_len) * sizeof(uint32_t);
    }
    return b;
}

void SessionHashCursorCache::unlink_locked(Entry* e) noexcept {
    if (e->prev != nullptr) {
        e->prev->next = e->next;
    } else if (lru_head_ == e) {
        lru_head_ = e->next;
    }
    if (e->next != nullptr) {
        e->next->prev = e->prev;
    } else if (lru_tail_ == e) {
        lru_tail_ = e->prev;
    }
    e->prev = nullptr;
    e->next = nullptr;
}

void SessionHashCursorCache::push_mru_locked(Entry* e) noexcept {
    e->prev = lru_tail_;
    e->next = nullptr;
    if (lru_tail_ != nullptr) {
        lru_tail_->next = e;
    } else {
        lru_head_ = e;
    }
    lru_tail_ = e;
}

void SessionHashCursorCache::evict_until_budget_locked(uint64_t now_ns) {
    if (ttl_ns_ > 0u && now_ns > 0u) {
        // Scan full LRU list (never rely on brittle early break under non-monotonic now_ns).
        Entry* cur = lru_head_;
        while (cur != nullptr) {
            Entry* nxt = cur->next;
            if (now_ns > cur->last_access_ns && (now_ns - cur->last_access_ns) > ttl_ns_) {
                unlink_locked(cur);
                bytes_used_ = (bytes_used_ >= cur->approx_bytes) ? (bytes_used_ - cur->approx_bytes) : 0u;
                std::string sid = cur->session_id;
                entries_.erase(sid);
                stats_.evictions++;
            }
            cur = nxt;
        }
    }
    while (lru_head_ != nullptr &&
           (entries_.size() > max_entries_ || bytes_used_ > max_ram_bytes_)) {
        Entry* victim = lru_head_;
        unlink_locked(victim);
        bytes_used_ = (bytes_used_ >= victim->approx_bytes) ? (bytes_used_ - victim->approx_bytes) : 0u;
        std::string sid = victim->session_id;
        entries_.erase(sid);
        stats_.evictions++;
    }
}

CursorAdvanceResult SessionHashCursorCache::advance_from_slab(
    const std::string& session_id,
    const std::shared_ptr<TokenSlab>& slab,
    const HashV2Context& ctx,
    uint32_t token_count,
    const std::vector<ExtraKeyRange>& extra_key_ranges,
    uint64_t now_ns) {
    CursorAdvanceResult out{};
    if (slab == nullptr || ctx.block_size == 0u) {
        return out;
    }
    const uint32_t sealed = slab->sealed_len();
    const uint32_t effective_tokens = std::min(token_count, sealed);
    const uint32_t block_size = ctx.block_size;
    const uint32_t num_full_blocks = effective_tokens / block_size;
    const Digest256 ctx_digest = compute_hash_v2_context_digest(ctx);

    CursorHitKind hit_kind = CursorHitKind::kColdMiss;
    uint32_t start_block = 0u;
    std::vector<Digest256> hashes;
    hashes.reserve(num_full_blocks);
    bool did_memcmp = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(session_id);
        if (it != entries_.end()) {
            Entry* e = it->second.get();
            const bool expired = (ttl_ns_ > 0u && now_ns > e->last_access_ns &&
                                  (now_ns - e->last_access_ns) > ttl_ns_);
            if (!expired && e->ctx_digest == ctx_digest && e->block_size == block_size &&
                e->slab != nullptr && extra_key_ranges.empty()) {
                const uint32_t comparable = std::min(e->hashed_len, effective_tokens);
                const uint32_t reusable_blocks = comparable / block_size;
                if (e->slab_id == slab->slab_id() && e->slab_gen == slab->slab_gen() &&
                    e->hashed_len <= effective_tokens && reusable_blocks <= e->block_hashes.size()) {
                    // O(1) immutable slab lineage hit: skips memcmp completely (~0.010 ms)!
                    hit_kind = CursorHitKind::kSlabLineageHit;
                    start_block = reusable_blocks;
                    hashes.assign(e->block_hashes.begin(), e->block_hashes.begin() + start_block);
                } else if (reusable_blocks > 0u && reusable_blocks <= e->block_hashes.size()) {
                    // Fresh unshared slab: verify prefix via memcmp.
                    const uint32_t cmp_tokens = reusable_blocks * block_size;
                    std::vector<uint32_t> tmp(cmp_tokens);
                    did_memcmp = true;
                    if (slab->copy_range(0u, cmp_tokens, tmp.data()) &&
                        e->slab->equals_prefix(tmp.data(), cmp_tokens)) {
                        hit_kind = CursorHitKind::kMemcmpReuseHit;
                        start_block = reusable_blocks;
                        hashes.assign(e->block_hashes.begin(), e->block_hashes.begin() + start_block);
                    }
                }
            }
        }
    }

    // Compute only delta blocks outside cursor lock (GIL-free friendly).
    std::vector<uint32_t> block_buf(block_size);
    const uint8_t* parent_ptr = nullptr;
    size_t parent_len = 0u;
    if (start_block > 0u) {
        parent_ptr = hashes.back().data();
        parent_len = hashes.back().size();
    }
    for (uint32_t b = start_block; b < num_full_blocks; ++b) {
        const uint32_t tok_start = b * block_size;
        const uint32_t tok_end = tok_start + block_size;
        if (!slab->copy_range(tok_start, block_size, block_buf.data())) {
            break;
        }
        std::vector<ExtraKeyRange> blk_ranges;
        for (const auto& r : extra_key_ranges) {
            if (tok_end > r.start) {
                blk_ranges.push_back(r);
            } else {
                break;
            }
        }
        Digest256 h = compute_hash_v2(ctx, parent_ptr, parent_len, block_buf.data(), block_size, blk_ranges);
        hashes.push_back(h);
        parent_ptr = hashes.back().data();
        parent_len = hashes.back().size();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (hit_kind == CursorHitKind::kSlabLineageHit) {
            stats_.slab_lineage_hits++;
        } else if (hit_kind == CursorHitKind::kMemcmpReuseHit) {
            stats_.memcmp_reuse_hits++;
        } else {
            stats_.cold_misses++;
        }

        auto& slot = entries_[session_id];
        if (!slot) {
            slot = std::make_unique<Entry>();
            slot->session_id = session_id;
        } else {
            unlink_locked(slot.get());
            bytes_used_ = (bytes_used_ >= slot->approx_bytes) ? (bytes_used_ - slot->approx_bytes) : 0u;
        }
        Entry* e = slot.get();
        e->slab = slab;
        e->slab_id = slab->slab_id();
        e->slab_gen = slab->slab_gen();
        e->ctx_digest = ctx_digest;
        e->block_size = block_size;
        e->block_hashes = hashes;
        e->hashed_len = static_cast<uint32_t>(hashes.size()) * block_size;
        e->last_access_ns = now_ns;
        if (e->committed_slot_pos >= static_cast<int64_t>(e->hashed_len)) {
            e->committed_slot_pos = static_cast<int64_t>(e->hashed_len) - 1;
        }
        e->approx_bytes = compute_entry_bytes(*e);
        bytes_used_ += e->approx_bytes;
        push_mru_locked(e);
        evict_until_budget_locked(now_ns);
    }

    out.hit_kind = hit_kind;
    out.reused_tokens = start_block * block_size;
    out.hashed_tokens = static_cast<uint32_t>(hashes.size()) * block_size;
    out.block_hashes = std::move(hashes);
    out.did_memcmp = did_memcmp;
    return out;
}

CursorAdvanceResult SessionHashCursorCache::advance_from_tokens(
    const std::string& session_id,
    const uint32_t* tokens,
    size_t token_count,
    const HashV2Context& ctx,
    const std::vector<ExtraKeyRange>& extra_key_ranges,
    uint64_t now_ns) {
    CursorAdvanceResult out{};
    if (ctx.block_size == 0u || (token_count > 0u && tokens == nullptr)) {
        return out;
    }
    const uint32_t count32 = static_cast<uint32_t>(std::min<size_t>(token_count, std::numeric_limits<uint32_t>::max()));
    const uint32_t block_size = ctx.block_size;
    const Digest256 ctx_digest = compute_hash_v2_context_digest(ctx);

    // Check existing entry for slab-reuse or in-place delta suffix append (FIXABLE-06).
    std::shared_ptr<TokenSlab> reuse_slab;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(session_id);
        if (it != entries_.end()) {
            Entry* e = it->second.get();
            const bool expired = (ttl_ns_ > 0u && now_ns > e->last_access_ns &&
                                  (now_ns - e->last_access_ns) > ttl_ns_);
            if (!expired && e->ctx_digest == ctx_digest && e->block_size == block_size &&
                e->slab != nullptr && extra_key_ranges.empty()) {
                const uint32_t sealed = e->slab->sealed_len();
                if (count32 <= sealed && e->slab->equals_prefix(tokens, count32)) {
                    reuse_slab = e->slab;
                } else if (count32 > sealed && count32 <= e->slab->capacity() &&
                           e->slab->equals_prefix(tokens, sealed)) {
                    // Append only the delta suffix into the immutable append-only slab!
                    if (e->slab->append_tokens(tokens + sealed, static_cast<size_t>(count32 - sealed))) {
                        reuse_slab = e->slab;
                    }
                }
            }
        }
    }

    if (reuse_slab != nullptr) {
        return advance_from_slab(session_id, reuse_slab, ctx, count32, extra_key_ranges, now_ns);
    }

    // Allocate new slab with one-chunk append slack so follow-up turns append in-place.
    const uint64_t cap_with_slack = std::max<uint64_t>(
        kTokenSlabChunkTokens,
        static_cast<uint64_t>(count32) + kTokenSlabChunkTokens);
    const uint32_t alloc_cap = static_cast<uint32_t>(
        std::min<uint64_t>(cap_with_slack, std::numeric_limits<uint32_t>::max()));
    static std::atomic<uint64_t> next_slab_id{1ULL};
    auto new_slab = std::make_shared<TokenSlab>(
        next_slab_id.fetch_add(1ULL, std::memory_order_relaxed), 1ULL, alloc_cap);
    if (count32 > 0u) {
        (void)new_slab->append_tokens(tokens, count32);
    }
    return advance_from_slab(session_id, new_slab, ctx, count32, extra_key_ranges, now_ns);
}

bool SessionHashCursorCache::truncate_to_tokens(
    const std::string& session_id,
    uint32_t kept_tokens,
    uint32_t block_size) {
    if (block_size == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(session_id);
    if (it == entries_.end()) {
        return false;
    }
    Entry* e = it->second.get();
    bytes_used_ = (bytes_used_ >= e->approx_bytes) ? (bytes_used_ - e->approx_bytes) : 0u;
    const size_t keep_blocks = kept_tokens / block_size;
    if (keep_blocks < e->block_hashes.size()) {
        e->block_hashes.resize(keep_blocks);
    }
    e->hashed_len = static_cast<uint32_t>(e->block_hashes.size()) * block_size;
    const int64_t max_slot_pos = static_cast<int64_t>(kept_tokens) - 1;
    if (e->committed_slot_pos > max_slot_pos) {
        e->committed_slot_pos = max_slot_pos;
    }
    e->approx_bytes = compute_entry_bytes(*e);
    bytes_used_ += e->approx_bytes;
    stats_.truncations++;
    return true;
}

std::vector<Digest256> SessionHashCursorCache::publish_committed(
    const std::string& session_id,
    int64_t committed_slot_pos,
    uint32_t block_size) {
    std::vector<Digest256> published;
    if (block_size == 0u || committed_slot_pos < 0) {
        return published;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(session_id);
    if (it == entries_.end()) {
        return published;
    }
    Entry* e = it->second.get();
    if (committed_slot_pos > e->committed_slot_pos) {
        e->committed_slot_pos = committed_slot_pos;
    }
    const uint64_t committed_tokens = static_cast<uint64_t>(e->committed_slot_pos) + 1ULL;
    const size_t committed_blocks = std::min<size_t>(
        e->block_hashes.size(),
        static_cast<size_t>(committed_tokens / block_size));
    published.assign(e->block_hashes.begin(), e->block_hashes.begin() + committed_blocks);
    return published;
}

void SessionHashCursorCache::remove_session(const std::string& session_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(session_id);
    if (it != entries_.end()) {
        unlink_locked(it->second.get());
        bytes_used_ = (bytes_used_ >= it->second->approx_bytes) ? (bytes_used_ - it->second->approx_bytes) : 0u;
        entries_.erase(it);
    }
}

size_t SessionHashCursorCache::evict_expired(uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t before = entries_.size();
    evict_until_budget_locked(now_ns);
    return before - entries_.size();
}

void SessionHashCursorCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    lru_head_ = nullptr;
    lru_tail_ = nullptr;
    bytes_used_ = 0u;
}

CursorCacheStats SessionHashCursorCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    CursorCacheStats s = stats_;
    s.entry_count = entries_.size();
    s.bytes_used = bytes_used_;
    return s;
}

// ============================================================================
// Pure-C++ noexcept Hazard Pointers (Michael 2004, H=1)
// ============================================================================

HazardPointerDomain::HazardPointerDomain(size_t retire_threshold)
    : domain_id_([]() noexcept {
          static std::atomic<uint64_t> next_domain_id{1ULL};
          return next_domain_id.fetch_add(1ULL, std::memory_order_relaxed);
      }()),
      slot_table_(std::make_shared<SlotTable>()),
      retire_threshold_(std::max<size_t>(1u, retire_threshold)) {}

HazardPointerDomain::~HazardPointerDomain() {
    slot_table_->alive.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(retire_mu_);
    for (const auto& item : retired_) {
        if (item.ptr != nullptr && item.deleter != nullptr) {
            item.deleter(item.ptr);
            reclaimed_total_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }
    retired_.clear();
}

int HazardPointerDomain::acquire_thread_slot() noexcept {
    static thread_local size_t tls_hint = 0u;
    auto& slots = slot_table_->slots;
    const size_t n = slots.size();
    for (size_t off = 0u; off < n; ++off) {
        const size_t i = (tls_hint + off) % n;
        bool expected = false;
        if (slots[i].in_use.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            slots[i].ptr.store(nullptr, std::memory_order_release);
            tls_hint = i;
            return static_cast<int>(i);
        }
    }
    return -1;
}

int HazardPointerDomain::acquire_or_get_tls_slot(bool& is_cached_out) noexcept {
    is_cached_out = false;
    struct CachedSlot {
        uint64_t domain_id = 0ULL;
        std::weak_ptr<SlotTable> table;
        int slot = -1;
    };
    static constexpr size_t kMaxCachedDomains = 4u;
    struct TlsSlotCache {
        std::array<CachedSlot, kMaxCachedDomains> entries{};
        ~TlsSlotCache() {
            for (auto& e : entries) {
                if (e.slot >= 0) {
                    if (auto tbl = e.table.lock()) {
                        if (tbl->alive.load(std::memory_order_acquire) &&
                            static_cast<size_t>(e.slot) < tbl->slots.size()) {
                            tbl->slots[e.slot].ptr.store(nullptr, std::memory_order_release);
                            tbl->slots[e.slot].in_use.store(false, std::memory_order_release);
                        }
                    }
                    e.slot = -1;
                }
            }
        }
    };
    static thread_local TlsSlotCache tls_cache;

    // Fast L1 cache lookup (zero CAS on repeated lookups!).
    size_t free_idx = kMaxCachedDomains;
    for (size_t i = 0; i < kMaxCachedDomains; ++i) {
        auto& e = tls_cache.entries[i];
        if (e.slot >= 0 && e.domain_id == domain_id_) {
            if (auto tbl = e.table.lock(); tbl != nullptr && tbl.get() == slot_table_.get()) {
                is_cached_out = true;
                return e.slot;
            }
            e.slot = -1;
            e.table.reset();
            e.domain_id = 0ULL;
        }
        if (e.slot < 0 && free_idx == kMaxCachedDomains) {
            free_idx = i;
        } else if (e.slot >= 0 && e.table.expired() && free_idx == kMaxCachedDomains) {
            e.slot = -1;
            e.domain_id = 0ULL;
            free_idx = i;
        }
    }

    const int slot = acquire_thread_slot();
    if (slot >= 0 && free_idx < kMaxCachedDomains) {
        tls_cache.entries[free_idx].domain_id = domain_id_;
        tls_cache.entries[free_idx].table = slot_table_;
        tls_cache.entries[free_idx].slot = slot;
        is_cached_out = true;
    }
    return slot;
}

void HazardPointerDomain::release_thread_slot(int slot) noexcept {
    auto& slots = slot_table_->slots;
    if (slot < 0 || static_cast<size_t>(slot) >= slots.size()) {
        return;
    }
    slots[slot].ptr.store(nullptr, std::memory_order_release);
    slots[slot].in_use.store(false, std::memory_order_release);
}

void HazardPointerDomain::protect(int slot, void* ptr) noexcept {
    auto& slots = slot_table_->slots;
    if (slot < 0 || static_cast<size_t>(slot) >= slots.size()) {
        return;
    }
    slots[slot].ptr.store(ptr, std::memory_order_seq_cst);
}

void HazardPointerDomain::clear(int slot) noexcept {
    auto& slots = slot_table_->slots;
    if (slot < 0 || static_cast<size_t>(slot) >= slots.size()) {
        return;
    }
    slots[slot].ptr.store(nullptr, std::memory_order_release);
}

void HazardPointerDomain::retire(void* ptr, void (*deleter)(void*)) noexcept {
    if (ptr == nullptr || deleter == nullptr) {
        return;
    }
    bool should_scan = false;
    {
        std::lock_guard<std::mutex> lk(retire_mu_);
        retired_.push_back(RetiredItem{ptr, deleter});
        should_scan = (retired_.size() >= retire_threshold_);
    }
    if (should_scan) {
        (void)scan();
    }
}

size_t HazardPointerDomain::scan() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::array<void*, kDefaultMaxHpThreads> hazardous{};
    size_t n_haz = 0u;
    auto& slots = slot_table_->slots;
    for (size_t i = 0; i < slots.size(); ++i) {
        void* p = slots[i].ptr.load(std::memory_order_seq_cst);
        if (p != nullptr) {
            hazardous[n_haz++] = p;
        }
    }

    std::vector<RetiredItem> to_delete;
    size_t pending = 0u;
    {
        std::lock_guard<std::mutex> lk(retire_mu_);
        std::vector<RetiredItem> keep;
        keep.reserve(retired_.size());
        for (const auto& item : retired_) {
            bool is_haz = false;
            for (size_t h = 0; h < n_haz; ++h) {
                if (hazardous[h] == item.ptr) {
                    is_haz = true;
                    break;
                }
            }
            if (is_haz) {
                keep.push_back(item);
            } else {
                to_delete.push_back(item);
            }
        }
        retired_.swap(keep);
        pending = retired_.size();
    }
    for (const auto& item : to_delete) {
        item.deleter(item.ptr);
        reclaimed_total_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return pending;
}

size_t HazardPointerDomain::retired_pending() const noexcept {
    std::lock_guard<std::mutex> lk(retire_mu_);
    return retired_.size();
}

// ============================================================================
// Slab-Indexed PrefixNodePool + 128 B-Aligned 64-Shard Atomic SeqLock
// ============================================================================

void PrefixIndex::Shard::lock_write() const noexcept {
#if OMLX_HAS_OS_UNFAIR_LOCK
    os_unfair_lock_lock(&wmu);
#else
    for (;;) {
        if (wmu.exchange(1u, std::memory_order_acquire) == 0u) {
            return;
        }
        while (wmu.load(std::memory_order_relaxed) != 0u) {
            std::this_thread::yield();
        }
    }
#endif
}

void PrefixIndex::Shard::unlock_write() const noexcept {
#if OMLX_HAS_OS_UNFAIR_LOCK
    os_unfair_lock_unlock(&wmu);
#else
    wmu.store(0u, std::memory_order_release);
#endif
}

void PrefixIndex::delete_bucket_table(void* ptr) noexcept {
    delete static_cast<BucketTable*>(ptr);
}

PrefixIndex::PrefixIndex() {
    for (auto& c : chunks_) {
        c.store(nullptr, std::memory_order_relaxed);
    }
    for (size_t s = 0; s < kPrefixShards; ++s) {
        auto* tbl = new BucketTable();
        tbl->capacity = kInitialShardBuckets;
        tbl->mask = kInitialShardBuckets - 1u;
        tbl->slots = std::make_unique<std::atomic<uint64_t>[]>(tbl->capacity);
        for (size_t i = 0; i < tbl->capacity; ++i) {
            tbl->slots[i].store(kInvalidNodeHandle, std::memory_order_relaxed);
        }
        shards_[s].table.store(tbl, std::memory_order_release);
    }
}

PrefixIndex::~PrefixIndex() {
    for (size_t s = 0; s < kPrefixShards; ++s) {
        BucketTable* tbl = shards_[s].table.exchange(nullptr, std::memory_order_acq_rel);
        delete tbl;
    }
    for (auto& c : chunks_) {
        NodeSlot* p = c.exchange(nullptr, std::memory_order_acq_rel);
        delete[] p;
    }
}

uint32_t PrefixIndex::shard_for_hash(const Digest256& hash) noexcept {
    return static_cast<uint32_t>(hash_u64_from_digest(hash) & (kPrefixShards - 1u));
}

PrefixIndex::NodeSlot* PrefixIndex::get_slot(uint32_t idx) const noexcept {
    const uint32_t ci = idx / kPoolChunkNodes;
    if (ci >= kMaxPoolChunks) {
        return nullptr;
    }
    NodeSlot* chunk = chunks_[ci].load(std::memory_order_acquire);
    if (chunk == nullptr) {
        return nullptr;
    }
    return chunk + (idx % kPoolChunkNodes);
}

uint32_t PrefixIndex::alloc_slot_idx() {
    std::lock_guard<std::mutex> lk(pool_mu_);
    if (!free_indices_.empty()) {
        uint32_t idx = free_indices_.back();
        free_indices_.pop_back();
        return idx;
    }
    const uint32_t idx = next_fresh_idx_;
    const uint32_t ci = idx / kPoolChunkNodes;
    if (ci >= kMaxPoolChunks) {
        throw std::runtime_error("PrefixNodePool exhausted maximum capacity");
    }
    NodeSlot* chunk = chunks_[ci].load(std::memory_order_relaxed);
    if (chunk == nullptr) {
        chunk = new NodeSlot[kPoolChunkNodes]();
        chunks_[ci].store(chunk, std::memory_order_release);
        allocated_slots_.fetch_add(kPoolChunkNodes, std::memory_order_relaxed);
    }
    next_fresh_idx_++;
    return idx;
}

void PrefixIndex::recycle_slot_idx(uint32_t idx) {
    NodeSlot* slot = get_slot(idx);
    if (slot != nullptr) {
        uint32_t g = slot->gen.load(std::memory_order_relaxed);
        slot->gen.store((g == 0xFFFFFFFFu) ? 1u : (g + 1u), std::memory_order_release);
        slot->alive.store(0u, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(pool_mu_);
    free_indices_.push_back(idx);
}

void PrefixIndex::lock_two_shards_ascending(
    uint32_t s1,
    uint32_t s2,
    uint32_t& lo_out,
    uint32_t& hi_out) const noexcept {
    if (s1 <= s2) {
        lo_out = s1;
        hi_out = s2;
    } else {
        lo_out = s2;
        hi_out = s1;
    }
    shards_[lo_out].lock_write();
    if (hi_out != lo_out) {
        shards_[hi_out].lock_write();
    }
}

void PrefixIndex::unlock_two_shards(uint32_t lo, uint32_t hi) const noexcept {
    if (hi != lo) {
        shards_[hi].unlock_write();
    }
    shards_[lo].unlock_write();
}

bool PrefixIndex::digest_matches_slot(const NodeSlot& slot, const Digest256& hash) noexcept {
    for (size_t i = 0; i < 4u; ++i) {
        uint64_t expected = load_u64_le_bytes(hash.data() + i * 8u);
        if (slot.hash_w[i].load(std::memory_order_relaxed) != expected) {
            return false;
        }
    }
    return true;
}

Digest256 PrefixIndex::read_slot_digest(const NodeSlot& slot) noexcept {
    Digest256 d{};
    for (size_t i = 0; i < 4u; ++i) {
        uint64_t w = slot.hash_w[i].load(std::memory_order_relaxed);
        std::memcpy(d.data() + i * 8u, &w, sizeof(w));
    }
    return d;
}

uint64_t PrefixIndex::shard_find_locked(uint32_t s, const Digest256& hash) const noexcept {
    const BucketTable* tbl = shards_[s].table.load(std::memory_order_relaxed);
    if (tbl == nullptr || tbl->capacity == 0u) {
        return kInvalidNodeHandle;
    }
    const uint64_t probe0 = hash_u64_from_digest(hash) >> 6;
    for (size_t step = 0; step < tbl->capacity; ++step) {
        const size_t pos = (static_cast<size_t>(probe0) + step) & tbl->mask;
        const uint64_t h = tbl->slots[pos].load(std::memory_order_relaxed);
        if (h == kInvalidNodeHandle) {
            return kInvalidNodeHandle;
        }
        if (h == kTombstoneHandle) {
            continue;
        }
        const NodeSlot* slot = get_slot(handle_idx(h));
        if (slot != nullptr &&
            slot->alive.load(std::memory_order_relaxed) != 0u &&
            slot->gen.load(std::memory_order_relaxed) == handle_gen(h) &&
            digest_matches_slot(*slot, hash)) {
            return h;
        }
    }
    return kInvalidNodeHandle;
}

void PrefixIndex::shard_rehash_locked(uint32_t s, size_t new_cap) {
    BucketTable* old_tbl = shards_[s].table.load(std::memory_order_relaxed);
    auto* new_tbl = new BucketTable();
    new_tbl->capacity = new_cap;
    new_tbl->mask = new_cap - 1u;
    new_tbl->slots = std::make_unique<std::atomic<uint64_t>[]>(new_cap);
    for (size_t i = 0; i < new_cap; ++i) {
        new_tbl->slots[i].store(kInvalidNodeHandle, std::memory_order_relaxed);
    }
    size_t reinserted = 0u;
    if (old_tbl != nullptr) {
        for (size_t i = 0; i < old_tbl->capacity; ++i) {
            const uint64_t h = old_tbl->slots[i].load(std::memory_order_relaxed);
            if (h == kInvalidNodeHandle || h == kTombstoneHandle) {
                continue;
            }
            const NodeSlot* slot = get_slot(handle_idx(h));
            if (slot == nullptr || slot->alive.load(std::memory_order_relaxed) == 0u) {
                continue;
            }
            const Digest256 d = read_slot_digest(*slot);
            const uint64_t probe0 = hash_u64_from_digest(d) >> 6;
            for (size_t step = 0; step < new_cap; ++step) {
                const size_t pos = (static_cast<size_t>(probe0) + step) & new_tbl->mask;
                if (new_tbl->slots[pos].load(std::memory_order_relaxed) == kInvalidNodeHandle) {
                    new_tbl->slots[pos].store(h, std::memory_order_relaxed);
                    ++reinserted;
                    break;
                }
            }
        }
    }
    shards_[s].live_count = reinserted;
    shards_[s].tombstone_count = 0u;
    shards_[s].table.store(new_tbl, std::memory_order_release);
    if (old_tbl != nullptr) {
        hp_domain_.retire(old_tbl, &PrefixIndex::delete_bucket_table);
    }
}

void PrefixIndex::shard_insert_locked(uint32_t s, const Digest256& hash, uint64_t handle) {
    BucketTable* tbl = shards_[s].table.load(std::memory_order_relaxed);
    if ((shards_[s].live_count + shards_[s].tombstone_count + 1u) * 10u >= tbl->capacity * 7u) {
        const size_t next_cap = (shards_[s].live_count * 2u >= tbl->capacity)
                                    ? (tbl->capacity * 2u)
                                    : tbl->capacity;
        shard_rehash_locked(s, next_cap);
        tbl = shards_[s].table.load(std::memory_order_relaxed);
    }
    const uint64_t probe0 = hash_u64_from_digest(hash) >> 6;
    size_t first_tomb = tbl->capacity;
    for (size_t step = 0; step < tbl->capacity; ++step) {
        const size_t pos = (static_cast<size_t>(probe0) + step) & tbl->mask;
        const uint64_t cur = tbl->slots[pos].load(std::memory_order_relaxed);
        if (cur == kInvalidNodeHandle) {
            const size_t dst = (first_tomb < tbl->capacity) ? first_tomb : pos;
            if (first_tomb < tbl->capacity) {
                shards_[s].tombstone_count--;
            }
            tbl->slots[dst].store(handle, std::memory_order_relaxed);
            shards_[s].live_count++;
            return;
        }
        if (cur == kTombstoneHandle && first_tomb == tbl->capacity) {
            first_tomb = pos;
        }
    }
}

bool PrefixIndex::shard_erase_locked(uint32_t s, const Digest256& hash, uint64_t handle) noexcept {
    BucketTable* tbl = shards_[s].table.load(std::memory_order_relaxed);
    if (tbl == nullptr || tbl->capacity == 0u) {
        return false;
    }
    const uint64_t probe0 = hash_u64_from_digest(hash) >> 6;
    for (size_t step = 0; step < tbl->capacity; ++step) {
        const size_t pos = (static_cast<size_t>(probe0) + step) & tbl->mask;
        const uint64_t cur = tbl->slots[pos].load(std::memory_order_relaxed);
        if (cur == kInvalidNodeHandle) {
            return false;
        }
        if (cur == handle) {
            tbl->slots[pos].store(kTombstoneHandle, std::memory_order_relaxed);
            if (shards_[s].live_count > 0u) {
                shards_[s].live_count--;
            }
            shards_[s].tombstone_count++;
            return true;
        }
    }
    return false;
}

void PrefixIndex::evict_list_update_locked(uint32_t idx, bool eligible) noexcept {
    NodeSlot* slot = get_slot(idx);
    if (slot == nullptr) {
        return;
    }
    if (eligible && !slot->in_evict_list) {
        slot->evict_prev = evict_tail_;
        slot->evict_next = UINT32_MAX;
        if (evict_tail_ != UINT32_MAX) {
            NodeSlot* tail = get_slot(evict_tail_);
            if (tail != nullptr) {
                tail->evict_next = idx;
            }
        } else {
            evict_head_ = idx;
        }
        evict_tail_ = idx;
        slot->in_evict_list = true;
        evict_count_++;
    } else if (!eligible && slot->in_evict_list) {
        if (slot->evict_prev != UINT32_MAX) {
            NodeSlot* prev = get_slot(slot->evict_prev);
            if (prev != nullptr) {
                prev->evict_next = slot->evict_next;
            }
        } else if (evict_head_ == idx) {
            evict_head_ = slot->evict_next;
        }
        if (slot->evict_next != UINT32_MAX) {
            NodeSlot* next = get_slot(slot->evict_next);
            if (next != nullptr) {
                next->evict_prev = slot->evict_prev;
            }
        } else if (evict_tail_ == idx) {
            evict_tail_ = slot->evict_prev;
        }
        slot->evict_prev = UINT32_MAX;
        slot->evict_next = UINT32_MAX;
        slot->in_evict_list = false;
        if (evict_count_ > 0u) {
            evict_count_--;
        }
    }
}

void PrefixIndex::evict_list_sync(uint32_t idx) noexcept {
    std::lock_guard<std::mutex> lk(evict_mu_);
    const NodeSlot* slot = get_slot(idx);
    if (slot == nullptr) {
        return;
    }
    const bool eligible =
        (slot->alive.load(std::memory_order_acquire) != 0u) &&
        (slot->child_count.load(std::memory_order_acquire) == 0u) &&
        (slot->ref_count.load(std::memory_order_acquire) == 0u) &&
        ((slot->flags.load(std::memory_order_acquire) & kNodeFlagPinned) == 0u);
    evict_list_update_locked(idx, eligible);
}

PrefixLookupResult PrefixIndex::lookup(const Digest256& hash) const noexcept {
    lookups_.fetch_add(1ULL, std::memory_order_relaxed);
    const uint32_t s = shard_for_hash(hash);
    const Shard& shard = shards_[s];
    const uint64_t probe0 = hash_u64_from_digest(hash) >> 6;

    bool hp_cached = false;
    const int hp_slot = hp_domain_.acquire_or_get_tls_slot(hp_cached);
    PrefixLookupResult out{};

    for (;;) {
        const uint64_t s0 = shard.seq.load(std::memory_order_acquire);
        if ((s0 & 1ULL) != 0ULL) {
            continue;
        }

        BucketTable* tbl = nullptr;
        if (hp_slot >= 0) {
            for (;;) {
                tbl = shard.table.load(std::memory_order_acquire);
                hp_domain_.protect(hp_slot, tbl);
                if (tbl == shard.table.load(std::memory_order_seq_cst)) {
                    break;
                }
            }
        } else {
            // Saturated HP slots: fall back to writer lock for safe table lifetime.
            shard.lock_write();
            tbl = shard.table.load(std::memory_order_relaxed);
            uint64_t found_h = shard_find_locked(s, hash);
            if (found_h != kInvalidNodeHandle) {
                const NodeSlot* slot = get_slot(handle_idx(found_h));
                if (slot != nullptr) {
                    out.found = true;
                    out.handle = found_h;
                    out.parent_handle = slot->parent_handle.load(std::memory_order_relaxed);
                    out.block_id = slot->block_id.load(std::memory_order_relaxed);
                    out.token_count = slot->token_count.load(std::memory_order_relaxed);
                    out.prefix_len = slot->prefix_len.load(std::memory_order_relaxed);
                    out.ref_count = slot->ref_count.load(std::memory_order_relaxed);
                    out.child_count = slot->child_count.load(std::memory_order_relaxed);
                    out.gen = slot->gen.load(std::memory_order_relaxed);
                    out.flags = slot->flags.load(std::memory_order_relaxed);
                }
            }
            shard.unlock_write();
            if (!hp_cached && hp_slot >= 0) {
        hp_domain_.release_thread_slot(hp_slot);
    }
    if (out.found) {
                hits_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            return out;
        }

        PrefixLookupResult cand{};
        if (tbl != nullptr && tbl->capacity > 0u) {
            for (size_t step = 0; step < tbl->capacity; ++step) {
                const size_t pos = (static_cast<size_t>(probe0) + step) & tbl->mask;
                const uint64_t h = tbl->slots[pos].load(std::memory_order_relaxed);
                if (h == kInvalidNodeHandle) {
                    break;
                }
                if (h == kTombstoneHandle) {
                    continue;
                }
                const NodeSlot* slot = get_slot(handle_idx(h));
                if (slot == nullptr) {
                    continue;
                }
                const uint8_t alive = slot->alive.load(std::memory_order_relaxed);
                const uint32_t gen = slot->gen.load(std::memory_order_relaxed);
                if (alive != 0u && gen == handle_gen(h) && digest_matches_slot(*slot, hash)) {
                    cand.found = true;
                    cand.handle = h;
                    cand.parent_handle = slot->parent_handle.load(std::memory_order_relaxed);
                    cand.block_id = slot->block_id.load(std::memory_order_relaxed);
                    cand.token_count = slot->token_count.load(std::memory_order_relaxed);
                    cand.prefix_len = slot->prefix_len.load(std::memory_order_relaxed);
                    cand.ref_count = slot->ref_count.load(std::memory_order_relaxed);
                    cand.child_count = slot->child_count.load(std::memory_order_relaxed);
                    cand.gen = gen;
                    cand.flags = slot->flags.load(std::memory_order_relaxed);
                    break;
                }
            }
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = shard.seq.load(std::memory_order_relaxed);
        hp_domain_.clear(hp_slot);
        if (s0 == s1) {
            out = cand;
            break;
        }
    }

    if (!hp_cached && hp_slot >= 0) {
        hp_domain_.release_thread_slot(hp_slot);
    }
    if (out.found) {
        NodeSlot* slot = get_slot(handle_idx(out.handle));
        if (slot != nullptr && slot->gen.load(std::memory_order_acquire) == out.gen) {
            slot->hit_count.fetch_add(1ULL, std::memory_order_relaxed);
        }
        hits_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return out;
}

uint64_t PrefixIndex::insert(
    const Digest256& hash,
    uint64_t parent_handle,
    uint32_t block_id,
    uint32_t token_count,
    uint32_t prefix_len,
    uint64_t byte_size,
    uint8_t flags,
    uint64_t now_ns) {
    const uint32_t s = shard_for_hash(hash);
    uint32_t ps = s;
    bool has_parent = (parent_handle != kInvalidNodeHandle);
    if (has_parent) {
        const NodeSlot* pslot = get_slot(handle_idx(parent_handle));
        if (pslot != nullptr) {
            ps = pslot->shard_id.load(std::memory_order_acquire);
        } else {
            has_parent = false;
        }
    }

    uint32_t lo = 0u, hi = 0u;
    lock_two_shards_ascending(s, ps, lo, hi);

    uint64_t result_handle = shard_find_locked(s, hash);
    uint32_t sync_parent_idx = UINT32_MAX;
    uint32_t sync_child_idx = UINT32_MAX;

    if (result_handle != kInvalidNodeHandle) {
        const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
        shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        NodeSlot* slot = get_slot(handle_idx(result_handle));
        if (slot != nullptr) {
            slot->block_id.store(block_id, std::memory_order_relaxed);
            slot->token_count.store(token_count, std::memory_order_relaxed);
            slot->prefix_len.store(prefix_len, std::memory_order_relaxed);
            slot->byte_size.store(std::max<uint64_t>(1ULL, byte_size), std::memory_order_relaxed);
            // FIXABLE-05: preserve kNodeFlagPinned across metadata updates.
            const uint8_t prev_flags = slot->flags.load(std::memory_order_relaxed);
            slot->flags.store(
                static_cast<uint8_t>(flags | (prev_flags & kNodeFlagPinned)),
                std::memory_order_relaxed);
            if (now_ns > 0ULL) {
                slot->last_access_ns.store(now_ns, std::memory_order_relaxed);
            }
            sync_child_idx = handle_idx(result_handle);
        }
        shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);
    } else {
        const uint32_t idx = alloc_slot_idx();
        NodeSlot* slot = get_slot(idx);
        const uint32_t gen = slot->gen.load(std::memory_order_relaxed);
        result_handle = pack_handle(idx, gen);

        uint64_t valid_parent = kInvalidNodeHandle;
        if (has_parent) {
            NodeSlot* pslot = get_slot(handle_idx(parent_handle));
            if (pslot != nullptr &&
                pslot->alive.load(std::memory_order_relaxed) != 0u &&
                pslot->gen.load(std::memory_order_relaxed) == handle_gen(parent_handle)) {
                valid_parent = parent_handle;
            }
        }

        const uint64_t cur_seq_s = shards_[s].seq.load(std::memory_order_relaxed);
        shards_[s].seq.store(cur_seq_s + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        for (size_t i = 0; i < 4u; ++i) {
            slot->hash_w[i].store(load_u64_le_bytes(hash.data() + i * 8u), std::memory_order_relaxed);
        }
        slot->parent_handle.store(valid_parent, std::memory_order_relaxed);
        slot->block_id.store(block_id, std::memory_order_relaxed);
        slot->token_count.store(token_count, std::memory_order_relaxed);
        slot->prefix_len.store(prefix_len, std::memory_order_relaxed);
        slot->ref_count.store(0u, std::memory_order_relaxed);
        slot->child_count.store(0u, std::memory_order_relaxed);
        slot->byte_size.store(std::max<uint64_t>(1ULL, byte_size), std::memory_order_relaxed);
        slot->hit_count.store(0ULL, std::memory_order_relaxed);
        slot->last_access_ns.store(now_ns, std::memory_order_relaxed);
        slot->shard_id.store(s, std::memory_order_relaxed);
        slot->flags.store(flags, std::memory_order_relaxed);
        slot->alive.store(1u, std::memory_order_relaxed);

        shard_insert_locked(s, hash, result_handle);
        shards_[s].seq.store(cur_seq_s + 2ULL, std::memory_order_release);

        if (valid_parent != kInvalidNodeHandle) {
            NodeSlot* pslot = get_slot(handle_idx(valid_parent));
            if (pslot != nullptr) {
                pslot->child_count.fetch_add(1u, std::memory_order_release);
                sync_parent_idx = handle_idx(valid_parent);
            }
        }
        sync_child_idx = idx;
        live_nodes_.fetch_add(1u, std::memory_order_relaxed);
        inserts_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    unlock_two_shards(lo, hi);

    if (sync_parent_idx != UINT32_MAX) {
        evict_list_sync(sync_parent_idx);
    }
    if (sync_child_idx != UINT32_MAX) {
        evict_list_sync(sync_child_idx);
    }
    return result_handle;
}

bool PrefixIndex::touch(const Digest256& hash, uint64_t now_ns) noexcept {
    const uint32_t s = shard_for_hash(hash);
    shards_[s].lock_write();
    const uint64_t h = shard_find_locked(s, hash);
    bool ok = false;
    if (h != kInvalidNodeHandle) {
        NodeSlot* slot = get_slot(handle_idx(h));
        if (slot != nullptr) {
            slot->hit_count.fetch_add(1ULL, std::memory_order_relaxed);
            if (now_ns > 0ULL) {
                slot->last_access_ns.store(now_ns, std::memory_order_release);
            }
            ok = true;
        }
    }
    shards_[s].unlock_write();
    return ok;
}

bool PrefixIndex::set_ref_count(const Digest256& hash, uint32_t ref_count) noexcept {
    const uint32_t s = shard_for_hash(hash);
    shards_[s].lock_write();
    const uint64_t h = shard_find_locked(s, hash);
    uint32_t idx = UINT32_MAX;
    if (h != kInvalidNodeHandle) {
        NodeSlot* slot = get_slot(handle_idx(h));
        if (slot != nullptr) {
            const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
            shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            slot->ref_count.store(ref_count, std::memory_order_relaxed);
            shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);
            idx = handle_idx(h);
        }
    }
    shards_[s].unlock_write();
    if (idx != UINT32_MAX) {
        evict_list_sync(idx);
        return true;
    }
    return false;
}

bool PrefixIndex::set_pinned(const Digest256& hash, bool pinned) noexcept {
    const uint32_t s = shard_for_hash(hash);
    shards_[s].lock_write();
    const uint64_t h = shard_find_locked(s, hash);
    uint32_t idx = UINT32_MAX;
    if (h != kInvalidNodeHandle) {
        NodeSlot* slot = get_slot(handle_idx(h));
        if (slot != nullptr) {
            const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
            shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            uint8_t f = slot->flags.load(std::memory_order_relaxed);
            f = pinned ? static_cast<uint8_t>(f | kNodeFlagPinned)
                       : static_cast<uint8_t>(f & ~kNodeFlagPinned);
            slot->flags.store(f, std::memory_order_relaxed);
            shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);
            idx = handle_idx(h);
        }
    }
    shards_[s].unlock_write();
    if (idx != UINT32_MAX) {
        evict_list_sync(idx);
        return true;
    }
    return false;
}

bool PrefixIndex::remove_leaf(const Digest256& hash) {
    const uint32_t s = shard_for_hash(hash);
    for (;;) {
        uint32_t ps = s;
        {
            shards_[s].lock_write();
            uint64_t h = shard_find_locked(s, hash);
            if (h == kInvalidNodeHandle) {
                shards_[s].unlock_write();
                return false;
            }
            const NodeSlot* slot = get_slot(handle_idx(h));
            if (slot == nullptr ||
                slot->child_count.load(std::memory_order_acquire) > 0u ||
                slot->ref_count.load(std::memory_order_acquire) > 0u ||
                (slot->flags.load(std::memory_order_acquire) & kNodeFlagPinned) != 0u) {
                shards_[s].unlock_write();
                return false;
            }
            uint64_t ph = slot->parent_handle.load(std::memory_order_acquire);
            if (ph != kInvalidNodeHandle) {
                const NodeSlot* pslot = get_slot(handle_idx(ph));
                if (pslot != nullptr) {
                    ps = pslot->shard_id.load(std::memory_order_acquire);
                }
            }
            shards_[s].unlock_write();
        }

        uint32_t lo = 0u, hi = 0u;
        lock_two_shards_ascending(s, ps, lo, hi);

        uint64_t h = shard_find_locked(s, hash);
        if (h == kInvalidNodeHandle) {
            unlock_two_shards(lo, hi);
            return false;
        }
        const uint32_t idx = handle_idx(h);
        NodeSlot* slot = get_slot(idx);
        if (slot == nullptr ||
            slot->child_count.load(std::memory_order_acquire) > 0u ||
            slot->ref_count.load(std::memory_order_acquire) > 0u ||
            (slot->flags.load(std::memory_order_acquire) & kNodeFlagPinned) != 0u) {
            unlock_two_shards(lo, hi);
            return false;
        }

        uint64_t ph = slot->parent_handle.load(std::memory_order_acquire);
        uint32_t ps_now = s;
        if (ph != kInvalidNodeHandle) {
            const NodeSlot* pslot = get_slot(handle_idx(ph));
            if (pslot != nullptr) {
                ps_now = pslot->shard_id.load(std::memory_order_acquire);
            }
        }
        if (ps_now != ps) {
            unlock_two_shards(lo, hi);
            continue;
        }

        uint32_t sync_parent_idx = UINT32_MAX;
        {
            std::lock_guard<std::mutex> elk(evict_mu_);
            evict_list_update_locked(idx, false);
        }

        const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
        shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        (void)shard_erase_locked(s, hash, h);
        recycle_slot_idx(idx);
        shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);

        if (ph != kInvalidNodeHandle) {
            NodeSlot* pslot = get_slot(handle_idx(ph));
            if (pslot != nullptr &&
                pslot->alive.load(std::memory_order_relaxed) != 0u &&
                pslot->gen.load(std::memory_order_relaxed) == handle_gen(ph)) {
                uint32_t prev_cc = pslot->child_count.load(std::memory_order_acquire);
                while (prev_cc > 0u &&
                       !pslot->child_count.compare_exchange_weak(
                           prev_cc, prev_cc - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
                sync_parent_idx = handle_idx(ph);
            }
        }
        live_nodes_.fetch_sub(1u, std::memory_order_relaxed);
        evictions_.fetch_add(1ULL, std::memory_order_relaxed);

        unlock_two_shards(lo, hi);
        if (sync_parent_idx != UINT32_MAX) {
            evict_list_sync(sync_parent_idx);
        }
        return true;
    }
}

bool PrefixIndex::remove_force(const Digest256& hash) {
    const uint32_t s = shard_for_hash(hash);
    for (;;) {
        uint32_t ps = s;
        {
            shards_[s].lock_write();
            uint64_t h = shard_find_locked(s, hash);
            if (h == kInvalidNodeHandle) {
                shards_[s].unlock_write();
                return false;
            }
            const NodeSlot* slot = get_slot(handle_idx(h));
            if (slot != nullptr) {
                uint64_t ph = slot->parent_handle.load(std::memory_order_acquire);
                if (ph != kInvalidNodeHandle) {
                    const NodeSlot* pslot = get_slot(handle_idx(ph));
                    if (pslot != nullptr) {
                        ps = pslot->shard_id.load(std::memory_order_acquire);
                    }
                }
            }
            shards_[s].unlock_write();
        }

        uint32_t lo = 0u, hi = 0u;
        lock_two_shards_ascending(s, ps, lo, hi);

        uint64_t h = shard_find_locked(s, hash);
        if (h == kInvalidNodeHandle) {
            unlock_two_shards(lo, hi);
            return false;
        }
        const uint32_t idx = handle_idx(h);
        NodeSlot* slot = get_slot(idx);
        uint64_t ph = (slot != nullptr) ? slot->parent_handle.load(std::memory_order_acquire) : kInvalidNodeHandle;
        uint32_t ps_now = s;
        if (ph != kInvalidNodeHandle) {
            const NodeSlot* pslot = get_slot(handle_idx(ph));
            if (pslot != nullptr) {
                ps_now = pslot->shard_id.load(std::memory_order_acquire);
            }
        }
        if (ps_now != ps) {
            unlock_two_shards(lo, hi);
            continue;
        }

        uint32_t sync_parent_idx = UINT32_MAX;
        {
            std::lock_guard<std::mutex> elk(evict_mu_);
            evict_list_update_locked(idx, false);
        }
        const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
        shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        (void)shard_erase_locked(s, hash, h);
        recycle_slot_idx(idx);
        shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);

        if (ph != kInvalidNodeHandle) {
            NodeSlot* pslot = get_slot(handle_idx(ph));
            if (pslot != nullptr &&
                pslot->alive.load(std::memory_order_relaxed) != 0u &&
                pslot->gen.load(std::memory_order_relaxed) == handle_gen(ph)) {
                uint32_t prev_cc = pslot->child_count.load(std::memory_order_acquire);
                while (prev_cc > 0u &&
                       !pslot->child_count.compare_exchange_weak(
                           prev_cc, prev_cc - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
                sync_parent_idx = handle_idx(ph);
            }
        }
        live_nodes_.fetch_sub(1u, std::memory_order_relaxed);
        evictions_.fetch_add(1ULL, std::memory_order_relaxed);
        unlock_two_shards(lo, hi);
        if (sync_parent_idx != UINT32_MAX) {
            evict_list_sync(sync_parent_idx);
        }
        return true;
    }
}

std::optional<Digest256> PrefixIndex::pop_leaf_eviction_candidate() {
    constexpr size_t kWindow = 8u;
    for (int attempt = 0; attempt < 8; ++attempt) {
        Digest256 victim_hash{};
        bool found = false;
        {
            std::lock_guard<std::mutex> elk(evict_mu_);
            uint32_t cur = evict_head_;
            uint32_t best_idx = UINT32_MAX;
            double best_score = std::numeric_limits<double>::infinity();
            uint64_t best_ts = std::numeric_limits<uint64_t>::max();
            size_t seen = 0u;
            while (cur != UINT32_MAX && seen < kWindow) {
                const NodeSlot* slot = get_slot(cur);
                if (slot == nullptr) {
                    break;
                }
                const double hits = static_cast<double>(slot->hit_count.load(std::memory_order_relaxed) + 1ULL);
                const double pref = static_cast<double>(std::max<uint32_t>(1u, slot->prefix_len.load(std::memory_order_relaxed)));
                const double sz = static_cast<double>(std::max<uint64_t>(1ULL, slot->byte_size.load(std::memory_order_relaxed)));
                const double score = (hits * pref) / sz;
                const uint64_t ts = slot->last_access_ns.load(std::memory_order_relaxed);
                if (score < best_score || (score == best_score && ts < best_ts)) {
                    best_score = score;
                    best_ts = ts;
                    best_idx = cur;
                }
                cur = slot->evict_next;
                ++seen;
            }
            if (best_idx != UINT32_MAX) {
                const NodeSlot* slot = get_slot(best_idx);
                if (slot != nullptr && slot->alive.load(std::memory_order_acquire) != 0u) {
                    victim_hash = read_slot_digest(*slot);
                    found = true;
                }
            }
        }
        if (!found) {
            return std::nullopt;
        }
        if (remove_leaf(victim_hash)) {
            return victim_hash;
        }
    }
    return std::nullopt;
}

void PrefixIndex::clear() {
    // Lock all 64 shards strictly in ascending order 0..63.
    for (uint32_t s = 0; s < kPrefixShards; ++s) {
        shards_[s].lock_write();
    }
    {
        std::lock_guard<std::mutex> elk(evict_mu_);
        uint32_t cur = evict_head_;
        while (cur != UINT32_MAX) {
            NodeSlot* slot = get_slot(cur);
            if (slot == nullptr) {
                break;
            }
            uint32_t nxt = slot->evict_next;
            slot->evict_prev = UINT32_MAX;
            slot->evict_next = UINT32_MAX;
            slot->in_evict_list = false;
            cur = nxt;
        }
        evict_head_ = UINT32_MAX;
        evict_tail_ = UINT32_MAX;
        evict_count_ = 0u;
    }
    for (uint32_t s = 0; s < kPrefixShards; ++s) {
        const uint64_t cur_seq = shards_[s].seq.load(std::memory_order_relaxed);
        shards_[s].seq.store(cur_seq + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        BucketTable* tbl = shards_[s].table.load(std::memory_order_relaxed);
        if (tbl != nullptr) {
            for (size_t i = 0; i < tbl->capacity; ++i) {
                const uint64_t h = tbl->slots[i].load(std::memory_order_relaxed);
                if (h != kInvalidNodeHandle && h != kTombstoneHandle) {
                    recycle_slot_idx(handle_idx(h));
                }
                tbl->slots[i].store(kInvalidNodeHandle, std::memory_order_relaxed);
            }
        }
        shards_[s].live_count = 0u;
        shards_[s].tombstone_count = 0u;
        shards_[s].seq.store(cur_seq + 2ULL, std::memory_order_release);
    }
    live_nodes_.store(0u, std::memory_order_relaxed);
    for (int s = static_cast<int>(kPrefixShards) - 1; s >= 0; --s) {
        shards_[static_cast<size_t>(s)].unlock_write();
    }
}

PrefixIndexStats PrefixIndex::stats() const noexcept {
    PrefixIndexStats st{};
    st.live_nodes = live_nodes_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> elk(evict_mu_);
        st.leaf_evictable_count = evict_count_;
    }
    st.pool_allocated_slots = allocated_slots_.load(std::memory_order_relaxed);
    st.lookups = lookups_.load(std::memory_order_relaxed);
    st.hits = hits_.load(std::memory_order_relaxed);
    st.inserts = inserts_.load(std::memory_order_relaxed);
    st.evictions = evictions_.load(std::memory_order_relaxed);
    st.hp_reclaimed_tables = hp_domain_.reclaimed_total();
    st.hp_pending_tables = hp_domain_.retired_pending();
    return st;
}

// ============================================================================
// Unified Hierarchical Pin Accountant
// ============================================================================

SlabCapacitySpec compute_slab_capacity_spec(uint32_t slabs) {
    SlabCapacitySpec spec{};
    spec.slabs = slabs;
    spec.total_pages = slabs * kPagesPerSlab;
    spec.total_gib = static_cast<double>(spec.total_pages) * static_cast<double>(kPairedPageBytes) /
                     static_cast<double>(1024ULL * 1024ULL * 1024ULL);
    spec.wm90_pages = static_cast<uint32_t>((uint64_t(spec.total_pages) * 90ULL) / 100ULL);
    spec.wm90_max_1m = spec.wm90_pages / kOneMillionPairedPages;
    spec.unified85_pages = static_cast<uint32_t>((uint64_t(spec.total_pages) * kUnifiedPinWatermarkPct) / 100ULL);
    spec.unified85_max_1m = spec.unified85_pages / kOneMillionPairedPages;
    spec.post_frozen_pages = (spec.unified85_pages > kFrozenCommittingPages)
                                 ? (spec.unified85_pages - kFrozenCommittingPages)
                                 : 0u;
    spec.post_frozen_max_1m = spec.post_frozen_pages / kOneMillionPairedPages;

    // Minimum COW sharing required for 32 x 1M requests including 32 * 40 = 1,280 decode lease pages.
    constexpr uint32_t kDisjoint32x1m = 32u * kOneMillionPairedPages;
    constexpr uint32_t kLeases32 = 32u * kDecodeLease2048Pages;
    if (spec.post_frozen_pages >= kDisjoint32x1m + kLeases32) {
        spec.min_cow_pct_for_32x1m = 0.0;
    } else {
        const double max_prompt_pg = static_cast<double>(
            (spec.post_frozen_pages > kLeases32) ? (spec.post_frozen_pages - kLeases32) : 0u);
        spec.min_cow_pct_for_32x1m =
            std::max(0.0, 100.0 * (1.0 - max_prompt_pg / static_cast<double>(kDisjoint32x1m)));
    }
    return spec;
}

UnifiedPinAccountant::UnifiedPinAccountant(
    uint32_t max_slabs,
    uint32_t staging_quota_pages,
    uint32_t max_prefetch_head_reqs,
    uint32_t max_head_skips,
    uint64_t reserve_after_ns,
    uint64_t max_defer_ns)
    : max_slabs_(std::max<uint32_t>(1u, max_slabs)),
      staging_quota_pages_(staging_quota_pages),
      max_prefetch_head_reqs_(std::clamp<uint32_t>(max_prefetch_head_reqs, 1u, 2u)),
      max_head_skips_(max_head_skips),
      reserve_after_ns_(reserve_after_ns),
      max_defer_ns_(max_defer_ns) {
    recompute_quotas_locked();
}

void UnifiedPinAccountant::recompute_quotas_locked() {
    total_pages_ = max_slabs_ * kPagesPerSlab;
    unified_cap_pages_ = static_cast<uint32_t>((uint64_t(total_pages_) * kUnifiedPinWatermarkPct) / 100ULL);
    if (staging_quota_pages_ >= unified_cap_pages_) {
        resident_quota_pages_ = 0u;
    } else {
        resident_quota_pages_ = unified_cap_pages_ - staging_quota_pages_;
    }
}

void UnifiedPinAccountant::set_max_slabs(uint32_t max_slabs) {
    std::lock_guard<std::mutex> lk(mu_);
    max_slabs_ = std::max<uint32_t>(1u, max_slabs);
    recompute_quotas_locked();
}

bool UnifiedPinAccountant::reserve_staging(uint32_t pages) {
    std::lock_guard<std::mutex> lk(mu_);
    if (staging_used_pages_ > staging_quota_pages_ ||
        pages > staging_quota_pages_ - staging_used_pages_) {
        return false;
    }
    if (staging_used_pages_ + resident_used_pages_ + pages > unified_cap_pages_) {
        return false;
    }
    staging_used_pages_ += pages;
    return true;
}

void UnifiedPinAccountant::release_staging(uint32_t pages) {
    std::lock_guard<std::mutex> lk(mu_);
    staging_used_pages_ = (staging_used_pages_ >= pages) ? (staging_used_pages_ - pages) : 0u;
}

bool UnifiedPinAccountant::reserve_resident(uint32_t pages) {
    std::lock_guard<std::mutex> lk(mu_);
    if (resident_used_pages_ > resident_quota_pages_ ||
        pages > resident_quota_pages_ - resident_used_pages_) {
        return false;
    }
    if (staging_used_pages_ + resident_used_pages_ + pages > unified_cap_pages_) {
        return false;
    }
    resident_used_pages_ += pages;
    return true;
}

void UnifiedPinAccountant::release_resident(uint32_t pages) {
    std::lock_guard<std::mutex> lk(mu_);
    resident_used_pages_ = (resident_used_pages_ >= pages) ? (resident_used_pages_ - pages) : 0u;
}

bool UnifiedPinAccountant::whole_request_fits(uint32_t request_pages) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (request_pages > resident_quota_pages_) {
        return false;
    }
    const uint32_t avail = resident_quota_pages_ - resident_used_pages_;
    return request_pages <= avail;
}

bool UnifiedPinAccountant::allow_wait_prefetch(uint32_t wait_index, uint32_t request_pages) const {
    if (wait_index >= max_prefetch_head_reqs_) {
        return false;
    }
    return whole_request_fits(request_pages);
}

HeadAdmissionDecision UnifiedPinAccountant::evaluate_head(
    uint64_t head_req_id,
    uint32_t head_need_pages,
    uint64_t wait_elapsed_ns,
    bool has_preemptible_victim) {
    std::lock_guard<std::mutex> lk(mu_);
    HeadAdmissionDecision dec{};
    if (head_req_id != head_req_id_) {
        head_req_id_ = head_req_id;
        head_need_pages_cached_ = head_need_pages;
        head_skip_count_ = 0u;
        head_deficit_reserved_pages_ = 0u;
        head_reservation_active_ = false;
    } else {
        head_need_pages_cached_ = head_need_pages;
    }

    const uint32_t avail = (resident_quota_pages_ > resident_used_pages_)
                               ? (resident_quota_pages_ - resident_used_pages_)
                               : 0u;
    if (head_need_pages <= avail) {
        dec.allow_admit = true;
        dec.reason = "whole_request_fits";
        head_deficit_reserved_pages_ = 0u;
        head_skip_count_ = 0u;
        head_reservation_active_ = false;
        return dec;
    }

    // Exceeds even the entire resident quota -> preempt or shed after T_max_defer_ms.
    if (head_need_pages > resident_quota_pages_) {
        if (wait_elapsed_ns >= max_defer_ns_) {
            if (has_preemptible_victim) {
                dec.should_preempt_victim = true;
                dec.reason = "head_exceeds_quota_preempt";
            } else {
                dec.shed_head = true;
                dec.reason = "head_exceeds_quota_shed";
            }
        } else {
            dec.reason = "head_exceeds_quota_defer";
        }
        return dec;
    }

    const uint32_t cur_deficit = head_need_pages - avail;
    if (head_skip_count_ >= max_head_skips_ || wait_elapsed_ns >= reserve_after_ns_) {
        if (!head_reservation_active_) {
            head_reservation_active_ = true;
            head_deficit_reserved_pages_ = cur_deficit;
        } else {
            // Monotonic deficit reservation: never grow the deficit while active.
            head_deficit_reserved_pages_ = std::min(head_deficit_reserved_pages_, cur_deficit);
        }
    }
    dec.deficit_pages = head_deficit_reserved_pages_;

    if (wait_elapsed_ns >= max_defer_ns_) {
        if (has_preemptible_victim) {
            dec.should_preempt_victim = true;
            dec.reason = "head_max_defer_preempt";
        } else {
            dec.shed_head = true;
            dec.reason = "head_max_defer_no_victim_shed";
        }
    } else {
        dec.reason = head_reservation_active_ ? "head_deficit_reserved" : "head_waiting";
    }
    return dec;
}

bool UnifiedPinAccountant::allow_backfill(uint32_t backfill_need_pages) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t avail = (resident_quota_pages_ > resident_used_pages_)
                               ? (resident_quota_pages_ - resident_used_pages_)
                               : 0u;
    if (head_reservation_active_) {
        // Reserve r_head's full needed page count so backfill can never delay
        // admission or increase r_head's deficit once reservation activates.
        if (avail < head_need_pages_cached_ ||
            backfill_need_pages > avail - head_need_pages_cached_) {
            return false;
        }
        head_skip_count_++;
        return true;
    }
    if (head_skip_count_ >= max_head_skips_) {
        return false;
    }
    if (backfill_need_pages <= avail) {
        head_skip_count_++;
        return true;
    }
    return false;
}

void UnifiedPinAccountant::clear_head_reservation(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (req_id == head_req_id_) {
        head_req_id_ = 0ULL;
        head_need_pages_cached_ = 0u;
        head_deficit_reserved_pages_ = 0u;
        head_skip_count_ = 0u;
        head_reservation_active_ = false;
    }
}

PinAccountantSnapshot UnifiedPinAccountant::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    PinAccountantSnapshot s{};
    s.max_slabs = max_slabs_;
    s.total_pages = total_pages_;
    s.unified_cap_pages = unified_cap_pages_;
    s.staging_quota_pages = staging_quota_pages_;
    s.resident_quota_pages = resident_quota_pages_;
    s.staging_used_pages = staging_used_pages_;
    s.resident_used_pages = resident_used_pages_;
    s.head_deficit_reserved_pages = head_deficit_reserved_pages_;
    s.head_skip_count = head_skip_count_;
    s.head_req_id = head_req_id_;
    s.head_reservation_active = head_reservation_active_;
    s.max_prefetch_head_reqs = max_prefetch_head_reqs_;
    return s;
}

} // namespace omlx::prefix_index
