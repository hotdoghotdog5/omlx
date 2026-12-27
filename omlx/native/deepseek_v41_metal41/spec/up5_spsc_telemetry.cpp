// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P6: Implementation of lock-free SPSC telemetry,
// Castagnoli CRC32C, IEEE FP32->FP16 RNE, SoA 1..3 x 1,024 B framing,
// fail-closed eligibility/tenant checks, APFS 16 KiB direct I/O shard writer,
// and QOS_CLASS_BACKGROUND E-core flusher.

#include "up5_spsc_telemetry.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#include <pthread.h>

namespace omlx::v41::up5 {

namespace {

// Pure C++20 Castagnoli CRC32C table (polynomial 0x82F63B78u, matches Python reference).
constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        tbl[i] = c;
    }
    return tbl;
}

inline constexpr std::array<uint32_t, 256> kCrc32cTable = make_crc32c_table();

bool is_valid_tenant_token(const std::string& t) noexcept {
    if (t.empty() || t.size() > 128u) {
        return false;
    }
    for (unsigned char ch : t) {
        // Forbid wildcards '*', '?', separators ',', '/', '\', whitespace, and control bytes.
        if (ch <= 0x20u || ch >= 0x7Fu ||
            ch == '*' || ch == '?' || ch == ',' || ch == '/' || ch == '\\') {
            return false;
        }
    }
    return true;
}

bool is_valid_shard_filename(const std::string& name) noexcept {
    if (name.empty() || name.size() > 192u || name[0] == '.') {
        return false;
    }
    if (name.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char ch : name) {
        if (ch <= 0x20u || ch >= 0x7Fu || ch == '/' || ch == '\\') {
            return false;
        }
    }
    return true;
}

uint64_t compute_existing_dir_bytes(const std::string& dir_path) noexcept {
    DIR* dir = ::opendir(dir_path.c_str());
    if (dir == nullptr) {
        return 0ULL;
    }
    uint64_t total = 0ULL;
    while (struct dirent* ent = ::readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) {
            continue;
        }
        struct stat st{};
        if (::fstatat(::dirfd(dir), name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) {
            if (st.st_size > 0) {
                total += static_cast<uint64_t>(st.st_size);
            }
        }
    }
    ::closedir(dir);
    return total;
}

std::string format_errno(const char* prefix, int errnum) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s: %s (errno=%d)", prefix, std::strerror(errnum), errnum);
    return std::string(buf);
}

bool write_full_fd(int fd, const uint8_t* ptr, size_t n_bytes, std::string& error_out) {
    size_t done = 0u;
    while (done < n_bytes) {
        const ssize_t rc = ::write(fd, ptr + done, n_bytes - done);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            error_out = format_errno("write() failed on direct shard", errno);
            return false;
        }
        if (rc == 0) {
            error_out = "write() returned 0 bytes on direct shard";
            return false;
        }
        done += static_cast<size_t>(rc);
    }
    return true;
}

} // namespace

// ============================================================================
// CRC32C & IEEE FP32 -> FP16 RNE
// ============================================================================

uint32_t up5_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0u) {
        return crc;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t c = crc;
    for (size_t i = 0u; i < len; ++i) {
        c = kCrc32cTable[(c ^ bytes[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

uint32_t up5_crc32c(const void* data, size_t len) noexcept {
    return ~up5_crc32c_update(0xFFFFFFFFu, data, len);
}

uint32_t up5_metrics_event_crc32c(const Up5MetricsEvent& ev) noexcept {
    // Cover [0..27] (before crc32c field at 28..31) and [32..127] (after crc32c field).
    const auto* raw = reinterpret_cast<const uint8_t*>(&ev);
    uint32_t c = 0xFFFFFFFFu;
    c = up5_crc32c_update(c, raw, offsetof(Up5MetricsEvent, crc32c));
    constexpr size_t kAfter = offsetof(Up5MetricsEvent, crc32c) + sizeof(uint32_t);
    c = up5_crc32c_update(c, raw + kAfter, sizeof(Up5MetricsEvent) - kAfter);
    return ~c;
}

uint32_t up5_replay_chunk_crc32c(const Up5ReplayChunk1K& chunk) noexcept {
    // Cover hdr[0..3] (magic), hdr[8..15] (frame_seq..schema_ver), and body[0..1007].
    const auto* raw = reinterpret_cast<const uint8_t*>(&chunk);
    uint32_t c = 0xFFFFFFFFu;
    c = up5_crc32c_update(c, raw, offsetof(Up5ReplayFrameHdr, crc32c));
    constexpr size_t kAfter = offsetof(Up5ReplayFrameHdr, crc32c) + sizeof(uint32_t);
    c = up5_crc32c_update(c, raw + kAfter, sizeof(Up5ReplayChunk1K) - kAfter);
    return ~c;
}

bool up5_verify_metrics_event_crc(const Up5MetricsEvent& ev) noexcept {
    return ev.schema_ver == kUp5TelemetrySchemaVer && ev.crc32c == up5_metrics_event_crc32c(ev);
}

bool up5_verify_replay_chunk_crc(const Up5ReplayChunk1K& chunk) noexcept {
    if (chunk.hdr.schema_ver != kUp5TelemetrySchemaVer) {
        return false;
    }
    if (chunk.hdr.magic != kUp5ReplayMagic && chunk.hdr.magic != kUp5TokenStreamMagic) {
        return false;
    }
    return chunk.hdr.crc32c == up5_replay_chunk_crc32c(chunk);
}

uint16_t up5_f32_to_f16_rne(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN (preserve quiet NaN payload bit)
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
    }

    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (half_exp <= 0) {
        if (half_exp < -10) {
            return sign; // Underflows to signed zero
        }
        // Subnormal with round-to-nearest-even
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        uint32_t h_mant = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }

    // Normal with round-to-nearest-even
    uint32_t h_exp = static_cast<uint32_t>(half_exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

// ============================================================================
// FRAMED 1..3 x 1,024 B SoA ENCODER / DECODER
// ============================================================================

bool up5_encode_replay_chunks(
    const Up5ReplayMeta& meta,
    const Up5ReplaySlotView& slots,
    uint32_t frame_seq,
    Up5ReplayChunk1K out_chunks[kUp5ReplayMaxChunksPerRecord],
    uint8_t& out_chunk_count,
    std::string& error_out) noexcept
{
    out_chunk_count = 0u;
    if (meta.top_l_count != 0u) {
        error_out = "Serving hot path requires top_l_count == 0";
        return false;
    }
    if (slots.n_slots == 0u || slots.n_slots > kUp5ReplayMaxSlots) {
        error_out = "n_slots must be in [1..64]";
        return false;
    }
    if (!slots.draft_tokens || !slots.draft_topm_ids || !slots.draft_conf_raw_fp16 ||
        !slots.draft_entropy_fp16 || !slots.draft_topm_probs_fp16 ||
        !slots.draft_topm_tail_mass_fp16 || !slots.target_acc_logp_fp16 ||
        !slots.tree_parents || !slots.draft_slot_source) {
        error_out = "Up5ReplaySlotView has null array pointer";
        return false;
    }
    const uint32_t n = slots.n_slots;
    const uint8_t n_chunks = up5_replay_chunk_count(n);
    if (n_chunks == 0u || n_chunks > kUp5ReplayMaxChunksPerRecord) {
        error_out = "Invalid replay chunk count";
        return false;
    }

    // Serialize contiguously into stack buffer (max 168 + 64 * 38 = 2,600 B <= 3 * 1,008 = 3,024 B).
    alignas(8) uint8_t linear[kUp5ReplayMaxChunksPerRecord * kUp5ReplayFrameBodyBytes];
    std::memset(linear, 0, sizeof(linear));

    size_t pos = 0u;
    std::memcpy(linear + pos, &meta, sizeof(Up5ReplayMeta));
    pos += sizeof(Up5ReplayMeta);

    const auto append = [&](const void* src, size_t bytes) {
        std::memcpy(linear + pos, src, bytes);
        pos += bytes;
    };
    append(slots.draft_tokens, size_t(n) * sizeof(uint32_t));
    append(slots.draft_topm_ids, size_t(n) * kUp5ReplayTopM * sizeof(uint32_t));
    append(slots.draft_conf_raw_fp16, size_t(n) * sizeof(uint16_t));
    append(slots.draft_entropy_fp16, size_t(n) * sizeof(uint16_t));
    append(slots.draft_topm_probs_fp16, size_t(n) * kUp5ReplayTopM * sizeof(uint16_t));
    append(slots.draft_topm_tail_mass_fp16, size_t(n) * sizeof(uint16_t));
    append(slots.target_acc_logp_fp16, size_t(n) * sizeof(uint16_t));
    append(slots.tree_parents, size_t(n) * sizeof(int8_t));
    append(slots.draft_slot_source, size_t(n) * sizeof(uint8_t));

    for (uint8_t ci = 0u; ci < n_chunks; ++ci) {
        Up5ReplayChunk1K& ch = out_chunks[ci];
        ch.hdr.magic = kUp5ReplayMagic;
        ch.hdr.crc32c = 0u;
        ch.hdr.frame_seq = frame_seq;
        ch.hdr.record_chunks = n_chunks;
        ch.hdr.chunk_idx = ci;
        ch.hdr.n_slots = static_cast<uint8_t>(n);
        ch.hdr.schema_ver = kUp5TelemetrySchemaVer;
        std::memcpy(ch.body,
                    linear + size_t(ci) * kUp5ReplayFrameBodyBytes,
                    kUp5ReplayFrameBodyBytes);
        ch.hdr.crc32c = up5_replay_chunk_crc32c(ch);
    }
    out_chunk_count = n_chunks;
    return true;
}

bool up5_decode_replay_chunks(
    const Up5ReplayChunk1K* chunks,
    uint8_t chunk_count,
    Up5ReplayMeta& out_meta,
    std::vector<uint8_t>& out_soa_bytes,
    std::string& error_out)
{
    if (chunks == nullptr || chunk_count == 0u || chunk_count > kUp5ReplayMaxChunksPerRecord) {
        error_out = "Invalid replay chunk_count";
        return false;
    }
    const uint32_t seq0 = chunks[0].hdr.frame_seq;
    const uint8_t  nslots0 = chunks[0].hdr.n_slots;
    if (nslots0 == 0u || nslots0 > kUp5ReplayMaxSlots) {
        error_out = "Invalid n_slots in replay chunk header";
        return false;
    }
    const uint8_t expected_chunks = up5_replay_chunk_count(nslots0);
    if (chunk_count != expected_chunks) {
        error_out = "Replay chunk_count does not match n_slots framing";
        return false;
    }

    std::array<uint8_t, kUp5ReplayMaxChunksPerRecord * kUp5ReplayFrameBodyBytes> linear{};
    for (uint8_t ci = 0u; ci < chunk_count; ++ci) {
        const Up5ReplayChunk1K& ch = chunks[ci];
        if (ch.hdr.magic != kUp5ReplayMagic) {
            error_out = "Replay chunk magic mismatch";
            return false;
        }
        if (ch.hdr.schema_ver != kUp5TelemetrySchemaVer) {
            error_out = "Replay chunk schema_ver mismatch";
            return false;
        }
        if (ch.hdr.frame_seq != seq0 || ch.hdr.record_chunks != chunk_count ||
            ch.hdr.chunk_idx != ci || ch.hdr.n_slots != nslots0) {
            error_out = "Replay chunk frame header sequence mismatch";
            return false;
        }
        if (ch.hdr.crc32c != up5_replay_chunk_crc32c(ch)) {
            error_out = "Replay chunk CRC32C verification failed";
            return false;
        }
        std::memcpy(linear.data() + size_t(ci) * kUp5ReplayFrameBodyBytes,
                    ch.body,
                    kUp5ReplayFrameBodyBytes);
    }

    std::memcpy(&out_meta, linear.data(), sizeof(Up5ReplayMeta));
    if (out_meta.top_l_count != 0u) {
        error_out = "Decoded replay record violates top_l_count == 0 invariant";
        return false;
    }
    const size_t soa_len = size_t(nslots0) * kUp5ReplaySlotSoaBytes;
    out_soa_bytes.assign(linear.data() + sizeof(Up5ReplayMeta),
                         linear.data() + sizeof(Up5ReplayMeta) + soa_len);
    return true;
}

// ============================================================================
// STRICT TENANT WHITELIST & FAIL-CLOSED ELIGIBILITY MASK
// ============================================================================

bool Up5TenantWhitelist::add_tenant(const std::string& tenant_id, std::string& error_out) {
    if (!is_valid_tenant_token(tenant_id)) {
        error_out = "Invalid tenant_id (wildcards '*', '?', whitespace, separators, and empty strings are forbidden)";
        return false;
    }
    allowed_.insert(tenant_id);
    return true;
}

bool Up5TenantWhitelist::load_csv(const std::string& csv, std::string& error_out) {
    allowed_.clear();
    if (csv.empty()) {
        return true; // Empty whitelist fails closed for every tenant.
    }
    size_t start = 0u;
    while (start <= csv.size()) {
        const size_t comma = csv.find(',', start);
        const size_t end = (comma == std::string::npos) ? csv.size() : comma;
        const size_t first = csv.find_first_not_of(" \t", start);
        const size_t last = csv.find_last_not_of(" \t", end > 0u ? end - 1u : 0u);
        if (first == std::string::npos || first >= end) {
            error_out = "Empty entry in tenant whitelist CSV";
            allowed_.clear();
            return false;
        }
        const std::string token = csv.substr(first, last - first + 1u);
        if (!add_tenant(token, error_out)) {
            allowed_.clear();
            return false;
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1u;
    }
    return true;
}

bool Up5TenantWhitelist::is_allowed(const std::string& tenant_id) const noexcept {
    if (!is_valid_tenant_token(tenant_id)) {
        return false;
    }
    return allowed_.find(tenant_id) != allowed_.end();
}

uint32_t up5_compute_replay_eligibility_mask(
    const Up5EligibilityInputs& in,
    const Up5TenantWhitelist& whitelist) noexcept
{
    uint32_t mask = 0u;
    if (!in.has_image_mask && !in.has_inputs_embeds) {
        mask |= kUp5EligTextOnly;
    }
    if (!in.has_active_grammar) {
        mask |= kUp5EligNoGrammar;
    }
    if (!in.has_penalties && !in.has_kernel1b) {
        mask |= kUp5EligNoPenalties;
    }
    if (whitelist.is_allowed(in.tenant_id)) {
        mask |= kUp5EligTenantWhitelisted;
    }
    if (in.pii_clean_verified) {
        mask |= kUp5EligNoPiiHit;
    }
    if (!in.has_ced_partial && !in.has_unpinned_prefix_cache) {
        mask |= kUp5EligNoPrefixCacheDiverg;
    }
    if (in.target_quant_id != 0ULL && in.token_map_ver != 0u) {
        mask |= kUp5EligPinnedQuantAndMap;
    }
    if (in.has_target_logits_avail) {
        mask |= kUp5EligTargetLogitsAvail;
    }
    if (in.is_neural_draft_source) {
        mask |= kUp5EligNeuralDraftSource;
    }
    if (!in.has_vl_bias_active) {
        mask |= kUp5EligNoMhcVlBiasActive;
    }
    return mask;
}

// ============================================================================
// LOCK-FREE PAGEABLE SPSC RING (mlock=false)
// ============================================================================

template <typename T>
bool Up5SpscRing<T>::init(uint64_t capacity, std::string& error_out) {
    release();
    if (capacity == 0ULL || (capacity & (capacity - 1ULL)) != 0ULL) {
        error_out = "Up5SpscRing capacity must be a non-zero power of two";
        return false;
    }
    if (capacity > (UINT64_MAX / sizeof(T))) {
        error_out = "Up5SpscRing byte size overflow";
        return false;
    }
    const size_t total_bytes = static_cast<size_t>(capacity * sizeof(T));
    void* raw = nullptr;
    // Pageable memory strictly WITHOUT mlock() (mlock=false per UP5-P6 spec).
    const int rc = ::posix_memalign(&raw, 128u, total_bytes);
    if (rc != 0 || raw == nullptr) {
        error_out = format_errno("posix_memalign(128) failed for Up5SpscRing", rc != 0 ? rc : ENOMEM);
        return false;
    }
    std::memset(raw, 0, total_bytes);
    slots_ = static_cast<T*>(raw);
    allocated_bytes_ = static_cast<uint64_t>(total_bytes);

    hdr_.producer_head.store(0ULL, std::memory_order_relaxed);
    hdr_.producer_cached_tail = 0ULL;
    hdr_.dropped_events.store(0ULL, std::memory_order_relaxed);
    hdr_.dropped_chunks.store(0ULL, std::memory_order_relaxed);
    hdr_.consumer_tail.store(0ULL, std::memory_order_relaxed);
    hdr_.consumer_cached_head = 0ULL;
    hdr_.slots_addr = reinterpret_cast<uint64_t>(slots_);
    hdr_.capacity = capacity;
    hdr_.mask = capacity - 1ULL;
    hdr_.slot_bytes = static_cast<uint32_t>(sizeof(T));
    hdr_.schema_ver = kUp5TelemetrySchemaVer;
    return true;
}

template <typename T>
void Up5SpscRing<T>::release() noexcept {
    if (slots_ != nullptr) {
        std::free(slots_);
        slots_ = nullptr;
    }
    allocated_bytes_ = 0ULL;
    hdr_.slots_addr = 0ULL;
    hdr_.capacity = 0ULL;
    hdr_.mask = 0ULL;
    hdr_.producer_head.store(0ULL, std::memory_order_relaxed);
    hdr_.producer_cached_tail = 0ULL;
    hdr_.consumer_tail.store(0ULL, std::memory_order_relaxed);
    hdr_.consumer_cached_head = 0ULL;
}

template class Up5SpscRing<Up5MetricsEvent>;
template class Up5SpscRing<Up5ReplayChunk1K>;

// ============================================================================
// APFS 16 KiB-ALIGNED F_NOCACHE/F_RDAHEAD DIRECT SHARD WRITER
// ============================================================================

void Up5DirectShardWriter::release_buffer() noexcept {
    if (aligned_buf_ != nullptr) {
        std::free(aligned_buf_);
        aligned_buf_ = nullptr;
    }
    buf_cap_ = 0u;
    buf_used_ = 0u;
}

bool Up5DirectShardWriter::init(const Up5ShardWriterConfig& cfg, std::string& error_out) {
    close_shard();
    release_buffer();
    cfg_ = cfg;
    if (cfg_.output_dir.empty()) {
        error_out = "Up5DirectShardWriter output_dir is empty";
        return false;
    }
    if (cfg_.write_buf_bytes == 0u || (cfg_.write_buf_bytes % kUp5ApfsDirectIoAlign) != 0u) {
        error_out = "write_buf_bytes must be a non-zero multiple of 16,384 B";
        return false;
    }

    struct stat lst{};
    if (::lstat(cfg_.output_dir.c_str(), &lst) != 0) {
        error_out = format_errno("lstat(output_dir) failed", errno);
        return false;
    }
    if (cfg_.require_non_symlink && S_ISLNK(lst.st_mode)) {
        error_out = "Refusing symlink telemetry output_dir (require_non_symlink=true)";
        return false;
    }

    char resolved[PATH_MAX];
    if (::realpath(cfg_.output_dir.c_str(), resolved) == nullptr) {
        error_out = format_errno("realpath(output_dir) failed", errno);
        return false;
    }
    struct stat rst{};
    if (::stat(resolved, &rst) != 0 || !S_ISDIR(rst.st_mode)) {
        error_out = "Resolved telemetry output_dir is not a directory";
        return false;
    }
    if (cfg_.require_non_symlink && (lst.st_dev != rst.st_dev || lst.st_ino != rst.st_ino)) {
        error_out = "Resolved output_dir inode mismatch (symlink component detected)";
        return false;
    }

    void* raw = nullptr;
    const int rc = ::posix_memalign(&raw, kUp5ApfsDirectIoAlign, cfg_.write_buf_bytes);
    if (rc != 0 || raw == nullptr) {
        error_out = format_errno("posix_memalign(16384) failed for APFS write buffer",
                                 rc != 0 ? rc : ENOMEM);
        return false;
    }
    std::memset(raw, 0, cfg_.write_buf_bytes);
    aligned_buf_ = static_cast<uint8_t*>(raw);
    buf_cap_ = cfg_.write_buf_bytes;
    buf_used_ = 0u;
    resolved_dir_ = resolved;
    dir_bytes_used_ = compute_existing_dir_bytes(resolved_dir_);
    quota_drops_ = 0ULL;
    return true;
}

bool Up5DirectShardWriter::check_quota_for(uint64_t add_bytes, std::string& error_out) {
    if (cfg_.max_dir_bytes > 0ULL) {
        if (add_bytes > cfg_.max_dir_bytes || dir_bytes_used_ > cfg_.max_dir_bytes - add_bytes) {
            ++quota_drops_;
            error_out = "Telemetry disk quota exceeded";
            return false;
        }
    }
    if (cfg_.min_free_bytes > 0ULL) {
        struct statvfs vfs{};
        if (::statvfs(resolved_dir_.c_str(), &vfs) != 0) {
            error_out = format_errno("statvfs() failed on telemetry output_dir", errno);
            return false;
        }
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        if (avail < cfg_.min_free_bytes || (avail - cfg_.min_free_bytes) < add_bytes) {
            ++quota_drops_;
            error_out = "Telemetry volume free-space guard triggered";
            return false;
        }
    }
    return true;
}

bool Up5DirectShardWriter::open_shard(const std::string& filename, std::string& error_out) {
    if (aligned_buf_ == nullptr || resolved_dir_.empty()) {
        error_out = "Up5DirectShardWriter not initialized";
        return false;
    }
    if (!is_valid_shard_filename(filename)) {
        error_out = "Invalid telemetry shard filename";
        return false;
    }
    if (fd_ >= 0 && !close_shard(&error_out)) {
        return false;
    }
    std::string q_err;
    if (!check_quota_for(kUp5ApfsDirectIoAlign, q_err)) {
        error_out = q_err;
        return false;
    }

    const std::string full_path = resolved_dir_ + "/" + filename;
    const int fd = ::open(full_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        error_out = format_errno("open(O_CREAT|O_EXCL|O_NOFOLLOW) failed for shard", errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) {
        ::close(fd);
        (void)::unlink(full_path.c_str());
        error_out = "Opened shard is not a single-link regular file";
        return false;
    }

#if defined(F_NOCACHE)
    const int nocache_rc = ::fcntl(fd, F_NOCACHE, 1);
    const int nocache_errno = (nocache_rc != 0) ? errno : 0;
#ifdef F_RDAHEAD
    const int rdahead_rc = (nocache_rc == 0) ? ::fcntl(fd, F_RDAHEAD, 0) : 0;
    const int rdahead_errno = (nocache_rc == 0 && rdahead_rc != 0) ? errno : 0;
#else
    const int rdahead_rc = 0;
    const int rdahead_errno = 0;
#endif
    if (nocache_rc != 0 || rdahead_rc != 0) {
        ::close(fd);
        (void)::unlink(full_path.c_str());
        error_out = (nocache_rc != 0)
            ? format_errno("fcntl(F_NOCACHE, 1) failed", nocache_errno)
            : format_errno("fcntl(F_RDAHEAD, 0) failed", rdahead_errno);
        return false;
    }
#endif

    fd_ = fd;
    current_path_ = full_path;
    buf_used_ = 0u;
    shard_logical_bytes_ = 0ULL;
    shard_aligned_bytes_ = 0ULL;
    return true;
}

bool Up5DirectShardWriter::flush_aligned_block(size_t n_bytes, std::string& error_out) {
    if (fd_ < 0 || aligned_buf_ == nullptr || n_bytes == 0u) {
        return true;
    }
    if ((n_bytes % kUp5ApfsDirectIoAlign) != 0u) {
        error_out = "Internal error: direct shard flush size not 16 KiB aligned";
        return false;
    }
    if (!check_quota_for(static_cast<uint64_t>(n_bytes), error_out)) {
        return false;
    }
    if (!write_full_fd(fd_, aligned_buf_, n_bytes, error_out)) {
        return false;
    }
    shard_aligned_bytes_ += static_cast<uint64_t>(n_bytes);
    dir_bytes_used_ += static_cast<uint64_t>(n_bytes);
    return true;
}

bool Up5DirectShardWriter::append_bytes(const void* data, size_t len, std::string& error_out) {
    if (fd_ < 0 || aligned_buf_ == nullptr) {
        error_out = "Telemetry shard is not open";
        return false;
    }
    if (data == nullptr || len == 0u) {
        return true;
    }
    const auto* src = static_cast<const uint8_t*>(data);
    size_t remaining = len;
    while (remaining > 0u) {
        const size_t space = buf_cap_ - buf_used_;
        const size_t take = std::min(space, remaining);
        std::memcpy(aligned_buf_ + buf_used_, src, take);
        buf_used_ += take;
        src += take;
        remaining -= take;
        shard_logical_bytes_ += static_cast<uint64_t>(take);
        if (buf_used_ == buf_cap_) {
            if (!flush_aligned_block(buf_cap_, error_out)) {
                return false;
            }
            buf_used_ = 0u;
        }
    }
    return true;
}

bool Up5DirectShardWriter::close_shard(std::string* error_out) {
    if (fd_ < 0) {
        return true;
    }
    bool ok = true;
    std::string err;
    if (buf_used_ > 0u) {
        const size_t aligned_len =
            ((buf_used_ + kUp5ApfsDirectIoAlign - 1u) / kUp5ApfsDirectIoAlign) * kUp5ApfsDirectIoAlign;
        if (aligned_len > buf_used_) {
            std::memset(aligned_buf_ + buf_used_, 0, aligned_len - buf_used_);
        }
        ok = flush_aligned_block(aligned_len, err);
        buf_used_ = 0u;
    }
    if (ok && shard_aligned_bytes_ > shard_logical_bytes_) {
        if (::ftruncate(fd_, static_cast<off_t>(shard_logical_bytes_)) != 0) {
            err = format_errno("ftruncate() failed on shard close", errno);
            ok = false;
        } else {
            const uint64_t reclaimed = shard_aligned_bytes_ - shard_logical_bytes_;
            dir_bytes_used_ = (dir_bytes_used_ >= reclaimed) ? (dir_bytes_used_ - reclaimed) : 0ULL;
        }
    }
    if (::close(fd_) != 0 && ok) {
        err = format_errno("close() failed on telemetry shard", errno);
        ok = false;
    }
    fd_ = -1;
    shard_aligned_bytes_ = 0ULL;
    if (!ok && error_out != nullptr) {
        *error_out = err;
    }
    return ok;
}

// ============================================================================
// TELEMETRY SESSION & QOS_CLASS_BACKGROUND E-CORE FLUSHER
// ============================================================================

struct Up5TelemetrySession::ColdState {
    Up5TelemetryConfig cfg{};
    Up5TenantWhitelist whitelist{};
    std::thread        flusher_thread{};
};

Up5TelemetrySession::Up5TelemetrySession() = default;

Up5TelemetrySession::~Up5TelemetrySession() {
    stop();
}

bool Up5TelemetrySession::start(const Up5TelemetryConfig& cfg, std::string& error_out) {
    stop();
    mode_ = cfg.mode;
    dropped_ineligible_.store(0ULL, std::memory_order_relaxed);
    flushed_metrics_.store(0ULL, std::memory_order_relaxed);
    flushed_replay_chunks_.store(0ULL, std::memory_order_relaxed);
    flusher_errors_.store(0ULL, std::memory_order_relaxed);
    worker_qos_applied_.store(0u, std::memory_order_release);
    replay_frame_seq_.store(1ULL, std::memory_order_relaxed);
    writer_enabled_ = false;

    if (mode_ == Up5TelemetryMode::Off) {
        return true; // 0 B allocated, 0 threads spawned.
    }

    auto state = std::make_unique<ColdState>();
    state->cfg = cfg;
    if (!state->whitelist.load_csv(cfg.tenant_whitelist_csv, error_out)) {
        mode_ = Up5TelemetryMode::Off;
        return false;
    }

    if (!metrics_ring_.init(kUp5MetricsRingCap, error_out)) {
        mode_ = Up5TelemetryMode::Off;
        return false;
    }
    if (mode_ == Up5TelemetryMode::MetricsAndReplay) {
        if (!replay_ring_.init(kUp5ReplayRingCap, error_out)) {
            metrics_ring_.release();
            mode_ = Up5TelemetryMode::Off;
            return false;
        }
    }

    cold_ = std::move(state);
    if (!cfg.writer.output_dir.empty()) {
        // Validate writer config synchronously on start() so symlink/traversal/bad-align fails closed!
        Up5DirectShardWriter probe;
        if (!probe.init(cfg.writer, error_out)) {
            cold_.reset();
            replay_ring_.release();
            metrics_ring_.release();
            mode_ = Up5TelemetryMode::Off;
            return false;
        }
        writer_enabled_ = true;
        stop_flag_.store(false, std::memory_order_release);
        cold_->flusher_thread = std::thread([this]() { this->flusher_loop(); });
    }
    return true;
}

void Up5TelemetrySession::stop() noexcept {
    stop_flag_.store(true, std::memory_order_release);
    if (cold_ && cold_->flusher_thread.joinable()) {
        cold_->flusher_thread.join();
    }
    cold_.reset();
    writer_enabled_ = false;
    replay_ring_.release();
    metrics_ring_.release();
    mode_ = Up5TelemetryMode::Off;
}

bool Up5TelemetrySession::try_push_metrics(Up5MetricsEvent& ev) noexcept {
    if (mode_ == Up5TelemetryMode::Off) {
        return false;
    }
    ev.schema_ver = kUp5TelemetrySchemaVer;
    ev.crc32c = up5_metrics_event_crc32c(ev);
    return metrics_ring_.try_push_one(ev);
}

bool Up5TelemetrySession::try_push_replay_record(
    const Up5ReplayMeta& meta,
    const Up5ReplaySlotView& slots,
    const Up5EligibilityInputs& elig)
{
    if (mode_ != Up5TelemetryMode::MetricsAndReplay || !cold_) {
        return false;
    }
    const uint32_t computed_mask = up5_compute_replay_eligibility_mask(elig, cold_->whitelist);
    if (!up5_is_replay_eligible(computed_mask) || !up5_is_replay_eligible(meta.replay_eligibility_mask)) {
        dropped_ineligible_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    Up5ReplayMeta tagged = meta;
    tagged.replay_eligibility_mask = computed_mask;
    if (tagged.top_l_count != 0u) {
        dropped_ineligible_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    const uint32_t seq = static_cast<uint32_t>(replay_frame_seq_.fetch_add(1ULL, std::memory_order_relaxed));
    Up5ReplayChunk1K chunks[kUp5ReplayMaxChunksPerRecord]{};
    uint8_t n_chunks = 0u;
    std::string err;
    if (!up5_encode_replay_chunks(tagged, slots, seq, chunks, n_chunks, err)) {
        dropped_ineligible_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    return replay_ring_.try_push_many(chunks, n_chunks);
}

bool Up5TelemetrySession::try_push_token_stream(
    const Up5TokenStreamChunk& chunk,
    const Up5EligibilityInputs& elig) noexcept
{
    if (mode_ != Up5TelemetryMode::MetricsAndReplay || !cold_) {
        return false;
    }
    const uint32_t computed_mask = up5_compute_replay_eligibility_mask(elig, cold_->whitelist);
    if (!up5_is_replay_eligible(computed_mask) ||
        !up5_is_replay_eligible(chunk.replay_eligibility_mask) ||
        chunk.token_count > kUp5TokenStreamMaxTokens) {
        dropped_ineligible_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    Up5ReplayChunk1K raw_slot{};
    std::memcpy(&raw_slot, &chunk, sizeof(Up5ReplayChunk1K));
    raw_slot.hdr.magic = kUp5TokenStreamMagic;
    raw_slot.hdr.frame_seq =
        static_cast<uint32_t>(replay_frame_seq_.fetch_add(1ULL, std::memory_order_relaxed));
    raw_slot.hdr.record_chunks = 1u;
    raw_slot.hdr.chunk_idx = 0u;
    raw_slot.hdr.n_slots = static_cast<uint8_t>(chunk.token_count);
    raw_slot.hdr.schema_ver = kUp5TelemetrySchemaVer;
    raw_slot.hdr.crc32c = up5_replay_chunk_crc32c(raw_slot);
    return replay_ring_.try_push_one(raw_slot);
}

void Up5TelemetrySession::drain_once(
    Up5DirectShardWriter& metrics_writer,
    Up5DirectShardWriter& replay_writer,
    uint64_t& metrics_shard_idx,
    uint64_t& replay_shard_idx)
{
    constexpr uint64_t kMetricsBatch = 128ULL;
    constexpr uint64_t kReplayBatch  = 64ULL;

    Up5MetricsEvent m_buf[kMetricsBatch]{};
    while (true) {
        const uint64_t got = metrics_ring_.pop_batch(m_buf, kMetricsBatch);
        if (got == 0ULL) {
            break;
        }
        std::string err;
        if (!metrics_writer.is_open()) {
            char name[64];
            std::snprintf(name, sizeof(name), "metrics_%06llu.up5m",
                          static_cast<unsigned long long>(metrics_shard_idx++));
            if (!metrics_writer.open_shard(name, err)) {
                flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
        }
        if (!metrics_writer.append_bytes(m_buf, static_cast<size_t>(got * sizeof(Up5MetricsEvent)), err)) {
            flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
            (void)metrics_writer.close_shard();
            break;
        }
        flushed_metrics_.fetch_add(got, std::memory_order_relaxed);
        if (cold_->cfg.writer.max_shard_bytes > 0ULL &&
            metrics_writer.logical_bytes_written() >= cold_->cfg.writer.max_shard_bytes) {
            if (!metrics_writer.close_shard(&err)) {
                flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
    }

    if (mode_ != Up5TelemetryMode::MetricsAndReplay) {
        return;
    }

    Up5ReplayChunk1K r_buf[kReplayBatch]{};
    while (true) {
        const uint64_t got = replay_ring_.pop_batch(r_buf, kReplayBatch);
        if (got == 0ULL) {
            break;
        }
        std::string err;
        if (!replay_writer.is_open()) {
            char name[64];
            std::snprintf(name, sizeof(name), "replay_%06llu.up5r",
                          static_cast<unsigned long long>(replay_shard_idx++));
            if (!replay_writer.open_shard(name, err)) {
                flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
        }
        if (!replay_writer.append_bytes(r_buf, static_cast<size_t>(got * sizeof(Up5ReplayChunk1K)), err)) {
            flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
            (void)replay_writer.close_shard();
            break;
        }
        flushed_replay_chunks_.fetch_add(got, std::memory_order_relaxed);
        if (cold_->cfg.writer.max_shard_bytes > 0ULL &&
            replay_writer.logical_bytes_written() >= cold_->cfg.writer.max_shard_bytes) {
            if (!replay_writer.close_shard(&err)) {
                flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
    }
}

void Up5TelemetrySession::flusher_loop() {
#if defined(__APPLE__)
    (void)::pthread_setname_np("up5-telemetry");
    if (::pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0) == 0) {
        worker_qos_applied_.store(1u, std::memory_order_release);
    }
#else
    (void)::pthread_setname_np(::pthread_self(), "up5-telemetry");
    worker_qos_applied_.store(1u, std::memory_order_release);
#endif

    Up5DirectShardWriter metrics_writer;
    Up5DirectShardWriter replay_writer;
    std::string err;
    if (!cold_ || !metrics_writer.init(cold_->cfg.writer, err)) {
        flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        return;
    }
    if (mode_ == Up5TelemetryMode::MetricsAndReplay && !replay_writer.init(cold_->cfg.writer, err)) {
        flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        return;
    }

    uint64_t metrics_shard_idx = 0ULL;
    uint64_t replay_shard_idx = 0ULL;
    const auto sleep_dur = std::chrono::milliseconds(std::max<uint32_t>(1u, cold_->cfg.flush_interval_ms));

    while (!stop_flag_.load(std::memory_order_acquire)) {
        drain_once(metrics_writer, replay_writer, metrics_shard_idx, replay_shard_idx);
        std::this_thread::sleep_for(sleep_dur);
    }
    // Final drain on shutdown so queued completed events reach disk cleanly.
    drain_once(metrics_writer, replay_writer, metrics_shard_idx, replay_shard_idx);
    if (!metrics_writer.close_shard(&err)) {
        flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!replay_writer.close_shard(&err)) {
        flusher_errors_.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

} // namespace omlx::v41::up5
