// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P8: Native C++20 V41KvArena implementation.

#include "v41_kv_arena.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/vm_inherit.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace omlx::v41_arena {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Software Castagnoli CRC-32C table for non-ARM64 targets (Linux proof-fleet CI)
#if !defined(__ARM_FEATURE_CRC32)
const std::array<uint32_t, 256>& crc32c_table() noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> tbl{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? ((c >> 1) ^ kCrc32cPoly) : (c >> 1);
            }
            tbl[i] = c;
        }
        return tbl;
    }();
    return kTable;
}
#endif

// GF(2) helpers for exact Castagnoli CRC-32C combination (Adler algorithm)
uint32_t gf2_matrix_times(const std::array<uint32_t, 32>& mat, uint32_t vec) noexcept {
    uint32_t sum = 0u;
    size_t idx = 0u;
    while (vec != 0u) {
        if ((vec & 1u) != 0u) {
            sum ^= mat[idx];
        }
        vec >>= 1u;
        ++idx;
    }
    return sum;
}

void gf2_matrix_square(std::array<uint32_t, 32>& square, const std::array<uint32_t, 32>& mat) noexcept {
    for (size_t n = 0; n < 32; ++n) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

void apply_thread_qos_and_iopol(bool is_demand_reader, std::atomic<uint32_t>& out_qos, std::atomic<int>& out_iopol) noexcept {
#if defined(__APPLE__)
    // Verified live on macOS 27.2.1 (both orders: QoS-then-IOPOL and IOPOL-then-QoS):
    //   1. setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_THROTTLE | IOPOL_IMPORTANT)
    //      permanently wipes pthread_get_qos_class_np() to 0x0 and makes subsequent
    //      pthread_set_qos_class_self_np() fail with EPERM (1)!
    //   2. PRIO_DARWIN_BG similarly wipes QoS to 0x0 and forces DARWIN_BG disk throttling.
    //   3. Setting Darwin pthread QoS alone preserves QOS_CLASS_USER_INITIATED (0x19) /
    //      QOS_CLASS_BACKGROUND (0x09) cleanly while keeping IOPOL_DEFAULT (0, never DARWIN_BG).
    const qos_class_t target_qos = is_demand_reader ? QOS_CLASS_USER_INITIATED : QOS_CLASS_BACKGROUND;
    const int rc_qos = pthread_set_qos_class_self_np(target_qos, 0);
    if (rc_qos == 0) {
        qos_class_t observed_qos = QOS_CLASS_UNSPECIFIED;
        int rel_prio = 0;
        if (pthread_get_qos_class_np(pthread_self(), &observed_qos, &rel_prio) == 0) {
            out_qos.store(static_cast<uint32_t>(observed_qos), std::memory_order_release);
        }
    }
    const int observed_iopol = getiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD);
    out_iopol.store(observed_iopol, std::memory_order_release);
#else
    out_qos.store(is_demand_reader ? 0x19u : 0x09u, std::memory_order_release);
    out_iopol.store(0, std::memory_order_release);
#endif
}

std::string hash_hex_prefix(const Hash256& h, size_t nbytes = 8u) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(nbytes * 2u);
    for (size_t i = 0; i < std::min(nbytes, h.size()); ++i) {
        out.push_back(kHex[(h[i] >> 4u) & 0xFu]);
        out.push_back(kHex[h[i] & 0xFu]);
    }
    return out;
}

uint64_t hash_u64_lo(const Hash256& h) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, h.data(), sizeof(v));
    return v;
}

std::string format_seg_filename(RingClass rc, const Hash256& tenant_id, uint64_t seg_id) {
    const char* cls = (rc == RingClass::kColdPrefix) ? "cold" :
                      (rc == RingClass::kHotTip) ? "hot" : "swa";
    return std::string("seg_") + cls + "_" + hash_hex_prefix(tenant_id, 6u) + "_" +
           std::to_string(seg_id) + ".v41a";
}

}  // namespace

// === CRC-32C (Castagnoli) ===

uint32_t crc32c_serial(const uint8_t* data, size_t len, uint32_t init_crc) {
    uint32_t crc = ~init_crc;
    if (data == nullptr || len == 0u) {
        return ~crc;
    }
#if defined(__ARM_FEATURE_CRC32)
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t word = 0u;
        std::memcpy(&word, data + i, sizeof(word));
        crc = __crc32cd(crc, word);
        i += 8u;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        ++i;
    }
#else
    const auto& tbl = crc32c_table();
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8u) ^ tbl[(crc ^ data[i]) & 0xFFu];
    }
#endif
    return ~crc;
}

uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
    if (len2 == 0u) {
        return crc1;
    }
    std::array<uint32_t, 32> odd{};
    std::array<uint32_t, 32> even{};
    odd[0] = kCrc32cPoly;
    uint32_t row = 1u;
    for (size_t n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1u;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);

    size_t rem = len2;
    uint32_t out = crc1;
    while (rem != 0u) {
        gf2_matrix_square(even, odd);
        if ((rem & 1u) != 0u) {
            out = gf2_matrix_times(even, out);
        }
        rem >>= 1u;
        if (rem == 0u) {
            break;
        }
        gf2_matrix_square(odd, even);
        if ((rem & 1u) != 0u) {
            out = gf2_matrix_times(odd, out);
        }
        rem >>= 1u;
    }
    out ^= crc2;
    return out;
}

uint32_t crc32c_4way(const uint8_t* data, size_t len, uint32_t init_crc) {
    if (data == nullptr || len == 0u) {
        return init_crc;
    }
#if defined(__ARM_FEATURE_CRC32)
    constexpr size_t kMinParallel = 256u;
    if (len < kMinParallel) {
        return crc32c_serial(data, len, init_crc);
    }
    // Split into 4 contiguous 8-byte-aligned quarters so 4 independent __crc32cd
    // dependency chains saturate ARMv8 CRC execution ports simultaneously,
    // then combine algebraically via GF(2) CRC-32C matrix combine (exact equality!).
    const size_t q = (len / 4u) & ~static_cast<size_t>(7u);
    if (q == 0u) {
        return crc32c_serial(data, len, init_crc);
    }
    const size_t len0 = q;
    const size_t len1 = q;
    const size_t len2 = q;
    const size_t len3 = len - 3u * q;

    const uint8_t* p0 = data;
    const uint8_t* p1 = data + q;
    const uint8_t* p2 = data + 2u * q;
    const uint8_t* p3 = data + 3u * q;

    uint32_t c0 = ~init_crc;
    uint32_t c1 = 0xFFFFFFFFu;
    uint32_t c2 = 0xFFFFFFFFu;
    uint32_t c3 = 0xFFFFFFFFu;

    for (size_t i = 0; i < q; i += 8u) {
        uint64_t w0 = 0u;
        uint64_t w1 = 0u;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        std::memcpy(&w0, p0 + i, 8u);
        std::memcpy(&w1, p1 + i, 8u);
        std::memcpy(&w2, p2 + i, 8u);
        std::memcpy(&w3, p3 + i, 8u);
        c0 = __crc32cd(c0, w0);
        c1 = __crc32cd(c1, w1);
        c2 = __crc32cd(c2, w2);
        c3 = __crc32cd(c3, w3);
    }
    size_t tail_off = q;
    while (tail_off + 8u <= len3) {
        uint64_t w3 = 0u;
        std::memcpy(&w3, p3 + tail_off, 8u);
        c3 = __crc32cd(c3, w3);
        tail_off += 8u;
    }
    while (tail_off < len3) {
        c3 = __crc32cb(c3, p3[tail_off]);
        ++tail_off;
    }
    const uint32_t r0 = ~c0;
    const uint32_t r1 = ~c1;
    const uint32_t r2 = ~c2;
    const uint32_t r3 = ~c3;
    uint32_t combined = crc32c_combine(r0, r1, len1);
    combined = crc32c_combine(combined, r2, len2);
    combined = crc32c_combine(combined, r3, len3);
    (void)len0;
    return combined;
#else
    return crc32c_serial(data, len, init_crc);
#endif
}

// === Header / Meta CRC Helpers ===

void finalize_seg_header_crc(V41SegHeader& hdr) {
    hdr.header_crc32c = static_cast<uint64_t>(
        crc32c_4way(reinterpret_cast<const uint8_t*>(&hdr), offsetof(V41SegHeader, header_crc32c)));
}

bool verify_seg_header(const V41SegHeader& hdr) {
    if (hdr.magic != kSegHeaderMagic) {
        return false;
    }
    if (hdr.arena_format_ver != kArenaFormatVer || hdr.hash_version != kHashVersionV2) {
        return false;
    }
    if (hdr.block_size == 0u || hdr.capacity_bytes < kSegHeaderBytes * 2u) {
        return false;
    }
    const uint64_t expected = static_cast<uint64_t>(
        crc32c_4way(reinterpret_cast<const uint8_t*>(&hdr), offsetof(V41SegHeader, header_crc32c)));
    return hdr.header_crc32c == expected;
}

void finalize_boundary_meta_crc(V41BoundaryMeta& meta) {
    meta.meta_crc32c = crc32c_serial(
        reinterpret_cast<const uint8_t*>(&meta), offsetof(V41BoundaryMeta, meta_crc32c));
}

bool verify_boundary_meta(const V41BoundaryMeta& meta) {
    if (meta.magic != kWinRingSnapMagic || meta.schema_ver != kSwaSchemaVer) {
        return false;
    }
    const uint32_t expected = crc32c_serial(
        reinterpret_cast<const uint8_t*>(&meta), offsetof(V41BoundaryMeta, meta_crc32c));
    return meta.meta_crc32c == expected;
}

void finalize_undo_header_crc(V41ExactUndoHeader& hdr) {
    hdr.hdr_crc32c = crc32c_serial(
        reinterpret_cast<const uint8_t*>(&hdr), offsetof(V41ExactUndoHeader, hdr_crc32c));
}

bool verify_undo_header(const V41ExactUndoHeader& hdr) {
    if (hdr.magic != kExactUndoMagic || hdr.schema_ver != kSwaSchemaVer) {
        return false;
    }
    if (hdr.source_token_count == 0u || hdr.target_token_count != hdr.source_token_count - 1u) {
        return false;
    }
    const uint32_t expected = crc32c_serial(
        reinterpret_cast<const uint8_t*>(&hdr), offsetof(V41ExactUndoHeader, hdr_crc32c));
    return hdr.hdr_crc32c == expected;
}

// === AlignedNoCopyBuffer (kStorageMapAnonNoCopy VM contract) ===

AlignedNoCopyBuffer::AlignedNoCopyBuffer(size_t bytes) : size_(bytes) {
    if (bytes == 0u) {
        return;
    }
    const size_t aligned = align_up_16k(bytes);
    void* p = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        size_ = 0u;
        return;
    }
#if defined(__APPLE__)
    if (::minherit(p, aligned, VM_INHERIT_NONE) != 0) {
        ::munmap(p, aligned);
        size_ = 0u;
        return;
    }
#endif
    ptr_ = static_cast<uint8_t*>(p);
    mapped_size_ = aligned;
}

AlignedNoCopyBuffer::~AlignedNoCopyBuffer() {
    release();
}

AlignedNoCopyBuffer::AlignedNoCopyBuffer(AlignedNoCopyBuffer&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), mapped_size_(other.mapped_size_) {
    other.ptr_ = nullptr;
    other.size_ = 0u;
    other.mapped_size_ = 0u;
}

AlignedNoCopyBuffer& AlignedNoCopyBuffer::operator=(AlignedNoCopyBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        size_ = other.size_;
        mapped_size_ = other.mapped_size_;
        other.ptr_ = nullptr;
        other.size_ = 0u;
        other.mapped_size_ = 0u;
    }
    return *this;
}

void AlignedNoCopyBuffer::release() noexcept {
    if (ptr_ != nullptr && mapped_size_ > 0u) {
        ::munmap(ptr_, mapped_size_);
    }
    ptr_ = nullptr;
    size_ = 0u;
    mapped_size_ = 0u;
}

// === Low-level POSIX I/O ===

bool set_fd_nocache_norahead(int fd, bool enable_nocache) {
    bool ok = true;
#if defined(F_NOCACHE)
    if (::fcntl(fd, F_NOCACHE, enable_nocache ? 1 : 0) != 0) {
        ok = false;
    }
#else
    (void)fd;
    (void)enable_nocache;
#endif
#if defined(F_RDAHEAD)
    if (::fcntl(fd, F_RDAHEAD, 0) != 0) {
        ok = false;
    }
#endif
    return ok;
}

bool preallocate_fd(int fd, uint64_t capacity_bytes, std::string* err_out) {
#if defined(__APPLE__) && defined(F_PREALLOCATE)
    fstore_t fst{};
    fst.fst_flags = F_ALLOCATECONTIG;
    fst.fst_posmode = F_PEOFPOSMODE;
    fst.fst_offset = 0;
    fst.fst_length = static_cast<off_t>(capacity_bytes);
    fst.fst_bytesalloc = 0;
    if (::fcntl(fd, F_PREALLOCATE, &fst) == -1) {
        fst.fst_flags = F_ALLOCATEALL;
        if (::fcntl(fd, F_PREALLOCATE, &fst) == -1) {
            if (err_out != nullptr) {
                *err_out = "F_PREALLOCATE failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
    }
#endif
    if (::ftruncate(fd, static_cast<off_t>(capacity_bytes)) != 0) {
        if (err_out != nullptr) {
            *err_out = "ftruncate(preallocate) failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    return true;
}

bool sync_fd_durable(int fd, bool opt_in_deferred_fsync, std::string* err_out) {
    if (opt_in_deferred_fsync) {
        // Strictly Track B opt-in (--opt-in-arena-deferred-fsync), OFF by default!
#if defined(__APPLE__) && defined(F_BARRIERFSYNC)
        if (::fcntl(fd, F_BARRIERFSYNC) == 0) {
            return true;
        }
#endif
        if (::fsync(fd) != 0) {
            if (err_out != nullptr) {
                *err_out = "deferred fsync failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
        return true;
    }
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    if (::fcntl(fd, F_FULLFSYNC) != 0) {
        if (err_out != nullptr) {
            *err_out = "F_FULLFSYNC failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    return true;
#else
    if (::fdatasync(fd) != 0) {
        if (err_out != nullptr) {
            *err_out = "fdatasync failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    return true;
#endif
}

namespace {

ssize_t pread_loop_raw(int fd, uint8_t* dst, size_t len, uint64_t offset) {
    size_t done = 0u;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            break;
        }
        done += static_cast<size_t>(r);
    }
    return static_cast<ssize_t>(done);
}

ssize_t pwrite_loop_raw(int fd, const uint8_t* src, size_t len, uint64_t offset) {
    size_t done = 0u;
    while (done < len) {
        const ssize_t w = ::pwrite(fd, src + done, len - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        done += static_cast<size_t>(w);
    }
    return static_cast<ssize_t>(done);
}

}  // namespace

ssize_t pread_all_nocache(int fd, uint8_t* dst, size_t len, uint64_t offset, std::string* err_out) {
    if (len == 0u) {
        return 0;
    }
    const bool aligned = is_16k_aligned_ptr(dst) && is_16k_aligned_val(offset) && is_16k_aligned_val(len);
    if (aligned) {
        const ssize_t r = pread_loop_raw(fd, dst, len, offset);
        if (r >= 0) {
            return r;
        }
        if (errno != EINVAL) {
            if (err_out != nullptr) {
                *err_out = "pread failed: " + std::string(std::strerror(errno));
            }
            return -1;
        }
    }
    // Unaligned or EINVAL fallback: 16 KiB-aligned anonymous NoCopy bounce buffer
    const uint64_t aligned_off = offset & ~(static_cast<uint64_t>(kPageAlignBytes) - 1u);
    const size_t head_pad = static_cast<size_t>(offset - aligned_off);
    const size_t aligned_len = align_up_16k(head_pad + len);
    AlignedNoCopyBuffer bounce(aligned_len);
    if (!bounce.valid()) {
        if (err_out != nullptr) {
            *err_out = "AlignedNoCopyBuffer bounce alloc failed for pread";
        }
        return -1;
    }
    const ssize_t r = pread_loop_raw(fd, bounce.data(), aligned_len, aligned_off);
    if (r < 0) {
        if (err_out != nullptr) {
            *err_out = "bounce pread failed: " + std::string(std::strerror(errno));
        }
        return -1;
    }
    const size_t avail = (static_cast<size_t>(r) > head_pad) ? (static_cast<size_t>(r) - head_pad) : 0u;
    const size_t copy_n = std::min(avail, len);
    if (copy_n > 0u) {
        std::memcpy(dst, bounce.data() + head_pad, copy_n);
    }
    return static_cast<ssize_t>(copy_n);
}

ssize_t pwrite_all_nocache(int fd, const uint8_t* src, size_t len, uint64_t offset, std::string* err_out) {
    if (len == 0u) {
        return 0;
    }
    const bool aligned = is_16k_aligned_ptr(src) && is_16k_aligned_val(offset) && is_16k_aligned_val(len);
    if (aligned) {
        const ssize_t w = pwrite_loop_raw(fd, src, len, offset);
        if (w >= 0) {
            return w;
        }
        if (errno != EINVAL) {
            if (err_out != nullptr) {
                *err_out = "pwrite failed: " + std::string(std::strerror(errno));
            }
            return -1;
        }
    }
    // Aligned Read-Modify-Write window when offset, ptr, or length is not 16 KiB-aligned
    const uint64_t aligned_off = offset & ~(static_cast<uint64_t>(kPageAlignBytes) - 1u);
    const size_t head_pad = static_cast<size_t>(offset - aligned_off);
    const size_t aligned_len = align_up_16k(head_pad + len);
    AlignedNoCopyBuffer bounce(aligned_len);
    if (!bounce.valid()) {
        if (err_out != nullptr) {
            *err_out = "AlignedNoCopyBuffer bounce alloc failed for pwrite";
        }
        return -1;
    }
    if (head_pad > 0u || (head_pad + len) < aligned_len) {
        std::memset(bounce.data(), 0, aligned_len);
        const ssize_t prev = pread_loop_raw(fd, bounce.data(), aligned_len, aligned_off);
        if (prev < 0) {
            if (err_out != nullptr) {
                *err_out = "bounce RMW pread failed: " + std::string(std::strerror(errno));
            }
            return -1;
        }
    }
    std::memcpy(bounce.data() + head_pad, src, len);
    const ssize_t w = pwrite_loop_raw(fd, bounce.data(), aligned_len, aligned_off);
    if (w < 0) {
        if (err_out != nullptr) {
            *err_out = "bounce pwrite failed: " + std::string(std::strerror(errno));
        }
        return -1;
    }
    const size_t written_past_head =
        (static_cast<size_t>(w) > head_pad) ? (static_cast<size_t>(w) - head_pad) : 0u;
    return static_cast<ssize_t>(std::min(written_past_head, len));
}

int64_t count_mincore_resident_pages(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return (st.st_size == 0) ? 0 : -1;
    }
    const size_t file_len = static_cast<size_t>(st.st_size);
    const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const size_t n_pages = (file_len + page_sz - 1u) / page_sz;
    void* addr = ::mmap(nullptr, file_len, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        return -1;
    }
    std::vector<char> vec(n_pages, 0);
#if defined(__APPLE__)
    const int rc = ::mincore(addr, file_len, vec.data());
#else
    const int rc = ::mincore(addr, file_len, reinterpret_cast<unsigned char*>(vec.data()));
#endif
    ::munmap(addr, file_len);
    ::close(fd);
    if (rc != 0) {
        return -1;
    }
    int64_t resident = 0;
    for (char c : vec) {
        if ((c & 1) != 0) {
            ++resident;
        }
    }
    return resident;
}

// === Segment header builder ===

V41SegHeader make_seg_header(
    uint64_t seg_id,
    uint64_t seg_generation,
    uint64_t capacity_bytes,
    RingClass ring_class,
    uint32_t block_size,
    uint32_t cache_schema_ver,
    uint32_t hash_version,
    uint32_t quant_mode,
    uint32_t numerics_flags,
    const std::array<uint8_t, 4>& layer_ratios,
    const Hash256& weight_sha256,
    const Hash256& quant_mode_sha256,
    const Hash256& lora_sig_sha256,
    const Hash256& tenant_id_sha256,
    const Hash256& cache_layout_sha256,
    uint8_t enc_mode) {
    V41SegHeader hdr{};
    hdr.magic = kSegHeaderMagic;
    hdr.arena_format_ver = kArenaFormatVer;
    hdr.hash_version = hash_version;
    hdr.seg_id = seg_id;
    hdr.seg_generation = seg_generation;
    hdr.capacity_bytes = align_up_16k(capacity_bytes);
    hdr.ring_class = static_cast<uint8_t>(ring_class);
    hdr.enc_mode = enc_mode;
    uint16_t mask = 0u;
    for (size_t i = 0; i < 4u; ++i) {
        hdr.layer_ratios[i] = layer_ratios[i];
        mask = static_cast<uint16_t>(mask | (static_cast<uint16_t>(layer_ratios[i] & 0xFu) << (i * 4u)));
    }
    hdr.kv_ratio_mask = mask;
    hdr.block_size = block_size;
    hdr.cache_schema_ver = cache_schema_ver;
    hdr.numerics_flags = numerics_flags;
    hdr.quant_mode = quant_mode;
    std::memcpy(hdr.weight_sha256_256b, weight_sha256.data(), 32u);
    std::memcpy(hdr.quant_mode_sha256, quant_mode_sha256.data(), 32u);
    std::memcpy(hdr.lora_sig_sha256, lora_sig_sha256.data(), 32u);
    std::memcpy(hdr.tenant_id_sha256, tenant_id_sha256.data(), 32u);
    std::memcpy(hdr.cache_layout_sha256, cache_layout_sha256.data(), 32u);
    finalize_seg_header_crc(hdr);
    return hdr;
}

bool create_segment_file(
    const std::string& path,
    const V41SegHeader& hdr,
    bool preallocate,
    bool opt_in_deferred_fsync,
    std::string* err_out) {
    if (!verify_seg_header(hdr)) {
        if (err_out != nullptr) {
            *err_out = "create_segment_file: invalid V41SegHeader";
        }
        return false;
    }
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) {
        if (err_out != nullptr) {
            *err_out = "open(" + path + ") failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    set_fd_nocache_norahead(fd, true);
    if (preallocate && !preallocate_fd(fd, hdr.capacity_bytes, err_out)) {
        ::close(fd);
        return false;
    }
    const ssize_t w = pwrite_all_nocache(
        fd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(V41SegHeader), 0u, err_out);
    if (w != static_cast<ssize_t>(sizeof(V41SegHeader))) {
        ::close(fd);
        return false;
    }
    const bool synced = sync_fd_durable(fd, opt_in_deferred_fsync, err_out);
    ::close(fd);
    return synced;
}

AppendCommitResult append_commit_to_segment(
    int fd,
    const V41SegHeader& hdr,
    uint64_t write_cursor,
    uint64_t prev_commit_off,
    uint64_t commit_seq,
    const std::vector<RawExtentWrite>& extents,
    bool opt_in_deferred_fsync,
    bool do_sync) {
    AppendCommitResult res;
    if (fd < 0 || !is_16k_aligned_val(write_cursor) || write_cursor < kSegHeaderBytes) {
        res.error = "append_commit_to_segment: invalid fd or unaligned write_cursor";
        return res;
    }
    if (extents.empty()) {
        res.error = "append_commit_to_segment: empty extents batch";
        return res;
    }

    uint64_t cursor = write_cursor;
    std::vector<V41ExtentEntry> entries;
    entries.reserve(extents.size());
    uint64_t physical_bytes = 0u;

    for (const auto& ext : extents) {
        const size_t raw_len = ext.payload.size();
        const size_t padded_len = align_up_16k(raw_len);
        if (padded_len == 0u) {
            res.error = "append_commit_to_segment: zero-length extent payload rejected";
            return res;
        }
        AlignedNoCopyBuffer aligned_buf(padded_len);
        if (!aligned_buf.valid()) {
            res.error = "append_commit_to_segment: AlignedNoCopyBuffer alloc failed";
            return res;
        }
        std::memcpy(aligned_buf.data(), ext.payload.data(), raw_len);
        if (padded_len > raw_len) {
            std::memset(aligned_buf.data() + raw_len, 0, padded_len - raw_len);
        }
        const uint32_t crc = crc32c_4way(aligned_buf.data(), padded_len);

        std::string io_err;
        const ssize_t w = pwrite_all_nocache(fd, aligned_buf.data(), padded_len, cursor, &io_err);
        if (w != static_cast<ssize_t>(padded_len)) {
            res.error = "append_commit_to_segment payload write failed: " + io_err;
            return res;
        }

        V41ExtentEntry e{};
        std::memcpy(e.block_hash, ext.block_hash.data(), 32u);
        e.data_off_16k = static_cast<uint32_t>(cursor / kPageAlignBytes);
        e.data_len_16k = static_cast<uint32_t>(padded_len / kPageAlignBytes);
        e.extent_crc32c = crc;
        e.local_rows = ext.local_rows;
        e.plane_kind = static_cast<uint8_t>(ext.plane_kind);
        e.flags = ext.flags;
        e.cum_token_offset = ext.cum_token_offset;
        e.win_start_and_engram = ext.win_start_and_engram;
        e.aux_swa_seg_off = ext.aux_swa_seg_off;
        entries.push_back(e);

        cursor += padded_len;
        physical_bytes += padded_len;
    }

    const uint64_t footer_off = cursor;
    const size_t footer_len = footer_padded_bytes(entries.size());
    const uint32_t footer_len_16k = static_cast<uint32_t>(footer_len / kPageAlignBytes);
    AlignedNoCopyBuffer fbuf(footer_len);
    if (!fbuf.valid()) {
        res.error = "append_commit_to_segment: footer buffer alloc failed";
        return res;
    }
    std::memset(fbuf.data(), 0, footer_len);

    V41CommitFooterHead fhead{};
    fhead.footer_magic = kCommitFooterMagic;
    fhead.seg_id = hdr.seg_id;
    fhead.seg_generation = hdr.seg_generation;
    fhead.commit_seq = commit_seq;
    fhead.prev_commit_off = prev_commit_off;
    fhead.entry_count = static_cast<uint32_t>(entries.size());
    fhead.total_footer_len_16k = footer_len_16k;
    std::memcpy(fbuf.data(), &fhead, sizeof(fhead));

    std::memcpy(
        fbuf.data() + sizeof(fhead),
        entries.data(),
        entries.size() * sizeof(V41ExtentEntry));

    const size_t trailer_rel = footer_len - sizeof(V41CommitTrailer);
    V41CommitTrailer trailer{};
    trailer.trailer_magic = kCommitTrailerMagic;
    trailer.commit_seq = commit_seq;
    trailer.seg_generation = hdr.seg_generation;
    trailer.footer_off_16k = static_cast<uint32_t>(footer_off / kPageAlignBytes);
    trailer.total_footer_len_16k = footer_len_16k;
    trailer.committed_bytes_end = footer_off + footer_len;
    std::memcpy(fbuf.data() + trailer_rel, &trailer, sizeof(trailer));
    trailer.trailer_crc32c = crc32c_4way(
        fbuf.data(), trailer_rel + offsetof(V41CommitTrailer, trailer_crc32c));
    std::memcpy(fbuf.data() + trailer_rel, &trailer, sizeof(trailer));

    std::string io_err;
    const ssize_t fw = pwrite_all_nocache(fd, fbuf.data(), footer_len, footer_off, &io_err);
    if (fw != static_cast<ssize_t>(footer_len)) {
        res.error = "append_commit_to_segment footer write failed: " + io_err;
        return res;
    }
    physical_bytes += footer_len;

    if (do_sync && !sync_fd_durable(fd, opt_in_deferred_fsync, &io_err)) {
        res.error = io_err;
        return res;
    }

    res.ok = true;
    res.commit_seq = commit_seq;
    res.footer_off = footer_off;
    res.new_end_off = footer_off + footer_len;
    res.physical_bytes_written = physical_bytes;
    res.entries = std::move(entries);
    return res;
}

namespace {

bool validate_commit_at_footer(
    int fd,
    const V41SegHeader& hdr,
    uint64_t footer_off,
    uint64_t footer_end,
    bool verify_payload_crc,
    V41CommitFooterHead& out_head,
    V41CommitTrailer& out_trailer,
    std::vector<V41ExtentEntry>& out_entries,
    bool& out_corrupt_seen) {
    if (!is_16k_aligned_val(footer_off) || !is_16k_aligned_val(footer_end)) {
        return false;
    }
    if (footer_off < kSegHeaderBytes || footer_end <= footer_off) {
        return false;
    }
    const uint64_t footer_len = footer_end - footer_off;
    if (footer_len < kPageAlignBytes) {
        return false;
    }
    AlignedNoCopyBuffer fbuf(static_cast<size_t>(footer_len));
    if (!fbuf.valid()) {
        return false;
    }
    if (pread_all_nocache(fd, fbuf.data(), static_cast<size_t>(footer_len), footer_off) !=
        static_cast<ssize_t>(footer_len)) {
        return false;
    }

    V41CommitFooterHead head{};
    std::memcpy(&head, fbuf.data(), sizeof(head));
    const size_t trailer_rel = static_cast<size_t>(footer_len) - sizeof(V41CommitTrailer);
    V41CommitTrailer trailer{};
    std::memcpy(&trailer, fbuf.data() + trailer_rel, sizeof(trailer));

    if (head.footer_magic != kCommitFooterMagic || trailer.trailer_magic != kCommitTrailerMagic) {
        return false;
    }
    if (head.seg_id != hdr.seg_id ||
        head.seg_generation != hdr.seg_generation ||
        trailer.seg_generation != hdr.seg_generation) {
        return false;
    }
    if (head.commit_seq == 0u || head.commit_seq != trailer.commit_seq) {
        out_corrupt_seen = true;
        return false;
    }
    if (head.total_footer_len_16k != trailer.total_footer_len_16k ||
        static_cast<uint64_t>(head.total_footer_len_16k) * kPageAlignBytes != footer_len) {
        out_corrupt_seen = true;
        return false;
    }
    if (static_cast<uint64_t>(trailer.footer_off_16k) * kPageAlignBytes != footer_off ||
        trailer.committed_bytes_end != footer_end) {
        out_corrupt_seen = true;
        return false;
    }
    const size_t min_bytes = sizeof(head) + static_cast<size_t>(head.entry_count) * sizeof(V41ExtentEntry) + sizeof(trailer);
    if (head.entry_count == 0u || min_bytes > footer_len) {
        out_corrupt_seen = true;
        return false;
    }
    const uint32_t expected_crc = crc32c_4way(
        fbuf.data(), trailer_rel + offsetof(V41CommitTrailer, trailer_crc32c));
    if (expected_crc != trailer.trailer_crc32c) {
        out_corrupt_seen = true;
        return false;
    }

    std::vector<V41ExtentEntry> entries(head.entry_count);
    std::memcpy(entries.data(), fbuf.data() + sizeof(head), head.entry_count * sizeof(V41ExtentEntry));
    for (const auto& e : entries) {
        const uint64_t ext_off = static_cast<uint64_t>(e.data_off_16k) * kPageAlignBytes;
        const uint64_t ext_len = static_cast<uint64_t>(e.data_len_16k) * kPageAlignBytes;
        if (ext_off < kSegHeaderBytes || ext_len == 0u || ext_off + ext_len > footer_off) {
            out_corrupt_seen = true;
            return false;
        }
        if (verify_payload_crc) {
            AlignedNoCopyBuffer pbuf(static_cast<size_t>(ext_len));
            if (!pbuf.valid()) {
                out_corrupt_seen = true;
                return false;
            }
            if (pread_all_nocache(fd, pbuf.data(), static_cast<size_t>(ext_len), ext_off) !=
                static_cast<ssize_t>(ext_len)) {
                out_corrupt_seen = true;
                return false;
            }
            const uint32_t actual = crc32c_4way(pbuf.data(), static_cast<size_t>(ext_len));
            if (actual != e.extent_crc32c) {
                out_corrupt_seen = true;
                return false;
            }
        }
    }

    out_head = head;
    out_trailer = trailer;
    out_entries = std::move(entries);
    return true;
}

}  // namespace

RecoveryResult recover_segment_fd(int fd, bool verify_payload_crc, bool truncate_tail) {
    RecoveryResult rr;
    if (fd < 0) {
        rr.error = "recover_segment_fd: invalid fd";
        return rr;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kSegHeaderBytes)) {
        rr.error = "recover_segment_fd: file smaller than V41SegHeader (16 KiB)";
        return rr;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    AlignedNoCopyBuffer hbuf(kSegHeaderBytes);
    if (!hbuf.valid() || pread_all_nocache(fd, hbuf.data(), kSegHeaderBytes, 0u) !=
                             static_cast<ssize_t>(kSegHeaderBytes)) {
        rr.error = "recover_segment_fd: failed to read V41SegHeader";
        return rr;
    }
    V41SegHeader hdr{};
    std::memcpy(&hdr, hbuf.data(), sizeof(hdr));
    if (!verify_seg_header(hdr)) {
        rr.error = "recover_segment_fd: V41SegHeader magic/version/CRC invalid";
        return rr;
    }
    rr.header_valid = true;
    rr.recovered_seg_id = hdr.seg_id;
    rr.recovered_gen = hdr.seg_generation;

    // Scan backward by 16 KiB blocks to locate the highest valid V41CommitTrailer
    uint64_t scan_end = (fsz / kPageAlignBytes) * kPageAlignBytes;
    AlignedNoCopyBuffer tbuf(kPageAlignBytes);
    if (!tbuf.valid()) {
        rr.error = "recover_segment_fd: trailer scan buffer alloc failed";
        return rr;
    }

    bool found_anchor = false;
    uint64_t anchor_footer_off = 0u;
    uint64_t anchor_end_off = kSegHeaderBytes;
    V41CommitFooterHead anchor_head{};
    V41CommitTrailer anchor_trailer{};
    std::vector<V41ExtentEntry> anchor_entries;

    while (scan_end >= kSegHeaderBytes + kPageAlignBytes) {
        const uint64_t page_off = scan_end - kPageAlignBytes;
        if (pread_all_nocache(fd, tbuf.data(), kPageAlignBytes, page_off) !=
            static_cast<ssize_t>(kPageAlignBytes)) {
            break;
        }
        V41CommitTrailer tr{};
        std::memcpy(&tr, tbuf.data() + (kPageAlignBytes - sizeof(V41CommitTrailer)), sizeof(tr));
        if (tr.trailer_magic == kCommitTrailerMagic) {
            const uint64_t f_off = static_cast<uint64_t>(tr.footer_off_16k) * kPageAlignBytes;
            const uint64_t f_len = static_cast<uint64_t>(tr.total_footer_len_16k) * kPageAlignBytes;
            if (f_len >= kPageAlignBytes && f_off >= kSegHeaderBytes && f_off + f_len == scan_end) {
                V41CommitFooterHead cand_head{};
                V41CommitTrailer cand_trailer{};
                std::vector<V41ExtentEntry> cand_entries;
                if (validate_commit_at_footer(
                        fd, hdr, f_off, scan_end, verify_payload_crc,
                        cand_head, cand_trailer, cand_entries, rr.corrupt_rejected)) {
                    found_anchor = true;
                    anchor_footer_off = f_off;
                    anchor_end_off = scan_end;
                    anchor_head = cand_head;
                    anchor_trailer = cand_trailer;
                    anchor_entries = std::move(cand_entries);
                    break;
                }
            } else {
                rr.corrupt_rejected = true;
            }
        }
        scan_end -= kPageAlignBytes;
    }

    if (!found_anchor) {
        rr.ok = true;
        rr.valid_end_off = kSegHeaderBytes;
        if (fsz > kSegHeaderBytes) {
            rr.truncated = true;
            if (truncate_tail) {
                (void)::ftruncate(fd, static_cast<off_t>(kSegHeaderBytes));
            }
        }
        return rr;
    }

    // Chain-back from the valid anchor via prev_commit_off verifying monotonic commit_seq
    struct ChainItem {
        uint64_t commit_seq = 0u;
        uint64_t seg_generation = 0u;
        uint64_t footer_off = 0u;
        std::vector<V41ExtentEntry> entries;
    };
    std::vector<ChainItem> chain;
    chain.push_back({anchor_head.commit_seq, anchor_head.seg_generation, anchor_footer_off, std::move(anchor_entries)});

    uint64_t prev_off = anchor_head.prev_commit_off;
    uint64_t prev_seq = anchor_head.commit_seq;
    while (prev_off != 0u) {
        if (prev_off < kSegHeaderBytes || prev_off >= anchor_footer_off || !is_16k_aligned_val(prev_off)) {
            rr.corrupt_rejected = true;
            break;
        }
        if (pread_all_nocache(fd, tbuf.data(), kPageAlignBytes, prev_off) !=
            static_cast<ssize_t>(kPageAlignBytes)) {
            rr.corrupt_rejected = true;
            break;
        }
        V41CommitFooterHead ph{};
        std::memcpy(&ph, tbuf.data(), sizeof(ph));
        if (ph.footer_magic != kCommitFooterMagic ||
            ph.seg_generation < hdr.seg_generation ||
            ph.seg_id != hdr.seg_id ||
            ph.total_footer_len_16k == 0u ||
            ph.commit_seq >= prev_seq) {
            rr.corrupt_rejected = true;
            break;
        }
        const uint64_t p_end = prev_off + static_cast<uint64_t>(ph.total_footer_len_16k) * kPageAlignBytes;
        V41CommitFooterHead vh{};
        V41CommitTrailer vt{};
        std::vector<V41ExtentEntry> ventries;
        if (!validate_commit_at_footer(
                fd, hdr, prev_off, p_end, verify_payload_crc, vh, vt, ventries, rr.corrupt_rejected)) {
            break;
        }
        prev_seq = vh.commit_seq;
        prev_off = vh.prev_commit_off;
        chain.push_back({vh.commit_seq, vh.seg_generation, p_end - static_cast<uint64_t>(vh.total_footer_len_16k) * kPageAlignBytes, std::move(ventries)});
    }

    std::reverse(chain.begin(), chain.end());
    for (auto& ci : chain) {
        for (const auto& e : ci.entries) {
            rr.extents.push_back({e, ci.commit_seq, ci.seg_generation, ci.footer_off});
        }
    }

    rr.ok = true;
    rr.recovered_seq = anchor_trailer.commit_seq;
    rr.commits_recovered = static_cast<uint64_t>(chain.size());
    rr.valid_end_off = anchor_end_off;
    if (anchor_end_off < fsz) {
        // Preserve F_PREALLOCATE contiguous reservation on clean reopen!
        // Only truncate when corrupt/uncommitted non-zero tail bytes exist.
        bool tail_dirty = rr.corrupt_rejected;
        if (!tail_dirty) {
            const uint64_t scan_chunk = std::min<uint64_t>(kPipelineChunkBytes, fsz - anchor_end_off);
            AlignedNoCopyBuffer zchk(static_cast<size_t>(scan_chunk));
            if (!zchk.valid()) {
                // Fail closed: cannot verify tail is zero-filled, so truncate safely.
                tail_dirty = true;
            } else {
                for (uint64_t off = anchor_end_off; off < fsz && !tail_dirty; off += scan_chunk) {
                    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(scan_chunk, fsz - off));
                    const ssize_t nr = pread_all_nocache(fd, zchk.data(), to_read, off);
                    if (nr != static_cast<ssize_t>(to_read)) {
                        // Fail closed on short read or I/O error.
                        tail_dirty = true;
                        break;
                    }
                    for (ssize_t i = 0; i < nr; ++i) {
                        if (zchk.data()[i] != 0u) {
                            tail_dirty = true;
                            break;
                        }
                    }
                }
            }
        }
        if (tail_dirty) {
            rr.truncated = true;
            if (truncate_tail) {
                (void)::ftruncate(fd, static_cast<off_t>(anchor_end_off));
            }
        }
    }
    return rr;
}

RecoveryResult recover_segment_file(const std::string& path, bool verify_payload_crc, bool truncate_tail) {
    RecoveryResult rr;
    const int fd = ::open(path.c_str(), truncate_tail ? O_RDWR : O_RDONLY);
    if (fd < 0) {
        rr.error = "open(" + path + ") failed: " + std::string(std::strerror(errno));
        return rr;
    }
    set_fd_nocache_norahead(fd, true);
    rr = recover_segment_fd(fd, verify_payload_crc, truncate_tail);
    ::close(fd);
    return rr;
}

// === Burst-aware 0.25 DWPD Token-Bucket Governor ===

DwpdGovernor::DwpdGovernor(uint64_t refill_bps, uint64_t burst_bytes, double physical_wa_factor)
    : refill_bps_(refill_bps),
      burst_bytes_(burst_bytes),
      physical_wa_factor_(physical_wa_factor > 0.0 ? physical_wa_factor : kDefaultPhysicalWaFactor),
      tokens_(static_cast<double>(burst_bytes)),
      last_refill_ns_(steady_now_ns()) {}

void DwpdGovernor::refill_locked() {
    const uint64_t now = steady_now_ns() + synthetic_bonus_ns_;
    if (now <= last_refill_ns_) {
        return;
    }
    const double elapsed_s = static_cast<double>(now - last_refill_ns_) / 1e9;
    last_refill_ns_ = now;
    tokens_ = std::min(static_cast<double>(burst_bytes_), tokens_ + elapsed_s * static_cast<double>(refill_bps_));
}

bool DwpdGovernor::try_consume(uint64_t logical_bytes, bool is_gc, uint32_t active_reads) {
    std::lock_guard<std::mutex> lk(mu_);
    // Read-Before-Write: pause GC strictly behind active demand preads!
    if (is_gc && active_reads > 0u) {
        ++gc_paused_for_reads_;
        return false;
    }
    refill_locked();
    const double physical_cost = std::ceil(static_cast<double>(logical_bytes) * physical_wa_factor_);
    if (tokens_ < physical_cost) {
        ++throttled_events_;
        return false;
    }
    tokens_ -= physical_cost;
    if (is_gc) {
        gc_logical_bytes_ += logical_bytes;
    } else {
        admitted_logical_bytes_ += logical_bytes;
    }
    physical_bytes_debited_ += static_cast<uint64_t>(physical_cost);
    return true;
}

void DwpdGovernor::advance_clock_ms_for_test(uint64_t delta_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    synthetic_bonus_ns_ += delta_ms * 1000000ULL;
    refill_locked();
}

DwpdStats DwpdGovernor::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    DwpdStats s;
    s.refill_bps = refill_bps_;
    s.burst_bytes = burst_bytes_;
    s.physical_wa_factor = physical_wa_factor_;
    s.tokens_available = static_cast<uint64_t>(std::max(0.0, tokens_));
    s.admitted_logical_bytes = admitted_logical_bytes_;
    s.gc_logical_bytes = gc_logical_bytes_;
    s.physical_bytes_debited = physical_bytes_debited_;
    s.throttled_events = throttled_events_;
    s.gc_paused_for_reads = gc_paused_for_reads_;
    return s;
}

// === vllm#53298 RepairCoordinator ===

RewindDecision RepairCoordinator::enter_repairing_prefix(
    const std::string& request_id,
    uint64_t confirmed_pos,
    uint64_t kept_tokens,
    const Hash256& failed_block_hash,
    uint64_t last_valid_verified_block,
    bool has_valid_verified_block,
    uint64_t valid_prefix_blocks) {
    std::lock_guard<std::mutex> lk(mu_);
    RewindDecision d;
    d.state = RepairState::kRepairingPrefix;
    d.confirmed_pos = confirmed_pos;
    d.kept_tokens = kept_tokens;
    d.rewind_target_tokens = std::min(confirmed_pos, kept_tokens);
    d.failed_block_hash = failed_block_hash;
    d.last_valid_verified_block = has_valid_verified_block ? last_valid_verified_block : 0u;
    d.has_valid_verified_block = has_valid_verified_block;
    d.valid_prefix_blocks = valid_prefix_blocks;
    active_[request_id] = d;
    quarantined_[failed_block_hash] = quarantined_[failed_block_hash] + 1u;
    ++total_rewinds_;
    return d;
}

bool RepairCoordinator::complete_repair(const std::string& request_id) {
    std::lock_guard<std::mutex> lk(mu_);
    return active_.erase(request_id) > 0u;
}

RepairState RepairCoordinator::get_state(const std::string& request_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = active_.find(request_id);
    if (it == active_.end()) {
        return RepairState::kNormal;
    }
    return it->second.state;
}

bool RepairCoordinator::is_quarantined(const Hash256& block_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    return quarantined_.find(block_hash) != quarantined_.end();
}

uint64_t RepairCoordinator::total_rewinds() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_rewinds_;
}

std::vector<RewindDecision> RepairCoordinator::active_repairs() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<RewindDecision> out;
    out.reserve(active_.size());
    for (const auto& kv : active_) {
        out.push_back(kv.second);
    }
    return out;
}

// === V41ReadPool (8T GIL-free POSIX pool at QOS_CLASS_USER_INITIATED + IOPOL_IMPORTANT) ===

V41ReadPool::V41ReadPool(size_t num_threads) {
    const size_t n = std::max<size_t>(1u, num_threads);
    worker_qos_.assign(n, 0u);
    worker_iopol_.assign(n, -1);
    threads_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        threads_.emplace_back([this, i]() { worker_loop(i); });
    }
    // Wait briefly until all workers have published their QoS class / iopolicy
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        bool ready = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint32_t q : worker_qos_) {
                if (q == 0u) {
                    ready = false;
                    break;
                }
            }
        }
        if (ready) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

V41ReadPool::~V41ReadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

std::vector<uint32_t> V41ReadPool::worker_qos_classes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return worker_qos_;
}

std::vector<int> V41ReadPool::worker_iopolicies() const {
    std::lock_guard<std::mutex> lk(mu_);
    return worker_iopol_;
}

void V41ReadPool::worker_loop(size_t worker_id) {
    std::atomic<uint32_t> qos_obs{0u};
    std::atomic<int> iopol_obs{-1};
    apply_thread_qos_and_iopol(/*is_demand_reader=*/true, qos_obs, iopol_obs);
    {
        std::lock_guard<std::mutex> lk(mu_);
        worker_qos_[worker_id] = qos_obs.load(std::memory_order_acquire);
        worker_iopol_[worker_id] = iopol_obs.load(std::memory_order_acquire);
    }

    while (true) {
        std::shared_ptr<BatchState> batch;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) || !batch_queue_.empty();
            });
            if (batch_queue_.empty()) {
                if (stop_.load(std::memory_order_acquire)) {
                    return;
                }
                continue;
            }
            batch = batch_queue_.front();
        }

        // Per-batch shared_ptr isolation eliminates cross-batch and epoch-exit races!
        const size_t total = batch->tasks.size();
        while (true) {
            const size_t idx = batch->next_task.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= total) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!batch_queue_.empty() && batch_queue_.front() == batch) {
                    batch_queue_.pop_front();
                }
                break;
            }
            const ChunkTask task = batch->tasks[idx];
            active_inflight_.fetch_add(1u, std::memory_order_acq_rel);
            std::string io_err;
            const ssize_t r = pread_all_nocache(task.fd, task.dst, static_cast<size_t>(task.length), task.file_off, &io_err);
            uint32_t crc = 0u;
            bool ok = (r == static_cast<ssize_t>(task.length));
            if (ok) {
                // Pipelined inline 4-way interleaved ARMv8 CRC32CX while 4 MiB chunk is L2/SLC hot!
                crc = crc32c_4way(task.dst, static_cast<size_t>(task.length));
            } else if (io_err.empty()) {
                io_err = "short pread";
            }
            active_inflight_.fetch_sub(1u, std::memory_order_acq_rel);

            {
                std::lock_guard<std::mutex> lk_done(batch->done_mu);
                batch->chunk_crcs[idx] = crc;
                batch->chunk_ok[idx] = ok ? 1u : 0u;
                if (!ok) {
                    batch->chunk_errs[idx] = std::move(io_err);
                }
                if (--batch->pending_chunks == 0u) {
                    batch->done_cv.notify_one();
                }
            }
        }
    }
}

ReadBatchResult V41ReadPool::execute_batch(const std::vector<ReadExtentJob>& jobs) {
    ReadBatchResult res;
    if (jobs.empty()) {
        res.ok = true;
        return res;
    }

    // NP-11-compliant pipelined chunking:
    //   - Never emit a < 2 MiB trailing split when total extent >= 2 MiB
    //     (e.g., 5.625 MiB splits cleanly as 2.8125 MiB + 2.8125 MiB, never 4 + 1.625 MiB!).
    std::vector<ChunkTask> new_tasks;
    std::vector<std::pair<size_t, size_t>> job_ranges;
    job_ranges.reserve(jobs.size());
    uint64_t min_chunk = UINT64_MAX;

    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto& job = jobs[j];
        const size_t start_idx = new_tasks.size();
        if (job.dst == nullptr || job.fd < 0 || job.length == 0u) {
            res.ok = false;
            res.io_failures = 1u;
            res.failed_block_index = job.block_index;
            res.failed_block_hash = job.block_hash;
            res.error = "execute_batch: invalid job descriptor";
            return res;
        }
        uint64_t pos = 0u;
        while (pos < job.length) {
            const uint64_t rem = job.length - pos;
            uint64_t chunk = rem;
            if (rem > kPipelineChunkBytes) {
                const uint64_t tail_after = rem - kPipelineChunkBytes;
                if (tail_after < kNp11MinCoalesceBytes) {
                    // Split remaining bytes into two balanced >= 2 MiB page-aligned chunks
                    const uint64_t half = align_up_16k(rem / 2u);
                    chunk = (half >= kNp11MinCoalesceBytes && (rem - half) >= kNp11MinCoalesceBytes)
                                ? half
                                : rem;
                } else {
                    chunk = kPipelineChunkBytes;
                }
            }
            ChunkTask t;
            t.job_idx = j;
            t.fd = job.fd;
            t.file_off = job.file_off + pos;
            t.length = chunk;
            t.rel_off = pos;
            t.dst = job.dst + pos;
            min_chunk = std::min(min_chunk, chunk);
            new_tasks.push_back(t);
            pos += chunk;
        }
        job_ranges.push_back({start_idx, new_tasks.size()});
    }
    res.chunk_count = static_cast<uint64_t>(new_tasks.size());
    res.min_chunk_bytes = (min_chunk == UINT64_MAX) ? 0u : min_chunk;
    last_chunk_count_.store(res.chunk_count, std::memory_order_release);
    last_min_chunk_bytes_.store(res.min_chunk_bytes, std::memory_order_release);

    auto batch = std::make_shared<BatchState>();
    const size_t n_chunks = new_tasks.size();
    batch->tasks = std::move(new_tasks);
    batch->chunk_crcs.assign(n_chunks, 0u);
    batch->chunk_ok.assign(n_chunks, 0u);
    batch->chunk_errs.assign(n_chunks, std::string());
    batch->pending_chunks = n_chunks;

    {
        std::lock_guard<std::mutex> lk(mu_);
        batch_queue_.push_back(batch);
    }
    cv_.notify_all();

    {
        std::unique_lock<std::mutex> lk_done(batch->done_mu);
        batch->done_cv.wait(lk_done, [&]() { return batch->pending_chunks == 0u; });
    }

    res.computed_crcs.assign(jobs.size(), 0u);
    res.job_ok.assign(jobs.size(), 0u);
    bool first_fail_recorded = false;
    uint64_t last_good_blk = 0u;
    bool have_good_blk = false;
    uint64_t valid_prefix = 0u;

    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto [s, e] = job_ranges[j];
        bool job_ok = true;
        uint32_t combined = 0u;
        for (size_t k = s; k < e; ++k) {
            if (batch->chunk_ok[k] == 0u) {
                job_ok = false;
                ++res.io_failures;
                if (!first_fail_recorded) {
                    first_fail_recorded = true;
                    res.failed_block_index = jobs[j].block_index;
                    res.failed_block_hash = jobs[j].block_hash;
                    res.error = batch->chunk_errs[k];
                }
                break;
            }
            combined = (k == s)
                           ? batch->chunk_crcs[k]
                           : crc32c_combine(combined, batch->chunk_crcs[k], static_cast<size_t>(batch->tasks[k].length));
        }
        if (!job_ok) {
            continue;
        }
        res.computed_crcs[j] = combined;
        if (jobs[j].verify_crc && combined != jobs[j].expected_crc32c) {
            ++res.crc_failures;
            if (!first_fail_recorded) {
                first_fail_recorded = true;
                res.failed_block_index = jobs[j].block_index;
                res.failed_block_hash = jobs[j].block_hash;
                res.error = "CRC32CX mismatch on block_index=" + std::to_string(jobs[j].block_index);
            }
            continue;
        }
        res.bytes_read += jobs[j].length;
        res.job_ok[j] = 1u;
        ++res.jobs_completed;
        if (!first_fail_recorded) {
            last_good_blk = jobs[j].block_index;
            have_good_blk = true;
            ++valid_prefix;
        }
    }

    res.last_valid_verified_block = have_good_blk ? last_good_blk : 0u;
    res.has_valid_verified_block = have_good_blk;
    res.valid_prefix_blocks = valid_prefix;
    res.ok = (res.crc_failures == 0u && res.io_failures == 0u);
    return res;
}

// === V41KvArena ===

RingClass V41KvArena::ring_class_for_plane(PlaneKind kind) noexcept {
    switch (kind) {
        case PlaneKind::kWinRingRaw:
        case PlaneKind::kPartialsEngramTip:
            return RingClass::kSwaSnapshot;
        case PlaneKind::kUndoNm1:
            return RingClass::kHotTip;
        default:
            return RingClass::kColdPrefix;
    }
}

V41KvArena::V41KvArena(const V41ArenaConfig& cfg)
    : cfg_(cfg),
      dwpd_(cfg.dwpd_refill_bps, cfg.dwpd_burst_bytes, cfg.physical_wa_factor),
      read_pool_(cfg.read_pool_threads) {
    if (cfg_.dir_path.empty()) {
        throw std::invalid_argument("V41KvArena: dir_path must be non-empty");
    }
    cfg_.segment_capacity_bytes = align_up_16k(std::max<uint64_t>(cfg_.segment_capacity_bytes, kPageAlignBytes * 8u));
    fs::create_directories(cfg_.dir_path);

    recover_all();

    writer_thread_ = std::thread([this]() { writer_loop(); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (writer_qos_.load(std::memory_order_acquire) == 0u &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

V41KvArena::SegmentState::~SegmentState() {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

V41KvArena::~V41KvArena() {
    close();
}

void V41KvArena::close() {
    std::lock_guard<std::mutex> close_lk(close_mu_);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (closed_) {
            return;
        }
        closed_ = true;
    }
    (void)flush(nullptr);
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        writer_stop_ = true;
    }
    q_cv_.notify_all();
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }
    std::unordered_map<uint64_t, std::shared_ptr<SegmentState>> retired;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        retired.swap(segments_);
        index_.clear();
    }
    // Dropping retired outside state_mu_ closes each fd only after all in-flight
    // get_extents_pipelined() shared_ptr holders finish pread().
}

namespace {

bool header_matches_config(const V41SegHeader& hdr, const V41ArenaConfig& cfg) noexcept {
    if (hdr.block_size != cfg.block_size ||
        hdr.cache_schema_ver != cfg.cache_schema_ver ||
        hdr.hash_version != cfg.hash_version ||
        hdr.quant_mode != cfg.quant_mode ||
        hdr.numerics_flags != cfg.numerics_flags) {
        return false;
    }
    for (size_t i = 0; i < 4u; ++i) {
        if (hdr.layer_ratios[i] != cfg.layer_ratios[i]) {
            return false;
        }
    }
    if (std::memcmp(hdr.weight_sha256_256b, cfg.weight_sha256.data(), 32u) != 0 ||
        std::memcmp(hdr.quant_mode_sha256, cfg.quant_mode_sha256.data(), 32u) != 0 ||
        std::memcmp(hdr.lora_sig_sha256, cfg.lora_sig_sha256.data(), 32u) != 0 ||
        std::memcmp(hdr.cache_layout_sha256, cfg.cache_layout_sha256.data(), 32u) != 0) {
        return false;
    }
    return true;
}

}  // namespace

uint64_t V41KvArena::recover_all() {
    std::lock_guard<std::mutex> lk(state_mu_);
    // Dropping the map releases arena ownership without closing fds still pinned
    // by concurrent get_extents_pipelined() readers holding shared_ptr<SegmentState>.
    segments_.clear();
    index_.clear();

    uint64_t recovered_extents = 0u;
    uint64_t max_seg_id = 0u;
    uint64_t max_seq = 0u;

    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cfg_.dir_path, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".v41a") {
            continue;
        }
        const std::string p = entry.path().string();
        const int fd = ::open(p.c_str(), O_RDWR);
        if (fd < 0) {
            continue;
        }
        set_fd_nocache_norahead(fd, true);
        AlignedNoCopyBuffer hbuf(kSegHeaderBytes);
        if (!hbuf.valid() || pread_all_nocache(fd, hbuf.data(), kSegHeaderBytes, 0u) !=
                                 static_cast<ssize_t>(kSegHeaderBytes)) {
            ::close(fd);
            continue;
        }
        V41SegHeader hdr{};
        std::memcpy(&hdr, hbuf.data(), sizeof(hdr));
        if (!verify_seg_header(hdr)) {
            recovery_corrupt_rejected_.fetch_add(1u, std::memory_order_relaxed);
            ::close(fd);
            continue;
        }
        if (!header_matches_config(hdr, cfg_)) {
            // Foreign-model or mismatched-namespace segment: skip without unlinking!
            recovery_namespace_mismatches_.fetch_add(1u, std::memory_order_relaxed);
            ::close(fd);
            continue;
        }
        const RecoveryResult rr = recover_segment_fd(fd, /*verify_payload_crc=*/true, /*truncate_tail=*/true);
        if (!rr.ok) {
            recovery_corrupt_rejected_.fetch_add(1u, std::memory_order_relaxed);
            ::close(fd);
            continue;
        }
        if (rr.truncated) {
            recovery_truncations_.fetch_add(1u, std::memory_order_relaxed);
        }
        if (rr.corrupt_rejected) {
            recovery_corrupt_rejected_.fetch_add(1u, std::memory_order_relaxed);
        }

        auto st = std::make_shared<SegmentState>();
        st->seg_id = hdr.seg_id;
        st->seg_generation = hdr.seg_generation;
        st->ring_class = static_cast<RingClass>(hdr.ring_class);
        std::memcpy(st->tenant_id.data(), hdr.tenant_id_sha256, 32u);
        st->path = p;
        st->fd = fd;
        st->header = hdr;
        st->write_cursor = rr.valid_end_off;
        st->prev_commit_off = rr.extents.empty() ? 0u : rr.extents.back().footer_off;

        max_seg_id = std::max(max_seg_id, hdr.seg_id);
        max_seq = std::max(max_seq, rr.recovered_seq);

        for (const auto& re : rr.extents) {
            ExtentKey ek;
            std::memcpy(ek.hash.data(), re.entry.block_hash, 32u);
            ek.plane = re.entry.plane_kind;
            IndexLoc loc;
            loc.seg_id = hdr.seg_id;
            loc.data_off = static_cast<uint64_t>(re.entry.data_off_16k) * kPageAlignBytes;
            loc.data_len = static_cast<uint64_t>(re.entry.data_len_16k) * kPageAlignBytes;
            loc.extent_crc32c = re.entry.extent_crc32c;
            loc.local_rows = re.entry.local_rows;
            loc.cum_token_offset = re.entry.cum_token_offset;
            loc.flags = re.entry.flags;
            loc.win_start_and_engram = re.entry.win_start_and_engram;
            loc.tenant_id = st->tenant_id;
            index_[ek] = loc;
            ++recovered_extents;
        }
        segments_[st->seg_id] = std::move(st);
    }
    next_seg_id_ = std::max(next_seg_id_, max_seg_id + 1u);
    next_commit_seq_ = std::max(next_commit_seq_, max_seq + 1u);
    return recovered_extents;
}

V41KvArena::SegmentState* V41KvArena::ensure_active_segment_locked(
    RingClass rc,
    const Hash256& tenant_id,
    size_t needed_bytes,
    std::string* err_out) {
    for (auto& kv : segments_) {
        SegmentState* s = kv.second.get();
        if (s != nullptr && s->fd >= 0 && s->ring_class == rc && s->tenant_id == tenant_id &&
            s->write_cursor + needed_bytes <= s->header.capacity_bytes) {
            return s;
        }
    }
    const uint64_t seg_id = next_seg_id_++;
    const uint64_t seg_cap = std::max<uint64_t>(
        cfg_.segment_capacity_bytes, align_up_16k(kSegHeaderBytes + needed_bytes));
    const V41SegHeader hdr = make_seg_header(
        seg_id,
        /*seg_generation=*/1u,
        seg_cap,
        rc,
        cfg_.block_size,
        cfg_.cache_schema_ver,
        cfg_.hash_version,
        cfg_.quant_mode,
        cfg_.numerics_flags,
        cfg_.layer_ratios,
        cfg_.weight_sha256,
        cfg_.quant_mode_sha256,
        cfg_.lora_sig_sha256,
        tenant_id,
        cfg_.cache_layout_sha256,
        /*enc_mode=*/0u);
    const std::string path = (fs::path(cfg_.dir_path) / format_seg_filename(rc, tenant_id, seg_id)).string();
    if (!create_segment_file(path, hdr, cfg_.preallocate, cfg_.opt_in_deferred_fsync, err_out)) {
        return nullptr;
    }
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) {
        if (err_out != nullptr) {
            *err_out = "open created segment failed: " + std::string(std::strerror(errno));
        }
        return nullptr;
    }
    set_fd_nocache_norahead(fd, true);
    auto st = std::make_shared<SegmentState>();
    st->seg_id = seg_id;
    st->seg_generation = 1u;
    st->ring_class = rc;
    st->tenant_id = tenant_id;
    st->path = path;
    st->fd = fd;
    st->header = hdr;
    st->write_cursor = kSegHeaderBytes;
    st->prev_commit_off = 0u;
    SegmentState* raw = st.get();
    segments_[seg_id] = std::move(st);
    return raw;
}

void V41KvArena::writer_loop() {
    apply_thread_qos_and_iopol(/*is_demand_reader=*/false, writer_qos_, writer_iopol_);

    while (true) {
        std::vector<PendingTask> batch;
        bool need_flush_notify = false;
        uint64_t flush_target_gen = 0u;

        {
            std::unique_lock<std::mutex> lk(q_mu_);
            if (queue_.empty()) {
                if (writer_stop_) {
                    return;
                }
                if (flush_requested_) {
                    flushed_gen_ = enqueued_gen_;
                    flush_requested_ = false;
                    q_flushed_cv_.notify_all();
                }
                q_cv_.wait(lk, [&]() {
                    return writer_stop_ || !queue_.empty() || flush_requested_;
                });
                if (queue_.empty()) {
                    if (flush_requested_) {
                        flushed_gen_ = enqueued_gen_;
                        flush_requested_ = false;
                        q_flushed_cv_.notify_all();
                    }
                    if (writer_stop_) {
                        return;
                    }
                    continue;
                }
            }

            // Coalesce up to 64 MiB / K=8 tasks / 75 ms max age before issuing ONE F_FULLFSYNC!
            const auto max_wait = std::chrono::milliseconds(cfg_.group_commit_max_age_ms);
            const auto deadline = std::chrono::steady_clock::now() + max_wait;
            while (!writer_stop_ && !flush_requested_ &&
                   queued_bytes_ < cfg_.group_commit_max_bytes &&
                   queue_.size() < cfg_.group_commit_max_tasks) {
                if (q_cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
                    break;
                }
            }

            while (!queue_.empty()) {
                batch.push_back(std::move(queue_.front()));
                queued_bytes_ -= batch.back().extent.payload.size();
                queue_.pop_front();
            }
            flush_target_gen = enqueued_gen_;
            if (flush_requested_) {
                need_flush_notify = true;
                flush_requested_ = false;
            }
        }

        if (!batch.empty()) {
            std::string err;
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                commit_batch_locked(batch, &err);
            }
            if (!err.empty()) {
                std::lock_guard<std::mutex> qlk(q_mu_);
                last_writer_error_ = err;
            }
        }

        {
            std::lock_guard<std::mutex> qlk(q_mu_);
            flushed_gen_ = std::max(flushed_gen_, flush_target_gen);
            if (need_flush_notify || queue_.empty()) {
                q_flushed_cv_.notify_all();
            }
        }
    }
}

void V41KvArena::commit_batch_locked(std::vector<PendingTask>& batch, std::string* err_out) {
    // Group tasks by (ring_class, tenant_id) so each segment carries a single namespace/tenant!
    struct GroupKey {
        uint8_t rc = 0u;
        Hash256 tenant{};
        bool operator==(const GroupKey& o) const noexcept { return rc == o.rc && tenant == o.tenant; }
    };
    struct GroupKeyHasher {
        size_t operator()(const GroupKey& g) const noexcept {
            return Hash256Hasher{}(g.tenant) ^ (static_cast<size_t>(g.rc) * 0x9E3779B9u);
        }
    };
    std::unordered_map<GroupKey, std::vector<RawExtentWrite>, GroupKeyHasher> groups;
    for (auto& task : batch) {
        GroupKey gk{static_cast<uint8_t>(task.ring_class), task.tenant_id};
        groups[gk].push_back(std::move(task.extent));
    }

    for (auto& [gk, exts] : groups) {
        size_t logical_bytes = 0u;
        size_t padded_payload = 0u;
        for (const auto& e : exts) {
            logical_bytes += e.payload.size();
            padded_payload += align_up_16k(e.payload.size());
        }
        const size_t total_needed = padded_payload + footer_padded_bytes(exts.size());
        if (!dwpd_.try_consume(logical_bytes, /*is_gc=*/false, read_pool_.active_pread_inflight())) {
            if (err_out != nullptr && err_out->empty()) {
                *err_out = "DWPD token bucket exhausted; commit dropped without blocking decode";
            }
            continue;
        }
        SegmentState* seg = ensure_active_segment_locked(
            static_cast<RingClass>(gk.rc), gk.tenant, total_needed, err_out);
        if (seg == nullptr) {
            continue;
        }
        const uint64_t seq = next_commit_seq_++;
        const AppendCommitResult acr = append_commit_to_segment(
            seg->fd, seg->header, seg->write_cursor, seg->prev_commit_off, seq,
            exts, cfg_.opt_in_deferred_fsync, /*do_sync=*/true);
        if (!acr.ok) {
            if (err_out != nullptr && err_out->empty()) {
                *err_out = acr.error;
            }
            continue;
        }
        seg->write_cursor = acr.new_end_off;
        seg->prev_commit_off = acr.footer_off;
        sync_barriers_.fetch_add(1u, std::memory_order_relaxed);
        if (!cfg_.opt_in_deferred_fsync) {
            fullfsync_barriers_.fetch_add(1u, std::memory_order_relaxed);
        }
        committed_batches_.fetch_add(1u, std::memory_order_relaxed);
        bytes_written_logical_.fetch_add(logical_bytes, std::memory_order_relaxed);
        bytes_written_physical_.fetch_add(acr.physical_bytes_written, std::memory_order_relaxed);

        for (const auto& e : acr.entries) {
            ExtentKey ek;
            std::memcpy(ek.hash.data(), e.block_hash, 32u);
            ek.plane = e.plane_kind;
            IndexLoc loc;
            loc.seg_id = seg->seg_id;
            loc.data_off = static_cast<uint64_t>(e.data_off_16k) * kPageAlignBytes;
            loc.data_len = static_cast<uint64_t>(e.data_len_16k) * kPageAlignBytes;
            loc.extent_crc32c = e.extent_crc32c;
            loc.local_rows = e.local_rows;
            loc.cum_token_offset = e.cum_token_offset;
            loc.flags = e.flags;
            loc.win_start_and_engram = e.win_start_and_engram;
            loc.tenant_id = gk.tenant;
            index_[ek] = loc;
        }
    }
}

bool V41KvArena::put_extent(
    const Hash256& block_hash,
    PlaneKind plane_kind,
    const uint8_t* data,
    size_t len,
    uint16_t local_rows,
    uint32_t cum_token_offset,
    uint8_t flags,
    uint32_t win_start_and_engram,
    const Hash256* tenant_override) {
    if (data == nullptr || len == 0u) {
        return false;
    }
    PendingTask task;
    task.ring_class = ring_class_for_plane(plane_kind);
    task.tenant_id = (tenant_override != nullptr) ? *tenant_override : cfg_.tenant_id_sha256;
    task.extent.block_hash = block_hash;
    task.extent.plane_kind = plane_kind;
    task.extent.local_rows = local_rows;
    task.extent.cum_token_offset = cum_token_offset;
    task.extent.flags = flags;
    task.extent.win_start_and_engram = win_start_and_engram;
    task.extent.payload.assign(data, data + len);

    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (writer_stop_) {
            return false;
        }
        queued_bytes_ += len;
        queue_.push_back(std::move(task));
        ++enqueued_gen_;
    }
    q_cv_.notify_one();
    return true;
}

bool V41KvArena::put_swa_snapshot(
    const Hash256& block_hash,
    const SwaSnapshotData& snap,
    const Hash256* tenant_override) {
    // Fail-closed RT2-D4-01 invariant: NEVER silently fill {-1, -1, -1} when token_count > 0!
    if (snap.token_count > 0u && !snap.has_engram_hist) {
        return false;
    }
    if (snap.has_odd_partials && snap.partials.size() != kOddPartialsBytes) {
        return false;
    }
    if (snap.win_ring.empty() && snap.token_count > 0u) {
        return false;
    }

    V41BoundaryMeta meta{};
    meta.magic = kWinRingSnapMagic;
    meta.schema_ver = kSwaSchemaVer;
    meta.flags = kBndFlagCommittedOnly;
    if (!snap.win_ring.empty()) {
        meta.flags = static_cast<uint16_t>(meta.flags | kBndFlagHasWinRing);
    }
    if (snap.has_odd_partials) {
        meta.flags = static_cast<uint16_t>(meta.flags | kBndFlagHasOddPartials);
    }
    if (snap.has_engram_hist) {
        meta.flags = static_cast<uint16_t>(meta.flags | kBndFlagHasEngramHist);
    }
    if (snap.vlm_image_mask) {
        meta.flags = static_cast<uint16_t>(meta.flags | kBndFlagVlmImageMask);
    }
    meta.token_count = snap.token_count;
    meta.win_len = snap.win_len;
    for (size_t i = 0; i < 3u; ++i) {
        meta.engram_hist[i] = snap.engram_hist[i];
    }
    meta.win_ring_crc32c = crc32c_4way(snap.win_ring.data(), snap.win_ring.size());
    finalize_boundary_meta_crc(meta);

    // Pack [V41BoundaryMeta (64 B) | uint32 win_ring_len | uint32 partials_len | win_ring | partials]
    const uint32_t wr_len = static_cast<uint32_t>(snap.win_ring.size());
    const uint32_t pt_len = static_cast<uint32_t>(snap.partials.size());
    std::vector<uint8_t> packed(sizeof(meta) + 8u + wr_len + pt_len, 0u);
    std::memcpy(packed.data(), &meta, sizeof(meta));
    std::memcpy(packed.data() + sizeof(meta), &wr_len, 4u);
    std::memcpy(packed.data() + sizeof(meta) + 4u, &pt_len, 4u);
    if (wr_len > 0u) {
        std::memcpy(packed.data() + sizeof(meta) + 8u, snap.win_ring.data(), wr_len);
    }
    if (pt_len > 0u) {
        std::memcpy(packed.data() + sizeof(meta) + 8u + wr_len, snap.partials.data(), pt_len);
    }
    uint8_t eflags = kExtentFlagCommittedTip;
    if (snap.has_odd_partials) {
        eflags = static_cast<uint8_t>(eflags | kExtentFlagHasOddPartial);
    }
    if (snap.vlm_image_mask) {
        eflags = static_cast<uint8_t>(eflags | kExtentFlagVlmImageMask);
    }
    const uint32_t ws_eng = (static_cast<uint32_t>(snap.token_count & 127u)) |
                            (snap.has_engram_hist ? (1u << 7u) : 0u);
    return put_extent(
        block_hash, PlaneKind::kWinRingRaw, packed.data(), packed.size(),
        snap.win_len, snap.token_count, eflags, ws_eng, tenant_override);
}

bool V41KvArena::put_undo_nm1(
    const Hash256& block_hash,
    const UndoNm1Data& undo,
    const Hash256* tenant_override) {
    if (undo.source_token_count == 0u || undo.target_token_count != undo.source_token_count - 1u) {
        return false;
    }
    if (undo.has_evicted_row && undo.source_token_count < 129u) {
        return false;
    }
    if (undo.has_evicted_row && undo.evicted_row.size() != kWinRingRowBytes) {
        return false;
    }
    if (undo.has_odd_partials && undo.odd_partials.size() != kOddPartialsBytes) {
        return false;
    }
    const size_t payload_sz = undo.evicted_row.size() + undo.odd_partials.size();
    std::vector<uint8_t> packed(sizeof(V41ExactUndoHeader) + payload_sz, 0u);
    size_t off = sizeof(V41ExactUndoHeader);
    if (!undo.evicted_row.empty()) {
        std::memcpy(packed.data() + off, undo.evicted_row.data(), undo.evicted_row.size());
        off += undo.evicted_row.size();
    }
    if (!undo.odd_partials.empty()) {
        std::memcpy(packed.data() + off, undo.odd_partials.data(), undo.odd_partials.size());
    }

    V41ExactUndoHeader hdr{};
    hdr.magic = kExactUndoMagic;
    hdr.schema_ver = kSwaSchemaVer;
    if (undo.has_evicted_row) {
        hdr.flags = static_cast<uint16_t>(hdr.flags | kUndoFlagHasEvictedRow);
        const uint32_t ev_pos = undo.source_token_count - 129u;
        hdr.evicted_abs_pos = ev_pos;
        hdr.evicted_ring_slot = ev_pos & 127u;
    } else {
        hdr.evicted_abs_pos = 0xFFFFFFFFu;
        hdr.evicted_ring_slot = 0xFFFFFFFFu;
    }
    if (undo.has_odd_partials) {
        hdr.flags = static_cast<uint16_t>(hdr.flags | kUndoFlagHasOddPartials);
    }
    hdr.source_token_count = undo.source_token_count;
    hdr.target_token_count = undo.target_token_count;
    for (size_t i = 0; i < 3u; ++i) {
        hdr.engram_hist_nm1[i] = undo.engram_hist_nm1[i];
    }
    hdr.payload_bytes = static_cast<uint32_t>(payload_sz);
    hdr.payload_crc32c = crc32c_4way(packed.data() + sizeof(hdr), payload_sz);
    finalize_undo_header_crc(hdr);
    std::memcpy(packed.data(), &hdr, sizeof(hdr));

    return put_extent(
        block_hash, PlaneKind::kUndoNm1, packed.data(), packed.size(),
        1u, undo.target_token_count, kExtentFlagCommittedTip, (1u << 7u), tenant_override);
}

bool V41KvArena::flush(std::string* err_out) {
    uint64_t target = 0u;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        target = enqueued_gen_;
        if (flushed_gen_ >= target && queue_.empty()) {
            if (!last_writer_error_.empty()) {
                if (err_out != nullptr) {
                    *err_out = last_writer_error_;
                }
                return false;
            }
            return true;
        }
        flush_requested_ = true;
        last_writer_error_.clear();
    }
    q_cv_.notify_one();

    {
        std::unique_lock<std::mutex> lk(q_mu_);
        q_flushed_cv_.wait(lk, [&]() {
            return (flushed_gen_ >= target && queue_.empty()) || writer_stop_;
        });
        if (!last_writer_error_.empty()) {
            if (err_out != nullptr) {
                *err_out = last_writer_error_;
            }
            return false;
        }
    }
    return true;
}

bool V41KvArena::has_extent(const Hash256& block_hash, PlaneKind plane_kind) const {
    std::lock_guard<std::mutex> lk(state_mu_);
    ExtentKey ek{block_hash, static_cast<uint8_t>(plane_kind)};
    return index_.find(ek) != index_.end();
}

std::vector<ReadBlockResult> V41KvArena::get_extents_pipelined(
    const std::vector<std::pair<Hash256, PlaneKind>>& keys,
    const std::string& request_id,
    uint64_t confirmed_pos,
    uint64_t kept_tokens) {
    std::vector<ReadBlockResult> results(keys.size());
    if (keys.empty()) {
        return results;
    }

    struct Prep {
        size_t out_idx = 0u;
        IndexLoc loc{};
        std::shared_ptr<SegmentState> pinned_seg;
        AlignedNoCopyBuffer buf;
    };
    std::vector<Prep> preps;
    std::vector<ReadExtentJob> jobs;
    preps.reserve(keys.size());
    jobs.reserve(keys.size());

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (size_t i = 0; i < keys.size(); ++i) {
            ExtentKey ek{keys[i].first, static_cast<uint8_t>(keys[i].second)};
            const auto it = index_.find(ek);
            if (it == index_.end()) {
                results[i].error = "extent not found in V41KvArena index";
                continue;
            }
            const auto seg_it = segments_.find(it->second.seg_id);
            if (seg_it == segments_.end() || !seg_it->second || seg_it->second->fd < 0) {
                results[i].error = "segment missing or closed";
                continue;
            }
            AlignedNoCopyBuffer buf(static_cast<size_t>(it->second.data_len));
            if (!buf.valid()) {
                results[i].error = "AlignedNoCopyBuffer alloc failed";
                continue;
            }
            // Pin SegmentState via shared_ptr across execute_batch so concurrent
            // evict_tenant()/recover_all()/close() cannot close/reuse the fd mid-pread().
            std::shared_ptr<SegmentState> pinned = seg_it->second;
            ReadExtentJob job;
            job.fd = pinned->fd;
            job.file_off = it->second.data_off;
            job.length = it->second.data_len;
            job.expected_crc32c = it->second.extent_crc32c;
            job.verify_crc = true;
            job.dst = buf.data();
            job.block_hash = keys[i].first;
            job.block_index = static_cast<uint64_t>(i);
            jobs.push_back(job);
            preps.push_back({i, it->second, std::move(pinned), std::move(buf)});
        }
    }

    if (jobs.empty()) {
        return results;
    }

    const ReadBatchResult br = read_pool_.execute_batch(jobs);
    bytes_read_.fetch_add(br.bytes_read, std::memory_order_relaxed);
    crc_failures_.fetch_add(br.crc_failures, std::memory_order_relaxed);

    for (size_t p = 0; p < preps.size(); ++p) {
        const size_t oi = preps[p].out_idx;
        const bool this_job_ok = br.job_ok.size() > p && br.job_ok[p] != 0u;
        results[oi].cum_token_offset = preps[p].loc.cum_token_offset;
        results[oi].local_rows = preps[p].loc.local_rows;
        results[oi].plane_kind = static_cast<uint8_t>(keys[oi].second);
        results[oi].flags = preps[p].loc.flags;
        if (this_job_ok) {
            results[oi].ok = true;
            results[oi].payload.assign(
                preps[p].buf.data(), preps[p].buf.data() + preps[p].loc.data_len);
        } else {
            results[oi].ok = false;
            results[oi].error = br.error.empty() ? "CRC32CX or pread failure" : br.error;
            if (!request_id.empty()) {
                const uint64_t eff_confirmed =
                    (confirmed_pos > 0u) ? confirmed_pos : static_cast<uint64_t>(preps[p].loc.cum_token_offset);
                const uint64_t eff_kept =
                    (kept_tokens > 0u) ? kept_tokens : static_cast<uint64_t>(preps[p].loc.cum_token_offset);
                results[oi].rewind = repair_.enter_repairing_prefix(
                    request_id, eff_confirmed, eff_kept,
                    keys[oi].first, br.last_valid_verified_block,
                    br.has_valid_verified_block, br.valid_prefix_blocks);
            }
        }
    }
    return results;
}

ReadBlockResult V41KvArena::get_extent(
    const Hash256& block_hash,
    PlaneKind plane_kind,
    const std::string& request_id,
    uint64_t confirmed_pos,
    uint64_t kept_tokens) {
    auto vec = get_extents_pipelined(
        {{block_hash, plane_kind}}, request_id, confirmed_pos, kept_tokens);
    return vec.empty() ? ReadBlockResult{} : std::move(vec[0]);
}

bool V41KvArena::get_swa_snapshot(const Hash256& block_hash, SwaSnapshotData& out, std::string* err_out) {
    const ReadBlockResult r = get_extent(block_hash, PlaneKind::kWinRingRaw);
    if (!r.ok || r.payload.size() < sizeof(V41BoundaryMeta) + 8u) {
        if (err_out != nullptr) {
            *err_out = r.error.empty() ? "SWA snapshot missing or truncated" : r.error;
        }
        return false;
    }
    V41BoundaryMeta meta{};
    std::memcpy(&meta, r.payload.data(), sizeof(meta));
    if (!verify_boundary_meta(meta)) {
        if (err_out != nullptr) {
            *err_out = "V41BoundaryMeta CRC/magic invalid";
        }
        return false;
    }
    if (meta.token_count > 0u && (meta.flags & kBndFlagHasEngramHist) == 0u) {
        if (err_out != nullptr) {
            *err_out = "SWA snapshot missing engram_hist when token_count > 0";
        }
        return false;
    }
    uint32_t wr_len = 0u;
    uint32_t pt_len = 0u;
    std::memcpy(&wr_len, r.payload.data() + sizeof(meta), 4u);
    std::memcpy(&pt_len, r.payload.data() + sizeof(meta) + 4u, 4u);
    if (sizeof(meta) + 8u + wr_len + pt_len > r.payload.size()) {
        if (err_out != nullptr) {
            *err_out = "SWA snapshot payload length overflow";
        }
        return false;
    }
    const uint8_t* wr_ptr = r.payload.data() + sizeof(meta) + 8u;
    if (crc32c_4way(wr_ptr, wr_len) != meta.win_ring_crc32c) {
        if (err_out != nullptr) {
            *err_out = "SWA win_ring CRC32CX mismatch";
        }
        return false;
    }
    out.token_count = meta.token_count;
    out.win_len = meta.win_len;
    out.has_odd_partials = (meta.flags & kBndFlagHasOddPartials) != 0u;
    out.has_engram_hist = (meta.flags & kBndFlagHasEngramHist) != 0u;
    out.vlm_image_mask = (meta.flags & kBndFlagVlmImageMask) != 0u;
    for (size_t i = 0; i < 3u; ++i) {
        out.engram_hist[i] = meta.engram_hist[i];
    }
    out.win_ring.assign(wr_ptr, wr_ptr + wr_len);
    out.partials.assign(wr_ptr + wr_len, wr_ptr + wr_len + pt_len);
    return true;
}

bool V41KvArena::get_undo_nm1(const Hash256& block_hash, UndoNm1Data& out, std::string* err_out) {
    const ReadBlockResult r = get_extent(block_hash, PlaneKind::kUndoNm1);
    if (!r.ok || r.payload.size() < sizeof(V41ExactUndoHeader)) {
        if (err_out != nullptr) {
            *err_out = r.error.empty() ? "Undo N->N-1 missing or truncated" : r.error;
        }
        return false;
    }
    V41ExactUndoHeader hdr{};
    std::memcpy(&hdr, r.payload.data(), sizeof(hdr));
    if (!verify_undo_header(hdr)) {
        if (err_out != nullptr) {
            *err_out = "V41ExactUndoHeader CRC/magic/target invalid";
        }
        return false;
    }
    if (sizeof(hdr) + hdr.payload_bytes > r.payload.size()) {
        if (err_out != nullptr) {
            *err_out = "Undo N->N-1 payload length overflow";
        }
        return false;
    }
    const uint8_t* p = r.payload.data() + sizeof(hdr);
    if (crc32c_4way(p, hdr.payload_bytes) != hdr.payload_crc32c) {
        if (err_out != nullptr) {
            *err_out = "Undo N->N-1 payload CRC32CX mismatch";
        }
        return false;
    }
    out.source_token_count = hdr.source_token_count;
    out.target_token_count = hdr.target_token_count;
    out.has_evicted_row = (hdr.flags & kUndoFlagHasEvictedRow) != 0u;
    out.has_odd_partials = (hdr.flags & kUndoFlagHasOddPartials) != 0u;
    for (size_t i = 0; i < 3u; ++i) {
        out.engram_hist_nm1[i] = hdr.engram_hist_nm1[i];
    }
    size_t off = 0u;
    out.evicted_row.clear();
    out.odd_partials.clear();
    if (out.has_evicted_row) {
        if (off + kWinRingRowBytes > hdr.payload_bytes) {
            return false;
        }
        out.evicted_row.assign(p + off, p + off + kWinRingRowBytes);
        off += kWinRingRowBytes;
    }
    if (out.has_odd_partials) {
        if (off + kOddPartialsBytes > hdr.payload_bytes) {
            return false;
        }
        out.odd_partials.assign(p + off, p + off + kOddPartialsBytes);
    }
    return true;
}

uint64_t V41KvArena::evict_tenant(const Hash256& tenant_id_sha256) {
    (void)flush(nullptr);
    uint64_t removed_extents = 0u;
    std::vector<std::shared_ptr<SegmentState>> retired;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        for (auto it = index_.begin(); it != index_.end();) {
            if (it->second.tenant_id == tenant_id_sha256) {
                it = index_.erase(it);
                ++removed_extents;
            } else {
                ++it;
            }
        }
        for (auto it = segments_.begin(); it != segments_.end();) {
            if (it->second && it->second->tenant_id == tenant_id_sha256) {
                ::unlink(it->second->path.c_str());
                retired.push_back(std::move(it->second));
                it = segments_.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Dropping retired outside state_mu_ closes each fd only after all pinned readers finish.
    if (removed_extents > 0u) {
        tenant_erasures_.fetch_add(1u, std::memory_order_relaxed);
    }
    (void)hash_u64_lo(tenant_id_sha256);
    return removed_extents;
}

V41ArenaStats V41KvArena::stats() const {
    V41ArenaStats s;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        s.open = !closed_;
        s.opt_in_deferred_fsync = cfg_.opt_in_deferred_fsync;
        s.segment_count = static_cast<uint64_t>(segments_.size());
        s.indexed_extents = static_cast<uint64_t>(index_.size());
    }
    s.committed_batches = committed_batches_.load(std::memory_order_relaxed);
    s.sync_barriers_executed = sync_barriers_.load(std::memory_order_relaxed);
    s.fullfsync_barriers_executed = fullfsync_barriers_.load(std::memory_order_relaxed);
    s.bytes_written_logical = bytes_written_logical_.load(std::memory_order_relaxed);
    s.bytes_written_physical = bytes_written_physical_.load(std::memory_order_relaxed);
    s.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    s.crc_failures = crc_failures_.load(std::memory_order_relaxed);
    s.recovery_truncations = recovery_truncations_.load(std::memory_order_relaxed);
    s.recovery_corrupt_rejected = recovery_corrupt_rejected_.load(std::memory_order_relaxed);
    s.recovery_namespace_mismatches = recovery_namespace_mismatches_.load(std::memory_order_relaxed);
    s.tenant_erasures = tenant_erasures_.load(std::memory_order_relaxed);
    s.writer_qos_class = writer_qos_.load(std::memory_order_acquire);
    s.writer_iopolicy = writer_iopol_.load(std::memory_order_acquire);
    s.read_pool_qos_classes = read_pool_.worker_qos_classes();
    s.read_pool_iopolicies = read_pool_.worker_iopolicies();
    s.dwpd = dwpd_.stats();
    s.total_rewinds = repair_.total_rewinds();
    return s;
}

}  // namespace omlx::v41_arena
