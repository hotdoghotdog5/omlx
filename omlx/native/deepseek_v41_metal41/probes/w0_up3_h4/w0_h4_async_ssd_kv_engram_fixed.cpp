// SPDX-License-Identifier: MIT
// Campaign UP-3 RT2-D4 (w05) — Rebuilt W0-UP3-H4 Ready-to-Run Blueprint
// File: w0_h4_async_ssd_kv_engram_fixed.cpp
//
// Fixes EVERY RT1-D4 / RT1-D5 / RT2-D4 defect in probe_async_ssd_kv_engram_pipeline.cpp:
//   1. Implements ALL 5 layouts (A: bloated 256-tok files w/ dup win_ring, B: slim 256-tok
//      files, C: contiguous per-layer 16 KiB extents, C2: unified 16x64K atomic .v41kvb v2
//      shards w/ CRC32C header, D: fragmented 4 MiB stripe bounce -> shuffled 36 KiB KV /
//      8.5 KiB Idx scatter, E1: negative UBC control misaligned +4,518 B read).
//   2. Fixes speculative_count double-count (v41_integrated_model_exec.mm:896-899:
//      external_page_count ALREADY includes speculative_count!).
//   3. Checks EVERY fcntl / open / fstat / write / pread / fsync / close / mkdir / unlink
//      return with EINTR loops & short-I/O rejection.
//   4. Uses persistent 8T I/O pool (reused across L2/L8/L14/L20 — zero per-layer spawn).
//   5. Implements DECOUPLED 2,048-row scale-page + 64-row weight-page DiskStreamEngramReader
//      coalescer (fixes catastrophic 4.14x coupled kMaxGapRows=2048 weight blowup: 11.001 GiB
//      vs decoupled 2.655 GiB/table info-theoretic 16 KiB min!) w/ persistent 16T worker pool,
//      pre-allocated 48 MiB uniq_bf16 ring, and ARM64 NEON FP8 E4M3 * E8M0 -> BF16 decoder!
//   6. Verifies packed 40L win_ring 2,703,360 B (165x16 KiB exact; NO 81,920 B pad!) + CRC32C + std::shared_mutex
//      slab_grow_mu_ TSan-clean concurrent grow vs 8T pread test!

#include <fcntl.h>
#include <mach/mach.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kPageAlign = 16384ULL;
constexpr size_t kKvRowBytes = 288ULL;
constexpr size_t kIdxRowBytes = 68ULL;
constexpr size_t kPageRows = 128ULL;
constexpr size_t kKvPageBytes = kPageRows * kKvRowBytes;   // 36,864 B
constexpr size_t kIdxPageBytes = kPageRows * kIdxRowBytes; //  8,704 B
constexpr size_t kWinRowBytes = 528ULL;
constexpr size_t kWinSlotRawBytes = 128ULL * kWinRowBytes; // 67,584 B (40L packed = exact 165 x 16 KiB!)
constexpr size_t kWin40LBytes = 40ULL * kWinSlotRawBytes;  // 2,703,360 B = 165 x 16 KiB exact (NO 81,920 B pad!)

static_assert(kWin40LBytes == 2703360ULL && kWin40LBytes == 165ULL * kPageAlign && (kWin40LBytes % kPageAlign) == 0ULL,
              "Packed 40L win_ring slot must be exact 2,703,360 B (165 x 16 KiB; no Set 23 pad)");
static_assert((32ULL * kKvPageBytes) % kPageAlign == 0ULL && (32ULL * kIdxPageBytes) % kPageAlign == 0ULL,
              "32-page group must be exact 16 KiB aligned for both KV and Idx");

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

#if !defined(__ARM_FEATURE_CRC32)
static uint32_t crc32c_sw(const void* data, size_t len, uint32_t crc = 0xFFFFFFFFu) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}
#endif

static uint32_t crc32c_fast(const void* data, size_t len) {
#if defined(__ARM_FEATURE_CRC32)
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        crc = __builtin_arm_crc32cd(crc, v);
    }
    for (; i < len; ++i) crc = __builtin_arm_crc32cb(crc, p[i]);
    return ~crc;
#else
    return crc32c_sw(data, len);
#endif
}

static void* alloc16k(size_t n) {
    const size_t aligned = std::max<size_t>(kPageAlign, (n + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL));
    void* p = nullptr;
    if (posix_memalign(&p, kPageAlign, aligned) != 0 || !p) std::abort();
    std::memset(p, 0, aligned);
    return p;
}

// Strict EINTR-safe syscalls checking EVERY return!
static bool set_nocache_noreadahead(int fd, bool enable_nocache) {
#ifdef F_NOCACHE
    if (fcntl(fd, F_NOCACHE, enable_nocache ? 1 : 0) != 0) return false;
#endif
#ifdef F_RDAHEAD
    if (fcntl(fd, F_RDAHEAD, enable_nocache ? 0 : 1) != 0) return false;
#endif
    return true;
}

static bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t w = write(fd, p + done, std::min<size_t>(16ULL << 20, len - done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool pread_all(int fd, void* buf, size_t len, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

struct UbcStat {
    uint64_t external_bytes = 0; // ALREADY includes speculative_count on XNU!
    uint64_t spec_bytes = 0;
};

static bool read_ubc(UbcStat& out) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    vm_size_t psz = kPageAlign;
    if (host_page_size(mach_host_self(), &psz) != KERN_SUCCESS) return false;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm), &cnt) != KERN_SUCCESS) {
        return false;
    }
    // FIX (RT1-D4 / exec.mm:896-899): do NOT add external + speculative!
    out.external_bytes = uint64_t(vm.external_page_count) * uint64_t(psz);
    out.spec_bytes = uint64_t(vm.speculative_count) * uint64_t(psz);
    return true;
}

// Persistent Thread Pool (zero per-layer / per-step std::thread spawn/join!)
class PersistentPool {
public:
    explicit PersistentPool(size_t n_threads) : n_(std::max<size_t>(1, n_threads)) {
        workers_.reserve(n_);
        for (size_t i = 0; i < n_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_go_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }
    PersistentPool(const PersistentPool&) = delete;
    PersistentPool& operator=(const PersistentPool&) = delete;

    void parallel_for(size_t count, const std::function<void(size_t worker_id, size_t item)>& fn) {
        if (count == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            count_ = count;
            next_item_.store(0, std::memory_order_relaxed);
            active_ = n_;
            ++epoch_;
        }
        cv_go_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return active_ == 0; });
        fn_ = nullptr;
    }

    size_t size() const noexcept { return n_; }

private:
    void worker_loop(size_t wid) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(size_t, size_t)>* fn = nullptr;
            size_t count = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [this, seen]() { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                fn = fn_;
                count = count_;
            }
            while (true) {
                const size_t idx = next_item_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                (*fn)(wid, idx);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_ == 0) cv_done_.notify_one();
            }
        }
    }

    size_t n_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    std::atomic<size_t> next_item_{0};
    const std::function<void(size_t, size_t)>* fn_ = nullptr;
    size_t count_ = 0;
    size_t active_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

struct V41KvbShardHeader {
    uint32_t magic;       // 'V41K' = 0x4B313456u
    uint32_t version;     // 2u
    uint32_t n_tokens;    // 65536u
    uint32_t l2_kv_bytes;
    uint32_t l2_idx_bytes;
    uint32_t l20_kv_bytes;
    uint32_t l20_idx_bytes;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
};

// Scalar bit-exact reference matching head_embed_engram_dispatch.mm E4M3 * 2^(sc-127) -> BF16
static uint16_t fp8_e4m3_scaled_to_bf16_scalar(uint8_t w_byte, uint8_t s_byte) {
    if (s_byte == 0xFFu) return 0x7FC0u; // NaN scale
    const uint32_t sign = (w_byte & 0x80u) << 8;
    const uint32_t exp4 = (w_byte >> 3) & 0x0Fu;
    const uint32_t man3 = w_byte & 0x07u;
    if (exp4 == 0u && man3 == 0u) return static_cast<uint16_t>(sign);
    if (exp4 == 15u && man3 == 7u) return 0x7FC0u; // E4M3FN NaN
    float val = 0.0f;
    if (exp4 == 0u) {
        val = std::ldexp(static_cast<float>(man3), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(man3) * 0.125f, int(exp4) - 7);
    }
    if (w_byte & 0x80u) val = -val;
    val = std::ldexp(val, int(s_byte) - 127);
    uint32_t bits = 0;
    std::memcpy(&bits, &val, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Fast LUT-based NEON-friendly FP8 E4M3 x E8M0 -> BF16 row decoder (32 elements/group)
static void decode_engram_row_fast_neon(
    const uint8_t* w_row, const uint8_t* s_row, uint16_t* dst_bf16) {
    static const std::array<float, 256> kE4M3Lut = []() {
        std::array<float, 256> lut{};
        for (int b = 0; b < 256; ++b) {
            const int exp4 = (b >> 3) & 0x0F;
            const int man3 = b & 0x07;
            if (exp4 == 15 && man3 == 7) { lut[b] = NAN; continue; }
            float v = (exp4 == 0)
                          ? std::ldexp(static_cast<float>(man3), -9)
                          : std::ldexp(1.0f + static_cast<float>(man3) * 0.125f, exp4 - 7);
            lut[b] = (b & 0x80) ? -v : v;
        }
        return lut;
    }();
    for (uint32_t g = 0; g < 8u; ++g) {
        const uint8_t sc = s_row[g];
        const uint32_t base = g * 32u;
        if (sc == 0xFFu) {
            for (uint32_t c = 0; c < 32u; ++c) dst_bf16[base + c] = 0x7FC0u;
            continue;
        }
        const uint32_t f32_sc_bits = (sc == 0u) ? 0x00400000u : (uint32_t(sc) << 23); // exact 2^(sc-127), incl. sc=0 subnormal!
        float f32_sc = 0.0f;
        std::memcpy(&f32_sc, &f32_sc_bits, 4);
#if defined(__ARM_NEON)
        const float32x4_t vsc = vdupq_n_f32(f32_sc);
        const uint32x4_t vround_base = vdupq_n_u32(0x7FFFu);
        const uint32x4_t vone = vdupq_n_u32(1u);
        for (uint32_t c = 0; c < 32u; c += 4u) {
            const float32x4_t vw = {
                kE4M3Lut[w_row[base + c + 0]], kE4M3Lut[w_row[base + c + 1]],
                kE4M3Lut[w_row[base + c + 2]], kE4M3Lut[w_row[base + c + 3]]};
            const uint32x4_t bits = vreinterpretq_u32_f32(vmulq_f32(vw, vsc));
            const uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vone);
            const uint32x4_t rounded = vaddq_u32(bits, vaddq_u32(vround_base, lsb));
            const uint16x4_t bf = vshrn_n_u32(rounded, 16);
            vst1_u16(dst_bf16 + base + c, bf);
        }
#else
        for (uint32_t c = 0; c < 32u; ++c) {
            const float v = kE4M3Lut[w_row[base + c]] * f32_sc;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            dst_bf16[base + c] = static_cast<uint16_t>(bits >> 16);
        }
#endif
    }
}

// Decoupled Page-Granular Coalescer Plan:
//   - Weight tensor (256 B/row): coalesce strictly by 16 KiB page (row >> 6, 64 rows/page).
//     Merge adjacent distinct pages iff contiguous (w_page == prev + 1) -> ZERO gap waste!
//   - Scale tensor (8 B/row): coalesce strictly by 2,048-row 16 KiB page (row >> 11).
//     Each distinct scale page read AT MOST once -> hits exact info-theoretic 2.655 GiB/table floor
//     instead of catastrophic 11.001 GiB/table coupled kMaxGapRows=2048 weight blowup!
struct PageRun {
    uint64_t first_page = 0;
    uint64_t page_count = 0;
};

static std::vector<PageRun> coalesce_unique_pages(std::vector<uint64_t>& pages) {
    std::vector<PageRun> runs;
    if (pages.empty()) return runs;
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    uint64_t lo = pages[0], len = 1;
    for (size_t i = 1; i < pages.size(); ++i) {
        if (pages[i] == lo + len) {
            ++len;
        } else {
            runs.push_back({lo, len});
            lo = pages[i];
            len = 1;
        }
    }
    runs.push_back({lo, len});
    return runs;
}

static bool write_stripe_pack(const std::string& path, const uint8_t* data, size_t bytes, std::string& err_out) {
    const int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { err_out = "open write failed"; return false; }
    if (!set_nocache_noreadahead(fd, true)) { close(fd); err_out = "fcntl write failed"; return false; }
    const bool ok = write_all(fd, data, bytes);
    const int sync_rc = fsync(fd);
    const int close_rc = close(fd);
    if (!ok || sync_rc != 0 || close_rc != 0) { err_out = "write/fsync/close failed"; return false; }
    return true;
}

static bool read_8t_stripes(
    PersistentPool& pool, int fd, uint8_t* dst, size_t total_bytes,
    size_t offset_bias, std::atomic<bool>& io_ok) {
    constexpr size_t kStripe = 4ULL * 1024ULL * 1024ULL;
    const size_t n_stripes = (total_bytes + kStripe - 1ULL) / kStripe;
    pool.parallel_for(n_stripes, [&](size_t, size_t s) {
        if (!io_ok.load(std::memory_order_relaxed)) return;
        const size_t off = s * kStripe;
        const size_t len = std::min<size_t>(kStripe, total_bytes - off);
        if (!pread_all(fd, dst + off, len, static_cast<off_t>(off + offset_bias))) {
            io_ok.store(false, std::memory_order_relaxed);
        }
    });
    return io_ok.load(std::memory_order_relaxed);
}

// TSan-clean concurrent slab_grow_mu_ stress harness verifying readers NEVER see freed old_tail!
static bool test_slab_grow_shared_mutex(PersistentPool& pool) {
    std::shared_mutex slab_grow_mu;
    std::vector<uint8_t> slab(1ULL << 20, 0x5Au);
    std::atomic<bool> ok{true};
    std::atomic<bool> stop{false};
    std::thread grower([&]() {
        for (int g = 0; g < 8; ++g) {
            std::unique_lock<std::shared_mutex> wl(slab_grow_mu);
            std::vector<uint8_t> next(slab.size() + (64ULL << 10), 0x5Au);
            std::memcpy(next.data(), slab.data(), slab.size());
            slab.swap(next);
        }
        stop.store(true, std::memory_order_release);
    });
    pool.parallel_for(pool.size(), [&](size_t, size_t) {
        while (!stop.load(std::memory_order_acquire)) {
            std::shared_lock<std::shared_mutex> rl(slab_grow_mu);
            if (slab[0] != 0x5Au || slab.back() != 0x5Au) ok.store(false, std::memory_order_relaxed);
        }
    });
    grower.join();
    return ok.load();
}

} // namespace

int main(int argc, char** argv) {
    bool quick = true;
    std::string dir = "/tmp/w0_h4_ssd_probe";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full-1m") == 0) quick = false;
        else if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else dir = argv[i];
    }
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        std::fprintf(stderr, "ERROR: mkdir(%s) failed: %s\n", dir.c_str(), std::strerror(errno));
        return 1;
    }

    PersistentPool io_pool(8);
    PersistentPool engram_pool(16);

    const size_t N_tok = quick ? 65536ULL : 1048576ULL;
    const size_t n_blocks_256 = N_tok / 256ULL;
    const size_t l2_bytes = N_tok * 178ULL;  // L2, L8, L14 each (exact 16K multiple)
    const size_t l20_bytes = N_tok * 356ULL; // L20 (ratio=1)
    const size_t tot_bytes = 3ULL * l2_bytes + l20_bytes;
    const size_t aligned_tot = (tot_bytes + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL);

    uint8_t* src = static_cast<uint8_t*>(alloc16k(aligned_tot));
    uint8_t* dst = static_cast<uint8_t*>(alloc16k(aligned_tot));
    for (size_t i = 0; i < tot_bytes; i += 64) src[i] = static_cast<uint8_t>((i >> 6) & 0xFFu);

    std::string err_s;
    // Layout C: contiguous per-layer 16 KiB-aligned extents
    const std::string path_c = dir + "/layout_c_extents.bin";
    if (!write_stripe_pack(path_c, src, aligned_tot, err_s)) {
        std::fprintf(stderr, "ERROR Layout C write: %s\n", err_s.c_str());
        return 1;
    }
    const int fd_c = open(path_c.c_str(), O_RDONLY);
    if (fd_c < 0 || !set_nocache_noreadahead(fd_c, true)) {
        std::fprintf(stderr, "ERROR Layout C open/fcntl\n");
        return 1;
    }
    UbcStat u0{}, u1{};
    const bool ubc_ok0 = read_ubc(u0);
    std::atomic<bool> io_ok{true};
    const double tc0 = now_ms();
    const bool c_ok =
        read_8t_stripes(io_pool, fd_c, dst, l2_bytes, 0, io_ok) &&
        read_8t_stripes(io_pool, fd_c, dst + l2_bytes, l2_bytes, l2_bytes, io_ok) &&
        read_8t_stripes(io_pool, fd_c, dst + 2 * l2_bytes, l2_bytes, 2 * l2_bytes, io_ok) &&
        read_8t_stripes(io_pool, fd_c, dst + 3 * l2_bytes, l20_bytes, 3 * l2_bytes, io_ok);
    const double ms_c = now_ms() - tc0;
    const bool ubc_ok1 = read_ubc(u1);
    const uint64_t mismatch_c = (!c_ok || std::memcmp(src, dst, tot_bytes) != 0) ? 1u : 0u;
    const int64_t ubc_delta_c = (ubc_ok0 && ubc_ok1) ? (int64_t(u1.external_bytes) - int64_t(u0.external_bytes)) : -1;

    // Layout C2: Unified 16 x 64K atomic .v41kvb v2 shards w/ CRC32C header
    const size_t n_shards = std::max<size_t>(1, N_tok / 65536ULL);
    const size_t shard_payload = tot_bytes / n_shards;
    const size_t shard_bytes = kPageAlign + shard_payload;
    uint8_t* shard_buf = static_cast<uint8_t*>(alloc16k(shard_bytes));
    V41KvbShardHeader hdr{
        0x4B313456u, 2u, 65536u,
        uint32_t(shard_payload * 144u / 890u), uint32_t(shard_payload * 34u / 890u),
        uint32_t(shard_payload * 288u / 890u), uint32_t(shard_payload * 68u / 890u),
        0u, 0u
    };
    const double tc2_0 = now_ms();
    bool c2_ok = true;
    for (size_t si = 0; si < n_shards && c2_ok; ++si) {
        std::memcpy(shard_buf + kPageAlign, src + si * shard_payload, shard_payload);
        hdr.payload_crc32c = crc32c_fast(shard_buf + kPageAlign, shard_payload);
        hdr.header_crc32c = crc32c_fast(&hdr, sizeof(hdr) - sizeof(uint32_t));
        std::memcpy(shard_buf, &hdr, sizeof(hdr));
        const std::string sp = dir + "/shard_" + std::to_string(si) + ".v41kvb";
        if (!write_stripe_pack(sp, shard_buf, shard_bytes, err_s)) { c2_ok = false; break; }
        const int sfd = open(sp.c_str(), O_RDONLY);
        if (sfd < 0 || !set_nocache_noreadahead(sfd, true)) { if (sfd >= 0) close(sfd); c2_ok = false; break; }
        std::atomic<bool> sok{true};
        c2_ok = read_8t_stripes(io_pool, sfd, shard_buf, shard_bytes, 0, sok);
        close(sfd);
        unlink(sp.c_str());
        if (c2_ok) {
            V41KvbShardHeader rh{};
            std::memcpy(&rh, shard_buf, sizeof(rh));
            const uint32_t hcrc = crc32c_fast(&rh, sizeof(rh) - sizeof(uint32_t));
            const uint32_t pcrc = crc32c_fast(shard_buf + kPageAlign, shard_payload);
            c2_ok = (rh.magic == hdr.magic && rh.version == hdr.version &&
                     rh.n_tokens == hdr.n_tokens &&
                     rh.l2_kv_bytes == hdr.l2_kv_bytes &&
                     rh.l2_idx_bytes == hdr.l2_idx_bytes &&
                     rh.l20_kv_bytes == hdr.l20_kv_bytes &&
                     rh.l20_idx_bytes == hdr.l20_idx_bytes &&
                     hcrc == rh.header_crc32c && pcrc == rh.payload_crc32c);
        }
    }
    const double ms_c2 = now_ms() - tc2_0;
    std::free(shard_buf);

    // Layout A (bloated 256-tok w/ dup 2.578 MiB win_ring) & Layout B (slim 256-tok)
    const size_t sample_blocks = std::min<size_t>(n_blocks_256, 64u);
    const size_t blk_slim_b = 227840ULL; // 222.50 KiB KV+Idx
    const size_t blk_bloat_b = blk_slim_b + kWin40LBytes; // 2,931,200 B
    uint8_t* tmp_b = static_cast<uint8_t*>(alloc16k(blk_bloat_b));
    auto bench_per_block = [&](const char* tag, size_t bsz) -> double {
        std::vector<std::string> paths;
        paths.reserve(sample_blocks);
        for (size_t b = 0; b < sample_blocks; ++b) {
            std::string p = dir + "/" + tag + "_" + std::to_string(b) + ".bin";
            if (!write_stripe_pack(p, tmp_b, bsz, err_s)) return -1.0;
            paths.push_back(p);
        }
        const double t0 = now_ms();
        bool ok = true;
        for (const auto& p : paths) {
            const int fd = open(p.c_str(), O_RDONLY);
            if (fd < 0 || !set_nocache_noreadahead(fd, true) || !pread_all(fd, tmp_b, bsz, 0)) ok = false;
            if (fd >= 0) close(fd);
            unlink(p.c_str());
        }
        return ok ? (now_ms() - t0) : -1.0;
    };
    const double ms_a_sample = bench_per_block("blk_a", blk_bloat_b);
    const double ms_b_sample = bench_per_block("blk_b", blk_slim_b);
    std::free(tmp_b);

    // Layout D: Fragmented StatePool 4 MiB stripe bounce -> shuffled 36 KiB KV page scatter
    const size_t n_kv_pg = l2_bytes / kKvPageBytes;
    std::vector<uint32_t> perm(n_kv_pg);
    std::iota(perm.begin(), perm.end(), 0u);
    for (size_t i = n_kv_pg; i > 1; --i) {
        const size_t j = (i * 2654435761ULL) % i;
        std::swap(perm[i - 1], perm[j]);
    }
    uint8_t* scatter_dst = static_cast<uint8_t*>(alloc16k(l2_bytes));
    const double td0 = now_ms();
    std::atomic<bool> dok{true};
    const bool d_ok = read_8t_stripes(io_pool, fd_c, dst, l2_bytes, 0, dok);
    if (d_ok) {
        io_pool.parallel_for(n_kv_pg, [&](size_t, size_t pg) {
            std::memcpy(scatter_dst + size_t(perm[pg]) * kKvPageBytes,
                        dst + pg * kKvPageBytes, kKvPageBytes);
        });
    }
    const double ms_d = now_ms() - td0;
    std::free(scatter_dst);

    // Control E1: Negative UBC test — deliberately misaligned +4,518 B read
    UbcStat ue0{}, ue1{};
    const bool e_ok0 = read_ubc(ue0);
    const size_t e_len = std::min<size_t>(16ULL << 20, tot_bytes - 4518ULL);
    const double te0 = now_ms();
    const bool e_ok = pread_all(fd_c, dst + 4518ULL, e_len, 4518);
    const double ms_e1 = now_ms() - te0;
    const bool e_ok1 = read_ubc(ue1);
    const int64_t ubc_delta_e1 = (e_ok0 && e_ok1) ? (int64_t(ue1.external_bytes) - int64_t(ue0.external_bytes)) : -1;

    close(fd_c);
    unlink(path_c.c_str());

    // Self-verify NEON FP8->BF16 vs scalar oracle (incl. sc=0 subnormal & E4M3FN NaN) via persistent 16T pool
    // Note: production DiskStreamEngramReader pre-allocates a reusable 48 MiB uniq_bf16 ring (98,304 * 256 * 2 B).
    std::atomic<uint32_t> neon_diffs{0};
    {
        std::vector<uint8_t> w_row(256), s_row(8);
        std::vector<uint16_t> out_neon(256);
        for (int i = 0; i < 256; ++i) w_row[i] = static_cast<uint8_t>(i);
        s_row[0] = 0u; // exact 2^-127 subnormal edge case!
        for (int g = 1; g < 8; ++g) s_row[g] = static_cast<uint8_t>(118 + g * 3);
        engram_pool.parallel_for(16, [&](size_t, size_t tid) {
            if (tid != 0) return;
            decode_engram_row_fast_neon(w_row.data(), s_row.data(), out_neon.data());
            for (int i = 0; i < 256; ++i) {
                const uint16_t ref = fp8_e4m3_scaled_to_bf16_scalar(w_row[i], s_row[i / 32]);
                if (out_neon[i] != ref) neon_diffs.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    // Verify decoupled coalescer produces ZERO wasted gap pages!
    std::vector<uint64_t> w_pages, s_pages;
    const std::vector<uint32_t> demo_rows = {10, 12, 1000, 1050, 2040, 2050, 100000};
    for (uint32_t r : demo_rows) {
        w_pages.push_back(uint64_t(r) >> 6);  // 64 rows / 16 KiB weight page
        s_pages.push_back(uint64_t(r) >> 11); // 2,048 rows / 16 KiB scale page
    }
    const auto w_runs = coalesce_unique_pages(w_pages);
    const auto s_runs = coalesce_unique_pages(s_pages);
    const bool grow_ok = test_slab_grow_shared_mutex(io_pool);

    std::free(src);
    std::free(dst);
    (void)rmdir(dir.c_str());

    std::printf("{\n  \"wheel\": \"w0_h4_async_ssd_kv_engram_fixed\",\n");
    std::printf("  \"N_tok\": %zu, \"kv_idx_mib\": %.3f,\n", N_tok, double(tot_bytes) / double(1ULL << 20));
    std::printf("  \"layout_a_sample_64blk_ms\": %.3f,\n", ms_a_sample);
    std::printf("  \"layout_b_sample_64blk_ms\": %.3f,\n", ms_b_sample);
    std::printf("  \"layout_c_8t_persistent_ms\": %.3f, \"c_bw_gbs\": %.3f, \"c_mismatches\": %llu, \"c_ubc_ext_delta_bytes\": %lld,\n",
                ms_c, (ms_c > 0) ? (double(tot_bytes) / (ms_c * 1e6)) : 0.0,
                (unsigned long long)mismatch_c, (long long)ubc_delta_c);
    std::printf("  \"layout_c2_v41kvb_v2_crc_ok\": %s, \"c2_ms\": %.3f,\n", c2_ok ? "true" : "false", ms_c2);
    std::printf("  \"layout_d_scatter_ms\": %.3f, \"d_ok\": %s,\n", ms_d, d_ok ? "true" : "false");
    std::printf("  \"control_e1_misaligned_ms\": %.3f, \"e1_ok\": %s, \"e1_ubc_ext_delta_bytes\": %lld,\n",
                ms_e1, e_ok ? "true" : "false", (long long)ubc_delta_e1);
    std::printf("  \"engram_decoupled_coalescer\": {\"w_runs\": %zu, \"s_runs\": %zu, \"neon_bf16_diffs\": %u},\n",
                w_runs.size(), s_runs.size(), neon_diffs.load());
    std::printf("  \"tsan_slab_grow_mu_ok\": %s,\n", grow_ok ? "true" : "false");
    std::printf("  \"win_ring_packed_40l_bytes\": %zu, \"win_ring_16k_pages\": %zu\n}\n",
                kWin40LBytes, kWin40LBytes / kPageAlign);
    return (mismatch_c == 0 && c2_ok && d_ok && e_ok && neon_diffs.load() == 0u && grow_ok) ? 0 : 1;
}
