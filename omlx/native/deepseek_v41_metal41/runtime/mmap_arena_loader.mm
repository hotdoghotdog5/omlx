// SPDX-License-Identifier: MIT
// Pillar 1: Zero-vm_fault MAP_SHARED mmap Arena Loader, 16T F_NOCACHE pread + 36T ARM64 NEON
//           Pack-on-Load Safetensors Loader (W13/W2 C4 swizzle + SplitZip-12b tile_esc_off),
//           RAII LoadedChunkHandle (DEV-02/DEV-06/DEV-18), & <= 2 GiB Copy/Fill.

#import "mmap_arena_loader.h"
#include "../include/v41_pack_threads.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#include <fcntl.h>
#include <mach/vm_inherit.h>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace v41 {

namespace {

double steady_now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

class JsonCursor {
public:
    explicit JsonCursor(const std::string& s) : s_(s), pos_(0) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    return false;
                }
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            return false;
        }
        uint64_t v = 0;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            v = v * 10ULL + static_cast<uint64_t>(s_[pos_++] - '0');
        }
        out = v;
        return true;
    }

    bool parse_i64(int64_t& out) {
        skip_ws();
        bool neg = false;
        if (pos_ < s_.size() && s_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        uint64_t u = 0;
        if (!parse_u64(u)) {
            return false;
        }
        out = neg ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
        return true;
    }

    bool skip_value() {
        char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                    s_[pos_] == '-' || s_[pos_] == '+' || s_[pos_] == '.' ||
                    s_[pos_] == 'e' || s_[pos_] == 'E')) {
                ++pos_;
            }
            return true;
        }
        if (s_.compare(pos_, 4, "true") == 0) { pos_ += 4; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; return true; }
        if (s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return true; }
        return false;
    }

private:
    const std::string& s_;
    size_t pos_;
};

} // namespace

// ============================================================================
// RAII LoadedChunkHandle Implementation (DEV-02, DEV-06, DEV-18)
// ============================================================================
struct LoadedChunkHandle::Impl {
    mutable std::mutex mu;
    id<MTL4CommandQueue> queue4 = nil;
    ResidencyArena* arena = nullptr;
    id<MTLResidencySet> owned_residency_set = nil;
    uint64_t owned_set_bytes = 0;
    std::vector<id<MTLBuffer>> buffers;
    std::vector<SafetensorsTensorMeta> tensors;
    std::string file_path;
    uint64_t total_bytes_loaded = 0;
    uint32_t chunk_count = 0;
    uint64_t max_chunk_bytes_used = 0;
    double elapsed_s = 0.0;
    double gb_s = 0.0;
    int32_t target_slab_id = -1;
    bool resident = false;
    bool closed = false;

    void close_locked() {
        if (closed) {
            return;
        }
        if (owned_residency_set != nil) {
            if (arena != nullptr) {
                if (!arena->release_external_set_slot(owned_residency_set, owned_set_bytes)) {
                    std::fprintf(stderr,
                                 "[mmap_arena_loader] close_locked: release_external_set_slot failed "
                                 "(GPU still in flight; keeping residency set tracked)\n");
                    return;
                }
            } else {
                if (queue4 != nil) {
                    [queue4 removeResidencySet:owned_residency_set];
                }
                [owned_residency_set endResidency];
                [owned_residency_set removeAllAllocations];
                [owned_residency_set commit];
            }
            owned_residency_set = nil;
            owned_set_bytes = 0;
        }
        buffers.clear();
        resident = false;
        closed = true;
    }
};

LoadedChunkHandle::LoadedChunkHandle() : impl_(std::make_unique<Impl>()) {}
LoadedChunkHandle::~LoadedChunkHandle() {
    close();
}
LoadedChunkHandle::LoadedChunkHandle(LoadedChunkHandle&&) noexcept = default;
LoadedChunkHandle& LoadedChunkHandle::operator=(LoadedChunkHandle&&) noexcept = default;

std::shared_ptr<LoadedChunkHandle> LoadedChunkHandle::create_internal(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    ResidencyArena* arena,
    int32_t target_slab_id,
    V41SlabRole role,
    std::string file_path,
    std::vector<id<MTLBuffer>> buffers,
    std::vector<SafetensorsTensorMeta> tensors,
    uint64_t total_bytes_loaded,
    uint32_t chunk_count,
    uint64_t max_chunk_bytes_used,
    double elapsed_s,
    std::string& error_out,
    bool attach_immediately) {
    auto handle = std::make_shared<LoadedChunkHandle>();
    auto& d = *handle->impl_;
    d.queue4 = queue4;
    d.arena = arena;
    d.file_path = std::move(file_path);
    d.buffers = std::move(buffers);
    d.tensors = std::move(tensors);
    d.total_bytes_loaded = total_bytes_loaded;
    d.chunk_count = chunk_count;
    d.max_chunk_bytes_used = max_chunk_bytes_used;
    d.elapsed_s = elapsed_s;
    d.gb_s = (elapsed_s > 0.0) ? (static_cast<double>(total_bytes_loaded) / 1e9) / elapsed_s : 0.0;
    d.target_slab_id = target_slab_id;

    if (target_slab_id >= 0) {
        if (arena == nullptr) {
            error_out = "target_slab_id specified but ResidencyArena is null";
            return nullptr;
        }
        if (!arena->register_slab_buffers(
                static_cast<uint32_t>(target_slab_id), role, kStorageMapAnonNoCopy, 0u, 0u,
                d.buffers, attach_immediately, error_out)) {
            return nullptr;
        }
        if (!attach_immediately) {
            // Off-queue pre-wiring so subsequent on-queue attach takes ~1-4 ms!
            id<MTLResidencySet> staged_rs = arena->get_residency_set(static_cast<uint32_t>(target_slab_id));
            if (staged_rs != nil) {
                [staged_rs requestResidency];
            }
        }
        d.resident = attach_immediately;
    } else if (!d.buffers.empty()) {
        if (arena == nullptr) {
            error_out = "DEV-06 GUARD: ResidencyArena required to track external residency set against <= 32 cap";
            return nullptr;
        }
        uint64_t sum = 0;
        for (id<MTLBuffer> b : d.buffers) {
            sum += static_cast<uint64_t>(b.length);
        }
        if (sum > kMaxSetBytes) {
            error_out = "HARD GUARD (#4211): standalone LoadedChunkHandle total exceeds 23 GiB";
            return nullptr;
        }
        NSError* err = nil;
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.label = @"v41_loaded_chunk_handle";
        rd.initialCapacity = static_cast<NSUInteger>(d.buffers.size());
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:&err];
        if (rs == nil) {
            error_out = err ? err.localizedDescription.UTF8String : "newResidencySetWithDescriptor failed";
            return nullptr;
        }
        for (id<MTLBuffer> b : d.buffers) {
            [rs addAllocation:b];
        }
        [rs commit];

        // DEV-06 & DEV-18: Atomically reserve slot under ResidencyArena mutex, enforce <= 32 cap,
        // increment runtime_commit_count, and attach to q4!
        if (!arena->reserve_external_set_slot(rs, sum, /*count_commit=*/true, error_out)) {
            return nullptr;
        }
        d.owned_residency_set = rs;
        d.owned_set_bytes = sum;
        d.resident = true;
    }
    return handle;
}

const std::string& LoadedChunkHandle::file_path() const { return impl_->file_path; }
uint64_t LoadedChunkHandle::total_bytes_loaded() const { return impl_->total_bytes_loaded; }
uint32_t LoadedChunkHandle::chunk_count() const { return impl_->chunk_count; }
uint32_t LoadedChunkHandle::tensor_count() const {
    return static_cast<uint32_t>(impl_->tensors.size());
}
uint64_t LoadedChunkHandle::max_chunk_bytes_used() const { return impl_->max_chunk_bytes_used; }
double LoadedChunkHandle::elapsed_s() const { return impl_->elapsed_s; }
double LoadedChunkHandle::gb_s() const { return impl_->gb_s; }
int32_t LoadedChunkHandle::target_slab_id() const { return impl_->target_slab_id; }

bool LoadedChunkHandle::is_resident() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->closed || !impl_->resident) {
        return false;
    }
    if (impl_->target_slab_id >= 0 && impl_->arena != nullptr) {
        return impl_->arena->is_slab_attached(static_cast<uint32_t>(impl_->target_slab_id));
    }
    return impl_->owned_residency_set != nil;
}

bool LoadedChunkHandle::arena_slab_still_resident() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->target_slab_id >= 0 && impl_->arena != nullptr) {
        return impl_->arena->is_slab_attached(static_cast<uint32_t>(impl_->target_slab_id));
    }
    return !impl_->closed && impl_->owned_residency_set != nil;
}

bool LoadedChunkHandle::is_closed() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->closed;
}
const std::vector<SafetensorsTensorMeta>& LoadedChunkHandle::tensors() const {
    return impl_->tensors;
}
size_t LoadedChunkHandle::buffer_count() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->buffers.size();
}
std::vector<uint64_t> LoadedChunkHandle::buffer_gpu_addresses() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<uint64_t> addrs;
    addrs.reserve(impl_->buffers.size());
    for (id<MTLBuffer> b : impl_->buffers) {
        addrs.push_back(static_cast<uint64_t>(b.gpuAddress));
    }
    return addrs;
}
std::vector<uint64_t> LoadedChunkHandle::buffer_lengths() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<uint64_t> lens;
    lens.reserve(impl_->buffers.size());
    for (id<MTLBuffer> b : impl_->buffers) {
        lens.push_back(static_cast<uint64_t>(b.length));
    }
    return lens;
}
id<MTLBuffer> LoadedChunkHandle::get_buffer(size_t buf_index) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->closed || buf_index >= impl_->buffers.size()) {
        return nil;
    }
    return impl_->buffers[buf_index];
}
bool LoadedChunkHandle::read_bytes(
    size_t buf_index,
    uint64_t offset,
    uint64_t length,
    std::string& out,
    std::string& error_out) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->closed) {
        error_out = "LoadedChunkHandle is closed";
        return false;
    }
    if (buf_index >= impl_->buffers.size()) {
        error_out = "buf_index out of range";
        return false;
    }
    id<MTLBuffer> b = impl_->buffers[buf_index];
    const uint64_t blen = static_cast<uint64_t>(b.length);
    if (offset > blen || length > blen - offset) {
        error_out = "read_bytes range exceeds buffer length";
        return false;
    }
    out.resize(static_cast<size_t>(length));
    if (length > 0) {
        std::memcpy(
            out.data(), static_cast<const uint8_t*>(b.contents) + offset,
            static_cast<size_t>(length));
    }
    return true;
}
bool LoadedChunkHandle::buffer_sha256_hex(
    size_t buf_index,
    uint64_t byte_length,
    std::string& hex_out,
    std::string& error_out) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->closed) {
        error_out = "LoadedChunkHandle is closed";
        return false;
    }
    if (buf_index >= impl_->buffers.size()) {
        error_out = "buf_index out of range";
        return false;
    }
    id<MTLBuffer> b = impl_->buffers[buf_index];
    const uint64_t blen = static_cast<uint64_t>(b.length);
    const uint64_t len = (byte_length == 0) ? blen : byte_length;
    if (len > blen) {
        error_out = "sha256 byte_length exceeds buffer length";
        return false;
    }
    hex_out = sha256_to_hex(compute_sha256(b.contents, static_cast<size_t>(len)));
    return true;
}
void LoadedChunkHandle::close() {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->close_locked();
}

// ============================================================================
// 36-THREAD ARM64 NEON PACK-ON-LOAD PRIMITIVES (Option A Unpacked .safetensors)
// ============================================================================
NeonPackC4Result pack_c4_scales_neon_36t(
    const uint8_t* raw_scales,
    uint64_t num_scales,
    uint8_t c4_exp_base,
    uint8_t* dst_packed_4bit,
    uint32_t num_threads) {
    NeonPackC4Result res{};
    res.num_scales = num_scales;
    if (raw_scales == nullptr || dst_packed_4bit == nullptr || num_scales == 0 || (num_scales & 1ULL) != 0) {
        res.error = "pack_c4_scales_neon_36t requires non-null buffers and even num_scales > 0";
        return res;
    }
    res.packed_bytes = num_scales / 2ULL;
    const uint32_t nt = std::max(1u, std::min(num_threads, kPackThreads));
    const uint64_t total_pairs = num_scales / 2ULL;
    const uint32_t actual_threads = static_cast<uint32_t>(
        std::min<uint64_t>(nt, std::max<uint64_t>(1ULL, (total_pairs + 4095ULL) / 4096ULL)));
    res.threads_used = actual_threads;

    const double t0 = steady_now_s();
    std::atomic<uint64_t> total_escapes{0};
    std::vector<std::thread> workers;
    workers.reserve(actual_threads);

    for (uint32_t t = 0; t < actual_threads; ++t) {
        const uint64_t p0 = (total_pairs * t) / actual_threads;
        const uint64_t p1 = (total_pairs * (t + 1u)) / actual_threads;
        workers.emplace_back([&, p0, p1]() {
            uint64_t local_esc = 0;
            uint64_t p = p0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint8x16_t vbase = vdupq_n_u8(c4_exp_base);
            const uint8x16_t vmax = vdupq_n_u8(15u);
            for (; p + 16ULL <= p1; p += 16ULL) {
                const uint8_t* src = raw_scales + p * 2ULL;
                uint8x16_t v0 = vld1q_u8(src);
                uint8x16_t v1 = vld1q_u8(src + 16);
                uint8x16_t d0 = vsubq_u8(v0, vbase);
                uint8x16_t d1 = vsubq_u8(v1, vbase);
                uint8x16_t oob = vorrq_u8(vcgtq_u8(d0, vmax), vcgtq_u8(d1, vmax));
                if (vmaxvq_u8(oob) != 0) {
                    for (uint64_t j = 0; j < 32ULL; ++j) {
                        if (static_cast<uint8_t>(src[j] - c4_exp_base) > 15u) {
                            ++local_esc;
                        }
                    }
                    continue; // Do NOT silently truncate out-of-range scales!
                }
                uint8x16_t evens = vuzp1q_u8(d0, d1);
                uint8x16_t odds = vuzp2q_u8(d0, d1);
                uint8x16_t packed = vorrq_u8(evens, vshlq_n_u8(odds, 4));
                vst1q_u8(dst_packed_4bit + p, packed);
            }
#endif
            for (; p < p1; ++p) {
                const uint8_t d0 = static_cast<uint8_t>(raw_scales[p * 2ULL] - c4_exp_base);
                const uint8_t d1 = static_cast<uint8_t>(raw_scales[p * 2ULL + 1ULL] - c4_exp_base);
                if (d0 > 15u || d1 > 15u) {
                    if (d0 > 15u) ++local_esc;
                    if (d1 > 15u) ++local_esc;
                    continue; // NEVER silently truncate!
                }
                dst_packed_4bit[p] = static_cast<uint8_t>(d0 | (d1 << 4));
            }
            if (local_esc > 0) {
                total_escapes.fetch_add(local_esc, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    const double dt_s = steady_now_s() - t0;
    res.escape_count = total_escapes.load(std::memory_order_relaxed);
    res.elapsed_ms = dt_s * 1000.0;
    res.gb_s = (dt_s > 0.0) ? (static_cast<double>(num_scales + res.packed_bytes) / 1e9) / dt_s : 0.0;

    // DEV-11 STRICT REJECTION: NEVER silently truncate out-of-range scales!
    if (res.escape_count > 0) {
        std::memset(dst_packed_4bit, 0, static_cast<size_t>(res.packed_bytes));
        res.ok = false;
        res.error =
            "DEV-11 C4 scale range overflow: found " + std::to_string(res.escape_count) +
            " scale(s) outside [" + std::to_string(c4_exp_base) + ".." +
            std::to_string(static_cast<uint32_t>(c4_exp_base) + 15u) +
            "]; refusing silent truncation — switch layer/tensor to B2 2-bit PostDelta mode";
        return res;
    }
    res.ok = true;
    return res;
}

NeonPackC4SwizzleResult pack_w13_w2_c4_swizzle_neon_36t(
    const uint8_t* w_primary_fp4,
    const uint8_t* w_primary_sc,
    const uint8_t* w3_fp4,
    const uint8_t* w3_sc,
    uint32_t num_experts,
    uint32_t n_rows,
    uint32_t k_dim,
    bool is_w13,
    uint8_t c4_exp_base,
    uint8_t* dst_c4_tiles,
    uint32_t num_threads) {
    NeonPackC4SwizzleResult res{};
    res.num_experts = num_experts;
    if (w_primary_fp4 == nullptr || w_primary_sc == nullptr || dst_c4_tiles == nullptr ||
        num_experts == 0 || k_dim == 0 || (k_dim % 128u) != 0) {
        res.error = "pack_w13_w2_c4_swizzle_neon_36t: invalid pointers or k_dim not multiple of 128";
        return res;
    }
    if (is_w13) {
        if (w3_fp4 == nullptr || w3_sc == nullptr || (n_rows % 32u) != 0 || n_rows == 0) {
            res.error = "pack_w13_w2_c4_swizzle_neon_36t (W13): requires non-null W3 and n_rows % 32 == 0";
            return res;
        }
    } else {
        if ((n_rows % 64u) != 0 || n_rows == 0) {
            res.error = "pack_w13_w2_c4_swizzle_neon_36t (W2): requires n_rows % 64 == 0";
            return res;
        }
    }

    const uint32_t nt = is_w13 ? (n_rows / 32u) : (n_rows / 64u);
    const uint32_t kt = k_dim / 128u;
    const uint64_t k_fp4_stride = k_dim / 2u;   // bytes per row of raw FP4
    const uint64_t k_sc_stride = k_dim / 32u;   // bytes per row of raw UE8M0 scales
    const uint64_t total_tiles = uint64_t(num_experts) * uint64_t(nt) * uint64_t(kt);
    const uint64_t output_bytes = total_tiles * uint64_t(kC4TileBytes);
    res.nt = nt;
    res.kt = kt;
    res.total_tiles = total_tiles;
    res.output_bytes = output_bytes;

    const uint64_t work_items = uint64_t(num_experts) * uint64_t(nt);
    const uint32_t actual_threads = static_cast<uint32_t>(
        std::min<uint64_t>(std::max(1u, std::min(num_threads, kPackThreads)), work_items));
    res.threads_used = actual_threads;

    const double t0 = steady_now_s();
    std::atomic<uint64_t> total_escapes{0};
    std::vector<std::thread> workers;
    workers.reserve(actual_threads);

    for (uint32_t t = 0; t < actual_threads; ++t) {
        const uint64_t w0 = (work_items * t) / actual_threads;
        const uint64_t w1_end = (work_items * (t + 1u)) / actual_threads;
        workers.emplace_back([&, w0, w1_end]() {
            uint64_t local_esc = 0;
            for (uint64_t wi = w0; wi < w1_end; ++wi) {
                const uint32_t e = static_cast<uint32_t>(wi / nt);
                const uint32_t tile_n = static_cast<uint32_t>(wi % nt);
                const uint64_t exp_fp4_base = uint64_t(e) * uint64_t(n_rows) * k_fp4_stride;
                const uint64_t exp_sc_base = uint64_t(e) * uint64_t(n_rows) * k_sc_stride;

                for (uint32_t tile_k = 0; tile_k < kt; ++tile_k) {
                    uint8_t* tile_dst =
                        dst_c4_tiles +
                        ((uint64_t(e) * uint64_t(nt) + uint64_t(tile_n)) * uint64_t(kt) +
                         uint64_t(tile_k)) *
                            uint64_t(kC4TileBytes);
                    uint8_t* sc_dst = tile_dst;          // First 128 B: 64 rows x 4 scales packed 4-bit (2 B/row)
                    uint8_t* fp4_dst = tile_dst + 128u;  // Next 4,096 B: 64 rows x 64 B FP4

                    const uint64_t k_fp4_off = uint64_t(tile_k) * 64ULL;
                    const uint64_t k_sc_off = uint64_t(tile_k) * 4ULL;

                    // Gather 64 rows x 4 raw UE8M0 scales into stack buffer (256 B), then NEON-pack into 128 B!
                    alignas(16) uint8_t raw_sc_256[256];
                    if (is_w13) {
                        const uint32_t row_base = tile_n * 32u;
                        for (uint32_t r = 0; r < 32u; ++r) {
                            const uint64_t r_idx = uint64_t(row_base + r);
                            const uint8_t* s1 = w_primary_sc + exp_sc_base + r_idx * k_sc_stride + k_sc_off;
                            const uint8_t* s3 = w3_sc + exp_sc_base + r_idx * k_sc_stride + k_sc_off;
                            std::memcpy(raw_sc_256 + r * 4u, s1, 4u);
                            std::memcpy(raw_sc_256 + (32u + r) * 4u, s3, 4u);

                            const uint8_t* f1 = w_primary_fp4 + exp_fp4_base + r_idx * k_fp4_stride + k_fp4_off;
                            const uint8_t* f3 = w3_fp4 + exp_fp4_base + r_idx * k_fp4_stride + k_fp4_off;
                            std::memcpy(fp4_dst + r * 64u, f1, 64u);
                            std::memcpy(fp4_dst + (32u + r) * 64u, f3, 64u);
                        }
                    } else {
                        const uint32_t row_base = tile_n * 64u;
                        for (uint32_t r = 0; r < 64u; ++r) {
                            const uint64_t r_idx = uint64_t(row_base + r);
                            const uint8_t* s2 = w_primary_sc + exp_sc_base + r_idx * k_sc_stride + k_sc_off;
                            std::memcpy(raw_sc_256 + r * 4u, s2, 4u);
                            const uint8_t* f2 = w_primary_fp4 + exp_fp4_base + r_idx * k_fp4_stride + k_fp4_off;
                            std::memcpy(fp4_dst + r * 64u, f2, 64u);
                        }
                    }

#if defined(__ARM_NEON) || defined(__aarch64__)
                    const uint8x16_t vbase = vdupq_n_u8(c4_exp_base);
                    const uint8x16_t vmax = vdupq_n_u8(15u);
                    for (uint32_t b = 0; b < 128u; b += 16u) {
                        uint8x16_t v0 = vld1q_u8(raw_sc_256 + b * 2u);
                        uint8x16_t v1 = vld1q_u8(raw_sc_256 + b * 2u + 16u);
                        uint8x16_t d0 = vsubq_u8(v0, vbase);
                        uint8x16_t d1 = vsubq_u8(v1, vbase);
                        uint8x16_t oob = vorrq_u8(vcgtq_u8(d0, vmax), vcgtq_u8(d1, vmax));
                        if (vmaxvq_u8(oob) != 0) {
                            for (uint32_t j = 0; j < 32u; ++j) {
                                if (static_cast<uint8_t>(raw_sc_256[b * 2u + j] - c4_exp_base) > 15u) {
                                    ++local_esc;
                                }
                            }
                            continue;
                        }
                        uint8x16_t evens = vuzp1q_u8(d0, d1);
                        uint8x16_t odds = vuzp2q_u8(d0, d1);
                        vst1q_u8(sc_dst + b, vorrq_u8(evens, vshlq_n_u8(odds, 4)));
                    }
#else
                    for (uint32_t b = 0; b < 128u; ++b) {
                        const uint8_t d0 = static_cast<uint8_t>(raw_sc_256[b * 2u] - c4_exp_base);
                        const uint8_t d1 = static_cast<uint8_t>(raw_sc_256[b * 2u + 1u] - c4_exp_base);
                        if (d0 > 15u || d1 > 15u) {
                            if (d0 > 15u) ++local_esc;
                            if (d1 > 15u) ++local_esc;
                            continue;
                        }
                        sc_dst[b] = static_cast<uint8_t>(d0 | (d1 << 4));
                    }
#endif
                }
            }
            if (local_esc > 0) {
                total_escapes.fetch_add(local_esc, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    const double dt_s = steady_now_s() - t0;
    res.escape_count = total_escapes.load(std::memory_order_relaxed);
    res.elapsed_ms = dt_s * 1000.0;
    const uint64_t in_bytes =
        total_tiles * (4096ULL + 256ULL);
    res.gb_s = (dt_s > 0.0) ? (static_cast<double>(in_bytes + output_bytes) / 1e9) / dt_s : 0.0;

    if (res.escape_count > 0) {
        std::memset(dst_c4_tiles, 0, static_cast<size_t>(output_bytes));
        res.ok = false;
        res.error =
            "DEV-11 C4 swizzle scale overflow: found " + std::to_string(res.escape_count) +
            " scale(s) outside [" + std::to_string(c4_exp_base) + ".." +
            std::to_string(static_cast<uint32_t>(c4_exp_base) + 15u) + "]";
        return res;
    }
    res.ok = true;
    return res;
}

NeonPackSplitZip12Result pack_splitzip12_bf16_neon_36t(
    const uint16_t* raw_bf16,
    uint64_t num_elems,
    uint8_t exp_base,
    uint8_t* dst_exp4_pk,
    uint8_t* dst_sm_u8,
    std::vector<uint32_t>& esc_indices_out,
    std::vector<uint16_t>& esc_vals_out,
    uint32_t num_threads) {
    NeonPackSplitZip12Result res{};
    res.num_elems = num_elems;
    esc_indices_out.clear();
    esc_vals_out.clear();

    if (raw_bf16 == nullptr || dst_exp4_pk == nullptr || dst_sm_u8 == nullptr ||
        num_elems == 0 || (num_elems & 1ULL) != 0) {
        res.error = "pack_splitzip12_bf16_neon_36t requires non-null buffers and even num_elems > 0";
        return res;
    }
    res.exp4_bytes = num_elems / 2ULL;
    res.sm_bytes = num_elems;

    const uint32_t nt = std::max(1u, std::min(num_threads, kPackThreads));
    const uint64_t total_pairs = num_elems / 2ULL;
    const uint32_t actual_threads = static_cast<uint32_t>(
        std::min<uint64_t>(nt, std::max<uint64_t>(1ULL, (total_pairs + 4095ULL) / 4096ULL)));
    res.threads_used = actual_threads;

    std::vector<std::vector<uint32_t>> thread_esc_idx(actual_threads);
    std::vector<std::vector<uint16_t>> thread_esc_val(actual_threads);

    const double t0 = steady_now_s();
    std::vector<std::thread> workers;
    workers.reserve(actual_threads);

    for (uint32_t t = 0; t < actual_threads; ++t) {
        const uint64_t p0 = (total_pairs * t) / actual_threads;
        const uint64_t p1 = (total_pairs * (t + 1u)) / actual_threads;
        workers.emplace_back([&, t, p0, p1]() {
            auto& local_idx = thread_esc_idx[t];
            auto& local_val = thread_esc_val[t];
            uint64_t p = p0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint8x16_t vbase = vdupq_n_u8(exp_base);
            const uint8x16_t vmax14 = vdupq_n_u8(14u);
            const uint8x16_t v15 = vdupq_n_u8(15u);
            const uint16x8_t v7f = vdupq_n_u16(0x007Fu);
            const uint16x8_t v80 = vdupq_n_u16(0x0080u);
            for (; p + 8ULL <= p1; p += 8ULL) {
                const uint64_t base_e = p * 2ULL;
                uint16x8_t b0 = vld1q_u16(raw_bf16 + base_e);
                uint16x8_t b1 = vld1q_u16(raw_bf16 + base_e + 8);

                uint16x8_t sm0 = vorrq_u16(vandq_u16(vshrq_n_u16(b0, 8), v80), vandq_u16(b0, v7f));
                uint16x8_t sm1 = vorrq_u16(vandq_u16(vshrq_n_u16(b1, 8), v80), vandq_u16(b1, v7f));
                vst1q_u8(dst_sm_u8 + base_e, vcombine_u8(vmovn_u16(sm0), vmovn_u16(sm1)));

                uint8x16_t exps = vcombine_u8(
                    vmovn_u16(vshrq_n_u16(b0, 7)), vmovn_u16(vshrq_n_u16(b1, 7)));
                uint8x16_t delta = vsubq_u8(exps, vbase);
                uint8x16_t is_esc = vcgtq_u8(delta, vmax14);
                uint8x16_t code = vbslq_u8(is_esc, v15, delta);

                uint8x8_t ev = vget_low_u8(vuzp1q_u8(code, code));
                uint8x8_t od = vget_low_u8(vuzp2q_u8(code, code));
                vst1_u8(dst_exp4_pk + p, vorr_u8(ev, vshl_n_u8(od, 4)));

                if (vmaxvq_u8(is_esc) != 0) {
                    for (uint64_t j = 0; j < 16ULL; ++j) {
                        uint16_t bf = raw_bf16[base_e + j];
                        uint8_t ex = static_cast<uint8_t>((bf >> 7) & 0xFFu);
                        if (static_cast<uint8_t>(ex - exp_base) > 14u) {
                            local_idx.push_back(static_cast<uint32_t>(base_e + j));
                            local_val.push_back(bf);
                        }
                    }
                }
            }
#endif
            for (; p < p1; ++p) {
                const uint64_t e0_idx = p * 2ULL;
                const uint64_t e1_idx = e0_idx + 1ULL;
                const uint16_t bf0 = raw_bf16[e0_idx];
                const uint16_t bf1 = raw_bf16[e1_idx];
                dst_sm_u8[e0_idx] = static_cast<uint8_t>(((bf0 >> 8) & 0x80u) | (bf0 & 0x7Fu));
                dst_sm_u8[e1_idx] = static_cast<uint8_t>(((bf1 >> 8) & 0x80u) | (bf1 & 0x7Fu));
                const uint8_t d0 = static_cast<uint8_t>(((bf0 >> 7) & 0xFFu) - exp_base);
                const uint8_t d1 = static_cast<uint8_t>(((bf1 >> 7) & 0xFFu) - exp_base);
                uint8_t c0 = d0;
                uint8_t c1 = d1;
                if (d0 > 14u) {
                    c0 = 15u;
                    local_idx.push_back(static_cast<uint32_t>(e0_idx));
                    local_val.push_back(bf0);
                }
                if (d1 > 14u) {
                    c1 = 15u;
                    local_idx.push_back(static_cast<uint32_t>(e1_idx));
                    local_val.push_back(bf1);
                }
                dst_exp4_pk[p] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    size_t total_esc = 0;
    for (const auto& v : thread_esc_idx) total_esc += v.size();
    esc_indices_out.reserve(total_esc);
    esc_vals_out.reserve(total_esc);
    for (uint32_t t = 0; t < actual_threads; ++t) {
        esc_indices_out.insert(
            esc_indices_out.end(), thread_esc_idx[t].begin(), thread_esc_idx[t].end());
        esc_vals_out.insert(
            esc_vals_out.end(), thread_esc_val[t].begin(), thread_esc_val[t].end());
    }

    const double dt_s = steady_now_s() - t0;
    res.escape_count = total_esc;
    res.elapsed_ms = dt_s * 1000.0;
    const uint64_t total_rw = (num_elems * 2ULL) + res.exp4_bytes + res.sm_bytes;
    res.gb_s = (dt_s > 0.0) ? (static_cast<double>(total_rw) / 1e9) / dt_s : 0.0;
    res.ok = true;
    return res;
}

NeonPackSplitZip12TiledResult pack_splitzip12_tile_esc_off_neon_36t(
    const uint16_t* raw_bf16,
    uint32_t rows,
    uint32_t cols,
    uint8_t exp_base,
    uint8_t* dst_exp4_pk,
    uint8_t* dst_sm_u8,
    std::vector<uint32_t>& tile_esc_off_out,
    std::vector<uint32_t>& tile_esc_val_out,
    std::vector<uint32_t>& row_esc_off_out,
    std::vector<uint16_t>& row_esc_idx_out,
    std::vector<uint16_t>& row_esc_val_out,
    uint32_t num_threads) {
    NeonPackSplitZip12TiledResult res{};
    res.rows = rows;
    res.cols = cols;
    tile_esc_off_out.clear();
    tile_esc_val_out.clear();
    row_esc_off_out.clear();
    row_esc_idx_out.clear();
    row_esc_val_out.clear();

    if (raw_bf16 == nullptr || dst_exp4_pk == nullptr || dst_sm_u8 == nullptr ||
        rows == 0 || cols == 0 || (rows % 32u) != 0 || (cols % 128u) != 0) {
        res.error =
            "pack_splitzip12_tile_esc_off_neon_36t requires rows % 32 == 0 and cols % 128 == 0";
        return res;
    }
    if (uint32_t(exp_base) + 14u > 255u) {
        res.error =
            "pack_splitzip12_tile_esc_off_neon_36t: exp_base > 241 would overflow 4-bit exponent code range";
        return res;
    }

    const uint32_t tiles_r = rows / 32u;
    const uint32_t tiles_k = cols / 128u;
    const uint32_t total_tiles = tiles_r * tiles_k;
    res.tiles_r = tiles_r;
    res.tiles_k = tiles_k;
    res.total_tiles = total_tiles;
    res.exp4_bytes = uint64_t(rows) * uint64_t(cols / 2u);
    res.sm_bytes = uint64_t(rows) * uint64_t(cols);

    // UP1-P13: Centralized 24T default (env-tunable up to 28T, clamped to 16T under VM pressure).
    const uint32_t actual_threads = omlx::v41::resolve_v41_pack_threads(num_threads, tiles_r);
    res.threads_used = actual_threads;

    // Per-tile escape lists and per-row escape counts/lists for deterministic 36T parallel packing
    std::vector<std::vector<uint32_t>> per_tile_vals(total_tiles);
    std::vector<std::vector<uint16_t>> per_row_idx(rows);
    std::vector<std::vector<uint16_t>> per_row_val(rows);

    const double t0 = steady_now_s();
    std::vector<std::thread> workers;
    workers.reserve(actual_threads);

    for (uint32_t t = 0; t < actual_threads; ++t) {
        const uint32_t tr0 = (tiles_r * t) / actual_threads;
        const uint32_t tr1 = (tiles_r * (t + 1u)) / actual_threads;
        workers.emplace_back([&, tr0, tr1]() {
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint8x16_t vbase = vdupq_n_u8(exp_base);
            const uint8x16_t vmax14 = vdupq_n_u8(14u);
            const uint8x16_t v15 = vdupq_n_u8(15u);
            const uint16x8_t v7f = vdupq_n_u16(0x007Fu);
            const uint16x8_t v80 = vdupq_n_u16(0x0080u);
#endif
            for (uint32_t tr = tr0; tr < tr1; ++tr) {
                const uint32_t r_base = tr * 32u;
                for (uint32_t lr = 0; lr < 32u; ++lr) {
                    const uint32_t row = r_base + lr;
                    const uint16_t* row_src = raw_bf16 + uint64_t(row) * uint64_t(cols);
                    uint8_t* row_exp4 = dst_exp4_pk + uint64_t(row) * uint64_t(cols / 2u);
                    uint8_t* row_sm = dst_sm_u8 + uint64_t(row) * uint64_t(cols);
                    auto& r_idx = per_row_idx[row];
                    auto& r_val = per_row_val[row];

                    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                        const uint32_t tile_id = tr * tiles_k + tk;
                        auto& t_vals = per_tile_vals[tile_id];
                        const uint32_t k_base = tk * 128u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        for (uint32_t lk = 0; lk < 128u; lk += 16u) {
                            const uint32_t col = k_base + lk;
                            uint16x8_t b0 = vld1q_u16(row_src + col);
                            uint16x8_t b1 = vld1q_u16(row_src + col + 8u);

                            uint16x8_t sm0 = vorrq_u16(
                                vandq_u16(vshrq_n_u16(b0, 8), v80), vandq_u16(b0, v7f));
                            uint16x8_t sm1 = vorrq_u16(
                                vandq_u16(vshrq_n_u16(b1, 8), v80), vandq_u16(b1, v7f));
                            vst1q_u8(row_sm + col, vcombine_u8(vmovn_u16(sm0), vmovn_u16(sm1)));

                            uint8x16_t exps = vcombine_u8(
                                vmovn_u16(vshrq_n_u16(b0, 7)), vmovn_u16(vshrq_n_u16(b1, 7)));
                            uint8x16_t delta = vsubq_u8(exps, vbase);
                            uint8x16_t is_esc = vcgtq_u8(delta, vmax14);
                            uint8x16_t code = vbslq_u8(is_esc, v15, delta);

                            uint8x8_t ev = vget_low_u8(vuzp1q_u8(code, code));
                            uint8x8_t od = vget_low_u8(vuzp2q_u8(code, code));
                            vst1_u8(row_exp4 + (col >> 1), vorr_u8(ev, vshl_n_u8(od, 4)));

                            if (vmaxvq_u8(is_esc) != 0) {
                                for (uint32_t j = 0; j < 16u; ++j) {
                                    const uint16_t bf = row_src[col + j];
                                    const uint8_t ex = static_cast<uint8_t>((bf >> 7) & 0xFFu);
                                    if (static_cast<uint8_t>(ex - exp_base) > 14u) {
                                        const uint32_t local_k = lk + j;
                                        const uint32_t packed =
                                            ((lr & 0x1Fu) << 24) | ((local_k & 0x7Fu) << 16) | uint32_t(bf);
                                        t_vals.push_back(packed);
                                        r_idx.push_back(static_cast<uint16_t>(col + j));
                                        r_val.push_back(bf);
                                    }
                                }
                            }
                        }
#else
                        for (uint32_t lk = 0; lk < 128u; lk += 2u) {
                            const uint32_t c0 = k_base + lk;
                            const uint32_t c1 = c0 + 1u;
                            const uint16_t bf0 = row_src[c0];
                            const uint16_t bf1 = row_src[c1];
                            row_sm[c0] = static_cast<uint8_t>(((bf0 >> 8) & 0x80u) | (bf0 & 0x7Fu));
                            row_sm[c1] = static_cast<uint8_t>(((bf1 >> 8) & 0x80u) | (bf1 & 0x7Fu));
                            uint8_t d0 = static_cast<uint8_t>(((bf0 >> 7) & 0xFFu) - exp_base);
                            uint8_t d1 = static_cast<uint8_t>(((bf1 >> 7) & 0xFFu) - exp_base);
                            if (d0 > 14u) {
                                d0 = 15u;
                                t_vals.push_back(((lr & 0x1Fu) << 24) | ((lk & 0x7Fu) << 16) | uint32_t(bf0));
                                r_idx.push_back(static_cast<uint16_t>(c0));
                                r_val.push_back(bf0);
                            }
                            if (d1 > 14u) {
                                d1 = 15u;
                                t_vals.push_back(((lr & 0x1Fu) << 24) | (((lk + 1u) & 0x7Fu) << 16) | uint32_t(bf1));
                                r_idx.push_back(static_cast<uint16_t>(c1));
                                r_val.push_back(bf1);
                            }
                            row_exp4[c0 >> 1] = static_cast<uint8_t>((d0 & 0x0Fu) | ((d1 & 0x0Fu) << 4));
                        }
#endif
                    }
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    // Build tile_esc_off[total_tiles + 1] CSR and flat tile_esc_val
    tile_esc_off_out.resize(uint64_t(total_tiles) + 1ULL, 0u);
    uint64_t tile_total = 0;
    for (uint32_t tid = 0; tid < total_tiles; ++tid) {
        tile_esc_off_out[tid] = static_cast<uint32_t>(tile_total);
        tile_total += per_tile_vals[tid].size();
    }
    tile_esc_off_out[total_tiles] = static_cast<uint32_t>(tile_total);
    tile_esc_val_out.reserve(tile_total);
    for (uint32_t tid = 0; tid < total_tiles; ++tid) {
        tile_esc_val_out.insert(
            tile_esc_val_out.end(), per_tile_vals[tid].begin(), per_tile_vals[tid].end());
    }

    // Build row_esc_off[rows + 1] CSR and flat row_esc_idx / row_esc_val
    row_esc_off_out.resize(uint64_t(rows) + 1ULL, 0u);
    uint64_t row_total = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        row_esc_off_out[r] = static_cast<uint32_t>(row_total);
        row_total += per_row_idx[r].size();
    }
    row_esc_off_out[rows] = static_cast<uint32_t>(row_total);
    row_esc_idx_out.reserve(row_total);
    row_esc_val_out.reserve(row_total);
    for (uint32_t r = 0; r < rows; ++r) {
        row_esc_idx_out.insert(row_esc_idx_out.end(), per_row_idx[r].begin(), per_row_idx[r].end());
        row_esc_val_out.insert(row_esc_val_out.end(), per_row_val[r].begin(), per_row_val[r].end());
    }

    const double dt_s = steady_now_s() - t0;
    res.escape_count = tile_total;
    res.elapsed_ms = dt_s * 1000.0;
    const uint64_t total_rw =
        (uint64_t(rows) * uint64_t(cols) * 2ULL) + res.exp4_bytes + res.sm_bytes;
    res.gb_s = (dt_s > 0.0) ? (static_cast<double>(total_rw) / 1e9) / dt_s : 0.0;
    res.ok = true;
    return res;
}

bool validate_v41_mmap_flags(int mmap_flags, std::string& error_out) {
    if ((mmap_flags & MAP_PRIVATE) != 0) {
        error_out =
            "HARD GUARD (v3 Pillar 1): MAP_PRIVATE is strictly BANNED (3-4x slower cold load on macOS 27.2.1); "
            "use MAP_SHARED with PROT_READ and newBufferWithBytesNoCopy:";
        return false;
    }
    if ((mmap_flags & MAP_SHARED) == 0) {
        error_out = "HARD GUARD (v3 Pillar 1): mmap_flags must specify MAP_SHARED";
        return false;
    }
    return true;
}

std::array<uint8_t, 32> compute_sha256(const void* data, size_t len) {
    std::array<uint8_t, 32> digest{};
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t remaining = len;
    constexpr size_t kStep = 1ULL << 30;
    while (remaining > 0) {
        const size_t n = std::min(remaining, kStep);
        CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(n));
        p += n;
        remaining -= n;
    }
    CC_SHA256_Final(digest.data(), &ctx);
    return digest;
}

std::string sha256_to_hex(const std::array<uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

double measure_mincore_pct(void* addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return 0.0;
    }
    const size_t np = (len + kArenaPageSize - 1ULL) / kArenaPageSize;
    std::vector<char> vec(np, 0);
    if (mincore(addr, len, vec.data()) != 0) {
        return -1.0;
    }
    size_t incore = 0;
    for (size_t i = 0; i < np; ++i) {
        if ((vec[i] & MINCORE_INCORE) != 0) {
            ++incore;
        }
    }
    return 100.0 * static_cast<double>(incore) / static_cast<double>(np);
}

bool write_omlx_v41_arena_file(
    const std::string& path,
    const std::vector<ArenaSlabWriteSpec>& slabs,
    bool use_nocache,
    std::string& error_out) {
    if (slabs.empty() || slabs.size() > kMaxResidencySets) {
        error_out = "arena slab count must be in 1..32";
        return false;
    }

    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    if (use_nocache) {
        fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
        fcntl(fd, F_RDAHEAD, 0);
#endif
    }

    const uint64_t header_bytes =
        sizeof(ArenaFileHeader) + slabs.size() * sizeof(ArenaSlabDiskHeader);
    const uint64_t first_slab_offset = align_up(header_bytes, kArenaPageSize);

    ArenaFileHeader hdr{};
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = kArenaFileMagic;
    hdr.version = kArenaFileVersion;
    hdr.num_slabs = static_cast<uint32_t>(slabs.size());

    std::vector<ArenaSlabDiskHeader> entries(slabs.size());
    uint64_t cur_off = first_slab_offset;
    for (size_t i = 0; i < slabs.size(); ++i) {
        const auto& sp = slabs[i];
        if (sp.data == nullptr || sp.byte_length == 0) {
            close(fd);
            error_out = "null or zero-length slab payload at index " + std::to_string(i);
            return false;
        }
        const uint64_t aligned_len = align_up(sp.byte_length, kArenaPageSize);
        auto& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        e.slab_id = sp.slab_id;
        e.role = static_cast<uint32_t>(sp.role);
        e.layer_lo = sp.layer_lo;
        e.layer_hi = sp.layer_hi;
        e.file_offset = cur_off;
        e.byte_length = aligned_len;

        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        const uint8_t* p = static_cast<const uint8_t*>(sp.data);
        uint64_t rem = sp.byte_length;
        while (rem > 0) {
            const uint64_t n = std::min<uint64_t>(rem, 1ULL << 30);
            CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(n));
            p += n;
            rem -= n;
        }
        if (aligned_len > sp.byte_length) {
            std::vector<uint8_t> zeros(aligned_len - sp.byte_length, 0);
            CC_SHA256_Update(&ctx, zeros.data(), static_cast<CC_LONG>(zeros.size()));
        }
        CC_SHA256_Final(e.sha256, &ctx);

        if (sp.role == kSlabRoleEngramEcf4) {
            hdr.engram_slabs += 1u;
        } else {
            hdr.backbone_slabs += 1u;
        }
        hdr.total_payload_bytes += aligned_len;
        cur_off += aligned_len;
    }

    std::vector<uint8_t> hdr_buf(first_slab_offset, 0);
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(
        hdr_buf.data() + sizeof(hdr), entries.data(),
        entries.size() * sizeof(ArenaSlabDiskHeader));

    auto write_all = [&](const uint8_t* src, uint64_t len) -> bool {
        uint64_t done = 0;
        while (done < len) {
            const size_t step = static_cast<size_t>(std::min<uint64_t>(len - done, 16ULL << 20));
            ssize_t w = write(fd, src + done, step);
            if (w <= 0) {
                error_out = "write failed: " + std::string(std::strerror(errno));
                return false;
            }
            done += static_cast<uint64_t>(w);
        }
        return true;
    };

    if (!write_all(hdr_buf.data(), hdr_buf.size())) {
        close(fd);
        return false;
    }
    for (size_t i = 0; i < slabs.size(); ++i) {
        if (!write_all(static_cast<const uint8_t*>(slabs[i].data), slabs[i].byte_length)) {
            close(fd);
            return false;
        }
        const uint64_t pad = entries[i].byte_length - slabs[i].byte_length;
        if (pad > 0) {
            std::vector<uint8_t> zeros(pad, 0);
            if (!write_all(zeros.data(), zeros.size())) {
                close(fd);
                return false;
            }
        }
    }
    fsync(fd);
    close(fd);
    return true;
}

bool pread_nocache_16t_chunked(
    const std::string& path,
    void* dst,
    uint64_t file_offset,
    uint64_t total_bytes,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out) {
    chunks_used_out = 0;
    if (total_bytes == 0) {
        return true;
    }
    if (dst == nullptr) {
        error_out = "pread_nocache_16t_chunked: null destination";
        return false;
    }
    if (max_chunk_bytes == 0 || max_chunk_bytes > kMaxStreamingChunkBytes) {
        max_chunk_bytes = kMaxStreamingChunkBytes;
    }

    struct ScopedFd {
        int fd = -1;
        ~ScopedFd() {
            if (fd >= 0) close(fd);
        }
    };
    ScopedFd fd_guard{open(path.c_str(), O_RDONLY)};
    const int fd = fd_guard.fd;
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
    fcntl(fd, F_RDAHEAD, 0);
#endif
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        error_out = "fstat/bounds failed on " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_offset > file_size || total_bytes > file_size - file_offset) {
        error_out = "fstat/bounds failed on " + path;
        return false;
    }

    // Apple Silicon XNU cluster_io requires 16 KiB aligned (buf, offset, len) for true zero-UBC F_NOCACHE DMA!
    constexpr uint64_t kAlign = 16384ULL;
    constexpr uint64_t kStripeBytes = 4ULL << 20; // 4 MiB aligned scratch per worker (<= 64 MiB @ 16T)
    char* out_base = static_cast<char*>(dst);
    std::atomic<bool> failed{false};
    std::atomic<int> saved_errno{0};
    auto record_errno = [&](int err_code) {
        int expected = 0;
        saved_errno.compare_exchange_strong(expected, err_code, std::memory_order_relaxed);
    };

    for (uint64_t chunk_off = 0; chunk_off < total_bytes; chunk_off += max_chunk_bytes) {
        const uint64_t chunk_len = std::min(max_chunk_bytes, total_bytes - chunk_off);
        chunks_used_out += 1u;

        std::atomic<uint64_t> next_rel{0};
        const uint32_t n_threads = static_cast<uint32_t>(std::min<uint64_t>(
            kPreadThreads,
            std::max<uint64_t>(1ULL, (chunk_len + kStripeBytes - 1ULL) / kStripeBytes)));

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                std::unique_ptr<char, decltype(&std::free)> abuf(nullptr, &std::free);
                auto ensure_abuf = [&]() -> bool {
                    if (abuf) return true;
                    void* raw_abuf = nullptr;
                    if (posix_memalign(&raw_abuf, static_cast<size_t>(kAlign),
                                       static_cast<size_t>(kStripeBytes + 2ULL * kAlign)) != 0 || !raw_abuf) {
                        record_errno(ENOMEM);
                        failed.store(true, std::memory_order_relaxed);
                        return false;
                    }
                    abuf.reset(static_cast<char*>(raw_abuf));
                    return true;
                };
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint64_t rel = next_rel.fetch_add(kStripeBytes, std::memory_order_relaxed);
                    if (rel >= chunk_len) {
                        break;
                    }
                    const uint64_t sz = std::min(kStripeBytes, chunk_len - rel);
                    const uint64_t req_off = file_offset + chunk_off + rel;
                    char* dst_ptr = out_base + chunk_off + rel;
                    // Fast path: direct 16 KiB-aligned F_NOCACHE pread straight into dst (0 bounce-buffer memcpy!)
                    const bool direct_aligned =
                        ((reinterpret_cast<uintptr_t>(dst_ptr) & (kAlign - 1u)) == 0u) &&
                        ((req_off & (kAlign - 1ULL)) == 0ULL) &&
                        ((sz & (kAlign - 1ULL)) == 0ULL);
                    if (direct_aligned) {
                        uint64_t done = 0;
                        while (done < sz) {
                            ssize_t r = pread(fd, dst_ptr + done, static_cast<size_t>(sz - done),
                                              static_cast<off_t>(req_off + done));
                            if (r < 0 && errno == EINTR) {
                                continue;
                            }
                            if (r <= 0) {
                                record_errno((r < 0) ? errno : EIO);
                                failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                            done += static_cast<uint64_t>(r);
                        }
                    } else {
                        if (!ensure_abuf()) {
                            return;
                        }
                        const uint64_t a_off = req_off & ~(kAlign - 1ULL);
                        const size_t head_pad = static_cast<size_t>(req_off - a_off);
                        const uint64_t raw_end = req_off + sz;
                        const uint64_t a_end = std::min<uint64_t>(
                            file_size,
                            (raw_end + kAlign - 1ULL) & ~(kAlign - 1ULL));
                        const uint64_t a_len = a_end - a_off;
                        uint64_t done = 0;
                        while (done < a_len) {
                            ssize_t r = pread(fd, abuf.get() + done, static_cast<size_t>(a_len - done),
                                              static_cast<off_t>(a_off + done));
                            if (r < 0 && errno == EINTR) {
                                continue;
                            }
                            if (r <= 0) {
                                record_errno((r < 0) ? errno : EIO);
                                failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                            done += static_cast<uint64_t>(r);
                        }
                        std::memcpy(dst_ptr, abuf.get() + head_pad, static_cast<size_t>(sz));
                    }
                }
            });
        }
        for (auto& th : workers) {
            th.join();
        }
        if (failed.load(std::memory_order_relaxed)) {
            close(fd);
            error_out = "16T F_NOCACHE pread failed on " + path + ": " +
                        std::strerror(saved_errno.load(std::memory_order_relaxed));
            return false;
        }
    }

    close(fd);
    return true;
}

namespace {

// NP-11 (RT1-D1-22): Persistent 8T F_NOCACHE IO pool (8 thread spawns total across all 82 shards
// + 4 Engram tensors + 112 MTP tensors, eliminating 1,101 backbone + 11,914 Engram pread spawns!).
class PersistentIoPool8T {
public:
    static constexpr uint32_t kNumWorkers = kColdLoadPreadThreads; // 8u

    PersistentIoPool8T() {
        workers_.reserve(kNumWorkers);
        for (uint32_t t = 0u; t < kNumWorkers; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
            spawn_count_.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    ~PersistentIoPool8T() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    PersistentIoPool8T(const PersistentIoPool8T&) = delete;
    PersistentIoPool8T& operator=(const PersistentIoPool8T&) = delete;

    void run(uint32_t active_threads, const std::function<void(uint32_t tid, char*& abuf)>& fn) {
        const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(active_threads, kNumWorkers));
        std::lock_guard<std::mutex> call_lk(call_mu_);
        dispatch_count_.fetch_add(1u, std::memory_order_relaxed);
        if (nt == 1u) {
            // Fast single-thread inline path for tiny edge reads (0 wakeups, 0 spawns)
            char* local_abuf = nullptr;
            try {
                fn(0u, local_abuf);
            } catch (...) {
                if (local_abuf != nullptr) std::free(local_abuf);
                throw;
            }
            if (local_abuf != nullptr) std::free(local_abuf);
            return;
        }
        std::exception_ptr rethrow_exc = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = &fn;
            first_exc_ = nullptr;
            active_workers_ = nt;
            remaining_ = nt;
            ++epoch_;
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0u; });
            task_fn_ = nullptr;
            rethrow_exc = first_exc_;
            first_exc_ = nullptr;
        }
        if (rethrow_exc) {
            std::rethrow_exception(rethrow_exc);
        }
    }

    uint64_t spawn_count() const noexcept {
        return spawn_count_.load(std::memory_order_relaxed);
    }
    uint64_t dispatch_count() const noexcept {
        return dispatch_count_.load(std::memory_order_relaxed);
    }

private:
    void worker_loop(uint32_t tid) {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        char* abuf = nullptr;
        uint64_t my_epoch = 0u;
        while (true) {
            const std::function<void(uint32_t, char*&)>* fn = nullptr;
            bool run_me = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, my_epoch]() { return stop_ || epoch_ != my_epoch; });
                if (stop_) break;
                my_epoch = epoch_;
                if (tid < active_workers_ && task_fn_ != nullptr) {
                    fn = task_fn_;
                    run_me = true;
                }
            }
            if (run_me && fn != nullptr) {
                std::exception_ptr worker_exc = nullptr;
                try {
                    (*fn)(tid, abuf);
                } catch (...) {
                    worker_exc = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (worker_exc && !first_exc_) {
                    first_exc_ = worker_exc;
                }
                if (--remaining_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
        if (abuf != nullptr) {
            std::free(abuf);
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(uint32_t, char*&)>* task_fn_ = nullptr;
    std::exception_ptr first_exc_ = nullptr;
    uint64_t epoch_ = 0u;
    uint32_t active_workers_ = 0u;
    uint32_t remaining_ = 0u;
    bool stop_ = false;
    std::atomic<uint64_t> spawn_count_{0u};
    std::atomic<uint64_t> dispatch_count_{0u};
};

PersistentIoPool8T& global_io_pool_8t() {
    static PersistentIoPool8T pool;
    return pool;
}

bool ensure_aligned_stripe_buf(char*& abuf, uint64_t align_bytes, uint64_t stripe_bytes) {
    if (abuf != nullptr) return true;
    void* raw = nullptr;
    if (posix_memalign(&raw, static_cast<size_t>(align_bytes),
                       static_cast<size_t>(stripe_bytes + 2ULL * align_bytes)) != 0 ||
        raw == nullptr) {
        return false;
    }
    abuf = static_cast<char*>(raw);
    return true;
}

} // namespace

EofSafeDmaSpan compute_eof_safe_dma_span(
    uint64_t abs_begin,
    uint64_t abs_end,
    uint64_t file_size) noexcept {
    EofSafeDmaSpan s{};
    if (abs_end < abs_begin || abs_end > file_size) {
        s.valid = false;
        return s;
    }
    constexpr uint64_t kAlign = kArenaPageSize; // 16384ULL
    const uint64_t aligned_min = abs_begin & ~(kAlign - 1ULL);
    const uint64_t tail_span = abs_end - aligned_min;
    const uint64_t min_span = std::max<uint64_t>(tail_span, 64ULL);
    const uint64_t mapped_len = align_up(min_span, kAlign);
    if (mapped_len < min_span) {
        s.valid = false;
        return s;
    }
    const uint64_t bulk_end = std::max<uint64_t>(aligned_min, abs_end & ~(kAlign - 1ULL));
    const uint64_t bulk_len = bulk_end - aligned_min;
    const uint64_t rem = abs_end - bulk_end;
    const uint64_t avail_at_bulk_end = file_size - bulk_end;
    const uint64_t rem_roundup = (rem > 0ULL) ? align_up(rem, kAlign) : 0ULL;
    const uint64_t read_len_roundup = (rem > 0ULL) ? std::min<uint64_t>(avail_at_bulk_end, rem_roundup) : 0ULL;
    const uint64_t read_len_exact = (rem > 0ULL) ? std::min<uint64_t>(avail_at_bulk_end, rem) : 0ULL;

    // Hard soundness invariants (RT1-D1-22):
    //   1. Never read past EOF
    //   2. Never write past mapped_len
    if (bulk_end + read_len_roundup > file_size || bulk_len + read_len_roundup > mapped_len) {
        s.valid = false;
        return s;
    }
    s.aligned_min = aligned_min;
    s.tail_span = tail_span;
    s.mapped_len = mapped_len;
    s.head_pad = abs_begin - aligned_min;
    s.bulk_end = bulk_end;
    s.bulk_len = bulk_len;
    s.rem = rem;
    s.read_len_roundup = read_len_roundup;
    s.read_len_exact = read_len_exact;
    s.valid = true;
    return s;
}

uint64_t io_pool_spawn_count() noexcept {
    return global_io_pool_8t().spawn_count();
}

uint64_t io_pool_dispatch_count() noexcept {
    return global_io_pool_8t().dispatch_count();
}

bool check_m5pack_disk_headroom(
    const std::string& dst_dir,
    uint64_t expected_pack_bytes,
    uint64_t& avail_bytes_out,
    std::string& error_out) {
    avail_bytes_out = 0ULL;
    struct statvfs vfs{};
    if (::statvfs(dst_dir.c_str(), &vfs) != 0) {
        error_out = "statvfs(" + dst_dir + ") failed: " + std::strerror(errno);
        return false;
    }
    const uint64_t unit = (vfs.f_frsize > 0u) ? static_cast<uint64_t>(vfs.f_frsize)
                                              : static_cast<uint64_t>(vfs.f_bsize);
    const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * unit;
    avail_bytes_out = avail;
    if (expected_pack_bytes > UINT64_MAX - kM5PackMinHeadroomBytes) {
        error_out = "M5PACKV3 disk gate overflow on expected_pack_bytes";
        return false;
    }
    const uint64_t required = expected_pack_bytes + kM5PackMinHeadroomBytes;
    if (avail < required) {
        error_out = "M5PACKV3 disk gate REJECTED: available " + std::to_string(avail) +
                    " B < required " + std::to_string(required) +
                    " B (pack=" + std::to_string(expected_pack_bytes) +
                    " B + 64 GiB mandatory headroom)";
        return false;
    }
    return true;
}

uint32_t crc32c_arm64(const void* data, size_t len, uint32_t init_crc) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~init_crc;
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (i + 8u <= len) {
        uint64_t v = 0u;
        std::memcpy(&v, p + i, 8u);
        crc = __crc32cd(crc, v);
        i += 8u;
    }
    while (i + 4u <= len) {
        uint32_t v = 0u;
        std::memcpy(&v, p + i, 4u);
        crc = __crc32cw(crc, v);
        i += 4u;
    }
    while (i < len) {
        crc = __crc32cb(crc, p[i++]);
    }
#else
    for (; i < len; ++i) {
        crc ^= uint32_t(p[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1u)));
        }
    }
#endif
    return ~crc;
}

bool pread_nocache_8t_eof_safe_fd(
    int fd,
    uint64_t file_size,
    void* dst,
    uint64_t mapped_len,
    uint64_t file_offset,
    uint64_t tail_span,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out) {
    chunks_used_out = 0u;
    if (tail_span == 0ULL) {
        if (dst != nullptr && mapped_len > 0ULL) {
            std::memset(dst, 0, static_cast<size_t>(mapped_len));
        }
        return true;
    }
    if (fd < 0 || dst == nullptr) {
        error_out = "pread_nocache_8t_eof_safe_fd: invalid fd or null dst";
        return false;
    }
    constexpr uint64_t kAlign = 16384ULL;
    constexpr uint64_t kStripeBytes = 4ULL << 20;
    if ((file_offset & (kAlign - 1ULL)) != 0ULL ||
        (reinterpret_cast<uintptr_t>(dst) & (kAlign - 1u)) != 0u) {
        error_out = "pread_nocache_8t_eof_safe_fd: dst and file_offset MUST be 16 KiB aligned";
        return false;
    }
    if (file_offset > file_size || tail_span > file_size - file_offset) {
        error_out = "pread_nocache_8t_eof_safe_fd: requested span exceeds file_size";
        return false;
    }
    const EofSafeDmaSpan sp = compute_eof_safe_dma_span(file_offset, file_offset + tail_span, file_size);
    if (!sp.valid || mapped_len < sp.mapped_len) {
        error_out = "pread_nocache_8t_eof_safe_fd: mapped_len (" + std::to_string(mapped_len) +
                    ") < required aligned mapped_len (" + std::to_string(sp.mapped_len) + ")";
        return false;
    }
    if (max_chunk_bytes == 0ULL || max_chunk_bytes > kMaxStreamingChunkBytes) {
        max_chunk_bytes = kMaxStreamingChunkBytes;
    }
    max_chunk_bytes = std::max<uint64_t>(kAlign, max_chunk_bytes & ~(kAlign - 1ULL));

    char* out_base = static_cast<char*>(dst);
    std::atomic<bool> failed{false};
    std::atomic<int> saved_errno{0};
    auto record_errno = [&](int err_code) {
        int expected = 0;
        saved_errno.compare_exchange_strong(expected, err_code, std::memory_order_relaxed);
    };

    // 1. Bulk 16 KiB-aligned region [0, sp.bulk_len): 100% direct zero-bounce F_NOCACHE DMA via persistent 8T pool!
    if (sp.bulk_len > 0ULL) {
        for (uint64_t chunk_off = 0ULL; chunk_off < sp.bulk_len; chunk_off += max_chunk_bytes) {
            const uint64_t chunk_len = std::min<uint64_t>(max_chunk_bytes, sp.bulk_len - chunk_off);
            chunks_used_out += 1u;

            std::atomic<uint64_t> next_rel{0ULL};
            const uint32_t n_threads = static_cast<uint32_t>(std::min<uint64_t>(
                kColdLoadPreadThreads,
                std::max<uint64_t>(1ULL, (chunk_len + kStripeBytes - 1ULL) / kStripeBytes)));

            global_io_pool_8t().run(n_threads, [&](uint32_t /*tid*/, char*& /*abuf*/) {
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint64_t rel = next_rel.fetch_add(kStripeBytes, std::memory_order_relaxed);
                    if (rel >= chunk_len) break;
                    const uint64_t sz = std::min<uint64_t>(kStripeBytes, chunk_len - rel);
                    const uint64_t req_off = file_offset + chunk_off + rel;
                    char* dst_ptr = out_base + chunk_off + rel;
                    uint64_t done = 0ULL;
                    while (done < sz) {
                        const ssize_t r = ::pread(
                            fd, dst_ptr + done, static_cast<size_t>(sz - done),
                            static_cast<off_t>(req_off + done));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) {
                            record_errno((r < 0) ? errno : EIO);
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        done += static_cast<uint64_t>(r);
                    }
                }
            });

            if (failed.load(std::memory_order_relaxed)) {
                error_out = "8T EOF-safe bulk pread failed: " +
                            std::string(std::strerror(saved_errno.load(std::memory_order_relaxed)));
                return false;
            }
        }
    }

    // 2. Final <16 KiB tail [sp.bulk_len, sp.bulk_len + sp.read_len_roundup), strictly bounded by
    //    BOTH file_size (0/82 EOF over-reads) AND mapped_len (0/103..0/112 AnonShardBuf OOB)!
    if (sp.read_len_roundup > 0ULL) {
        if (chunks_used_out == 0u) chunks_used_out = 1u;
        char* tail_dst = out_base + sp.bulk_len;
        const uint64_t tail_off = sp.bulk_end;
        uint64_t done = 0ULL;
        while (done < sp.read_len_roundup) {
            const ssize_t r = ::pread(
                fd, tail_dst + done, static_cast<size_t>(sp.read_len_roundup - done),
                static_cast<off_t>(tail_off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                error_out = "8T EOF-safe tail pread failed: " +
                            std::string(std::strerror((r < 0) ? errno : EIO));
                return false;
            }
            done += static_cast<uint64_t>(r);
        }
    }

    // 3. Zero [tail_span, mapped_len) so any rounded-up bytes past abs_max NEVER leak before Metal exposure!
    if (mapped_len > tail_span) {
        std::memset(out_base + tail_span, 0, static_cast<size_t>(mapped_len - tail_span));
    }
    return true;
}

bool pread_nocache_8t_eof_safe(
    const std::string& path,
    void* dst,
    uint64_t mapped_len,
    uint64_t file_offset,
    uint64_t tail_span,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out) {
    struct ScopedFd {
        int fd = -1;
        ~ScopedFd() {
            if (fd >= 0) ::close(fd);
        }
    };
    ScopedFd fd_guard{::open(path.c_str(), O_RDONLY)};
    const int fd = fd_guard.fd;
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    ::fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
    ::fcntl(fd, F_RDAHEAD, 0);
#endif
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        error_out = "fstat/bounds failed on " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    return pread_nocache_8t_eof_safe_fd(
        fd, file_size, dst, mapped_len, file_offset, tail_span,
        max_chunk_bytes, chunks_used_out, error_out);
}

bool pread_nocache_8t_aligned(
    const std::string& path,
    void* dst,
    uint64_t file_offset,
    uint64_t total_bytes,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out) {
    chunks_used_out = 0;
    if (total_bytes == 0) {
        return true;
    }
    if (dst == nullptr) {
        error_out = "pread_nocache_8t_aligned: null destination";
        return false;
    }
    if (max_chunk_bytes == 0 || max_chunk_bytes > kMaxStreamingChunkBytes) {
        max_chunk_bytes = kMaxStreamingChunkBytes;
    }

    struct ScopedFd {
        int fd = -1;
        ~ScopedFd() {
            if (fd >= 0) close(fd);
        }
    };
    ScopedFd fd_guard{open(path.c_str(), O_RDONLY)};
    const int fd = fd_guard.fd;
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
    fcntl(fd, F_RDAHEAD, 0);
#endif
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        error_out = "fstat/bounds failed on " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_offset > file_size || total_bytes > file_size - file_offset) {
        error_out = "fstat/bounds failed on " + path;
        return false;
    }

    constexpr uint64_t kAlign = 16384ULL;
    constexpr uint64_t kStripeBytes = 4ULL << 20; // 4 MiB aligned stripe per worker (<= 32 MiB @ 8T)
    char* out_base = static_cast<char*>(dst);
    std::atomic<bool> failed{false};
    std::atomic<int> saved_errno{0};
    auto record_errno = [&](int err_code) {
        int expected = 0;
        saved_errno.compare_exchange_strong(expected, err_code, std::memory_order_relaxed);
    };

    for (uint64_t chunk_off = 0; chunk_off < total_bytes; chunk_off += max_chunk_bytes) {
        const uint64_t chunk_len = std::min(max_chunk_bytes, total_bytes - chunk_off);
        chunks_used_out += 1u;

        std::atomic<uint64_t> next_rel{0};
        const uint32_t n_threads = static_cast<uint32_t>(std::min<uint64_t>(
            kColdLoadPreadThreads,
            std::max<uint64_t>(1ULL, (chunk_len + kStripeBytes - 1ULL) / kStripeBytes)));

        global_io_pool_8t().run(n_threads, [&](uint32_t /*tid*/, char*& abuf) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint64_t rel = next_rel.fetch_add(kStripeBytes, std::memory_order_relaxed);
                if (rel >= chunk_len) break;
                const uint64_t sz = std::min(kStripeBytes, chunk_len - rel);
                const uint64_t req_off = file_offset + chunk_off + rel;
                char* dst_ptr = out_base + chunk_off + rel;
                const bool direct_aligned =
                    ((reinterpret_cast<uintptr_t>(dst_ptr) & (kAlign - 1u)) == 0u) &&
                    ((req_off & (kAlign - 1ULL)) == 0ULL) &&
                    ((sz & (kAlign - 1ULL)) == 0ULL);
                if (direct_aligned) {
                    uint64_t done = 0;
                    while (done < sz) {
                        ssize_t r = pread(fd, dst_ptr + done, static_cast<size_t>(sz - done),
                                          static_cast<off_t>(req_off + done));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) {
                            record_errno((r < 0) ? errno : EIO);
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        done += static_cast<uint64_t>(r);
                    }
                } else {
                    if (!ensure_aligned_stripe_buf(abuf, kAlign, kStripeBytes)) {
                        record_errno(ENOMEM);
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const uint64_t a_off = req_off & ~(kAlign - 1ULL);
                    const size_t head_pad = static_cast<size_t>(req_off - a_off);
                    const uint64_t raw_end = req_off + sz;
                    const uint64_t a_end = std::min<uint64_t>(
                        file_size,
                        (raw_end + kAlign - 1ULL) & ~(kAlign - 1ULL));
                    const uint64_t a_len = a_end - a_off;
                    uint64_t done = 0;
                    while (done < a_len) {
                        ssize_t r = pread(fd, abuf + done, static_cast<size_t>(a_len - done),
                                          static_cast<off_t>(a_off + done));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) {
                            record_errno((r < 0) ? errno : EIO);
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        done += static_cast<uint64_t>(r);
                    }
                    std::memcpy(dst_ptr, abuf + head_pad, static_cast<size_t>(sz));
                }
            }
        });
        if (failed.load(std::memory_order_relaxed)) {
            error_out = "8T F_NOCACHE pread failed on " + path + ": " +
                        std::strerror(saved_errno.load(std::memory_order_relaxed));
            return false;
        }
    }

    return true;
}

bool parallel_write_anon_28t(
    void* dst,
    uint64_t byte_length,
    const std::function<void(uint8_t* base, uint64_t offset, uint64_t len, uint32_t thread_idx)>& writer_fn,
    uint32_t num_threads,
    double* bw_gbs_out) {
    if (dst == nullptr || byte_length == 0ULL || !writer_fn) {
        return false;
    }
    const uint32_t max_t = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, kColdLoadWriteThreads));
    const uint64_t total_pages = (byte_length + kArenaPageSize - 1ULL) / kArenaPageSize;
    const uint32_t actual_t = static_cast<uint32_t>(std::min<uint64_t>(max_t, std::max<uint64_t>(1ULL, total_pages)));
    auto* base = static_cast<uint8_t*>(dst);

    const double t0 = steady_now_s();
    if (actual_t <= 1u) {
        writer_fn(base, 0ULL, byte_length, 0u);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(actual_t);
        for (uint32_t t = 0u; t < actual_t; ++t) {
            const uint64_t p0 = (total_pages * t) / actual_t;
            const uint64_t p1 = (total_pages * (t + 1u)) / actual_t;
            const uint64_t off = p0 * kArenaPageSize;
            const uint64_t end = std::min<uint64_t>(byte_length, p1 * kArenaPageSize);
            if (end <= off) continue;
            ths.emplace_back([base, off, len = end - off, t, &writer_fn]() {
                writer_fn(base, off, len, t);
            });
        }
        for (auto& th : ths) th.join();
    }
    const double dt_s = steady_now_s() - t0;
    if (bw_gbs_out != nullptr) {
        *bw_gbs_out = (dt_s > 0.0) ? ((static_cast<double>(byte_length) / 1e9) / dt_s) : 0.0;
    }
    return true;
}

namespace {

AnonNoCopyBufferResult alloc_anon_mmap_nocopy_buffer_impl(
    id<MTLDevice> device,
    uint64_t raw_byte_length,
    id<MTLBuffer> __strong& out_buffer,
    std::shared_ptr<std::atomic<uint64_t>> dealloc_counter_sp,
    std::shared_ptr<std::atomic<uint64_t>> munmap_fail_counter_sp,
    std::atomic<uint64_t>* dealloc_counter_raw,
    std::atomic<uint64_t>* munmap_fail_counter_raw) {
    AnonNoCopyBufferResult res{};
    out_buffer = nil;
    res.raw_byte_length = raw_byte_length;
    if (device == nil) {
        res.error = "alloc_anon_mmap_nocopy_buffer: null MTLDevice";
        return res;
    }

    // RT2-D4-05: 16 KiB page rounding mandatory for unaligned Engram ECF4 buffers!
    const uint64_t clamped_len = std::max<uint64_t>(raw_byte_length, 64ULL);
    const uint64_t aligned_len = align_up(clamped_len, kArenaPageSize);
    res.aligned_byte_length = aligned_len;
    if (aligned_len == 0ULL || aligned_len < raw_byte_length || aligned_len > kMaxSetBytes) {
        res.error = "HARD GUARD (#4211): anonymous NoCopy buffer length overflow or exceeds kMaxSetBytes (23 GiB)";
        return res;
    }

    const double t0 = steady_now_s();
    // R8 compliant: MAP_PRIVATE paired strictly with MAP_ANON (zero file-backed MAP_PRIVATE!)
    void* ptr = mmap(nullptr, static_cast<size_t>(aligned_len), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    res.mmap_ms = (steady_now_s() - t0) * 1000.0;
    if (ptr == MAP_FAILED) {
        res.error = "mmap(MAP_PRIVATE | MAP_ANON) failed: " + std::string(std::strerror(errno));
        return res;
    }
    if (minherit(ptr, static_cast<size_t>(aligned_len), VM_INHERIT_NONE) != 0) {
        const int saved_errno = errno;
        munmap(ptr, static_cast<size_t>(aligned_len));
        res.error = "minherit(VM_INHERIT_NONE) failed: " + std::string(std::strerror(saved_errno));
        return res;
    }

    const double t1 = steady_now_s();
    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    std::shared_ptr<std::atomic<uint64_t>> dc_sp = std::move(dealloc_counter_sp);
    std::shared_ptr<std::atomic<uint64_t>> mf_sp = std::move(munmap_fail_counter_sp);
    std::atomic<uint64_t>* dc_raw = dealloc_counter_raw;
    std::atomic<uint64_t>* mf_raw = munmap_fail_counter_raw;
    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:ptr
                                                  length:static_cast<NSUInteger>(aligned_len)
                                                 options:opts
                                             deallocator:^(void* p, NSUInteger l) {
                                                 if (munmap(p, static_cast<size_t>(l)) != 0) {
                                                     if (mf_sp) {
                                                         mf_sp->fetch_add(1u, std::memory_order_relaxed);
                                                     } else if (mf_raw != nullptr) {
                                                         mf_raw->fetch_add(1u, std::memory_order_relaxed);
                                                     }
                                                 }
                                                 if (dc_sp) {
                                                     dc_sp->fetch_add(1u, std::memory_order_relaxed);
                                                 } else if (dc_raw != nullptr) {
                                                     dc_raw->fetch_add(1u, std::memory_order_relaxed);
                                                 }
                                             }];
    res.nocopy_wrap_ms = (steady_now_s() - t1) * 1000.0;
    if (buf == nil) {
        munmap(ptr, static_cast<size_t>(aligned_len));
        res.error = "newBufferWithBytesNoCopy:(Shared|Untracked) returned nil";
        return res;
    }

    res.gpu_address = static_cast<uint64_t>(buf.gpuAddress);
    res.ok = true;
    out_buffer = buf;
    return res;
}

} // namespace

AnonNoCopyBufferResult alloc_anon_mmap_nocopy_buffer(
    id<MTLDevice> device,
    uint64_t raw_byte_length,
    id<MTLBuffer> __strong& out_buffer,
    std::shared_ptr<std::atomic<uint64_t>> dealloc_counter_sp,
    std::shared_ptr<std::atomic<uint64_t>> munmap_fail_counter_sp) {
    return alloc_anon_mmap_nocopy_buffer_impl(
        device, raw_byte_length, out_buffer,
        std::move(dealloc_counter_sp), std::move(munmap_fail_counter_sp),
        nullptr, nullptr);
}

AnonNoCopyBufferResult alloc_anon_mmap_nocopy_buffer(
    id<MTLDevice> device,
    uint64_t raw_byte_length,
    id<MTLBuffer> __strong& out_buffer,
    std::atomic<uint64_t>* dealloc_counter_opt,
    std::atomic<uint64_t>* munmap_fail_counter_opt) {
    return alloc_anon_mmap_nocopy_buffer_impl(
        device, raw_byte_length, out_buffer,
        nullptr, nullptr,
        dealloc_counter_opt, munmap_fail_counter_opt);
}

bool prewire_residency_set_offqueue(
    id<MTLDevice> device,
    const std::vector<id<MTLBuffer>>& buffers,
    const char* label,
    id<MTLResidencySet> __strong& out_rs,
    double* commit_ms_out,
    double* req_res_ms_out,
    std::string& error_out) {
    out_rs = nil;
    if (device == nil || buffers.empty()) {
        error_out = "prewire_residency_set_offqueue: null device or empty buffers";
        return false;
    }
    uint64_t sum = 0ULL;
    for (id<MTLBuffer> b : buffers) {
        if (b == nil) {
            error_out = "prewire_residency_set_offqueue: null MTLBuffer";
            return false;
        }
        sum += static_cast<uint64_t>(b.length);
    }
    if (sum > kMaxSetBytes) {
        error_out = "HARD GUARD (#4211): off-queue residency set exceeds kMaxSetBytes (23 GiB)";
        return false;
    }
    NSError* err = nil;
    MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
    rsd.label = label ? [NSString stringWithUTF8String:label] : @"v41_offqueue_prewired";
    rsd.initialCapacity = static_cast<NSUInteger>(buffers.size());
    id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
    if (rs == nil) {
        error_out = err ? err.localizedDescription.UTF8String : "newResidencySetWithDescriptor failed";
        return false;
    }
    for (id<MTLBuffer> b : buffers) {
        [rs addAllocation:b];
    }
    const double tc0 = steady_now_s();
    [rs commit];
    const double tc_ms = (steady_now_s() - tc0) * 1000.0;
    const double tr0 = steady_now_s();
    [rs requestResidency];
    const double tr_ms = (steady_now_s() - tr0) * 1000.0;

    if (commit_ms_out) *commit_ms_out = tc_ms;
    if (req_res_ms_out) *req_res_ms_out = tr_ms;
    out_rs = rs;
    return true;
}

bool parse_safetensors_header(
    const std::string& path,
    uint64_t& data_base_offset_out,
    std::vector<SafetensorsTensorMeta>& tensors_out,
    std::string& error_out) {
    tensors_out.clear();
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        error_out = "fstat failed on " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    if (pread(fd, &hdr_len, sizeof(hdr_len), 0) != static_cast<ssize_t>(sizeof(hdr_len))) {
        close(fd);
        error_out = "truncated safetensors header length in " + path;
        return false;
    }
    if (hdr_len == 0 || hdr_len > static_cast<uint64_t>(st.st_size) - 8ULL || hdr_len > (256ULL << 20)) {
        close(fd);
        error_out = "invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr_json(hdr_len, '\0');
    uint64_t got = 0;
    while (got < hdr_len) {
        ssize_t r = pread(fd, hdr_json.data() + got, hdr_len - got, static_cast<off_t>(8ULL + got));
        if (r <= 0) {
            close(fd);
            error_out = "failed to read safetensors header JSON in " + path;
            return false;
        }
        got += static_cast<uint64_t>(r);
    }
    close(fd);
    data_base_offset_out = 8ULL + hdr_len;

    JsonCursor cur(hdr_json);
    if (!cur.consume('{')) {
        error_out = "safetensors header does not start with '{'";
        return false;
    }
    if (cur.consume('}')) {
        return true;
    }
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) {
            error_out = "malformed safetensors header key";
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.skip_value()) {
                error_out = "failed to skip __metadata__";
                return false;
            }
        } else {
            if (!cur.consume('{')) {
                error_out = "expected object for tensor " + key;
                return false;
            }
            SafetensorsTensorMeta meta;
            meta.name = key;
            bool got_offsets = false;
            if (!cur.consume('}')) {
                while (true) {
                    std::string field;
                    if (!cur.parse_string(field) || !cur.consume(':')) {
                        error_out = "malformed tensor field in " + key;
                        return false;
                    }
                    if (field == "dtype") {
                        if (!cur.parse_string(meta.dtype)) {
                            error_out = "invalid dtype for " + key;
                            return false;
                        }
                    } else if (field == "shape") {
                        if (!cur.consume('[')) {
                            error_out = "invalid shape array for " + key;
                            return false;
                        }
                        if (!cur.consume(']')) {
                            while (true) {
                                int64_t dim = 0;
                                if (!cur.parse_i64(dim)) {
                                    error_out = "invalid shape dim for " + key;
                                    return false;
                                }
                                meta.shape.push_back(dim);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) {
                                    error_out = "expected ',' in shape for " + key;
                                    return false;
                                }
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_u64(meta.data_begin) ||
                            !cur.consume(',') || !cur.parse_u64(meta.data_end) ||
                            !cur.consume(']')) {
                            error_out = "invalid data_offsets for " + key;
                            return false;
                        }
                        got_offsets = true;
                    } else {
                        if (!cur.skip_value()) {
                            error_out = "failed skipping unknown field " + field;
                            return false;
                        }
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        error_out = "expected ',' inside tensor object " + key;
                        return false;
                    }
                }
            }
            if (!got_offsets || meta.data_end < meta.data_begin) {
                error_out = "missing or invalid data_offsets for " + key;
                return false;
            }
            tensors_out.push_back(std::move(meta));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            error_out = "expected ',' between safetensors entries";
            return false;
        }
    }
    return true;
}

bool map_file_shared_nocopy(
    id<MTLDevice> device,
    ResidencyArena* arena,
    const std::string& path,
    uint64_t file_offset,
    uint64_t byte_length,
    uint32_t slab_id,
    V41SlabRole role,
    uint32_t layer_lo,
    uint32_t layer_hi,
    int mmap_flags,
    bool verify_sha256,
    const uint8_t* expected_sha256,
    id<MTLBuffer> __strong& out_buffer,
    MappedSlabResult& result_out,
    std::string& error_out) {
    out_buffer = nil;
    result_out = MappedSlabResult{};
    result_out.slab_id = slab_id;
    result_out.role = static_cast<uint32_t>(role);

    if (!validate_v41_mmap_flags(mmap_flags, error_out)) {
        return false;
    }
    if ((file_offset % kArenaPageSize) != 0) {
        error_out = "mmap file_offset must be 16 KiB page-aligned";
        return false;
    }
    if (byte_length > kMaxSetBytes) {
        error_out = "HARD GUARD (#4211): mapped slab length exceeds kMaxSetBytes (23 GiB)";
        return false;
    }

    const double t0 = steady_now_s();
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        error_out = "fstat(" + path + ") failed";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (byte_length == 0) {
        if (file_size <= file_offset) {
            close(fd);
            error_out = "file_offset >= file_size";
            return false;
        }
        byte_length = file_size - file_offset;
    }
    if (file_offset + byte_length > file_size) {
        close(fd);
        error_out = "requested mmap range exceeds file size";
        return false;
    }
    const uint64_t map_len = align_up(byte_length, kArenaPageSize);

    void* ptr = mmap(
        nullptr, static_cast<size_t>(map_len), PROT_READ, mmap_flags | MAP_FILE, fd,
        static_cast<off_t>(file_offset));
    close(fd);
    if (ptr == MAP_FAILED) {
        error_out = "mmap(PROT_READ, MAP_SHARED) failed: " + std::string(std::strerror(errno));
        return false;
    }

    result_out.mincore_before_pct = measure_mincore_pct(ptr, static_cast<size_t>(map_len));

    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> buf =
        [device newBufferWithBytesNoCopy:ptr
                                  length:static_cast<NSUInteger>(map_len)
                                 options:opts
                             deallocator:^(void* p, NSUInteger l) {
                                 munmap(p, static_cast<size_t>(l));
                             }];
    result_out.wrap_s = steady_now_s() - t0;
    if (buf == nil) {
        munmap(ptr, static_cast<size_t>(map_len));
        error_out = "newBufferWithBytesNoCopy: returned nil for MAP_SHARED region";
        return false;
    }

    result_out.non_nil = true;
    result_out.gpu_address = static_cast<uint64_t>(buf.gpuAddress);
    result_out.byte_length = static_cast<uint64_t>(buf.length);

    if (verify_sha256 && expected_sha256 != nullptr) {
        const double ts0 = steady_now_s();
        const auto actual = compute_sha256(ptr, static_cast<size_t>(byte_length));
        result_out.sha256_s = steady_now_s() - ts0;
        if (std::memcmp(actual.data(), expected_sha256, 32) != 0) {
            buf = nil;
            error_out = "SHA-256 verification FAILED for slab " + std::to_string(slab_id);
            return false;
        }
        result_out.sha256_verified = true;
    }

    const double tr0 = steady_now_s();
    if (arena != nullptr) {
        std::vector<id<MTLBuffer>> bufs = {buf};
        if (!arena->register_slab_buffers(
                slab_id, role, kStorageMapSharedNoCopy, layer_lo, layer_hi, bufs, true,
                error_out)) {
            buf = nil;
            return false;
        }
    }
    result_out.residency_s = steady_now_s() - tr0;
    result_out.mincore_after_pct = measure_mincore_pct(ptr, static_cast<size_t>(map_len));
    result_out.total_s = steady_now_s() - t0;
    out_buffer = buf;
    return true;
}

TwoPhaseArenaLoader::TwoPhaseArenaLoader(id<MTLDevice> device, ResidencyArena* arena)
    : device_(device), arena_(arena) {}

TwoPhaseArenaLoader::~TwoPhaseArenaLoader() {
    if (has_phase2_ && phase2_future_.valid()) {
        (void)phase2_future_.get();
    }
}

bool TwoPhaseArenaLoader::start_load(
    const std::string& arena_path,
    bool verify_sha256_async,
    TwoPhaseLoadResult& phase1_result_out) {
    phase1_result_ = TwoPhaseLoadResult{};
    const double t0 = steady_now_s();

    int fd = open(arena_path.c_str(), O_RDONLY);
    if (fd < 0) {
        phase1_result_.error = "open(" + arena_path + ") failed: " + std::strerror(errno);
        phase1_result_out = phase1_result_;
        return false;
    }
    ArenaFileHeader hdr{};
    if (pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
        close(fd);
        phase1_result_.error = "failed reading ArenaFileHeader";
        phase1_result_out = phase1_result_;
        return false;
    }
    if (hdr.magic != kArenaFileMagic || hdr.version != kArenaFileVersion ||
        hdr.num_slabs == 0 || hdr.num_slabs > kMaxResidencySets) {
        close(fd);
        phase1_result_.error = "invalid .omlx_v41_arena header magic/version/slab count";
        phase1_result_out = phase1_result_;
        return false;
    }
    std::vector<ArenaSlabDiskHeader> entries(hdr.num_slabs);
    const size_t table_bytes = entries.size() * sizeof(ArenaSlabDiskHeader);
    if (pread(fd, entries.data(), table_bytes, static_cast<off_t>(sizeof(hdr))) !=
        static_cast<ssize_t>(table_bytes)) {
        close(fd);
        phase1_result_.error = "failed reading ArenaSlabDiskHeader table";
        phase1_result_out = phase1_result_;
        return false;
    }
    close(fd);

    std::vector<ArenaSlabDiskHeader> backbone_entries;
    std::vector<ArenaSlabDiskHeader> engram_entries;
    for (const auto& e : entries) {
        if (e.role == kSlabRoleEngramEcf4) {
            engram_entries.push_back(e);
        } else {
            backbone_entries.push_back(e);
        }
    }

    // DEV-11: Phase 1 maps Backbone IMMEDIATELY with ZERO synchronous CC_SHA256 on the critical path!
    std::vector<std::pair<id<MTLBuffer>, ArenaSlabDiskHeader>> p1_async_verify;
    for (const auto& e : backbone_entries) {
        id<MTLBuffer> buf = nil;
        MappedSlabResult res{};
        std::string err;
        if (!map_file_shared_nocopy(
                device_, arena_, arena_path, e.file_offset, e.byte_length, e.slab_id,
                static_cast<V41SlabRole>(e.role), e.layer_lo, e.layer_hi, MAP_SHARED,
                /*verify_sha256=*/false, nullptr, buf, res, err)) {
            phase1_result_.error = err;
            phase1_result_out = phase1_result_;
            return false;
        }
        if (verify_sha256_async) {
            p1_async_verify.emplace_back(buf, e);
        }
        phase1_result_.phase1_bytes += res.byte_length;
        phase1_result_.phase1_slabs += 1u;
        phase1_result_.slabs.push_back(res);
    }
    phase1_result_.phase1_backbone_ttft_s = steady_now_s() - t0;
    phase1_result_.ok = true;

    // Background Phase 2: map Engram slabs asynchronously (+ optional async SHA-256 verification)!
    if (!engram_entries.empty() || !p1_async_verify.empty()) {
        has_phase2_ = true;
        id<MTLDevice> dev_cap = device_;
        ResidencyArena* arena_cap = arena_;
        phase2_future_ = std::async(
            std::launch::async,
            [dev_cap, arena_cap, arena_path, verify_sha256_async,
             p1_async_verify = std::move(p1_async_verify),
             engram_entries = std::move(engram_entries)]() -> TwoPhaseLoadResult {
                TwoPhaseLoadResult r{};
                const double t2_0 = steady_now_s();
                @autoreleasepool {
                    // Optional background SHA-256 verification of Phase 1 slabs (off critical path!)
                    for (const auto& [buf, e] : p1_async_verify) {
                        const auto actual =
                            compute_sha256(buf.contents, static_cast<size_t>(e.byte_length));
                        if (std::memcmp(actual.data(), e.sha256, 32) != 0) {
                            r.ok = false;
                            r.error = "async SHA-256 verification FAILED for Phase 1 slab " +
                                      std::to_string(e.slab_id);
                            return r;
                        }
                    }
                    // Map Phase 2 Engram slabs asynchronously
                    for (const auto& e : engram_entries) {
                        id<MTLBuffer> buf = nil;
                        MappedSlabResult res{};
                        std::string err;
                        if (!map_file_shared_nocopy(
                                dev_cap, arena_cap, arena_path, e.file_offset, e.byte_length,
                                e.slab_id, static_cast<V41SlabRole>(e.role), e.layer_lo,
                                e.layer_hi, MAP_SHARED, verify_sha256_async,
                                verify_sha256_async ? e.sha256 : nullptr, buf, res, err)) {
                            r.ok = false;
                            r.error = err;
                            return r;
                        }
                        r.phase2_bytes += res.byte_length;
                        r.phase2_slabs += 1u;
                        r.slabs.push_back(res);
                    }
                }
                r.phase2_engram_async_s = steady_now_s() - t2_0;
                r.ok = true;
                return r;
            });
    } else {
        has_phase2_ = false;
    }

    phase1_result_out = phase1_result_;
    return true;
}

TwoPhaseLoadResult TwoPhaseArenaLoader::phase1_result() const {
    return phase1_result_;
}

bool TwoPhaseArenaLoader::engram_ready() const {
    if (!has_phase2_ || !phase2_future_.valid()) {
        return true;
    }
    return phase2_future_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

TwoPhaseLoadResult TwoPhaseArenaLoader::wait_engram_ready() {
    TwoPhaseLoadResult combined = phase1_result_;
    if (!has_phase2_ || !phase2_future_.valid()) {
        return combined;
    }
    TwoPhaseLoadResult p2 = phase2_future_.get();
    has_phase2_ = false;
    combined.phase2_engram_async_s = p2.phase2_engram_async_s;
    combined.phase2_bytes = p2.phase2_bytes;
    combined.phase2_slabs = p2.phase2_slabs;
    if (!p2.ok) {
        combined.ok = false;
        combined.error = p2.error;
    } else {
        // Mark Phase 1 slabs verified if background verification passed alongside Phase 2
        if (p2.phase2_slabs == 0 ||
            (!p2.slabs.empty() && p2.slabs.front().sha256_verified)) {
            for (auto& s : combined.slabs) {
                s.sha256_verified = true;
            }
        }
    }
    for (const auto& s : p2.slabs) {
        combined.slabs.push_back(s);
    }
    phase1_result_ = combined;
    return combined;
}

bool load_safetensors_nocache_to_handle(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    ResidencyArena* arena,
    const std::string& path,
    const std::vector<std::string>& tensor_filter,
    uint64_t max_chunk_bytes,
    int32_t target_slab_id,
    V41SlabRole role,
    std::shared_ptr<LoadedChunkHandle>& handle_out,
    std::string& error_out) {
    handle_out.reset();
    if (max_chunk_bytes == 0 || max_chunk_bytes > kMaxStreamingChunkBytes) {
        max_chunk_bytes = kMaxStreamingChunkBytes;
    }

    uint64_t data_base = 0;
    std::vector<SafetensorsTensorMeta> all_tensors;
    if (!parse_safetensors_header(path, data_base, all_tensors, error_out)) {
        return false;
    }

    std::unordered_set<std::string> filter_set(tensor_filter.begin(), tensor_filter.end());
    std::vector<SafetensorsTensorMeta> selected;
    for (const auto& t : all_tensors) {
        if (filter_set.empty() || filter_set.count(t.name) > 0) {
            selected.push_back(t);
        }
    }
    if (selected.empty()) {
        error_out = "no matching tensors found in " + path;
        return false;
    }
    std::sort(
        selected.begin(), selected.end(),
        [](const SafetensorsTensorMeta& a, const SafetensorsTensorMeta& b) {
            return a.data_begin < b.data_begin;
        });

    const double t0 = steady_now_s();

    std::vector<id<MTLBuffer>> buffers;
    std::vector<SafetensorsTensorMeta> loaded_tensors;
    uint64_t total_bytes_loaded = 0;
    uint32_t chunk_count = 0;
    uint64_t max_chunk_bytes_used = 0;

    struct stat st_hdr{};
    if (::stat(path.c_str(), &st_hdr) != 0 || st_hdr.st_size < 0) {
        error_out = "stat failed on " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st_hdr.st_size);

    size_t idx = 0;
    while (idx < selected.size()) {
        const uint64_t span_start = selected[idx].data_begin;
        uint64_t span_end = selected[idx].data_end;
        size_t j = idx + 1;
        while (j < selected.size()) {
            const uint64_t cand_end = std::max(span_end, selected[j].data_end);
            if (selected[j].data_begin <= span_end + kMaxCoalesceGapBytes &&
                (cand_end - span_start) <= max_chunk_bytes) {
                span_end = cand_end;
                ++j;
            } else {
                break;
            }
        }
        const uint64_t span_bytes = span_end - span_start;
        if (span_bytes == 0) {
            idx = j;
            continue;
        }
        if (data_base > file_size || span_start > span_end || span_end > file_size - data_base) {
            error_out = "EOF-safe DMA span overflow/OOB on " + path;
            return false;
        }
        const EofSafeDmaSpan dma_sp = compute_eof_safe_dma_span(
            data_base + span_start, data_base + span_end, file_size);
        if (!dma_sp.valid) {
            error_out = "EOF-safe DMA span validation failed on " + path;
            return false;
        }
        id<MTLBuffer> buf = nil;
        const auto alloc_res = alloc_anon_mmap_nocopy_buffer(device, dma_sp.tail_span, buf);
        if (!alloc_res.ok || buf == nil) {
            error_out = "mmap(MAP_ANON)+NoCopy allocation failed while loading " + path + ": " + alloc_res.error;
            return false;
        }
        uint32_t chunks_used = 0;
        if (!pread_nocache_8t_eof_safe(
                path, buf.contents, alloc_res.aligned_byte_length, dma_sp.aligned_min,
                dma_sp.tail_span, max_chunk_bytes, chunks_used, error_out)) {
            return false;
        }
        const uint32_t buf_idx = static_cast<uint32_t>(buffers.size());
        buffers.push_back(buf);
        total_bytes_loaded += span_bytes;
        chunk_count += chunks_used;
        max_chunk_bytes_used =
            std::max(max_chunk_bytes_used, std::min(dma_sp.tail_span, max_chunk_bytes));
        for (size_t k = idx; k < j; ++k) {
            auto meta = selected[k];
            meta.buffer_index = buf_idx;
            meta.buffer_offset = (data_base + meta.data_begin) - dma_sp.aligned_min;
            loaded_tensors.push_back(std::move(meta));
        }
        idx = j;
    }

    const double elapsed_s = steady_now_s() - t0;
    handle_out = LoadedChunkHandle::create_internal(
        device, queue4, arena, target_slab_id, role, path, std::move(buffers),
        std::move(loaded_tensors), total_bytes_loaded, chunk_count, max_chunk_bytes_used,
        elapsed_s, error_out);
    return handle_out != nullptr;
}

bool load_safetensors_nocache_anon_nocopy(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    ResidencyArena* arena,
    const std::string& path,
    const std::vector<std::string>& tensor_filter,
    uint64_t max_chunk_bytes,
    int32_t target_slab_id,
    V41SlabRole role,
    bool attach_immediately,
    std::shared_ptr<LoadedChunkHandle>& handle_out,
    std::string& error_out) {
    if (attach_immediately || target_slab_id < 0) {
        return load_safetensors_nocache_to_handle(
            device, queue4, arena, path, tensor_filter, max_chunk_bytes,
            target_slab_id, role, handle_out, error_out);
    }

    // Staged off-queue path (attach_immediately == false):
    // 1. mmap(MAP_PRIVATE | MAP_ANON) + 16 KiB align + 8T F_NOCACHE pread
    // 2. Register into ResidencyArena with attach_immediately = false AND pre-wire off-queue!
    handle_out.reset();
    if (arena == nullptr) {
        error_out = "load_safetensors_nocache_anon_nocopy(attach_immediately=false) requires ResidencyArena";
        return false;
    }
    if (max_chunk_bytes == 0 || max_chunk_bytes > kMaxStreamingChunkBytes) {
        max_chunk_bytes = kMaxStreamingChunkBytes;
    }
    uint64_t data_base = 0;
    std::vector<SafetensorsTensorMeta> all_tensors;
    if (!parse_safetensors_header(path, data_base, all_tensors, error_out)) {
        return false;
    }
    std::unordered_set<std::string> filter_set(tensor_filter.begin(), tensor_filter.end());
    std::vector<SafetensorsTensorMeta> selected;
    for (const auto& t : all_tensors) {
        if (filter_set.empty() || filter_set.count(t.name) > 0) selected.push_back(t);
    }
    if (selected.empty()) {
        error_out = "no matching tensors found in " + path;
        return false;
    }
    std::sort(selected.begin(), selected.end(), [](const SafetensorsTensorMeta& a, const SafetensorsTensorMeta& b) {
        return a.data_begin < b.data_begin;
    });

    const double t0 = steady_now_s();
    std::vector<id<MTLBuffer>> buffers;
    std::vector<SafetensorsTensorMeta> loaded_tensors;
    uint64_t total_bytes_loaded = 0;
    uint32_t chunk_count = 0;
    uint64_t max_chunk_bytes_used = 0;

    struct stat st_hdr{};
    if (::stat(path.c_str(), &st_hdr) != 0 || st_hdr.st_size < 0) {
        error_out = "stat failed on " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st_hdr.st_size);

    size_t idx = 0;
    while (idx < selected.size()) {
        const uint64_t span_start = selected[idx].data_begin;
        uint64_t span_end = selected[idx].data_end;
        size_t j = idx + 1;
        while (j < selected.size()) {
            const uint64_t cand_end = std::max(span_end, selected[j].data_end);
            if (selected[j].data_begin <= span_end + kMaxCoalesceGapBytes &&
                (cand_end - span_start) <= max_chunk_bytes) {
                span_end = cand_end;
                ++j;
            } else {
                break;
            }
        }
        const uint64_t span_bytes = span_end - span_start;
        if (span_bytes == 0) { idx = j; continue; }
        if (data_base > file_size || span_start > span_end || span_end > file_size - data_base) {
            error_out = "EOF-safe DMA span overflow/OOB on " + path;
            return false;
        }
        const EofSafeDmaSpan dma_sp = compute_eof_safe_dma_span(
            data_base + span_start, data_base + span_end, file_size);
        if (!dma_sp.valid) {
            error_out = "EOF-safe DMA span validation failed on " + path;
            return false;
        }
        id<MTLBuffer> buf = nil;
        const auto alloc_res = alloc_anon_mmap_nocopy_buffer(device, dma_sp.tail_span, buf);
        if (!alloc_res.ok || buf == nil) {
            error_out = alloc_res.error;
            return false;
        }
        uint32_t chunks_used = 0;
        if (!pread_nocache_8t_eof_safe(
                path, buf.contents, alloc_res.aligned_byte_length, dma_sp.aligned_min,
                dma_sp.tail_span, max_chunk_bytes, chunks_used, error_out)) {
            return false;
        }
        const uint32_t buf_idx = static_cast<uint32_t>(buffers.size());
        buffers.push_back(buf);
        total_bytes_loaded += span_bytes;
        chunk_count += chunks_used;
        max_chunk_bytes_used = std::max(max_chunk_bytes_used, std::min(dma_sp.tail_span, max_chunk_bytes));
        for (size_t k = idx; k < j; ++k) {
            auto meta = selected[k];
            meta.buffer_index = buf_idx;
            meta.buffer_offset = (data_base + meta.data_begin) - dma_sp.aligned_min;
            loaded_tensors.push_back(std::move(meta));
        }
        idx = j;
    }

    const double elapsed_s = steady_now_s() - t0;
    handle_out = LoadedChunkHandle::create_internal(
        device, queue4, arena, target_slab_id, role, path, std::move(buffers),
        std::move(loaded_tensors), total_bytes_loaded, chunk_count, max_chunk_bytes_used,
        elapsed_s, error_out, /*attach_immediately=*/false);
    return handle_out != nullptr;
}

uint32_t encode_mtl4_copy_chunked(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> src,
    uint64_t src_offset,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint64_t chunk_bytes) {
    if (total_bytes == 0) return 0;
    const uint64_t step = (chunk_bytes == 0 || chunk_bytes > kMaxBlitChunkBytes)
                              ? kMaxBlitChunkBytes
                              : chunk_bytes;
    uint32_t chunks = 0;
    for (uint64_t off = 0; off < total_bytes; off += step) {
        const uint64_t sz = std::min(step, total_bytes - off);
        [enc copyFromBuffer:src
               sourceOffset:static_cast<NSUInteger>(src_offset + off)
                   toBuffer:dst
          destinationOffset:static_cast<NSUInteger>(dst_offset + off)
                       size:static_cast<NSUInteger>(sz)];
        ++chunks;
    }
    return chunks;
}

uint32_t encode_mtl4_fill_chunked(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint8_t value,
    uint64_t chunk_bytes) {
    if (total_bytes == 0) return 0;
    const uint64_t step = (chunk_bytes == 0 || chunk_bytes > kMaxBlitChunkBytes)
                              ? kMaxBlitChunkBytes
                              : chunk_bytes;
    uint32_t chunks = 0;
    for (uint64_t off = 0; off < total_bytes; off += step) {
        const uint64_t sz = std::min(step, total_bytes - off);
        [enc fillBuffer:dst
                  range:NSMakeRange(static_cast<NSUInteger>(dst_offset + off),
                                    static_cast<NSUInteger>(sz))
                  value:value];
        ++chunks;
    }
    return chunks;
}

uint32_t encode_mtl3_copy_chunked(
    id<MTLBlitCommandEncoder> enc,
    id<MTLBuffer> src,
    uint64_t src_offset,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint64_t chunk_bytes) {
    if (total_bytes == 0) return 0;
    const uint64_t step = (chunk_bytes == 0 || chunk_bytes > kMaxBlitChunkBytes)
                              ? kMaxBlitChunkBytes
                              : chunk_bytes;
    uint32_t chunks = 0;
    for (uint64_t off = 0; off < total_bytes; off += step) {
        const uint64_t sz = std::min(step, total_bytes - off);
        [enc copyFromBuffer:src
               sourceOffset:static_cast<NSUInteger>(src_offset + off)
                   toBuffer:dst
          destinationOffset:static_cast<NSUInteger>(dst_offset + off)
                       size:static_cast<NSUInteger>(sz)];
        ++chunks;
    }
    return chunks;
}

uint32_t encode_mtl3_fill_chunked(
    id<MTLBlitCommandEncoder> enc,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint8_t value,
    uint64_t chunk_bytes) {
    if (total_bytes == 0) return 0;
    const uint64_t step = (chunk_bytes == 0 || chunk_bytes > kMaxBlitChunkBytes)
                              ? kMaxBlitChunkBytes
                              : chunk_bytes;
    uint32_t chunks = 0;
    for (uint64_t off = 0; off < total_bytes; off += step) {
        const uint64_t sz = std::min(step, total_bytes - off);
        [enc fillBuffer:dst
                  range:NSMakeRange(static_cast<NSUInteger>(dst_offset + off),
                                    static_cast<NSUInteger>(sz))
                  value:value];
        ++chunks;
    }
    return chunks;
}

// ============================================================================
// UP3-P2: Dual-Tier DT_16K_64K Atomic .v41kvb v2 Shards + .v41tail Sidecars
//         + 8T HW CRC32C (seg_crc32c[8]) + Dynamic M_min
// ============================================================================
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace {

#if !defined(__ARM_FEATURE_CRC32)
uint32_t crc32c_sw_update(uint32_t crc, const uint8_t* p, size_t len) noexcept {
    static const auto kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (uint32_t k = 0u; k < 8u; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    for (size_t i = 0u; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}
#endif

inline uint64_t align_up_16k(uint64_t v) noexcept {
    return (v + (kV41Align16K - 1ULL)) & ~(uint64_t(kV41Align16K) - 1ULL);
}

bool pwrite_all_exact(int fd, const void* buf, size_t len, uint64_t off, std::string& err) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pread_all_exact(int fd, void* buf, size_t len, uint64_t off, std::string& err) {
    if (len == 0u) return true;
    auto* p = static_cast<uint8_t*>(buf);
    constexpr uintptr_t kMask = static_cast<uintptr_t>(kV41Align16K) - 1u;
    const bool direct_aligned =
        ((reinterpret_cast<uintptr_t>(p) & kMask) == 0u) &&
        ((off & (kV41Align16K - 1ULL)) == 0ULL) &&
        ((len & (kV41Align16K - 1u)) == 0u);
    if (direct_aligned) {
        // Direct DMA path: user pointer, file offset, and byte length are all 16384-byte aligned.
        size_t done = 0u;
        while (done < len) {
            const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = std::string("pread failed: ") + std::strerror(errno);
                return false;
            }
            if (n == 0) {
                err = "pread hit unexpected EOF";
                return false;
            }
            done += static_cast<size_t>(n);
        }
        return true;
    }
    // 16 KiB posix_memalign direct-DMA bounce path so XNU cluster_io F_NOCACHE never falls back to UBC.
    const uint64_t a_off = off & ~(uint64_t(kV41Align16K) - 1ULL);
    const size_t head_pad = static_cast<size_t>(off - a_off);
    const uint64_t raw_end = off + static_cast<uint64_t>(len);
    const uint64_t a_end = (raw_end + kV41Align16K - 1ULL) & ~(uint64_t(kV41Align16K) - 1ULL);
    const size_t a_len = static_cast<size_t>(a_end - a_off);
    constexpr size_t kChunk = 4ULL << 20;
    const size_t buf_cap = std::min<size_t>(a_len, kChunk);
    void* bounce = nullptr;
    if (::posix_memalign(&bounce, 16384u, std::max<size_t>(buf_cap, 16384u)) != 0 || !bounce) {
        err = "pread_all_exact: posix_memalign(16384) failed";
        return false;
    }
    struct FreeGuard { void* ptr; ~FreeGuard() { std::free(ptr); } } fg{bounce};
    size_t copied = 0u;
    size_t cur_off = 0u;
    while (copied < len) {
        const size_t step_a = std::min<size_t>(buf_cap, a_len - cur_off);
        size_t done = 0u;
        while (done < step_a) {
            const ssize_t n = ::pread(
                fd, static_cast<uint8_t*>(bounce) + done, step_a - done,
                static_cast<off_t>(a_off + cur_off + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = std::string("pread failed: ") + std::strerror(errno);
                return false;
            }
            if (n == 0) break;
            done += static_cast<size_t>(n);
        }
        const size_t slice_head = (cur_off == 0u) ? head_pad : 0u;
        if (done <= slice_head) {
            err = "pread hit unexpected EOF";
            return false;
        }
        const size_t take = std::min<size_t>(len - copied, done - slice_head);
        std::memcpy(p + copied, static_cast<uint8_t*>(bounce) + slice_head, take);
        copied += take;
        cur_off += step_a;
        if (done < step_a && copied < len) {
            err = "pread hit unexpected EOF";
            return false;
        }
    }
    return true;
}

bool fsync_parent_dir(const std::string& path, std::string& err) {
    const auto pos = path.find_last_of('/');
    const std::string dir = (pos == std::string::npos) ? "." : (pos == 0 ? "/" : path.substr(0, pos));
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd < 0) {
        err = "open(dir=" + dir + ") failed: " + std::strerror(errno);
        return false;
    }
    const int rc = ::fsync(dfd);
    const int se = errno;
    ::close(dfd);
    if (rc != 0) {
        err = "fsync(dir=" + dir + ") failed: " + std::strerror(se);
        return false;
    }
    return true;
}

bool write_zero_pad(int fd, uint64_t off, uint64_t pad_bytes, std::string& err) {
    if (pad_bytes == 0ULL) return true;
    std::array<uint8_t, kV41Align16K> zeros{};
    uint64_t done = 0ULL;
    while (done < pad_bytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(zeros.size(), pad_bytes - done));
        if (!pwrite_all_exact(fd, zeros.data(), chunk, off + done, err)) return false;
        done += chunk;
    }
    return true;
}

} // namespace

uint32_t crc32c_hw_arm64(const void* data, size_t len, uint32_t init) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~init;
#if defined(__ARM_FEATURE_CRC32)
    while (len >= 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, p, 8u);
        crc = __crc32cd(crc, v);
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        crc = __crc32cw(crc, v);
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        crc = __crc32ch(crc, v);
        p += 2u;
        len -= 2u;
    }
    if (len != 0u) {
        crc = __crc32cb(crc, *p);
    }
#else
    crc = crc32c_sw_update(crc, p, len);
#endif
    return ~crc;
}

void compute_seg_crc32c_8t(
    const std::array<V41ShardSegmentView, 8>& segs,
    std::array<uint32_t, 8>& out_crcs) {
    out_crcs.fill(0u);
    std::array<std::thread, 8> threads;
    for (size_t i = 0u; i < 8u; ++i) {
        if (segs[i].data == nullptr || segs[i].bytes == 0ULL) continue;
        threads[i] = std::thread([&segs, &out_crcs, i]() {
            out_crcs[i] = crc32c_hw_arm64(segs[i].data, static_cast<size_t>(segs[i].bytes), 0u);
        });
    }
    for (auto& th : threads) {
        if (th.joinable()) th.join();
    }
}

uint32_t compute_dynamic_m_min_v2(
    double bw_ewma_gbs,
    bool scatter,
    Up3V2Stack stack,
    bool is_vlm) noexcept {
    // True v2 M_min table from RT2-D5-09 (replaces stale RT1 v1 table!).
    if (bw_ewma_gbs >= 13.0) {
        if (stack == Up3V2Stack::kWave2bP3Int8_185 && is_vlm && scatter) return 768u;
        return 512u;
    }
    if (bw_ewma_gbs >= 10.0) {
        if (stack == Up3V2Stack::kWave2bP3Int8_185 && scatter) return 1024u;
        if (stack == Up3V2Stack::kWave2bP3Int8_185 && is_vlm) return 768u;
        return scatter ? 768u : 512u;
    }
    if (bw_ewma_gbs >= 8.0) {
        if (stack == Up3V2Stack::kWave1Bf16 || stack == Up3V2Stack::kWave2aP5b) {
            return scatter ? 1024u : 768u;
        }
        if (is_vlm) return 1536u;
        return scatter ? 1536u : 1024u;
    }
    if (bw_ewma_gbs >= 7.0) {
        if (stack == Up3V2Stack::kWave1Bf16 || stack == Up3V2Stack::kWave2aP5b) {
            return scatter ? 1536u : 1024u;
        }
        return (is_vlm && scatter) ? 2048u : 1536u;
    }
    // Contended <= 6.0 GB/s NVMe floor:
    if (stack == Up3V2Stack::kWave1Bf16 || stack == Up3V2Stack::kWave2aP5b) {
        return 1536u;
    }
    if (stack == Up3V2Stack::kWave2bP3Int8_160) {
        return scatter ? 2048u : 1536u;
    }
    return (is_vlm && scatter) ? 2560u : 2048u;
}

bool write_v41kvb_shard_atomic(
    const std::string& final_path,
    uint32_t shard_blocks,
    uint32_t base_block_idx,
    const PrefixProvenanceKey& provenance,
    const std::array<V41ShardSegmentView, 8>& segs,
    const uint8_t* optional_win_ring_anchor,
    std::string& error_out) {
    if (shard_blocks != kKvShardTier16KBlocks && shard_blocks != kKvShardTier64KBlocks) {
        error_out = "write_v41kvb_shard_atomic: invalid DT_16K_64K shard_blocks";
        return false;
    }
    for (size_t i = 0u; i < 8u; ++i) {
        if ((segs[i].bytes % kV41Align16K) != 0ULL) {
            error_out = "write_v41kvb_shard_atomic: segment bytes must be 16 KiB-exact";
            return false;
        }
        if (segs[i].bytes > 0ULL && segs[i].data == nullptr) {
            error_out = "write_v41kvb_shard_atomic: null segment data pointer";
            return false;
        }
    }

    std::array<uint32_t, 8> seg_crcs{};
    compute_seg_crc32c_8t(segs, seg_crcs);

    V41ShardHeader hdr{};
    hdr.magic = kV41ShardMagic;
    hdr.format_version = kV41ShardFormatVersion;
    hdr.header_bytes = static_cast<uint16_t>(sizeof(V41ShardHeader));
    hdr.header_page_bytes = kV41Align16K;
    hdr.shard_blocks = shard_blocks;
    hdr.base_block_idx = base_block_idx;
    hdr.provenance = provenance;

    uint64_t cur_off = kV41Align16K;
    for (size_t i = 0u; i < 8u; ++i) {
        hdr.seg_off[i] = cur_off;
        hdr.seg_bytes[i] = segs[i].bytes;
        hdr.seg_crc32c[i] = seg_crcs[i];
        cur_off += segs[i].bytes;
    }
    if (optional_win_ring_anchor != nullptr) {
        hdr.has_win_ring_anchor = 1u;
        hdr.win_ring_anchor_bytes = kV41WinRingSlotBytes;
        hdr.win_ring_anchor_off = cur_off;
        hdr.win_ring_anchor_crc32c = crc32c_hw_arm64(optional_win_ring_anchor, kV41WinRingSlotBytes, 0u);
        cur_off += kV41WinRingSlotBytes;
    }
    hdr.total_file_bytes = cur_off;

    // Header page CRC32C covers [0..16383] with header_page_crc32c == 0.
    std::array<uint8_t, kV41Align16K> hdr_page{};
    hdr.header_page_crc32c = 0u;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    hdr.header_page_crc32c = crc32c_hw_arm64(hdr_page.data(), hdr_page.size(), 0u);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));

    const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        error_out = "write_v41kvb_shard_atomic: open failed: " + std::string(std::strerror(errno));
        return false;
    }
    bool ok = pwrite_all_exact(fd, hdr_page.data(), hdr_page.size(), 0ULL, error_out);
    for (size_t i = 0u; ok && i < 8u; ++i) {
        if (segs[i].bytes > 0ULL) {
            ok = pwrite_all_exact(fd, segs[i].data, static_cast<size_t>(segs[i].bytes), hdr.seg_off[i], error_out);
        }
    }
    if (ok && optional_win_ring_anchor != nullptr) {
        ok = pwrite_all_exact(fd, optional_win_ring_anchor, kV41WinRingSlotBytes, hdr.win_ring_anchor_off, error_out);
    }
    if (ok && ::fsync(fd) != 0) {
        error_out = "write_v41kvb_shard_atomic: fsync failed: " + std::string(std::strerror(errno));
        ok = false;
    }
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        error_out = "write_v41kvb_shard_atomic: rename failed: " + std::string(std::strerror(errno));
        ::unlink(tmp_path.c_str());
        return false;
    }
    return fsync_parent_dir(final_path, error_out);
}

bool read_v41kvb_shard_8t_nocache(
    const std::string& path,
    const PrefixProvenanceKey* expected_provenance,
    const std::array<V41ShardMutableView, 8>& dst_segs,
    uint8_t* optional_win_ring_dst,
    std::array<std::atomic<bool>, kNumKvSrcLayers>* kv_ready_out,
    V41ShardHeader* header_out,
    std::string& error_out) {
    if (kv_ready_out) {
        for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {
            (*kv_ready_out)[s].store(false, std::memory_order_relaxed);
        }
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "read_v41kvb_shard_8t_nocache: open failed: " + std::string(std::strerror(errno));
        return false;
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kV41Align16K)) {
        error_out = "read_v41kvb_shard_8t_nocache: fstat failed or file smaller than 16 KiB header page";
        return false;
    }
    const uint64_t actual_file_bytes = static_cast<uint64_t>(st.st_size);

    std::array<uint8_t, kV41Align16K> hdr_page{};
    if (!pread_all_exact(fd, hdr_page.data(), hdr_page.size(), 0ULL, error_out)) return false;

    V41ShardHeader hdr{};
    std::memcpy(&hdr, hdr_page.data(), sizeof(hdr));
    if (hdr.magic != kV41ShardMagic || hdr.format_version != kV41ShardFormatVersion ||
        hdr.header_bytes != sizeof(V41ShardHeader) || hdr.header_page_bytes != kV41Align16K ||
        hdr.total_file_bytes != actual_file_bytes) {
        error_out = "read_v41kvb_shard_8t_nocache: invalid V41ShardHeader magic/version/total_file_bytes";
        return false;
    }
    const uint32_t saved_hcrc = hdr.header_page_crc32c;
    V41ShardHeader zeroed_hdr = hdr;
    zeroed_hdr.header_page_crc32c = 0u;
    std::memcpy(hdr_page.data(), &zeroed_hdr, sizeof(zeroed_hdr));
    if (crc32c_hw_arm64(hdr_page.data(), hdr_page.size(), 0u) != saved_hcrc) {
        error_out = "read_v41kvb_shard_8t_nocache: header_page_crc32c mismatch";
        return false;
    }
    if (expected_provenance &&
        std::memcmp(&hdr.provenance, expected_provenance, sizeof(PrefixProvenanceKey)) != 0) {
        error_out = "read_v41kvb_shard_8t_nocache: PrefixProvenanceKey mismatch";
        return false;
    }

    // Validate ALL 8 segment offsets/lengths & destination buffers BEFORE spawning any thread
    // (prevents std::terminate() from early return with joinable std::thread objects!).
    for (size_t i = 0u; i < 8u; ++i) {
        if ((hdr.seg_off[i] % kV41Align16K) != 0ULL || (hdr.seg_bytes[i] % kV41Align16K) != 0ULL ||
            hdr.seg_off[i] > hdr.total_file_bytes || hdr.seg_bytes[i] > hdr.total_file_bytes - hdr.seg_off[i]) {
            error_out = "read_v41kvb_shard_8t_nocache: corrupt header segment bounds at seg=" + std::to_string(i);
            return false;
        }
        if (hdr.seg_bytes[i] > 0ULL && (dst_segs[i].data == nullptr || dst_segs[i].bytes < hdr.seg_bytes[i])) {
            error_out = "read_v41kvb_shard_8t_nocache: destination segment buffer too small";
            return false;
        }
    }
    if (hdr.has_win_ring_anchor != 0u) {
        if (hdr.win_ring_anchor_bytes != kV41WinRingSlotBytes ||
            (hdr.win_ring_anchor_off % kV41Align16K) != 0ULL ||
            hdr.win_ring_anchor_off > hdr.total_file_bytes ||
            hdr.win_ring_anchor_bytes > hdr.total_file_bytes - hdr.win_ring_anchor_off) {
            error_out = "read_v41kvb_shard_8t_nocache: corrupt win_ring_anchor bounds";
            return false;
        }
        if (optional_win_ring_dst == nullptr) {
            error_out = "read_v41kvb_shard_8t_nocache: header has win_ring_anchor but destination is null";
            return false;
        }
    }

    // 8T parallel pread + inline per-segment seg_crc32c[8] check (zero serial 1T CRC bottleneck!).
    std::array<std::atomic<bool>, 8> seg_ok{};
    std::array<std::thread, 8> workers;
    for (size_t i = 0u; i < 8u; ++i) {
        seg_ok[i].store(false, std::memory_order_relaxed);
        if (hdr.seg_bytes[i] == 0ULL) {
            seg_ok[i].store(true, std::memory_order_release);
            continue;
        }
        workers[i] = std::thread([fd, &hdr, &dst_segs, &seg_ok, i]() {
            std::string lerr;
            if (!pread_all_exact(fd, dst_segs[i].data, static_cast<size_t>(hdr.seg_bytes[i]), hdr.seg_off[i], lerr)) {
                return;
            }
            const uint32_t c = crc32c_hw_arm64(dst_segs[i].data, static_cast<size_t>(hdr.seg_bytes[i]), 0u);
            seg_ok[i].store(c == hdr.seg_crc32c[i], std::memory_order_release);
        });
    }
    for (auto& th : workers) {
        if (th.joinable()) th.join();
    }
    for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {
        const bool ok_pair = seg_ok[2u * s].load(std::memory_order_acquire) &&
                             seg_ok[2u * s + 1u].load(std::memory_order_acquire);
        if (!ok_pair) {
            error_out = "read_v41kvb_shard_8t_nocache: seg_crc32c mismatch on kv_src=" + std::to_string(s);
            return false;
        }
        if (kv_ready_out) (*kv_ready_out)[s].store(true, std::memory_order_release);
    }
    if (optional_win_ring_dst != nullptr && hdr.has_win_ring_anchor != 0u) {
        if (hdr.win_ring_anchor_bytes != kV41WinRingSlotBytes) {
            error_out = "read_v41kvb_shard_8t_nocache: unexpected win_ring_anchor_bytes";
            return false;
        }
        if (!pread_all_exact(fd, optional_win_ring_dst, kV41WinRingSlotBytes, hdr.win_ring_anchor_off, error_out)) {
            return false;
        }
        if (crc32c_hw_arm64(optional_win_ring_dst, kV41WinRingSlotBytes, 0u) != hdr.win_ring_anchor_crc32c) {
            error_out = "read_v41kvb_shard_8t_nocache: win_ring_anchor_crc32c mismatch";
            return false;
        }
    }
    if (header_out) *header_out = hdr;
    return true;
}

bool compact_4x16k_to_64k_atomic(
    const std::array<std::string, 4>& src_16k_paths,
    const std::string& dst_64k_path,
    std::string& error_out) {
    std::array<V41ShardHeader, 4> hdrs{};
    std::array<std::vector<uint8_t>, 8> merged;
    std::vector<uint8_t> anchor_buf;
    const uint8_t* anchor_ptr = nullptr;

    for (size_t k = 0u; k < 4u; ++k) {
        const int fd = ::open(src_16k_paths[k].c_str(), O_RDONLY);
        if (fd < 0) {
            error_out = "compact_4x16k_to_64k_atomic: failed to open " + src_16k_paths[k];
            return false;
        }
#ifdef F_NOCACHE
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
        struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kV41Align16K)) {
            error_out = "compact_4x16k_to_64k_atomic: fstat failed or file smaller than 16 KiB header page";
            return false;
        }
        const uint64_t actual_file_bytes = static_cast<uint64_t>(st.st_size);
        std::array<uint8_t, kV41Align16K> hp{};
        if (!pread_all_exact(fd, hp.data(), hp.size(), 0ULL, error_out)) return false;
        std::memcpy(&hdrs[k], hp.data(), sizeof(V41ShardHeader));
        if (hdrs[k].magic != kV41ShardMagic ||
            hdrs[k].format_version != kV41ShardFormatVersion ||
            hdrs[k].header_bytes != sizeof(V41ShardHeader) ||
            hdrs[k].header_page_bytes != kV41Align16K ||
            hdrs[k].shard_blocks != kKvShardTier16KBlocks ||
            hdrs[k].total_file_bytes != actual_file_bytes) {
            error_out = "compact_4x16k_to_64k_atomic: source is not a valid 16K (64-blk) V41KVB2 shard";
            return false;
        }
        const uint32_t saved_hcrc = hdrs[k].header_page_crc32c;
        V41ShardHeader zeroed_hdr = hdrs[k];
        zeroed_hdr.header_page_crc32c = 0u;
        std::memcpy(hp.data(), &zeroed_hdr, sizeof(zeroed_hdr));
        if (crc32c_hw_arm64(hp.data(), hp.size(), 0u) != saved_hcrc) {
            error_out = "compact_4x16k_to_64k_atomic: header_page_crc32c mismatch";
            return false;
        }
        if (k > 0u && std::memcmp(&hdrs[k].provenance, &hdrs[0].provenance, sizeof(PrefixProvenanceKey)) != 0) {
            error_out = "compact_4x16k_to_64k_atomic: provenance mismatch across 16K shards";
            return false;
        }
        if (k > 0u && hdrs[k].base_block_idx != hdrs[0].base_block_idx + static_cast<uint32_t>(k) * kKvShardTier16KBlocks) {
            error_out = "compact_4x16k_to_64k_atomic: non-contiguous base_block_idx across 16K shards";
            return false;
        }
        for (size_t s = 0u; s < 8u; ++s) {
            if ((hdrs[k].seg_off[s] % kV41Align16K) != 0ULL ||
                (hdrs[k].seg_bytes[s] % kV41Align16K) != 0ULL) {
                error_out = "compact_4x16k_to_64k_atomic: segment offset/bytes not 16 KiB-aligned at seg=" + std::to_string(s);
                return false;
            }
            if (hdrs[k].seg_off[s] > hdrs[k].total_file_bytes ||
                hdrs[k].seg_bytes[s] > hdrs[k].total_file_bytes - hdrs[k].seg_off[s]) {
                error_out = "compact_4x16k_to_64k_atomic: corrupt header segment bounds at seg=" + std::to_string(s);
                return false;
            }
            const size_t old_sz = merged[s].size();
            merged[s].resize(old_sz + static_cast<size_t>(hdrs[k].seg_bytes[s]));
            if (hdrs[k].seg_bytes[s] > 0ULL) {
                if (!pread_all_exact(fd, merged[s].data() + old_sz, static_cast<size_t>(hdrs[k].seg_bytes[s]),
                                     hdrs[k].seg_off[s], error_out)) return false;
                if (crc32c_hw_arm64(merged[s].data() + old_sz, static_cast<size_t>(hdrs[k].seg_bytes[s]), 0u) !=
                    hdrs[k].seg_crc32c[s]) {
                    error_out = "compact_4x16k_to_64k_atomic: seg_crc32c mismatch during compaction";
                    return false;
                }
            }
        }
        if (hdrs[k].has_win_ring_anchor != 0u) {
            if (hdrs[k].win_ring_anchor_bytes != kV41WinRingSlotBytes) {
                error_out = "compact_4x16k_to_64k_atomic: unexpected win_ring_anchor_bytes";
                return false;
            }
            if ((hdrs[k].win_ring_anchor_off % kV41Align16K) != 0ULL ||
                hdrs[k].win_ring_anchor_off > hdrs[k].total_file_bytes ||
                hdrs[k].win_ring_anchor_bytes > hdrs[k].total_file_bytes - hdrs[k].win_ring_anchor_off) {
                error_out = "compact_4x16k_to_64k_atomic: corrupt win_ring_anchor bounds";
                return false;
            }
            anchor_buf.resize(kV41WinRingSlotBytes);
            if (!pread_all_exact(fd, anchor_buf.data(), kV41WinRingSlotBytes, hdrs[k].win_ring_anchor_off, error_out)) {
                return false;
            }
            if (crc32c_hw_arm64(anchor_buf.data(), kV41WinRingSlotBytes, 0u) != hdrs[k].win_ring_anchor_crc32c) {
                error_out = "compact_4x16k_to_64k_atomic: win_ring_anchor_crc32c mismatch";
                return false;
            }
            anchor_ptr = anchor_buf.data();
        }
    }

    std::array<V41ShardSegmentView, 8> views{};
    for (size_t s = 0u; s < 8u; ++s) {
        views[s] = V41ShardSegmentView{merged[s].data(), static_cast<uint64_t>(merged[s].size())};
    }
    return write_v41kvb_shard_atomic(
        dst_64k_path, kKvShardTier64KBlocks, hdrs[0].base_block_idx, hdrs[0].provenance,
        views, anchor_ptr, error_out);
}

bool write_v41tail_atomic(
    const std::string& final_path,
    const V41TailWriteRequest& req,
    std::string& error_out) {
    if (req.dspark_ctx_ring == nullptr) {
        error_out = "write_v41tail_atomic: null dspark_ctx_ring (must be 393,216 B)";
        return false;
    }
    if (req.win_ring_packed == nullptr) {
        error_out = "write_v41tail_atomic: null win_ring_packed (must be 2,703,360 B exact)";
        return false;
    }
    for (size_t i = 0u; i < 8u; ++i) {
        if (req.segs[i].bytes > 0ULL && req.segs[i].data == nullptr) {
            error_out = "write_v41tail_atomic: null segment data with non-zero bytes at seg=" + std::to_string(i);
            return false;
        }
    }

    std::array<uint32_t, 8> seg_crcs{};
    compute_seg_crc32c_8t(req.segs, seg_crcs);

    V41SidecarTailHeader hdr{};
    hdr.magic = kV41TailMagic;
    hdr.format_version = kV41TailFormatVersion;
    hdr.header_bytes = static_cast<uint16_t>(sizeof(V41SidecarTailHeader));
    hdr.header_page_bytes = kV41Align16K;
    hdr.base_shard_tokens = req.base_shard_tokens;
    hdr.total_tokens_L1 = req.total_tokens_L1;
    hdr.provenance = req.provenance;
    hdr.slot_pos = req.slot_pos;
    hdr.slot_flags = req.slot_flags;
    for (size_t i = 0u; i < kEngramHistoryDepth; ++i) hdr.engram_hist[i] = req.engram_hist[i];
    hdr.partial_kv_off = 512u;
    hdr.partial_gate_off = 6656u;
    const bool has_odd = (req.partial_kv_row0 != nullptr && req.partial_gate_row0 != nullptr);
    hdr.partial_bytes_each = has_odd ? 6144u : 0u;
    if (has_odd) hdr.slot_flags |= kV41TailSlotFlagHasOddPartial;
    hdr.win_valid_len = std::min<uint32_t>(req.total_tokens_L1, kWinSize);
    hdr.dspark_ctx_pos = req.dspark_ctx_pos;
    hdr.dspark_flags = req.dspark_flags;
    hdr.dspark_philox_seed = req.dspark_philox_seed;
    hdr.dspark_proj_gflop_milli = req.dspark_proj_gflop_milli;
    hdr.dspark_ring_bytes = kV41DsparkCtxRingBytes;
    hdr.dspark_ring_off = kV41Align16K;
    hdr.win_ring_off = kV41Align16K + kV41DsparkCtxRingBytes; // 409,600 B exact!
    hdr.win_ring_bytes = kV41WinRingSlotBytes;                // 2,703,360 B (165 x 16 KiB exact!)
    hdr.n_full_blocks = req.n_full_blocks;
    hdr.n_partial_tok = req.n_partial_tok;
    hdr.has_partial_pages = req.has_partial_pages;
    hdr.partial_rows_r2 = static_cast<uint8_t>((req.n_partial_tok / 2u) & 127u);
    hdr.partial_rows_r1_lo = static_cast<uint8_t>(req.n_partial_tok & 127u);
    hdr.partial_rows_r1_hi = static_cast<uint8_t>(req.n_partial_tok >= 128u ? (req.n_partial_tok - 128u) : 0u);

    uint64_t cur_off = hdr.win_ring_off + hdr.win_ring_bytes; // 3,112,960 B exact!
    for (size_t i = 0u; i < 8u; ++i) {
        hdr.seg_off[i] = cur_off;
        hdr.seg_len_valid[i] = req.segs[i].bytes;
        hdr.seg_len_padded[i] = align_up_16k(req.segs[i].bytes);
        hdr.seg_crc32c[i] = seg_crcs[i];
        cur_off += hdr.seg_len_padded[i];
    }
    hdr.total_file_bytes = cur_off;
    hdr.dspark_ring_crc32c = crc32c_hw_arm64(req.dspark_ctx_ring, kV41DsparkCtxRingBytes, 0u);
    hdr.win_ring_crc32c = crc32c_hw_arm64(req.win_ring_packed, kV41WinRingSlotBytes, 0u);

    std::array<uint8_t, kV41Align16K> hdr_page{};
    if (has_odd) {
        std::memcpy(hdr_page.data() + 512u, req.partial_kv_row0, 6144u);
        std::memcpy(hdr_page.data() + 6656u, req.partial_gate_row0, 6144u);
    }
    hdr.header_page_crc32c = 0u;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    hdr.header_page_crc32c = crc32c_hw_arm64(hdr_page.data(), hdr_page.size(), 0u);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));

    const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        error_out = "write_v41tail_atomic: open failed: " + std::string(std::strerror(errno));
        return false;
    }
    bool ok = pwrite_all_exact(fd, hdr_page.data(), hdr_page.size(), 0ULL, error_out);
    if (ok) ok = pwrite_all_exact(fd, req.dspark_ctx_ring, kV41DsparkCtxRingBytes, hdr.dspark_ring_off, error_out);
    if (ok) ok = pwrite_all_exact(fd, req.win_ring_packed, kV41WinRingSlotBytes, hdr.win_ring_off, error_out);
    for (size_t i = 0u; ok && i < 8u; ++i) {
        if (hdr.seg_len_valid[i] > 0ULL) {
            ok = pwrite_all_exact(fd, req.segs[i].data, static_cast<size_t>(hdr.seg_len_valid[i]),
                                  hdr.seg_off[i], error_out);
        }
        if (ok && hdr.seg_len_padded[i] > hdr.seg_len_valid[i]) {
            ok = write_zero_pad(fd, hdr.seg_off[i] + hdr.seg_len_valid[i],
                                hdr.seg_len_padded[i] - hdr.seg_len_valid[i], error_out);
        }
    }
    if (ok && ::fsync(fd) != 0) {
        error_out = "write_v41tail_atomic: fsync failed: " + std::string(std::strerror(errno));
        ok = false;
    }
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        error_out = "write_v41tail_atomic: rename failed: " + std::string(std::strerror(errno));
        ::unlink(tmp_path.c_str());
        return false;
    }
    return fsync_parent_dir(final_path, error_out);
}

bool read_v41tail_8t_nocache(
    const std::string& path,
    const PrefixProvenanceKey* expected_provenance,
    bool require_engram_mapped,
    V41SidecarTailHeader& header_out,
    std::vector<uint8_t>* partial_kv_row0_out,
    std::vector<uint8_t>* partial_gate_row0_out,
    std::vector<uint8_t>* dspark_ctx_ring_out,
    std::vector<uint8_t>* win_ring_packed_out,
    std::array<V41ShardMutableView, 8>* dst_segs_opt,
    std::string& error_out) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "read_v41tail_8t_nocache: open failed: " + std::string(std::strerror(errno));
        return false;
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kV41Align16K)) {
        error_out = "read_v41tail_8t_nocache: fstat failed or file smaller than 16 KiB header page";
        return false;
    }
    const uint64_t actual_file_bytes = static_cast<uint64_t>(st.st_size);

    std::array<uint8_t, kV41Align16K> hdr_page{};
    if (!pread_all_exact(fd, hdr_page.data(), hdr_page.size(), 0ULL, error_out)) return false;

    V41SidecarTailHeader hdr{};
    std::memcpy(&hdr, hdr_page.data(), sizeof(hdr));
    if (hdr.magic != kV41TailMagic || hdr.format_version != kV41TailFormatVersion ||
        hdr.header_bytes != sizeof(V41SidecarTailHeader) || hdr.header_page_bytes != kV41Align16K ||
        hdr.total_file_bytes != actual_file_bytes) {
        error_out = "read_v41tail_8t_nocache: invalid V41SidecarTailHeader magic/version/total_file_bytes";
        return false;
    }
    const uint32_t saved_hcrc = hdr.header_page_crc32c;
    V41SidecarTailHeader zeroed_hdr = hdr;
    zeroed_hdr.header_page_crc32c = 0u;
    std::memcpy(hdr_page.data(), &zeroed_hdr, sizeof(zeroed_hdr));
    if (crc32c_hw_arm64(hdr_page.data(), hdr_page.size(), 0u) != saved_hcrc) {
        error_out = "read_v41tail_8t_nocache: header_page_crc32c mismatch";
        return false;
    }
    if (require_engram_mapped && (hdr.slot_flags & kV41TailSlotFlagEngramMapped) == 0u) {
        error_out = "read_v41tail_8t_nocache: FAIL-CLOSED rejecting sidecar missing kV41TailSlotFlagEngramMapped";
        return false;
    }
    if (expected_provenance &&
        std::memcmp(&hdr.provenance, expected_provenance, sizeof(PrefixProvenanceKey)) != 0) {
        error_out = "read_v41tail_8t_nocache: PrefixProvenanceKey mismatch";
        return false;
    }
    if (hdr.win_ring_bytes != kV41WinRingSlotBytes || hdr.dspark_ring_bytes != kV41DsparkCtxRingBytes) {
        error_out = "read_v41tail_8t_nocache: invalid ring byte size";
        return false;
    }
    if ((hdr.dspark_ring_off % kV41Align16K) != 0ULL ||
        hdr.dspark_ring_off > hdr.total_file_bytes ||
        hdr.dspark_ring_bytes > hdr.total_file_bytes - hdr.dspark_ring_off ||
        (hdr.win_ring_off % kV41Align16K) != 0ULL ||
        hdr.win_ring_off > hdr.total_file_bytes ||
        hdr.win_ring_bytes > hdr.total_file_bytes - hdr.win_ring_off) {
        error_out = "read_v41tail_8t_nocache: corrupt ring offset/size bounds";
        return false;
    }

    if ((hdr.slot_flags & kV41TailSlotFlagHasOddPartial) != 0u && hdr.partial_bytes_each == 6144u) {
        if (partial_kv_row0_out) {
            partial_kv_row0_out->assign(hdr_page.data() + 512u, hdr_page.data() + 512u + 6144u);
        }
        if (partial_gate_row0_out) {
            partial_gate_row0_out->assign(hdr_page.data() + 6656u, hdr_page.data() + 6656u + 6144u);
        }
    }
    if (dspark_ctx_ring_out) {
        dspark_ctx_ring_out->resize(kV41DsparkCtxRingBytes);
        if (!pread_all_exact(fd, dspark_ctx_ring_out->data(), kV41DsparkCtxRingBytes, hdr.dspark_ring_off, error_out)) {
            return false;
        }
        if (crc32c_hw_arm64(dspark_ctx_ring_out->data(), kV41DsparkCtxRingBytes, 0u) != hdr.dspark_ring_crc32c) {
            error_out = "read_v41tail_8t_nocache: dspark_ring_crc32c mismatch";
            return false;
        }
    }
    if (win_ring_packed_out) {
        win_ring_packed_out->resize(kV41WinRingSlotBytes);
        if (!pread_all_exact(fd, win_ring_packed_out->data(), kV41WinRingSlotBytes, hdr.win_ring_off, error_out)) {
            return false;
        }
        if (crc32c_hw_arm64(win_ring_packed_out->data(), kV41WinRingSlotBytes, 0u) != hdr.win_ring_crc32c) {
            error_out = "read_v41tail_8t_nocache: win_ring_crc32c mismatch";
            return false;
        }
    }
    if (dst_segs_opt) {
        // Validate ALL 8 segment offsets/lengths & destination buffers BEFORE spawning any thread
        // (prevents std::terminate() from early return with joinable std::thread objects!).
        for (size_t i = 0u; i < 8u; ++i) {
            if ((hdr.seg_off[i] % kV41Align16K) != 0ULL || (hdr.seg_len_padded[i] % kV41Align16K) != 0ULL ||
                hdr.seg_off[i] > hdr.total_file_bytes || hdr.seg_len_valid[i] > hdr.seg_len_padded[i] ||
                hdr.seg_len_padded[i] > hdr.total_file_bytes - hdr.seg_off[i]) {
                error_out = "read_v41tail_8t_nocache: corrupt header tail segment bounds at seg=" + std::to_string(i);
                return false;
            }
            if (hdr.seg_len_valid[i] > 0ULL &&
                ((*dst_segs_opt)[i].data == nullptr || (*dst_segs_opt)[i].bytes < hdr.seg_len_valid[i])) {
                error_out = "read_v41tail_8t_nocache: destination tail segment buffer too small";
                return false;
            }
        }
        std::array<std::atomic<bool>, 8> seg_ok{};
        std::array<std::thread, 8> workers;
        for (size_t i = 0u; i < 8u; ++i) {
            seg_ok[i].store(false, std::memory_order_relaxed);
            if (hdr.seg_len_valid[i] == 0ULL) {
                seg_ok[i].store(true, std::memory_order_release);
                continue;
            }
            workers[i] = std::thread([fd, &hdr, dst_segs_opt, &seg_ok, i]() {
                std::string lerr;
                if (!pread_all_exact(fd, (*dst_segs_opt)[i].data, static_cast<size_t>(hdr.seg_len_valid[i]),
                                     hdr.seg_off[i], lerr)) return;
                const uint32_t c = crc32c_hw_arm64(
                    (*dst_segs_opt)[i].data, static_cast<size_t>(hdr.seg_len_valid[i]), 0u);
                seg_ok[i].store(c == hdr.seg_crc32c[i], std::memory_order_release);
            });
        }
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        for (size_t i = 0u; i < 8u; ++i) {
            if (!seg_ok[i].load(std::memory_order_acquire)) {
                error_out = "read_v41tail_8t_nocache: tail seg_crc32c mismatch at seg=" + std::to_string(i);
                return false;
            }
        }
    }
    header_out = hdr;
    return true;
}

} // namespace v41
