// SPDX-License-Identifier: MIT
// Campaign UP-7 Pillar UP7-P12: Separated 72 B Atomic-Word Seqlock WallRing Implementation

#include "wall_ring.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#else
#include <time.h>
#endif

namespace omlx::wall_ring {

namespace {

std::size_t round_up_pow2(std::size_t n) noexcept {
    std::size_t p = 1u;
    while (p < n && p < (std::size_t{1} << 24)) {
        p <<= 1u;
    }
    return p;
}

TimebaseInfo query_timebase() noexcept {
    TimebaseInfo info{};
#if defined(__APPLE__)
    mach_timebase_info_data_t mtb{};
    if (mach_timebase_info(&mtb) == KERN_SUCCESS && mtb.denom != 0u) {
        info.numer = mtb.numer;
        info.denom = mtb.denom;
    }
#endif
    return info;
}

uint64_t raw_monotonic_ticks() noexcept {
#if defined(__APPLE__)
    return mach_absolute_time();
#else
    struct timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#endif
}

struct TraceFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t trigger_code;
    uint32_t tb_numer;
    uint32_t tb_denom;
    uint64_t since_ns;
    uint64_t dumped_ts_ns;
    uint64_t event_count;
    uint64_t attr_count;
    uint64_t wrap_drops;
    uint64_t torn_skips;
};
static_assert(sizeof(TraceFileHeader) == 72u, "TraceFileHeader size check");

struct TlsLeaseEntry {
    WallRingRegistry* registry;
    int ring_idx;
};

pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
pthread_key_t g_tls_key = 0;

void tls_lease_destructor(void* ptr) noexcept {
    auto* entry = static_cast<TlsLeaseEntry*>(ptr);
    if (entry != nullptr) {
        if (entry->registry != nullptr && entry->ring_idx >= 0) {
            entry->registry->release_pool_ring(entry->ring_idx);
        }
        delete entry;
    }
}

void init_tls_key() noexcept {
    (void)pthread_key_create(&g_tls_key, tls_lease_destructor);
}

bool write_all(int fd, const void* data, std::size_t len, std::string& err) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    std::size_t written = 0u;
    while (written < len) {
        const ssize_t rc = ::write(fd, ptr + written, len - written);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = std::string("write failed: ") + std::strerror(errno);
            return false;
        }
        written += static_cast<std::size_t>(rc);
    }
    return true;
}

#if defined(__APPLE__)
thread_local WallRingRegistry* g_active_mp_registry = nullptr;

void noop_barrier_fn(void*) noexcept {}

void memory_pressure_trampoline(void* ctx) noexcept {
    auto* self = static_cast<WallRingRegistry*>(ctx);
    if (self == nullptr) {
        return;
    }
    self->dispatch_memory_pressure_callback();
}
#endif

}  // namespace

SeparatedAtomicRing::SeparatedAtomicRing(std::size_t capacity, uint8_t prod_id)
    : cap(round_up_pow2(capacity < 2u ? 2u : capacity)),
      mask(static_cast<uint64_t>(cap) - 1ULL),
      producer_id(prod_id),
      slot_gen(std::make_unique<std::atomic<uint64_t>[]>(cap)),
      words(std::make_unique<std::array<std::atomic<uint64_t>, 8>[]>(cap)) {
    reset();
}

void SeparatedAtomicRing::reset() noexcept {
    head.store(0ULL, std::memory_order_relaxed);
    in_use.store(false, std::memory_order_relaxed);
    owner_epoch.store(0ULL, std::memory_order_relaxed);
    for (std::size_t i = 0u; i < cap; ++i) {
        slot_gen[i].store(0ULL, std::memory_order_relaxed);
        for (int w = 0; w < 8; ++w) {
            words[i][w].store(0ULL, std::memory_order_relaxed);
        }
    }
}

void SeparatedAtomicRing::push(const StageEventRaw& ev) noexcept {
    const uint64_t seq = head.load(std::memory_order_relaxed);
    const std::size_t idx = static_cast<std::size_t>(seq & mask);
    const uint64_t odd = (seq << 1u) + 1ULL;
    uint64_t raw[8];
    std::memcpy(raw, &ev, sizeof(raw));
    raw[7] = seq;

    slot_gen[idx].store(odd, std::memory_order_relaxed);
    // C++20 [atomics.fences]/3: mandatory release fence BEFORE atomic payload stores.
    std::atomic_thread_fence(std::memory_order_release);
    for (int w = 0; w < 7; ++w) {
        words[idx][w].store(raw[w], std::memory_order_relaxed);
    }
    words[idx][7].store(seq, std::memory_order_relaxed);
    slot_gen[idx].store(odd + 1ULL, std::memory_order_release);
    head.store(seq + 1ULL, std::memory_order_release);
}

bool SeparatedAtomicRing::try_read(uint64_t seq, StageEventRaw& out) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(seq & mask);
    const uint64_t g1 = slot_gen[idx].load(std::memory_order_acquire);
    if ((g1 & 1ULL) != 0ULL || g1 != ((seq << 1u) + 2ULL)) {
        return false;
    }
    uint64_t raw[8];
    for (int w = 0; w < 8; ++w) {
        raw[w] = words[idx][w].load(std::memory_order_relaxed);
    }
    // C++20 [atomics.fences]/3: acquire fence pairs with writer release fence before odd gen.
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t g2 = slot_gen[idx].load(std::memory_order_relaxed);
    if (g1 != g2 || raw[7] != seq) {
        return false;
    }
    std::memcpy(&out, raw, sizeof(raw));
    return true;
}

std::size_t SeparatedAtomicRing::drain_since(
    uint64_t& cursor,
    std::vector<StageEventRaw>& out,
    uint64_t& torn_skips,
    uint64_t& wrap_drops,
    std::size_t max_events) const {
    const uint64_t h = head.load(std::memory_order_acquire);
    if (h <= cursor) {
        return 0u;
    }
    if (h - cursor > cap) {
        wrap_drops += (h - cursor) - cap;
        cursor = h - cap;
    }
    uint64_t end = h;
    if (max_events > 0u && end - cursor > max_events) {
        end = cursor + max_events;
    }
    std::size_t valid = 0u;
    for (uint64_t s = cursor; s < end; ++s) {
        StageEventRaw ev{};
        if (try_read(s, ev)) {
            out.push_back(ev);
            ++valid;
        } else {
            const uint64_t h2 = head.load(std::memory_order_acquire);
            if (h2 > s + cap) {
                ++wrap_drops;
            } else {
                ++torn_skips;
            }
        }
    }
    cursor = end;
    return valid;
}

RequestAttrSlot::RequestAttrSlot() noexcept {
    for (auto& w : pad) {
        w.store(0ULL, std::memory_order_relaxed);
    }
}

PoolRingLease::PoolRingLease(WallRingRegistry* owner, int ring_idx) noexcept
    : owner_(owner), ring_idx_(ring_idx) {}

PoolRingLease::~PoolRingLease() {
    release();
}

PoolRingLease::PoolRingLease(PoolRingLease&& other) noexcept
    : owner_(other.owner_), ring_idx_(other.ring_idx_) {
    other.owner_ = nullptr;
    other.ring_idx_ = -1;
}

PoolRingLease& PoolRingLease::operator=(PoolRingLease&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = other.owner_;
        ring_idx_ = other.ring_idx_;
        other.owner_ = nullptr;
        other.ring_idx_ = -1;
    }
    return *this;
}

void PoolRingLease::release() noexcept {
    if (owner_ != nullptr && ring_idx_ >= 0) {
        owner_->release_pool_ring(ring_idx_);
    }
    owner_ = nullptr;
    ring_idx_ = -1;
}

WallRingRegistry& WallRingRegistry::global() {
    // Intentionally immortal process-lifetime instance so exiting threads never hit UAF on TLS release.
    static auto* instance = new WallRingRegistry(kHotRingCount, kDefaultAuxRings, kHotRingCap, kAuxRingCap);
    return *instance;
}

WallRingRegistry::WallRingRegistry(
    std::size_t hot_count,
    std::size_t aux_count,
    std::size_t hot_cap,
    std::size_t aux_cap)
    : hot_count_(std::min(hot_count, kMaxPoolRings)),
      aux_count_(std::min(aux_count, kMaxPoolRings - std::min(hot_count, kMaxPoolRings))),
      hot_cap_(round_up_pow2(hot_cap < 2u ? 2u : hot_cap)),
      aux_cap_(round_up_pow2(aux_cap < 2u ? 2u : aux_cap)),
      tb_(query_timebase()),
      attrs_(std::make_unique<RequestAttrSlot[]>(kAttrSlotCount)) {
    const std::size_t total = hot_count_ + aux_count_;
    rings_.reserve(total);
    for (std::size_t i = 0u; i < hot_count_; ++i) {
        rings_.push_back(std::make_unique<SeparatedAtomicRing>(hot_cap_, static_cast<uint8_t>(i)));
    }
    for (std::size_t i = 0u; i < aux_count_; ++i) {
        rings_.push_back(
            std::make_unique<SeparatedAtomicRing>(aux_cap_, static_cast<uint8_t>(hot_count_ + i)));
    }
}

WallRingRegistry::~WallRingRegistry() {
    stop_memory_pressure_monitor();
}

uint64_t WallRingRegistry::ticks_to_ns(uint64_t ticks) const noexcept {
    // Boot-relative 128-bit multiply/divide (125/3 on Mac17,15; never overflows for 584.5 years).
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(ticks) * static_cast<unsigned __int128>(tb_.numer)) /
        static_cast<unsigned __int128>(tb_.denom));
}

uint64_t WallRingRegistry::now_ns() const noexcept {
    return ticks_to_ns(raw_monotonic_ticks());
}

SeparatedAtomicRing* WallRingRegistry::feedback_queue_ring() noexcept {
    if (rings_.size() > kHotRingFeedbackQueue) {
        return rings_[kHotRingFeedbackQueue].get();
    }
    return rings_.empty() ? nullptr : rings_[0].get();
}

SeparatedAtomicRing* WallRingRegistry::ring_at(std::size_t idx) noexcept {
    return (idx < rings_.size()) ? rings_[idx].get() : nullptr;
}

const SeparatedAtomicRing* WallRingRegistry::ring_at(std::size_t idx) const noexcept {
    return (idx < rings_.size()) ? rings_[idx].get() : nullptr;
}

int WallRingRegistry::acquire_pool_ring(std::size_t preferred_idx) noexcept {
    const std::size_t start_idx = (rings_.size() > hot_count_) ? hot_count_ : 0u;
    const std::size_t pool_len = rings_.size() - start_idx;
    if (pool_len == 0u) {
        overflow_leases_.fetch_add(1ULL, std::memory_order_relaxed);
        return -1;
    }
    const std::size_t pref = (preferred_idx >= start_idx && preferred_idx < rings_.size())
                                 ? (preferred_idx - start_idx)
                                 : 0u;
    for (std::size_t off = 0u; off < pool_len; ++off) {
        const std::size_t idx = start_idx + ((pref + off) % pool_len);
        bool expected = false;
        if (rings_[idx]->in_use.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            rings_[idx]->owner_epoch.fetch_add(1ULL, std::memory_order_release);
            return static_cast<int>(idx);
        }
    }
    overflow_leases_.fetch_add(1ULL, std::memory_order_relaxed);
    return -1;
}

void WallRingRegistry::release_pool_ring(int ring_idx) noexcept {
    if (ring_idx >= 0 && static_cast<std::size_t>(ring_idx) < rings_.size()) {
        rings_[static_cast<std::size_t>(ring_idx)]->in_use.store(false, std::memory_order_release);
    }
}

PoolRingLease WallRingRegistry::lease_thread_ring() {
    (void)pthread_once(&g_tls_once, init_tls_key);
    if (this == &global()) {
        auto* existing = static_cast<TlsLeaseEntry*>(pthread_getspecific(g_tls_key));
        if (existing != nullptr && existing->registry == this && existing->ring_idx >= 0) {
            return PoolRingLease(nullptr, existing->ring_idx);
        }
        const int idx = acquire_pool_ring(kHotRingCount);
        if (idx >= 0) {
            auto* entry = new TlsLeaseEntry{this, idx};
            if (pthread_setspecific(g_tls_key, entry) != 0) {
                delete entry;
                return PoolRingLease(this, idx);
            }
            return PoolRingLease(nullptr, idx);
        }
        return PoolRingLease(nullptr, -1);
    }
    const int idx = acquire_pool_ring(kHotRingCount);
    return PoolRingLease(this, idx);
}

bool WallRingRegistry::record_event(
    int ring_idx,
    StageId stage,
    uint64_t req_id,
    uint64_t step_seq,
    uint32_t span_ns,
    uint32_t aux0,
    uint32_t aux1,
    uint16_t batch_size,
    uint16_t width_r,
    uint8_t flags,
    uint32_t aux2,
    uint64_t extra_ns,
    uint64_t explicit_ts_ns) noexcept {
    if (ring_idx < 0 || static_cast<std::size_t>(ring_idx) >= rings_.size()) {
        return false;
    }
    StageEventRaw ev{};
    ev.ts_ns = (explicit_ts_ns != 0ULL) ? explicit_ts_ns : now_ns();
    ev.req_id = req_id;
    ev.step_seq = step_seq;
    ev.span_ns = span_ns;
    ev.aux0 = aux0;
    ev.aux1 = aux1;
    ev.batch_size = batch_size;
    ev.width_r = width_r;
    ev.stage_id = static_cast<uint8_t>(stage);
    ev.producer_id = static_cast<uint8_t>(ring_idx);
    ev.flags = flags;
    ev.reserved0 = 0u;
    ev.aux2 = aux2;
    ev.extra_ns = extra_ns;
    ev.seq_tag = 0ULL;
    rings_[static_cast<std::size_t>(ring_idx)]->push(ev);
    total_recorded_.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

bool WallRingRegistry::record_gpu_feedback(
    uint64_t req_id,
    uint64_t step_seq,
    double gpu_start_s,
    double gpu_end_s,
    uint32_t commit_flags) noexcept {
    // Reject invalid / zero GPU timestamps from failed or unscheduled command buffers.
    if (!(gpu_start_s > 0.0) || !(gpu_end_s >= gpu_start_s)) {
        return false;
    }
    SeparatedAtomicRing* fb_ring = feedback_queue_ring();
    if (fb_ring == nullptr) {
        return false;
    }
    const uint64_t start_ns = static_cast<uint64_t>(gpu_start_s * 1e9);
    const double delta_ns = (gpu_end_s - gpu_start_s) * 1e9;
    const uint32_t span_ns =
        (delta_ns > static_cast<double>(UINT32_MAX)) ? UINT32_MAX : static_cast<uint32_t>(delta_ns);
    StageEventRaw ev{};
    ev.ts_ns = start_ns;
    ev.req_id = req_id;
    ev.step_seq = step_seq;
    ev.span_ns = span_ns;
    ev.aux0 = commit_flags;
    ev.aux1 = 0u;
    ev.batch_size = 0u;
    ev.width_r = 0u;
    ev.stage_id = static_cast<uint8_t>(StageId::kGpuFeedback);
    ev.producer_id = fb_ring->producer_id;
    ev.flags = 1u;
    ev.reserved0 = 0u;
    ev.aux2 = 0u;
    ev.extra_ns = static_cast<uint64_t>(delta_ns);
    ev.seq_tag = 0ULL;
    fb_ring->push(ev);
    total_recorded_.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

uint64_t WallRingRegistry::set_request_attr(
    std::size_t slot_idx,
    uint64_t first_ts_ns,
    uint64_t last_ts_ns,
    uint32_t prompt_tokens,
    uint32_t cached_tokens,
    uint32_t emitted_tokens,
    uint32_t flags,
    uint64_t model_tag_hash) noexcept {
    const std::size_t idx = slot_idx & (kAttrSlotCount - 1u);
    RequestAttrSlot& sl = attrs_[idx];
    const uint64_t old_gs = sl.gen_and_state.load(std::memory_order_relaxed);
    const uint64_t next_gen = ((old_gs >> 1u) + 1ULL) & 0x000FFFFFFFFFFFFFULL;  // 52-bit generation
    const uint64_t handle = (next_gen << 12u) | static_cast<uint64_t>(idx);

    sl.gen_and_state.store((next_gen << 1u) | 0ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    sl.req_handle.store(handle, std::memory_order_relaxed);
    sl.first_ts_ns.store(first_ts_ns, std::memory_order_relaxed);
    sl.last_ts_ns.store(last_ts_ns, std::memory_order_relaxed);
    sl.prompt_and_cached.store(
        (static_cast<uint64_t>(prompt_tokens) << 32u) | static_cast<uint64_t>(cached_tokens),
        std::memory_order_relaxed);
    sl.emitted_and_flags.store(
        (static_cast<uint64_t>(emitted_tokens) << 32u) | static_cast<uint64_t>(flags),
        std::memory_order_relaxed);
    sl.model_tag_hash.store(model_tag_hash, std::memory_order_relaxed);
    sl.gen_and_state.store((next_gen << 1u) | 1ULL, std::memory_order_release);
    return handle;
}

bool WallRingRegistry::read_request_attr(uint64_t req_handle, RequestAttrSnapshot& out) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(req_handle & (kAttrSlotCount - 1u));
    const uint64_t expect_gen = req_handle >> 12u;
    const RequestAttrSlot& sl = attrs_[idx];

    const uint64_t gs1 = sl.gen_and_state.load(std::memory_order_acquire);
    if ((gs1 & 1ULL) == 0ULL || (gs1 >> 1u) != expect_gen) {
        return false;
    }
    const uint64_t h = sl.req_handle.load(std::memory_order_relaxed);
    const uint64_t first_ts = sl.first_ts_ns.load(std::memory_order_relaxed);
    const uint64_t last_ts = sl.last_ts_ns.load(std::memory_order_relaxed);
    const uint64_t pc = sl.prompt_and_cached.load(std::memory_order_relaxed);
    const uint64_t ef = sl.emitted_and_flags.load(std::memory_order_relaxed);
    const uint64_t mhash = sl.model_tag_hash.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t gs2 = sl.gen_and_state.load(std::memory_order_relaxed);
    if (gs1 != gs2 || h != req_handle) {
        return false;
    }
    out.req_handle = h;
    out.first_ts_ns = first_ts;
    out.last_ts_ns = last_ts;
    out.prompt_tokens = static_cast<uint32_t>(pc >> 32u);
    out.cached_tokens = static_cast<uint32_t>(pc & 0xFFFFFFFFULL);
    out.emitted_tokens = static_cast<uint32_t>(ef >> 32u);
    out.flags = static_cast<uint32_t>(ef & 0xFFFFFFFFULL);
    out.model_tag_hash = mhash;
    out.generation = expect_gen;
    return true;
}

bool WallRingRegistry::release_request_attr(uint64_t req_handle) noexcept {
    const std::size_t idx = static_cast<std::size_t>(req_handle & (kAttrSlotCount - 1u));
    const uint64_t expect_gen = req_handle >> 12u;
    RequestAttrSlot& sl = attrs_[idx];
    uint64_t cur = sl.gen_and_state.load(std::memory_order_acquire);
    if ((cur & 1ULL) == 0ULL || (cur >> 1u) != expect_gen) {
        return false;
    }
    const uint64_t next_gen = (expect_gen + 1ULL) & 0x000FFFFFFFFFFFFFULL;
    return sl.gen_and_state.compare_exchange_strong(
        cur, (next_gen << 1u) | 0ULL, std::memory_order_acq_rel, std::memory_order_relaxed);
}

SnapshotResult WallRingRegistry::snapshot_events(uint64_t since_ns, std::size_t max_per_ring) const {
    SnapshotResult res{};
    for (const auto& r : rings_) {
        const uint64_t h = r->head.load(std::memory_order_acquire);
        uint64_t start = (h > r->cap) ? (h - r->cap) : 0ULL;
        if (h > r->cap) {
            res.wrap_drops += (h - r->cap);
        }
        if (max_per_ring > 0u && h - start > max_per_ring) {
            start = h - max_per_ring;
        }
        std::vector<StageEventRaw> local;
        local.reserve(static_cast<std::size_t>(h - start));
        uint64_t local_wraps = 0ULL;
        (void)r->drain_since(start, local, res.torn_skips, local_wraps, max_per_ring);
        res.wrap_drops += local_wraps;
        for (const auto& ev : local) {
            if (ev.ts_ns >= since_ns) {
                res.events.push_back(ev);
            }
        }
    }
    std::sort(res.events.begin(), res.events.end(), [](const StageEventRaw& a, const StageEventRaw& b) {
        if (a.ts_ns != b.ts_ns) {
            return a.ts_ns < b.ts_ns;
        }
        return a.step_seq < b.step_seq;
    });
    for (std::size_t i = 0u; i < kAttrSlotCount; ++i) {
        const uint64_t gs = attrs_[i].gen_and_state.load(std::memory_order_acquire);
        if ((gs & 1ULL) == 0ULL) {
            continue;
        }
        const uint64_t handle = ((gs >> 1u) << 12u) | static_cast<uint64_t>(i);
        RequestAttrSnapshot snap{};
        if (read_request_attr(handle, snap)) {
            res.attrs.push_back(snap);
        }
    }
    return res;
}

DumpResult WallRingRegistry::dump_omlxtrace(
    const std::string& output_path,
    uint64_t since_ns,
    uint32_t trigger_code) const {
    DumpResult out{};
    out.path = output_path;
    if (output_path.empty()) {
        out.error = "empty output_path";
        return out;
    }
    const SnapshotResult snap = snapshot_events(since_ns, 0u);
    TraceFileHeader hdr{};
    std::memcpy(hdr.magic, "OMLXTRC1", 8u);
    hdr.version = 1u;
    hdr.trigger_code = trigger_code;
    hdr.tb_numer = tb_.numer;
    hdr.tb_denom = tb_.denom;
    hdr.since_ns = since_ns;
    hdr.dumped_ts_ns = now_ns();
    hdr.event_count = static_cast<uint64_t>(snap.events.size());
    hdr.attr_count = static_cast<uint64_t>(snap.attrs.size());
    hdr.wrap_drops = snap.wrap_drops;
    hdr.torn_skips = snap.torn_skips;

    const std::string tmp_path = output_path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        out.error = std::string("open failed: ") + std::strerror(errno);
        return out;
    }
    std::string werr;
    bool ok = write_all(fd, &hdr, sizeof(hdr), werr);
    if (ok && !snap.events.empty()) {
        ok = write_all(fd, snap.events.data(), snap.events.size() * sizeof(StageEventRaw), werr);
    }
    if (ok && !snap.attrs.empty()) {
        ok = write_all(fd, snap.attrs.data(), snap.attrs.size() * sizeof(RequestAttrSnapshot), werr);
    }
    if (::close(fd) != 0 && ok) {
        ok = false;
        werr = std::string("close failed: ") + std::strerror(errno);
    }
    if (!ok) {
        (void)::unlink(tmp_path.c_str());
        out.error = werr;
        return out;
    }
    if (::rename(tmp_path.c_str(), output_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        out.error = std::string("rename failed: ") + std::strerror(errno);
        return out;
    }
    out.ok = true;
    out.events_written = hdr.event_count;
    out.attrs_written = hdr.attr_count;
    out.wrap_drops = hdr.wrap_drops;
    out.torn_skips = hdr.torn_skips;
    out.bytes_written = sizeof(hdr) + snap.events.size() * sizeof(StageEventRaw) +
                        snap.attrs.size() * sizeof(RequestAttrSnapshot);
    return out;
}

bool WallRingRegistry::start_memory_pressure_monitor(std::function<void(uint32_t)> callback) {
#if defined(__APPLE__)
    stop_memory_pressure_monitor();
    std::lock_guard<std::mutex> lock(mp_mu_);
    mp_cb_ = std::move(callback);
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_queue_t q = dispatch_queue_create("omlx.up7.p12.mempressure", attr);
    if (q == nullptr) {
        mp_cb_ = nullptr;
        return false;
    }
    dispatch_source_t src = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
        0,
        DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
        q);
    if (src == nullptr) {
        dispatch_release(q);
        mp_cb_ = nullptr;
        return false;
    }
    dispatch_set_context(src, this);
    dispatch_source_set_event_handler_f(src, &memory_pressure_trampoline);
    mp_queue_ = static_cast<void*>(q);
    mp_source_ = static_cast<void*>(src);
    mp_active_.store(true, std::memory_order_release);
    dispatch_resume(src);
    return true;
#else
    (void)callback;
    return false;
#endif
}

void WallRingRegistry::stop_memory_pressure_monitor() {
#if defined(__APPLE__)
    const bool in_cb = (g_active_mp_registry == this);
    dispatch_queue_t q = nullptr;
    dispatch_source_t src = nullptr;
    {
        std::lock_guard<std::mutex> lock(mp_mu_);
        mp_active_.store(false, std::memory_order_release);
        mp_cb_ = nullptr;
        src = static_cast<dispatch_source_t>(mp_source_);
        q = static_cast<dispatch_queue_t>(mp_queue_);
        mp_source_ = nullptr;
        mp_queue_ = nullptr;
    }
    if (src != nullptr) {
        dispatch_source_cancel(src);
        // Avoid self-deadlock when stop_memory_pressure_monitor() is called re-entrantly from mp_cb_.
        if (q != nullptr && !in_cb) {
            dispatch_barrier_sync_f(q, nullptr, &noop_barrier_fn);
        }
        dispatch_release(src);
    }
    if (q != nullptr) {
        dispatch_release(q);
    }
#endif
}

void WallRingRegistry::dispatch_memory_pressure_callback() noexcept {
#if defined(__APPLE__)
    unsigned long raw_flags = 0UL;
    std::function<void(uint32_t)> cb_copy;
    {
        std::lock_guard<std::mutex> cb_lock(mp_mu_);
        dispatch_source_t src = static_cast<dispatch_source_t>(mp_source_);
        if (src == nullptr || !mp_cb_) {
            return;
        }
        // Sample dispatch_source_get_data(src) under mp_mu_ so stop() cannot
        // release src between unlock and read.
        raw_flags = dispatch_source_get_data(src);
        cb_copy = mp_cb_;
    }
    if (cb_copy) {
        WallRingRegistry* prev = g_active_mp_registry;
        g_active_mp_registry = this;
        try {
            cb_copy(static_cast<uint32_t>(raw_flags));
        } catch (...) {
            // Never propagate exceptions across a GCD event callback.
        }
        g_active_mp_registry = prev;
    }
#endif
}

bool WallRingRegistry::memory_pressure_monitor_active() const noexcept {
    return mp_active_.load(std::memory_order_acquire);
}

WallRingMemoryStats WallRingRegistry::memory_stats() const noexcept {
    WallRingMemoryStats st{};
    st.hot_ring_count = hot_count_;
    st.aux_ring_count = aux_count_;
    st.max_pool_rings = kMaxPoolRings;
    st.hot_ring_cap = hot_cap_;
    st.aux_ring_cap = aux_cap_;
    st.slot_bytes = kMaxRingSlotBytes;
    std::size_t rbytes = 0u;
    for (const auto& r : rings_) {
        rbytes += r->storage_bytes();
    }
    st.ring_storage_bytes = rbytes;
    st.attr_storage_bytes = kAttrSlotCount * sizeof(RequestAttrSlot);
    st.total_storage_bytes = st.ring_storage_bytes + st.attr_storage_bytes;
    st.overflow_pool_leases = overflow_leases_.load(std::memory_order_relaxed);
    st.total_events_recorded = total_recorded_.load(std::memory_order_relaxed);
    return st;
}

void WallRingRegistry::reset_for_test() noexcept {
    for (auto& r : rings_) {
        r->reset();
    }
    for (std::size_t i = 0u; i < kAttrSlotCount; ++i) {
        attrs_[i].gen_and_state.store(0ULL, std::memory_order_relaxed);
        attrs_[i].req_handle.store(0ULL, std::memory_order_relaxed);
        attrs_[i].first_ts_ns.store(0ULL, std::memory_order_relaxed);
        attrs_[i].last_ts_ns.store(0ULL, std::memory_order_relaxed);
        attrs_[i].prompt_and_cached.store(0ULL, std::memory_order_relaxed);
        attrs_[i].emitted_and_flags.store(0ULL, std::memory_order_relaxed);
        attrs_[i].model_tag_hash.store(0ULL, std::memory_order_relaxed);
    }
    overflow_leases_.store(0ULL, std::memory_order_relaxed);
    total_recorded_.store(0ULL, std::memory_order_relaxed);
}

}  // namespace omlx::wall_ring
