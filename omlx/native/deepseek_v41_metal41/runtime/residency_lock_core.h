// SPDX-License-Identifier: MIT
// UP7-P11: Pure-C++20 lock-order primitives shared verbatim between ResidencyArena (ObjC++)
// and standalone ThreadSanitizer verification tests (zero ObjC/Metal dependency).
//
// Enforces RT2-D5-09 & RT2-D5-10 invariants:
//   1. RefreshFenceCore: ALL reads/writes of hb_pause_depth and in_flight_refresh_count
//      serialized under leaf lock refresh_mu (eliminates ARM64 Store-Buffering race in CW6
//      and live residency_arena.mm:367-376 TOCTOU!).
//   2. WarnBackoffPolicy: calm WARN stays active; tick > 250 ms backs off 2s -> 4s -> 8s;
//      resets on NORMAL (level 1) or tick < 50 ms.
//   3. ExternalSetRegistry<HandleT>: external_sets_vec_mu protects std::vector<std::shared_ptr<Entry>>;
//      callers copy the shared_ptr vector, DROP vec_mu, then try_to_lock(entry->mu) and check !removed!

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace v41 {

inline constexpr int kVmPressureNormal = 1;
inline constexpr int kVmPressureWarn = 2;
inline constexpr int kVmPressureCritical = 4;

// Leaf-locked refresh pause/drain fence (strictly eliminates ARM64 SB weak-memory race).
class RefreshFenceCore {
public:
    RefreshFenceCore() = default;
    RefreshFenceCore(const RefreshFenceCore&) = delete;
    RefreshFenceCore& operator=(const RefreshFenceCore&) = delete;

    // L0: Pause future heartbeat ticks and wait until all in-flight ticks exit.
    void pause_and_wait() {
        std::unique_lock<std::mutex> lk(refresh_mu_);
        hb_pause_depth_ += 1u;
        refresh_cv_.wait(lk, [this]() { return in_flight_refresh_count_ == 0u; });
    }

    // Release one pause depth (nested guards supported cleanly).
    void resume() {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        if (hb_pause_depth_ > 0u) {
            hb_pause_depth_ -= 1u;
        }
        if (hb_pause_depth_ == 0u) {
            refresh_cv_.notify_all();
        }
    }

    // Transition to draining and wait until all in-flight ticks exit (close() path).
    void begin_drain_and_wait() {
        std::unique_lock<std::mutex> lk(refresh_mu_);
        accepting_.store(false, std::memory_order_release);
        refresh_cv_.wait(lk, [this]() { return in_flight_refresh_count_ == 0u; });
    }

    void reset_accepting_for_test() {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        accepting_.store(true, std::memory_order_release);
        hb_pause_depth_ = 0u;
    }

    // Try to enter an in-flight heartbeat tick. Checks BOTH accepting_ AND hb_pause_depth_ == 0
    // atomically inside refresh_mu_.
    bool try_enter_tick() {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        if (!accepting_.load(std::memory_order_acquire) || hb_pause_depth_ > 0u) {
            return false;
        }
        in_flight_refresh_count_ += 1u;
        return true;
    }

    void leave_tick() {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        if (in_flight_refresh_count_ > 0u) {
            in_flight_refresh_count_ -= 1u;
        }
        if (in_flight_refresh_count_ == 0u) {
            refresh_cv_.notify_all();
        }
    }

    bool is_accepting() const noexcept {
        return accepting_.load(std::memory_order_acquire);
    }

    uint32_t pause_depth() const {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        return hb_pause_depth_;
    }

    uint32_t in_flight_count() const {
        std::lock_guard<std::mutex> lk(refresh_mu_);
        return in_flight_refresh_count_;
    }

    // RAII guard for heartbeat tick execution.
    class TickGuard {
    public:
        explicit TickGuard(RefreshFenceCore& core)
            : core_(&core), entered_(core.try_enter_tick()) {}
        ~TickGuard() {
            if (entered_ && core_ != nullptr) {
                core_->leave_tick();
            }
        }
        TickGuard(const TickGuard&) = delete;
        TickGuard& operator=(const TickGuard&) = delete;
        explicit operator bool() const noexcept { return entered_; }

    private:
        RefreshFenceCore* core_ = nullptr;
        bool entered_ = false;
    };

private:
    mutable std::mutex refresh_mu_;
    std::condition_variable refresh_cv_;
    std::atomic<bool> accepting_{true};
    uint32_t hb_pause_depth_ = 0u;
    uint32_t in_flight_refresh_count_ = 0u;
};

// Calm WARN heartbeat backoff policy:
//   - Tick > 250 ms during WARN -> escalate 0 -> 2 s -> 4 s -> 8 s
//   - NORMAL pressure level OR tick < 50 ms -> reset backoff to 0 s
class WarnBackoffPolicy {
public:
    static constexpr uint64_t kStallThresholdNs = 250000000ULL; // 250 ms
    static constexpr uint64_t kFastResetNs = 50000000ULL;       //  50 ms

    uint32_t record_tick(int pressure_level, uint64_t tick_duration_ns) noexcept {
        if (pressure_level == kVmPressureNormal || tick_duration_ns < kFastResetNs) {
            backoff_s_.store(0u, std::memory_order_release);
            return 0u;
        }
        if (pressure_level == kVmPressureWarn && tick_duration_ns > kStallThresholdNs) {
            uint32_t cur = backoff_s_.load(std::memory_order_acquire);
            for (;;) {
                uint32_t next = (cur == 0u) ? 2u : ((cur < 4u) ? 4u : 8u);
                if (backoff_s_.compare_exchange_weak(
                        cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return next;
                }
            }
        }
        return backoff_s_.load(std::memory_order_acquire);
    }

    uint32_t current_backoff_s() const noexcept {
        return backoff_s_.load(std::memory_order_acquire);
    }

    double effective_interval_s(double base_interval_s) const noexcept {
        const uint32_t b = current_backoff_s();
        return (b > 0u) ? std::max(base_interval_s, static_cast<double>(b)) : base_interval_s;
    }

    void reset() noexcept {
        backoff_s_.store(0u, std::memory_order_release);
    }

private:
    std::atomic<uint32_t> backoff_s_{0u};
};

// UAF-proof L5 external set registry:
//   external_sets_vec_mu protects ONLY the vector<shared_ptr<Entry>> container.
//   Heartbeat snapshots the shared_ptr vector, releases vec_mu, then try_to_lock(entry->mu)
//   and checks !entry->removed before touching entry->handle!
template <typename HandleT>
class ExternalSetRegistry {
public:
    struct Entry {
        mutable std::mutex mu;
        HandleT handle{};
        uint64_t total_bytes = 0ULL;
        std::atomic<bool> removed{false};

        Entry(HandleT h, uint64_t bytes) : handle(h), total_bytes(bytes) {}
    };

    using EntryPtr = std::shared_ptr<Entry>;

    // Caller holds L3 (transition_mu).
    EntryPtr insert(HandleT h, uint64_t total_bytes) {
        auto e = std::make_shared<Entry>(h, total_bytes);
        std::lock_guard<std::mutex> lk(vec_mu_);
        entries_.push_back(e);
        count_.store(static_cast<uint32_t>(entries_.size()), std::memory_order_release);
        return e;
    }

    // Look up without removing (returns copy of shared_ptr).
    EntryPtr find(HandleT h) const {
        std::lock_guard<std::mutex> lk(vec_mu_);
        for (const auto& e : entries_) {
            if (e && !e->removed.load(std::memory_order_acquire) && e->handle == h) {
                return e;
            }
        }
        return nullptr;
    }

    // Remove entry from vector and mark removed=true under vec_mu, returning the shared_ptr
    // so caller drops vec_mu BEFORE acquiring entry->mu for teardown (strict L5 ordering!).
    EntryPtr extract(HandleT h) {
        EntryPtr removed_entry;
        {
            std::lock_guard<std::mutex> lk(vec_mu_);
            auto it = std::find_if(
                entries_.begin(), entries_.end(),
                [h](const EntryPtr& e) { return e && e->handle == h; });
            if (it != entries_.end()) {
                removed_entry = *it;
                removed_entry->removed.store(true, std::memory_order_release);
                entries_.erase(it);
                count_.store(static_cast<uint32_t>(entries_.size()), std::memory_order_release);
            }
        }
        return removed_entry;
    }

    // Extract all entries (for close()), marking each removed=true before releasing vec_mu.
    std::vector<EntryPtr> extract_all() {
        std::vector<EntryPtr> out;
        {
            std::lock_guard<std::mutex> lk(vec_mu_);
            out.swap(entries_);
            for (const auto& e : out) {
                if (e) {
                    e->removed.store(true, std::memory_order_release);
                }
            }
            count_.store(0u, std::memory_order_release);
        }
        return out;
    }

    // Non-blocking snapshot for heartbeat tick.
    bool try_snapshot(std::vector<EntryPtr>& out) const {
        std::unique_lock<std::mutex> lk(vec_mu_, std::try_to_lock);
        if (!lk.owns_lock()) {
            return false;
        }
        out = entries_;
        return true;
    }

    // Execute fn(entry->handle) for every live entry without holding vec_mu across fn.
    template <typename Fn>
    uint64_t for_each_live_try_lock(Fn&& fn) const {
        std::vector<EntryPtr> snap;
        if (!try_snapshot(snap)) {
            return 1u; // vector mutex contended
        }
        uint64_t busy_skipped = 0u;
        for (const auto& e : snap) {
            if (!e) {
                continue;
            }
            std::unique_lock<std::mutex> elk(e->mu, std::try_to_lock);
            if (!elk.owns_lock()) {
                busy_skipped += 1u;
                continue;
            }
            if (!e->removed.load(std::memory_order_acquire)) {
                fn(e->handle);
            }
        }
        return busy_skipped;
    }

    uint32_t size_relaxed() const noexcept {
        return count_.load(std::memory_order_acquire);
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(vec_mu_);
        uint64_t sum = 0ULL;
        for (const auto& e : entries_) {
            if (e && !e->removed.load(std::memory_order_acquire)) {
                sum += e->total_bytes;
            }
        }
        return sum;
    }

    uint64_t max_entry_bytes() const {
        std::lock_guard<std::mutex> lk(vec_mu_);
        uint64_t mx = 0ULL;
        for (const auto& e : entries_) {
            if (e && !e->removed.load(std::memory_order_acquire) && e->total_bytes > mx) {
                mx = e->total_bytes;
            }
        }
        return mx;
    }

private:
    mutable std::mutex vec_mu_;
    std::vector<EntryPtr> entries_;
    std::atomic<uint32_t> count_{0u};
};

} // namespace v41
