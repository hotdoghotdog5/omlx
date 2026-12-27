// SPDX-License-Identifier: MIT
// UP4-P2 TSan Stress Test directly exercising production v41::FeedbackRing<1024>
// Build & run (pure CPU):
//   clang++ -std=c++20 -O2 -pthread -fsanitize=thread -Wall -Wextra -Werror \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/runtime \
//     tests/cpp/test_up4_p02_feedback_ring_tsan.cpp -o /tmp/test_fb_tsan && /tmp/test_fb_tsan

#include "metal41_runtime.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

int main() {
    using v41::FeedbackReadStatus;
    using v41::FeedbackRing;
    using v41::FeedbackSample;
    using v41::Q4FaultState;
    using v41::kFeedbackFlagPoisonTiming;
    using v41::kFeedbackFlagValidTiming;

    // 1. Unit checks: GPUStartTime<=0.0 / NaN / Inf / end<=start poison rejection
    {
        FeedbackRing<1024> r;
        assert(!FeedbackRing<1024>::is_valid_gpu_interval(-1.0, 2.0));
        assert(!FeedbackRing<1024>::is_valid_gpu_interval(5.0, 5.0));
        r.publish(1, 0.0, 1.5, 0, 128, 1);  // GPUStartTime == 0.0
        r.publish(2, 1.0, 0.0, 0, 128, 1);  // GPUEndTime == 0.0
        r.publish(3, std::numeric_limits<double>::quiet_NaN(), 2.0, 0, 128, 1);
        r.publish(4, 2.0, std::numeric_limits<double>::infinity(), 0, 128, 1);
        r.publish(5, 5.0, 4.9, 0, 128, 1);  // end < start
        r.publish(6, -1.0, 2.0, 0, 128, 1);  // negative start
        r.publish(7, 5.0, 5.0, 0, 128, 1);   // end == start (zero duration)
        r.publish(8, 10.0, 10.041, 0, 4096, 2);  // valid 41.0 ms

        std::vector<FeedbackSample> drained;
        const size_t n = r.drain(16, drained);
        assert(n == 8u);
        for (size_t i = 0; i < 7u; ++i) {
            assert(!drained[i].valid_timing);
            assert((drained[i].flags & kFeedbackFlagPoisonTiming) != 0u);
            assert(drained[i].gpu_dur_ms == 0.0);
        }
        assert(drained[7].valid_timing);
        assert((drained[7].flags & kFeedbackFlagValidTiming) != 0u);
        assert(std::fabs(drained[7].gpu_dur_ms - 41.0) < 1e-6);
        assert(r.poison_rejected_count() == 7ULL);
        assert(r.fault_state() == Q4FaultState::kHealthy);

        // Decoupled seq allocation + meta_m strictly token count (NEVER commit_count!)
        v41::CommitFeedbackMeta meta{};
        meta.meta_m = 0u;
        meta.meta_g = 40u;
        meta.meta_cb_kind = kCbKindPrefill;
        meta.meta_ctx_tokens = 65536u;
        meta.meta_batch = 2u;
        FeedbackRing<1024> rm;
        const uint64_t s1 = rm.alloc_seq();
        const uint64_t s2 = rm.alloc_seq();
        assert(s1 == 1ULL && s2 == 2ULL);
        rm.publish_with_meta(s1, 10.0, 10.012, 0, 3u, meta);
        std::vector<FeedbackSample> dm;
        assert(rm.drain(4, dm) == 1u);
        assert(dm[0].meta_m == 0u);
        assert(dm[0].commit_count == 3u);
        assert(dm[0].meta_g == 40u);
        assert(dm[0].meta_cb_kind == kCbKindPrefill);
        assert(dm[0].meta_ctx_tokens == 65536u);
        assert(dm[0].meta_batch == 2u);

        // NotReady sequence-gap + RT2-D4-07 5 ms gap-skip deadline
        FeedbackRing<1024> rg;
        rg.publish(1, 1.0, 1.010, 0, 512, 1);
        // Leave seq=2 unpublished (NotReady gap), publish seq=3 and seq=4
        rg.publish(3, 1.020, 1.035, 0, 1024, 1);
        rg.publish(4, 1.040, 1.052, 0, 2048, 1);
        std::vector<FeedbackSample> dg;
        // t = 100 ms: drains seq=1, starts 5 ms gap timer on seq=2
        assert(rg.drain(16, dg, 100'000'000LL) == 1u);
        assert(dg[0].seq == 1ULL);
        assert(rg.skipped_gap_count() == 0ULL);
        // t = 104 ms (< 5 ms elapsed): must STILL wait for seq=2
        assert(rg.drain(16, dg, 104'000'000LL) == 0u);
        assert(rg.skipped_gap_count() == 0ULL);
        // t = 105 ms (>= 5 ms elapsed): skips seq=2 cleanly and drains seq=3, seq=4!
        assert(rg.drain(16, dg, 105'000'000LL) == 2u);
        assert(dg[0].seq == 3ULL && dg[1].seq == 4ULL);
        assert(rg.skipped_gap_count() == 1ULL);
        assert(rg.stats().skipped_gap_count == 1ULL);

        // Monotonic sticky quarantine lattice: kHealthy -> kTimeoutPending -> kTimeoutFatal
        r.mark_timeout_pending();
        assert(r.fault_state() == Q4FaultState::kTimeoutPending);
        r.mark_timeout_fatal(5);
        assert(r.fault_state() == Q4FaultState::kTimeoutFatal);
        r.mark_timeout_pending();  // MUST NOT downgrade kTimeoutFatal!
        assert(r.fault_state() == Q4FaultState::kTimeoutFatal);
        // Healthy publish (err=0) MUST NOT clear sticky kTimeoutFatal!
        r.publish(9, 11.0, 11.020, 0, 128, 1);
        assert(r.fault_state() == Q4FaultState::kTimeoutFatal);
        assert(r.stats().fatal_error_code == 5);
    }

    // 2. Concurrent TSan stress: 500,000 publishes, 2 readers, stale OOO, and fatal latch
    static constexpr uint64_t kTotal = 500000ULL;
    FeedbackRing<1024> ring;
    std::atomic<bool> done{false};
    std::atomic<uint64_t> ok_reads{0};
    std::atomic<uint64_t> overwritten{0};
    std::atomic<uint64_t> torn_errors{0};

    std::thread producer([&] {
        for (uint64_t seq = 1; seq <= kTotal; ++seq) {
            if (seq == 100000ULL) {
                ring.publish(seq - 1024ULL, 1.0, 2.0, 0, 512, 1);  // stale OOO
            }
            const int64_t err = (seq == 300000ULL) ? 7 : 0;
            const double gs = (seq % 997ULL == 0ULL) ? 0.0 : static_cast<double>(seq) * 0.001;
            const double ge = gs + 0.041;
            ring.publish(seq, gs, ge, err, 4096, 2);
        }
        done.store(true, std::memory_order_release);
    });

    auto reader = [&] {
        uint64_t cursor = 1;
        while (!done.load(std::memory_order_acquire) || cursor <= kTotal) {
            FeedbackSample s{};
            uint64_t obs = 0;
            const auto st = ring.try_read(cursor, s, obs);
            if (st == FeedbackReadStatus::Ok) {
                if (s.seq != cursor) {
                    torn_errors.fetch_add(1ULL, std::memory_order_relaxed);
                }
                if (s.valid_timing && std::fabs(s.gpu_dur_ms - 41.0) > 1e-3) {
                    torn_errors.fetch_add(1ULL, std::memory_order_relaxed);
                }
                ok_reads.fetch_add(1ULL, std::memory_order_relaxed);
                ++cursor;
            } else if (st == FeedbackReadStatus::Overwritten) {
                if (obs > cursor) {
                    overwritten.fetch_add(obs - cursor, std::memory_order_relaxed);
                    cursor = obs;
                } else {
                    ++cursor;
                }
            } else if (st == FeedbackReadStatus::TornRetry) {
                std::this_thread::yield();
            } else {
                if (done.load(std::memory_order_acquire) && cursor > ring.max_published()) {
                    break;
                }
                std::this_thread::yield();
            }
        }
    };

    std::thread r1(reader);
    std::thread r2(reader);
    producer.join();
    r1.join();
    r2.join();

    assert(torn_errors.load() == 0ULL);
    assert(ring.stale_ooo_count() == 1ULL);
    assert(ring.fault_state() == Q4FaultState::kTimeoutFatal);
    assert(ring.stats().fatal_error_code == 7);
    assert(ring.poison_rejected_count() == (kTotal / 997ULL));

    std::printf(
        "UP4_P02_SEQLOCK_TSAN_PASS total=%llu ok_reads=%llu overwritten=%llu torn=%llu stale_ooo=%llu poison=%llu fatal=%d\n",
        static_cast<unsigned long long>(kTotal),
        static_cast<unsigned long long>(ok_reads.load()),
        static_cast<unsigned long long>(overwritten.load()),
        static_cast<unsigned long long>(torn_errors.load()),
        static_cast<unsigned long long>(ring.stale_ooo_count()),
        static_cast<unsigned long long>(ring.poison_rejected_count()),
        static_cast<int>(ring.fault_state()));

    // 3. Defense-in-depth TSan stress: concurrent drain() callers guarded by drain_mu_
    {
        FeedbackRing<1024> dring;
        std::atomic<bool> ddone{false};
        std::atomic<uint64_t> dtotal{0};
        std::atomic<uint64_t> dtorn{0};
        std::thread dp([&] {
            for (uint64_t seq = 1; seq <= 50000ULL; ++seq) {
                const double gs = static_cast<double>(seq) * 0.001;
                dring.publish(seq, gs, gs + 0.012, 0, 256, 1);
            }
            ddone.store(true, std::memory_order_release);
        });
        auto dr = [&] {
            std::vector<FeedbackSample> batch;
            while (!ddone.load(std::memory_order_acquire) ||
                   dring.drain_cursor() <= dring.max_published()) {
                const size_t n = dring.drain(16, batch);
                for (const auto& s : batch) {
                    if (s.valid_timing && std::fabs(s.gpu_dur_ms - 12.0) > 1e-3) {
                        dtorn.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
                dtotal.fetch_add(n, std::memory_order_relaxed);
                if (n == 0u) {
                    std::this_thread::yield();
                }
            }
        };
        std::thread dc1(dr);
        std::thread dc2(dr);
        dp.join();
        dc1.join();
        dc2.join();
        assert(dtorn.load() == 0ULL);
        assert(dtotal.load() > 0ULL);
    }
    return 0;
}
