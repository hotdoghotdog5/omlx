// SPDX-License-Identifier: MIT
// Pillar NP-7 (RT1-D5-15 & v25 W0-S2-SPLITE):
// Production 12T SME2p1 Expert-Level `split-E` MoE Engine (E_cpu = 6..8)
// with Exact B2 14S2 2-Level Sparse Escape Decoding + Low-Me / Heavy Selection + 12T/24P Pool.

#include "moe_sme2_splite.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <vector>

namespace omlx::v41::moe {
namespace {

constexpr uint32_t kSplitEDim      = kDim;        // 5120
constexpr uint32_t kSplitEInter    = kMoeInter;   // 2304
constexpr uint32_t kSplitEW13Nt    = kC4W13Nt;    // 72
constexpr uint32_t kSplitEW2Nt64   = kC4W2_64Nt;  // 80
constexpr uint32_t kSplitEW2Nt32   = kC4W2_64Nt * 2u; // 160
constexpr uint32_t kMaxPoolThreads = 36u;         // Mac17,15 M5 Ultra: 12 Super + 24 Perf

static double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

static inline uint16_t scalar_e2m1_ue8m0_to_bf16(uint8_t nib, uint8_t sc) noexcept {
    static constexpr float kE2m1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const float v = kE2m1[nib & 15u];
    // Audit #15: FTZ-safe two-normal-factor scaling for sc == 0 (never materialize raw subnormal 0x00400000u!).
    if (sc == 0u) {
        const float s1 = 1.17549435e-38f; // 0x00800000u = 2^-126 (normal!)
        return f32_to_bf16_rne((v * s1) * 0.5f);
    }
    const uint32_t sc_bits = (sc == 255u) ? 0x7FC00000u : (uint32_t(sc) << 23u);
    float s = 0.0f;
    std::memcpy(&s, &sc_bits, 4u);
    return f32_to_bf16_rne(v * s);
}

template <typename T>
static T* alloc_aligned(size_t count, size_t align = 64u) {
    void* p = nullptr;
    const size_t bytes = std::max<size_t>(count * sizeof(T), align);
    if (posix_memalign(&p, align, bytes) != 0 || !p) {
        std::abort();
    }
    return static_cast<T*>(p);
}

#if defined(__APPLE__)
static qos_class_t affinity_to_qos(SplitECoreAffinity aff) noexcept {
    switch (aff) {
        case SplitECoreAffinity::kSuper12T: return QOS_CLASS_USER_INTERACTIVE;
        case SplitECoreAffinity::kPerf24P:  return QOS_CLASS_UTILITY;
        case SplitECoreAffinity::kAll36T:   return QOS_CLASS_USER_INITIATED;
    }
    return QOS_CLASS_USER_INTERACTIVE;
}

static inline void set_self_thread_qos(qos_class_t qos) noexcept {
    pthread_set_qos_class_self_np(qos, 0);
}
#else
using qos_class_t = int;

static qos_class_t affinity_to_qos(SplitECoreAffinity aff) noexcept {
    switch (aff) {
        case SplitECoreAffinity::kSuper12T: return 0;
        case SplitECoreAffinity::kPerf24P:  return 1;
        case SplitECoreAffinity::kAll36T:   return 2;
    }
    return 0;
}

static inline void set_self_thread_qos(qos_class_t) noexcept {}
#endif

// ---------------------------------------------------------------------------
// Persistent Worker Pool (1..36T, two-phase mutex/condvar epoch barrier)
// Every spawned worker acknowledges exit from epoch N before run() returns
// or clears job_, eliminating preempted-worker races across variable nt.
// ---------------------------------------------------------------------------
class PinnedWorkerPool {
public:
    using JobFn = std::function<void(uint32_t)>;

    PinnedWorkerPool(uint32_t max_threads, qos_class_t qos)
        : max_threads_(std::max<uint32_t>(1u, std::min<uint32_t>(max_threads, kMaxPoolThreads))),
          qos_(qos)
    {
        set_self_thread_qos(qos_);
        const uint32_t num_workers = max_threads_ - 1u;
        for (uint32_t w = 1u; w < max_threads_; ++w) {
            args_[w] = {this, w};
            if (pthread_create(&threads_[w], nullptr, &PinnedWorkerPool::entry, &args_[w]) != 0) {
                std::abort();
            }
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return ready_ == num_workers; });
    }

    ~PinnedWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            epoch_ += 1u;
        }
        cv_work_.notify_all();
        for (uint32_t w = 1u; w < max_threads_; ++w) {
            pthread_join(threads_[w], nullptr);
        }
    }

    uint32_t capacity() const noexcept { return max_threads_; }
    qos_class_t qos() const noexcept { return qos_; }

    void run(uint32_t active_threads, const JobFn& fn) {
        const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(active_threads, max_threads_));
        if (nt == 1u || max_threads_ == 1u) {
            fn(0u);
            return;
        }
        const uint32_t num_workers = max_threads_ - 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_ = nt;
            job_ = &fn;
            done_ = 0u;
            epoch_ += 1u;
        }
        cv_work_.notify_all();

        fn(0u);

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_ == num_workers; });
        job_ = nullptr;
    }

private:
    struct Arg { PinnedWorkerPool* self; uint32_t tid; };

    static void* entry(void* p) {
        auto* a = static_cast<Arg*>(p);
        set_self_thread_qos(a->self->qos_);
        a->self->loop(a->tid);
        return nullptr;
    }

    void loop(uint32_t tid) {
        const uint32_t num_workers = max_threads_ - 1u;
        uint64_t seen = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            seen = epoch_;
            ready_ += 1u;
            if (ready_ == num_workers) {
                cv_done_.notify_one();
            }
        }
        for (;;) {
            const JobFn* fn_local = nullptr;
            uint32_t nt_local = 1u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return epoch_ != seen || stop_; });
                if (stop_) {
                    break;
                }
                seen = epoch_;
                fn_local = job_;
                nt_local = active_;
            }
            if (tid < nt_local && fn_local != nullptr) {
                (*fn_local)(tid);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_ += 1u;
                if (done_ == num_workers) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                max_threads_;
    qos_class_t             qos_;
    pthread_t               threads_[kMaxPoolThreads]{};
    Arg                     args_[kMaxPoolThreads]{};
    std::mutex              mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const JobFn*            job_ = nullptr;
    uint32_t                active_ = 1u;
    uint64_t                epoch_ = 0u;
    uint32_t                ready_ = 0u;
    uint32_t                done_ = 0u;
    bool                    stop_ = false;
};

// ---------------------------------------------------------------------------
// Exact B2 14S2 2-Level Sparse Escape Lookup + NEON B2/C4 -> SME2p1 BF16 Unpack
// ---------------------------------------------------------------------------
static inline bool b2_14s2_nt_has_escape(const uint8_t* csr_blob, uint32_t nt_id) noexcept {
    if (!csr_blob) return false;
    const auto* hdr = reinterpret_cast<const B2SparseDirHeader*>(csr_blob);
    if (hdr->magic != kP3B2SparseDirMagic) return false;
    const auto* bm = reinterpret_cast<const uint32_t*>(csr_blob + hdr->nt_bitmap_byte_off);
    return (((bm[nt_id >> 5u] >> (nt_id & 31u)) & 1u) != 0u);
}

static inline void b2_14s2_patch_strip_scales(
    const uint8_t* csr_blob,
    uint32_t       e,
    uint32_t       rg_base,
    uint32_t       rows_in_strip,
    uint32_t       n_groups_per_row,
    uint8_t*       sc_mat) noexcept
{
    const auto* hdr     = reinterpret_cast<const B2SparseDirHeader*>(csr_blob);
    const auto* exp_off = reinterpret_cast<const uint32_t*>(csr_blob + hdr->exp_off_byte_off);
    const auto* row_ent = reinterpret_cast<const B2SparseRowEntry*>(csr_blob + hdr->row_ent_byte_off);
    const auto* row_val = reinterpret_cast<const uint16_t*>(csr_blob + hdr->row_val_byte_off);

    uint32_t l = exp_off[e];
    uint32_t r = exp_off[e + 1u];
    const uint32_t hi = r;
    while (l < r) {
        const uint32_t mid = l + ((r - l) >> 1u);
        if (row_ent[mid].row_id < rg_base) l = mid + 1u;
        else r = mid;
    }
    const uint32_t rg_end = rg_base + rows_in_strip;
    for (uint32_t idx = l; idx < hi; ++idx) {
        const uint32_t rid = row_ent[idx].row_id;
        if (rid >= rg_end) break;
        const uint32_t local_r = rid - rg_base;
        const uint32_t esc_off = row_ent[idx].esc_off_cnt & 0x00FFFFFFu;
        const uint32_t esc_cnt = row_ent[idx].esc_off_cnt >> 24u;
        for (uint32_t i = esc_off; i < esc_off + esc_cnt; ++i) {
            const uint16_t ev = row_val[i];
            const uint32_t kg = ev & 0xFFu;
            const uint8_t sc_true = static_cast<uint8_t>(ev >> 8u);
            if (kg < n_groups_per_row) {
                sc_mat[local_r * n_groups_per_row + kg] = sc_true;
            }
        }
    }
}

#if defined(__aarch64__)
static inline void transpose_store_4x4_u32(
    uint32_t* __restrict dst_base,
    uint32_t stride_u32,
    uint32x4_t r0, uint32x4_t r1, uint32x4_t r2, uint32x4_t r3) noexcept
{
    uint32x4_t t0 = vtrn1q_u32(r0, r1);
    uint32x4_t t1 = vtrn2q_u32(r0, r1);
    uint32x4_t t2 = vtrn1q_u32(r2, r3);
    uint32x4_t t3 = vtrn2q_u32(r2, r3);
    vst1q_u32(dst_base + 0u * stride_u32,
              vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(dst_base + 1u * stride_u32,
              vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
    vst1q_u32(dst_base + 2u * stride_u32,
              vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(dst_base + 3u * stride_u32,
              vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
}

static inline void unpack_row_group32_to_u32x4(
    const uint8_t* __restrict nib16,
    uint8_t sc,
    uint8x16_t tbl_hi, uint8x16_t tbl_lo,
    uint8x16_t mask_0f, uint16x8_t mask_7fff,
    uint32x4_t& out0, uint32x4_t& out1, uint32x4_t& out2, uint32x4_t& out3) noexcept
{
    if (__builtin_expect(sc >= 2u && sc <= 252u, 1)) {
        const uint8x16_t raw     = vld1q_u8(nib16);
        const uint8x16_t lo_nib  = vandq_u8(raw, mask_0f);
        const uint8x16_t hi_nib  = vshrq_n_u8(raw, 4);
        const uint8x16_t even_hi = vqtbl1q_u8(tbl_hi, lo_nib);
        const uint8x16_t even_lo = vqtbl1q_u8(tbl_lo, lo_nib);
        const uint8x16_t odd_hi  = vqtbl1q_u8(tbl_hi, hi_nib);
        const uint8x16_t odd_lo  = vqtbl1q_u8(tbl_lo, hi_nib);
        uint16x8_t e0 = vreinterpretq_u16_u8(vzip1q_u8(even_lo, even_hi));
        uint16x8_t e1 = vreinterpretq_u16_u8(vzip2q_u8(even_lo, even_hi));
        uint16x8_t o0 = vreinterpretq_u16_u8(vzip1q_u8(odd_lo, odd_hi));
        uint16x8_t o1 = vreinterpretq_u16_u8(vzip2q_u8(odd_lo, odd_hi));
        const uint16x8_t delta = vdupq_n_u16(static_cast<uint16_t>(uint32_t(int32_t(sc) - 127) << 7u));
        e0 = vaddq_u16(e0, vandq_u16(vtstq_u16(e0, mask_7fff), delta));
        e1 = vaddq_u16(e1, vandq_u16(vtstq_u16(e1, mask_7fff), delta));
        o0 = vaddq_u16(o0, vandq_u16(vtstq_u16(o0, mask_7fff), delta));
        o1 = vaddq_u16(o1, vandq_u16(vtstq_u16(o1, mask_7fff), delta));
        out0 = vreinterpretq_u32_u16(vzip1q_u16(e0, o0));
        out1 = vreinterpretq_u32_u16(vzip2q_u16(e0, o0));
        out2 = vreinterpretq_u32_u16(vzip1q_u16(e1, o1));
        out3 = vreinterpretq_u32_u16(vzip2q_u16(e1, o1));
    } else {
        alignas(16) uint16_t tmp[32];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = nib16[i];
            tmp[2u * i + 0u] = scalar_e2m1_ue8m0_to_bf16(b & 0xFu, sc);
            tmp[2u * i + 1u] = scalar_e2m1_ue8m0_to_bf16(b >> 4u, sc);
        }
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(tmp);
        out0 = vld1q_u32(tp + 0u);
        out1 = vld1q_u32(tp + 4u);
        out2 = vld1q_u32(tp + 8u);
        out3 = vld1q_u32(tp + 12u);
    }
}

static void unpack_w13_b2_strip_32_neon(
    const uint32_t* w13_b2_tiles,
    const uint8_t*  w13_csr_blob,
    uint32_t e, uint32_t nt, uint32_t is_w3,
    uint8_t* sc_scratch_32x160,
    uint16_t* b_strip_bf16) noexcept
{
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00,0x3F,0x3F,0x3F,0x40,0x40,0x40,0x40, 0x80,0xBF,0xBF,0xBF,0xC0,0xC0,0xC0,0xC0
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0, 0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0
    };
    const uint8x16_t tbl_hi    = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo    = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f   = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);

    const uint32_t* base_e = w13_b2_tiles + (size_t(e) * kSplitEW13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
    const uint32_t nt_id = e * kSplitEW13Nt + nt;
    const bool has_esc = b2_14s2_nt_has_escape(w13_csr_blob, nt_id);

    if (has_esc) {
        for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
            const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t s16 = (sp[is_w3 * 16u + (r >> 1u)] >> ((r & 1u) * 16u)) & 0xFFFFu;
                uint8_t* dst = sc_scratch_32x160 + r * 160u + sup * 8u;
                for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
                    dst[g8] = static_cast<uint8_t>(kP3B2ScaleBase + ((s16 >> (2u * g8)) & 3u));
                }
            }
        }
        b2_14s2_patch_strip_scales(w13_csr_blob, e, (e * 2u + is_w3) * kSplitEInter + nt * 32u, 32u, 160u, sc_scratch_32x160);
    }

    for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
        const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t kt = sup * 2u + sub;
            const uint8_t* w_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u + (is_w3 ? 512u : 0u));
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(b_strip_bf16 + size_t(kt) * 4096u);
            for (uint32_t r = 0u; r < 32u; r += 4u) {
                uint8_t s0[4], s1[4], s2[4], s3[4];
                if (has_esc) {
                    std::memcpy(s0, sc_scratch_32x160 + (r + 0u) * 160u + kt * 4u, 4u);
                    std::memcpy(s1, sc_scratch_32x160 + (r + 1u) * 160u + kt * 4u, 4u);
                    std::memcpy(s2, sc_scratch_32x160 + (r + 2u) * 160u + kt * 4u, 4u);
                    std::memcpy(s3, sc_scratch_32x160 + (r + 3u) * 160u + kt * 4u, 4u);
                } else {
                    const uint32_t w01 = sp[is_w3 * 16u + (r >> 1u)];
                    const uint32_t w23 = sp[is_w3 * 16u + (r >> 1u) + 1u];
                    const uint32_t b0  = (w01 >> (sub * 8u)) & 0xFFu;
                    const uint32_t b1  = (w01 >> (16u + sub * 8u)) & 0xFFu;
                    const uint32_t b2  = (w23 >> (sub * 8u)) & 0xFFu;
                    const uint32_t b3  = (w23 >> (16u + sub * 8u)) & 0xFFu;
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        s0[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b0 >> (2u * g)) & 3u));
                        s1[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b1 >> (2u * g)) & 3u));
                        s2[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b2 >> (2u * g)) & 3u));
                        s3[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b3 >> (2u * g)) & 3u));
                    }
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint8_t* gp = w_src + (g * 32u + r) * 16u;
                    uint32x4_t a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3;
                    unpack_row_group32_to_u32x4(gp +  0u, s0[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, a0, a1, a2, a3);
                    unpack_row_group32_to_u32x4(gp + 16u, s1[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, b0, b1, b2, b3);
                    unpack_row_group32_to_u32x4(gp + 32u, s2[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, c0, c1, c2, c3);
                    unpack_row_group32_to_u32x4(gp + 48u, s3[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, d0, d1, d2, d3);
                    const uint32_t kp = g * 16u;
                    transpose_store_4x4_u32(dst_u32 + (kp +  0u) * 32u + r, 32u, a0, b0, c0, d0);
                    transpose_store_4x4_u32(dst_u32 + (kp +  4u) * 32u + r, 32u, a1, b1, c1, d1);
                    transpose_store_4x4_u32(dst_u32 + (kp +  8u) * 32u + r, 32u, a2, b2, c2, d2);
                    transpose_store_4x4_u32(dst_u32 + (kp + 12u) * 32u + r, 32u, a3, b3, c3, d3);
                }
            }
        }
    }
}

static void unpack_w13_c4_strip_32_neon(
    const uint32_t* w13_c4_tiles,
    uint32_t c4_base_w13,
    uint32_t e, uint32_t nt, uint32_t is_w3,
    uint16_t* b_strip_bf16) noexcept
{
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00,0x3F,0x3F,0x3F,0x40,0x40,0x40,0x40, 0x80,0xBF,0xBF,0xBF,0xC0,0xC0,0xC0,0xC0
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0, 0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0
    };
    const uint8x16_t tbl_hi    = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo    = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f   = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);

    const uint32_t* base_e = w13_c4_tiles + (size_t(e) * kSplitEW13Nt + nt) * kC4W13Kt * kC4TileU32s;
    for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
        const uint32_t* tp = base_e + size_t(kt) * kC4TileU32s;
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(tp + (is_w3 ? 544u : 32u));
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(b_strip_bf16 + size_t(kt) * 4096u);
        for (uint32_t r = 0u; r < 32u; r += 4u) {
            const uint32_t w01 = tp[is_w3 * 16u + (r >> 1u)];
            const uint32_t w23 = tp[is_w3 * 16u + (r >> 1u) + 1u];
            const uint32_t sn0 = w01 & 0xFFFFu;
            const uint32_t sn1 = (w01 >> 16u) & 0xFFFFu;
            const uint32_t sn2 = w23 & 0xFFFFu;
            const uint32_t sn3 = (w23 >> 16u) & 0xFFFFu;
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint8_t s0 = static_cast<uint8_t>(c4_base_w13 + ((sn0 >> (4u * g)) & 0xFu));
                const uint8_t s1 = static_cast<uint8_t>(c4_base_w13 + ((sn1 >> (4u * g)) & 0xFu));
                const uint8_t s2 = static_cast<uint8_t>(c4_base_w13 + ((sn2 >> (4u * g)) & 0xFu));
                const uint8_t s3 = static_cast<uint8_t>(c4_base_w13 + ((sn3 >> (4u * g)) & 0xFu));
                const uint8_t* gp = w_src + (g * 32u + r) * 16u;
                uint32x4_t a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3;
                unpack_row_group32_to_u32x4(gp +  0u, s0, tbl_hi, tbl_lo, mask_0f, mask_7fff, a0, a1, a2, a3);
                unpack_row_group32_to_u32x4(gp + 16u, s1, tbl_hi, tbl_lo, mask_0f, mask_7fff, b0, b1, b2, b3);
                unpack_row_group32_to_u32x4(gp + 32u, s2, tbl_hi, tbl_lo, mask_0f, mask_7fff, c0, c1, c2, c3);
                unpack_row_group32_to_u32x4(gp + 48u, s3, tbl_hi, tbl_lo, mask_0f, mask_7fff, d0, d1, d2, d3);
                const uint32_t kp = g * 16u;
                transpose_store_4x4_u32(dst_u32 + (kp +  0u) * 32u + r, 32u, a0, b0, c0, d0);
                transpose_store_4x4_u32(dst_u32 + (kp +  4u) * 32u + r, 32u, a1, b1, c1, d1);
                transpose_store_4x4_u32(dst_u32 + (kp +  8u) * 32u + r, 32u, a2, b2, c2, d2);
                transpose_store_4x4_u32(dst_u32 + (kp + 12u) * 32u + r, 32u, a3, b3, c3, d3);
            }
        }
    }
}

static void unpack_w2_b2_strip_32_neon(
    const uint32_t* w2_b2_tiles,
    const uint8_t*  w2_csr_blob,
    uint32_t e, uint32_t nt32,
    uint8_t* sc_scratch_32x72,
    uint16_t* b_strip_bf16) noexcept
{
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00,0x3F,0x3F,0x3F,0x40,0x40,0x40,0x40, 0x80,0xBF,0xBF,0xBF,0xC0,0xC0,0xC0,0xC0
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0, 0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0
    };
    const uint8x16_t tbl_hi    = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo    = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f   = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);

    const uint32_t nt64  = nt32 >> 1u;
    const uint32_t r_off = (nt32 & 1u) * 32u;
    const uint32_t* base_e = w2_b2_tiles + (size_t(e) * kSplitEW2Nt64 + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
    const uint32_t nt_id = e * kSplitEW2Nt64 + nt64;
    const bool has_esc = b2_14s2_nt_has_escape(w2_csr_blob, nt_id);

    if (has_esc) {
        for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
            const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t r64 = r_off + r;
                const uint32_t s16 = (sp[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                uint8_t* dst = sc_scratch_32x72 + r * 72u + sup * 8u;
                for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
                    dst[g8] = static_cast<uint8_t>(kP3B2ScaleBase + ((s16 >> (2u * g8)) & 3u));
                }
            }
        }
        b2_14s2_patch_strip_scales(w2_csr_blob, e, e * kSplitEDim + nt32 * 32u, 32u, 72u, sc_scratch_32x72);
    }

    for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
        const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t kt = sup * 2u + sub;
            const uint8_t* w_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(b_strip_bf16 + size_t(kt) * 4096u);
            for (uint32_t r = 0u; r < 32u; r += 4u) {
                const uint32_t r64 = r_off + r;
                uint8_t s0[4], s1[4], s2[4], s3[4];
                if (has_esc) {
                    std::memcpy(s0, sc_scratch_32x72 + (r + 0u) * 72u + kt * 4u, 4u);
                    std::memcpy(s1, sc_scratch_32x72 + (r + 1u) * 72u + kt * 4u, 4u);
                    std::memcpy(s2, sc_scratch_32x72 + (r + 2u) * 72u + kt * 4u, 4u);
                    std::memcpy(s3, sc_scratch_32x72 + (r + 3u) * 72u + kt * 4u, 4u);
                } else {
                    const uint32_t w01 = sp[r64 >> 1u];
                    const uint32_t w23 = sp[(r64 >> 1u) + 1u];
                    const uint32_t b0  = (w01 >> (sub * 8u)) & 0xFFu;
                    const uint32_t b1  = (w01 >> (16u + sub * 8u)) & 0xFFu;
                    const uint32_t b2  = (w23 >> (sub * 8u)) & 0xFFu;
                    const uint32_t b3  = (w23 >> (16u + sub * 8u)) & 0xFFu;
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        s0[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b0 >> (2u * g)) & 3u));
                        s1[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b1 >> (2u * g)) & 3u));
                        s2[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b2 >> (2u * g)) & 3u));
                        s3[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b3 >> (2u * g)) & 3u));
                    }
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint8_t* gp = w_src + (g * 64u + r64) * 16u;
                    uint32x4_t a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3;
                    unpack_row_group32_to_u32x4(gp +  0u, s0[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, a0, a1, a2, a3);
                    unpack_row_group32_to_u32x4(gp + 16u, s1[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, b0, b1, b2, b3);
                    unpack_row_group32_to_u32x4(gp + 32u, s2[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, c0, c1, c2, c3);
                    unpack_row_group32_to_u32x4(gp + 48u, s3[g], tbl_hi, tbl_lo, mask_0f, mask_7fff, d0, d1, d2, d3);
                    const uint32_t kp = g * 16u;
                    transpose_store_4x4_u32(dst_u32 + (kp +  0u) * 32u + r, 32u, a0, b0, c0, d0);
                    transpose_store_4x4_u32(dst_u32 + (kp +  4u) * 32u + r, 32u, a1, b1, c1, d1);
                    transpose_store_4x4_u32(dst_u32 + (kp +  8u) * 32u + r, 32u, a2, b2, c2, d2);
                    transpose_store_4x4_u32(dst_u32 + (kp + 12u) * 32u + r, 32u, a3, b3, c3, d3);
                }
            }
        }
    }
}

static void unpack_w2_c4_strip_32_neon(
    const uint32_t* w2_c4_tiles,
    uint32_t c4_base_w2,
    uint32_t e, uint32_t nt32,
    uint16_t* b_strip_bf16) noexcept
{
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00,0x3F,0x3F,0x3F,0x40,0x40,0x40,0x40, 0x80,0xBF,0xBF,0xBF,0xC0,0xC0,0xC0,0xC0
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0, 0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0
    };
    const uint8x16_t tbl_hi    = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo    = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f   = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);

    const uint32_t nt64  = nt32 >> 1u;
    const uint32_t r_off = (nt32 & 1u) * 32u;
    const uint32_t* base_e = w2_c4_tiles + (size_t(e) * kSplitEW2Nt64 + nt64) * kC4W2_64Kt * kC4TileU32s;
    for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
        const uint32_t* tp = base_e + size_t(kt) * kC4TileU32s;
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(tp + 32u);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(b_strip_bf16 + size_t(kt) * 4096u);
        for (uint32_t r = 0u; r < 32u; r += 4u) {
            const uint32_t r64 = r_off + r;
            const uint32_t w01 = tp[r64 >> 1u];
            const uint32_t w23 = tp[(r64 >> 1u) + 1u];
            const uint32_t sn0 = w01 & 0xFFFFu;
            const uint32_t sn1 = (w01 >> 16u) & 0xFFFFu;
            const uint32_t sn2 = w23 & 0xFFFFu;
            const uint32_t sn3 = (w23 >> 16u) & 0xFFFFu;
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint8_t s0 = static_cast<uint8_t>(c4_base_w2 + ((sn0 >> (4u * g)) & 0xFu));
                const uint8_t s1 = static_cast<uint8_t>(c4_base_w2 + ((sn1 >> (4u * g)) & 0xFu));
                const uint8_t s2 = static_cast<uint8_t>(c4_base_w2 + ((sn2 >> (4u * g)) & 0xFu));
                const uint8_t s3 = static_cast<uint8_t>(c4_base_w2 + ((sn3 >> (4u * g)) & 0xFu));
                const uint8_t* gp = w_src + (g * 64u + r64) * 16u;
                uint32x4_t a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3;
                unpack_row_group32_to_u32x4(gp +  0u, s0, tbl_hi, tbl_lo, mask_0f, mask_7fff, a0, a1, a2, a3);
                unpack_row_group32_to_u32x4(gp + 16u, s1, tbl_hi, tbl_lo, mask_0f, mask_7fff, b0, b1, b2, b3);
                unpack_row_group32_to_u32x4(gp + 32u, s2, tbl_hi, tbl_lo, mask_0f, mask_7fff, c0, c1, c2, c3);
                unpack_row_group32_to_u32x4(gp + 48u, s3, tbl_hi, tbl_lo, mask_0f, mask_7fff, d0, d1, d2, d3);
                const uint32_t kp = g * 16u;
                transpose_store_4x4_u32(dst_u32 + (kp +  0u) * 32u + r, 32u, a0, b0, c0, d0);
                transpose_store_4x4_u32(dst_u32 + (kp +  4u) * 32u + r, 32u, a1, b1, c1, d1);
                transpose_store_4x4_u32(dst_u32 + (kp +  8u) * 32u + r, 32u, a2, b2, c2, d2);
                transpose_store_4x4_u32(dst_u32 + (kp + 12u) * 32u + r, 32u, a3, b3, c3, d3);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4x-Unrolled Apple Clang 21-Safe SME2p1 BFMOPA Kernel (NO -march=armv9.2-a!)
// ---------------------------------------------------------------------------
static inline void sme2_bfmopa_32x32_fullk_4x(
    const uint16_t* a_pack,
    const uint16_t* b_strip,
    float*          c_out,
    int64_t         ldc,
    int64_t         k_pairs,
    int64_t         m_tiles) noexcept
{
    if (m_tiles <= 0 || k_pairs <= 0) return;
    c_out[0] = 0.0f; // Overwritten by st1w below; declares output mutation explicitly to analyzers.
    const int64_t stride_bytes = ldc * static_cast<int64_t>(sizeof(float));
    const int64_t a_tile_bytes = k_pairs * 128LL;
    const int64_t kp_quads     = k_pairs >> 2;
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.h\n"
        "ptrue p1.s\n"
        "mov x15, %[mt]\n"
        "mov x16, %[a_base]\n"
        "mov x17, %[c_base]\n"
        "0:\n"
        "zero {za}\n"
        "mov x9, x16\n"
        "add x10, x16, #64\n"
        "mov x11, %[b_base]\n"
        "add x12, %[b_base], #64\n"
        "mov x13, %[kpq]\n"
        "1:\n"
        "ld1h {z0.h}, p0/z, [x9]\n"
        "ld1h {z1.h}, p0/z, [x10]\n"
        "ld1h {z2.h}, p0/z, [x11]\n"
        "ld1h {z3.h}, p0/z, [x12]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z3.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z2.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
        "ld1h {z4.h}, p0/z, [x9, #2, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x10, #2, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #2, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x12, #2, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z4.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z5.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
        "ld1h {z0.h}, p0/z, [x9, #4, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x10, #4, mul vl]\n"
        "ld1h {z2.h}, p0/z, [x11, #4, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x12, #4, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z3.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z2.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
        "ld1h {z4.h}, p0/z, [x9, #6, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x10, #6, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #6, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x12, #6, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z4.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z5.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
        "add x9, x9, #512\n"
        "add x10, x10, #512\n"
        "add x11, x11, #512\n"
        "add x12, x12, #512\n"
        "subs x13, x13, #1\n"
        "b.ne 1b\n"
        "mov w12, #0\n"
        "mov x13, x17\n"
        "add x14, x17, #64\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p1, [x13]\n"
        "st1w {za1h.s[w12, 0]}, p1, [x14]\n"
        "add x13, x13, %[sbytes]\n"
        "add x14, x14, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "mov w12, #0\n"
        "4:\n"
        "st1w {za2h.s[w12, 0]}, p1, [x13]\n"
        "st1w {za3h.s[w12, 0]}, p1, [x14]\n"
        "add x13, x13, %[sbytes]\n"
        "add x14, x14, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 4b\n"
        "add x16, x16, %[atbytes]\n"
        "add x17, x17, %[sbytes], lsl #5\n"
        "subs x15, x15, #1\n"
        "b.ne 0b\n"
        "smstop\n"
        : [c_mem] "=m"(*c_out)
        : [a_base] "r"(a_pack), [b_base] "r"(b_strip), [c_base] "r"(c_out),
          [sbytes] "r"(stride_bytes), [kpq] "r"(kp_quads), [mt] "r"(m_tiles),
          [atbytes] "r"(a_tile_bytes)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

static inline float32x4_t neon_exp_f32(float32x4_t x) noexcept {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.42860676533018705e-6f);
    const float32x4_t n = vrndnq_f32(vmulq_f32(x, log2e));
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}

static inline float32x4_t neon_bf16_round_f32(float32x4_t x) noexcept {
    const uint32x4_t u   = vreinterpretq_u32_f32(x);
    const uint32x4_t rnd = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
    return vreinterpretq_f32_u32(vandq_u32(vaddq_u32(u, rnd), vdupq_n_u32(0xFFFF0000u)));
}

static inline void fused_swiglu_pack_h_32cols_neon(
    const float* __restrict g_buf,
    const float* __restrict u_buf,
    const float* __restrict rw,
    uint16_t* __restrict h_pack,
    uint32_t nt_w1,
    uint32_t M_e,
    float    swiglu_limit) noexcept
{
    const float32x4_t v_lim  = vdupq_n_f32(swiglu_limit);
    const float32x4_t v_nlim = vdupq_n_f32(-swiglu_limit);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const uint32_t kp_base   = nt_w1 * 16u;
    const uint32_t i_pairs   = kSplitEInter / 2u;
    for (uint32_t m = 0u; m < M_e; ++m) {
        const uint32_t mt = m >> 5u;
        const uint32_t rm = m & 31u;
        const float32x4_t v_rw = vdupq_n_f32(rw[m]);
        const float* gp = g_buf + m * 32u;
        const float* up = u_buf + m * 32u;
        uint16_t* dst_mt = h_pack + size_t(mt) * i_pairs * 64u;
        for (uint32_t c = 0u; c < 32u; c += 4u) {
            const float32x4_t g = vminq_f32(neon_bf16_round_f32(vld1q_f32(gp + c)), v_lim);
            const float32x4_t u = vmaxq_f32(vminq_f32(neon_bf16_round_f32(vld1q_f32(up + c)), v_lim), v_nlim);
            const float32x4_t h = neon_bf16_round_f32(
                vmulq_f32(vmulq_f32(vdivq_f32(g, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(g)))), u), v_rw));
            uint32_t b4[4];
            vst1q_u32(b4, vshrq_n_u32(vreinterpretq_u32_f32(h), 16));
            uint16_t* p0 = dst_mt + size_t(kp_base + (c >> 1u)) * 64u + rm * 2u;
            uint16_t* p1 = dst_mt + size_t(kp_base + (c >> 1u) + 1u) * 64u + rm * 2u;
            p0[0] = static_cast<uint16_t>(b4[0]); p0[1] = static_cast<uint16_t>(b4[1]);
            p1[0] = static_cast<uint16_t>(b4[2]); p1[1] = static_cast<uint16_t>(b4[3]);
        }
    }
}
#else
// Portable C++20 fallback for non-ARM64 hosts (e.g. Linux amd64 CI unit_and_compile).
static inline void unpack_row_group32_scalar_to_strip(
    const uint8_t* __restrict nib16,
    uint8_t sc,
    uint16_t* __restrict dst_kt_bf16,
    uint32_t kp_base,
    uint32_t r) noexcept
{
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t b = nib16[i];
        const uint32_t kp = kp_base + i;
        dst_kt_bf16[(size_t(kp) * 32u + r) * 2u + 0u] = scalar_e2m1_ue8m0_to_bf16(b & 0xFu, sc);
        dst_kt_bf16[(size_t(kp) * 32u + r) * 2u + 1u] = scalar_e2m1_ue8m0_to_bf16(b >> 4u, sc);
    }
}

static void unpack_w13_b2_strip_32_neon(
    const uint32_t* w13_b2_tiles,
    const uint8_t*  w13_csr_blob,
    uint32_t e, uint32_t nt, uint32_t is_w3,
    uint8_t* sc_scratch_32x160,
    uint16_t* b_strip_bf16) noexcept
{
    const uint32_t* base_e = w13_b2_tiles + (size_t(e) * kSplitEW13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
    const uint32_t nt_id = e * kSplitEW13Nt + nt;
    const bool has_esc = b2_14s2_nt_has_escape(w13_csr_blob, nt_id);

    if (has_esc) {
        for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
            const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t s16 = (sp[is_w3 * 16u + (r >> 1u)] >> ((r & 1u) * 16u)) & 0xFFFFu;
                uint8_t* dst = sc_scratch_32x160 + r * 160u + sup * 8u;
                for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
                    dst[g8] = static_cast<uint8_t>(kP3B2ScaleBase + ((s16 >> (2u * g8)) & 3u));
                }
            }
        }
        b2_14s2_patch_strip_scales(w13_csr_blob, e, (e * 2u + is_w3) * kSplitEInter + nt * 32u, 32u, 160u, sc_scratch_32x160);
    }

    for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
        const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t kt = sup * 2u + sub;
            const uint8_t* w_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u + (is_w3 ? 512u : 0u));
            uint16_t* dst_kt = b_strip_bf16 + size_t(kt) * 4096u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                uint8_t sc4[4];
                if (has_esc) {
                    std::memcpy(sc4, sc_scratch_32x160 + r * 160u + kt * 4u, 4u);
                } else {
                    const uint32_t w = sp[is_w3 * 16u + (r >> 1u)];
                    const uint32_t b = (w >> ((r & 1u) * 16u + sub * 8u)) & 0xFFu;
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        sc4[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b >> (2u * g)) & 3u));
                    }
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    unpack_row_group32_scalar_to_strip(w_src + (g * 32u + r) * 16u, sc4[g], dst_kt, g * 16u, r);
                }
            }
        }
    }
}

static void unpack_w13_c4_strip_32_neon(
    const uint32_t* w13_c4_tiles,
    uint32_t c4_base_w13,
    uint32_t e, uint32_t nt, uint32_t is_w3,
    uint16_t* b_strip_bf16) noexcept
{
    const uint32_t* base_e = w13_c4_tiles + (size_t(e) * kSplitEW13Nt + nt) * kC4W13Kt * kC4TileU32s;
    for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
        const uint32_t* tp = base_e + size_t(kt) * kC4TileU32s;
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(tp + (is_w3 ? 544u : 32u));
        uint16_t* dst_kt = b_strip_bf16 + size_t(kt) * 4096u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t sn = (tp[is_w3 * 16u + (r >> 1u)] >> ((r & 1u) * 16u)) & 0xFFFFu;
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint8_t sc = static_cast<uint8_t>(c4_base_w13 + ((sn >> (4u * g)) & 0xFu));
                unpack_row_group32_scalar_to_strip(w_src + (g * 32u + r) * 16u, sc, dst_kt, g * 16u, r);
            }
        }
    }
}

static void unpack_w2_b2_strip_32_neon(
    const uint32_t* w2_b2_tiles,
    const uint8_t*  w2_csr_blob,
    uint32_t e, uint32_t nt32,
    uint8_t* sc_scratch_32x72,
    uint16_t* b_strip_bf16) noexcept
{
    const uint32_t nt64  = nt32 >> 1u;
    const uint32_t r_off = (nt32 & 1u) * 32u;
    const uint32_t* base_e = w2_b2_tiles + (size_t(e) * kSplitEW2Nt64 + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
    const uint32_t nt_id = e * kSplitEW2Nt64 + nt64;
    const bool has_esc = b2_14s2_nt_has_escape(w2_csr_blob, nt_id);

    if (has_esc) {
        for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
            const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t r64 = r_off + r;
                const uint32_t s16 = (sp[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                uint8_t* dst = sc_scratch_32x72 + r * 72u + sup * 8u;
                for (uint32_t g8 = 0u; g8 < 8u; ++g8) {
                    dst[g8] = static_cast<uint8_t>(kP3B2ScaleBase + ((s16 >> (2u * g8)) & 3u));
                }
            }
        }
        b2_14s2_patch_strip_scales(w2_csr_blob, e, e * kSplitEDim + nt32 * 32u, 32u, 72u, sc_scratch_32x72);
    }

    for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
        const uint32_t* sp = base_e + size_t(sup) * kP3B2TileU32s;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t kt = sup * 2u + sub;
            const uint8_t* w_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);
            uint16_t* dst_kt = b_strip_bf16 + size_t(kt) * 4096u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t r64 = r_off + r;
                uint8_t sc4[4];
                if (has_esc) {
                    std::memcpy(sc4, sc_scratch_32x72 + r * 72u + kt * 4u, 4u);
                } else {
                    const uint32_t w = sp[r64 >> 1u];
                    const uint32_t b = (w >> ((r64 & 1u) * 16u + sub * 8u)) & 0xFFu;
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        sc4[g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b >> (2u * g)) & 3u));
                    }
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    unpack_row_group32_scalar_to_strip(w_src + (g * 64u + r64) * 16u, sc4[g], dst_kt, g * 16u, r);
                }
            }
        }
    }
}

static void unpack_w2_c4_strip_32_neon(
    const uint32_t* w2_c4_tiles,
    uint32_t c4_base_w2,
    uint32_t e, uint32_t nt32,
    uint16_t* b_strip_bf16) noexcept
{
    const uint32_t nt64  = nt32 >> 1u;
    const uint32_t r_off = (nt32 & 1u) * 32u;
    const uint32_t* base_e = w2_c4_tiles + (size_t(e) * kSplitEW2Nt64 + nt64) * kC4W2_64Kt * kC4TileU32s;
    for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
        const uint32_t* tp = base_e + size_t(kt) * kC4TileU32s;
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(tp + 32u);
        uint16_t* dst_kt = b_strip_bf16 + size_t(kt) * 4096u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t r64 = r_off + r;
            const uint32_t sn = (tp[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint8_t sc = static_cast<uint8_t>(c4_base_w2 + ((sn >> (4u * g)) & 0xFu));
                unpack_row_group32_scalar_to_strip(w_src + (g * 64u + r64) * 16u, sc, dst_kt, g * 16u, r);
            }
        }
    }
}

static inline void sme2_bfmopa_32x32_fullk_4x(
    const uint16_t* a_pack,
    const uint16_t* b_strip,
    float*          c_out,
    int64_t         ldc,
    int64_t         k_pairs,
    int64_t         m_tiles) noexcept
{
    if (m_tiles <= 0 || k_pairs <= 0) return;
    for (int64_t mt = 0; mt < m_tiles; ++mt) {
        const uint16_t* a_tile = a_pack + mt * k_pairs * 64;
        float* c_tile = c_out + mt * 32 * ldc;
        for (int64_t r = 0; r < 32; ++r) {
            for (int64_t n = 0; n < 32; ++n) {
                c_tile[r * ldc + n] = 0.0f;
            }
        }
        for (int64_t kp = 0; kp < k_pairs; ++kp) {
            const uint16_t* ap = a_tile + kp * 64;
            const uint16_t* bp = b_strip + kp * 64;
            for (int64_t r = 0; r < 32; ++r) {
                const float a0 = bf16_to_f32(ap[r * 2 + 0]);
                const float a1 = bf16_to_f32(ap[r * 2 + 1]);
                float* cr = c_tile + r * ldc;
                for (int64_t n = 0; n < 32; ++n) {
                    const float b0 = bf16_to_f32(bp[n * 2 + 0]);
                    const float b1 = bf16_to_f32(bp[n * 2 + 1]);
                    cr[n] += a0 * b0 + a1 * b1;
                }
            }
        }
    }
}

static inline void fused_swiglu_pack_h_32cols_neon(
    const float* __restrict g_buf,
    const float* __restrict u_buf,
    const float* __restrict rw,
    uint16_t* __restrict h_pack,
    uint32_t nt_w1,
    uint32_t M_e,
    float    swiglu_limit) noexcept
{
    const uint32_t kp_base = nt_w1 * 16u;
    const uint32_t i_pairs = kSplitEInter / 2u;
    for (uint32_t m = 0u; m < M_e; ++m) {
        const uint32_t mt = m >> 5u;
        const uint32_t rm = m & 31u;
        const float v_rw = rw[m];
        const float* gp = g_buf + m * 32u;
        const float* up = u_buf + m * 32u;
        uint16_t* dst_mt = h_pack + size_t(mt) * i_pairs * 64u;
        for (uint32_t c = 0u; c < 32u; c += 2u) {
            const float g0 = std::min(bf16_to_f32(f32_to_bf16_rne(gp[c + 0u])), swiglu_limit);
            const float u0 = std::max(-swiglu_limit, std::min(bf16_to_f32(f32_to_bf16_rne(up[c + 0u])), swiglu_limit));
            const float h0 = (g0 / (1.0f + std::exp(-g0))) * u0 * v_rw;
            const float g1 = std::min(bf16_to_f32(f32_to_bf16_rne(gp[c + 1u])), swiglu_limit);
            const float u1 = std::max(-swiglu_limit, std::min(bf16_to_f32(f32_to_bf16_rne(up[c + 1u])), swiglu_limit));
            const float h1 = (g1 / (1.0f + std::exp(-g1))) * u1 * v_rw;
            uint16_t* p = dst_mt + size_t(kp_base + (c >> 1u)) * 64u + rm * 2u;
            p[0] = f32_to_bf16_rne(h0);
            p[1] = f32_to_bf16_rne(h1);
        }
    }
}
#endif

static void pack_expert_rows_to_apack(
    const uint16_t* X_all,
    const uint32_t* tok_ids,
    uint32_t M_e,
    uint16_t* A_pack) noexcept
{
    const uint32_t m_pad   = ((M_e + 31u) / 32u) * 32u;
    const uint32_t m_tiles = m_pad / 32u;
    const uint32_t k_pairs = kSplitEDim / 2u;
    for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
        uint16_t* dst_t = A_pack + size_t(mt) * k_pairs * 64u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t row = mt * 32u + r;
            if (row < M_e) {
                const uint16_t* src = X_all + size_t(tok_ids[row]) * kSplitEDim;
                for (uint32_t kp = 0u; kp < k_pairs; ++kp) {
                    dst_t[size_t(kp) * 64u + r * 2u + 0u] = src[kp * 2u + 0u];
                    dst_t[size_t(kp) * 64u + r * 2u + 1u] = src[kp * 2u + 1u];
                }
            } else {
                for (uint32_t kp = 0u; kp < k_pairs; ++kp) {
                    dst_t[size_t(kp) * 64u + r * 2u + 0u] = 0u;
                    dst_t[size_t(kp) * 64u + r * 2u + 1u] = 0u;
                }
            }
        }
    }
}

struct WorkerScratch {
    uint16_t* b_strip = nullptr;
    float*    g_buf   = nullptr;
    float*    u_buf   = nullptr;
    uint8_t*  sc_tmp  = nullptr;
    uint32_t  cap_me  = 0u;

    WorkerScratch() = default;
    WorkerScratch(const WorkerScratch&) = delete;
    WorkerScratch& operator=(const WorkerScratch&) = delete;
    WorkerScratch(WorkerScratch&& o) noexcept
        : b_strip(o.b_strip), g_buf(o.g_buf), u_buf(o.u_buf), sc_tmp(o.sc_tmp), cap_me(o.cap_me) {
        o.b_strip = nullptr;
        o.g_buf = nullptr;
        o.u_buf = nullptr;
        o.sc_tmp = nullptr;
        o.cap_me = 0u;
    }
    WorkerScratch& operator=(WorkerScratch&& o) noexcept {
        if (this != &o) {
            std::free(b_strip);
            std::free(g_buf);
            std::free(u_buf);
            std::free(sc_tmp);
            b_strip = o.b_strip;
            g_buf = o.g_buf;
            u_buf = o.u_buf;
            sc_tmp = o.sc_tmp;
            cap_me = o.cap_me;
            o.b_strip = nullptr;
            o.g_buf = nullptr;
            o.u_buf = nullptr;
            o.sc_tmp = nullptr;
            o.cap_me = 0u;
        }
        return *this;
    }

    void ensure(uint32_t max_me_pad) {
        if (!b_strip) b_strip = alloc_aligned<uint16_t>((kSplitEDim / 2u) * 64u);
        if (!sc_tmp)  sc_tmp  = alloc_aligned<uint8_t>(32u * 160u);
        if (max_me_pad > cap_me) {
            std::free(g_buf);
            std::free(u_buf);
            cap_me = std::max<uint32_t>(max_me_pad, 256u);
            g_buf  = alloc_aligned<float>(size_t(cap_me) * 32u);
            u_buf  = alloc_aligned<float>(size_t(cap_me) * 32u);
        }
    }

    ~WorkerScratch() {
        std::free(b_strip);
        std::free(g_buf);
        std::free(u_buf);
        std::free(sc_tmp);
    }
};

struct CpuExpertJob {
    uint32_t expert_id = 0u;
    uint32_t M_e       = 0u;
    uint32_t m_tiles   = 0u;
    std::vector<uint32_t> tok_ids;
    std::vector<float>    rw;
    uint16_t* a_pack = nullptr;
    uint16_t* h_pack = nullptr;
    float*    y_out  = nullptr;
    uint32_t  cap_m_tiles = 0u;

    void ensure_tiles(uint32_t need_mt) {
        if (need_mt <= cap_m_tiles && a_pack && h_pack && y_out) return;
        std::free(a_pack);
        std::free(h_pack);
        std::free(y_out);
        cap_m_tiles = need_mt;
        a_pack = alloc_aligned<uint16_t>(size_t(cap_m_tiles) * (kSplitEDim / 2u) * 64u);
        h_pack = alloc_aligned<uint16_t>(size_t(cap_m_tiles) * (kSplitEInter / 2u) * 64u);
        y_out  = alloc_aligned<float>(size_t(cap_m_tiles) * 32u * kSplitEDim);
    }

    CpuExpertJob() = default;
    CpuExpertJob(const CpuExpertJob&) = delete;
    CpuExpertJob& operator=(const CpuExpertJob&) = delete;
    CpuExpertJob(CpuExpertJob&& other) noexcept
        : expert_id(other.expert_id),
          M_e(other.M_e),
          m_tiles(other.m_tiles),
          tok_ids(std::move(other.tok_ids)),
          rw(std::move(other.rw)),
          a_pack(other.a_pack),
          h_pack(other.h_pack),
          y_out(other.y_out),
          cap_m_tiles(other.cap_m_tiles) {
        other.a_pack = nullptr;
        other.h_pack = nullptr;
        other.y_out = nullptr;
        other.cap_m_tiles = 0u;
    }
    CpuExpertJob& operator=(CpuExpertJob&& other) noexcept {
        if (this != &other) {
            std::free(a_pack);
            std::free(h_pack);
            std::free(y_out);
            expert_id = other.expert_id;
            M_e = other.M_e;
            m_tiles = other.m_tiles;
            tok_ids = std::move(other.tok_ids);
            rw = std::move(other.rw);
            a_pack = other.a_pack;
            h_pack = other.h_pack;
            y_out = other.y_out;
            cap_m_tiles = other.cap_m_tiles;
            other.a_pack = nullptr;
            other.h_pack = nullptr;
            other.y_out = nullptr;
            other.cap_m_tiles = 0u;
        }
        return *this;
    }

    ~CpuExpertJob() {
        std::free(a_pack);
        std::free(h_pack);
        std::free(y_out);
    }
};

struct TokContrib {
    uint32_t tok   = 0u;
    uint32_t count = 0u;
    uint16_t job_idx[kTopK]{};
    uint16_t local_row[kTopK]{};
};

SplitEPartitionPlan select_splite_experts_nomask(
    const uint32_t*       topk_ids_in,
    uint32_t              M,
    uint32_t              topk,
    uint32_t              num_experts,
    const MoeSplitEConfig& cfg,
    std::vector<uint8_t>* is_cpu_out)
{
    SplitEPartitionPlan plan{};
    if (is_cpu_out) {
        is_cpu_out->clear();
    }
    const size_t M_slots = size_t(M) * size_t(topk);
    const uint32_t want_e = (cfg.e_cpu > 0u) ? cfg.e_cpu : resolve_default_e_cpu(M);
    if (!cfg.enabled || want_e == 0u || M < cfg.min_m || num_experts == 0u || !topk_ids_in) {
        return plan;
    }

    std::vector<uint32_t> counts(num_experts, 0u);
    for (size_t i = 0u; i < M_slots; ++i) {
        const uint32_t e = topk_ids_in[i];
        if (e < num_experts) counts[e] += 1u;
    }

    std::vector<uint32_t> cands(num_experts);
    std::iota(cands.begin(), cands.end(), 0u);
    std::erase_if(cands, [&](uint32_t e) {
        return counts[e] < cfg.min_me || counts[e] > cfg.max_me || counts[e] == 0u;
    });
    if (cands.empty()) return plan;

    if (cfg.selection_policy == SplitESelectionPolicy::kHeaviest) {
        std::stable_sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
            return counts[a] > counts[b];
        });
    } else if (cfg.selection_policy == SplitESelectionPolicy::kLowestNonEmpty) {
        std::stable_sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
            return counts[a] < counts[b];
        });
    } else {
        std::stable_sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t da = (counts[a] > cfg.target_me) ? (counts[a] - cfg.target_me) : (cfg.target_me - counts[a]);
            const uint32_t db = (counts[b] > cfg.target_me) ? (counts[b] - cfg.target_me) : (cfg.target_me - counts[b]);
            if (da != db) return da < db;
            return counts[a] > counts[b];
        });
    }

    const uint32_t pick_n = std::min<uint32_t>(want_e, static_cast<uint32_t>(cands.size()));
    plan.cpu_experts.assign(cands.begin(), cands.begin() + pick_n);
    std::vector<uint8_t> is_cpu(num_experts, 0u);
    for (uint32_t e : plan.cpu_experts) {
        is_cpu[e] = 1u;
        plan.cpu_tokens += counts[e];
        plan.max_me_cpu = std::max(plan.max_me_cpu, counts[e]);
    }
    plan.avg_me_cpu = (pick_n > 0u) ? (double(plan.cpu_tokens) / double(pick_n)) : 0.0;
    if (is_cpu_out) {
        *is_cpu_out = std::move(is_cpu);
    }
    return plan;
}

} // namespace

SplitEPartitionPlan select_and_mask_splite_experts(
    const uint32_t* topk_ids_in,
    uint32_t*       gpu_topk_ids_out,
    uint32_t        M,
    uint32_t        topk,
    uint32_t        num_experts,
    const MoeSplitEConfig& cfg)
{
    SplitEPartitionPlan plan{};
    const size_t M_slots = size_t(M) * size_t(topk);
    if (!topk_ids_in || (M_slots > 0u && !gpu_topk_ids_out)) {
        return plan;
    }
    if (gpu_topk_ids_out && gpu_topk_ids_out != topk_ids_in && M_slots > 0u) {
        std::memcpy(gpu_topk_ids_out, topk_ids_in, M_slots * sizeof(uint32_t));
    }
    std::vector<uint8_t> is_cpu;
    plan = select_splite_experts_nomask(topk_ids_in, M, topk, num_experts, cfg, &is_cpu);
    if (plan.cpu_experts.empty() || !gpu_topk_ids_out) {
        return plan;
    }
    for (size_t i = 0u; i < M_slots; ++i) {
        const uint32_t e = topk_ids_in[i];
        if (e < num_experts && is_cpu[e] != 0u) {
            gpu_topk_ids_out[i] = 0xFFFFFFFFu;
        }
    }
    return plan;
}

struct MoeSplitEEngine::Impl {
    std::unique_ptr<PinnedWorkerPool> pool;
    std::vector<WorkerScratch>        wscratch;
    std::vector<CpuExpertJob>         jobs;
    std::vector<TokContrib>           contribs;
    uint32_t                          active_jobs = 0u;
    uint32_t                          last_M      = 0u;

    void ensure_pool(uint32_t want_threads, SplitECoreAffinity aff, uint32_t max_me_pad) {
        const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(want_threads, kMaxPoolThreads));
        const qos_class_t qos = affinity_to_qos(aff);
        if (!pool || pool->capacity() < nt || pool->qos() != qos) {
            pool.reset();
            pool = std::make_unique<PinnedWorkerPool>(nt, qos);
        }
        if (wscratch.size() < pool->capacity()) {
            wscratch.resize(pool->capacity());
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            wscratch[t].ensure(max_me_pad);
        }
    }
};

MoeSplitEEngine::MoeSplitEEngine() : impl_(new Impl()) {}
MoeSplitEEngine::~MoeSplitEEngine() { delete impl_; impl_ = nullptr; }

SplitEPartitionPlan MoeSplitEEngine::prepare_layer_partition(
    const uint32_t* topk_ids_in,
    const float*    topk_weights_in,
    uint32_t*       gpu_topk_ids_out,
    uint32_t        M,
    uint32_t        topk,
    uint32_t        num_experts,
    const MoeSplitEConfig& cfg)
{
    impl_->active_jobs = 0u;
    impl_->contribs.clear();
    impl_->last_M = M;

    const size_t M_slots = size_t(M) * size_t(topk);
    if (!topk_ids_in || (M_slots > 0u && (!topk_weights_in || !gpu_topk_ids_out))) {
        return SplitEPartitionPlan{};
    }
    if (gpu_topk_ids_out && gpu_topk_ids_out != topk_ids_in && M_slots > 0u) {
        std::memcpy(gpu_topk_ids_out, topk_ids_in, M_slots * sizeof(uint32_t));
    }

    // Select WITHOUT masking yet so aliased (gpu_topk_ids_out == topk_ids_in) callers
    // still see original expert IDs when building CPU jobs and token contributions.
    std::vector<uint8_t> is_cpu;
    SplitEPartitionPlan plan = select_splite_experts_nomask(
        topk_ids_in, M, topk, num_experts, cfg, &is_cpu);
    if (plan.cpu_experts.empty()) {
        return plan;
    }

    const uint32_t n_jobs = static_cast<uint32_t>(plan.cpu_experts.size());
    if (impl_->jobs.size() < n_jobs) {
        impl_->jobs.resize(n_jobs);
    }

    std::vector<int32_t> exp_to_job(num_experts, -1);
    for (uint32_t j = 0u; j < n_jobs; ++j) {
        exp_to_job[plan.cpu_experts[j]] = static_cast<int32_t>(j);
        auto& jb = impl_->jobs[j];
        jb.expert_id = plan.cpu_experts[j];
        jb.M_e = 0u;
        jb.m_tiles = 0u;
        jb.tok_ids.clear();
        jb.rw.clear();
    }

    std::vector<int32_t> tok_to_contrib(M, -1);
    impl_->contribs.reserve(plan.cpu_tokens);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < topk; ++k) {
            const size_t slot = size_t(m) * size_t(topk) + size_t(k);
            const uint32_t e = topk_ids_in[slot];
            if (e >= num_experts) continue;
            const int32_t ji = exp_to_job[e];
            if (ji < 0) continue;
            auto& jb = impl_->jobs[static_cast<size_t>(ji)];
            const uint16_t local_row = static_cast<uint16_t>(jb.M_e);
            jb.tok_ids.push_back(m);
            jb.rw.push_back(topk_weights_in[slot]);
            jb.M_e += 1u;

            int32_t ci = tok_to_contrib[m];
            if (ci < 0) {
                ci = static_cast<int32_t>(impl_->contribs.size());
                tok_to_contrib[m] = ci;
                TokContrib tc{};
                tc.tok = m;
                tc.count = 0u;
                impl_->contribs.push_back(tc);
            }
            auto& tc = impl_->contribs[static_cast<size_t>(ci)];
            if (tc.count < kTopK) {
                tc.job_idx[tc.count]   = static_cast<uint16_t>(ji);
                tc.local_row[tc.count] = local_row;
                tc.count += 1u;
            }
        }
    }

    // Mask selected CPU slots only AFTER jobs & contributions are built.
    if (gpu_topk_ids_out) {
        for (size_t slot = 0u; slot < M_slots; ++slot) {
            const uint32_t e = topk_ids_in[slot];
            if (e < num_experts && is_cpu[e] != 0u) {
                gpu_topk_ids_out[slot] = 0xFFFFFFFFu;
            }
        }
    }

    uint32_t max_mt = 1u;
    for (uint32_t j = 0u; j < n_jobs; ++j) {
        auto& jb = impl_->jobs[j];
        jb.m_tiles = (jb.M_e + 31u) / 32u;
        if (jb.m_tiles > 0u) {
            jb.ensure_tiles(jb.m_tiles);
            max_mt = std::max(max_mt, jb.m_tiles);
        }
    }
    impl_->active_jobs = n_jobs;
    impl_->ensure_pool(cfg.num_threads, cfg.core_affinity, max_mt * 32u);
    return plan;
}

bool MoeSplitEEngine::execute_prepared_cpu(
    const uint16_t* x_bf16,
    const uint32_t* w13_tiles,
    const uint8_t*  w13_b2_csr,
    const uint32_t* w2_tiles,
    const uint8_t*  w2_b2_csr,
    bool            is_b2,
    uint32_t        c4_base_w13,
    uint32_t        c4_base_w2,
    float           swiglu_limit,
    const MoeSplitEConfig& cfg,
    SplitEExecStats* stats_out,
    std::string*     err_out)
{
    if (impl_->active_jobs == 0u) {
        if (stats_out) *stats_out = SplitEExecStats{};
        return true;
    }
    if (!x_bf16 || !w13_tiles || !w2_tiles) {
        if (err_out) *err_out = "MoeSplitEEngine::execute_prepared_cpu: null input/weight pointer";
        return false;
    }
    // Audit #6: Fail closed on null or non-14S2 CSR header magic when is_b2 == true!
    if (is_b2) {
        if (!w13_b2_csr || !w2_b2_csr) {
            if (err_out) *err_out = "MoeSplitEEngine::execute_prepared_cpu: is_b2=true requires non-null 14S2 CSR blobs";
            return false;
        }
        const auto* h13 = reinterpret_cast<const B2SparseDirHeader*>(w13_b2_csr);
        const auto* h2  = reinterpret_cast<const B2SparseDirHeader*>(w2_b2_csr);
        if (h13->magic != kP3B2SparseDirMagic || h2->magic != kP3B2SparseDirMagic) {
            if (err_out) *err_out = "MoeSplitEEngine::execute_prepared_cpu: non-14S2 CSR magic rejected";
            return false;
        }
    }
    const double t0 = now_ms();
    const uint32_t n_jobs = impl_->active_jobs;
    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(cfg.num_threads, impl_->pool->capacity()));

    impl_->pool->run(nt, [&](uint32_t tid) {
        for (uint32_t j = tid; j < n_jobs; j += nt) {
            auto& jb = impl_->jobs[j];
            if (jb.M_e > 0u) {
                pack_expert_rows_to_apack(x_bf16, jb.tok_ids.data(), jb.M_e, jb.a_pack);
            }
        }
    });

    const uint32_t tot_w13 = n_jobs * kSplitEW13Nt;
    std::atomic<uint32_t> cur13{0u};
    impl_->pool->run(nt, [&](uint32_t tid) {
        auto& ws = impl_->wscratch[tid];
        for (;;) {
            const uint32_t idx = cur13.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= tot_w13) break;
            const uint32_t j = idx / kSplitEW13Nt;
            const uint32_t tile_n = idx - j * kSplitEW13Nt;
            const auto& jb = impl_->jobs[j];
            if (jb.M_e == 0u) continue;
            if (is_b2) {
                unpack_w13_b2_strip_32_neon(w13_tiles, w13_b2_csr, jb.expert_id, tile_n, 0u, ws.sc_tmp, ws.b_strip);
                sme2_bfmopa_32x32_fullk_4x(jb.a_pack, ws.b_strip, ws.g_buf, 32, int64_t(kSplitEDim / 2u), int64_t(jb.m_tiles));
                unpack_w13_b2_strip_32_neon(w13_tiles, w13_b2_csr, jb.expert_id, tile_n, 1u, ws.sc_tmp, ws.b_strip);
                sme2_bfmopa_32x32_fullk_4x(jb.a_pack, ws.b_strip, ws.u_buf, 32, int64_t(kSplitEDim / 2u), int64_t(jb.m_tiles));
            } else {
                unpack_w13_c4_strip_32_neon(w13_tiles, c4_base_w13, jb.expert_id, tile_n, 0u, ws.b_strip);
                sme2_bfmopa_32x32_fullk_4x(jb.a_pack, ws.b_strip, ws.g_buf, 32, int64_t(kSplitEDim / 2u), int64_t(jb.m_tiles));
                unpack_w13_c4_strip_32_neon(w13_tiles, c4_base_w13, jb.expert_id, tile_n, 1u, ws.b_strip);
                sme2_bfmopa_32x32_fullk_4x(jb.a_pack, ws.b_strip, ws.u_buf, 32, int64_t(kSplitEDim / 2u), int64_t(jb.m_tiles));
            }
            fused_swiglu_pack_h_32cols_neon(ws.g_buf, ws.u_buf, jb.rw.data(), jb.h_pack, tile_n, jb.M_e, swiglu_limit);
        }
    });

    const uint32_t tot_w2 = n_jobs * kSplitEW2Nt32;
    std::atomic<uint32_t> cur2{0u};
    impl_->pool->run(nt, [&](uint32_t tid) {
        auto& ws = impl_->wscratch[tid];
        for (;;) {
            const uint32_t idx = cur2.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= tot_w2) break;
            const uint32_t j = idx / kSplitEW2Nt32;
            const uint32_t nt32 = idx - j * kSplitEW2Nt32;
            const auto& jb = impl_->jobs[j];
            if (jb.M_e == 0u) continue;
            if (is_b2) {
                unpack_w2_b2_strip_32_neon(w2_tiles, w2_b2_csr, jb.expert_id, nt32, ws.sc_tmp, ws.b_strip);
            } else {
                unpack_w2_c4_strip_32_neon(w2_tiles, c4_base_w2, jb.expert_id, nt32, ws.b_strip);
            }
            sme2_bfmopa_32x32_fullk_4x(
                jb.h_pack, ws.b_strip, jb.y_out + nt32 * 32u,
                int64_t(kSplitEDim), int64_t(kSplitEInter / 2u), int64_t(jb.m_tiles));
        }
    });

    if (stats_out) {
        uint32_t toks = 0u, max_m = 0u;
        for (uint32_t j = 0u; j < n_jobs; ++j) {
            toks += impl_->jobs[j].M_e;
            max_m = std::max(max_m, impl_->jobs[j].M_e);
        }
        stats_out->experts_run = n_jobs;
        stats_out->tokens_run  = toks;
        stats_out->max_me      = max_m;
        stats_out->compute_ms  = now_ms() - t0;
    }
    return true;
}

bool MoeSplitEEngine::combine_into_output(
    uint16_t*              out_bf16,
    const MoeSplitEConfig& cfg,
    SplitEExecStats*       stats_out,
    std::string*           err_out)
{
    if (impl_->contribs.empty()) {
        if (stats_out) stats_out->combine_ms = 0.0;
        return true;
    }
    if (!out_bf16) {
        if (err_out) *err_out = "MoeSplitEEngine::combine_into_output: null out_bf16";
        return false;
    }
    const double t0 = now_ms();
    const size_t n_active = impl_->contribs.size();
    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(cfg.num_threads, impl_->pool->capacity()));
    impl_->pool->run(nt, [&](uint32_t tid) {
        const size_t i0 = (n_active * tid) / nt;
        const size_t i1 = (n_active * (tid + 1u)) / nt;
        for (size_t i = i0; i < i1; ++i) {
            const auto& tc = impl_->contribs[i];
            uint16_t* dst = out_bf16 + size_t(tc.tok) * kSplitEDim;
#if defined(__aarch64__)
            for (uint32_t c = 0u; c < kSplitEDim; c += 4u) {
                const uint16x4_t d16 = vld1_u16(dst + c);
                const uint32x4_t d32 = vshlq_n_u32(vmovl_u16(d16), 16);
                float32x4_t acc = vreinterpretq_f32_u32(d32);
                for (uint32_t k = 0u; k < tc.count; ++k) {
                    const float* yp = impl_->jobs[tc.job_idx[k]].y_out + size_t(tc.local_row[k]) * kSplitEDim + c;
                    acc = vaddq_f32(acc, neon_bf16_round_f32(vld1q_f32(yp)));
                }
                const float32x4_t out_bf = neon_bf16_round_f32(acc);
                const uint16x4_t  out16  = vmovn_u32(vshrq_n_u32(vreinterpretq_u32_f32(out_bf), 16));
                vst1_u16(dst + c, out16);
            }
#else
            for (uint32_t c = 0u; c < kSplitEDim; ++c) {
                float acc = bf16_to_f32(dst[c]);
                for (uint32_t k = 0u; k < tc.count; ++k) {
                    const float y = impl_->jobs[tc.job_idx[k]].y_out[size_t(tc.local_row[k]) * kSplitEDim + c];
                    acc += bf16_to_f32(f32_to_bf16_rne(y));
                }
                dst[c] = f32_to_bf16_rne(acc);
            }
#endif
        }
    });
    if (stats_out) {
        stats_out->combine_ms = now_ms() - t0;
    }
    return true;
}

// Pure-CPU self-test verifying NEON B2 14S2 unpack + escape patching, SME2p1 BFMOPA + SwiGLU vs FP64 ref,
// parallel BF16 combine, and expert selection policies (0 GPU calls, < 150 ms).
SplitECpuSelfTestResult MoeSplitEEngine::run_cpu_self_test() {
    SplitECpuSelfTestResult r{};

    // 1. Verify NEON unpack_row_group32_to_u32x4 bit-exact vs scalar across all nibbles & scales [2..252] + edge [0,1,253,254]
    uint8_t nib16[16];
    for (uint32_t i = 0u; i < 16u; ++i) nib16[i] = static_cast<uint8_t>((i & 0xFu) | (((15u - i) & 0xFu) << 4u));
    const uint8_t test_scales[] = {0u, 1u, 2u, 118u, 119u, 120u, 121u, 122u, 123u, 127u, 130u, 252u, 253u, 254u};
#if defined(__aarch64__)
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00,0x3F,0x3F,0x3F,0x40,0x40,0x40,0x40, 0x80,0xBF,0xBF,0xBF,0xC0,0xC0,0xC0,0xC0
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0, 0x00,0x00,0x80,0xC0,0x00,0x40,0x80,0xC0
    };
    const uint8x16_t tbl_hi    = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo    = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f   = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);

    for (uint8_t sc : test_scales) {
        uint32x4_t o0, o1, o2, o3;
        unpack_row_group32_to_u32x4(nib16, sc, tbl_hi, tbl_lo, mask_0f, mask_7fff, o0, o1, o2, o3);
        uint16_t got[32];
        vst1q_u32(reinterpret_cast<uint32_t*>(got + 0u),  o0);
        vst1q_u32(reinterpret_cast<uint32_t*>(got + 8u),  o1);
        vst1q_u32(reinterpret_cast<uint32_t*>(got + 16u), o2);
        vst1q_u32(reinterpret_cast<uint32_t*>(got + 24u), o3);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint16_t e_lo = scalar_e2m1_ue8m0_to_bf16(nib16[i] & 0xFu, sc);
            const uint16_t e_hi = scalar_e2m1_ue8m0_to_bf16(nib16[i] >> 4u, sc);
            if (got[2u * i + 0u] != e_lo) r.neon_unpack_mismatches += 1u;
            if (got[2u * i + 1u] != e_hi) r.neon_unpack_mismatches += 1u;
        }
    }
#else
    for (uint8_t sc : test_scales) {
        std::vector<uint16_t> dst_kt(4096u, 0u);
        unpack_row_group32_scalar_to_strip(nib16, sc, dst_kt.data(), 0u, 0u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint16_t e_lo = scalar_e2m1_ue8m0_to_bf16(nib16[i] & 0xFu, sc);
            const uint16_t e_hi = scalar_e2m1_ue8m0_to_bf16(nib16[i] >> 4u, sc);
            if (dst_kt[size_t(i) * 64u + 0u] != e_lo) r.neon_unpack_mismatches += 1u;
            if (dst_kt[size_t(i) * 64u + 1u] != e_hi) r.neon_unpack_mismatches += 1u;
        }
    }
#endif

    // 2. Build a 1-expert real B2 14S2 packed layer WITH deliberate out-of-range escape scales (sc=117, 124)
    //    and compare MoeSplitEEngine end-to-end against double-precision scalar reference!
    constexpr uint32_t kTestE = 1u;
    constexpr uint32_t kTestM = 32u;
    std::vector<uint32_t> w1_raw(size_t(kSplitEInter) * (kSplitEDim / 8u), 0u);
    std::vector<uint8_t>  w1_sc (size_t(kSplitEInter) * (kSplitEDim / 32u), uint8_t(kP3B2ScaleBase + 1u));
    std::vector<uint32_t> w3_raw(size_t(kSplitEInter) * (kSplitEDim / 8u), 0u);
    std::vector<uint8_t>  w3_sc (size_t(kSplitEInter) * (kSplitEDim / 32u), uint8_t(kP3B2ScaleBase + 2u));
    std::vector<uint32_t> w2_raw(size_t(kSplitEDim) * (kSplitEInter / 8u), 0u);
    std::vector<uint8_t>  w2_sc (size_t(kSplitEDim) * (kSplitEInter / 32u), uint8_t(kP3B2ScaleBase));

    uint32_t rng = 0x20261225u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u; return rng;
    };
    std::generate(w1_raw.begin(), w1_raw.end(), next_u32);
    std::generate(w3_raw.begin(), w3_raw.end(), next_u32);
    std::generate(w2_raw.begin(), w2_raw.end(), next_u32);
    // Inject real B2 14S2 escape scales outside [119..122] on row 0, 5, 31!
    w1_sc[0u * 160u + 3u]  = 117u;
    w1_sc[5u * 160u + 77u] = 124u;
    w3_sc[7u * 160u + 19u] = 123u;
    w2_sc[0u * 72u  + 11u] = 124u;
    w2_sc[31u * 72u + 55u] = 118u;

    std::vector<uint32_t> w13_b2(w13_b2_packed_bytes(kTestE) / sizeof(uint32_t), 0u);
    std::vector<uint8_t>  w13_csr;
    std::vector<uint32_t> w2_b2(w2_b2_packed_bytes(kTestE) / sizeof(uint32_t), 0u);
    std::vector<uint8_t>  w2_csr;
    const uint64_t esc13 = pack_w13_b2(
        kTestE,
        reinterpret_cast<const uint8_t*>(w1_raw.data()), w1_sc.data(),
        reinterpret_cast<const uint8_t*>(w3_raw.data()), w3_sc.data(),
        w13_b2.data(), w13_csr, /*num_threads=*/1u);
    const uint64_t esc2 = pack_w2_b2(
        kTestE,
        reinterpret_cast<const uint8_t*>(w2_raw.data()), w2_sc.data(),
        w2_b2.data(), w2_csr, /*num_threads=*/1u);
    if (esc13 < 3u || esc2 < 2u) {
        r.b2_escape_mismatches += 1u;
    }

    std::vector<uint16_t> x_bf(size_t(kTestM) * kSplitEDim);
    for (size_t i = 0; i < x_bf.size(); ++i) {
        const float v = (float(int32_t(next_u32() & 255u) - 128)) * 0.004f;
        x_bf[i] = f32_to_bf16_rne(v);
    }
    std::vector<uint32_t> topk_ids(kTestM, 0u);
    std::vector<uint32_t> gpu_ids(kTestM, 0u);
    std::vector<float>    topk_w(kTestM, 0.35f);
    std::vector<uint16_t> out_bf(size_t(kTestM) * kSplitEDim, f32_to_bf16_rne(0.125f));
    std::vector<uint16_t> out_bf_init = out_bf;

    MoeSplitEConfig cfg{};
    cfg.enabled = true;
    cfg.e_cpu = 1u;
    cfg.num_threads = 4u;
    cfg.min_m = 1u;
    cfg.min_me = 1u;
    cfg.max_me = 64u;
    cfg.selection_policy = SplitESelectionPolicy::kHeaviest;

    MoeSplitEEngine eng;
    SplitEPartitionPlan part = eng.prepare_layer_partition(
        topk_ids.data(), topk_w.data(), gpu_ids.data(), kTestM, /*topk=*/1u, kTestE, cfg);
    if (part.cpu_experts.size() != 1u || gpu_ids[0] != 0xFFFFFFFFu) {
        r.error = "prepare_layer_partition failed to mask CPU expert";
        return r;
    }
    SplitEExecStats est{};
    std::string err;
    if (!eng.execute_prepared_cpu(
            x_bf.data(), w13_b2.data(), w13_csr.data(), w2_b2.data(), w2_csr.data(),
            /*is_b2=*/true, 0u, 0u, 10.0f, cfg, &est, &err) ||
        !eng.combine_into_output(out_bf.data(), cfg, &est, &err))
    {
        r.error = "execute_prepared_cpu/combine failed: " + err;
        return r;
    }

    // Scalar FP64 reference on token 0 & token 17 across 64 output cols (incl. escaped rows 0, 31!)
    const uint32_t check_toks[2] = {0u, 17u};
    double max_abs = 0.0, max_rel = 0.0;
    for (uint32_t ti = 0u; ti < 2u; ++ti) {
        const uint32_t m = check_toks[ti];
        std::vector<double> h_ref(kSplitEInter, 0.0);
        for (uint32_t i_col = 0u; i_col < kSplitEInter; ++i_col) {
            double g_acc = 0.0, u_acc = 0.0;
            for (uint32_t k = 0u; k < kSplitEDim; ++k) {
                const double xv = double(bf16_to_f32(x_bf[size_t(m) * kSplitEDim + k]));
                const uint32_t w1_word = w1_raw[size_t(i_col) * (kSplitEDim / 8u) + (k >> 3u)];
                const uint32_t w3_word = w3_raw[size_t(i_col) * (kSplitEDim / 8u) + (k >> 3u)];
                const uint8_t n1 = static_cast<uint8_t>((w1_word >> ((k & 7u) * 4u)) & 0xFu);
                const uint8_t n3 = static_cast<uint8_t>((w3_word >> ((k & 7u) * 4u)) & 0xFu);
                const uint8_t s1 = w1_sc[size_t(i_col) * 160u + (k >> 5u)];
                const uint8_t s3 = w3_sc[size_t(i_col) * 160u + (k >> 5u)];
                g_acc += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n1, s1)));
                u_acc += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n3, s3)));
            }
            const double g_b = std::min(double(bf16_to_f32(f32_to_bf16_rne(float(g_acc)))), 10.0);
            const double u_b = std::max(-10.0, std::min(double(bf16_to_f32(f32_to_bf16_rne(float(u_acc)))), 10.0));
            const double sw  = (g_b / (1.0 + std::exp(-g_b))) * u_b * double(topk_w[m]);
            h_ref[i_col] = double(bf16_to_f32(f32_to_bf16_rne(float(sw))));
        }
        for (uint32_t d_col = 0u; d_col < 64u; ++d_col) {
            double y_acc = 0.0;
            for (uint32_t i_col = 0u; i_col < kSplitEInter; ++i_col) {
                const uint32_t w2_word = w2_raw[size_t(d_col) * (kSplitEInter / 8u) + (i_col >> 3u)];
                const uint8_t n2 = static_cast<uint8_t>((w2_word >> ((i_col & 7u) * 4u)) & 0xFu);
                const uint8_t s2 = w2_sc[size_t(d_col) * 72u + (i_col >> 5u)];
                y_acc += h_ref[i_col] * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n2, s2)));
            }
            const float expected = bf16_to_f32(f32_to_bf16_rne(
                bf16_to_f32(out_bf_init[size_t(m) * kSplitEDim + d_col]) +
                bf16_to_f32(f32_to_bf16_rne(float(y_acc)))));
            const float got = bf16_to_f32(out_bf[size_t(m) * kSplitEDim + d_col]);
            if (!std::isfinite(got)) {
                r.nan_or_inf_count += 1u;
                continue;
            }
            const double ae = std::abs(double(got) - double(expected));
            const double re = ae / std::max(std::abs(double(expected)), 1e-3);
            max_abs = std::max(max_abs, ae);
            max_rel = std::max(max_rel, re);
        }
    }
    r.e2e_max_abs_err = max_abs;
    r.e2e_max_rel_err = max_rel;

    // 3. Verify C4 path, M_e > 32 (2 SME2p1 tiles), W2 rows 32..63 (r_off=32), and non-14S2 rejection!
    {
        constexpr uint32_t kBigM = 48u;
        std::vector<uint8_t> w1_sc_c4(w1_sc.size(), 119u);
        std::vector<uint8_t> w3_sc_c4(w3_sc.size(), 119u);
        std::vector<uint8_t> w2_sc_c4(w2_sc.size(), 119u);
        std::vector<uint32_t> w13_c4(w13_c4_packed_bytes(kTestE) / sizeof(uint32_t), 0u);
        std::vector<uint32_t> w2_c4(w2_c4_packed_bytes(kTestE) / sizeof(uint32_t), 0u);
        const uint64_t oor13 = pack_w13_c4(
            kTestE,
            reinterpret_cast<const uint8_t*>(w1_raw.data()), w1_sc_c4.data(),
            reinterpret_cast<const uint8_t*>(w3_raw.data()), w3_sc_c4.data(),
            w13_c4.data(), 113u, /*num_threads=*/1u);
        const uint64_t oor2 = pack_w2_c4(
            kTestE,
            reinterpret_cast<const uint8_t*>(w2_raw.data()), w2_sc_c4.data(),
            w2_c4.data(), 113u, /*num_threads=*/1u);
        if (oor13 != 0u || oor2 != 0u) {
            r.error = "C4 pack rejected in-range scales";
            return r;
        }
        std::vector<uint16_t> xb(size_t(kBigM) * kSplitEDim);
        for (size_t i = 0; i < xb.size(); ++i) xb[i] = x_bf[i % x_bf.size()];
        std::vector<uint32_t> tids(kBigM, 0u), gids(kBigM, 0u);
        std::vector<float> tw(kBigM, 0.25f);
        std::vector<uint16_t> ob(size_t(kBigM) * kSplitEDim, f32_to_bf16_rne(0.0f));
        MoeSplitEConfig bcfg = cfg;
        bcfg.max_me = 128u;
        MoeSplitEEngine eng2;
        (void)eng2.prepare_layer_partition(tids.data(), tw.data(), gids.data(), kBigM, 1u, kTestE, bcfg);
        std::string berr;
        // Must fail closed on non-14S2 CSR magic!
        std::vector<uint8_t> bad_csr(sizeof(B2SparseDirHeader), 0u);
        if (eng2.execute_prepared_cpu(
                xb.data(), w13_b2.data(), bad_csr.data(), w2_b2.data(), bad_csr.data(),
                /*is_b2=*/true, 0u, 0u, 10.0f, bcfg, nullptr, &berr)) {
            r.error = "execute_prepared_cpu failed to reject non-14S2 CSR magic";
            return r;
        }
        if (!eng2.execute_prepared_cpu(
                xb.data(), w13_c4.data(), nullptr, w2_c4.data(), nullptr,
                /*is_b2=*/false, 113u, 113u, 10.0f, bcfg, nullptr, &berr) ||
            !eng2.combine_into_output(ob.data(), bcfg, nullptr, &berr)) {
            r.error = "C4 M_e=48 execution failed: " + berr;
            return r;
        }
        // Check token 40 (second SME2p1 tile M_e > 32) across W2 rows 32..63 (high half r_off=32!)
        const uint32_t m_chk = 40u;
        std::vector<double> h_ref(kSplitEInter, 0.0);
        for (uint32_t ic = 0u; ic < kSplitEInter; ++ic) {
            double ga = 0.0, ua = 0.0;
            for (uint32_t k = 0u; k < kSplitEDim; ++k) {
                const double xv = double(bf16_to_f32(xb[size_t(m_chk) * kSplitEDim + k]));
                const uint8_t n1 = static_cast<uint8_t>((w1_raw[size_t(ic) * (kSplitEDim / 8u) + (k >> 3u)] >> ((k & 7u) * 4u)) & 0xFu);
                const uint8_t n3 = static_cast<uint8_t>((w3_raw[size_t(ic) * (kSplitEDim / 8u) + (k >> 3u)] >> ((k & 7u) * 4u)) & 0xFu);
                ga += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n1, 119u)));
                ua += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n3, 119u)));
            }
            const double gb = std::min(double(bf16_to_f32(f32_to_bf16_rne(float(ga)))), 10.0);
            const double ub = std::max(-10.0, std::min(double(bf16_to_f32(f32_to_bf16_rne(float(ua)))), 10.0));
            h_ref[ic] = double(bf16_to_f32(f32_to_bf16_rne(float((gb / (1.0 + std::exp(-gb))) * ub * double(tw[m_chk])))));
        }
        for (uint32_t dc = 32u; dc < 64u; ++dc) {
            double ya = 0.0;
            for (uint32_t ic = 0u; ic < kSplitEInter; ++ic) {
                const uint8_t n2 = static_cast<uint8_t>((w2_raw[size_t(dc) * (kSplitEInter / 8u) + (ic >> 3u)] >> ((ic & 7u) * 4u)) & 0xFu);
                ya += h_ref[ic] * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n2, 119u)));
            }
            const float exp_f = bf16_to_f32(f32_to_bf16_rne(float(ya)));
            const float got_f = bf16_to_f32(ob[size_t(m_chk) * kSplitEDim + dc]);
            if (!std::isfinite(got_f)) { r.nan_or_inf_count += 1u; continue; }
            const double ae = std::abs(double(got_f) - double(exp_f));
            const double re = ae / std::max(std::abs(double(exp_f)), 1e-3);
            r.e2e_max_abs_err = std::max(r.e2e_max_abs_err, ae);
            r.e2e_max_rel_err = std::max(r.e2e_max_rel_err, re);
        }
    }

    // 4. Verify all 3 expert selection policies + resolve_default_e_cpu(M)
    std::vector<uint32_t> syn_ids;
    // Expert 0: 200 toks, Expert 1: 80 toks, Expert 2: 12 toks, Expert 3: 150 toks
    for (int i = 0; i < 200; ++i) syn_ids.push_back(0u);
    for (int i = 0; i < 80;  ++i) syn_ids.push_back(1u);
    for (int i = 0; i < 12;  ++i) syn_ids.push_back(2u);
    for (int i = 0; i < 150; ++i) syn_ids.push_back(3u);
    std::vector<uint32_t> masked(syn_ids.size());
    MoeSplitEConfig scfg{};
    scfg.enabled = true; scfg.e_cpu = 2u; scfg.min_m = 1u; scfg.min_me = 1u; scfg.max_me = 500u; scfg.target_me = 90u;

    scfg.selection_policy = SplitESelectionPolicy::kHeaviest;
    auto p_heavy = select_and_mask_splite_experts(syn_ids.data(), masked.data(), uint32_t(syn_ids.size()), 1u, 4u, scfg);
    scfg.selection_policy = SplitESelectionPolicy::kLowestNonEmpty;
    auto p_low = select_and_mask_splite_experts(syn_ids.data(), masked.data(), uint32_t(syn_ids.size()), 1u, 4u, scfg);
    scfg.selection_policy = SplitESelectionPolicy::kBalancedMe;
    auto p_bal = select_and_mask_splite_experts(syn_ids.data(), masked.data(), uint32_t(syn_ids.size()), 1u, 4u, scfg);

    static_assert(resolve_default_e_cpu(8192u) == 8u, "default E_cpu at M=8192 must be 8");
    static_assert(resolve_default_e_cpu(4096u) == 6u, "default E_cpu at M=4096 must be 6");
    static_assert(resolve_default_e_cpu(2048u) == 0u, "default E_cpu below M=4096 must be 0");

    // 5. Verify aliased in-place gpu_topk_ids_out == topk_ids_in matches distinct buffers bit-for-bit!
    {
        std::vector<uint32_t> alias_ids = topk_ids;
        std::vector<uint16_t> out_alias = out_bf_init;
        MoeSplitEEngine eng_alias;
        SplitEPartitionPlan p_alias = eng_alias.prepare_layer_partition(
            alias_ids.data(), topk_w.data(), alias_ids.data(), kTestM, /*topk=*/1u, kTestE, cfg);
        std::string aerr;
        if (p_alias.cpu_experts != part.cpu_experts ||
            p_alias.cpu_tokens != part.cpu_tokens ||
            alias_ids != gpu_ids) {
            r.error = "aliased prepare_layer_partition mismatch vs distinct buffers";
            return r;
        }
        if (!eng_alias.execute_prepared_cpu(
                x_bf.data(), w13_b2.data(), w13_csr.data(), w2_b2.data(), w2_csr.data(),
                /*is_b2=*/true, 0u, 0u, 10.0f, cfg, nullptr, &aerr) ||
            !eng_alias.combine_into_output(out_alias.data(), cfg, nullptr, &aerr)) {
            r.error = "aliased execute_prepared_cpu/combine failed: " + aerr;
            return r;
        }
        if (out_alias != out_bf) {
            r.combine_mismatches += 1u;
            r.error = "aliased execute/combine output differs from distinct buffer run";
            return r;
        }
    }

    // 6. Verify multi-epoch PinnedWorkerPool handoff across changing thread counts (1 -> 4 -> 2 -> 8 -> 1)
    {
        PinnedWorkerPool stress_pool(8u, affinity_to_qos(SplitECoreAffinity::kSuper12T));
        const uint32_t seq[] = {1u, 4u, 2u, 8u, 1u, 3u, 7u, 1u};
        for (uint32_t ep = 0u; ep < 64u; ++ep) {
            const uint32_t nt = seq[ep & 7u];
            std::atomic<uint32_t> hits[8]{};
            std::atomic<uint32_t> sum{0u};
            stress_pool.run(nt, [&](uint32_t tid) {
                hits[tid].fetch_add(1u, std::memory_order_relaxed);
                sum.fetch_add(tid + 1u + ep, std::memory_order_relaxed);
            });
            uint32_t expect_sum = 0u;
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t expect_hit = (t < nt) ? 1u : 0u;
                if (hits[t].load(std::memory_order_relaxed) != expect_hit) {
                    r.error = "PinnedWorkerPool epoch thread hit count mismatch";
                    return r;
                }
                if (t < nt) expect_sum += t + 1u + ep;
            }
            if (sum.load(std::memory_order_relaxed) != expect_sum) {
                r.error = "PinnedWorkerPool epoch checksum mismatch";
                return r;
            }
        }
    }

    // 7. Verify multi-contribution combine (2 distinct CPU experts routing to the same token row)
    {
        constexpr uint32_t kTwoE = 2u;
        constexpr uint32_t kMultiM = 8u;
        constexpr uint32_t kMultiTopK = 2u;
        std::vector<uint32_t> w1_2(size_t(kTwoE) * w1_raw.size(), 0u);
        std::vector<uint8_t>  s1_2(size_t(kTwoE) * w1_sc.size(), 119u);
        std::vector<uint32_t> w3_2(size_t(kTwoE) * w3_raw.size(), 0u);
        std::vector<uint8_t>  s3_2(size_t(kTwoE) * w3_sc.size(), 119u);
        std::vector<uint32_t> w2_2(size_t(kTwoE) * w2_raw.size(), 0u);
        std::vector<uint8_t>  s2_2(size_t(kTwoE) * w2_sc.size(), 119u);
        for (size_t i = 0u; i < w1_raw.size(); ++i) {
            w1_2[i] = w1_raw[i];
            w1_2[w1_raw.size() + i] = w1_raw[i] ^ 0x33333333u;
            w3_2[i] = w3_raw[i];
            w3_2[w3_raw.size() + i] = w3_raw[i] ^ 0x55555555u;
        }
        for (size_t i = 0u; i < w2_raw.size(); ++i) {
            w2_2[i] = w2_raw[i];
            w2_2[w2_raw.size() + i] = w2_raw[i] ^ 0x11111111u;
        }
        std::vector<uint32_t> w13_2(w13_c4_packed_bytes(kTwoE) / sizeof(uint32_t), 0u);
        std::vector<uint32_t> w2p_2(w2_c4_packed_bytes(kTwoE) / sizeof(uint32_t), 0u);
        (void)pack_w13_c4(
            kTwoE,
            reinterpret_cast<const uint8_t*>(w1_2.data()), s1_2.data(),
            reinterpret_cast<const uint8_t*>(w3_2.data()), s3_2.data(),
            w13_2.data(), 113u, /*num_threads=*/1u);
        (void)pack_w2_c4(
            kTwoE,
            reinterpret_cast<const uint8_t*>(w2_2.data()), s2_2.data(),
            w2p_2.data(), 113u, /*num_threads=*/1u);

        std::vector<uint32_t> tids_2(size_t(kMultiM) * kMultiTopK, 0u);
        std::vector<float>    tw_2(size_t(kMultiM) * kMultiTopK, 0.0f);
        for (uint32_t m = 0u; m < kMultiM; ++m) {
            tids_2[m * 2u + 0u] = 0u;
            tids_2[m * 2u + 1u] = 1u;
            tw_2[m * 2u + 0u]   = 0.35f;
            tw_2[m * 2u + 1u]   = 0.25f;
        }
        std::vector<uint16_t> out_2(size_t(kMultiM) * kSplitEDim, f32_to_bf16_rne(0.25f));
        const std::vector<uint16_t> out_2_init = out_2;
        MoeSplitEConfig mcfg = cfg;
        mcfg.e_cpu = 2u;
        mcfg.num_threads = 2u;
        MoeSplitEEngine eng_m;
        SplitEPartitionPlan mp = eng_m.prepare_layer_partition(
            tids_2.data(), tw_2.data(), tids_2.data(), kMultiM, kMultiTopK, kTwoE, mcfg);
        std::string merr;
        if (mp.cpu_experts.size() != 2u || mp.cpu_tokens != kMultiM * kMultiTopK) {
            r.combine_mismatches += 1u;
            r.error = "multi-contrib prepare_layer_partition failed on aliased topk=2";
            return r;
        }
        if (!eng_m.execute_prepared_cpu(
                x_bf.data(), w13_2.data(), nullptr, w2p_2.data(), nullptr,
                /*is_b2=*/false, 113u, 113u, 10.0f, mcfg, nullptr, &merr) ||
            !eng_m.combine_into_output(out_2.data(), mcfg, nullptr, &merr)) {
            r.combine_mismatches += 1u;
            r.error = "multi-contrib execute/combine failed: " + merr;
            return r;
        }

        // Verify token 3 across 32 output cols against exact FP64 sum of BOTH BF16-rounded expert outputs
        const uint32_t m_chk = 3u;
        double y_bf16_exp[2][32]{};
        for (uint32_t e = 0u; e < kTwoE; ++e) {
            const uint32_t* w1e = w1_2.data() + size_t(e) * w1_raw.size();
            const uint32_t* w3e = w3_2.data() + size_t(e) * w3_raw.size();
            const uint32_t* w2e = w2_2.data() + size_t(e) * w2_raw.size();
            const float ew = tw_2[m_chk * 2u + e];
            std::vector<double> h_ref(kSplitEInter, 0.0);
            for (uint32_t ic = 0u; ic < kSplitEInter; ++ic) {
                double ga = 0.0, ua = 0.0;
                for (uint32_t k = 0u; k < kSplitEDim; ++k) {
                    const double xv = double(bf16_to_f32(x_bf[size_t(m_chk) * kSplitEDim + k]));
                    const uint8_t n1 = static_cast<uint8_t>((w1e[size_t(ic) * (kSplitEDim / 8u) + (k >> 3u)] >> ((k & 7u) * 4u)) & 0xFu);
                    const uint8_t n3 = static_cast<uint8_t>((w3e[size_t(ic) * (kSplitEDim / 8u) + (k >> 3u)] >> ((k & 7u) * 4u)) & 0xFu);
                    ga += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n1, 119u)));
                    ua += xv * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n3, 119u)));
                }
                const double gb = std::min(double(bf16_to_f32(f32_to_bf16_rne(float(ga)))), 10.0);
                const double ub = std::max(-10.0, std::min(double(bf16_to_f32(f32_to_bf16_rne(float(ua)))), 10.0));
                h_ref[ic] = double(bf16_to_f32(f32_to_bf16_rne(float((gb / (1.0 + std::exp(-gb))) * ub * double(ew)))));
            }
            for (uint32_t dc = 0u; dc < 32u; ++dc) {
                double ya = 0.0;
                for (uint32_t ic = 0u; ic < kSplitEInter; ++ic) {
                    const uint8_t n2 = static_cast<uint8_t>((w2e[size_t(dc) * (kSplitEInter / 8u) + (ic >> 3u)] >> ((ic & 7u) * 4u)) & 0xFu);
                    ya += h_ref[ic] * double(bf16_to_f32(scalar_e2m1_ue8m0_to_bf16(n2, 119u)));
                }
                y_bf16_exp[e][dc] = double(bf16_to_f32(f32_to_bf16_rne(float(ya))));
            }
        }
        for (uint32_t dc = 0u; dc < 32u; ++dc) {
            const float exp_f = bf16_to_f32(f32_to_bf16_rne(float(
                double(bf16_to_f32(out_2_init[size_t(m_chk) * kSplitEDim + dc])) +
                y_bf16_exp[0][dc] + y_bf16_exp[1][dc])));
            const float got_f = bf16_to_f32(out_2[size_t(m_chk) * kSplitEDim + dc]);
            if (!std::isfinite(got_f)) {
                r.nan_or_inf_count += 1u;
                continue;
            }
            const double ae = std::abs(double(got_f) - double(exp_f));
            const double re = ae / std::max(std::abs(double(exp_f)), 1e-3);
            if (re >= 0.02 && ae >= 0.01) {
                r.combine_mismatches += 1u;
            }
            r.e2e_max_abs_err = std::max(r.e2e_max_abs_err, ae);
            r.e2e_max_rel_err = std::max(r.e2e_max_rel_err, re);
        }
    }

    // 8. Verify fail-closed null-pointer handling (no UB / crash)
    {
        auto p_null_in  = select_and_mask_splite_experts(nullptr, masked.data(), 4u, 1u, 4u, scfg);
        auto p_null_out = select_and_mask_splite_experts(syn_ids.data(), nullptr, 4u, 1u, 4u, scfg);
        auto p_eng_ni   = eng.prepare_layer_partition(nullptr, topk_w.data(), gpu_ids.data(), kTestM, 1u, kTestE, cfg);
        auto p_eng_nw   = eng.prepare_layer_partition(topk_ids.data(), nullptr, gpu_ids.data(), kTestM, 1u, kTestE, cfg);
        auto p_eng_no   = eng.prepare_layer_partition(topk_ids.data(), topk_w.data(), nullptr, kTestM, 1u, kTestE, cfg);
        if (!p_null_in.cpu_experts.empty() || !p_null_out.cpu_experts.empty() ||
            !p_eng_ni.cpu_experts.empty() || !p_eng_nw.cpu_experts.empty() || !p_eng_no.cpu_experts.empty()) {
            r.error = "null-pointer call did not fail closed";
            return r;
        }
    }

    r.selection_policy_ok =
        (p_heavy.cpu_experts == std::vector<uint32_t>{0u, 3u}) &&
        (p_low.cpu_experts   == std::vector<uint32_t>{2u, 1u}) &&
        (p_bal.cpu_experts   == std::vector<uint32_t>{1u, 3u});

    r.ok = (r.neon_unpack_mismatches == 0u) &&
           (r.b2_escape_mismatches == 0u) &&
           (r.combine_mismatches == 0u) &&
           (r.nan_or_inf_count == 0u) &&
           (r.e2e_max_rel_err < 0.02) &&
           r.selection_policy_ok;
    return r;
}

} // namespace omlx::v41::moe
