// SPDX-License-Identifier: MIT
// Pillar 7: ECF4_BitPack & ECF8_Opt Engram Codec Implementation

#include "ecf4_engram_pack.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <mach/vm_inherit.h>
#include <pthread/qos.h>
#endif
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace omlx::v41::codecs {

namespace {

inline float fp8_e4m3_to_f32_host(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) {
        const uint32_t qnan = 0x7FC00000u;
        float f;
        std::memcpy(&f, &qnan, 4);
        return f;
    }
    const uint32_t s = uint32_t(b & 0x80u) << 24;
    const uint32_t e = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t m = uint32_t(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) {
            float z;
            std::memcpy(&z, &s, 4);
            return z;
        }
        const float val = float(m) * (1.0f / 512.0f);
        return (s != 0u) ? -val : val;
    }
    const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float e8m0_to_f32_host(uint8_t sc) {
    uint32_t bits;
    if (sc == 0u) {
        bits = 0x00400000u; // Exact OCP MX UE8M0 2^-127
    } else if (sc == 255u) {
        bits = 0x7FC00000u; // Exact OCP MX UE8M0 NaN
    } else {
        bits = uint32_t(sc) << 23;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: canonical quiet BF16 NaN
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// Bit-exact IEEE-754 RNE BF16 conversion for low scales sc in [0..9] (ZERO subnormal FTZ),
// matching p4_scale_low_to_bf16_exact (0/2,540 errors across sc in [0..9]).
inline uint16_t fp8_e4m3_scale_low_to_bf16_exact(uint8_t w_fp8, uint8_t sc) {
    const float ev = fp8_e4m3_to_f32_host(w_fp8);
    // Multiply by 2^(sc - 127 + 24) = 2^(sc - 103): guarantees f_hi >= 2^-112 (always normal FP32!)
    const uint32_t hi_scale_bits = uint32_t(sc + 24u) << 23;
    float hi_scale;
    std::memcpy(&hi_scale, &hi_scale_bits, 4);
    const float f_hi = ev * hi_scale;
    uint32_t u;
    std::memcpy(&u, &f_hi, 4);
    const uint32_t sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) {
        return uint16_t(sign16);
    }
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return uint16_t(sign16 | (uint32_t(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp; // 1..8 produce subnormal (or round to min normal), >=9 underflows to +-0
    if (shift >= 9) {
        return uint16_t(sign16);
    }
    const uint32_t sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint32_t q = sig8 >> uint32_t(shift);
    const uint32_t rem = sig8 & ((1u << uint32_t(shift)) - 1u);
    const uint32_t half_bit = 1u << uint32_t(shift - 1);
    const uint32_t inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return uint16_t(sign16 | (q + inc));
}

inline uint8_t decode_scale_1b_fmta_host(
    uint8_t s1,
    bool has_esc,
    const uint8_t* row_ptr,
    uint32_t blk,
    uint8_t scale_lo,
    uint8_t scale_hi)
{
    uint8_t sc_u8 = ((s1 >> blk) & 1u) ? scale_lo : scale_hi;
    if (has_esc) {
        const uint32_t emask = uint32_t(row_ptr[0]);
        if ((emask & (1u << blk)) != 0u) {
            const uint32_t rank = uint32_t(std::popcount(emask & ((1u << blk) - 1u)));
            sc_u8 = row_ptr[1u + rank];
        }
    }
    return sc_u8;
}

} // namespace

uint16_t fp8_e4m3_scaled_to_bf16_bits(uint8_t w_fp8, uint8_t s_ue8m0) {
    if (s_ue8m0 == 255u || (w_fp8 & 0x7Fu) == 0x7Fu) {
        return 0x7FC0u; // Exact OCP MX NaN (UE8M0 0xFF or E4M3FN 0x7F/0xFF)
    }
    if ((w_fp8 & 0x7Fu) == 0u) {
        return uint16_t(uint32_t(w_fp8 & 0x80u) << 8); // Exact signed zero (+0.0 / -0.0)
    }
    if (s_ue8m0 < 10u) {
        return fp8_e4m3_scale_low_to_bf16_exact(w_fp8, s_ue8m0);
    }
    return f32_to_bf16_rne(fp8_e4m3_to_f32_host(w_fp8) * e8m0_to_f32_host(s_ue8m0));
}

CanonicalHuffTable build_optimal_engram_huff_table() {
    // Optimal Kraft-complete L<=8 codebook locked in v3 Pillar 7:
    //   {13:2, 14:2, 12:3, 11:3, 15:3, 10:4, 9:6, 8:6, 7..0:8}
    // Kraft sum: 2*64 + 3*32 + 1*16 + 2*4 + 8*1 = 256/256 EXACT.
    static constexpr uint8_t kSymOrder[16] = {
        13, 14, 12, 11, 15, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    };
    static constexpr uint8_t kSymLen[16] = {
        2, 2, 3, 3, 3, 4, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8
    };

    CanonicalHuffTable tbl{};
    uint32_t cur_code = 0u;
    uint32_t prev_len = 0u;
    for (int i = 0; i < 16; ++i) {
        const uint8_t sym = kSymOrder[i];
        const uint32_t L = kSymLen[i];
        cur_code <<= (L - prev_len);
        tbl.code_len[sym] = uint8_t(L);
        tbl.code_val[sym] = uint16_t(cur_code);
        const uint32_t shift = 8u - L;
        const uint32_t base = cur_code << shift;
        const uint32_t span = 1u << shift;
        for (uint32_t j = 0; j < span; ++j) {
            tbl.lut.sym[base + j] = sym;
            tbl.lut.len[base + j] = uint8_t(L);
        }
        ++cur_code;
        prev_len = L;
    }
    assert(cur_code == 256u);
    for (uint32_t e0 = 0u; e0 < 16u; ++e0) {
        for (uint32_t e1 = 0u; e1 < 16u; ++e1) {
            const uint32_t l0 = tbl.code_len[e0];
            const uint32_t l1 = tbl.code_len[e1];
            tbl.pair_code[(e0 << 4) | e1] = (uint32_t(tbl.code_val[e0]) << l1) | uint32_t(tbl.code_val[e1]);
            tbl.pair_len[(e0 << 4) | e1] = uint8_t(l0 + l1);
        }
    }
    return tbl;
}

void pack_chunk_ecf4_scalar(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t r0,
    uint32_t nrows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_base,
    uint8_t* s1_base,
    uint16_t* u15_base,
    uint8_t* huff_out,
    uint32_t* sb_rel_offsets,
    uint32_t& out_huff_len,
    uint32_t& out_esc_rows,
    uint32_t& out_esc_sc)
{
    uint32_t bs_pos = 0u;
    uint32_t esc_rows = 0u;
    uint32_t esc_sc = 0u;
    uint32_t cur_sb_base = 0u;
    for (uint32_t lr = 0u; lr < nrows; ++lr) {
        const uint32_t r = r0 + lr;
        if ((lr & (kEngramSbRows - 1u)) == 0u) {
            cur_sb_base = bs_pos;
            sb_rel_offsets[lr >> 6] = bs_pos;
        }
        const uint8_t* rw = w_fp8 + size_t(r) * 256u;
        const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
        uint8_t* rsm = sm4_base + size_t(r) * 128u;

        uint8_t s1b = 0u;
        uint8_t emask = 0u;
        uint8_t evals[8];
        uint32_t ecnt = 0u;
        for (uint32_t blk = 0u; blk < 8u; ++blk) {
            const uint8_t sc = rs[blk];
            if (sc < 116u || sc > 123u) {
                throw std::runtime_error(
                    "pack_ecf_engram_rows: Engram UE8M0 scale " + std::to_string(sc) +
                    " outside proven [116..123] range (RT2-D3-18 act_quant DELETE invariant)");
            }
            if (sc == scale_hi) {
                // bit = 0
            } else if (sc == scale_lo) {
                s1b |= uint8_t(1u << blk);
            } else {
                emask |= uint8_t(1u << blk);
                evals[ecnt++] = sc;
                ++esc_sc;
            }
        }
        s1_base[r] = s1b;
        const bool has_esc = (emask != 0u);
        if (has_esc) {
            ++esc_rows;
        }

        uint8_t exps[256];
        for (uint32_t i = 0u; i < 256u; i += 2u) {
            const uint8_t w0 = rw[i];
            const uint8_t w1 = rw[i + 1u];
            exps[i] = (w0 >> 3) & 0xFu;
            exps[i + 1u] = (w1 >> 3) & 0xFu;
            const uint8_t n0 = uint8_t(((w0 >> 4) & 0x8u) | (w0 & 0x7u));
            const uint8_t n1 = uint8_t(((w1 >> 4) & 0x8u) | (w1 & 0x7u));
            rsm[i >> 1] = uint8_t(n0 | (n1 << 4));
        }

        const uint32_t delta = bs_pos - cur_sb_base;
        if (delta >= 32768u) {
            throw std::overflow_error("pack_chunk_ecf4_scalar: superblock-64 delta exceeded 15 bits");
        }
        u15_base[r] = uint16_t(delta | (has_esc ? 0x8000u : 0u));
        if (has_esc) {
            huff_out[bs_pos++] = emask;
            for (uint32_t k = 0u; k < ecnt; ++k) {
                huff_out[bs_pos++] = evals[k];
            }
        }

        uint8_t tmp[300]{};
        uint32_t pos = 0u;
        uint32_t bit_total = 0u;
        uint32_t boff[4] = {0u, 0u, 0u, 0u};
        uint32_t bb = 0u;
        int nb = 0;
        for (uint32_t s = 0u; s < 4u; ++s) {
            boff[s] = bit_total;
            for (uint32_t i = s * 64u; i < (s + 1u) * 64u; ++i) {
                const uint8_t e = exps[i];
                const uint32_t cl = htbl.code_len[e];
                bb = (bb << cl) | uint32_t(htbl.code_val[e]);
                nb += int(cl);
                bit_total += cl;
                while (nb >= 8) {
                    nb -= 8;
                    tmp[pos++] = uint8_t((bb >> nb) & 0xFFu);
                }
            }
        }
        if (nb > 0) {
            tmp[pos++] = uint8_t((bb << (8 - nb)) & 0xFFu);
        }
        assert(boff[1] < 1024u && boff[2] < 2048u && boff[3] < 2048u);
        const uint32_t h32 =
            (boff[1] & 0x3FFu) | ((boff[2] & 0x7FFu) << 10) | ((boff[3] & 0x7FFu) << 21);
        std::memcpy(huff_out + bs_pos, &h32, 4u);
        bs_pos += 4u;
        std::memcpy(huff_out + bs_pos, tmp, pos);
        bs_pos += pos;
    }
    out_huff_len = bs_pos;
    out_esc_rows = esc_rows;
    out_esc_sc = esc_sc;
}

void pack_chunk_ecf4_neon_u64(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t r0,
    uint32_t nrows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_base,
    uint8_t* s1_base,
    uint16_t* u15_base,
    uint8_t* huff_out,
    uint32_t* sb_rel_offsets,
    uint32_t& out_huff_len,
    uint32_t& out_esc_rows,
    uint32_t& out_esc_sc)
{
#if defined(__ARM_NEON) || defined(__aarch64__)
    const uint8x16_t v_mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v_mask_07 = vdupq_n_u8(0x07u);
    const uint8x16_t v_mask_08 = vdupq_n_u8(0x08u);
    const uint8x8_t v_slo = vdup_n_u8(scale_lo);
    const uint8x8_t v_shi = vdup_n_u8(scale_hi);
    static constexpr uint8_t kBitW[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t v_bw = vld1_u8(kBitW);

    uint32_t bs_pos = 0u;
    uint32_t esc_rows = 0u;
    uint32_t esc_sc = 0u;
    uint32_t cur_sb_base = 0u;
    alignas(16) uint8_t pair_idx[128];

    for (uint32_t lr = 0u; lr < nrows; ++lr) {
        const uint32_t r = r0 + lr;
        if ((lr & (kEngramSbRows - 1u)) == 0u) {
            cur_sb_base = bs_pos;
            sb_rel_offsets[lr >> 6] = bs_pos;
        }
        const uint8_t* rw = w_fp8 + size_t(r) * 256u;
        const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
        uint8_t* rsm = sm4_base + size_t(r) * 128u;

        // 1. NEON branchless scale check (identical semantics when scale_lo == scale_hi via is_hi priority!)
        const uint8x8_t v_sc = vld1_u8(rs);
        if (__builtin_expect(vmaxv_u8(vsub_u8(v_sc, vdup_n_u8(116u))) > 7u, 0)) {
            for (uint32_t blk = 0u; blk < 8u; ++blk) {
                const uint8_t sc = rs[blk];
                if (sc < 116u || sc > 123u) {
                    throw std::runtime_error(
                        "pack_ecf_engram_rows: Engram UE8M0 scale " + std::to_string(sc) +
                        " outside proven [116..123] range (RT2-D3-18 act_quant DELETE invariant)");
                }
            }
        }
        const uint8x8_t v_is_hi = vceq_u8(v_sc, v_shi);
        const uint8x8_t v_is_lo = vbic_u8(vceq_u8(v_sc, v_slo), v_is_hi);
        const uint8x8_t v_ok = vorr_u8(v_is_hi, v_is_lo);
        const uint8_t s1b = vaddv_u8(vand_u8(v_is_lo, v_bw));
        const uint8_t emask = uint8_t(~vaddv_u8(vand_u8(v_ok, v_bw)));
        s1_base[r] = s1b;

        const uint32_t delta = bs_pos - cur_sb_base;
        if (delta >= 32768u) {
            throw std::overflow_error("pack_chunk_ecf4_neon_u64: superblock-64 delta exceeded 15 bits");
        }
        const bool has_esc = (emask != 0u);
        u15_base[r] = uint16_t(delta | (has_esc ? 0x8000u : 0u));

        // 2. NEON 128-bit deinterleave: 256 FP8 -> 128 B sm4 + 128 pair indices ((e0<<4)|e1)
        for (uint32_t i = 0u; i < 256u; i += 32u) {
            const uint8x16x2_t v = vld2q_u8(rw + i); // val[0]=even, val[1]=odd
            const uint8x16_t e0 = vandq_u8(vshrq_n_u8(v.val[0], 3), v_mask_0f);
            const uint8x16_t e1 = vandq_u8(vshrq_n_u8(v.val[1], 3), v_mask_0f);
            vst1q_u8(pair_idx + (i >> 1), vorrq_u8(vshlq_n_u8(e0, 4), e1));
            const uint8x16_t n0 = vorrq_u8(
                vandq_u8(vshrq_n_u8(v.val[0], 4), v_mask_08),
                vandq_u8(v.val[0], v_mask_07));
            const uint8x16_t n1 = vorrq_u8(
                vandq_u8(vshrq_n_u8(v.val[1], 4), v_mask_08),
                vandq_u8(v.val[1], v_mask_07));
            vst1q_u8(rsm + (i >> 1), vorrq_u8(n0, vshlq_n_u8(n1, 4)));
        }

        if (__builtin_expect(has_esc, 0)) {
            ++esc_rows;
            huff_out[bs_pos++] = emask;
            uint32_t m = emask;
            while (m != 0u) {
                const uint32_t blk = uint32_t(std::countr_zero(m));
                huff_out[bs_pos++] = rs[blk];
                ++esc_sc;
                m &= (m - 1u);
            }
        }

        // 3. Pair-LUT 64-bit big-endian bit writer (1 bswap32 flush per 32+ bits; 0 bit diffs vs scalar!)
        uint8_t* const hdr_ptr = huff_out + bs_pos;
        uint8_t* out_p = hdr_ptr + 4u;
        uint64_t bb = 0ULL;
        int nb = 0;
        uint32_t bit_total = 0u;
        uint32_t boff[4];

        for (uint32_t s = 0u; s < 4u; ++s) {
            boff[s] = bit_total;
            const uint8_t* pi = pair_idx + s * 32u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t idx = pi[k];
                const uint32_t cl = htbl.pair_len[idx]; // 4..16 bits
                bb = (bb << cl) | uint64_t(htbl.pair_code[idx]);
                nb += int(cl);
                bit_total += cl;
                if (nb >= 32) {
                    nb -= 32;
                    const uint32_t word_be = __builtin_bswap32(uint32_t(bb >> nb));
                    std::memcpy(out_p, &word_be, 4u);
                    out_p += 4u;
                }
            }
        }
        while (nb >= 8) {
            nb -= 8;
            *out_p++ = uint8_t((bb >> nb) & 0xFFu);
        }
        if (nb > 0) {
            *out_p++ = uint8_t((bb << (8 - nb)) & 0xFFu);
        }
        assert(boff[1] < 1024u && boff[2] < 2048u && boff[3] < 2048u);
        const uint32_t h32 =
            (boff[1] & 0x3FFu) | ((boff[2] & 0x7FFu) << 10) | ((boff[3] & 0x7FFu) << 21);
        std::memcpy(hdr_ptr, &h32, 4u);
        bs_pos = uint32_t(out_p - huff_out);
    }
    out_huff_len = bs_pos;
    out_esc_rows = esc_rows;
    out_esc_sc = esc_sc;
#else
    pack_chunk_ecf4_scalar(
        htbl, w_fp8, s8_ue8m0, r0, nrows, scale_lo, scale_hi,
        sm4_base, s1_base, u15_base, huff_out, sb_rel_offsets,
        out_huff_len, out_esc_rows, out_esc_sc);
#endif
}

namespace {

// NP-11 (RT1-D1-26): Lazy persistent 28-32T ECF4 pack pool (spawns only up to max requested threads,
// QOS_CLASS_USER_INITIATED to avoid interactive thread oversubscription across 36 cores!).
class PersistentEcf4PackPool {
public:
    PersistentEcf4PackPool()
        : max_workers_(std::max<uint32_t>(1u, std::min(32u, std::thread::hardware_concurrency()))) {
        workers_.reserve(max_workers_);
    }

    ~PersistentEcf4PackPool() {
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

    PersistentEcf4PackPool(const PersistentEcf4PackPool&) = delete;
    PersistentEcf4PackPool& operator=(const PersistentEcf4PackPool&) = delete;

    void run(uint32_t req_threads, const std::function<void(uint32_t tid)>& fn) {
        const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(req_threads, max_workers_));
        std::lock_guard<std::mutex> call_lk(call_mu_);
        dispatch_count_.fetch_add(1u, std::memory_order_relaxed);
        if (nt == 1u) {
            fn(0u);
            return;
        }
        struct DispatchExc {
            std::exception_ptr ptr;
            std::atomic<bool> has_exc{false};
        } dispatch_exc;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (workers_.size() < nt) {
                const uint32_t tid = static_cast<uint32_t>(workers_.size());
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
                spawn_count_.fetch_add(1u, std::memory_order_relaxed);
            }
            task_fn_ = &fn;
            first_exc_ = &dispatch_exc.ptr;
            has_exc_ = &dispatch_exc.has_exc;
            active_workers_ = nt;
            remaining_ = nt;
            ++epoch_;
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0u; });
            task_fn_ = nullptr;
            first_exc_ = nullptr;
            has_exc_ = nullptr;
        }
        if (dispatch_exc.has_exc.load(std::memory_order_acquire)) {
            std::rethrow_exception(dispatch_exc.ptr);
        }
    }

    uint32_t max_workers() const noexcept { return max_workers_; }
    uint64_t spawn_count() const noexcept { return spawn_count_.load(std::memory_order_relaxed); }
    uint64_t dispatch_count() const noexcept { return dispatch_count_.load(std::memory_order_relaxed); }

private:
    void worker_loop(uint32_t tid) {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        uint64_t my_epoch = 0u;
        while (true) {
            const std::function<void(uint32_t)>* fn = nullptr;
            std::exception_ptr* exc_slot = nullptr;
            std::atomic<bool>* has_exc_slot = nullptr;
            bool run_me = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, my_epoch]() { return stop_ || epoch_ != my_epoch; });
                if (stop_) break;
                my_epoch = epoch_;
                if (tid < active_workers_ && task_fn_ != nullptr) {
                    fn = task_fn_;
                    exc_slot = first_exc_;
                    has_exc_slot = has_exc_;
                    run_me = true;
                }
            }
            if (run_me && fn != nullptr) {
                std::exception_ptr worker_exc = nullptr;
                try {
                    (*fn)(tid);
                } catch (...) {
                    worker_exc = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (worker_exc && exc_slot != nullptr && has_exc_slot != nullptr &&
                    !has_exc_slot->load(std::memory_order_relaxed)) {
                    *exc_slot = worker_exc;
                    has_exc_slot->store(true, std::memory_order_release);
                }
                if (--remaining_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t max_workers_ = 1u;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(uint32_t)>* task_fn_ = nullptr;
    std::exception_ptr* first_exc_ = nullptr;
    std::atomic<bool>* has_exc_ = nullptr;
    uint64_t epoch_ = 0u;
    uint32_t active_workers_ = 0u;
    uint32_t remaining_ = 0u;
    bool stop_ = false;
    std::atomic<uint64_t> spawn_count_{0u};
    std::atomic<uint64_t> dispatch_count_{0u};
};

PersistentEcf4PackPool& global_ecf4_pack_pool() {
    static PersistentEcf4PackPool pool;
    return pool;
}

} // namespace

uint64_t ecf4_pack_pool_spawn_count() noexcept {
    return global_ecf4_pack_pool().spawn_count();
}

uint64_t ecf4_pack_pool_dispatch_count() noexcept {
    return global_ecf4_pack_pool().dispatch_count();
}

Ecf4DirectPackStats pack_ecf4_direct_to_slab_neon_u64(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_dst,
    uint8_t* s1_dst,
    uint16_t* u15_dst,
    uint64_t* sb64_dst,
    uint8_t* huff_dst,
    size_t huff_cap,
    size_t& huff_cursor,
    bool& spilled,
    std::vector<uint8_t>& spill_huff,
    uint32_t num_threads)
{
    Ecf4DirectPackStats stats{};
    if (!w_fp8 || !s8_ue8m0 || !sm4_dst || !s1_dst || !u15_dst || !sb64_dst || num_rows == 0u) {
        throw std::invalid_argument("pack_ecf4_direct_to_slab_neon_u64: null input or zero rows");
    }

    // 1,024-row (16-SB) chunks with worst-case 288 KiB scratch/chunk (max row = 9+4+256 = 269 B).
    constexpr uint32_t kChunkRows = 1024u;
    constexpr uint32_t kSbsPerChunk = kChunkRows / kEngramSbRows; // 16
    constexpr size_t kChunkMaxBytes = size_t(kChunkRows) * 272u;   // 278,528 B >= 1024 * 269 B

    const uint32_t n_chunks = (num_rows + kChunkRows - 1u) / kChunkRows;
    uint32_t n_thr = (num_threads == 0u) ? kEcf4PackDefaultThreads : num_threads;
    n_thr = std::max<uint32_t>(1u, std::min<uint32_t>(n_thr, std::min<uint32_t>(kEcf4PackMaxThreads, n_chunks)));

    // Sub-batch in <= 512 chunks (524,288 rows = 142.6 MiB anon mmap scratch, VM_INHERIT_NONE)
    // so peak transient stays strictly < 1 GiB alongside 512 MiB raw_w + 16 MiB raw_s, with ZERO libmalloc churn!
    constexpr uint32_t kMaxBatchChunks = 512u;
    const uint32_t batch_cap_chunks = std::min<uint32_t>(n_chunks, kMaxBatchChunks);
    const size_t raw_scratch_bytes = size_t(batch_cap_chunks) * kChunkMaxBytes;
    const size_t scratch_mapped_len = (raw_scratch_bytes + 16384u - 1u) & ~(size_t(16384u) - 1u);

    struct AnonScratchGuard {
        uint8_t* ptr = nullptr;
        size_t len = 0u;
        explicit AnonScratchGuard(size_t n) : len(n) {
            void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) {
                throw std::runtime_error(
                    "pack_ecf4_direct_to_slab_neon_u64: mmap scratch failed: " +
                    std::string(std::strerror(errno)));
            }
#ifdef __APPLE__
            if (::minherit(p, n, VM_INHERIT_NONE) != 0) {
                const int err = errno;
                ::munmap(p, n);
                throw std::runtime_error(
                    "pack_ecf4_direct_to_slab_neon_u64: minherit failed: " +
                    std::string(std::strerror(err)));
            }
#endif
            ptr = static_cast<uint8_t*>(p);
        }
        ~AnonScratchGuard() {
            if (ptr != nullptr && len > 0u) {
                ::munmap(ptr, len);
            }
        }
        AnonScratchGuard(const AnonScratchGuard&) = delete;
        AnonScratchGuard& operator=(const AnonScratchGuard&) = delete;
    };

    AnonScratchGuard chunk_huff(scratch_mapped_len);
    std::vector<uint32_t> chunk_len(batch_cap_chunks, 0u);
    std::vector<uint32_t> chunk_esc_rows(batch_cap_chunks, 0u);
    std::vector<uint32_t> chunk_esc_sc(batch_cap_chunks, 0u);
    std::vector<uint32_t> sb_rel(size_t(batch_cap_chunks) * kSbsPerChunk, 0u);

    uint32_t sb_idx = 0u;
    for (uint32_t c_base = 0u; c_base < n_chunks; c_base += kMaxBatchChunks) {
        const uint32_t b_chunks = std::min<uint32_t>(kMaxBatchChunks, n_chunks - c_base);
        const uint32_t b_thr = std::min<uint32_t>(n_thr, b_chunks);
        std::atomic<uint32_t> next_local{0u};

        global_ecf4_pack_pool().run(b_thr, [&](uint32_t /*tid*/) {
            while (true) {
                const uint32_t li = next_local.fetch_add(1u, std::memory_order_relaxed);
                if (li >= b_chunks) break;
                const uint32_t ci = c_base + li;
                const uint32_t r0 = ci * kChunkRows;
                const uint32_t nr = std::min<uint32_t>(kChunkRows, num_rows - r0);
                pack_chunk_ecf4_neon_u64(
                    htbl, w_fp8, s8_ue8m0, r0, nr, scale_lo, scale_hi,
                    sm4_dst, s1_dst, u15_dst,
                    chunk_huff.ptr + size_t(li) * kChunkMaxBytes,
                    sb_rel.data() + size_t(li) * kSbsPerChunk,
                    chunk_len[li], chunk_esc_rows[li], chunk_esc_sc[li]);
            }
        });

        // Phase 2: Sequential compaction of compressed Huffman stream into huff_dst (or spill_huff)
        for (uint32_t li = 0u; li < b_chunks; ++li) {
            const uint32_t ci = c_base + li;
            const uint32_t r0 = ci * kChunkRows;
            const uint32_t nr = std::min<uint32_t>(kChunkRows, num_rows - r0);
            const uint32_t chunk_sbs = (nr + kEngramSbRows - 1u) / kEngramSbRows;
            const uint64_t base_off = spilled ? uint64_t(spill_huff.size()) : uint64_t(huff_cursor);
            const uint32_t clen = chunk_len[li];
            const uint8_t* src_p = chunk_huff.ptr + size_t(li) * kChunkMaxBytes;

            for (uint32_t b = 0u; b < chunk_sbs; ++b) {
                sb64_dst[sb_idx++] = base_off + uint64_t(sb_rel[size_t(li) * kSbsPerChunk + b]);
            }
            if (!spilled && huff_dst != nullptr && huff_cursor + size_t(clen) + 64u <= huff_cap) {
                std::memcpy(huff_dst + huff_cursor, src_p, clen);
                huff_cursor += clen;
            } else {
                if (!spilled) {
                    if (huff_dst != nullptr && huff_cursor > 0u) {
                        spill_huff.assign(huff_dst, huff_dst + huff_cursor);
                    }
                    spilled = true;
                }
                spill_huff.insert(spill_huff.end(), src_p, src_p + clen);
            }
            stats.huff_bytes_written += clen;
            stats.esc_rows += chunk_esc_rows[li];
            stats.esc_scales += chunk_esc_sc[li];
        }
    }
    stats.sb_written = sb_idx;
    return stats;
}

EcfEngramPacked pack_ecf_engram_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t mode,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint32_t num_threads)
{
    if (!w_fp8 || !s8_ue8m0 || num_rows == 0u) {
        throw std::invalid_argument("pack_ecf_engram_rows: null input or zero rows");
    }
    if (mode != kEngramEcf4BitPackRam && mode != kEngramEcf8OptRam) {
        throw std::invalid_argument("pack_ecf_engram_rows: unsupported Engram codec mode");
    }

    const CanonicalHuffTable htbl = build_optimal_engram_huff_table();

    EcfEngramPacked out;
    out.num_rows = num_rows;
    out.mode = mode;
    out.scale_base_lo = scale_lo;
    out.scale_base_hi = scale_hi;
    out.huff_lut = htbl.lut;
    out.sm4_table.resize(size_t(num_rows) * 128u);
    out.scales_1bit.resize(num_rows);
    out.u15_deltas.resize(num_rows);
    const size_t num_sb = (size_t(num_rows) + kEngramSbRows - 1u) / kEngramSbRows;
    out.sb64_offsets.resize(num_sb + 1u);

    uint32_t n_thr = num_threads;
    if (n_thr == 0u) {
        n_thr = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        n_thr = std::min(n_thr, kEcf4PackDefaultThreads);
    }
    n_thr = std::max(1u, std::min(n_thr, std::min(kEcf4PackMaxThreads, num_rows)));

    // NP-11 (RT1-D1-26): Fast path for default ECF4_BitPack using live-proven pack_chunk_ecf4_neon_u64
    // + persistent 28-32T pack pool (0 bit diffs vs scalar, 0 per-call thread spawns!).
    if (mode == kEngramEcf4BitPackRam) {
        size_t huff_cursor = 0u;
        bool spilled = true; // Route directly into out.huff_stream
        out.huff_stream.reserve(size_t(num_rows) * 96u + 64u);
        const Ecf4DirectPackStats st = pack_ecf4_direct_to_slab_neon_u64(
            htbl, w_fp8, s8_ue8m0, num_rows, scale_lo, scale_hi,
            out.sm4_table.data(), out.scales_1bit.data(), out.u15_deltas.data(),
            out.sb64_offsets.data(), nullptr, 0u, huff_cursor, spilled, out.huff_stream, n_thr);
        out.sb64_offsets[num_sb] = uint64_t(out.huff_stream.size());
        out.huff_stream.resize(out.huff_stream.size() + 64u, 0u);
        out.total_scale_escapes = st.esc_scales;
        out.total_escape_rows = st.esc_rows;
        return out;
    }

    std::vector<uint8_t> row_has_esc(num_rows, 0u);
    std::vector<uint16_t> row_len(num_rows, 0u);
    std::vector<std::vector<uint8_t>> thr_bs(n_thr);
    std::vector<uint64_t> thr_esc_sc(n_thr, 0u);
    std::vector<uint64_t> thr_esc_rows(n_thr, 0u);

    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(num_rows) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(num_rows) * (t + 1u)) / n_thr);
        auto& bs = thr_bs[t];
        bs.reserve(size_t(r1 - r0) * 102u);

        uint64_t my_esc_sc = 0;
        uint64_t my_esc_rows = 0;

        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t* rw = w_fp8 + size_t(r) * 256u;
            const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
            const size_t rsm_base = size_t(r) * 128u;
            uint8_t s1b = 0u;
            uint8_t emask = 0u;
            uint8_t evals[8];
            uint32_t ecnt = 0u;
            for (uint32_t blk = 0; blk < 8u; ++blk) {
                const uint8_t sc = rs[blk];
                if (sc < 116u || sc > 123u) {
                    throw std::runtime_error(
                        "pack_ecf_engram_rows: Engram UE8M0 scale " + std::to_string(sc) +
                        " outside proven [116..123] range (RT2-D3-18 act_quant DELETE invariant)");
                }
                if (sc == scale_hi) {
                } else if (sc == scale_lo) {
                    s1b |= uint8_t(1u << blk);
                } else {
                    emask |= uint8_t(1u << blk);
                    evals[ecnt++] = sc;
                    ++my_esc_sc;
                }
            }
            out.scales_1bit[r] = s1b;
            if (emask != 0u) {
                row_has_esc[r] = 1u;
                ++my_esc_rows;
            }

            uint8_t exps[256];
            for (uint32_t i = 0; i < 256u; i += 2u) {
                const uint8_t w0 = rw[i];
                const uint8_t w1 = rw[i + 1u];
                exps[i] = (w0 >> 3) & 0xFu;
                exps[i + 1u] = (w1 >> 3) & 0xFu;
                const uint8_t n0 = uint8_t(((w0 >> 4) & 0x8u) | (w0 & 0x7u));
                const uint8_t n1 = uint8_t(((w1 >> 4) & 0x8u) | (w1 & 0x7u));
                out.sm4_table[rsm_base + (i >> 1)] = uint8_t(n0 | (n1 << 4));            }

            const size_t st = bs.size();
            if (emask != 0u) {
                bs.push_back(emask);
                for (uint32_t k = 0; k < ecnt; ++k) {
                    bs.push_back(evals[k]);
                }
            }

            uint8_t tmp[300]{};
            uint8_t hdr[7];
            uint32_t pos = 0u;
            for (uint32_t s = 0; s < 8u; ++s) {
                if (s > 0u) {
                    assert(pos <= 255u);
                    hdr[s - 1u] = uint8_t(pos);
                }
                uint32_t bb = 0u;
                int nb = 0;
                for (uint32_t i = s * 32u; i < (s + 1u) * 32u; ++i) {
                    const uint8_t e = exps[i];
                    const uint32_t cl = htbl.code_len[e];
                    bb = (bb << cl) | uint32_t(htbl.code_val[e]);
                    nb += int(cl);
                    while (nb >= 8) {
                        nb -= 8;
                        tmp[pos++] = uint8_t((bb >> nb) & 0xFFu);
                    }
                }
                if (nb > 0) {
                    tmp[pos++] = uint8_t((bb << (8 - nb)) & 0xFFu);
                }
            }
            bs.insert(bs.end(), hdr, hdr + 7u);
            bs.insert(bs.end(), tmp, tmp + pos);
            row_len[r] = uint16_t(bs.size() - st);
        }

        thr_esc_sc[t] = my_esc_sc;
        thr_esc_rows[t] = my_esc_rows;
    };

    global_ecf4_pack_pool().run(n_thr, worker);

    for (uint32_t t = 0; t < n_thr; ++t) {
        out.total_scale_escapes += thr_esc_sc[t];
        out.total_escape_rows += thr_esc_rows[t];
    }

    uint64_t tot_bytes = 0;
    for (uint32_t r = 0; r < num_rows; ++r) {
        if ((r & (kEngramSbRows - 1u)) == 0u) {
            out.sb64_offsets[r >> 6] = tot_bytes;
        }
        const uint64_t delta = tot_bytes - out.sb64_offsets[r >> 6];
        if (delta >= 32768u) {
            throw std::overflow_error("pack_ecf_engram_rows: superblock-64 delta exceeded 15 bits");
        }
        out.u15_deltas[r] = uint16_t(delta | (row_has_esc[r] ? 0x8000u : 0u));
        tot_bytes += row_len[r];
    }
    out.sb64_offsets[num_sb] = tot_bytes;

    out.huff_stream.resize(tot_bytes + 64u, 0u);
    uint64_t off = 0;
    for (uint32_t t = 0; t < n_thr; ++t) {
        if (!thr_bs[t].empty()) {
            std::memcpy(out.huff_stream.data() + off, thr_bs[t].data(), thr_bs[t].size());
            off += thr_bs[t].size();
            thr_bs[t].clear();
            thr_bs[t].shrink_to_fit();
        }
    }
    assert(off == tot_bytes);
    return out;
}

void unpack_ecf_engram_row_bf16(const EcfEngramPacked& packed, uint32_t row_id, uint16_t out_bf16[256]) {
    const uint32_t rd = uint32_t(packed.u15_deltas[row_id]);
    const bool has_esc = (rd & 0x8000u) != 0u;
    const uint64_t row_base = packed.sb64_offsets[row_id >> 6] + uint64_t(rd & 0x7FFFu);
    const uint8_t* row_ptr = packed.huff_stream.data() + row_base;
    const uint8_t s1 = packed.scales_1bit[row_id];
    const uint32_t esc_bytes = has_esc ? (1u + uint32_t(std::popcount(uint32_t(row_ptr[0])))) : 0u;
    const uint8_t* hdr_ptr = row_ptr + esc_bytes;
    const size_t sm_row_off = size_t(row_id) * 128u;
    if (sm_row_off + 128u > packed.sm4_table.size()) {
        throw std::out_of_range("unpack_ecf_engram_row_bf16: row_id exceeds sm4_table bounds");
    }

    if (packed.mode == kEngramEcf4BitPackRam) {
        const uint32_t h32 = uint32_t(hdr_ptr[0]) | (uint32_t(hdr_ptr[1]) << 8)
            | (uint32_t(hdr_ptr[2]) << 16) | (uint32_t(hdr_ptr[3]) << 24);
        const uint32_t boffs[4] = {
            0u,
            h32 & 0x3FFu,
            (h32 >> 10) & 0x7FFu,
            (h32 >> 21) & 0x7FFu
        };
        for (uint32_t s_idx = 0; s_idx < 4u; ++s_idx) {
            const uint32_t bit_off = boffs[s_idx];
            const uint8_t* bs = hdr_ptr + 4u + (bit_off >> 3);
            const uint32_t start_bit = bit_off & 7u;
            const uint32_t elem_start = s_idx * 64u;
            const size_t sm_off = sm_row_off + size_t(elem_start >> 1);
            const uint8_t sc0_u8 = decode_scale_1b_fmta_host(
                s1, has_esc, row_ptr, s_idx * 2u, packed.scale_base_lo, packed.scale_base_hi);
            const uint8_t sc1_u8 = decode_scale_1b_fmta_host(
                s1, has_esc, row_ptr, s_idx * 2u + 1u, packed.scale_base_lo, packed.scale_base_hi);

            uint32_t bitbuf = (uint32_t(bs[0]) << 24) | (uint32_t(bs[1]) << 16)
                | (uint32_t(bs[2]) << 8) | uint32_t(bs[3]);
            bitbuf <<= start_bit;
            uint32_t bpos = 4u;
            int bits_avail = 32 - int(start_bit);

            for (uint32_t i = 0; i < 64u; i += 2u) {
                const uint8_t sm_pair = packed.sm4_table[sm_off + size_t(i >> 1)];
                const uint8_t sc_u8 = (i < 32u) ? sc0_u8 : sc1_u8;
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (bits_avail < 16) {
                        bitbuf |= (uint32_t(bs[bpos++]) << (24 - bits_avail));
                        bits_avail += 8;
                        bitbuf |= (uint32_t(bs[bpos++]) << (24 - bits_avail));
                        bits_avail += 8;
                    }
                    const uint32_t peek = bitbuf >> 24;
                    const uint32_t exp4 = packed.huff_lut.sym[peek];
                    const uint32_t clen = packed.huff_lut.len[peek];
                    bitbuf <<= clen;
                    bits_avail -= int(clen);
                    const uint32_t nib = (p == 0u) ? (uint32_t(sm_pair) & 0xFu) : (uint32_t(sm_pair) >> 4);
                    const uint8_t w8 = uint8_t(((nib & 8u) << 4) | (exp4 << 3) | (nib & 7u));
                    out_bf16[elem_start + i + p] = fp8_e4m3_scaled_to_bf16_bits(w8, sc_u8);
                }
            }
        }
    } else {
        // ECF8_Opt (8 streams, 7B hdr)
        for (uint32_t s_idx = 0; s_idx < 8u; ++s_idx) {
            const uint32_t sub_off = (s_idx == 0u) ? 0u : uint32_t(hdr_ptr[s_idx - 1u]);
            const uint8_t* bs = hdr_ptr + 7u + sub_off;
            const uint32_t elem_start = s_idx * 32u;
            const size_t sm_off = sm_row_off + size_t(elem_start >> 1);
            const uint8_t sc_u8 = decode_scale_1b_fmta_host(
                s1, has_esc, row_ptr, s_idx, packed.scale_base_lo, packed.scale_base_hi);

            uint32_t bitbuf = (uint32_t(bs[0]) << 24) | (uint32_t(bs[1]) << 16)
                | (uint32_t(bs[2]) << 8) | uint32_t(bs[3]);
            uint32_t bpos = 4u;
            int bits_avail = 32;

            for (uint32_t i = 0; i < 32u; i += 2u) {
                const uint8_t sm_pair = packed.sm4_table[sm_off + size_t(i >> 1)];
                for (uint32_t p = 0; p < 2u; ++p) {
                    if (bits_avail < 16) {
                        bitbuf |= (uint32_t(bs[bpos++]) << (24 - bits_avail));
                        bits_avail += 8;
                        bitbuf |= (uint32_t(bs[bpos++]) << (24 - bits_avail));
                        bits_avail += 8;
                    }
                    const uint32_t peek = bitbuf >> 24;
                    const uint32_t exp4 = packed.huff_lut.sym[peek];
                    const uint32_t clen = packed.huff_lut.len[peek];
                    bitbuf <<= clen;
                    bits_avail -= int(clen);
                    const uint32_t nib = (p == 0u) ? (uint32_t(sm_pair) & 0xFu) : (uint32_t(sm_pair) >> 4);
                    const uint8_t w8 = uint8_t(((nib & 8u) << 4) | (exp4 << 3) | (nib & 7u));
                    out_bf16[elem_start + i + p] = fp8_e4m3_scaled_to_bf16_bits(w8, sc_u8);
                }
            }
        }
    }
}

size_t verify_ecf_engram_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const EcfEngramPacked& packed)
{
    size_t mismatches = 0;
    uint16_t decoded[256];
    for (uint32_t r = 0; r < packed.num_rows; ++r) {
        unpack_ecf_engram_row_bf16(packed, r, decoded);
        const uint8_t* rw = w_fp8 + size_t(r) * 256u;
        const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint16_t expected = fp8_e4m3_scaled_to_bf16_bits(rw[i], rs[i >> 5]);
            if (decoded[i] != expected) {
                ++mismatches;
            }
        }
    }
    return mismatches;
}

uint64_t ecf_packed_footprint_bytes(const EcfEngramPacked& packed) {
    const uint64_t stream_payload = packed.huff_stream.size() >= 64u
        ? (packed.huff_stream.size() - 64u)
        : packed.huff_stream.size();
    return packed.sm4_table.size() * sizeof(uint8_t)
        + stream_payload
        + packed.sb64_offsets.size() * sizeof(uint64_t)
        + packed.u15_deltas.size() * sizeof(uint16_t)
        + packed.scales_1bit.size() * sizeof(uint8_t);
}

Engram7SetPlan plan_engram_7set_slabs(uint32_t l1_rows, uint32_t l14_rows, double avg_bytes_per_row) {
    Engram7SetPlan plan{};
    plan.num_sets = kEngramTotalResidencySets;
    const uint32_t S = kEngramTotalResidencySets;
    plan.l1_row_bounds[0] = 0u;
    plan.l14_row_bounds[0] = 0u;
    for (uint32_t s = 1u; s < S; ++s) {
        // Align every slab boundary to kEngramSbRows (64)
        uint32_t r1 = uint32_t((uint64_t(l1_rows) * s) / S) & ~(kEngramSbRows - 1u);
        uint32_t r14 = uint32_t((uint64_t(l14_rows) * s) / S) & ~(kEngramSbRows - 1u);
        plan.l1_row_bounds[s] = r1;
        plan.l14_row_bounds[s] = r14;
    }
    plan.l1_row_bounds[S] = l1_rows;
    plan.l14_row_bounds[S] = l14_rows;

    for (uint32_t s = 0u; s < S; ++s) {
        const uint64_t rows_s =
            uint64_t(plan.l1_row_bounds[s + 1u] - plan.l1_row_bounds[s])
            + uint64_t(plan.l14_row_bounds[s + 1u] - plan.l14_row_bounds[s]);
        plan.est_set_bytes[s] = uint64_t(double(rows_s) * avg_bytes_per_row);
    }
    return plan;
}

bool HybridEngramController::promote_to_ram_if_bottleneck(
    double disk_engram_ms,
    double bottleneck_threshold_ms,
    double active_kv_gib,
    ResidencySlabPlan* plan)
{
    if (state != 2u) {
        return false; // Already in RAM mode
    }
    if (!(disk_engram_ms > bottleneck_threshold_ms) || active_kv_gib > double(kHybridEngramKvRevertGiB)) {
        return false; // Disk streaming is not a bottleneck or KV headroom too tight
    }
    if (on_promote_to_ram && !on_promote_to_ram(plan)) {
        return false;
    }
    // Shrink KV sets FIRST (9 -> 3), then attach 6 ECF4 Engram sets (1 -> 7)
    active_kv_sets = 3u;
    active_engram_sets = kEngramTotalResidencySets;
    state = 0u;
    mode = kEngramEcf4BitPackRam;
    ram_promoted_on_bottleneck = true;
    if (plan) {
        plan->unmap_before_grow_state = 0u;
        plan->mode_flags = (plan->mode_flags & ~0xFFu) | uint32_t(kEngramEcf4BitPackRam);
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            if (plan->entries[i].role == kSlabRoleEngramEcf4) {
                plan->entries[i].active_on_queue = 1u;
            }
        }
    }
    return true;
}

bool HybridEngramController::transition_to_hybrid_ssd(ResidencySlabPlan* plan) {
    if (state == 2u) {
        return false;
    }
    // Snapshot prior state so any callback failure rolls back atomically (never stuck at state=1!)
    const uint32_t prev_state = state;
    const uint32_t prev_engram_sets = active_engram_sets;
    uint32_t prev_plan_state = 0u;
    uint32_t prev_plan_mode_flags = 0u;
    uint32_t prev_active[kMaxResidencySets]{};
    if (plan) {
        prev_plan_state = plan->unmap_before_grow_state;
        prev_plan_mode_flags = plan->mode_flags;
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            prev_active[i] = plan->entries[i].active_on_queue;
        }
    }

    // Phase 1: Un-map-Before-Grow — MUST detach 6 Engram sets (7 -> 1) BEFORE growing KV (3 -> 9)
    state = 1u;
    active_engram_sets = 1u;
    if (plan) {
        plan->unmap_before_grow_state = 1u;
        uint32_t engram_seen = 0u;
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            if (plan->entries[i].role == kSlabRoleEngramEcf4) {
                if (engram_seen > 0u) {
                    plan->entries[i].active_on_queue = 0u;
                }
                ++engram_seen;
            }
        }
    }
    if (on_transition_to_hybrid_ssd && !on_transition_to_hybrid_ssd(plan)) {
        // Atomic rollback to prior state (never leave stuck at state=1!)
        state = prev_state;
        active_engram_sets = prev_engram_sets;
        if (plan) {
            plan->unmap_before_grow_state = prev_plan_state;
            plan->mode_flags = prev_plan_mode_flags;
            for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
                plan->entries[i].active_on_queue = prev_active[i];
            }
        }
        return false;
    }
    // Phase 2: Now safe to grow KV sets (3 -> 9) while staying <= 25 <= 32 sets!
    state = 2u;
    mode = kEngramHybridSsd;
    active_kv_sets = 9u;
    if (plan) {
        plan->unmap_before_grow_state = 2u;
        plan->mode_flags = (plan->mode_flags & ~0xFFu) | uint32_t(kEngramHybridSsd);
    }
    return true;
}

bool HybridEngramController::update_kv_usage_gib(double active_kv_gib, ResidencySlabPlan* plan) {
    if (state == 0u && active_kv_gib > double(kHybridEngramKvTriggerGiB)) {
        return transition_to_hybrid_ssd(plan);
    }
    if (state == 2u && ram_promoted_on_bottleneck && active_kv_gib <= double(kHybridEngramKvRevertGiB)) {
        // Re-promote ONLY if RAM promotion was previously activated due to a measured disk bottleneck
        if (on_promote_to_ram && !on_promote_to_ram(plan)) {
            return false;
        }
        active_kv_sets = 3u;
        active_engram_sets = kEngramTotalResidencySets;
        state = 0u;
        mode = kEngramEcf4BitPackRam;
        if (plan) {
            plan->unmap_before_grow_state = 0u;
            plan->mode_flags = (plan->mode_flags & ~0xFFu) | uint32_t(kEngramEcf4BitPackRam);
            for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
                if (plan->entries[i].role == kSlabRoleEngramEcf4) {
                    plan->entries[i].active_on_queue = 1u;
                }
            }
        }
        return true;
    }
    return false;
}

} // namespace omlx::v41::codecs
