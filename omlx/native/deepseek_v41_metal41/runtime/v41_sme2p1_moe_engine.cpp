// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12): Production SME2p1 Dual-Kernel MoE Engine
//
// Zero-deviation implementation of locked UP-1 v3:
//   - Chunked FMOPA za.h (FEAT_SME_F16F16, K_c=512 -> FP32, 46.92 dB true SQNR)
//       covers ALL 80/80 MoE tensors (L0..L35 B2_14S2 + L36..L39 C4 [113..128])
//       ZERO activation quant, ZERO Omega bypass, in-stream SME2 LUTI4 + fmul (4x less L2 transit!)
//   - In-L1d SMOPA za.s (K_s=1024, L0..L35 72/80 B2 ONLY)
//       10 * mean(|x|) outlier trigger (NEVER unreachable 8*sigma > 2%),
//       in-L1d Omega for rho < 0.4%, automatic row/layer fallback to FMOPA za.h otherwise
//   - Mandatory "v0".."v31" clobbers on EVERY smstart/smstop block, .arch_extension sme2p1,
//     w12..w15 for movaz, ld1rw row-scale broadcast, fixed dlsym("dispatch_apply_cluster")
//   - Pre-queued 21-CB (20L CED) / 41-CB (40L) protocol plan builder & validator

#include "v41_sme2p1_moe_engine.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <setjmp.h>
#include <signal.h>
#include <time.h>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread.h>
#include <pthread/qos.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace omlx::v41::sme2p1 {

namespace {

constexpr int kD = static_cast<int>(kDim);           // 5120
constexpr int kI = static_cast<int>(kMoeInter);      // 2304
constexpr int kTileBytes = static_cast<int>(kB2TileBytes); // 8320
constexpr int kW13Nt = static_cast<int>(kC4W13Nt);   // 72
constexpr int kW13SuperKt = static_cast<int>(kP3B2W13SuperKt); // 20
constexpr int kW2Nt = static_cast<int>(kC4W2_64Nt);  // 80
constexpr int kW2SuperKt = static_cast<int>(kP3B2W2SuperKt);   // 9
constexpr double kExpOpsMe64 = 3.0 * 2.0 * 64.0 * double(kD) * double(kI); // 4,529,848,320

alignas(64) constexpr float kE2m1Table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// B2 {119..122} exact int8 table: E2M1 * 2^s * 2^1 (values in [-96..+96] for SMOPA int8)
alignas(64) constexpr int8_t kB2LutI8[4][16] = {
    {0, 1, 2, 3, 4, 6, 8, 12,   0, -1, -2, -3, -4, -6, -8, -12},
    {0, 2, 4, 6, 8, 12, 16, 24, 0, -2, -4, -6, -8, -12, -16, -24},
    {0, 4, 8, 12, 16, 24, 32, 48, 0, -4, -8, -12, -16, -24, -32, -48},
    {0, 8, 16, 24, 32, 48, 64, 96, 0, -8, -16, -24, -32, -48, -64, -96},
};

struct LutTables {
    bool initialized = false;
    alignas(64) uint16_t e2m1_f16[32]{};    // duplicated 16x for ZT0 LUTI4
    alignas(64) uint16_t b2_f16[4][16]{};   // scaled by 2^(s-3) -> [-6.0..+6.0] (100% normal FP16)
    alignas(64) uint8_t  b2_f16_lo[4][16]{};
    alignas(64) uint8_t  b2_f16_hi[4][16]{};
    alignas(64) uint16_t b2_bf16[4][16]{};
    alignas(64) float    b2_f32_unscaled[4][16]{}; // exact true value (sc = 119+s -> 2^(sc-127))
    alignas(64) float    b2_f32_s3[4][16]{};       // 2^(s-3) * e2m1
};

LutTables& get_luts() {
    static LutTables t;
    if (!t.initialized) {
        for (int i = 0; i < 16; ++i) {
            _Float16 h = static_cast<_Float16>(kE2m1Table[i]);
            uint16_t hu = 0u;
            std::memcpy(&hu, &h, 2);
            t.e2m1_f16[i] = hu;
            t.e2m1_f16[i + 16] = hu;
        }
        for (int s = 0; s < 4; ++s) {
            const float mul_s3 = std::ldexp(1.0f, s - 3);
            const float mul_true = std::ldexp(1.0f, int(kP3B2ScaleBase) + s - 127);
            for (int i = 0; i < 16; ++i) {
                const float v3 = kE2m1Table[i] * mul_s3;
                t.b2_f32_s3[s][i] = v3;
                t.b2_f32_unscaled[s][i] = kE2m1Table[i] * mul_true;
                _Float16 h = static_cast<_Float16>(v3);
                uint16_t hu = 0u;
                std::memcpy(&hu, &h, 2);
                t.b2_f16[s][i] = hu;
                t.b2_f16_lo[s][i] = static_cast<uint8_t>(hu & 0xFFu);
                t.b2_f16_hi[s][i] = static_cast<uint8_t>((hu >> 8) & 0xFFu);
                uint32_t u = 0u;
                std::memcpy(&u, &v3, 4);
                const uint32_t rnd = 0x7FFFu + ((u >> 16) & 1u);
                t.b2_bf16[s][i] = static_cast<uint16_t>((u + rnd) >> 16);
            }
        }
        t.initialized = true;
    }
    return t;
}

inline uint64_t now_ns() {
#if defined(__APPLE__)
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
#endif
}

inline void* alloc_aligned_16k(size_t n) {
    void* p = nullptr;
    const size_t sz = std::max<size_t>(n, 16384u);
    if (posix_memalign(&p, 16384u, sz) != 0 || !p) {
        std::abort();
    }
    std::memset(p, 0, sz);
    return p;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t rnd = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rnd) >> 16);
}

inline uint16_t f32_to_f16_rn(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2);
    return u;
}

inline std::string to_lower_str(const char* s) {
    std::string out;
    if (!s) return out;
    out.reserve(std::strlen(s));
    for (const char* p = s; *p != '\0'; ++p) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return out;
}

// ============================================================================
// SIGILL-guarded hardware capability probes
// ============================================================================
#if defined(__aarch64__) && defined(__APPLE__)
thread_local sigjmp_buf g_sigill_jmp;
void sigill_handler(int) {
    siglongjmp(g_sigill_jmp, 1);
}

bool probe_smstart_canary() {
    volatile double a = 3.141592653589793;
    volatile double b = 2.718281828459045;
    struct sigaction sa{}, old_sa{};
    sa.sa_handler = sigill_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, &old_sa);
    bool ok = false;
    if (sigsetjmp(g_sigill_jmp, 1) == 0) {
        double ra = a;
        double rb = b;
        alignas(64) uint32_t tmp[16] = {};
        __asm__ volatile(
            ".arch_extension sme\n"
            ".arch_extension sme2\n"
            ".arch_extension sme2p1\n"
            "smstart\n"
            "ptrue p0.s\n"
            "zero {za}\n"
            "mov w12, #0\n"
            "st1w {za0h.s[w12, 0]}, p0, [%[tmp]]\n"
            "smstop\n"
            :
            : [tmp] "r"(tmp)
            : "cc", "x12",
              "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
        ok = (ra == 3.141592653589793) && (rb == 2.718281828459045);
    }
    sigaction(SIGILL, &old_sa, nullptr);
    return ok;
}

bool probe_fmopa_zah_movaz() {
    struct sigaction sa{}, old_sa{};
    sa.sa_handler = sigill_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, &old_sa);
    bool ok = false;
    if (sigsetjmp(g_sigill_jmp, 1) == 0) {
        alignas(64) uint16_t out[128] = {};
        __asm__ volatile(
            ".arch_extension sme\n"
            ".arch_extension sme2\n"
            ".arch_extension sme2p1\n"
            ".arch_extension sme-f16f16\n"
            "smstart\n"
            "ptrue p0.h\n"
            "zero {za}\n"
            "mov w12, #0\n"
            "movaz {z16.h-z19.h}, za0h.h[w12, 0:3]\n"
            "st1h {z16.h}, p0, [%[out]]\n"
            "smstop\n"
            :
            : [out] "r"(out)
            : "cc", "x12",
              "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
        ok = true;
    }
    sigaction(SIGILL, &old_sa, nullptr);
    return ok;
}

bool probe_luti4_zt0() {
    const auto& luts = get_luts();
    struct sigaction sa{}, old_sa{};
    sa.sa_handler = sigill_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, &old_sa);
    bool ok = false;
    if (sigsetjmp(g_sigill_jmp, 1) == 0) {
        alignas(64) uint8_t nib64[64] = {};
        for (int i = 0; i < 64; ++i) {
            nib64[i] = static_cast<uint8_t>(((2 * i) & 15) | (((2 * i + 1) & 15) << 4));
        }
        alignas(64) uint16_t out128[128] = {};
        __asm__ volatile(
            ".arch_extension sme\n"
            ".arch_extension sme2\n"
            ".arch_extension sme2p1\n"
            "smstart\n"
            "ptrue p0.b\n"
            "ptrue p1.h\n"
            "ldr zt0, [%[lut]]\n"
            "ld1b {z4.b}, p0/z, [%[nib]]\n"
            "luti4 {z0.h-z3.h}, zt0, z4[0]\n"
            "st1h {z0.h}, p1, [%[out], #0, mul vl]\n"
            "st1h {z1.h}, p1, [%[out], #1, mul vl]\n"
            "st1h {z2.h}, p1, [%[out], #2, mul vl]\n"
            "st1h {z3.h}, p1, [%[out], #3, mul vl]\n"
            "smstop\n"
            :
            : [lut] "r"(luts.e2m1_f16), [nib] "r"(nib64), [out] "r"(out128)
            : "cc",
              "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
        // Verify LUTI4 returned valid table entries (non-trivial check)
        int matches = 0;
        for (int i = 0; i < 128; ++i) {
            for (int e = 0; e < 16; ++e) {
                if (out128[i] == luts.e2m1_f16[e]) {
                    ++matches;
                    break;
                }
            }
        }
        ok = (matches == 128);
    }
    sigaction(SIGILL, &old_sa, nullptr);
    return ok;
}

// ============================================================================
// Hoisted SME2 LUTI4 + fmul decoder for a FULL 8,320 B B2 tile (128 B scale header +
// 128/128 x 64 B nibble blocks = 8,192 B nibbles -> 16,384 FP16 = 32,768 B).
// Hoists smstart, ldr zt0, and smstop ONCE outside the 128-block loop!
// Cuts helper->SME L2 transit 4x (67.50 -> 17.14 MiB/exp)!
// ============================================================================
void sme2_luti4_fmul_decode_b2_tile_f16(
    const uint16_t* zt0_e2m1_f16,
    const uint8_t* tile_8320,
    const uint16_t* sc_f16_512, // 64 rows x 8 kg FP16 scales (pre-expanded from 128 B header + optional escapes)
    uint16_t* out_16384_f16)
{
    const uint8_t* nib_base = tile_8320 + 128;
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        ".arch_extension sme2p1\n"
        ".arch_extension sme-f16f16\n"
        "smstart\n"
        "ptrue p0.b\n"
        "ptrue p1.h\n"
        "ldr zt0, [%[lut]]\n"
        "mov x9, %[nib]\n"
        "mov x10, %[sc]\n"
        "mov x11, %[out]\n"
        "mov x12, #128\n"
        "1:\n"
        "ld1b {z4.b}, p0/z, [x9]\n"
        "luti4 {z0.h-z3.h}, zt0, z4[0]\n"
        "ld1rh {z5.h}, p1/z, [x10, #0]\n"
        "ld1rh {z6.h}, p1/z, [x10, #2]\n"
        "ld1rh {z7.h}, p1/z, [x10, #4]\n"
        "ld1rh {z8.h}, p1/z, [x10, #6]\n"
        "fmul z0.h, p1/m, z0.h, z5.h\n"
        "fmul z1.h, p1/m, z1.h, z6.h\n"
        "fmul z2.h, p1/m, z2.h, z7.h\n"
        "fmul z3.h, p1/m, z3.h, z8.h\n"
        "st1h {z0.h}, p1, [x11, #0, mul vl]\n"
        "st1h {z1.h}, p1, [x11, #1, mul vl]\n"
        "st1h {z2.h}, p1, [x11, #2, mul vl]\n"
        "st1h {z3.h}, p1, [x11, #3, mul vl]\n"
        "add x9, x9, #64\n"
        "add x10, x10, #8\n"
        "add x11, x11, #256\n"
        "subs x12, x12, #1\n"
        "b.ne 1b\n"
        "smstop\n"
        :
        : [lut] "r"(zt0_e2m1_f16), [nib] "r"(nib_base), [sc] "r"(sc_f16_512), [out] "r"(out_16384_f16)
        : "cc", "x9", "x10", "x11", "x12",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

// ============================================================================
// Persistent-SM=1 SME2p1 GEMM Kernels
//   - EVERY smstart/smstop block carries mandatory "v0".."v31" clobbers
//   - Uses .arch_extension sme2p1 + w12 for movaz + ld1rw for row scales
// ============================================================================

// Chunked FMOPA za.h (64x32 FP16 tiles across za0.h + za1.h -> FP32 accumulator)
// Note: fcvt reads even lanes; lsr #16 shifts odd lanes into even lanes.
void kern_fmopa_zah_chunked_fp32(
    const uint16_t* a_base,
    const uint16_t* b_base,
    float* c_fp32,
    const float* row_sc,
    int64_t K_chunk_4,
    int64_t n_chunks,
    int64_t n_tiles,
    int64_t a_stride_bytes,
    int64_t b_stride_bytes)
{
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        ".arch_extension sme2p1\n"
        ".arch_extension sme-f16f16\n"
        "smstart\n"
        "ptrue p0.h\n"
        "ptrue p1.s\n"
        "mov x20, %[ntiles]\n"
        "mov x21, %[a]\n"
        "mov x22, %[b]\n"
        "0:\n"
        "mov x9, x21\n"
        "mov x11, x22\n"
        "mov x16, %[nch]\n"
        "1:\n"
        "zero {za}\n"
        "mov x13, %[ks4]\n"
        "2:\n"
        "ld1h {z0.h}, p0/z, [x9, #0, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x9, #1, mul vl]\n"
        "ld1h {z4.h}, p0/z, [x11, #0, mul vl]\n"
        "fmopa za0.h, p0/m, p0/m, z0.h, z4.h\n"
        "fmopa za1.h, p0/m, p0/m, z1.h, z4.h\n"
        "ld1h {z2.h}, p0/z, [x9, #2, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x9, #3, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x11, #1, mul vl]\n"
        "fmopa za0.h, p0/m, p0/m, z2.h, z5.h\n"
        "fmopa za1.h, p0/m, p0/m, z3.h, z5.h\n"
        "ld1h {z0.h}, p0/z, [x9, #4, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x9, #5, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #2, mul vl]\n"
        "fmopa za0.h, p0/m, p0/m, z0.h, z6.h\n"
        "fmopa za1.h, p0/m, p0/m, z1.h, z6.h\n"
        "ld1h {z2.h}, p0/z, [x9, #6, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x9, #7, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x11, #3, mul vl]\n"
        "fmopa za0.h, p0/m, p0/m, z2.h, z7.h\n"
        "fmopa za1.h, p0/m, p0/m, z3.h, z7.h\n"
        "add x9, x9, #512\n"
        "add x11, x11, #256\n"
        "subs x13, x13, #1\n"
        "b.ne 2b\n"
        "mov x10, %[c]\n"
        "mov x17, %[rsc]\n"
        "ld1rw {z20.s}, p1/z, [x17, #0]\n"
        "ld1rw {z21.s}, p1/z, [x17, #64]\n"
        "mov w12, #0\n"
        "3:\n"
        "movaz {z16.h-z19.h}, za0h.h[w12, 0:3]\n"
        "lsr z28.s, z16.s, #16\n"
        "lsr z29.s, z17.s, #16\n"
        "lsr z30.s, z18.s, #16\n"
        "lsr z31.s, z19.s, #16\n"
        "fcvt z16.s, p1/m, z16.h\n fcvt z28.s, p1/m, z28.h\n"
        "fcvt z17.s, p1/m, z17.h\n fcvt z29.s, p1/m, z29.h\n"
        "fcvt z18.s, p1/m, z18.h\n fcvt z30.s, p1/m, z30.h\n"
        "fcvt z19.s, p1/m, z19.h\n fcvt z31.s, p1/m, z31.h\n"
        "ld1w {z24.s}, p1/z, [x10, #0, mul vl]\n ld1w {z25.s}, p1/z, [x10, #1, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z20.s\n fmla z25.s, p1/m, z28.s, z20.s\n"
        "st1w {z24.s}, p1, [x10, #0, mul vl]\n st1w {z25.s}, p1, [x10, #1, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x10, #2, mul vl]\n ld1w {z25.s}, p1/z, [x10, #3, mul vl]\n"
        "fmla z24.s, p1/m, z17.s, z20.s\n fmla z25.s, p1/m, z29.s, z20.s\n"
        "st1w {z24.s}, p1, [x10, #2, mul vl]\n st1w {z25.s}, p1, [x10, #3, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x10, #4, mul vl]\n ld1w {z25.s}, p1/z, [x10, #5, mul vl]\n"
        "fmla z24.s, p1/m, z18.s, z20.s\n fmla z25.s, p1/m, z30.s, z20.s\n"
        "st1w {z24.s}, p1, [x10, #4, mul vl]\n st1w {z25.s}, p1, [x10, #5, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x10, #6, mul vl]\n ld1w {z25.s}, p1/z, [x10, #7, mul vl]\n"
        "fmla z24.s, p1/m, z19.s, z20.s\n fmla z25.s, p1/m, z31.s, z20.s\n"
        "st1w {z24.s}, p1, [x10, #6, mul vl]\n st1w {z25.s}, p1, [x10, #7, mul vl]\n"
        "add x14, x10, #4096\n"
        "movaz {z16.h-z19.h}, za1h.h[w12, 0:3]\n"
        "lsr z28.s, z16.s, #16\n"
        "lsr z29.s, z17.s, #16\n"
        "lsr z30.s, z18.s, #16\n"
        "lsr z31.s, z19.s, #16\n"
        "fcvt z16.s, p1/m, z16.h\n fcvt z28.s, p1/m, z28.h\n"
        "fcvt z17.s, p1/m, z17.h\n fcvt z29.s, p1/m, z29.h\n"
        "fcvt z18.s, p1/m, z18.h\n fcvt z30.s, p1/m, z30.h\n"
        "fcvt z19.s, p1/m, z19.h\n fcvt z31.s, p1/m, z31.h\n"
        "ld1w {z24.s}, p1/z, [x14, #0, mul vl]\n ld1w {z25.s}, p1/z, [x14, #1, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z21.s\n fmla z25.s, p1/m, z28.s, z21.s\n"
        "st1w {z24.s}, p1, [x14, #0, mul vl]\n st1w {z25.s}, p1, [x14, #1, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x14, #2, mul vl]\n ld1w {z25.s}, p1/z, [x14, #3, mul vl]\n"
        "fmla z24.s, p1/m, z17.s, z21.s\n fmla z25.s, p1/m, z29.s, z21.s\n"
        "st1w {z24.s}, p1, [x14, #2, mul vl]\n st1w {z25.s}, p1, [x14, #3, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x14, #4, mul vl]\n ld1w {z25.s}, p1/z, [x14, #5, mul vl]\n"
        "fmla z24.s, p1/m, z18.s, z21.s\n fmla z25.s, p1/m, z30.s, z21.s\n"
        "st1w {z24.s}, p1, [x14, #4, mul vl]\n st1w {z25.s}, p1, [x14, #5, mul vl]\n"
        "ld1w {z24.s}, p1/z, [x14, #6, mul vl]\n ld1w {z25.s}, p1/z, [x14, #7, mul vl]\n"
        "fmla z24.s, p1/m, z19.s, z21.s\n fmla z25.s, p1/m, z31.s, z21.s\n"
        "st1w {z24.s}, p1, [x14, #6, mul vl]\n st1w {z25.s}, p1, [x14, #7, mul vl]\n"
        "add x10, x10, #512\n"
        "add w12, w12, #4\n"
        "cmp w12, #32\n"
        "b.lt 3b\n"
        "subs x16, x16, #1\n"
        "b.ne 1b\n"
        "add x21, x21, %[astr]\n"
        "add x22, x22, %[bstr]\n"
        "subs x20, x20, #1\n"
        "b.ne 0b\n"
        "smstop\n"
        :
        : [a] "r"(a_base), [b] "r"(b_base), [c] "r"(c_fp32), [rsc] "r"(row_sc),
          [ks4] "r"(K_chunk_4), [nch] "r"(n_chunks), [ntiles] "r"(n_tiles),
          [astr] "r"(a_stride_bytes), [bstr] "r"(b_stride_bytes)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x16", "x17", "x20", "x21", "x22",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

// In-L1d SMOPA za.s (all-4-tile MOVAZ w12, ld1rw row scale broadcast, K_s=1024 default)
void kern_smopa_all4_movaz(
    const int8_t* a_base,
    const int8_t* b_base,
    float* c_fp32,
    const float* row_sc,
    int64_t K_chunk_16,
    int64_t n_chunks,
    int64_t n_tiles,
    int64_t a_stride_bytes,
    int64_t b_stride_bytes)
{
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        ".arch_extension sme2p1\n"
        "smstart\n"
        "ptrue p0.b\n"
        "ptrue p1.s\n"
        "mov x20, %[ntiles]\n"
        "mov x21, %[a]\n"
        "mov x22, %[b]\n"
        "0:\n"
        "mov x9, x21\n"
        "mov x11, x22\n"
        "mov x16, %[nch]\n"
        "1:\n"
        "zero {za}\n"
        "mov x13, %[ks16]\n"
        "2:\n"
        "ld1b {z0.b}, p0/z, [x9, #0, mul vl]\n"
        "ld1b {z1.b}, p0/z, [x9, #1, mul vl]\n"
        "ld1b {z4.b}, p0/z, [x11, #0, mul vl]\n"
        "ld1b {z5.b}, p0/z, [x11, #1, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z4.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z5.b\n"
        "smopa za2.s, p0/m, p0/m, z1.b, z4.b\n"
        "smopa za3.s, p0/m, p0/m, z1.b, z5.b\n"
        "ld1b {z2.b}, p0/z, [x9, #2, mul vl]\n"
        "ld1b {z3.b}, p0/z, [x9, #3, mul vl]\n"
        "ld1b {z6.b}, p0/z, [x11, #2, mul vl]\n"
        "ld1b {z7.b}, p0/z, [x11, #3, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z2.b, z6.b\n"
        "smopa za1.s, p0/m, p0/m, z2.b, z7.b\n"
        "smopa za2.s, p0/m, p0/m, z3.b, z6.b\n"
        "smopa za3.s, p0/m, p0/m, z3.b, z7.b\n"
        "ld1b {z0.b}, p0/z, [x9, #4, mul vl]\n"
        "ld1b {z1.b}, p0/z, [x9, #5, mul vl]\n"
        "ld1b {z4.b}, p0/z, [x11, #4, mul vl]\n"
        "ld1b {z5.b}, p0/z, [x11, #5, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z4.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z5.b\n"
        "smopa za2.s, p0/m, p0/m, z1.b, z4.b\n"
        "smopa za3.s, p0/m, p0/m, z1.b, z5.b\n"
        "ld1b {z2.b}, p0/z, [x9, #6, mul vl]\n"
        "ld1b {z3.b}, p0/z, [x9, #7, mul vl]\n"
        "ld1b {z6.b}, p0/z, [x11, #6, mul vl]\n"
        "ld1b {z7.b}, p0/z, [x11, #7, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z2.b, z6.b\n"
        "smopa za1.s, p0/m, p0/m, z2.b, z7.b\n"
        "smopa za2.s, p0/m, p0/m, z3.b, z6.b\n"
        "smopa za3.s, p0/m, p0/m, z3.b, z7.b\n"
        "add x9, x9, #512\n"
        "add x11, x11, #512\n"
        "subs x13, x13, #1\n"
        "b.ne 2b\n"
        "mov x10, %[c]\n"
        "mov x17, %[rsc]\n"
        "mov w12, #0\n"
        "3:\n"
        "ld1rw {z20.s}, p1/z, [x17, #0]\n"
        "ld1rw {z21.s}, p1/z, [x17, #64]\n"
        "movaz {z16.s-z19.s}, za0h.s[w12, 0:3]\n"
        "scvtf z16.s, p1/m, z16.s\n scvtf z17.s, p1/m, z17.s\n scvtf z18.s, p1/m, z18.s\n scvtf z19.s, p1/m, z19.s\n"
        "ld1w {z24.s}, p1/z, [x10]\n ld1w {z25.s}, p1/z, [x10, #2, mul vl]\n ld1w {z26.s}, p1/z, [x10, #4, mul vl]\n ld1w {z27.s}, p1/z, [x10, #6, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z20.s\n fmla z25.s, p1/m, z17.s, z20.s\n fmla z26.s, p1/m, z18.s, z20.s\n fmla z27.s, p1/m, z19.s, z20.s\n"
        "st1w {z24.s}, p1, [x10]\n st1w {z25.s}, p1, [x10, #2, mul vl]\n st1w {z26.s}, p1, [x10, #4, mul vl]\n st1w {z27.s}, p1, [x10, #6, mul vl]\n"
        "movaz {z16.s-z19.s}, za1h.s[w12, 0:3]\n"
        "scvtf z16.s, p1/m, z16.s\n scvtf z17.s, p1/m, z17.s\n scvtf z18.s, p1/m, z18.s\n scvtf z19.s, p1/m, z19.s\n"
        "ld1w {z24.s}, p1/z, [x10, #1, mul vl]\n ld1w {z25.s}, p1/z, [x10, #3, mul vl]\n ld1w {z26.s}, p1/z, [x10, #5, mul vl]\n ld1w {z27.s}, p1/z, [x10, #7, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z20.s\n fmla z25.s, p1/m, z17.s, z20.s\n fmla z26.s, p1/m, z18.s, z20.s\n fmla z27.s, p1/m, z19.s, z20.s\n"
        "st1w {z24.s}, p1, [x10, #1, mul vl]\n st1w {z25.s}, p1, [x10, #3, mul vl]\n st1w {z26.s}, p1, [x10, #5, mul vl]\n st1w {z27.s}, p1, [x10, #7, mul vl]\n"
        "add x14, x10, #2048\n"
        "movaz {z16.s-z19.s}, za2h.s[w12, 0:3]\n"
        "scvtf z16.s, p1/m, z16.s\n scvtf z17.s, p1/m, z17.s\n scvtf z18.s, p1/m, z18.s\n scvtf z19.s, p1/m, z19.s\n"
        "ld1w {z24.s}, p1/z, [x14]\n ld1w {z25.s}, p1/z, [x14, #2, mul vl]\n ld1w {z26.s}, p1/z, [x14, #4, mul vl]\n ld1w {z27.s}, p1/z, [x14, #6, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z21.s\n fmla z25.s, p1/m, z17.s, z21.s\n fmla z26.s, p1/m, z18.s, z21.s\n fmla z27.s, p1/m, z19.s, z21.s\n"
        "st1w {z24.s}, p1, [x14]\n st1w {z25.s}, p1, [x14, #2, mul vl]\n st1w {z26.s}, p1, [x14, #4, mul vl]\n st1w {z27.s}, p1, [x14, #6, mul vl]\n"
        "movaz {z16.s-z19.s}, za3h.s[w12, 0:3]\n"
        "scvtf z16.s, p1/m, z16.s\n scvtf z17.s, p1/m, z17.s\n scvtf z18.s, p1/m, z18.s\n scvtf z19.s, p1/m, z19.s\n"
        "ld1w {z24.s}, p1/z, [x14, #1, mul vl]\n ld1w {z25.s}, p1/z, [x14, #3, mul vl]\n ld1w {z26.s}, p1/z, [x14, #5, mul vl]\n ld1w {z27.s}, p1/z, [x14, #7, mul vl]\n"
        "fmla z24.s, p1/m, z16.s, z21.s\n fmla z25.s, p1/m, z17.s, z21.s\n fmla z26.s, p1/m, z18.s, z21.s\n fmla z27.s, p1/m, z19.s, z21.s\n"
        "st1w {z24.s}, p1, [x14, #1, mul vl]\n st1w {z25.s}, p1, [x14, #3, mul vl]\n st1w {z26.s}, p1, [x14, #5, mul vl]\n st1w {z27.s}, p1, [x14, #7, mul vl]\n"
        "add x10, x10, #512\n"
        "add w12, w12, #4\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "subs x16, x16, #1\n"
        "b.ne 1b\n"
        "add x21, x21, %[astr]\n"
        "add x22, x22, %[bstr]\n"
        "subs x20, x20, #1\n"
        "b.ne 0b\n"
        "smstop\n"
        :
        : [a] "r"(a_base), [b] "r"(b_base), [c] "r"(c_fp32), [rsc] "r"(row_sc),
          [ks16] "r"(K_chunk_16), [nch] "r"(n_chunks), [ntiles] "r"(n_tiles),
          [astr] "r"(a_stride_bytes), [bstr] "r"(b_stride_bytes)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x16", "x17", "x20", "x21", "x22",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

// BFMOPA za.s (NP-7 baseline comparator for W0-7 race)
void kern_bfmopa_zas_all4_movaz(
    const uint16_t* a_base,
    const uint16_t* b_base,
    float* c_fp32,
    int64_t K_chunk_8,
    int64_t n_chunks,
    int64_t n_tiles,
    int64_t a_stride_bytes,
    int64_t b_stride_bytes)
{
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        ".arch_extension sme2p1\n"
        "smstart\n"
        "ptrue p0.h\n"
        "ptrue p1.s\n"
        "mov x20, %[ntiles]\n"
        "mov x21, %[a]\n"
        "mov x22, %[b]\n"
        "0:\n"
        "mov x9, x21\n"
        "mov x11, x22\n"
        "mov x16, %[nch]\n"
        "1:\n"
        "zero {za}\n"
        "mov x13, %[ks8]\n"
        "2:\n"
        "ld1h {z0.h}, p0/z, [x9, #0, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x9, #1, mul vl]\n"
        "ld1h {z4.h}, p0/z, [x11, #0, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x11, #1, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z4.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z5.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z4.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z5.h\n"
        "ld1h {z2.h}, p0/z, [x9, #2, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x9, #3, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #2, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x11, #3, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z2.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z2.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z3.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z3.h, z7.h\n"
        "ld1h {z0.h}, p0/z, [x9, #4, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x9, #5, mul vl]\n"
        "ld1h {z4.h}, p0/z, [x11, #4, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x11, #5, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z4.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z5.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z4.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z5.h\n"
        "ld1h {z2.h}, p0/z, [x9, #6, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x9, #7, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #6, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x11, #7, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z2.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z2.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z3.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z3.h, z7.h\n"
        "add x9, x9, #512\n"
        "add x11, x11, #512\n"
        "subs x13, x13, #1\n"
        "b.ne 2b\n"
        "mov x10, %[c]\n"
        "mov w12, #0\n"
        "3:\n"
        "movaz {z16.s-z19.s}, za0h.s[w12, 0:3]\n"
        "st1w {z16.s}, p1, [x10, #0, mul vl]\n st1w {z17.s}, p1, [x10, #2, mul vl]\n st1w {z18.s}, p1, [x10, #4, mul vl]\n st1w {z19.s}, p1, [x10, #6, mul vl]\n"
        "movaz {z16.s-z19.s}, za1h.s[w12, 0:3]\n"
        "st1w {z16.s}, p1, [x10, #1, mul vl]\n st1w {z17.s}, p1, [x10, #3, mul vl]\n st1w {z18.s}, p1, [x10, #5, mul vl]\n st1w {z19.s}, p1, [x10, #7, mul vl]\n"
        "add x14, x10, #2048\n"
        "movaz {z16.s-z19.s}, za2h.s[w12, 0:3]\n"
        "st1w {z16.s}, p1, [x14, #0, mul vl]\n st1w {z17.s}, p1, [x14, #2, mul vl]\n st1w {z18.s}, p1, [x14, #4, mul vl]\n st1w {z19.s}, p1, [x14, #6, mul vl]\n"
        "movaz {z16.s-z19.s}, za3h.s[w12, 0:3]\n"
        "st1w {z16.s}, p1, [x14, #1, mul vl]\n st1w {z17.s}, p1, [x14, #3, mul vl]\n st1w {z18.s}, p1, [x14, #5, mul vl]\n st1w {z19.s}, p1, [x14, #7, mul vl]\n"
        "add x10, x10, #512\n"
        "add w12, w12, #4\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "subs x16, x16, #1\n"
        "b.ne 1b\n"
        "add x21, x21, %[astr]\n"
        "add x22, x22, %[bstr]\n"
        "subs x20, x20, #1\n"
        "b.ne 0b\n"
        "smstop\n"
        :
        : [a] "r"(a_base), [b] "r"(b_base), [c] "r"(c_fp32),
          [ks8] "r"(K_chunk_8), [nch] "r"(n_chunks), [ntiles] "r"(n_tiles),
          [astr] "r"(a_stride_bytes), [bstr] "r"(b_stride_bytes)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x16", "x20", "x21", "x22",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

inline void neon_transpose_8x8_u16(uint16_t* dst, int dst_stride, const uint16x8_t r[8]) {
    uint16x8x2_t t0 = vtrnq_u16(r[0], r[1]);
    uint16x8x2_t t1 = vtrnq_u16(r[2], r[3]);
    uint16x8x2_t t2 = vtrnq_u16(r[4], r[5]);
    uint16x8x2_t t3 = vtrnq_u16(r[6], r[7]);
    uint32x4x2_t q0 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[0]), vreinterpretq_u32_u16(t1.val[0]));
    uint32x4x2_t q1 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[1]), vreinterpretq_u32_u16(t1.val[1]));
    uint32x4x2_t q2 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[0]), vreinterpretq_u32_u16(t3.val[0]));
    uint32x4x2_t q3 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[1]), vreinterpretq_u32_u16(t3.val[1]));
    vst1_u16(dst + 0 * dst_stride,     vget_low_u16(vreinterpretq_u16_u32(q0.val[0])));
    vst1_u16(dst + 0 * dst_stride + 4, vget_low_u16(vreinterpretq_u16_u32(q2.val[0])));
    vst1_u16(dst + 1 * dst_stride,     vget_low_u16(vreinterpretq_u16_u32(q1.val[0])));
    vst1_u16(dst + 1 * dst_stride + 4, vget_low_u16(vreinterpretq_u16_u32(q3.val[0])));
    vst1_u16(dst + 2 * dst_stride,     vget_low_u16(vreinterpretq_u16_u32(q0.val[1])));
    vst1_u16(dst + 2 * dst_stride + 4, vget_low_u16(vreinterpretq_u16_u32(q2.val[1])));
    vst1_u16(dst + 3 * dst_stride,     vget_low_u16(vreinterpretq_u16_u32(q1.val[1])));
    vst1_u16(dst + 3 * dst_stride + 4, vget_low_u16(vreinterpretq_u16_u32(q3.val[1])));
    vst1_u16(dst + 4 * dst_stride,     vget_high_u16(vreinterpretq_u16_u32(q0.val[0])));
    vst1_u16(dst + 4 * dst_stride + 4, vget_high_u16(vreinterpretq_u16_u32(q2.val[0])));
    vst1_u16(dst + 5 * dst_stride,     vget_high_u16(vreinterpretq_u16_u32(q1.val[0])));
    vst1_u16(dst + 5 * dst_stride + 4, vget_high_u16(vreinterpretq_u16_u32(q3.val[0])));
    vst1_u16(dst + 6 * dst_stride,     vget_high_u16(vreinterpretq_u16_u32(q0.val[1])));
    vst1_u16(dst + 6 * dst_stride + 4, vget_high_u16(vreinterpretq_u16_u32(q2.val[1])));
    vst1_u16(dst + 7 * dst_stride,     vget_high_u16(vreinterpretq_u16_u32(q1.val[1])));
    vst1_u16(dst + 7 * dst_stride + 4, vget_high_u16(vreinterpretq_u16_u32(q3.val[1])));
}

inline float32x4_t neon_fast_exp_neg(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(80.0f)), vdupq_n_f32(-80.0f));
    float32x4_t t = vmulq_f32(x, vdupq_n_f32(-1.4426950408889634f));
    float32x4_t fi = vrndmq_f32(t);
    int32x4_t n = vcvtq_s32_f32(fi);
    float32x4_t f = vsubq_f32(t, fi);
    float32x4_t p = vdupq_n_f32(0.0135557f);
    p = vfmaq_f32(vdupq_n_f32(0.0520323f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.2413793f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.6930321f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0000000f), p, f);
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, pow2n);
}

void run_swiglu_neon_bf16(
    const float* __restrict g,
    const float* __restrict u,
    uint16_t* __restrict h_bf16,
    int count,
    float limit)
{
    const float32x4_t vlim = vdupq_n_f32(limit);
    const float32x4_t vnlim = vdupq_n_f32(-limit);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= count; i += 4) {
        float32x4_t gv = vminq_f32(vld1q_f32(g + i), vlim);
        float32x4_t uv = vmaxq_f32(vnlim, vminq_f32(vld1q_f32(u + i), vlim));
        float32x4_t sig = vdivq_f32(vone, vaddq_f32(vone, neon_fast_exp_neg(gv)));
        float32x4_t out = vmulq_f32(vmulq_f32(gv, sig), uv);
        uint32x4_t bits = vreinterpretq_u32_f32(out);
        uint32x4_t rnd = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u)));
        vst1_u16(h_bf16 + i, vshrn_n_u32(vaddq_u32(bits, rnd), 16));
    }
    for (; i < count; ++i) {
        float gv = std::min(g[i], limit);
        float uv = std::clamp(u[i], -limit, limit);
        float sig = 1.0f / (1.0f + std::exp(-gv));
        h_bf16[i] = f32_to_bf16_rn(gv * sig * uv);
    }
}

void unpack_b2_to_i8_panel(
    const uint8_t* __restrict tile,
    int8_t* __restrict out_p0,
    int8_t* __restrict out_p1)
{
    const uint8_t* scales = tile;
    const uint8_t* nibs = tile + 128;
    const int8x16_t luts[4] = {
        vld1q_s8(kB2LutI8[0]), vld1q_s8(kB2LutI8[1]), vld1q_s8(kB2LutI8[2]), vld1q_s8(kB2LutI8[3])
    };
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (int hr = 0; hr < 2; ++hr) {
        int8_t* out = (hr == 0) ? out_p0 : out_p1;
        for (int kg = 0; kg < 8; ++kg) {
            for (int r = 0; r < 32; ++r) {
                const int rr = hr * 32 + r;
                const uint32_t s = (scales[rr * 2 + (kg >> 2)] >> ((kg & 3) * 2)) & 3u;
                const uint8x16_t raw = vld1q_u8(nibs + rr * 128 + kg * 16);
                const int8x16_t dlo = vqtbl1q_s8(luts[s], vandq_u8(raw, m0f));
                const int8x16_t dhi = vqtbl1q_s8(luts[s], vshrq_n_u8(raw, 4));
                const int8x16x2_t z = vzipq_s8(dlo, dhi);
                const uint32x4_t u0 = vreinterpretq_u32_s8(z.val[0]);
                const uint32x4_t u1 = vreinterpretq_u32_s8(z.val[1]);
                const int z_r_off = ((r >= 16) ? 64 : 0) + (r & 15) * 4;
                int8_t* base = out + kg * 1024 + z_r_off;
                const uint32_t l_first = vgetq_lane_u32(u0, 0);
                std::memcpy(base + 0 * 128, &l_first, 4);
                const uint32_t l0 = vgetq_lane_u32(u0, 1), l1 = vgetq_lane_u32(u0, 2), l2 = vgetq_lane_u32(u0, 3);
                const uint32_t l3 = vgetq_lane_u32(u1, 0), l4 = vgetq_lane_u32(u1, 1), l5 = vgetq_lane_u32(u1, 2), l6 = vgetq_lane_u32(u1, 3);
                std::memcpy(base + 1 * 128, &l0, 4);
                std::memcpy(base + 2 * 128, &l1, 4);
                std::memcpy(base + 3 * 128, &l2, 4);
                std::memcpy(base + 4 * 128, &l3, 4);
                std::memcpy(base + 5 * 128, &l4, 4);
                std::memcpy(base + 6 * 128, &l5, 4);
                std::memcpy(base + 7 * 128, &l6, 4);
            }
        }
    }
}

void unpack_b2_to_f16_panel(
    const uint8_t* __restrict tile,
    uint16_t* __restrict out_p0,
    uint16_t* __restrict out_p1)
{
    const auto& l = get_luts();
    const uint8_t* scales = tile;
    const uint8_t* nibs = tile + 128;
    const uint8x16_t lo_lut[4] = {
        vld1q_u8(l.b2_f16_lo[0]), vld1q_u8(l.b2_f16_lo[1]), vld1q_u8(l.b2_f16_lo[2]), vld1q_u8(l.b2_f16_lo[3])
    };
    const uint8x16_t hi_lut[4] = {
        vld1q_u8(l.b2_f16_hi[0]), vld1q_u8(l.b2_f16_hi[1]), vld1q_u8(l.b2_f16_hi[2]), vld1q_u8(l.b2_f16_hi[3])
    };
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (int hr = 0; hr < 2; ++hr) {
        uint16_t* out = (hr == 0) ? out_p0 : out_p1;
        for (int kg = 0; kg < 8; ++kg) {
            for (int r8 = 0; r8 < 32; r8 += 8) {
                uint16x8_t cols[4][8];
                for (int i = 0; i < 8; ++i) {
                    const int rr = hr * 32 + r8 + i;
                    const uint32_t s = (scales[rr * 2 + (kg >> 2)] >> ((kg & 3) * 2)) & 3u;
                    const uint8x16_t raw = vld1q_u8(nibs + rr * 128 + kg * 16);
                    const uint8x16x2_t nz = vzipq_u8(vandq_u8(raw, m0f), vshrq_n_u8(raw, 4));
                    const uint8x16x2_t h0 = vzipq_u8(vqtbl1q_u8(lo_lut[s], nz.val[0]), vqtbl1q_u8(hi_lut[s], nz.val[0]));
                    const uint8x16x2_t h1 = vzipq_u8(vqtbl1q_u8(lo_lut[s], nz.val[1]), vqtbl1q_u8(hi_lut[s], nz.val[1]));
                    cols[0][i] = vreinterpretq_u16_u8(h0.val[0]);
                    cols[1][i] = vreinterpretq_u16_u8(h0.val[1]);
                    cols[2][i] = vreinterpretq_u16_u8(h1.val[0]);
                    cols[3][i] = vreinterpretq_u16_u8(h1.val[1]);
                }
                for (int ck = 0; ck < 4; ++ck) {
                    neon_transpose_8x8_u16(out + (kg * 32 + ck * 8) * 32 + r8, 32, cols[ck]);
                }
            }
        }
    }
}

float pack_x_bf16_to_f16_scaled(
    const uint16_t* __restrict x_bf16,
    uint16_t* __restrict out_p,
    int M,
    int K,
    uint32_t k_chunk)
{
    float32x4_t vm = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= M * K; i += 8) {
        const uint16x8_t b = vld1q_u16(x_bf16 + i);
        const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        vm = vmaxq_f32(vm, vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1)));
    }
    float max_abs = vmaxvq_f32(vm);
    for (; i < M * K; ++i) {
        max_abs = std::max(max_abs, std::fabs(bf16_to_f32(x_bf16[i])));
    }
    const int e_shift = compute_fp16_chunk_pow2_shift(max_abs, k_chunk, kSmeB2WeightMaxNorm);
    const float inv_s = std::ldexp(1.0f, -e_shift);
    const float32x4_t vs = vdupq_n_f32(inv_s);
    for (int m8 = 0; m8 < M; m8 += 8) {
        for (int k8 = 0; k8 < K; k8 += 8) {
            uint16x8_t rows[8];
            for (int r = 0; r < 8; ++r) {
                const uint16x8_t b = vld1q_u16(x_bf16 + (m8 + r) * K + k8);
                const float32x4_t f0 = vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vs);
                const float32x4_t f1 = vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)), vs);
                rows[r] = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
            }
            neon_transpose_8x8_u16(out_p + k8 * M + m8, M, rows);
        }
    }
    return std::ldexp(1.0f, e_shift);
}

#endif // __aarch64__ && __APPLE__

// Helper: look up exact per-row B2 escape scales from either 14S2 (2-level sparse dir) or 14B2 CSR
void apply_b2_row_escapes(
    const uint8_t* csr_blob,
    uint32_t expert_id,
    uint32_t global_row_id,
    uint32_t num_k_groups,
    uint8_t* row_scales_out)
{
    if (!csr_blob) return;
    uint32_t magic = 0u;
    std::memcpy(&magic, csr_blob, sizeof(magic));
    if (magic == kP3B2SparseDirMagic) {
        B2SparseDirHeader hdr{};
        std::memcpy(&hdr, csr_blob, sizeof(hdr));
        if (expert_id >= hdr.num_experts || hdr.num_nonempty_rows == 0u) return;
        const auto* exp_off = reinterpret_cast<const uint32_t*>(csr_blob + hdr.exp_off_byte_off);
        const auto* ents = reinterpret_cast<const B2SparseRowEntry*>(csr_blob + hdr.row_ent_byte_off);
        const auto* vals = reinterpret_cast<const uint16_t*>(csr_blob + hdr.row_val_byte_off);
        const uint32_t lo = exp_off[expert_id];
        const uint32_t hi = exp_off[expert_id + 1u];
        // Binary search row_id in [lo, hi)
        uint32_t l = lo, r = hi;
        while (l < r) {
            const uint32_t mid = l + ((r - l) >> 1u);
            if (ents[mid].row_id < global_row_id) l = mid + 1u;
            else r = mid;
        }
        if (l < hi && ents[l].row_id == global_row_id) {
            const uint32_t esc_off = ents[l].esc_off_cnt & 0x00FFFFFFu;
            const uint32_t esc_cnt = (ents[l].esc_off_cnt >> 24u) & 0xFFu;
            for (uint32_t i = 0u; i < esc_cnt; ++i) {
                const uint16_t ev = vals[esc_off + i];
                const uint32_t kg = ev & 0xFFu;
                const uint8_t sc_true = static_cast<uint8_t>((ev >> 8u) & 0xFFu);
                if (kg < num_k_groups) row_scales_out[kg] = sc_true;
            }
        }
    } else if (magic == kP3B2LegacyCsrMagic) {
        B2DeltaCsrHeader hdr{};
        std::memcpy(&hdr, csr_blob, sizeof(hdr));
        if (global_row_id >= hdr.num_rows) return;
        const auto* row_off = reinterpret_cast<const uint32_t*>(csr_blob + hdr.row_off_byte_off);
        const auto* vals = reinterpret_cast<const uint16_t*>(csr_blob + hdr.row_val_byte_off);
        const uint32_t start = row_off[global_row_id];
        const uint32_t end = row_off[global_row_id + 1u];
        for (uint32_t i = start; i < end; ++i) {
            const uint16_t ev = vals[i];
            const uint32_t kg = ev & 0xFFu;
            const uint8_t sc_true = static_cast<uint8_t>((ev >> 8u) & 0xFFu);
            if (kg < num_k_groups) row_scales_out[kg] = sc_true;
        }
    }
}

// Compute L1 MAD proxy outlier fraction (thr = outlier_mult * mean(|x|)).
// NEVER uses the unreachable 8*sigma > 2% trigger!
float compute_l1_mad_outlier_rho(
    const float* x_row,
    uint32_t K,
    float outlier_mult,
    float& out_thr)
{
    double sum_abs = 0.0;
    for (uint32_t k = 0u; k < K; ++k) {
        sum_abs += double(std::fabs(x_row[k]));
    }
    const float mean_abs = static_cast<float>(sum_abs / double(std::max<uint32_t>(K, 1u)));
    out_thr = outlier_mult * std::max(mean_abs, 1e-8f);
    uint32_t hits = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        if (std::fabs(x_row[k]) > out_thr) ++hits;
    }
    return float(hits) / float(std::max<uint32_t>(K, 1u));
}

// Exact dot product using chunked FP16 accumulation (true FMOPA za.h semantics!)
float dot_fmopa_zah_chunked_exact(
    const float* x_row,
    const float* w_row,
    uint32_t K,
    uint32_t k_chunk,
    float w_max_norm)
{
    double acc_fp32 = 0.0;
    for (uint32_t c0 = 0u; c0 < K; c0 += k_chunk) {
        const uint32_t c1 = std::min(c0 + k_chunk, K);
        float amax = 0.0f;
        for (uint32_t k = c0; k < c1; ++k) {
            amax = std::max(amax, std::fabs(x_row[k]));
        }
        const int e_shift = compute_fp16_chunk_pow2_shift(amax, c1 - c0, w_max_norm);
        const float inv_s = std::ldexp(1.0f, -e_shift);
        const float fwd_s = std::ldexp(1.0f, e_shift);
        _Float16 ch = 0;
        for (uint32_t k = c0; k < c1; ++k) {
            const _Float16 xh = static_cast<_Float16>(x_row[k] * inv_s);
            const _Float16 wh = static_cast<_Float16>(w_row[k]);
            ch = static_cast<_Float16>(float(ch) + float(xh) * float(wh));
        }
        acc_fp32 += double(float(ch)) * double(fwd_s);
    }
    return static_cast<float>(acc_fp32);
}

// Returns true if any weight in a B2 row exceeds the normal INT8 scale ceiling
// (escape scale > 122 -> |w| > 122/512) or falls below kWScale resolution.
bool row_has_b2_escape_over_122(const float* w_row, uint32_t K) {
    constexpr float kWScale = 1.0f / 512.0f;
    constexpr float kMaxInt8Norm = 122.0f * kWScale;
    for (uint32_t k = 0u; k < K; ++k) {
        const float aw = std::fabs(w_row[k]);
        if (aw > kMaxInt8Norm) return true;
        if (aw > 0.0f) {
            const float q = aw / kWScale;
            if (std::fabs(q - std::round(q)) > 1e-4f) return true;
        }
    }
    return false;
}

// Exact dot product using SMOPA int8 accumulation with L1 MAD proxy + in-L1d Omega bypass.
// Escape-weight invariant: normal B2 weights (sc in {119..122}) satisfy |w| <= 96/512 exactly
// on the kWScale = 1/512 grid; ANY escape weight with scale > 122 (|w| > 122/512) OR sub-LSB
// escape (< 119) is routed verbatim into FP64 Omega outside the INT8 dot (ZERO clipping!).
float dot_smopa_in_l1d_omega(
    const float* x_row,
    const float* w_row_true,
    uint32_t K,
    uint32_t k_chunk,
    float thr)
{
    float amax_in = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        const float av = std::fabs(x_row[k]);
        if (av <= thr) amax_in = std::max(amax_in, av);
    }
    const float x_sc = std::max(amax_in, 1e-8f) / 127.0f;
    const float inv_x_sc = 1.0f / x_sc;
    constexpr float kWScale = 1.0f / 512.0f; // 2^(119 - 127 - 1)
    constexpr float kMaxInt8Norm = 122.0f * kWScale;
    double total = 0.0;
    double omega = 0.0;
    for (uint32_t c0 = 0u; c0 < K; c0 += k_chunk) {
        const uint32_t c1 = std::min(c0 + k_chunk, K);
        int32_t acc = 0;
        for (uint32_t k = c0; k < c1; ++k) {
            const float xv = x_row[k];
            const float wv = w_row_true[k];
            const float aw = std::fabs(wv);
            const float w_q_f = aw / kWScale;
            const bool is_w_escape =
                (aw > kMaxInt8Norm) ||
                (aw > 0.0f && std::fabs(w_q_f - std::round(w_q_f)) > 1e-4f);
            if (std::fabs(xv) > thr || is_w_escape) {
                omega += double(xv) * double(wv);
            } else {
                const int8_t xq = static_cast<int8_t>(std::clamp(std::lrintf(xv * inv_x_sc), -127L, 127L));
                const int8_t wq = static_cast<int8_t>(std::lrintf(wv / kWScale));
                acc += int32_t(xq) * int32_t(wq);
            }
        }
        total += double(acc) * double(x_sc) * double(kWScale);
    }
    return static_cast<float>(total + omega);
}

// Pure-CPU FP16/SMOPA SQNR helper for standalone bench
void run_bench_sqnr_checks(PureCpuBenchResult& res) {
    (void)get_luts();
    constexpr int M = 16;
    constexpr int K = 5120;
    constexpr int N = 32;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> e2d(0, 15);
    std::uniform_int_distribution<int> sd(0, 3);
    std::uniform_int_distribution<int> c4d(113, 128);

    std::vector<float> x_b2(M * K), x_out(M * K), w_b2(N * K), w_c4(N * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const float v = nd(rng);
            x_b2[m * K + k] = v;
            x_out[m * K + k] = v;
        }
        // Inject 2% spikes of +-25 to verify 10 * mean(|x|) catches them (where 8*sigma > 2% is DEAD!)
        for (int k = 0; k < K; k += 50) {
            x_out[m * K + k] = ((k % 100) == 0) ? 25.0f : -25.0f;
        }
    }
    const auto& luts = get_luts();
    for (int n = 0; n < N; ++n) {
        for (int kg = 0; kg < K / 32; ++kg) {
            const int s = sd(rng);
            const int c4sc = c4d(rng);
            const float c4mul = std::ldexp(1.0f, c4sc - 127);
            for (int j = 0; j < 32; ++j) {
                const int nib = e2d(rng);
                w_b2[n * K + kg * 32 + j] = luts.b2_f32_unscaled[s][nib];
                w_c4[n * K + kg * 32 + j] = kE2m1Table[nib] * c4mul;
            }
        }
    }

    double sig_b2 = 0.0, err_b2 = 0.0;
    double sig_c4 = 0.0, err_c4 = 0.0;
    double sig_so = 0.0, err_so = 0.0;
    double det_sum = 0.0;

    for (int m = 0; m < M; ++m) {
        const float* x_out_row = x_out.data() + size_t(m) * K;
        const float* x_b2_row = x_b2.data() + size_t(m) * K;
        float thr = 0.0f;
        det_sum += double(compute_l1_mad_outlier_rho(x_out_row, K, kSmeDefaultOutlierMult, thr));
        for (int n = 0; n < N; ++n) {
            const float* w_b2_row = w_b2.data() + size_t(n) * K;
            const float* w_c4_row = w_c4.data() + size_t(n) * K;
            double ref_b2 = 0.0, ref_c4 = 0.0, ref_so = 0.0;
            for (int k = 0; k < K; ++k) {
                ref_b2 += double(x_b2_row[k]) * double(w_b2_row[k]);
                ref_c4 += double(x_b2_row[k]) * double(w_c4_row[k]);
                ref_so += double(x_out_row[k]) * double(w_b2_row[k]);
            }
            const float y_b2 = dot_fmopa_zah_chunked_exact(x_b2_row, w_b2_row, K, 512u, 1.0f);
            const float y_c4 = dot_fmopa_zah_chunked_exact(x_b2_row, w_c4_row, K, 512u, 12.0f);
            const float y_so = dot_smopa_in_l1d_omega(x_out_row, w_b2_row, K, 1024u, thr);
            sig_b2 += ref_b2 * ref_b2;
            err_b2 += (double(y_b2) - ref_b2) * (double(y_b2) - ref_b2);
            sig_c4 += ref_c4 * ref_c4;
            err_c4 += (double(y_c4) - ref_c4) * (double(y_c4) - ref_c4);
            sig_so += ref_so * ref_so;
            err_so += (double(y_so) - ref_so) * (double(y_so) - ref_so);
        }
    }
    auto to_db = [](double sig, double err) { return (err > 0.0) ? (10.0 * std::log10(sig / err)) : 99.9; };
    res.fmopa_zah_hw_sqnr_db_k512 = to_db(sig_b2, err_b2);
    res.fmopa_zah_c4_sqnr_db_k512 = to_db(sig_c4, err_c4);
    res.smopa_outlier_sqnr_db = to_db(sig_so, err_so);
    res.smopa_l1_mad_det_pct = 100.0 * (det_sum / double(M));
}

} // namespace

// ============================================================================
// 1. CONFIG PARSING
// ============================================================================

Sme2p1EngineConfig Sme2p1EngineConfig::from_env() {
    Sme2p1EngineConfig cfg{};
    if (const char* m = std::getenv("OMLX_V41_SME2P1_MODE")) {
        const std::string s = to_lower_str(m);
        if (s == "auto") cfg.mode = Sme2p1KernelMode::kAuto;
        else if (s == "fmopa" || s == "fmopa_zah") cfg.mode = Sme2p1KernelMode::kFmopaZah;
        else if (s == "smopa") cfg.mode = Sme2p1KernelMode::kSmopa;
        else if (s == "bfmopa" || s == "bfmopa_zas") cfg.mode = Sme2p1KernelMode::kBfmopaZas;
        else cfg.mode = Sme2p1KernelMode::kOff;
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_KC")) {
        const uint32_t kc = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        if (kc == 256u || kc == 512u || kc == 1024u) cfg.fmopa_k_chunk = kc;
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_KS")) {
        const uint32_t ks = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        if (ks == 256u || ks == 512u || ks == 1024u) cfg.smopa_k_chunk = ks;
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_THREADS_PER_CLUSTER")) {
        const uint32_t t = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        cfg.threads_per_cluster = std::clamp(t, 2u, 4u);
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_CLUSTERS")) {
        const uint32_t c = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        cfg.clusters = std::clamp(c, 1u, 2u);
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_CPU_EXPERT_BUDGET")) {
        const uint32_t b = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        cfg.cpu_expert_budget = std::min(b, kSmeAbsoluteMaxCpuExperts);
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_USE_LUTI4")) {
        cfg.use_instream_luti4 = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_PREFER_SMOPA")) {
        cfg.prefer_smopa_l0_35 = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_OUTLIER_MULT")) {
        const float f = std::strtof(v, nullptr);
        if (std::isfinite(f) && f >= 2.0f && f <= 64.0f) cfg.outlier_mult = f;
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_BARRIER_MODE")) {
        const std::string s = to_lower_str(v);
        cfg.barrier_mode = (s == "sy") ? CoopBarrierMode::kDmbSy : CoopBarrierMode::kDmbIsh;
    }
    if (const char* v = std::getenv("OMLX_V41_SME2P1_DEADLINE_MS")) {
        const float f = std::strtof(v, nullptr);
        if (std::isfinite(f) && f > 0.0f) cfg.deadline_ms = f;
    }
    return cfg;
}

// ============================================================================
// 2. PURE-C++20 MATH & SELECTION HELPERS
// ============================================================================

double expected_fmopa_zah_sqnr_db(uint32_t k_chunk) {
    // True 1-step IEEE 754 FP16 rounding unit roundoff u = 2^-11: SNR = 6 / (u^2 * K_c)
    // Corrects the +11.2 dB bug in analyze_smopa_sqnr_kld_and_models.py:145-147!
    constexpr double u = 1.0 / 2048.0; // 2^-11
    const double kc = double(std::max<uint32_t>(k_chunk, 1u));
    return 10.0 * std::log10(6.0 / (u * u * kc));
}

int compute_fp16_chunk_pow2_shift(float amax_chunk, uint32_t k_chunk, float w_max) {
    if (!std::isfinite(amax_chunk) || amax_chunk <= 0.0f) return 0;
    const float safe_w = std::max(w_max, 1e-6f);
    const float mx_cap = kSmeF16AccumSafeProd / (float(std::max<uint32_t>(k_chunk, 1u)) * safe_w);
    if (amax_chunk <= mx_cap) return 0;
    return static_cast<int>(std::ceil(std::log2(amax_chunk / mx_cap)));
}

Sme2p1KernelMode resolve_tensor_kernel(
    const Sme2p1EngineConfig& cfg,
    uint32_t layer_idx,
    bool is_w2,
    uint8_t moe_scale_mode_byte,
    float outlier_rho)
{
    if (cfg.mode == Sme2p1KernelMode::kOff) return Sme2p1KernelMode::kOff;
    if (cfg.mode == Sme2p1KernelMode::kBfmopaZas) return Sme2p1KernelMode::kBfmopaZas;

    const uint8_t tmode = is_w2
        ? v41_unpack_moe_scale_mode_w2(moe_scale_mode_byte)
        : v41_unpack_moe_scale_mode_w13(moe_scale_mode_byte);

    // Hard v3 law:
    //   - L36..L39 (8/80 C4 [113..128], incl. L39 W2) -> ALWAYS FMOPA za.h (exact IEEE FP16, NO int8 overflow!)
    //   - RegBM_M2_O1 (base=120)                       -> ALWAYS FMOPA za.h
    //   - Outlier rate rho >= 0.4%                     -> ALWAYS FMOPA za.h (avoids Omega cost cliff!)
    const bool is_c4_or_l39w2 =
        (layer_idx > kHybridB2LastLayer) ||
        (tmode == kMoeScaleC4Inline4Bit) ||
        (tmode == kMoeScaleB2RegBmM2O1);
    (void)is_w2;

    if (is_c4_or_l39w2 || outlier_rho >= cfg.smopa_fallback_rho) {
        return Sme2p1KernelMode::kFmopaZah;
    }

    if (cfg.mode == Sme2p1KernelMode::kSmopa) {
        return Sme2p1KernelMode::kSmopa;
    }
    if (cfg.mode == Sme2p1KernelMode::kAuto && cfg.prefer_smopa_l0_35) {
        return Sme2p1KernelMode::kSmopa;
    }
    return Sme2p1KernelMode::kFmopaZah;
}

std::vector<uint32_t> select_cpu_experts(
    const uint32_t* expert_counts,
    uint32_t num_experts,
    const Sme2p1EngineConfig& cfg,
    uint8_t* out_cpu_mask)
{
    std::vector<uint32_t> chosen;
    if (out_cpu_mask && num_experts > 0u) {
        std::memset(out_cpu_mask, 0, num_experts);
    }
    if (!expert_counts || num_experts == 0u || !cfg.enabled()) {
        return chosen;
    }
    const uint32_t budget = std::min(cfg.cpu_expert_budget, kSmeAbsoluteMaxCpuExperts);
    if (budget == 0u) return chosen;

    struct Cand {
        uint32_t expert_id;
        int tier;     // 0 = inside [sweet_min..sweet_max], 1 = > sweet_max, 2 = < sweet_min (m>=16)
        uint32_t dist;
    };
    std::vector<Cand> cands;
    cands.reserve(num_experts);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t c = expert_counts[e];
        if (c < 16u) continue; // Keep tiny m<16 experts on GPU MR4/direct_m16!
        int tier = 0;
        uint32_t dist = 0u;
        if (c >= cfg.sweet_min_tokens && c <= cfg.sweet_max_tokens) {
            tier = 0;
            // Prefer closer to sweet-spot midpoint (e.g. 96 for [64..128])
            const uint32_t mid = (cfg.sweet_min_tokens + cfg.sweet_max_tokens) / 2u;
            dist = (c >= mid) ? (c - mid) : (mid - c);
        } else if (c > cfg.sweet_max_tokens) {
            tier = 1;
            dist = c - cfg.sweet_max_tokens;
        } else {
            tier = 2;
            dist = cfg.sweet_min_tokens - c;
        }
        cands.push_back(Cand{e, tier, dist});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.expert_id < b.expert_id;
    });

    const size_t take = std::min<size_t>(budget, cands.size());
    chosen.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        const uint32_t eid = cands[i].expert_id;
        chosen.push_back(eid);
        if (out_cpu_mask) out_cpu_mask[eid] = 1u;
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

// ============================================================================
// 3. PRE-QUEUED 21-CB (20L CED) / 41-CB (40L) COOPERATIVE PLAN
// ============================================================================

std::vector<CoopCbPlanEntry> build_coop_cb_plan(
    uint32_t num_layers,
    const std::vector<uint32_t>& engram_layers,
    const std::vector<uint32_t>& capture_layers)
{
    auto has_layer = [](const std::vector<uint32_t>& v, uint32_t l) {
        return std::find(v.begin(), v.end(), l) != v.end();
    };
    const uint32_t total_cbs = num_layers + 1u; // 21 for 20L CED, 41 for 40L
    std::vector<CoopCbPlanEntry> plan(total_cbs);
    for (uint32_t cb = 0u; cb < total_cbs; ++cb) {
        CoopCbPlanEntry& e = plan[cb];
        e.cb_index = cb;
        if (cb == 0u) {
            e.run_step1_prologue = true;
            e.wait_cpu_done_before = false; // NEVER wait on ev_cpu_done before CB[0]!
            e.run_layer_body = (num_layers > 0u);
            e.layer_idx = 0u;
            e.split_scatter_barrier_doorbell = e.run_layer_body;
            e.barrier_after_doorbell = false; // NEVER barrier after doorbell!
            e.trailing_barrier_before_ser_ev = e.run_layer_body;
            e.signal_ser_ev = e.run_layer_body;
            e.wait_ser_ev_next = e.run_layer_body;
            e.wait_cpu_done_after = e.run_layer_body;
            e.is_final_cb = (num_layers == 0u);
            e.signal_ev_gpu_done = e.is_final_cb;
        } else if (cb < num_layers) {
            e.run_combine_prev_layer = true;
            const bool is_engram = has_layer(engram_layers, cb);
            const bool is_capture = has_layer(capture_layers, cb);
            e.run_engram_prologue = is_engram;
            e.run_capture_h4_mean = is_capture;
            e.run_mhc_post_prev_layer = is_engram || is_capture;
            e.run_layer_body = true;
            e.layer_idx = cb;
            e.split_scatter_barrier_doorbell = true;
            e.barrier_after_doorbell = false; // NEVER barrier after doorbell!
            e.trailing_barrier_before_ser_ev = true; // Mandatory before GPU<->GPU ser_ev!
            e.signal_ser_ev = true;
            e.wait_ser_ev_next = true;
            e.wait_cpu_done_after = true;
        } else {
            // Final CB[L] (CB[20] for 20L CED, CB[40] for 40L)
            e.is_final_cb = true;
            e.run_combine_prev_layer = (num_layers > 0u);
            e.run_mhc_post_prev_layer = (num_layers > 0u);
            e.run_layer_body = false;
            e.split_scatter_barrier_doorbell = false;
            e.barrier_after_doorbell = false;
            e.trailing_barrier_before_ser_ev = false;
            e.signal_ser_ev = false;
            e.wait_ser_ev_next = false;
            e.wait_cpu_done_after = false; // NEVER trailing wait after final CB!
            e.signal_ev_gpu_done = true;
        }
    }
    return plan;
}

bool validate_coop_cb_plan(
    const std::vector<CoopCbPlanEntry>& plan,
    uint32_t num_layers,
    std::string* out_error)
{
    auto fail = [&](const char* msg) {
        if (out_error) *out_error = msg;
        return false;
    };
    if (plan.size() != size_t(num_layers) + 1u) {
        return fail("plan size must be num_layers + 1 (21 for 20L CED, 41 for 40L)");
    }
    if (plan[0].wait_cpu_done_before) {
        return fail("CB[0] must NEVER wait on ev_cpu_done before launch (deadlock)");
    }
    if (!plan[0].run_step1_prologue) {
        return fail("CB[0] must run step1 prologue");
    }
    for (uint32_t i = 0u; i < num_layers; ++i) {
        const auto& e = plan[i];
        if (e.cb_index != i) return fail("non-monotonic cb_index");
        if (e.barrier_after_doorbell) return fail("barrier_after_doorbell is forbidden");
        if (!e.split_scatter_barrier_doorbell) return fail("missing split scatter->barrier->doorbell");
        if (!e.trailing_barrier_before_ser_ev) return fail("missing trailing device barrier before ser_ev");
        if (!e.signal_ser_ev || !e.wait_ser_ev_next) return fail("missing ser_ev serialization");
        if (!e.wait_cpu_done_after) return fail("missing ev_cpu_done wait after layer CB");
        if (i > 0u && !e.run_combine_prev_layer) return fail("CB[l>0] must combine layer l-1");
        if ((e.run_engram_prologue || e.run_capture_h4_mean) && !e.run_mhc_post_prev_layer) {
            return fail("engram/capture prologue requires mhc_post_ffn[l-1]");
        }
    }
    const auto& last = plan[num_layers];
    if (!last.is_final_cb || last.wait_cpu_done_after || !last.signal_ev_gpu_done) {
        return fail("final CB must signal ev_gpu_done with no trailing ev_cpu_done wait");
    }
    if (num_layers > 0u && !last.run_combine_prev_layer) {
        return fail("final CB must run combine_top6[L-1]");
    }
    return true;
}

// ============================================================================
// 4. UMA RELEASE BARRIER
// ============================================================================

void emit_cpu_uma_release(CoopBarrierMode mode) {
#if defined(__aarch64__)
    if (mode == CoopBarrierMode::kDmbSy) {
        __asm__ volatile("dmb sy" ::: "memory");
    } else {
        __asm__ volatile("dmb ish" ::: "memory");
    }
#else
    (void)mode;
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

// ============================================================================
// 5. ENGINE IMPLEMENTATION
// ============================================================================

Sme2p1MoeEngine::Sme2p1MoeEngine() : cfg_(Sme2p1EngineConfig::from_env()) {
    (void)get_luts();
}

Sme2p1MoeEngine::Sme2p1MoeEngine(const Sme2p1EngineConfig& cfg) : cfg_(cfg) {
    (void)get_luts();
}

Sme2p1MoeEngine::~Sme2p1MoeEngine() = default;

const Sme2p1Capabilities& Sme2p1MoeEngine::init_capabilities() {
    if (caps_probed_) return caps_;
    caps_ = Sme2p1Capabilities{};
#if defined(__APPLE__)
    // Fixed root cause from RT2-D3: NO leading underscore on macOS Mach-O dlsym!
    caps_.dispatch_apply_cluster_ok = (dlsym(RTLD_DEFAULT, "dispatch_apply_cluster") != nullptr);
#endif
#if defined(__aarch64__) && defined(__APPLE__)
    caps_.smstart_canary_ok = probe_smstart_canary();
    if (caps_.smstart_canary_ok) {
        caps_.fmopa_zah_movaz_ok = probe_fmopa_zah_movaz();
        caps_.luti4_zt0_ok = probe_luti4_zt0();
    }
    caps_.sme_available = caps_.smstart_canary_ok;
#endif
    caps_probed_ = true;
    return caps_;
}

void Sme2p1MoeEngine::decode_w13_expert_row_f32(
    const uint32_t* w13_tiles,
    const uint8_t* w13_b2_csr,
    bool is_b2,
    uint8_t c4_exp_base,
    uint32_t expert_id,
    uint32_t is_w3,
    uint32_t row,
    float* out_row_f32)
{
    if (!w13_tiles || !out_row_f32 || row >= kMoeInter) return;
    const uint32_t nt = row >> 5u;
    const uint32_t r = row & 31u;
    constexpr uint32_t kNumKg = kDim / 32u; // 160

    if (is_b2) {
        uint8_t scales[kNumKg];
        for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
            const size_t sup_idx = (size_t(expert_id) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup;
            const uint32_t* sp = w13_tiles + sup_idx * kP3B2TileU32s;
            const uint32_t sc_word = sp[(is_w3 ? 16u : 0u) + (r >> 1u)] >> ((r & 1u) * 16u);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = sup * 2u + sub;
                const uint32_t b2_nib = (sc_word >> (sub * 8u)) & 0xFFu;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    scales[kt * 4u + g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b2_nib >> (2u * g)) & 3u));
                }
            }
        }
        const uint32_t global_row_id = (expert_id * 2u + (is_w3 ? 1u : 0u)) * kMoeInter + row;
        apply_b2_row_escapes(w13_b2_csr, expert_id, global_row_id, kNumKg, scales);

        for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
            const size_t sup_idx = (size_t(expert_id) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup;
            const uint32_t* sp = w13_tiles + sup_idx * kP3B2TileU32s;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = sup * 2u + sub;
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u + (is_w3 ? 512u : 0u));
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t kg = kt * 4u + g;
                    const float mul = std::ldexp(1.0f, int(scales[kg]) - 127);
                    const uint8_t* nib16 = wsrc + (g * 32u + r) * 16u;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        out_row_f32[kg * 32u + b * 2u]      = kE2m1Table[nib16[b] & 0x0Fu] * mul;
                        out_row_f32[kg * 32u + b * 2u + 1u] = kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul;
                    }
                }
            }
        }
    } else {
        for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
            const size_t tile_idx = (size_t(expert_id) * kC4W13Nt + nt) * kC4W13Kt + kt;
            const uint32_t* tp = w13_tiles + tile_idx * kC4TileU32s;
            const uint32_t nib = (tp[(is_w3 ? 16u : 0u) + (r >> 1u)] >> ((r & 1u) * 16u)) & 0xFFFFu;
            const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(tp + 32u + (is_w3 ? 512u : 0u));
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t kg = kt * 4u + g;
                const uint8_t sc = static_cast<uint8_t>(c4_exp_base + ((nib >> (4u * g)) & 0x0Fu));
                const float mul = std::ldexp(1.0f, int(sc) - 127);
                const uint8_t* nib16 = wsrc + (g * 32u + r) * 16u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    out_row_f32[kg * 32u + b * 2u]      = kE2m1Table[nib16[b] & 0x0Fu] * mul;
                    out_row_f32[kg * 32u + b * 2u + 1u] = kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul;
                }
            }
        }
    }
}

void Sme2p1MoeEngine::decode_w2_expert_row_f32(
    const uint32_t* w2_tiles,
    const uint8_t* w2_b2_csr,
    bool is_b2,
    uint8_t c4_exp_base,
    uint32_t expert_id,
    uint32_t row,
    float* out_row_f32)
{
    if (!w2_tiles || !out_row_f32 || row >= kDim) return;
    const uint32_t nt = row >> 6u;
    const uint32_t r = row & 63u;
    constexpr uint32_t kNumKg = kMoeInter / 32u; // 72

    if (is_b2) {
        uint8_t scales[kNumKg];
        for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
            const size_t sup_idx = (size_t(expert_id) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup;
            const uint32_t* sp = w2_tiles + sup_idx * kP3B2TileU32s;
            const uint32_t sc_word = sp[r >> 1u] >> ((r & 1u) * 16u);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = sup * 2u + sub;
                const uint32_t b2_nib = (sc_word >> (sub * 8u)) & 0xFFu;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    scales[kt * 4u + g] = static_cast<uint8_t>(kP3B2ScaleBase + ((b2_nib >> (2u * g)) & 3u));
                }
            }
        }
        const uint32_t global_row_id = expert_id * kDim + row;
        apply_b2_row_escapes(w2_b2_csr, expert_id, global_row_id, kNumKg, scales);

        for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
            const size_t sup_idx = (size_t(expert_id) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup;
            const uint32_t* sp = w2_tiles + sup_idx * kP3B2TileU32s;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = sup * 2u + sub;
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t kg = kt * 4u + g;
                    const float mul = std::ldexp(1.0f, int(scales[kg]) - 127);
                    const uint8_t* nib16 = wsrc + (g * 64u + r) * 16u;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        out_row_f32[kg * 32u + b * 2u]      = kE2m1Table[nib16[b] & 0x0Fu] * mul;
                        out_row_f32[kg * 32u + b * 2u + 1u] = kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul;
                    }
                }
            }
        }
    } else {
        for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
            const size_t tile_idx = (size_t(expert_id) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt;
            const uint32_t* tp = w2_tiles + tile_idx * kC4TileU32s;
            const uint32_t nib = (tp[r >> 1u] >> ((r & 1u) * 16u)) & 0xFFFFu;
            const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(tp + 32u);
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t kg = kt * 4u + g;
                const uint8_t sc = static_cast<uint8_t>(c4_exp_base + ((nib >> (4u * g)) & 0x0Fu));
                const float mul = std::ldexp(1.0f, int(sc) - 127);
                const uint8_t* nib16 = wsrc + (g * 64u + r) * 16u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    out_row_f32[kg * 32u + b * 2u]      = kE2m1Table[nib16[b] & 0x0Fu] * mul;
                    out_row_f32[kg * 32u + b * 2u + 1u] = kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul;
                }
            }
        }
    }
}

#if defined(__aarch64__) && defined(__APPLE__)
// Helper: expand 128-byte B2 scale header (+ optional 14S2/14B2 escapes for a 64-row x 256-K super-tile)
// into 512 FP16 scales [64 rows x 8 kg] using dynamic power-of-2 shift w_shift_exp so ZERO FP16 overflow occurs.
void expand_b2_supertile_scales_f16(
    const uint8_t* tile_8320,
    const uint8_t* csr_blob,
    uint32_t expert_id,
    uint32_t global_row_base_p0,
    uint32_t global_row_base_p1,
    uint32_t num_k_groups,
    uint32_t kg_base,
    uint16_t* out_sc_f16_512,
    int& out_w_shift_exp,
    float& out_w_max_norm)
{
    uint8_t sc_true[64][8];
    uint8_t max_sc = 122u;
    for (uint32_t r = 0u; r < 64u; ++r) {
        for (uint32_t kg = 0u; kg < 8u; ++kg) {
            const uint8_t s2 = (tile_8320[r * 2u + (kg >> 2u)] >> ((kg & 3u) * 2u)) & 3u;
            sc_true[r][kg] = static_cast<uint8_t>(kP3B2ScaleBase + s2);
        }
    }
    if (csr_blob) {
        uint8_t row_all[kDim / 32u];
        for (uint32_t r = 0u; r < 64u; ++r) {
            const uint32_t gr = (r < 32u) ? (global_row_base_p0 + r) : (global_row_base_p1 + (r - 32u));
            // Use 0xFF sentinel so explicit B2 escapes with true scale 0 (2^-127) are preserved!
            std::memset(row_all, 0xFF, num_k_groups);
            apply_b2_row_escapes(csr_blob, expert_id, gr, num_k_groups, row_all);
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                const uint32_t gkg = kg_base + kg;
                if (gkg < num_k_groups && row_all[gkg] != 0xFFu) {
                    sc_true[r][kg] = row_all[gkg];
                }
            }
        }
    }
    for (uint32_t r = 0u; r < 64u; ++r) {
        for (uint32_t kg = 0u; kg < 8u; ++kg) {
            max_sc = std::max(max_sc, sc_true[r][kg]);
        }
    }
    const int w_shift_exp = std::clamp(134 - int(max_sc), -16, 16);
    out_w_shift_exp = w_shift_exp;
    out_w_max_norm = 6.0f * std::ldexp(1.0f, int(max_sc) - 127 + w_shift_exp);
    for (uint32_t r = 0u; r < 64u; ++r) {
        for (uint32_t kg = 0u; kg < 8u; ++kg) {
            out_sc_f16_512[r * 8u + kg] = f32_to_f16_rn(
                std::ldexp(1.0f, int(sc_true[r][kg]) - 127 + w_shift_exp));
        }
    }
}

// Transpose a decoded [64 rows x 256 K] row-major FP16 super-tile into two [256 K x 32 cols]
// panels matching kern_fmopa_zah_chunked_fp32's B operand layout.
void transpose_decoded_64x256_to_f16_panels(
    const uint16_t* __restrict dec_64x256,
    uint16_t* __restrict out_p0,
    uint16_t* __restrict out_p1)
{
    for (int hr = 0; hr < 2; ++hr) {
        uint16_t* out = (hr == 0) ? out_p0 : out_p1;
        for (int k8 = 0; k8 < 256; k8 += 8) {
            for (int r8 = 0; r8 < 32; r8 += 8) {
                uint16x8_t rows[8];
                for (int i = 0; i < 8; ++i) {
                    rows[i] = vld1q_u16(dec_64x256 + (hr * 32 + r8 + i) * 256 + k8);
                }
                neon_transpose_8x8_u16(out + k8 * 32 + r8, 32, rows);
            }
        }
    }
}

// Pack [64 rows x K] BF16 activation slice into [K x 64] FP16 panel matching kern_fmopa_zah_chunked_fp32
// using a caller-supplied chunk scale exponent.
void pack_x_bf16_chunk_to_f16_panel(
    const uint16_t* __restrict x_bf16,
    int x_stride_k,
    int k0,
    int k_len,
    int m_valid,
    int e_shift,
    uint16_t* __restrict out_p)
{
    const float inv_s = std::ldexp(1.0f, -e_shift);
    const float32x4_t vs = vdupq_n_f32(inv_s);
    for (int m8 = 0; m8 < 64; m8 += 8) {
        for (int k8 = 0; k8 < k_len; k8 += 8) {
            uint16x8_t rows[8];
            for (int r = 0; r < 8; ++r) {
                const int m = m8 + r;
                if (m < m_valid) {
                    const uint16x8_t b = vld1q_u16(x_bf16 + m * x_stride_k + k0 + k8);
                    const float32x4_t f0 = vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vs);
                    const float32x4_t f1 = vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)), vs);
                    rows[r] = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                } else {
                    rows[r] = vdupq_n_u16(0u);
                }
            }
            neon_transpose_8x8_u16(out_p + k8 * 64 + m8, 64, rows);
        }
    }
}

// Re-layout a [256 K x 32 cols] FP16 super-tile from W13/W2 packed memory into linear [64 rows x 256 K]
// contiguous 8,320 B B2 layout so sme2_luti4_fmul_decode_b2_tile_f16 can decode ALL 128/128 blocks in one sweep.
void gather_b2_w13_supertile_8320(
    const uint32_t* w13_tiles,
    uint32_t expert_id,
    uint32_t nt,
    uint32_t sup,
    uint8_t* out_tile_8320)
{
    const size_t sup_idx = (size_t(expert_id) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup;
    const uint32_t* sp = w13_tiles + sup_idx * kP3B2TileU32s;
    for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t sc_word = sp[(is_w3 ? 16u : 0u) + (r >> 1u)] >> ((r & 1u) * 16u);
            const uint32_t dst_r = is_w3 * 32u + r;
            out_tile_8320[dst_r * 2u + 0u] = static_cast<uint8_t>(sc_word & 0xFFu);
            out_tile_8320[dst_r * 2u + 1u] = static_cast<uint8_t>((sc_word >> 8u) & 0xFFu);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(
                    sp + 32u + sub * 1024u + (is_w3 ? 512u : 0u));
                uint8_t* dst = out_tile_8320 + 128u + dst_r * 128u + sub * 64u;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    std::memcpy(dst + g * 16u, wsrc + (g * 32u + r) * 16u, 16u);
                }
            }
        }
    }
}

void gather_b2_w2_supertile_8320(
    const uint32_t* w2_tiles,
    uint32_t expert_id,
    uint32_t nt,
    uint32_t sup,
    uint8_t* out_tile_8320)
{
    const size_t sup_idx = (size_t(expert_id) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup;
    const uint32_t* sp = w2_tiles + sup_idx * kP3B2TileU32s;
    for (uint32_t r = 0u; r < 64u; ++r) {
        const uint32_t sc_word = sp[r >> 1u] >> ((r & 1u) * 16u);
        out_tile_8320[r * 2u + 0u] = static_cast<uint8_t>(sc_word & 0xFFu);
        out_tile_8320[r * 2u + 1u] = static_cast<uint8_t>((sc_word >> 8u) & 0xFFu);
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);
            uint8_t* dst = out_tile_8320 + 128u + r * 128u + sub * 64u;
            for (uint32_t g = 0u; g < 4u; ++g) {
                std::memcpy(dst + g * 16u, wsrc + (g * 64u + r) * 16u, 16u);
            }
        }
    }
}

void pack_c4_supertile_to_f16_panels(
    const uint32_t* tiles,
    bool is_w13,
    uint8_t c4_exp_base,
    uint32_t expert_id,
    uint32_t nt,
    uint32_t kt_base,
    uint16_t* out_p0,
    uint16_t* out_p1,
    int& out_w_shift_exp,
    float& out_w_max_norm)
{
    uint8_t max_sc = static_cast<uint8_t>(std::min<uint32_t>(c4_exp_base + 15u, 254u));
    const int w_shift_exp = std::clamp(134 - int(max_sc), -16, 16);
    out_w_shift_exp = w_shift_exp;
    out_w_max_norm = 6.0f * std::ldexp(1.0f, int(max_sc) - 127 + w_shift_exp);
    alignas(64) uint16_t dec[64 * 256];
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t kt = kt_base + sub;
        if (is_w13) {
            const size_t ti = (size_t(expert_id) * kC4W13Nt + nt) * kC4W13Kt + kt;
            const uint32_t* tp = tiles + ti * kC4TileU32s;
            for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(tp + 32u + (is_w3 ? 512u : 0u));
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t nib = (tp[(is_w3 ? 16u : 0u) + (r >> 1u)] >> ((r & 1u) * 16u)) & 0xFFFFu;
                    const uint32_t dr = is_w3 * 32u + r;
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        const uint8_t sc = static_cast<uint8_t>(c4_exp_base + ((nib >> (4u * g)) & 0x0Fu));
                        const float mul = std::ldexp(1.0f, int(sc) - 127 + w_shift_exp);
                        const uint8_t* nib16 = wsrc + (g * 32u + r) * 16u;
                        uint16_t* dst = dec + dr * 256u + sub * 128u + g * 32u;
                        for (uint32_t b = 0u; b < 16u; ++b) {
                            dst[b * 2u]      = f32_to_f16_rn(kE2m1Table[nib16[b] & 0x0Fu] * mul);
                            dst[b * 2u + 1u] = f32_to_f16_rn(kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul);
                        }
                    }
                }
            }
        } else {
            const size_t ti = (size_t(expert_id) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt;
            const uint32_t* tp = tiles + ti * kC4TileU32s;
            const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(tp + 32u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                const uint32_t nib = (tp[r >> 1u] >> ((r & 1u) * 16u)) & 0xFFFFu;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint8_t sc = static_cast<uint8_t>(c4_exp_base + ((nib >> (4u * g)) & 0x0Fu));
                    const float mul = std::ldexp(1.0f, int(sc) - 127 + w_shift_exp);
                    const uint8_t* nib16 = wsrc + (g * 64u + r) * 16u;
                    uint16_t* dst = dec + r * 256u + sub * 128u + g * 32u;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        dst[b * 2u]      = f32_to_f16_rn(kE2m1Table[nib16[b] & 0x0Fu] * mul);
                        dst[b * 2u + 1u] = f32_to_f16_rn(kE2m1Table[(nib16[b] >> 4u) & 0x0Fu] * mul);
                    }
                }
            }
        }
    }
    transpose_decoded_64x256_to_f16_panels(dec, out_p0, out_p1);
}

// Execute a single [m_valid <= 64, N] GEMM via real SME2p1 hardware FMOPA za.h + hoisted LUTI4+fmul
// producer-consumer workers (6T-8T QOS_CLASS_USER_INTERACTIVE).
void run_gemm_fmopa_zah_pc(
    const Sme2p1EngineConfig& cfg,
    const Sme2p1Capabilities& caps,
    const uint32_t* w_tiles,
    const uint8_t* w_b2_csr,
    bool is_w13,
    bool is_b2,
    uint8_t c4_exp_base,
    uint32_t expert_id,
    const uint16_t* x_bf16, // [m_count, K]
    uint32_t m_count,
    uint32_t K,
    float* out_f32_a, // W1: [m_count, kMoeInter] or W2: [m_count, kDim]
    float* out_f32_b) // W3: [m_count, kMoeInter] or nullptr for W2
{
    const uint32_t n_nt = is_w13 ? kC4W13Nt : kC4W2_64Nt;
    const uint32_t n_sup = is_w13 ? kP3B2W13SuperKt : kP3B2W2SuperKt;
    const uint32_t num_kg = K / 32u;
    const uint32_t out_n = is_w13 ? kMoeInter : kDim;
    const bool use_luti4 = is_b2 && cfg.use_instream_luti4 && caps.luti4_zt0_ok;
    const auto& luts = get_luts();

    struct alignas(128) SlotMeta {
        std::atomic<uint64_t> ticket{0ULL}; // Even=producer turn (2*(tid/kS)), Odd=consumer turn (2*(tid/kS)+1)
        int w_shift_exp = 0;
        float w_max_norm = kSmeB2WeightMaxNorm;
        uint32_t nt = 0u;
        uint32_t sup = 0u;
    };
    const uint32_t kSlots = 8u;
    std::vector<SlotMeta> meta(kSlots);
    std::vector<uint16_t*> p0_buf(kSlots), p1_buf(kSlots);
    for (uint32_t s = 0u; s < kSlots; ++s) {
        p0_buf[s] = static_cast<uint16_t*>(alloc_aligned_16k(256u * 32u * 2u));
        p1_buf[s] = static_cast<uint16_t*>(alloc_aligned_16k(256u * 32u * 2u));
    }

    const uint32_t total_tasks = n_nt * n_sup;
    const uint32_t n_help = std::min<uint32_t>(
        std::max<uint32_t>(1u, cfg.threads_per_cluster - 1u), std::min<uint32_t>(total_tasks, 3u));

    // Deterministic strided producer ownership (producer p owns {p, p + n_help, ...})
    // with cache-line-isolated acquire-release slot state for race-free in-order consumption.
    struct ProdCtx {
        uint32_t p_idx;
        uint32_t n_help;
        uint32_t total_tasks;
        decltype(meta)* meta_p;
        std::vector<uint16_t*>* p0_p;
        std::vector<uint16_t*>* p1_p;
        const uint32_t* w_tiles;
        const uint8_t* w_b2_csr;
        bool is_w13;
        bool is_b2;
        bool use_luti4;
        uint8_t c4_exp_base;
        uint32_t expert_id;
        uint32_t n_sup;
        uint32_t num_kg;
        const LutTables* luts;
    };
    auto prod_strided = [](void* arg) -> void* {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        auto* c = static_cast<ProdCtx*>(arg);
        alignas(64) uint8_t raw8320[kTileBytes];
        alignas(64) uint16_t sc512[512];
        alignas(64) uint16_t dec16k[64 * 256];
        const uint32_t kS = static_cast<uint32_t>(c->meta_p->size());
        for (uint32_t tid = c->p_idx; tid < c->total_tasks; tid += c->n_help) {
            const uint32_t slot = tid % kS;
            const uint64_t my_turn = 2ULL * uint64_t(tid / kS);
            auto& sm = (*c->meta_p)[slot];
            while (sm.ticket.load(std::memory_order_acquire) != my_turn) {
                __asm__ volatile("yield" ::: "memory");
            }
            const uint32_t nt = tid / c->n_sup;
            const uint32_t sup = tid % c->n_sup;
            int w_shift = 0;
            float w_max = kSmeB2WeightMaxNorm;
            if (c->is_b2) {
                if (c->is_w13) gather_b2_w13_supertile_8320(c->w_tiles, c->expert_id, nt, sup, raw8320);
                else gather_b2_w2_supertile_8320(c->w_tiles, c->expert_id, nt, sup, raw8320);
                const uint32_t gr0 = c->is_w13
                    ? ((c->expert_id * 2u) * kMoeInter + nt * 32u)
                    : (c->expert_id * kDim + nt * 64u);
                const uint32_t gr1 = c->is_w13
                    ? ((c->expert_id * 2u + 1u) * kMoeInter + nt * 32u)
                    : (c->expert_id * kDim + nt * 64u + 32u);
                expand_b2_supertile_scales_f16(
                    raw8320, c->w_b2_csr, c->expert_id, gr0, gr1, c->num_kg, sup * 8u,
                    sc512, w_shift, w_max);
                if (c->use_luti4) {
                    sme2_luti4_fmul_decode_b2_tile_f16(c->luts->e2m1_f16, raw8320, sc512, dec16k);
                    transpose_decoded_64x256_to_f16_panels(dec16k, (*c->p0_p)[slot], (*c->p1_p)[slot]);
                } else {
                    for (uint32_t r = 0u; r < 64u; ++r) {
                        const uint8_t* nib_r = raw8320 + 128u + r * 128u;
                        for (uint32_t kg = 0u; kg < 8u; ++kg) {
                            const float sc_f = static_cast<float>(
                                *reinterpret_cast<const _Float16*>(&sc512[r * 8u + kg]));
                            for (uint32_t b = 0u; b < 16u; ++b) {
                                dec16k[r * 256u + kg * 32u + b * 2u] =
                                    f32_to_f16_rn(kE2m1Table[nib_r[kg * 16u + b] & 0x0Fu] * sc_f);
                                dec16k[r * 256u + kg * 32u + b * 2u + 1u] =
                                    f32_to_f16_rn(kE2m1Table[(nib_r[kg * 16u + b] >> 4u) & 0x0Fu] * sc_f);
                            }
                        }
                    }
                    transpose_decoded_64x256_to_f16_panels(dec16k, (*c->p0_p)[slot], (*c->p1_p)[slot]);
                }
            } else {
                pack_c4_supertile_to_f16_panels(
                    c->w_tiles, c->is_w13, c->c4_exp_base, c->expert_id, nt, sup * 2u,
                    (*c->p0_p)[slot], (*c->p1_p)[slot], w_shift, w_max);
            }
            sm.w_shift_exp = w_shift;
            sm.w_max_norm = w_max;
            sm.nt = nt;
            sm.sup = sup;
            sm.ticket.store(my_turn + 1ULL, std::memory_order_release);
        }
        return nullptr;
    };

    // Precompute per-m_block per-super-tile power-of-2 amax for overflow-proof FP16 accumulation
    const uint32_t n_mb = (m_count + 63u) / 64u;
    std::vector<float> x_amax(size_t(n_mb) * n_sup, 0.0f);
    for (uint32_t mb = 0u; mb < n_mb; ++mb) {
        const uint32_t m0 = mb * 64u;
        const uint32_t mv = std::min(64u, m_count - m0);
        for (uint32_t sup = 0u; sup < n_sup; ++sup) {
            float am = 0.0f;
            for (uint32_t m = 0u; m < mv; ++m) {
                const uint16_t* xr = x_bf16 + size_t(m0 + m) * K + sup * 256u;
                for (uint32_t k = 0u; k < 256u; ++k) am = std::max(am, std::fabs(bf16_to_f32(xr[k])));
            }
            x_amax[size_t(mb) * n_sup + sup] = am;
        }
    }

    // Launch helper producers
    std::vector<ProdCtx> pctx(n_help);
    std::vector<pthread_t> pth(n_help);
    for (uint32_t p = 0u; p < n_help; ++p) {
        pctx[p] = ProdCtx{p, n_help, total_tasks, &meta, &p0_buf, &p1_buf, w_tiles, w_b2_csr,
                          is_w13, is_b2, use_luti4, c4_exp_base, expert_id, n_sup, num_kg, &luts};
        pthread_create(&pth[p], nullptr, prod_strided, &pctx[p]);
    }

    uint16_t* x_panel = static_cast<uint16_t*>(alloc_aligned_16k(256u * 64u * 2u));
    alignas(64) float c_p0[64 * 32];
    alignas(64) float c_p1[64 * 32];
    alignas(64) float rsc[32];
    std::vector<float> acc_p0(size_t(n_mb) * 64u * 32u, 0.0f);
    std::vector<float> acc_p1(size_t(n_mb) * 64u * 32u, 0.0f);

    for (uint32_t tid = 0u; tid < total_tasks; ++tid) {
        const uint32_t slot = tid % kSlots;
        const uint64_t ready_turn = 2ULL * uint64_t(tid / kSlots) + 1ULL;
        auto& sm = meta[slot];
        while (sm.ticket.load(std::memory_order_acquire) != ready_turn) {
            __asm__ volatile("yield" ::: "memory");
        }
        const uint32_t nt = sm.nt;
        const uint32_t sup = sm.sup;
        if (sup == 0u) {
            std::fill(acc_p0.begin(), acc_p0.end(), 0.0f);
            std::fill(acc_p1.begin(), acc_p1.end(), 0.0f);
        }
        for (uint32_t mb = 0u; mb < n_mb; ++mb) {
            const uint32_t m0 = mb * 64u;
            const uint32_t mv = std::min(64u, m_count - m0);
            const int e_x = compute_fp16_chunk_pow2_shift(
                x_amax[size_t(mb) * n_sup + sup], 256u, sm.w_max_norm);
            pack_x_bf16_chunk_to_f16_panel(
                x_bf16 + size_t(m0) * K, int(K), int(sup * 256u), 256, int(mv), e_x, x_panel);
            const float comb_sc = std::ldexp(1.0f, e_x - sm.w_shift_exp);
            rsc[0] = comb_sc;
            rsc[16] = comb_sc;
            std::memset(c_p0, 0, sizeof(c_p0));
            std::memset(c_p1, 0, sizeof(c_p1));
            kern_fmopa_zah_chunked_fp32(x_panel, p0_buf[slot], c_p0, rsc, 64, 1, 1, 0, 0);
            kern_fmopa_zah_chunked_fp32(x_panel, p1_buf[slot], c_p1, rsc, 64, 1, 1, 0, 0);
            float* a0 = acc_p0.data() + size_t(mb) * 64u * 32u;
            float* a1 = acc_p1.data() + size_t(mb) * 64u * 32u;
            for (int i = 0; i < 64 * 32; ++i) {
                a0[i] += c_p0[i];
                a1[i] += c_p1[i];
            }
        }
        if (sup + 1u == n_sup) {
            for (uint32_t mb = 0u; mb < n_mb; ++mb) {
                const uint32_t m0 = mb * 64u;
                const uint32_t mv = std::min(64u, m_count - m0);
                const float* a0 = acc_p0.data() + size_t(mb) * 64u * 32u;
                const float* a1 = acc_p1.data() + size_t(mb) * 64u * 32u;
                for (uint32_t m = 0u; m < mv; ++m) {
                    for (uint32_t n = 0u; n < 32u; ++n) {
                        // De-interleave FMOPA za.h even/odd lane storage
                        const int cslot = ((n & 1u) ? 16 : 0) + int(n >> 1u);
                        if (is_w13) {
                            out_f32_a[size_t(m0 + m) * out_n + nt * 32u + n] = a0[m * 32u + cslot];
                            out_f32_b[size_t(m0 + m) * out_n + nt * 32u + n] = a1[m * 32u + cslot];
                        } else {
                            out_f32_a[size_t(m0 + m) * out_n + nt * 64u + n]        = a0[m * 32u + cslot];
                            out_f32_a[size_t(m0 + m) * out_n + nt * 64u + 32u + n]  = a1[m * 32u + cslot];
                        }
                    }
                }
            }
        }
        sm.ticket.store(ready_turn + 1ULL, std::memory_order_release);
    }

    for (uint32_t p = 0u; p < n_help; ++p) pthread_join(pth[p], nullptr);
    std::free(x_panel);
    for (uint32_t s = 0u; s < kSlots; ++s) {
        std::free(p0_buf[s]);
        std::free(p1_buf[s]);
    }
}

// Execute a single [m_count, N] B2 GEMM via real SME2p1 SMOPA za.s (L0..L35 B2 ONLY, rho < 0.4%,
// zero escape clipping: any row with outlier rho >= threshold OR escape scale > 122 routes to FMOPA za.h!).
void run_gemm_smopa_b2_pc(
    const Sme2p1EngineConfig& cfg,
    const Sme2p1Capabilities& caps,
    const uint32_t* w_tiles,
    const uint8_t* w_b2_csr,
    bool is_w13,
    uint32_t expert_id,
    const uint16_t* x_bf16,
    uint32_t m_count,
    uint32_t K,
    float* out_f32_a,
    float* out_f32_b,
    uint32_t& out_rows_fallback)
{
    const uint32_t n_nt = is_w13 ? kC4W13Nt : kC4W2_64Nt;
    const uint32_t n_sup = is_w13 ? kP3B2W13SuperKt : kP3B2W2SuperKt;
    const uint32_t out_n = is_w13 ? kMoeInter : kDim;
    const uint32_t num_kg = K / 32u;
    constexpr float kWScale = 1.0f / 512.0f;

    // Identify per-row outlier status (L1 MAD proxy 10 * mean(|x|))
    std::vector<float> x_f32(size_t(m_count) * K);
    std::vector<float> thr(m_count, 0.0f);
    std::vector<uint8_t> row_fallback(m_count, 0u);
    bool any_escape = (w_b2_csr != nullptr);
    for (uint32_t m = 0u; m < m_count; ++m) {
        float* xf = x_f32.data() + size_t(m) * K;
        for (uint32_t k = 0u; k < K; ++k) xf[k] = bf16_to_f32(x_bf16[size_t(m) * K + k]);
        const float rho = compute_l1_mad_outlier_rho(xf, K, cfg.outlier_mult, thr[m]);
        if (rho >= cfg.smopa_fallback_rho) {
            row_fallback[m] = 1u;
            out_rows_fallback++;
        }
    }
    // Check if any B2 row has escape scales > 122 (in 14S2/14B2 CSR header) -> exact FMOPA za.h!
    if (any_escape) {
        uint32_t magic = 0u;
        std::memcpy(&magic, w_b2_csr, sizeof(magic));
        uint32_t n_esc = 0u;
        if (magic == kP3B2SparseDirMagic) {
            B2SparseDirHeader hdr{};
            std::memcpy(&hdr, w_b2_csr, sizeof(hdr));
            n_esc = hdr.num_nonempty_rows;
        } else if (magic == kP3B2LegacyCsrMagic) {
            B2DeltaCsrHeader hdr{};
            std::memcpy(&hdr, w_b2_csr, sizeof(hdr));
            n_esc = hdr.num_escapes;
        }
        if (n_esc > 0u) {
            out_rows_fallback += m_count;
            run_gemm_fmopa_zah_pc(
                cfg, caps, w_tiles, w_b2_csr, is_w13, /*is_b2=*/true, kC4ExpBaseDefault,
                expert_id, x_bf16, m_count, K, out_f32_a, out_f32_b);
            return;
        }
    }
    (void)num_kg;

    // Quantize X into SMOPA panel layout [m_block, 256 K / 4, 32, 4] int8 (outliers zeroed & added via Omega)
    const uint32_t n_mb = (m_count + 31u) / 32u;
    std::vector<int8_t*> x_panels(size_t(n_mb) * n_sup);
    std::vector<float> x_sc_lo(n_mb, 1e-8f), x_sc_hi(n_mb, 1e-8f);
    struct OmegaEntry { uint32_t m; uint32_t k; float xv; };
    std::vector<std::vector<OmegaEntry>> omegas(n_mb);
    for (uint32_t mb = 0u; mb < n_mb; ++mb) {
        const uint32_t m0 = mb * 32u;
        const uint32_t mv = std::min(32u, m_count - m0);
        float am_lo = 0.0f, am_hi = 0.0f;
        for (uint32_t m = 0u; m < mv; ++m) {
            const float* xf = x_f32.data() + size_t(m0 + m) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                const float av = std::fabs(xf[k]);
                if (av <= thr[m0 + m]) {
                    if (m < 16u) am_lo = std::max(am_lo, av);
                    else am_hi = std::max(am_hi, av);
                } else {
                    omegas[mb].push_back(OmegaEntry{m, k, xf[k]});
                }
            }
        }
        x_sc_lo[mb] = std::max(am_lo, 1e-8f) / 127.0f;
        x_sc_hi[mb] = std::max(am_hi, 1e-8f) / 127.0f;
        for (uint32_t sup = 0u; sup < n_sup; ++sup) {
            int8_t* xp = static_cast<int8_t*>(alloc_aligned_16k(256u * 32u));
            x_panels[size_t(mb) * n_sup + sup] = xp;
            for (uint32_t m = 0u; m < mv; ++m) {
                const float inv_s = 1.0f / ((m < 16u) ? x_sc_lo[mb] : x_sc_hi[mb]);
                const float* xf = x_f32.data() + size_t(m0 + m) * K + sup * 256u;
                for (uint32_t k4 = 0u; k4 < 64u; ++k4) {
                    int8_t* dst = xp + k4 * 128u + ((m >= 16u) ? 64u : 0u) + (m & 15u) * 4u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float xv = xf[k4 * 4u + j];
                        dst[j] = (std::fabs(xv) > thr[m0 + m])
                            ? int8_t(0)
                            : static_cast<int8_t>(std::clamp(std::lrintf(xv * inv_s), -127L, 127L));
                    }
                }
            }
        }
    }

    // Run real hardware SMOPA za.s using unpack_b2_to_i8_panel
    int8_t* w_p0 = static_cast<int8_t*>(alloc_aligned_16k(256u * 32u));
    int8_t* w_p1 = static_cast<int8_t*>(alloc_aligned_16k(256u * 32u));
    alignas(64) uint8_t raw8320[kTileBytes];
    alignas(64) float c_p0[32 * 32];
    alignas(64) float c_p1[32 * 32];
    alignas(64) float rsc[32];
    std::vector<float> acc_p0(size_t(n_mb) * 32u * 32u, 0.0f);
    std::vector<float> acc_p1(size_t(n_mb) * 32u * 32u, 0.0f);

    for (uint32_t nt = 0u; nt < n_nt; ++nt) {
        std::fill(acc_p0.begin(), acc_p0.end(), 0.0f);
        std::fill(acc_p1.begin(), acc_p1.end(), 0.0f);
        for (uint32_t sup = 0u; sup < n_sup; ++sup) {
            if (is_w13) gather_b2_w13_supertile_8320(w_tiles, expert_id, nt, sup, raw8320);
            else gather_b2_w2_supertile_8320(w_tiles, expert_id, nt, sup, raw8320);
            unpack_b2_to_i8_panel(raw8320, w_p0, w_p1);
            for (uint32_t mb = 0u; mb < n_mb; ++mb) {
                rsc[0] = x_sc_lo[mb] * kWScale;
                rsc[16] = x_sc_hi[mb] * kWScale;
                std::memset(c_p0, 0, sizeof(c_p0));
                std::memset(c_p1, 0, sizeof(c_p1));
                kern_smopa_all4_movaz(x_panels[size_t(mb) * n_sup + sup], w_p0, c_p0, rsc, 16, 1, 1, 0, 0);
                kern_smopa_all4_movaz(x_panels[size_t(mb) * n_sup + sup], w_p1, c_p1, rsc, 16, 1, 1, 0, 0);
                float* a0 = acc_p0.data() + size_t(mb) * 32u * 32u;
                float* a1 = acc_p1.data() + size_t(mb) * 32u * 32u;
                for (int i = 0; i < 32 * 32; ++i) { a0[i] += c_p0[i]; a1[i] += c_p1[i]; }
            }
        }
        // Apply exact Omega corrections for outlier activation elements (rho < 0.4%)
        for (uint32_t mb = 0u; mb < n_mb; ++mb) {
            const uint32_t m0 = mb * 32u;
            const uint32_t mv = std::min(32u, m_count - m0);
            float* a0 = acc_p0.data() + size_t(mb) * 32u * 32u;
            float* a1 = acc_p1.data() + size_t(mb) * 32u * 32u;
            if (!omegas[mb].empty()) {
                for (uint32_t n = 0u; n < 32u; ++n) {
                    std::vector<float> w0(K), w1(K);
                    if (is_w13) {
                        Sme2p1MoeEngine::decode_w13_expert_row_f32(w_tiles, w_b2_csr, true, kC4ExpBaseDefault, expert_id, 0u, nt * 32u + n, w0.data());
                        Sme2p1MoeEngine::decode_w13_expert_row_f32(w_tiles, w_b2_csr, true, kC4ExpBaseDefault, expert_id, 1u, nt * 32u + n, w1.data());
                    } else {
                        Sme2p1MoeEngine::decode_w2_expert_row_f32(w_tiles, w_b2_csr, true, kC4ExpBaseDefault, expert_id, nt * 64u + n, w0.data());
                        Sme2p1MoeEngine::decode_w2_expert_row_f32(w_tiles, w_b2_csr, true, kC4ExpBaseDefault, expert_id, nt * 64u + 32u + n, w1.data());
                    }
                    for (const auto& oe : omegas[mb]) {
                        a0[oe.m * 32u + n] += oe.xv * w0[oe.k];
                        a1[oe.m * 32u + n] += oe.xv * w1[oe.k];
                    }
                }
            }
            for (uint32_t m = 0u; m < mv; ++m) {
                for (uint32_t n = 0u; n < 32u; ++n) {
                    if (is_w13) {
                        out_f32_a[size_t(m0 + m) * out_n + nt * 32u + n] = a0[m * 32u + n];
                        out_f32_b[size_t(m0 + m) * out_n + nt * 32u + n] = a1[m * 32u + n];
                    } else {
                        out_f32_a[size_t(m0 + m) * out_n + nt * 64u + n]       = a0[m * 32u + n];
                        out_f32_a[size_t(m0 + m) * out_n + nt * 64u + 32u + n] = a1[m * 32u + n];
                    }
                }
            }
        }
    }

    // Re-compute any outlier rows (rho >= 0.4%) exactly via FMOPA za.h
    bool has_fb = false;
    for (uint8_t f : row_fallback) has_fb |= (f != 0u);
    if (has_fb) {
        std::vector<float> fb_a(size_t(m_count) * out_n, 0.0f);
        std::vector<float> fb_b(is_w13 ? size_t(m_count) * out_n : 1u, 0.0f);
        run_gemm_fmopa_zah_pc(
            cfg, caps, w_tiles, w_b2_csr, is_w13, true, kC4ExpBaseDefault,
            expert_id, x_bf16, m_count, K, fb_a.data(), is_w13 ? fb_b.data() : nullptr);
        for (uint32_t m = 0u; m < m_count; ++m) {
            if (row_fallback[m]) {
                std::memcpy(out_f32_a + size_t(m) * out_n, fb_a.data() + size_t(m) * out_n, out_n * sizeof(float));
                if (is_w13) {
                    std::memcpy(out_f32_b + size_t(m) * out_n, fb_b.data() + size_t(m) * out_n, out_n * sizeof(float));
                }
            }
        }
    }

    std::free(w_p0);
    std::free(w_p1);
    for (int8_t* xp : x_panels) std::free(xp);
}
#endif // __aarch64__ && __APPLE__

void Sme2p1MoeEngine::run_single_expert_scalar_oracle(
    const CpuLayerMoeArgs& args,
    uint32_t expert_id,
    uint32_t row_off,
    uint32_t m_count,
    Sme2p1KernelMode mode,
    CpuLayerExecStats& stats)
{
    if (m_count == 0u || !args.x_sorted_bf16 || !args.y_sorted_bf16 || !args.w13_tiles || !args.w2_tiles) {
        return;
    }
    const bool w13_b2 = (v41_unpack_moe_scale_mode_w13(args.moe_scale_mode_byte) != kMoeScaleC4Inline4Bit);
    const bool w2_b2  = (v41_unpack_moe_scale_mode_w2(args.moe_scale_mode_byte)  != kMoeScaleC4Inline4Bit);

    std::vector<float> x_f32(size_t(m_count) * kDim);
    std::vector<float> thr_x(m_count, 0.0f);
    std::vector<float> rho_x(m_count, 0.0f);
    for (uint32_t m = 0u; m < m_count; ++m) {
        const uint16_t* xr = args.x_sorted_bf16 + size_t(row_off + m) * kDim;
        float* xf = x_f32.data() + size_t(m) * kDim;
        for (uint32_t k = 0u; k < kDim; ++k) xf[k] = bf16_to_f32(xr[k]);
        rho_x[m] = compute_l1_mad_outlier_rho(xf, kDim, cfg_.outlier_mult, thr_x[m]);
    }

    // W13 + SwiGLU -> h_f32 [m_count, kMoeInter]
    std::vector<float> h_f32(size_t(m_count) * kMoeInter, 0.0f);
    std::vector<float> w1_row(kDim), w3_row(kDim);
    for (uint32_t r = 0u; r < kMoeInter; ++r) {
        decode_w13_expert_row_f32(args.w13_tiles, args.w13_b2_csr, w13_b2, args.c4_exp_base_w13, expert_id, 0u, r, w1_row.data());
        decode_w13_expert_row_f32(args.w13_tiles, args.w13_b2_csr, w13_b2, args.c4_exp_base_w13, expert_id, 1u, r, w3_row.data());
        float w1_amax = 0.0f, w3_amax = 0.0f;
        for (uint32_t k = 0u; k < kDim; ++k) {
            w1_amax = std::max(w1_amax, std::fabs(w1_row[k]));
            w3_amax = std::max(w3_amax, std::fabs(w3_row[k]));
        }
        const bool w1_esc = w13_b2 && row_has_b2_escape_over_122(w1_row.data(), kDim);
        const bool w3_esc = w13_b2 && row_has_b2_escape_over_122(w3_row.data(), kDim);
        for (uint32_t m = 0u; m < m_count; ++m) {
            const float* xf = x_f32.data() + size_t(m) * kDim;
            const bool need_fb = (mode == Sme2p1KernelMode::kSmopa) &&
                (rho_x[m] >= cfg_.smopa_fallback_rho || w1_esc || w3_esc);
            const Sme2p1KernelMode eff = need_fb ? Sme2p1KernelMode::kFmopaZah : mode;
            if (eff != mode && r == 0u) stats.rows_fallback_fmopa++;
            float g = 0.0f, u = 0.0f;
            if (eff == Sme2p1KernelMode::kSmopa && w13_b2) {
                g = dot_smopa_in_l1d_omega(xf, w1_row.data(), kDim, cfg_.smopa_k_chunk, thr_x[m]);
                u = dot_smopa_in_l1d_omega(xf, w3_row.data(), kDim, cfg_.smopa_k_chunk, thr_x[m]);
            } else {
                g = dot_fmopa_zah_chunked_exact(xf, w1_row.data(), kDim, cfg_.fmopa_k_chunk, std::max(w1_amax, 0.75f));
                u = dot_fmopa_zah_chunked_exact(xf, w3_row.data(), kDim, cfg_.fmopa_k_chunk, std::max(w3_amax, 0.75f));
            }
            const float g_cl = std::min(g, args.swiglu_limit);
            const float u_cl = std::clamp(u, -args.swiglu_limit, args.swiglu_limit);
            const float sig = 1.0f / (1.0f + std::exp(-g_cl));
            h_f32[size_t(m) * kMoeInter + r] = g_cl * sig * u_cl;
        }
    }

    std::vector<float> thr_h(m_count, 0.0f);
    std::vector<float> rho_h(m_count, 0.0f);
    for (uint32_t m = 0u; m < m_count; ++m) {
        rho_h[m] = compute_l1_mad_outlier_rho(h_f32.data() + size_t(m) * kMoeInter, kMoeInter, cfg_.outlier_mult, thr_h[m]);
    }

    // W2 * rw_sorted -> direct BF16 y_sorted_bf16!
    std::vector<float> w2_row(kMoeInter);
    for (uint32_t r = 0u; r < kDim; ++r) {
        decode_w2_expert_row_f32(args.w2_tiles, args.w2_b2_csr, w2_b2, args.c4_exp_base_w2, expert_id, r, w2_row.data());
        const float w2_amax = std::accumulate(
            w2_row.begin(), w2_row.end(), 0.0f,
            [](float acc, float v) { return std::max(acc, std::fabs(v)); });
        const bool w2_esc = w2_b2 && row_has_b2_escape_over_122(w2_row.data(), kMoeInter);
        for (uint32_t m = 0u; m < m_count; ++m) {
            const float* hf = h_f32.data() + size_t(m) * kMoeInter;
            const bool need_fb = (mode == Sme2p1KernelMode::kSmopa) &&
                (rho_h[m] >= cfg_.smopa_fallback_rho || w2_esc);
            const Sme2p1KernelMode eff = need_fb ? Sme2p1KernelMode::kFmopaZah : mode;
            float y = 0.0f;
            if (eff == Sme2p1KernelMode::kSmopa && w2_b2) {
                y = dot_smopa_in_l1d_omega(hf, w2_row.data(), kMoeInter, cfg_.smopa_k_chunk, thr_h[m]);
            } else {
                y = dot_fmopa_zah_chunked_exact(hf, w2_row.data(), kMoeInter, cfg_.fmopa_k_chunk, std::max(w2_amax, 0.75f));
            }
            const float rw = args.rw_sorted ? args.rw_sorted[row_off + m] : 1.0f;
            args.y_sorted_bf16[size_t(row_off + m) * kDim + r] = f32_to_bf16_rn(y * rw);
        }
    }

    stats.experts_run++;
    if (mode == Sme2p1KernelMode::kSmopa) stats.experts_smopa++;
    else if (mode == Sme2p1KernelMode::kBfmopaZas) stats.experts_bfmopa++;
    else stats.experts_fmopa++;
}

void Sme2p1MoeEngine::run_single_expert(
    const CpuLayerMoeArgs& args,
    uint32_t expert_id,
    uint32_t row_off,
    uint32_t m_count,
    Sme2p1KernelMode mode,
    CpuLayerExecStats& stats)
{
    if (m_count == 0u || !args.x_sorted_bf16 || !args.y_sorted_bf16 || !args.w13_tiles || !args.w2_tiles) {
        return;
    }
#if defined(__aarch64__) && defined(__APPLE__)
    const Sme2p1Capabilities& caps = init_capabilities();
    if (caps.fmopa_zah_movaz_ok) {
        const bool w13_b2 = (v41_unpack_moe_scale_mode_w13(args.moe_scale_mode_byte) != kMoeScaleC4Inline4Bit);
        const bool w2_b2  = (v41_unpack_moe_scale_mode_w2(args.moe_scale_mode_byte)  != kMoeScaleC4Inline4Bit);
        const uint16_t* x_ptr = args.x_sorted_bf16 + size_t(row_off) * kDim;
        std::vector<float> g_f32(size_t(m_count) * kMoeInter, 0.0f);
        std::vector<float> u_f32(size_t(m_count) * kMoeInter, 0.0f);
        std::vector<uint16_t> h_bf16(size_t(m_count) * kMoeInter, 0u);
        std::vector<float> y_f32(size_t(m_count) * kDim, 0.0f);

        if (mode == Sme2p1KernelMode::kSmopa && w13_b2 && caps.smstart_canary_ok) {
            run_gemm_smopa_b2_pc(
                cfg_, caps, args.w13_tiles, args.w13_b2_csr, true, expert_id,
                x_ptr, m_count, kDim, g_f32.data(), u_f32.data(), stats.rows_fallback_fmopa);
        } else {
            run_gemm_fmopa_zah_pc(
                cfg_, caps, args.w13_tiles, args.w13_b2_csr, true, w13_b2, args.c4_exp_base_w13,
                expert_id, x_ptr, m_count, kDim, g_f32.data(), u_f32.data());
        }

        // Vectorized NEON SwiGLU -> BF16
        run_swiglu_neon_bf16(
            g_f32.data(), u_f32.data(), h_bf16.data(),
            static_cast<int>(size_t(m_count) * kMoeInter), args.swiglu_limit);

        if (mode == Sme2p1KernelMode::kSmopa && w2_b2 && caps.smstart_canary_ok) {
            run_gemm_smopa_b2_pc(
                cfg_, caps, args.w2_tiles, args.w2_b2_csr, false, expert_id,
                h_bf16.data(), m_count, kMoeInter, y_f32.data(), nullptr, stats.rows_fallback_fmopa);
        } else {
            run_gemm_fmopa_zah_pc(
                cfg_, caps, args.w2_tiles, args.w2_b2_csr, false, w2_b2, args.c4_exp_base_w2,
                expert_id, h_bf16.data(), m_count, kMoeInter, y_f32.data(), nullptr);
        }

        // Direct BF16 weighted write to shared UMA y_sorted_bf16
        for (uint32_t m = 0u; m < m_count; ++m) {
            const float rw = args.rw_sorted ? args.rw_sorted[row_off + m] : 1.0f;
            uint16_t* yr = args.y_sorted_bf16 + size_t(row_off + m) * kDim;
            const float* yf = y_f32.data() + size_t(m) * kDim;
            for (uint32_t r = 0u; r < kDim; ++r) {
                yr[r] = f32_to_bf16_rn(yf[r] * rw);
            }
        }
        stats.experts_run++;
        // On M5 Ultra production single-expert path, kBfmopaZas routes through run_gemm_fmopa_zah_pc
        // (FMOPA za.h); report actual kernel executed instead of misreporting experts_bfmopa.
        if (mode == Sme2p1KernelMode::kSmopa && (w13_b2 || w2_b2) && caps.smstart_canary_ok) {
            stats.experts_smopa++;
        } else {
            stats.experts_fmopa++;
        }
        return;
    }
#endif
    run_single_expert_scalar_oracle(args, expert_id, row_off, m_count, mode, stats);
}

CpuLayerExecStats Sme2p1MoeEngine::run_layer_experts(const CpuLayerMoeArgs& args) {
    CpuLayerExecStats stats{};
    if (!cfg_.enabled() || args.num_cpu_experts == 0u || !args.cpu_expert_ids ||
        !args.expert_counts || !args.expert_offsets) {
        return stats;
    }
    if (last_step_overran_) {
        // Automatic deadline guard: drop E_cpu=0 for one step to protect Metal watchdog.
        last_step_overran_ = false;
        return stats;
    }

    init_capabilities();
    const uint64_t t0 = now_ns();
    const Sme2p1KernelMode w13_mode = resolve_tensor_kernel(
        cfg_, args.layer_idx, /*is_w2=*/false, args.moe_scale_mode_byte, /*outlier_rho=*/0.0f);
    const Sme2p1KernelMode w2_mode = resolve_tensor_kernel(
        cfg_, args.layer_idx, /*is_w2=*/true, args.moe_scale_mode_byte, /*outlier_rho=*/0.0f);
    // Use FMOPA za.h if either W13 or W2 requires exact FP16 (e.g. L36..L39 C4 or L39 W2)
    const Sme2p1KernelMode eff_mode =
        (w13_mode == Sme2p1KernelMode::kFmopaZah || w2_mode == Sme2p1KernelMode::kFmopaZah)
        ? Sme2p1KernelMode::kFmopaZah
        : w13_mode;

    for (uint32_t i = 0u; i < args.num_cpu_experts; ++i) {
        const uint32_t eid = args.cpu_expert_ids[i];
        if (eid >= args.num_experts) continue;
        const uint32_t m_count = args.expert_counts[eid];
        const uint32_t row_off = args.expert_offsets[eid];
        if (m_count == 0u) continue;
        run_single_expert(args, eid, row_off, m_count, eff_mode, stats);
    }

    stats.elapsed_ms = double(now_ns() - t0) * 1e-6;
    if (cfg_.deadline_ms > 0.0f && stats.elapsed_ms > double(cfg_.deadline_ms)) {
        stats.deadline_overrun = true;
        last_step_overran_ = true;
    }
    return stats;
}

PureCpuBenchResult Sme2p1MoeEngine::run_pure_cpu_fmopa_vs_smopa_bench(int reps, int pc_jobs) {
    PureCpuBenchResult res{};
    res.caps = init_capabilities();
    run_bench_sqnr_checks(res);

#if defined(__aarch64__) && defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t w13_bytes = size_t(kW13Nt) * kW13SuperKt * kTileBytes;
    const size_t w2_bytes = size_t(kW2Nt) * kW2SuperKt * kTileBytes;
    uint8_t* w13_b2 = static_cast<uint8_t*>(alloc_aligned_16k(w13_bytes));
    uint8_t* w2_b2 = static_cast<uint8_t*>(alloc_aligned_16k(w2_bytes));
    for (size_t i = 0; i < w13_bytes; ++i) w13_b2[i] = uint8_t(i * 131u + 17u);
    for (size_t i = 0; i < w2_bytes; ++i) w2_b2[i] = uint8_t(i * 97u + 31u);

    constexpr int64_t kBenchAStride = 4096;
    constexpr int64_t kBenchBStride = 16384;
    constexpr int64_t kBenchMaxTiles = 160;
    int8_t* x_i8 = static_cast<int8_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchAStride + kD * 64)));
    uint16_t* x_f16 = static_cast<uint16_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchAStride + kD * 64 * 2)));
    uint16_t* x_bf16 = static_cast<uint16_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchAStride + kD * 64 * 2)));
    uint16_t* x_in_bf16 = static_cast<uint16_t*>(alloc_aligned_16k(64 * kD * 2));
    int8_t* w_i8 = static_cast<int8_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchBStride + kD * 32)));
    uint16_t* w_f16 = static_cast<uint16_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchBStride + kD * 32 * 2)));
    uint16_t* w_bf16 = static_cast<uint16_t*>(alloc_aligned_16k(size_t(kBenchMaxTiles * kBenchBStride + kD * 64 * 2)));
    uint16_t* x_f16_pc = static_cast<uint16_t*>(alloc_aligned_16k(65536u));
    int8_t* x_i8_pc = static_cast<int8_t*>(alloc_aligned_16k(32768u));
    for (int i = 0; i < 32768; ++i) {
        x_f16_pc[i] = f32_to_f16_rn(float((i % 127) - 63) * 0.015625f);
        x_i8_pc[i] = static_cast<int8_t>((i % 127) - 63);
    }
    float* c_buf = static_cast<float*>(alloc_aligned_16k(64 * 64 * 4));
    float* rsc_i8 = static_cast<float*>(alloc_aligned_16k(64 * 4));
    float* rsc_f16 = static_cast<float*>(alloc_aligned_16k(64 * 4));
    float* sg_g = static_cast<float*>(alloc_aligned_16k(64 * kI * 4));
    float* sg_u = static_cast<float*>(alloc_aligned_16k(64 * kI * 4));
    uint16_t* sg_h = static_cast<uint16_t*>(alloc_aligned_16k(64 * kI * 2));
    for (int i = 0; i < 64; ++i) { rsc_i8[i] = 0.01f; rsc_f16[i] = 8.0f; }
    for (int i = 0; i < 64 * kD; ++i) x_in_bf16[i] = f32_to_bf16_rn(float((i % 257) - 128) * 0.01f);
    for (int i = 0; i < 64 * kI; ++i) { sg_g[i] = 0.3f; sg_u[i] = 0.7f; }

    const uint64_t tp0 = now_ns();
    for (int r = 0; r < 20; ++r) (void)pack_x_bf16_to_f16_scaled(x_in_bf16, x_f16, 64, kD, cfg_.fmopa_k_chunk);
    res.x_bf16_to_f16_pack_ms = double(now_ns() - tp0) * 1e-6 / 20.0;

    const uint64_t ts0 = now_ns();
    for (int r = 0; r < 20; ++r) run_swiglu_neon_bf16(sg_g, sg_u, sg_h, 64 * kI, 10.0f);
    res.neon_swiglu_bf16_ms = double(now_ns() - ts0) * 1e-6 / 20.0;

    if (res.caps.smstart_canary_ok) {
        const int64_t ks16 = int64_t(cfg_.smopa_k_chunk / 16u);
        const int64_t nch_s_w13 = kD / int(cfg_.smopa_k_chunk);
        const int64_t nch_s_w2 = kI / int(cfg_.smopa_k_chunk);
        const int64_t rem_s_w2 = kI % int(cfg_.smopa_k_chunk);
        const uint64_t t0 = now_ns();
        for (int r = 0; r < reps; ++r) {
            kern_smopa_all4_movaz(x_i8, w_i8, c_buf, rsc_i8, ks16, nch_s_w13, 144, kBenchAStride, kBenchBStride);
            kern_smopa_all4_movaz(x_i8, w_i8, c_buf, rsc_i8, ks16, nch_s_w2, 160, kBenchAStride, kBenchBStride);
            if (rem_s_w2 > 0) kern_smopa_all4_movaz(x_i8, w_i8, c_buf, rsc_i8, rem_s_w2 / 16, 1, 160, kBenchAStride, kBenchBStride);
        }
        res.smopa_1t_ms = double(now_ns() - t0) * 1e-6 / double(std::max(reps, 1));
        res.smopa_1t_tops = (kExpOpsMe64 * 1e-12) / (res.smopa_1t_ms * 1e-3);

        const uint64_t tb0 = now_ns();
        for (int r = 0; r < reps; ++r) {
            kern_bfmopa_zas_all4_movaz(x_bf16, w_bf16, c_buf, 128, 5, 144, kBenchAStride, kBenchBStride);
            kern_bfmopa_zas_all4_movaz(x_bf16, w_bf16, c_buf, 128, 2, 160, kBenchAStride, kBenchBStride);
            kern_bfmopa_zas_all4_movaz(x_bf16, w_bf16, c_buf, 32, 1, 160, kBenchAStride, kBenchBStride);
        }
        res.bfmopa_1t_ms = double(now_ns() - tb0) * 1e-6 / double(std::max(reps, 1));
        res.bfmopa_1t_tflops = (kExpOpsMe64 * 1e-12) / (res.bfmopa_1t_ms * 1e-3);
    }

    if (res.caps.fmopa_zah_movaz_ok) {
        const int64_t ks4 = int64_t(cfg_.fmopa_k_chunk / 4u);
        const int64_t nch_f_w13 = kD / int(cfg_.fmopa_k_chunk);
        const int64_t nch_f_w2 = kI / int(cfg_.fmopa_k_chunk);
        const int64_t rem_f_w2 = kI % int(cfg_.fmopa_k_chunk);
        const uint64_t tf0 = now_ns();
        for (int r = 0; r < reps; ++r) {
            kern_fmopa_zah_chunked_fp32(x_f16, w_f16, c_buf, rsc_f16, ks4, nch_f_w13, 144, kBenchAStride, kBenchBStride);
            kern_fmopa_zah_chunked_fp32(x_f16, w_f16, c_buf, rsc_f16, ks4, nch_f_w2, 160, kBenchAStride, kBenchBStride);
            if (rem_f_w2 > 0) kern_fmopa_zah_chunked_fp32(x_f16, w_f16, c_buf, rsc_f16, rem_f_w2 / 4, 1, 160, kBenchAStride, kBenchBStride);
        }
        res.fmopa_zah_1t_ms = double(now_ns() - tf0) * 1e-6 / double(std::max(reps, 1));
        res.fmopa_zah_1t_tflops = (kExpOpsMe64 * 1e-12) / (res.fmopa_zah_1t_ms * 1e-3);

        // Cache-line-isolated 1-cluster producer-consumer bench with full 8,320 B (128/128-block)
        // B2 tile decode, hoisted smstart/smstop, acquire-release slot sync, and non-zero strides!
        auto run_pc = [&](bool fmopa_mode) -> double {
            struct alignas(128) SlotState {
                std::atomic<uint64_t> ticket{0ULL}; // Even=producer turn, Odd=consumer turn
            };
            constexpr int kExpTiles = kW13Nt * kW13SuperKt + kW2Nt * kW2SuperKt; // 2160
            constexpr int kSlots = 32;
            const int total_tiles = pc_jobs * kExpTiles;
            std::vector<SlotState> slot_state(kSlots);
            std::vector<int8_t*> ri8(kSlots);
            std::vector<uint16_t*> rf16(kSlots);
            for (int i = 0; i < kSlots; ++i) {
                ri8[i] = static_cast<int8_t*>(alloc_aligned_16k(16384));
                rf16[i] = static_cast<uint16_t*>(alloc_aligned_16k(32768));
            }
            const int n_help = std::max<int>(1, int(cfg_.threads_per_cluster) - 1);
            const bool use_luti4 = fmopa_mode && cfg_.use_instream_luti4 && res.caps.luti4_zt0_ok;
            const auto& luts = get_luts();
            struct HelperCtx {
                int p_idx;
                int n_help;
                int total_tiles;
                bool fmopa_mode;
                bool use_luti4;
                const uint8_t* w13_b2;
                const uint8_t* w2_b2;
                const LutTables* luts;
                std::vector<SlotState>* slot_state;
                std::vector<int8_t*>* ri8;
                std::vector<uint16_t*>* rf16;
            };
            auto helper_entry = [](void* arg) -> void* {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                auto* c = static_cast<HelperCtx*>(arg);
                alignas(64) uint16_t sc512[512];
                alignas(64) uint16_t dec16k[64 * 256];
                for (int t = c->p_idx; t < c->total_tiles; t += c->n_help) {
                    const int slot = t % kSlots;
                    const uint64_t my_turn = 2ULL * uint64_t(t / kSlots);
                    auto& st = (*c->slot_state)[slot].ticket;
                    while (st.load(std::memory_order_acquire) != my_turn) {
                        __asm__ volatile("yield" ::: "memory");
                    }
                    const int ti = t % kExpTiles;
                    const uint8_t* src = (ti < kW13Nt * kW13SuperKt)
                        ? (c->w13_b2 + size_t(ti) * kTileBytes)
                        : (c->w2_b2 + size_t(ti - kW13Nt * kW13SuperKt) * kTileBytes);
                    if (c->use_luti4) {
                        for (int r = 0; r < 64; ++r) {
                            for (int kg = 0; kg < 8; ++kg) {
                                const uint32_t s = (src[r * 2 + (kg >> 2)] >> ((kg & 3) * 2)) & 3u;
                                sc512[r * 8 + kg] = f32_to_f16_rn(std::ldexp(1.0f, int(s) - 3));
                            }
                        }
                        // FULL 8,320 B B2 tile decode (all 128/128 blocks, hoisted smstart/smstop + zt0)
                        // followed by apples-to-apples panel transpose matching production run_gemm_fmopa_zah_pc!
                        sme2_luti4_fmul_decode_b2_tile_f16(c->luts->e2m1_f16, src, sc512, dec16k);
                        transpose_decoded_64x256_to_f16_panels(
                            dec16k, (*c->rf16)[slot], (*c->rf16)[slot] + 8192);
                    } else if (c->fmopa_mode) {
                        unpack_b2_to_f16_panel(src, (*c->rf16)[slot], (*c->rf16)[slot] + 8192);
                    } else {
                        unpack_b2_to_i8_panel(src, (*c->ri8)[slot], (*c->ri8)[slot] + 8192);
                    }
                    st.store(my_turn + 1ULL, std::memory_order_release);
                }
                return nullptr;
            };
            std::vector<HelperCtx> ctxs(static_cast<size_t>(n_help));
            std::vector<pthread_t> th(static_cast<size_t>(n_help));
            const uint64_t t0 = now_ns();
            for (int i = 0; i < n_help; ++i) {
                ctxs[static_cast<size_t>(i)] = HelperCtx{
                    i, n_help, total_tiles, fmopa_mode, use_luti4,
                    w13_b2, w2_b2, &luts, &slot_state, &ri8, &rf16};
                pthread_create(&th[static_cast<size_t>(i)], nullptr, helper_entry, &ctxs[static_cast<size_t>(i)]);
            }
            for (int t = 0; t < total_tiles; ++t) {
                const int slot = t % kSlots;
                const uint64_t ready_turn = 2ULL * uint64_t(t / kSlots) + 1ULL;
                auto& st = slot_state[slot].ticket;
                while (st.load(std::memory_order_acquire) != ready_turn) {
                    __asm__ volatile("yield" ::: "memory");
                }
                if (fmopa_mode) {
                    // Consumes FULL (M=64, N=64, K=256) super-tile = 2 x (M=64, N=32, K=256) with non-zero strides
                    kern_fmopa_zah_chunked_fp32(x_f16_pc, rf16[slot], c_buf, rsc_f16, 64, 1, 2, 32768, 16384);
                } else {
                    // Consumes FULL (M=64, N=64, K=256) super-tile = 2 m_halves x 2 n_tiles with non-zero strides
                    kern_smopa_all4_movaz(x_i8_pc,         ri8[slot], c_buf, rsc_i8, 16, 1, 2, 8192, 8192);
                    kern_smopa_all4_movaz(x_i8_pc + 16384, ri8[slot], c_buf, rsc_i8, 16, 1, 2, 8192, 8192);
                }
                st.store(ready_turn + 1ULL, std::memory_order_release);
                if (((t + 1) % kExpTiles) == 0) {
                    run_swiglu_neon_bf16(sg_g, sg_u, sg_h, 64 * kI, 10.0f);
                }
            }
            for (int i = 0; i < n_help; ++i) pthread_join(th[static_cast<size_t>(i)], nullptr);
            const double ms = double(now_ns() - t0) * 1e-6 / double(std::max(pc_jobs, 1));
            for (int i = 0; i < kSlots; ++i) { std::free(ri8[i]); std::free(rf16[i]); }
            return ms;
        };
        res.fmopa_zah_pc_ms = run_pc(true);
        res.fmopa_zah_pc_tflops = (kExpOpsMe64 * 1e-12) / (res.fmopa_zah_pc_ms * 1e-3);
        res.smopa_pc_ms = run_pc(false);
        res.smopa_pc_tops = (kExpOpsMe64 * 1e-12) / (res.smopa_pc_ms * 1e-3);
    }

    std::free(w13_b2); std::free(w2_b2);
    std::free(x_i8); std::free(x_f16); std::free(x_bf16); std::free(x_in_bf16);
    std::free(w_i8); std::free(w_f16); std::free(w_bf16);
    std::free(x_f16_pc); std::free(x_i8_pc);
    std::free(c_buf); std::free(rsc_i8); std::free(rsc_f16);
    std::free(sg_g); std::free(sg_u); std::free(sg_h);
#endif
    res.winner = (res.fmopa_zah_pc_tflops >= res.smopa_pc_tops || res.smopa_pc_tops <= 0.0)
        ? "fmopa_zah"
        : "smopa";
    return res;
}

} // namespace omlx::v41::sme2p1
