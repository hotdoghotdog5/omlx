# SPDX-License-Identifier: MIT
"""Live GPU A/B verification tests for UP1-P07 (mod-80, Last-Arriver Split-K, HyTiS, S_K=20, Stream-K).

Run strictly inside the hardware FIFO queue (`run_exclusive.sh`), never directly!
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
from collections.abc import Iterator

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SDK_PATH = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")

HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "v41_metal41_abi.h"
#include "dense_mxfp8_dispatch.h"
#include "moe_c4_b2_pack.h"
#include "moe_dispatch.h"
#include "mhc_gate_multiseq_dispatch.h"
#include "ecf4_engram_pack.h"
#include "head_embed_engram_dispatch.h"
#include "indexer_w0p1v2_dispatch.h"
#include "dspark_pack.h"
#include "dspark_q4_dispatch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDimLocal = 5120u;
constexpr uint32_t kInterLocal = 2304u;

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint8_t f32_to_fp8_e4m3_simple(float x, uint8_t sc_ue8m0) {
    const float sc = std::ldexp(1.0f, int(sc_ue8m0) - 127);
    const float v = std::clamp(x / sc, -448.0f, 448.0f);
    // Brute-force nearest valid E4M3FN code (excluding 0x7F/0xFF NaN)
    uint8_t best = 0;
    float best_err = 1e30f;
    const uint8_t sgn = (v < 0.0f) ? 0x80u : 0x00u;
    const float av = std::fabs(v);
    for (uint32_t c = 0; c < 127; ++c) {
        const uint32_t exp = (c >> 3) & 0xFu;
        const uint32_t man = c & 0x7u;
        const float mag = (exp == 0)
            ? std::ldexp(float(man), -9)
            : std::ldexp(1.0f + float(man) * 0.125f, int(exp) - 7);
        const float err = std::fabs(av - mag);
        if (err < best_err) {
            best_err = err;
            best = uint8_t(sgn | c);
        }
    }
    return best;
}

double rel_l2_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double fa = double(bf16_to_f32(a[i]));
        const double fb = double(bf16_to_f32(b[i]));
        const double d = fa - fb;
        num += d * d;
        den += fb * fb;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes, const void* init = nullptr) {
    const size_t sz = std::max<size_t>(bytes, 256u);
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (!b) {
        std::cerr << "FATAL: newBufferWithLength failed for " << sz << "\n";
        std::exit(2);
    }
    if (init && bytes > 0) std::memcpy(b.contents, init, bytes);
    else std::memset(b.contents, 0, sz);
    return b;
}

struct Mtl4Ctx {
    id<MTLDevice> dev = nil;
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4CommandAllocator> alloc = nil;
    id<MTL4CommandBuffer> cb = nil;
    id<MTL4ArgumentTable> at = nil;
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0;
    id<MTLResidencySet> rs = nil;

    bool init(std::string& err) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { err = "No Metal device"; return false; }
        q4 = [dev newMTL4CommandQueue];
        alloc = [dev newCommandAllocator];
        cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 31;
        NSError* ns_err = nil;
        at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        if (!at) { err = "newArgumentTable failed"; return false; }
        ev = [dev newSharedEvent];
        ev.signaledValue = 0;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 256;
        rs = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        if (!rs) { err = "newResidencySet failed"; return false; }
        [q4 addResidencySet:rs];
        return q4 && alloc && cb && ev;
    }

    void make_resident(id<MTLBuffer> b) {
        if (b) {
            [rs addAllocation:b];
            [rs commit];
        }
    }

    id<MTL4ComputeCommandEncoder> begin() {
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        return [cb computeCommandEncoder];
    }

    void commit_and_wait(id<MTL4ComputeCommandEncoder> enc) {
        [enc endEncoding];
        [cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = {cb};
        [q4 commit:cbs count:1];
        const uint64_t target = ++ev_val;
        [q4 signalEvent:ev value:target];
        if (![ev waitUntilSignaledValue:target timeoutMS:10000]) {
            std::cerr << "FATAL: MTL4 wait timeout\n";
            std::exit(3);
        }
    }
};

void fill_rand_bf16(std::mt19937& rng, std::vector<uint16_t>& out, float scale = 0.25f) {
    std::normal_distribution<float> nd(0.0f, scale);
    for (auto& v : out) v = f32_to_bf16(nd(rng));
}

void fill_rand_fp8_2d(
    std::mt19937& rng, uint32_t N, uint32_t K,
    std::vector<uint8_t>& w_out, std::vector<uint8_t>& s_out, uint8_t sc_val = 123u)
{
    w_out.resize(size_t(N) * size_t(K));
    s_out.assign((size_t(N) / 32u) * (size_t(K) / 32u), sc_val);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    for (size_t i = 0; i < w_out.size(); ++i) {
        w_out[i] = f32_to_fp8_e4m3_simple(nd(rng), sc_val);
    }
}

void build_rope_f32(uint32_t layer_idx, uint32_t max_pos, std::vector<float>& cos_o, std::vector<float>& sin_o) {
    cos_o.resize(size_t(max_pos) * 32u);
    sin_o.resize(size_t(max_pos) * 32u);
    omlx::v41::p4::build_layer_rope_tables(layer_idx, max_pos, cos_o.data(), sin_o.data());
}

// ============================================================================
// Subtest (a): P4 Last-Arriver Split-K vs 2-pass 8-SG bit-exact parity (0.000 nats)
// ============================================================================
int run_p4_last_arriver(const std::string& native_dir) {
    Mtl4Ctx ctx;
    std::string err;
    if (!ctx.init(err)) { std::cerr << err << "\n"; return 1; }

    omlx::v41::p4::DenseMxfp8Dispatcher disp;
    if (!disp.initialize(
            ctx.dev,
            native_dir + "/include/v41_metal41_abi.h",
            native_dir + "/dense/dense_mxfp8_dispatch.h",
            native_dir + "/shaders/p4_dense_mxfp8_nax.metal",
            &err)) {
        std::cerr << "P4 init failed: " << err << "\n";
        return 1;
    }

    std::mt19937 rng(20261225);
    id<MTLBuffer> part_buf = alloc_shared(ctx.dev, 64ULL << 20);
    id<MTLBuffer> cnt_buf = alloc_shared(ctx.dev, kP4SplitKCntBytes);
    id<MTLBuffer> arg_buf = alloc_shared(ctx.dev, 4096);
    std::vector<float> cos_t, sin_t;
    build_rope_f32(2u, 256u, cos_t, sin_t);
    id<MTLBuffer> cos_buf = alloc_shared(ctx.dev, cos_t.size() * 4, cos_t.data());
    id<MTLBuffer> sin_buf = alloc_shared(ctx.dev, sin_t.size() * 4, sin_t.data());
    ctx.make_resident(part_buf); ctx.make_resident(cnt_buf); ctx.make_resident(arg_buf);
    ctx.make_resident(cos_buf); ctx.make_resident(sin_buf);

    auto run_case = [&](const char* name, omlx::v41::p4::DenseOpKind op,
                        uint32_t M, uint32_t N, uint32_t N1, uint32_t K, uint32_t SK) -> bool {
        const uint32_t a_cols = (op == omlx::v41::p4::DenseOpKind::kWoAActQuant) ? 32768u : K;
        std::vector<uint16_t> a_host(size_t(M) * size_t(a_cols));
        fill_rand_bf16(rng, a_host, 0.25f);
        std::vector<uint8_t> w1, s1, w2, s2;
        const bool dual = (op == omlx::v41::p4::DenseOpKind::kWqAWkv ||
                           op == omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU);
        const uint32_t n2 = (op == omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU) ? N : (N - N1);
        fill_rand_fp8_2d(rng, N1, K, w1, s1, 123u);
        if (dual) fill_rand_fp8_2d(rng, n2, K, w2, s2, 123u);

        id<MTLBuffer> a_buf = alloc_shared(ctx.dev, a_host.size() * 2, a_host.data());
        id<MTLBuffer> w1_buf = alloc_shared(ctx.dev, w1.size(), w1.data());
        id<MTLBuffer> s1_buf = alloc_shared(ctx.dev, s1.size(), s1.data());
        id<MTLBuffer> w2_buf = dual ? alloc_shared(ctx.dev, w2.size(), w2.data()) : nil;
        id<MTLBuffer> s2_buf = dual ? alloc_shared(ctx.dev, s2.size(), s2.data()) : nil;
        const bool split_out = (op == omlx::v41::p4::DenseOpKind::kWqAWkv);
        const size_t c1_elems = size_t(M) * size_t(split_out ? N1 : N);
        const size_t c2_elems = split_out ? (size_t(M) * size_t(N - N1)) : 0u;
        id<MTLBuffer> c1_ref = alloc_shared(ctx.dev, c1_elems * 2);
        id<MTLBuffer> c2_ref = split_out ? alloc_shared(ctx.dev, c2_elems * 2) : nil;
        id<MTLBuffer> c1_la  = alloc_shared(ctx.dev, c1_elems * 2);
        id<MTLBuffer> c2_la  = split_out ? alloc_shared(ctx.dev, c2_elems * 2) : nil;
        ctx.make_resident(a_buf); ctx.make_resident(w1_buf); ctx.make_resident(s1_buf);
        if (dual) { ctx.make_resident(w2_buf); ctx.make_resident(s2_buf); }
        ctx.make_resident(c1_ref); ctx.make_resident(c1_la);
        if (split_out) { ctx.make_resident(c2_ref); ctx.make_resident(c2_la); }

        omlx::v41::p4::DenseRegimePlan plan{};
        plan.regime = omlx::v41::p4::DenseRegime::kComputeNaxB4to256;
        plan.bm = 32u;
        plan.sk = SK;
        plan.rows_per_tg = 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = (op == omlx::v41::p4::DenseOpKind::kWoAActQuant) ? 0u : 4u;

        auto launch = [&](uint32_t mode, id<MTLBuffer> c1, id<MTLBuffer> c2) {
            P4DenseGemmArgs gm{};
            gm.a_ptr = a_buf.gpuAddress;
            gm.b_ptr = w1_buf.gpuAddress;
            gm.bs2d_ptr = s1_buf.gpuAddress;
            gm.b2_ptr = dual ? w2_buf.gpuAddress : 0ULL;
            gm.bs2d_2_ptr = dual ? s2_buf.gpuAddress : 0ULL;
            gm.c_ptr = c1.gpuAddress;
            gm.c2_ptr = split_out ? c2.gpuAddress : 0ULL;
            gm.part_ptr = part_buf.gpuAddress;
            gm.cos_ptr = cos_buf.gpuAddress;
            gm.sin_ptr = sin_buf.gpuAddress;
            gm.M = M; gm.N = N; gm.N1 = N1; gm.K = K;
            gm.SK = SK; gm.K_chunk = K / SK;
            gm.layer_idx = 2u; gm.rope_pos_mode = kP4RopePosLinear;
            gm.swizzle_g = plan.swizzle_g;
            gm.swiglu_limit = 10.0f; gm.rope_mode = kRopeModeTable;
            gm.splitk_mode = mode;
            const uint64_t cnt_addr = cnt_buf.gpuAddress;
            gm.splitk_cnt_lo = uint32_t(cnt_addr & 0xFFFFFFFFULL);
            gm.splitk_cnt_hi = uint32_t(cnt_addr >> 32);
            std::memcpy(arg_buf.contents, &gm, sizeof(gm));
            auto enc = ctx.begin();
            disp.encode_nax_gemm(enc, ctx.at, op, M, N, K, arg_buf.gpuAddress, &plan, mode);
            ctx.commit_and_wait(enc);
        };

        std::memset(cnt_buf.contents, 0, kP4SplitKCntBytes);
        launch(kP4SplitKModeFallback2Pass, c1_ref, c2_ref);
        launch(kP4SplitKModeLastArriver, c1_la, c2_la);
        // Check self-resetting atomic counters are all zero after Last-Arriver
        const auto* cnt_u32 = static_cast<const uint32_t*>(cnt_buf.contents);
        uint32_t dirty_cnt = 0;
        for (size_t i = 0; i < kP4SplitKCntBytes / 4u; ++i) dirty_cnt += (cnt_u32[i] != 0u);
        if (dirty_cnt != 0u) {
            std::cerr << "FAIL " << name << ": dirty_cnt=" << dirty_cnt << "\n";
            return false;
        }
        const int cmp1 = std::memcmp(c1_ref.contents, c1_la.contents, c1_elems * 2);
        const int cmp2 = split_out ? std::memcmp(c2_ref.contents, c2_la.contents, c2_elems * 2) : 0;
        // Run a second time to verify repeat bit-exactness with self-reset counters
        std::memset(c1_la.contents, 0x5A, c1_elems * 2);
        if (split_out) std::memset(c2_la.contents, 0x5A, c2_elems * 2);
        launch(kP4SplitKModeLastArriver, c1_la, c2_la);
        const int cmp1_r = std::memcmp(c1_ref.contents, c1_la.contents, c1_elems * 2);
        const int cmp2_r = split_out ? std::memcmp(c2_ref.contents, c2_la.contents, c2_elems * 2) : 0;
        if (cmp1 != 0 || cmp2 != 0 || cmp1_r != 0 || cmp2_r != 0) {
            std::cerr << "FAIL " << name << ": bit mismatch cmp=" << cmp1 << "," << cmp2
                      << " repeat=" << cmp1_r << "," << cmp2_r << "\n";
            return false;
        }
        std::cout << "PASS last_arriver " << name << " (0 bit diffs, dirty_cnt=0)\n";
        return true;
    };

    bool ok = true;
    ok &= run_case("wq_a_wkv_M32_SK4", omlx::v41::p4::DenseOpKind::kWqAWkv, 32, 1792, 1280, 5120, 4);
    ok &= run_case("wq_a_wkv_M37_SK4_gm", omlx::v41::p4::DenseOpKind::kWqAWkv, 37, 1792, 1280, 5120, 4);
    ok &= run_case("wq_b_rope_M48_SK2", omlx::v41::p4::DenseOpKind::kWqBRope, 48, 4096, 4096, 1280, 2);
    ok &= run_case("wo_a_aq_M48_SK2", omlx::v41::p4::DenseOpKind::kWoAActQuant, 48, 8192, 8192, 4096, 2);
    ok &= run_case("sh_w13_swiglu_M48_SK4", omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 48, 2304, 2304, 5120, 4);
    ok &= run_case("sh_w13_swiglu_M37_SK4_gm", omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 37, 2304, 2304, 5120, 4);
    return ok ? 0 : 1;
}

// ============================================================================
// Subtest (b): P3 HyTiS 2-level W13 vs bucket W13 bit-exact parity (0.000 nats)
// ============================================================================
int run_p3_hytis(const std::string& native_dir) {
    Mtl4Ctx ctx;
    std::string err;
    if (!ctx.init(err)) { std::cerr << err << "\n"; return 1; }

    // Compile p3_moe_c4_b2_nax.metal live under Metal 4.1 via NSString include expansion
    auto read_file = [](const std::string& p) -> std::string {
        NSString* s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()]
                                                encoding:NSUTF8StringEncoding error:nil];
        return s ? std::string(s.UTF8String) : std::string();
    };
    std::string abi_src = read_file(native_dir + "/include/v41_metal41_abi.h");
    std::string pack_src = read_file(native_dir + "/moe/moe_c4_b2_pack.h");
    {
        const std::string inc_abi = "#include \"../include/v41_metal41_abi.h\"";
        size_t p = pack_src.find(inc_abi);
        if (p != std::string::npos) pack_src.replace(p, inc_abi.size(), "// inlined abi");
    }
    std::string ocp_src = read_file(native_dir + "/include/v41_ocp_mx_common.h");
    std::string src = read_file(native_dir + "/shaders/p3_moe_c4_b2_nax.metal");
    {
        const std::string inc_pack = "#include \"../moe/moe_c4_b2_pack.h\"";
        size_t p = src.find(inc_pack);
        if (p != std::string::npos) src.replace(p, inc_pack.size(), abi_src + "\n" + pack_src);
    }
    {
        const std::string inc_ocp = "#include \"../include/v41_ocp_mx_common.h\"";
        size_t p = src.find(inc_ocp);
        if (p != std::string::npos) src.replace(p, inc_ocp.size(), ocp_src);
    }

    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;
    NSError* ns_err = nil;
    id<MTLLibrary> lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                               options:opts error:&ns_err];
    if (!lib) {
        std::cerr << "P3 compile failed: " << (ns_err ? ns_err.localizedDescription.UTF8String : "?") << "\n";
        return 1;
    }
    auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { std::cerr << "Missing P3 kernel " << name << "\n"; return nil; }
        NSError* pe = nil;
        id<MTLComputePipelineState> p = [ctx.dev newComputePipelineStateWithFunction:fn error:&pe];
        if (!p) std::cerr << "PSO fail " << name << "\n";
        return p;
    };

    id<MTLComputePipelineState> p_count = make_pso("p3_moe_count_and_bucket_build");
    id<MTLComputePipelineState> p_scat  = make_pso("p3_moe_scatter_and_gather_x");
    const char* mode_tag[3] = {"c4", "b2", "c4_ext"};
    const char* b_tag[4] = {"16", "32", "48", "64"};
    id<MTLComputePipelineState> p_ref[3][4];
    id<MTLComputePipelineState> p_bulk[3][4];
    id<MTLComputePipelineState> p_res[3];
    for (int m = 0; m < 3; ++m) {
        for (int bi = 0; bi < 4; ++bi) {
            std::string rn = std::string("p3_w13_") + mode_tag[m] + "_" + b_tag[bi];
            std::string bn = std::string("p3_w13_hytis_bulk_") + mode_tag[m] + "_" + b_tag[bi];
            p_ref[m][bi] = make_pso(rn.c_str());
            p_bulk[m][bi] = make_pso(bn.c_str());
            if (!p_ref[m][bi] || !p_bulk[m][bi]) return 1;
        }
        std::string resn = std::string("p3_w13_hytis_res_") + mode_tag[m];
        p_res[m] = make_pso(resn.c_str());
        if (!p_count || !p_scat || !p_res[m]) return 1;
    }

    // Build skewed 16-expert B=80 topk=6 (M_slots=480) hitting ALL 4 buckets b=1..4 + 3-wave residual!
    constexpr uint32_t NE = 16u, B = 80u, TK = 6u, M_slots = B * TK;
    const uint32_t target_cnt[NE] = {56, 56, 56, 40, 40, 40, 24, 24, 24, 16, 16, 16, 16, 16, 24, 16};
    std::vector<uint32_t> topk_ids(M_slots, 0u);
    std::vector<float> topk_w(M_slots, 1.0f / float(TK));
    {
        std::vector<uint32_t> rem(target_cnt, target_cnt + NE);
        for (uint32_t t = 0; t < B; ++t) {
            std::vector<uint32_t> order(NE);
            for (uint32_t e = 0; e < NE; ++e) order[e] = e;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return rem[a] > rem[b];
            });
            for (uint32_t k = 0; k < TK; ++k) {
                const uint32_t e = order[k];
                topk_ids[t * TK + k] = e;
                rem[e] -= 1u;
            }
        }
    }

    std::mt19937 rng(777);
    std::vector<uint16_t> x_host(size_t(B) * kDimLocal);
    fill_rand_bf16(rng, x_host, 0.25f);
    // Pack synthetic W13 FP4 + UE8M0 for C4 fast (113..128) and B2 (119..122 + escape)
    const size_t n_w_bytes = size_t(NE) * kInterLocal * (kDimLocal / 2u);
    const size_t n_s_bytes = size_t(NE) * kInterLocal * (kDimLocal / 32u);
    std::vector<uint8_t> w1(n_w_bytes), w3(n_w_bytes), s1(n_s_bytes), s3(n_s_bytes);
    for (size_t i = 0; i < n_w_bytes; ++i) { w1[i] = uint8_t((rng() & 0x77u)); w3[i] = uint8_t((rng() & 0x77u)); }
    std::fill(s1.begin(), s1.end(), 120u);
    std::fill(s3.begin(), s3.end(), 120u);
    s1[17] = 123u; s3[23] = 124u; // triggers B2 escapes cleanly

    std::vector<uint32_t> c4_tiles(size_t(NE) * kC4W13Nt * kC4W13Kt * kC4TileU32s);
    omlx::v41::moe::pack_w13_c4(NE, w1.data(), s1.data(), w3.data(), s3.data(), c4_tiles.data(), 113u);
    std::vector<uint32_t> b2_tiles(size_t(NE) * kC4W13Nt * kP3B2W13SuperKt * kP3B2TileU32s);
    std::vector<uint8_t> csr_blob;
    omlx::v41::moe::pack_w13_b2(NE, w1.data(), s1.data(), w3.data(), s3.data(), b2_tiles.data(), csr_blob);

    id<MTLBuffer> x_buf = alloc_shared(ctx.dev, x_host.size() * 2, x_host.data());
    id<MTLBuffer> xs_buf = alloc_shared(ctx.dev, size_t(M_slots + 64u) * kDimLocal * 2);
    id<MTLBuffer> c4_buf = alloc_shared(ctx.dev, c4_tiles.size() * 4, c4_tiles.data());
    id<MTLBuffer> b2_buf = alloc_shared(ctx.dev, b2_tiles.size() * 4, b2_tiles.data());
    id<MTLBuffer> csr_buf = alloc_shared(ctx.dev, csr_blob.size(), csr_blob.data());
    id<MTLBuffer> ids_buf = alloc_shared(ctx.dev, topk_ids.size() * 4, topk_ids.data());
    id<MTLBuffer> wt_buf = alloc_shared(ctx.dev, topk_w.size() * 4, topk_w.data());
    id<MTLBuffer> cnt_buf = alloc_shared(ctx.dev, 384 * 4);
    id<MTLBuffer> off_buf = alloc_shared(ctx.dev, 384 * 4);
    id<MTLBuffer> cur_buf = alloc_shared(ctx.dev, 384 * 4);
    id<MTLBuffer> tok_s = alloc_shared(ctx.dev, M_slots * 4);
    id<MTLBuffer> rw_s = alloc_shared(ctx.dev, M_slots * 4);
    id<MTLBuffer> inv_o = alloc_shared(ctx.dev, M_slots * 4);
    id<MTLBuffer> tiles_b = alloc_shared(ctx.dev, size_t(kP3NumBuckets) * kP3MaxTilesPerBucket * sizeof(TileDesc));
    id<MTLBuffer> ind_b = alloc_shared(ctx.dev, size_t(kP3NumIndirectSlots) * 12u);
    id<MTLBuffer> hq_ref = alloc_shared(ctx.dev, size_t(M_slots + 64u) * kInterLocal * 2);
    id<MTLBuffer> hq_hy  = alloc_shared(ctx.dev, size_t(M_slots + 64u) * kInterLocal * 2);
    id<MTLBuffer> arg_b  = alloc_shared(ctx.dev, 512);
    for (id<MTLBuffer> b : {x_buf, xs_buf, c4_buf, b2_buf, csr_buf, ids_buf, wt_buf, cnt_buf,
                            off_buf, cur_buf, tok_s, rw_s, inv_o, tiles_b, ind_b, hq_ref, hq_hy, arg_b}) {
        ctx.make_resident(b);
    }

    for (int m = 0; m < 3; ++m) {
        const bool is_b2 = (m == 1);
        auto run_one = [&](bool use_hytis, id<MTLBuffer> hq_out) {
            std::memset(cnt_buf.contents, 0, 384 * 4);
            std::memset(cur_buf.contents, 0, 384 * 4);
            std::memset(hq_out.contents, 0x33, size_t(M_slots) * kInterLocal * 2);
            P3MoeDispatchArgs A{};
            A.x_ptr = x_buf.gpuAddress;
            A.x_sorted_ptr = xs_buf.gpuAddress;
            A.w13_tiles_ptr = is_b2 ? b2_buf.gpuAddress : c4_buf.gpuAddress;
            A.w13_b2_csr_ptr = is_b2 ? csr_buf.gpuAddress : 0ULL;
            A.topk_ids_ptr = ids_buf.gpuAddress;
            A.topk_weights_ptr = wt_buf.gpuAddress;
            A.expert_counts_ptr = cnt_buf.gpuAddress;
            A.expert_offsets_ptr = off_buf.gpuAddress;
            A.expert_cursor_ptr = cur_buf.gpuAddress;
            A.tok_sorted_ptr = tok_s.gpuAddress;
            A.rw_sorted_ptr = rw_s.gpuAddress;
            A.inv_order_ptr = inv_o.gpuAddress;
            A.tiles_bucket_ptr = tiles_b.gpuAddress;
            A.indirect_args_ptr = ind_b.gpuAddress;
            A.hq_ptr = hq_out.gpuAddress;
            A.B = B; A.M_slots = M_slots; A.M_slots_padded = M_slots + 64u;
            A.bucket_tile_stride = kP3MaxTilesPerBucket;
            A.c4_exp_base = v41_pack_c4_moe_base(113u, 113u, TK);
            A.num_experts = NE;
            A.swiglu_limit = 10.0f;
            std::memcpy(arg_b.contents, &A, sizeof(A));

            auto enc = ctx.begin();
            [ctx.at setAddress:arg_b.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:p_count];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc setComputePipelineState:p_scat];
            [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (use_hytis) {
                const uint64_t hytis_ind_base =
                    tiles_b.gpuAddress + uint64_t(kP3BucketDirectM16) * uint64_t(kP3MaxTilesPerBucket) * sizeof(TileDesc);
                for (int bi = 3; bi >= 0; --bi) {
                    [enc setComputePipelineState:p_bulk[m][bi]];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(hytis_ind_base + uint64_t(bi) * 12ULL)
                                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc setComputePipelineState:p_res[m]];
                [enc dispatchThreadgroupsWithIndirectBuffer:(hytis_ind_base + uint64_t(kP3HytisResIndSlot) * 12ULL)
                                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                for (int bi = 3; bi >= 0; --bi) {
                    [enc setComputePipelineState:p_ref[m][bi]];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(ind_b.gpuAddress + uint64_t(bi + 1) * 12ULL)
                                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            ctx.commit_and_wait(enc);
        };
        run_one(false, hq_ref);
        run_one(true, hq_hy);
        if (std::memcmp(hq_ref.contents, hq_hy.contents, size_t(M_slots) * kInterLocal * 2) != 0) {
            std::cerr << "FAIL p3_hytis mode=" << mode_tag[m] << ": bit mismatch!\n";
            return 1;
        }
        std::cout << "PASS p3_hytis mode=" << mode_tag[m] << " (0 bit diffs, 0.000 nats)\n";
    }
    return 0;
}

// Exact CPU reference for v41_round_e4m3_act_quant_exp (activation.py:27 sign(): -0.0f -> +0.0f)
inline float cpu_round_e4m3_act_quant_exp(float a, int sc_e, float sc_f) {
    if (std::isnan(a)) return a;
    const int ce = std::clamp(sc_e, -126, 127);
    const uint32_t inv_bits = uint32_t(127 - ce) << 23;
    float inv_sc = 0.0f;
    std::memcpy(&inv_sc, &inv_bits, 4);
    const float sc_v = std::clamp(a * inv_sc, -448.0f, 448.0f);
    const float b = std::min(std::fabs(sc_v), 448.0f);
    uint32_t bb = 0;
    std::memcpy(&bb, &b, 4);
    const int e = std::max(int((bb >> 23) & 0xFFu) - 127 - 3, -9);
    const uint32_t step_bits = uint32_t(e + 127) << 23;
    const uint32_t istep_bits = uint32_t(127 - e) << 23;
    float step = 0.0f, inv_step = 0.0f;
    std::memcpy(&step, &step_bits, 4);
    std::memcpy(&inv_step, &istep_bits, 4);
    const float sgn = (sc_v > 0.0f) ? 1.0f : ((sc_v < 0.0f) ? -1.0f : 0.0f);
    return (sgn * std::min(std::rint(b * inv_step) * step, 448.0f)) * sc_f;
}

// ============================================================================
// Subtest (c): P8 mHC bd in {32, 128} M=96/144/192 live GPU parity vs FP32 CPU
//   (h_old, h_new, norm_w are ALL BF16 per p8_mhc_k1_sgmm & p8_mhc_k2_prefill!)
// ============================================================================
int run_p8_mhc(const std::string& native_dir) {
    Mtl4Ctx ctx;
    std::string err;
    if (!ctx.init(err)) { std::cerr << err << "\n"; return 1; }

    v41::p8::MhcGateMultiSeqDispatcher disp;
    const std::string shader = native_dir + "/shaders/p8_mhc_gate_w0p3v2.metal";
    if (!disp.initialize(ctx.dev, shader.c_str(), &err)) {
        std::cerr << "P8 init failed: " << err << "\n";
        return 1;
    }

    std::mt19937 rng(4242);
    std::vector<float> fn_w(24u * 4u * kDimLocal);
    std::vector<uint16_t> norm_w(kDimLocal);
    std::vector<float> scale_w(3, 0.1f), base_w(24, 0.0f);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (auto& v : fn_w) v = nd(rng);
    for (auto& v : norm_w) v = f32_to_bf16(1.0f + nd(rng));
    id<MTLBuffer> fn_b = alloc_shared(ctx.dev, fn_w.size() * 4, fn_w.data());
    id<MTLBuffer> nw_b = alloc_shared(ctx.dev, norm_w.size() * 2, norm_w.data());
    id<MTLBuffer> sc_b = alloc_shared(ctx.dev, scale_w.size() * 4, scale_w.data());
    id<MTLBuffer> bs_b = alloc_shared(ctx.dev, base_w.size() * 4, base_w.data());
    id<MTLBuffer> prm_b = alloc_shared(ctx.dev, 256);
    for (id<MTLBuffer> b : {fn_b, nw_b, sc_b, bs_b, prm_b}) ctx.make_resident(b);

    constexpr float kNormEps = 1e-20f;
    constexpr float kHcEps = 1e-6f;
    constexpr uint32_t kSinkIters = 20u;

    for (uint32_t M : {96u, 144u, 192u}) {
        for (uint32_t layer_idx : {0u, 2u}) {
            const auto reg = v41::p8::select_mhc_regime(M, true, layer_idx, false, false);
            const uint32_t expect_bd = (M == 192u && layer_idx == 2u) ? 128u : 32u;
            if (reg.bd != expect_bd || reg.use_splitd_k2 || reg.use_decode_k1_b1) {
                std::cerr << "FAIL P8 regime M=" << M << " L=" << layer_idx
                          << " bd=" << reg.bd << " expect=" << expect_bd << "\n";
                return 1;
            }
            std::vector<uint16_t> h_old(size_t(M) * 4u * kDimLocal);
            std::vector<uint16_t> sub_in(size_t(M) * kDimLocal);
            std::vector<float> post_in(size_t(M) * 4u, 0.25f);
            std::vector<float> comb_in(size_t(M) * 16u, 0.0f);
            std::vector<float> pre_in(size_t(M) * 4u, 0.25f);
            fill_rand_bf16(rng, h_old, 0.1f);
            fill_rand_bf16(rng, sub_in, 0.1f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t i = 0; i < 4u; ++i) comb_in[m * 16u + i * 4u + i] = 1.0f;
            }

            id<MTLBuffer> ho_b = alloc_shared(ctx.dev, h_old.size() * 2, h_old.data());
            id<MTLBuffer> si_b = alloc_shared(ctx.dev, sub_in.size() * 2, sub_in.data());
            id<MTLBuffer> po_b = alloc_shared(ctx.dev, post_in.size() * 4, post_in.data());
            id<MTLBuffer> co_b = alloc_shared(ctx.dev, comb_in.size() * 4, comb_in.data());
            id<MTLBuffer> pi_b = alloc_shared(ctx.dev, pre_in.size() * 4, pre_in.data());
            id<MTLBuffer> hn_b = alloc_shared(ctx.dev, h_old.size() * 2);
            id<MTLBuffer> pbf_b = alloc_shared(ctx.dev, size_t(M) * kDimLocal * 2);
            id<MTLBuffer> part_b = alloc_shared(ctx.dev, size_t(M) * 160u * 26u * 4u);
            id<MTLBuffer> pr_o = alloc_shared(ctx.dev, size_t(M) * 4u * 4u);
            id<MTLBuffer> po_o = alloc_shared(ctx.dev, size_t(M) * 4u * 4u);
            id<MTLBuffer> co_o = alloc_shared(ctx.dev, size_t(M) * 16u * 4u);
            id<MTLBuffer> x_o  = alloc_shared(ctx.dev, size_t(M) * kDimLocal * 2);
            id<MTLBuffer> xq_o = alloc_shared(ctx.dev, size_t(M) * kDimLocal * 2);
            for (id<MTLBuffer> b : {ho_b, si_b, po_b, co_b, pi_b, hn_b, pbf_b, part_b, pr_o, po_o, co_o, x_o, xq_o}) {
                ctx.make_resident(b);
            }
            P8MhcParams P{};
            P.m_rows = M; P.d_dim = kDimLocal; P.n_tiles = reg.n_tiles;
            P.sinkhorn_iters = kSinkIters; P.norm_eps = kNormEps; P.hc_eps = kHcEps;
            P.flags = (reg.post ? 1u : 0u) | (reg.need_x ? 2u : 0u) | 4u;
            std::memcpy(prm_b.contents, &P, sizeof(P));

            auto enc = ctx.begin();
            if (!disp.encode_mhc_fused_mtl4(
                    enc, ctx.at, reg, M,
                    ho_b.gpuAddress, si_b.gpuAddress, po_b.gpuAddress, co_b.gpuAddress, pi_b.gpuAddress,
                    fn_b.gpuAddress, nw_b.gpuAddress, sc_b.gpuAddress, bs_b.gpuAddress,
                    hn_b.gpuAddress, pbf_b.gpuAddress, part_b.gpuAddress,
                    pr_o.gpuAddress, po_o.gpuAddress, co_o.gpuAddress, x_o.gpuAddress, xq_o.gpuAddress,
                    prm_b.gpuAddress, 0u)) {
                std::cerr << "FAIL encode_mhc_fused_mtl4 M=" << M << " L=" << layer_idx << "\n";
                return 1;
            }
            ctx.commit_and_wait(enc);

            const uint16_t* hn_gpu = static_cast<const uint16_t*>(hn_b.contents);
            const float* pr_gpu = static_cast<const float*>(pr_o.contents);
            const float* po_gpu = static_cast<const float*>(po_o.contents);
            const float* co_gpu = static_cast<const float*>(co_o.contents);
            const uint16_t* x_gpu = static_cast<const uint16_t*>(x_o.contents);
            const uint16_t* xq_gpu = static_cast<const uint16_t*>(xq_o.contents);

            // Full CPU FP32 reference across ALL M and FULL D=5120!
            uint64_t h_mismatches = 0;
            double max_pre_err = 0.0, max_post_err = 0.0, max_comb_err = 0.0;
            std::vector<uint16_t> x_ref(size_t(M) * kDimLocal);
            std::vector<uint16_t> xq_ref(size_t(M) * kDimLocal);
            std::vector<float> pre_row(kDimLocal);
            std::vector<float> h_row(4u * kDimLocal);

            for (uint32_t m = 0; m < M; ++m) {
                double h_sq = 0.0, p_sq = 0.0;
                const size_t h_base = size_t(m) * 4u * kDimLocal;
                for (uint32_t d = 0; d < kDimLocal; ++d) {
                    const float sv = bf16_to_f32(sub_in[size_t(m) * kDimLocal + d]);
                    float hv[4];
                    for (uint32_t s = 0; s < 4u; ++s) {
                        if (reg.post) {
                            float sm = 0.0f;
                            for (uint32_t i = 0; i < 4u; ++i) {
                                sm += comb_in[m * 16u + i * 4u + s] * bf16_to_f32(h_old[h_base + i * kDimLocal + d]);
                            }
                            const uint16_t bv = f32_to_bf16(post_in[m * 4u + s] * sv + sm);
                            if (hn_gpu[h_base + s * kDimLocal + d] != bv) ++h_mismatches;
                            hv[s] = bf16_to_f32(bv);
                        } else {
                            hv[s] = bf16_to_f32(h_old[h_base + s * kDimLocal + d]);
                        }
                        h_row[s * kDimLocal + d] = hv[s];
                        h_sq += double(hv[s]) * double(hv[s]);
                    }
                    const float pf = hv[0] * pre_in[m * 4u + 0u] + hv[1] * pre_in[m * 4u + 1u]
                                   + hv[2] * pre_in[m * 4u + 2u] + hv[3] * pre_in[m * 4u + 3u];
                    const uint16_t pb = f32_to_bf16(pf);
                    const float pbf = bf16_to_f32(pb);
                    pre_row[d] = pbf;
                    p_sq += double(pbf) * double(pbf);
                }

                // Exact x_out & xq_out reference over full D=5120
                const float inv_rms = 1.0f / std::sqrt(float(p_sq / double(kDimLocal)) + kNormEps);
                for (uint32_t g = 0; g < 160u; ++g) {
                    float xf[32];
                    float amax = 1e-4f;
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const uint32_t d = g * 32u + l;
                        const uint16_t xbf = f32_to_bf16((pre_row[d] * inv_rms) * bf16_to_f32(norm_w[d]));
                        x_ref[size_t(m) * kDimLocal + d] = xbf;
                        xf[l] = bf16_to_f32(xbf);
                        amax = std::max(amax, std::fabs(xf[l]));
                    }
                    const float scaled = amax * (1.0f / 448.0f);
                    uint32_t pb = 0;
                    std::memcpy(&pb, &scaled, 4);
                    const int e = std::clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
                    const uint32_t sc_bits = uint32_t(e + 127) << 23;
                    float sc = 0.0f;
                    std::memcpy(&sc, &sc_bits, 4);
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const uint32_t d = g * 32u + l;
                        xq_ref[size_t(m) * kDimLocal + d] = f32_to_bf16(cpu_round_e4m3_act_quant_exp(xf[l], e, sc));
                    }
                }

                // Exact pre_out / post_out / comb_out reference on sampled rows (every 32nd row + last)
                if (m % 32u == 0u || m + 1u == M) {
                    double dots[24] = {};
                    for (uint32_t j = 0; j < 24u; ++j) {
                        double acc = 0.0;
                        const float* fn_j = fn_w.data() + size_t(j) * 4u * kDimLocal;
                        for (uint32_t i = 0; i < 4u * kDimLocal; ++i) acc += double(h_row[i]) * double(fn_j[i]);
                        dots[j] = acc;
                    }
                    const double inv_h = 1.0 / std::sqrt(h_sq / double(4u * kDimLocal) + double(kNormEps));
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const double z0 = (dots[j] * inv_h) * double(scale_w[0]) + double(base_w[j]);
                        const double pr_r = 1.0 / (1.0 + std::exp(-z0)) + double(kHcEps);
                        const double z1 = (dots[4u + j] * inv_h) * double(scale_w[1]) + double(base_w[4u + j]);
                        const double po_r = 2.0 / (1.0 + std::exp(-z1));
                        max_pre_err = std::max(max_pre_err, std::fabs(double(pr_gpu[m * 4u + j]) - pr_r));
                        max_post_err = std::max(max_post_err, std::fabs(double(po_gpu[m * 4u + j]) - po_r));
                    }
                    double cb[16];
                    for (uint32_t r = 0; r < 4u; ++r) {
                        double rmax = -1e300;
                        double lg[4];
                        for (uint32_t c = 0; c < 4u; ++c) {
                            lg[c] = (dots[8u + r * 4u + c] * inv_h) * double(scale_w[2]) + double(base_w[8u + r * 4u + c]);
                            rmax = std::max(rmax, lg[c]);
                        }
                        double esum = 0.0;
                        for (uint32_t c = 0; c < 4u; ++c) { cb[r * 4u + c] = std::exp(lg[c] - rmax); esum += cb[r * 4u + c]; }
                        for (uint32_t c = 0; c < 4u; ++c) cb[r * 4u + c] = (cb[r * 4u + c] / esum) + double(kHcEps);
                    }
                    for (uint32_t it = 0; it < kSinkIters; ++it) {
                        if (it > 0u) {
                            for (uint32_t r = 0; r < 4u; ++r) {
                                double tot = 0.0;
                                for (uint32_t c = 0; c < 4u; ++c) tot += cb[r * 4u + c];
                                tot += double(kHcEps);
                                for (uint32_t c = 0; c < 4u; ++c) cb[r * 4u + c] /= tot;
                            }
                        }
                        for (uint32_t c = 0; c < 4u; ++c) {
                            double tot = 0.0;
                            for (uint32_t r = 0; r < 4u; ++r) tot += cb[r * 4u + c];
                            tot += double(kHcEps);
                            for (uint32_t r = 0; r < 4u; ++r) cb[r * 4u + c] /= tot;
                        }
                    }
                    for (uint32_t i = 0; i < 16u; ++i) {
                        max_comb_err = std::max(max_comb_err, std::fabs(double(co_gpu[m * 16u + i]) - cb[i]));
                    }
                }
            }
            for (size_t i = 0; i < size_t(M) * 4u; ++i) {
                if (!std::isfinite(pr_gpu[i]) || !std::isfinite(po_gpu[i])) {
                    std::cerr << "FAIL P8 non-finite pre/post M=" << M << "\n"; return 1;
                }
            }
            for (size_t i = 0; i < size_t(M) * 16u; ++i) {
                if (!std::isfinite(co_gpu[i])) {
                    std::cerr << "FAIL P8 non-finite comb M=" << M << "\n"; return 1;
                }
            }
            double x_rl2 = 0.0;
            uint64_t x_nonzero_when_skipped = 0u;
            if (reg.need_x) {
                x_rl2 = rel_l2_bf16(x_gpu, x_ref.data(), size_t(M) * kDimLocal);
            } else {
                for (size_t i = 0; i < size_t(M) * kDimLocal; ++i) {
                    if (x_gpu[i] != 0u) ++x_nonzero_when_skipped;
                }
            }
            const double xq_rl2 = rel_l2_bf16(xq_gpu, xq_ref.data(), size_t(M) * kDimLocal);
            if (h_mismatches != 0u || max_pre_err > 1e-4 || max_post_err > 1e-4 || max_comb_err > 1e-4 ||
                x_nonzero_when_skipped != 0u || x_rl2 > 1e-3 || xq_rl2 > 1e-2) {
                std::cerr << "FAIL P8 M=" << M << " L=" << layer_idx
                          << " h_mm=" << h_mismatches << " pre_err=" << max_pre_err
                          << " post_err=" << max_post_err << " comb_err=" << max_comb_err
                          << " x_nz_skip=" << x_nonzero_when_skipped
                          << " x_rl2=" << x_rl2 << " xq_rl2=" << xq_rl2 << "\n";
                return 1;
            }
            std::cout << "PASS p8_mhc M=" << M << " L=" << layer_idx << " bd=" << reg.bd
                      << " need_x=" << (reg.need_x ? 1 : 0)
                      << " h_mm=0 pre_err=" << max_pre_err << " post_err=" << max_post_err
                      << " comb_err=" << max_comb_err << " x_rl2=" << x_rl2 << " xq_rl2=" << xq_rl2 << "\n";
        }
    }
    return 0;
}

// ============================================================================
// Subtest (d): P7 Metal 4.1 engram_gather fixA parity (single-slab + multislab)
//   Exercises patched encode_p7_engram_gather_mtl4 & encode_p7_engram_gather_multislab_mtl4
//   (tpg = S for n<=64, tpg = 32 for 65..6144, tpg = 256 for n>6144)!
// ============================================================================
int run_p7_engram_fixa(const std::string& native_dir) {
    Mtl4Ctx ctx;
    std::string err;
    if (!ctx.init(err)) { std::cerr << err << "\n"; return 1; }

    omlx::v41::codecs::P7MetalPipelines pipes;
    if (!pipes.init(ctx.dev, native_dir + "/shaders/p7_head_embed_engram.metal",
                    native_dir + "/include/v41_metal41_abi.h", &err)) {
        std::cerr << "P7 init failed: " << err << "\n";
        return 1;
    }

    constexpr uint32_t N_ROWS = 256u;
    std::mt19937 rng(9001);
    std::vector<uint8_t> w_fp8(size_t(N_ROWS) * 256u);
    std::vector<uint8_t> s_ue8(size_t(N_ROWS) * 8u);
    for (size_t i = 0; i < s_ue8.size(); ++i) s_ue8[i] = uint8_t((rng() & 1u) ? 120u : 119u);
    for (size_t i = 0; i < w_fp8.size(); ++i) {
        const uint8_t c = uint8_t(rng() & 0x7Fu);
        w_fp8[i] = (c == 0x7Fu) ? 0x00u : uint8_t(c | ((rng() & 1u) ? 0x80u : 0x00u));
    }

    omlx::v41::codecs::EcfEngramPacked packed =
        omlx::v41::codecs::pack_ecf_engram_rows(w_fp8.data(), s_ue8.data(), N_ROWS, kEngramEcf4BitPackRam, 119u, 120u, 4u);
    omlx::v41::codecs::P7EcfEngramDeviceBuffers dev_tbl;
    if (!dev_tbl.upload(ctx.dev, packed)) { std::cerr << "P7 upload failed\n"; return 1; }
    ModelGlobalWeightPtrs glob{};
    dev_tbl.populate_table_ptrs(glob, 0u);
    for (id<MTLBuffer> b : {dev_tbl.sm4_table, dev_tbl.huff_stream, dev_tbl.sb64_offsets,
                            dev_tbl.u15_deltas, dev_tbl.scales_1bit, dev_tbl.huff_lut_buf}) {
        ctx.make_resident(b);
    }

    omlx::v41::codecs::P7EcfEngramMultiSlabBuffers ms_tbl;
    if (!ms_tbl.upload_from_host_chunked(ctx.dev, w_fp8.data(), s_ue8.data(), N_ROWS, 119u, 120u, 4u, &err)) {
        std::cerr << "P7 multislab upload failed: " << err << "\n";
        return 1;
    }
    ctx.make_resident(ms_tbl.huff_lut_buf);
    for (uint32_t s = 0; s < ms_tbl.num_slabs; ++s) {
        for (id<MTLBuffer> b : ms_tbl.slab_buffers(s)) ctx.make_resident(b);
    }

    id<MTLBuffer> prm_b = alloc_shared(ctx.dev, 256);
    id<MTLBuffer> desc_b = alloc_shared(ctx.dev, 512);
    ctx.make_resident(prm_b);
    ctx.make_resident(desc_b);

    for (uint32_t n_total : {24u, 48u, 72u, 96u, 6144u, 6168u}) {
        std::vector<uint32_t> rids(n_total);
        for (uint32_t i = 0; i < n_total; ++i) rids[i] = uint32_t(rng() % N_ROWS);
        id<MTLBuffer> rid_b = alloc_shared(ctx.dev, n_total * 4u, rids.data());
        id<MTLBuffer> out_single = alloc_shared(ctx.dev, size_t(n_total) * 256u * 2u);
        id<MTLBuffer> out_multi = alloc_shared(ctx.dev, size_t(n_total) * 256u * 2u);
        ctx.make_resident(rid_b);
        ctx.make_resident(out_single);
        ctx.make_resident(out_multi);

        omlx::v41::codecs::P7EngramGatherParamsHost gp{};
        gp.n_total_rows = n_total;
        gp.table_idx = 0u;
        gp.scale_lo = 119u;
        gp.scale_hi = 120u;
        std::memcpy(prm_b.contents, &gp, sizeof(gp));

        omlx::v41::codecs::P7Ecf4MultiSlabDescHost desc{};
        ms_tbl.populate_multislab_desc(desc, n_total);
        std::memcpy(desc_b.contents, &desc, sizeof(desc));

        auto enc_s = ctx.begin();
        omlx::v41::codecs::encode_p7_engram_gather_mtl4(
            enc_s, ctx.at, pipes, glob, 0u,
            dev_tbl.sm4_table.gpuAddress, dev_tbl.huff_stream.gpuAddress,
            rid_b.gpuAddress, out_single.gpuAddress, prm_b.gpuAddress, n_total);
        ctx.commit_and_wait(enc_s);

        auto enc_m = ctx.begin();
        omlx::v41::codecs::encode_p7_engram_gather_multislab_mtl4(
            enc_m, ctx.at, pipes,
            rid_b.gpuAddress, ms_tbl.huff_lut_buf.gpuAddress,
            out_multi.gpuAddress, desc_b.gpuAddress, n_total);
        ctx.commit_and_wait(enc_m);

        const uint16_t* got_s = static_cast<const uint16_t*>(out_single.contents);
        const uint16_t* got_m = static_cast<const uint16_t*>(out_multi.contents);
        for (uint32_t r = 0; r < n_total; ++r) {
            const uint32_t rid = rids[r];
            for (uint32_t c = 0; c < 256u; ++c) {
                const uint16_t ref = omlx::v41::codecs::fp8_e4m3_scaled_to_bf16_bits(
                    w_fp8[size_t(rid) * 256u + c], s_ue8[size_t(rid) * 8u + (c >> 5)]);
                if (got_s[size_t(r) * 256u + c] != ref || got_m[size_t(r) * 256u + c] != ref) {
                    std::cerr << "FAIL P7 MTL4 mismatch n_total=" << n_total << " r=" << r << " c=" << c << "\n";
                    return 1;
                }
            }
        }
        std::cout << "PASS p7_engram_gather_mtl4+multislab fixA n_total=" << n_total << " (0 bit diffs)\n";
    }
    return 0;
}

// Independent CPU FP64/FP32 exact reference helpers matching test_v3_p5_indexer_w0p1v2.py
inline uint16_t cpu_bf16_ordered_exact(float x) {
    const uint16_t bf = f32_to_bf16(x);
    const uint16_t mag = bf & 0x7FFFu;
    if (mag > 0x7F80u) return 0x007Fu;
    if (mag == 0u) return 0x8000u;
    return (bf & 0x8000u) ? uint16_t(~bf) : uint16_t(bf ^ 0x8000u);
}

// ============================================================================
// Subtest (e): P5 L20 S_K=20 live GPU parity + CPU top-512 recall check
// ============================================================================
int run_p5_l20_sk20(const std::string& native_dir) {
    if (omlx::v41::p5::kP5PrefillSK != 20u) {
        std::cerr << "FAIL kP5PrefillSK != 20\n"; return 1;
    }
    constexpr int32_t S = 256, P = 4096, BEFORE = 2048, RATIO = 1;
    std::mt19937 rng(2020);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<uint16_t> q_bf16(size_t(S) * 32u * 128u);
    std::vector<float> w_f32(size_t(S) * 32u, 1.0f);
    std::vector<uint8_t> keys(size_t(P) * 68u);
    for (auto& v : q_bf16) v = f32_to_bf16(nd(rng));
    for (int32_t p = 0; p < P; ++p) {
        for (int i = 0; i < 64; ++i) keys[size_t(p) * 68u + i] = uint8_t(rng() & 0xFFu);
        for (int g = 0; g < 4; ++g) keys[size_t(p) * 68u + 64u + g] = 127u;
    }
    std::vector<int32_t> out_idx(size_t(S) * 512u, -99);
    std::vector<int32_t> out_blk(size_t(S) * 2048u, -99);
    uint32_t ovf = 0;
    uint64_t scratch_b = 0;
    double med_ms = 0.0;
    char err_buf[512] = {0};
    const std::string shader = native_dir + "/shaders/p5_indexer_w0p1v2.metal";
    const int32_t rc = v41_p5_gpu_verify_prefill_source(
        shader.c_str(), q_bf16.data(), keys.data(), w_f32.data(),
        S, P, BEFORE, RATIO, 20, 1, 1,
        out_idx.data(), out_blk.data(), &ovf, &scratch_b, &med_ms, err_buf, sizeof(err_buf));
    if (rc != 0 || ovf != 0u) {
        std::cerr << "FAIL P5 L20 rc=" << rc << " ovf=" << ovf << " err=" << err_buf << "\n";
        return 1;
    }
    // Check chronological ascending order, valid range [0, BEFORE+s], and non-empty block output
    for (int32_t s = 0; s < S; ++s) {
        const int32_t max_vis = BEFORE + s;
        int32_t prev = -1;
        for (int k = 0; k < 512; ++k) {
            const int32_t id = out_idx[size_t(s) * 512u + k];
            if (id < 0 || id > max_vis || id <= prev) {
                std::cerr << "FAIL P5 L20 invalid/unsorted key s=" << s << " k=" << k << " id=" << id << "\n";
                return 1;
            }
            prev = id;
        }
        int32_t prev_b = -1;
        for (int k = 0; k < 2048; ++k) {
            const int32_t bid = out_blk[size_t(s) * 2048u + k];
            if (bid == -1 && prev_b == -1) continue;
            if (bid < 0 || bid <= prev_b) {
                std::cerr << "FAIL P5 L20 invalid/unsorted block s=" << s << " k=" << k << " bid=" << bid << "\n";
                return 1;
            }
            prev_b = bid;
        }
    }
    // Exact CPU FP64/FP32 top-512 recall verification on sampled query rows {0, 63, 128, 255}
    static constexpr double kE2m1Lut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    std::vector<double> k_dec(size_t(P) * 128u);
    for (int32_t p = 0; p < P; ++p) {
        const uint8_t* kp = keys.data() + size_t(p) * 68u;
        for (int i = 0; i < 64; ++i) {
            const double sc_lo = std::ldexp(1.0, int(kp[64 + ((2 * i) >> 5)]) - 127);
            const double sc_hi = std::ldexp(1.0, int(kp[64 + ((2 * i + 1) >> 5)]) - 127);
            k_dec[size_t(p) * 128u + 2 * i] = kE2m1Lut[kp[i] & 0x0Fu] * sc_lo;
            k_dec[size_t(p) * 128u + 2 * i + 1] = kE2m1Lut[kp[i] >> 4] * sc_hi;
        }
    }
    for (int32_t s : {0, 63, 128, 255}) {
        const int32_t vis = std::min(P, BEFORE + s + 1);
        std::vector<std::pair<uint16_t, int32_t>> scored;
        scored.reserve(size_t(vis));
        for (int32_t p = 0; p < vis; ++p) {
            float h_sum = 0.0f;
            for (uint32_t h = 0; h < 32u; ++h) {
                double dot = 0.0;
                const uint16_t* qh = q_bf16.data() + (size_t(s) * 32u + h) * 128u;
                const double* kd = k_dec.data() + size_t(p) * 128u;
                for (uint32_t d = 0; d < 128u; ++d) dot += double(bf16_to_f32(qh[d])) * kd[d];
                float d_bf = bf16_to_f32(f32_to_bf16(float(dot)));
                if (d_bf < 0.0f) d_bf = 0.0f;
                const float rw = bf16_to_f32(f32_to_bf16(d_bf * w_f32[size_t(s) * 32u + h]));
                h_sum += rw;
            }
            scored.push_back({cpu_bf16_ordered_exact(h_sum), p});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        std::vector<int32_t> ref_ids;
        ref_ids.reserve(512);
        for (int i = 0; i < 512 && i < vis; ++i) {
            if (scored[i].first > 0x007Fu) ref_ids.push_back(scored[i].second);
        }
        std::sort(ref_ids.begin(), ref_ids.end());
        const int32_t* gpu_row = out_idx.data() + size_t(s) * 512u;
        size_t hits = 0;
        for (int32_t id : ref_ids) {
            if (std::binary_search(gpu_row, gpu_row + 512, id)) ++hits;
        }
        if (hits != ref_ids.size()) {
            std::cerr << "FAIL P5 L20 recall s=" << s << " hits=" << hits << "/" << ref_ids.size() << "\n";
            return 1;
        }
    }
    std::cout << "PASS p5_l20_sk20 S=" << S << " P=" << P << " scratch=" << scratch_b
              << " ovf=0 recall=100% med_ms=" << med_ms << "\n";
    return 0;
}

// ============================================================================
// Subtest (f): Env-gated SK5, P4 Stream-K, P9 Stream-K default-OFF & opt-in parity
// ============================================================================
int run_env_defaults() {
    if (omlx::v41::p4::p4_enable_sk5_env()) { std::cerr << "FAIL sk5 default ON\n"; return 1; }
    if (omlx::v41::p4::p4_enable_streamk_env()) { std::cerr << "FAIL p4 streamk default ON\n"; return 1; }
    if (omlx::v41::dspark::p9_enable_streamk_env()) { std::cerr << "FAIL p9 streamk default ON\n"; return 1; }
    const auto plan = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kIndexerWqB, 48u, 4096u, 1280u);
    if (plan.sk != 2u) { std::cerr << "FAIL default kIndexerWqB sk=" << plan.sk << " != 2\n"; return 1; }
    std::cout << "PASS env_defaults (all OFF, kIndexerWqB sk=2)\n";
    return 0;
}

int run_p4_optin_sk5_and_streamk(const std::string& native_dir) {
    if (!omlx::v41::p4::p4_enable_sk5_env() || !omlx::v41::p4::p4_enable_streamk_env()) {
        std::cerr << "FAIL expected V41_P4_ENABLE_SK5=1 and V41_P4_ENABLE_STREAMK=1\n"; return 1;
    }
    if (omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kIndexerWqB, 48u, 4096u, 1280u).sk != 5u) {
        std::cerr << "FAIL opt-in kIndexerWqB sk != 5\n"; return 1;
    }
    if (omlx::v41::p4::p4_sk5_allowed(128u, 32768u, 1280u)) {
        std::cerr << "FAIL wq_b M=128 SK=5 must be rejected\n"; return 1;
    }

    Mtl4Ctx ctx;
    std::string err;
    if (!ctx.init(err)) { std::cerr << err << "\n"; return 1; }

    omlx::v41::p4::DenseMxfp8Dispatcher disp;
    if (!disp.initialize(ctx.dev, native_dir + "/include/v41_metal41_abi.h",
                         native_dir + "/dense/dense_mxfp8_dispatch.h",
                         native_dir + "/shaders/p4_dense_mxfp8_nax.metal", &err)) {
        std::cerr << "P4 init failed: " << err << "\n"; return 1;
    }

    std::mt19937 rng(314159);
    id<MTLBuffer> part_buf = alloc_shared(ctx.dev, 64ULL << 20);
    id<MTLBuffer> arg_buf = alloc_shared(ctx.dev, 4096);
    ctx.make_resident(part_buf); ctx.make_resident(arg_buf);

    // 1) SK=5 kIndexerWqB (M=48, N=4096, K=1280) vs SK=1 reference
    {
        constexpr uint32_t M = 48u, N = 4096u, K = 1280u;
        std::vector<uint16_t> a(size_t(M) * K); fill_rand_bf16(rng, a, 0.25f);
        std::vector<uint8_t> w, s; fill_rand_fp8_2d(rng, N, K, w, s, 123u);
        id<MTLBuffer> a_b = alloc_shared(ctx.dev, a.size() * 2, a.data());
        id<MTLBuffer> w_b = alloc_shared(ctx.dev, w.size(), w.data());
        id<MTLBuffer> s_b = alloc_shared(ctx.dev, s.size(), s.data());
        id<MTLBuffer> c_ref = alloc_shared(ctx.dev, size_t(M) * N * 2);
        id<MTLBuffer> c_sk1 = alloc_shared(ctx.dev, size_t(M) * N * 2);
        id<MTLBuffer> c_sk2 = alloc_shared(ctx.dev, size_t(M) * N * 2);
        for (id<MTLBuffer> b : {a_b, w_b, s_b, c_ref, c_sk1, c_sk2}) ctx.make_resident(b);
        auto run_idx = [&](uint32_t sk, id<MTLBuffer> out) {
            omlx::v41::p4::DenseRegimePlan pl{omlx::v41::p4::DenseRegime::kComputeNaxB4to256, 32u, sk, 64u, 128u, 4u, false};
            P4DenseGemmArgs gm{};
            gm.a_ptr = a_b.gpuAddress; gm.b_ptr = w_b.gpuAddress; gm.bs2d_ptr = s_b.gpuAddress;
            gm.c_ptr = out.gpuAddress; gm.part_ptr = part_buf.gpuAddress;
            gm.M = M; gm.N = N; gm.N1 = N; gm.K = K; gm.SK = sk; gm.K_chunk = K / sk;
            gm.swizzle_g = 4u; gm.splitk_mode = kP4SplitKModeFallback2Pass;
            std::memcpy(arg_buf.contents, &gm, sizeof(gm));
            auto enc = ctx.begin();
            disp.encode_nax_gemm(enc, ctx.at, omlx::v41::p4::DenseOpKind::kIndexerWqB, M, N, K, arg_buf.gpuAddress, &pl, kP4SplitKModeFallback2Pass);
            ctx.commit_and_wait(enc);
        };
        run_idx(1u, c_ref); run_idx(5u, c_sk1); run_idx(5u, c_sk2);
        if (std::memcmp(c_sk1.contents, c_sk2.contents, size_t(M) * N * 2) != 0) {
            std::cerr << "FAIL SK=5 non-deterministic\n"; return 1;
        }
        const double rl2 = rel_l2_bf16(static_cast<const uint16_t*>(c_sk1.contents), static_cast<const uint16_t*>(c_ref.contents), size_t(M) * N);
        if (rl2 > 1e-3) { std::cerr << "FAIL SK=5 rl2=" << rl2 << "\n"; return 1; }
        std::cout << "PASS p4_sk5_optin rl2=" << rl2 << " (deterministic)\n";
    }

    // 2) Stream-K kWqAWkv (M=32, N=1792, K=5120) & kSharedW13SwiGLU (M=32, N=2304, K=5120)
    auto run_sk = [&](const char* name, omlx::v41::p4::DenseOpKind op, uint32_t M, uint32_t N, uint32_t N1, uint32_t K) -> bool {
        std::vector<uint16_t> a(size_t(M) * K); fill_rand_bf16(rng, a, 0.25f);
        std::vector<uint8_t> w1, s1, w2, s2;
        const uint32_t n2 = (op == omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU) ? N : (N - N1);
        fill_rand_fp8_2d(rng, N1, K, w1, s1, 123u);
        fill_rand_fp8_2d(rng, n2, K, w2, s2, 123u);
        const bool split_out = (op == omlx::v41::p4::DenseOpKind::kWqAWkv);
        id<MTLBuffer> a_b = alloc_shared(ctx.dev, a.size() * 2, a.data());
        id<MTLBuffer> w1_b = alloc_shared(ctx.dev, w1.size(), w1.data());
        id<MTLBuffer> s1_b = alloc_shared(ctx.dev, s1.size(), s1.data());
        id<MTLBuffer> w2_b = alloc_shared(ctx.dev, w2.size(), w2.data());
        id<MTLBuffer> s2_b = alloc_shared(ctx.dev, s2.size(), s2.data());
        const size_t c1_el = size_t(M) * (split_out ? N1 : N);
        const size_t c2_el = split_out ? (size_t(M) * (N - N1)) : 0u;
        id<MTLBuffer> c1_ref = alloc_shared(ctx.dev, c1_el * 2);
        id<MTLBuffer> c2_ref = split_out ? alloc_shared(ctx.dev, c2_el * 2) : nil;
        id<MTLBuffer> c1_a = alloc_shared(ctx.dev, c1_el * 2);
        id<MTLBuffer> c2_a = split_out ? alloc_shared(ctx.dev, c2_el * 2) : nil;
        id<MTLBuffer> c1_b = alloc_shared(ctx.dev, c1_el * 2);
        id<MTLBuffer> c2_b = split_out ? alloc_shared(ctx.dev, c2_el * 2) : nil;
        for (id<MTLBuffer> b : {a_b, w1_b, s1_b, w2_b, s2_b, c1_ref, c1_a, c1_b}) ctx.make_resident(b);
        if (split_out) { ctx.make_resident(c2_ref); ctx.make_resident(c2_a); ctx.make_resident(c2_b); }
        const uint32_t gx = (op == omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU) ? ((N + 31u) / 32u) : ((N + 63u) / 64u);
        auto launch = [&](uint32_t mode, id<MTLBuffer> c1, id<MTLBuffer> c2) {
            omlx::v41::p4::DenseRegimePlan pl{omlx::v41::p4::DenseRegime::kComputeNaxB4to256, 32u, 4u, 64u, 128u, 4u, false};
            P4DenseGemmArgs gm{};
            gm.a_ptr = a_b.gpuAddress; gm.b_ptr = w1_b.gpuAddress; gm.bs2d_ptr = s1_b.gpuAddress;
            gm.b2_ptr = w2_b.gpuAddress; gm.bs2d_2_ptr = s2_b.gpuAddress;
            gm.c_ptr = c1.gpuAddress; gm.c2_ptr = split_out ? c2.gpuAddress : 0ULL;
            gm.part_ptr = part_buf.gpuAddress;
            gm.M = M; gm.N = N; gm.N1 = N1; gm.K = K; gm.SK = 4u; gm.K_chunk = K / 4u;
            gm.swizzle_g = 4u; gm.swiglu_limit = 10.0f; gm.splitk_mode = mode;
            gm.streamk_tgs = kP4StreamKStaticTGs; gm.streamk_k_tiles = K / 64u; gm.streamk_p_tiles = gx;
            std::memcpy(arg_buf.contents, &gm, sizeof(gm));
            auto enc = ctx.begin();
            disp.encode_nax_gemm(enc, ctx.at, op, M, N, K, arg_buf.gpuAddress, &pl, mode);
            ctx.commit_and_wait(enc);
        };
        launch(kP4SplitKModeFallback2Pass, c1_ref, c2_ref);
        launch(kP4SplitKModeStreamK160, c1_a, c2_a);
        launch(kP4SplitKModeStreamK160, c1_b, c2_b);
        if (std::memcmp(c1_a.contents, c1_b.contents, c1_el * 2) != 0 ||
            (split_out && std::memcmp(c2_a.contents, c2_b.contents, c2_el * 2) != 0)) {
            std::cerr << "FAIL p4_streamk " << name << " non-deterministic\n"; return false;
        }
        const double rl2_1 = rel_l2_bf16(static_cast<const uint16_t*>(c1_a.contents), static_cast<const uint16_t*>(c1_ref.contents), c1_el);
        const double rl2_2 = split_out ? rel_l2_bf16(static_cast<const uint16_t*>(c2_a.contents), static_cast<const uint16_t*>(c2_ref.contents), c2_el) : 0.0;
        if (rl2_1 > 1e-3 || rl2_2 > 1e-3) {
            std::cerr << "FAIL p4_streamk " << name << " rl2=" << rl2_1 << "," << rl2_2 << "\n"; return false;
        }
        std::cout << "PASS p4_streamk " << name << " rl2=" << rl2_1 << "," << rl2_2 << " (deterministic)\n";
        return true;
    };
    bool ok = true;
    ok &= run_sk("wq_a_wkv_M32", omlx::v41::p4::DenseOpKind::kWqAWkv, 32, 1792, 1280, 5120);
    ok &= run_sk("sh_w13_swiglu_M32", omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 32, 2304, 2304, 5120);
    return ok ? 0 : 1;
}

int run_p9_streamk_chain(const std::string& native_dir, const std::string& out_json) {
    omlx::v41::dspark::DsparkQ4Dispatcher d;
    omlx::v41::dspark::DsparkResidencyPolicy pol{};
    auto rep = d.init(native_dir + "/shaders/p9_dspark_q4_mtp.metal", pol);
    if (!rep.ok) { std::cerr << "P9 init failed: " << rep.error << "\n"; return 1; }

    constexpr uint32_t V = kVocabSize, K = 256u, B = 32u, STEPS = 5u;
    std::mt19937 rng(1214);
    std::vector<uint16_t> w_bf16(size_t(V) * K), emb_bf16(size_t(V) * K);
    fill_rand_bf16(rng, w_bf16, 0.1f);
    fill_rand_bf16(rng, emb_bf16, 0.1f);
    auto q8 = omlx::v41::dspark::pack_q8_affine_g64_markov(w_bf16.data(), V, K, 8u);
    std::string err;
    if (!d.upload_q8_markov_weights(q8, emb_bf16.data(), V, K, err)) {
        std::cerr << "P9 upload failed: " << err << "\n"; return 1;
    }

    std::vector<float> base_pl(size_t(B) * STEPS * V);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : base_pl) v = nd(rng);
    std::vector<uint32_t> cur_tok(B);
    for (uint32_t i = 0; i < B; ++i) cur_tok[i] = uint32_t((i * 997u) % V);

    id<MTLBuffer> pl_b = alloc_shared(d.device(), base_pl.size() * 4, base_pl.data());
    id<MTLBuffer> ct_b = alloc_shared(d.device(), B * 4, cur_tok.data());
    id<MTLBuffer> ot_b = alloc_shared(d.device(), size_t(B) * STEPS * 4);
    id<MTLBuffer> ol_b = alloc_shared(d.device(), size_t(B) * STEPS * 4);
    for (id<MTLBuffer> b : {pl_b, ct_b, ot_b, ol_b}) {
        if (!d.attach_allocation(b, b.length, err)) { std::cerr << err << "\n"; return 1; }
    }

    auto run_once = [&](std::vector<uint32_t>& toks, std::vector<float>& lses) -> bool {
        std::memcpy(ct_b.contents, cur_tok.data(), B * 4);
        omlx::v41::dspark::DsparkQ4Dispatcher::CycleHandle ch{};
        if (!d.begin_strict_1cb_cycle(1u, ch, err)) return false;
        if (!d.encode_markov_q8_chain(
                ch.enc, ch.at, pl_b.gpuAddress, ct_b.gpuAddress,
                ot_b.gpuAddress, ol_b.gpuAddress, 0ULL, 0ULL,
                B, STEPS, false, 1.0f, 1u, false)) return false;
        if (!d.commit_and_wait_strict_1cb_cycle(ch, 10000u, err)) return false;
        toks.assign(static_cast<const uint32_t*>(ot_b.contents), static_cast<const uint32_t*>(ot_b.contents) + B * STEPS);
        lses.assign(static_cast<const float*>(ol_b.contents), static_cast<const float*>(ol_b.contents) + B * STEPS);
        return true;
    };

    std::vector<uint32_t> t1, t2;
    std::vector<float> l1, l2;
    if (!run_once(t1, l1) || !run_once(t2, l2)) { std::cerr << "P9 run failed: " << err << "\n"; return 1; }
    if (t1 != t2 || l1 != l2) { std::cerr << "FAIL P9 non-deterministic across runs\n"; return 1; }

    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) return 1;
    std::fprintf(fp, "{\"tokens\":[");
    for (size_t i = 0; i < t1.size(); ++i) std::fprintf(fp, "%s%u", i ? "," : "", t1[i]);
    std::fprintf(fp, "],\"lses\":[");
    for (size_t i = 0; i < l1.size(); ++i) std::fprintf(fp, "%s%.9g", i ? "," : "", l1[i]);
    std::fprintf(fp, "]}\n");
    std::fclose(fp);
    std::cout << "PASS p9_chain streamk_env=" << (omlx::v41::dspark::p9_enable_streamk_env() ? 1 : 0) << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            std::cerr << "usage: up1_p07_harness <mode> <native_dir> [out_json]\n";
            return 64;
        }
        const std::string mode = argv[1];
        const std::string native_dir = argv[2];
        if (mode == "p4_last_arriver") return run_p4_last_arriver(native_dir);
        if (mode == "p3_hytis")        return run_p3_hytis(native_dir);
        if (mode == "p8_mhc")          return run_p8_mhc(native_dir);
        if (mode == "p7_engram_fixa")  return run_p7_engram_fixa(native_dir);
        if (mode == "p5_l20_sk20")     return run_p5_l20_sk20(native_dir);
        if (mode == "env_defaults")    return run_env_defaults();
        if (mode == "p4_optin")        return run_p4_optin_sk5_and_streamk(native_dir);
        if (mode == "p9_chain" && argc >= 4) return run_p9_streamk_chain(native_dir, argv[3]);
        std::cerr << "unknown mode: " << mode << "\n";
        return 64;
    }
}
"""


def _build_harness(td: pathlib.Path) -> pathlib.Path:
    src = td / "up1_p07_harness.mm"
    bin_path = td / "up1_p07_harness"
    src.write_text(HARNESS_MM, encoding="utf-8")
    sources = [
        src,
        NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.mm",
        NATIVE_DIR / "moe" / "moe_c4_b2_pack.cpp",
        NATIVE_DIR / "codecs" / "ecf4_engram_pack.cpp",
        NATIVE_DIR / "codecs" / "splitzip12_pack.cpp",
        NATIVE_DIR / "codecs" / "head_embed_engram_dispatch.mm",
        NATIVE_DIR / "mhc" / "mhc_gate_multiseq_dispatch.mm",
        NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.mm",
        NATIVE_DIR / "dspark" / "dspark_pack.cpp",
        NATIVE_DIR / "dspark" / "dspark_q4_dispatch.mm",
    ]
    objs: list[pathlib.Path] = []
    common = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-isysroot",
        str(SDK_PATH),
        f"-I{NATIVE_DIR / 'include'}",
        f"-I{NATIVE_DIR / 'dense'}",
        f"-I{NATIVE_DIR / 'moe'}",
        f"-I{NATIVE_DIR / 'mhc'}",
        f"-I{NATIVE_DIR / 'codecs'}",
        f"-I{NATIVE_DIR / 'indexer'}",
        f"-I{NATIVE_DIR / 'dspark'}",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    for s in sources:
        obj = td / f"{s.parent.name}_{s.stem}.o"
        cmd = [*common]
        if s.suffix == ".mm":
            cmd.extend(["-fobjc-arc", "-fobjc-arc-exceptions"])
        cmd.extend(["-c", str(s), "-o", str(obj)])
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"Compile failed for {s.name}:\n{r.stderr}"
        objs.append(obj)
    link_cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-isysroot",
        str(SDK_PATH),
        *[str(o) for o in objs],
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-framework",
        "Accelerate",
        "-o",
        str(bin_path),
    ]
    r_link = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    assert r_link.returncode == 0, f"Link failed:\n{r_link.stderr}"
    return bin_path


@pytest.fixture(scope="module")
def harness_bin() -> Iterator[pathlib.Path]:
    with tempfile.TemporaryDirectory(prefix="up1_p07_gpu_") as td_str:
        yield _build_harness(pathlib.Path(td_str))


def _run_mode(harness_bin: pathlib.Path, mode: str, *, env_extra: dict[str, str] | None = None, args: tuple[str, ...] = ()) -> None:
    env = dict(os.environ)
    for k in ("V41_P4_ENABLE_SK5", "V41_P4_ENABLE_STREAMK", "V41_P9_ENABLE_STREAMK"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(
        [str(harness_bin), mode, str(NATIVE_DIR), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, f"mode={mode} failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"


def test_p4_last_arriver_vs_2pass_8sg_bit_exact(harness_bin: pathlib.Path) -> None:
    _run_mode(harness_bin, "p4_last_arriver")


def test_p3_hytis_2level_w13_vs_bucket_bit_exact(harness_bin: pathlib.Path) -> None:
    _run_mode(harness_bin, "p3_hytis")


def test_p8_mhc_bd32_bd128_mod80_m96_m144_m192_parity(harness_bin: pathlib.Path) -> None:
    _run_mode(harness_bin, "p8_mhc")


def test_p7_engram_gather_fixa_parity(harness_bin: pathlib.Path) -> None:
    _run_mode(harness_bin, "p7_engram_fixa")


def test_p5_l20_sk20_parity(harness_bin: pathlib.Path) -> None:
    _run_mode(harness_bin, "p5_l20_sk20")


def test_env_gated_sk5_and_streamk_default_off_and_optin_parity(harness_bin: pathlib.Path) -> None:
    # Default-OFF verification with all three env vars unset
    _run_mode(harness_bin, "env_defaults")
    # Opt-in P4 SK=5 and P4 Stream-K live GPU determinism + Gate-2 parity
    _run_mode(
        harness_bin,
        "p4_optin",
        env_extra={"V41_P4_ENABLE_SK5": "1", "V41_P4_ENABLE_STREAMK": "1"},
    )
    # Opt-in P9 Stream-K live GPU A/B vs default-OFF + run-to-run determinism
    with tempfile.TemporaryDirectory(prefix="up1_p07_p9_") as td_str:
        ref_json = pathlib.Path(td_str) / "ref.json"
        sk_json = pathlib.Path(td_str) / "sk.json"
        _run_mode(harness_bin, "p9_chain", env_extra={"V41_P9_ENABLE_STREAMK": "0"}, args=(str(ref_json),))
        _run_mode(harness_bin, "p9_chain", env_extra={"V41_P9_ENABLE_STREAMK": "1"}, args=(str(sk_json),))
        ref_data = json.loads(ref_json.read_text(encoding="utf-8"))
        sk_data = json.loads(sk_json.read_text(encoding="utf-8"))
        assert len(ref_data["tokens"]) == 32 * 5
        assert len(sk_data["tokens"]) == len(ref_data["tokens"])
        max_lse_err = max(abs(a - b) for a, b in zip(ref_data["lses"], sk_data["lses"], strict=True))
        assert max_lse_err <= 1e-3, f"P9 Stream-K LSE mismatch: {max_lse_err}"
        assert sk_data["tokens"] == ref_data["tokens"], "P9 Stream-K token mismatch vs reference"
