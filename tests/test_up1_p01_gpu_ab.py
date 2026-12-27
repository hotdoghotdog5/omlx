"""GPU A/B validation suite for UP1-P01 (o56_p9x_exact_v3 vs Track G K<=25 vs RadiK).

Executed strictly via the 3-way hardware mutex FIFO queue on Apple M5 Ultra.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
METAL_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
P9_SHADER = METAL_ROOT / "shaders/p9_dspark_q4_mtp.metal"
INCLUDE_DIR = METAL_ROOT / "include"
DSPARK_DIR = METAL_ROOT / "dspark"
SDK_PATH = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def _find_metal_bin() -> pathlib.Path:
    xcrun_bin = shutil.which("xcrun") or "/usr/bin/xcrun"
    proc = subprocess.run(
        [xcrun_bin, "--sdk", "macosx", "--find", "metal"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return pathlib.Path(proc.stdout.strip()).parent
    for root in (
        pathlib.Path("/Library/Developer/CommandLineTools/Toolchains"),
        pathlib.Path("/var/run/com.apple.security.cryptexd/mnt"),
    ):
        if root.is_dir():
            hits = list(root.glob("**/usr/bin/metal"))
            if hits:
                return hits[0].parent
    return pathlib.Path("/usr/bin")


_HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "dspark_pack.h"

namespace {

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_normal(uint64_t& state, float std_dev) {
    double u1 = (double((splitmix64(state) >> 11) + 1ULL)) / double((1ULL << 53) + 1ULL);
    double u2 = (double(splitmix64(state) >> 11)) / double(1ULL << 53);
    double r = std::sqrt(-2.0 * std::log(u1));
    return float(r * std::cos(6.28318530717958647692 * u2) * std_dev);
}

static void neumaier_add(double& s, double& c, double x) {
    double t = s + x;
    c += (std::abs(s) >= std::abs(x)) ? ((s - t) + x) : ((x - t) + s);
    s = t;
}

struct Fp64Ref {
    std::vector<double> probs;
    double raw_lse = -std::numeric_limits<double>::infinity();
    double filt_lse = -std::numeric_limits<double>::infinity();
};

static Fp64Ref ref_filter_fp64(
    const float* logits, uint32_t V, double temp, double top_p,
    uint32_t top_k, double min_p, uint32_t min_keep) {
    Fp64Ref out{};
    out.probs.assign(V, 0.0);
    std::vector<uint32_t> ord(V);
    std::iota(ord.begin(), ord.end(), 0u);
    std::vector<double> clean(V);
    for (uint32_t i = 0u; i < V; ++i) {
        double z = double(logits[i]);
        clean[i] = std::isnan(z) ? -std::numeric_limits<double>::infinity() : (z == 0.0 ? 0.0 : z);
    }
    std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
        if (clean[a] != clean[b]) return clean[a] > clean[b];
        return a < b;
    });
    double zmax = clean[ord[0]];
    if (!std::isfinite(zmax)) return out;
    double rs = 0.0, rc = 0.0;
    std::vector<double> re(V, 0.0);
    for (uint32_t r = 0u; r < V; ++r) {
        double z = clean[ord[r]];
        double e = std::isfinite(z) ? std::exp(z - zmax) : 0.0;
        re[r] = e;
        if (e > 0.0) neumaier_add(rs, rc, e);
    }
    rs += rc;
    out.raw_lse = zmax + std::log(rs);
    bool has_tp = (top_p > 0.0 && top_p < 1.0);
    bool has_mp = (min_p > 0.0 && min_p <= 1.0);
    uint32_t eff_mk = std::max(1u, min_keep);
    bool trunc_ties = (top_k > 0u) && ((top_k <= 64u && !(has_mp && eff_mk > 1u)) || (has_tp && !has_mp));
    uint32_t keep_n = V;
    if (top_p > 0.0 && top_p < 1.0) {
        double ma = 0.0, mc = 0.0;
        uint32_t kp = 1u;
        for (uint32_t r = 0u; r < V; ++r) {
            if (r > 0u && (ma + mc) >= top_p) { kp = r; break; }
            kp = r + 1u;
            neumaier_add(ma, mc, re[r] / rs);
        }
        if (!trunc_ties && kp < V) {
            double cz = clean[ord[kp - 1u]];
            while (kp < V && clean[ord[kp]] == cz) ++kp;
        }
        keep_n = std::min(keep_n, kp);
    }
    if (has_mp) {
        double mthr = zmax + std::log(min_p);
        uint32_t km = 0u;
        for (uint32_t r = 0u; r < keep_n; ++r) {
            if (r < eff_mk || clean[ord[r]] >= mthr) km = r + 1u;
            else break;
        }
        keep_n = std::min(keep_n, std::max(1u, km));
    }
    if (top_k > 0u && top_k < keep_n) keep_n = top_k;
    double inv_t = 1.0 / temp;
    double zs = 0.0, zc = 0.0;
    std::vector<double> se(keep_n, 0.0);
    for (uint32_t r = 0u; r < keep_n; ++r) {
        double e = std::isfinite(clean[ord[r]]) ? std::exp((clean[ord[r]] - zmax) * inv_t) : 0.0;
        se[r] = e;
        if (e > 0.0) neumaier_add(zs, zc, e);
    }
    zs += zc;
    out.filt_lse = zmax * inv_t + std::log(zs);
    for (uint32_t r = 0u; r < keep_n; ++r) out.probs[ord[r]] = se[r] / zs;
    return out;
}

static void split_ln_df(float min_p, float& hi, float& lo) {
    if (!(min_p > 0.0f && min_p <= 1.0f)) { hi = -INFINITY; lo = 0.0f; return; }
    double d = std::log(double(min_p));
    hi = float(d);
    lo = float(d - double(hi));
}

static double kl_div_sp(const Fp64Ref& ref, const O56SparseSupport64& sp, const float* logits, double inv_t) {
    std::vector<double> q(ref.probs.size(), 0.0);
    double z = 0.0, c = 0.0;
    for (uint32_t i = 0u; i < sp.count; ++i) {
        int32_t id = sp.tok_id[i];
        if (id < 0 || size_t(id) >= q.size()) return 1e9;
        double e = std::exp(double(logits[id]) * inv_t - double(sp.filt_lse));
        q[size_t(id)] = e;
        neumaier_add(z, c, e);
    }
    double kl = 0.0, kc = 0.0;
    for (size_t i = 0u; i < q.size(); ++i) {
        double p = ref.probs[i];
        if (p > 0.0) {
            if (q[i] <= 0.0) return 1e9;
            neumaier_add(kl, kc, p * std::log(p / q[i]));
        } else if (q[i] > 1e-12) {
            return 1e9;
        }
    }
    return std::max(0.0, kl + kc);
}

static double kl_div_dense(const Fp64Ref& ref, const float* filt_logits, float filt_lse, double inv_t) {
    double kl = 0.0, kc = 0.0;
    for (size_t i = 0u; i < ref.probs.size(); ++i) {
        double p = ref.probs[i];
        bool kept = std::isfinite(filt_logits[i]);
        if (p > 0.0) {
            if (!kept) return 1e9;
            double q = std::exp(double(filt_logits[i]) * inv_t - double(filt_lse));
            if (q <= 0.0) return 1e9;
            neumaier_add(kl, kc, p * std::log(p / q));
        } else if (kept) {
            return 1e9;
        }
    }
    return std::max(0.0, kl + kc);
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { std::fprintf(stderr, "usage: harness <metallib>\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) { std::fprintf(stderr, "no Metal device\n"); return 2; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (lib == nil) {
            std::fprintf(stderr, "load metallib failed: %s\n", [[err localizedDescription] UTF8String]);
            return 2;
        }
        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (fn == nil) { std::fprintf(stderr, "missing fn %s\n", name); return nil; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (pso == nil) std::fprintf(stderr, "pso %s failed: %s\n", name, [[err localizedDescription] UTF8String]);
            return pso;
        };
        id<MTLComputePipelineState> p_o56_s = make_pso("o56_p9x_scan");
        id<MTLComputePipelineState> p_o56_f = make_pso("o56_p9x_finish");
        id<MTLComputePipelineState> p_tg_s  = make_pso("p9_tg_k25_scan");
        id<MTLComputePipelineState> p_tg_f  = make_pso("p9_tg_k25_finish");
        id<MTLComputePipelineState> p_rk_s  = make_pso("p9_radik_topp_select");
        id<MTLComputePipelineState> p_rk_f  = make_pso("p9_radik_topp_finish");
        id<MTLComputePipelineState> p_vrs   = make_pso("p9_dspark_verify_reject_sample_sparse");
        if (!p_o56_s || !p_o56_f || !p_tg_s || !p_tg_f || !p_rk_s || !p_rk_f || !p_vrs) return 2;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        constexpr uint32_t V = 129280u;
        constexpr uint32_t S = (V + kO56ChunkSize - 1u) / kO56ChunkSize;
        constexpr uint32_t B = 4u;
        id<MTLBuffer> buf_logits = [dev newBufferWithLength:B * V * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_work   = [dev newBufferWithLength:B * V * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_gmask  = [dev newBufferWithLength:B * ((V + 31u) / 32u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cvals  = [dev newBufferWithLength:B * S * kO56KMax * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cids   = [dev newBufferWithLength:B * S * kO56KMax * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_chdr   = [dev newBufferWithLength:B * S * sizeof(O56ChunkHdr) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_seeds  = [dev newBufferWithLength:16u * sizeof(uint64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_slots  = [dev newBufferWithLength:B * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cur    = [dev newBufferWithLength:B * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_tok    = [dev newBufferWithLength:(B + 8u) * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_lse    = [dev newBufferWithLength:(B + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_logp   = [dev newBufferWithLength:(B + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sp     = [dev newBufferWithLength:(B + 8u) * sizeof(O56SparseSupport64) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rst    = [dev newBufferWithLength:B * sizeof(P9RadikStatus) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rzm    = [dev newBufferWithLength:B * sizeof(float) options:MTLResourceStorageModeShared];

        std::memset(buf_gmask.contents, 0xFF, buf_gmask.length);
        for (uint32_t i = 0u; i < 16u; ++i) static_cast<uint64_t*>(buf_seeds.contents)[i] = 0x123456789ABCDEF0ULL ^ i;
        for (uint32_t i = 0u; i < B; ++i) static_cast<uint16_t*>(buf_slots.contents)[i] = uint16_t(i);

        // Generate 4 diverse rows: normal, sharp, heavy-ties (200 ties), near-uniform
        uint64_t rng = 0xCAFEBABE1337D00DULL;
        float* src = static_cast<float*>(buf_logits.contents);
        for (uint32_t r = 0u; r < B; ++r) {
            for (uint32_t v = 0u; v < V; ++v) {
                if (r == 0u) src[r * V + v] = rand_normal(rng, 2.5f);
                else if (r == 1u) src[r * V + v] = rand_normal(rng, 6.0f);
                else if (r == 2u) src[r * V + v] = (v < 200u) ? 5.0f : ((v < 2000u) ? 2.0f : -10.0f);
                else src[r * V + v] = rand_normal(rng, 0.35f);
            }
        }

        double max_kl_o56 = 0.0, max_kl_tg = 0.0, max_kl_rk = 0.0;
        uint32_t mismatches = 0u, uncert_o56 = 0u, uncert_tg = 0u;

        // 1. o56_p9x_exact_v3 & Track G K<=25 A/B across multiple configs
        auto run_p1 = [&](bool is_tg, uint32_t top_k, float top_p, float min_p, uint32_t mk, float temp, double& out_ms, double& max_kl, uint32_t& uncert_cnt) {
            float ln_hi = -INFINITY, ln_lo = 0.0f;
            split_ln_df(min_p, ln_hi, ln_lo);
            O56P9Params P{};
            P.cycle_id = 42ULL; P.num_rows = B; P.V = V; P.step = 0u; P.k_steps = 1u;
            P.top_k = top_k; P.min_tokens_to_keep = mk; P.max_slots = 16u; P.sample_markov = 0u;
            P.inv_temp = 1.0f / temp; P.top_p = top_p; P.ln_min_p_hi = ln_hi; P.ln_min_p_lo = ln_lo;
            P.has_min_p = (min_p > 0.0f) ? 1u : 0u; P.has_grammar_mask = 0u;
            const uint32_t sv = is_tg ? kTrackGK25SV : S;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(is_tg ? p_tg_s : p_o56_s)];
            [enc setBuffer:buf_logits offset:0 atIndex:0];
            [enc setBuffer:buf_gmask offset:0 atIndex:1];
            [enc setBuffer:buf_cvals offset:0 atIndex:2];
            [enc setBuffer:buf_cids offset:0 atIndex:3];
            [enc setBuffer:buf_chdr offset:0 atIndex:4];
            [enc setBytes:&P length:sizeof(P) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(sv, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(is_tg ? p_tg_f : p_o56_f)];
            [enc setBuffer:buf_cvals offset:0 atIndex:0];
            [enc setBuffer:buf_cids offset:0 atIndex:1];
            [enc setBuffer:buf_chdr offset:0 atIndex:2];
            [enc setBuffer:buf_logits offset:0 atIndex:3];
            [enc setBuffer:buf_gmask offset:0 atIndex:4];
            [enc setBuffer:buf_seeds offset:0 atIndex:5];
            [enc setBuffer:buf_slots offset:0 atIndex:6];
            [enc setBuffer:buf_cur offset:0 atIndex:7];
            [enc setBuffer:buf_tok offset:0 atIndex:8];
            [enc setBuffer:buf_lse offset:0 atIndex:9];
            [enc setBuffer:buf_logp offset:0 atIndex:10];
            [enc setBuffer:buf_sp offset:0 atIndex:11];
            [enc setBytes:&P length:sizeof(P) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const auto* sps = static_cast<const O56SparseSupport64*>(buf_sp.contents);
            for (uint32_t r = 0u; r < B; ++r) {
                if ((sps[r].flags & kO56FlagUncertified) != 0u) {
                    ++uncert_cnt;
                    continue;
                }
                Fp64Ref ref = ref_filter_fp64(src + r * V, V, temp, top_p, top_k, min_p, mk);
                double kl = kl_div_sp(ref, sps[r], src + r * V, 1.0 / double(temp));
                max_kl = std::max(max_kl, kl);
                if (kl > 1e-4) {
                    std::fprintf(stderr, "P1 mismatch is_tg=%d r=%u K=%u p=%.2f mp=%.2f mk=%u kl=%.6g\n",
                                 int(is_tg), r, top_k, top_p, min_p, mk, kl);
                    ++mismatches;
                }
            }
        };

        double ms_o56 = 0.0, ms_tg = 0.0, ms_rk = 0.0;
        run_p1(false, 20u, 0.95f, 0.0f, 1u, 0.8f, ms_o56, max_kl_o56, uncert_o56);
        run_p1(true,  20u, 0.95f, 0.0f, 1u, 0.8f, ms_tg,  max_kl_tg,  uncert_tg);
        run_p1(false, 25u, 0.90f, 0.1f, 1u, 1.0f, ms_o56, max_kl_o56, uncert_o56);
        run_p1(true,  25u, 0.90f, 0.1f, 1u, 1.0f, ms_tg,  max_kl_tg,  uncert_tg);
        run_p1(false, 64u, 0.95f, 0.05f, 2u, 0.7f, ms_o56, max_kl_o56, uncert_o56);

        // 2. RadiK Path 2 (including top_k=0, top_k=128 + min_p tie-break, and mk=2 inline fallback!)
        auto run_rk = [&](uint32_t top_k, float top_p, float min_p, uint32_t mk, float temp) {
            std::memcpy(buf_work.contents, buf_logits.contents, B * V * sizeof(float));
            std::memset(buf_rst.contents, 0, buf_rst.length);
            float ln_hi = -INFINITY, ln_lo = 0.0f;
            split_ln_df(min_p, ln_hi, ln_lo);
            P9RadikParams P{};
            P.cycle_id = 77ULL; P.num_rows = B; P.V = V; P.step = 0u; P.k_steps = 1u;
            P.top_k = top_k; P.min_tokens_to_keep = mk; P.max_slots = 16u; P.sample_markov = 0u;
            P.inv_temp = 1.0f / temp; P.top_p = top_p; P.ln_min_p_hi = ln_hi; P.ln_min_p_lo = ln_lo;
            P.has_min_p = (min_p > 0.0f) ? 1u : 0u; P.has_grammar_mask = 0u;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rk_s];
            [enc setBuffer:buf_work offset:0 atIndex:0];
            [enc setBuffer:buf_gmask offset:0 atIndex:1];
            [enc setBuffer:buf_rst offset:0 atIndex:2];
            [enc setBuffer:buf_rzm offset:0 atIndex:3];
            [enc setBuffer:buf_cur offset:0 atIndex:4];
            [enc setBytes:&P length:sizeof(P) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_rk_f];
            [enc setBuffer:buf_work offset:0 atIndex:0];
            [enc setBuffer:buf_gmask offset:0 atIndex:1];
            [enc setBuffer:buf_rst offset:0 atIndex:2];
            [enc setBuffer:buf_rzm offset:0 atIndex:3];
            [enc setBuffer:buf_seeds offset:0 atIndex:4];
            [enc setBuffer:buf_slots offset:0 atIndex:5];
            [enc setBuffer:buf_cur offset:0 atIndex:6];
            [enc setBuffer:buf_tok offset:0 atIndex:7];
            [enc setBuffer:buf_lse offset:0 atIndex:8];
            [enc setBuffer:buf_logp offset:0 atIndex:9];
            [enc setBytes:&P length:sizeof(P) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            ms_rk = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const float* w = static_cast<const float*>(buf_work.contents);
            const float* lses = static_cast<const float*>(buf_lse.contents);
            const int32_t* toks = static_cast<const int32_t*>(buf_tok.contents);
            for (uint32_t r = 0u; r < B; ++r) {
                if (toks[r] < 0) { ++mismatches; continue; }
                Fp64Ref ref = ref_filter_fp64(src + r * V, V, temp, top_p, top_k, min_p, mk);
                double kl = kl_div_dense(ref, w + r * V, lses[r], 1.0 / double(temp));
                max_kl_rk = std::max(max_kl_rk, kl);
                if (kl > 1e-4) {
                    std::fprintf(stderr, "RadiK mismatch r=%u K=%u p=%.2f mp=%.2f mk=%u kl=%.6g\n",
                                 r, top_k, top_p, min_p, mk, kl);
                    ++mismatches;
                }
            }
        };
        run_rk(0u,   0.95f, 0.0f,  1u, 0.8f);
        run_rk(128u, 0.95f, 0.0f,  1u, 0.8f); // exercises top_k > 64 && has_top_p && !has_min_p tie truncation!
        run_rk(128u, 0.95f, 0.05f, 1u, 0.8f);
        run_rk(128u, 0.95f, 0.05f, 2u, 0.8f); // exercises inline fallback inside CB!

        // 3. OOB guard test: step >= k_steps in markov mode must NOT touch guard sentinel
        auto* tok_p = static_cast<int32_t*>(buf_tok.contents);
        auto* lse_p = static_cast<float*>(buf_lse.contents);
        for (uint32_t i = 0u; i < B + 8u; ++i) { tok_p[i] = 0x5555; lse_p[i] = 123.0f; }
        O56P9Params badP{};
        badP.cycle_id = 1ULL; badP.num_rows = 1u; badP.V = V; badP.step = 2u; badP.k_steps = 1u;
        badP.top_k = 20u; badP.min_tokens_to_keep = 1u; badP.max_slots = 16u; badP.sample_markov = 1u;
        badP.inv_temp = 1.0f; badP.top_p = 0.95f;
        for (id<MTLComputePipelineState> fin : {p_o56_f, p_tg_f}) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:fin];
            [enc setBuffer:buf_cvals offset:0 atIndex:0];
            [enc setBuffer:buf_cids offset:0 atIndex:1];
            [enc setBuffer:buf_chdr offset:0 atIndex:2];
            [enc setBuffer:buf_logits offset:0 atIndex:3];
            [enc setBuffer:buf_gmask offset:0 atIndex:4];
            [enc setBuffer:buf_seeds offset:0 atIndex:5];
            [enc setBuffer:buf_slots offset:0 atIndex:6];
            [enc setBuffer:buf_cur offset:0 atIndex:7];
            [enc setBuffer:buf_tok offset:0 atIndex:8];
            [enc setBuffer:buf_lse offset:0 atIndex:9];
            [enc setBuffer:buf_logp offset:0 atIndex:10];
            [enc setBuffer:buf_sp offset:0 atIndex:11];
            [enc setBytes:&badP length:sizeof(badP) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        if (tok_p[2] != 0x5555 || lse_p[2] != 123.0f) {
            std::fprintf(stderr, "OOB write detected on step >= k_steps!\n");
            ++mismatches;
        }

        std::printf("UP1_P01_GPU_AB mismatches=%u uncert_o56=%u uncert_tg=%u "
                    "max_kl_o56=%.6f max_kl_tg=%.6f max_kl_rk=%.6f "
                    "ms_o56=%.3f ms_tg=%.3f ms_rk=%.3f\n",
                    mismatches, uncert_o56, uncert_tg, max_kl_o56, max_kl_tg, max_kl_rk,
                    ms_o56, ms_tg, ms_rk);
        return (mismatches == 0u) ? 0 : 1;
    }
}
"""


def test_p9_shader_compiles_metal41_werror_and_zero_spill(tmp_path: pathlib.Path) -> None:
    metal_bin = _find_metal_bin() / "metal"
    air_out = tmp_path / "p9_dspark_q4_mtp.air"
    cmd = [
        str(metal_bin),
        "-std=metal4.1",
        "-fmetal-math-mode=safe",
        "-mmacosx-version-min=27.0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(INCLUDE_DIR),
        "-I",
        str(DSPARK_DIR),
        "-c",
        str(P9_SHADER),
        "-o",
        str(air_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"metal4.1 compile failed:\n{proc.stderr}"
    assert air_out.exists() and air_out.stat().st_size > 0


def test_up1_p01_o56_vs_track_g_vs_legacy_ab(tmp_path: pathlib.Path) -> None:
    metal_dir = _find_metal_bin()
    air = tmp_path / "p9.air"
    metallib = tmp_path / "p9.metallib"
    subprocess.run(
        [
            str(metal_dir / "metal"),
            "-isysroot",
            str(SDK_PATH),
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            "-mmacosx-version-min=27.0",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{INCLUDE_DIR}",
            f"-I{DSPARK_DIR}",
            "-c",
            str(P9_SHADER),
            "-o",
            str(air),
        ],
        check=True,
    )
    subprocess.run([str(metal_dir / "metallib"), str(air), "-o", str(metallib)], check=True)

    harness_mm = tmp_path / "up1_p01_ab.mm"
    harness_bin = tmp_path / "up1_p01_ab"
    harness_mm.write_text(_HARNESS_MM, encoding="utf-8")
    clangxx_bin = shutil.which("clang++") or "/usr/bin/clang++"
    subprocess.run(
        [
            clangxx_bin,
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-isysroot",
            str(SDK_PATH),
            f"-I{INCLUDE_DIR}",
            f"-I{DSPARK_DIR}",
            str(harness_mm),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    run_proc = subprocess.run(
        [str(harness_bin), str(metallib)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"GPU A/B harness failed:\n{run_proc.stdout}\n{run_proc.stderr}"
    assert "mismatches=0" in run_proc.stdout
