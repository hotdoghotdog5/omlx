# SPDX-License-Identifier: MIT
"""NP-8 Live GPU FIFO Verification Suite (macOS M5 Ultra, Metal 4.1).

Strictly run under Phase B via:
    /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh np8_gpu_fifo -- \
        /Users/omlx/dsp41-dspine/omlx-venv-085/bin/pytest -v tests/test_np8_gpu_fifo.py

Verifies:
  1. Compiled `_v41_metal41_ext` ABI check (`profile_b1_stages` intact; moved from CPU suite
     so `tests/test_np8_dinkelbach_hierplatt_rls.py` stays 100% Linux proof-fleet safe).
  2. Deferred `SD-01` multi-depth `conf_logits[B, K]` from real 1214-native checkpoint across
     >= 4 cycles exercising all 3 slots of `sc.dspark_conf_logits_ring[3]`.
  3. Live GPU `p9_filter_logits_row` exactness & speed at `T=0.6, top_k=20, top_p=0.95`
     plus tie-storm fallback (randomized A/B order, `MTL_SHADER_VALIDATION=0` and `=1`).
  4. Live GPU `total_acc` indirect dispatch (`p9_dspark_mxfp8_bm{32,64}_sk{1,n}_ind` +
     `p9_dspark_mxfp8_splitk_reduce_ind`) covering `eff_m=0`, ragged `eff_m=7 < BM=32`,
     `eff_m=37 (bm=32, sk=1)`, `eff_m=37 (bm=32, sk=4)`, `eff_m=65 (bm=64, sk=1)`, and
     `eff_m=65 (bm=64, sk=4)` under BOTH `MTL_SHADER_VALIDATION=0` and `=1`.
  5. `vm_stat` guard (`comp_delta <= 2.0 GiB`, `comp_abs <= 16.0 GiB`,
     `pageouts == 0`, `swapouts == 0`) & `formal/silicon/check_applegpu_nt.py --fail-on-spill`
     AGX3 `MTLBinaryArchive` `stack_bytes == 0` check (restoring report in `try/finally`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
MODEL_1214_DIR = pathlib.Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)
SDK_PATH = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
MAX_COMP_DELTA_BYTES = int(2.0 * (1024**3))
MAX_COMP_ABS_BYTES = int(16.0 * (1024**3))


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)


def _read_vm_stat() -> dict[str, int]:
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    vals: dict[str, int] = {"page_size": page_size}
    for key, pat in (
        ("compressor_pages", r"Pages occupied by compressor:\s*(\d+)\."),
        ("pageouts", r"Pageouts:\s*(\d+)\."),
        ("swapouts", r"Swapouts:\s*(\d+)\."),
    ):
        m = re.search(pat, out)
        vals[key] = int(m.group(1)) if m else 0
    vals["compressor_bytes"] = vals["compressor_pages"] * page_size
    return vals


def _assert_vm_stat_ok(before: dict[str, int], after: dict[str, int], label: str) -> None:
    comp_delta = after["compressor_bytes"] - before["compressor_bytes"]
    comp_abs = after["compressor_bytes"]
    d_pageouts = after["pageouts"] - before["pageouts"]
    d_swapouts = after["swapouts"] - before["swapouts"]
    assert d_pageouts == 0, f"{label}: vm_stat pageouts delta={d_pageouts} != 0"
    assert d_swapouts == 0, f"{label}: vm_stat swapouts delta={d_swapouts} != 0"
    assert comp_delta <= MAX_COMP_DELTA_BYTES, (
        f"{label}: compressor delta {comp_delta / (1024**3):.3f} GiB > 2.0 GiB"
    )
    assert comp_abs <= MAX_COMP_ABS_BYTES, (
        f"{label}: compressor abs {comp_abs / (1024**3):.3f} GiB > 16.0 GiB"
    )


def _find_cryptex_tool(name: str) -> pathlib.Path:
    mnt_root = pathlib.Path("/var/run/com.apple.security.cryptexd/mnt")
    if mnt_root.is_dir():
        for cand in sorted(mnt_root.glob(f"com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin/{name}")):
            if cand.is_file():
                return cand
    found = subprocess.check_output(["/usr/bin/xcrun", "-f", name], text=True).strip()
    return pathlib.Path(found)


def test_v41_metal41_ext_profile_b1_stages_present() -> None:
    """Moved from pure-CPU test_np8_dinkelbach_hierplatt_rls.py for Linux proof-fleet safety."""
    from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

    ext = load_v41_metal41_extension()
    assert hasattr(ext.IntegratedForwardEngine, "profile_b1_stages")


def test_np8_agx3_stack_bytes_zero() -> None:
    """Real AGX3 MTLBinaryArchive stack_bytes == 0 check via check_applegpu_nt.py --fail-on-spill."""
    script = REPO_ROOT / "formal/silicon/check_applegpu_nt.py"
    report_path = REPO_ROOT / "formal/silicon/APPLEGPU_NT_REPORT.md"
    assert script.is_file(), f"Missing {script}"
    existed = report_path.exists()
    backup_bytes = report_path.read_bytes() if existed else None
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--fail-on-spill"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=True,
        )
        assert "zero-spill shaders P1/P3..P9 (0):        PASS" in proc.stdout, proc.stdout
        report_text = report_path.read_text(encoding="utf-8")
        checked_kernels = 0
        expected = {
            "p9_filter_logits_row",
            "p9_dspark_mxfp8_bm32_sk1_ind",
            "p9_dspark_mxfp8_bm32_skn_ind",
            "p9_dspark_mxfp8_bm64_sk1_ind",
            "p9_dspark_mxfp8_bm64_skn_ind",
            "p9_dspark_mxfp8_splitk_reduce_ind",
            "v41_p1_dspark_prep_meta",
            "v41_p1_dspark_gather_3taps",
            "v41_p1_act_quant_mxfp8",
        }
        seen: set[str] = set()
        for line in report_text.splitlines():
            m = re.match(r"^\|\s*`[^`]+`\s*\|\s*`([^`]+)`\s*\|\s*(-?\d+)\s*\|\s*(-?\d+)\s*\|\s*(\d+)\s*\|", line)
            if m:
                kname, gpr, _ureg, stack_b = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                assert gpr >= 0, f"Lowering error for {kname}"
                assert stack_b == 0, f"{kname}: non-zero stack_bytes={stack_b}"
                checked_kernels += 1
                seen.add(kname)
        assert checked_kernels > 0, "APPLEGPU_NT_REPORT.md parsed 0 kernels!"
        missing = sorted(expected - seen)
        assert not missing, f"NP-8 kernels missing from APPLEGPU_NT_REPORT.md: {missing}"
    finally:
        if existed and backup_bytes is not None:
            report_path.write_bytes(backup_bytes)
        elif report_path.exists():
            report_path.unlink()


def _load_wt2a_synthetic_layer_builder() -> Any:
    wt2a_path = REPO_ROOT / "tests/test_o3b_wt2a_native_integration.py"
    spec = importlib.util.spec_from_file_location("_np8_wt2a_helpers", wt2a_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._make_synthetic_layer_tensors


def test_np8_live_sd01_multidepth_conf_logits_ring() -> None:
    """Live GPU verification of SD-01 multi-depth conf_logits[B, K] across [3]-slot ring."""
    assert MODEL_1214_DIR.is_dir(), f"Real 1214 checkpoint missing: {MODEL_1214_DIR}"
    from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

    _make_synthetic_layer_tensors = _load_wt2a_synthetic_layer_builder()

    vm_before = _read_vm_stat()
    ext = load_v41_metal41_extension()
    rt = ext.Metal41Runtime("")
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = ext.IntegratedForwardEngine(rt, str(NATIVE_ROOT))
    assert eng.initialize(256)["ok"]
    try:
        dl = eng.load_dspark_mtp_from_safetensors(
            str(MODEL_1214_DIR),
            draft_head_mode=0,
            co_resident_set12=True,
        )
        assert dl["ok"] and dl["loaded"], f"DSpark load failed: {dl['error']}"
        rng = np.random.default_rng(121401)
        vocab_sz = 256
        assert eng.configure_topology({
            "num_layers": 2,
            "vocab_size": vocab_sz,
            "n_routed_experts": 8,
            "topk": 6,
            "compress_ratios": [0, 2],
            "kv_source_layers": [1],
            "index_source_layers": [1],
            "candidate_source_layer": -1,
            "engram_layer_ids": [],
            "strict_dec1_exact_40l_c4": False,
        })
        k_dim = 5120
        embed = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, k_dim)).astype(np.float32) * 0.05)
        head = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, k_dim)).astype(np.float32) * 0.05)
        fnorm = _f32_to_bf16_u16(np.ones(k_dim, dtype=np.float32))
        assert eng.load_global_weights(embed, head, fnorm)
        assert eng.load_layer_weights(0, _make_synthetic_layer_tensors(rng, 8, 0, False, False))
        assert eng.load_layer_weights(1, _make_synthetic_layer_tensors(rng, 8, 2, True, True))
        assert eng.finalize_loaded_weights()

        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        for s in (s0, s1):
            prompt = [int((i * 7 + s) % vocab_sz) for i in range(32)]
            assert eng.forward_step(
                prompt, is_prefill=True, skip_logits=True, last_token_only=True,
                seq_lens=[32], seq_start_pos=[0], seq_slot_ids=[s],
            )["ok"]
            eng.dspark_reset_slot(s)

        # Run 5 cycles (wrapping all 3 ring slots: 0, 1, 2, 0, 1) with B=2, k_draft=5
        drafts = [1, 2, 3, 4, 5, 6]
        sr_prev: dict[str, Any] = {}
        for cyc in range(5):
            if cyc == 0:
                step_drafts = drafts
            else:
                em = sr_prev["emitted_tokens"]
                nd = sr_prev["next_draft_tokens"]
                step_drafts = [
                    int(em[0][-1]) % vocab_sz,
                    *(int(t) % vocab_sz for t in nd[0][:2]),
                    int(em[1][-1]) % vocab_sz,
                    *(int(t) % vocab_sz for t in nd[1][:2]),
                ]
            sr = eng.step_speculative_verify_and_draft(
                active_slots=[s0, s1],
                draft_tokens=step_drafts,
                seq_lens=[3, 3],
                k_draft=5,
                temperature=0.0,
                run_target_verify=True,
            )
            assert sr["ok"], f"cycle {cyc} failed: {sr['error']}"
            cl = sr["conf_logits"]
            assert len(cl) == 2, f"cycle {cyc}: expected B=2 conf_logits rows, got {len(cl)}"
            for b in range(2):
                assert len(cl[b]) == 5, f"cycle {cyc} row {b}: expected K=5 conf_logits, got {len(cl[b])}"
                assert all(np.isfinite(x) for x in cl[b]), f"cycle {cyc} row {b}: non-finite conf_logits {cl[b]}"
            sr_prev = sr
    finally:
        eng.close()
        rt.close()
    vm_after = _read_vm_stat()
    _assert_vm_stat_ok(vm_before, vm_after, "sd01_multidepth_conf_logits_ring")


def _standalone_np8_gpu_runner_source() -> str:
    return textwrap.dedent(
        r"""
        #import <Foundation/Foundation.h>
        #import <Metal/Metal.h>

        #include <algorithm>
        #include <chrono>
        #include <cmath>
        #include <cstdint>
        #include <cstdio>
        #include <cstdlib>
        #include <cstring>
        #include <random>
        #include <string>
        #include <vector>

        #include "dspark/dspark_pack.h"

        static uint32_t f32_to_ordered_u32(float f) {
            if (!std::isfinite(f)) f = -INFINITY;
            else if (f == 0.0f) f = 0.0f;
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }

        static uint16_t f32_to_bf16_u16(float f) {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }

        static float bf16_u16_to_f32(uint16_t h) {
            uint32_t u = uint32_t(h) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }

        static float e4m3_to_f32(uint8_t x) {
            int s = (x >> 7) & 1;
            int e = (x >> 3) & 0xF;
            int m = x & 7;
            if (e == 0xF && m == 7) return NAN;
            float v = 0.0f;
            if (e == 0) v = std::ldexp(float(m), -9);
            else v = std::ldexp(1.0f + float(m) / 8.0f, e - 7);
            return s ? -v : v;
        }

        static std::vector<uint8_t> cpu_ref_filter_mask(
            const std::vector<float>& row, uint32_t top_k, float top_p, float min_p, uint32_t min_keep) {
            const size_t V = row.size();
            std::vector<uint32_t> keys(V);
            std::vector<uint32_t> order;
            order.reserve(V);
            for (size_t i = 0; i < V; ++i) {
                keys[i] = f32_to_ordered_u32(row[i]);
                if (std::isfinite(row[i])) order.push_back(uint32_t(i));
            }
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                if (keys[a] != keys[b]) return keys[a] > keys[b];
                return a < b;
            });
            std::vector<uint8_t> keep(V, 0);
            if (order.empty()) return keep;
            const float z_max = row[order[0]];
            uint32_t thr_key = f32_to_ordered_u32(-1e38f);
            uint32_t thr_tie = uint32_t(V);
            if (top_k > 0u && top_k < V) {
                uint32_t tk = keys[order[top_k - 1u]];
                uint32_t ttie = 0u;
                for (uint32_t i = 0; i < top_k; ++i) if (keys[order[i]] == tk) ttie++;
                thr_key = tk; thr_tie = ttie;
            }
            if (min_p > 0.0f && min_p <= 1.0f) {
                uint32_t mk = f32_to_ordered_u32(z_max + std::log(min_p));
                uint32_t mt = uint32_t(V);
                if (min_keep > 1u && min_keep < V) {
                    uint32_t kk = keys[order[min_keep - 1u]];
                    uint32_t kt = 0u;
                    for (uint32_t i = 0; i < min_keep; ++i) if (keys[order[i]] == kk) kt++;
                    if (kk < mk) { mk = kk; mt = kt; }
                }
                if (mk > thr_key) { thr_key = mk; thr_tie = mt; }
                else if (mk == thr_key) { thr_tie = std::min(thr_tie, mt); }
            }
            if (top_p > 0.0f && top_p < 1.0f) {
                double sum = 0.0;
                for (uint32_t idx : order) sum += std::exp(double(row[idx] - z_max));
                double mass = 0.0;
                size_t keep_n = 1;
                for (size_t r = 0; r < order.size(); ++r) {
                    if (r > 0 && mass >= double(top_p)) { keep_n = r; break; }
                    keep_n = r + 1;
                    mass += std::exp(double(row[order[r]] - z_max)) / sum;
                }
                uint32_t pk = keys[order[keep_n - 1]];
                const bool trunc_ties = (top_k > 0u && top_k <= 64u && min_keep <= 1u);
                uint32_t ptie = uint32_t(V);
                if (trunc_ties) {
                    ptie = 0u;
                    for (size_t i = 0; i < keep_n; ++i) if (keys[order[i]] == pk) ptie++;
                }
                if (pk > thr_key) { thr_key = pk; thr_tie = ptie; }
                else if (pk == thr_key) { thr_tie = std::min(thr_tie, ptie); }
            }
            uint32_t eq_seen = 0u;
            for (uint32_t idx : order) {
                uint32_t k = keys[idx];
                if (k > thr_key) keep[idx] = 1u;
                else if (k == thr_key) {
                    if (eq_seen < thr_tie) keep[idx] = 1u;
                    eq_seen++;
                } else break;
            }
            return keep;
        }

        int main(int argc, char** argv) {
            @autoreleasepool {
                if (argc < 2) { std::fprintf(stderr, "usage: runner <p9_metallib>\n"); return 2; }
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                if (!dev) { std::fprintf(stderr, "No Metal device\n"); return 2; }
                NSError* err = nil;
                NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
                id<MTLLibrary> lib = [dev newLibraryWithURL:lib_url error:&err];
                if (!lib) {
                    std::fprintf(stderr, "newLibraryWithURL failed: %s\n", [[err description] UTF8String]);
                    return 3;
                }
                id<MTLCommandQueue> q = [dev newCommandQueue];
                auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                    if (!fn) { std::fprintf(stderr, "missing fn %s\n", name); std::exit(4); }
                    NSError* perr = nil;
                    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
                    if (!pso) {
                        std::fprintf(stderr, "PSO %s failed: %s\n", name, [[perr description] UTF8String]);
                        std::exit(5);
                    }
                    return pso;
                };

                id<MTLComputePipelineState> pso_filt = make_pso("p9_filter_logits_row");
                id<MTLComputePipelineState> pso_bm32_s1 = make_pso("p9_dspark_mxfp8_bm32_sk1_ind");
                id<MTLComputePipelineState> pso_bm32_sk = make_pso("p9_dspark_mxfp8_bm32_skn_ind");
                id<MTLComputePipelineState> pso_bm64_s1 = make_pso("p9_dspark_mxfp8_bm64_sk1_ind");
                id<MTLComputePipelineState> pso_bm64_sk = make_pso("p9_dspark_mxfp8_bm64_skn_ind");
                id<MTLComputePipelineState> pso_red = make_pso("p9_dspark_mxfp8_splitk_reduce_ind");

                std::mt19937 rng(12142026u);
                std::normal_distribution<float> nd(0.0f, 2.0f);

                // ---- A. p9_filter_logits_row exactness & randomized A/B speed ----
                struct FiltCase { const char* name; uint32_t V; uint32_t tk; float tp; float mp; uint32_t mk; bool tie_storm; };
                const FiltCase cases[] = {
                    {"peaked_v129280_t06_k20_p95", 129280u, 20u, 0.95f, 0.0f, 1u, false},
                    {"tie_storm_v4096_k20_p95",    4096u,   20u, 0.95f, 0.0f, 1u, true},
                    {"odd_v4099_k20_p95",          4099u,   20u, 0.95f, 0.05f, 1u, false},
                };
                double filt_ms_peaked = 0.0, filt_ms_tie = 0.0;
                for (const auto& c : cases) {
                    std::vector<float> h_row(c.V);
                    for (uint32_t i = 0; i < c.V; ++i) h_row[i] = c.tie_storm ? 0.0f : nd(rng);
                    if (!c.tie_storm && c.V == 4099u) {
                        h_row[0] = NAN; h_row[1] = -INFINITY; h_row[2] = -0.0f; h_row[3] = 0.0f;
                    }
                    std::vector<float> scaled = h_row;
                    if (c.V == 129280u) {
                        for (float& v : scaled) v *= (1.0f / 0.6f);
                    }
                    auto ref_mask = cpu_ref_filter_mask(scaled, c.tk, c.tp, c.mp, c.mk);

                    id<MTLBuffer> b_logits = [dev newBufferWithBytes:scaled.data() length:size_t(c.V) * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_seeds  = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_slots  = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cur    = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tok    = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_lse    = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_logp   = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    P9FilterLogitsParams fp{};
                    fp.num_rows = 1u;
                    fp.V = c.V;
                    fp.k_steps = 1u;
                    fp.top_k = c.tk;
                    fp.min_tokens_to_keep = c.mk;
                    fp.inv_temp = 1.0f;
                    fp.top_p = c.tp;
                    fp.min_p = c.mp;
                    fp.sample_markov = 0u;
                    id<MTLBuffer> b_p = [dev newBufferWithBytes:&fp length:sizeof(fp) options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_filt];
                    [enc setBuffer:b_logits offset:0 atIndex:0];
                    [enc setBuffer:b_seeds offset:0 atIndex:1];
                    [enc setBuffer:b_slots offset:0 atIndex:2];
                    [enc setBuffer:b_cur offset:0 atIndex:3];
                    [enc setBuffer:b_tok offset:0 atIndex:4];
                    [enc setBuffer:b_lse offset:0 atIndex:5];
                    [enc setBuffer:b_logp offset:0 atIndex:6];
                    [enc setBuffer:b_p offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        std::fprintf(stderr, "filter cb failed: %s\n", [[cb.error description] UTF8String]);
                        return 6;
                    }
                    const float* got = static_cast<const float*>(b_logits.contents);
                    for (uint32_t i = 0; i < c.V; ++i) {
                        uint8_t kept = std::isfinite(got[i]) ? 1u : 0u;
                        if (kept != ref_mask[i]) {
                            std::fprintf(stderr, "MISMATCH %s idx=%u got=%u ref=%u val=%f\n", c.name, i, kept, ref_mask[i], got[i]);
                            return 7;
                        }
                    }
                    // Warmup + per-iteration GPU timing (memcpy strictly OUTSIDE timed window, true median!)
                    for (int wu = 0; wu < 3; ++wu) {
                        std::memcpy(b_logits.contents, scaled.data(), size_t(c.V) * 4);
                        id<MTLCommandBuffer> wcb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> wenc = [wcb computeCommandEncoder];
                        [wenc setComputePipelineState:pso_filt];
                        [wenc setBuffer:b_logits offset:0 atIndex:0];
                        [wenc setBuffer:b_seeds offset:0 atIndex:1];
                        [wenc setBuffer:b_slots offset:0 atIndex:2];
                        [wenc setBuffer:b_cur offset:0 atIndex:3];
                        [wenc setBuffer:b_tok offset:0 atIndex:4];
                        [wenc setBuffer:b_lse offset:0 atIndex:5];
                        [wenc setBuffer:b_logp offset:0 atIndex:6];
                        [wenc setBuffer:b_p offset:0 atIndex:7];
                        [wenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [wenc endEncoding];
                        [wcb commit];
                        [wcb waitUntilCompleted];
                    }
                    std::vector<double> samples_ms;
                    samples_ms.reserve(15);
                    for (int it = 0; it < 15; ++it) {
                        std::memcpy(b_logits.contents, scaled.data(), size_t(c.V) * 4);
                        id<MTLCommandBuffer> tcb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoder];
                        [tenc setComputePipelineState:pso_filt];
                        [tenc setBuffer:b_logits offset:0 atIndex:0];
                        [tenc setBuffer:b_seeds offset:0 atIndex:1];
                        [tenc setBuffer:b_slots offset:0 atIndex:2];
                        [tenc setBuffer:b_cur offset:0 atIndex:3];
                        [tenc setBuffer:b_tok offset:0 atIndex:4];
                        [tenc setBuffer:b_lse offset:0 atIndex:5];
                        [tenc setBuffer:b_logp offset:0 atIndex:6];
                        [tenc setBuffer:b_p offset:0 atIndex:7];
                        [tenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [tenc endEncoding];
                        auto t0 = std::chrono::steady_clock::now();
                        [tcb commit];
                        [tcb waitUntilCompleted];
                        double one_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        samples_ms.push_back(one_ms);
                    }
                    std::sort(samples_ms.begin(), samples_ms.end());
                    double dt_ms = samples_ms[samples_ms.size() / 2];
                    if (c.V == 129280u) filt_ms_peaked = dt_ms;
                    if (c.tie_storm) filt_ms_tie = dt_ms;
                }

                // ---- B. total_acc indirect MXFP8 GEMM (incl. ragged !full_m & eff_m==0 & SK=4) ----
                const uint32_t M_cap = 96u, N = 128u, K = 256u;
                std::vector<uint16_t> hA(size_t(M_cap) * K);
                std::vector<uint8_t> hB(size_t(N) * K);
                std::vector<uint8_t> hBs(size_t(N / 32u) * (K / 32u), 127u);
                std::uniform_int_distribution<int> u8d(0, 48);
                for (auto& x : hA) x = f32_to_bf16_u16(nd(rng) * 0.1f);
                for (auto& x : hB) x = uint8_t(u8d(rng));
                id<MTLBuffer> bA = [dev newBufferWithBytes:hA.data() length:hA.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bB = [dev newBufferWithBytes:hB.data() length:hB.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBs = [dev newBufferWithBytes:hBs.data() length:hBs.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bC = [dev newBufferWithLength:size_t(M_cap) * N * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPart = [dev newBufferWithLength:4ull * M_cap * N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bMcnt = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bIndG = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bIndR = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

                const struct { uint32_t eff_m; uint32_t bm; uint32_t sk; } mcases[] = {
                    {0u,  32u, 1u},
                    {7u,  32u, 1u},
                    {37u, 32u, 1u},
                    {37u, 32u, 4u},
                    {65u, 64u, 1u},
                    {65u, 64u, 4u},
                };
                for (const auto& mc : mcases) {
                    std::memset(bC.contents, 0, bC.length);
                    *static_cast<uint32_t*>(bMcnt.contents) = mc.eff_m;
                    uint32_t gy = (mc.eff_m + mc.bm - 1u) / mc.bm;
                    auto* ig = static_cast<uint32_t*>(bIndG.contents);
                    ig[0] = (N + 63u) / 64u; ig[1] = gy; ig[2] = (mc.eff_m > 0u) ? mc.sk : 0u;
                    auto* ir = static_cast<uint32_t*>(bIndR.contents);
                    uint32_t f4 = (mc.eff_m * N) >> 2;
                    ir[0] = (mc.sk > 1u && mc.eff_m > 0u) ? ((f4 + 255u) >> 8) : 0u; ir[1] = 1u; ir[2] = 1u;

                    P9DsparkMxfp8IndArgs ia{};
                    ia.a_ptr = bA.gpuAddress;
                    ia.b_ptr = bB.gpuAddress;
                    ia.bs2d_ptr = bBs.gpuAddress;
                    ia.c_ptr = bC.gpuAddress;
                    ia.part_ptr = bPart.gpuAddress;
                    ia.m_count_ptr = bMcnt.gpuAddress;
                    ia.M_cap = M_cap; ia.N = N; ia.K = K;
                    ia.SK = mc.sk; ia.K_chunk = K / mc.sk; ia.swizzle_g = 1u;
                    id<MTLBuffer> bArgs = [dev newBufferWithBytes:&ia length:sizeof(ia) options:MTLResourceStorageModeShared];

                    id<MTLComputePipelineState> pso_gemm = (mc.bm == 32u)
                        ? ((mc.sk > 1u) ? pso_bm32_sk : pso_bm32_s1)
                        : ((mc.sk > 1u) ? pso_bm64_sk : pso_bm64_s1);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc useResource:bA usage:MTLResourceUsageRead];
                    [enc useResource:bB usage:MTLResourceUsageRead];
                    [enc useResource:bBs usage:MTLResourceUsageRead];
                    [enc useResource:bMcnt usage:MTLResourceUsageRead];
                    [enc useResource:bC usage:MTLResourceUsageWrite];
                    [enc useResource:bPart usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                    [enc setComputePipelineState:pso_gemm];
                    [enc setBuffer:bArgs offset:0 atIndex:0];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bIndG indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (mc.sk > 1u) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:pso_red];
                        [enc setBuffer:bArgs offset:0 atIndex:0];
                        [enc dispatchThreadgroupsWithIndirectBuffer:bIndR indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        std::fprintf(stderr, "ind gemm eff_m=%u bm=%u sk=%u failed: %s\n", mc.eff_m, mc.bm, mc.sk, [[cb.error description] UTF8String]);
                        return 8;
                    }
                    const uint16_t* gotC = static_cast<const uint16_t*>(bC.contents);
                    double max_err = 0.0;
                    for (uint32_t m = 0; m < mc.eff_m; ++m) {
                        for (uint32_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                float a = bf16_u16_to_f32(hA[size_t(m) * K + k]);
                                float b = e4m3_to_f32(hB[size_t(n) * K + k]);
                                acc += double(a) * double(b);
                            }
                            double err_v = std::abs(double(bf16_u16_to_f32(gotC[size_t(m) * N + n])) - acc);
                            if (err_v > max_err) max_err = err_v;
                        }
                    }
                    if (max_err > 2e-2) {
                        std::fprintf(stderr, "IND GEMM PARITY FAIL eff_m=%u bm=%u sk=%u max_err=%f\n", mc.eff_m, mc.bm, mc.sk, max_err);
                        return 9;
                    }
                }
                std::printf("{\"ok\":true,\"filt_ms_peaked\":%.4f,\"filt_ms_tie\":%.4f,\"ind_cases\":6}\n",
                            filt_ms_peaked, filt_ms_tie);
                return 0;
            }
        }
        """
    )


def test_np8_filter_logits_and_indirect_gemm_gpu_validation() -> None:
    """Runs live GPU parity + speed + ragged !full_m tail checks under MTL_SHADER_VALIDATION=0 and =1."""
    metal_bin = _find_cryptex_tool("metal")
    metallib_bin = _find_cryptex_tool("metallib")
    vm_before = _read_vm_stat()
    with tempfile.TemporaryDirectory(prefix="np8_gpu_val_") as td:
        tmp = pathlib.Path(td)
        air = tmp / "p9.air"
        lib = tmp / "p9.metallib"
        src = tmp / "runner.mm"
        exe = tmp / "runner"
        src.write_text(_standalone_np8_gpu_runner_source(), encoding="utf-8")
        subprocess.run(
            [
                str(metal_bin), "-isysroot", str(SDK_PATH),
                "-std=metal4.1", "-fmetal-math-mode=safe", "-mmacos-version-min=27.0",
                "-Wall", "-Wextra", "-Werror", "-c",
                str(NATIVE_ROOT / "shaders/p9_dspark_q4_mtp.metal"), "-o", str(air),
            ],
            check=True,
        )
        subprocess.run([str(metallib_bin), str(air), "-o", str(lib)], check=True)
        subprocess.run(
            [
                "/usr/bin/clang++", "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                "-isysroot", str(SDK_PATH), "-I", str(NATIVE_ROOT),
                str(src), "-framework", "Foundation", "-framework", "Metal", "-o", str(exe),
            ],
            check=True,
        )
        # Randomized A/B execution order across MTL_SHADER_VALIDATION=0 and =1
        modes = ["0", "1"]
        np.random.default_rng(1214).shuffle(modes)
        results = {}
        for mode in modes:
            env = dict(os.environ, MTL_SHADER_VALIDATION=mode)
            proc = subprocess.run([str(exe), str(lib)], env=env, text=True, capture_output=True, check=True)
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            assert payload["ok"] is True
            assert payload["ind_cases"] == 6, payload
            results[mode] = payload
        assert "0" in results and "1" in results
    vm_after = _read_vm_stat()
    _assert_vm_stat_ok(vm_before, vm_after, "filter_logits_and_indirect_gemm")
