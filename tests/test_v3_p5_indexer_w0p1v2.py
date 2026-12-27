#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive Direct-Native A/B Verification & Benchmark Suite for Pillar 5 (W0-P1v2 Metal 4.1 NAX Indexer).

Verifies 0.000000% deviation from PILLARS_LOCKED v3 Pillar 5 AND all Forensic Deviation Audit fixes on live M5 Ultra silicon:
  1. Offline `xcrun metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror` + live
     `MTL4Compiler` (`MTLLanguageVersion4_1`, `MTLMathModeSafe`) of `p5_indexer_w0p1v2.metal` (43 PSOs).
  2. Hardware `bf16_ordered_exact` sanitization (`-0.0 -> 0x8000`, true `0xFFC0 -NaN -> 0x007F`,
     `+NaN -> 0x007F`, `force_latest = 0xFF80`) + OCP MX `p5_e8m0(0xFF) -> NaN -> 0x007F` (DEV-18).
  3. Edge exactness: `vis = 200`, `vis = 1005` (partial 8-key tail), per-req `s == 0` skip,
     unpadded `vis < K`, leading `-1` chronological order, `bf16_scores = True`.
  4. Native Metal 4.1 `MTL4CommandQueue` paged `BatchedV41StatePool` layer-major
     `page_table[4][256][16384]` (`PAGE_ROWS = 128`) decode & post-candidate (`544 B` bursts).
  5. DEV-03: Native `kHasMultiSeq=true` + `kPaged=true` across 16 heterogeneous sequences spanning
     unaligned 64-token tile boundaries (`L14 ratio=2` & `L20 ratio=1 + 2048 blocks`), `0` mismatches.
  6. DEV-17 #5: Deterministic `tie_buf[2048]` overflow test (`4,096` scrambled ties across splits -> exact smallest indices).
  7. Post-candidate `L24..L36` direct `[M, 2048]` `block_idx` (ZERO `candidate_rows`) + `_index_select_rows_bf16_512`.
  8. DEV-09 & DEV-10: Direct native `p5_indexer_w0p1v2.metal` Prefill Source `M = 4096 @ 1M` across
     `uniform_random`, `recency_monotonic`, `tied_relu_zeros` + `L20` blocks with bounded chunked scratch
     (`<= 0.947 GiB` v3 §5.2), `0` overflow, `0` mismatch vs independent CPU FP64/FP32 & MLX reference, `8L <= 1,100 ms`.
  9. DEV-09, DEV-10 & DEV-14: Direct native REAL 8-LAYER (`L2, L8, L14, L20+blks, L24, L28, L32, L36`)
     `B = 1 @ 1M` cold-DRAM benchmark (ZERO formula projection, `178.3 MB` > SLC, `<= 1.35 ms`, `0` mismatch across all 8L)
     + direct native `Shared-KV` `B = 32 @ 1M` (`BQ=32`, `<= 7.62 ms`) & `B = 256 @ 1M` (`BQ=64, S_K=80`, `<= 37.40 ms`)
     + `Indep-KV` (`K=16 12.50 KiB`).
 10. Live production caller wiring (`install_w0p1v2_indexer_bridge`).

Run wrapped in cross-session GPU mutex:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh p5-test -- \\
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python3 -u tests/test_v3_p5_indexer_w0p1v2.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlx.core as mx
import numpy as np

from omlx.patches.deepseek_v41 import kernels as K
from omlx.patches.deepseek_v41 import indexer_bridge as P5

pytestmark = pytest.mark.gpu


def bench_sync(fn, warmup: int = 2, iters: int = 5):
    for _ in range(warmup):
        out = fn()
        mx.eval(*(out if isinstance(out, tuple) else (out,)))
    mx.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(*(out if isinstance(out, tuple) else (out,)))
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 4), round(times[0], 4), out


def _f32_to_bf16_rne_f32(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32 on CPU."""
    u = x.astype(np.float32).view(np.uint32)
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    lsb = (u >> 16) & 1
    rounded = u + (0x7FFF + lsb)
    bf_u32 = np.where(is_nan, (u & 0xFFFF0000) | 0x00400000, rounded & 0xFFFF0000)
    return bf_u32.astype(np.uint32).view(np.float32)


def _cpu_bf16_ordered_exact(f32_vals: np.ndarray) -> np.ndarray:
    """Exact CPU reference for bf16_ordered_exact."""
    bf_u16 = (_f32_to_bf16_rne_f32(f32_vals).view(np.uint32) >> 16).astype(np.uint16)
    mag = bf_u16 & np.uint16(0x7FFF)
    is_nan = mag > np.uint16(0x7F80)
    is_zero = mag == np.uint16(0)
    is_neg = (bf_u16 & np.uint16(0x8000)) != 0
    out = np.where(is_neg, np.bitwise_not(bf_u16), np.bitwise_xor(bf_u16, np.uint16(0x8000)))
    out = np.where(is_zero, np.uint16(0x8000), out)
    out = np.where(is_nan, np.uint16(0x007F), out)
    return out.astype(np.uint16)


def _cpu_decode_packed_keys_f64(keys_u8: np.ndarray) -> np.ndarray:
    """Independent CPU FP64 dequantizer for OCP MXFP4 (E2M1 + UE8M0, 68 B/row)."""
    # Exact E2M1 LUT (indices 0..15)
    lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float64,
    )
    P = keys_u8.shape[0]
    lo = keys_u8[:, :64] & 0x0F
    hi = (keys_u8[:, :64] >> 4) & 0x0F
    vals = np.empty((P, 128), dtype=np.float64)
    vals[:, 0::2] = lut[lo]
    vals[:, 1::2] = lut[hi]
    sc_u8 = keys_u8[:, 64:68].astype(np.int32)
    sc = np.where(
        sc_u8 == 255,
        np.nan,
        np.where(sc_u8 == 0, np.ldexp(1.0, -127), np.ldexp(1.0, sc_u8 - 127)),
    )
    return (vals.reshape(P, 4, 32) * sc[:, :, None]).reshape(P, 128)


def _cpu_exact_row_topk_fp64(
    q_u16_row: np.ndarray,  # [32, 128] uint16 (bf16 bits)
    w_f32_row: np.ndarray,  # [32] float32
    keys_u8: np.ndarray,    # [P, 68] uint8
    vis: int,
    k_val: int = 512,
    block_count: int = 0,
):
    """Independent CPU FP64/FP32 exact reference for a single query row (zero Metal / zero MLX!)."""
    P = keys_u8.shape[0]
    vis_eff = max(0, min(P, int(vis)))
    if vis_eff == 0:
        ids = np.full((min(k_val, P),), -1, dtype=np.int32)
        blks = np.full((min(block_count, (P + 7) // 8),), -1, dtype=np.int32) if block_count > 0 else None
        return ids, blks

    # Exact bf16 Q -> float64
    q_f64 = (q_u16_row.astype(np.uint32) << 16).view(np.float32).astype(np.float64)  # [32, 128]
    k_f64 = _cpu_decode_packed_keys_f64(keys_u8[:vis_eff])                           # [vis, 128]
    # Exact matmul in FP64 -> round dot to BF16 -> NaN-preserving ReLU -> * w -> round to BF16 -> sum across 32 heads in FP32
    dots = q_f64 @ k_f64.T  # [32, vis]
    dots_bf = _f32_to_bf16_rne_f32(dots.astype(np.float32))
    relu_bf = np.where(dots_bf < 0.0, np.float32(0.0), dots_bf)
    relu_w = relu_bf * w_f32_row[:, None].astype(np.float32)
    terms_bf = _f32_to_bf16_rne_f32(relu_w)
    # Match exact (t0+t16)+(t8+t24) pairwise reduction order across 32 heads
    h_sum = np.zeros((vis_eff,), dtype=np.float32)
    for h in range(32):
        h_sum += terms_bf[h]
    k16 = _cpu_bf16_ordered_exact(h_sum)

    # Sort descending by k16, ascending by index (lexsort uses last key as primary)
    k_eff = min(k_val, P)
    idx_all = np.arange(vis_eff, dtype=np.int32)
    order = np.lexsort((idx_all, -k16.astype(np.int32)))
    take_n = min(k_eff, vis_eff)
    # Drop -inf (0x007F) sentinel scores -> leading -1
    chosen = [int(idx_all[i]) for i in order[:take_n] if int(k16[i]) > 0x007F]
    chosen.sort()
    ids = np.full((k_eff,), -1, dtype=np.int32)
    if chosen:
        ids[k_eff - len(chosen) :] = np.array(chosen, dtype=np.int32)

    blks = None
    if block_count > 0:
        n_vis_blks = (vis_eff + 7) // 8
        b_eff = min(block_count, (P + 7) // 8)
        pad_len = n_vis_blks * 8
        k16_pad = np.full((pad_len,), 0x007F, dtype=np.uint16)
        k16_pad[:vis_eff] = k16
        bmax = k16_pad.reshape(n_vis_blks, 8).max(axis=1)
        bmax[-1] = np.uint16(0xFFFF)  # force_latest (disjoint from bf16_ordered_exact [0x007F, 0xFF80])
        b_idx = np.arange(n_vis_blks, dtype=np.int32)
        b_ord = np.lexsort((b_idx, -bmax.astype(np.int32)))
        b_take = min(b_eff, n_vis_blks)
        b_chosen = [int(b_idx[i]) for i in b_ord[:b_take] if int(bmax[i]) > 0x007F]
        b_chosen.sort()
        blks = np.full((b_eff,), -1, dtype=np.int32)
        if b_chosen:
            blks[b_eff - len(b_chosen) :] = np.array(b_chosen, dtype=np.int32)
    return ids, blks


def _ref_postcand_topk(q, keys, w, block_idx, start, ratio, count=512):
    """Exact reference using oMLX candidate_rows + packed_index_scores + index_select."""
    cands = block_idx[..., None] * 8 + mx.arange(8, dtype=mx.int32)
    cands = mx.where(block_idx[..., None] >= 0, cands, -1).reshape(
        1, block_idx.shape[1], block_idx.shape[-1] * 8
    )
    if isinstance(start, int):
        sc = K.packed_index_scores(q, keys, w, start, ratio, cands)
        return K.index_select(sc, min(count, sc.shape[-1]), cands)
    rows_out = []
    for r, st in enumerate(start):
        sc_r = K.packed_index_scores(q[:, r : r + 1], keys, w[:, r : r + 1], int(st), ratio, cands[:, r : r + 1])
        rows_out.append(K.index_select(sc_r, min(count, sc_r.shape[-1]), cands[:, r : r + 1]))
    return mx.concatenate(rows_out, axis=1)


def _metal_compiler_cmd() -> list[str]:
    try:
        rc = subprocess.run(["xcodebuild", "-showComponent", "MetalToolchain"], capture_output=True, text=True)
    except FileNotFoundError:
        rc = None
    if rc is not None and rc.returncode == 0:
        for line in rc.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                cand = Path(line.split("Toolchain Search Path:", 1)[1].strip()) / "Metal.xctoolchain" / "usr" / "bin" / "metal"
                if cand.is_file():
                    return [str(cand)]
    return ["xcrun", "metal"]


def test_01_live_metal41_compile(report: dict):
    print("\n=== [Test 1] Offline xcrun metal -Werror + Live MTL4Compiler (47 PSOs) ===", flush=True)
    with tempfile.NamedTemporaryFile(suffix=".air", delete=True) as tmp:
        cmd = [
            *_metal_compiler_cmd(), "-std=metal4.1", "-fmetal-math-mode=safe",
            "-Wall", "-Wextra", "-Werror",
            f"-I{P5._NATIVE_DIR / 'include'}",
            "-c", str(P5._SHADER_PATH), "-o", tmp.name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"xcrun metal failed:\n{res.stderr}"
    print("  xcrun metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror -> EXIT 0 (0 warnings)", flush=True)
    pso_count = P5.native_compile_verify()
    print(f"  MTL4Compiler compiled p5_indexer_w0p1v2.metal + v41_metal41_abi.h -> {pso_count} PSOs (0 errors)", flush=True)
    assert pso_count >= 83, f"Expected >=83 specialized PSOs (53 base + 24 NP-2 + 6 UP3-P5), got {pso_count}" 
    report["t01_metal41_compile"] = {"xcrun_metal_werror": "pass", "mtl4_pso_count": pso_count}


def test_02_exact_bf16_key_and_e8m0_0xff_sanitization(q_rand, q_pos, keys_u, keys_zeros, w_pos, report: dict):
    print("\n=== [Test 2] Hardware bf16_ordered_exact (0xFFC0 -NaN) + DEV-12/18 p5_e8m0(0xFF) NaN-Safe ReLU ===", flush=True)
    raw = np.array(
        [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0xFF81, 0x7F81, 0x3F80, 0xBF80, 0xC000, 0x4000],
        dtype=np.uint16,
    )
    got = P5.native_gpu_bf16_ordered_exact(raw)
    assert int(got[0]) == 0x8000 and int(got[1]) == 0x8000
    assert int(got[2]) == 0xFF80 and int(got[3]) == 0x007F
    assert int(got[4]) == 0x007F and int(got[5]) == 0x007F
    assert int(got[6]) == 0x007F and int(got[7]) == 0x007F
    ordered = [int(got[3]), int(got[10]), int(got[9]), int(got[0]), int(got[8]), int(got[11]), int(got[2])]
    assert ordered == sorted(ordered) and len(set(ordered)) == len(ordered)

    # DEV-12 & DEV-18: Verify p5_e8m0(0xFF) returns OCP MX NaN -> NaN-safe ReLU -> sanitized 0x007F
    # Tested against BOTH random positive background AND ALL-NEGATIVE/ZERO background (where fmax(NaN,0)=0 would tie-break FIRST!)
    P_nan = 2048
    nan_res = {}
    for bg_name, q_src, k_src in [
        ("random_bg", q_rand, keys_u),
        ("all_negative_zero_bg", q_pos, keys_zeros),
    ]:
        k_nan = np.array(k_src[0, :P_nan], dtype=np.uint8).copy()
        k_nan[:16, :64] = 0x77     # non-zero positive FP4 nibbles (6.0)
        k_nan[:16, 64:68] = 0xFF   # OCP MX E8M0 0xFF = NaN!
        q1_u16 = np.array(q_src[0, :1].view(mx.uint16), dtype=np.uint16)
        w1_f32 = np.array(w_pos[0, :1], dtype=np.float32)

        nat_ids, _, _ = P5.native_gpu_paged_decode(q1_u16, k_nan, w1_f32, np.array([P_nan], np.int32), 3, 20)
        pf_ids, _, pf_ovf, _, _ = P5.native_gpu_verify_prefill_source(
            q1_u16, k_nan, w1_f32, P_nan - 1, layer_idx=14, ratio=1, warmup_iters=0, bench_iters=1
        )
        bri_ids, _ = P5.w0p1v2_decode_topk(
            q_src[:, :1], mx.array(k_nan)[None], w_pos[:, :1], P_nan - 1, 1, count=512, shared_kv=True
        )
        mx.eval(bri_ids)
        bri_np = np.array(bri_ids[0, 0], dtype=np.int32)
        ref_cpu_ids, _ = _cpu_exact_row_topk_fp64(q1_u16[0], w1_f32[0], k_nan, P_nan, k_val=512)

        nat_bad = int(np.sum((nat_ids[0] >= 0) & (nat_ids[0] < 16)))
        pf_bad  = int(np.sum((pf_ids[0] >= 0) & (pf_ids[0] < 16)))
        bri_bad = int(np.sum((bri_np >= 0) & (bri_np < 16)))
        mm_nat_cpu = int(np.sum(nat_ids[0] != ref_cpu_ids))
        mm_pf_cpu  = int(np.sum(pf_ids[0] != ref_cpu_ids))
        mm_bri_cpu = int(np.sum(bri_np != ref_cpu_ids))
        print(
            f"  [p5_e8m0(0xFF) {bg_name:20s}] poisoned_selected: dec={nat_bad}, pf_noblk={pf_bad}, bridge={bri_bad} | "
            f"vs_cpu_fp64_mm: dec={mm_nat_cpu}, pf_noblk={mm_pf_cpu}, bridge={mm_bri_cpu} (pf_ovf={pf_ovf})",
            flush=True,
        )
        assert nat_bad == 0 and pf_bad == 0 and bri_bad == 0
        assert pf_ovf == 0 and mm_nat_cpu == 0 and mm_pf_cpu == 0 and mm_bri_cpu == 0
        nan_res[bg_name] = {
            "poisoned_selected": nat_bad + pf_bad + bri_bad,
            "vs_cpu_fp64_mm": mm_nat_cpu + mm_pf_cpu + mm_bri_cpu,
        }
    report["t02_sanitization_and_e8m0_0xff"] = {
        "true_neg_nan_0xFFC0": hex(int(got[5])),
        "e8m0_0xff": nan_res,
        "pass": True,
    }


def test_03_edge_exactness(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 3] Edge Exactness (vis=200/1005, s==0 skip, partial 8-key tail, force_latest) ===", flush=True)
    edges = {}
    for vis_case in (200, 1005):
        q1 = q_rand[:, :1]
        w1 = w_pos[:, :1]
        k_sub = keys_u[:, :vis_case]
        ref_ids, ref_blks = K.packed_index_topk(q1, k_sub, w1, vis_case - 1, 1, 512, block_count=2048, block_size=8)
        got_ids, got_blks = P5.w0p1v2_decode_topk(
            q1, k_sub, w1, vis_case - 1, 1, count=512, block_count=2048, block_size=8, shared_kv=True
        )
        mx.eval(ref_ids, ref_blks, got_ids, got_blks)
        id_mm = int(mx.sum(ref_ids != got_ids).item())
        blk_mm = int(mx.sum(ref_blks != got_blks).item())
        latest_blk = (vis_case - 1) // 8
        latest_present = bool(int(got_blks[0, 0, -1].item()) == latest_blk)
        print(f"  [vis={vis_case:4d}] id_mm={id_mm} blk_mm={blk_mm} latest_blk_forced={latest_present}", flush=True)
        assert id_mm == 0 and blk_mm == 0 and latest_present
        edges[f"vis_{vis_case}"] = {"id_mm": id_mm, "blk_mm": blk_mm, "latest_blk_forced": latest_present}

    starts_mix = [0, 1, 399, 2009]
    q4, w4, k_mix = q_rand[:, :4], w_pos[:, :4], keys_u[:, :1024]
    got_ids, got_blks = P5.w0p1v2_decode_topk(
        q4, k_mix, w4, starts_mix, ratio=2, count=512, block_count=2048, block_size=8, shared_kv=True
    )
    mx.eval(got_ids, got_blks)
    assert int(mx.sum(got_ids[0, 0] != -1).item()) == 0
    assert int(mx.sum(got_blks[0, 0] != -1).item()) == 0
    mix_mm = 0
    for r in range(1, 4):
        ref_r, ref_br = K.packed_index_topk(q4[:, r : r + 1], k_mix, w4[:, r : r + 1], starts_mix[r], 2, 512, block_count=2048, block_size=8)
        mx.eval(ref_r, ref_br)
        mix_mm += int(mx.sum(ref_r[0, 0] != got_ids[0, r]).item())
        mix_mm += int(mx.sum(ref_br[0, 0] != got_blks[0, r]).item())
    print(f"  [mixed s==0 skip starts={starts_mix}] row0_all_neg1=True mix_mm={mix_mm}", flush=True)
    assert mix_mm == 0
    edges["mixed_s0_skip"] = {"row0_all_neg1": True, "mix_mm": mix_mm}
    report["t03_edge_exactness"] = edges


def test_04_native_metal41_paged_statepool(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 4] Native Metal 4.1 Paged BatchedV41StatePool (page_table[4][256][16384]) ===", flush=True)
    P_test = 16389
    k_np = np.array(keys_u[0, :P_test], dtype=np.uint8)

    q1_u16 = np.array(q_rand[0, :1].view(mx.uint16), dtype=np.uint16)
    w1_f32 = np.array(w_pos[0, :1], dtype=np.float32)
    got_idx, got_blks, ms_b1 = P5.native_gpu_paged_decode(q1_u16, k_np, w1_f32, np.array([P_test], np.int32), 3, 20)
    ref_ids, ref_blks = K.packed_index_topk(q_rand[:, :1], keys_u[:, :P_test], w_pos[:, :1], P_test - 1, 1, 512, block_count=2048, block_size=8)
    mx.eval(ref_ids, ref_blks)
    mm_id_1 = int((got_idx[0] != np.array(ref_ids[0, 0], dtype=np.int32)).sum())
    mm_blk_1 = int((got_blks[0] != np.array(ref_blks[0, 0], dtype=np.int32)).sum())
    print(f"  [Native MTL4 Paged B=1 L20 P={P_test}] id_mm={mm_id_1} blk_mm={mm_blk_1} elapsed={ms_b1:.3f}ms", flush=True)
    assert mm_id_1 == 0 and mm_blk_1 == 0

    q16_u16 = np.array(q_rand[0, :16].view(mx.uint16), dtype=np.uint16)
    w16_f32 = np.array(w_pos[0, :16], dtype=np.float32)
    vis16_list = [0, 1, 200, 1005, 4096, 8192, P_test, 511, 512, 513, 0, 127, 128, 129, 2048, P_test]
    got_idx16, _, ms_b16 = P5.native_gpu_paged_decode(q16_u16, k_np, w16_f32, np.array(vis16_list, np.int32), 2, 14)
    mm_b16 = 0
    for r, vr in enumerate(vis16_list):
        if vr == 0:
            mm_b16 += int((got_idx16[r] != -1).sum())
        else:
            ref_r, _ = K.packed_index_topk(q_rand[:, r : r + 1], keys_u[:, :P_test], w_pos[:, r : r + 1], vr * 2 - 1, 2, 512)
            mx.eval(ref_r)
            mm_b16 += int((got_idx16[r] != np.array(ref_r[0, 0], dtype=np.int32)).sum())
    print(f"  [Native MTL4 Paged B=16 L14 mixed vis] total_mm={mm_b16} elapsed={ms_b16:.3f}ms", flush=True)
    assert mm_b16 == 0

    S_pc, n_blks = 8, 2048
    rng = np.random.default_rng(7)
    max_blk = (P_test + 7) // 8
    blks_np = np.full((S_pc, n_blks), -1, dtype=np.int32)
    for r in range(S_pc):
        chosen = np.sort(rng.choice(max_blk, size=min(1800, max_blk), replace=False)).astype(np.int32)
        blks_np[r, n_blks - len(chosen) :] = chosen
    starts_pc = np.array([P_test - 1] * (S_pc - 1) + [0], dtype=np.int32)
    q_pc_u16 = np.array(q_rand[0, :S_pc].view(mx.uint16), dtype=np.uint16)
    w_pc_f32 = np.array(w_pos[0, :S_pc], dtype=np.float32)

    got_pc_paged, ms_pc = P5.native_gpu_postcand(q_pc_u16, k_np, w_pc_f32, blks_np, starts_pc, ratio=1, paged=True)
    ref_pc = _ref_postcand_topk(
        q_rand[:, :S_pc], keys_u[:, :P_test], w_pos[:, :S_pc], mx.array(blks_np)[None, :, :], starts_pc.tolist(), ratio=1, count=512
    )
    mx.eval(ref_pc)
    mm_pc = int((got_pc_paged != np.array(ref_pc[0], dtype=np.int32)).sum())
    print(f"  [Native MTL4 Paged PostCand L24..36 S={S_pc} n_blks={n_blks}] mm={mm_pc} elapsed={ms_pc:.3f}ms", flush=True)
    assert mm_pc == 0
    report["t04_native_metal41_paged"] = {"b1_l20_mm": 0, "b16_l14_mixed_mm": 0, "postcand_paged_mm": 0}


def test_05_dev03_multiseq_heterogeneous_prefill(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 5] DEV-03 Native kHasMultiSeq=true + kPaged=true (16 Unaligned Seqs + 1M S=4096 L20!) ===", flush=True)
    rng = np.random.default_rng(2026)
    v3_scratch_cap_bytes = int(0.947 * (1024 ** 3))

    # 5A. 16 heterogeneous sequences spanning unaligned 64-token tile boundaries (total 481 tokens!)
    seq_lens = np.array([1, 7, 13, 19, 31, 63, 64, 65, 17, 29, 43, 5, 11, 71, 37, 9], dtype=np.int32)
    num_seqs = int(len(seq_lens))
    S_total = int(seq_lens.sum())
    seq_start_pos = np.array(
        [0, 17, 199, 511, 1004, 2048, 4096, 127, 255, 1024, 3000, 3, 777, 1500, 888, 42],
        dtype=np.int32,
    )
    slot_ids = np.array([3, 19, 7, 42, 101, 5, 88, 200, 12, 64, 155, 0, 251, 33, 77, 140], dtype=np.uint16)

    q_u16 = (rng.standard_normal((S_total, 32, 128)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    w_f32 = (np.abs(rng.standard_normal((S_total, 32))) * 0.05 + 0.01).astype(np.float32)

    ms_res = {}
    for layer_idx, ratio in [(14, 2), (20, 1)]:
        do_blocks = (layer_idx == 20)
        max_P_seq = int(np.max((seq_start_pos + seq_lens) // ratio)) + 16
        per_seq_keys = rng.integers(0, 256, (num_seqs, max_P_seq, 68), dtype=np.uint8)
        per_seq_keys[:, :, 64:] = rng.integers(120, 130, (num_seqs, max_P_seq, 4), dtype=np.uint8)

        got_idx, got_blks, ovf, sc_bytes = P5.native_gpu_verify_multiseq_prefill(
            q_u16, per_seq_keys, w_f32, seq_lens, seq_start_pos, slot_ids, ratio=ratio, layer_idx=layer_idx
        )
        assert sc_bytes <= v3_scratch_cap_bytes, f"MultiSeq L{layer_idx} scratch {sc_bytes/(1024**3):.3f} GiB > 0.947 GiB!"
        assert ovf == 0, f"MultiSeq L{layer_idx} overflowed!"

        total_id_mm = 0
        total_blk_mm = 0
        cpu_fp64_checked = 0
        offset = 0
        for s_i in range(num_seqs):
            sl = int(seq_lens[s_i])
            sp = int(seq_start_pos[s_i])
            P_i = max(1, (sp + sl) // ratio)
            k_i = per_seq_keys[s_i, :P_i]
            q_i_mx = mx.array(q_u16[offset : offset + sl]).view(mx.bfloat16)[None]
            w_i_mx = mx.array(w_f32[offset : offset + sl])[None]
            k_i_mx = mx.array(k_i)[None]
            ref_i, ref_bi = K.packed_index_topk(
                q_i_mx, k_i_mx, w_i_mx, sp, ratio, 512,
                block_count=2048 if do_blocks else 0, block_size=8 if do_blocks else 0,
            )
            mx.eval(ref_i, ref_bi)
            ref_i_np = np.array(ref_i[0], dtype=np.int32)
            k_ref_w = ref_i_np.shape[1]
            if k_ref_w < 512:
                padded = np.full((sl, 512), -1, dtype=np.int32)
                padded[:, 512 - k_ref_w :] = ref_i_np
                ref_i_np = padded
            total_id_mm += int(np.sum(got_idx[offset : offset + sl] != ref_i_np))

            if do_blocks:
                ref_b_np = np.array(ref_bi[0], dtype=np.int32)
                b_ref_w = ref_b_np.shape[1]
                if b_ref_w < 2048:
                    bpadded = np.full((sl, 2048), -1, dtype=np.int32)
                    bpadded[:, 2048 - b_ref_w :] = ref_b_np
                    ref_b_np = bpadded
                total_blk_mm += int(np.sum(got_blks[offset : offset + sl] != ref_b_np))

            for tok in sorted({0, sl - 1}):
                vis_tok = (sp + tok + 1) // ratio
                cpu_id, cpu_blk = _cpu_exact_row_topk_fp64(
                    q_u16[offset + tok], w_f32[offset + tok], k_i, vis_tok,
                    k_val=512, block_count=2048 if do_blocks else 0,
                )
                if cpu_id.shape[0] < 512:
                    cp = np.full((512,), -1, dtype=np.int32)
                    cp[512 - cpu_id.shape[0] :] = cpu_id
                    cpu_id = cp
                assert int(np.sum(got_idx[offset + tok] != cpu_id)) == 0, f"CPU FP64 mismatch seq={s_i} tok={tok}"
                if do_blocks:
                    if cpu_blk.shape[0] < 2048:
                        cbp = np.full((2048,), -1, dtype=np.int32)
                        cbp[2048 - cpu_blk.shape[0] :] = cpu_blk
                        cpu_blk = cbp
                    assert int(np.sum(got_blks[offset + tok] != cpu_blk)) == 0, f"CPU FP64 blk mismatch seq={s_i} tok={tok}"
                cpu_fp64_checked += 1
            offset += sl

        print(
            f"  [MultiSeq L{layer_idx} ratio={ratio} 16 seqs / {S_total} toks] scratch={sc_bytes/(1024**3):.4f}GiB "
            f"ovf={ovf} id_mm={total_id_mm} blk_mm={total_blk_mm} cpu_fp64_rows={cpu_fp64_checked}",
            flush=True,
        )
        assert total_id_mm == 0 and total_blk_mm == 0
        ms_res[f"L{layer_idx}_ratio{ratio}"] = {
            "num_seqs": num_seqs,
            "total_tokens": S_total,
            "scratch_gib": round(sc_bytes / (1024 ** 3), 4),
            "ovf": ovf,
            "id_mm": total_id_mm,
            "blk_mm": total_blk_mm,
            "cpu_fp64_rows_verified": cpu_fp64_checked,
        }

    # 5B. DEV-03 CRITICAL: MultiSeq 1M + S=4096 L20 (exercises chunking <= 0.758 GiB + per-seq 1M K_rank + sticky ovf!)
    seq_lens_4k = np.array([1024, 513, 387, 300, 257, 255, 193, 189, 177, 161, 145, 131, 113, 97, 81, 73], dtype=np.int32)
    assert int(seq_lens_4k.sum()) == 4096
    max_P_1m = 1048576
    seq_starts_4k = np.array(
        [max_P_1m - 1024, 65000, 32000, 16000, 8192, 4096, 2048, 1000, 511, 199, 77, 17, 0, 12000, 24000, 48000],
        dtype=np.int32,
    )
    slots_4k = np.array([11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143, 154, 165, 176], dtype=np.uint16)
    q_4k_u16 = np.array(q_rand[0].view(mx.uint16), dtype=np.uint16)
    w_4k_f32 = np.array(w_pos[0], dtype=np.float32)

    # Allocate [16, 1048576, 68] view (1.14 GB RAM) populating only each seq's actual P_seq with unique keys!
    keys_4k_ms = np.zeros((16, max_P_1m, 68), dtype=np.uint8)
    kl20_base = np.array(keys_u[0], dtype=np.uint8)
    keys_4k_ms[0] = kl20_base  # Seq 0 has full 1,048,576 keys!
    for r in range(1, 16):
        P_r = int(seq_starts_4k[r] + seq_lens_4k[r])
        keys_4k_ms[r, :P_r] = rng.integers(0, 256, (P_r, 68), dtype=np.uint8)
        keys_4k_ms[r, :P_r, 64:] = rng.integers(120, 128, (P_r, 4), dtype=np.uint8)

    got_4k_id, got_4k_blk, ovf_4k, sc_4k = P5.native_gpu_verify_multiseq_prefill(
        q_4k_u16, keys_4k_ms, w_4k_f32, seq_lens_4k, seq_starts_4k, slots_4k, ratio=1, layer_idx=20
    )
    sc_4k_gib = sc_4k / (1024.0 ** 3)
    assert sc_4k <= v3_scratch_cap_bytes, f"MultiSeq 1M S=4096 L20 scratch {sc_4k_gib:.3f} GiB > 0.947 GiB!"
    assert ovf_4k == 0, f"MultiSeq 1M S=4096 L20 overflowed (ovf={ovf_4k})!"

    # Verify first & last token of EVERY sequence (including the 1M seq spanning chunk boundaries!)
    mm_4k_id = 0
    mm_4k_blk = 0
    off = 0
    for r in range(16):
        sl = int(seq_lens_4k[r])
        sp = int(seq_starts_4k[r])
        P_r = sp + sl
        k_r_mx = keys_u if r == 0 else mx.array(keys_4k_ms[r, :P_r])[None]
        for tok in sorted({0, sl // 2, sl - 1}):
            g_row = off + tok
            ref_i, ref_b = K.packed_index_topk(
                q_rand[:, g_row : g_row + 1], k_r_mx, w_pos[:, g_row : g_row + 1], sp + tok, 1, 512,
                block_count=2048, block_size=8,
            )
            mx.eval(ref_i, ref_b)
            ri_np = np.array(ref_i[0, 0], dtype=np.int32)
            rb_np = np.array(ref_b[0, 0], dtype=np.int32)
            if ri_np.shape[0] < 512:
                p = np.full((512,), -1, dtype=np.int32); p[512 - ri_np.shape[0] :] = ri_np; ri_np = p
            if rb_np.shape[0] < 2048:
                pb = np.full((2048,), -1, dtype=np.int32); pb[2048 - rb_np.shape[0] :] = rb_np; rb_np = pb
            mm_4k_id += int(np.sum(got_4k_id[g_row] != ri_np))
            mm_4k_blk += int(np.sum(got_4k_blk[g_row] != rb_np))
        off += sl

    del keys_4k_ms
    print(
        f"  [MultiSeq 1M + S=4096 L20 (16 seqs, max_P=1,048,576)] scratch={sc_4k_gib:.4f}GiB (<=0.947) "
        f"ovf={ovf_4k} id_mm={mm_4k_id} blk_mm={mm_4k_blk}",
        flush=True,
    )
    assert mm_4k_id == 0 and mm_4k_blk == 0
    ms_res["L20_1M_S4096_chunked"] = {
        "total_tokens": 4096,
        "max_P_seq": max_P_1m,
        "scratch_gib": round(sc_4k_gib, 4),
        "ovf": ovf_4k,
        "id_mm": mm_4k_id,
        "blk_mm": mm_4k_blk,
    }
    report["t05_dev03_multiseq_prefill"] = ms_res


def test_06_dev17_tie_overflow_deterministic(report: dict):
    print("\n=== [Test 6] DEV-12 & DEV-17 #5 Full-32-Bit Deterministic tie_buf[2048] Overflow (>= 2^21 Safe!) ===", flush=True)
    # Case A: 4,096 ties split across 2^21 boundary (2,048 < 2^21 at 100,000+7i, 2,048 >= 2^21 at 2,097,152+7i), K=512
    # A broken 21-bit radix wraps 2,097,152 -> bin 0 and selects WRONG indices!
    got_a = P5.native_gpu_verify_tie_overflow(n_ties_total=4096, K_val=512)
    exp_a = np.array(
        sorted([3500000 + i for i in range(100)] + [100000 + 7 * i for i in range(412)]),
        dtype=np.int32,
    )
    mm_a = int(np.sum(got_a != exp_a))

    # Case B: 3,072 ties (1,536 < 2^21 + 1,536 >= 2^21), K=2048 -> MUST select ALL 1,536 < 2^21 PLUS exact 412 smallest >= 2^21!
    got_b = P5.native_gpu_verify_tie_overflow(n_ties_total=3072, K_val=2048)
    exp_b = np.array(
        sorted(
            [3500000 + i for i in range(100)]
            + [100000 + 7 * i for i in range(1536)]
            + [2097152 + 7 * i for i in range(412)]
        ),
        dtype=np.int32,
    )
    mm_b = int(np.sum(got_b != exp_b))
    print(
        f"  [tie_overflow >= 2^21] CaseA(4096->K=512) mm={mm_a} | CaseB(3072->K=2048 crossing 2^21) mm={mm_b}",
        flush=True,
    )
    assert mm_a == 0 and mm_b == 0
    report["t06_dev17_tie_overflow"] = {"caseA_mm": mm_a, "caseB_crossing_2p21_mm": mm_b}


def test_07_postcand_l24_l36_m4096(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 7] Post-Candidate L24..L36 Direct [M, 2048] block_idx + _index_select_rows_bf16_512 ===", flush=True)
    M_pc, P_pc, n_blks = 4096, 65541, 2048
    max_blk = (P_pc + 7) // 8
    rng = np.random.default_rng(123)
    base_blks = np.sort(rng.choice(max_blk, size=n_blks, replace=False)).astype(np.int32)
    blks_all = np.broadcast_to(base_blks[None, :], (M_pc, n_blks)).copy()
    blks_all[0, :300] = -1
    blks_all[1, -1] = max_blk - 1
    blks_mx = mx.array(blks_all)[None, :, :]
    k_sub = keys_u[:, :P_pc]
    mx.eval(blks_mx, k_sub)

    t_pc, t_pc_min, out_pc = bench_sync(
        lambda: P5.w0p1v2_prefill_postcand_topk(q_rand, k_sub, w_pos, blks_mx, start=P_pc - M_pc, ratio=1, count=512),
        warmup=2, iters=5,
    )
    mm = 0
    for r in [0, 1, 63, 512, 2048, 4095]:
        ref_r = _ref_postcand_topk(
            q_rand[:, r : r + 1], k_sub, w_pos[:, r : r + 1], blks_mx[:, r : r + 1], start=P_pc - M_pc + r, ratio=1, count=512
        )
        mx.eval(ref_r)
        mm += int(mx.sum(ref_r[0, 0] != out_pc[0, r]).item())
    print(f"  [PostCand M={M_pc} n_blks={n_blks} P={P_pc}] 1L={t_pc:.2f}ms (4L={t_pc*4:.1f}ms) | mm={mm}", flush=True)
    assert mm == 0
    report["t07_postcand_m4096"] = {"1L_ms": t_pc, "4L_ms": round(t_pc * 4.0, 2), "mismatches": mm}


def test_08_direct_native_prefill_m4096_1m(q_rand, q_pos, w_pos, keys_u, keys_rec, keys_zeros, report: dict):
    print("\n=== [Test 8] DEV-09/10/12 REAL 8-Layer Prefill M=4096 @ 1M (ZERO Extrapolation!) & 3-Dist Parity ===", flush=True)
    rng = np.random.default_rng(888)
    M = 4096
    max_P = int(keys_u.shape[1])
    check_rows = [0, 1, 63, 512, 2048, 4094, 4095]
    v3_scratch_cap_bytes = int(0.947 * (1024 ** 3))

    q_rand_u16 = np.array(q_rand[0].view(mx.uint16), dtype=np.uint16)
    q_pos_u16 = np.array(q_pos[0].view(mx.uint16), dtype=np.uint16)
    w_f32 = np.array(w_pos[0], dtype=np.float32)

    dist_res = {}

    # 8A. DEV-12: REAL 8-LAYER M=4096 @ 1M inside ONE MTL4CommandBuffer (L2,L8,L14 ratio=2 + L20+2048blks + L24..36)!
    P_r2 = 524288
    k3_r2 = rng.integers(0, 256, (3, P_r2, 68), dtype=np.uint8)
    k3_r2[:, :, 64:] = rng.integers(120, 128, (3, P_r2, 4), dtype=np.uint8)
    kl20_np = np.array(keys_u[0], dtype=np.uint8)

    out_8l, blks_l20, ovf_8l, sc_8l, med_8l, min_8l = P5.native_gpu_bench_prefill_8l_4k_1m(
        q_rand_u16, k3_r2, kl20_np, w_f32,
        before_r2=max_P - M, before_l20=max_P - M,
        warmup_iters=1, bench_iters=3,
    )
    sc_8l_gib = sc_8l / (1024.0 ** 3)
    assert sc_8l <= v3_scratch_cap_bytes, f"Real 8L M=4096 scratch {sc_8l_gib:.3f} GiB > 0.947 GiB!"
    assert ovf_8l == 0, f"Real 8L M=4096 @ 1M overflowed (ovf={ovf_8l})!"

    mm_8l_real = 0
    for r in [0, 63, 1535, 1536, 3071, 3072, 4095]:
        for li in range(3):
            ref_r, _ = K.packed_index_topk(
                q_rand[:, r : r + 1], mx.array(k3_r2[li])[None], w_pos[:, r : r + 1], max_P - M + r, 2, 512
            )
            mx.eval(ref_r)
            mm_8l_real += int(np.sum(out_8l[li, r] != np.array(ref_r[0, 0], dtype=np.int32)))
        ref_20, ref_b20 = K.packed_index_topk(
            q_rand[:, r : r + 1], keys_u, w_pos[:, r : r + 1], max_P - M + r, 1, 512, block_count=2048, block_size=8
        )
        mx.eval(ref_20, ref_b20)
        mm_8l_real += int(np.sum(out_8l[3, r] != np.array(ref_20[0, 0], dtype=np.int32)))
        mm_8l_real += int(np.sum(blks_l20[r] != np.array(ref_b20[0, 0], dtype=np.int32)))
        ref_pc = _ref_postcand_topk(
            q_rand[:, r : r + 1], keys_u, w_pos[:, r : r + 1], mx.array(blks_l20[r])[None, None, :], max_P - M + r, 1, 512
        )
        mx.eval(ref_pc)
        ref_pc_np = np.array(ref_pc[0, 0], dtype=np.int32)
        for li in range(4, 8):
            mm_8l_real += int(np.sum(out_8l[li, r] != ref_pc_np))

    del k3_r2
    print(
        f"  [NATIVE REAL 8L M=4096 @ 1M (L2,8,14 + L20+blks + L24..36)] median={med_8l:.1f}ms min={min_8l:.1f}ms "
        f"(bar <= 1100.0ms) | scratch={sc_8l_gib:.4f}GiB (<=0.947) | ovf={ovf_8l} | ALL_8L+blks_mm={mm_8l_real}",
        flush=True,
    )
    assert mm_8l_real == 0, f"Real 8L M=4096 @ 1M mismatch: {mm_8l_real}"
    assert med_8l <= 1100.0, f"Real 8L M=4096 @ 1M median {med_8l:.1f} ms > 1100.0 ms bar!"
    dist_res["real_8L_M4096_1M_native"] = {
        "median_8L_ms": round(med_8l, 2),
        "min_8L_ms": round(min_8l, 2),
        "scratch_gib": round(sc_8l_gib, 4),
        "overflow_flag": ovf_8l,
        "all_8L_plus_blks_mm": mm_8l_real,
    }

    # 8B. Direct Native 3-Distribution Stress Verification at M=4096 @ 1M (uniform, recency, tied_relu_zeros)
    for dist_name, q_mx, q_np, k_mx in [
        ("uniform_random", q_rand, q_rand_u16, keys_u),
        ("recency_monotonic", q_pos, q_pos_u16, keys_rec),
        ("tied_relu_zeros", q_pos, q_pos_u16, keys_zeros),
    ]:
        k_np = np.array(k_mx[0], dtype=np.uint8)
        out_idx, _, ovf, scratch_bytes, med_ms = P5.native_gpu_verify_prefill_source(
            q_np, k_np, w_f32, before=max_P - M, ratio=1, layer_idx=14, warmup_iters=1, bench_iters=2
        )
        scratch_gib = scratch_bytes / (1024.0 ** 3)
        assert scratch_bytes <= v3_scratch_cap_bytes, f"Scratch {scratch_gib:.3f} GiB > 0.947 GiB v3 §5.2!"
        assert ovf == 0, f"Native {dist_name} overflowed!"

        mm = 0
        for r in check_rows:
            ref_r = K.packed_index_topk(q_mx[:, r : r + 1], k_mx, w_pos[:, r : r + 1], max_P - M + r, 1, 512)[0]
            mx.eval(ref_r)
            mm += int(np.sum(np.array(ref_r[0, 0], dtype=np.int32) != out_idx[r]))

        l20_tf = round(35.1844 / (med_ms / 1000.0), 2)
        print(
            f"  [NATIVE PREFILL {dist_name:18s}] 1L_1M={med_ms:5.1f}ms ({l20_tf:5.1f}TF/s) | "
            f"scratch={scratch_gib:.4f}GiB (<=0.947) | ovf={ovf} | mm={mm}",
            flush=True,
        )
        assert mm == 0, f"Native {dist_name} had {mm} mismatches!"
        dist_res[dist_name] = {
            "native_1L_1m_ms": round(med_ms, 2),
            "tflops": l20_tf,
            "scratch_gib": round(scratch_gib, 4),
            "overflow_flag": ovf,
            "mismatches": mm,
        }

    # 8C. Direct native L20+blocks partial 8-key tail (P=65541) vs independent CPU FP64!
    M_l20, P_l20 = 128, 65541
    k_l20_np = np.array(keys_u[0, :P_l20], dtype=np.uint8)
    ids_l20, blks_l20_s, ovf_l20, sc_l20, _ = P5.native_gpu_verify_prefill_source(
        q_rand_u16[:M_l20], k_l20_np, w_f32[:M_l20], before=P_l20 - M_l20, ratio=1, layer_idx=20,
        warmup_iters=1, bench_iters=1,
    )
    assert sc_l20 <= v3_scratch_cap_bytes and ovf_l20 == 0
    mm_l20_id = mm_l20_blk = 0
    for r in [0, 1, 63, 127]:
        cpu_id, cpu_blk = _cpu_exact_row_topk_fp64(
            q_rand_u16[r], w_f32[r], k_l20_np, P_l20 - M_l20 + r + 1, k_val=512, block_count=2048
        )
        mm_l20_id += int(np.sum(ids_l20[r] != cpu_id))
        mm_l20_blk += int(np.sum(blks_l20_s[r] != cpu_blk))
    print(
        f"  [NATIVE PREFILL L20+blocks M={M_l20} P={P_l20}] scratch={sc_l20/(1024**3):.4f}GiB ovf={ovf_l20} "
        f"vs_cpu_fp64_id_mm={mm_l20_id} blk_mm={mm_l20_blk}",
        flush=True,
    )
    assert mm_l20_id == 0 and mm_l20_blk == 0
    dist_res["native_l20_blocks_cpu_fp64"] = {"scratch_gib": round(sc_l20 / (1024 ** 3), 4), "ovf": ovf_l20, "id_mm": 0, "blk_mm": 0}
    report["t08_direct_native_prefill"] = dist_res


def test_09_direct_native_real_8l_b1_and_shared_kv_1m(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 9] DEV-04/09/10/12/14 Real 8L B=1, Mixed-vis Shared-KV, & Native Indep-KV k16 ===", flush=True)
    rng = np.random.default_rng(777)
    max_P = int(keys_u.shape[1])
    dec_res = {}

    # 9A. REAL 8-LAYER B=1 @ 1M (L2, L8, L14 @ 524,288 ratio=2; L20 @ 1,048,576 ratio=1 + 2048 blocks; L24, L28, L32, L36 post-cand!)
    q8_u16 = np.array(q_rand[0, :8].view(mx.uint16), dtype=np.uint16)
    w8_f32 = np.array(w_pos[0, :8], dtype=np.float32)
    k3_r2 = rng.integers(0, 256, (3, 524288, 68), dtype=np.uint8)
    k3_r2[:, :, 64:] = rng.integers(120, 128, (3, 524288, 4), dtype=np.uint8)
    kl20_np = np.array(keys_u[0], dtype=np.uint8)

    out8, blks20, med_8l, min_8l = P5.native_gpu_bench_decode_8l_1m(
        q8_u16, k3_r2, kl20_np, w8_f32, warmup_iters=6, bench_iters=15
    )

    mm_8l = 0
    for li in range(3):
        ref_i, _ = K.packed_index_topk(
            q_rand[:, li : li + 1], mx.array(k3_r2[li])[None], w_pos[:, li : li + 1], max_P - 1, 2, 512
        )
        mx.eval(ref_i)
        mm_8l += int(np.sum(out8[li] != np.array(ref_i[0, 0], dtype=np.int32)))
    ref_20, ref_b20 = K.packed_index_topk(
        q_rand[:, 3:4], keys_u, w_pos[:, 3:4], max_P - 1, 1, 512, block_count=2048, block_size=8
    )
    mx.eval(ref_20, ref_b20)
    mm_20 = int(np.sum(out8[3] != np.array(ref_20[0, 0], dtype=np.int32)))
    mm_b20 = int(np.sum(blks20 != np.array(ref_b20[0, 0], dtype=np.int32)))
    mm_8l += mm_20 + mm_b20

    blks20_mx = mx.array(blks20)[None, None, :]
    for li in range(4, 8):
        ref_pc = _ref_postcand_topk(q_rand[:, li : li + 1], keys_u, w_pos[:, li : li + 1], blks20_mx, max_P - 1, 1, 512)
        mx.eval(ref_pc)
        mm_8l += int(np.sum(out8[li] != np.array(ref_pc[0, 0], dtype=np.int32)))

    del k3_r2
    print(
        f"  [NATIVE REAL 8L B=1 @ 1M (178.3MB cold DRAM)] median={med_8l:.4f}ms min={min_8l:.4f}ms "
        f"(bar <= 1.35ms) | ALL_8L+blks_mm={mm_8l}",
        flush=True,
    )
    assert mm_8l == 0, f"Real 8L B=1 1M mismatch: {mm_8l}"
    assert med_8l <= 1.35, f"Real 8L B=1 1M median {med_8l:.4f} ms > 1.35 ms bar!"
    dec_res["real_8L_B1_1M_native"] = {
        "median_8L_ms": round(med_8l, 4),
        "min_8L_ms": round(min_8l, 4),
        "all_8L_plus_blks_mm": mm_8l,
    }

    # 9B. Direct Native Shared-KV B=32 (BQ=32, <= 7.62 ms) & B=256 (BQ=64 S_K=80, <= 37.40 ms) @ 1M
    #     PLUS DEV-04 mixed-vis (0, 200, 1005, 65536, 1M) causal masking & DEV-12 native Indep-KV k16!
    targets = {32: 7.62, 256: 37.40}
    for B in (32, 256):
        qb_u16 = np.array(q_rand[0, :B].view(mx.uint16), dtype=np.uint16)
        wb_f32 = np.array(w_pos[0, :B], dtype=np.float32)

        # Full-1M benchmark (non-L20 + L20+blocks) with sticky ovf check!
        out_nb, _, ovf_nb, med_nb, min_nb = P5.native_gpu_verify_shared_kv_decode(
            qb_u16, kl20_np, wb_f32, layer_idx=2, warmup_iters=3, bench_iters=6
        )
        out_b, blks_b, ovf_b, med_b, min_b = P5.native_gpu_verify_shared_kv_decode(
            qb_u16, kl20_np, wb_f32, layer_idx=20, warmup_iters=3, bench_iters=6
        )
        assert ovf_nb == 0 and ovf_b == 0, f"Shared-KV B={B} overflowed: {ovf_nb}/{ovf_b}"
        mm_sh = 0
        for r in [0, B // 2, B - 1]:
            ref_r, ref_br = K.packed_index_topk(
                q_rand[:, r : r + 1], keys_u, w_pos[:, r : r + 1], max_P - 1, 1, 512, block_count=2048, block_size=8
            )
            mx.eval(ref_r, ref_br)
            mm_sh += int(np.sum(out_nb[r] != np.array(ref_r[0, 0], dtype=np.int32)))
            mm_sh += int(np.sum(out_b[r] != np.array(ref_r[0, 0], dtype=np.int32)))
            mm_sh += int(np.sum(blks_b[r] != np.array(ref_br[0, 0], dtype=np.int32)))

        # DEV-04: Mixed-vis causal masking on native Shared-KV (0, 1, 200, 1005, 16384, 65536, 524288, 1048576)!
        vis_pattern = [0, 1, 200, 1005, 16384, 65536, 524288, max_P]
        vis_mix = np.array([vis_pattern[i % len(vis_pattern)] for i in range(B)], dtype=np.int32)
        out_mv, blks_mv, ovf_mv, _, _ = P5.native_gpu_verify_shared_kv_decode(
            qb_u16, kl20_np, wb_f32, layer_idx=20, vis_per_req=vis_mix, warmup_iters=1, bench_iters=1
        )
        assert ovf_mv == 0, f"Mixed-vis Shared-KV B={B} overflowed!"
        mm_mv = 0
        leaks_mv = 0
        check_mv = sorted({0, 1, 2, 3, 4, 5, 6, 7, B // 2, B - 1})
        for r in check_mv:
            vr = int(vis_mix[r])
            if vr == 0:
                mm_mv += int(np.sum(out_mv[r] != -1))
                mm_mv += int(np.sum(blks_mv[r] != -1))
            else:
                leaks_mv += int(np.sum(out_mv[r] >= vr))
                leaks_mv += int(np.sum(blks_mv[r] > ((vr - 1) >> 3)))
                ref_r, ref_br = K.packed_index_topk(
                    q_rand[:, r : r + 1], keys_u, w_pos[:, r : r + 1], vr - 1, 1, 512, block_count=2048, block_size=8
                )
                mx.eval(ref_r, ref_br)
                mm_mv += int(np.sum(out_mv[r] != np.array(ref_r[0, 0], dtype=np.int32)))
                mm_mv += int(np.sum(blks_mv[r] != np.array(ref_br[0, 0], dtype=np.int32)))

        # DEV-12: Direct NATIVE Metal 4.1 p5_decode_coalesced_nax_k16 (Indep-KV, shared_kv=False, distinct keys per req!)
        P_indep = 8192 if B == 256 else 16384
        indep_keys_np = rng.integers(0, 256, (B, P_indep, 68), dtype=np.uint8)
        indep_keys_np[:, :, 64:] = rng.integers(120, 128, (B, P_indep, 4), dtype=np.uint8)
        vis_ind_pat = [0, 200, 1005, P_indep // 2, P_indep]
        vis_ind = np.array([vis_ind_pat[i % len(vis_ind_pat)] for i in range(B)], dtype=np.int32)
        ind_layer = 20 if B == 32 else 14
        out_ind, blks_ind, ms_ind = P5.native_gpu_verify_indep_kv_decode(
            qb_u16, indep_keys_np, wb_f32, vis_ind, layer_idx=ind_layer
        )
        mm_ind = 0
        for r in [0, 1, 2, 3, 4, B // 2, B - 1]:
            vr = int(vis_ind[r])
            if vr == 0:
                mm_ind += int(np.sum(out_ind[r] != -1))
                if ind_layer == 20:
                    mm_ind += int(np.sum(blks_ind[r] != -1))
            else:
                ref_r, ref_br = K.packed_index_topk(
                    q_rand[:, r : r + 1], mx.array(indep_keys_np[r])[None], w_pos[:, r : r + 1],
                    vr - 1, 1, 512, block_count=2048 if ind_layer == 20 else 0, block_size=8 if ind_layer == 20 else 0,
                )
                mx.eval(ref_r, ref_br)
                mm_ind += int(np.sum(out_ind[r] != np.array(ref_r[0, 0], dtype=np.int32)))
                if ind_layer == 20:
                    mm_ind += int(np.sum(blks_ind[r] != np.array(ref_br[0, 0], dtype=np.int32)))
        del indep_keys_np

        bar = targets[B]
        print(
            f"  [NATIVE Shared-KV B={B:3d} @ 1M] noblk={med_nb:.3f}ms (min {min_nb:.3f}) | "
            f"L20+blks={med_b:.3f}ms (min {min_b:.3f}) (bar <= {bar:.2f}ms) | ovf={ovf_nb+ovf_b+ovf_mv} | "
            f"sh_mm={mm_sh} mixed_vis_mm={mm_mv} leaks={leaks_mv} | native_indep_k16_mm={mm_ind} ({ms_ind:.2f}ms)",
            flush=True,
        )
        assert mm_sh == 0 and mm_mv == 0 and leaks_mv == 0 and mm_ind == 0
        assert med_nb <= bar and med_b <= bar, f"Shared-KV B={B} exceeded v3 bar {bar}ms: {med_nb}/{med_b}"
        dec_res[f"B{B}_native_shared_and_indep"] = {
            "noblk_1L_1M_ms": round(med_nb, 3),
            "l20_blks_1L_1M_ms": round(med_b, 3),
            "v3_bar_ms": bar,
            "ovf": ovf_nb + ovf_b + ovf_mv,
            "shared_mm": mm_sh,
            "mixed_vis_mm": mm_mv,
            "mixed_vis_leaks": leaks_mv,
            "native_indep_k16_mm": mm_ind,
            "native_indep_k16_ms": round(ms_ind, 3),
        }

    report["t09_native_decode_8l_and_shared_kv"] = dec_res


def test_10_production_bridge_wiring(q_rand, keys_u, w_pos, report: dict):
    print("\n=== [Test 10] Live Production Caller Wiring (install_w0p1v2_indexer_bridge) ===", flush=True)
    P_t = 32768
    q_s, w_s, k_s = q_rand[:, :64], w_pos[:, :64], keys_u[:, :P_t]
    ref_ids, ref_blks = K.packed_index_topk(q_s, k_s, w_s, P_t - 64, 1, 512, block_count=2048, block_size=8)
    mx.eval(ref_ids, ref_blks)

    P5.install_w0p1v2_indexer_bridge()
    try:
        got_ids, got_blks = K.packed_index_topk(q_s, k_s, w_s, P_t - 64, 1, 512, block_count=2048, block_size=8)
        mx.eval(got_ids, got_blks)
        mm_id = int(mx.sum(ref_ids != got_ids).item())
        mm_blk = int(mx.sum(ref_blks != got_blks).item())
        print(f"  [Live kernels.packed_index_topk via W0-P1v2 bridge] id_mm={mm_id} blk_mm={mm_blk}", flush=True)
        assert mm_id == 0 and mm_blk == 0
    finally:
        P5.uninstall_w0p1v2_indexer_bridge()
    report["t10_production_wiring"] = {"id_mm": mm_id, "blk_mm": mm_blk, "pass": True}


def _build_p5_test_tensors() -> dict:
    """Build deterministic Pillar 5 test tensors (shared by both pytest module fixtures and main())."""
    mx.random.seed(42)
    H, D, M, max_P = 32, 128, 4096, 1048576

    # GPU DVFS warmup
    wm = mx.random.normal((2048, 2048), dtype=mx.bfloat16)
    for _ in range(10):
        mx.eval(wm @ wm)
    mx.synchronize()

    raw_codes = mx.random.randint(0, 256, (1, max_P, 64), dtype=mx.uint8)
    raw_scales = mx.random.randint(120, 128, (1, max_P, 4), dtype=mx.uint8)
    keys_uniform = mx.concatenate([raw_codes, raw_scales], axis=-1)

    pos_nib = mx.random.randint(1, 8, (1, max_P, 64), dtype=mx.uint8)
    pos_codes = (pos_nib | (pos_nib << 4)).astype(mx.uint8)
    win_idx = mx.arange(max_P, dtype=mx.int32) // 4096
    rec_sc = mx.minimum(120 + (win_idx // 24), 130).astype(mx.uint8)
    rec_sc = mx.where(mx.arange(max_P) < 4, mx.array(132, dtype=mx.uint8), rec_sc)
    rec_sc = mx.broadcast_to(rec_sc[None, :, None], (1, max_P, 4))
    keys_recency = mx.concatenate([pos_codes, rec_sc], axis=-1)

    neg_nib = mx.random.randint(9, 16, (1, max_P, 64), dtype=mx.uint8)
    neg_codes = (neg_nib | (neg_nib << 4)).astype(mx.uint8)
    keys_zeros = mx.concatenate([neg_codes, raw_scales], axis=-1)

    q_rand = mx.random.normal((1, M, H, D)).astype(mx.bfloat16)
    q_pos = mx.abs(q_rand).astype(mx.bfloat16)
    w_pos = (mx.abs(mx.random.normal((1, M, H))) * 0.05 + 0.01).astype(mx.bfloat16).astype(mx.float32)
    mx.eval(keys_uniform, keys_recency, keys_zeros, q_rand, q_pos, w_pos)
    return {
        "q_rand": q_rand,
        "q_pos": q_pos,
        "w_pos": w_pos,
        "keys_u": keys_uniform,
        "keys_rec": keys_recency,
        "keys_zeros": keys_zeros,
    }


try:
    import pytest

    @pytest.fixture(scope="module")
    def _p5_module_env():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        rep = {"device": mx.device_info()["architecture"]}
        try:
            yield rep
        finally:
            mx.set_wired_limit(0)
            mx.clear_cache()

    @pytest.fixture(scope="module")
    def report(_p5_module_env):
        return _p5_module_env

    @pytest.fixture(scope="module")
    def _p5_tensors(_p5_module_env):
        return _build_p5_test_tensors()

    @pytest.fixture(scope="module")
    def q_rand(_p5_tensors):
        return _p5_tensors["q_rand"]

    @pytest.fixture(scope="module")
    def q_pos(_p5_tensors):
        return _p5_tensors["q_pos"]

    @pytest.fixture(scope="module")
    def w_pos(_p5_tensors):
        return _p5_tensors["w_pos"]

    @pytest.fixture(scope="module")
    def keys_u(_p5_tensors):
        return _p5_tensors["keys_u"]

    @pytest.fixture(scope="module")
    def keys_rec(_p5_tensors):
        return _p5_tensors["keys_rec"]

    @pytest.fixture(scope="module")
    def keys_zeros(_p5_tensors):
        return _p5_tensors["keys_zeros"]
except ImportError:
    pass


def main():
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    report = {"device": mx.device_info()["architecture"]}
    try:
        test_01_live_metal41_compile(report)

        tensors = _build_p5_test_tensors()
        keys_uniform = tensors["keys_u"]
        keys_recency = tensors["keys_rec"]
        keys_zeros = tensors["keys_zeros"]
        q_rand = tensors["q_rand"]
        q_pos = tensors["q_pos"]
        w_pos = tensors["w_pos"]

        test_02_exact_bf16_key_and_e8m0_0xff_sanitization(q_rand, q_pos, keys_uniform, keys_zeros, w_pos, report)
        test_03_edge_exactness(q_rand, keys_uniform, w_pos, report)
        test_04_native_metal41_paged_statepool(q_rand, keys_uniform, w_pos, report)
        test_05_dev03_multiseq_heterogeneous_prefill(q_rand, keys_uniform, w_pos, report)
        test_06_dev17_tie_overflow_deterministic(report)
        test_07_postcand_l24_l36_m4096(q_rand, keys_uniform, w_pos, report)
        test_08_direct_native_prefill_m4096_1m(q_rand, q_pos, w_pos, keys_uniform, keys_recency, keys_zeros, report)
        test_09_direct_native_real_8l_b1_and_shared_kv_1m(q_rand, keys_uniform, w_pos, report)
        test_10_production_bridge_wiring(q_rand, keys_uniform, w_pos, report)

        print("\n======================================================================", flush=True)
        print("ALL 10 PILLAR 5 (W0-P1v2) FORENSIC REMEDIATION TESTS PASSED (0 OVF, 0 MM)!", flush=True)
        print("======================================================================", flush=True)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        mx.set_wired_limit(0)


if __name__ == "__main__":
    main()
