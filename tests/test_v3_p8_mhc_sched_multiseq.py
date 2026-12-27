# SPDX-License-Identifier: MIT
"""Comprehensive A/B & Invariant Verification Suite for Unbounded Pillars v3 Pillar 8:
  1. Live C++20 (-Wall -Wextra -Werror) + Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) compile
  2. Native MultiSeqMeta 16-sequence heterogeneous bit-exact parity (0.000e+00)
  3. Live-proven W0-P3v2 Pure-GPU mHC (100% h/xq -0.0f parity, Split-D decode, 2K<=31ms, 4K<=59ms)
  4. Exact FP32 GPU Gate (0/4096 top-6 mismatch) + <15 us GPU Counting Sort
  5. Adaptive M=8192/4096/SLOWeave prefill chunking & MultiSeqMeta builder
  6. language.py decoupled capture_len, safe last_token_only guard, & native Metal 4.1 hook
  7. scheduler.py step-count cadence, ProcessMemoryEnforcer (_current_usage_bytes / _prefill_chunk_pool),
     skip_logits forwarding, & pre-eval preservation
  8. server.py _with_sse_keepalive all 5 invariants + zero per-token asyncio.ensure_future
"""

import asyncio
import ctypes
import inspect
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anyio
import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41.hyper_connection import (
    fused_gate_fp32,
    gpu_counting_sort_routes,
    mhc_layer_sublayer_flags,
    mhc_select_regime,
    mhc_w0p3v2_fused_step,
)
from omlx.patches.deepseek_v41.language import (
    LanguageModel,
    hc_mixes,
    hc_post,
    hc_pre_norm,
)
from omlx.patches.deepseek_v41.quantization import quantize_activation
from omlx.scheduler import (
    Scheduler,
    _eval_generation_batch_cache,
    build_v41_multiseq_meta,
    compute_v41_adaptive_prefill_chunk,
)
from omlx.server import PrefillMemoryExceededError, _with_sse_keepalive

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
DISPATCH_MM = NATIVE_DIR / "mhc" / "mhc_gate_multiseq_dispatch.mm"
SHADER_METAL = NATIVE_DIR / "shaders" / "p8_mhc_gate_w0p3v2.metal"
BUILD_DYLIB = REPO_ROOT / "build" / "p8" / "libomlx_v41_p8.dylib"


@pytest.fixture(scope="module")
def p8_native_lib():
    BUILD_DYLIB.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-shared",
        "-fPIC",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        str(DISPATCH_MM),
        "-o",
        str(BUILD_DYLIB),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ObjC++20 compile failed:\n{res.stderr}"
    assert res.stderr.strip() == "", f"Unexpected compiler warnings:\n{res.stderr}"
    return ctypes.CDLL(str(BUILD_DYLIB))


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


def test_p8_metal41_live_compile(p8_native_lib):
    # 1. Mandatory offline Metal 4.1 compiler gate (-Wall -Wextra -Werror)
    xcrun_res = subprocess.run(
        [
            *_metal_compiler_cmd(),
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_DIR / 'include'}",
            "-fsyntax-only",
            str(SHADER_METAL),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert xcrun_res.returncode == 0, f"Offline xcrun metal -Werror failed:\n{xcrun_res.stderr}"
    assert xcrun_res.stderr.strip() == "", f"Unexpected xcrun metal warnings:\n{xcrun_res.stderr}"

    # 2. Live MTL4Compiler (MTLLanguageVersion4_1 + MTLMathModeSafe) PSO compilation
    pso_cnt = ctypes.c_uint32(0)
    err_buf = ctypes.create_string_buffer(4096)
    rc = p8_native_lib.v41_p8_compile_verify_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(pso_cnt),
        err_buf,
        len(err_buf),
    )
    assert rc == 0, f"Live MTL4Compiler compile failed: {err_buf.value.decode()}"
    assert pso_cnt.value >= 36, f"Expected >=36 specialized PSOs, got {pso_cnt.value}"


def test_p8_multiseq_meta_16_hetero_bit_exact(p8_native_lib):
    ngram_mm = ctypes.c_uint64(999)
    hist_mm = ctypes.c_uint64(999)
    comp_err = ctypes.c_double(999.0)
    pkv_err = ctypes.c_double(999.0)
    pg_err = ctypes.c_double(999.0)
    swa_mm = ctypes.c_uint64(999)
    ring_mm = ctypes.c_uint64(999)
    emit_mm = ctypes.c_uint64(999)

    rc = p8_native_lib.v41_p8_run_multiseq_parity_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(ngram_mm),
        ctypes.byref(hist_mm),
        ctypes.byref(comp_err),
        ctypes.byref(pkv_err),
        ctypes.byref(pg_err),
        ctypes.byref(swa_mm),
        ctypes.byref(ring_mm),
        ctypes.byref(emit_mm),
    )
    assert rc == 0
    print(
        f" [MultiSeqMeta 16-seq: ngram={ngram_mm.value} hist={hist_mm.value} "
        f"comp={comp_err.value:.3e} pkv={pkv_err.value:.3e} pg={pg_err.value:.3e} "
        f"swa={swa_mm.value} ring={ring_mm.value} emit={emit_mm.value}]"
    )
    assert ngram_mm.value == 0, f"NgramHash mismatches: {ngram_mm.value}"
    assert hist_mm.value == 0, f"engram_hist carry mismatches: {hist_mm.value}"
    assert comp_err.value == 0.0, f"Compressor ratio=2 err: {comp_err.value:.3e}"
    assert pkv_err.value == 0.0, f"partial_kv fp32 err: {pkv_err.value:.3e}"
    assert pg_err.value == 0.0, f"partial_gate fp32 err: {pg_err.value:.3e}"
    assert swa_mm.value == 0, f"SWA-128 BF16 bit mismatches: {swa_mm.value}"
    assert ring_mm.value == 0, f"win_ring race-guarded mismatches: {ring_mm.value}"
    assert emit_mm.value == 0, f"emit_logit_mask compaction mismatches: {emit_mm.value}"


def test_p8_multiseq_chunked_winring_signed_ngram_and_gate_temp0(p8_native_lib):
    bf16_mm = ctypes.c_uint64(999)
    fp8_mm = ctypes.c_uint64(999)
    fp8_ring_byte_mm = ctypes.c_uint64(999)
    signed_ngram_mm = ctypes.c_uint64(999)
    gate_temp0_ok = ctypes.c_uint32(0)

    rc = p8_native_lib.v41_p8_run_multiseq_chunked_winring_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(bf16_mm),
        ctypes.byref(fp8_mm),
        ctypes.byref(fp8_ring_byte_mm),
        ctypes.byref(signed_ngram_mm),
        ctypes.byref(gate_temp0_ok),
    )
    assert rc == 0
    print(
        f" [Chunked win_ring (raw BF16->GPU FP8) + Signed NgramHash + gate_temp=0: "
        f"bf16_swa_mm={bf16_mm.value} fp8_528B_swa_mm={fp8_mm.value} "
        f"fp8_ring_byte_mm={fp8_ring_byte_mm.value} "
        f"signed_ngram_mm={signed_ngram_mm.value} gate_temp0_ok={gate_temp0_ok.value}]"
    )
    assert bf16_mm.value == 0, f"Chunked BF16 win_ring SWA-128 mismatches: {bf16_mm.value}"
    assert fp8_ring_byte_mm.value == 0, f"GPU-quantized canonical 528B win_ring byte mismatches: {fp8_ring_byte_mm.value}"
    assert fp8_mm.value == 0, f"Chunked raw-BF16->canonical 528B FP8+UE8M0 win_ring SWA-128 mismatches: {fp8_mm.value}"
    assert signed_ngram_mm.value == 0, f"Bit-63 signed int64 floor-mod NgramHash mismatches: {signed_ngram_mm.value}"
    assert gate_temp0_ok.value == 1, "Native Metal 4.1 gate_temp == 0.0f guard failed"

    # Also verify Python/MLX fused_gate_fp32 handles gate_temp == 0.0 without NaN/Inf
    mx.random.seed(19)
    x = (mx.random.normal((1, 8, 5120)) * 0.25).astype(mx.bfloat16)
    w = (mx.random.normal((384, 5120)) * 0.05).astype(mx.float32)
    b = mx.zeros((384,), dtype=mx.float32)
    idx0, w0 = fused_gate_fp32(
        x, w, b, None, None,
        gate_temp=0.0,
        score_func="sigmoid",
        topk=6,
        norm_topk_prob=True,
        route_scale=2.5,
    )
    mx.eval(idx0, w0)
    assert bool(mx.all(mx.isfinite(w0)).item()), "MLX fused_gate_fp32 produced non-finite weights for gate_temp=0.0"


def test_p8_mhc_skip_final_post_live(p8_native_lib):
    pref_ok = ctypes.c_uint32(0)
    dec_ok = ctypes.c_uint32(0)
    post_only_ok = ctypes.c_uint32(0)

    rc = p8_native_lib.v41_p8_run_mhc_skip_final_post_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(pref_ok),
        ctypes.byref(dec_ok),
        ctypes.byref(post_only_ok),
    )
    assert rc == 0
    print(
        f" [mHC P.flags & 8u (skip_final_post): prefill_ok={pref_ok.value} "
        f"decode_ok={dec_ok.value} post_only_ok={post_only_ok.value}]"
    )
    assert pref_ok.value == 1, "Prefill K1/K2 failed P.flags & 8u skip_final_post verification"
    assert dec_ok.value == 1, "Decode B=1/B=32 K1/K2 failed P.flags & 8u skip_final_post verification"
    assert post_only_ok.value == 1, "p8_mhc_post_only failed P.flags & 8u skip verification"


def test_p8_gate_fp32_and_counting_sort_under_15us(p8_native_lib):
    top6_mm = ctypes.c_uint32(999)
    w_err = ctypes.c_double(999.0)
    csort_mm = ctypes.c_uint32(999)
    csort_us = ctypes.c_double(999.0)
    gate_ms = ctypes.c_double(999.0)

    rc = p8_native_lib.v41_p8_run_gate_csort_live(
        str(SHADER_METAL).encode(),
        ctypes.c_uint32(4096),
        ctypes.byref(top6_mm),
        ctypes.byref(w_err),
        ctypes.byref(csort_mm),
        ctypes.byref(csort_us),
        ctypes.byref(gate_ms),
    )
    assert rc == 0
    print(
        f" [Gate+CSort M=4096: top6_mm={top6_mm.value}/4096 w_err={w_err.value:.3e} "
        f"csort_mm={csort_mm.value} csort_us={csort_us.value:.2f}us gate_ms={gate_ms.value:.3f}ms]"
    )
    assert top6_mm.value == 0, f"GPU Gate top-6 mismatches: {top6_mm.value}/4096"
    assert csort_mm.value == 0, f"GPU Counting Sort mismatches: {csort_mm.value}"
    assert csort_us.value < 15.0, (
        f"GPU Counting Sort exceeded <15 us target: {csort_us.value:.2f} us"
    )

    # Also test MLX hyper_connection fused_gate_fp32 across all 3 score_funcs & gpu_counting_sort_routes
    mx.random.seed(11)
    x = (mx.random.normal((1, 64, 5120)) * 0.25).astype(mx.bfloat16)
    w = (mx.random.normal((384, 5120)) * 0.05).astype(mx.float32)
    b = (mx.random.normal((384,)) * 0.1).astype(mx.float32)
    bvl = (mx.random.normal((384,)) * 0.1).astype(mx.float32)
    im = (mx.arange(64) % 5 == 0).reshape(1, 64)
    mx.eval(x, w, b, bvl, im)

    # Exact FP64 CPU reference for logits (avoids M5 TF32 matmul inaccuracy)
    logits_np = np.asarray(x.astype(mx.float32), dtype=np.float64)[0] @ np.asarray(w, dtype=np.float64).T
    b_np = np.asarray(b, dtype=np.float64)
    bvl_np = np.asarray(bvl, dtype=np.float64)
    im_np = np.asarray(im)[0]
    for sf in ("softmax", "sigmoid", "sqrt_softplus"):
        idx_g, w_g = fused_gate_fp32(
            x, w, b, bvl, im,
            gate_temp=1.25,
            score_func=sf,
            topk=6,
            norm_topk_prob=True,
            route_scale=2.5,
        )
        mx.eval(idx_g, w_g)
        raw = logits_np / 1.25
        if sf == "softmax":
            e = np.exp(raw - raw.max(axis=-1, keepdims=True))
            sc = e / e.sum(axis=-1, keepdims=True)
        elif sf == "sigmoid":
            sc = 1.0 / (1.0 + np.exp(-raw))
        else:
            sc = np.sqrt(np.logaddexp(raw, 0.0))
        eff_b = np.where(im_np[:, None], bvl_np[None, :], b_np[None, :])
        ref_idx = np.argsort(-(sc + eff_b), axis=-1)[:, :6]
        gpu_idx = np.asarray(idx_g)[0]
        for r in range(64):
            assert set(gpu_idx[r].tolist()) == set(ref_idx[r].tolist()), (
                f"Gate {sf} row {r} top-6 set mismatch"
            )

    order, inv, offs = gpu_counting_sort_routes(idx_g.reshape(-1), num_experts=384)
    mx.eval(order, inv, offs)
    flat_np = np.asarray(idx_g.reshape(-1))
    ord_np = np.asarray(order)
    inv_np = np.asarray(inv)
    offs_np = np.asarray(offs)
    assert int(offs_np[384]) == flat_np.size
    sorted_ids = flat_np[ord_np]
    assert np.all(sorted_ids[:-1] <= sorted_ids[1:])
    assert np.array_equal(sorted_ids[inv_np], flat_np)


def test_p8_mhc_schedule_regimes_parity_and_speed(p8_native_lib):
    # 1. Verify exact 80-sublayer schedule: POST=0 on 3/80 (L0,L1,L14_attn), NEED_X=0 on 32/80,
    #    dead L39 hc_post_ffn skip on skip_logits=True
    post0_layers = []
    needx0_count = 0
    skip_l39_hits = []
    for layer in range(40):
        for is_ffn in (False, True):
            post, need_x, skip_final = mhc_layer_sublayer_flags(
                layer, is_ffn, skip_logits=True
            )
            if not post:
                post0_layers.append((layer, is_ffn))
            if not need_x:
                needx0_count += 1
            if skip_final:
                skip_l39_hits.append((layer, is_ffn))
    assert post0_layers == [(0, False), (1, False), (14, False)]
    assert needx0_count == 32
    assert skip_l39_hits == [(39, True)]
    assert mhc_layer_sublayer_flags(39, True, skip_logits=False)[2] is False

    # 2. Verify regime selection
    assert (mhc_select_regime(2048, is_prefill=True)["bd"], mhc_select_regime(2048, is_prefill=True)["rm_step"]) == (512, 64)
    assert (mhc_select_regime(4096, is_prefill=True)["bd"], mhc_select_regime(4096, is_prefill=True)["rm_step"]) == (256, 64)
    assert (mhc_select_regime(8192, is_prefill=True)["bd"], mhc_select_regime(8192, is_prefill=True)["rm_step"]) == (256, 32)
    assert mhc_select_regime(1, is_prefill=False)["splits"] == 80
    assert mhc_select_regime(32, is_prefill=False)["splits"] == 8
    assert mhc_select_regime(256, is_prefill=False)["splits"] == 2

    # 3. Adversarial -0.0f (0x8000) + full parity for prefill AND Split-D decode (B=1, 32, 256)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    try:
        mx.random.seed(7)
        D, HC_M = 5120, 4
        fn = (mx.random.normal((24, 4 * D)) * 0.02).astype(mx.float32)
        scale = mx.array([0.1, 0.1, 0.1], dtype=mx.float32)
        base = (mx.random.normal((24,)) * 0.05).astype(mx.float32)
        norm_w = (mx.ones((D,)) + mx.random.normal((D,)) * 0.05).astype(mx.bfloat16)

        class DummyCfg:
            hc_mult = 4
            norm_eps = 1e-20
            hc_eps = 1e-6
            hc_sinkhorn_iters = 20

        cfg = DummyCfg()

        # Adversarial -0.0f check
        h_neg0 = mx.full((1, 64, HC_M, D), 0x8000, dtype=mx.uint16).view(mx.bfloat16)
        sub_neg0 = mx.full((1, 64, D), 0x8000, dtype=mx.uint16).view(mx.bfloat16)
        post_z = mx.ones((1, 64, HC_M), dtype=mx.float32)
        comb_z = mx.full((1, 64, HC_M, HC_M), 0.25, dtype=mx.float32)
        pre_z = mx.full((1, 64, HC_M), 0.25, dtype=mx.float32)
        mx.eval(h_neg0, sub_neg0, post_z, comb_z, pre_z)

        hn_ref = hc_post(sub_neg0, h_neg0, post_z, comb_z)
        xq_ref = quantize_activation(hc_pre_norm(hn_ref, pre_z, norm_w, cfg.norm_eps))
        hn_f, _, _, _, _, xq_f = mhc_w0p3v2_fused_step(
            h_neg0, sub_neg0, post_z, comb_z, pre_z, fn, scale, base, norm_w,
            eps_norm=cfg.norm_eps, eps_hc=cfg.hc_eps, post=True, need_x=True, do_quant=True, is_prefill=True,
        )
        mx.eval(xq_ref, xq_f, hn_ref, hn_f)
        assert bool(mx.all(xq_ref.view(mx.uint16) == xq_f.view(mx.uint16)).item())
        assert not bool(mx.any(xq_f.view(mx.uint16) == 0x8000).item())

        # Prefill M=64 & Split-D decode B=1, 32, 256 exact h & xq parity
        for rows, is_pref in [(64, True), (1, False), (32, False), (256, False)]:
            h0 = (mx.random.normal((1, rows, HC_M, D)) * 0.5).astype(mx.bfloat16)
            sub = (mx.random.normal((1, rows, D)) * 0.5).astype(mx.bfloat16)
            po = mx.abs(mx.random.normal((1, rows, HC_M))).astype(mx.float32) * 0.5
            co = mx.softmax(mx.random.normal((1, rows, HC_M, HC_M)), axis=-1).astype(mx.float32)
            pr = mx.sigmoid(mx.random.normal((1, rows, HC_M))).astype(mx.float32) + cfg.hc_eps
            mx.eval(h0, sub, po, co, pr)

            hn_b = hc_post(sub, h0, po, co)
            _, _, co_b = hc_mixes(hn_b, fn, scale, base, cfg)
            xq_b = quantize_activation(hc_pre_norm(hn_b, pr, norm_w, cfg.norm_eps))
            hn_w, _, _, co_w, _, xq_w = mhc_w0p3v2_fused_step(
                h0, sub, po, co, pr, fn, scale, base, norm_w,
                eps_norm=cfg.norm_eps, eps_hc=cfg.hc_eps,
                post=True, need_x=True, do_quant=True, is_prefill=is_pref,
            )
            mx.eval(hn_b, co_b, xq_b, hn_w, co_w, xq_w)
            assert bool(mx.all(hn_b == hn_w).item()), f"h_exact failed for rows={rows}"
            assert float(mx.max(mx.abs(co_b - co_w)).item()) < 1e-5
            xq_pct = float(mx.mean((xq_b == xq_w).astype(mx.float32)).item() * 100.0)
            assert xq_pct >= 99.999, f"xq exact pct too low ({xq_pct}%) for rows={rows}"

        # 4. Live M=2048 <= 31 ms & M=4096 <= 59 ms speed verification
        wa = mx.random.normal((2048, 2048), dtype=mx.bfloat16)
        for _ in range(8):
            mx.eval(wa @ wa)
        mx.synchronize()

        for M, limit_ms in [(2048, 31.0), (4096, 59.0)]:
            neg0_ok = ctypes.c_uint32(0)
            h_ex = ctypes.c_uint32(0)
            pre_err = ctypes.c_double(0.0)
            post_err = ctypes.c_double(0.0)
            comb_err = ctypes.c_double(0.0)
            xq_pct = ctypes.c_double(0.0)
            mix_ms = ctypes.c_double(0.0)
            rc = p8_native_lib.v41_p8_run_mhc_live(
                str(SHADER_METAL).encode(),
                ctypes.c_uint32(M),
                ctypes.byref(neg0_ok),
                ctypes.byref(h_ex),
                ctypes.byref(pre_err),
                ctypes.byref(post_err),
                ctypes.byref(comb_err),
                ctypes.byref(xq_pct),
                ctypes.byref(mix_ms),
            )
            assert rc == 0
            print(
                f" [Native mHC M={M}: neg0_ok={neg0_ok.value} h_exact={h_ex.value} "
                f"pre_err={pre_err.value:.3e} post_err={post_err.value:.3e} "
                f"comb_err={comb_err.value:.3e} xq_exact={xq_pct.value:.6f}% mix={mix_ms.value:.2f}ms]"
            )
            assert neg0_ok.value == 1
            assert h_ex.value == 1
            assert pre_err.value < 1e-5, (
                f"Native W0-P3v2 mHC M={M} pre_out max err too high: {pre_err.value:.3e}"
            )
            assert post_err.value < 1e-5, (
                f"Native W0-P3v2 mHC M={M} post_out max err too high: {post_err.value:.3e}"
            )
            assert comb_err.value < 1e-5, (
                f"Native W0-P3v2 mHC M={M} comb_out max err too high: {comb_err.value:.3e}"
            )
            assert xq_pct.value >= 99.999, (
                f"Native W0-P3v2 mHC M={M} xq_out exact match too low: {xq_pct.value:.6f}%"
            )
            assert mix_ms.value <= limit_ms, (
                f"Native W0-P3v2 mHC M={M} exceeded {limit_ms} ms target: {mix_ms.value:.2f} ms"
            )
    finally:
        mx.set_wired_limit(0)


def test_p8_adaptive_prefill_chunking_and_multiseq_builder():
    gib = 1024**3
    # Uncontended cold prefill (decode_active=False && KV <= 40 GiB) -> M=8192
    assert compute_v41_adaptive_prefill_chunk(False, 0, 32768) == 8192
    assert compute_v41_adaptive_prefill_chunk(False, 40 * gib, 32768) == 8192
    assert compute_v41_adaptive_prefill_chunk(False, 10 * gib, 3000) == 3000
    # Memory-pressured (KV > 40 GiB) or multi-seq -> M=4096 default
    assert compute_v41_adaptive_prefill_chunk(False, 41 * gib, 32768) == 4096
    assert compute_v41_adaptive_prefill_chunk(False, 10 * gib, 32768, multi_seq=True) == 4096
    # Active decode -> SLOWeave adaptive 256..2048
    for budget in (50.0, 100.0, 150.0):
        sz = compute_v41_adaptive_prefill_chunk(
            True, 10 * gib, 32768, tpot_budget_ms=budget, est_ms_per_tok=0.38
        )
        assert 256 <= sz <= 2048
        assert sz % 256 == 0

    # Native MultiSeqMeta builder validation
    meta = build_v41_multiseq_meta(
        seq_lens=[5, 17, 129],
        seq_start_pos=[0, 5, 13],
        slot_ids=[1, 4, 9],
        emit_logit_mask=[1, 0, 1],
        chunk_cap=4096,
        skip_logits=False,
        has_image_tokens=True,
    )
    assert meta["num_seqs"] == 3
    assert meta["total_tokens"] == 151
    assert meta["seq_offset"] == [0, 5, 22]
    assert meta["emit_logit_mask"] == [1, 0, 1]
    assert meta["flags"] == 2
    assert meta["seq_id"][0] == 0 and meta["seq_id"][5] == 1 and meta["seq_id"][22] == 2
    assert meta["tok_in_seq"][22] == 0 and meta["tok_in_seq"][150] == 128

    meta_skip = build_v41_multiseq_meta([5, 6], [0, 0], [0, 1], [1, 1], skip_logits=True)
    assert meta_skip["emit_logit_mask"] == [0, 0]
    assert meta_skip["flags"] == 1

    with pytest.raises(ValueError):
        build_v41_multiseq_meta([5000], [0], [0], chunk_cap=4096)


def test_p8_language_capture_len_last_token_only_and_native_hook():
    lm = LanguageModel.__new__(LanguageModel)
    lm._omlx_drafter = None
    lm._native_metal41_engine = None

    # Guard must allow ONLY when every safety condition holds
    assert lm._safe_last_token_only(
        requested=True, skip_logits=False, capture=False, verify_states=None,
        begin=0, end=64, seq_width=64, kwargs={},
    ) is True
    # Every unsafe condition must block last_token_only slicing
    unsafe_cases = [
        dict(requested=False),
        dict(skip_logits=True),
        dict(capture=True),
        dict(verify_states=[{}]),
        dict(begin=1),
        dict(end=63),
        dict(begin=0, end=1, seq_width=1),
        dict(kwargs={"return_hidden": True}),
        dict(kwargs={"return_final_hidden": True}),
        dict(kwargs={"return_dspark_hidden": True}),
        dict(kwargs={"drafter": object()}),
        dict(kwargs={"capture_layer_ids": [20]}),
        dict(kwargs={"echo": True}),
        dict(kwargs={"prompt_logprobs": 5}),
    ]
    for overrides in unsafe_cases:
        args = dict(
            requested=True, skip_logits=False, capture=False, verify_states=None,
            begin=0, end=64, seq_width=64, kwargs={},
        )
        args.update(overrides)
        assert lm._safe_last_token_only(**args) is False, f"Failed guard for {overrides}"

    lm._omlx_drafter = object()
    assert lm._safe_last_token_only(
        requested=True, skip_logits=False, capture=False, verify_states=None,
        begin=0, end=64, seq_width=64, kwargs={},
    ) is False

    # Verify capture_len decoupling in language.py source
    src = inspect.getsource(LanguageModel._forward)
    assert "capture_len = end - begin" in src
    assert "[captured[i][:, -capture_len:]" in src
    assert "logits.shape[1]" not in src.split("if capture:")[-1]

    # Verify native Metal 4.1 engine entry hook & resident_bytes
    calls = []

    class FakeNativeEngine:
        def resident_bytes(self):
            return 432 * (1024**3)

        def forward_multiseq_prefill(self, input_ids, multiseq_meta, cache=None, **kw):
            calls.append(("multiseq", input_ids.shape, multiseq_meta["num_seqs"], kw))
            return mx.zeros((multiseq_meta["num_seqs"], 1, 16), mx.float32)

    lm.set_native_metal41_engine(FakeNativeEngine())
    assert lm.native_metal41_resident_bytes() == 432 * (1024**3)
    meta = build_v41_multiseq_meta([4, 5], [0, 0], [0, 1])
    out = lm.forward_multiseq_prefill(mx.zeros((1, 9), mx.int32), meta, skip_logits=False)
    assert out.shape == (2, 1, 16)
    assert calls[0][0] == "multiseq" and calls[0][2] == 2


def test_p8_scheduler_memory_enforcer_and_preeval_invariants():
    # 1. _eval_generation_batch_cache skips native BatchedV41StatePool handles
    native_cache = SimpleNamespace(_v41_native_statepool=True, state=[mx.ones((4,))])
    mlx_cache = SimpleNamespace(_v41_native_statepool=False, state=[mx.ones((4,)) + mx.ones((4,))])
    bg = SimpleNamespace(_generation_batch=SimpleNamespace(prompt_cache=[native_cache, mlx_cache]))
    assert _eval_generation_batch_cache(bg) == 1

    # 2. _supports_skip_lm_head / _supports_skip_logits & _current_usage_bytes native integration
    sched = object.__new__(Scheduler)

    class FakeV41Model:
        model_type = "deepseek_v41"
        supports_skip_lm_head = True

        def __call__(self, x, skip_lm_head=False, skip_logits=False):
            return x

        def native_metal41_resident_bytes(self):
            return 8 * (1024**3)

    sched.model = FakeV41Model()
    sched.config = SimpleNamespace(model_name="DeepSeek-V4.1-Flash-1214", prefill_step_size=2048)
    sched._last_mlx_active_memory_bytes = 1024
    sched._last_mlx_cache_memory_bytes = 0
    sched._prefill_chunk_pool = None
    sched._hot_cache_cpu_bytes = lambda: 0
    assert sched._supports_skip_lm_head() is True
    assert sched._supports_skip_logits() is True
    assert sched._is_deepseek_v41_model() is True
    assert sched._native_v41_resident_bytes() == 8 * (1024**3)

    # _unowned_pool_bytes preserves _prefill_chunk_pool across same-width chunks without _clear_cache()
    u1 = sched._unowned_pool_bytes(4096, pre_pool=0, post_pool=512 * 1024**2)
    assert u1 == 0
    assert sched._prefill_chunk_pool == (512 * 1024**2, 4096)
    u2 = sched._unowned_pool_bytes(4096, pre_pool=512 * 1024**2, post_pool=640 * 1024**2)
    assert u2 == 0
    assert sched._prefill_chunk_pool == (640 * 1024**2, 4096)

    # Verify pre-eval before _store_cache_executor (scheduler.py:15457-15487) is intact
    # and 64-step cadence is gated on _is_deepseek_v41_model() (non-V4.1 models keep token-counted cadence)
    sched_text = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
    assert "mx.eval(*pre_eval_arrays)" in sched_text
    assert "_steps_since_clear_cache" in sched_text
    assert "_steps_since_kv_cache_eval" in sched_text
    assert "if self._is_deepseek_v41_model():" in sched_text
    assert "_tokens_since_clear_cache >= 1024" in sched_text
    assert "_tokens_since_kv_cache_eval >= kv_eval_interval" in sched_text

    non_v41 = object.__new__(Scheduler)
    non_v41.model = SimpleNamespace(model_type="qwen3")
    non_v41.config = SimpleNamespace(model_name="Qwen3-32B")
    assert non_v41._is_deepseek_v41_model() is False


def test_p8_server_sse_all_5_invariants_and_zero_per_token_ensure_future():
    async def _run_all():
        # Invariant 1 + Zero per-token asyncio.ensure_future on fast 200-token stream
        ensure_calls = 0
        orig_ensure = asyncio.ensure_future

        def counting_ensure(*args, **kwargs):
            nonlocal ensure_calls
            ensure_calls += 1
            return orig_ensure(*args, **kwargs)

        async def fast_gen():
            for i in range(200):
                yield f"data: tok{i}\n\n"

        class ReqNeverDisconnect:
            def __init__(self):
                self.checks = 0

            async def is_disconnected(self):
                self.checks += 1
                return False

        req_fast = ReqNeverDisconnect()
        with patch("omlx.server.asyncio.ensure_future", side_effect=counting_ensure):
            out = []
            async for chunk in _with_sse_keepalive(
                fast_gen(), http_request=req_fast, interval=1.0, disconnect_poll=0.05
            ):
                out.append(chunk)
        assert out[0] == ": keep-alive\n\n"  # Invariant 1: immediate initial keepalive
        assert len(out) == 201
        assert ensure_calls == 0, f"Per-token ensure_future must be 0, got {ensure_calls}"

        # Invariant 2: Periodic is_disconnected() aborts fast stream AND closes upstream generator
        closed_fast = False

        async def infinite_fast():
            nonlocal closed_fast
            try:
                i = 0
                while True:
                    await asyncio.sleep(0.005)
                    yield f"data: {i}\n\n"
                    i += 1
            finally:
                closed_fast = True

        class ReqDisconnectAfter:
            def __init__(self):
                self.t0 = time.monotonic()

            async def is_disconnected(self):
                return (time.monotonic() - self.t0) >= 0.04

        chunks_disc = []
        async for chunk in _with_sse_keepalive(
            infinite_fast(),
            http_request=ReqDisconnectAfter(),
            interval=1.0,
            disconnect_poll=0.02,
        ):
            chunks_disc.append(chunk)
        assert closed_fast is True
        assert len(chunks_disc) >= 2

        # Invariant 3: Pre-TTFT AND mid-stream slow-stall keepalive
        async def stalled_gen():
            await asyncio.sleep(0.06)  # pre-TTFT stall
            yield "data: first\n\n"
            await asyncio.sleep(0.06)  # mid-stream stall
            yield "data: second\n\n"

        out_stall = []
        async for chunk in _with_sse_keepalive(
            stalled_gen(),
            http_request=ReqNeverDisconnect(),
            interval=0.025,
            disconnect_poll=0.015,
        ):
            out_stall.append(chunk)
        assert out_stall.count(": keep-alive\n\n") >= 3  # initial + pre-TTFT + mid-stream
        assert "data: first\n\n" in out_stall and "data: second\n\n" in out_stall

        # Invariant 4: SSE error JSON + [DONE] framing (both generic & PrefillMemoryExceededError)
        async def err_gen():
            yield "data: ok\n\n"
            raise RuntimeError("boom-p8")

        out_err = []
        async for chunk in _with_sse_keepalive(err_gen(), interval=1.0, disconnect_poll=0.5):
            out_err.append(chunk)
        assert out_err[-1] == "data: [DONE]\n\n"
        err_payload = json.loads(out_err[-2].removeprefix("data: ").strip())
        assert err_payload["error"]["message"] == "boom-p8"
        assert err_payload["error"]["type"] == "server_error"

        async def mem_err_gen():
            if False:
                yield ""
            raise PrefillMemoryExceededError(
                current_bytes=450 * 1024**3,
                limit_bytes=440 * 1024**3,
                estimated_bytes=20 * 1024**3,
            )

        out_merr = []
        async for chunk in _with_sse_keepalive(mem_err_gen(), interval=1.0, disconnect_poll=0.5):
            out_merr.append(chunk)
        assert out_merr[-1] == "data: [DONE]\n\n"
        merr_payload = json.loads(out_merr[-2].removeprefix("data: ").strip())
        assert "error" in merr_payload

        # Invariant 5: Shielded anyio.CancelScope cleanup completes aclose() under outer cancellation
        cleanup_completed = False

        async def slow_cleanup_gen():
            nonlocal cleanup_completed
            try:
                yield "data: one\n\n"
                await asyncio.sleep(10.0)
            finally:
                await asyncio.sleep(0.02)
                cleanup_completed = True

        with anyio.CancelScope() as outer_scope:
            ait_wrap = _with_sse_keepalive(
                slow_cleanup_gen(), interval=1.0, disconnect_poll=0.5
            )
            first_ka = await ait_wrap.__anext__()
            first_tok = await ait_wrap.__anext__()
            assert first_ka == ": keep-alive\n\n" and first_tok == "data: one\n\n"
            outer_scope.cancel()
            await ait_wrap.aclose()
        assert cleanup_completed is True

    asyncio.run(_run_all())
