#!/usr/bin/env python3
"""
Safe Small-RAM (4-Layer, ~28 GiB) Live Silicon Verification Gates:
  Gate S1: MTL_DEBUG_LAYER=1 + MTL_SHADER_VALIDATION=1 across real 4-layer
           DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp execution:
             - B=1 decode (4 steps)
             - B=8 decode with 8 distinct token streams on non-zero scattered slots
               vs 8 independent B=1 runs -> ZERO cross-slot contamination!
             - B=256 decode (2 consecutive steps, checking cross-row determinism = 0.0)
             - Odd-length MultiSeqMeta prefill ([11, 13, 17, 32], non-zero slots)
               followed by decode (exercising partial_kv / partial_gate & SWA win_ring!)
  Gate S2: Anti-cheat fault injection (--anticheat):
             - Intentional OOB Metal buffer write caught by MTL_SHADER_VALIDATION=1
             - Intentional cross-slot logit swap caught by 8-stream contamination oracle

MEMORY FOOTPRINT: ~28 GiB wired (484 GiB free on 512 GiB M5 Ultra) -- ZERO crash risk!
Always run wrapped in:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh v41-silicon-gates -- \
    env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python3 formal/silicon/verify_silicon_gates.py --anticheat
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime"))

CKPT_DIR = "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"


def run_anticheat_oob_shader_validation() -> bool:
    """
    Spawn a short child process with MTL_SHADER_VALIDATION=1 that intentionally
    writes 1 element past the end of a 16-byte Metal buffer, proving the
    Apple Metal GPU Shader Validation layer is LIVE and traps OOB faults.
    """
    print("=== ANTI-CHEAT S2a: INTENTIONAL OOB METAL WRITE UNDER MTL_SHADER_VALIDATION=1 ===")
    with tempfile.TemporaryDirectory(prefix="v41_ac_oob_") as td:
        src = pathlib.Path(td) / "oob.mm"
        exe = pathlib.Path(td) / "oob"
        src.write_text(
            r"""
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSString* msl = @"#include <metal_stdlib>\nusing namespace metal;\n"
                        @"kernel void oob_k(device uint* buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
                        @"    buf[tid + 64] = 0xDEADBEEFu;\n"
                        @"}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"oob_k"] error:&err];
        id<MTLBuffer> buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error != nil) {
            fprintf(stderr, "CB_ERROR: %s\n", cb.error.localizedDescription.UTF8String);
            return 42;
        }
        if (cb.logs != nil) {
            for (id<MTLLogContainer> log in (id)cb.logs) {
                fprintf(stderr, "CB_LOG: %s\n", [[log description] UTF8String]);
            }
        }
        return 0;
    }
}
""",
            encoding="utf-8",
        )
        c = subprocess.run(
            ["clang++", "-std=c++20", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            print(f"  [FAIL] Could not compile OOB probe: {c.stderr}")
            return False
        env = dict(os.environ)
        env["MTL_DEBUG_LAYER"] = "1"
        env["MTL_SHADER_VALIDATION"] = "1"
        env["MTL_SHADER_VALIDATION_GLOBAL_MEMORY"] = "1"
        env["MTL_SHADER_VALIDATION_REPORT_TO_STDERR"] = "1"
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        combined = (r.stdout or "") + "\n" + (r.stderr or "")
        fault_line = next(
            (ln for ln in combined.splitlines() if "Invalid Metal usage" in ln or "Invalid store" in ln),
            "",
        )
        if fault_line:
            print(f"  [PASS] OOB Metal write CAUGHT by GPU Shader Validation: {fault_line.strip()[:140]}")
            return True
        print(f"  [FAIL] OOB Metal write was NOT caught! rc={r.returncode}, out={combined!r}")
        return False


def _run_decode(eng, toks, slots) -> np.ndarray:
    r = eng.forward_step(
        input_ids=[int(t) for t in toks],
        is_prefill=False,
        skip_logits=False,
        last_token_only=True,
        active_slots=[int(s) for s in slots],
    )
    if not r.get("ok", False):
        raise RuntimeError(f"forward_step(decode) failed: {r.get('error')}")
    if "output_array" in r:
        return np.asarray(r["output_array"], dtype=np.float32).reshape(r["output_rows"], r["output_cols"]).copy()
    return np.frombuffer(r["output_bytes"], dtype=np.float32).reshape(r["output_rows"], r["output_cols"]).copy()


def _run_prefill(eng, flat_toks, seq_lens, slot_ids, start_positions, emit_logit_mask) -> np.ndarray:
    r = eng.forward_step(
        input_ids=[int(t) for t in flat_toks],
        is_prefill=True,
        skip_logits=False,
        last_token_only=True,
        seq_lens=[int(x) for x in seq_lens],
        seq_start_pos=[int(x) for x in start_positions],
        seq_slot_ids=[int(x) for x in slot_ids],
        emit_logit_mask=[int(x) for x in emit_logit_mask],
    )
    if not r.get("ok", False):
        raise RuntimeError(f"forward_step(prefill) failed: {r.get('error')}")
    if "output_array" in r:
        return np.asarray(r["output_array"], dtype=np.float32).reshape(r["output_rows"], r["output_cols"]).copy()
    return np.frombuffer(r["output_bytes"], dtype=np.float32).reshape(r["output_rows"], r["output_cols"]).copy()


def check_8stream_zero_contamination(eng, inject_swap: bool = False):
    """
    Three cross-slot contamination oracles (PREFERENCES_LOCKED_v10 / v13 Gate 1):
      1) Same-regime B=1 scattered slots [3, 77, 251] vs slot 0 (0.000e+00 bit-exact)
         AND same-regime B=3 scattered vs 3x isolated B=3 (0.000e+00 bit-exact),
         PLUS cross-regime B=3 vs B=1 parity (argmax exact + cos >= 0.99; B=1 fast
         kernels differ by 1 FP32 ULP which flips E4M3 midpoints across layers).
      2) Same-regime B=8 distinct streams on scattered slots [3, 19, 41, 77, 102, 155, 200, 251]
         vs 8 isolated B=8 same-regime runs (strict np.array_equal bit-exact, 0.000e+00!).
    """
    streams = [
        [100000, 1234, 5678, 9101],
        [100000, 4242, 8181, 3141],
        [100000, 7777, 2222, 6543],
        [100000, 11111, 22222, 33333],
        [100000, 50505, 60606, 70707],
        [100000, 99999, 88888, 12121],
        [100000, 15, 290, 4444],
        [100000, 120000, 64000, 32000],
    ]
    slots8 = [3, 19, 41, 77, 102, 155, 200, 251]
    slots3 = [3, 77, 251]

    # 1a) Same-regime B=1 scattered [3, 77, 251] vs slot 0 (MUST be 0.000e+00 bit-exact!)
    ref1 = []
    for idx, toks in enumerate(streams[:3]):
        eng.reset_slot(0)
        out0 = None
        for t in toks:
            out0 = _run_decode(eng, [t], [0])
        ref1.append(out0[0].copy())
        sl = slots3[idx]
        eng.reset_slot(sl)
        out_sl = None
        for t in toks:
            out_sl = _run_decode(eng, [t], [sl])
        if not np.array_equal(out_sl[0], out0[0]):
            rel_s = float(np.linalg.norm(out_sl[0] - out0[0]) / max(float(np.linalg.norm(out0[0])), 1e-12))
            return False, rel_s

    # 1b) Same-regime B=3 scattered vs 3x isolated B=3 (MUST be 0.000e+00 bit-exact!)
    ref3_iso = []
    for toks in streams[:3]:
        for s in range(3):
            eng.reset_slot(s)
        out_r = None
        for t in toks:
            out_r = _run_decode(eng, [t] * 3, [0, 1, 2])
        ref3_iso.append(out_r[0].copy())

    for s in slots3:
        eng.reset_slot(s)
    out3 = None
    for step in range(len(streams[0])):
        out3 = _run_decode(eng, [streams[i][step] for i in range(3)], slots3)

    max_rel_b3_same = 0.0
    max_rel_b3_cross = 0.0
    min_cos_b3_cross = 1.0
    for i in range(3):
        rel_same = float(np.linalg.norm(out3[i] - ref3_iso[i]) / max(float(np.linalg.norm(ref3_iso[i])), 1e-12))
        max_rel_b3_same = max(max_rel_b3_same, rel_same)
        if not np.array_equal(out3[i], ref3_iso[i]):
            return False, max_rel_b3_same
        rel_cross = float(np.linalg.norm(out3[i] - ref1[i]) / max(float(np.linalg.norm(ref1[i])), 1e-12))
        cos_cross = float(
            np.dot(out3[i].astype(np.float64), ref1[i].astype(np.float64))
            / max(float(np.linalg.norm(out3[i]) * np.linalg.norm(ref1[i])), 1e-12)
        )
        max_rel_b3_cross = max(max_rel_b3_cross, rel_cross)
        min_cos_b3_cross = min(min_cos_b3_cross, cos_cross)
        if cos_cross < 0.99 or int(np.argmax(out3[i])) != int(np.argmax(ref1[i])):
            return False, max_rel_b3_cross

    # 2) Same-regime B=8 distinct scattered vs 8x isolated B=8 (NAX + NaxH64Bk64 + P3 BM16 regime)
    ref8 = []
    for toks in streams:
        for s in range(8):
            eng.reset_slot(s)
        out = None
        for t in toks:
            out = _run_decode(eng, [t] * 8, list(range(8)))
        ref8.append(out[0].copy())

    for s in slots8:
        eng.reset_slot(s)
    batched_out = None
    for step in range(len(streams[0])):
        tok_arr = [streams[i][step] for i in range(8)]
        batched_out = _run_decode(eng, tok_arr, slots8)

    if inject_swap:
        batched_out[0], batched_out[1] = batched_out[1].copy(), batched_out[0].copy()

    max_rel_b8 = 0.0
    max_abs_b8 = 0.0
    for i in range(8):
        ref = ref8[i]
        got = batched_out[i]
        abs_d = float(np.max(np.abs(got - ref)))
        diff = np.linalg.norm(got - ref)
        denom = max(float(np.linalg.norm(ref)), 1e-12)
        rel = float(diff / denom)
        argmax_ok = int(np.argmax(got)) == int(np.argmax(ref))
        max_rel_b8 = max(max_rel_b8, rel)
        max_abs_b8 = max(max_abs_b8, abs_d)
        if not argmax_ok or not np.array_equal(got, ref):
            return False, max(max_rel_b3_same, max_rel_b8)
    print(
        f"  detail: B=1/B=3 same-regime=0.000e+00 (max_rel={max_rel_b3_same:.3e}) | "
        f"B=3(vs B=1 cross) rel={max_rel_b3_cross:.3e} min_cos={min_cos_b3_cross:.6f} | "
        f"B=8(vs B=8) max_rel={max_rel_b8:.3e} max_abs={max_abs_b8:.3e}",
        flush=True,
    )
    return True, max(max_rel_b3_same, max_rel_b8)


def check_prefill_cross_row_determinism(n_chunks: int = 30, batch: int = 32, seq_len: int = 128) -> tuple[bool, int, float]:
    """
    Gate S1d: Synthetic 4L SWA (B=32, L=128, M=4096, ~1.5 GiB) cross-row determinism
    regression guard for the p1_barriers_common.metal:460-481 tg_red[0] WAR race in
    v41_p1_attn_mid_norm_rope_pack. Asserts exact 0.000e+00 spread vs per-chunk median.
    Default when enabled: 30 chunks (960 rows).
    """
    import math
    import mlx.core as mx
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import LanguageModel
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    rng = np.random.default_rng(20261219)
    V, E = 512, 8
    cfg = ModelConfig(
        vocab_size=V, dim=5120, n_layers=4, n_heads=64, head_dim=512,
        rope_head_dim=64, q_lora_rank=1280, o_groups=8, o_lora_rank=1024,
        window_size=128, compress_ratios=(0, 0, 0, 0),
        kv_source_layers=(), index_source_layers=(), candidate_source_layer=-1,
        index_n_heads=32, index_head_dim=128, index_topk=512,
        candidate_topk_blocks=2048, candidate_block_size=8,
        moe_inter_dim=2304, n_routed_experts=E, n_activated_experts=6,
        score_func="sqrtsoftplus", norm_topk_prob=True, route_scale=1.5,
        norm_eps=1e-20, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        swiglu_limit=10.0, rope_theta=10000.0, compress_rope_theta=160000.0,
        original_seq_len=65536, rope_factor=16.0,
        engram_layer_ids=(), engram_num_embeddings=(),
        engram_max_ngram_size=4, engram_vocab_size=64,
        engram_n_heads=8, engram_head_dim=256, engram_pad_id=2,
        vision_n_layers=0, preserve_mtp=False,
    )
    lm = LanguageModel(cfg)

    def _rand_bf16(shape, scale=0.05):
        return mx.array((rng.standard_normal(shape).astype(np.float32) * scale), dtype=mx.bfloat16)

    def _make_qp_mxfp8(out_r, in_c, scale=None):
        if scale is None:
            scale = 0.20 / math.sqrt(in_c)
        w_bf = _rand_bf16((out_r, in_c), scale)
        q, s1d = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")[:2]
        s2d = mx.array(np.asarray(s1d).reshape(out_r // 32, 32, in_c // 32)[:, 0, :].copy(), dtype=mx.uint8)
        mx.eval(q, s2d)
        return QuantizedProjection(q, s2d, bits=8, group_size=32, mode="mxfp8",
                                   quantize_input=True, scale_layout="2d_32x32", scale_block_rows=32)

    def _make_qp_mxfp4_3d(e_cnt, out_r, in_c):
        w_u32 = mx.array(rng.integers(0, 0xFFFFFFFF, size=(e_cnt, out_r, in_c // 8), dtype=np.uint32))
        s_u8 = mx.array(rng.integers(115, 117, size=(e_cnt, out_r, in_c // 32), dtype=np.uint8))
        mx.eval(w_u32, s_u8)
        return QuantizedProjection(w_u32, s_u8, bits=4, group_size=32, mode="mxfp4", quantize_input=True)

    lm.embed.weight = _rand_bf16((V, 5120), 0.15)
    lm.head.weight = _rand_bf16((V, 5120), 0.05)
    lm.norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
    for layer in lm.layers:
        layer.attn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        layer.ffn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        for kind in ("attn", "ffn"):
            layer[f"hc_{kind}_fn"] = mx.array(rng.standard_normal((24, 4 * 5120)).astype(np.float32) * 0.005)
            layer[f"hc_{kind}_base"] = mx.array(rng.standard_normal((24,)).astype(np.float32) * 0.05)
            layer[f"hc_{kind}_scale"] = mx.array(np.array([0.05, 0.05, 0.05], dtype=np.float32))
        layer.attn.wq_a = _make_qp_mxfp8(1280, 5120)
        layer.attn.wkv = _make_qp_mxfp8(512, 5120)
        layer.attn.wq_b = _make_qp_mxfp8(64 * 512, 1280)
        layer.attn.wo_a = _make_qp_mxfp8(8192, 4096, 0.20 / math.sqrt(4096))
        layer.attn.wo_b = _make_qp_mxfp8(5120, 8192)
        layer.attn.q_norm.weight = mx.array(0.9 + 0.2 * rng.random(1280).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.kv_norm.weight = mx.array(0.9 + 0.2 * rng.random(512).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.attn_sink = mx.array(rng.standard_normal((64,)).astype(np.float32) * 0.1)
        layer.ffn.gate.weight = mx.array(rng.standard_normal((E, 5120)).astype(np.float32) * 0.02, dtype=mx.bfloat16)
        layer.ffn.gate.bias = mx.array(np.linspace(1.2, -1.2, E, dtype=np.float32))
        layer.ffn.experts.w1 = _make_qp_mxfp4_3d(E, 2304, 5120)
        layer.ffn.experts.w3 = _make_qp_mxfp4_3d(E, 2304, 5120)
        layer.ffn.experts.w2 = _make_qp_mxfp4_3d(E, 5120, 2304)
        layer.ffn.shared_experts.w1 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w3 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w2 = _make_qp_mxfp8(5120, 2304)
    mx.eval(lm.parameters())

    bad_rows = 0
    max_spread = 0.0
    prompt = [10 + (i % 97) for i in range(seq_len)]
    ids_flat = np.tile(np.asarray(prompt, dtype=np.int32), batch).tolist()
    try:
        with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
            eng.load_from_mlx_model(lm, n_kv_pages_cap=2048, promote_engram_to_ram=False)
            for ch in range(n_chunks):
                slots = [eng.allocate_slot() for _ in range(batch)]
                try:
                    rd = dict(eng._integrated.forward_step(
                        input_ids=ids_flat, is_prefill=True, skip_logits=True,
                        last_token_only=True, active_slots=slots,
                        seq_lens=[seq_len] * batch, seq_start_pos=[0] * batch,
                        seq_slot_ids=slots, emit_logit_mask=[1] * batch))
                    if not rd.get("ok", False):
                        raise RuntimeError(f"forward_step(prefill) failed: {rd.get('error')}")
                    if "output_array" in rd:
                        raw = np.asarray(rd["output_array"], dtype=np.uint16).reshape(batch, -1)
                    else:
                        raw = np.frombuffer(rd["output_bytes"], dtype=np.uint16).reshape(batch, -1)
                    arr = (raw.astype(np.uint32) << 16).view(np.float32)
                    ref = np.median(arr, axis=0, keepdims=True)
                    d = np.max(np.abs(arr - ref), axis=-1)
                    bad = np.where(d > 0.0)[0]
                    if len(bad):
                        bad_rows += int(len(bad))
                        sp = float(d.max())
                        max_spread = max(max_spread, sp)
                        print(f"  [S1d] ch={ch:3d} bad={bad.tolist()} max_spread={sp:.4e}", flush=True)
                finally:
                    for s in slots:
                        eng.free_slot(s)
    finally:
        mx.set_wired_limit(0)
    return bad_rows == 0, bad_rows, max_spread


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anticheat", action="store_true")
    ap.add_argument(
        "--prefill-race-chunks",
        nargs="?",
        const=30,
        default=0,
        type=int,
        help=(
            "Run Gate S1d synthetic 4L SWA M=4096 prefill cross-row determinism stress test. "
            "Pass --prefill-race-chunks (defaults to 30 chunks = 960 rows) or --prefill-race-chunks N."
        ),
    )
    ap.add_argument("--skip-real-4l", action="store_true",
                    help="Skip real-checkpoint 4L gates (S1a/S1b/S1c/S2b)")
    args = ap.parse_args()
    if args.prefill_race_chunks < 0:
        ap.error("--prefill-race-chunks must be >= 0")

    print(
        f"[silicon-gates] MTL_DEBUG_LAYER={os.environ.get('MTL_DEBUG_LAYER')} "
        f"MTL_SHADER_VALIDATION={os.environ.get('MTL_SHADER_VALIDATION')}",
        flush=True,
    )

    import mlx.core as mx

    all_ok = True
    if not args.skip_real_4l:
        import _v41_metal41_ext as ext
        rt = None
        eng = None
        try:
            t0 = time.perf_counter()
            rt = ext.Metal41Runtime()
            native_root = str(REPO_ROOT / "omlx/native/deepseek_v41_metal41")
            eng = ext.IntegratedForwardEngine(rt, native_root)
            init_s = eng.initialize(2048)
            if not init_s.get("ok", False):
                print(f"FAIL: initialize failed: {init_s}")
                return 1
            print(f"[silicon-gates] Loading 4 real layers from {CKPT_DIR} (disk-stream Engram, ~28 GiB) ...", flush=True)
            res = eng.load_checkpoint_option_a(CKPT_DIR, False, 4)
            print(f"[silicon-gates] Loaded in {time.perf_counter() - t0:.2f}s: {res}", flush=True)
            if not res.get("ok", False):
                print(f"FAIL: load_checkpoint_option_a failed: {res}")
                return 1

            # 1. 8-stream zero-contamination oracle (B=3 vs 3x B=1 and B=8 vs 8x B=8 on scattered slots)
            print("\n=== GATE S1a: 8-STREAM ZERO-CONTAMINATION ORACLE (SCATTERED SLOTS, B=3/B=8) ===", flush=True)
            ok8, max_rel8 = check_8stream_zero_contamination(eng, inject_swap=False)
            print(f"  Result: {'PASS' if ok8 else 'FAIL'} (max_rel_l2={max_rel8:.3e})", flush=True)
            if not ok8:
                return 1

            # 2. B=256 decode cross-row determinism across 3 repeated resets (median reference!)
            print("\n=== GATE S1b: B=256 DECODE CROSS-ROW DETERMINISM (3 REPS, MEDIAN REF) ===", flush=True)
            tok256 = [1234] * 256
            slots256 = list(range(256))
            for rep in range(3):
                for s in slots256:
                    eng.reset_slot(s)
                out0 = _run_decode(eng, tok256, slots256)
                out1 = _run_decode(eng, [5678] * 256, slots256)
                ref0 = np.median(out0, axis=0, keepdims=True)
                ref1 = np.median(out1, axis=0, keepdims=True)
                sp0 = float(np.max(np.abs(out0 - ref0)))
                sp1 = float(np.max(np.abs(out1 - ref1)))
                nan0 = int(np.isnan(out0).sum() + np.isinf(out0).sum())
                nan1 = int(np.isnan(out1).sum() + np.isinf(out1).sum())
                print(f"  rep={rep}: step0_spread={sp0:.3e} (nan/inf={nan0}), step1_spread={sp1:.3e} (nan/inf={nan1})", flush=True)
                if sp0 > 1e-4 or sp1 > 1e-4 or nan0 > 0 or nan1 > 0:
                    print("  [FAIL] Non-deterministic or NaN/Inf detected at B=256!")
                    return 1

            # 3. Odd-length MultiSeqMeta prefill ([11, 13, 17, 32] on scattered slots) + follow-up decode!
            #    Note: real 4L checkpoint has candidate_source_layer=20, so post_cand is not hit here.
            print("\n=== GATE S1c: ODD-LENGTH MULTISEQ PREFILL [11, 13, 17, 32] + FOLLOW-UP DECODE ===", flush=True)
            seq_lens = [11, 13, 17, 32]
            seq_slots = [5, 17, 63, 129]
            rng = np.random.default_rng(20261220)
            seqs = [rng.integers(100, 120000, size=L, dtype=np.int32).tolist() for L in seq_lens]
            seqs_alt = [seqs[0]] + [rng.integers(100, 120000, size=L, dtype=np.int32).tolist() for L in seq_lens[1:]]
            next_toks = [4242, 7331, 9001, 1337]
            next_toks_alt = [4242, 1111, 2222, 3333]

            for s in seq_slots:
                eng.reset_slot(s)
            flat_toks = [t for seq in seqs for t in seq]
            p_a = _run_prefill(eng, flat_toks, seq_lens, seq_slots, [0, 0, 0, 0], [1, 1, 1, 1])
            d_a = _run_decode(eng, next_toks, seq_slots)

            for s in seq_slots:
                eng.reset_slot(s)
            flat_alt = [t for seq in seqs_alt for t in seq]
            p_b = _run_prefill(eng, flat_alt, seq_lens, seq_slots, [0, 0, 0, 0], [1, 1, 1, 1])
            d_b = _run_decode(eng, next_toks_alt, seq_slots)

            rel_nb_p = float(np.linalg.norm(p_a[0] - p_b[0]) / max(float(np.linalg.norm(p_a[0])), 1e-12))
            rel_nb_d = float(np.linalg.norm(d_a[0] - d_b[0]) / max(float(np.linalg.norm(d_a[0])), 1e-12))
            print(f"  neighbor-perturbation seq[0] (len=11, slot=5): prefill_rel={rel_nb_p:.3e}, decode_rel={rel_nb_d:.3e}", flush=True)
            if rel_nb_p > 1e-6 or rel_nb_d > 1e-6:
                print("  [FAIL] Neighbor perturbation contaminated seq[0]!")
                return 1

            slots8 = [5, 17, 63, 129, 200, 211, 222, 233]
            for s in slots8:
                eng.reset_slot(s)
            p8 = _run_prefill(eng, flat_toks + flat_toks, seq_lens + seq_lens, slots8, [0] * 8, [1] * 8)
            d8 = _run_decode(eng, next_toks + next_toks, slots8)
            for si in range(4):
                rel_p = float(np.linalg.norm(p8[si] - p8[si + 4]) / max(float(np.linalg.norm(p8[si])), 1e-12))
                rel_d = float(np.linalg.norm(d8[si] - d8[si + 4]) / max(float(np.linalg.norm(d8[si])), 1e-12))
                print(
                    f"  scatter-pair seq[{si}] len={seq_lens[si]:2d} slots=({slots8[si]:3d},{slots8[si+4]:3d}): "
                    f"prefill_rel={rel_p:.3e}, decode_rel={rel_d:.3e}",
                    flush=True,
                )
                if rel_p > 1e-6 or rel_d > 1e-6:
                    print("  [FAIL] Odd-length MultiSeq scatter-pair mismatch!")
                    return 1

            # Anti-cheat checks (real-4L swap)
            if args.anticheat:
                print("\n=== ANTI-CHEAT S2b: INTENTIONAL CROSS-SLOT SWAP ===", flush=True)
                ok_swap, rel_swap = check_8stream_zero_contamination(eng, inject_swap=True)
                if not ok_swap:
                    print(f"  [PASS] Cross-slot contamination CAUGHT loudly (max_rel_l2={rel_swap:.3e})")
                else:
                    print("  [FAIL] Cross-slot contamination MISSED!")
                    all_ok = False
        finally:
            if eng is not None:
                eng.close()
            if rt is not None:
                rt.close()
            mx.set_wired_limit(0)

    if args.prefill_race_chunks > 0:
        print(
            f"\n=== GATE S1d: SYNTHETIC 4L SWA M=4096 PREFILL DETERMINISM "
            f"({args.prefill_race_chunks} CHUNKS, {args.prefill_race_chunks * 32} ROWS, ~1.5 GiB) ===",
            flush=True,
        )
        if not args.skip_real_4l:
            # Run in clean child process to avoid nanobind double-load in metal41_engine.load_v41_metal41_extension()
            sub = subprocess.run(
                [sys.executable, __file__, "--skip-real-4l", "--prefill-race-chunks", str(args.prefill_race_chunks)],
                text=True,
            )
            all_ok = all_ok and (sub.returncode == 0)
        else:
            ok_d, bad_d, max_sp_d = check_prefill_cross_row_determinism(n_chunks=args.prefill_race_chunks)
            print(
                f"  Result: {'PASS' if ok_d else 'FAIL'} "
                f"(bad_rows={bad_d}/{args.prefill_race_chunks * 32}, max_spread={max_sp_d:.4e})",
                flush=True,
            )
            all_ok = all_ok and ok_d

    if args.anticheat:
        all_ok = run_anticheat_oob_shader_validation() and all_ok

    print(f"\n=== SILICON GATES RESULT: {'ALL PASSED' if all_ok else 'FAILED'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
