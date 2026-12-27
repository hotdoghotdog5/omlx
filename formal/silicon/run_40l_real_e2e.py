#!/usr/bin/env python3
"""Full 40-Layer Real oQ4e-ngram-mtp Native Metal 4.1 Validation Suite:
- Option A unpacked direct .safetensors load (16T F_NOCACHE pread + 36T NEON pack-on-load)
- Verify preserve_mtp=False skips MTP tensors + Peak host RSS (DEV-09) + ResidencyArena <= 25 sets
- Full 40-layer parity vs W0-ORACLE v2 saved golden .npy (B=1 30 steps, M=2048 prefill, B=8/32/256 batched)
- Warm vs Cold DiskStreamEngramReader latency + vm_stat page-fault telemetry
- B=256 start=128 vs start=8192 timing
- Real E2E Disk-Streamed Engram vs RAM ECF4_BitPack A/B + 100% real L1/L14 ECF4 packed footprint (Sets <= 23 GiB!)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx
import numpy as np

MODEL_PATH = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
ORACLE_ROOT = Path("/Users/omlx/dsp41-dspine/omlx-085/.unbounded-pillars/probes/wave0_gates")
ORACLE_NPY = ORACLE_ROOT / "oracle_npy"
ORACLE_JSON = ORACLE_ROOT / "w0_oracle_and_b256_results.json"
DEFAULT_OUT_JSON = Path("/tmp/v41_40l_e2e_results.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _extract_f32_output(res: dict, rows: int) -> np.ndarray:
    """Read zero-copy output_array (preferred) with fallback to legacy output_bytes."""
    if "output_array" in res:
        return np.asarray(res["output_array"], dtype=np.float32).reshape(rows, -1)
    return np.frombuffer(res["output_bytes"], dtype=np.float32).reshape(rows, -1)


def get_rss_gib() -> tuple[float, float]:
    # macOS ru_maxrss is in bytes!
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        cur_gib = float(out) / (1024.0 ** 2)
    except Exception:
        cur_gib = peak_gib
    return cur_gib, peak_gib


def get_vm_stat() -> dict[str, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    d: dict[str, int] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().rstrip(".")
        if v.isdigit():
            d[k.strip()] = int(v)
    return d


def build_diverse_prompts(tokenizer, count: int, prompt_len: int = 128) -> list[list[int]]:
    seeds = [
        "Explain the thermodynamics of black hole Hawking radiation and information paradox resolution via Page curves in quantum gravity.",
        "Write a lock-free multi-producer single-consumer ring buffer in C++23 with acquire-release memory ordering and cache-line padding.",
        "Analyze the fiscal and monetary policy transmission mechanisms during liquidity traps under zero lower bound interest rates.",
        "Describe the biochemistry of ATP synthase rotational catalysis across the inner mitochondrial membrane proton gradient.",
        "Compare the Metal 4.1 SIMD-group matrix instructions on Apple Silicon with NVIDIA Hopper WGMMA warp-group tensor pipelines.",
        "Discuss the historical evolution of maritime navigation from astrolabes and dead reckoning to marine chronometers and sextants.",
        "Derive the Kalman filter optimal gain matrix for linear Gaussian state-space systems with correlated measurement noise.",
        "Design a distributed Raft consensus log compaction algorithm with snapshot streaming and linearizable read-index optimization.",
        "Explain protein folding energy landscapes, Levinthal's paradox, and kinetic trapping in chaperonin-assisted folding pathways.",
        "Formulate the Navier-Stokes equations for compressible turbulent boundary layers and eddy-viscosity Reynolds-averaged closures.",
        "Explore Byzantine fault tolerance bounds in partially synchronous networks comparing PBFT, HotStuff, and Tendermint view changes.",
        "Outline compiler register allocation via Chaitin-Briggs graph coloring versus linear scan allocation for SSA intermediate forms.",
        "Summarize orbital mechanics Hohmann transfer delta-v calculations, bi-elliptic transfers, and Oberth effect periapsis burns.",
        "Explain cryptographic pairing-friendly elliptic curves, BLS12-381 Ate pairings, and zero-knowledge KZG polynomial commitments.",
        "Analyze acoustic impedance matching, standing-wave ratios, and Helmholtz resonator damping in architectural concert halls.",
        "Describe seismic P-wave and S-wave shadow zones and how mantle discontinuities reveal Earth's outer liquid iron-nickel core.",
    ]
    out: list[list[int]] = []
    for i in range(count):
        base = f"[Task #{i:03d} | Seed {(i * 2654435761) & 0xFFFF:04x}] " + seeds[i % len(seeds)]
        body = " ".join(
            f"{base} Section {k}: variant {(i * 31 + k * 17) % 997} analysis of {seeds[(i + k) % len(seeds)]}"
            for k in range(1, 10)
        )
        ids = tokenizer.encode(body, add_special_tokens=True)
        while len(ids) < prompt_len:
            ids = ids + ids[1:]
        out.append(ids[:prompt_len])
    return out


def compare_logits(got_f32: np.ndarray, ref_f32: np.ndarray) -> dict:
    g = np.asarray(got_f32, dtype=np.float64).reshape(-1)
    r = np.asarray(ref_f32, dtype=np.float64).reshape(-1)
    got_finite = bool(np.all(np.isfinite(g)))
    ref_finite = bool(np.all(np.isfinite(r)))
    top16_r = [int(x) for x in np.argsort(-r)[:16]]
    if not got_finite or not ref_finite:
        return {
            "got_finite": got_finite,
            "ref_finite": ref_finite,
            "rel_l2": float("inf"),
            "max_abs": float("inf"),
            "cosine_sim": 0.0,
            "got_argmax": -1,
            "ref_argmax": int(top16_r[0]),
            "argmax_match": False,
            "top16_overlap": 0,
            "got_top5_vals": [],
            "ref_top5_vals": [round(float(r[i]), 4) for i in top16_r[:5]],
        }
    diff = g - r
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(r), 1e-12))
    max_abs = float(np.max(np.abs(diff)))
    cos = float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12))
    top16_g = [int(x) for x in np.argsort(-g)[:16]]
    overlap = len(set(top16_g) & set(top16_r))
    return {
        "got_finite": True,
        "ref_finite": True,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cosine_sim": cos,
        "got_argmax": int(top16_g[0]),
        "ref_argmax": int(top16_r[0]),
        "argmax_match": bool(top16_g[0] == top16_r[0]),
        "top16_overlap": int(overlap),
        "got_top5_vals": [round(float(g[i]), 4) for i in top16_g[:5]],
        "ref_top5_vals": [round(float(r[i]), 4) for i in top16_r[:5]],
    }


def stats_ms(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min_ms": round(float(np.min(a)), 3),
        "median_ms": round(float(np.median(a)), 3),
        "mean_ms": round(float(np.mean(a)), 3),
        "p90_ms": round(float(np.percentile(a, 90)), 3),
        "max_ms": round(float(np.max(a)), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Full 40L Real oQ4e-ngram-mtp Native Metal 4.1 Validation Suite")
    ap.add_argument("--promote-engram-ram", action="store_true", help="Opt in to guarded streaming ECF4 RAM promotion A/B")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="Path to write JSON results")
    args = ap.parse_args()
    out_json: Path = args.out_json

    from omlx.patches.deepseek_v41.loading import load
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    oracle = json.loads(ORACLE_JSON.read_text())
    results: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(MODEL_PATH),
    }

    eng: DeepSeekV41Metal41Engine | None = None
    try:
        cur0, peak0 = get_rss_gib()
        log(
            f"Starting Option A 40L load (engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=True) "
            f"| RSS cur={cur0:.2f} peak={peak0:.2f} GiB"
        )
        t0 = time.perf_counter()
        model, processor = load(
            str(MODEL_PATH),
            engram_ssd_offload=True,
            preserve_mtp=False,
            native_metal41_only=True,
        )
        load_s = time.perf_counter() - t0
        tokenizer = processor.tokenizer
        lm = model.language_model
        eng = getattr(model, "_metal41_engine", None)
        assert eng is not None and eng.has_loaded_weights, "Native Metal 4.1 engine must be loaded!"
        cur1, peak1 = get_rss_gib()
        res_stats = eng.residency_stats()
        load_meta = getattr(model, "_metal41_load_result", {})
        log(
            f"Option A 40L LOADED in {load_s:.2f}s | layers={load_meta.get('layers_loaded')} "
            f"c4={load_meta.get('c4_layers')} b2={load_meta.get('b2_layers')} "
            f"mtp_skipped={load_meta.get('mtp_tensors_skipped')} "
            f"resident={res_stats.get('total_allocated_bytes', 0)/1024**3:.2f} GiB "
            f"active_sets={res_stats.get('active_sets_on_queue')} "
            f"max_set={res_stats.get('max_single_set_bytes', 0)/1024**3:.3f} GiB "
            f"RSS cur={cur1:.2f} peak={peak1:.2f} GiB"
        )
        results["option_a_load"] = {
            "load_s": round(load_s, 3),
            "load_meta": load_meta,
            "residency_stats": res_stats,
            "rss_cur_gib": round(cur1, 3),
            "rss_peak_gib": round(peak1, 3),
            "mlx_active_gib": round(mx.get_active_memory() / 1024**3, 4),
        }
        assert int(load_meta.get("layers_loaded", 0)) == 40
        assert int(load_meta.get("mtp_tensors_skipped", 0)) > 0, "preserve_mtp=False must skip MTP tensors!"
        assert int(res_stats.get("active_sets_on_queue", 99)) <= 25
        assert int(res_stats.get("max_single_set_bytes", 1 << 40)) <= 23 * (1024 ** 3)

        # ------------------------------------------------------------------
        # 1. W0-ORACLE v2 Parity: B=1 ctx=128 + 30 greedy decode steps (Disk-Stream Engram)
        # ------------------------------------------------------------------
        log("[1/5] W0-ORACLE v2 B=1 ctx=128 + 30 greedy steps (Disk-Stream Engram)")
        prompt_128 = build_diverse_prompts(tokenizer, 1, 128)[0]
        vm_before_b1 = get_vm_stat()
        cache = lm.make_cache()
        t_pf = time.perf_counter()
        out_pf = lm(mx.array([prompt_128], dtype=mx.int32), cache=cache, last_token_only=True)
        pf_128_ms = (time.perf_counter() - t_pf) * 1000.0
        next_tok = int(mx.argmax(out_pf[0, -1]).item())
        log(f"  Prefill 128 tok: {pf_128_ms:.2f} ms | next_tok={next_tok} | disk_engram_ms={eng.last_disk_engram_ms:.3f}")

        golden_tokens_ref = oracle["w0_oracle"]["b1_ctx128"]["golden_tokens_30"]
        got_tokens: list[int] = []
        b1_wall_ms: list[float] = []
        b1_gpu_ms: list[float] = []
        b1_disk_eng_ms: list[float] = []
        b1_step_cmp: dict[str, dict] = {}
        disk_b1_logits: dict[int, np.ndarray] = {}

        for step in range(30):
            ts = time.perf_counter()
            out = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            dt_ms = (time.perf_counter() - ts) * 1000.0
            b1_wall_ms.append(dt_ms)
            b1_gpu_ms.append(float(eng._last_forward_telemetry.get("gpu_ms", 0.0)))
            b1_disk_eng_ms.append(float(eng.last_disk_engram_ms))
            row = np.asarray(out[0, -1].astype(mx.float32))
            if step in (0, 10, 29):
                disk_b1_logits[step] = row.copy()
                ref_row = np.load(ORACLE_NPY / f"w0_oracle_b1_step{step}.npy")
                cmp = compare_logits(row, ref_row)
                b1_step_cmp[f"step_{step}"] = cmp
                log(
                    f"  B=1 step_{step:2d}: argmax={cmp['got_argmax']} (ref={cmp['ref_argmax']}, match={cmp['argmax_match']}) "
                    f"RelL2={cmp['rel_l2']:.5f} cos={cmp['cosine_sim']:.6f} top16={cmp['top16_overlap']}/16 "
                    f"wall={dt_ms:.2f}ms gpu={b1_gpu_ms[-1]:.2f}ms disk_eng={b1_disk_eng_ms[-1]:.3f}ms"
                )
            next_tok = int(np.argmax(row))
            got_tokens.append(next_tok)

        vm_after_b1 = get_vm_stat()
        tok_matches = sum(1 for a, b in zip(got_tokens, golden_tokens_ref) if a == b)
        log(
            f"  B=1 30-step tokens matched: {tok_matches}/30 | "
            f"wall med={stats_ms(b1_wall_ms[5:])['median_ms']:.2f} ms (min={stats_ms(b1_wall_ms[5:])['min_ms']:.2f}) | "
            f"gpu med={stats_ms(b1_gpu_ms[5:])['median_ms']:.2f} ms | "
            f"disk_eng cold={b1_disk_eng_ms[0]:.3f}ms warm_med={stats_ms(b1_disk_eng_ms[5:])['median_ms']:.3f}ms"
        )
        results["b1_disk_engram"] = {
            "prefill_128_ms": round(pf_128_ms, 3),
            "got_tokens_30": got_tokens,
            "ref_tokens_30": golden_tokens_ref,
            "token_matches_30": tok_matches,
            "step_parity": b1_step_cmp,
            "wall_ms": stats_ms(b1_wall_ms[5:]),
            "gpu_ms": stats_ms(b1_gpu_ms[5:]),
            "disk_engram_cold_ms": round(b1_disk_eng_ms[0], 4),
            "disk_engram_warm_ms": stats_ms(b1_disk_eng_ms[5:]),
            "pageins_delta": vm_after_b1.get("Pageins", 0) - vm_before_b1.get("Pageins", 0),
            "faults_delta": vm_after_b1.get("Translation faults", 0) - vm_before_b1.get("Translation faults", 0),
        }
        eng.free_cache_slots(cache)
        del cache
        gc.collect()

        # ------------------------------------------------------------------
        # 2. W0-ORACLE v2 Parity: M=2048 Cold Prefill (Disk-Stream Engram)
        # ------------------------------------------------------------------
        log("[2/5] W0-ORACLE v2 M=2048 Cold Prefill (Disk-Stream Engram)")
        prompt_2048 = build_diverse_prompts(tokenizer, 1, 2048)[0]
        vm_before_2k = get_vm_stat()
        c2k = lm.make_cache()
        t2k0 = time.perf_counter()
        out_2k = lm(mx.array([prompt_2048], dtype=mx.int32), cache=c2k, last_token_only=True)
        dt2k_ms = (time.perf_counter() - t2k0) * 1000.0
        vm_after_2k = get_vm_stat()
        row_2k_disk = np.asarray(out_2k[0, -1].astype(mx.float32)).copy()
        ref_2k = np.load(ORACLE_NPY / "w0_oracle_m2048_last.npy")
        cmp_2k = compare_logits(row_2k_disk, ref_2k)
        m2048_disk_eng_cold = float(eng.last_disk_engram_ms)
        m2048_gpu_ms = float(eng._last_forward_telemetry.get("gpu_ms", 0.0))
        log(
            f"  M=2048 COLD: wall={dt2k_ms:.2f} ms ({2048*1000/dt2k_ms:.1f} tok/s) gpu={m2048_gpu_ms:.2f} ms "
            f"disk_eng={m2048_disk_eng_cold:.2f} ms | argmax={cmp_2k['got_argmax']} (ref={cmp_2k['ref_argmax']}, match={cmp_2k['argmax_match']}) "
            f"RelL2={cmp_2k['rel_l2']:.5f} cos={cmp_2k['cosine_sim']:.6f} top16={cmp_2k['top16_overlap']}/16"
        )
        eng.free_cache_slots(c2k)
        del c2k
        c2k_w = lm.make_cache()
        t2k1 = time.perf_counter()
        _ = lm(mx.array([prompt_2048], dtype=mx.int32), cache=c2k_w, last_token_only=True)
        dt2k_warm_ms = (time.perf_counter() - t2k1) * 1000.0
        m2048_disk_eng_warm = float(eng.last_disk_engram_ms)
        m2048_gpu_warm_ms = float(eng._last_forward_telemetry.get("gpu_ms", 0.0))
        log(f"  M=2048 WARM: wall={dt2k_warm_ms:.2f} ms gpu={m2048_gpu_warm_ms:.2f} ms disk_eng={m2048_disk_eng_warm:.2f} ms")
        results["m2048_disk_engram"] = {
            "cold_wall_ms": round(dt2k_ms, 2),
            "cold_gpu_ms": round(m2048_gpu_ms, 2),
            "cold_disk_engram_ms": round(m2048_disk_eng_cold, 3),
            "warm_wall_ms": round(dt2k_warm_ms, 2),
            "warm_gpu_ms": round(m2048_gpu_warm_ms, 2),
            "warm_disk_engram_ms": round(m2048_disk_eng_warm, 3),
            "parity_vs_oracle": cmp_2k,
            "pageins_delta": vm_after_2k.get("Pageins", 0) - vm_before_2k.get("Pageins", 0),
        }
        eng.free_cache_slots(c2k_w)
        del c2k_w
        gc.collect()

        # ------------------------------------------------------------------
        # 3. Batched Decode B=8, B=32, B=256 Parity (vs B=1 Oracle on Identical Prompt)
        #    + B=256 Steady-State Throughput at start=128
        # ------------------------------------------------------------------
        log("[3/5] Batched Decode B=8, B=32, B=256 Parity & B=256 start=128 Steady-State")
        ref_b1_step0 = np.load(ORACLE_NPY / "w0_oracle_b1_step0.npy")
        first_dec_tok = int(np.argmax(np.asarray(out_pf[0, -1].astype(mx.float32))))
        batched_res: dict = {}
        for B in (8, 32, 256):
            slots: list[int] = []
            try:
                for _ in range(B):
                    slots.append(eng.allocate_slot())
                chunk_seqs = min(B, 32)
                for s0 in range(0, B, chunk_seqs):
                    s1 = min(s0 + chunk_seqs, B)
                    nb = s1 - s0
                    ids_flat = np.tile(np.asarray(prompt_128, dtype=np.int32), nb)
                    meta = {
                        "num_seqs": nb,
                        "seq_lens": [128] * nb,
                        "seq_start_pos": [0] * nb,
                        "slot_ids": slots[s0:s1],
                        "emit_logit_mask": [0] * nb,
                    }
                    eng.forward_multiseq_prefill(ids_flat, meta, skip_logits=True, last_token_only=True)
                ts = time.perf_counter()
                res_b = dict(
                    eng._integrated.forward_step(
                        input_ids=[first_dec_tok] * B,
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=slots,
                    )
                )
                dt_b = (time.perf_counter() - ts) * 1000.0
                assert res_b.get("ok"), f"B={B} decode failed: {res_b.get('error')}"
                arr_b = _extract_f32_output(res_b, B)
                cmp0 = compare_logits(arr_b[0], ref_b1_step0)
                cmp_last = compare_logits(arr_b[-1], ref_b1_step0)
                row_spread = float(np.max(np.abs(arr_b - arr_b[0:1])))
                log(
                    f"  B={B:3d} step_0: wall={dt_b:.2f}ms gpu={res_b.get('gpu_ms', 0):.2f}ms "
                    f"disk_eng={res_b.get('disk_engram_ms', 0):.2f}ms | "
                    f"row0 RelL2={cmp0['rel_l2']:.5f} argmax={cmp0['got_argmax']} (match={cmp0['argmax_match']}) "
                    f"row_spread={row_spread:.3e}"
                )
                entry = {
                    "step0_wall_ms": round(dt_b, 2),
                    "step0_gpu_ms": round(float(res_b.get("gpu_ms", 0.0)), 2),
                    "step0_disk_engram_ms": round(float(res_b.get("disk_engram_ms", 0.0)), 3),
                    "row0_vs_b1_oracle": cmp0,
                    "row_last_vs_b1_oracle": cmp_last,
                    "cross_row_max_abs_spread": row_spread,
                }
                if B == 256:
                    prompts_256 = build_diverse_prompts(tokenizer, 256, 128)
                    next_ids = [prompts_256[i][-1] for i in range(256)]
                    for _ in range(3):
                        rb = dict(
                            eng._integrated.forward_step(
                                input_ids=next_ids,
                                is_prefill=False,
                                skip_logits=False,
                                last_token_only=True,
                                active_slots=slots,
                            )
                        )
                        assert rb.get("ok"), f"B=256 warmup decode failed: {rb.get('error')}"
                        ar = _extract_f32_output(rb, 256)
                        next_ids = [int(x) for x in np.argmax(ar, axis=-1)]
                    w_ms, g_ms, e_ms = [], [], []
                    for _ in range(6):
                        t_s = time.perf_counter()
                        rb = dict(
                            eng._integrated.forward_step(
                                input_ids=next_ids,
                                is_prefill=False,
                                skip_logits=False,
                                last_token_only=True,
                                active_slots=slots,
                            )
                        )
                        assert rb.get("ok"), f"B=256 steady decode failed: {rb.get('error')}"
                        w_ms.append((time.perf_counter() - t_s) * 1000.0)
                        g_ms.append(float(rb.get("gpu_ms", 0.0)))
                        e_ms.append(float(rb.get("disk_engram_ms", 0.0)))
                        ar = _extract_f32_output(rb, 256)
                        next_ids = [int(x) for x in np.argmax(ar, axis=-1)]
                    ws = stats_ms(w_ms)
                    gs = stats_ms(g_ms)
                    es = stats_ms(e_ms)
                    entry["steady_start_128"] = {
                        "wall_ms": ws,
                        "gpu_ms": gs,
                        "disk_engram_ms": es,
                        "agg_tok_s_wall": round(256.0 * 1000.0 / ws["median_ms"], 2),
                        "agg_tok_s_gpu": round(256.0 * 1000.0 / gs["median_ms"], 2),
                    }
                    log(
                        f"  B=256 start=128 steady: wall={ws['median_ms']:.2f}ms ({entry['steady_start_128']['agg_tok_s_wall']:.1f} tok/s) "
                        f"gpu={gs['median_ms']:.2f}ms ({entry['steady_start_128']['agg_tok_s_gpu']:.1f} tok/s) "
                        f"disk_eng={es['median_ms']:.2f}ms"
                    )
                batched_res[f"B{B}"] = entry
            finally:
                for sl in slots:
                    eng.free_slot(sl)
        results["batched_decode_disk"] = batched_res

        # ------------------------------------------------------------------
        # 3b. start=128 vs start=8192 Decode Latency Comparison (DEV-07)
        # ------------------------------------------------------------------
        log("[3b/5] start=128 vs start=8192 Decode Latency (B=1, Disk-Stream Engram)")
        prompt_8192 = build_diverse_prompts(tokenizer, 1, 8192)[0]
        c8k = lm.make_cache()
        try:
            t_pf8k0 = time.perf_counter()
            for off in range(0, 8192, 2048):
                chunk = prompt_8192[off : off + 2048]
                out_8k = lm(mx.array([chunk], dtype=mx.int32), cache=c8k, last_token_only=True, skip_logits=(off < 6144))
            pf8k_ms = (time.perf_counter() - t_pf8k0) * 1000.0
            nt8k = int(mx.argmax(out_8k[0, -1]).item())
            w8k, g8k, e8k = [], [], []
            for _ in range(15):
                ts = time.perf_counter()
                out_s = lm(mx.array([[nt8k]], dtype=mx.int32), cache=c8k)
                w8k.append((time.perf_counter() - ts) * 1000.0)
                g8k.append(float(eng._last_forward_telemetry.get("gpu_ms", 0.0)))
                e8k.append(float(eng.last_disk_engram_ms))
                nt8k = int(mx.argmax(out_s[0, -1]).item())
        finally:
            eng.free_cache_slots(c8k)
            del c8k
        log(
            f"  B=1 start=8192: prefill_8k={pf8k_ms:.1f}ms | "
            f"decode wall={stats_ms(w8k[3:])['median_ms']:.2f}ms (vs start=128 {stats_ms(b1_wall_ms[5:])['median_ms']:.2f}ms) | "
            f"gpu={stats_ms(g8k[3:])['median_ms']:.2f}ms | disk_eng={stats_ms(e8k[3:])['median_ms']:.3f}ms"
        )
        results["start_128_vs_8192_b1"] = {
            "prefill_8192_ms": round(pf8k_ms, 2),
            "start_128_wall_ms": stats_ms(b1_wall_ms[5:]),
            "start_128_gpu_ms": stats_ms(b1_gpu_ms[5:]),
            "start_8192_wall_ms": stats_ms(w8k[3:]),
            "start_8192_gpu_ms": stats_ms(g8k[3:]),
            "start_8192_disk_engram_ms": stats_ms(e8k[3:]),
        }

        # ------------------------------------------------------------------
        # 3c. Diverse-Prompt B=256 (U≈252) Steady-State 40L Decode Benchmark (DEV-07)
        # ------------------------------------------------------------------
        log("[3c/5] Diverse-Prompt B=256 (U≈252) Steady-State 40L Decode")
        prompts_256_div = build_diverse_prompts(tokenizer, 256, 128)
        unique_prompts_n = len({tuple(p) for p in prompts_256_div})
        assert unique_prompts_n == 256, f"Expected 256 distinct prompts, got {unique_prompts_n}"
        slots_div: list[int] = []
        try:
            for _ in range(256):
                slots_div.append(eng.allocate_slot())
            assert len(slots_div) == 256 and len(set(slots_div)) == 256
            div_next_ids: list[int] = []
            t_pf_div0 = time.perf_counter()
            chunk_seqs = 32  # 32 * 128 = 4096 tokens per MultiSeqMeta chunk
            for s0 in range(0, 256, chunk_seqs):
                s1 = min(s0 + chunk_seqs, 256)
                nb = s1 - s0
                ids_flat = np.concatenate(
                    [np.asarray(prompts_256_div[idx], dtype=np.int32) for idx in range(s0, s1)],
                    axis=0,
                )
                meta = {
                    "num_seqs": nb,
                    "seq_lens": [128] * nb,
                    "seq_start_pos": [0] * nb,
                    "slot_ids": slots_div[s0:s1],
                    "emit_logit_mask": [1] * nb,
                }
                out_chunk = eng.forward_multiseq_prefill(
                    ids_flat, meta, skip_logits=False, last_token_only=True
                )
                chunk_np = np.asarray(out_chunk.astype(mx.float32)).reshape(nb, -1)
                assert bool(np.all(np.isfinite(chunk_np))), f"Non-finite diverse prefill logits in chunk [{s0}:{s1}]"
                div_next_ids.extend(int(x) for x in np.argmax(chunk_np, axis=-1))
            pf_div_ms = (time.perf_counter() - t_pf_div0) * 1000.0
            assert len(div_next_ids) == 256
            unique_first_toks = len(set(div_next_ids))

            # 3 warmup steps with genuine per-slot distinct trajectories
            for _ in range(3):
                rb = dict(
                    eng._integrated.forward_step(
                        input_ids=div_next_ids,
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=slots_div,
                    )
                )
                assert rb.get("ok"), f"Diverse B=256 warmup decode failed: {rb.get('error')}"
                ar = _extract_f32_output(rb, 256)
                assert bool(np.all(np.isfinite(ar))), "Non-finite diverse B=256 warmup logits"
                div_next_ids = [int(x) for x in np.argmax(ar, axis=-1)]

            # 6 timed steady-state steps
            div_w_ms: list[float] = []
            div_g_ms: list[float] = []
            div_e_ms: list[float] = []
            div_unique_toks: list[int] = []
            div_spread_max = 0.0
            for _ in range(6):
                t_s = time.perf_counter()
                rb = dict(
                    eng._integrated.forward_step(
                        input_ids=div_next_ids,
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=slots_div,
                    )
                )
                assert rb.get("ok"), f"Diverse B=256 steady decode failed: {rb.get('error')}"
                div_w_ms.append((time.perf_counter() - t_s) * 1000.0)
                div_g_ms.append(float(rb.get("gpu_ms", 0.0)))
                div_e_ms.append(float(rb.get("disk_engram_ms", 0.0)))
                ar = _extract_f32_output(rb, 256)
                assert bool(np.all(np.isfinite(ar))), "Non-finite diverse B=256 steady logits"
                div_spread_max = max(div_spread_max, float(np.max(np.abs(ar - ar[0:1]))))
                div_next_ids = [int(x) for x in np.argmax(ar, axis=-1)]
                div_unique_toks.append(len(set(div_next_ids)))

            div_ws = stats_ms(div_w_ms)
            div_gs = stats_ms(div_g_ms)
            div_es = stats_ms(div_e_ms)
            agg_wall = round(256.0 * 1000.0 / div_ws["median_ms"], 2)
            agg_gpu = round(256.0 * 1000.0 / div_gs["median_ms"], 2) if div_gs["median_ms"] > 0 else 0.0
            results["diverse_b256_steady_start_128"] = {
                "unique_prompts": unique_prompts_n,
                "prefill_256x128_ms": round(pf_div_ms, 2),
                "unique_first_tokens": unique_first_toks,
                "unique_steady_tokens_per_step": div_unique_toks,
                "cross_row_max_abs_spread": div_spread_max,
                "wall_ms": div_ws,
                "gpu_ms": div_gs,
                "disk_engram_ms": div_es,
                "agg_tok_s_wall": agg_wall,
                "agg_tok_s_gpu": agg_gpu,
            }
            log(
                f"  Diverse B=256 (U≈252) start=128 steady: prefill_256x128={pf_div_ms:.1f}ms | "
                f"wall={div_ws['median_ms']:.2f}ms ({agg_wall:.1f} tok/s) | "
                f"gpu={div_gs['median_ms']:.2f}ms ({agg_gpu:.1f} tok/s) | "
                f"disk_eng={div_es['median_ms']:.2f}ms | "
                f"uniq_toks={div_unique_toks} spread={div_spread_max:.3e}"
            )
        finally:
            for sl in slots_div:
                eng.free_slot(sl)
        gc.collect()

        # ------------------------------------------------------------------
        # 4. Safe Disk-Stream Engram Policy Check (434 GiB RAM promotion opt-in only via --promote-engram-ram)
        # ------------------------------------------------------------------
        b1_eng_med = float(results["b1_disk_engram"]["disk_engram_warm_ms"]["median_ms"])
        m2048_eng_warm_val = float(results["m2048_disk_engram"]["warm_disk_engram_ms"])
        should_promote_b1 = b1_eng_med > 0.5
        should_promote_2k = m2048_eng_warm_val > 2.0
        def _assert_lossless_parity(include_ram_ab: bool) -> None:
            errs: list[str] = []
            if results["b1_disk_engram"]["token_matches_30"] != 30:
                errs.append(f"B=1 30-step greedy match {results['b1_disk_engram']['token_matches_30']}/30 != 30/30")
            for sk, cmp in results["b1_disk_engram"]["step_parity"].items():
                if not cmp.get("got_finite", False) or not cmp.get("argmax_match", False):
                    errs.append(f"B=1 {sk} parity failed: finite={cmp.get('got_finite')} argmax_match={cmp.get('argmax_match')}")
            cmp2 = results["m2048_disk_engram"]["parity_vs_oracle"]
            if not cmp2.get("got_finite", False) or not cmp2.get("argmax_match", False):
                errs.append(f"M=2048 parity failed: finite={cmp2.get('got_finite')} argmax_match={cmp2.get('argmax_match')}")
            for bk, bent in results["batched_decode_disk"].items():
                for rk in ("row0_vs_b1_oracle", "row_last_vs_b1_oracle"):
                    bc = bent[rk]
                    if not bc.get("got_finite", False) or not bc.get("argmax_match", False):
                        errs.append(f"{bk} {rk} parity failed: finite={bc.get('got_finite')} argmax_match={bc.get('argmax_match')}")
            if include_ram_ab:
                rab = results["ram_ecf4_ab"]
                if rab["b1_tokens_match_disk"] != 30:
                    errs.append(f"RAM ECF4 vs Disk B=1 match {rab['b1_tokens_match_disk']}/30 != 30/30")
                for sk, rc in rab["b1_ram_vs_disk"].items():
                    if not rc.get("got_finite", False) or not rc.get("argmax_match", False):
                        errs.append(f"RAM ECF4 vs Disk B=1 {sk} failed: finite={rc.get('got_finite')} argmax_match={rc.get('argmax_match')}")
                r2k = rab["m2048_ram_vs_disk"]
                if not r2k.get("got_finite", False) or not r2k.get("argmax_match", False):
                    errs.append(f"RAM ECF4 vs Disk M=2048 failed: finite={r2k.get('got_finite')} argmax_match={r2k.get('argmax_match')}")
            results["parity_gate_passed"] = (len(errs) == 0)
            results["parity_gate_errors"] = errs
            out_json.write_text(json.dumps(results, indent=2))
            log(f"Saved results to {out_json} (parity_gate_passed={results['parity_gate_passed']})")
            if errs:
                raise AssertionError("40L E2E LOSSLESS PARITY GATE FAILED: " + " | ".join(errs))

        if not args.promote_engram_ram:
            log(
                f"[4/5] Disk-Stream Engram Default Retained (safe 273.6 GiB footprint; pass --promote-engram-ram to opt in): "
                f"B=1 warm={b1_eng_med:.3f}ms (>0.5? {should_promote_b1}) | "
                f"M=2048 warm={m2048_eng_warm_val:.2f}ms (>2.0? {should_promote_2k})"
            )
            results["engram_ram_promotion"] = {
                "skipped_by_default_safety": True,
                "b1_warm_ms": b1_eng_med,
                "m2048_warm_ms": m2048_eng_warm_val,
            }
            _assert_lossless_parity(include_ram_ab=False)
            return 0
        log(
            f"[4/5] Disk-Stream Engram Gate Evaluation (--promote-engram-ram opted in): "
            f"B=1 warm={b1_eng_med:.3f}ms (>0.5? {should_promote_b1}) | "
            f"M=2048 warm={m2048_eng_warm_val:.2f}ms (>2.0? {should_promote_2k}) — "
            f"attempting guarded streaming ECF4 promotion into Sets 13..19!"
        )
        t_prom0 = time.perf_counter()
        new_mode = eng.evaluate_engram_policy(
            disk_engram_ms=max(m2048_eng_warm_val, 3.0),
            bottleneck_threshold_ms=2.0,
            active_kv_gib=eng.state_pool_kv_bytes / (1024.0 ** 3),
        )
        prom_s = time.perf_counter() - t_prom0
        cur_p, peak_p = get_rss_gib()
        res_stats_ram = eng.residency_stats()
        max_set_bytes = int(res_stats_ram.get("max_single_set_bytes", 0))
        engram_ram_bytes = int(res_stats_ram.get("total_allocated_bytes", 0)) - int(
            res_stats.get("total_allocated_bytes", 0)
        )
        log(
            f"  REAL L1+L14 Streaming ECF4 Promotion DONE in {prom_s:.2f}s | mode={new_mode} | "
            f"engram_ecf4_ram={engram_ram_bytes/1024**3:.3f} GiB | "
            f"total_resident={res_stats_ram.get('total_allocated_bytes', 0)/1024**3:.2f} GiB | "
            f"active_sets={res_stats_ram.get('active_sets_on_queue')} | "
            f"engram_sets={res_stats_ram.get('engram_active_sets')} | "
            f"max_set={max_set_bytes/1024**3:.3f} GiB (<=23.0!) | "
            f"RSS cur={cur_p:.2f} peak={peak_p:.2f} GiB"
        )
        assert new_mode == 0, f"Expected kEngramEcf4BitPackRam (0), got {new_mode}"
        assert max_set_bytes <= 23 * (1024 ** 3), f"Residency set exceeded 23 GiB (#4211): {max_set_bytes}"

        c_ram = lm.make_cache()
        out_pf_ram = lm(mx.array([prompt_128], dtype=mx.int32), cache=c_ram, last_token_only=True)
        nt_ram = int(mx.argmax(out_pf_ram[0, -1]).item())
        ram_b1_wall, ram_b1_gpu = [], []
        ram_vs_disk_b1: dict[str, dict] = {}
        ram_tokens: list[int] = []
        for step in range(30):
            ts = time.perf_counter()
            out = lm(mx.array([[nt_ram]], dtype=mx.int32), cache=c_ram)
            ram_b1_wall.append((time.perf_counter() - ts) * 1000.0)
            ram_b1_gpu.append(float(eng._last_forward_telemetry.get("gpu_ms", 0.0)))
            row = np.asarray(out[0, -1].astype(mx.float32))
            if step in (0, 10, 29):
                ram_vs_disk_b1[f"step_{step}"] = compare_logits(row, disk_b1_logits[step])
            nt_ram = int(np.argmax(row))
            ram_tokens.append(nt_ram)
        eng.free_cache_slots(c_ram)
        del c_ram

        c2k_ram = lm.make_cache()
        t2kr = time.perf_counter()
        out_2k_ram = lm(mx.array([prompt_2048], dtype=mx.int32), cache=c2k_ram, last_token_only=True)
        dt2k_ram_ms = (time.perf_counter() - t2kr) * 1000.0
        gpu2k_ram_ms = float(eng._last_forward_telemetry.get("gpu_ms", 0.0))
        row_2k_ram = np.asarray(out_2k_ram[0, -1].astype(mx.float32))
        ram_vs_disk_2k = compare_logits(row_2k_ram, row_2k_disk)
        eng.free_cache_slots(c2k_ram)
        del c2k_ram

        log(
            f"  RAM ECF4 B=1: wall={stats_ms(ram_b1_wall[5:])['median_ms']:.2f}ms "
            f"gpu={stats_ms(ram_b1_gpu[5:])['median_ms']:.2f}ms | "
            f"RAM-vs-Disk step_0 max_abs={ram_vs_disk_b1['step_0']['max_abs']:.3e} | "
            f"tokens_match_disk={sum(1 for a,b in zip(ram_tokens, got_tokens) if a==b)}/30"
        )
        log(
            f"  RAM ECF4 M=2048: wall={dt2k_ram_ms:.2f}ms gpu={gpu2k_ram_ms:.2f}ms | "
            f"RAM-vs-Disk M=2048 max_abs={ram_vs_disk_2k['max_abs']:.3e}"
        )

        # RAM ECF4 Diverse B=256 (U~252) steady-state 40L decode (DEV-04)
        slots_div_ram: list[int] = []
        ram_div_b256: dict = {}
        try:
            for _ in range(256):
                slots_div_ram.append(eng.allocate_slot())
            div_ram_next: list[int] = []
            t_pf_dr0 = time.perf_counter()
            for s0 in range(0, 256, 32):
                s1 = min(s0 + 32, 256)
                nb = s1 - s0
                ids_flat = np.concatenate(
                    [np.asarray(prompts_256_div[idx], dtype=np.int32) for idx in range(s0, s1)],
                    axis=0,
                )
                meta = {
                    "num_seqs": nb,
                    "seq_lens": [128] * nb,
                    "seq_start_pos": [0] * nb,
                    "slot_ids": slots_div_ram[s0:s1],
                    "emit_logit_mask": [1] * nb,
                }
                out_c = eng.forward_multiseq_prefill(ids_flat, meta, skip_logits=False, last_token_only=True)
                c_np = np.asarray(out_c.astype(mx.float32)).reshape(nb, -1)
                assert bool(np.all(np.isfinite(c_np))), f"Non-finite RAM diverse prefill chunk [{s0}:{s1}]"
                div_ram_next.extend(int(x) for x in np.argmax(c_np, axis=-1))
            pf_dr_ms = (time.perf_counter() - t_pf_dr0) * 1000.0
            for _ in range(3):
                rb = dict(
                    eng._integrated.forward_step(
                        input_ids=div_ram_next, is_prefill=False, skip_logits=False,
                        last_token_only=True, active_slots=slots_div_ram,
                    )
                )
                assert rb.get("ok"), f"RAM Diverse B=256 warmup failed: {rb.get('error')}"
                ar = _extract_f32_output(rb, 256)
                assert bool(np.all(np.isfinite(ar))), "Non-finite RAM diverse B=256 warmup logits"
                div_ram_next = [int(x) for x in np.argmax(ar, axis=-1)]
            dr_w, dr_g = [], []
            for _ in range(6):
                ts = time.perf_counter()
                rb = dict(
                    eng._integrated.forward_step(
                        input_ids=div_ram_next, is_prefill=False, skip_logits=False,
                        last_token_only=True, active_slots=slots_div_ram,
                    )
                )
                assert rb.get("ok"), f"RAM Diverse B=256 steady failed: {rb.get('error')}"
                dr_w.append((time.perf_counter() - ts) * 1000.0)
                dr_g.append(float(rb.get("gpu_ms", 0.0)))
                ar = _extract_f32_output(rb, 256)
                assert bool(np.all(np.isfinite(ar))), "Non-finite RAM diverse B=256 steady logits"
                div_ram_next = [int(x) for x in np.argmax(ar, axis=-1)]
            dr_ws = stats_ms(dr_w)
            dr_gs = stats_ms(dr_g)
            dr_agg_w = round(256.0 * 1000.0 / dr_ws["median_ms"], 2)
            dr_agg_g = round(256.0 * 1000.0 / dr_gs["median_ms"], 2) if dr_gs["median_ms"] > 0 else 0.0
            ram_div_b256 = {
                "prefill_256x128_ms": round(pf_dr_ms, 2),
                "wall_ms": dr_ws,
                "gpu_ms": dr_gs,
                "agg_tok_s_wall": dr_agg_w,
                "agg_tok_s_gpu": dr_agg_g,
            }
            log(
                f"  RAM ECF4 Diverse B=256 (U≈252): prefill={pf_dr_ms:.1f}ms | "
                f"wall={dr_ws['median_ms']:.2f}ms ({dr_agg_w:.1f} tok/s) | "
                f"gpu={dr_gs['median_ms']:.2f}ms ({dr_agg_g:.1f} tok/s)"
            )
        finally:
            for sl in slots_div_ram:
                eng.free_slot(sl)

        results["ram_ecf4_ab"] = {
            "promotion_s": round(prom_s, 2),
            "engram_ecf4_ram_gib": round(engram_ram_bytes / (1024.0 ** 3), 4),
            "total_resident_gib": round(res_stats_ram.get("total_allocated_bytes", 0) / (1024.0 ** 3), 4),
            "max_set_gib": round(max_set_bytes / (1024.0 ** 3), 4),
            "active_set_count": int(res_stats_ram.get("active_sets_on_queue", 0)),
            "engram_active_sets": int(res_stats_ram.get("engram_active_sets", 0)),
            "rss_cur_gib": round(cur_p, 3),
            "rss_peak_gib": round(peak_p, 3),
            "b1_wall_ms": stats_ms(ram_b1_wall[5:]),
            "b1_gpu_ms": stats_ms(ram_b1_gpu[5:]),
            "b1_ram_vs_disk": ram_vs_disk_b1,
            "b1_tokens_match_disk": sum(1 for a, b in zip(ram_tokens, got_tokens) if a == b),
            "m2048_wall_ms": round(dt2k_ram_ms, 2),
            "m2048_gpu_ms": round(gpu2k_ram_ms, 2),
            "m2048_ram_vs_disk": ram_vs_disk_2k,
            "diverse_b256_steady_start_128": ram_div_b256,
            "gate_decision": {
                "b1_disk_warm_ms": b1_eng_med,
                "b1_ram_vs_disk_delta_ms": round(
                    stats_ms(b1_wall_ms[5:])["median_ms"] - stats_ms(ram_b1_wall[5:])["median_ms"], 3
                ),
                "m2048_disk_warm_ms": m2048_eng_warm_val,
                "m2048_ram_vs_disk_delta_ms": round(dt2k_warm_ms - dt2k_ram_ms, 3),
                "should_promote_b1": should_promote_b1,
                "should_promote_m2048": should_promote_2k,
                "forced_for_ab_benchmark": True,
            },
        }

        _assert_lossless_parity(include_ram_ab=True)
        return 0
    finally:
        try:
            if eng is not None:
                eng.close()
        finally:
            mx.set_wired_limit(0)
            mx.clear_cache()


if __name__ == "__main__":
    sys.exit(main())
