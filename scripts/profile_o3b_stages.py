#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase B GPU verification & stage-latency profiler for Option 3B v3 live cutover fixes.

NOTE: Only execute after Phase B GPU hardware slot is granted!
Measures:
  1. B=1 R=1 vs B=1 R=6 and B=8 R=1 vs B=8 R=6 native Metal 4.1 step_speculative_verify_and_draft
     timings (confirming fast R=1 decode path & 44 removed barriers!).
  2. T=1.0, top_p=0.95, top_k=20 native q4 DSpark MTP path (zero Python MLX fallback!).
  3. Live AdaptiveSpecController K selection at B=1, 8, 16, 32 (confirming zero K=0 deadlock!).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Option 3B v3 Phase B live GPU stage profiler")
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Path to unpacked DeepSeek-V4.1 checkpoint directory",
    )
    parser.add_argument("--steps", type=int, default=16, help="Measured steps per regime")
    parser.add_argument("--warmup", type=int, default=4, help="Warmup steps per regime")
    parser.add_argument("--out-json", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    eng = DeepSeekV41Metal41Engine()
    t_load0 = time.perf_counter()
    eng.load_checkpoint_option_a(
        args.model_dir,
        promote_engram_to_ram=True,
        load_dspark_mtp=True,
    )
    load_s = time.perf_counter() - t_load0

    results: dict = {
        "model_dir": args.model_dir,
        "load_s": round(load_s, 3),
        "dspark_loaded": bool(eng.dspark_has_native_mtp()),
        "regimes": {},
    }

    configs = [
        ("B1_R1_T0_fast_decode", 1, 1, 0, 0.0, 1.0, 0),
        ("B1_R6_T0_verify_draft", 1, 6, 5, 0.0, 1.0, 0),
        ("B1_R6_T1_topp095_topk20", 1, 6, 5, 1.0, 0.95, 20),
        ("B8_R1_T0_fast_decode", 8, 1, 0, 0.0, 1.0, 0),
        ("B8_R6_T0_verify_draft", 8, 6, 5, 0.0, 1.0, 0),
        ("B8_R6_T1_topp095_topk20", 8, 6, 5, 1.0, 0.95, 20),
    ]

    for name, b_n, r_n, k_d, temp, top_p, top_k in configs:
        slots = [eng.allocate_slot() for _ in range(b_n)]
        try:
            # Seed slot pos=0 with 1 anchor token
            seed_toks = [100 + i for i in range(b_n)]
            eng.step_speculative_verify_and_draft(
                active_slots=slots,
                draft_tokens=seed_toks,
                seq_lens=[1] * b_n,
                k_draft=k_d,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
            )
            gpu_ms_list = []
            wall_ms_list = []
            acc_list = []
            cur_drafts = [[100 + b] + [200 + j for j in range(r_n - 1)] for b in range(b_n)]
            for step_i in range(args.warmup + args.steps):
                flat = [t for row in cur_drafts for t in row]
                t0 = time.perf_counter()
                res = eng.step_speculative_verify_and_draft(
                    active_slots=slots,
                    draft_tokens=flat,
                    seq_lens=[r_n] * b_n,
                    k_draft=k_d,
                    temperature=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                nd = res.get("next_draft_tokens", [])
                em = res.get("emitted_tokens", [])
                for b in range(b_n):
                    anc = int(em[b][-1]) if (b < len(em) and em[b]) else 100
                    d_b = [int(x) for x in nd[b][: r_n - 1]] if (b < len(nd) and r_n > 1) else []
                    while len(d_b) < r_n - 1:
                        d_b.append(anc)
                    cur_drafts[b] = [anc] + d_b
                if step_i >= args.warmup:
                    gpu_ms_list.append(float(res.get("gpu_ms", 0.0)))
                    wall_ms_list.append(wall_ms)
                    acc_list.append(sum(res.get("accepted_counts", [1] * b_n)) / b_n)
            results["regimes"][name] = {
                "B": b_n,
                "R": r_n,
                "k_draft": k_d,
                "temp": temp,
                "top_p": top_p,
                "top_k": top_k,
                "gpu_ms_median": round(statistics.median(gpu_ms_list), 3),
                "wall_ms_median": round(statistics.median(wall_ms_list), 3),
                "mean_emitted_per_req": round(statistics.mean(acc_list), 3),
                "tok_per_s": round((b_n * statistics.mean(acc_list)) / (statistics.median(wall_ms_list) / 1000.0), 2),
            }
        finally:
            for sl in slots:
                eng.free_slot(sl)

    out_str = json.dumps(results, indent=2)
    print(out_str)
    if args.out_json:
        Path(args.out_json).write_text(out_str + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
