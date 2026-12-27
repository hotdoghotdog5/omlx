#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Campaign UP-5 Pillar UP5-P2 Silicon Probe Suite Specifications (P-R1, P-S1, W0-D3-LONGCTX).

NOTE (DEV-01 3-Way Hardware Mutex):
    This script defaults strictly to `--mode plan` (pure CPU, zero GPU calls) and emits
    deterministic FIFO ticket payloads for the M5 Ultra Mac Studio (Mac17,15) silicon queue.
    Live execution requires running via the exclusive FIFO runner with `--mode execute-fifo`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from typing import Any

# Binding UP5-P2 constants (mirroring include/v41_up5_dfly2_abi.h)
K_UP5_STAGED_KEY_TAG = 0x40000000
K_UP5_INVALID_TOPK_SENTINEL = 0x7FFFFFFF
K_UP5_VERIFY_POOL_CAP_64M = 65536
K_UP5_VERIFY_SCRATCH_ROWS = 262144
K_UP5_WAVE33E_CHUNKS = 16
K_UP5_OPTION_D1_COARSE_160 = 160
K_UP5_OPTION_D1_COARSE_80 = 80
K_IDX_TOPK = 512
K_HEAD_DIM = 512
K_VOCAB_SIZE = 129280


@dataclasses.dataclass(frozen=True)
class ProbeMatrixSpec:
    probe_id: str
    title: str
    validation_modes: tuple[int, ...]
    configs: tuple[dict[str, Any], ...]
    acceptance_gates: tuple[str, ...]
    requires_live_gpu: bool = True


def build_p_r1_spec() -> ProbeMatrixSpec:
    """P-R1: Native Metal 4.1 Verify Scaling Sweep across R=16..64, B=1..32, B_mb=1..2."""
    configs: list[dict[str, Any]] = []
    for r in (16, 24, 32, 48, 64):
        for b in (1, 4, 8, 16, 32):
            if b * r > 512:
                continue
            configs.append(
                {
                    "R": r,
                    "B": b,
                    "M": b * r,
                    "B_mb": 1 if b * r <= 256 else 2,
                    "r_tile": 32 if r >= 32 else 16,
                    "direct_b_le_2": b <= 2,
                    "ragged_u4": b >= 3,
                    "engram_mode": "ram_ecf4_plus_hybrid_ssd",
                    "staged_key_tag": hex(K_UP5_STAGED_KEY_TAG),
                }
            )
    return ProbeMatrixSpec(
        probe_id="P-R1",
        title="UP5-P2 Verify Scaling (R=16..64, B=1..32, Ragged U4, DFS [4,2,8] Sort)",
        validation_modes=(0, 1),
        configs=tuple(configs),
        acceptance_gates=(
            "MTL_SHADER_VALIDATION=0/1 zero diff across all (R, B, B_mb) cells",
            "0.0% cross-tenant leak under ragged union_offsets[0..B]",
            "union_overflow == 0 whenever sum_b U_b <= pool_cap_rows",
            "0 B AGX3 register/stack spill across p1/p2",
            "DFS [4,2,8] right-shift sort maintains strictly ascending staged keys",
            "Gate 2 KLD batch-invariance (p50<=0.001, p90<=0.005, p99<=0.02, p99.9<=0.05)",
        ),
    )


def build_p_s1_spec() -> ProbeMatrixSpec:
    """P-S1: Wave 33E S1/S2 (+ _dram_bf16 & Bitonic-1024) vs Option D1 vs Fast Filter."""
    configs: tuple[dict[str, Any], ...] = (
        {
            "arm": "wave33e_f32",
            "M": 512,
            "V": K_VOCAB_SIZE,
            "K_out": 32,
            "n_chunks": K_UP5_WAVE33E_CHUNKS,
            "use_bf16": False,
            "tgmem_bytes": 4192,
            "s2_tgmem_bytes": 4108,
        },
        {
            "arm": "wave33e_dram_bf16",
            "M": 512,
            "V": K_VOCAB_SIZE,
            "K_out": 32,
            "n_chunks": K_UP5_WAVE33E_CHUNKS,
            "use_bf16": True,
            "tgmem_bytes": 4192,
            "s2_tgmem_bytes": 4108,
            "extra_set24_mib": 0.0,
        },
        {
            "arm": "wave33e_bitonic1k",
            "M": 512,
            "V": K_VOCAB_SIZE,
            "K_out": 32,
            "n_chunks": K_UP5_WAVE33E_CHUNKS,
            "use_bf16": True,
            "bitonic_1k": True,
            "tgmem_bytes": 8288,
            "s2_tgmem_bytes": 4108,
        },
        {
            "arm": "option_d1_m256",
            "M": 256,
            "V": K_VOCAB_SIZE,
            "K_out": 32,
            "n_chunks": K_UP5_OPTION_D1_COARSE_160,
            "grid": [160, 1],
            "tgmem_bytes": 16384,
        },
        {
            "arm": "option_d1_m512",
            "M": 512,
            "V": K_VOCAB_SIZE,
            "K_out": 32,
            "n_chunks": K_UP5_OPTION_D1_COARSE_80,
            "grid": [80, 2],
            "tgmem_bytes": 16384,
        },
        {
            "arm": "filter_logits_row_fast",
            "M": 512,
            "V": K_VOCAB_SIZE,
            "top_k": 32,
            "top_p": 0.95,
            "min_p": 0.0,
            "emit_sparse": True,
            "tgmem_bytes": 8272,
        },
    )
    return ProbeMatrixSpec(
        probe_id="P-S1",
        title="UP5-P2 Wave 33E S1/S2 + _dram_bf16 vs Option D1 Challenger + Fast Filter",
        validation_modes=(0, 1),
        configs=configs,
        acceptance_gates=(
            "0.00 MiB extra Set 24 RAM @ M=512 (aliases live logits_fp32)",
            "Exact first-finite else, isnan skip, 0x7FFFFFFF sentinel, +inf==+inf tg_gs",
            "Zero native bfloat arithmetic (mlx#4603)",
            "H_1 = log(S) - U/S shift-invariance abs_err < 1e-5 vs FP64 reference",
            "Fast filter matches exact dense top_k/top_p/min_p with 0 histogram atomics",
            "Option D1 promoted over Wave 33E only if silicon latency beats Wave 33E at parity",
        ),
    )


def build_w0_d3_longctx_spec() -> ProbeMatrixSpec:
    """W0-D3-LONGCTX: 64K/128K idx_scores_u16 64 MiB Fix + U5-a Whole-Seq Chunking."""
    configs: list[dict[str, Any]] = []
    for ctx_len in (16384, 32768, 65536, 131072):
        for b, r in ((1, 64), (4, 32), (8, 32), (16, 32)):
            m = b * r
            p_max = ctx_len // 2
            p_st = ((p_max + 31) // 32) * 32
            scores_bytes = m * p_st * 2
            configs.append(
                {
                    "ctx_len": ctx_len,
                    "B": b,
                    "R": r,
                    "M": m,
                    "P_stride": p_st,
                    "scores_u16_mib": round(scores_bytes / (1024 * 1024), 2),
                    "requires_u5a_chunking": scores_bytes > (128 * 1024 * 1024),
                    "q_base_off_live_scores": True,
                }
            )
    return ProbeMatrixSpec(
        probe_id="W0-D3-LONGCTX",
        title="UP5-P2 Long-Context idx_scores_u16 (64 MiB @ 64K) + U5-a Whole-Seq Chunking",
        validation_modes=(0, 1),
        configs=tuple(configs),
        acceptance_gates=(
            "idx_scores_u16 allocates >= 64 MiB @ M=512, ctx=64K (P_stride=65536)",
            "U5-a whole-seq chunking keeps scores_u16_ptr live via q_base_off (0 p5 edits)",
            "Exact parity vs unchunked reference across all staged candidate merges",
            "0 silent truncation or OOB reads on idx_topk / idx_blocks",
        ),
    )


def estimate_ragged_u4_savings_gib(
    b_seqs: int,
    r_uniform: int,
    avg_union_rows: int,
    num_layers: int = 40,
) -> dict[str, float]:
    """Estimate per-step unpack bandwidth savings from shrinking max_rows_per_seq."""
    row_bytes = K_HEAD_DIM * 2
    legacy_rows_per_seq = (128 + r_uniform) + (r_uniform * K_IDX_TOPK)
    ragged_rows_per_seq = (128 + r_uniform) + avg_union_rows
    legacy_gib = (b_seqs * legacy_rows_per_seq * row_bytes * num_layers) / (1024**3)
    ragged_gib = (b_seqs * ragged_rows_per_seq * row_bytes * num_layers) / (1024**3)
    return {
        "legacy_gib": round(legacy_gib, 4),
        "ragged_gib": round(ragged_gib, 4),
        "saved_gib": round(legacy_gib - ragged_gib, 4),
    }


def collect_all_probe_specs() -> dict[str, Any]:
    """Return full JSON-serializable probe suite manifest."""
    probes = [build_p_r1_spec(), build_p_s1_spec(), build_w0_d3_longctx_spec()]
    return {
        "campaign": "UP-5",
        "pillar": "UP5-P2",
        "mode": "plan_only",
        "probes": [dataclasses.asdict(p) for p in probes],
        "ragged_u4_bandwidth_estimate_b16_r16": estimate_ragged_u4_savings_gib(16, 16, 1536),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UP5-P2 silicon probe manifest generator")
    parser.add_argument(
        "--mode",
        choices=("plan", "execute-fifo"),
        default="plan",
        help="Default 'plan' prints JSON manifest without touching GPU hardware.",
    )
    parser.add_argument(
        "--probe",
        choices=("all", "P-R1", "P-S1", "W0-D3-LONGCTX"),
        default="all",
    )
    args = parser.parse_args(argv)
    if args.mode == "execute-fifo":
        raise SystemExit(
            "REFUSED: live GPU execution must be submitted via the M5 Ultra FIFO queue "
            "(DEV-01 3-way hardware mutex); run with --mode plan to export ticket JSON."
        )
    manifest = collect_all_probe_specs()
    if args.probe != "all":
        manifest["probes"] = [p for p in manifest["probes"] if p["probe_id"] == args.probe]
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
