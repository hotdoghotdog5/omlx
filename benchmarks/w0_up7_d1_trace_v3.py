#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""W0-UP7-D1-TRACE v3 collector (non-stub, Wave-2 stop-gate harness).

Measures REAL 40-layer DeepSeek-V4.1 MoE routing traces (text vs VLM `x_vl` vs `x_txt`
decode, Q/B in {1, 2, 4, 8}, N>=256 text + 64 VLM prompts) to evaluate the Wave-2
UP7-P9 stop-gate: `delta_bytes_moe >= 5.0%`.

Uses the REAL DeepSeek-V4.1 loader `omlx.patches.deepseek_v41.loading.load()`
(NOT the nonexistent `omlx.utils.model_loading.load_model()`).

NOTE: Execute ONLY via the serialized `.fifo_queue` on Mac Studio M5 Ultra!
Pure-CPU helpers (`summarize_moe_trace_records`, `compute_wave2_stop_gate`,
`estimate_archive_bytes`) are fully unit-testable on Linux CI without MLX/GPU.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

NUM_LAYERS = 40
NUM_EXPERTS = 384
TOPK_EXPERTS = 6
TRACE_RECORD_BYTES = 960  # 40 layers * (6*u16 idx + 6*u16 w) = 960 B/token
DEFAULT_MIN_TEXT_PROMPTS = 256
DEFAULT_MIN_VLM_PROMPTS = 64
DEFAULT_QB_SWEEP = (1, 2, 4, 8)
DEFAULT_DECODE_STEPS = 64
DEFAULT_STOP_GATE_MIN_PCT = 5.0
BYTES_PER_EXPERT_APPROX = 4_456_448  # ~4.25 MiB per routed expert pass (RAM ECF4)


@dataclass(frozen=True)
class TraceRowRecord:
    """Compact per-row 40L routing trace record emitted from native trace_buf."""

    request_id: str
    modality: str  # "text" | "vlm"
    domain: str
    batch_q: int
    batch_b: int
    step_idx: int
    layer_expert_union: tuple[tuple[int, ...], ...]  # length 40

    def active_expert_count(self) -> int:
        return sum(len(u) for u in self.layer_expert_union)


@dataclass(frozen=True)
class TraceStopGateSummary:
    text_prompts: int
    vlm_prompts: int
    qb_ratios: tuple[int, ...]
    mean_mixed_unique_experts: float
    mean_isolated_unique_experts: float
    moe_byte_reduction_pct: float
    wave2_stop_gate_pass: bool
    archive_bytes_estimate: int
    decode_parity_max_diff_nats: float


def estimate_archive_bytes(
    *,
    text_prompts: int = DEFAULT_MIN_TEXT_PROMPTS,
    vlm_prompts: int = DEFAULT_MIN_VLM_PROMPTS,
    decode_steps: int = DEFAULT_DECODE_STEPS,
    qb_ratios: Sequence[int] = DEFAULT_QB_SWEEP,
) -> int:
    """Compute host archive footprint at 960 B/token (84.4 MiB baseline for 256+64)."""
    total_rows = (int(text_prompts) + int(vlm_prompts)) * int(decode_steps) * len(tuple(qb_ratios))
    return total_rows * TRACE_RECORD_BYTES


def compute_wave2_stop_gate(
    mixed_layer_unions: Sequence[Sequence[Sequence[int]]],
    isolated_layer_unions: Sequence[Sequence[Sequence[int]]],
    *,
    min_reduction_pct: float = DEFAULT_STOP_GATE_MIN_PCT,
) -> tuple[float, float, float, bool]:
    """Compute real MoE-byte reduction percentage between mixed vs cohort-isolated batches."""
    if not mixed_layer_unions or not isolated_layer_unions:
        raise ValueError("mixed_layer_unions and isolated_layer_unions must be non-empty")

    def _mean_unique(batches: Sequence[Sequence[Sequence[int]]]) -> float:
        totals = []
        for layers in batches:
            totals.append(sum(len(set(int(e) for e in layer_ids)) for layer_ids in layers))
        return sum(totals) / float(len(totals))

    mixed_mean = _mean_unique(mixed_layer_unions)
    iso_mean = _mean_unique(isolated_layer_unions)
    if mixed_mean <= 0.0:
        return mixed_mean, iso_mean, 0.0, False
    reduction_pct = ((mixed_mean - iso_mean) / mixed_mean) * 100.0
    if not math.isfinite(reduction_pct):
        reduction_pct = 0.0
    return mixed_mean, iso_mean, reduction_pct, reduction_pct >= float(min_reduction_pct)


def summarize_moe_trace_records(
    records: Iterable[TraceRowRecord],
    *,
    min_reduction_pct: float = DEFAULT_STOP_GATE_MIN_PCT,
    decode_parity_max_diff_nats: float = 0.0,
) -> TraceStopGateSummary:
    """Aggregate collected 40L routing trace records into the Wave-2 stop-gate verdict."""
    rows = list(records)
    if not rows:
        raise ValueError("Cannot summarize empty trace record list")
    text_ids = {r.request_id for r in rows if r.modality == "text"}
    vlm_ids = {r.request_id for r in rows if r.modality == "vlm"}
    qb_ratios = tuple(sorted({max(1, r.batch_q // max(1, r.batch_b)) for r in rows}))

    by_step_mixed: dict[tuple[int, int], list[set[int]]] = {}
    by_step_mod: dict[tuple[int, int, str], list[set[int]]] = {}
    for rec in rows:
        if len(rec.layer_expert_union) != NUM_LAYERS:
            raise ValueError(
                f"Expected {NUM_LAYERS} layers in trace record, got {len(rec.layer_expert_union)}"
            )
        mkey = (rec.batch_b, rec.step_idx)
        ikey = (rec.batch_b, rec.step_idx, rec.modality)
        if mkey not in by_step_mixed:
            by_step_mixed[mkey] = [set() for _ in range(NUM_LAYERS)]
        if ikey not in by_step_mod:
            by_step_mod[ikey] = [set() for _ in range(NUM_LAYERS)]
        for lid, exps in enumerate(rec.layer_expert_union):
            by_step_mixed[mkey][lid].update(exps)
            by_step_mod[ikey][lid].update(exps)

    mixed_batches = [[tuple(s) for s in layers] for layers in by_step_mixed.values()]
    iso_batches: list[list[tuple[int, ...]]] = []
    for (b_val, step_idx), _ in by_step_mixed.items():
        # FIXABLE-05: Average unique-expert counts across ALL modalities at the same (B, step)
        # (never returning only mod_entries[0][lid]!).
        mod_entries = [
            layers for (mb, ms, _mod), layers in by_step_mod.items() if mb == b_val and ms == step_idx
        ]
        for entry in mod_entries:
            iso_batches.append([tuple(sorted(entry[lid])) for lid in range(NUM_LAYERS)])

    mixed_mean, iso_mean, pct, passed = compute_wave2_stop_gate(
        mixed_batches, iso_batches, min_reduction_pct=min_reduction_pct
    )
    return TraceStopGateSummary(
        text_prompts=len(text_ids),
        vlm_prompts=len(vlm_ids),
        qb_ratios=qb_ratios,
        mean_mixed_unique_experts=mixed_mean,
        mean_isolated_unique_experts=iso_mean,
        moe_byte_reduction_pct=pct,
        wave2_stop_gate_pass=passed,
        archive_bytes_estimate=estimate_archive_bytes(
            text_prompts=max(1, len(text_ids)),
            vlm_prompts=max(0, len(vlm_ids)),
            decode_steps=max(1, len({r.step_idx for r in rows})),
            qb_ratios=qb_ratios or DEFAULT_QB_SWEEP,
        ),
        decode_parity_max_diff_nats=float(decode_parity_max_diff_nats),
    )


def load_v41_model_for_trace(model_path: str | Path) -> tuple[Any, Any]:
    """Load DeepSeek-V4.1 using the REAL canonical loader `omlx.patches.deepseek_v41.loading.load()`."""
    from omlx.patches.deepseek_v41.loading import load as v41_load

    model, tokenizer = v41_load(Path(model_path))
    return model, tokenizer


def _to_2d_float_rows(logits: Any) -> list[list[float]]:
    """Normalize logits (1D/2D list, numpy array, or MLX array) to 2D float rows."""
    raw = logits.tolist() if hasattr(logits, "tolist") else logits
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Logits must be a non-empty 1D or 2D sequence")
    first = raw[0]
    if isinstance(first, (list, tuple)) and len(raw) == 1 and first and isinstance(first[0], (list, tuple)):
        raw = first
        first = raw[0]
    if isinstance(first, (list, tuple)):
        return [[float(v) for v in row] for row in raw]
    return [[float(v) for v in raw]]


def max_abs_logprob_diff_nats(batch_logits: Any, ref_logits: Any) -> float:
    """Compute exact float64 max-abs log-softmax (NLL) diff in nats between two logit matrices."""
    np_mod: Any = None
    try:
        import numpy as _np

        np_mod = _np
    except ImportError:
        np_mod = None
    if np_mod is None:
        b_rows = _to_2d_float_rows(batch_logits)
        r_rows = _to_2d_float_rows(ref_logits)
        if len(b_rows) != len(r_rows):
            raise ValueError(f"Parity row count mismatch: {len(b_rows)} vs {len(r_rows)}")
        max_diff = 0.0
        for b_row, r_row in zip(b_rows, r_rows):
            if len(b_row) != len(r_row) or not b_row:
                raise ValueError(f"Parity vocab width mismatch: {len(b_row)} vs {len(r_row)}")
            if any(not math.isfinite(v) for v in b_row) or any(not math.isfinite(v) for v in r_row):
                return float("inf")
            b_max = max(b_row)
            r_max = max(r_row)
            b_lse = b_max + math.log(math.fsum(math.exp(v - b_max) for v in b_row))
            r_lse = r_max + math.log(math.fsum(math.exp(v - r_max) for v in r_row))
            for bv, rv in zip(b_row, r_row):
                d = abs((bv - b_lse) - (rv - r_lse))
                if d > max_diff:
                    max_diff = d
        return max_diff

    b_arr = np_mod.asarray(batch_logits, dtype=np_mod.float64)
    r_arr = np_mod.asarray(ref_logits, dtype=np_mod.float64)
    if b_arr.ndim == 3 and b_arr.shape[0] == 1:
        b_arr = b_arr[0]
    if r_arr.ndim == 3 and r_arr.shape[0] == 1:
        r_arr = r_arr[0]
    if b_arr.ndim == 1:
        b_arr = b_arr[None, :]
    if r_arr.ndim == 1:
        r_arr = r_arr[None, :]
    if b_arr.shape != r_arr.shape or b_arr.size == 0:
        raise ValueError(f"Parity logit shape mismatch: {b_arr.shape} vs {r_arr.shape}")
    if not (np_mod.all(np_mod.isfinite(b_arr)) and np_mod.all(np_mod.isfinite(r_arr))):
        return float("inf")
    b_max = np_mod.max(b_arr, axis=-1, keepdims=True)
    r_max = np_mod.max(r_arr, axis=-1, keepdims=True)
    b_lp = (b_arr - b_max) - np_mod.log(np_mod.sum(np_mod.exp(b_arr - b_max), axis=-1, keepdims=True))
    r_lp = (r_arr - r_max) - np_mod.log(np_mod.sum(np_mod.exp(r_arr - r_max), axis=-1, keepdims=True))
    return float(np_mod.max(np_mod.abs(b_lp - r_lp)))


def _make_row_cache(model: Any) -> Any:
    """Allocate a fresh per-row KV cache from the loaded model."""
    maker = getattr(model, "make_cache", None)
    if callable(maker):
        return maker()
    inner = getattr(model, "model", None)
    inner_maker = getattr(inner, "make_cache", None)
    if callable(inner_maker):
        return inner_maker()
    raise RuntimeError("Model does not provide make_cache() for per-row KV cache allocation")


def _extract_batch_row_logits(
    batch_logits: Any,
    row_idx: int,
    seq_lens: Sequence[int],
    *,
    is_multiseq_flat: bool,
) -> Any:
    """Extract logits [seq_lens[row_idx], V] for row `row_idx` from batched engine output."""
    if is_multiseq_flat:
        off = sum(int(x) for x in seq_lens[:row_idx])
        return batch_logits[off : off + int(seq_lens[row_idx])]
    if isinstance(batch_logits, (list, tuple)):
        item = batch_logits[row_idx]
        if isinstance(item, (list, tuple)) and item and isinstance(item[0], (int, float)):
            row_len = int(seq_lens[row_idx])
            off = sum(int(x) for x in seq_lens[:row_idx])
            return batch_logits[off : off + row_len]
        return item
    shape = getattr(batch_logits, "shape", None)
    if shape is not None and len(shape) == 3:
        return batch_logits[row_idx]
    if shape is not None and len(shape) == 2:
        off = sum(int(x) for x in seq_lens[:row_idx])
        return batch_logits[off : off + int(seq_lens[row_idx])]
    return batch_logits[row_idx]


def _interleave_specs(
    text_specs: Sequence[dict[str, Any]],
    vlm_specs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Interleave text and VLM specs so mixed cohorts (B >= 2) actually mix modalities."""
    out: list[dict[str, Any]] = []
    for idx in range(max(len(text_specs), len(vlm_specs))):
        if idx < len(text_specs):
            out.append(text_specs[idx])
        if idx < len(vlm_specs):
            out.append(vlm_specs[idx])
    return out


def collect_live_trace(args: argparse.Namespace) -> TraceStopGateSummary:
    """Run real 40L trace collection (MUST execute only inside `.fifo_queue` on Mac Studio!)."""
    model, tokenizer = load_v41_model_for_trace(args.model_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not hasattr(model, "model") or tokenizer is None:
        raise RuntimeError("Loaded DeepSeek-V4.1 object missing model/tokenizer attributes")

    # Build deterministic prompt corpus descriptors (text + VLM x_vl vs x_txt)
    corpus_path = Path(args.corpus_jsonl) if args.corpus_jsonl else None
    if corpus_path is None or not corpus_path.is_file():
        raise FileNotFoundError(
            "Provide --corpus-jsonl containing >=256 text and >=64 VLM trace prompts "
            "for live serialized .fifo_queue execution."
        )
    prompt_specs: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                prompt_specs.append(json.loads(raw))
    text_specs = [p for p in prompt_specs if p.get("modality", "text") == "text"]
    vlm_specs = [p for p in prompt_specs if p.get("modality") == "vlm"]
    if len(text_specs) < args.min_text or len(vlm_specs) < args.min_vlm:
        raise ValueError(
            f"Corpus undersized: got {len(text_specs)} text / {len(vlm_specs)} vlm; "
            f"require >={args.min_text} / >={args.min_vlm}"
        )

    eng = getattr(model, "_metal41_engine", None)
    if eng is None:
        eng = getattr(model, "metal41_engine", None)
    if eng is None or not hasattr(eng, "forward_verify_batch"):
        raise RuntimeError(
            "DeepSeekV41Metal41Engine with forward_verify_batch() is not attached"
        )
    has_multiseq = hasattr(eng, "forward_multiseq_prefill")
    has_forward = hasattr(eng, "forward")
    resolve_slots = getattr(eng, "_resolve_cache_slots", None)

    records: list[TraceRowRecord] = []
    max_diff_nats = 0.0
    parity_steps = max(1, int(args.decode_steps))
    selected_text = text_specs[: args.min_text]
    selected_vlm = vlm_specs[: args.min_vlm]
    for qb in args.qb_ratios:
        qb_i = max(1, int(qb))
        batch_specs = _interleave_specs(selected_text, selected_vlm)
        # Dispatch each mixed cohort together as ONE batched multi-sequence call per step
        # using real DeepSeekV41Metal41Engine entrypoints (forward_multiseq_prefill /
        # forward_verify_batch / forward).
        for batch_start in range(0, len(batch_specs), qb_i):
            cohort = [s for s in batch_specs[batch_start : batch_start + qb_i] if s.get("token_ids")]
            if not cohort:
                continue
            b_sz = len(cohort)
            row_ids = [[int(t) for t in s["token_ids"]][-qb_i:] for s in cohort]
            seq_lens = [len(r) for r in row_ids]
            flat_ids = [tid for r in row_ids for tid in r]
            row_caches = [_make_row_cache(model) for _ in cohort]
            ref_caches = [_make_row_cache(model) for _ in cohort] if has_forward else []
            if callable(resolve_slots):
                slot_ids = [int(resolve_slots(rc, 1)[0][0]) for rc in row_caches]
            else:
                slot_ids = list(range(b_sz))
            seq_starts = [0] * b_sz
            is_vlm_flags = [s.get("modality") == "vlm" for s in cohort]
            has_any_vlm = any(is_vlm_flags)

            for step_idx in range(parity_steps):
                used_multiseq = bool(has_any_vlm and has_multiseq)
                if used_multiseq:
                    multiseq_meta = {
                        "num_seqs": b_sz,
                        "seq_lens": seq_lens,
                        "seq_start_pos": list(seq_starts),
                        "slot_ids": list(slot_ids),
                        "emit_logit_mask": [1] * b_sz,
                    }
                    batch_out = eng.forward_multiseq_prefill(
                        flat_ids,
                        multiseq_meta,
                        cache=row_caches[0] if b_sz == 1 else None,
                        last_token_only=False,
                        image_mask=[1 if f else 0 for f, r in zip(is_vlm_flags, row_ids) for _ in r],
                    )
                    batch_logits = batch_out[0] if isinstance(batch_out, tuple) else batch_out
                else:
                    batch_out = eng.forward_verify_batch(
                        flat_ids,
                        row_caches,
                        seq_lens=seq_lens,
                        fused_argmax_lse=False,
                        use_tree_verify=True,
                    )
                    batch_logits = batch_out[0] if isinstance(batch_out, tuple) else batch_out

                if step_idx < 64 and has_forward:
                    for row_idx in range(b_sz):
                        row_img_mask = [1] * seq_lens[row_idx] if is_vlm_flags[row_idx] else None
                        ref_out = eng.forward(
                            row_ids[row_idx],
                            cache=ref_caches[row_idx],
                            last_token_only=False,
                            image_mask=row_img_mask,
                        )
                        ref_logits = ref_out[0] if isinstance(ref_out, tuple) else ref_out
                        row_batch_logits = _extract_batch_row_logits(
                            batch_logits,
                            row_idx,
                            seq_lens,
                            is_multiseq_flat=used_multiseq,
                        )
                        diff = max_abs_logprob_diff_nats(row_batch_logits, ref_logits)
                        if diff > max_diff_nats:
                            max_diff_nats = diff
                        if not math.isfinite(diff) or diff > 0.0:
                            raise RuntimeError(
                                f"64-step decode 0.000-nat parity violated: "
                                f"row={row_idx} diff={diff:.6g} nats step={step_idx}"
                            )

                for row_idx in range(b_sz):
                    seq_starts[row_idx] += seq_lens[row_idx]

                batch_trace = getattr(eng, "last_moe_trace_buf", None)
                if batch_trace is None and isinstance(batch_out, dict):
                    batch_trace = batch_out.get("moe_layer_expert_ids")
                if not batch_trace or len(batch_trace) != b_sz:
                    raise RuntimeError(
                        "Native trace_buf (40-layer expert trace per cohort row) is not exposed "
                        "by the attached DeepSeekV41Metal41Engine"
                    )
                for row_idx, spec in enumerate(cohort):
                    row_layers = batch_trace[row_idx]
                    if len(row_layers) != NUM_LAYERS:
                        raise RuntimeError(
                            f"Native trace_buf expected {NUM_LAYERS} layers, got {len(row_layers)}"
                        )
                    layer_union = tuple(
                        tuple(sorted({int(e) for e in exps})) for exps in row_layers
                    )
                    records.append(
                        TraceRowRecord(
                            request_id=str(spec["request_id"]),
                            modality="vlm" if is_vlm_flags[row_idx] else "text",
                            domain=str(spec.get("domain", "general")),
                            batch_q=sum(seq_lens),
                            batch_b=b_sz,
                            step_idx=step_idx,
                            layer_expert_union=layer_union,
                        )
                    )

    summary = summarize_moe_trace_records(
        records,
        min_reduction_pct=args.min_reduction_pct,
        decode_parity_max_diff_nats=max_diff_nats,
    )
    (out_dir / "w0_up7_d1_trace_v3_summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="W0-UP7-D1-TRACE v3 collector")
    parser.add_argument("--model-path", required=True, help="Path to DeepSeek-V4.1 model dir")
    parser.add_argument("--corpus-jsonl", required=True, help="Prompt corpus JSONL (>=256 text, >=64 VLM)")
    parser.add_argument("--out-dir", default="artifacts/w0_up7_d1_trace_v3", help="Output directory")
    parser.add_argument("--min-text", type=int, default=DEFAULT_MIN_TEXT_PROMPTS)
    parser.add_argument("--min-vlm", type=int, default=DEFAULT_MIN_VLM_PROMPTS)
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--qb-ratios", type=int, nargs="+", default=list(DEFAULT_QB_SWEEP))
    parser.add_argument("--min-reduction-pct", type=float, default=DEFAULT_STOP_GATE_MIN_PCT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = collect_live_trace(args)
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
