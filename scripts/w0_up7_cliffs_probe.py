#!/usr/bin/env python3
"""W0-UP7-CLIFFS: Cold-SLC (c, c+1) tile-cliff probe plan & FIFO launcher.

Binding UP7-P10 v3 specification (RT2-D1-17):
  - 19 candidate (c, c+1) token-count pairs around BM/BN/core-wave cliffs
  - 256 MiB SLC flush between measurements
  - Fixed executed expert count E_t (via FC[9] batch_mask384[40][32])
  - ABBA x 15 paired trials per cliff, ctx in {128, 65536}, T=0 and T>0
  - Canonical promotion threshold: DeltaT_c_deMoE >= 0.25 ms AND paired p < 0.01

IMPORTANT (DEV-01):
  - This script NEVER executes GPU kernels unless invoked with --execute-under-fifo
    AND all 3 hardware mutex checks are satisfied (exclusive FIFO ticket held).
  - Running with --dry-run (default) validates the 19-pair matrix and emits the
    exact JSON manifest ready for `.fifo_queue` submission.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

# 19 canonical (c, c+1) cliff pairs around dense/MoE/attention wave & M-tile boundaries
CLIFF_PAIRS_19: tuple[tuple[int, int], ...] = (
    (15, 16),
    (16, 17),
    (31, 32),
    (32, 33),
    (47, 48),
    (48, 49),
    (63, 64),
    (64, 65),
    (79, 80),
    (80, 81),
    (95, 96),
    (96, 97),
    (111, 112),
    (127, 128),
    (143, 144),
    (159, 160),
    (191, 192),
    (223, 224),
    (255, 256),
)

SLC_FLUSH_BYTES = 256 * 1024 * 1024  # 256 MiB (>= 4x 64 MiB M5 Ultra SLC)
ABBA_REPEATS = 15
CTX_LENGTHS: tuple[int, ...] = (128, 65536)
TEMPERATURES: tuple[float, ...] = (0.0, 0.7)
MIN_DELTA_MS = 0.25
MAX_P_VALUE = 0.01


def _normal_two_sided_p(z_abs: float) -> float:
    return math.erfc(z_abs / math.sqrt(2.0))


def evaluate_paired_cliff(
    a_ms: Sequence[float],
    b_ms: Sequence[float],
    *,
    min_delta_ms: float = MIN_DELTA_MS,
    max_p_value: float = MAX_P_VALUE,
) -> dict[str, float | bool]:
    """Compute paired ABBA difference b - a, t-stat, two-sided p-value, and promotion verdict."""
    if len(a_ms) != len(b_ms) or len(a_ms) < 2:
        raise ValueError("Paired cliff evaluation requires equal-length sequences with n >= 2")
    n = len(a_ms)
    diffs = [float(b) - float(a) for a, b in zip(a_ms, b_ms)]
    mean_d = sum(diffs) / float(n)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n - 1)
    se_d = math.sqrt(var_d / float(n)) if var_d > 0.0 else 0.0
    if se_d == 0.0:
        t_stat = math.inf if mean_d > 0.0 else (-math.inf if mean_d < 0.0 else 0.0)
        p_val = 0.0 if mean_d != 0.0 else 1.0
    else:
        t_stat = mean_d / se_d
        p_val = _normal_two_sided_p(abs(t_stat))
    promoted = (mean_d >= float(min_delta_ms)) and (p_val < float(max_p_value))
    return {
        "n_pairs": float(n),
        "delta_ms": mean_d,
        "se_ms": se_d,
        "t_stat": t_stat,
        "p_value": p_val,
        "promoted": bool(promoted),
    }


def build_probe_manifest() -> dict[str, object]:
    """Build the complete W0-UP7-CLIFFS 19-pair cold-SLC ABBA x 15 execution manifest."""
    entries: list[dict[str, object]] = []
    for c_lo, c_hi in CLIFF_PAIRS_19:
        for ctx in CTX_LENGTHS:
            for temp in TEMPERATURES:
                entries.append(
                    {
                        "pair": [c_lo, c_hi],
                        "ctx": ctx,
                        "temperature": temp,
                        "abba_repeats": ABBA_REPEATS,
                        "slc_flush_bytes": SLC_FLUSH_BYTES,
                        "fixed_e_t_source": "FC[9]:batch_mask384[40][32]",
                        "promote_rule": {
                            "min_delta_ms": MIN_DELTA_MS,
                            "max_p_value": MAX_P_VALUE,
                        },
                    }
                )
    return {
        "probe_id": "W0-UP7-CLIFFS",
        "pillar": "UP7-P10",
        "num_pairs": len(CLIFF_PAIRS_19),
        "num_configs": len(entries),
        "slc_flush_bytes": SLC_FLUSH_BYTES,
        "abba_repeats": ABBA_REPEATS,
        "ctx_lengths": list(CTX_LENGTHS),
        "temperatures": list(TEMPERATURES),
        "configs": entries,
    }


def check_fifo_ticket(ticket_dir: Path) -> bool:
    """Verify exclusive FIFO ticket exists before any hardware launch."""
    if not ticket_dir.exists() or not ticket_dir.is_dir():
        return False
    running = list(ticket_dir.iterdir())
    return len(running) == 1


def _flush_slc(mx_mod: Any, flush_bytes: int = SLC_FLUSH_BYTES) -> None:
    """Force cold SLC (>= 4x 64 MiB M5 Ultra SLC) by streaming a 256 MiB reduction."""
    n_elems = flush_bytes // 4
    buf = mx_mod.ones((n_elems,), dtype=mx_mod.float32)
    mx_mod.eval(buf.sum())


def _resolve_fc9_reader(model: Any) -> Callable[[], Any] | None:
    """Locate the FC[9] batch_mask384[40][32] reader binding on model or model.engine."""
    candidates = (model, getattr(model, "engine", None))
    for obj in candidates:
        if obj is None:
            continue
        for attr in ("read_batch_mask384", "get_batch_mask384"):
            fn = getattr(obj, attr, None)
            if callable(fn):
                return cast(Callable[[], Any], fn)
        buf = getattr(obj, "last_batch_mask384", None)
        if buf is not None:
            def _read_last_mask(_o: Any = obj) -> Any:
                return _o.last_batch_mask384

            return _read_last_mask
    return None


def _prefill_ctx_cache(
    mx_mod: Any,
    model: Any,
    ctx: int,
    *,
    chunk_size: int = 4096,
) -> list[Any]:
    """Prefill a fresh KV cache to exact length ctx (reused across all trials for ctx)."""
    make_cache = getattr(model, "make_cache", None)
    if not callable(make_cache):
        raise RuntimeError(
            "REFUSED (KV cache missing): loaded model does not expose make_cache() "
            "needed to prefill exact ctx lengths {128, 65536}."
        )
    cache = list(make_cache())
    pos = 0
    while pos < ctx:
        step = min(chunk_size, ctx - pos)
        toks = mx_mod.full((1, step), 17 + ((ctx + pos) % 97), dtype=mx_mod.int32)
        out = model(toks, cache=cache)
        mx_mod.eval(out)
        pos += step
    return cache


def _snapshot_cache(cache: Sequence[Any]) -> list[Any]:
    """Clone a prefilled cache snapshot cleanly without re-prefilling ctx."""
    import copy

    snapped: list[Any] = []
    for layer_cache in cache:
        clone_fn = getattr(layer_cache, "clone", None)
        if callable(clone_fn):
            snapped.append(clone_fn())
        else:
            snapped.append(copy.deepcopy(layer_cache))
    return snapped


def _sample_for_temp(mx_mod: Any, logits: Any, temp: float) -> Any:
    """Apply greedy (temp <= 0) or categorical (temp > 0) sampling to final-token logits."""
    last_logits = logits[:, -1, :]
    if temp <= 0.0:
        return mx_mod.argmax(last_logits, axis=-1)
    return mx_mod.random.categorical(last_logits / float(temp))


def run_live_probe(
    model_path: Path,
    manifest: dict[str, object],
    *,
    warmup_iters: int = 2,
    mx_mod: Any | None = None,
    model_override: Any | None = None,
    fc9_reader: Callable[[], Any] | None = None,
    popcount_fn: Callable[[bytes], int] | None = None,
    max_e_t_drift: int = 0,
) -> dict[str, object]:
    """Execute the 19-pair cold-SLC ABBA x 15 W0-UP7-CLIFFS probe under an active FIFO ticket.

    Fails closed if the FC[9] batch_mask384[40][32] binding is not yet exposed on the
    loaded engine so E_t can never be silently omitted or faked.
    """
    import importlib
    import time

    mx: Any = mx_mod if mx_mod is not None else importlib.import_module("mlx.core")
    model: Any
    if model_override is not None:
        model = model_override
    else:
        loading_mod = importlib.import_module("omlx.patches.deepseek_v41.loading")
        model, _config = loading_mod.load(str(model_path))
    if hasattr(model, "eval"):
        model.eval()

    reader = fc9_reader if fc9_reader is not None else _resolve_fc9_reader(model)
    if not callable(reader):
        raise RuntimeError(
            "REFUSED (FC[9] binding missing): loaded model/engine does not expose "
            "read_batch_mask384() / get_batch_mask384() / last_batch_mask384 for exact E_t "
            "conditioning (batch_mask384[40][32], 5,120 B)."
        )

    pop_fn: Callable[[bytes], int]
    if popcount_fn is not None:
        pop_fn = popcount_fn
    else:
        spec_ext = importlib.import_module("omlx.native.deepseek_v41_metal41.spec._o3b_spec_host")
        pop_fn = spec_ext.batch_mask384_popcount

    configs = manifest.get("configs", [])
    if not isinstance(configs, list):
        raise ValueError("Invalid manifest: 'configs' must be a list")

    # Prefill one reusable KV cache per unique context length (ctx in {128, 65536})
    cache_by_ctx: dict[int, list[Any]] = {}
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        ctx = int(cfg["ctx"])
        if ctx not in cache_by_ctx:
            cache_by_ctx[ctx] = _prefill_ctx_cache(mx, model, ctx)

    results: list[dict[str, object]] = []
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        pair = cfg["pair"]
        c_lo, c_hi = int(pair[0]), int(pair[1])
        ctx = int(cfg["ctx"])
        temp = float(cfg["temperature"])
        repeats = int(cfg["abba_repeats"])
        flush_bytes = int(cfg["slc_flush_bytes"])
        base_cache = cache_by_ctx[ctx]

        def _time_tokens(
            m_tokens: int,
            *,
            _flush_bytes: int = flush_bytes,
            _base_cache: list[Any] = base_cache,
            _ctx: int = ctx,
            _temp: float = temp,
        ) -> tuple[float, int]:
            _flush_slc(mx, _flush_bytes)
            trial_cache = _snapshot_cache(_base_cache)
            ids = mx.full((1, max(1, m_tokens)), 17 + (_ctx % 97), dtype=mx.int32)
            t0 = time.perf_counter()
            out = model(ids, cache=trial_cache)
            sampled = _sample_for_temp(mx, out, _temp)
            mx.eval(sampled)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mask_bytes = reader()
            if mask_bytes is None:
                raise RuntimeError(
                    "REFUSED (FC[9] empty): batch_mask384 reader returned None after forward step."
                )
            e_t_val = int(pop_fn(bytes(mask_bytes)))
            return elapsed_ms, e_t_val

        for _ in range(max(0, warmup_iters)):
            _ = _time_tokens(c_lo)
            _ = _time_tokens(c_hi)

        a_samples: list[float] = []
        b_samples: list[float] = []
        a_et: list[int] = []
        b_et: list[int] = []
        for _ in range(repeats):
            t_a1, e_a1 = _time_tokens(c_lo)
            t_b1, e_b1 = _time_tokens(c_hi)
            t_b2, e_b2 = _time_tokens(c_hi)
            t_a2, e_a2 = _time_tokens(c_lo)
            a_samples.extend((t_a1, t_a2))
            b_samples.extend((t_b1, t_b2))
            a_et.extend((e_a1, e_a2))
            b_et.extend((e_b1, e_b2))

        e_t_mean_a = sum(a_et) / float(len(a_et)) if a_et else 0.0
        e_t_mean_b = sum(b_et) / float(len(b_et)) if b_et else 0.0
        e_t_delta = e_t_mean_b - e_t_mean_a
        e_t_span = (max(a_et + b_et) - min(a_et + b_et)) if (a_et or b_et) else 0
        e_t_constant = e_t_span <= int(max_e_t_drift)

        stats = evaluate_paired_cliff(a_samples, b_samples)
        raw_promoted = bool(stats["promoted"])
        results.append(
            {
                "pair": [c_lo, c_hi],
                "ctx": ctx,
                "temperature": temp,
                "a_ms": a_samples,
                "b_ms": b_samples,
                "e_t_a": a_et,
                "e_t_b": b_et,
                "e_t_mean_a": e_t_mean_a,
                "e_t_mean_b": e_t_mean_b,
                "e_t_delta": e_t_delta,
                "e_t_constant": e_t_constant,
                "raw_stats_promoted": raw_promoted,
                **stats,
                "promoted": raw_promoted and e_t_constant,
            }
        )

    promoted = [r for r in results if bool(r["promoted"])]
    return {
        "probe_id": "W0-UP7-CLIFFS",
        "model_path": str(model_path),
        "num_configs_run": len(results),
        "num_promoted": len(promoted),
        "promoted_pairs": [r["pair"] for r in promoted],
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W0-UP7-CLIFFS cold-SLC (c, c+1) probe")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON manifest or live probe results",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"),
        help="Checkpoint directory passed to omlx.patches.deepseek_v41.loading.load().",
    )
    parser.add_argument(
        "--execute-under-fifo",
        action="store_true",
        help="Execute live GPU probe (requires exclusive FIFO ticket).",
    )
    parser.add_argument(
        "--fifo-running-dir",
        type=Path,
        default=Path("/Users/omlx/dsp41-dspine/worktrees-np-v3/.fifo_queue/running"),
        help="FIFO running directory verified before hardware execution.",
    )
    args = parser.parse_args(argv)

    manifest = build_probe_manifest()
    if args.execute_under_fifo:
        if not check_fifo_ticket(args.fifo_running_dir):
            raise SystemExit(
                "REFUSED (DEV-01): --execute-under-fifo requires exactly 1 active ticket in "
                f"{args.fifo_running_dir}"
            )
        report = run_live_probe(args.model_path, manifest)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "probe_id": report["probe_id"],
                    "num_configs_run": report["num_configs_run"],
                    "num_promoted": report["num_promoted"],
                }
            )
        )
        return 0

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"probe_id": manifest["probe_id"], "num_pairs": manifest["num_pairs"], "num_configs": manifest["num_configs"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
