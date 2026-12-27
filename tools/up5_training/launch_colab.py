#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Colab A1-Hybrid launcher CLI (HARD HOLD: defaults strictly to --dry-run!).

Refuses to dispatch any remote Colab/GPU job without BOTH:
  --confirm-sparrow-tab36-winner <MODEL_ID>
  --execute-live
and a SHA-256-matched unlocked Sparrow Tab 36 winner manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .launch_preflight import dispatch_with_hold_guard, plan_colab_a1_hybrid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UP-5 Colab A1-Hybrid launcher (READY_FOR_SPARROW_TAB36_WINNER)."
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=128)
    parser.add_argument("--cu-balance", type=float, default=600.0)
    parser.add_argument("--cu-per-hr", type=float, default=9.5)
    parser.add_argument("--chunk-ns5", type=int, default=16)
    parser.add_argument("--r2-uri", type=str, default="r2://up5-checkpoints/sparrow-tab36")
    parser.add_argument("--mode", type=str, default="a1_hybrid")
    parser.add_argument(
        "--confirm-sparrow-tab36-winner",
        type=str,
        default=None,
        help="Explicit winning Sparrow model ID from Herdr Tab 36 (required for --execute-live).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to signed Sparrow Tab 36 winner manifest JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Validate configuration and preflight only (default).",
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        default=False,
        help="Attempt live dispatch (hard-blocked unless Tab 36 winner is confirmed and unlocked).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = plan_colab_a1_hybrid(
            batch_size=args.batch_size,
            anchors=args.anchors,
            cu_balance=args.cu_balance,
            cu_per_hr=args.cu_per_hr,
            chunk_ns5=args.chunk_ns5,
            use_r2_streaming=True,
            r2_uri=args.r2_uri,
            mode=args.mode,
        )
        result = dispatch_with_hold_guard(
            plan=plan,
            confirm_model_id=args.confirm_sparrow_tab36_winner,
            execute_live=bool(args.execute_live),
            manifest_path=args.manifest,
        )
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
