#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone 8x B200 DSpark K=5 regen + Stage-4 QAT launcher CLI (HARD HOLD!).

Defaults strictly to --dry-run config/preflight validation only. Refuses to
dispatch any remote B200/GPU job without BOTH:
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

from .launch_preflight import dispatch_with_hold_guard, plan_b200_regen_and_qat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UP-5 8x B200 DSpark K=5 regen + Stage-4 QAT launcher (READY_FOR_SPARROW_TAB36_WINNER)."
    )
    parser.add_argument("--assistant-tokens", type=float, default=2.0e9)
    parser.add_argument("--quant-format", type=str, default="mxfp4_mxfp8")
    parser.add_argument("--prefill-ratio", type=float, default=1.5)
    parser.add_argument("--option", type=str, default="option3_hybrid")
    parser.add_argument("--regen-tps", type=float, default=96_000.0)
    parser.add_argument("--separate-stage4-boot", action="store_true", default=False)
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
        plan = plan_b200_regen_and_qat(
            assistant_tokens=args.assistant_tokens,
            quant_format=args.quant_format,
            prefill_ratio=args.prefill_ratio,
            option=args.option,
            regen_tps=args.regen_tps,
            colocate_bf16_dequant=False,
            cpu_engram_stage4=True,
            in_session_stage4=not args.separate_stage4_boot,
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
