# SPDX-License-Identifier: MIT
"""UP5-P10: Hard-hold preflight checks, Colab A1-Hybrid & 8x B200 planners.

HARD HOLD: Every launch entrypoint refuses to dispatch remote GPU jobs unless
--confirm-sparrow-tab36-winner <MODEL_ID> AND --execute-live AND a valid
unlocked winner manifest (matching UP5_LAUNCH_UNLOCK_SHA256) are all provided.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import CAMPAIGN_STATUS, HARD_HOLD_REASON

UNLOCKED_STATUS = "SPARROW_TAB36_WINNER_LOCKED"
VALID_QUANT_FORMATS: frozenset[str] = frozenset({"mxfp4_mxfp8", "oq4e_affine_gs64", "oqe_mixed"})
GPU_MODULE_NAMES: tuple[str, ...] = ("torch", "mlx", "jax", "cupy")

COLAB_USABLE_VRAM_GIB = 95.59
COLAB_NVME_CAP_GB = 236.0
A1_HYBRID_CKPT_GB = 101.29
A1_NO_MASTER_CKPT_GB = 43.69
B200_USABLE_VRAM_GIB_PER_GPU = 179.10
B200_PRICE_USD_PER_HR = 60.423
B200_STANDALONE_GPU_ENGRAM_KV_GIB = 837.0
B200_COLOCATED_CPU_ENGRAM_KV_GIB = 584.4


def assert_zero_gpu_modules_loaded() -> None:
    """Verify no GPU/ML framework module is loaded during CPU-only preflight/CI."""
    loaded = [name for name in GPU_MODULE_NAMES if name in sys.modules]
    if loaded:
        raise RuntimeError(f"forbidden GPU framework module(s) loaded in CPU CI: {loaded}")


def validate_r2_checkpoint_config(
    r2_uri: str,
    use_r2_streaming: bool,
    keep_local_curr_and_prev: bool,
    ckpt_gb: float = A1_HYBRID_CKPT_GB,
) -> dict[str, Any]:
    """Validate Cloudflare R2 streaming checkpoint settings & NVMe overflow guard."""
    if keep_local_curr_and_prev and (2.0 * ckpt_gb + 55.0) > COLAB_NVME_CAP_GB:
        raise ValueError(
            f"Local curr+prev ({2.0 * ckpt_gb + 55.0:.2f} GB) overflows Colab NVMe "
            f"({COLAB_NVME_CAP_GB:.1f} GB). Enable Cloudflare R2 direct streaming!"
        )
    if use_r2_streaming and not r2_uri.startswith("r2://"):
        raise ValueError(f"Cloudflare R2 streaming URI must start with 'r2://', got {r2_uri!r}")
    return {
        "r2_uri": r2_uri,
        "use_r2_streaming": use_r2_streaming,
        "nvme_safe": True,
        "egress_cost_usd_per_gb": 0.0,
    }


def plan_colab_a1_hybrid(
    batch_size: int = 16,
    anchors: int = 128,
    cu_balance: float = 600.0,
    cu_per_hr: float = 9.5,
    chunk_ns5: int = 16,
    use_r2_streaming: bool = True,
    r2_uri: str = "r2://up5-checkpoints/sparrow-tab36",
    mode: str = "a1_hybrid",
    frag_factor: float = 1.15,
    lr: float = 1e-4,
    has_fp32_master: bool = True,
) -> dict[str, Any]:
    """Validate and plan Colab A1-Hybrid full-GPU-grad training with chunk=16 NS5."""
    if cu_balance < 0.0 or cu_per_hr <= 0.0:
        raise ValueError("cu_balance must be >= 0 and cu_per_hr > 0")
    if chunk_ns5 != 16:
        raise ValueError(f"UP5-P10 requires micro-batched chunk=16 NS5, got chunk_ns5={chunk_ns5}")
    if mode == "a1_fused":
        raise ValueError(
            "Drop-in A1-Fused is OVERTURNED (breaks multi-chunk Muon accum -> "
            "8.41x-15.58x NS5 slowdown). Use mode='a1_hybrid' full GPU grads!"
        )
    if mode != "a1_hybrid":
        raise ValueError(f"unsupported Colab mode: {mode!r}")
    if (not has_fp32_master) and lr <= 1e-5:
        raise ValueError(
            f"BF16 no-master optimizer freezes updates at lr={lr} (61x below half-ULP 6.1e-5 at |w|=0.02)"
        )

    # Exact RT2-D2 w04 calibrated A1-Hybrid raw GiB (YOCO-2600, FP32 chunk=16 NS5 = 2.36 GiB).
    if batch_size == 16 and anchors == 128:
        raw_gib = 78.93
    elif batch_size == 24 and anchors == 128:
        raw_gib = 79.80
    elif batch_size == 32 and anchors == 64:
        raw_gib = 78.77
    else:
        raw_gib = 75.50 + 0.0017 * float(batch_size * anchors)
    vram_gib = raw_gib * frag_factor
    if vram_gib > COLAB_USABLE_VRAM_GIB:
        raise ValueError(
            f"A1-Hybrid B={batch_size} anc={anchors} needs {vram_gib:.2f} GiB > "
            f"{COLAB_USABLE_VRAM_GIB:.2f} GiB usable Colab VRAM"
        )
    r2_info = validate_r2_checkpoint_config(
        r2_uri=r2_uri,
        use_r2_streaming=use_r2_streaming,
        keep_local_curr_and_prev=not use_r2_streaming,
        ckpt_gb=A1_HYBRID_CKPT_GB,
    )
    est_hours = cu_balance / cu_per_hr
    return {
        "status": CAMPAIGN_STATUS,
        "mode": mode,
        "batch_size": batch_size,
        "anchors": anchors,
        "chunk_ns5": chunk_ns5,
        "ns5_scratch_gib": 2.36,
        "raw_vram_gib": round(raw_gib, 2),
        "est_vram_gib": round(vram_gib, 2),
        "frag_factor": frag_factor,
        "usable_vram_gib": COLAB_USABLE_VRAM_GIB,
        "cu_balance": cu_balance,
        "cu_per_hr": cu_per_hr,
        "est_hours": round(est_hours, 2),
        "cu_band_hours": (round(cu_balance / 10.05, 1), round(cu_balance / 8.90, 1)),
        "r2_checkpoint": r2_info,
        "restarts_per_63h_est": (3, 7),
    }


def plan_b200_regen_and_qat(
    assistant_tokens: float = 2.0e9,
    quant_format: str = "mxfp4_mxfp8",
    prefill_ratio: float = 1.5,
    option: str = "option3_hybrid",
    regen_tps: float = 96_000.0,
    colocate_bf16_dequant: bool = False,
    cpu_engram_stage4: bool = True,
    in_session_stage4: bool = True,
) -> dict[str, Any]:
    """Plan standalone 8x B200 DSpark K=5 speculative regen + Stage-4 QUASAR QAT."""
    if quant_format not in VALID_QUANT_FORMATS:
        raise ValueError(f"unsupported quant_format: {quant_format!r}")
    if colocate_bf16_dequant:
        raise ValueError(
            "BF16 dequantized colocation hits 187.5 GiB/GPU > 179.1 GiB/GPU OOM on 8x B200"
        )
    if regen_tps <= 0.0 or assistant_tokens <= 0.0 or prefill_ratio < 0.0:
        raise ValueError("token counts, prefill_ratio, and regen_tps must be valid non-negative/positive")
    if option not in ("option1_full_regen", "option2_offpolicy", "option3_hybrid"):
        raise ValueError(f"unsupported regen option: {option!r}")

    eff_regen_tokens = (
        0.0 if option == "option2_offpolicy" else (1.0e9 if option == "option3_hybrid" else assistant_tokens)
    )
    needs_custom_affine_kernel = quant_format != "mxfp4_mxfp8"
    eff_tps = min(regen_tps, 63_400.0) if needs_custom_affine_kernel else regen_tps
    decode_hr = (eff_regen_tokens / eff_tps) / 3600.0 if eff_regen_tokens > 0.0 else 0.0
    prefill_hr = ((eff_regen_tokens * prefill_ratio) / 250_000.0) / 3600.0 if eff_regen_tokens > 0.0 else 0.0
    regen_usd = (decode_hr + prefill_hr) * B200_PRICE_USD_PER_HR
    stage4_hr = 0.902 if in_session_stage4 else 1.402
    stage4_usd = stage4_hr * B200_PRICE_USD_PER_HR
    stage4_vram_per_gpu = 114.75 if cpu_engram_stage4 else 138.35
    if stage4_vram_per_gpu > B200_USABLE_VRAM_GIB_PER_GPU:
        raise ValueError("Stage-4 exceeds B200 usable HBM3e")
    return {
        "status": CAMPAIGN_STATUS,
        "quant_format": quant_format,
        "option": option,
        "standalone_kv_gib": B200_STANDALONE_GPU_ENGRAM_KV_GIB,
        "colocated_cpu_engram_kv_gib": B200_COLOCATED_CPU_ENGRAM_KV_GIB,
        "home_weight_upload_gb": 0.0,
        "dc_side_oq_recipe_upload_mb_lt": 1024.0,
        "needs_custom_affine_gs64_kernel": needs_custom_affine_kernel,
        "effective_regen_tps": eff_tps,
        "regen_assistant_tokens": eff_regen_tokens,
        "regen_decode_hr": round(decode_hr, 2),
        "regen_prefill_hr": round(prefill_hr, 2),
        "regen_usd": round(regen_usd, 2),
        "stage4_qat_hr": stage4_hr,
        "stage4_qat_usd": round(stage4_usd, 2),
        "stage4_vram_gib_per_gpu": stage4_vram_per_gpu,
        "stage4_cpu_engram": cpu_engram_stage4,
        "fsdp2_group_alignment": 32,
        "pilot_required_usd": 10.0,
    }


def assert_sparrow_tab36_winner_unlocked(
    confirm_model_id: str | None,
    execute_live: bool,
    manifest_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed hard-hold guard blocking all live GPU/Colab/B200 dispatches."""
    if not execute_live:
        return {"unlocked": False, "mode": "dry_run", "status": CAMPAIGN_STATUS}
    if not confirm_model_id or not confirm_model_id.strip():
        raise RuntimeError(
            f"{HARD_HOLD_REASON} Missing required --confirm-sparrow-tab36-winner <MODEL_ID>."
        )
    if manifest_path is None or not manifest_path.is_file():
        raise RuntimeError(
            f"{HARD_HOLD_REASON} Missing signed Sparrow Tab 36 winner manifest file."
        )
    raw_bytes = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    env_map = os.environ if env is None else env
    expected_sha = env_map.get("UP5_LAUNCH_UNLOCK_SHA256", "").strip().lower()
    if expected_sha != actual_sha:
        raise RuntimeError(
            f"{HARD_HOLD_REASON} UP5_LAUNCH_UNLOCK_SHA256 does not match winner manifest digest."
        )
    manifest = json.loads(raw_bytes.decode("utf-8"))
    if manifest.get("status") != UNLOCKED_STATUS:
        raise RuntimeError(
            f"{HARD_HOLD_REASON} Manifest status is {manifest.get('status')!r}, expected {UNLOCKED_STATUS!r}."
        )
    if str(manifest.get("model_id", "")).strip() != confirm_model_id.strip():
        raise RuntimeError(
            f"{HARD_HOLD_REASON} --confirm-sparrow-tab36-winner does not match manifest model_id."
        )
    ckpt_sha = str(manifest.get("checkpoint_sha256", "")).strip().lower()
    if len(ckpt_sha) != 64 or not all(ch in "0123456789abcdef" for ch in ckpt_sha):
        raise RuntimeError(f"{HARD_HOLD_REASON} Invalid 64-hex checkpoint_sha256.")
    if manifest.get("preflight_b200_pilot_passed") is not True:
        raise RuntimeError(f"{HARD_HOLD_REASON} preflight_b200_pilot_passed must be True.")
    if manifest.get("r2_streaming_enabled") is not True:
        raise RuntimeError(f"{HARD_HOLD_REASON} r2_streaming_enabled must be True.")
    if manifest.get("quant_format") not in VALID_QUANT_FORMATS:
        raise RuntimeError(f"{HARD_HOLD_REASON} Invalid quant_format {manifest.get('quant_format')!r}.")
    return {
        "unlocked": True,
        "mode": "execute_live",
        "status": UNLOCKED_STATUS,
        "model_id": confirm_model_id.strip(),
        "manifest_sha256": actual_sha,
    }


def dispatch_with_hold_guard(
    plan: dict[str, Any],
    confirm_model_id: str | None,
    execute_live: bool,
    manifest_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    dispatcher: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run hard-hold validation; execute live only if unlocked & dispatcher injected."""
    assert_zero_gpu_modules_loaded()
    gate = assert_sparrow_tab36_winner_unlocked(
        confirm_model_id=confirm_model_id,
        execute_live=execute_live,
        manifest_path=manifest_path,
        env=env,
    )
    if not execute_live:
        return {"dispatched": False, "gate": gate, "plan": plan}
    if dispatcher is None:
        raise NotImplementedError(
            "Live remote GPU dispatch is disabled in this offline CI build (no dispatcher configured)."
        )
    receipt = dispatcher(plan, gate)
    return {"dispatched": True, "gate": gate, "plan": plan, "receipt": receipt}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UP-5 Track II unified preflight launcher (READY_FOR_SPARROW_TAB36_WINNER)."
    )
    parser.add_argument("--target", choices=("colab", "b200"), default="colab")
    parser.add_argument("--cu-balance", type=float, default=600.0)
    parser.add_argument("--quant-format", type=str, default="mxfp4_mxfp8")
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
        if args.target == "colab":
            plan = plan_colab_a1_hybrid(cu_balance=args.cu_balance)
        else:
            plan = plan_b200_regen_and_qat(quant_format=args.quant_format)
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


__all__ = [
    "A1_HYBRID_CKPT_GB",
    "A1_NO_MASTER_CKPT_GB",
    "B200_COLOCATED_CPU_ENGRAM_KV_GIB",
    "B200_PRICE_USD_PER_HR",
    "B200_STANDALONE_GPU_ENGRAM_KV_GIB",
    "B200_USABLE_VRAM_GIB_PER_GPU",
    "COLAB_NVME_CAP_GB",
    "COLAB_USABLE_VRAM_GIB",
    "GPU_MODULE_NAMES",
    "UNLOCKED_STATUS",
    "VALID_QUANT_FORMATS",
    "assert_sparrow_tab36_winner_unlocked",
    "assert_zero_gpu_modules_loaded",
    "build_parser",
    "dispatch_with_hold_guard",
    "main",
    "plan_b200_regen_and_qat",
    "plan_colab_a1_hybrid",
    "validate_r2_checkpoint_config",
]


if __name__ == "__main__":
    raise SystemExit(main())
