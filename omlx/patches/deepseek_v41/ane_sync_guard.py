# SPDX-License-Identifier: Apache-2.0
"""Pure-Python ANE safety, admission, canary, and ViT-overlap guards (UP1-P14).

Zero macOS-only .so / MLX / CoreML / Torch imports so this module imports and
tests cleanly in pure-Python Linux CI as well as on Apple Silicon.

Locked v3 invariants enforced (RT2-D2):
  1. Explicit NP-3 MODE1 RAM admission guard (avail_+vis >= 14.0 GiB including
     +1.050 GiB NP-12 ViT aned FP16 charge; fails closed without MODE1 because
     Set 24 grows +5.1244 GiB -> 11.876 GiB < 14.0 GiB).
  2. Float32 ANE input scale guard (scales >= 2^-14 = 6.103515625e-5, finite,
     target_max = min(1024.0, 16384.0 / max(w_l1, 1.0))) fixing
     ane_prefill.py:203-210 bf16->fp16 zero-underflow & real_div Inf/NaN.
  3. Fail-closed coremltools#2912 load serializer + timeout/latency canary and
     coremltools#2821 RMSNorm epsilon inflation canary.
  4. Track O ViT || pre-image text overlap planner & executor (exact parity,
     zero output change, sequential fallback when pre-image text is empty or
     when the ANE canary fails closed).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")
U = TypeVar("U")

# Locked v3 §5.2 constants (GiB) — mirrored verbatim in ane_metal41_bridge.h.
HW_MEMSIZE_GIB = 512.0
IOGPU_WIRED_LIMIT_GIB = 486.3994
BUDGET_AFTER_VIS_GIB = 491.116
SAM_RESERVE_GIB = 2.000
MIN_AVAIL_PLUS_VIS_GIB = 14.0
NP12_VIT_ANED_FP16_GIB = 1.050
NO_MODE1_SET24_DELTA_GIB = 5.1244
SYNC_4K_RING_GIB = 0.3125
P5_4K_RING_GIB = 0.035
T1C_RING_GIB = 0.15625
T_GT_0_2DEEP_GIB = 0.077
L20_PROBE_GIB = 0.064

K_V3_RESIDENCY_ACTIVE_SETS = 24
MAX_RESIDENCY_SETS = 32
MAX_DMA_MAP_SLOTS = 24
MAX_ACTIVE_DMA_SLOTS = 8

# Exact IEEE FP16 normal floor (2^-14) and ANE FP16 accumulator safety ceiling.
FP16_MIN_NORMAL = 2.0**-14  # 6.103515625e-5
ANE_FP16_SAFE_ACCUM_MAX = 16384.0  # 2x below 32,768.0 ANE FP16 cutoff
ANE_FP16_DEFAULT_TARGET_MAX = 1024.0


@dataclass(frozen=True)
class AneRamAdmissionInput:
    np3_mode1_active: bool = False
    base_wired_gib: float = 472.116
    sam_reserve_gib: float = SAM_RESERVE_GIB
    ring_gib: float = SYNC_4K_RING_GIB
    extra_ane_gib: float = 0.0
    vit_aned_fp16_gib: float = NP12_VIT_ANED_FP16_GIB
    extra_residency_sets: int = 0
    dma_map_slots: int = 8


@dataclass(frozen=True)
class AneRamAdmissionResult:
    admitted: bool
    total_wired_gib: float
    avail_plus_vis_gib: float
    reason: str


def check_ane_ram_admission(inp: AneRamAdmissionInput) -> AneRamAdmissionResult:
    """Fail-closed RAM admission check matching v41::ane::check_ane_ram_admission."""
    if not all(
        math.isfinite(v)
        for v in (
            inp.base_wired_gib,
            inp.sam_reserve_gib,
            inp.ring_gib,
            inp.extra_ane_gib,
            inp.vit_aned_fp16_gib,
        )
    ):
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=float("nan"),
            avail_plus_vis_gib=float("nan"),
            reason="Non-finite RAM admission input",
        )
    if (
        inp.base_wired_gib < 0.0
        or inp.ring_gib < 0.0
        or inp.extra_ane_gib < 0.0
        or inp.vit_aned_fp16_gib < 0.0
    ):
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=inp.base_wired_gib,
            avail_plus_vis_gib=BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - inp.base_wired_gib,
            reason=(
                "Negative RAM charge rejected "
                "(base_wired/ring/extra_ane/vit_aned_fp16 must be >= 0)"
            ),
        )
    if inp.sam_reserve_gib < SAM_RESERVE_GIB:
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=inp.base_wired_gib,
            avail_plus_vis_gib=BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - inp.base_wired_gib,
            reason=(
                f"sam_reserve_gib {inp.sam_reserve_gib:.4f} GiB < "
                f"{SAM_RESERVE_GIB:.4f} GiB hard floor"
            ),
        )
    if not inp.np3_mode1_active:
        no_mode1_wired = (
            inp.base_wired_gib
            + NO_MODE1_SET24_DELTA_GIB
            + inp.ring_gib
            + inp.extra_ane_gib
            + inp.vit_aned_fp16_gib
        )
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=no_mode1_wired,
            avail_plus_vis_gib=BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - no_mode1_wired,
            reason=(
                "NP-3 MODE1 must be active on all P>=1 before ANE admission "
                "(otherwise Set 24 grows +5.1244 GiB)"
            ),
        )
    if inp.extra_residency_sets != 0:
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=inp.base_wired_gib,
            avail_plus_vis_gib=BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - inp.base_wired_gib,
            reason=(
                "UP1-D2-SYNC requires +0 new MTLResidencySets "
                f"(must reuse Set 24 within kV3ResidencyActiveSets={K_V3_RESIDENCY_ACTIVE_SETS})"
            ),
        )
    if inp.dma_map_slots < 0 or inp.dma_map_slots > MAX_ACTIVE_DMA_SLOTS:
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=inp.base_wired_gib,
            avail_plus_vis_gib=BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - inp.base_wired_gib,
            reason=(
                f"ANE DMA map slots {inp.dma_map_slots} exceed <= {MAX_ACTIVE_DMA_SLOTS}/"
                f"{MAX_DMA_MAP_SLOTS} safety cap"
            ),
        )
    total = (
        inp.base_wired_gib
        + inp.ring_gib
        + inp.extra_ane_gib
        + inp.vit_aned_fp16_gib
    )
    avail = BUDGET_AFTER_VIS_GIB - inp.sam_reserve_gib - total
    if not (math.isfinite(total) and math.isfinite(avail)):
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=total,
            avail_plus_vis_gib=avail,
            reason="Non-finite RAM admission input",
        )
    if total > IOGPU_WIRED_LIMIT_GIB:
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=total,
            avail_plus_vis_gib=avail,
            reason=(
                f"Total wired RAM {total:.4f} GiB exceeds "
                f"iogpu.wired_limit_mb ({IOGPU_WIRED_LIMIT_GIB:.4f} GiB)"
            ),
        )
    if avail < MIN_AVAIL_PLUS_VIS_GIB:
        return AneRamAdmissionResult(
            admitted=False,
            total_wired_gib=total,
            avail_plus_vis_gib=avail,
            reason=(
                f"avail_+vis {avail:.4f} GiB < {MIN_AVAIL_PLUS_VIS_GIB:.4f} GiB hard floor"
            ),
        )
    return AneRamAdmissionResult(
        admitted=True,
        total_wired_gib=total,
        avail_plus_vis_gib=avail,
        reason="OK",
    )


def compute_ane_target_max(w_l1_max: float) -> float:
    """Compute safe pre-conv FP16 activation peak so ||W||_1 * target_max <= 16,384."""
    if not math.isfinite(w_l1_max) or w_l1_max < 0.0:
        raise ValueError(f"w_l1_max must be finite and non-negative, got {w_l1_max!r}")
    return min(ANE_FP16_DEFAULT_TARGET_MAX, ANE_FP16_SAFE_ACCUM_MAX / max(w_l1_max, 1.0))


def compute_ane_fp16_scale(
    row_abs_max: float,
    w_l1_max: float = 1.0,
    max_scale_exp: int = 4,
) -> float:
    """Compute finite float32 power-of-2 ANE input scale >= 2^-14.

    Fixes ane_prefill.py:203-210 where bf16->fp16 downcast flushed input_scale
    to 0.0 at max > 1024 * 2^24, causing real_div Inf/NaN, and where ||W||_1 >= 32
    overflowed ANE's 32,768.0 FP16 accumulator cutoff.
    """
    if not math.isfinite(row_abs_max) or row_abs_max < 0.0:
        raise ValueError(f"row_abs_max must be finite and >= 0, got {row_abs_max!r}")
    target_max = compute_ane_target_max(w_l1_max)
    safe_max = max(row_abs_max, 1e-20)
    raw_exp = math.floor(math.log2(target_max / safe_max))
    # Clamp exponent to [-14, max_scale_exp] so scale stays a normal FP16 value.
    clamped_exp = max(-14, min(max_scale_exp, raw_exp))
    scale = math.ldexp(1.0, clamped_exp)
    if scale < FP16_MIN_NORMAL or not math.isfinite(scale):
        raise AssertionError(f"Computed invalid ANE scale {scale!r}")
    return scale


# Process-wide serializer for coremltools MLModel(contentsOf:) / ANE loads (#2912).
_GLOBAL_ANE_LOAD_LOCK = threading.Lock()


class AneLoadSerializer:
    """Context manager serializing all ANE/CoreML model loads process-wide (#2912)."""

    def __enter__(self) -> AneLoadSerializer:
        _GLOBAL_ANE_LOAD_LOCK.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _GLOBAL_ANE_LOAD_LOCK.release()


@dataclass(frozen=True)
class AneCanaryResult:
    ok: bool
    reason: str
    elapsed_ms: float
    value: object = None


def run_ane_load_canary(
    load_fn: Callable[[], T],
    *,
    timeout_s: float = 30.0,
    max_latency_ms: float = 250.0,
    canary_eval_fn: Callable[[T], float] | None = None,
    serialize: bool = True,
) -> AneCanaryResult:
    """Fail-closed load-timeout & CPU-fallback canary (coremltools#2912).

    Detects:
      - hung ANECompilerService / aned SIGBUS load exceeding ``timeout_s``
      - silent CPU fallback via canary evaluation latency exceeding ``max_latency_ms``
      - any exception raised during load or canary evaluation
    """
    if timeout_s <= 0.0 or not math.isfinite(timeout_s):
        return AneCanaryResult(False, "Invalid timeout_s", 0.0)

    def _run_one() -> tuple[T, float]:
        t0 = time.perf_counter()
        if serialize:
            with AneLoadSerializer():
                loaded = load_fn()
        else:
            loaded = load_fn()
        eval_ms = 0.0
        if canary_eval_fn is not None:
            te0 = time.perf_counter()
            out_val = canary_eval_fn(loaded)
            eval_ms = (time.perf_counter() - te0) * 1000.0
            if not math.isfinite(out_val):
                raise ValueError(f"Non-finite canary output: {out_val!r}")
        else:
            eval_ms = (time.perf_counter() - t0) * 1000.0
        return loaded, eval_ms

    t_start = time.perf_counter()
    # Do not block on shutdown(wait=True) if load_fn hangs inside aned (#2912).
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(_run_one)
    try:
        loaded, eval_ms = fut.result(timeout=timeout_s)
    except FuturesTimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        return AneCanaryResult(
            ok=False,
            reason=f"coremltools#2912 fail-closed: ANE load/canary timed out after {timeout_s:.3f}s",
            elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
        )
    except Exception as exc:
        pool.shutdown(wait=False)
        return AneCanaryResult(
            ok=False,
            reason=f"coremltools#2912 fail-closed: ANE load/canary error: {exc}",
            elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
        )
    else:
        pool.shutdown(wait=True)

    if canary_eval_fn is not None and eval_ms > max_latency_ms:
        return AneCanaryResult(
            ok=False,
            reason=(
                f"coremltools#2912 fail-closed: canary latency {eval_ms:.2f} ms > "
                f"{max_latency_ms:.2f} ms (suspected silent CPU fallback)"
            ),
            elapsed_ms=eval_ms,
        )
    return AneCanaryResult(ok=True, reason="OK", elapsed_ms=eval_ms, value=loaded)


def explicit_rmsnorm_reference(
    x: Sequence[float],
    weight: Sequence[float],
    eps: float = 1e-6,
) -> list[float]:
    """Explicit x * rsqrt(mean(x^2) + eps) * w bypassing CoreML nn.RMSNorm (#2821).

    Uses max-scaled internal accumulation (x/m)^2 + eps/m^2 (NOT + eps!) so
    eps is never inflated by max(|x|)^2 (avoiding coremltools#2821).
    """
    n = len(x)
    if n == 0 or len(weight) != n:
        raise ValueError("x and weight must be non-empty sequences of equal length")
    m = max(abs(float(v)) for v in x)
    if not math.isfinite(m):
        raise ValueError("Non-finite input to RMSNorm")
    if m == 0.0:
        return [0.0] * n
    scaled_sq = sum((float(v) / m) ** 2 for v in x) / n
    # Exact scaling: sqrt(mean((x/m)^2) + eps/m^2) * m == sqrt(mean(x^2) + eps).
    inv_rms = 1.0 / (m * math.sqrt(scaled_sq + (eps / (m * m))))
    return [float(v) * inv_rms * float(w) for v, w in zip(x, weight)]


@dataclass(frozen=True)
class RmsNormCanaryResult:
    ok: bool
    rel_l2_error: float
    reason: str


def check_rmsnorm_epsilon_canary(
    cand_fn: Callable[[list[float], list[float], float], Sequence[float]],
    *,
    eps: float = 1e-6,
    scale: float = 1e4,
    max_rel_l2: float = 1e-2,
    dim: int = 16,
) -> RmsNormCanaryResult:
    """Detect coremltools#2821 eps * max(|x|)^2 inflation on converted RMSNorm."""
    if dim <= 0 or not math.isfinite(scale) or scale <= 0.0:
        return RmsNormCanaryResult(False, float("inf"), "Invalid canary parameters")
    # Small normal channel vector paired with an outlier-scale test catches
    # both per-tensor max-scaling eps*max^2 inflation and FP16 underflow.
    x = [0.25 if i > 0 else scale for i in range(dim)]
    w = [1.0] * dim
    ref = explicit_rmsnorm_reference(x, w, eps=eps)
    try:
        got = [float(v) for v in cand_fn(x, w, eps)]
    except Exception as exc:
        return RmsNormCanaryResult(False, float("inf"), f"RMSNorm canary error: {exc}")
    if len(got) != dim or any(not math.isfinite(v) for v in got):
        return RmsNormCanaryResult(
            False, float("inf"), "coremltools#2821 fail-closed: non-finite or shape-mismatched output"
        )
    diff_sq = sum((a - b) ** 2 for a, b in zip(got, ref))
    ref_sq = sum(b * b for b in ref)
    rel_l2 = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)
    if rel_l2 > max_rel_l2:
        return RmsNormCanaryResult(
            False,
            rel_l2,
            f"coremltools#2821 fail-closed: rel_l2={rel_l2:.6f} > {max_rel_l2:.6f} (suspected eps*max^2 bug)",
        )
    # Also test a tiny-magnitude row where eps_eff = eps * m^2 dominates directly
    # if a converter substitutes m from an outlier magnitude (eps = 1e-6, m = 1e4 -> 100.0).
    x_tiny = [1e-4] * dim
    ref_tiny = explicit_rmsnorm_reference(x_tiny, w, eps=eps)
    try:
        got_tiny = [float(v) for v in cand_fn(x_tiny, w, eps)]
    except Exception as exc:
        return RmsNormCanaryResult(False, float("inf"), f"RMSNorm tiny-row canary error: {exc}")
    if len(got_tiny) != dim or any(not math.isfinite(v) for v in got_tiny):
        return RmsNormCanaryResult(
            False, float("inf"), "coremltools#2821 fail-closed: non-finite tiny-row output"
        )
    diff_t = sum((a - b) ** 2 for a, b in zip(got_tiny, ref_tiny))
    ref_t = sum(b * b for b in ref_tiny)
    rel_l2_t = math.sqrt(diff_t) / max(math.sqrt(ref_t), 1e-12)
    worst = max(rel_l2, rel_l2_t)
    if rel_l2_t > max_rel_l2:
        return RmsNormCanaryResult(
            False,
            worst,
            f"coremltools#2821 fail-closed: tiny-row rel_l2={rel_l2_t:.6f} > {max_rel_l2:.6f} (suspected eps*max^2 bug)",
        )
    return RmsNormCanaryResult(True, worst, "OK")


@dataclass(frozen=True)
class VitPreimageOverlapPlan:
    can_overlap: bool
    preimage_end: int
    first_image_start: int
    reason: str


def plan_vit_preimage_overlap(
    image_spans: Sequence[tuple[int, int]],
    total_seq_len: int,
) -> VitPreimageOverlapPlan:
    """Plan Track O ViT || pre-image text overlap strictly ahead of first image span."""
    if not image_spans or total_seq_len <= 0:
        return VitPreimageOverlapPlan(False, 0, total_seq_len, "no_images")
    first_start = min(int(s) for s, _ in image_spans)
    if first_start < 0 or first_start > total_seq_len:
        return VitPreimageOverlapPlan(False, 0, total_seq_len, "invalid_span")
    if first_start == 0:
        return VitPreimageOverlapPlan(False, 0, 0, "no_preimage_text")
    return VitPreimageOverlapPlan(True, first_start, first_start, "overlap_enabled")


@dataclass(frozen=True)
class VitPreimageOverlapResult:
    vit_output: object
    preimage_output: object
    overlapped: bool
    reason: str


def run_vit_preimage_overlap(
    image_spans: Sequence[tuple[int, int]],
    total_seq_len: int,
    vit_fn: Callable[[], T],
    preimage_fn: Callable[[int], U] | None = None,
    *,
    ane_healthy: bool = True,
) -> VitPreimageOverlapResult:
    """Execute ViT concurrently with pre-image text prefill (exact parity).

    Falls back sequentially when there is no pre-image text, when no
    ``preimage_fn`` is supplied, or when ``ane_healthy`` is False.
    """
    plan = plan_vit_preimage_overlap(image_spans, total_seq_len)
    if not plan.can_overlap or preimage_fn is None or not ane_healthy:
        pre_out = preimage_fn(plan.preimage_end) if (preimage_fn is not None and plan.preimage_end > 0) else None
        vit_out = vit_fn()
        return VitPreimageOverlapResult(
            vit_output=vit_out,
            preimage_output=pre_out,
            overlapped=False,
            reason=plan.reason if ane_healthy else "ane_canary_unhealthy",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        vit_fut = pool.submit(vit_fn)
        pre_fut = pool.submit(preimage_fn, plan.preimage_end)
        vit_out = vit_fut.result()
        pre_out = pre_fut.result()
    return VitPreimageOverlapResult(
        vit_output=vit_out,
        preimage_output=pre_out,
        overlapped=True,
        reason="overlap_enabled",
    )
