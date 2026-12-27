# SPDX-License-Identifier: MIT
"""Segregated Track B TB-4 opt-in routing & Dual-ANE T4 late-dense fallback (OFF by default).

Implements locked Next-Pillars v3 TB-4 / RT1-D2-23:
  1. ``--opt-in-nondet-moe-combine`` (default=False):
     - M <= 1024: B_n = 1 FP32 atomic W2 accumulate (<= 20.00 MiB <= 64 MiB SLC).
     - 1024 < M <= 4096: N-Band-Ordered Atomic W2 (B_n = 2, cols = 2560, 40.00 MiB <= 64 MiB SLC,
       ZERO extra W2 weight reads).
     - 4096 < M <= 8192: N-Band-Ordered Atomic W2 (B_n = 4, cols = 1280, 40.00 MiB <= 64 MiB SLC,
       ZERO extra W2 weight reads).
  2. ``--opt-in-ane-late-dense`` (default=False):
     - Segregated Dual-ANE T4 late-dense (L20..L39) fallback using B_scaled_fp16_tok_ch.
     - Strictly auto-OFF whenever CED is active.
     - Activates ONLY on forced full-40L L <= 4096 or echo=True.
     - Permanently bans rejected a8_prefill (72.66% 16K argmax).
"""

from __future__ import annotations

import struct
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

# Exact single-source constants mirroring moe/moe_c4_b2_pack.h and v41_metal41_abi.h
TB4_W2_TOTAL_NT64: int = 80
TB4_W2_HIDDEN_DIM: int = 5120
TB4_ATOMIC_W2_M1_MAX: int = 1024
TB4_ATOMIC_W2_M2_MAX: int = 4096
TB4_MAX_PREFILL_CHUNK: int = 8192
TB4_SLC_CAP_BYTES: int = 64 * 1024 * 1024
TB4_MAX_BAND_BYTES: int = 40 * 1024 * 1024
TB4_ANE_LATE_DENSE_MAX_LEN: int = 4096
TB4_ANE_MIN_CHUNK_TOKENS: int = 32
TB4_FP16_MAX: float = 65504.0
# Measured M5 Ultra ANE FP16 overflow cliff: 32,000 exact, 32,768 -> Inf (keep 25% margin).
TB4_ANE_MAX_SAFE_DOT: float = 24576.0
TB4_ANE_MAX_SAFE_ACT_PEAK_CAP: float = 256.0
TB4_ANE_MIN_SAFE_SCALE: float = 1e-30
# Standalone L20..L39 linear ops executed on Dual-ANE dies 1 & 2 (wq_b fused RoPE and wo_a fused
# 8-group act_quant remain on GPU Metal 4.1 NAX for exactness).
TB4_T4_TARGET_OPS: tuple[str, ...] = (
    "wq_a",
    "wkv",
    "wo_b",
    "shared_w1",
    "shared_w3",
    "shared_w2",
)


@dataclass(frozen=True)
class Tb4OptInOptions:
    """Process-level Track B TB-4 opt-in switches (strictly OFF by default)."""

    opt_in_nondet_moe_combine: bool = False
    opt_in_ane_late_dense: bool = False


_STATE_LOCK = threading.Lock()
_PROCESS_OPTIONS = Tb4OptInOptions()


def get_tb4_process_options() -> Tb4OptInOptions:
    """Return current process-wide TB-4 opt-in options (both False by default)."""
    with _STATE_LOCK:
        return _PROCESS_OPTIONS


def set_tb4_process_options(
    *,
    opt_in_nondet_moe_combine: bool = False,
    opt_in_ane_late_dense: bool = False,
) -> Tb4OptInOptions:
    """Set process-wide TB-4 opt-in switches explicitly requested via CLI."""
    opts = Tb4OptInOptions(
        opt_in_nondet_moe_combine=bool(opt_in_nondet_moe_combine),
        opt_in_ane_late_dense=bool(opt_in_ane_late_dense),
    )
    with _STATE_LOCK:
        global _PROCESS_OPTIONS
        _PROCESS_OPTIONS = opts
    return opts


def reset_tb4_process_options() -> Tb4OptInOptions:
    """Reset process-wide TB-4 opt-in switches back to strict Track A defaults (False, False)."""
    return set_tb4_process_options(
        opt_in_nondet_moe_combine=False,
        opt_in_ane_late_dense=False,
    )


def select_atomic_w2_num_bands(num_tokens: int) -> int:
    """Return exact N-band count B_n matching moe_c4_b2_pack.h::p3_select_atomic_w2_num_bands."""
    m = int(num_tokens)
    if m <= TB4_ATOMIC_W2_M1_MAX:
        return 1
    if m <= TB4_ATOMIC_W2_M2_MAX:
        return 2
    return 4


def resolve_atomic_w2_plan(
    *,
    opt_in_nondet_moe_combine: bool,
    num_tokens: int,
    topk: int = 6,
    forced_num_bands: int = 0,
) -> dict[str, Any]:
    """Resolve deterministic Track A vs TB-4 N-Band-Ordered Atomic W2 routing."""
    m = int(num_tokens)
    tk = int(topk)
    if not opt_in_nondet_moe_combine:
        return {
            "active": False,
            "mode": "deterministic_track_a",
            "reason": "disabled",
            "num_bands": 0,
            "band_nt": 0,
            "band_cols": 0,
            "band_bytes": 0,
            "slc_cap_bytes": TB4_SLC_CAP_BYTES,
            "fits_slc": True,
            "extra_w2_weight_reads": 0,
            "y_sorted_eliminated": False,
        }
    if m < 2 or tk < 2 or m > TB4_MAX_PREFILL_CHUNK:
        return {
            "active": False,
            "mode": "deterministic_track_a",
            "reason": "shape_out_of_range",
            "num_bands": 0,
            "band_nt": 0,
            "band_cols": 0,
            "band_bytes": 0,
            "slc_cap_bytes": TB4_SLC_CAP_BYTES,
            "fits_slc": True,
            "extra_w2_weight_reads": 0,
            "y_sorted_eliminated": False,
        }
    if forced_num_bands in (1, 2, 4):
        b_n = int(forced_num_bands)
    else:
        b_n = select_atomic_w2_num_bands(m)
    band_nt = TB4_W2_TOTAL_NT64 // b_n
    band_cols = band_nt * 64
    band_bytes = m * band_cols * 4
    y_sorted_cap_bytes = (m * tk + 64) * TB4_W2_HIDDEN_DIM * 2
    if band_bytes > y_sorted_cap_bytes:
        return {
            "active": False,
            "mode": "deterministic_track_a",
            "reason": "band_exceeds_y_sorted_alias",
            "num_bands": 0,
            "band_nt": 0,
            "band_cols": 0,
            "band_bytes": band_bytes,
            "slc_cap_bytes": TB4_SLC_CAP_BYTES,
            "fits_slc": band_bytes <= TB4_SLC_CAP_BYTES,
            "extra_w2_weight_reads": 0,
            "y_sorted_eliminated": False,
        }
    return {
        "active": True,
        "mode": "atomic_w2_n_band_ordered" if b_n > 1 else "atomic_w2_single_band",
        "reason": "opt_in_enabled",
        "num_bands": b_n,
        "band_nt": band_nt,
        "band_cols": band_cols,
        "band_bytes": band_bytes,
        "slc_cap_bytes": TB4_SLC_CAP_BYTES,
        "fits_slc": band_bytes <= TB4_SLC_CAP_BYTES,
        "extra_w2_weight_reads": 0,
        "y_sorted_eliminated": True,
    }


def resolve_ane_late_dense_plan(
    *,
    opt_in_ane_late_dense: bool,
    total_prompt_len: int,
    chunk_len: int,
    is_prefill: bool,
    ced_active: bool,
    echo: bool = False,
    last_token_only: bool = True,
    skip_logits: bool = False,
    a8_prefill: bool = False,
    n_layers: int = 40,
    ane_runtime_available: bool = True,
) -> dict[str, Any]:
    """Resolve segregated Dual-ANE T4 late-dense fallback (auto-OFF under CED, a8_prefill banned)."""
    mid = max(0, int(n_layers) // 2)
    target_layers = tuple(range(mid, int(n_layers)))

    def _off(reason: str) -> dict[str, Any]:
        return {
            "active": False,
            "reason": reason,
            "target_layers": (),
            "target_ops": (),
            "precision": "gpu_track_a",
            "dual_ane_dies": 0,
            "a8_prefill_enabled": False,
        }

    if not opt_in_ane_late_dense:
        return _off("disabled")
    if a8_prefill:
        return _off("a8_prefill_banned")
    if not is_prefill or int(chunk_len) < TB4_ANE_MIN_CHUNK_TOKENS:
        return _off("not_prefill")
    if ced_active:
        return _off("auto_off_under_ced")
    is_echo = bool(echo or (not skip_logits and not last_token_only))
    if not is_echo and int(total_prompt_len) > TB4_ANE_LATE_DENSE_MAX_LEN:
        return _off("prompt_exceeds_4k_without_echo")
    if not ane_runtime_available:
        return _off("ane_runtime_unavailable")
    return {
        "active": True,
        "reason": "forced_full_40l_echo" if is_echo else "forced_full_40l_le_4k",
        "target_layers": target_layers,
        "target_ops": TB4_T4_TARGET_OPS,
        "precision": "scaled_fp16_tok_ch",
        "dual_ane_dies": 2,
        "a8_prefill_enabled": False,
    }


def safe_target_act_peak(k_dim: int, max_w_row_l1: float = 0.0) -> float:
    """Compute overflow-proof FP16 activation peak matching tb4_ane_late_dense.mm."""
    k_f = float(max(int(k_dim), 1))
    eff_l1 = max(float(max_w_row_l1), 1.0) if max_w_row_l1 > 0.0 else k_f
    by_l1 = TB4_ANE_MAX_SAFE_DOT / eff_l1
    by_k = 2048.0 / float(np.sqrt(k_f))
    return float(np.clip(min(by_l1, by_k), 1.0, TB4_ANE_MAX_SAFE_ACT_PEAK_CAP))


def scaled_fp16_tok_ch_linear(
    x_f32: np.ndarray,
    w_f32: np.ndarray,
    *,
    target_act_peak: float | None = None,
) -> np.ndarray:
    """Reference B_scaled_fp16_tok_ch projection matching Dual-ANE T4 FP16 scaling math.

    Scales each weight output channel and each input token row into overflow-proof FP16
    dynamic range (worst-case dot <= 24,576 < 32,768 M5 Ultra ANE cliff) before FP16 matmul,
    then unscales in FP32.
    """
    x = np.asarray(x_f32, dtype=np.float32)
    w = np.asarray(w_f32, dtype=np.float32)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError(f"Expected x [M, K] and w [N, K], got {x.shape} and {w.shape}")

    w_amax = np.max(np.abs(w), axis=1, keepdims=True)
    w_scale = np.where(w_amax > 1e-6, 1.0 / np.maximum(w_amax, 1e-6), 1.0)
    w_scale = np.clip(w_scale, 1.0 / TB4_FP16_MAX, 16384.0).astype(np.float32)
    w_fp16 = np.clip(w * w_scale, -TB4_FP16_MAX, TB4_FP16_MAX).astype(np.float16)
    max_w_row_l1 = float(np.max(np.sum(np.abs(w_fp16.astype(np.float32)), axis=1)))
    eff_peak = (
        float(target_act_peak)
        if (target_act_peak is not None and target_act_peak > 0.0)
        else safe_target_act_peak(int(w.shape[1]), max_w_row_l1)
    )

    x_amax = np.max(np.abs(x), axis=1, keepdims=True)
    x_scale = np.where(x_amax > 1e-6, eff_peak / np.maximum(x_amax, 1e-6), 1.0)
    x_scale = np.clip(x_scale, TB4_ANE_MIN_SAFE_SCALE, 16384.0).astype(np.float32)
    x_fp16 = np.clip(x * x_scale, -TB4_FP16_MAX, TB4_FP16_MAX).astype(np.float16)

    y_fp16 = (x_fp16.astype(np.float32) @ w_fp16.astype(np.float32).T).astype(np.float16)
    inv_scale = (1.0 / x_scale) * (1.0 / w_scale.T)
    return np.asarray(y_fp16.astype(np.float32) * inv_scale, dtype=np.float32)


def build_dual_ane_t4_mil_program(
    out_dim: int,
    in_dim: int,
    width: int,
    weight_f32: np.ndarray,
) -> tuple[str, bytes, np.ndarray]:
    """Build FP16 MIL 1x1 conv program + weight blob matching tb4_ane_late_dense.mm verbatim.

    Per-token input scaling and per-channel/per-token output unscaling happen on the host
    around IOSurface transfers so the MIL graph is a pure 1x1 FP16 conv (`func main<ios18>`).
    """
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.shape != (int(out_dim), int(in_dim)):
        raise ValueError(f"weight shape {w.shape} != ({out_dim}, {in_dim})")
    if int(width) < TB4_ANE_MIN_CHUNK_TOKENS or (int(width) % 32) != 0:
        raise ValueError(f"ANE width must be >= 32 and multiple of 32, got {width}")
    w_amax = np.max(np.abs(w), axis=1, keepdims=True)
    w_scale = np.where(w_amax > 1e-6, 1.0 / np.maximum(w_amax, 1e-6), 1.0)
    w_scale = np.clip(w_scale, 1.0 / TB4_FP16_MAX, 16384.0).astype(np.float32)
    w_fp16 = np.clip(w * w_scale, -TB4_FP16_MAX, TB4_FP16_MAX).astype(np.float16)
    raw = w_fp16.tobytes()

    blob = bytearray(128 + len(raw))
    blob[0] = 0x01
    blob[4] = 0x02
    struct.pack_into("<I", blob, 64, 0xDEADBEEF)
    blob[68] = 0x01
    struct.pack_into("<QQ", blob, 72, len(raw), 128)
    blob[128:] = raw

    mil = (
        "program(1.3)\n"
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", '
        '"3510.2.1"}, {"coremlc-version", "3505.4.1"}, '
        '{"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}})]\n{\n'
        f"  func main<ios18>(tensor<fp16, [1, {in_dim}, 1, {width}]> x) {{\n"
        f"    tensor<fp16, [{out_dim}, {in_dim}, 1, 1]> w = const()[name=string(\"w\"), "
        f"val=tensor<fp16, [{out_dim}, {in_dim}, 1, 1]>(BLOBFILE(path=string("
        f"\"@model_path/weights/weight_data.bin\"), offset=uint64(64)))];\n"
        '    string pt = const()[name=string("pt"), val=string("valid")];\n'
        '    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];\n'
        '    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];\n'
        '    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];\n'
        '    int32 gr = const()[name=string("gr"), val=int32(1)];\n'
        f"    tensor<fp16, [1, {out_dim}, 1, {width}]> y = conv(dilations=dl, groups=gr, "
        'pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("conv")];\n'
        "  } -> (y);\n}\n"
    )
    return mil, bytes(blob), w_scale.reshape(-1)


class DualAneT4LateDenseRunner:
    """Segregated Dual-ANE T4 (L20..L39) fallback coordinator (auto-OFF under CED, a8_prefill banned)."""

    def __init__(self, *, n_layers: int = 40, ane_available_override: bool | None = None) -> None:
        self._n_layers = int(n_layers)
        self._ane_available_override = ane_available_override

    def is_ane_available(self) -> bool:
        """Check live ANE runtime availability without ever enabling a8_prefill."""
        if self._ane_available_override is not None:
            return bool(self._ane_available_override)
        try:
            from omlx.custom_kernels.quant_matmul import ane as ane_mod

            return bool(ane_mod.ane_available())
        except Exception:
            return False

    def plan_step(
        self,
        *,
        opt_in_ane_late_dense: bool,
        total_prompt_len: int,
        chunk_len: int,
        is_prefill: bool,
        ced_active: bool,
        echo: bool = False,
        last_token_only: bool = True,
        skip_logits: bool = False,
        a8_prefill: bool = False,
    ) -> dict[str, Any]:
        """Evaluate whether Dual-ANE T4 late-dense fallback is active for this step."""
        return resolve_ane_late_dense_plan(
            opt_in_ane_late_dense=opt_in_ane_late_dense,
            total_prompt_len=total_prompt_len,
            chunk_len=chunk_len,
            is_prefill=is_prefill,
            ced_active=ced_active,
            echo=echo,
            last_token_only=last_token_only,
            skip_logits=skip_logits,
            a8_prefill=a8_prefill,
            n_layers=self._n_layers,
            ane_runtime_available=self.is_ane_available(),
        )

    def should_route_layer_op(self, plan: dict[str, Any], layer_idx: int, op_name: str) -> bool:
        """Return True iff plan is active and (layer_idx, op_name) is in T4 (L20..L39 dense)."""
        if not plan.get("active", False):
            return False
        return (int(layer_idx) in plan.get("target_layers", ())) and (
            op_name in plan.get("target_ops", ())
        )
