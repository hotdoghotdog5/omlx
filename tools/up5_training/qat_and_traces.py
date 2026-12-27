# SPDX-License-Identifier: MIT
"""UP5-P9: Metal 4.1 bit-matched fake-quant, QUASAR Alg. 6/2, QAH/CAGE & traces.

Implements:
- Exact Metal 4.1 dense/MoE fake-quant: 33 2D [32,32] MXFP8 + 3 FP32 gate.weight
  + 1 BF16 block_gate + W4A16 W13 + W4A8 E4M3FN (sign(-0)=+0) W2
- Upper-clamp fix for quantization.py:53,60 (exp_val <= 127 -> sc_u8 <= 254,
  eliminating UE8M0 255 NaN) and unified bits=8 floor (1e-4 / 448 -> sc_u8=105)
- Constrained QUASAR Alg. 6 strictly inside {119,120,121,122} (0.000% escapes,
  <= 1.0 MiB CSR, +dB wSQNR) + QUASAR Alg. 2 armed for Aff8 fallback
- Stage-4 soft-logit QAH / CAGE helper (forbids hard-label CE QAT!)
- Binary Top-128 + fp32 LSE + fp32 log_p_tail / p-IS-32 trace serializer & validator
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from .configs import VOCAB_SIZE
from .losses import log_softmax, softmax

TRACE_MAGIC = b"UP5TRC01"
TRACE_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIIIIff32s")  # magic, ver, k_top, n_pis, n_tok, lse, log_p_tail, sha256
W13_UINT24_ESCAPE_LIMIT = 1 << 24
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def _build_e4m3fn_positive_grid() -> np.ndarray:
    vals: list[float] = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            if e == 0:
                vals.append((m / 8.0) * (2.0 ** -6))
            else:
                vals.append((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return np.array(sorted(set(vals)), dtype=np.float64)


E4M3_POS = _build_e4m3fn_positive_grid()


def compute_ue8m0_scale_exp(
    amax: np.ndarray,
    bits: int = 4,
    clamp_upper: bool = True,
    unify_bits8_floor: bool = True,
) -> np.ndarray:
    """Compute UE8M0 biased exponent uint8 (fixing quantization.py:53,60 upper clamp)."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    limit = 448.0 if bits == 8 else 6.0
    minimum = (1e-4 if (bits == 8 and unify_bits8_floor) else limit * (2.0 ** -126))
    a_f32 = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(minimum))
    scaled = np.float32(1.0 / limit) * a_f32
    bits32 = scaled.view(np.uint32)
    raw_exp = ((bits32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127
    has_mant = ((bits32 & np.uint32(0x7FFFFF)) != np.uint32(0)).astype(np.int32)
    exp_val = raw_exp + has_mant
    exp_val = np.clip(exp_val, -126, 127) if clamp_upper else np.maximum(exp_val, -126)
    return (exp_val + 127).astype(np.uint8)


def fp32_to_e4m3fn_rne(x: np.ndarray, preserve_negzero: bool = False) -> np.ndarray:
    """Quantize FP32/FP64 values to E4M3FN finite grid (RNE; sign(-0)=+0 when False)."""
    arr = np.asarray(x, dtype=np.float64)
    mag = np.minimum(np.abs(arr), 448.0)
    pos = np.searchsorted(E4M3_POS, mag)
    hi = np.clip(pos, 0, E4M3_POS.size - 1)
    lo = np.clip(pos - 1, 0, E4M3_POS.size - 1)
    d_hi = np.abs(mag - E4M3_POS[hi])
    d_lo = np.abs(mag - E4M3_POS[lo])
    # Ties round to even index in the monotone E4M3FN table.
    pick_hi = np.where(d_hi == d_lo, (hi % 2) == 0, d_hi < d_lo)
    q_mag = np.where(pick_hi, E4M3_POS[hi], E4M3_POS[lo])
    if preserve_negzero:
        sgn = np.where(np.signbit(arr), -1.0, 1.0)
    else:
        # Matches metal::sign(): -0.0 -> +0.0.
        sgn = np.where(q_mag == 0.0, 1.0, np.where(np.signbit(arr), -1.0, 1.0))
    return sgn * q_mag


def fp32_to_e2m1_rne(x: np.ndarray) -> np.ndarray:
    """Quantize scaled values to E2M1 grid with even-low-bit tie-breaking."""
    arr = np.asarray(x, dtype=np.float64)
    a = np.abs(arr)
    q = np.zeros_like(a)
    for threshold, value, inclusive in (
        (0.25, 0.5, False),
        (0.75, 1.0, True),
        (1.25, 1.5, False),
        (1.75, 2.0, True),
        (2.5, 3.0, False),
        (3.5, 4.0, True),
        (5.0, 6.0, False),
    ):
        q = np.where(a >= threshold if inclusive else a > threshold, value, q)
    return np.where(q == 0.0, 0.0, np.sign(arr) * q)


def fake_quant_2d_mxfp8(w: np.ndarray) -> np.ndarray:
    """Exact 2D [32, 32] MXFP8 E4M3FN UE8M0 lossy RNE fake-quant."""
    wf = np.asarray(w, dtype=np.float64)
    if wf.ndim != 2:
        raise ValueError("weight tensor must be 2D")
    rows, cols = wf.shape
    rp = ((rows + 31) // 32) * 32
    cp = ((cols + 31) // 32) * 32
    wp = np.zeros((rp, cp), dtype=np.float64)
    wp[:rows, :cols] = wf
    tiles = wp.reshape(rp // 32, 32, cp // 32, 32).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(tiles), axis=(-2, -1))
    sc_u8 = compute_ue8m0_scale_exp(amax, bits=8, clamp_upper=True, unify_bits8_floor=True)
    sc = (2.0 ** (sc_u8.astype(np.int32) - 127))[..., None, None]
    q_tiles = fp32_to_e4m3fn_rne(tiles / sc, preserve_negzero=False) * sc
    return q_tiles.transpose(0, 2, 1, 3).reshape(rp, cp)[:rows, :cols]


def fake_quant_aff8_g64(w: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Affine 8-bit group_size=64 fake-quant along last dim (Wave 1 W8A16 fallback)."""
    wf = np.asarray(w, dtype=np.float64)
    if wf.ndim != 2 or wf.shape[1] % group_size != 0:
        raise ValueError(f"weight must be 2D with cols divisible by {group_size}")
    rows, cols = wf.shape
    g = wf.reshape(rows, cols // group_size, group_size)
    mn = np.min(g, axis=-1, keepdims=True)
    mx = np.max(g, axis=-1, keepdims=True)
    scale = np.maximum((mx - mn) / 255.0, 1e-12)
    q = np.clip(np.round((g - mn) / scale), 0.0, 255.0)
    return (q * scale + mn).reshape(rows, cols)


def fake_quant_act_e4m3fn(x: np.ndarray, group_size: int = 32) -> np.ndarray:
    """Activation E4M3FN fake-quant matching Metal 4.1 (bits=8, floor 1e-4, sign(-0)=+0)."""
    xf = np.asarray(x, dtype=np.float64)
    if xf.shape[-1] % group_size != 0:
        raise ValueError(f"activation width must be divisible by {group_size}")
    orig_shape = xf.shape
    g = xf.reshape(*orig_shape[:-1], -1, group_size)
    amax = np.max(np.abs(g), axis=-1)
    sc_u8 = compute_ue8m0_scale_exp(amax, bits=8, clamp_upper=True, unify_bits8_floor=True)
    sc = (2.0 ** (sc_u8.astype(np.int32) - 127))[..., None]
    q = fp32_to_e4m3fn_rne(g / sc, preserve_negzero=False) * sc
    return q.reshape(orig_shape)


def _quant_e2m1_with_exp(g: np.ndarray, e_u8: int | np.ndarray) -> np.ndarray:
    sc = 2.0 ** (np.asarray(e_u8, dtype=np.int32) - 127)
    if np.ndim(sc) > 0:
        sc = sc[..., None]
    return fp32_to_e2m1_rne(g / sc) * sc


def fake_quant_w4a16_w13(
    x: np.ndarray,
    w: np.ndarray,
    group_size: int = 32,
    b2_base: int = 119,
    clamp_b2: bool = True,
) -> np.ndarray:
    """Routed W13 W4A16 matmul: unquantized activations x E2M1 weights."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    if wf.ndim != 2 or wf.shape[1] % group_size != 0:
        raise ValueError(f"w13 must be 2D with K divisible by {group_size}")
    g = wf.reshape(wf.shape[0], wf.shape[1] // group_size, group_size)
    e_u8 = compute_ue8m0_scale_exp(np.max(np.abs(g), axis=-1), bits=4, clamp_upper=True)
    if clamp_b2:
        e_u8 = np.clip(e_u8, b2_base, b2_base + 3)
    wq = _quant_e2m1_with_exp(g, e_u8).reshape(wf.shape)
    return xf @ wq.T


def fake_quant_w4a8_w2(
    h: np.ndarray,
    w: np.ndarray,
    group_size: int = 32,
    b2_base: int = 119,
    clamp_b2: bool = True,
) -> np.ndarray:
    """Routed W2 W4A8 matmul: E4M3FN sign(-0)=+0 activations x E2M1 weights."""
    hq = fake_quant_act_e4m3fn(h, group_size=group_size)
    return fake_quant_w4a16_w13(hq, w, group_size=group_size, b2_base=b2_base, clamp_b2=clamp_b2)


def build_dfly2_quant_manifest(
    mode: str = "wave2_mxfp8",
    use_e_lowrank: bool = False,
) -> dict[str, Any]:
    """Return exact 37-matrix dense precision manifest (33 MXFP8 + 3 FP32 + 1 BF16)."""
    if mode not in ("wave1_aff8_g64", "wave2_mxfp8"):
        raise ValueError(f"mode must be 'wave1_aff8_g64' or 'wave2_mxfp8', got {mode!r}")
    if mode == "wave1_aff8_g64" and use_e_lowrank:
        raise ValueError("Aff8 (+47.25 MiB) and E_lowrank (+33.55 MiB) cannot both stack under 32.0 GiB")
    return {
        "mode": mode,
        "n_dense_2d_mxfp8_or_aff8": 33,
        "n_gate_weight_fp32": 3,
        "n_block_gate_bf16": 1,
        "total_dense_matrices": 37,
        "routed_w13": "W4A16_E2M1_B2_14S2",
        "routed_w2": "W4A8_E2M1_E4M3FN_SIGN_POS0",
        "dense_format": "Aff8_g64_W8A16" if mode == "wave1_aff8_g64" else "MXFP8_2D_32x32_W8A8",
        "use_e_lowrank": use_e_lowrank,
    }


def quasar_alg6_b2_reconstruct(
    w: np.ndarray,
    saliency: np.ndarray,
    b2_base: int = 119,
    allowed_deltas: tuple[int, ...] = (0, 1, 2),
    strict_b2: bool = True,
    projected_total_groups: int = 424_673_280,
) -> dict[str, Any]:
    """Constrained QUASAR Alg. 6 inside B2_14S2 {b2_base..b2_base+3} (0% escapes)."""
    wf = np.asarray(w, dtype=np.float64)
    sal = np.asarray(saliency, dtype=np.float64)
    if wf.ndim != 2 or wf.shape != sal.shape or wf.shape[1] != 32:
        raise ValueError("w and saliency must have matching shape [n_groups, 32]")
    n_groups = wf.shape[0]
    e0_raw = compute_ue8m0_scale_exp(np.max(np.abs(wf), axis=1), bits=4, clamp_upper=True).astype(np.int32)
    best_err = np.full(n_groups, np.inf, dtype=np.float64)
    best_q = np.zeros_like(wf)
    best_e = e0_raw.copy()
    for d in allowed_deltas:
        cand_e = e0_raw - int(d)
        if strict_b2:
            cand_e = np.clip(cand_e, b2_base, b2_base + 3)
        else:
            cand_e = np.clip(cand_e, 1, 254)
        q_c = _quant_e2m1_with_exp(wf, cand_e)
        err = np.sum(sal * ((wf - q_c) ** 2), axis=1)
        imp = err < best_err
        best_err[imp] = err[imp]
        best_q[imp] = q_c[imp]
        best_e[imp] = cand_e[imp]
    tot_e = float(np.sum(wf * wf))
    tot_we = float(np.sum(sal * wf * wf))
    mse = max(float(np.sum((wf - best_q) ** 2)), 1e-30)
    wmse = max(float(np.sum(sal * ((wf - best_q) ** 2))), 1e-30)
    esc_frac = float(np.mean((best_e < b2_base) | (best_e > b2_base + 3)))
    csr_mib = (esc_frac * float(projected_total_groups) * 4.0 + 11_520.0) / float(1024**2)
    w13_ovf = bool((esc_frac * float(projected_total_groups) * (2.0 / 3.0)) >= float(W13_UINT24_ESCAPE_LIMIT))
    med_e0 = float(np.median(e0_raw))
    return {
        "q_weights": best_q,
        "exponents": best_e.astype(np.uint8),
        "sqnr_db": 10.0 * math.log10(max(tot_e, 1e-30) / mse),
        "wsqnr_db": 10.0 * math.log10(max(tot_we, 1e-30) / wmse),
        "escape_pct": 100.0 * esc_frac,
        "est_3x128_csr_mib": csr_mib,
        "w13_uint24_overflow": w13_ovf,
        "recommended_fallback": "C4" if med_e0 <= float(b2_base) else "B2_14S2",
    }


def quasar_alg2_aff8_reconstruct(
    w: np.ndarray,
    saliency: np.ndarray,
    group_size: int = 64,
    clip_ratios: tuple[float, ...] = (0.90, 0.95, 1.00),
) -> dict[str, Any]:
    """QUASAR Alg. 2 saliency-weighted affine 8-bit reconstruction (armed for Aff8 fallback)."""
    wf = np.asarray(w, dtype=np.float64)
    sal = np.asarray(saliency, dtype=np.float64)
    if wf.ndim != 2 or wf.shape != sal.shape or wf.shape[1] % group_size != 0:
        raise ValueError("w and saliency must be matching 2D arrays divisible by group_size")
    rows, cols = wf.shape
    ng = cols // group_size
    g = wf.reshape(rows, ng, group_size)
    sg = sal.reshape(rows, ng, group_size)
    mn = np.min(g, axis=-1, keepdims=True)
    mx = np.max(g, axis=-1, keepdims=True)
    mid = 0.5 * (mn + mx)
    half = 0.5 * (mx - mn)
    best_err = np.full((rows, ng), np.inf, dtype=np.float64)
    best_q = np.zeros_like(g)
    for cr in clip_ratios:
        lo = mid - cr * half
        hi = mid + cr * half
        scale = np.maximum((hi - lo) / 255.0, 1e-12)
        q_c = np.clip(np.round((g - lo) / scale), 0.0, 255.0) * scale + lo
        err = np.sum(sg * ((g - q_c) ** 2), axis=-1)
        imp = err < best_err
        best_err[imp] = err[imp]
        best_q[imp] = q_c[imp]
    out = best_q.reshape(rows, cols)
    tot_we = max(float(np.sum(sal * wf * wf)), 1e-30)
    wmse = max(float(np.sum(sal * ((wf - out) ** 2))), 1e-30)
    return {
        "q_weights": out,
        "wsqnr_db": 10.0 * math.log10(tot_we / wmse),
    }


def compute_stage4_qah_loss_and_grad(
    z_qat: np.ndarray,
    p_bf16_drafter: np.ndarray,
    p_target: np.ndarray,
    blend_alpha: float = 0.5,
    loss_type: str = "soft_kl",
) -> tuple[float, np.ndarray]:
    """Stage-4 dual-teacher soft-logit QAH loss (forbids hard-label CE QAT!)."""
    if loss_type.strip().lower() in ("hard_ce", "ce", "cross_entropy"):
        raise ValueError("Hard-label CE QAT is banned (Stage-4 collapses +30,430% KL); use soft-logit QAH")
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be in [0, 1]")
    p_d = np.asarray(p_bf16_drafter, dtype=np.float64)
    p_t = np.asarray(p_target, dtype=np.float64)
    p_mix = blend_alpha * p_d + (1.0 - blend_alpha) * p_t
    lq = log_softmax(z_qat, axis=-1)
    q = np.exp(lq)
    kl = np.sum(p_mix * (np.log(np.clip(p_mix, 1e-300, 1.0)) - lq), axis=-1)
    loss = float(np.mean(kl))
    g_z = (q - p_mix) / float(z_qat.shape[0])
    return loss, g_z


def cage_ste_grad(
    g_out: np.ndarray,
    curvature_diag: np.ndarray,
    quasar_enabled: bool = False,
    grad_norm_cap: float = 1.0,
) -> np.ndarray:
    """CAGE curvature-aware STE gradient with double-counting guard vs QUASAR."""
    g = np.asarray(g_out, dtype=np.float64)
    curv = np.maximum(np.asarray(curvature_diag, dtype=np.float64), 0.0)
    # When QUASAR forward EMA(g^2) reconstruction is active, apply gentle damped
    # sqrt curvature scaling + strict norm cap to avoid double-counting.
    scale = 1.0 / (1.0 + np.sqrt(curv)) if quasar_enabled else 1.0 / (1.0 + curv)
    g_adj = g * scale
    norm = float(np.linalg.norm(g_adj))
    if norm > grad_norm_cap:
        g_adj = g_adj * (grad_norm_cap / norm)
    return g_adj


def validate_32k_pack_balance(domain_token_counts: dict[str, int], max_think_frac: float = 0.60) -> None:
    """Ensure Stage-4 QATFactory 32K cooldown packs are domain-balanced (not 81.5% <think>)."""
    total = sum(int(v) for v in domain_token_counts.values())
    if total <= 0:
        raise ValueError("domain_token_counts must sum to > 0")
    def _is_think_domain(name: str) -> bool:
        low = name.lower()
        return (
            "think" in low
            and "no_think" not in low
            and "no-think" not in low
            and "nothink" not in low
            and "non_think" not in low
            and "non-think" not in low
        )

    think_toks = sum(int(v) for k, v in domain_token_counts.items() if _is_think_domain(k))
    think_frac = float(think_toks) / float(total)
    if think_frac > max_think_frac:
        raise ValueError(
            f"Stage-4 32K pack <think> share {think_frac:.3f} exceeds {max_think_frac:.3f} cap"
        )


@dataclass(frozen=True)
class TraceRecord:
    """Serialized Top-K + fp32 LSE + fp32 log_p_tail (+ optional p-IS-32) trace."""

    top_ids: np.ndarray
    top_log_probs: np.ndarray
    lse_fp32: float
    log_p_tail_fp32: float
    pis_ids: np.ndarray
    pis_log_probs: np.ndarray


def serialize_trace_record(rec: TraceRecord) -> bytes:
    """Serialize TraceRecord to binary bytes with SHA-256 integrity digest (no pickle)."""
    top_ids = np.asarray(rec.top_ids, dtype=np.uint32)
    top_lp = np.asarray(rec.top_log_probs, dtype=np.float32)
    pis_ids = np.asarray(rec.pis_ids, dtype=np.uint32)
    pis_lp = np.asarray(rec.pis_log_probs, dtype=np.float32)
    if top_ids.ndim != 1 or top_ids.shape != top_lp.shape or top_ids.size == 0:
        raise ValueError("top_ids and top_log_probs must be non-empty matching 1D arrays")
    if pis_ids.ndim != 1 or pis_ids.shape != pis_lp.shape:
        raise ValueError("pis_ids and pis_log_probs must be matching 1D arrays")
    if not (math.isfinite(rec.lse_fp32) and math.isfinite(rec.log_p_tail_fp32)):
        raise ValueError("lse_fp32 and log_p_tail_fp32 must be finite")
    if not (np.all(np.isfinite(top_lp)) and np.all(np.isfinite(pis_lp))):
        raise ValueError("trace log probabilities must be finite")
    if np.any(top_ids >= VOCAB_SIZE) or (pis_ids.size > 0 and np.any(pis_ids >= VOCAB_SIZE)):
        raise ValueError(f"token ID exceeds VOCAB_SIZE ({VOCAB_SIZE})")
    if np.unique(top_ids).size != top_ids.size:
        raise ValueError("duplicate token IDs in top_ids")
    if np.any(np.diff(top_lp) > 1e-6):
        raise ValueError("top_log_probs must be sorted descending")
    if pis_ids.size > 0 and np.intersect1d(top_ids, pis_ids).size > 0:
        raise ValueError("p-IS sample IDs must lie strictly in tail (disjoint from top_ids)")
    prob_sum = float(np.sum(np.exp(top_lp.astype(np.float64))) + math.exp(float(rec.log_p_tail_fp32)))
    if abs(prob_sum - 1.0) > 1e-2:
        raise ValueError(f"trace probabilities do not normalize to 1.0 (got {prob_sum:.6f})")
    payload = top_ids.tobytes() + top_lp.tobytes() + pis_ids.tobytes() + pis_lp.tobytes()
    digest = hashlib.sha256(payload).digest()
    header = HEADER_STRUCT.pack(
        TRACE_MAGIC,
        TRACE_VERSION,
        int(top_ids.size),
        int(pis_ids.size),
        1,
        float(rec.lse_fp32),
        float(rec.log_p_tail_fp32),
        digest,
    )
    return header + payload


def deserialize_and_validate_trace_record(blob: bytes) -> TraceRecord:
    """Deserialize and strictly validate a TraceRecord binary blob."""
    if len(blob) < HEADER_STRUCT.size:
        raise ValueError("trace blob truncated before header")
    magic, version, k_top, n_pis, _n_tok, lse, log_p_tail, digest = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != TRACE_MAGIC or version != TRACE_VERSION:
        raise ValueError("invalid trace magic or version")
    expected_payload_len = (k_top + n_pis) * 8
    payload = blob[HEADER_STRUCT.size :]
    if len(payload) != expected_payload_len:
        raise ValueError("trace payload length mismatch")
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("trace payload SHA-256 mismatch")
    off = 0
    top_ids = np.frombuffer(payload, dtype=np.uint32, count=k_top, offset=off).copy()
    off += k_top * 4
    top_lp = np.frombuffer(payload, dtype=np.float32, count=k_top, offset=off).copy()
    off += k_top * 4
    pis_ids = np.frombuffer(payload, dtype=np.uint32, count=n_pis, offset=off).copy()
    off += n_pis * 4
    pis_lp = np.frombuffer(payload, dtype=np.float32, count=n_pis, offset=off).copy()
    rec = TraceRecord(
        top_ids=top_ids,
        top_log_probs=top_lp,
        lse_fp32=float(lse),
        log_p_tail_fp32=float(log_p_tail),
        pis_ids=pis_ids,
        pis_log_probs=pis_lp,
    )
    # Re-validate semantic invariants via serializer check.
    _ = serialize_trace_record(rec)
    return rec


def estimate_trace_shard_bytes(
    num_seq_tokens: int = 100_000_000,
    anchors_stride: int = 16,
    k_top: int = 128,
    n_pis: int = 32,
    include_meta_14b: bool = True,
) -> dict[str, float]:
    """Compute exact offline shard size (matching 343.18-344.11 GB/100M for K=128)."""
    draft_toks = num_seq_tokens * (float(anchors_stride - 1) / float(anchors_stride))
    anchors = num_seq_tokens / float(anchors_stride)
    h39_gb = (anchors * 5120.0 * 2.0) / 1e9
    top_k_gb = (draft_toks * float(k_top) * 6.0) / 1e9
    l20_fp4_gb = 28.80 * (num_seq_tokens / 1e8)
    top512_idx_gb = 19.20 * (num_seq_tokens / 1e8)
    win128_fp8_gb = 158.40 * (num_seq_tokens / 1e8)
    ids_gb = (num_seq_tokens * 4.0) / 1e9
    meta_bytes_per_slot = 14.0 if include_meta_14b else 4.0
    meta_gb = (draft_toks * meta_bytes_per_slot) / 1e9
    pis_extra_gb = (draft_toks * float(n_pis) * 8.0) / 1e9
    base_total_gb = h39_gb + top_k_gb + l20_fp4_gb + top512_idx_gb + win128_fp8_gb + ids_gb + meta_gb
    return {
        "draft_tokens": draft_toks,
        "base_k128_gb": base_total_gb,
        "pis32_extra_gb": pis_extra_gb,
        "total_with_pis32_gb": base_total_gb + pis_extra_gb,
        "bytes_per_tok_static_pis32": float((k_top + n_pis) * 8 + 4),
        "bytes_per_tok_online_union_mis32": float((k_top + 64 + 1 + n_pis) * 8 + 4),
    }


def make_trace_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    k_top: int = 128,
    n_pis: int = 32,
) -> TraceRecord:
    """Create a validated TraceRecord from a 1D logit vector."""
    z = np.asarray(logits, dtype=np.float64)
    zm = float(np.max(z))
    lse = zm + math.log(float(np.sum(np.exp(z - zm))))
    lp = z - lse
    p = softmax(z)
    k_eff = min(k_top, z.size)
    order = np.argsort(-lp, kind="stable")
    top_ids = order[:k_eff].astype(np.uint32)
    top_lp = lp[top_ids].astype(np.float32)
    tail_ids = order[k_eff:]
    if tail_ids.size == 0:
        log_p_tail = -80.0
        pis_ids = np.zeros(0, dtype=np.uint32)
        pis_lp = np.zeros(0, dtype=np.float32)
    else:
        p_tail = max(float(np.sum(p[tail_ids])), 1e-30)
        log_p_tail = math.log(p_tail)
        m_eff = min(n_pis, tail_ids.size)
        if m_eff > 0:
            probs_t = p[tail_ids] / np.sum(p[tail_ids])
            picked = rng.choice(tail_ids.size, size=m_eff, replace=True, p=probs_t)
            pis_ids = tail_ids[picked].astype(np.uint32)
            pis_lp = lp[pis_ids].astype(np.float32)
        else:
            pis_ids = np.zeros(0, dtype=np.uint32)
            pis_lp = np.zeros(0, dtype=np.float32)
    return TraceRecord(
        top_ids=top_ids,
        top_log_probs=top_lp,
        lse_fp32=float(lse),
        log_p_tail_fp32=float(log_p_tail),
        pis_ids=pis_ids,
        pis_log_probs=pis_lp,
    )


__all__ = [
    "E2M1_LEVELS",
    "E4M3_POS",
    "TRACE_MAGIC",
    "TRACE_VERSION",
    "TraceRecord",
    "build_dfly2_quant_manifest",
    "cage_ste_grad",
    "compute_stage4_qah_loss_and_grad",
    "compute_ue8m0_scale_exp",
    "deserialize_and_validate_trace_record",
    "estimate_trace_shard_bytes",
    "fake_quant_2d_mxfp8",
    "fake_quant_act_e4m3fn",
    "fake_quant_aff8_g64",
    "fake_quant_w4a16_w13",
    "fake_quant_w4a8_w2",
    "fp32_to_e2m1_rne",
    "fp32_to_e4m3fn_rne",
    "make_trace_from_logits",
    "quasar_alg2_aff8_reconstruct",
    "quasar_alg6_b2_reconstruct",
    "serialize_trace_record",
    "validate_32k_pack_balance",
]
