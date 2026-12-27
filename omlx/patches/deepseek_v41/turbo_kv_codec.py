# SPDX-License-Identifier: MIT
"""Track B Pillar TB-2: Strictly Opt-In Rotated-Domain TurboQuant KV/Indexer Codec Config & Reference.

Strictly OFF by default (`opt_in_kv_codec = "none"`, `opt_in_idx_turbo2 = False`) so
Track A suffers 0.000000% drift when TB-2 is not explicitly requested.

Implements:
  - Opt-in CLI / runtime config parser & fail-closed validator:
      * `--opt-in-kv-codec={none,turbo_lloyd_3bit,turbo_lloyd_2bit_unbiased}` (default: "none")
      * `--opt-in-kv-rot-mode={b1_split_softmax,b2_woa_absorbed}` (default: "b1_split_softmax")
      * `--opt-in-idx-turbo2` (default: False; Lyapunov self-triggered warning/gate per RT1-D3-26)
  - Exact pure-CPU NumPy reference implementations matching `v41_turbo_kv_codec.h`:
      * Orthonormal FWHT-512 / FWHT-128 and RHT-512 / RHT-128 (||R(x)||_2 == ||x||_2)
      * Exact Beta(512) 3-bit / 2-bit-unbiased & Beta(128) 2-bit Lloyd-Max codebooks
      * SoA-128 page pack/unpack (24,832 B TQ3 / 16,640 B TQ2 / 4,352 B Idx TQ2; 0 mod 256)
      * Rotated-Domain Attention (B1 Q+O Split-Softmax & B2 wo_a-absorbed + block-7 conj-RoPE)
      * Capacity scaling helper (`kMaxRefPagesUpfront` 655,360 -> 1,441,792 >= 1.37M, 6 <= 8 Idx slabs)
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

KvCodecName = Literal["none", "turbo_lloyd_3bit", "turbo_lloyd_2bit_unbiased"]
KvRotModeName = Literal["b1_split_softmax", "b2_woa_absorbed"]

VALID_OPT_IN_KV_CODECS: tuple[str, ...] = (
    "none",
    "turbo_lloyd_3bit",
    "turbo_lloyd_2bit_unbiased",
)
VALID_OPT_IN_KV_ROT_MODES: tuple[str, ...] = (
    "b1_split_softmax",
    "b2_woa_absorbed",
)

KV_CODEC_TO_ENUM: dict[str, int] = {
    "none": 0,
    "turbo_lloyd_3bit": 1,
    "turbo_lloyd_2bit_unbiased": 2,
}
KV_ROT_MODE_TO_ENUM: dict[str, int] = {
    "b1_split_softmax": 0,
    "b2_woa_absorbed": 1,
}

# Exact constants matching v41_turbo_kv_codec.h
TURBO_DEFAULT_RHT_SEED = 20261222
PAGE_ROWS = 128
KV_NATIVE_ROW_BYTES = 288
KV_TURBO3_DATA_ROW_BYTES = 192
KV_TURBO3_ROW_BYTES = 194
KV_TURBO3_SOA_PAGE_BYTES = 24832
KV_TURBO2_DATA_ROW_BYTES = 128
KV_TURBO2_ROW_BYTES = 130
KV_TURBO2_SOA_PAGE_BYTES = 16640
IDX_NATIVE_ROW_BYTES = 68
IDX_TURBO2_DATA_ROW_BYTES = 32
IDX_TURBO2_ROW_BYTES = 34
IDX_TURBO2_SOA_PAGE_BYTES = 4352
MAX_REF_PAGES_TRACK_A = 655360
MAX_REF_PAGES_TURBO = 1441792  # 11 * 131,072 (>= 1.37M, covers 60 x 1Mi @ 90% watermark)
MAX_KV_SLABS_TRACK_A = 5
MAX_KV_SLABS_TURBO = 11
MAX_IDX_SLABS_TOTAL = 8  # idx_page_slab_ptrs[4] + idx_page_slab_ptrs_hi[4]

# Lyapunov self-triggered recall threshold for --opt-in-idx-turbo2 (RT1-D3-26)
IDX_TURBO2_LYAPUNOV_RECALL_MIN = 0.90

# Exact Beta(512) & Beta(128) Lloyd-Max codebooks (float32, matching v41_turbo_kv_codec.h)
TURBO3_THRESH_512 = np.array(
    [
        -1.744436915,
        -1.048706417,
        -0.500131648,
        0.000000000,
        0.500131648,
        1.048706417,
        1.744436915,
    ],
    dtype=np.float32,
)
TURBO3_LUT_512 = np.array(
    [
        -0.094875930,
        -0.059311966,
        -0.033381461,
        -0.010824349,
        0.010824349,
        0.033381461,
        0.059311966,
        0.094875930,
    ],
    dtype=np.float32,
)
TURBO2_THRESH_512 = np.array([-0.980904956, 0.000000000, 0.980904956], dtype=np.float32)
TURBO2_UNB_LUT_512 = np.array(
    [-0.075540511, -0.022660441, 0.022660441, 0.075540511], dtype=np.float32
)
TURBO2_THRESH_128 = np.array([-0.978823114, 0.000000000, 0.978823114], dtype=np.float32)
TURBO2_LUT_128 = np.array(
    [-0.133041520, -0.039991595, 0.039991595, 0.133041520], dtype=np.float32
)
TURBO2_UNB_LUT_128 = np.array(
    [-0.150499469, -0.045239365, 0.045239365, 0.150499469], dtype=np.float32
)

TURBO_RHT_NEG_MASK_512: tuple[int, ...] = (
    0x7337FEF5,
    0xC7C2029C,
    0x524BFDB5,
    0x804627C1,
    0xAB7CF2DB,
    0x7ACFD04C,
    0x9E3BAA1B,
    0x05491AB3,
    0x8C800B2A,
    0x5AB442FF,
    0x372EA47C,
    0x58F86740,
    0x63EB2C23,
    0x7508BC22,
    0x9AA4C14B,
    0x4C53DE84,
)
TURBO_RHT_NEG_MASK_128: tuple[int, ...] = (
    0x1CD0410B,
    0xEDAC9FF9,
    0x340125DB,
    0x77F58101,
)


@dataclass(frozen=True)
class TurboKvCodecConfig:
    """Validated Track B TB-2 opt-in KV/Indexer codec configuration (strictly OFF by default)."""

    opt_in_kv_codec: KvCodecName = "none"
    opt_in_kv_rot_mode: KvRotModeName = "b1_split_softmax"
    opt_in_idx_turbo2: bool = False
    idx_turbo2_lyapunov_recall_min: float = IDX_TURBO2_LYAPUNOV_RECALL_MIN

    def __post_init__(self) -> None:
        if self.opt_in_kv_codec not in VALID_OPT_IN_KV_CODECS:
            raise ValueError(
                f"Invalid opt_in_kv_codec={self.opt_in_kv_codec!r}; "
                f"must be one of {VALID_OPT_IN_KV_CODECS}"
            )
        if self.opt_in_kv_rot_mode not in VALID_OPT_IN_KV_ROT_MODES:
            raise ValueError(
                f"Invalid opt_in_kv_rot_mode={self.opt_in_kv_rot_mode!r}; "
                f"must be one of {VALID_OPT_IN_KV_ROT_MODES}"
            )
        if not (0.0 < self.idx_turbo2_lyapunov_recall_min <= 1.0):
            raise ValueError("idx_turbo2_lyapunov_recall_min must be in (0.0, 1.0]")

    @property
    def is_active(self) -> bool:
        return self.opt_in_kv_codec != "none" or self.opt_in_idx_turbo2

    @property
    def kv_codec_enum(self) -> int:
        return KV_CODEC_TO_ENUM[self.opt_in_kv_codec]

    @property
    def kv_rot_mode_enum(self) -> int:
        return KV_ROT_MODE_TO_ENUM[self.opt_in_kv_rot_mode]

    @property
    def idx_codec_enum(self) -> int:
        return 1 if self.opt_in_idx_turbo2 else 0

    @property
    def kv_row_bytes(self) -> int:
        if self.opt_in_kv_codec == "turbo_lloyd_3bit":
            return KV_TURBO3_ROW_BYTES
        if self.opt_in_kv_codec == "turbo_lloyd_2bit_unbiased":
            return KV_TURBO2_ROW_BYTES
        return KV_NATIVE_ROW_BYTES

    @property
    def kv_page_bytes(self) -> int:
        if self.opt_in_kv_codec == "turbo_lloyd_3bit":
            return KV_TURBO3_SOA_PAGE_BYTES
        if self.opt_in_kv_codec == "turbo_lloyd_2bit_unbiased":
            return KV_TURBO2_SOA_PAGE_BYTES
        return PAGE_ROWS * KV_NATIVE_ROW_BYTES

    @property
    def idx_row_bytes(self) -> int:
        return IDX_TURBO2_ROW_BYTES if self.opt_in_idx_turbo2 else IDX_NATIVE_ROW_BYTES

    @property
    def idx_page_bytes(self) -> int:
        return (
            IDX_TURBO2_SOA_PAGE_BYTES
            if self.opt_in_idx_turbo2
            else PAGE_ROWS * IDX_NATIVE_ROW_BYTES
        )

    @property
    def max_ref_pages(self) -> int:
        return MAX_REF_PAGES_TRACK_A if self.opt_in_kv_codec == "none" else MAX_REF_PAGES_TURBO

    @property
    def max_kv_slabs(self) -> int:
        return MAX_KV_SLABS_TRACK_A if self.opt_in_kv_codec == "none" else MAX_KV_SLABS_TURBO

    def to_topology_overrides(self) -> dict[str, int]:
        """Return native IntegratedForwardEngine.configure_topology() integer enum fields."""
        return {
            "opt_in_kv_codec": self.kv_codec_enum,
            "opt_in_idx_codec": self.idx_codec_enum,
            "opt_in_kv_rot_attn_mode": self.kv_rot_mode_enum,
        }


def resolve_turbo_kv_codec_config(
    *,
    opt_in_kv_codec: str | None = None,
    opt_in_kv_rot_mode: str | None = None,
    opt_in_idx_turbo2: bool | None = None,
) -> TurboKvCodecConfig:
    """Resolve TB-2 opt-in config from explicit args or env vars (strictly OFF by default)."""
    raw_codec = (
        opt_in_kv_codec
        if opt_in_kv_codec is not None
        else os.environ.get("OMLX_V41_OPT_IN_KV_CODEC", "none")
    )
    codec_norm = str(raw_codec).strip().lower() or "none"

    raw_rot = (
        opt_in_kv_rot_mode
        if opt_in_kv_rot_mode is not None
        else os.environ.get("OMLX_V41_OPT_IN_KV_ROT_MODE", "b1_split_softmax")
    )
    rot_norm = str(raw_rot).strip().lower() or "b1_split_softmax"

    if opt_in_idx_turbo2 is None:
        raw_idx = os.environ.get("OMLX_V41_OPT_IN_IDX_TURBO2", "0").strip().lower()
        idx_on = raw_idx in ("1", "true", "yes", "on")
    else:
        idx_on = bool(opt_in_idx_turbo2)

    if codec_norm == "none":
        typed_codec: KvCodecName = "none"
    elif codec_norm == "turbo_lloyd_3bit":
        typed_codec = "turbo_lloyd_3bit"
    elif codec_norm == "turbo_lloyd_2bit_unbiased":
        typed_codec = "turbo_lloyd_2bit_unbiased"
    else:
        raise ValueError(
            f"Invalid opt_in_kv_codec={codec_norm!r}; must be one of {VALID_OPT_IN_KV_CODECS}"
        )

    if rot_norm == "b1_split_softmax":
        typed_rot: KvRotModeName = "b1_split_softmax"
    elif rot_norm == "b2_woa_absorbed":
        typed_rot = "b2_woa_absorbed"
    else:
        raise ValueError(
            f"Invalid opt_in_kv_rot_mode={rot_norm!r}; must be one of {VALID_OPT_IN_KV_ROT_MODES}"
        )

    cfg = TurboKvCodecConfig(
        opt_in_kv_codec=typed_codec,
        opt_in_kv_rot_mode=typed_rot,
        opt_in_idx_turbo2=idx_on,
    )
    if cfg.opt_in_idx_turbo2:
        logger.warning(
            "Track B TB-2 --opt-in-idx-turbo2 enabled: bounded-KLD opt-in mode; "
            "Lyapunov self-triggered recall gate active (P_IDX_RECALL_LYAP >= %.2f; "
            "NIAH/RULER verification required).",
            cfg.idx_turbo2_lyapunov_recall_min,
        )
    return cfg


def check_idx_turbo2_lyapunov_gate(
    observed_recall: float,
    *,
    threshold: float = IDX_TURBO2_LYAPUNOV_RECALL_MIN,
) -> tuple[bool, str]:
    """Lyapunov self-triggered recall check for --opt-in-idx-turbo2 (RT1-D3-26).

    Returns `(keep_turbo2, reason)`. When observed top-K recall drops below `threshold`,
    triggers fallback to native FP4 indexer keys and emits an explicit warning.
    """
    if not math.isfinite(observed_recall) or observed_recall < threshold:
        msg = (
            f"LYAPUNOV_TRIGGER: idx_turbo2 recall={observed_recall:.4f} < {threshold:.4f}; "
            "reverting indexer keys to native FP4 (68 B/row)."
        )
        logger.warning("%s", msg)
        return False, msg
    return True, f"OK: idx_turbo2 recall={observed_recall:.4f} >= {threshold:.4f}"


# ============================================================================
# Exact Pure-CPU NumPy Reference (Bit-Matched to v41_turbo_kv_codec.h)
# ============================================================================
def rht_signs_from_mask(dim: int) -> np.ndarray:
    """Return float32 Rademacher signs in {-1.0, +1.0}^dim matching kTurboRhtNegMask{512,128}."""
    if dim == 512:
        masks = TURBO_RHT_NEG_MASK_512
    elif dim == 128:
        masks = TURBO_RHT_NEG_MASK_128
    else:
        raise ValueError(f"Unsupported RHT mask dim={dim}; expected 512 or 128")
    out = np.empty(dim, dtype=np.float32)
    for w_idx, mask in enumerate(masks):
        for bit in range(32):
            out[w_idx * 32 + bit] = -1.0 if ((mask >> bit) & 1) else 1.0
    return out


def fwht_orthonormal_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along last axis (float32/float64)."""
    arr = np.asarray(x)
    d = arr.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT dimension must be a power of 2, got {d}")
    orig_shape = arr.shape
    y = arr.astype(np.float64, copy=True).reshape(-1, d)
    h = 1
    while h < d:
        y4 = y.reshape(-1, d // (2 * h), 2, h)
        a = y4[:, :, 0, :].copy()
        b = y4[:, :, 1, :].copy()
        y4[:, :, 0, :] = a + b
        y4[:, :, 1, :] = a - b
        y = y4.reshape(-1, d)
        h *= 2
    out = y.reshape(orig_shape) * (1.0 / math.sqrt(float(d)))
    return np.asarray(out.astype(arr.dtype, copy=False))


def rht_forward_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal forward RHT: R(x) = H_d(diag(s) * x) / sqrt(d)."""
    arr = np.asarray(x, dtype=np.float32)
    s = rht_signs_from_mask(arr.shape[-1])
    return fwht_orthonormal_np(arr * s)


def rht_inverse_np(y: np.ndarray) -> np.ndarray:
    """Orthonormal inverse RHT: R^T(y) = diag(s) * H_d(y) / sqrt(d)."""
    arr = np.asarray(y, dtype=np.float32)
    s = rht_signs_from_mask(arr.shape[-1])
    return np.asarray(fwht_orthonormal_np(arr) * s, dtype=np.float32)


def pack_soa128_kv_page_np(rows_f32: np.ndarray, codec: str) -> bytes:
    """Pack up to 128 x 512 float32 KV rows into an exact SoA-128 page (24,832 B or 16,640 B)."""
    arr = np.asarray(rows_f32, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 512 or arr.shape[0] > PAGE_ROWS:
        raise ValueError(f"Expected [<=128, 512], got {arr.shape}")
    if codec == "turbo_lloyd_3bit":
        data_row_b = KV_TURBO3_DATA_ROW_BYTES
        page_b = KV_TURBO3_SOA_PAGE_BYTES
        thresh = TURBO3_THRESH_512
    elif codec == "turbo_lloyd_2bit_unbiased":
        data_row_b = KV_TURBO2_DATA_ROW_BYTES
        page_b = KV_TURBO2_SOA_PAGE_BYTES
        thresh = TURBO2_THRESH_512
    else:
        raise ValueError(f"Unsupported SoA-128 KV codec: {codec!r}")

    buf = bytearray(page_b)
    norm_base = PAGE_ROWS * data_row_b
    norms = np.linalg.norm(arr, axis=1)
    norms_fp16 = norms.astype(np.float16)

    for r in range(arr.shape[0]):
        n_val = float(norms[r])
        buf[norm_base + 2 * r : norm_base + 2 * r + 2] = norms_fp16[r].tobytes()
        u = (arr[r] / n_val) if n_val > 0.0 else np.zeros(512, dtype=np.float32)
        z = rht_forward_np(u) * math.sqrt(512.0)
        codes = np.searchsorted(thresh, z, side="right").astype(np.uint32)
        if codec == "turbo_lloyd_3bit":
            words = np.zeros(48, dtype=np.uint32)
            for blk in range(16):
                c32 = codes[blk * 32 : (blk + 1) * 32]
                w0 = np.uint32(0)
                w1 = np.uint32(0)
                w2 = np.uint32(0)
                for lane in range(32):
                    c = int(c32[lane])
                    bit_pos = lane * 3
                    w_idx = bit_pos >> 5
                    b_off = bit_pos & 31
                    if w_idx == 0:
                        w0 |= np.uint32((c << b_off) & 0xFFFFFFFF)
                        if lane == 10:
                            w1 |= np.uint32(c >> 2)
                    elif w_idx == 1:
                        w1 |= np.uint32((c << b_off) & 0xFFFFFFFF)
                        if lane == 21:
                            w2 |= np.uint32(c >> 1)
                    else:
                        w2 |= np.uint32((c << b_off) & 0xFFFFFFFF)
                words[blk * 3 + 0] = w0
                words[blk * 3 + 1] = w1
                words[blk * 3 + 2] = w2
            buf[r * data_row_b : (r + 1) * data_row_b] = words.tobytes()
        else:
            words = np.zeros(32, dtype=np.uint32)
            for blk in range(16):
                c32 = codes[blk * 32 : (blk + 1) * 32]
                w0 = np.uint32(0)
                w1 = np.uint32(0)
                for lane in range(16):
                    w0 |= np.uint32(int(c32[lane]) << (lane * 2))
                    w1 |= np.uint32(int(c32[16 + lane]) << (lane * 2))
                words[blk * 2 + 0] = w0
                words[blk * 2 + 1] = w1
            buf[r * data_row_b : (r + 1) * data_row_b] = words.tobytes()
    return bytes(buf)


def unpack_soa128_kv_page_rotated_np(page_bytes: bytes, n_rows: int, codec: str) -> np.ndarray:
    """Unpack SoA-128 KV page directly in rotated domain [n_rows, 512] float32 (ZERO inv-FWHT!)."""
    if codec == "turbo_lloyd_3bit":
        data_row_b = KV_TURBO3_DATA_ROW_BYTES
        expected_b = KV_TURBO3_SOA_PAGE_BYTES
        lut = TURBO3_LUT_512
    elif codec == "turbo_lloyd_2bit_unbiased":
        data_row_b = KV_TURBO2_DATA_ROW_BYTES
        expected_b = KV_TURBO2_SOA_PAGE_BYTES
        lut = TURBO2_UNB_LUT_512
    else:
        raise ValueError(f"Unsupported SoA-128 KV codec: {codec!r}")
    if len(page_bytes) != expected_b:
        raise ValueError(f"Expected {expected_b} B page, got {len(page_bytes)} B")

    norm_base = PAGE_ROWS * data_row_b
    norms = np.frombuffer(page_bytes, dtype=np.float16, count=n_rows, offset=norm_base).astype(
        np.float32
    )
    out = np.zeros((n_rows, 512), dtype=np.float32)
    for r in range(n_rows):
        if codec == "turbo_lloyd_3bit":
            words = np.frombuffer(page_bytes, dtype=np.uint32, count=48, offset=r * data_row_b)
            for blk in range(16):
                w0, w1, w2 = int(words[blk * 3]), int(words[blk * 3 + 1]), int(words[blk * 3 + 2])
                for lane in range(32):
                    bit_pos = lane * 3
                    w_idx = bit_pos >> 5
                    b_off = bit_pos & 31
                    if w_idx == 0:
                        c = ((w0 >> b_off) if b_off <= 29 else ((w0 >> 30) | (w1 << 2))) & 7
                    elif w_idx == 1:
                        c = ((w1 >> b_off) if b_off <= 29 else ((w1 >> 31) | (w2 << 1))) & 7
                    else:
                        c = (w2 >> b_off) & 7
                    out[r, blk * 32 + lane] = lut[c] * norms[r]
        else:
            words = np.frombuffer(page_bytes, dtype=np.uint32, count=32, offset=r * data_row_b)
            for blk in range(16):
                w0, w1 = int(words[blk * 2]), int(words[blk * 2 + 1])
                for lane in range(16):
                    out[r, blk * 32 + lane] = lut[(w0 >> (lane * 2)) & 3] * norms[r]
                    out[r, blk * 32 + 16 + lane] = lut[(w1 >> (lane * 2)) & 3] * norms[r]
    return out


def rotated_domain_b1_split_softmax_np(
    q: np.ndarray,
    k_win: np.ndarray,
    k_pool_rot: np.ndarray,
    attn_sinks: np.ndarray,
) -> np.ndarray:
    """Reference (B1) Rotated-Domain Q+O Split-Softmax attention (`K == V`).

    Exact mathematical equivalence to unrotated attention against `R^T(k_pool_rot)` with
    ZERO per-KV-row inverse FWHT!
      - q: [H, 512] float32
      - k_win: [W, 512] float32 (unrotated window KV)
      - k_pool_rot: [P, 512] float32 (rotated pooled KV, R(k_hat))
      - attn_sinks: [H] float32
    """
    scale = 1.0 / math.sqrt(512.0)
    h_cnt = q.shape[0]
    out = np.zeros((h_cnt, 512), dtype=np.float32)

    q_rot = rht_forward_np(q)
    for h in range(h_cnt):
        # Window branch (original space)
        if k_win.shape[0] > 0:
            sw = (k_win.astype(np.float64) @ q[h].astype(np.float64)) * scale
            mw = float(np.max(sw))
            pw = np.exp(sw - mw)
            lw = float(np.sum(pw))
            ow = (pw @ k_win.astype(np.float64)).astype(np.float32)
        else:
            mw, lw, ow = -math.inf, 0.0, np.zeros(512, dtype=np.float32)

        # Pooled branch (rotated space — ZERO KV inv-FWHT!)
        if k_pool_rot.shape[0] > 0:
            sp = (k_pool_rot.astype(np.float64) @ q_rot[h].astype(np.float64)) * scale
            mp = float(np.max(sp))
            pp = np.exp(sp - mp)
            lp = float(np.sum(pp))
            op_rot = (pp @ k_pool_rot.astype(np.float64)).astype(np.float32)
            op = rht_inverse_np(op_rot)
        else:
            mp, lp, op = -math.inf, 0.0, np.zeros(512, dtype=np.float32)

        # Exact split-softmax merge + attn_sinks
        sk = float(attn_sinks[h])
        mf = max(mw, mp, sk)
        ew = math.exp(mw - mf) if math.isfinite(mw) else 0.0
        ep = math.exp(mp - mf) if math.isfinite(mp) else 0.0
        es = math.exp(sk - mf) if math.isfinite(sk) else 0.0
        den = lw * ew + lp * ep + es
        if den > 0.0:
            out[h] = ((ow.astype(np.float64) * ew + op.astype(np.float64) * ep) / den).astype(
                np.float32
            )
    return out


def b2_block7_conj_rope_in_rotated_space_np(
    o_rot: np.ndarray,
    cos_32: np.ndarray,
    sin_inv_32: np.ndarray,
) -> np.ndarray:
    """Reference (B2) exact block-7 H_8 x H_64 conjugate-RoPE(448..511) directly in R_512 space."""
    v = np.asarray(o_rot, dtype=np.float64).copy()
    s = rht_signs_from_mask(512).astype(np.float64)
    signs8 = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0)
    s_blk = np.zeros(64, dtype=np.float64)
    for b in range(8):
        s_blk += signs8[b] * v[64 * b : 64 * (b + 1)]
    o_tail = (fwht_orthonormal_np(s_blk) * (math.sqrt(64.0) / math.sqrt(512.0))) * s[448:512]
    o_tail_rot = o_tail.copy()
    for k in range(32):
        a, b = o_tail_rot[2 * k], o_tail_rot[2 * k + 1]
        o_tail_rot[2 * k] = a * float(cos_32[k]) - b * float(sin_inv_32[k])
        o_tail_rot[2 * k + 1] = a * float(sin_inv_32[k]) + b * float(cos_32[k])
    delta = (o_tail_rot - o_tail) * s[448:512]
    w64 = fwht_orthonormal_np(delta) * (math.sqrt(64.0) / math.sqrt(512.0))
    for b in range(8):
        v[64 * b : 64 * (b + 1)] += signs8[b] * w64
    return v.astype(np.float32)
