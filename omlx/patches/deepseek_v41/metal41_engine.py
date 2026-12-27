# SPDX-License-Identifier: MIT
"""Production Metal 4.1 Direct-Dispatch Engine bridge for DeepSeek-V4.1-Flash-1214 (v3 Pillar 1).

Connects oMLX's DeepSeek-V4.1 model/loading lifecycle directly to the native
C++20/ObjC++ Metal 4.1 runtime (`_v41_metal41_ext`, built with nanobind==3.1.0):
  - Option A unpacked direct `.safetensors` 2-phase TTFT loader:
      Phase 1 (sync): 16T F_NOCACHE pread (<= 4 GiB chunks) + 36T ARM64 NEON pack-on-load
      Phase 2 (async background thread): Engram defaults to streaming from disk (zero
      158 GiB startup lockup!), promoting `ECF4_BitPack` to RAM sets only if profiling
      proves disk-streamed Engram is a bottleneck.
  - RAII `LoadedChunkHandle` ownership (DEV-02): every Metal buffer stays retained &
    resident on `q4` (either inside ResidencyArena or via owned MTLResidencySet).
  - 25 <= 32 MTLResidencySet arena (<= 22.60 GiB/set < 23 GiB < 24 GiB #4211)
    with transactional Un-map-Before-Grow + rollback and >= 1.0 s idle-only
    [rs requestResidency] refresh (#4609).
  - Single MTL4CommandBuffer + default-concurrent MTL4ComputeCommandEncoder +
    triple-buffered 256 KiB StepDescriptor (768 KiB) + startup StaticOpArgsTable[960]
    ([[buffer(1)]]) + 3 MTL4ArgumentTables via nanobind (gil_scoped_release).
  - <= 160-TG persistent coherent(device) super-op barriers + MTL4Compiler/MTL4Archive cache.
  - Strict <= 2 GiB chunking for ALL Metal 3 & Metal 4 copyFromBuffer:/fillBuffer: calls.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import math
import numbers
import os
import sys
import sysconfig
import threading
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence
from typing import Optional  # noqa: F401

from .tb3_codecs import resolve_tb3_opt_in_config
from .turbo_kv_codec import resolve_turbo_kv_codec_config

# UP7-P9 (RT2-D1-15): Unified 2.602 MiB (2,727,960 B) arbitrary-advance COW boundary snapshot
# (replaces overturned <= 33 KiB claim; preserves VLM -1 engram_hist sentinel).
COW_BOUNDARY_WIN_RING_BYTES = 40 * 128 * 528  # 2,703,360 B
COW_BOUNDARY_PARTIAL_KV_BYTES = 3 * 2 * 512 * 4  # 12,288 B
COW_BOUNDARY_PARTIAL_GATE_BYTES = 3 * 2 * 512 * 4  # 12,288 B
COW_BOUNDARY_ENGRAM_HIST_BYTES = 3 * 8  # 24 B
COW_BOUNDARY_SNAPSHOT_BYTES = (
    COW_BOUNDARY_WIN_RING_BYTES
    + COW_BOUNDARY_PARTIAL_KV_BYTES
    + COW_BOUNDARY_PARTIAL_GATE_BYTES
    + COW_BOUNDARY_ENGRAM_HIST_BYTES
)  # 2,727,960 B = 2.6016 MiB


def validate_cow_boundary_snapshot_meta(
    payload_bytes: int,
    *,
    engram_hist: tuple[int, int, int] = (-1, -1, -1),
    compaction_epoch_expected: int | None = None,
    compaction_epoch_actual: int | None = None,
) -> bool:
    """Validate unified 2.602 MiB arbitrary-advance COW boundary snapshot metadata."""
    if int(payload_bytes) != COW_BOUNDARY_SNAPSHOT_BYTES:
        raise ValueError(
            f"Invalid COW boundary snapshot size {payload_bytes}; "
            f"expected {COW_BOUNDARY_SNAPSHOT_BYTES} B (2.602 MiB)"
        )
    if len(engram_hist) != 3:
        raise ValueError(f"Expected 3 engram_hist entries, got {len(engram_hist)}")
    if (
        compaction_epoch_expected is not None
        and compaction_epoch_actual is not None
        and int(compaction_epoch_expected) != int(compaction_epoch_actual)
    ):
        raise ValueError(
            f"Stale COW snapshot compaction_epoch {compaction_epoch_actual} != {compaction_epoch_expected}"
        )
    return True

logger = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_ROOT.parent.parent.parent
_NATIVE_ROOT = _REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _pack_gate_weight_entry(
    weight: Any,
    mx_mod: Any,
    to_bf16_fn: Any,
    to_f32_fn: Any,
) -> dict[str, Any]:
    """Emit native BF16 gate weights losslessly; preserve FP32 without truncation."""
    if weight is None:
        raise ValueError("ffn.gate.weight must not be None")
    if weight.dtype == mx_mod.bfloat16:
        return {"gate_weight_bf16": to_bf16_fn(weight)}
    return {"gate_weight_fp32": to_f32_fn(weight)}
_SHADERS_DIR = _NATIVE_ROOT / "shaders"
_RUNTIME_DIR = _NATIVE_ROOT / "runtime"
_DEFAULT_BUILD_DIR = _REPO_ROOT / "build"
_DEFAULT_ARCHIVE_DIR = Path.home() / ".cache" / "omlx" / "v41_metal41_archives"

_CACHED_EXT: ModuleType | None = None

# Canonical DeepSeek-V4.1 StatePool layer/slot layout constants (matching state_pool.h & v41_metal41_abi.h)
_NUM_STATEPOOL_LAYERS = 40
_KV_SRC_MAP: dict[int, int] = {2: 0, 8: 1, 14: 2, 20: 3}
_KV_SRC_RATIOS: tuple[int, int, int, int] = (2, 2, 2, 1)
_RATIO2_SRC_MAP: dict[int, int] = {2: 0, 8: 1, 14: 2}
_WIN_SIZE = 128
_WIN_ROW_BYTES = 528
_KV_ROW_BYTES = 288
_IDX_ROW_BYTES = 68
_PARTIAL_DIM = 512
_ENGRAM_HIST_DEPTH = 3

# Option 3B v3 Design B Grouped Lazy POT KV Slabs & Option A vm_watchdog constants
_DESIGN_B_KV_SLAB_PAGES = 131072  # 1 << 17 (5.5625 GiB/slab; grows lazily up to 5 slabs = 655,360 pages)
_DESIGN_B_MAX_KV_SLABS = 5
_DESIGN_B_MAX_KV_PAGES_CAP = _DESIGN_B_KV_SLAB_PAGES * _DESIGN_B_MAX_KV_SLABS  # 655360
_KV_SLAB_EST_BYTES = int(5.5625 * (1 << 30))
_KV_SLAB_EST_GIB = 5.5625


def _kv_slab_est_bytes_for_cfg(tb2_cfg: Any) -> int:
    """Return exact per-slab paired (KV + Idx) byte growth for the active codec (Track A = 5.5625 GiB)."""
    if tb2_cfg is None or not getattr(tb2_cfg, "is_active", False):
        return _KV_SLAB_EST_BYTES
    return int(tb2_cfg.kv_page_bytes + tb2_cfg.idx_page_bytes) * _DESIGN_B_KV_SLAB_PAGES
_VM_WATCHDOG_NORMAL_MIN_FREE_GIB = 32.0  # <= 2 KV slabs (normal B=32 x 400K)
_VM_WATCHDOG_SLAB3_MIN_FREE_GIB = 24.0   # 3 KV slabs transition
_VM_WATCHDOG_BURST_1M_MIN_FREE_GIB = 14.0  # 4..5 KV slabs (1M burst, keeping RAM ECF4!)
_MAX_VERIFY_SEQ_LEN = 64
_MAX_VERIFY_TOTAL_TOKENS = 512
_B16_WATERFILL_SUM_R_CAP = 512  # Matches kWaterfillCapB16 = 512 (UP5-P4 / S-0058 #1)


def strict_dec1_exact_enabled() -> bool:
    """Opt-in 40L C4 strict Dec-1 exact mode (`OMLX_V41_STRICT_DEC1_EXACT=1`); default False -> Hybrid 36L B2 14S2 + 4L C4."""
    raw = os.environ.get("OMLX_V41_STRICT_DEC1_EXACT", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def opt_in_moe_w32_skip_enabled() -> bool:
    """Track-B UP6-P4 opt-in dynamic W2/W32 activation skip (`--opt-in-moe-w32-skip`).

    STRICTLY OFF by default (Track A keeps tau_l == 0.0, lossless Tier-0 Hq==0 only).
    """
    raw = os.environ.get("OMLX_V41_OPT_IN_MOE_W32_SKIP", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")



# Campaign UP-6 Track B Opt-In Pillar UP6-TB2 CLI flags (STRICTLY OFF by default!)
TB2_CLI_FLAGS = ("--opt-in-moe-p11-7b", "--opt-in-moe-p12-11b-mid")


def opt_in_moe_p11_7b_enabled() -> bool:
    """Track B UP6-TB2 opt-in P11-7b (`--opt-in-moe-p11-7b` / `OMLX_OPT_IN_MOE_P11_7B=1`); strictly OFF by default."""
    raw = os.environ.get("OMLX_OPT_IN_MOE_P11_7B", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def opt_in_moe_p12_11b_mid_enabled() -> bool:
    """Track B UP6-TB2 opt-in Zero-Stitch 60-CL P12-11b mid-W13 (`--opt-in-moe-p12-11b-mid` / `OMLX_OPT_IN_MOE_P12_11B_MID=1`); strictly OFF by default."""
    raw = os.environ.get("OMLX_OPT_IN_MOE_P12_11B_MID", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def opt_in_moe_p11_h2_lut_enabled() -> bool:
    """Track B UP6-TB2 FIFO-D2-5 shootout toggle: constant half2[128] LUT (default False -> simd_shuffle(kP11_lut, q/r))."""
    raw = os.environ.get("OMLX_OPT_IN_MOE_P11_H2_LUT", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def parse_tb2_opt_in_flags(argv: list[str] | tuple[str, ...] | None = None) -> dict[str, bool]:
    """Parse Track B UP6-TB2 CLI flags (strictly OFF by default)."""
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--opt-in-moe-p11-7b", action="store_true", default=False)
    parser.add_argument("--opt-in-moe-p12-11b-mid", action="store_true", default=False)
    parser.add_argument("--opt-in-moe-p11-h2-lut", action="store_true", default=False)
    ns, _unknown = parser.parse_known_args(list(argv) if argv is not None else [])
    return {
        "opt_in_moe_p11_7b": bool(ns.opt_in_moe_p11_7b),
        "opt_in_moe_p12_11b_mid": bool(ns.opt_in_moe_p12_11b_mid),
        "opt_in_moe_p11_h2_lut": bool(ns.opt_in_moe_p11_h2_lut),
    }


def _dd_two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _dd_add(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> tuple[float, float]:
    s_hi, s_lo = _dd_two_sum(a_hi, b_hi)
    s_lo += a_lo + b_lo
    return _dd_two_sum(s_hi, s_lo)


def compute_unshifted_lse_dd_fp64(logits_row: Any, inv_temp: float) -> tuple[float, float, float]:
    """Compute exact unshifted double-double LSE ``(row_max, lse_hi, lse_lo)`` for one FP32 logit row.

    Zero full-matrix FP64 allocation: streams a single 1D row and uses Dekker two-sum
    accumulation so ``exp(z * inv_temp - lse_dd)`` stays normalized to ~1e-16 even
    under extreme high-agreement cancellation (``eps = 1e-7 .. 0``).
    """
    import math

    import numpy as np

    row = np.asarray(logits_row, dtype=np.float32).reshape(-1)
    if row.size == 0 or not math.isfinite(inv_temp) or inv_temp <= 0.0:
        return (float("-inf"), float("-inf"), 0.0)
    max_raw = float(np.max(row))
    if not math.isfinite(max_raw):
        return (max_raw, max_raw, 0.0)
    row_max = max_raw * float(inv_temp)
    if not math.isfinite(row_max):
        return (row_max, row_max, 0.0)
    # Vectorized shifted exp in FP64 on ONE row (<= 1 MiB, never [M, V] FP64)
    shifted = np.asarray(row, dtype=np.float64) * float(inv_temp) - row_max
    ex = np.exp(shifted)
    # Dekker double-double reduction over chunked sums for exactness without Python per-element overhead
    s_hi = 0.0
    s_lo = 0.0
    chunk = 4096
    for start in range(0, ex.size, chunk):
        cs = float(np.sum(ex[start : start + chunk]))
        s_hi, s_lo = _dd_add(s_hi, s_lo, cs, 0.0)
    log_s = math.log(max(s_hi + s_lo, 1e-300))
    lse_hi, lse_lo = _dd_add(row_max, 0.0, log_s, 0.0)
    return (row_max, lse_hi, lse_lo)


def treespark_residual_z_sparse_dd(
    tgt_logits_row: Any,
    inv_temp: float,
    lse_hi: float,
    lse_lo: float,
    draft_ids: Sequence[int],
    draft_probs: Sequence[float],
    w_d: float = 1.0,
) -> tuple[float, bool]:
    """Cancellation-free sparse ``Z_d`` identity for TreeSpark HSD verification.

    Computes::
        Z_d = sum_{x in supp(Q)} max(0, w_d * P(x) - Q(x))
            + w_d * (1 - sum_{x in supp(Q)} P(x))

    Returns ``(z_d, need_dense_row_pass)``. When ``z_d < 1e-9`` and
    ``1 - sum_Q P < 1e-6``, signals caller to perform a single 1D row pass
    instead of trusting sparse cancellation.
    """
    import math

    if not math.isfinite(lse_hi) or not math.isfinite(inv_temp) or inv_temp <= 0.0:
        return (0.0, True)
    pos_hi = 0.0
    pos_lo = 0.0
    sp_hi = 0.0
    sp_lo = 0.0
    seen: set[int] = set()
    n_v = len(tgt_logits_row)
    for tok, q_p in zip(draft_ids, draft_probs):
        ti = int(tok)
        if ti < 0 or ti >= n_v or ti in seen:
            continue
        seen.add(ti)
        z = float(tgt_logits_row[ti])
        if not math.isfinite(z):
            p_x = 0.0
        else:
            d = (z * float(inv_temp) - lse_hi) - lse_lo
            p_x = math.exp(min(d, 0.0))
        sp_hi, sp_lo = _dd_add(sp_hi, sp_lo, p_x, 0.0)
        diff = w_d * p_x - max(0.0, float(q_p))
        if diff > 0.0:
            pos_hi, pos_lo = _dd_add(pos_hi, pos_lo, diff, 0.0)
    tail_p = max(0.0, 1.0 - (sp_hi + sp_lo))
    z_hi, z_lo = _dd_add(pos_hi, pos_lo, w_d * tail_p, 0.0)
    z_val = max(0.0, z_hi + z_lo)
    need_dense = (z_val < 1e-9) and (tail_p < 1e-6)
    return (z_val, need_dense)


OPT_IN_ACT_MXFP8_TIERB_FLAG = "--opt-in-act-mxfp8-tierb"


def opt_in_act_mxfp8_tierb_enabled() -> bool:
    """UP6-TB3 Track B opt-in (`--opt-in-act-mxfp8-tierb` / `OMLX_V41_OPT_IN_ACT_MXFP8_TIERB=1`):
    causal token-local MXFP8 q_buf + MXFP8 moe_y_sorted + normalized BF16 P2 part_o.
    STRICTLY OFF by default!"""
    raw = os.environ.get("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def configure_up6_tb3_opt_in_from_cli(argv: list[str] | tuple[str, ...] | None = None) -> bool:
    """Parse `--opt-in-act-mxfp8-tierb` (STRICTLY OFF by default) without mutating Track A defaults."""
    eff_argv = sys.argv[1:] if argv is None else argv
    return (OPT_IN_ACT_MXFP8_TIERB_FLAG in eff_argv) or opt_in_act_mxfp8_tierb_enabled()


def _up6_tb3_color_set24_transient_union(cap_m: int, opt_in_tb3: bool) -> dict[str, Any]:
    """Real Set 24 graph-coloring solver mirroring `compute_set24_graph_colored_plan()`
    in `omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm` (inclusive `[lo, hi]`
    phase masks, 256 B alignment, 10 greedy orderings, DSpark BF16 floor when cap_m < 1024)."""
    m = int(cap_m)

    def _align_256(v: int) -> int:
        return (v + 255) & ~255

    def _align_128(v: int) -> int:
        return (v + 127) & ~127

    def _pb(p: int) -> int:
        return 1 << p

    def _pr(lo: int, hi: int) -> int:
        return sum(1 << p for p in range(lo, hi + 1))

    cap_slots = m * 6 + 64
    cap_p6w = _align_128(m + 128)
    cap_p6_unpack_pool = 0 if m <= 512 else 524288
    q_bf16 = m * 64 * 512 * 2
    q_mx_raw = m * 64 * 528
    q_dspark_floor = min(m, 512) * 64 * 512 * 2
    q_buf_bytes = max(q_mx_raw, q_dspark_floor) if opt_in_tb3 else q_bf16
    y_bf16 = cap_slots * 5120 * 2
    y_mx = cap_slots * 5280
    moe_y_bytes = y_mx if opt_in_tb3 else y_bf16
    part_o_bytes = 128 * 64 * 512 * 4

    specs: list[tuple[str, int, int]] = [
        ("p2.topk_idx", 256 * 512 * 4, _pb(21)),
        ("p2.candidates", 256 * 2048 * 4, _pb(21)),
        ("p2.splitk_part_o", part_o_bytes, _pb(21)),
        ("p2.splitk_part_l", 128 * 64 * 4, _pb(21)),
        ("embed_bf", m * 5120 * 2, _pr(0, 2)),
        ("mhc_pre_bf", m * 5120 * 2, _pb(7) | _pb(25)),
        ("x_cur", m * 5120 * 2, _pr(7, 11) | _pr(16, 17) | _pr(25, 26)),
        ("xq_cur", m * 5120 * 2, _pr(7, 8) | _pr(25, 27)),
        ("qr_raw", m * 1280 * 2, _pr(8, 9)),
        ("kv_raw", m * 512 * 2, _pr(8, 9)),
        ("qr_norm", m * 1280 * 2, _pb(9)),
        ("qr_aq", m * 1280 * 2, _pr(9, 10) | _pb(16)),
        ("win_packed", m * 528, _pr(9, 22)),
        ("q_buf", q_buf_bytes, _pr(10, 22)),
        ("attn_grouped", m * 64 * 512 * 2, _pr(21, 23)),
        ("wo_a_out", m * 8 * 1024 * 2, _pr(23, 24)),
        ("p4_splitk_pre_g", 64 << 20, _pb(4) | _pb(8) | _pb(16)),
        ("p4_splitk_post_g", 64 << 20, _pr(23, 24) | _pr(26, 28)),
        ("comp_kv_f32", m * 512 * 4, _pr(8, 9) | _pr(11, 13)),
        ("comp_gate_f32", m * 512 * 4, _pr(8, 9) | _pr(11, 12)),
        ("comp_pooled_f32", m * 512 * 4, _pr(9, 10) | _pr(12, 13)),
        ("comp_src_idx", m * 4, _pr(13, 14)),
        ("comp_pos", m * 4, _pr(13, 15)),
        ("comp_dest_slot", m * 2, _pr(14, 15)),
        ("comp_dest_cidx", m * 4, _pr(14, 15)),
        ("comp_latent_bf", m * 512 * 2, _pb(10) | _pr(13, 14)),
        ("comp_packed_288", m * 288, _pb(10) | _pr(13, 14)),
        ("idx_k_raw", m * 128 * 2, _pr(14, 15)),
        ("idx_k_packed_68", m * 68, _pb(15)),
        ("idx_q", m * 32 * 128 * 2, _pr(16, 20)),
        ("idx_w_f32", m * 32 * 4, _pr(17, 20)),
        ("idx_vis", 512 * 4, _pb(18)),
        ("idx_topk", m * 512 * 4, _pr(18, 22)),
        ("idx_topk_compact", m * 512 * 4, _pb(22)),
        ("idx_scores_u16", 128 << 20, _pr(18, 19)),
        ("idx_split_hist", 512 * 256 * 4, _pb(18)),
        ("idx_lo_hists", 512 * 256 * 4, _pb(18)),
        ("idx_meta", 512 * 16, _pb(18)),
        ("idx_prefill_ring", 112260096, _pb(18) | _pb(20)),
        ("p6_seq_win", cap_p6w * 528, _pb(22)),
        ("p6_seq_pool", 147456, _pb(22)),
        ("p6_unpack_loc", cap_p6w * 1024, _pb(22)),
        ("engram_row_ids[0]", m * 24 * 4, _pr(0, 2)),
        ("engram_row_ids[1]", m * 24 * 4, _pr(0, 2)),
        ("engram_rows_aq", m * 6144 * 2, _pr(3, 4)),
        ("engram_kv", m * 25600 * 2, _pr(4, 5)),
        ("gate_logits", m * 384 * 4, _pb(26)),
        ("gate_topk_idx", m * 6 * 4, _pr(26, 27)),
        ("gate_topk_wt", m * 6 * 4, _pr(26, 27) | _pb(29)),
        ("shared_mid", m * 2304 * 2, _pr(26, 28)),
        ("shared_out", m * 5120 * 2, _pr(27, 29)),
        ("moe_x_sorted", cap_slots * 5120 * 2, _pb(27)),
        ("moe_hq", cap_slots * 2304 * 2, _pr(27, 28)),
        ("moe_y_sorted", moe_y_bytes, _pr(28, 29)),
        ("moe_counts", 384 * 4, _pr(27, 29)),
        ("moe_offsets", 385 * 4, _pr(27, 29)),
        ("moe_cursor", 384 * 4, _pr(27, 29)),
        ("moe_tok_sorted", m * 6 * 4, _pr(27, 29)),
        ("moe_rw_sorted", m * 6 * 4, _pr(27, 29)),
        ("moe_inv_order", m * 6 * 4, _pr(27, 29)),
        ("moe_tiles_bucket", 7 * 1536 * 16, _pr(27, 28)),
        ("moe_indirect_args", 14 * 3 * 4, _pr(27, 28)),
        ("moe_b1_out_routed", 5120 * 4, _pr(27, 29)),
        ("moe_b1_sh_g", 2 * 2304 * 4, _pr(26, 27)),
        ("moe_b1_sh_u", 2 * 2304 * 4, _pr(26, 27)),
        ("moe_b1_sh_w2", 2 * 5120 * 4, _pr(27, 28)),
    ]
    if cap_p6_unpack_pool:
        specs.append(("p6_unpack_pool", cap_p6_unpack_pool, _pb(22)))

    phase_bytes = [sum(_align_256(sz) for _, sz, msk in specs if msk & _pb(p)) for p in range(33)]
    clique_phase = max(range(33), key=lambda p: phase_bytes[p])
    nt = len(specs)
    adj = [[j for j in range(nt) if i != j and (specs[i][2] & specs[j][2])] for i in range(nt)]

    def _min_p(msk: int) -> int:
        return next(p for p in range(33) if msk & _pb(p))

    def _span_p(msk: int) -> int:
        return max(p for p in range(33) if msk & _pb(p)) - _min_p(msk)

    def _pack(order: list[int], best_fit: bool) -> int:
        offs: dict[int, int] = {}
        peak = 0
        for i in order:
            sz = _align_256(specs[i][1])
            forb = sorted((offs[nb], offs[nb] + _align_256(specs[nb][1])) for nb in adj[i] if nb in offs)
            merged: list[tuple[int, int]] = []
            for lo, hi in forb:
                if merged and lo <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                else:
                    merged.append((lo, hi))
            chosen = -1
            best_w = -1
            cur = 0
            for lo, hi in merged:
                if lo >= cur + sz:
                    w = (lo - cur) - sz
                    if not best_fit:
                        chosen = cur
                        break
                    if chosen < 0 or w < best_w:
                        chosen = cur
                        best_w = w
                cur = max(cur, hi)
            if chosen < 0:
                chosen = cur
            offs[i] = chosen
            peak = max(peak, chosen + sz)
        return peak

    base = list(range(nt))
    orders = [
        sorted(base, key=lambda i: (-specs[i][1], -len(adj[i]), i)),
        sorted(base, key=lambda i: (-specs[i][1] * max(1, len(adj[i])), -specs[i][1], i)),
        sorted(base, key=lambda i: (-_span_p(specs[i][2]), -specs[i][1], i)),
        sorted(base, key=lambda i: (_min_p(specs[i][2]), -specs[i][1], i)),
        sorted(base, key=lambda i: (-len(adj[i]), -specs[i][1], i)),
    ]
    colored_bytes = min(_pack(o, bf) for o in orders for bf in (False, True))
    return {
        "q_buf_bytes": q_buf_bytes,
        "moe_y_sorted_bytes": moe_y_bytes,
        "part_o_bytes": part_o_bytes,
        "clique_lb_bytes": phase_bytes[clique_phase],
        "clique_phase": clique_phase,
        "colored_union_bytes": colored_bytes,
        "phase_bytes": phase_bytes,
        "dspark_floor_applied": bool(opt_in_tb3 and q_dspark_floor > q_mx_raw),
    }


def up6_tb3_set24_graph_colored_budget(cap_m: int) -> dict[str, Any]:
    """Graph-colored Set 24 byte savings for UP6-TB3 computed by real clique + 10-order
    greedy coloring mirroring `compute_set24_graph_colored_plan()` in `step_dispatcher.mm`."""
    mib = float(1024 * 1024)
    plan_a = _up6_tb3_color_set24_transient_union(cap_m, False)
    plan_b = _up6_tb3_color_set24_transient_union(cap_m, True)
    q_delta_mib = (plan_b["q_buf_bytes"] - plan_a["q_buf_bytes"]) / mib
    y_delta_mib = (plan_b["moe_y_sorted_bytes"] - plan_a["moe_y_sorted_bytes"]) / mib
    return {
        "q_buf_bf16_mib": plan_a["q_buf_bytes"] / mib,
        "q_buf_mxfp8_mib": plan_b["q_buf_bytes"] / mib,
        "q_buf_delta_mib": q_delta_mib,
        "moe_y_sorted_bf16_mib": plan_a["moe_y_sorted_bytes"] / mib,
        "moe_y_sorted_mxfp8_mib": plan_b["moe_y_sorted_bytes"] / mib,
        "moe_y_sorted_delta_mib": y_delta_mib,
        "part_o_mib": plan_b["part_o_bytes"] / mib,
        "raw_delta_mib": q_delta_mib + y_delta_mib,
        "clique_lb_a_mib": plan_a["clique_lb_bytes"] / mib,
        "clique_lb_b_mib": plan_b["clique_lb_bytes"] / mib,
        "clique_lb_delta_mib": (plan_b["clique_lb_bytes"] - plan_a["clique_lb_bytes"]) / mib,
        "clique_phase_a": plan_a["clique_phase"],
        "clique_phase_b": plan_b["clique_phase"],
        "colored_a_mib": plan_a["colored_union_bytes"] / mib,
        "colored_b_mib": plan_b["colored_union_bytes"] / mib,
        "graph_colored_delta_mib": (plan_b["colored_union_bytes"] - plan_a["colored_union_bytes"]) / mib,
        "dspark_floor_applied": plan_b["dspark_floor_applied"],
    }


def native_dspark_mtp_enabled() -> bool:
    """Default ON (O3B-P3): load 1214-native q4 DSpark MTP co-resident in Set 12."""
    raw = os.environ.get("OMLX_V41_NATIVE_DSPARK_MTP", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_MOE_SCALE_PORTFOLIO_ENUM: dict[str, int] = {
    "2c": 0,
    "b1-capacity": 1,
    "sel7-capacity": 2,
    "2a": 3,
    "c4-exact": 4,
}


def moe_scales_portfolio() -> str:
    """NP-10 Track A MoE scale portfolio (default `2c`: 79/80 B2_14S2(119) + L39.W2 B2_RegBM_M2_O1(120)).
    Opt-ins: `b1-capacity`, `sel7-capacity`, `2a`, `c4-exact`."""
    if strict_dec1_exact_enabled():
        return "c4-exact"
    raw = os.environ.get("OMLX_V41_MOE_SCALES", "2c").strip().lower()
    valid = ("2c", "b1-capacity", "sel7-capacity", "2a", "c4-exact")
    return raw if raw in valid else "2c"


def moe_scale_portfolio_enum(name: Optional[str] = None) -> int:
    """Map Track A MoE scale portfolio name to native `kMoePortfolio*` enum integer."""
    key = moe_scales_portfolio() if name is None else str(name).strip().lower()
    return int(_MOE_SCALE_PORTFOLIO_ENUM.get(key, 0))


def engram_codec_posture() -> str:
    """NP-10 Engram codec posture: default `tans12_2s` (q_eng overlap M<=256, inline serial M>256).
    Wave 1 fallback `ecf4_meta3_4s`, backup `tans12_2s_par`; FP6 opt-ins strictly gated behind W0-D4-4."""
    raw = os.environ.get("OMLX_V41_ENGRAM_CODEC", "tans12_2s").strip().lower()
    valid = (
        "tans12_2s",
        "tans12_2s_par",
        "ecf4_meta3_4s",
        "fp6_e2m3_nz_03125",
        "fp6_e2m3_nz_0625_mse",
        "l1_2s_l14_fp6_nz",
    )
    return raw if raw in valid else "tans12_2s"


def runtime_max_slots_default() -> int:
    """NP-10 runtime `max_slots` default=32 (-0.708 GiB); live-resizable 32 <-> 256."""
    raw = os.environ.get("OMLX_V41_RUNTIME_MAX_SLOTS", "32").strip()
    try:
        v = int(raw)
        if 1 <= v <= 256:
            return v
    except ValueError:
        pass
    return 32


def sam_lru_cap_gib(active_kv_slabs: int) -> float:
    """NP-10 x NP-9 adaptive SAM/SA LRU hard cap: <= 2.0 GiB at >= 4 KV slabs, <= 4.0 GiB at <= 3 slabs."""
    return 2.0 if int(active_kv_slabs) >= 4 else 4.0

# UP6-TB1 Track B Opt-In Flag (--opt-in-dense-mxfp6-e2m3): STRICTLY OFF by default!
UP6_TB1_CLI_FLAG = "--opt-in-dense-mxfp6-e2m3"
UP6_TB1_ENV_VAR = "OMLX_V41_OPT_IN_DENSE_MXFP6_E2M3"
UP6_TB1_VARIANTS = ("h2_zero", "h1_zero", "h2_nz", "h1_nz")
_UP6_TB1_VARIANT_TO_MODE = {
    "h2_zero": 0,  # Primary: E2M3_H2_zero (6.0703125 b/wt, SoA H2_lo16/hi16)
    "h1_zero": 1,  # Ablation: E2M3_H1_zero (6.0390625 b/wt)
    "h2_nz": 2,    # Opt-in A/B: E2M3_H2_nz_03125 (+16 FP16 half2 fmax)
    "h1_nz": 3,    # Opt-in A/B: E2M3_H1_nz_03125
}


def dense_mxfp6_e2m3_enabled() -> bool:
    """Track B opt-in pillar UP6-TB1 (--opt-in-dense-mxfp6-e2m3). STRICTLY OFF by default."""
    raw = os.environ.get(UP6_TB1_ENV_VAR, "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def dense_mxfp6_e2m3_variant() -> str:
    """Return active UP6-TB1 variant (primary default when enabled: 'h2_zero')."""
    raw = os.environ.get("OMLX_V41_DENSE_MXFP6_E2M3_VARIANT", "h2_zero").strip().lower()
    return raw if raw in _UP6_TB1_VARIANT_TO_MODE else "h2_zero"


def dense_mxfp6_e2m3_reuse_s_orig() -> bool:
    """Optional s_orig+6 scale reuse for E2M3_H2 (default False -> RNE-refitted s_2d)."""
    raw = os.environ.get("OMLX_V41_DENSE_MXFP6_E2M3_REUSE_S_ORIG", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


_DEFAULT_E2M3_VARIANT_FN = dense_mxfp6_e2m3_variant
_DEFAULT_E2M3_REUSE_FN = dense_mxfp6_e2m3_reuse_s_orig


def add_up6_tb1_cli_args(parser: Any) -> Any:
    """Register strictly-opt-in Track B UP6-TB1 CLI flags (OFF by default)."""
    parser.add_argument(
        UP6_TB1_CLI_FLAG,
        action="store_true",
        default=False,
        help="Track B opt-in: enable single-copy dense MXFP6 E2M3_H2_zero (STRICTLY OFF by default).",
    )
    parser.add_argument(
        "--dense-mxfp6-e2m3-variant",
        choices=UP6_TB1_VARIANTS,
        default="h2_zero",
        help="UP6-TB1 E2M3 variant when --opt-in-dense-mxfp6-e2m3 is passed (default: h2_zero).",
    )
    parser.add_argument(
        "--dense-mxfp6-e2m3-reuse-s-orig",
        action="store_true",
        default=False,
        help="UP6-TB1 optional H2 s_orig+6 scale reuse (default: False -> RNE-refitted s_2d).",
    )
    return parser


def resolve_up6_tb1_config(args: Any | None = None) -> dict[str, Any]:
    """Resolve UP6-TB1 opt-in config from parsed CLI args or env (strictly OFF by default)."""
    cli_enabled = bool(getattr(args, "opt_in_dense_mxfp6_e2m3", False)) if args is not None else False
    enabled = cli_enabled or dense_mxfp6_e2m3_enabled()
    cli_var = getattr(args, "dense_mxfp6_e2m3_variant", None) if args is not None else None
    variant = str(cli_var).strip().lower() if cli_var else dense_mxfp6_e2m3_variant()
    if variant not in _UP6_TB1_VARIANT_TO_MODE:
        raise ValueError(f"Unsupported UP6-TB1 variant {variant!r}; expected one of {UP6_TB1_VARIANTS}")
    cli_reuse = bool(getattr(args, "dense_mxfp6_e2m3_reuse_s_orig", False)) if args is not None else False
    reuse_s_orig = cli_reuse or dense_mxfp6_e2m3_reuse_s_orig()
    return {
        "enabled": enabled,
        "variant": variant,
        "mode": _UP6_TB1_VARIANT_TO_MODE[variant],
        "reuse_s_orig": reuse_s_orig,
    }


def vm_watchdog_min_free_ram_gib(active_kv_slabs: int, has_spare_slab: int = 0) -> float:
    """Coherent 2-step floor(active_s + has_spare_slab) per UP4-P6 / RT2-D3-08:
      - <= 2 wired KV slabs (normal B=32 x 400K): 32.0 GiB
      - 3 wired KV slabs: 24.0 GiB
      - 4..5 wired KV slabs (1M burst): 14.0 GiB (keeping full-speed RAM ECF4!)
    """
    wired_slabs = max(1, int(active_kv_slabs) + max(0, int(has_spare_slab)))
    if wired_slabs <= 2:
        return _VM_WATCHDOG_NORMAL_MIN_FREE_GIB
    if wired_slabs >= 4:
        return _VM_WATCHDOG_BURST_1M_MIN_FREE_GIB
    return _VM_WATCHDOG_SLAB3_MIN_FREE_GIB


def query_system_free_ram_gib() -> float | None:
    """Query live macOS clean available RAM in GiB via rev6/rev5 ``vm_statistics64``:
    ``max(0, free - speculative) + max(0, external - secluded) + purgeable_pageable``
    (zero speculative double-count). Falls back to ``psutil_compat.virtual_memory().available``
    when rev6/rev5 counters are unavailable, returning None on error so callers fail closed."""
    try:
        from omlx.utils import psutil_compat

        get_stats = getattr(psutil_compat, "get_macos_vm_stats", None)
        rev6_fn = getattr(psutil_compat, "compute_available_bytes_rev6", None)
        if callable(get_stats) and callable(rev6_fn):
            stats = get_stats()
            if stats is not None:
                avail = int(rev6_fn(stats))
                if avail > 0:
                    return float(avail) / float(1 << 30)
        avail_fn = getattr(psutil_compat, "available_memory_bytes", None)
        if callable(avail_fn):
            avail = avail_fn()
            if avail is not None and int(avail) > 0:
                return float(avail) / float(1 << 30)
        vm = psutil_compat.virtual_memory()
        avail = int(getattr(vm, "available", 0))
        if avail > 0:
            return float(avail) / float(1 << 30)
    except (ImportError, OSError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("psutil_compat memory query failed: %s", exc)
    try:
        import importlib

        psutil_mod = importlib.import_module("psutil")
        avail = int(psutil_mod.virtual_memory().available)
        if avail > 0:
            return float(avail) / float(1 << 30)
    except (ImportError, OSError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("psutil memory query failed: %s", exc)
    return None


def maybe_evict_sam_under_vm_pressure(
    sam_evict_cb: Any | None,
    active_kv_slabs: int,
    *,
    avail_clean_gib: float | None = None,
    headroom_margin_gib: float = 2.0,
) -> bool:
    """NP-10 x NP-9 unified rev5 pressure hook: trigger O(1) SAM/SA epoch eviction
    whenever `avail_clean < floor(active_kv_slabs) + 2.0 GiB`."""
    if sam_evict_cb is None or not callable(sam_evict_cb):
        return False
    avail = (
        float(avail_clean_gib)
        if avail_clean_gib is not None
        else query_system_free_ram_gib()
    )
    if avail is None:
        return False
    floor_gib = vm_watchdog_min_free_ram_gib(active_kv_slabs)
    if avail < (floor_gib + float(headroom_margin_gib)):
        sam_evict_cb()
        return True
    return False


def _finalize_native_slot_lease(
    engine_ref: "weakref.ReferenceType[DeepSeekV41Metal41Engine]",
    slot_id: int,
    state: list[bool],
) -> None:
    if state[0]:
        return
    state[0] = True
    eng = engine_ref()
    if eng is not None and eng.is_ready():
        try:
            eng.free_slot(slot_id)
        except Exception:
            pass


_LEASE_ID_LOCK = threading.Lock()
_NEXT_LEASE_ID = 0


def _alloc_lease_id() -> int:
    global _NEXT_LEASE_ID
    with _LEASE_ID_LOCK:
        _NEXT_LEASE_ID += 1
        return _NEXT_LEASE_ID


class _NativeSlotLease:
    """Thread-safe ref-counted RAII lease for one BatchedV41StatePool slot across all 40 layers & row copies.

    Every cache object holding this lease owns one refcount (`acquire()` on copy/bind,
    `release()` on close/overwrite). The GPU slot is freed ONLY when `_refcount` drops
    to 0 (or on `release(force=True)` / GC via weakref.finalize).
    """

    __slots__ = (
        "_engine_ref",
        "slot_id",
        "lease_id",
        "_lock",
        "_refcount",
        "_state",
        "_finalizer",
        "__weakref__",
    )

    def __init__(self, engine: "DeepSeekV41Metal41Engine", slot_id: int) -> None:
        self._engine_ref = weakref.ref(engine)
        self.slot_id = int(slot_id)
        self.lease_id = _alloc_lease_id()
        self._lock = threading.Lock()
        self._refcount = 1
        self._state = [False]
        self._finalizer = weakref.finalize(
            self, _finalize_native_slot_lease, self._engine_ref, self.slot_id, self._state
        )

    @property
    def released(self) -> bool:
        return self._state[0]

    @property
    def refcount(self) -> int:
        with self._lock:
            return self._refcount

    def detach_without_free(self) -> None:
        """Mark lease released and detach GC finalizer without calling free_slot (slot already freed/preempted)."""
        with self._lock:
            self._state[0] = True
            self._refcount = 0
            self._finalizer.detach()

    def acquire(self) -> "_NativeSlotLease":
        with self._lock:
            if self._state[0] or self._refcount <= 0:
                raise RuntimeError(
                    f"Native StatePool slot lease already released (slot={self.slot_id})"
                )
            self._refcount += 1
        return self

    def release(self, *, force: bool = False) -> bool:
        with self._lock:
            if self._state[0]:
                return True
            if not force and self._refcount > 1:
                self._refcount -= 1
                return True
            eng = self._engine_ref()
            if eng is None or not eng.is_ready():
                self._refcount = 0
                self._state[0] = True
                self._finalizer.detach()
                return True
            ok = eng.free_slot(self.slot_id)
            if ok:
                self._refcount = 0
                self._state[0] = True
                self._finalizer.detach()
            return ok


def make_native_metal41_embedding(engine: "DeepSeekV41Metal41Engine", dim: int = 5120) -> Any:
    """Construct an mlx.nn.Module embedding adapter backed by native Metal 4.1 embed_gather."""
    import mlx.nn as nn

    class NativeMetal41Embedding(nn.Module):
        def __init__(self, eng: "DeepSeekV41Metal41Engine", emb_dim: int) -> None:
            super().__init__()
            self._engine_ref = weakref.ref(eng)
            self._dim = int(emb_dim)

        def __call__(self, input_ids: Any) -> Any:
            eng = self._engine_ref()
            if eng is None or not eng.has_loaded_weights:
                raise RuntimeError(
                    "NativeMetal41Embedding requires a live, weight-loaded DeepSeekV41Metal41Engine"
                )
            return eng.embed_gather(input_ids)

    return NativeMetal41Embedding(engine, dim)

# Canonical ABI guard constants matching v41_metal41_abi.h (verified at import time)
EXPECTED_ABI_CONSTANTS = {
    "kNumLayers": 40,
    "kMaxBatch": 256,
    "kMaxPrefillChunk": 8192,
    "kDefaultPrefillChunk": 4096,
    "kVerifyMetaCapM": 512,
    "kVerifyStageCapM": 512,
    "kVerifyMaxTreeNodes": 64,
    "kP5VerifyScoresMaxBytes": 128 << 20,
    "kP9DsparkMaxReadoutB": 32,
    "kP9DsparkMaxEmitPerRow": 64,
    "kDraftMaxNeural": 5,
    "kP9ReadoutFlagEmptyMask": 4,
    "kP9InvalidTokenSentinel": -1,
    "kDraftHeadMxfp4G32FullVocab": 3,
    "kDsparkConfLogitsRingSlots": 3,
    "kDsparkConfLogitsSlotBytes": 1024,
    "kFreedPagesRingSlots": 3,
    "kFreedPagesRingCap": 8192,
    "kP3NumBuckets": 10,
    "kP3W2IndBase": 10,
    "kP3W2PersistIndSlot": 20,
    "kP3NumIndirectSlots": 21,
    "kP3BucketOffByteOff": 256,
    "kP3BucketOffCount": 16,
    "kP3IndAllocBytes": 320,
    "kP3PackedTilesPoolCap": 1536,
    "kP3FlagForceNaxNoMr4": 8,
    "kP3FlagAtomicW2Combine": 1 << 30,
    "kP3FlagDisableMr1Mr2": 32,
    "kP3FlagEnablePersistMixedC8": 64,
    "kP3FlagEnablePersist": 128,
    "kL39W2B2Base": 120,
    "kMaxResidencySets": 32,
    "kDefaultResidencySets": 25,
    "kV3ResidencyActiveSets": 24,
    "kV3ResidencySpareSets": 8,
    "kLazyKvSet0Slabs": 3,
    "kLazyKvSet1Slabs": 2,
    "kIdxStateMergedSetId": 22,
    "kRuntimeScratchSetId": 24,
    "kDefaultKvSlabShift": 17,
    "kDefaultIdxSlabShift": 17,
    "kDefaultIdxSlabMask": 0x1FFFF,
    "kBootResidencySets": 24,
    "kMaxRamEcf4ResidencySets": 25,
    "kUp4MaxActiveResidencySets": 29,
    "kUp4MinSpareResidencySets": 3,
    "kUp4StatePoolSetId": 22,
    "kUp4ScratchPrefillSetId": 23,
    "kUp4SsdRingSetId": 28,
    "kMultiSeqFlagHasPrefillBits": 8,
    "kUnifiedFlagIsHybridPd": 8,
    "kStepFlagIsHybridPd": 32,
    "kDsparkFlagBaseLogitsFp16": 8,
    "kDsparkBaseLogitsBytes": 41369600,
    "kDsparkBaseLogitsFp16RingBytes": 82739200,
    "kCbKindDecode": 0,
    "kCbKindPrefill": 1,
    "kCbKindHybrid": 2,
    "kCbKindFallback": 3,
    "kCbKindAux": 4,
    "off_is_prefill_seq_bits": 36656,
    "off_prefill_seq_offset": 44968,
    "off_prefill_row_offset": 44972,
    "off_hybrid_flags": 44976,
    "off_decode_seq_offset": 44984,
    "off_decode_row_offset": 44988,
    "off_UnifiedStepMeta_pad_um": 44992,
    "off_StepHeader_cb_kind": 1932,
    "kMaxSetBytes": 23 << 30,
    "kMaxBlitChunkBytes": 2 << 30,
    "kMaxPersistentTGs": 160,
    "kAdaptiveM8192KvThrottleGiB": 40,
    "kHybridEngramKvTriggerGiB": 42,
    "kHybridEngramKvRevertGiB": 36,
    "kNumDescriptorSlots": 3,
    "kMaxStaticOpsPerLayer": 24,
    "kMaxDynamicOpsPerStep": 4032,
    "kC4ExpBaseDefault": 113,
    "kPackThreads": 24,
    "kMaxPackThreads": 24,
    "kMaxPackThreadsSweepCeiling": 28,
    "kDiskStreamEngramMaxThreads": 16,
    "kPreadThreads": 16,
    "sizeof_LayerWeightPtrs": 512,
    "sizeof_ModelGlobalWeightPtrs": 640,
    "sizeof_BatchedV41StatePool": 384,
    "sizeof_MultiSeqMeta": 36736,
    "sizeof_UnifiedHybridExt": 40,
    "sizeof_UnifiedStepMeta": 45056,
    "sizeof_V41VerifyStageBufferDesc": 128,
    "sizeof_V41VerifyStageSlotHeader": 1152,
    "sizeof_V41VerifyAttnArgs": 512,
    "sizeof_V41GpuFreedPagesRingHeader": 384,
    "sizeof_V41CycleReadout": 8704,
    "sizeof_V41VerifyCommitArgs": 128,
    "sizeof_DsparkWeightPtrs": 512,
    "sizeof_P9FilterLogitsParams": 144,
    "sizeof_P9RowFilterParams": 64,
    "sizeof_P3MoeDispatchArgs": 256,
    "sizeof_P3B1DispatchArgs": 256,
    "sizeof_MoeSparsePtrs": 128,
    "sizeof_B2KOuterDirHeader": 64,
    "sizeof_P5Bw1Params": 64,
    "sizeof_P5MergePairParams": 32,
    "kDenseBf16GateW": 16,
    "kP3B2KOuterDirMagic": 0x324B3431,
    "sizeof_StaticOpArgs": 64,
    "sizeof_StaticOpArgsTable": 61440,
    "sizeof_OpArgs": 64,
    "sizeof_StepHeader": 4096,
    "sizeof_StepDescriptor": 262144,
    "sizeof_ResidencySlabEntry": 64,
    "sizeof_ResidencySlabPlan": 2176,
}


def find_extension_binary(build_dir: Path | None = None) -> Path | None:
    """Locate the built `_v41_metal41_ext*.so` extension module."""
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    search_dirs: list[Path] = []
    if build_dir is not None:
        search_dirs.append(Path(build_dir))
    env_dir = os.environ.get("OMLX_V41_METAL41_BUILD_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.extend([_DEFAULT_BUILD_DIR, _RUNTIME_DIR])

    for d in search_dirs:
        exact = d / f"_v41_metal41_ext{ext_suffix}"
        if exact.is_file():
            return exact
        for cand in sorted(d.glob("_v41_metal41_ext*.so")):
            if cand.is_file():
                return cand
    return None


def load_v41_metal41_extension(build_dir: Path | None = None) -> ModuleType:
    """Load `_v41_metal41_ext` and verify canonical ABI constants without double-initializing nanobind."""
    global _CACHED_EXT
    import sys

    if _CACHED_EXT is not None and build_dir is None:
        return _CACHED_EXT

    # Reuse already-loaded nanobind extension module from sys.modules (nanobind
    # registers C++ types in a process-global registry, so exec_module() on a second
    # copy of _v41_metal41_ext*.so from runtime/ vs build/ would collide!).
    mod: ModuleType | None = None
    if build_dir is None:
        for cand_name in (
            "_v41_metal41_ext",
            "omlx.native.deepseek_v41_metal41.runtime._v41_metal41_ext",
        ):
            existing = sys.modules.get(cand_name)
            if existing is not None and hasattr(existing, "abi_info"):
                mod = existing
                break

    if mod is None:
        so_path = find_extension_binary(build_dir)
        if so_path is None:
            raise RuntimeError(
                "Native Metal 4.1 extension `_v41_metal41_ext` is not built. Build it with:\n"
                f"  python3 {_RUNTIME_DIR / 'build_ext.py'}"
            )
        loader = importlib.machinery.ExtensionFileLoader("_v41_metal41_ext", str(so_path))
        spec = importlib.util.spec_from_file_location("_v41_metal41_ext", str(so_path), loader=loader)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to construct module spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules.setdefault("_v41_metal41_ext", mod)

    _OPTIONAL_PENDING_ABI_KEYS = {
        "kDefaultKvSlabShift",
        "kDefaultIdxSlabShift",
        "kDefaultIdxSlabMask",
        "kBootResidencySets",
        "kMaxRamEcf4ResidencySets",
        "kUp4MaxActiveResidencySets",
        "kUp4MinSpareResidencySets",
        "kUp4StatePoolSetId",
        "kUp4ScratchPrefillSetId",
        "kUp4SsdRingSetId",
        "kMultiSeqFlagHasPrefillBits",
        "kUnifiedFlagIsHybridPd",
        "kStepFlagIsHybridPd",
        "kDsparkFlagBaseLogitsFp16",
        "kDsparkBaseLogitsBytes",
        "kDsparkBaseLogitsFp16RingBytes",
        "kCbKindDecode",
        "kCbKindPrefill",
        "kCbKindHybrid",
        "kCbKindFallback",
        "kCbKindAux",
        "off_is_prefill_seq_bits",
        "off_prefill_seq_offset",
        "off_prefill_row_offset",
        "off_hybrid_flags",
        "off_decode_seq_offset",
        "off_decode_row_offset",
        "off_UnifiedStepMeta_pad_um",
        "off_StepHeader_cb_kind",
        "kMaxPackThreads",
        "kMaxPackThreadsSweepCeiling",
        "kDiskStreamEngramMaxThreads",
        "sizeof_UnifiedHybridExt",
        "sizeof_UnifiedStepMeta",
        "sizeof_V41VerifyStageBufferDesc",
        "sizeof_V41VerifyStageSlotHeader",
        "sizeof_V41VerifyAttnArgs",
        "sizeof_V41GpuFreedPagesRingHeader",
        "sizeof_P9FilterLogitsParams",
        "sizeof_P9RowFilterParams",
    }
    abi = mod.abi_info()
    mismatches = [
        f"{k}: got {abi.get(k)} != expected {v}"
        for k, v in EXPECTED_ABI_CONSTANTS.items()
        if (k in abi or k not in _OPTIONAL_PENDING_ABI_KEYS) and abi.get(k) != v
    ]
    if mismatches:
        raise RuntimeError(
            "Canonical v41_metal41_abi.h mismatch in _v41_metal41_ext: " + "; ".join(mismatches)
        )

    if build_dir is None:
        _CACHED_EXT = mod
    return mod


def _shader_cache_key(device_name: str, shader_paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    h.update(device_name.encode("utf-8"))
    h.update(b"|v41-metal41-p1|")
    h.update(f"dl={os.environ.get('MTL_DEBUG_LAYER', '0')}|sv={os.environ.get('MTL_SHADER_VALIDATION', '0')}|".encode("utf-8"))
    for p in sorted(shader_paths):
        h.update(p.name.encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:24]


def is_safe_last_token_only(
    *,
    last_token_only: bool,
    capture: bool = False,
    return_hidden: bool = False,
    verify_states: Any = None,
    drafter: Any = None,
    echo: bool = False,
    prompt_logprobs: Any = None,
    padded: bool = False,
) -> bool:
    """Exact v3 Pillar 7 safety guard for prefill last-token slicing."""
    return bool(
        last_token_only
        and not capture
        and not return_hidden
        and verify_states is None
        and drafter is None
        and not echo
        and prompt_logprobs is None
        and not padded
    )


@dataclass
class CheckpointPhasePlan:
    """2-Phase TTFT shard split for direct unpacked `.safetensors` checkpoints."""

    model_dir: Path
    backbone_shards: list[str]
    engram_shards: list[str]
    backbone_tensors: dict[str, list[str]]
    engram_tensors: dict[str, list[str]]


@dataclass
class TwoPhaseCheckpointLoadHandle:
    """Owns Phase 1 Backbone RAII chunk handles and optional async Phase 2 Engram future."""

    model_dir: str
    engram_posture: str  # "ram_ecf4" / "ram_ecf4_async" (default) or "disk_stream"
    phase1_handles: list[Any] = field(default_factory=list)
    phase1_bytes: int = 0
    phase1_elapsed_s: float = 0.0
    phase2_future: concurrent.futures.Future[dict[str, Any]] | None = None
    phase2_handles: list[Any] = field(default_factory=list)
    phase2_bytes: int = 0
    phase2_elapsed_s: float = 0.0

    @property
    def phase1_gb_s(self) -> float:
        return (self.phase1_bytes / 1e9) / self.phase1_elapsed_s if self.phase1_elapsed_s > 0 else 0.0

    def engram_ready(self) -> bool:
        if self.phase2_future is None:
            return True
        return self.phase2_future.done()

    def wait_engram_ready(self, timeout_s: float | None = None) -> dict[str, Any]:
        """Wait for async Phase 2 Engram load (no-op when running in `disk_stream` opt-out posture)."""
        if self.phase2_future is None:
            return {
                "engram_posture": self.engram_posture,
                "phase2_shards_loaded": len(self.phase2_handles),
                "phase2_bytes": self.phase2_bytes,
                "phase2_elapsed_s": self.phase2_elapsed_s,
            }
        res = self.phase2_future.result(timeout=timeout_s)
        self.phase2_handles = list(res["handles"])
        self.phase2_bytes = int(res["bytes"])
        self.phase2_elapsed_s = float(res["elapsed_s"])
        self.phase2_future = None
        return {
            "engram_posture": self.engram_posture,
            "phase2_shards_loaded": len(self.phase2_handles),
            "phase2_bytes": self.phase2_bytes,
            "phase2_elapsed_s": self.phase2_elapsed_s,
        }

    def close(self) -> None:
        first_exc: BaseException | None = None
        if self.phase2_future is not None:
            try:
                self.wait_engram_ready()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        for h in list(self.phase2_handles):
            try:
                h.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        for h in list(self.phase1_handles):
            try:
                h.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        self.phase2_handles.clear()
        self.phase1_handles.clear()
        if first_exc is not None:
            raise first_exc


def plan_safetensors_two_phase(model_dir: str | Path) -> CheckpointPhasePlan:
    """Partition an unpacked DeepSeek-V4.1 checkpoint into Phase 1 (Backbone) & Phase 2 (Engram)."""
    root = Path(model_dir).expanduser().resolve()
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {index_path}")
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]

    backbone_tensors: dict[str, list[str]] = {}
    engram_tensors: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith("mtp."):
            # Strict zero-drafter v3 invariant: never load MTP draft weights on lossless path.
            continue
        if ".engram.embed." in key:
            engram_tensors.setdefault(shard, []).append(key)
        else:
            backbone_tensors.setdefault(shard, []).append(key)

    return CheckpointPhasePlan(
        model_dir=root,
        backbone_shards=sorted(backbone_tensors.keys()),
        engram_shards=sorted(engram_tensors.keys()),
        backbone_tensors=backbone_tensors,
        engram_tensors=engram_tensors,
    )


class DeepSeekV41Metal41Engine:
    """Production Pillar 1 Metal 4.1 Direct-Dispatch Engine for DeepSeek-V4.1-Flash-1214."""

    P1_PIPELINES = (
        ("v41_p1_persist_barrier_verify", True),
        ("v41_p1_step_dispatch_verify", False),
        ("v41_p1_fill_prng_u4", False),
        ("v41_p1_stream_u4x4", False),
        ("v41_p1_dvfs_fma_kick", False),
        ("v41_p1_touch_pages", False),
        ("v41_p1_read_u32_at_offset", False),
    )

    def __init__(
        self,
        *,
        activation_scratch_bytes: int = 8 << 20,
        archive_dir: str | Path | None = _DEFAULT_ARCHIVE_DIR,
        engram_posture: str | None = None,  # Default: RAM ECF4 per PREFERENCES_LOCKED_v12/v13 (honors explicit 'disk_stream' or OMLX_V41_ENGRAM_SSD_OFFLOAD=1)
        opt_in_engram_codec: str | None = None,
        opt_in_moe_q3_g64: bool | None = None,
        build_dir: Path | None = None,
    ) -> None:
        self._tb3_config = resolve_tb3_opt_in_config(
            opt_in_engram_codec=opt_in_engram_codec,
            opt_in_moe_q3_g64=opt_in_moe_q3_g64,
        )
        if engram_posture is None:
            from .engram import engram_ram_promote_enabled

            engram_posture = "ram_ecf4" if engram_ram_promote_enabled() else "disk_stream"
        if engram_posture not in ("disk_stream", "ram_ecf4"):
            raise ValueError(f"engram_posture must be 'disk_stream' or 'ram_ecf4', got {engram_posture!r}")

        self._ext = load_v41_metal41_extension(build_dir=build_dir)
        self._closed = False
        self._archive_path: Path | None = None
        self._engram_posture: str = engram_posture
        self._integrated: Any = None
        self._spec_scheduler: Any = None
        # UP4-P8: Per-(slot_id, generation) SpecDec cache table backed by fixed-32 phys_row_owner
        # (replaces engine-global _v41_stoch_cache_sig that collapsed T>0 SpecDec on every prefill!).
        self._v41_stoch_cache_by_slot: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._v41_phys_row_owner: list[tuple[int, int] | None] = [None] * 32
        self._v41_slot_to_phys_row: dict[tuple[int, int], int] = {}
        self._v41_stoch_cache_sig: Any = None
        self._v41_stoch_cache_sigs: dict[int, tuple[Any, ...]] = {}
        self._v41_stoch_cache_sig_by_slot: dict[int, tuple[Any, ...]] = {}
        self._v41_treespark_rng: Any = None
        self._bind_epochs: dict[int, int] = {}
        self._attached_models: list[weakref.ref[Any]] = []
        self.dispatcher: Any = None
        self._dspark_load_result: dict[str, Any] | None = None
        self._native_drafter: Any = None
        # S1-M9: Cache KV slab watermark state to avoid 2x forward_mu locks on every decode step
        self._kv_slab_cache: tuple[int, int, int, int, int] | None = None  # (active, max, free_pages, steps_since_poll, has_spare)
        self._phase2_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="v41-p2-engram"
        )
        self._handles_lock = threading.Lock()
        self._owned_handles: list[Any] = []
        self._state_lock = threading.Lock()
        self._slot_generations: dict[int, int] = {}
        self._slot_exported_meta: dict[int, tuple[int, int, tuple[tuple[int, ...], ...]]] = {}
        self._export_snapshot_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._last_forward_telemetry: dict[str, Any] = {}
        self._last_cow_fork_result: dict[str, Any] | None = None
        self._capture_meta_by_id: dict[int, tuple[tuple[int, ...], int, int]] = {}
        self._image_token_id: int = 129264
        self._lossless_ced_enabled: bool = True
        self._lossless_ced_tail_mode: str = "exact_wedge"
        self._opt_in_moe_k5_unnorm: bool = False
        self._opt_in_moe_k5_specdec: bool = False
        self._opt_in_nondet_moe_combine: bool = False
        self._opt_in_ane_late_dense: bool = False
        self._lossless_ced_exact_invariance: bool = False
        self._gc_frozen_by_loader: bool = False

        # UP4-P4: Attach BackgroundCpuBudget(<=12T, 2 reserved P9) + AppleT6050dCLPC reader.
        from ...utils.bg_cpu_budget import BackgroundCpuBudget
        from ...utils.clpc_power import ClpcPowerReader

        self._clpc_reader = ClpcPowerReader()
        self._bg_cpu_budget = BackgroundCpuBudget()
        self._bg_cpu_budget.attach_clpc_reader(self._clpc_reader)
        self._bg_cpu_budget.register_q_eng_active(self._engram_posture == "disk_stream")

        p1_shader = _SHADERS_DIR / "p1_barriers_common.metal"
        abi_header = _NATIVE_ROOT / "include" / "v41_metal41_abi.h"
        mx_header = _NATIVE_ROOT / "include" / "v41_ocp_mx_common.h"
        if not p1_shader.is_file():
            raise FileNotFoundError(f"Missing Pillar 1 shader: {p1_shader}")

        # Lightweight device name query (zero throwaway Metal41Runtime construction!)
        archive_str = ""
        if archive_dir is not None:
            dev_name = self._ext.default_device_name()
            key_paths = [p1_shader, abi_header]
            if mx_header.is_file():
                key_paths.append(mx_header)
            key = _shader_cache_key(dev_name, key_paths)
            self._archive_path = Path(archive_dir) / f"v41_p1_{key}.mtlarc"
            if self._archive_path.is_file():
                archive_str = str(self._archive_path)

        self.runtime = self._ext.Metal41Runtime(archive_str)
        if not self.runtime.is_ready():
            raise RuntimeError(f"Metal41Runtime init failed: {self.runtime.init_error()}")

        # Single-pass compile of p1_barriers_common.metal via MTL4Compiler (MTLLanguageVersion4_1 + MTLMathModeSafe)
        self.compile_receipts: dict[str, dict[str, Any]] = {}
        self.pipeline_receipts: dict[str, dict[str, Any]] = {}
        self.register_shader_file(
            p1_shader,
            lib_name="p1_barriers_common",
            functions=self.P1_PIPELINES,
            math_mode_safe=True,
            also_verify_device_library=False,
        )

        # Persist MTL4Archive binary cache for ~0.02-0.10 ms/PSO warm startups
        if self._archive_path is not None and not self.runtime.has_loaded_archive():
            self.runtime.save_pipeline_archive(str(self._archive_path))
        # NP-1 (RT1-D1-12): Dead 15.334 MiB StepDispatcher allocation removed from production engine
        # (all live inference runs through IntegratedForwardEngine!).
        # DEV-09: Register weakref-based atexit teardown so nanobind runtime instances never leak on exit.
        _eng_ref = weakref.ref(self)

        def _atexit_close_metal41_engine() -> None:
            eng = _eng_ref()
            if eng is not None and not getattr(eng, "_closed", True):
                try:
                    eng.close()
                except Exception:
                    pass
            try:
                import gc as _gc

                if hasattr(_gc, "unfreeze"):
                    _gc.unfreeze()
                _gc.collect()
            except Exception:
                pass

        atexit.register(_atexit_close_metal41_engine)
        self._atexit_close_cb = _atexit_close_metal41_engine

    @property
    def ext(self) -> ModuleType:
        return self._ext

    @property
    def archive_path(self) -> Path | None:
        return self._archive_path

    @property
    def engram_posture(self) -> str:
        return self._engram_posture

    @property
    def tb3_config(self) -> Any:
        return self._tb3_config

    def tb3_is_track_a_untouched(self) -> bool:
        return bool(self._tb3_config.is_track_a_untouched)

    @property
    def mode1_direct_paged_ready(self) -> bool:
        """True when native engine reports MODE1 direct-paged multi-seq prefill ready."""
        if self._integrated is not None and self._integrated.is_ready():
            fn = getattr(self._integrated, "mode1_direct_paged_ready", None)
            if callable(fn):
                return bool(fn())
            if fn is not None:
                return bool(fn)
        return False

    @property
    def max_slots(self) -> int:
        """Native StatePool maximum concurrent slot capacity (`effective_max_batch`)."""
        if self._integrated is not None and self._integrated.is_ready():
            fn = getattr(self._integrated, "max_slots", None)
            if callable(fn):
                return int(fn())
            if fn is not None:
                return int(fn)
            if hasattr(self._integrated, "residency_summary"):
                rs = dict(self._integrated.residency_summary())
                val = rs.get("max_slots")
                if val is not None and int(val) > 0:
                    return int(val)
        return int(self.abi_info().get("kMaxBatch", 256) or 256)

    def abi_info(self) -> dict[str, Any]:
        return dict(self._ext.abi_info())

    def canonical_residency_plan(
        self,
        *,
        high_kv_b2_mode: bool = False,
        disk_stream_engram: bool | None = None,
    ) -> dict[str, Any]:
        if disk_stream_engram is None:
            disk_stream_engram = self._engram_posture == "disk_stream"
        return dict(self._ext.canonical_residency_plan(high_kv_b2_mode, disk_stream_engram))

    def register_shader_file(
        self,
        shader_path: str | Path,
        *,
        lib_name: str,
        functions: Sequence[tuple[str, bool]] = (),
        math_mode_safe: bool = True,
        also_verify_device_library: bool = False,
    ) -> dict[str, Any]:
        """Compile an MSL 4.1 shader file via MTL4Compiler and build its named compute pipelines."""
        cm = self.runtime.compile_metal_file(
            str(shader_path),
            lib_name,
            math_mode_safe=math_mode_safe,
            also_verify_device_library=also_verify_device_library,
        )
        if not cm["ok"]:
            raise RuntimeError(f"MSL 4.1 compile failed for {shader_path}: {cm['error']}")
        self.compile_receipts[lib_name] = dict(cm)
        for fn_name, persistent in functions:
            pm = self.runtime.create_pipeline(lib_name, fn_name, fn_name, persistent=persistent)
            if not pm["ok"]:
                raise RuntimeError(f"PSO build failed for {lib_name}:{fn_name}: {pm['error']}")
            self.pipeline_receipts[fn_name] = dict(pm)
        return dict(cm)

    def select_prefill_chunk_size(
        self,
        active_kv_bytes: int,
        *,
        decode_active: bool,
        flowprefill_enabled: bool = False,
    ) -> int:
        """v3 adaptive chunk selector (NP-7 FlowPrefill + W0-M8192):
        8192 uncontended cold burst (1.619 GiB Phase 18), 4096 KV>40 GiB or FlowPrefill active,
        <=2048 legacy SLOWeave when FlowPrefill disabled."""
        if decode_active:
            return 4096 if flowprefill_enabled else 2048
        if active_kv_bytes > (40 << 30):
            return 4096
        return 8192

    def abort_layered_prefill(self, slot_id: int, rollback_to_pos: int) -> dict[str, Any]:
        """NP-7 FlowPrefill: abort paused layered prefill on slot_id and release trailing KV pages."""
        self._clear_stoch_cache_sig(int(slot_id))
        if self._integrated is None or not self._integrated.is_ready():
            return {"ok": False, "error": "engine not ready"}
        res = dict(self._integrated.abort_layered_prefill(int(slot_id), int(rollback_to_pos)))
        if res.get("ok"):
            self._mark_slot_mutated(int(slot_id))
        return res

    def any_paused_layered_prefill(self) -> bool:
        """NP-7 FlowPrefill: True while any slot holds paused mid-layer state (locks Set 24 shrink)."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.any_paused_layered_prefill())

    def is_slot_layered_dirty(self, slot_id: int) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.is_slot_layered_dirty(int(slot_id)))

    def slot_in_flight_layer_cursor(self, slot_id: int) -> int:
        if self._integrated is None or not self._integrated.is_ready():
            return 0
        return int(self._integrated.slot_in_flight_layer_cursor(int(slot_id)))

    def submit_async_disk_engram_prefetch(
        self,
        async_slot_idx: int,
        kv_slot_id: int,
        input_ids: Any,
        *,
        image_mask: Any = None,
        engram_hist_override: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """NP-7: Submit non-blocking 2-deep SSD Engram prefetch for chunk N+1."""
        if self._integrated is None or not self._integrated.is_ready():
            return {"ok": False, "error": "engine not ready"}
        import numpy as np
        ids_np = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).reshape(-1))
        img_np = (
            np.ascontiguousarray(np.asarray(image_mask, dtype=np.uint8).reshape(-1))
            if image_mask is not None
            else None
        )
        ovr = [int(v) for v in engram_hist_override] if engram_hist_override is not None else None
        return dict(
            self._integrated.submit_async_disk_engram_prefetch(
                int(async_slot_idx), int(kv_slot_id), ids_np, img_np, ovr
            )
        )

    def cancel_async_disk_engram_prefetches(self) -> None:
        if self._integrated is None or not self._integrated.is_ready():
            return
        self._integrated.cancel_async_disk_engram_prefetches()

    def update_kv_pressure(
        self,
        active_kv_bytes: int,
        *,
        extra_kv_slab_bytes: int = 65536,
    ) -> dict[str, Any]:
        """Evaluate v3 Un-map-Before-Grow KV pressure (>42 GiB Hybrid SSD, <=36 GiB Full RAM)."""
        res = dict(self.runtime.evaluate_kv_pressure(int(active_kv_bytes), int(extra_kv_slab_bytes)))
        if res.get("unmap_before_grow_state") == 2:
            self._engram_posture = "disk_stream"
        elif res.get("unmap_before_grow_state") == 0:
            self._engram_posture = "ram_ecf4"
        return res

    def promote_engram_to_ram_if_bottlenecked(
        self,
        observed_engram_ms: float,
        *,
        bottleneck_threshold_ms: float | None = None,
        is_prefill: bool = False,
        b1_threshold_ms: float = 0.5,
        m2048_threshold_ms: float = 2.0,
        active_kv_bytes: int = 0,
    ) -> dict[str, Any]:
        """When explicitly running in `disk_stream` opt-out posture, promote to RAM ECF4 if
        live profiling proves disk streaming adds >0.5 ms (B=1) or >2.0 ms (M=2048),
        active_KV <= 36 GiB, AND Engram sets 13..19 are genuinely allocated in ResidencyArena."""
        threshold = (
            float(bottleneck_threshold_ms)
            if bottleneck_threshold_ms is not None
            else (float(m2048_threshold_ms) if is_prefill else float(b1_threshold_ms))
        )
        if self._engram_posture == "ram_ecf4":
            return {"promoted": False, "reason": "already_in_ram", "engram_posture": self._engram_posture}
        if observed_engram_ms < threshold:
            return {
                "promoted": False,
                "reason": "below_bottleneck_threshold",
                "observed_engram_ms": observed_engram_ms,
                "threshold_ms": threshold,
                "engram_posture": self._engram_posture,
            }
        if active_kv_bytes > (36 << 30):
            return {
                "promoted": False,
                "reason": "kv_pressure_above_36gib_revert_threshold",
                "active_kv_bytes": active_kv_bytes,
                "engram_posture": self._engram_posture,
            }
        # Fails loudly if Engram sets 14..19 are not actually allocated/resident (DEV-06)
        st = dict(self.runtime.transition_to_full_ram())
        self._engram_posture = "ram_ecf4"
        st["promoted"] = True
        st["engram_posture"] = self._engram_posture
        return st

    def load_arena(
        self,
        arena_path: str | Path,
        *,
        verify_sha256: bool = False,
        wait_engram: bool = False,
    ) -> Any:
        """2-Phase zero-vm_fault MAP_SHARED mmap + newBufferWithBytesNoCopy: loader.

        By default (DEV-11), returns a non-blocking `ArenaLoadHandle` immediately after
        Phase 1 Backbone finishes (zero synchronous CC_SHA256 on Phase 1 TTFT!), allowing
        Phase 2 Engram (+ optional async SHA-256 verification) to overlap in background.
        Pass `wait_engram=True` to join and return the combined dict directly.
        """
        handle = self.runtime.load_arena_two_phase(
            str(arena_path), verify_sha256_async=bool(verify_sha256)
        )
        if wait_engram:
            res = handle.wait_engram_ready()
            if not res["ok"]:
                raise RuntimeError(f"2-phase arena load failed for {arena_path}: {res['error']}")
            return dict(res)
        return handle

    def load_safetensors_shard_nocache(
        self,
        shard_path: str | Path,
        *,
        tensor_filter: Sequence[str] = (),
        max_chunk_bytes: int = 4 << 30,
        target_slab_id: int = -1,
        role: int = 1,
    ) -> Any:
        """Stream an unpacked `.safetensors` shard via 16T F_NOCACHE pread (<= 4 GiB chunks).

        Returns an RAII `LoadedChunkHandle` that owns and retains the resident Metal buffer(s)
        on `q4` (zero use-after-free, counted against <= 32 residency set cap!).
        """
        handle = self.runtime.load_safetensors_nocache(
            str(shard_path),
            list(tensor_filter),
            int(max_chunk_bytes),
            int(target_slab_id),
            int(role),
        )
        with self._handles_lock:
            self._owned_handles.append(handle)
        return handle

    def load_safetensors_checkpoint_two_phase(
        self,
        model_dir: str | Path,
        *,
        max_backbone_shards: int | None = None,
        max_tensors_per_shard: int | None = None,
        promote_engram_to_ram: bool | None = None,
        max_engram_shards: int | None = None,
        max_chunk_bytes: int = 4 << 30,
    ) -> TwoPhaseCheckpointLoadHandle:
        """Option A direct unpacked `.safetensors` 2-phase TTFT loader (zero disk duplication).

        - Phase 1 (sync): loads Backbone shards via 16T F_NOCACHE pread (<= 4 GiB chunks).
        - Phase 2: when `promote_engram_to_ram` is `None`, resolves via `engram_ram_promote_enabled()`
          (RAM ECF4 default per PREFERENCES_LOCKED_v12/v13; explicit opt-out to `disk_stream` via
          `promote_engram_to_ram=False` or `OMLX_V41_ENGRAM_SSD_OFFLOAD=1`). When enabled, streams
          Engram shards asynchronously on a background thread without blocking Backbone TTFT!
        """
        if promote_engram_to_ram is None:
            from .engram import engram_ram_promote_enabled

            promote_engram_to_ram = engram_ram_promote_enabled()
        else:
            promote_engram_to_ram = bool(promote_engram_to_ram)
        plan = plan_safetensors_two_phase(model_dir)
        shards = plan.backbone_shards[:max_backbone_shards] if max_backbone_shards else plan.backbone_shards

        t0 = time.perf_counter()
        p1_handles: list[Any] = []
        p1_bytes = 0
        for shard in shards:
            keys = plan.backbone_tensors[shard]
            if max_tensors_per_shard is not None:
                keys = keys[:max_tensors_per_shard]
            h = self.load_safetensors_shard_nocache(
                plan.model_dir / shard,
                tensor_filter=keys,
                max_chunk_bytes=max_chunk_bytes,
            )
            p1_handles.append(h)
            p1_bytes += int(h.total_bytes_loaded)
        p1_elapsed = time.perf_counter() - t0

        posture = "ram_ecf4_async" if promote_engram_to_ram else "disk_stream"
        p2_future: concurrent.futures.Future[dict[str, Any]] | None = None
        if promote_engram_to_ram and plan.engram_shards:
            engram_shards = (
                plan.engram_shards[:max_engram_shards] if max_engram_shards else plan.engram_shards
            )

            def _load_phase2_engram() -> dict[str, Any]:
                t2 = time.perf_counter()
                handles = []
                total_b = 0
                for eshard in engram_shards:
                    ekeys = plan.engram_tensors[eshard]
                    if max_tensors_per_shard is not None:
                        ekeys = ekeys[:max_tensors_per_shard]
                    eh = self.runtime.load_safetensors_nocache(
                        str(plan.model_dir / eshard),
                        list(ekeys),
                        int(max_chunk_bytes),
                        -1,
                        2,  # kSlabRoleEngramEcf4
                    )
                    with self._handles_lock:
                        self._owned_handles.append(eh)
                    handles.append(eh)
                    total_b += int(eh.total_bytes_loaded)
                return {
                    "handles": handles,
                    "bytes": total_b,
                    "elapsed_s": time.perf_counter() - t2,
                }

            p2_future = self._phase2_executor.submit(_load_phase2_engram)
            self._engram_posture = "ram_ecf4"
        else:
            self._engram_posture = "disk_stream"

        return TwoPhaseCheckpointLoadHandle(
            model_dir=str(plan.model_dir),
            engram_posture=posture,
            phase1_handles=p1_handles,
            phase1_bytes=p1_bytes,
            phase1_elapsed_s=p1_elapsed,
            phase2_future=p2_future,
        )

    def pack_c4_scales_neon_36t(
        self,
        raw_scales: bytes,
        *,
        c4_exp_base: int = 113,
        num_threads: int = 36,
    ) -> dict[str, Any]:
        """Pack raw UE8M0 MoE scales into C4 4-bit inline format via 36T ARM64 NEON."""
        return dict(self._ext.pack_c4_scales_neon_36t(raw_scales, int(c4_exp_base), int(num_threads)))

    def pack_w13_w2_c4_swizzle_neon_36t(
        self,
        w_primary_fp4: bytes,
        w_primary_sc: bytes,
        *,
        w3_fp4: bytes = b"",
        w3_sc: bytes = b"",
        num_experts: int = 1,
        n_rows: int = 64,
        k_dim: int = 128,
        is_w13: bool = False,
        c4_exp_base: int = 113,
        num_threads: int = 36,
    ) -> dict[str, Any]:
        """Pack MoE W13 (fused 32+32 rows) or W2 (64 rows) FP4 + UE8M0 scales into 128B C4 tiles (4,224 B/tile)."""
        return dict(
            self._ext.pack_w13_w2_c4_swizzle_neon_36t(
                w_primary_fp4,
                w_primary_sc,
                w3_fp4,
                w3_sc,
                int(num_experts),
                int(n_rows),
                int(k_dim),
                bool(is_w13),
                int(c4_exp_base),
                int(num_threads),
            )
        )

    def pack_splitzip12_bf16_neon_36t(
        self,
        raw_bf16_bytes: bytes,
        *,
        exp_base: int = 112,
        num_threads: int = 36,
    ) -> dict[str, Any]:
        """Pack raw BF16 head/embed weights into lossless SplitZip-12b via 36T ARM64 NEON."""
        return dict(self._ext.pack_splitzip12_bf16_neon_36t(raw_bf16_bytes, int(exp_base), int(num_threads)))

    def pack_splitzip12_tile_esc_off_neon_36t(
        self,
        raw_bf16_bytes: bytes,
        *,
        rows: int,
        cols: int,
        exp_base: int = 112,
        num_threads: int = 36,
    ) -> dict[str, Any]:
        """Pack 2D [rows, cols] BF16 weights into lossless SplitZip-12b with tile_esc_off[161,601] + row CSR."""
        return dict(
            self._ext.pack_splitzip12_tile_esc_off_neon_36t(
                raw_bf16_bytes,
                int(rows),
                int(cols),
                int(exp_base),
                int(num_threads),
            )
        )

    @staticmethod
    def _call_with_optional_kwargs(
        fn: Any, kwargs: dict[str, Any], optional_keys: Sequence[str]
    ) -> Any:
        try:
            return fn(**kwargs)
        except TypeError as exc:
            msg = str(exc)
            if (
                "unexpected keyword argument" not in msg
                and "incompatible function arguments" not in msg
            ):
                raise
            opt_set = set(optional_keys)
            filtered = {k: v for k, v in kwargs.items() if k not in opt_set}
            if len(filtered) == len(kwargs):
                raise
            return fn(**filtered)

    def _ensure_dispatcher(self) -> Any:
        disp = getattr(self, "dispatcher", None)
        if disp is None:
            disp = self._ext.StepDispatcher(self.runtime)
            self.dispatcher = disp
        return disp

    def dispatch_decode_step(
        self,
        step_id: int,
        *,
        batch_size_b: int = 1,
        num_dynamic_ops: int = 1,
        lm_head_mode: int | None = None,
        engram_mode: int | None = None,
        input_ids_gpu_ptr: int = 0,
        logits_out_gpu_ptr: int = 0,
        image_mask_gpu_ptr: int = 0,
        rope_pos_gpu_ptr: int = 0,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Submit a single-MTL4CommandBuffer decode step via StepDispatcher."""
        if lm_head_mode is None:
            lm_head_mode = 0 if batch_size_b <= 16 else 1
        if engram_mode is None:
            engram_mode = 2 if self._engram_posture == "disk_stream" else 0
        res = self._ensure_dispatcher().submit_step(
            step_id=int(step_id),
            batch_size_b=int(batch_size_b),
            total_tokens_m=int(batch_size_b),
            is_prefill=False,
            lm_head_mode=int(lm_head_mode),
            engram_mode=int(engram_mode),
            last_token_only=False,
            num_dynamic_ops=int(num_dynamic_ops),
            input_ids_gpu_ptr=int(input_ids_gpu_ptr),
            logits_out_gpu_ptr=int(logits_out_gpu_ptr),
            image_mask_gpu_ptr=int(image_mask_gpu_ptr),
            rope_pos_gpu_ptr=int(rope_pos_gpu_ptr),
            wait_for_completion=bool(wait),
            collect_gpu_timing=bool(wait),
        )
        if not res["ok"]:
            raise RuntimeError(f"Decode step {step_id} failed: {res['error']}")
        out = dict(res)
        if wait:
            out["q4_fault_state"] = self.q4_fault_state()
            if out["q4_fault_state"] == 2:
                raise RuntimeError(f"Decode step {step_id}: q4 quarantined in kTimeoutFatal")
        return out

    def dispatch_prefill_step(
        self,
        step_id: int,
        *,
        batch_size_b: int = 1,
        total_tokens_m: int = 4096,
        num_dynamic_ops: int = 1,
        last_token_only: bool = True,
        skip_lm_head: bool = False,
        engram_mode: int | None = None,
        input_ids_gpu_ptr: int = 0,
        logits_out_gpu_ptr: int = 0,
        image_mask_gpu_ptr: int = 0,
        rope_pos_gpu_ptr: int = 0,
        capture: bool = False,
        return_hidden: bool = False,
        verify_states: Any = None,
        drafter: Any = None,
        echo: bool = False,
        prompt_logprobs: Any = None,
        padded: bool = False,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Submit a single-MTL4CommandBuffer prefill chunk via StepDispatcher with safe last_token_only guard."""
        if engram_mode is None:
            engram_mode = 2 if self._engram_posture == "disk_stream" else 0
        safe_lto = is_safe_last_token_only(
            last_token_only=last_token_only,
            capture=capture,
            return_hidden=return_hidden,
            verify_states=verify_states,
            drafter=drafter,
            echo=echo,
            prompt_logprobs=prompt_logprobs,
            padded=padded,
        )
        lm_head_mode = 2 if skip_lm_head else (0 if batch_size_b <= 16 else 1)
        res = self._ensure_dispatcher().submit_step(
            step_id=int(step_id),
            batch_size_b=int(batch_size_b),
            total_tokens_m=int(total_tokens_m),
            is_prefill=True,
            lm_head_mode=int(lm_head_mode),
            engram_mode=int(engram_mode),
            last_token_only=safe_lto,
            num_dynamic_ops=int(num_dynamic_ops),
            input_ids_gpu_ptr=int(input_ids_gpu_ptr),
            logits_out_gpu_ptr=int(logits_out_gpu_ptr),
            image_mask_gpu_ptr=int(image_mask_gpu_ptr),
            rope_pos_gpu_ptr=int(rope_pos_gpu_ptr),
            wait_for_completion=bool(wait),
            collect_gpu_timing=bool(wait),
        )
        if not res["ok"]:
            raise RuntimeError(f"Prefill step {step_id} failed: {res['error']}")
        out = dict(res)
        out["effective_last_token_only"] = safe_lto
        if wait:
            out["q4_fault_state"] = self.q4_fault_state()
            if out["q4_fault_state"] == 2:
                raise RuntimeError(f"Prefill step {step_id}: q4 quarantined in kTimeoutFatal")
        return out

    def residency_stats(self) -> dict[str, Any]:
        return dict(self.runtime.residency_stats())

    def drain_commit_feedback(self, max_samples: int = 64) -> list[dict[str, Any]]:
        """UP4-P2: Drain atomic FeedbackRing<1024> commit feedback samples from q4."""
        rt = getattr(self, "runtime", None)
        if self._closed or rt is None or not hasattr(rt, "drain_commit_feedback"):
            return []
        return [dict(s) for s in rt.drain_commit_feedback(int(max_samples))]

    def feedback_stats(self) -> dict[str, Any]:
        """UP4-P2: Snapshot FeedbackRing<1024> counters & sticky Q4FaultState."""
        rt = getattr(self, "runtime", None)
        if self._closed or rt is None or not hasattr(rt, "feedback_stats"):
            return {}
        return dict(rt.feedback_stats())

    def q4_fault_state(self) -> int:
        """UP4-P2: Query sticky Q4FaultState (0=kHealthy, 1=kTimeoutPending, 2=kTimeoutFatal)."""
        rt = getattr(self, "runtime", None)
        if self._closed or rt is None or not hasattr(rt, "q4_fault_state"):
            return 0
        return int(rt.q4_fault_state())

    def resident_bytes(self) -> int:
        """Total native Metal 4.1 wired residency bytes for ProcessMemoryEnforcer accounting."""
        stats = self.runtime.residency_stats()
        return int(stats.get("total_allocated_bytes", 0))

    def is_heartbeat_running(self) -> bool:
        """True when native ResidencyArena C++ 1.0 s heartbeat is active (UP4-P4)."""
        rt = getattr(self, "runtime", None)
        if rt is None:
            return False
        fn = getattr(rt, "is_heartbeat_running", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        arena = getattr(rt, "arena", None)
        if callable(arena):
            try:
                a_obj = arena()
                a_fn = getattr(a_obj, "is_heartbeat_running", None)
                if callable(a_fn):
                    return bool(a_fn())
            except Exception:
                return False
        return False

    def keep_warm_q4(self) -> bool:
        """Ping native Metal 4.1 command queue `q4` so macOS keeps all 24 MTLResidencySets wired."""
        ig = self._integrated
        if self._closed or ig is None or not ig.is_ready():
            return False
        fn = getattr(ig, "keep_warm_q4", None)
        if not callable(fn):
            return False
        return bool(fn())

    def project_lm_head(self, hidden_bf16: Any) -> Any:
        """Project arbitrary [..., 5120] BF16 hidden states through native SplitZip-12b LM head -> [..., vocab] float32."""
        import mlx.core as mx
        import numpy as np

        if not self.has_loaded_weights:
            raise RuntimeError(
                "DeepSeekV41Metal41Engine.project_lm_head() called before loading weights"
            )
        if isinstance(hidden_bf16, mx.array):
            orig_shape = tuple(int(d) for d in hidden_bf16.shape)
            if hidden_bf16.dtype == mx.uint16:
                mx.eval(hidden_bf16)
                h_u16 = np.ascontiguousarray(np.asarray(hidden_bf16), dtype=np.uint16)
            else:
                h_bf = mx.contiguous(hidden_bf16.astype(mx.bfloat16))
                mx.eval(h_bf)
                h_u16 = np.ascontiguousarray(np.asarray(h_bf.view(mx.uint16), dtype=np.uint16))
        else:
            h_np = np.asarray(hidden_bf16)
            orig_shape = tuple(int(d) for d in h_np.shape)
            if h_np.dtype == np.uint16:
                h_u16 = np.ascontiguousarray(h_np, dtype=np.uint16)
            else:
                h_bf = mx.contiguous(mx.array(h_np).astype(mx.bfloat16))
                mx.eval(h_bf)
                h_u16 = np.ascontiguousarray(np.asarray(h_bf.view(mx.uint16), dtype=np.uint16))

        if len(orig_shape) < 2 or orig_shape[-1] != 5120:
            raise ValueError(
                f"project_lm_head expects shape (..., 5120) with ndim >= 2, got {orig_shape}"
            )
        leading = orig_shape[:-1]
        n_rows = 1
        for d in leading:
            n_rows *= d
        if n_rows == 0:
            tinfo = (
                dict(self._integrated.topology_info())
                if hasattr(self._integrated, "topology_info")
                else {}
            )
            vocab = int(tinfo.get("vocab_size", 129280))
            return mx.zeros((*leading, vocab), dtype=mx.float32)

        h_2d = np.ascontiguousarray(h_u16.reshape(n_rows, 5120), dtype=np.uint16)
        res = dict(self._integrated.project_lm_head(h_2d))
        if not res.get("ok", False):
            raise RuntimeError(
                f"Native Metal 4.1 project_lm_head failed: {res.get('error')}"
            )
        if "logits_array" in res:
            arr = np.asarray(res["logits_array"], dtype=np.float32)
        elif "output_array" in res:
            arr = np.asarray(res["output_array"], dtype=np.float32)
        else:
            raise RuntimeError("Native Metal 4.1 project_lm_head returned no logits_array")
        vocab = int(arr.shape[-1])
        return mx.array(arr.reshape(*leading, vocab), dtype=mx.float32)

    def init_integrated_40l_engine(
        self,
        *,
        n_kv_pages_cap: int = 1024,
        opt_in_kv_codec: str | None = None,
        opt_in_kv_rot_mode: str | None = None,
        opt_in_idx_turbo2: bool | None = None,
    ) -> dict[str, Any]:
        """Initialize the unified 8-Pillar native Metal 4.1 40-layer forward engine onto P1's shared q4/compiler.

        Track B TB-2 options (`opt_in_kv_codec`, `opt_in_kv_rot_mode`, `opt_in_idx_turbo2`) are
        strictly OFF by default so Track A suffers 0.000000% drift.
        """
        tb2_cfg = resolve_turbo_kv_codec_config(
            opt_in_kv_codec=opt_in_kv_codec,
            opt_in_kv_rot_mode=opt_in_kv_rot_mode,
            opt_in_idx_turbo2=opt_in_idx_turbo2,
        )
        if self._integrated is None:
            self._integrated = self._ext.IntegratedForwardEngine(self.runtime, str(_NATIVE_ROOT))
        if not self._integrated.is_ready():
            self._tb2_codec_cfg = tb2_cfg
            summary = dict(
                self._integrated.initialize(
                    int(n_kv_pages_cap),
                    int(tb2_cfg.kv_codec_enum),
                    int(tb2_cfg.idx_codec_enum),
                    int(tb2_cfg.kv_rot_mode_enum),
                )
            )
            if not summary.get("ok", False):
                raise RuntimeError(f"IntegratedForwardEngine init failed: {summary.get('error')}")
            if self._engram_posture == "disk_stream":
                self._integrated.set_engram_mode_hybrid_ssd()
            if getattr(self, "_opt_in_moe_k5_unnorm", False):
                if not hasattr(self._integrated, "configure_opt_in_moe_k5"):
                    raise RuntimeError(
                        "Native _v41_metal41_ext IntegratedForwardEngine lacks "
                        "configure_opt_in_moe_k5; rebuild extension for TB-1"
                    )
                self._integrated.configure_opt_in_moe_k5(
                    True, bool(self._opt_in_moe_k5_specdec)
                )
            return summary
        if any(v is not None for v in (opt_in_kv_codec, opt_in_kv_rot_mode, opt_in_idx_turbo2)):
            cur = self._tb2_codec_cfg
            if cur is None:
                cur = resolve_turbo_kv_codec_config(
                    opt_in_kv_codec="none",
                    opt_in_kv_rot_mode="b1_split_softmax",
                    opt_in_idx_turbo2=False,
                )
            if (
                (opt_in_kv_codec is not None and tb2_cfg.opt_in_kv_codec != cur.opt_in_kv_codec)
                or (opt_in_kv_rot_mode is not None and tb2_cfg.opt_in_kv_rot_mode != cur.opt_in_kv_rot_mode)
                or (opt_in_idx_turbo2 is not None and tb2_cfg.opt_in_idx_turbo2 != cur.opt_in_idx_turbo2)
            ):
                raise ValueError(
                    "Cannot change TB-2 opt-in codec config on an already-initialized "
                    f"IntegratedForwardEngine (active={cur.opt_in_kv_codec}/{cur.opt_in_kv_rot_mode}/"
                    f"idx_turbo2={cur.opt_in_idx_turbo2}, requested={tb2_cfg.opt_in_kv_codec}/"
                    f"{tb2_cfg.opt_in_kv_rot_mode}/idx_turbo2={tb2_cfg.opt_in_idx_turbo2})"
                )
        return dict(self._integrated.init_summary())

    def verify_all_8_pillars_single_cb(self, *, n_kv_pages_cap: int = 1024) -> dict[str, Any]:
        """Execute ALL 8 Pillars in ONE single MTL4CommandBuffer with real FP64 CPU numerical parity checks."""
        if self._integrated is None or not self._integrated.is_ready():
            self.init_integrated_40l_engine(n_kv_pages_cap=n_kv_pages_cap)
        return dict(self._integrated.verify_all_8_pillars_single_cb())

    def verify_hybrid_engram_callback_wiring(
        self, *, synthetic_slab_bytes: int = 65536, n_kv_pages_cap: int = 1024
    ) -> dict[str, Any]:
        """Verify P7 HybridEngramController callbacks wired into P1 ResidencyArena Un-map-Before-Grow."""
        if self._integrated is None or not self._integrated.is_ready():
            self.init_integrated_40l_engine(n_kv_pages_cap=n_kv_pages_cap)
        return dict(self._integrated.verify_hybrid_engram_callback_wiring(int(synthetic_slab_bytes)))

    def open_disk_engram_table(
        self,
        table_idx: int,
        safetensors_path: str | Path,
        weight_key: str,
        scale_key: str,
    ) -> bool:
        """Open a `.safetensors` Engram table with native C++ pread + F_NOCACHE (table_idx 0=L1, 1=L14)."""
        if self._integrated is None:
            self._integrated = self._ext.IntegratedForwardEngine(self.runtime, str(_NATIVE_ROOT))
        return bool(
            self._integrated.open_disk_engram_table(
                int(table_idx), str(safetensors_path), str(weight_key), str(scale_key)
            )
        )

    def gather_disk_engram_rows_bf16(
        self, table_idx: int, row_ids: Sequence[int]
    ) -> dict[str, Any]:
        """Gather exact BF16 rows via native C++ pread + F_NOCACHE (0-bit-diff vs DiskEngramEmbedding)."""
        if self._integrated is None:
            raise RuntimeError("Call open_disk_engram_table() before gather_disk_engram_rows_bf16()")
        return dict(
            self._integrated.gather_disk_engram_rows_bf16(
                int(table_idx), [int(r) for r in row_ids]
            )
        )

    def evaluate_engram_policy(
        self,
        *,
        disk_engram_ms: float,
        bottleneck_threshold_ms: float,
        active_kv_gib: float,
        allow_promote: bool = False,
    ) -> int:
        """Evaluate bottleneck-gated RAM promotion / KV overflow Un-map-Before-Grow on wired controller.

        Default `allow_promote=False` (O3B-P0 / DEV-03): never triggers synchronous mid-request
        `+158 GiB` ECF4 RAM promotion (only downward `ram_ecf4 -> disk_stream` KV-pressure
        eviction remains active).
        """
        if not allow_promote and self._engram_posture == "disk_stream":
            return 2
        if self._integrated is not None and self._integrated.is_ready():
            mode = int(
                self._integrated.evaluate_engram_policy(
                    float(disk_engram_ms),
                    float(bottleneck_threshold_ms),
                    float(active_kv_gib),
                    bool(allow_promote),
                )
            )
            self._engram_posture = "disk_stream" if mode == 2 else "ram_ecf4"
            return mode
        res = self.runtime.evaluate_kv_pressure(int(active_kv_gib * (1 << 30)))
        mode = int(res.get("engram_mode", 2))
        self._engram_posture = "disk_stream" if mode == 2 else "ram_ecf4"
        return mode

    def residency_summary(self) -> dict[str, Any]:
        """Return full native residency summary (ECF4 slabs, Set 12 DSpark bytes, Design B KV sets, COW stats)."""
        if self._integrated is not None and self._integrated.is_ready():
            return dict(self._integrated.residency_summary())
        return {
            "arena_stats": self.residency_stats(),
            "recommended_max_working_set_bytes": int(self.runtime.recommended_max_working_set_bytes()),
            "current_allocated_bytes": int(self.runtime.current_allocated_bytes()),
            "active_kv_slabs": 0,
            "max_kv_slabs": _DESIGN_B_MAX_KV_SLABS,
            "n_kv_pages_cap": 0,
        }

    def heartbeat_stats(self) -> dict[str, Any]:
        """Return native C++ 1.0 s `[rs requestResidency]` heartbeat telemetry (`mlx#5138`)."""
        if self._integrated is not None and self._integrated.is_ready():
            return dict(self._integrated.heartbeat_stats())
        st = self.residency_stats()
        return {
            "running": bool(st.get("heartbeat_running", False)),
            "refresh_count": int(st.get("heartbeat_refresh_count", 0)),
            "skipped_busy_sets": int(st.get("heartbeat_skipped_busy_sets", 0)),
            "skipped_pressure_count": int(st.get("heartbeat_skipped_pressure_count", 0)),
            "last_duration_us": float(st.get("last_heartbeat_duration_us", 0.0)),
            "memory_pressure_critical": False,
            "recommended_max_working_set_bytes": int(st.get("recommended_max_working_set_bytes", 0)),
        }

    def reservation_fcfs_stats(self) -> dict[str, Any]:
        """Return native ReservationFCFS admission & KV slab telemetry."""
        if self._integrated is not None and self._integrated.is_ready():
            return dict(self._integrated.reservation_fcfs_stats())
        return {
            "admission_page_limit": 0,
            "free_kv_pages": 0,
            "available_admission_pages": 0,
            "reserved_pages": 0,
            "queued_reservations": 0,
            "active_kv_slabs": 0,
            "max_kv_slabs": _DESIGN_B_MAX_KV_SLABS,
            "preemptions_performed": 0,
        }

    def dspark_has_native_mtp(self) -> bool:
        """True once 1214-native q4 DSpark MTP is loaded co-resident in Set 12."""
        return bool(self._integrated is not None and self._integrated.dspark_has_native_mtp())

    def reservation_fcfs_enqueue(
        self, req_id: int, prompt_pages: int, *, decode_lease_pages: int = 40
    ) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.reservation_fcfs_enqueue(
                int(req_id), int(prompt_pages), int(decode_lease_pages)
            )
        )

    def reservation_fcfs_try_admit(self, *, allow_easy_backfill: bool = True) -> dict[str, Any]:
        if self._integrated is None or not self._integrated.is_ready():
            return {"admitted": False, "req_id": 0}
        return dict(self._integrated.reservation_fcfs_try_admit(bool(allow_easy_backfill)))

    def reservation_fcfs_consume(self, req_id: int, pages_allocated: int) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.reservation_fcfs_consume(int(req_id), int(pages_allocated)))

    def reservation_fcfs_release(self, req_id: int) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.reservation_fcfs_release(int(req_id)))

    def reservation_fcfs_reserve_decode_lease(
        self, req_id: int, *, lease_pages: int = 40
    ) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.reservation_fcfs_reserve_decode_lease(int(req_id), int(lease_pages))
        )

    def _clear_stoch_cache_sig(self, slot_id: int | Sequence[int] | None = None) -> None:
        """Clear per-slot (or all) Python stochastic draft cache signatures (paired w/ C++ dspark_prev_draft_by_slot)."""
        sigs = getattr(self, "_v41_stoch_cache_sigs", None)
        if slot_id is None:
            if sigs is not None:
                sigs.clear()
            setattr(self, "_v41_stoch_cache_sig", None)
            return
        sids = [int(slot_id)] if hasattr(slot_id, "__index__") else [int(x) for x in slot_id]
        cur_sig = getattr(self, "_v41_stoch_cache_sig", None)
        for sid in sids:
            if sigs is not None:
                sigs.pop(sid, None)
            if cur_sig is not None:
                if not (isinstance(cur_sig, tuple) and cur_sig and isinstance(cur_sig[0], (tuple, list))):
                    setattr(self, "_v41_stoch_cache_sig", None)
                    cur_sig = None
                elif sid in cur_sig[0]:
                    setattr(self, "_v41_stoch_cache_sig", None)
                    cur_sig = None

    def _set_stoch_cache_sig(self, slots: Sequence[int], sig: tuple[Any, ...]) -> None:
        """Stamp per-slot Python stochastic draft cache signature paired with C++ row & cycle."""
        sigs = getattr(self, "_v41_stoch_cache_sigs", None)
        if sigs is None:
            sigs = {}
            self._v41_stoch_cache_sigs = sigs
        sigs.clear()
        for row_idx, s in enumerate(slots):
            sigs[int(s)] = (row_idx, sig)
        self._v41_stoch_cache_sig = sig

    def _match_stoch_cache_sig(self, slots: Sequence[int], want_sig: tuple[Any, ...]) -> bool:
        """Verify EVERY slot matches both signature and batch row index (allowing downward K <= prev_K!)."""
        sigs = getattr(self, "_v41_stoch_cache_sigs", None)
        if not slots or not sigs:
            return False
        for row_idx, s in enumerate(slots):
            entry = sigs.get(int(s))
            if entry is None:
                return False
            stored_row, stored_sig = entry
            if stored_row != row_idx:
                return False
            if stored_sig == want_sig:
                continue
            if (
                isinstance(stored_sig, tuple)
                and isinstance(want_sig, tuple)
                and len(stored_sig) == 8
                and len(want_sig) == 8
                and stored_sig[:6] == want_sig[:6]
                and int(want_sig[6]) <= int(stored_sig[6])
                and bool(stored_sig[7]) is True
                and bool(want_sig[7]) is True
            ):
                continue
            return False
        return True

    def preempt_slot_to_host(self, slot_id: int) -> dict[str, Any]:
        """Swap one KV slot out to host RAM to free GPU KV pages for active decode (O3B-P6)."""
        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is None or not self._integrated.is_ready():
            return {"ok": False, "snapshot_id": 0, "pages_freed": 0, "error": "engine not ready"}
        res = dict(self._integrated.preempt_slot_to_host(int(slot_id)))
        if res.get("ok"):
            self._bump_slot_bind_epoch(int(slot_id))
            self._mark_slot_mutated(int(slot_id))
        return res

    def restore_preempted_slot(self, dst_slot: int, snapshot_id: int) -> dict[str, Any]:
        """Restore a host-preempted slot back into `dst_slot` bit-identically (O3B-P6)."""
        self._invalidate_stoch_cache_slot(int(dst_slot))
        if self._integrated is None or not self._integrated.is_ready():
            return {"ok": False, "error": "engine not ready"}
        res = dict(self._integrated.restore_preempted_slot(int(dst_slot), int(snapshot_id)))
        if res.get("ok"):
            self._bump_slot_bind_epoch(int(dst_slot))
            self._mark_slot_mutated(int(dst_slot))
        return res

    # UP7-P5 (FIXABLE-01 / FIXABLE-08): PRE_STAGING, QuarantineRing & ShadowSlotFsm bridge.
    def set_avail_clean_gib(self, avail_clean_gib: float) -> None:
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.set_avail_clean_gib(float(avail_clean_gib))

    def detach_slot_to_frozen(
        self,
        slot_id: int,
        current_cb_seq: int,
        *,
        wants_async_persist: bool = True,
        needs_delta_rollback: bool = False,
    ) -> int:
        if self._integrated is None or not self._integrated.is_ready():
            return 0
        return int(
            self._integrated.detach_slot_to_frozen(
                int(slot_id),
                int(current_cb_seq),
                bool(wants_async_persist),
                bool(needs_delta_rollback),
            )
        )

    def attach_case_c_reader(
        self, slot_id: int, alloc_ev_seq: int, cur_step: int
    ) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.attach_case_c_reader(
                int(slot_id), int(alloc_ev_seq), int(cur_step)
            )
        )

    def detach_case_c_reader(self, slot_id: int) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.detach_case_c_reader(int(slot_id)))

    def release_frozen_slot(self, slot_id: int, cur_cb_seq: int) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.release_frozen_slot(int(slot_id), int(cur_cb_seq))
        )

    def begin_pre_staging(self, target_pages: list[int]) -> int:
        """Reserve a shadow slot in PRE_STAGING and pin target pages with io_pread_pin."""
        if self._integrated is None or not self._integrated.is_ready():
            return -1
        return int(self._integrated.begin_pre_staging([int(p) for p in target_pages]))

    def mark_ready_to_admit(self, slot_id: int) -> bool:
        """Transition PRE_STAGING -> READY_TO_ADMIT after host-wait + pread + CRC32CX."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.mark_ready_to_admit(int(slot_id)))

    def promote_ready_to_active(self, slot_id: int) -> bool:
        """Promote READY_TO_ADMIT -> ACTIVE on the next uncommitted CB boundary."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        ok = bool(self._integrated.promote_ready_to_active(int(slot_id)))
        if ok:
            self._mark_slot_mutated(int(slot_id))
        return ok

    def abort_pre_staging(self, slot_id: int) -> bool:
        """Fail closed from PRE_STAGING back to FREE, releasing io_pread_pin."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.abort_pre_staging(int(slot_id)))

    def writers_must_yield(self) -> bool:
        """Read-Before-Write NVMe gate: True while any demand pread pin is active."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.writers_must_yield())

    def set_ksched1_enabled(self, enabled: bool) -> None:
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.set_ksched1_enabled(bool(enabled))

    def set_ksched1_t_gt0_enabled(self, enabled: bool) -> None:
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.set_ksched1_t_gt0_enabled(bool(enabled))

    def add_stop_table_global_eos(self, token_id: int) -> None:
        """Register a global EOS token ID in the HybridGpuStopTable (24,672 B)."""
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.add_stop_table_global_eos(int(token_id))

    def set_stop_table_slot_stops(
        self,
        slot_id: int,
        stop_tokens: list[int],
        remaining_max_tokens: int = -1,
    ) -> bool:
        """Configure per-slot sorted stop tokens & max_tokens budget on GPU."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.set_stop_table_slot_stops(
                int(slot_id),
                [int(t) for t in stop_tokens],
                int(remaining_max_tokens),
            )
        )

    def submit_persist_snapshot(
        self,
        slot_id: int,
        cb_seq: int = 0,
        *,
        release_after: bool = False,
    ) -> bool:
        """Submit a pure-POSIX async snapshot fence/persist task (zero mx.*)."""
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(
            self._integrated.submit_persist_snapshot(
                int(slot_id), int(cb_seq), bool(release_after)
            )
        )

    def persist_pool_completed_tasks(self) -> int:
        """Return count of completed tasks on PosixUmaPersistPool."""
        if self._integrated is None or not self._integrated.is_ready():
            return 0
        return int(self._integrated.persist_pool_completed_tasks())

    def vm_watchdog_min_free_ram_gib(self, active_kv_slabs: int | None = None) -> float:
        """Option A vm_watchdog free-RAM floor (32 GiB for <= 2 slabs; 14 GiB for 1M burst slabs 4..5)."""
        if active_kv_slabs is None:
            rs = self.residency_summary()
            active_kv_slabs = int(rs.get("active_kv_slabs", 1) or 1)
        return vm_watchdog_min_free_ram_gib(int(active_kv_slabs))

    def grow_kv_slab_if_needed(
        self,
        *,
        headroom_threshold_pages: int = 4096,
        force: bool = False,
        available_free_ram_gib: float | None = None,
    ) -> dict[str, Any]:
        """Lazily grow Design B POT KV slabs (131072..655360 pages) when approaching cap,
        strictly honoring Option A `vm_watchdog` (`32 GiB` <=2 slabs, `14 GiB` slabs 4..5)
        and live `recommended_max_working_set_bytes` (`486.40 GiB`) headroom so lossless token
        decode is ALWAYS prioritized over over-committing 32x1M RAM!"""
        if self._integrated is None or not self._integrated.is_ready():
            return {"ok": False, "grew": False, "error": "engine not ready"}

        # S1-M9: Fast-path short-circuit when max slabs reached or cached free pages far exceed threshold
        cached = getattr(self, "_kv_slab_cache", None)
        if not force and cached is not None:
            if len(cached) == 5:
                c_active, c_max, c_free, c_ticks, c_has_spare = cached
            else:
                c_active, c_max, c_free, c_ticks = cached
                c_has_spare = 0
            if (c_active + c_has_spare) >= min(c_max, _DESIGN_B_MAX_KV_SLABS):
                return {
                    "ok": True,
                    "grew": False,
                    "active_kv_slabs": c_active,
                    "n_kv_pages_cap": c_active * _DESIGN_B_KV_SLAB_PAGES,
                    "blocked_by_vm_watchdog": False,
                    "min_free_ram_gib": vm_watchdog_min_free_ram_gib(c_active, c_has_spare),
                }
            if c_free > int(headroom_threshold_pages) * 4 and c_ticks < 32:
                self._kv_slab_cache = (c_active, c_max, c_free, c_ticks + 1, c_has_spare)
                return {
                    "ok": True,
                    "grew": False,
                    "active_kv_slabs": c_active,
                    "n_kv_pages_cap": c_active * _DESIGN_B_KV_SLAB_PAGES,
                    "blocked_by_vm_watchdog": False,
                    "min_free_ram_gib": vm_watchdog_min_free_ram_gib(c_active, c_has_spare),
                }

        fstats = self.reservation_fcfs_stats()
        rs = self.residency_summary()
        active_slabs = int(rs.get("active_kv_slabs", fstats.get("active_kv_slabs", 1)) or 1)
        max_slabs = int(rs.get("max_kv_slabs", fstats.get("max_kv_slabs", _DESIGN_B_MAX_KV_SLABS)) or _DESIGN_B_MAX_KV_SLABS)
        cur_cap = int(rs.get("n_kv_pages_cap", 0))
        free_pages = int(fstats.get("free_kv_pages", 0))
        has_spare = 1 if bool(rs.get("has_spare_slab", False)) else 0
        self._kv_slab_cache = (active_slabs, max_slabs, free_pages, 0, has_spare)

        tb2_cfg = getattr(self, "_tb2_codec_cfg", None)
        max_pages_cap = (
            int(tb2_cfg.max_ref_pages)
            if tb2_cfg is not None and tb2_cfg.opt_in_kv_codec != "none"
            else _DESIGN_B_MAX_KV_PAGES_CAP
        )
        max_slabs_cap = (
            max_slabs
            if (tb2_cfg is not None and tb2_cfg.opt_in_kv_codec != "none")
            else min(max_slabs, _DESIGN_B_MAX_KV_SLABS)
        )
        # Hard UP4-P6 cap: active_kv_slabs + has_spare_slab <= max_slabs_cap
        if (active_slabs + has_spare) >= max_slabs_cap or cur_cap >= max_pages_cap:
            return {
                "ok": True,
                "grew": False,
                "active_kv_slabs": active_slabs,
                "n_kv_pages_cap": cur_cap,
                "blocked_by_vm_watchdog": False,
                "min_free_ram_gib": vm_watchdog_min_free_ram_gib(active_slabs, has_spare),
            }
        if not force and free_pages > int(headroom_threshold_pages):
            return {
                "ok": True,
                "grew": False,
                "active_kv_slabs": active_slabs,
                "n_kv_pages_cap": cur_cap,
                "blocked_by_vm_watchdog": False,
                "min_free_ram_gib": vm_watchdog_min_free_ram_gib(active_slabs, has_spare),
            }

        next_slabs = active_slabs + 1
        min_free_gib = vm_watchdog_min_free_ram_gib(active_slabs, has_spare_slab=1)
        ws_bytes = int(rs.get("recommended_max_working_set_bytes", 0))
        alloc_bytes = int(rs.get("current_allocated_bytes", 0))
        slab_est_bytes = _kv_slab_est_bytes_for_cfg(tb2_cfg)
        slab_est_gib = slab_est_bytes / float(1 << 30)
        if ws_bytes > 0 and (alloc_bytes + slab_est_bytes) > ws_bytes:
            logger.warning(
                "Design B KV grow deferred (slab %d->%d): projected wired %.2f GiB > working_set %.2f GiB; queuing via ReservationFCFS",
                active_slabs,
                next_slabs,
                (alloc_bytes + slab_est_bytes) / float(1 << 30),
                ws_bytes / float(1 << 30),
            )
            return {
                "ok": True,
                "grew": False,
                "active_kv_slabs": active_slabs,
                "n_kv_pages_cap": cur_cap,
                "blocked_by_vm_watchdog": True,
                "reason": "working_set_headroom",
                "min_free_ram_gib": min_free_gib,
            }

        free_gib = (
            float(available_free_ram_gib)
            if available_free_ram_gib is not None
            else query_system_free_ram_gib()
        )
        # S1-C2: Fail CLOSED if system RAM probing returns None (never silently bypass Option A vm_watchdog!)
        if free_gib is None:
            logger.warning(
                "Design B KV grow blocked (slab %d->%d): system free-RAM probe unavailable; failing closed per Option A vm_watchdog",
                active_slabs,
                next_slabs,
            )
            return {
                "ok": True,
                "grew": False,
                "active_kv_slabs": active_slabs,
                "n_kv_pages_cap": cur_cap,
                "blocked_by_vm_watchdog": True,
                "reason": "vm_probe_failed",
                "min_free_ram_gib": min_free_gib,
            }
        projected_free_gib = free_gib - slab_est_gib
        if projected_free_gib < min_free_gib:
            # NP-9 vm_watchdog hook: attempt O(1) SAM+SA epoch eviction using projected_free_gib
            if self._spec_scheduler is not None and hasattr(self._spec_scheduler, "evict_sam_on_vm_pressure"):
                self._spec_scheduler.evict_sam_on_vm_pressure(projected_free_gib, min_free_gib)
            logger.warning(
                "Design B KV grow deferred by Option A vm_watchdog (slab %d->%d): "
                "free_ram=%.2f GiB, projected=%.2f GiB < floor=%.1f GiB; prioritizing token decode",
                active_slabs,
                next_slabs,
                free_gib,
                projected_free_gib,
                min_free_gib,
            )
            return {
                "ok": True,
                "grew": False,
                "active_kv_slabs": active_slabs,
                "n_kv_pages_cap": cur_cap,
                "blocked_by_vm_watchdog": True,
                "reason": "vm_watchdog_floor",
                "free_ram_gib": free_gib,
                "min_free_ram_gib": min_free_gib,
            }

        # NP-9 proactive O(1) SAM eviction whenever projected avail_clean < floor + 2.0 GiB
        if self._spec_scheduler is not None and hasattr(self._spec_scheduler, "evict_sam_on_vm_pressure"):
            self._spec_scheduler.evict_sam_on_vm_pressure(projected_free_gib, min_free_gib)

        res = dict(self._integrated.grow_kv_slab_if_needed())
        new_slabs = int(res.get("active_kv_slabs", active_slabs) or active_slabs)
        new_cap = int(res.get("n_kv_pages_cap", cur_cap) or cur_cap)
        grew = bool(res.get("grew", False))
        # A-M1: Only add _DESIGN_B_KV_SLAB_PAGES to cached free_pages when slab actually grew!
        cached_free = max(0, free_pages + (_DESIGN_B_KV_SLAB_PAGES if grew else 0))
        new_has_spare = 0 if grew else has_spare
        self._kv_slab_cache = (new_slabs, max_slabs, cached_free, 0, new_has_spare)
        # S1-M9 + NP-9: Sync SpecBatchScheduler ReservationFCFSQueue page cap AND adaptive SAM LRU cap!
        if grew and self._spec_scheduler is not None:
            self._spec_scheduler.admission.total_kv_pages = max(
                int(self._spec_scheduler.admission.total_kv_pages), new_cap
            )
            if hasattr(self._spec_scheduler, "set_active_kv_slabs"):
                self._spec_scheduler.set_active_kv_slabs(new_slabs)
        res["blocked_by_vm_watchdog"] = False
        res["min_free_ram_gib"] = vm_watchdog_min_free_ram_gib(new_slabs, new_has_spare)
        return res

    def load_dspark_mtp_from_safetensors(
        self,
        model_dir: str | Path,
        *,
        draft_head_mode: int = 0,
        co_resident_set12: bool = True,
    ) -> dict[str, Any]:
        """Load 1214-native q4 DSpark MTP co-resident into Set 12 (0 extra residency sets).

        Gracefully returns `loaded=False` (keeping R=1 base serving intact) if the checkpoint
        contains no `language_model.mtp.*` tensors.
        """
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("Call initialize() / load_checkpoint_option_a() before load_dspark_mtp_from_safetensors()")
        res = dict(
            self._integrated.load_dspark_mtp_from_safetensors(
                str(model_dir), int(draft_head_mode), bool(co_resident_set12)
            )
        )
        if not res.get("ok", False) or not res.get("loaded", False):
            err_msg = str(res.get("error", ""))
            if "No language_model.mtp.*" in err_msg or "Missing model.safetensors.index.json" in err_msg:
                logger.info(
                    "Checkpoint %s has no 1214-native DSpark MTP tensors (%s); keeping R=1 base mode",
                    model_dir,
                    err_msg,
                )
                return res
            logger.warning(
                "Native q4 DSpark MTP load did not activate for %s (%s); keeping R=1 base mode",
                model_dir,
                err_msg,
            )
            return res
        self._dspark_load_result = res
        logger.info(
            "Loaded 1214-native q4 DSpark MTP into Set %d (%.2f GiB, Set12=%.2f GiB, escapes=%d, woa_exact=%d, markov=%.1f MiB, %.1f ms)",
            int(res.get("set_id", 12)),
            int(res.get("bytes", 0)) / float(1 << 30),
            int(res.get("set12_projected_bytes", 0)) / float(1 << 30),
            int(res.get("escapes", 0)),
            int(res.get("woa_exact_layers", 0)),
            int(res.get("markov_head_bytes", 0)) / float(1 << 20),
            float(res.get("elapsed_ms", 0.0)),
        )
        return res

    def finalize_loaded_weights(self) -> bool:
        """Preserve Set 12 residency for loaded target, DSpark, and DFly2 buffers."""
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("Call initialize() / load_checkpoint_option_a() before finalize_loaded_weights()")
        return bool(self._integrated.finalize_loaded_weights())

    def load_dfly2_drafter(
        self,
        drafter_dir: str | Path,
        *,
        draft_head_mode: int = 0,
        co_resident_set12: bool = True,
    ) -> dict[str, Any]:
        """Explicit DFly2 drafter loader preserving finalize_loaded_weights() residency."""
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("Call initialize() / load_checkpoint_option_a() before load_dfly2_drafter()")
        res = dict(
            self._integrated.load_dfly2_drafter(
                str(drafter_dir), int(draft_head_mode), bool(co_resident_set12)
            )
        )
        if res.get("ok", False) and res.get("loaded", False):
            self._dspark_load_result = res
        return res

    def dspark_reset_slot(
        self, slot_id: int, *, philox_seed: int = 0x9E3779B97F4A7C15
    ) -> None:
        """Reset per-slot DSparkContextCache ring & Philox RNG state."""
        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.dspark_reset_slot(int(slot_id), int(philox_seed))

    def bind_v41_prefix_cache(self, prefix_cache: Any) -> None:
        """Attach single-owner BlockAwarePrefixCache for UP6-P8 pin/evict coordination."""
        self._v41_prefix_cache = prefix_cache
        if prefix_cache is not None and hasattr(prefix_cache, "set_v41_state_pool_sync_callback"):
            prefix_cache.set_v41_state_pool_sync_callback(self._sync_reclaimable_gpu_pin_pages)

    def _sync_reclaimable_gpu_pin_pages(self, total_pinned_pages: int) -> None:
        """Update atomic StatePoolManager::reclaimable_gpu_pin_pages (no Level 4->1 lock!)."""
        integ = self._integrated
        if integ is not None and integ.is_ready() and hasattr(integ, "set_reclaimable_gpu_pin_pages"):
            integ.set_reclaimable_gpu_pin_pages(max(0, int(total_pinned_pages)))

    def flush_v41_deferred_unpins(self) -> int:
        """Flush deferred prefix-cache GPU pin releases outside PagedCacheManager._lock."""
        pc = getattr(self, "_v41_prefix_cache", None)
        integ = self._integrated
        if pc is None or integ is None or not integ.is_ready():
            return 0
        release_fn = getattr(integ, "release_sealed_kv_pages", None)
        if release_fn is None:
            return 0
        return int(pc.flush_v41_deferred_unpins(release_fn))

    def reclaim_v41_gpu_pins(self, need_pages: int) -> int:
        """Evict LRU unreferenced GPU pins via single-owner BlockAwarePrefixCache."""
        pc = getattr(self, "_v41_prefix_cache", None)
        integ = self._integrated
        if pc is None or integ is None or not integ.is_ready():
            return 0
        release_fn = getattr(integ, "release_sealed_kv_pages", None)
        return int(pc.evict_reclaimable_gpu_pins(int(need_pages), release_fn))

    def dspark_append_context(
        self,
        slots: Sequence[int],
        hidden_bf16: Any,
        row_lens: Sequence[int] | None = None,
    ) -> bool:
        """Unconditionally append accepted target hidden states into native DSparkContextCache(128).

        MUST be invoked on every K=0 bypass and SA+SAM Mode A step that emits tokens so the
        128-token GPU context ring never desynchronizes (O3B-P3 / O3B-P4 / O3B-P5).
        """
        import numpy as np

        if self._integrated is None or not self._integrated.is_ready():
            return False
        slot_list = [int(s) for s in slots]
        if not slot_list:
            return True
        try:
            import mlx.core as mx

            if isinstance(hidden_bf16, mx.array):
                if hidden_bf16.dtype == mx.uint16:
                    mx.eval(hidden_bf16)
                    h_u16 = np.ascontiguousarray(np.asarray(hidden_bf16), dtype=np.uint16)
                else:
                    h_bf = mx.contiguous(hidden_bf16.astype(mx.bfloat16))
                    mx.eval(h_bf)
                    h_u16 = np.ascontiguousarray(np.asarray(h_bf.view(mx.uint16), dtype=np.uint16))
            else:
                h_np = np.asarray(hidden_bf16)
                h_u16 = np.ascontiguousarray(h_np, dtype=np.uint16)
        except Exception:
            h_u16 = np.ascontiguousarray(np.asarray(hidden_bf16), dtype=np.uint16)

        if h_u16.ndim == 3:
            b_h, r_h, cols = int(h_u16.shape[0]), int(h_u16.shape[1]), int(h_u16.shape[2])
            if row_lens is None:
                row_lens = [r_h] * b_h
            h_u16 = np.ascontiguousarray(h_u16.reshape(b_h * r_h, cols), dtype=np.uint16)
        elif h_u16.ndim == 2:
            total_r, cols = int(h_u16.shape[0]), int(h_u16.shape[1])
            if row_lens is None:
                if total_r % len(slot_list) != 0:
                    raise ValueError(
                        f"dspark_append_context: ambiguous ragged hidden shape {h_u16.shape} for {len(slot_list)} slots without row_lens"
                    )
                row_lens = [total_r // len(slot_list)] * len(slot_list)
        else:
            raise ValueError(f"dspark_append_context expects 2D or 3D BF16 hidden array, got shape {h_u16.shape}")

        rl = [int(x) for x in row_lens]
        total_rows = int(sum(rl))
        return bool(
            self._integrated.dspark_append_context(
                slot_list, h_u16, total_rows, int(cols), rl
            )
        )

    def get_spec_scheduler(
        self,
        *,
        max_slots: int = 256,
        max_threads: int = 16,
        r_max: int = 6,
        k0_hysteresis_cycles: int = 1,
        k0_probe_interval: int = 8,
    ) -> Any:
        """Return lazily constructed Option 3B v3 / NP-8 `SpecBatchScheduler`."""
        if self._spec_scheduler is None:
            from .spec_scheduler import SpecBatchScheduler

            rs = self.residency_summary()
            kv_cap = int(rs.get("n_kv_pages_cap", _DESIGN_B_MAX_KV_PAGES_CAP) or _DESIGN_B_MAX_KV_PAGES_CAP)
            active_slabs = int(rs.get("active_kv_slabs", 1) or 1)
            self._spec_scheduler = SpecBatchScheduler(
                max_slots=max_slots,
                max_threads=max_threads,
                r_max=r_max,
                k0_hysteresis_cycles=k0_hysteresis_cycles,
                k0_probe_interval=k0_probe_interval,
                total_kv_pages=max(kv_cap, _DESIGN_B_KV_SLAB_PAGES),
                active_kv_slabs=active_slabs,
            )
        return self._spec_scheduler

    def get_native_drafter(self) -> "NativeDsparkMetal41Drafter":
        """Return `SpeculativeDrafterProtocol`-compliant adapter backed by native q4 DSpark MTP."""
        if self._native_drafter is None:
            self._native_drafter = NativeDsparkMetal41Drafter(self)
        return self._native_drafter

    @property
    def bg_cpu_budget(self) -> Any:
        """UP4-P4 split <=12T BackgroundCpuBudget with attached AppleT6050dCLPC reader."""
        return self._bg_cpu_budget

    def step_speculative_verify_and_draft(
        self,
        active_slots: Sequence[int],
        draft_tokens: Sequence[int] | Any,
        *,
        seq_lens: Sequence[int] | None = None,
        seq_start_pos: Sequence[int] | None = None,
        k_draft: int = 5,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        min_tokens_to_keep: int = 1,
        needs_kernel1b: bool = False,
        eos_token_id: int = -1,
        run_target_verify: bool = True,
        sam_bypass: bool = False,
        append_context: bool = True,
        tree_anc_masks: Sequence[int] | None = None,
        tree_depths: Sequence[int] | None = None,
        tree_parents: Sequence[int] | None = None,
        supplied_target_argmax: Sequence[int] | None = None,
        supplied_target_lse: Sequence[float] | None = None,
        supplied_hidden_bf16: Any = None,
        supplied_hidden_cols: int = 0,
        supplied_draft_logits: Any = None,
        supplied_draft_lse: Any = None,
        supplied_target_logits: Any = None,
        grammar_active: bool = False,
        grammar_bitmask: Any = None,
        grammar_row_active: Sequence[int] | None = None,
        row_temperatures: Sequence[float] | None = None,
        row_top_p: Sequence[float] | None = None,
        row_top_k: Sequence[int] | None = None,
        row_min_p: Sequence[float] | None = None,
        row_min_tokens_to_keep: Sequence[int] | None = None,
        sampling_requests: Sequence[Mapping[str, Any]] | None = None,
        use_grammar_mask: bool = False,
        grammar_ring_idx: int = 0,
        grammar_bitmask_u32: Any = None,
        use_tier1_dfa: bool = False,
        tier1_dfa_init_states: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Execute ONE Strict 1-CB single-event speculative verify + reject + commit +
        `dspark_append_context` + `main_proj + mtp.{0,1,2}` + draft head + Q8 MarkovHead cycle (O3B-P3)."""
        import numpy as np

        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for step_speculative_verify_and_draft")

        # UP4-P4: Poll live AppleT6050dCLPC PD0R telemetry & update q_eng_active before dispatch.
        self._bg_cpu_budget.register_q_eng_active(self._engram_posture == "disk_stream")
        self._bg_cpu_budget.poll_clpc_once()

        # UP4-P4 Option A+: Route uniform {T, top_p, top_k, min_p} to q4_fast_path;
        # force needs_kernel1b=True (full_path) whenever ANY of the 11 OpenAI features is active!
        route_rows = (
            sampling_requests
            if sampling_requests is not None
            else [
                {
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "min_p": float(min_p),
                    "min_tokens_to_keep": int(min_tokens_to_keep),
                }
            ]
        )
        sampling_route = classify_q4_sampling_route(route_rows)
        eff_needs_kernel1b = bool(needs_kernel1b or sampling_route["route"] != "q4_fast_path")
        self.grow_kv_slab_if_needed()
        slot_list = [int(s) for s in active_slots]

        # S1-H5: Normalize mx.array / BF16 supplied_hidden_bf16 -> contiguous uint16 and infer hidden_cols!
        eff_hidden = supplied_hidden_bf16
        eff_hidden_cols = int(supplied_hidden_cols)
        if eff_hidden is not None:
            try:
                import mlx.core as mx

                if isinstance(eff_hidden, mx.array):
                    if eff_hidden.dtype == mx.uint16:
                        mx.eval(eff_hidden)
                        h_u16 = np.ascontiguousarray(np.asarray(eff_hidden), dtype=np.uint16)
                    else:
                        h_bf = mx.contiguous(eff_hidden.astype(mx.bfloat16))
                        mx.eval(h_bf)
                        h_u16 = np.ascontiguousarray(np.asarray(h_bf.view(mx.uint16), dtype=np.uint16))
                else:
                    h_u16 = np.ascontiguousarray(np.asarray(eff_hidden), dtype=np.uint16)
            except Exception:
                h_u16 = np.ascontiguousarray(np.asarray(eff_hidden), dtype=np.uint16)
            if eff_hidden_cols <= 0 and h_u16.ndim >= 2:
                eff_hidden_cols = int(h_u16.shape[-1])
            eff_hidden = np.ascontiguousarray(
                h_u16.reshape(-1, eff_hidden_cols) if eff_hidden_cols > 0 else h_u16,
                dtype=np.uint16,
            )

        try:
            _q4_kwargs = dict(
                active_slots=slot_list,
                draft_tokens=draft_tokens,
                seq_lens=seq_lens,
                seq_start_pos=seq_start_pos,
                k_draft=int(k_draft),
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                min_p=float(min_p),
                min_tokens_to_keep=max(1, int(min_tokens_to_keep)),
                needs_kernel1b=eff_needs_kernel1b,
                eos_token_id=int(eos_token_id),
                run_target_verify=bool(run_target_verify),
                sam_bypass=bool(sam_bypass),
                append_context=bool(append_context),
                tree_anc_masks=tree_anc_masks,
                tree_depths=tree_depths,
                tree_parents=tree_parents,
                supplied_target_argmax=supplied_target_argmax,
                supplied_target_lse=supplied_target_lse,
                supplied_hidden_bf16=eff_hidden,
                supplied_hidden_cols=eff_hidden_cols,
                supplied_draft_logits=supplied_draft_logits,
                supplied_draft_lse=supplied_draft_lse,
                supplied_target_logits=supplied_target_logits,
                grammar_active=bool(grammar_active),
                grammar_bitmask=grammar_bitmask,
                grammar_row_active=grammar_row_active,
                row_temperatures=(
                    [float(x) for x in row_temperatures]
                    if row_temperatures is not None
                    else None
                ),
                row_top_p=(
                    [float(x) for x in row_top_p]
                    if row_top_p is not None
                    else None
                ),
                row_top_k=(
                    [int(x) for x in row_top_k]
                    if row_top_k is not None
                    else None
                ),
                row_min_p=(
                    [float(x) for x in row_min_p]
                    if row_min_p is not None
                    else None
                ),
                row_min_tokens_to_keep=(
                    [max(1, int(x)) for x in row_min_tokens_to_keep]
                    if row_min_tokens_to_keep is not None
                    else None
                ),
                use_grammar_mask=bool(use_grammar_mask),
                grammar_ring_idx=int(grammar_ring_idx),
                grammar_bitmask_u32=grammar_bitmask_u32,
                use_tier1_dfa=bool(use_tier1_dfa),
                tier1_dfa_init_states=(
                    [int(s) for s in tier1_dfa_init_states]
                    if tier1_dfa_init_states is not None
                    else None
                ),
            )
            res = dict(
                self._call_with_optional_kwargs(
                    self._integrated.step_speculative_verify_and_draft,
                    _q4_kwargs,
                    (
                        "row_temperatures",
                        "row_top_p",
                        "row_top_k",
                        "row_min_p",
                        "row_min_tokens_to_keep",
                        "use_grammar_mask",
                        "grammar_ring_idx",
                        "grammar_bitmask_u32",
                        "use_tier1_dfa",
                        "tier1_dfa_init_states",
                    ),
                )
            )
        except Exception:
            self._invalidate_stoch_cache_slots([int(s) for s in active_slots])
            raise
        if res.get("empty_mask", False):
            self._invalidate_stoch_cache_slots([int(s) for s in active_slots])
            raise RuntimeError(
                f"Native Metal 4.1 p9 fail-closed EmptyMask: {res.get('error')}"
            )
        if not res.get("ok", False):
            self._invalidate_stoch_cache_slots([int(s) for s in active_slots])
            raise RuntimeError(
                f"Native Metal 4.1 step_speculative_verify_and_draft failed: {res.get('error')}"
            )
        for sid in slot_list:
            self._mark_slot_mutated(sid)
        self._last_forward_telemetry = {
            "cycle_id": res.get("cycle_id"),
            "gpu_ms": res.get("gpu_ms", 0.0),
            "cpu_gap_us": res.get("cpu_gap_us", 0.0),
            "accepted_counts": list(res.get("accepted_counts", [])),
            "kernel1b_fallback": bool(res.get("kernel1b_fallback", False)),
            "overflow": bool(res.get("overflow", False)),
            "empty_mask": bool(res.get("empty_mask", False)),
            "readout_status_flags": int(res.get("readout_status_flags", 0)),
        }
        return res

    def upload_verify_grammar_bitmask(
        self,
        cb_ring_idx: int,
        bitmask_u32: Any,
        num_rows: int,
        *,
        stop_token_ids: Sequence[int] | None = None,
        words_per_row: int = 4040,
    ) -> dict[str, Any]:
        """Stage per-row `(M, 4040)` uint32 verify grammar bitmasks into `[3]`-ring slot `cb_ring_idx % 3`."""
        import numpy as np

        from omlx.patches.deepseek_v41.tier1_gpu_dfa import clear_stop_token_bits

        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for upload_verify_grammar_bitmask")
        arr = np.ascontiguousarray(np.asarray(bitmask_u32, dtype=np.uint32))
        if arr.ndim == 1:
            if int(num_rows) > 0:
                arr = arr.reshape(int(num_rows), int(words_per_row))
        elif arr.ndim != 2 or int(arr.shape[0]) != int(num_rows) or int(arr.shape[1]) != int(words_per_row):
            raise ValueError(
                f"bitmask_u32 must have shape ({int(num_rows)}, {words_per_row}), got {arr.shape}"
            )
        if stop_token_ids and int(num_rows) > 0:
            arr = arr.copy()
            for r in range(int(num_rows)):
                clear_stop_token_bits(arr[r], stop_token_ids)
        return dict(
            self._integrated.upload_verify_grammar_bitmask(
                int(cb_ring_idx), arr.reshape(-1), int(num_rows), int(words_per_row)
            )
        )

    def verify_grammar_bitmask_ring_info(self) -> dict[str, Any]:
        """Inspect `[3]`-ring verify grammar bitmask geometry (23.67 MiB, 256B-aligned slots)."""
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for verify_grammar_bitmask_ring_info")
        return dict(self._integrated.verify_grammar_bitmask_ring_info())

    def upload_tier1_dfa_table(self, dfa: Any) -> dict[str, Any]:
        """Upload a `CompiledTier1GpuDfa` (<= 256 states = 3.945 MiB) to native GPU DSpark dispatcher."""
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for upload_tier1_dfa_table")
        kwargs = dfa.as_upload_kwargs() if hasattr(dfa, "as_upload_kwargs") else dict(dfa)
        res = dict(self._integrated.upload_tier1_dfa_table(**kwargs))
        if not res.get("ok", False):
            raise RuntimeError(f"upload_tier1_dfa_table failed: {res.get('error')}")
        return res

    def clear_tier1_dfa_table(self) -> None:
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.clear_tier1_dfa_table()

    def has_tier1_dfa_table(self) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            return False
        return bool(self._integrated.has_tier1_dfa_table())

    def set_tier1_dfa_slot_states(
        self, active_slots: Sequence[int], states: Sequence[int]
    ) -> bool:
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for set_tier1_dfa_slot_states")
        return bool(
            self._integrated.set_tier1_dfa_slot_states(
                [int(s) for s in active_slots], [int(st) for st in states]
            )
        )

    def read_tier1_dfa_slot_states(self, active_slots: Sequence[int]) -> list[int]:
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for read_tier1_dfa_slot_states")
        return [int(x) for x in self._integrated.read_tier1_dfa_slot_states([int(s) for s in active_slots])]

    def step_verify_tree_batch(
        self,
        input_ids: Any,
        seq_lens: Sequence[int],
        seq_start_pos: Sequence[int],
        seq_slot_ids: Sequence[int],
        *,
        fused_argmax_lse: bool = True,
        transactional_verify: bool = True,
        skip_logits: bool = False,
        tree_anc_masks: Sequence[int] | None = None,
        tree_depths: Sequence[int] | None = None,
        tree_parents: Sequence[int] | None = None,
        image_mask: Any = None,
        capture_dspark_taps: bool = False,
        capture_layer_ids: Sequence[int] | None = None,
        allow_t0_k32_shortlist: bool = False,
        sampling_temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        sampling_min_p: float = 0.0,
        sampling_top_k: int = 0,
        request_prompt_logprobs: bool = False,
        has_active_grammar: bool = False,
        use_grammar_mask: bool = False,
        grammar_ring_idx: int = 0,
        grammar_bitmask_u32: Any = None,
    ) -> dict[str, Any]:
        """Native ragged & branching-tree multi-sequence target verify (`O3B-P1/P2/P4/P5`)."""
        import numpy as np

        self._invalidate_stoch_cache_slots([int(x) for x in seq_slot_ids])
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for step_verify_tree_batch")
        sl_list = [int(x) for x in seq_lens]
        sp_list = [int(x) for x in seq_start_pos]
        slot_list = [int(x) for x in seq_slot_ids]
        B = len(sl_list)
        if B == 0 or len(sp_list) != B or len(slot_list) != B:
            raise ValueError("step_verify_tree_batch: seq_lens/seq_start_pos/seq_slot_ids mismatch")
        total_r = sum(sl_list)
        if any(r <= 0 or r > _MAX_VERIFY_SEQ_LEN for r in sl_list):
            raise ValueError(f"step_verify_tree_batch requires 1 <= R_i <= {_MAX_VERIFY_SEQ_LEN}, got {sl_list}")
        if total_r > _MAX_VERIFY_TOTAL_TOKENS:
            raise ValueError(f"step_verify_tree_batch total tokens {total_r} > {_MAX_VERIFY_TOTAL_TOKENS}")
        if B >= 16 and total_r > _B16_WATERFILL_SUM_R_CAP:
            raise ValueError(
                f"step_verify_tree_batch B={B} >= 16 requires sum(R_i) <= {_B16_WATERFILL_SUM_R_CAP} "
                f"(guards BM=64 dense 3->4 tile cliff), got {total_r}"
            )

        self.grow_kv_slab_if_needed()
        ids_flat = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).reshape(-1), dtype=np.int32)
        if int(ids_flat.size) != total_r:
            raise ValueError(f"step_verify_tree_batch input_ids len {ids_flat.size} != sum(seq_lens) {total_r}")
        _vtb_kwargs = dict(
            input_ids=ids_flat,
            seq_lens=sl_list,
            seq_start_pos=sp_list,
            seq_slot_ids=slot_list,
            fused_argmax_lse=bool(fused_argmax_lse),
            transactional_verify=bool(transactional_verify),
            skip_logits=bool(skip_logits),
            tree_anc_masks=tree_anc_masks,
            tree_depths=tree_depths,
            tree_parents=tree_parents,
            image_mask=image_mask,
            capture_dspark_taps=bool(capture_dspark_taps),
            capture_layer_ids=list(capture_layer_ids) if capture_layer_ids is not None else None,
            allow_t0_k32_shortlist=bool(allow_t0_k32_shortlist),
            sampling_temperature=float(sampling_temperature),
            sampling_top_p=float(sampling_top_p),
            sampling_min_p=float(sampling_min_p),
            sampling_top_k=int(sampling_top_k),
            request_prompt_logprobs=bool(request_prompt_logprobs),
            has_active_grammar=bool(has_active_grammar),
            use_grammar_mask=bool(use_grammar_mask),
            grammar_ring_idx=int(grammar_ring_idx),
            grammar_bitmask_u32=grammar_bitmask_u32,
        )
        res = dict(
            self._call_with_optional_kwargs(
                self._integrated.step_verify_tree_batch,
                _vtb_kwargs,
                ("use_grammar_mask", "grammar_ring_idx", "grammar_bitmask_u32"),
            )
        )
        if not res.get("ok", False):
            raise RuntimeError(f"Native Metal 4.1 step_verify_tree_batch failed: {res.get('error')}")
        self._last_forward_telemetry = {
            k: v
            for k, v in res.items()
            if k not in ("output_bytes", "output_array", "dspark_hidden_u16")
        }
        return res

    def commit_verify_accepted(
        self,
        accepted_counts: Sequence[int],
        accepted_nodes: Sequence[Sequence[int]] | None = None,
        *,
        slot_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Single-dispatch transactional VerifyStageBuffer commit (`O3B-P1`)."""
        self._invalidate_stoch_cache_slots(
            [int(s) for s in slot_ids] if slot_ids is not None else None
        )
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("IntegratedForwardEngine is not ready for commit_verify_accepted")
        counts = [int(c) for c in accepted_counts]
        nodes = [[int(n) for n in row] for row in accepted_nodes] if accepted_nodes is not None else None
        res = dict(self._integrated.commit_verify_accepted(counts, nodes))
        if not res.get("ok", False):
            raise RuntimeError(f"Native Metal 4.1 commit_verify_accepted failed: {res.get('error')}")
        if slot_ids is not None:
            for sid in slot_ids:
                self._mark_slot_mutated(int(sid))
        return res

    def step_treespark_verify_and_commit(
        self,
        slot_ids: Sequence[int],
        tree_token_ids: Sequence[Sequence[int]] | None = None,
        tree_parents: Sequence[Sequence[int]] | None = None,
        *,
        verify_nodes: Sequence[Sequence[Any]] | None = None,
        seq_start_pos: Sequence[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        eos_token_id: int = -1,
        is_spine_first: Sequence[Sequence[int]] | None = None,
        is_graft_det: Sequence[Sequence[int]] | None = None,
        draft_ids: Sequence[Sequence[Sequence[int]]] | None = None,
        draft_probs: Sequence[Sequence[Sequence[float]]] | None = None,
        exact_flags: Sequence[Sequence[int]] | None = None,
        dense_fallback_P: Sequence[dict[int, Sequence[float]]] | None = None,
        u_draws: Sequence[Sequence[float]] | None = None,
        capture_dspark_taps: bool = True,
        capture_layer_ids: Sequence[int] = (37, 38, 39),
        update_dspark_ring: bool = True,
        sparse_top_s: int = 512,
        request_prompt_logprobs: bool = False,
        has_active_grammar: bool = False,
        grammar_bitmask: Any = None,
        grammar_row_active: Sequence[int] | None = None,
        min_tokens_to_keep: int = 1,
        verifier_regime: str = "auto",
        tau_est: Sequence[float] | None = None,
        gbv_k_paths: int = 0,
        q_short_exact: bool = False,
        pass2_uses_future_spine: bool = False,
        pass2_f_root_flags: Sequence[Sequence[int]] | None = None,
        pass1_step_id: int | None = None,
        step_id: int = 0,
        rng_seed: int | None = None,
        probe_p2p_approved: bool = False,
        draft_wave1_1p_bfs_hc_model: Any | None = None,
        draft_wave1_1p_bfs_hc_state: dict[str, Any] | None = None,
        draft_wave1_1p_bfs_hc_forks: Any | None = None,
        draft_wave1_1p_bfs_hc_embed_fn: Any | None = None,
        draft_wave1_1p_bfs_hc_idx: int = 0,
        drafted_via_rellog_ao_gbv: bool = False,
        rellog_gbv_draft_coins: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        """End-to-end branching TreeSpark (`B=1..4, 24`) & Fixed-M (`N=6`) swap (`B=8, 12, 16, 32`)
        cycle: native `step_verify_tree_batch` -> exact greedy walk or C++20 FP64 `Tree HSD`
        (`_o3b_spec_host.tree_hsd_verify_step`) -> transactional `commit_verify_accepted` ->
        unconditional `dspark_append_context` (O3B-P1 + O3B-P3 + O3B-P4 + NP-9).

        NP-9 (RT1-D5-11): Enforces NON-OPTIONAL `is_graft_det` (either via `verify_nodes` of
        `UnifiedVerifyNode` or explicit `is_graft_det` matching `tree_token_ids` when `temperature > 0`)!
        """
        import numpy as np

        self._invalidate_stoch_cache_slots([int(s) for s in slot_ids])
        B = len(slot_ids)
        if verify_nodes is not None:
            if len(verify_nodes) != B:
                raise ValueError("step_treespark_verify_and_commit: verify_nodes batch length mismatch")
            tree_token_ids = [[int(nd.token_id) for nd in row] for row in verify_nodes]
            tree_parents = [[int(nd.parent) for nd in row] for row in verify_nodes]
            is_spine_first = [[1 if bool(nd.is_spine_first) else 0 for nd in row] for row in verify_nodes]
            is_graft_det = [[1 if bool(nd.is_graft_det) else 0 for nd in row] for row in verify_nodes]
        # UP5-P3: Optional Wave-1 in-dist 1P BFS-HC caller hook (immutable block_keys, zero lookahead).
        wave1_bfs_hc_output = None
        if (
            draft_wave1_1p_bfs_hc_model is not None
            and draft_wave1_1p_bfs_hc_state is not None
            and draft_wave1_1p_bfs_hc_forks is not None
            and draft_wave1_1p_bfs_hc_embed_fn is not None
        ):
            from omlx.speculative.up5.diffusion_tree_verifier import (
                ProbeP2PGate as _BfsP2PGate,
                run_wave1_bfs_hc_draft_loop,
            )

            wave1_bfs_hc_output = run_wave1_bfs_hc_draft_loop(
                draft_wave1_1p_bfs_hc_model,
                draft_wave1_1p_bfs_hc_state,
                draft_wave1_1p_bfs_hc_forks,
                draft_wave1_1p_bfs_hc_embed_fn,
                draft_idx=int(draft_wave1_1p_bfs_hc_idx),
                block_size=int(getattr(draft_wave1_1p_bfs_hc_model.cfg, "block_size", 6)),
                p2p_gate=_BfsP2PGate(),
            )
        if B == 0 or tree_token_ids is None or tree_parents is None or len(tree_token_ids) != B or len(tree_parents) != B:
            raise ValueError("step_treespark_verify_and_commit: batch length mismatch")
        is_stochastic = float(temperature) > 0.0
        _integrated_ref = getattr(self, "_integrated", None)
        has_native_gpu_hsd = (
            _integrated_ref is not None
            and hasattr(_integrated_ref, "step_treespark_hsd_verify_commit")
            and bool(
                getattr(_integrated_ref, "dspark_has_native_mtp", lambda: False)()
            )
            and float(top_p) >= 1.0
            and int(top_k) <= 0
            and float(min_p) <= 0.0
            and not bool(has_active_grammar)
            and grammar_bitmask is None
        )
        # UP5-P3: Fail CLOSED for RelLog AO-GBV without explicit forwarded (tok, coin) trajectory!
        if drafted_via_rellog_ao_gbv:
            if not is_stochastic:
                raise ValueError(
                    "step_treespark_verify_and_commit(drafted_via_rellog_ao_gbv=True) requires temperature > 0"
                )
            if pass2_uses_future_spine:
                raise ValueError(
                    "step_treespark_verify_and_commit(drafted_via_rellog_ao_gbv=True) forbids pass2_uses_future_spine=True"
                )
            if rellog_gbv_draft_coins is None or len(rellog_gbv_draft_coins) != B:
                raise ValueError(
                    "step_treespark_verify_and_commit(drafted_via_rellog_ao_gbv=True) requires explicit "
                    "rellog_gbv_draft_coins with one entry per batch row"
                )
            for b_chk in range(B):
                t_chk = tree_token_ids[b_chk]
                p_chk = tree_parents[b_chk]
                c_chk = rellog_gbv_draft_coins[b_chk]
                if len(t_chk) < 2:
                    raise ValueError(
                        f"drafted_via_rellog_ao_gbv=True requires len(tree_token_ids[{b_chk}]) >= 2"
                    )
                if any(int(p_chk[u]) != u - 1 for u in range(1, len(t_chk))):
                    raise ValueError(
                        f"drafted_via_rellog_ao_gbv=True requires a unary chain on row {b_chk}"
                    )
                if len(c_chk) != len(t_chk) - 1:
                    raise ValueError(
                        f"rellog_gbv_draft_coins[{b_chk}] length {len(c_chk)} != {len(t_chk) - 1}"
                    )
                if any(int(cv) not in (0, 1) for cv in c_chk):
                    raise ValueError(
                        f"rellog_gbv_draft_coins[{b_chk}] must contain only 0/1 coins"
                    )
        if is_stochastic and not has_native_gpu_hsd and not drafted_via_rellog_ao_gbv and (is_graft_det is None or len(is_graft_det) != B):
            if is_graft_det is None:
                raise ValueError(
                    "step_treespark_verify_and_commit(temperature > 0) requires non-optional is_graft_det "
                    "(or UnifiedVerifyNode verify_nodes) — refusing default [0]*n_b (prevents E8 L1=0.7000!)"
                )
            raise ValueError("step_treespark_verify_and_commit: is_graft_det batch length mismatch")
        all_nodes_graft_det = bool(
            is_stochastic
            and is_graft_det is not None
            and all(
                all(int(g) != 0 for g in is_graft_det[b][1:])
                for b in range(B)
            )
        )
        if is_stochastic and not all_nodes_graft_det and not has_native_gpu_hsd and (draft_ids is None or draft_probs is None):
            raise ValueError(
                "step_treespark_verify_and_commit(temperature > 0) requires explicit draft_ids and draft_probs "
                "(refusing silent Q=P lossless-distribution corruption!)"
            )

        slots = [int(s) for s in slot_ids]
        starts = (
            [int(p) for p in seq_start_pos]
            if seq_start_pos is not None
            else [max(0, self.get_slot_pos(s) + 1) for s in slots]
        )

        # Build flattened tree_anc_masks, tree_depths, tree_parents, seq_lens, and input_ids
        flat_ids: list[int] = []
        seq_lens: list[int] = []
        flat_anc: list[int] = []
        flat_depths: list[int] = []
        flat_parents: list[int] = []
        flat_parents_hsd: list[int] = []
        for b in range(B):
            toks_b = [int(t) for t in tree_token_ids[b]]
            pars_b = [int(p) for p in tree_parents[b]]
            n_b = len(toks_b)
            if n_b == 0 or len(pars_b) != n_b or n_b > _MAX_VERIFY_SEQ_LEN:
                raise ValueError(f"Invalid tree size {n_b} for batch row {b}")
            seq_lens.append(n_b)
            flat_ids.extend(toks_b)
            depths_b = [0] * n_b
            anc_b = [0] * n_b
            for u in range(n_b):
                p = pars_b[u]
                if u == 0:
                    if p >= 0:
                        raise ValueError(f"Tree root u=0 must have parent < 0, got {p} (row {b})")
                    depths_b[u] = 0
                    anc_b[u] = 1 << 0
                    flat_parents.append(0xFFFF)
                    flat_parents_hsd.append(-1)
                else:
                    # S1-M8: Enforce strict topological parent order 0 <= p < u!
                    if not (0 <= p < u):
                        raise ValueError(
                            f"Non-topological tree_parents[{b}][{u}]={p} (must satisfy 0 <= p < u)"
                        )
                    depths_b[u] = depths_b[p] + 1
                    anc_b[u] = anc_b[p] | (1 << u)
                    flat_parents.append(p)
                    flat_parents_hsd.append(p)
            flat_depths.extend(depths_b)
            flat_anc.extend(anc_b)

        verify_res = self.step_verify_tree_batch(
            input_ids=flat_ids,
            seq_lens=seq_lens,
            seq_start_pos=starts,
            seq_slot_ids=slots,
            fused_argmax_lse=not is_stochastic,
            transactional_verify=True,
            skip_logits=False,
            tree_anc_masks=flat_anc,
            tree_depths=flat_depths,
            tree_parents=flat_parents,
            capture_dspark_taps=bool(capture_dspark_taps),
            capture_layer_ids=capture_layer_ids,
            allow_t0_k32_shortlist=(
                not is_stochastic
                and not bool(request_prompt_logprobs)
                and not bool(has_active_grammar)
            ),
            sampling_temperature=float(temperature),
            sampling_top_p=float(top_p),
            sampling_min_p=float(min_p),
            sampling_top_k=int(top_k),
            request_prompt_logprobs=bool(request_prompt_logprobs),
            has_active_grammar=bool(has_active_grammar),
        )

        # S1-M8: Guarantee verify_stage_pending is NEVER left latched on any post-verify exception!
        committed = False
        commit_res: dict[str, Any] = {}
        try:
            accepted_nodes_all: list[list[int]] = []
            accepted_counts: list[int] = []
            emitted_tokens_all: list[list[int]] = []

            if not is_stochastic:
                argmax_all = [int(x) for x in verify_res["argmax_tokens"]]
                row_off = 0
                for b in range(B):
                    n_b = seq_lens[b]
                    toks_b = [int(t) for t in tree_token_ids[b]]
                    pars_b = [int(p) for p in tree_parents[b]]
                    children: list[list[int]] = [[] for _ in range(n_b)]
                    for u in range(1, n_b):
                        children[pars_b[u]].append(u)
                    cur = 0
                    acc_path = [0]
                    emitted_b: list[int] = []
                    while True:
                        pred = argmax_all[row_off + cur]
                        emitted_b.append(pred)
                        matched = None
                        for ch in children[cur]:
                            if toks_b[ch] == pred:
                                matched = ch
                                break
                        if matched is None:
                            break
                        acc_path.append(matched)
                        cur = matched
                    accepted_nodes_all.append(acc_path)
                    accepted_counts.append(len(acc_path))
                    emitted_tokens_all.append(emitted_b)
                    row_off += n_b
            else:
                # UP7-P4 / FIXABLE-02: Prefer single-CB fused Metal 4.1 p9_treespark_hsd_verify_commit
                # when native GPU draft buffers are active; fall back to exact C++20/Python lse_dd +
                # grammar/top_p/min_p/top_k filtering for external draft_ids/draft_probs or filtered paths.
                use_native_gpu_hsd = (
                    draft_ids is None
                    and draft_probs is None
                    and has_native_gpu_hsd
                    and not drafted_via_rellog_ao_gbv
                    and not pass2_uses_future_spine
                    and pass2_f_root_flags is None
                    and verifier_regime != "rellog_ao_gbv"
                )
                if use_native_gpu_hsd:
                    flat_sf: list[int] = []
                    flat_gd: list[int] = []
                    for b in range(B):
                        n_b = seq_lens[b]
                        pars_b = [int(p) for p in tree_parents[b]]
                        if is_spine_first is not None:
                            flat_sf.extend(int(x) for x in is_spine_first[b])
                        else:
                            flat_sf.extend(
                                1
                                if u == 0
                                or (
                                    pars_b[u] >= 0
                                    and u == min(i for i in range(1, n_b) if pars_b[i] == pars_b[u])
                                )
                                else 0
                                for u in range(n_b)
                            )
                        if is_graft_det is not None:
                            flat_gd.extend(int(x) for x in is_graft_det[b])
                        else:
                            flat_gd.extend([0] * n_b)
                    gpu_hsd_res = dict(
                        self._integrated.step_treespark_hsd_verify_commit(
                            active_slots=slots,
                            seq_lens=seq_lens,
                            tree_tokens=flat_ids,
                            tree_parents=flat_parents_hsd,
                            tree_spine_first=flat_sf,
                            tree_graft_det=flat_gd,
                            temperature=float(temperature),
                            eos_token_id=int(eos_token_id),
                            slot_pos_advanced=False,
                            use_prev_draft_logits=True,
                        )
                    )
                    if not gpu_hsd_res.get("ok", False):
                        raise RuntimeError(
                            f"Native Metal 4.1 step_treespark_hsd_verify_commit failed: {gpu_hsd_res.get('error')}"
                        )
                    accepted_nodes_all = [[int(x) for x in r] for r in gpu_hsd_res["accepted_nodes"]]
                    accepted_counts = [int(x) for x in gpu_hsd_res["accepted_counts"]]
                    emitted_tokens_all = [[int(x) for x in r] for r in gpu_hsd_res["emitted_tokens"]]
                    committed = True
                    for sid in slots:
                        self._mark_slot_mutated(int(sid))
                    commit_res = {"ok": True, "gpu_1cb_treespark": True}
                else:
                    if not all_nodes_graft_det and (draft_ids is None or draft_probs is None):
                        raise RuntimeError(
                            "step_treespark_verify_and_commit(T>0) requires draft_ids and draft_probs "
                            "when native Metal 4.1 step_treespark_hsd_verify_commit is unavailable"
                        )
                    from .spec_scheduler import load_o3b_spec_host
                    from omlx.speculative.up5.diffusion_tree_verifier import (
                        ProbeP2PGate,
                        VerifierRegime,
                        bind_pass2_rng_stream,
                        enforce_pass2_det_law_py,
                        rellog_ao_gbv_verify_chain_py,
                        select_verifier_regime,
                    )

                    # UP5-P3: Probe P-2P gate (strictly blocks unapproved 7.20 GiB OOD 2-pass;
                    # Wave-1 in-dist 1P BFS-HC never needs it).
                    p2p_gate = ProbeP2PGate(
                        ood_backbone_2pass_enabled=bool(pass2_uses_future_spine),
                        probe_p2p_approved=bool(probe_p2p_approved),
                    )
                    if pass2_uses_future_spine and not p2p_gate.allow_ood_two_pass():
                        raise RuntimeError(
                            "OOD full-backbone 2-pass execution requires probe_p2p_approved=True "
                            "(Probe P-2P gate failed closed; use Wave-1 in-dist 1P BFS-HC instead)"
                        )
                    eff_step_id = int(step_id)
                    if pass2_uses_future_spine:
                        p1_sid = int(pass1_step_id) if pass1_step_id is not None else eff_step_id
                        p2_sid = (
                            eff_step_id
                            if pass1_step_id is not None
                            else ((eff_step_id ^ 0x5A5A5A5A) if (eff_step_id ^ 0x5A5A5A5A) != p1_sid else (p1_sid + 1))
                        )
                        eff_step_id = bind_pass2_rng_stream(p1_sid, p2_sid)
                    eff_rng_seed = (
                        int(rng_seed)
                        if rng_seed is not None
                        else int(np.random.default_rng().integers(1, (1 << 62)))
                    )
                    if pass2_uses_future_spine:
                        eff_rng_seed = (eff_rng_seed ^ 0x9E3779B97F4A7C15) & ((1 << 63) - 1)
                        if eff_rng_seed == 0:
                            eff_rng_seed = 1

                    # S1-H4: Validate FP32 logits output before running Tree HSD!
                    if verify_res.get("output_array") is None or bool(verify_res.get("output_is_bf16", False)):
                        raise RuntimeError(
                            "step_treespark_verify_and_commit(T>0) requires float32 logits output_array from step_verify_tree_batch"
                        )
                    spec_ext = load_o3b_spec_host()
                    # UP2-P11 G3/G9 + UP7-P4: ZERO 529.53 MB [M, V] FP64 cast, hoisted default_rng(),
                    # and single-row unshifted lse_dd + sparse cancellation-free Z_d path.
                    logits_f32 = np.ascontiguousarray(verify_res["output_array"], dtype=np.float32)
                    inv_t = 1.0 / float(temperature)
                    if self._v41_treespark_rng is None:
                        self._v41_treespark_rng = np.random.default_rng()
                    vocab_v = int(logits_f32.shape[1])
                    top_s = max(1, min(int(sparse_top_s), vocab_v))
                    eff_top_p = float(top_p) if top_p is not None else 1.0
                    eff_top_k = max(0, int(top_k or 0))
                    eff_min_p = max(0.0, float(min_p or 0.0))
                    eff_min_keep = max(1, int(min_tokens_to_keep or 1))
                    bm_arr = (
                        np.asarray(grammar_bitmask, dtype=np.int32)
                        if grammar_bitmask is not None
                        else None
                    )
                    total_rows = sum(seq_lens)
                    if grammar_row_active is not None and len(grammar_row_active) < total_rows:
                        raise ValueError(
                            f"step_treespark_verify_and_commit: grammar_row_active length {len(grammar_row_active)} "
                            f"< total rows {total_rows}"
                        )
                    has_any_filter = (
                        (0.0 < eff_top_p < 1.0)
                        or (0.0 < eff_min_p <= 1.0)
                        or (0 < eff_top_k < vocab_v)
                        or (bm_arr is not None)
                    )
                    # NP-9 (RT1-D5-11 + Item 3): Validate draft_ids/draft_probs & is_graft_det up front
                    # so BOTH the 1-call C++ FP32 fast path and the filtered DD fallback fail closed.
                    toks_all: list[list[int]] = []
                    pars_all: list[list[int]] = []
                    d_ids_all: list[list[list[int]]] = []
                    d_probs_all: list[list[list[float]]] = []
                    ef_all: list[list[int]] = []
                    sf_all: list[list[int]] = []
                    gd_all: list[list[int]] = []
                    fb_all: list[dict[int, list[float]]] = []
                    for b in range(B):
                        n_b = seq_lens[b]
                        toks_b = [int(t) for t in tree_token_ids[b]]
                        pars_b = [int(p) for p in tree_parents[b]]
                        if draft_ids is None or draft_probs is None:
                            d_ids_b = [[] for _ in range(n_b)]
                            d_probs_b = [[] for _ in range(n_b)]
                        else:
                            d_ids_b = [[int(x) for x in row] for row in draft_ids[b]]
                            d_probs_b = [[float(x) for x in row] for row in draft_probs[b]]
                        if len(d_ids_b) != len(d_probs_b):
                            raise ValueError(
                                f"step_treespark_verify_and_commit: draft_ids/draft_probs row count mismatch at row {b} ({len(d_ids_b)} vs {len(d_probs_b)})"
                            )
                        for u in range(n_b):
                            if u < len(d_probs_b) and (d_probs_b[u] or d_ids_b[u]):
                                if len(d_ids_b[u]) != len(d_probs_b[u]):
                                    raise ValueError(
                                        f"step_treespark_verify_and_commit: draft_ids/draft_probs length mismatch at row {b} node {u}"
                                    )
                                for q_p in d_probs_b[u]:
                                    if not math.isfinite(q_p) or q_p < 0.0:
                                        raise ValueError(
                                            f"step_treespark_verify_and_commit: draft_probs[{b}][{u}] contains invalid probability {q_p!r}"
                                        )
                                q_sum = float(sum(d_probs_b[u]))
                                if q_sum <= 0.0 or abs(q_sum - 1.0) > 1e-3:
                                    raise ValueError(
                                        f"step_treespark_verify_and_commit: draft_probs[{b}][{u}] must be a normalized exact sampling distribution (sum={q_sum:.6f})"
                                    )
                        if is_graft_det is None or len(is_graft_det[b]) != n_b:
                            raise ValueError(
                                f"step_treespark_verify_and_commit: non-optional is_graft_det[{b}] length mismatch (expected {n_b})"
                            )
                        sf_b = (
                            [int(x) for x in is_spine_first[b]]
                            if is_spine_first is not None
                            else [
                                1
                                if u == 0
                                or (
                                    pars_b[u] >= 0
                                    and u == min(i for i in range(1, n_b) if pars_b[i] == pars_b[u])
                                )
                                else 0
                                for u in range(n_b)
                            ]
                        )
                        gd_b = (
                            [int(x) for x in is_graft_det[b]]
                            if is_graft_det is not None
                            and b < len(is_graft_det)
                            and len(is_graft_det[b]) == n_b
                            else [0 if (u == 0 or sf_b[u] != 0) else 1 for u in range(n_b)]
                        )
                        # UP5-P3 Binding Pass-2 Law: ANY fork v at depth >= 1 (or explicit f_root)
                        # depending on future spine MUST set is_graft_det[v] = 1 + fresh U^(2)!
                        if pass2_uses_future_spine or pass2_f_root_flags is not None:
                            p2_flags = (
                                [int(x) for x in pass2_f_root_flags[b]]
                                if pass2_f_root_flags is not None
                                else [1 if u > 0 else 0 for u in range(n_b)]
                            )
                            if p2p_gate.requires_det_graft_and_fresh_u2(uses_future_spine=True):
                                gd_b, _ = enforce_pass2_det_law_py(gd_b, p2_flags)
                        ef_b = (
                            [int(x) for x in exact_flags[b]]
                            if exact_flags is not None
                            else [1] * n_b
                        )
                        fb_b: dict[int, list[float]] = (
                            {int(k): [float(x) for x in v] for k, v in dense_fallback_P[b].items()}
                            if dense_fallback_P is not None and b < len(dense_fallback_P) and dense_fallback_P[b]
                            else {}
                        )
                        toks_all.append(toks_b)
                        pars_all.append(pars_b)
                        d_ids_all.append(d_ids_b)
                        d_probs_all.append(d_probs_b)
                        ef_all.append(ef_b)
                        sf_all.append(sf_b)
                        gd_all.append(gd_b)
                        fb_all.append(fb_b)

                    # UP2-P11 / NP-1 fast 1-call C++20 FP32 batch path when unfiltered
                    use_up5_p3_per_row = bool(
                        drafted_via_rellog_ao_gbv
                        or verifier_regime == "rellog_ao_gbv"
                        or pass2_uses_future_spine
                        or pass2_f_root_flags is not None
                        or rng_seed is not None
                    )
                    if (
                        not has_any_filter
                        and not use_up5_p3_per_row
                        and dense_fallback_P is None
                        and hasattr(spec_ext, "treespark_verify_batch_fp32")
                        and not hasattr(spec_ext, "treespark_verify_batch_fp32_logits")
                    ):
                        step_rng = self._v41_treespark_rng
                        u_all = (
                            [[float(x) for x in u_draws[b]] for b in range(B)]
                            if u_draws is not None
                            else [
                                step_rng.uniform(0.0, 1.0, size=3 * seq_lens[b] + 4).tolist()
                                for b in range(B)
                            ]
                        )
                        step_seed = int(step_rng.integers(1, (1 << 63) - 1, dtype=np.int64))
                        batch_out = spec_ext.treespark_verify_batch_fp32(
                            logits_flat_fp32=logits_f32.reshape(-1),
                            num_rows=int(logits_f32.shape[0]),
                            vocab_v=vocab_v,
                            temperature=float(temperature),
                            sparse_top_s=top_s,
                            tree_token_ids=toks_all,
                            tree_parents=pars_all,
                            is_spine_first=sf_all,
                            is_graft_det=gd_all,
                            draft_ids=d_ids_all,
                            draft_probs=d_probs_all,
                            exact_flags=ef_all,
                            u_draws=u_all,
                            seed=step_seed,
                        )
                        accepted_nodes_all = [[int(x) for x in row] for row in batch_out.accepted_nodes]
                        accepted_counts = [int(c) for c in batch_out.accepted_counts]
                        emitted_tokens_all = [[int(x) for x in row] for row in batch_out.emitted_tokens]
                    elif (
                        not has_any_filter
                        and not use_up5_p3_per_row
                        and hasattr(spec_ext, "treespark_verify_batch_fp32_logits")
                    ):
                        u_all = (
                            [[float(x) for x in u_draws[b]] for b in range(B)]
                            if u_draws is not None
                            else [
                                self._v41_treespark_rng.uniform(0.0, 1.0, size=3 * seq_lens[b] + 4).tolist()
                                for b in range(B)
                            ]
                        )
                        hsd_outputs = spec_ext.treespark_verify_batch_fp32_logits(
                            logits=logits_f32,
                            temperature=float(temperature),
                            sparse_top_s=top_s,
                            tree_token_ids=toks_all,
                            tree_parents=pars_all,
                            is_spine_first=sf_all,
                            is_graft_det=gd_all,
                            draft_ids=d_ids_all,
                            draft_probs=d_probs_all,
                            exact_flags=ef_all,
                            dense_fallback_P=fb_all,
                            u_draws=u_all,
                        )
                        for b, hsd_out in enumerate(hsd_outputs):
                            toks_b = toks_all[b]
                            acc_path = [int(x) for x in hsd_out.accepted_nodes]
                            emitted_b = [toks_b[u] for u in acc_path[1:]] + [int(hsd_out.bonus_token)]
                            accepted_nodes_all.append(acc_path)
                            accepted_counts.append(len(acc_path))
                            emitted_tokens_all.append(emitted_b)
                    else:
                        row_off = 0
                        for b in range(B):
                            # UP5-P3: Derive independent deterministic per-row RNG stream from SeedSequence
                            row_ss = np.random.SeedSequence(
                                [
                                    eff_rng_seed & 0xFFFFFFFFFFFFFFFF,
                                    int(slots[b]) & 0xFFFFFFFFFFFFFFFF,
                                    eff_step_id & 0xFFFFFFFFFFFFFFFF,
                                    int(b),
                                ]
                            )
                            row_rng = np.random.default_rng(row_ss)
                            row_seed_u64 = int(row_ss.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)
                            if row_seed_u64 == 0:
                                row_seed_u64 = 1
                            n_b = seq_lens[b]
                            toks_b = toks_all[b]
                            pars_b = pars_all[b]
                            d_ids_b = d_ids_all[b]
                            d_probs_b = d_probs_all[b]
                            ef_b = ef_all[b]
                            fb_b = fb_all[b]
                            sf_b = sf_all[b]
                            gd_b = gd_all[b]
                            t_ids_b: list[list[int]] = []
                            t_probs_b: list[list[float]] = []
                            h1_root: float | None = None
                            for u in range(n_b):
                                g_row_idx = row_off + u
                                raw_row_f32 = logits_f32[g_row_idx]
                                if not has_any_filter and not drafted_via_rellog_ao_gbv and hasattr(spec_ext, "extract_sparse_target_support_fp32"):
                                    extra_ids_list: list[int] = list(d_ids_b[u]) if u < len(d_ids_b) else []
                                    for ch_u in range(1, n_b):
                                        if pars_b[ch_u] == u:
                                            extra_ids_list.append(toks_b[ch_u])
                                    sup = spec_ext.extract_sparse_target_support_fp32(
                                        logits_fp32=raw_row_f32,
                                        temperature=float(temperature),
                                        sparse_top_s=top_s,
                                        extra_ids=extra_ids_list,
                                    )
                                    if int(sup.exact_flag) == 0 and ef_b[u] == 1:
                                        ef_b[u] = 0
                                        fb_b.setdefault(u, list(sup.dense_fallback_probs))
                                    t_ids_b.append(list(sup.token_ids))
                                    t_probs_b.append(list(sup.probs))
                                    continue
                                raw_row = raw_row_f32.astype("float64", copy=True)
                                has_bm = False
                                if bm_arr is not None:
                                    row_bm_on = (
                                        grammar_row_active is None
                                        or int(grammar_row_active[g_row_idx]) != 0
                                    )
                                    if row_bm_on:
                                        has_bm = True
                                        bm_words = bm_arr[g_row_idx].view(np.uint32)
                                        v_lim = min(vocab_v, int(bm_words.size) * 32)
                                        bits = np.unpackbits(bm_words.view(np.uint8), bitorder="little")[:v_lim]
                                        raw_row[:v_lim][bits == 0] = -np.inf
                                        if vocab_v > v_lim:
                                            raw_row[v_lim:] = -np.inf
                                fin_mask = np.isfinite(raw_row)
                                if not bool(np.any(fin_mask)):
                                    raise RuntimeError(
                                        "NP-9 fail-closed empty grammar mask / non-finite logits in "
                                        "step_treespark_verify_and_commit (refusing silent BOS 0!)"
                                    )
                                has_tp = 0.0 < eff_top_p < 1.0
                                has_mp = 0.0 < eff_min_p <= 1.0
                                has_tk = 0 < eff_top_k < vocab_v
                                need_dense_z = False
                                if has_tp or has_mp or has_tk:
                                    raw_max = float(np.max(raw_row[fin_mask]))
                                    tok_ids_arr = np.arange(vocab_v, dtype=np.int64)
                                    sort_key = np.where(fin_mask, -raw_row, np.inf)
                                    order = np.lexsort((tok_ids_arr, sort_key))
                                    fin_count = int(np.sum(fin_mask))
                                    keep_n = fin_count
                                    if has_tp:
                                        ex_raw = np.exp(raw_row[order[:fin_count]] - raw_max)
                                        s_raw = float(np.sum(ex_raw))
                                        p_raw = ex_raw / max(s_raw, 1e-300)
                                        cum_before = np.concatenate(([0.0], np.cumsum(p_raw[:-1])))
                                        tp_keep = max(1, min(fin_count, int(np.sum(cum_before < eff_top_p))))
                                        truncate_topp_ties = has_tk and (eff_top_k <= 64) and (eff_min_keep <= 1)
                                        if not truncate_topp_ties:
                                            cutoff_val = raw_row[order[tp_keep - 1]]
                                            while tp_keep < fin_count and raw_row[order[tp_keep]] == cutoff_val:
                                                tp_keep += 1
                                        keep_n = min(keep_n, tp_keep)
                                    if has_mp:
                                        thr = raw_max + math.log(eff_min_p)
                                        mp_keep = max(
                                            min(eff_min_keep, fin_count),
                                            int(np.sum(raw_row[order[:fin_count]] >= thr)),
                                        )
                                        keep_n = min(keep_n, mp_keep)
                                    if has_tk:
                                        keep_n = min(keep_n, max(1, min(fin_count, eff_top_k)))
                                    filtered_row = np.full(vocab_v, -np.inf, dtype=raw_row.dtype)
                                    kept_idx = order[:keep_n]
                                    filtered_row[kept_idx] = raw_row[kept_idx]
                                    raw_row = filtered_row
                                    fin_mask = np.isfinite(raw_row)
                                    if not bool(np.any(fin_mask)):
                                        raise RuntimeError(
                                            "NP-9 fail-closed empty filtered logits in "
                                            "step_treespark_verify_and_commit (refusing silent BOS 0!)"
                                        )
                                    m_l = float(np.max(raw_row[fin_mask])) * inv_t
                                    row_l = np.where(fin_mask, raw_row * inv_t - m_l, -np.inf)
                                    ex = np.where(fin_mask, np.exp(row_l), 0.0)
                                    s_ex = float(np.sum(ex))
                                    probs_full = ex / max(s_ex, 1e-300)
                                elif has_bm:
                                    m_l = float(np.max(raw_row[fin_mask])) * inv_t
                                    row_l = np.where(fin_mask, raw_row * inv_t - m_l, -np.inf)
                                    ex = np.where(fin_mask, np.exp(row_l), 0.0)
                                    s_ex = float(np.sum(ex))
                                    probs_full = ex / max(s_ex, 1e-300)
                                else:
                                    _, lse_hi, lse_lo = compute_unshifted_lse_dd_fp64(raw_row_f32, inv_t)
                                    if u < len(d_ids_b) and d_ids_b[u]:
                                        _, need_dense_z = treespark_residual_z_sparse_dd(
                                            raw_row_f32,
                                            inv_t,
                                            lse_hi,
                                            lse_lo,
                                            d_ids_b[u],
                                            d_probs_b[u] if u < len(d_probs_b) else [],
                                        )
                                    shifted_u = raw_row * inv_t - lse_hi - lse_lo
                                    probs_full = np.exp(np.minimum(shifted_u, 0.0))
                                if u == 0:
                                    nz = probs_full[probs_full > 0.0]
                                    h1_root = float(-np.sum(nz * np.log(nz)))
                                if vocab_v <= top_s:
                                    t_ids_b.append(list(range(vocab_v)))
                                    t_probs_b.append(probs_full.tolist())
                                else:
                                    # O3B-P4 / UP7-P4 sparse S=512 support + exact lse_dd dense fallback trigger
                                    top_idx = np.argpartition(probs_full, -top_s)[-top_s:]
                                    extra_ids = set(int(x) for x in d_ids_b[u]) if u < len(d_ids_b) else set()
                                    for ch_u in range(1, n_b):
                                        if pars_b[ch_u] == u:
                                            extra_ids.add(toks_b[ch_u])
                                    sup_set = set(int(x) for x in top_idx.tolist()) | extra_ids
                                    sup_ids = sorted(sup_set)
                                    sup_probs = probs_full[sup_ids]
                                    mass = float(np.sum(sup_probs))
                                    if need_dense_z:
                                        ef_b[u] = 0
                                        fb_b.setdefault(u, probs_full.tolist())
                                    elif ef_b[u] == 1 and mass < 1.0 - 1e-12:
                                        ef_b[u] = 0
                                        fb_b.setdefault(u, probs_full.tolist())
                                    t_ids_b.append(sup_ids)
                                    t_probs_b.append(sup_probs.tolist())
                            # UP5-P3 Dual-Regime H*(N, delta) switch (RelLog AO-GBV strictly gated on
                            # Q_short K_cand>=32, K in [2,4], tau_est>=7.0, unary chain).
                            tau_b = float(tau_est[b]) if tau_est is not None else 0.0
                            k_cand_b = len(d_ids_b[0]) if d_ids_b else 0
                            regime_b = select_verifier_regime(
                                is_stochastic=is_stochastic,
                                tau_est=tau_b,
                                k_paths=int(gbv_k_paths),
                                k_cand=k_cand_b,
                                q_short_exact=bool(q_short_exact),
                                entropy_h1=h1_root,
                                node_budget=n_b,
                                requested_regime=verifier_regime,
                            )
                            if drafted_via_rellog_ao_gbv:
                                if regime_b != VerifierRegime.RELLOG_AO_GBV:
                                    raise ValueError(
                                        f"drafted_via_rellog_ao_gbv=True requires RELLOG_AO_GBV regime on row {b}, "
                                        f"got {regime_b.value} (refusing silent fallback to tree_hsd_verify_step)"
                                    )
                                draft_coins_b = [int(c) for c in rellog_gbv_draft_coins[b]]  # type: ignore[index]
                                draft_toks_b = toks_b[1:]
                                l_gbv = n_b - 1
                                aligned_ok = True
                                max_sup = 0
                                per_d_sup: list[tuple[list[int], list[float], list[float]]] = []
                                for d_i in range(l_gbv):
                                    if ef_b[d_i] != 1:
                                        aligned_ok = False
                                        break
                                    q_map: dict[int, float] = {}
                                    for idx_k, tid_k in enumerate(d_ids_b[d_i]):
                                        if 0 <= tid_k < vocab_v:
                                            q_map[tid_k] = q_map.get(tid_k, 0.0) + float(d_probs_b[d_i][idx_k])
                                    p_map: dict[int, float] = {}
                                    p_tot = 0.0
                                    for idx_k, tid_k in enumerate(t_ids_b[d_i]):
                                        pv = float(t_probs_b[d_i][idx_k])
                                        if 0 <= tid_k < vocab_v and pv > 0.0:
                                            p_tot += pv
                                            if tid_k in q_map or pv > 1e-12:
                                                p_map[tid_k] = p_map.get(tid_k, 0.0) + pv
                                    sup_ids_d = sorted(set(q_map.keys()) | set(p_map.keys()))
                                    if len(sup_ids_d) == 0 or len(sup_ids_d) > 32:
                                        aligned_ok = False
                                        break
                                    p_sup = [p_map.get(t, 0.0) for t in sup_ids_d]
                                    q_sup = [q_map.get(t, 0.0) for t in sup_ids_d]
                                    p_sum_d = float(sum(p_sup))
                                    q_sum_d = float(sum(q_sup))
                                    if (
                                        abs(p_sum_d - 1.0) > 1e-7
                                        or (p_tot > 0.0 and p_sum_d < p_tot - 1e-12)
                                        or abs(q_sum_d - 1.0) > 1e-6
                                    ):
                                        aligned_ok = False
                                        break
                                    max_sup = max(max_sup, len(sup_ids_d))
                                    per_d_sup.append((sup_ids_d, p_sup, q_sup))
                                if not aligned_ok or max_sup == 0:
                                    raise RuntimeError(
                                        f"drafted_via_rellog_ao_gbv=True failed exact sparse P/Q alignment on row {b} "
                                        "(refusing silent lossy fallback to tree_hsd_verify_step)"
                                    )
                                p_mat = np.zeros((l_gbv, max_sup), dtype=np.float64)
                                q_mat = np.zeros((l_gbv, max_sup), dtype=np.float64)
                                tid_mat = np.full((l_gbv, max_sup), -1, dtype=np.int32)
                                for d_i, (s_ids, s_p, s_q) in enumerate(per_d_sup):
                                    w_d = len(s_ids)
                                    tid_mat[d_i, :w_d] = np.asarray(s_ids, dtype=np.int32)
                                    p_mat[d_i, :w_d] = np.asarray(s_p, dtype=np.float64)
                                    q_mat[d_i, :w_d] = np.asarray(s_q, dtype=np.float64)
                                dt_arr = np.asarray(draft_toks_b, dtype=np.int32)
                                dc_arr = np.asarray(draft_coins_b, dtype=np.uint8)
                                if hasattr(spec_ext, "rellog_ao_gbv_verify_chain_np"):
                                    gbv_out = spec_ext.rellog_ao_gbv_verify_chain_np(
                                        p_mat, q_mat, int(gbv_k_paths), row_seed_u64, slots[b], eff_step_id,
                                        tid_mat, dt_arr, dc_arr,
                                    )
                                    gbv_toks = [int(t) for t in gbv_out["accepted_tokens"]]
                                    gbv_coins = [int(c) for c in gbv_out["accepted_coins"]]
                                    gbv_bonus = int(gbv_out["bonus_token"])
                                else:
                                    gbv_res = rellog_ao_gbv_verify_chain_py(
                                        p_mat.tolist(),
                                        q_mat.tolist(),
                                        int(gbv_k_paths),
                                        row_rng.uniform(0.0, 1.0, size=l_gbv).tolist(),
                                        float(row_rng.uniform(0.0, 1.0)),
                                        row_rng.uniform(0.0, 1.0, size=l_gbv).tolist(),
                                        row_rng.uniform(0.0, 1.0, size=l_gbv).tolist(),
                                        tok_ids_rows=tid_mat.tolist(),
                                        drafted_toks=draft_toks_b,
                                        drafted_coins=draft_coins_b,
                                    )
                                    gbv_toks = list(gbv_res.accepted_tokens)
                                    gbv_coins = list(gbv_res.accepted_coins)
                                    gbv_bonus = int(gbv_res.bonus_token)
                                acc_len = len(gbv_toks)
                                if (
                                    gbv_toks != draft_toks_b[:acc_len]
                                    or gbv_coins != draft_coins_b[:acc_len]
                                ):
                                    raise RuntimeError(
                                        f"RelLog AO-GBV invariant breach on row {b}: accepted trajectory diverged from forwarded (tok, coin)"
                                    )
                                acc_path = list(range(acc_len + 1))
                                emitted_b = draft_toks_b[:acc_len] + ([gbv_bonus] if gbv_bonus >= 0 else [])
                                accepted_nodes_all.append(acc_path)
                                accepted_counts.append(len(acc_path))
                                emitted_tokens_all.append(emitted_b)
                                row_off += n_b
                                continue

                            u_b = (
                                [float(x) for x in u_draws[b]]
                                if u_draws is not None
                                else row_rng.uniform(0.0, 1.0, size=3 * n_b + 4).tolist()
                            )
                            hsd_out = spec_ext.tree_hsd_verify_step(
                                token_ids=toks_b,
                                parents=pars_b,
                                is_spine_first=sf_b,
                                is_graft_det=gd_b,
                                target_ids=t_ids_b,
                                target_probs=t_probs_b,
                                draft_ids=d_ids_b,
                                draft_probs=d_probs_b,
                                exact_flags=ef_b,
                                dense_fallback_P=fb_b,
                                u_draws=u_b,
                                seed=row_seed_u64,
                            )
                            acc_path = [int(x) for x in hsd_out.accepted_nodes]
                            emitted_b = [toks_b[u] for u in acc_path[1:]] + [int(hsd_out.bonus_token)]
                            accepted_nodes_all.append(acc_path)
                            accepted_counts.append(len(acc_path))
                            emitted_tokens_all.append(emitted_b)
                            row_off += n_b

            if not committed:
                commit_res = self.commit_verify_accepted(
                    accepted_counts, accepted_nodes_all, slot_ids=slots
                )
                committed = True
        except Exception:
            if not committed:
                try:
                    self._integrated.commit_verify_accepted([0] * B, None)
                except Exception:
                    logger.warning(
                        "Failed to clear verify_stage_pending on step_treespark_verify_and_commit error",
                        exc_info=True,
                    )
            raise

        # Unconditionally keep DSparkContextCache ring synchronized on accepted path
        dspark_ring_updated = False
        last_acc_hidden = None
        raw_hidden = verify_res.get("dspark_hidden_u16")
        if raw_hidden is not None:
            cap_row_off = int(verify_res.get("dspark_capture_row_offset", 0))
            if cap_row_off != 0:
                raise RuntimeError(
                    f"step_treespark_verify_and_commit: non-zero dspark_capture_row_offset={cap_row_off}"
                )
            h_all = np.ascontiguousarray(raw_hidden, dtype=np.uint16)
            if int(h_all.shape[0]) != int(sum(seq_lens)):
                raise RuntimeError(
                    f"step_treespark_verify_and_commit: dspark_hidden rows {h_all.shape[0]} != sum(seq_lens) {sum(seq_lens)}"
                )
            acc_rows_list = []
            last_rows_list = []
            acc_lens = []
            row_off = 0
            for b in range(B):
                idx_rows = [row_off + u for u in accepted_nodes_all[b]]
                acc_rows_list.append(h_all[idx_rows])
                last_rows_list.append(h_all[idx_rows[-1] : idx_rows[-1] + 1])
                acc_lens.append(len(idx_rows))
                row_off += seq_lens[b]
            last_acc_hidden = np.ascontiguousarray(np.concatenate(last_rows_list, axis=0), dtype=np.uint16)
            if update_dspark_ring and self.dspark_has_native_mtp():
                h_acc = np.ascontiguousarray(np.concatenate(acc_rows_list, axis=0), dtype=np.uint16)
                dspark_ring_updated = self.dspark_append_context(slots, h_acc, row_lens=acc_lens)

        return {
            "ok": True,
            "accepted_nodes": accepted_nodes_all,
            "accepted_counts": accepted_counts,
            "emitted_tokens": emitted_tokens_all,
            "commit": commit_res,
            "dspark_ring_updated": dspark_ring_updated,
            "last_accepted_hidden_u16": last_acc_hidden,
            "gpu_ms": float(verify_res.get("gpu_ms", 0.0)),
            "wall_ms": float(verify_res.get("wall_ms", 0.0)),
            "wave1_bfs_hc_output": wave1_bfs_hc_output,
        }

    def step_rellog_ao_gbv_draft_and_verify(
        self,
        slot_ids: Sequence[int],
        tree_token_ids: Sequence[Sequence[int]],
        *,
        draft_ids: Sequence[Sequence[Sequence[int]]],
        draft_probs: Sequence[Sequence[Sequence[float]]],
        rellog_gbv_draft_coins: Sequence[Sequence[int]],
        gbv_k_paths: int = 2,
        tau_est: Sequence[float] | None = None,
        temperature: float = 0.6,
        q_short_exact: bool = True,
        rng_seed: int | None = None,
        step_id: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Dedicated coupled RelLog AO-GBV draft+verify entrypoint.

        Enforces `drafted_via_rellog_ao_gbv=True` so KV commit strictly matches the
        forwarded unary chain tokens `(a_t, c_t)` (never resamples mismatched tokens!).
        """
        tree_parents = [[u - 1 for u in range(len(seq))] for seq in tree_token_ids]
        return self.step_treespark_verify_and_commit(
            slot_ids=slot_ids,
            tree_token_ids=tree_token_ids,
            tree_parents=tree_parents,
            temperature=temperature,
            draft_ids=draft_ids,
            draft_probs=draft_probs,
            verifier_regime="rellog_ao_gbv",
            tau_est=tau_est,
            gbv_k_paths=gbv_k_paths,
            q_short_exact=q_short_exact,
            drafted_via_rellog_ao_gbv=True,
            rellog_gbv_draft_coins=rellog_gbv_draft_coins,
            rng_seed=rng_seed,
            step_id=step_id,
            **kwargs,
        )

    @property
    def has_loaded_weights(self) -> bool:
        """True once real model weights are loaded & finalized in P1's <=25-set ResidencyArena."""
        return bool(self._integrated is not None and self._integrated.has_loaded_weights())

    def is_ready(self) -> bool:
        """True while the underlying Metal 4.1 runtime is initialized and open."""
        return bool(not self._closed and self.runtime is not None and self.runtime.is_ready())

    @property
    def state_pool_kv_bytes(self) -> int:
        """Real P1/P2 StatePool KV residency pool bytes (NEVER MLX active cache proxy!)."""
        if not self.is_ready():
            return 0
        st = dict(self.runtime.residency_stats())
        return int(st.get("kv_pool_bytes", 0))

    @property
    def last_disk_engram_ms(self) -> float:
        """Last measured disk-streamed Engram latency in milliseconds."""
        return float(self._last_forward_telemetry.get("disk_engram_ms", 0.0))

    def set_engram_hash_tables_from_hasher(
        self,
        hasher: Any,
        *,
        vocab_size: int | None = None,
        engram_pad_id: int | None = None,
    ) -> bool:
        """Upload tokenizer-derived NgramHash tables onto GPU for Option A native checkpoints."""
        import numpy as np

        if self._integrated is None or not self._integrated.is_ready() or hasher is None:
            return False
        tmap = getattr(hasher, "token_map", None)
        if tmap is None:
            tmap = getattr(hasher, "_table", None)
        mults = getattr(hasher, "multipliers", None)
        if mults is None:
            mults = getattr(hasher, "_multipliers", None)
        if mults is None:
            mults = getattr(hasher, "mults", None)
        mods = getattr(hasher, "primes", None)
        if mods is None:
            mods = getattr(hasher, "_mods", None)
        offs = getattr(hasher, "offsets", None)
        if offs is None:
            offs = getattr(hasher, "_offsets", None)
        if (mods is None or offs is None) and hasattr(hasher, "_layers"):
            mods_list = [np.asarray(lspec[0], dtype=np.uint32).reshape(-1) for lspec in hasher._layers]
            offs_list = [np.asarray(lspec[1], dtype=np.uint32).reshape(-1) for lspec in hasher._layers]
            if mods_list:
                mods = np.stack(mods_list, axis=0)
                offs = np.stack(offs_list, axis=0)
        if tmap is None or mults is None or mods is None or offs is None:
            return False

        # Validate / pad tm_u32 to configured vocab_size (matching load_from_mlx_model!)
        target_vocab = vocab_size
        pad_id = engram_pad_id
        if (target_vocab is None or pad_id is None) and hasattr(self._integrated, "topology_info"):
            tinfo = dict(self._integrated.topology_info())
            if target_vocab is None and int(tinfo.get("vocab_size", 0)) > 0:
                target_vocab = int(tinfo["vocab_size"])
            if pad_id is None:
                pad_id = int(tinfo.get("engram_pad_id", 2))
        if target_vocab is None:
            hv = getattr(hasher, "vocab_size", None)
            if hv is not None and int(hv) > 0:
                target_vocab = int(hv)
        if pad_id is None:
            pad_id = int(getattr(hasher, "pad_id", 2))

        tm_u32 = np.ascontiguousarray(np.asarray(tmap, dtype=np.uint32).reshape(-1))
        if tm_u32.size == 0:
            raise ValueError("Engram hasher token_map is empty")
        if target_vocab is not None and target_vocab > 0:
            if tm_u32.size < target_vocab:
                pad = np.full(target_vocab - tm_u32.size, pad_id, dtype=np.uint32)
                tm_u32 = np.ascontiguousarray(np.concatenate([tm_u32, pad]))
            elif tm_u32.size > target_vocab:
                tm_u32 = np.ascontiguousarray(tm_u32[:target_vocab])

        md_arr = np.asarray(mods, dtype=np.uint32)
        of_arr = np.asarray(offs, dtype=np.uint32)
        n_tables = int(md_arr.shape[0]) if md_arr.ndim >= 2 else 1
        md_u32 = np.ascontiguousarray(md_arr.reshape(n_tables, -1))
        of_u32 = np.ascontiguousarray(of_arr.reshape(n_tables, -1))
        if md_u32.shape != of_u32.shape or md_u32.shape[1] < 24:
            raise ValueError(
                f"Invalid Engram hash primes/offsets shape: mods={md_u32.shape}, offs={of_u32.shape}"
            )
        mu_arr = np.asarray(mults, dtype=np.uint64)
        if mu_arr.ndim == 1:
            if mu_arr.size < 4:
                raise ValueError(f"Engram multipliers length {mu_arr.size} < 4")
            mu_arr = np.tile(mu_arr[:4], (n_tables, 1))
        else:
            if mu_arr.shape[0] < n_tables or mu_arr.shape[1] < 4:
                raise ValueError(f"Engram multipliers shape {mu_arr.shape} too small for {n_tables} tables")
            mu_arr = mu_arr[:n_tables, :4]
        mu_u64 = np.ascontiguousarray(mu_arr.reshape(-1))
        return bool(
            self._integrated.set_engram_hash_tables(
                tm_u32,
                int(tm_u32.size),
                mu_u64,
                md_u32,
                of_u32,
                n_tables,
            )
        )

    def _invalidate_all_stoch_cache(self) -> None:
        """Clear all per-(slot_id, generation) SpecDec cache entries and free all 32 phys rows."""
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            by_slot = getattr(self, "_v41_stoch_cache_by_slot", None)
            if by_slot is not None:
                by_slot.clear()
            slot_to_row = getattr(self, "_v41_slot_to_phys_row", None)
            if slot_to_row is not None:
                slot_to_row.clear()
            if hasattr(self, "_v41_phys_row_owner"):
                self._v41_phys_row_owner = [None] * 32
            sigs = getattr(self, "_v41_stoch_cache_sigs", None)
            if sigs is not None:
                sigs.clear()
            sig_by_slot = getattr(self, "_v41_stoch_cache_sig_by_slot", None)
            if sig_by_slot is not None:
                sig_by_slot.clear()
            self._v41_stoch_cache_sig = None
        finally:
            if lock is not None:
                lock.release()

    def _invalidate_stoch_cache_slot(self, slot_id: int) -> None:
        """Invalidate all cached SpecDec entries owned by `slot_id` and free its phys_row(s)."""
        sid = int(slot_id)
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            by_slot = getattr(self, "_v41_stoch_cache_by_slot", None)
            if by_slot is not None:
                stale_keys = [k for k in by_slot if k[0] == sid]
                for k in stale_keys:
                    by_slot.pop(k, None)
            slot_to_row = getattr(self, "_v41_slot_to_phys_row", None)
            owners = getattr(self, "_v41_phys_row_owner", None)
            if slot_to_row is not None:
                stale_row_keys = [k for k in slot_to_row if k[0] == sid]
                for k in stale_row_keys:
                    r = slot_to_row.pop(k, None)
                    if owners is not None and r is not None and 0 <= r < len(owners) and owners[r] == k:
                        owners[r] = None
            if owners is not None:
                for r in range(len(owners)):
                    owner = owners[r]
                    if owner is not None and owner[0] == sid:
                        owners[r] = None
            sigs = getattr(self, "_v41_stoch_cache_sigs", None)
            if sigs is not None:
                sigs.pop(sid, None)
            sig_by_slot = getattr(self, "_v41_stoch_cache_sig_by_slot", None)
            if sig_by_slot is not None:
                sig_by_slot.pop(sid, None)
            if not by_slot and not sigs and not sig_by_slot:
                self._v41_stoch_cache_sig = None
        finally:
            if lock is not None:
                lock.release()

    def _invalidate_stoch_cache_slots(self, slot_ids: Sequence[int] | None) -> None:
        """Invalidate ONLY participating slots (preserving disjoint decode slots across prefills!)."""
        if slot_ids is None:
            self._invalidate_all_stoch_cache()
            return
        for s in slot_ids:
            self._invalidate_stoch_cache_slot(int(s))

    def _extract_slot_ids_from_cache(self, cache: Any) -> list[int]:
        """Extract all native StatePool slot IDs referenced by a cache object or row-cache list."""
        out: list[int] = []
        if not cache:
            return out
        items = list(cache) if isinstance(cache, (list, tuple)) else [cache]
        for item in items:
            if isinstance(item, (list, tuple)):
                out.extend(self._extract_slot_ids_from_cache(item))
                continue
            sid = getattr(item, "_v41_native_slot_id", None)
            if sid is not None:
                out.append(int(sid))
            sids = getattr(item, "_v41_native_slot_ids", None)
            if sids:
                out.extend(int(x) for x in sids)
            rows = getattr(item, "_rows", None)
            if rows is not None:
                for r in rows:
                    rsid = getattr(r, "_v41_native_slot_id", None)
                    if rsid is not None:
                        out.append(int(rsid))
            stash = getattr(item, "_mtp_draft_stash", None)
            if isinstance(stash, (list, tuple)) and len(stash) >= 5 and stash[0] == "native_metal41":
                out.append(int(stash[4]))
        return list(dict.fromkeys(out))

    def _extract_multiseq_slot_ids(self, multiseq_meta: Any, cache: Any = None) -> list[int]:
        """Extract slot IDs from MultiSeqMeta (supports dict or object; slot_ids/seq_slot_ids/slot_id)."""
        if isinstance(multiseq_meta, dict):
            raw = multiseq_meta.get(
                "slot_ids",
                multiseq_meta.get("seq_slot_ids", multiseq_meta.get("slot_id")),
            )
        else:
            raw = getattr(multiseq_meta, "slot_ids", None)
            if raw is None:
                raw = getattr(multiseq_meta, "seq_slot_ids", None)
            if raw is None:
                raw = getattr(multiseq_meta, "slot_id", None)
        if raw is not None:
            if isinstance(raw, (int,)):
                return [int(raw)]
            return list(dict.fromkeys(int(x) for x in raw))
        return self._extract_slot_ids_from_cache(cache)

    def _set_stoch_cache_for_slots(
        self, slot_ids: Sequence[int], sig: tuple[Any, ...]
    ) -> list[int]:
        """Assign/reuse fixed-32 phys_row_owner entries keyed by (slot_id, generation)."""
        assigned: list[int] = []
        with self._state_lock:
            for s in slot_ids:
                sid = int(s)
                gen = self._slot_generations.get(sid, 0)
                key = (sid, gen)
                # Drop any stale generation entries for the same slot_id
                stale_keys = [k for k in self._v41_stoch_cache_by_slot if k[0] == sid and k != key]
                for k in stale_keys:
                    self._v41_stoch_cache_by_slot.pop(k, None)
                    old_r = self._v41_slot_to_phys_row.pop(k, None)
                    if old_r is not None and 0 <= old_r < 32 and self._v41_phys_row_owner[old_r] == k:
                        self._v41_phys_row_owner[old_r] = None
                row = self._v41_slot_to_phys_row.get(key)
                if row is None or self._v41_phys_row_owner[row] != key:
                    row = None
                    for r in range(32):
                        if self._v41_phys_row_owner[r] is None:
                            row = r
                            break
                    if row is None:
                        # Table full (32/32 live T>0 slots): evict oldest entry in insertion order
                        evict_key = next(iter(self._v41_slot_to_phys_row), None)
                        if evict_key is not None:
                            row = self._v41_slot_to_phys_row.pop(evict_key)
                            self._v41_stoch_cache_by_slot.pop(evict_key, None)
                            self._v41_phys_row_owner[row] = None
                    if row is not None:
                        self._v41_phys_row_owner[row] = key
                        self._v41_slot_to_phys_row[key] = row
                if row is not None:
                    # Canonical per-slot sig replaces slot tuple at index 0 with (sid, gen, phys_row)
                    # while storing full batch-agnostic filter/temp/k params.
                    self._v41_stoch_cache_by_slot[key] = sig[1:] if len(sig) >= 2 else sig
                    assigned.append(row)
            self._v41_stoch_cache_sig = sig
        return assigned

    def _stoch_cache_matches_slots(
        self, slot_ids: Sequence[int], want_sig: tuple[Any, ...]
    ) -> bool:
        """Return True iff EVERY slot in slot_ids has a live (slot_id, gen) entry matching want_sig."""
        if not slot_ids:
            return False
        want_params = want_sig[1:] if len(want_sig) >= 2 else want_sig
        with self._state_lock:
            for s in slot_ids:
                sid = int(s)
                gen = self._slot_generations.get(sid, 0)
                key = (sid, gen)
                entry = self._v41_stoch_cache_by_slot.get(key)
                if entry is None:
                    return False
                row = self._v41_slot_to_phys_row.get(key)
                if row is None or not (0 <= row < 32) or self._v41_phys_row_owner[row] != key:
                    return False
                if entry != want_params:
                    return False
            return True

    def _mark_slot_mutated(self, slot_id: int) -> None:
        """Invalidate cached export snapshots & bump generation whenever a slot is mutated or freed."""
        sid = int(slot_id)
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            gens = getattr(self, "_slot_generations", None)
            if gens is not None:
                gens[sid] = gens.get(sid, 0) + 1
            exp_meta = getattr(self, "_slot_exported_meta", None)
            if exp_meta is not None:
                exp_meta.pop(sid, None)
            exp_cache = getattr(self, "_export_snapshot_cache", None)
            if exp_cache is not None:
                stale = [k for k in exp_cache if k[0] == sid]
                for k in stale:
                    exp_cache.pop(k, None)
            # Also drop any stale-generation SpecDec cache entries for this slot (ABA guard!)
            by_slot = getattr(self, "_v41_stoch_cache_by_slot", None)
            if by_slot is not None:
                stale_spec = [k for k in by_slot if k[0] == sid]
                for k in stale_spec:
                    by_slot.pop(k, None)
            slot_to_row = getattr(self, "_v41_slot_to_phys_row", None)
            owners = getattr(self, "_v41_phys_row_owner", None)
            if slot_to_row is not None:
                stale_rows = [k for k in slot_to_row if k[0] == sid]
                for k in stale_rows:
                    r = slot_to_row.pop(k, None)
                    if owners is not None and r is not None and 0 <= r < len(owners) and owners[r] == k:
                        owners[r] = None
            sigs = getattr(self, "_v41_stoch_cache_sigs", None)
            if sigs is not None:
                sigs.pop(sid, None)
            sig_by_slot = getattr(self, "_v41_stoch_cache_sig_by_slot", None)
            if sig_by_slot is not None:
                sig_by_slot.pop(sid, None)
            if not by_slot and not sigs and not sig_by_slot:
                self._v41_stoch_cache_sig = None
        finally:
            if lock is not None:
                lock.release()

    def _bump_slot_bind_epoch(self, slot_id: int) -> int:
        """Advance per-slot bind epoch strictly on structural slot lifecycle transitions.

        NEVER called on normal decode step mutation (`_mark_slot_mutated`), so
        surviving rows in `BatchSlotBinding` keep O(1) cache hits across steps.
        """
        sid = int(slot_id)
        with self._state_lock:
            epochs = getattr(self, "_bind_epochs", None)
            if epochs is None:
                epochs = {}
                self._bind_epochs = epochs
            ep = epochs.get(sid, 0) + 1
            epochs[sid] = ep
        stoch_map = getattr(self, "_v41_stoch_cache_sig_by_slot", None)
        if stoch_map is not None:
            stoch_map.pop(sid, None)
        return ep

    def get_slot_bind_epoch(self, slot_id: int) -> int:
        with self._state_lock:
            epochs = getattr(self, "_bind_epochs", None)
            if epochs is None:
                return 0
            return epochs.get(int(slot_id), 0)

    def _slot_generation(self, slot_id: int) -> int:
        with self._state_lock:
            return self._slot_generations.get(int(slot_id), 0)

    def free_cache_slots(self, cache: Any) -> bool:
        """Release all native StatePool slot IDs attached to a DeepseekV41Cache list.

        Returns True only when every attached native slot was drained and freed cleanly;
        any slot whose GPU drain timed out retains its attribute so it is not double-allocated.
        """
        pre_sids = self._extract_slot_ids_from_cache(cache)
        if pre_sids:
            self._invalidate_stoch_cache_slots(pre_sids)
        if cache is None or not len(cache):
            return True
        all_freed = True
        seen_leases: set[int] = set()
        seen_raw_slots: set[int] = set()
        released_slot_ids: set[int] = set()

        for layer_c in cache:
            leases_list = getattr(layer_c, "_v41_native_slot_leases", None)
            if leases_list is not None:
                rem_leases = []
                rem_ids = []
                for ls in leases_list:
                    if id(ls) in seen_leases:
                        if not ls.released:
                            rem_leases.append(ls)
                            rem_ids.append(ls.slot_id)
                        continue
                    seen_leases.add(id(ls))
                    if not ls.release(force=True):
                        all_freed = False
                        rem_leases.append(ls)
                        rem_ids.append(ls.slot_id)
                    else:
                        released_slot_ids.add(int(ls.slot_id))
                setattr(layer_c, "_v41_native_slot_leases", rem_leases if rem_leases else None)
                setattr(layer_c, "_v41_native_slot_ids", rem_ids if rem_ids else None)
            else:
                slot_list = getattr(layer_c, "_v41_native_slot_ids", None)
                if slot_list is not None:
                    remaining = []
                    for s in slot_list:
                        sid = int(s)
                        if sid in seen_raw_slots:
                            continue
                        seen_raw_slots.add(sid)
                        if not self.free_slot(sid):
                            all_freed = False
                            remaining.append(sid)
                        else:
                            released_slot_ids.add(sid)
                    setattr(layer_c, "_v41_native_slot_ids", remaining if remaining else None)

            rows = list(layer_c._rows) if getattr(layer_c, "_rows", None) is not None else [layer_c]
            for r in rows:
                lease = getattr(r, "_v41_native_slot_lease", None)
                if lease is not None:
                    if id(lease) not in seen_leases:
                        seen_leases.add(id(lease))
                        if not lease.release(force=True):
                            all_freed = False
                        else:
                            released_slot_ids.add(int(lease.slot_id))
                    if lease.released:
                        released_slot_ids.add(int(lease.slot_id))
                        setattr(r, "_v41_native_slot_lease", None)
                        setattr(r, "_v41_native_slot_id", None)
                        setattr(r, "_v41_native_dirty", False)
                else:
                    s = getattr(r, "_v41_native_slot_id", None)
                    if s is not None:
                        sid = int(s)
                        if sid not in seen_raw_slots:
                            seen_raw_slots.add(sid)
                            if self.free_slot(sid):
                                released_slot_ids.add(sid)
                                setattr(r, "_v41_native_slot_id", None)
                                setattr(r, "_v41_native_dirty", False)
                            else:
                                all_freed = False
                        else:
                            setattr(r, "_v41_native_slot_id", None)
                            setattr(r, "_v41_native_dirty", False)
        if released_slot_ids:
            self._clear_stoch_cache_sig(released_slot_ids)
        if self._spec_scheduler is not None and released_slot_ids:
            for sid in released_slot_ids:
                self._spec_scheduler.release_slot(int(sid))
        return all_freed

    def allocate_slot(self) -> int:
        if self._integrated is None or not self._integrated.is_ready():
            self.init_integrated_40l_engine()
        slot = int(self._integrated.allocate_slot())
        if slot < 0 and hasattr(self._integrated, "runtime_max_slots") and hasattr(self._integrated, "resize_max_slots"):
            cur_ms = int(self._integrated.runtime_max_slots())
            if 0 < cur_ms < 256:
                next_ms = min(256, max(64, cur_ms * 2))
                self._integrated.resize_max_slots(next_ms)
                slot = int(self._integrated.allocate_slot())
        if slot < 0:
            raise RuntimeError("Native Metal 4.1 StatePool exhausted all 256 slots")
        self.dspark_reset_slot(slot)
        if self._spec_scheduler is not None:
            self._spec_scheduler.release_slot(int(slot))
        self._bump_slot_bind_epoch(slot)
        self._mark_slot_mutated(slot)
        return slot

    def free_slot(self, slot_id: int) -> bool:
        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is not None and self._integrated.is_ready():
            ok = bool(self._integrated.free_slot(int(slot_id)))
            if ok:
                self.dspark_reset_slot(int(slot_id))
                if self._spec_scheduler is not None:
                    self._spec_scheduler.release_slot(int(slot_id))
                self._bump_slot_bind_epoch(slot_id)
                self._mark_slot_mutated(slot_id)
            return ok
        return False

    def reset_slot(self, slot_id: int) -> bool:
        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is not None and self._integrated.is_ready():
            ok = bool(self._integrated.reset_slot(int(slot_id)))
            if ok:
                self.dspark_reset_slot(int(slot_id))
                if self._spec_scheduler is not None:
                    self._spec_scheduler.release_slot(int(slot_id))
                self._bump_slot_bind_epoch(slot_id)
                self._mark_slot_mutated(slot_id)
            return ok
        return False

    def get_slot_pos(self, slot_id: int) -> int:
        if self._integrated is None or not self._integrated.is_ready():
            return 0
        return int(self._integrated.get_slot_pos(int(slot_id)))

    def set_slot_pos(self, slot_id: int, pos: int) -> None:
        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is not None and self._integrated.is_ready():
            self._integrated.set_slot_pos(int(slot_id), int(pos))
            self._bump_slot_bind_epoch(slot_id)
            self._mark_slot_mutated(slot_id)

    def load_checkpoint_option_a(
        self,
        model_dir: str | Path,
        *,
        promote_engram_to_ram: bool | None = None,
        max_layers: int = 40,
        n_kv_pages_cap: int = _DESIGN_B_KV_SLAB_PAGES,
        strict_dec1_exact_40l_c4: bool | None = None,
        opt_in_moe_w32_skip: bool | None = None,
        load_dspark_mtp: bool | None = None,
        draft_head_mode: int = 0,
        opt_in_kv_codec: str | None = None,
        opt_in_kv_rot_mode: str | None = None,
        opt_in_idx_turbo2: bool | None = None,
        set12_head_option: int | str | None = None,
        t0_shortlist_tau: float = 2.0,
        opt_in_dense_mxfp6_e2m3: bool | None = None,
        dense_mxfp6_e2m3_variant: str | None = None,
        dense_mxfp6_e2m3_reuse_s_orig: bool | None = None,
        opt_in_moe_p11_7b: bool | None = None,
        opt_in_moe_p12_11b_mid: bool | None = None,
        opt_in_moe_p11_h2_lut: bool | None = None,
        opt_in_act_mxfp8_tierb: bool | None = None,
    ) -> dict[str, Any]:
        """Stream an unpacked `.safetensors` DeepSeek-V4.1 checkpoint directly into native Metal 4.1
        via Option A direct pread + ARM64 NEON packing (Hybrid 36L B2 14S2 + 4L C4 default;
        opt-in `strict_dec1_exact_40l_c4=True` / `OMLX_V41_STRICT_DEC1_EXACT=1` -> 40L C4;
        Design B lazy POT KV slabs 131072..655360 [or 1,441,792 when TB-2 opt-in KV codec active];
        RAM ECF4 default per PREFERENCES_LOCKED_v13;

        opt-in Track B `--opt-in-dense-mxfp6-e2m3` STRICTLY OFF by default;
        Track B UP6-TB2 `opt_in_moe_p11_7b` / `opt_in_moe_p12_11b_mid` strictly OFF by default;
        opt-in `opt_in_act_mxfp8_tierb=True` / `--opt-in-act-mxfp8-tierb` -> UP6-TB3 MXFP8, OFF by default;
        Design B lazy POT KV slabs 131072..655360; RAM ECF4 default per PREFERENCES_LOCKED_v13;
        co-resident 1214-native q4 DSpark MTP in Set 12 when enabled)."""
        if promote_engram_to_ram is None:
            from .engram import engram_ram_promote_enabled

            promote_engram_to_ram = engram_ram_promote_enabled()
        eff_strict_c4 = (
            strict_dec1_exact_enabled()
            if strict_dec1_exact_40l_c4 is None
            else bool(strict_dec1_exact_40l_c4)
        )
        tb2_cfg = resolve_turbo_kv_codec_config(
            opt_in_kv_codec=opt_in_kv_codec,
            opt_in_kv_rot_mode=opt_in_kv_rot_mode,
            opt_in_idx_turbo2=opt_in_idx_turbo2,
        )
        max_kv_pages_cap = (
            int(tb2_cfg.max_ref_pages)
            if tb2_cfg.opt_in_kv_codec != "none"
            else _DESIGN_B_MAX_KV_PAGES_CAP
        )
        eff_kv_cap = max(1024, min(int(n_kv_pages_cap), max_kv_pages_cap))
        if self._integrated is None or not self._integrated.is_ready():
            self.init_integrated_40l_engine(
                n_kv_pages_cap=eff_kv_cap,
                opt_in_kv_codec=tb2_cfg.opt_in_kv_codec,
                opt_in_kv_rot_mode=tb2_cfg.opt_in_kv_rot_mode,
                opt_in_idx_turbo2=tb2_cfg.opt_in_idx_turbo2,
            )
        tb3_cfg = getattr(self, "_tb3_config", None)
        if tb3_cfg is not None and not tb3_cfg.is_track_a_untouched:
            self._integrated.set_tb3_opt_in_config(
                int(self._tb3_config.engram_codec_id),
                int(self._tb3_config.pq_code_bytes),
                bool(self._tb3_config.opt_in_moe_q3_g64),
            )
        from .head import resolve_set12_head_option

        eff_set12_opt = resolve_set12_head_option(set12_head_option)
        if not self._integrated.set_set12_head_option(int(eff_set12_opt), float(t0_shortlist_tau)):
            raise RuntimeError(
                f"set_set12_head_option({eff_set12_opt}, tau={t0_shortlist_tau}) rejected before checkpoint load"
            )

        eff_tb3 = (
            configure_up6_tb3_opt_in_from_cli()
            if opt_in_act_mxfp8_tierb is None
            else bool(opt_in_act_mxfp8_tierb)
        )
        eff_opt_in_skip = (
            opt_in_moe_w32_skip_enabled()
            if opt_in_moe_w32_skip is None
            else bool(opt_in_moe_w32_skip)
        )
        eff_e2m3 = (
            dense_mxfp6_e2m3_enabled()
            if opt_in_dense_mxfp6_e2m3 is None
            else bool(opt_in_dense_mxfp6_e2m3)
        )
        eff_e2m3_variant = (
            _DEFAULT_E2M3_VARIANT_FN()
            if dense_mxfp6_e2m3_variant is None
            else str(dense_mxfp6_e2m3_variant).strip().lower()
        )
        if eff_e2m3_variant not in _UP6_TB1_VARIANT_TO_MODE:
            raise ValueError(
                f"Invalid dense_mxfp6_e2m3_variant {eff_e2m3_variant!r}; expected one of {UP6_TB1_VARIANTS}"
            )
        eff_e2m3_mode = _UP6_TB1_VARIANT_TO_MODE[eff_e2m3_variant]
        eff_e2m3_reuse = (
            _DEFAULT_E2M3_REUSE_FN()
            if dense_mxfp6_e2m3_reuse_s_orig is None
            else bool(dense_mxfp6_e2m3_reuse_s_orig)
        )
        eff_tb2_p11 = opt_in_moe_p11_7b_enabled() if opt_in_moe_p11_7b is None else bool(opt_in_moe_p11_7b)
        eff_tb2_p12 = opt_in_moe_p12_11b_mid_enabled() if opt_in_moe_p12_11b_mid is None else bool(opt_in_moe_p12_11b_mid)
        eff_tb2_h2 = opt_in_moe_p11_h2_lut_enabled() if opt_in_moe_p11_h2_lut is None else bool(opt_in_moe_p11_h2_lut)
        if eff_tb2_p11 and eff_tb2_p12:
            raise ValueError("--opt-in-moe-p11-7b and --opt-in-moe-p12-11b-mid are mutually exclusive")
        eff_portfolio_name = moe_scales_portfolio()
        eff_portfolio = moe_scale_portfolio_enum(eff_portfolio_name)
        if eff_portfolio_name == "c4-exact":
            eff_strict_c4 = True
        if eff_tb3:
            prior_topo = (
                dict(self._integrated.topology_info())
                if hasattr(self._integrated, "topology_info")
                else {}
            )
            self._integrated.configure_topology(
                {
                    "strict_dec1_exact_40l_c4": eff_strict_c4,
                    "opt_in_act_mxfp8_tierb": True,
                    "moe_scale_portfolio": eff_portfolio,
                    "opt_in_kv_codec": int(prior_topo.get("opt_in_kv_codec", 0)),
                    "opt_in_idx_codec": int(prior_topo.get("opt_in_idx_codec", 0)),
                    "opt_in_kv_rot_attn_mode": int(prior_topo.get("opt_in_kv_rot_attn_mode", 0)),
                    "opt_in_nondet_moe_combine": bool(prior_topo.get("opt_in_nondet_moe_combine", False)),
                    "opt_in_ane_late_dense": bool(prior_topo.get("opt_in_ane_late_dense", False)),
                }
            )
            self._integrated.set_set12_head_option(int(eff_set12_opt), float(t0_shortlist_tau))
        if hasattr(self._integrated, "set_moe_scale_portfolio"):
            self._integrated.set_moe_scale_portfolio(int(eff_portfolio))
        if hasattr(self._integrated, "configure_dense_mxfp6_e2m3"):
            self._integrated.configure_dense_mxfp6_e2m3(
                bool(eff_e2m3), int(eff_e2m3_mode), bool(eff_e2m3_reuse)
            )
        elif eff_e2m3:
            raise RuntimeError(
                "UP6-TB1 --opt-in-dense-mxfp6-e2m3 requested, but native extension lacks "
                "configure_dense_mxfp6_e2m3(); rebuild _v41_metal41_ext."
            )
        prev_env_skip = os.environ.get("OMLX_V41_OPT_IN_MOE_W32_SKIP")
        try:
            if eff_opt_in_skip:
                os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = "1"
            else:
                os.environ.pop("OMLX_V41_OPT_IN_MOE_W32_SKIP", None)
            res = dict(
                self._integrated.load_checkpoint_option_a(
                    str(model_dir),
                    bool(promote_engram_to_ram),
                    int(max_layers),
                    bool(eff_strict_c4),
                    bool(eff_tb2_p11),
                    bool(eff_tb2_p12),
                    bool(eff_tb2_h2),
                )
            )
        finally:
            if prev_env_skip is None:
                os.environ.pop("OMLX_V41_OPT_IN_MOE_W32_SKIP", None)
            else:
                os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = prev_env_skip
        if not res.get("ok", False):
            raise RuntimeError(f"load_checkpoint_option_a failed: {res.get('error')}")
        self._engram_posture = "ram_ecf4" if promote_engram_to_ram else "disk_stream"
        res["strict_dec1_exact_40l_c4"] = eff_strict_c4
        res["moe_scale_portfolio"] = eff_portfolio_name
        res["opt_in_moe_w32_skip"] = eff_opt_in_skip
        res["opt_in_dense_mxfp6_e2m3"] = eff_e2m3
        res["dense_mxfp6_e2m3_variant"] = eff_e2m3_variant
        res["dense_mxfp6_e2m3_reuse_s_orig"] = eff_e2m3_reuse
        res["opt_in_moe_p11_7b"] = eff_tb2_p11
        res["opt_in_moe_p12_11b_mid"] = eff_tb2_p12
        res["opt_in_moe_p11_h2_lut"] = eff_tb2_h2
        res["opt_in_act_mxfp8_tierb"] = eff_tb3
        res["n_kv_pages_cap_initial"] = eff_kv_cap
        tb3_cfg = getattr(self, "_tb3_config", None)
        if tb3_cfg is not None and not tb3_cfg.is_track_a_untouched:
            res["tb3_opt_in"] = dict(self._integrated.tb3_opt_in_status())
        res["set12_head_option"] = int(eff_set12_opt)
        res["t0_shortlist_group_size"] = int(self._integrated.t0_shortlist_group_size())
        res["t0_shortlist_tau"] = float(self._integrated.t0_shortlist_tau())

        eff_load_mtp = (
            (native_dspark_mtp_enabled() and int(max_layers) == 40)
            if load_dspark_mtp is None
            else bool(load_dspark_mtp)
        )
        if eff_load_mtp:
            dspark_res = self.load_dspark_mtp_from_safetensors(
                model_dir,
                draft_head_mode=int(draft_head_mode),
                co_resident_set12=True,
            )
            res["dspark_mtp"] = dspark_res
        return res

    def load_from_mlx_model(
        self,
        language_model: Any,
        *,
        n_kv_pages_cap: int = 1024,
        promote_engram_to_ram: bool | None = None,
        strict_dec1_exact_40l_c4: bool | None = None,
        opt_in_kv_codec: str | None = None,
        opt_in_kv_rot_mode: str | None = None,
        opt_in_idx_turbo2: bool | None = None,
        opt_in_act_mxfp8_tierb: bool | None = None,
    ) -> dict[str, Any]:
        """Load weights & topology directly from an in-memory DeepSeek-V4.1 MLX LanguageModel into
        the unified native Metal 4.1 engine (used for fast deterministic parity & hybrid loading)."""
        import mlx.core as mx
        import numpy as np

        if promote_engram_to_ram is None:
            from .engram import engram_ram_promote_enabled

            promote_engram_to_ram = engram_ram_promote_enabled()
        else:
            promote_engram_to_ram = bool(promote_engram_to_ram)

        if self._integrated is None or not self._integrated.is_ready():
            self.init_integrated_40l_engine(
                n_kv_pages_cap=n_kv_pages_cap,
                opt_in_kv_codec=opt_in_kv_codec,
                opt_in_kv_rot_mode=opt_in_kv_rot_mode,
                opt_in_idx_turbo2=opt_in_idx_turbo2,
            )
        tb3_cfg = getattr(self, "_tb3_config", None)
        if tb3_cfg is not None and not tb3_cfg.is_track_a_untouched:
            self._integrated.set_tb3_opt_in_config(
                int(self._tb3_config.engram_codec_id),
                int(self._tb3_config.pq_code_bytes),
                bool(self._tb3_config.opt_in_moe_q3_g64),
            )

        def _to_bf16_u16(arr: Any) -> np.ndarray:
            a = mx.contiguous(arr.astype(mx.bfloat16))
            mx.eval(a)
            return np.ascontiguousarray(np.asarray(a.view(mx.uint16), dtype=np.uint16))

        def _to_f32(arr: Any) -> np.ndarray:
            a = mx.contiguous(arr.astype(mx.float32))
            mx.eval(a)
            return np.ascontiguousarray(np.asarray(a, dtype=np.float32))

        def _to_u32(arr: Any) -> np.ndarray:
            a = mx.contiguous(arr.astype(mx.uint32))
            mx.eval(a)
            return np.ascontiguousarray(np.asarray(a, dtype=np.uint32))

        def _to_u8(arr: Any) -> np.ndarray:
            a = mx.contiguous(arr.astype(mx.uint8))
            mx.eval(a)
            return np.ascontiguousarray(np.asarray(a, dtype=np.uint8))

        def _mxfp8_pair(mod: Any, n_rows: int) -> tuple[np.ndarray, np.ndarray, bool]:
            if hasattr(mod, "scales"):
                w_u32 = _to_u32(mod.weight)
                s_u8 = _to_u8(mod.scales)
                is_2d = (s_u8.ndim >= 2 and int(s_u8.shape[-2]) == (n_rows + 31) // 32)
                return w_u32, s_u8, is_2d
            # Quantize BF16/FP32 weight to exact 2D [32,32] MXFP8 only if caller passed unquantized linear
            w_bf = mx.contiguous(mod.weight.astype(mx.bfloat16))
            wq, ws = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")
            mx.eval(wq, ws)
            w_u32 = np.ascontiguousarray(np.asarray(wq, dtype=np.uint32))
            s_u8 = np.ascontiguousarray(np.asarray(ws, dtype=np.uint8))
            is_2d = (s_u8.ndim >= 2 and int(s_u8.shape[-2]) == (n_rows + 31) // 32)
            return w_u32, s_u8, is_2d

        c = language_model._config
        score_map = {"sigmoid": 0, "softmax": 1, "sqrtsoftplus": 2}
        prior_topo: dict[str, Any] = {}
        if hasattr(self._integrated, "topology_info"):
            try:
                prior_topo = dict(self._integrated.topology_info())
            except Exception:
                prior_topo = {}
        eff_portfolio_name = moe_scales_portfolio()
        eff_portfolio = moe_scale_portfolio_enum(eff_portfolio_name)
        eff_strict = (
            strict_dec1_exact_enabled() or eff_portfolio_name == "c4-exact"
            if strict_dec1_exact_40l_c4 is None
            else bool(strict_dec1_exact_40l_c4)
        )
        prior_set12_head_option = int(prior_topo.get("set12_head_option", 0))
        prior_t0_shortlist_tau = float(prior_topo.get("t0_shortlist_tau", 0.0))
        topo_cfg = {
            "num_layers": int(c.n_layers),
            "vocab_size": int(c.vocab_size),
            "n_routed_experts": int(c.n_routed_experts),
            "topk": int(c.n_activated_experts),
            "score_func": int(score_map.get(str(c.score_func).lower(), 2)),
            "norm_topk_prob": bool(c.norm_topk_prob),
            "gate_temp": float(c.gate_temp),
            "route_scale": float(c.route_scale),
            "norm_eps": float(c.norm_eps),
            "hc_eps": float(c.hc_eps),
            "swiglu_limit": float(c.swiglu_limit),
            "sinkhorn_iters": int(c.hc_sinkhorn_iters),
            "rope_theta": float(c.rope_theta),
            "compress_rope_theta": float(c.compress_rope_theta),
            "original_seq_len": int(c.original_seq_len),
            "rope_factor": float(c.rope_factor),
            "beta_fast": float(c.beta_fast),
            "beta_slow": float(c.beta_slow),
            "candidate_source_layer": int(c.candidate_source_layer),
            "engram_pad_id": int(getattr(c, "engram_pad_id", 2)),
            "compress_ratios": [int(r) for r in c.compress_ratios[: c.n_layers]],
            "kv_source_layers": [int(x) for x in c.kv_source_layers if int(x) < int(c.n_layers)],
            "index_source_layers": [int(x) for x in c.index_source_layers if int(x) < int(c.n_layers)],
            "engram_layer_ids": [int(x) for x in c.engram_layer_ids if int(x) < int(c.n_layers)],
            "strict_dec1_exact_40l_c4": eff_strict,
            "moe_scale_portfolio": int(
                eff_portfolio if eff_portfolio != 0 else prior_topo.get("moe_scale_portfolio", 0)
            ),
            "opt_in_kv_codec": int(prior_topo.get("opt_in_kv_codec", 0)),
            "opt_in_idx_codec": int(prior_topo.get("opt_in_idx_codec", 0)),
            "opt_in_kv_rot_attn_mode": int(prior_topo.get("opt_in_kv_rot_attn_mode", 0)),
            "opt_in_nondet_moe_combine": bool(prior_topo.get("opt_in_nondet_moe_combine", False)),
            "opt_in_ane_late_dense": bool(prior_topo.get("opt_in_ane_late_dense", False)),
            "opt_in_moe_w32_skip": opt_in_moe_w32_skip_enabled(),
            "opt_in_act_mxfp8_tierb": (
                configure_up6_tb3_opt_in_from_cli()
                if opt_in_act_mxfp8_tierb is None
                else bool(opt_in_act_mxfp8_tierb)
            ),
            "set12_head_option": prior_set12_head_option,
            "t0_shortlist_tau": prior_t0_shortlist_tau,
        }
        self._integrated.configure_topology(topo_cfg)
        if prior_set12_head_option != 0 and hasattr(self._integrated, "set_set12_head_option"):
            self._integrated.set_set12_head_option(prior_set12_head_option, prior_t0_shortlist_tau)

        # Global weights: embed, head, final norm + optional Engram hasher metadata
        emb_u16 = _to_bf16_u16(language_model.embed.weight)
        head_u16 = _to_bf16_u16(language_model.head.weight)
        fn_u16 = _to_bf16_u16(language_model.norm.weight)

        tmap = mults = mods = offs = None
        engram_num_tables = 0
        hasher = getattr(language_model, "_hasher", None)
        if hasher is not None and c.engram_layer_ids:
            # Extract canonical token map, shared mults[4], per-table primes/mods & head offsets
            raw_tmap = getattr(hasher, "_table", None)
            if raw_tmap is None:
                raw_tmap = getattr(hasher, "token_map", None)
            if raw_tmap is not None:
                tmap = np.ascontiguousarray(np.asarray(raw_tmap, dtype=np.uint32))
                if tmap.size < int(c.vocab_size):
                    pad = np.full(int(c.vocab_size) - tmap.size, int(c.engram_pad_id), dtype=np.uint32)
                    tmap = np.concatenate([tmap, pad])
                else:
                    tmap = tmap[: int(c.vocab_size)]
            raw_mults = getattr(hasher, "multipliers", None)
            if raw_mults is None:
                raw_mults = getattr(hasher, "_multipliers", None)
            if raw_mults is None:
                raw_mults = getattr(hasher, "mults", None)
            # Extract per-table primes/offsets from hasher.primes / offsets or _mods / _offsets
            mods_list, offs_list = [], []
            raw_mods = getattr(hasher, "primes", None)
            if raw_mods is None:
                raw_mods = getattr(hasher, "_mods", None)
            raw_offs = getattr(hasher, "offsets", None)
            if raw_offs is None:
                raw_offs = getattr(hasher, "_offsets", None)
            if raw_mods is not None and raw_offs is not None:
                mods_arr = np.asarray(raw_mods, dtype=np.uint32)
                offs_arr = np.asarray(raw_offs, dtype=np.uint32)
                engram_num_tables = int(mods_arr.shape[0]) if mods_arr.ndim >= 2 else 1
                mods = np.ascontiguousarray(mods_arr.reshape(-1))
                offs = np.ascontiguousarray(offs_arr.reshape(-1))
            elif hasattr(hasher, "_layers"):
                for lspec in hasher._layers:
                    mods_list.append(np.asarray(lspec[0], dtype=np.uint32).reshape(-1))
                    offs_list.append(np.asarray(lspec[1], dtype=np.uint32).reshape(-1))
                if mods_list:
                    engram_num_tables = len(mods_list)
                    mods = np.ascontiguousarray(np.concatenate(mods_list))
                    offs = np.ascontiguousarray(np.concatenate(offs_list))
            if raw_mults is not None and engram_num_tables > 0:
                mu_arr = np.asarray(raw_mults, dtype=np.uint64)
                if mu_arr.ndim == 1:
                    mu_arr = np.tile(mu_arr[:4], (engram_num_tables, 1))
                else:
                    mu_arr = mu_arr[:engram_num_tables, :4]
                mults = np.ascontiguousarray(mu_arr.reshape(-1))

        self._integrated.load_global_weights(
            emb_u16, head_u16, fn_u16,
            tmap, mults, mods, offs, int(engram_num_tables),
        )

        # Load Engram tables (RAM ECF4 default per PREFERENCES_LOCKED_v12/v13; disk/host-streamed when opt-out)
        engram_ids = [int(x) for x in c.engram_layer_ids if int(x) < int(c.n_layers)]
        for ti, lid in enumerate(engram_ids):
            layer = language_model.layers[lid]
            if "engram" not in layer:
                continue
            emb = layer.engram.embed
            if hasattr(emb, "_weight_path") and getattr(emb, "_weight_key", None):
                self._integrated.open_disk_engram_table(
                    ti, str(emb._weight_path), str(emb._weight_key), str(emb._scale_key)
                )
            elif hasattr(emb, "weight") and hasattr(emb, "scales"):
                ew = _to_u8(emb.weight.view(mx.uint8) if emb.weight.dtype == mx.uint32 else emb.weight)
                es = _to_u8(emb.scales)
                self._integrated.load_host_engram_table(
                    ti, ew, es, int(ew.shape[0]), bool(promote_engram_to_ram)
                )
            elif hasattr(emb, "weight"):
                # Quantize BF16 embedding table losslessly into FP8+UE8M0 for parity test
                wb = mx.contiguous(emb.weight.astype(mx.bfloat16))
                wq, ws = mx.quantize(wb, group_size=32, bits=8, mode="mxfp8")
                mx.eval(wq, ws)
                ew = np.ascontiguousarray(np.asarray(wq.view(mx.uint8), dtype=np.uint8))
                es = np.ascontiguousarray(np.asarray(ws, dtype=np.uint8))
                self._integrated.load_host_engram_table(
                    ti, ew, es, int(ew.shape[0]), bool(promote_engram_to_ram)
                )

        # Load per-layer weights
        for l_idx in range(int(c.n_layers)):
            layer = language_model.layers[l_idx]
            attn = layer.attn
            ffn = layer.ffn
            wq_a_w, wq_a_s, wq_a_2d = _mxfp8_pair(attn.wq_a, int(c.q_lora_rank))
            wkv_w, wkv_s, wkv_2d = _mxfp8_pair(attn.wkv, int(c.head_dim))
            wq_b_w, wq_b_s, wq_b_2d = _mxfp8_pair(attn.wq_b, int(c.n_heads * c.head_dim))
            wo_b_w, wo_b_s, wo_b_2d = _mxfp8_pair(attn.wo_b, int(c.dim))

            td: dict[str, Any] = {
                "wq_a_w": wq_a_w, "wq_a_s": wq_a_s, "wq_a_s_is_2d": wq_a_2d,
                "wkv_w": wkv_w, "wkv_s": wkv_s, "wkv_s_is_2d": wkv_2d,
                "wq_b_w": wq_b_w, "wq_b_s": wq_b_s, "wq_b_s_is_2d": wq_b_2d,
                "wo_b_w": wo_b_w, "wo_b_s": wo_b_s, "wo_b_s_is_2d": wo_b_2d,
                "q_norm_bf16": _to_bf16_u16(attn.q_norm.weight),
                "kv_norm_bf16": _to_bf16_u16(attn.kv_norm.weight),
                "attn_sinks_fp32": _to_f32(attn.attn_sink),
                "attn_norm_bf16": _to_bf16_u16(layer.attn_norm.weight),
                "ffn_norm_bf16": _to_bf16_u16(layer.ffn_norm.weight),
                "hc_attn_fn_fp32": _to_f32(layer.hc_attn_fn),
                "hc_attn_base_fp32": _to_f32(layer.hc_attn_base),
                "hc_attn_scale_fp32": _to_f32(layer.hc_attn_scale),
                "hc_ffn_fn_fp32": _to_f32(layer.hc_ffn_fn),
                "hc_ffn_base_fp32": _to_f32(layer.hc_ffn_base),
                "hc_ffn_scale_fp32": _to_f32(layer.hc_ffn_scale),
                "gate_bias_fp32": _to_f32(ffn.gate.bias),
                "gate_bias_vl_fp32": _to_f32(ffn.gate.bias_vl) if "bias_vl" in ffn.gate else None,
                **_pack_gate_weight_entry(ffn.gate.weight, mx, _to_bf16_u16, _to_f32),
            }
            if hasattr(attn.wo_a, "scales"):
                wo_a_w, wo_a_s, wo_a_2d = _mxfp8_pair(attn.wo_a, int(c.o_groups * c.o_lora_rank))
                td["wo_a_w"] = wo_a_w
                td["wo_a_s"] = wo_a_s
                td["wo_a_s_is_2d"] = wo_a_2d
            else:
                td["wo_a_bf16"] = _to_bf16_u16(attn.wo_a.weight)

            # Routed MoE MXFP4
            td["experts_w1_u32"] = _to_u32(ffn.experts.w1.weight)
            td["experts_w1_s"] = _to_u8(ffn.experts.w1.scales)
            td["experts_w3_u32"] = _to_u32(ffn.experts.w3.weight)
            td["experts_w3_s"] = _to_u8(ffn.experts.w3.scales)
            td["experts_w2_u32"] = _to_u32(ffn.experts.w2.weight)
            td["experts_w2_s"] = _to_u8(ffn.experts.w2.scales)

            # Shared Experts MXFP8 2D
            sw1_w, sw1_s, sw1_2d = _mxfp8_pair(ffn.shared_experts.w1, int(c.moe_inter_dim))
            sw3_w, sw3_s, sw3_2d = _mxfp8_pair(ffn.shared_experts.w3, int(c.moe_inter_dim))
            sw2_w, sw2_s, sw2_2d = _mxfp8_pair(ffn.shared_experts.w2, int(c.dim))
            td.update({
                "shared_w1_w": sw1_w, "shared_w1_s": sw1_s, "shared_w1_s_is_2d": sw1_2d,
                "shared_w3_w": sw3_w, "shared_w3_s": sw3_s, "shared_w3_s_is_2d": sw3_2d,
                "shared_w2_w": sw2_w, "shared_w2_s": sw2_s, "shared_w2_s_is_2d": sw2_2d,
            })

            if hasattr(attn, "compressor"):
                td["comp_wkv_bf16"] = _to_bf16_u16(attn.compressor.wkv.weight)
                td["comp_norm_bf16"] = _to_bf16_u16(attn.compressor.norm.weight)
                if hasattr(attn.compressor, "wgate"):
                    td["comp_wgate_bf16"] = _to_bf16_u16(attn.compressor.wgate.weight)
            if hasattr(attn, "indexer"):
                iq_w, iq_s, iq_2d = _mxfp8_pair(attn.indexer.wq_b, int(c.index_n_heads * c.index_head_dim))
                td["idx_wq_b_w"] = iq_w
                td["idx_wq_b_s"] = iq_s
                td["idx_wq_b_s_is_2d"] = iq_2d
                td["idx_weights_proj_bf16"] = _to_bf16_u16(attn.indexer.weights_proj.weight)
                if hasattr(attn.indexer, "wk"):
                    td["idx_wk_bf16"] = _to_bf16_u16(attn.indexer.wk.weight)
                    td["idx_k_norm_bf16"] = _to_bf16_u16(attn.indexer.k_norm.weight)
            if "engram" in layer:
                ew_w, ew_s, ew_2d = _mxfp8_pair(layer.engram.wkv, int(c.dim * (c.hc_mult + 1)))
                td["engram_wkv_w"] = ew_w
                td["engram_wkv_s"] = ew_s
                td["engram_wkv_s_is_2d"] = ew_2d
                td["engram_q_weight_bf16"] = _to_bf16_u16(layer.engram.q_weight)
                td["engram_k_weight_bf16"] = _to_bf16_u16(layer.engram.k_weight)

            self._integrated.load_layer_weights(l_idx, td)

        self._integrated.finalize_loaded_weights()
        res: dict[str, Any] = {
            "ok": True,
            "num_layers": int(c.n_layers),
            "arena_stats": self.residency_stats(),
        }
        tb3_cfg = getattr(self, "_tb3_config", None)
        if tb3_cfg is not None and not tb3_cfg.is_track_a_untouched:
            res["tb3_opt_in"] = dict(self._integrated.tb3_opt_in_status())
        return res

    def _get_or_export_slot_snapshot(
        self,
        slot_id: int,
        *,
        row_range_tokens: tuple[int, int] | None = None,
    ) -> tuple[dict[str, Any], int, tuple[tuple[int, ...], ...]]:
        """Export GPU StatePool data for `slot_id`, caching full snapshots by (slot_id, slot_pos, gen)
        so materializing all 40 layers triggers ONLY ONE native export_slot_state() call."""
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("Native Metal 4.1 IntegratedForwardEngine is not ready for export_slot_state")
        sid = int(slot_id)
        slot_pos = self.get_slot_pos(sid)
        slot_gen = self._slot_generation(sid)
        if row_range_tokens is None:
            cache_key = (sid, slot_pos, slot_gen)
            with self._state_lock:
                cached = self._export_snapshot_cache.get(cache_key)
                if cached is not None:
                    meta = self._slot_exported_meta.get(sid)
                    page_ids_t = meta[2] if meta is not None else ((), (), (), ())
                    return cached, slot_gen, page_ids_t
            res = dict(self._integrated.export_slot_state(sid))
            if not res.get("ok", False):
                raise RuntimeError(f"export_slot_state(slot={sid}) failed: {res.get('error')}")
            page_ids_t = tuple(
                tuple(int(p) for p in src_pages)
                for src_pages in res.get("page_ids", ([], [], [], []))
            )
            exported_pos = int(res.get("slot_pos", slot_pos))
            with self._state_lock:
                stale = [k for k in self._export_snapshot_cache if k[0] == sid]
                for k in stale:
                    self._export_snapshot_cache.pop(k, None)
                self._export_snapshot_cache[(sid, exported_pos, slot_gen)] = res
                self._slot_exported_meta[sid] = (slot_gen, exported_pos, page_ids_t)
            return res, slot_gen, page_ids_t

        tok_start, tok_end = int(row_range_tokens[0]), int(row_range_tokens[1])
        row_start_by_src = [tok_start // r for r in _KV_SRC_RATIOS]
        row_end_by_src = [tok_end // r for r in _KV_SRC_RATIOS]
        res = dict(self._integrated.export_slot_state(sid, row_start_by_src, row_end_by_src))
        if not res.get("ok", False):
            raise RuntimeError(
                f"export_slot_state(slot={sid}, range={row_range_tokens}) failed: {res.get('error')}"
            )
        page_ids_t = tuple(
            tuple(int(p) for p in src_pages)
            for src_pages in res.get("page_ids", ([], [], [], []))
        )
        return res, slot_gen, page_ids_t

    def _build_row_tensors_from_snapshot(
        self,
        layer_idx: int,
        snap: dict[str, Any],
    ) -> tuple[list[Any], int, Any]:
        """Pure builder: construct canonical 7-slot MLX tensors for one layer from an export snapshot
        without mutating any cache object."""
        import mlx.core as mx
        import numpy as np

        slot_pos = int(snap.get("slot_pos", -1))
        token_count = max(0, slot_pos + 1)

        slot_0 = mx.array([token_count], dtype=mx.int32)

        win_ring = np.asarray(snap["win_ring"], dtype=np.uint8)
        if layer_idx < int(win_ring.shape[0]) and int(win_ring.shape[1]) > 0:
            slot_1 = mx.array(np.ascontiguousarray(win_ring[layer_idx : layer_idx + 1]))
        else:
            slot_1 = mx.zeros((1, 0, _WIN_ROW_BYTES), dtype=mx.uint8)

        kv_src = _KV_SRC_MAP.get(int(layer_idx))
        if kv_src is not None:
            kv_arr = np.asarray(snap["kv_rows"][kv_src], dtype=np.uint8)
            idx_arr = np.asarray(snap["idx_rows"][kv_src], dtype=np.uint8)
            slot_2 = (
                mx.array(np.ascontiguousarray(kv_arr[None, :, :]))
                if kv_arr.size > 0
                else mx.zeros((1, 0, _KV_ROW_BYTES), dtype=mx.uint8)
            )
            slot_3 = (
                mx.array(np.ascontiguousarray(idx_arr[None, :, :]))
                if idx_arr.size > 0
                else mx.zeros((1, 0, _IDX_ROW_BYTES), dtype=mx.uint8)
            )
        else:
            slot_2 = mx.zeros((1, 0, _KV_ROW_BYTES), dtype=mx.uint8)
            slot_3 = mx.zeros((1, 0, _IDX_ROW_BYTES), dtype=mx.uint8)

        r2_idx = _RATIO2_SRC_MAP.get(int(layer_idx))
        if r2_idx is not None:
            p_kv = np.asarray(snap["partial_kv"], dtype=np.float32)
            p_gate = np.asarray(snap["partial_gate"], dtype=np.float32)
            if p_kv.ndim == 3 and int(p_kv.shape[1]) > 0:
                slot_4 = mx.array(np.ascontiguousarray(p_kv[r2_idx : r2_idx + 1]), dtype=mx.float32)
                slot_5 = mx.array(np.ascontiguousarray(p_gate[r2_idx : r2_idx + 1]), dtype=mx.float32)
            else:
                slot_4 = mx.zeros((1, 0, _PARTIAL_DIM), dtype=mx.float32)
                slot_5 = mx.zeros((1, 0, _PARTIAL_DIM), dtype=mx.float32)
        else:
            slot_4 = mx.zeros((1, 0, _PARTIAL_DIM), dtype=mx.float32)
            slot_5 = mx.zeros((1, 0, _PARTIAL_DIM), dtype=mx.float32)

        eh_np = None
        if int(layer_idx) == 0:
            eh_np = np.ascontiguousarray(
                np.asarray(snap["engram_hist"], dtype=np.int64).reshape(1, _ENGRAM_HIST_DEPTH)
            )
            slot_6 = mx.array(eh_np, dtype=mx.int64)
        else:
            slot_6 = mx.zeros((1, 0), dtype=mx.int64)

        return [slot_0, slot_1, slot_2, slot_3, slot_4, slot_5, slot_6], token_count, eh_np

    @staticmethod
    def _stack_dense_batch_rows(per_row_dense: list[list[Any]]) -> list[Any]:
        """Stack per-slot 7-element lists along batch axis 0 (matching DeepseekV41Cache._materialize)."""
        import mlx.core as mx

        if len(per_row_dense) == 1:
            return list(per_row_dense[0])
        stacked = []
        for slot in range(7):
            values = [row_d[slot] for row_d in per_row_dense]
            template = next((v for v in values if v is not None), None)
            if template is None:
                stacked.append(None)
                continue
            fill = -1 if slot == 6 else 0
            width = max(int(v.shape[1]) for v in values if v is not None) if template.ndim > 1 else None
            parts = []
            for v in values:
                if v is None:
                    shape = (1, *template.shape[1:]) if width is None else (1, width, *template.shape[2:])
                    v = mx.full(shape, fill, template.dtype)
                elif width is not None and int(v.shape[1]) != width:
                    v = mx.pad(
                        v,
                        [(0, 0), (0, width - int(v.shape[1]))] + [(0, 0)] * (v.ndim - 2),
                        constant_values=fill,
                    )
                parts.append(v)
            stacked.append(mx.concatenate(parts, axis=0))
        return stacked

    def _populate_row_from_snapshot(
        self,
        layer_idx: int,
        row: Any,
        slot_id: int,
        snap: dict[str, Any],
        slot_gen: int,
        page_ids_tuple: tuple[tuple[int, ...], ...],
    ) -> list[Any]:
        """Materialize one layer's canonical 7-slot DeepseekV41Cache tensors from a full export snapshot."""
        dense_7, token_count, eh_np = self._build_row_tensors_from_snapshot(layer_idx, snap)
        if int(layer_idx) == 0 and eh_np is not None:
            row._engram_hist_np = eh_np
            row._engram_hist_ref = dense_7[6]
            row._v41_native_cow_token = (
                weakref.ref(self),
                int(slot_id),
                int(token_count),
                page_ids_tuple,
                int(slot_gen),
            )
        row._rows = None
        row._dense = dense_7
        row._win_batched = None
        row._size_ref = dense_7[0]
        row._size_int = int(token_count)
        row._v41_native_dirty = False
        return dense_7

    def sync_cache_row_from_native(self, layer_idx: int, row: Any) -> list[Any]:
        """Materialize a single-slot or unmerged dense multi-slot DeepseekV41Cache from GPU StatePool."""
        lease = getattr(row, "_v41_native_slot_lease", None)
        if lease is not None and lease.released:
            raise RuntimeError(
                f"Native StatePool slot lease already released (layer={layer_idx}, slot={lease.slot_id})"
            )
        leases = getattr(row, "_v41_native_slot_leases", None)
        if leases is not None and any(ls.released for ls in leases):
            raise RuntimeError(f"Native StatePool slot lease already released (layer={layer_idx})")

        slot_ids = getattr(row, "_v41_native_slot_ids", None)
        if slot_ids:
            per_row = []
            for sid in slot_ids:
                snap, _, _ = self._get_or_export_slot_snapshot(int(sid))
                dense_7, _, _ = self._build_row_tensors_from_snapshot(int(layer_idx), snap)
                per_row.append(dense_7)
            stacked = self._stack_dense_batch_rows(per_row)
            row._rows = None
            row._dense = stacked
            row._win_batched = None
            row._size_ref = None
            row._v41_native_dirty = False
            return stacked

        slot_id = getattr(row, "_v41_native_slot_id", None)
        if slot_id is None:
            row._v41_native_dirty = False
            return row._dense
        snap, slot_gen, page_ids_t = self._get_or_export_slot_snapshot(int(slot_id))
        return self._populate_row_from_snapshot(
            int(layer_idx), row, int(slot_id), snap, slot_gen, page_ids_t
        )

    def export_cache_to_mlx(
        self,
        cache: Sequence[Any],
        *,
        row_range_tokens: tuple[int, int] | None = None,
    ) -> list[Any] | None:
        """Materialize real GPU StatePool data into `cache` in one batched export.

        - When `row_range_tokens is None`: populates live `cache` in-place (handling single-row,
          row-backed batch, and unmerged dense `B > 1` batch caches) and returns `None`.
        - When `row_range_tokens is not None`: does NOT mutate live `cache._dense`, `_v41_native_dirty`,
          or `_v41_native_cow_token`; returns a fresh detached list of `DeepseekV41Cache` layers holding
          only the requested ranged snapshot.
        """
        if not cache:
            return [] if row_range_tokens is not None else None
        snaps: dict[int, tuple[dict[str, Any], int, tuple[tuple[int, ...], ...]]] = {}

        def _get_snap(sid_i: int) -> tuple[dict[str, Any], int, tuple[tuple[int, ...], ...]]:
            if sid_i not in snaps:
                snaps[sid_i] = self._get_or_export_slot_snapshot(
                    sid_i, row_range_tokens=row_range_tokens
                )
            return snaps[sid_i]

        if row_range_tokens is not None:
            from .cache import DeepseekV41Cache

            detached_layers: list[Any] = []
            for l_idx, layer_c in enumerate(cache):
                ratio = getattr(layer_c, "compress_ratio", 0)
                rows = list(layer_c._rows) if getattr(layer_c, "_rows", None) is not None else [layer_c]
                if len(rows) == 1 and getattr(rows[0], "_v41_native_slot_ids", None):
                    r0 = rows[0]
                    leases = getattr(r0, "_v41_native_slot_leases", None)
                    if leases is not None and any(ls.released for ls in leases):
                        raise RuntimeError(f"Native StatePool slot lease already released (layer={l_idx})")
                    per_row = []
                    for sid in r0._v41_native_slot_ids:
                        snap, _, _ = _get_snap(int(sid))
                        dense_7, _, _ = self._build_row_tensors_from_snapshot(l_idx, snap)
                        per_row.append(dense_7)
                    dc = DeepseekV41Cache(ratio)
                    dc.cache = self._stack_dense_batch_rows(per_row)
                    detached_layers.append(dc)
                elif len(rows) == 1:
                    r0 = rows[0]
                    lease = getattr(r0, "_v41_native_slot_lease", None)
                    if lease is not None and lease.released:
                        raise RuntimeError(
                            f"Native StatePool slot lease already released (layer={l_idx}, slot={lease.slot_id})"
                        )
                    sid = getattr(r0, "_v41_native_slot_id", None)
                    dc = DeepseekV41Cache(ratio)
                    if sid is not None:
                        snap, _, _ = _get_snap(int(sid))
                        dense_7, _, _ = self._build_row_tensors_from_snapshot(l_idx, snap)
                        dc.cache = dense_7
                    else:
                        dc.cache = list(r0.cache)
                    detached_layers.append(dc)
                else:
                    detached_rows = []
                    for r in rows:
                        lease = getattr(r, "_v41_native_slot_lease", None)
                        if lease is not None and lease.released:
                            raise RuntimeError(
                                f"Native StatePool slot lease already released (layer={l_idx}, slot={lease.slot_id})"
                            )
                        sid = getattr(r, "_v41_native_slot_id", None)
                        dr = DeepseekV41Cache(ratio)
                        if sid is not None:
                            snap, _, _ = _get_snap(int(sid))
                            dense_7, _, _ = self._build_row_tensors_from_snapshot(l_idx, snap)
                            dr.cache = dense_7
                        else:
                            dr.cache = list(r.cache)
                        detached_rows.append(dr)
                    dc = DeepseekV41Cache(ratio)
                    dc._set_rows(detached_rows, left_padding=getattr(layer_c, "_lp", None))
                    detached_layers.append(dc)
            return detached_layers

        for l_idx, layer_c in enumerate(cache):
            rows = list(layer_c._rows) if getattr(layer_c, "_rows", None) is not None else [layer_c]
            for r in rows:
                lease = getattr(r, "_v41_native_slot_lease", None)
                if lease is not None and lease.released:
                    raise RuntimeError(
                        f"Native StatePool slot lease already released (layer={l_idx}, slot={lease.slot_id})"
                    )
                leases = getattr(r, "_v41_native_slot_leases", None)
                if leases is not None and any(ls.released for ls in leases):
                    raise RuntimeError(f"Native StatePool slot lease already released (layer={l_idx})")
                slot_ids = getattr(r, "_v41_native_slot_ids", None)
                if slot_ids:
                    per_row = []
                    for sid in slot_ids:
                        snap, _, _ = _get_snap(int(sid))
                        dense_7, _, _ = self._build_row_tensors_from_snapshot(l_idx, snap)
                        per_row.append(dense_7)
                    r._rows = None
                    r._dense = self._stack_dense_batch_rows(per_row)
                    r._win_batched = None
                    r._size_ref = None
                    r._v41_native_dirty = False
                    continue
                sid = getattr(r, "_v41_native_slot_id", None)
                if sid is None:
                    continue
                sid_i = int(sid)
                snap, slot_gen, page_ids_t = _get_snap(sid_i)
                self._populate_row_from_snapshot(l_idx, r, sid_i, snap, slot_gen, page_ids_t)
            if getattr(layer_c, "_rows", None) is not None:
                # Invalidate any stale padded batch dense mirror so next access re-materializes cleanly.
                layer_c._dense = None
        return None

    def _try_fork_cow_from_token(self, layer0_row: Any, dst_slot: int, seq_len: int) -> bool:
        """Attempt zero-copy GPU fork_slot_cow() if a verified live COW descriptor is attached."""
        cow_token = getattr(layer0_row, "_v41_native_cow_token", None)
        if cow_token is None or not isinstance(cow_token, tuple) or len(cow_token) != 5:
            return False
        if not hasattr(self._integrated, "fork_slot_cow"):
            return False
        eng_ref, src_slot, cow_tok_count, cow_page_ids, cow_gen = cow_token
        if eng_ref() is not self:
            return False
        src_i = int(src_slot)
        dst_i = int(dst_slot)
        if src_i == dst_i or int(cow_tok_count) != int(seq_len):
            return False
        with self._state_lock:
            cur_gen = self._slot_generations.get(src_i, -1)
            meta = self._slot_exported_meta.get(src_i)
        if cur_gen != int(cow_gen) or meta is None:
            return False
        # UP7-P7 / RT2-D4-09: Gate COW fork strictly on slot_gen + pos (NOT raw cow_page_ids)
        # because bit-exact slab compaction remaps physical page IDs without mutating logical KV content.
        meta_gen, meta_pos, _meta_page_ids = meta
        if meta_gen != int(cow_gen) or meta_pos != int(seq_len) - 1:
            return False
        if self.get_slot_pos(src_i) != int(seq_len) - 1:
            return False
        res = dict(self._integrated.fork_slot_cow(src_i, dst_i, int(seq_len)))
        if res.get("ok", False) and not res.get("error"):
            self._invalidate_stoch_cache_slot(dst_i)
            self._bump_slot_bind_epoch(dst_i)
            self._mark_slot_mutated(dst_i)
            self._last_cow_fork_result = res
            return True
        logger.warning(
            "Native Metal 4.1 fork_slot_cow(src=%d, dst=%d, seq_len=%d) failed (%s); falling back to import_slot_state",
            src_i,
            dst_i,
            int(seq_len),
            res.get("error", "ok=False"),
        )
        return False

    def export_cow_boundary_snapshot(
        self, slot_id: int, *, compaction_epoch: int = 0
    ) -> dict[str, Any]:
        """Export unified 2.602 MiB (2,727,960 B) arbitrary-advance COW boundary snapshot."""
        if self._integrated is None or not hasattr(
            self._integrated, "export_cow_boundary_snapshot"
        ):
            raise RuntimeError(
                "IntegratedForwardEngine missing export_cow_boundary_snapshot()"
            )
        res = dict(
            self._integrated.export_cow_boundary_snapshot(
                int(slot_id), int(compaction_epoch)
            )
        )
        if not res.get("ok", False):
            raise RuntimeError(
                f"export_cow_boundary_snapshot failed: {res.get('error')}"
            )
        payload = res.get("payload", b"")
        validate_cow_boundary_snapshot_meta(
            len(payload),
            compaction_epoch_expected=int(compaction_epoch),
            compaction_epoch_actual=int(res.get("compaction_epoch", 0)),
        )
        return res

    def import_cache_from_mlx(
        self,
        slot_id: int,
        cache: Sequence[Any],
        row_idx: int,
        token_count: int,
    ) -> dict[str, Any]:
        """Gather all 40 layers' canonical 7-slot tensors for `row_idx` and restore native GPU StatePool."""
        import numpy as np

        self._invalidate_stoch_cache_slot(int(slot_id))
        if self._integrated is None or not self._integrated.is_ready():
            raise RuntimeError("Native Metal 4.1 IntegratedForwardEngine is not ready for import_slot_state")
        tc = int(token_count)
        win_len = min(tc, _WIN_SIZE)
        rem = tc % 2

        win_ring = np.zeros((_NUM_STATEPOOL_LAYERS, win_len, _WIN_ROW_BYTES), dtype=np.uint8)
        kv_rows = [np.zeros((tc // r, _KV_ROW_BYTES), dtype=np.uint8) for r in _KV_SRC_RATIOS]
        idx_rows = [np.zeros((tc // r, _IDX_ROW_BYTES), dtype=np.uint8) for r in _KV_SRC_RATIOS]
        partial_kv = np.zeros((3, rem, _PARTIAL_DIM), dtype=np.float32)
        partial_gate = np.zeros((3, rem, _PARTIAL_DIM), dtype=np.float32)
        engram_hist = np.full((_ENGRAM_HIST_DEPTH,), -1, dtype=np.int64)

        def _extract_row_np(arr: Any, dtype: Any, r_i: int) -> np.ndarray:
            raw_np = np.asarray(arr)
            target_dt = np.dtype(dtype)
            if raw_np.dtype != target_dt:
                if target_dt == np.dtype(np.uint8) and raw_np.dtype == np.dtype(np.int8):
                    a_np = raw_np.view(np.uint8)
                elif target_dt == np.dtype(np.int64) and raw_np.dtype in (np.dtype(np.int32), np.dtype(np.int64)):
                    a_np = raw_np.astype(np.int64, copy=False)
                else:
                    raise ValueError(
                        f"import_cache_from_mlx dtype mismatch: expected {target_dt}, got {raw_np.dtype}"
                    )
            else:
                a_np = raw_np
            if a_np.ndim >= 2 and a_np.shape[0] > 1:
                a_np = a_np[r_i]
            elif a_np.ndim >= 2 and a_np.shape[0] == 1:
                if r_i > 0:
                    raise ValueError(
                        f"import_cache_from_mlx row_idx={r_i} out of bounds for batch-1 tensor shape {a_np.shape}"
                    )
                a_np = a_np[0]
            return np.ascontiguousarray(a_np, dtype=target_dt)

        for l_idx, layer_c in enumerate(cache):
            if l_idx >= _NUM_STATEPOOL_LAYERS:
                break
            if getattr(layer_c, "_rows", None) is not None:
                r_obj = layer_c._rows[row_idx]
                local_row_idx = 0
            else:
                r_obj = layer_c
                local_row_idx = row_idx
            slots = r_obj.cache
            if not slots or len(slots) < 7:
                raise ValueError(
                    f"Restored DeepseekV41Cache layer {l_idx} has incomplete slots (expected >=7, got {0 if not slots else len(slots)})"
                )

            if win_len > 0:
                if slots[1] is None or slots[1].size == 0:
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer {l_idx} missing window KV (slot 1) for token_count={tc}"
                    )
                w_np = _extract_row_np(slots[1], np.uint8, local_row_idx)
                if w_np.ndim != 2 or w_np.shape[1] != _WIN_ROW_BYTES or w_np.shape[0] < win_len:
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer {l_idx} invalid window KV shape {w_np.shape} "
                        f"for token_count={tc} (expected (>={win_len}, {_WIN_ROW_BYTES}))"
                    )
                win_ring[l_idx, :, :] = w_np[-win_len:, :]

            kv_src = _KV_SRC_MAP.get(l_idx)
            if kv_src is not None:
                expected_rows = tc // _KV_SRC_RATIOS[kv_src]
                if expected_rows > 0:
                    if slots[2] is None or slots[3] is None:
                        raise ValueError(
                            f"Restored DeepseekV41Cache layer {l_idx} missing compressed KV/index rows "
                            f"for token_count={tc}"
                        )
                    kv_np = _extract_row_np(slots[2], np.uint8, local_row_idx)
                    idx_np = _extract_row_np(slots[3], np.uint8, local_row_idx)
                    if (
                        kv_np.ndim != 2
                        or idx_np.ndim != 2
                        or kv_np.shape[0] < expected_rows
                        or idx_np.shape[0] < expected_rows
                        or kv_np.shape[1] != _KV_ROW_BYTES
                        or idx_np.shape[1] != _IDX_ROW_BYTES
                    ):
                        raise ValueError(
                            f"Restored DeepseekV41Cache layer {l_idx} invalid compressed rows "
                            f"(kv={kv_np.shape}, idx={idx_np.shape}, expected>={expected_rows})"
                        )
                    kv_rows[kv_src] = np.ascontiguousarray(kv_np[:expected_rows, :_KV_ROW_BYTES], dtype=np.uint8)
                    idx_rows[kv_src] = np.ascontiguousarray(idx_np[:expected_rows, :_IDX_ROW_BYTES], dtype=np.uint8)

            r2_idx = _RATIO2_SRC_MAP.get(l_idx)
            if r2_idx is not None and rem > 0:
                if slots[4] is None or slots[4].size == 0 or slots[5] is None or slots[5].size == 0:
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer {l_idx} missing odd-token partial_kv/partial_gate "
                        f"(slots 4/5) for token_count={tc}"
                    )
                pkv_np = _extract_row_np(slots[4], np.float32, local_row_idx)
                pg_np = _extract_row_np(slots[5], np.float32, local_row_idx)
                if (
                    pkv_np.ndim != 2
                    or pkv_np.shape[0] < rem
                    or pkv_np.shape[1] != _PARTIAL_DIM
                    or pg_np.ndim != 2
                    or pg_np.shape[0] < rem
                    or pg_np.shape[1] != _PARTIAL_DIM
                ):
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer {l_idx} invalid odd-token partial shapes "
                        f"(partial_kv={pkv_np.shape}, partial_gate={pg_np.shape}, expected ({rem}, {_PARTIAL_DIM}))"
                    )
                partial_kv[r2_idx, :rem, :] = pkv_np[:rem, :]
                partial_gate[r2_idx, :rem, :] = pg_np[:rem, :]

            if l_idx == 0 and tc > 0:
                if slots[6] is None or slots[6].size == 0:
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer 0 missing engram_hist (slot 6) for token_count={tc}"
                    )
                eh_np = _extract_row_np(slots[6], np.int64, local_row_idx).reshape(-1)
                if eh_np.size < _ENGRAM_HIST_DEPTH:
                    raise ValueError(
                        f"Restored DeepseekV41Cache layer 0 truncated engram_hist (got {eh_np.size}, need >= {_ENGRAM_HIST_DEPTH})"
                    )
                engram_hist[:] = eh_np[-_ENGRAM_HIST_DEPTH:]

        res = dict(
            self._integrated.import_slot_state(
                int(slot_id),
                tc,
                win_ring,
                kv_rows,
                idx_rows,
                partial_kv,
                partial_gate,
                engram_hist,
            )
        )
        if not res.get("ok", False):
            raise RuntimeError(
                f"Native Metal 4.1 import_slot_state(slot={slot_id}, tokens={tc}) failed: {res.get('error')}"
            )
        self._bump_slot_bind_epoch(slot_id)
        self._mark_slot_mutated(slot_id)
        return res

    def rebind_cache_slot(
        self,
        cache: Sequence[Any],
        dst_slot: int,
        *,
        row_idx: int = 0,
        spec_state: Any = None,
        uid: Any = None,
    ) -> int:
        """Detach any stale `_v41_native_slot_lease` on `cache` layers and bind a fresh
        `_NativeSlotLease` for `dst_slot`, updating `spec_state.registered_slots[uid]`,
        clearing stale stochastic cache signatures & COW tokens, and bumping `bind_epoch[dst_slot]`.

        Guards against empty `_rows` / out-of-range `row_idx` so creator's local ref is
        never released when `bound_count == 0` (preventing immediate free of `dst_slot`).
        """
        if not cache:
            return 0
        sid = int(dst_slot)
        lease = _NativeSlotLease(self, sid)
        bound_count = self._bind_row_lease_all_layers(cache, int(row_idx), lease)
        if bound_count <= 0:
            lease.detach_without_free()
            return 0
        # Drop creator's local ref so refcount matches exact number of bound cache layers
        lease.release()
        if hasattr(self, "_invalidate_stoch_cache_slot"):
            self._invalidate_stoch_cache_slot(sid)
        self._bump_slot_bind_epoch(sid)
        self._mark_slot_mutated(sid)
        if spec_state is not None and uid is not None:
            reg = getattr(spec_state, "registered_slots", None)
            if isinstance(reg, dict):
                reg[uid] = sid
            bindings = getattr(spec_state, "slot_bindings", None)
            if isinstance(bindings, dict):
                bindings.pop(uid, None)
        return bound_count

    def _bind_row_lease_all_layers(
        self,
        cache: Sequence[Any],
        row_idx: int,
        lease: _NativeSlotLease,
    ) -> int:
        eng_ref = weakref.ref(self)
        sid = lease.slot_id
        bound_count = 0
        for l_idx, layer_c in enumerate(cache):
            rows = getattr(layer_c, "_rows", None)
            if rows is not None:
                if not rows or row_idx < 0 or row_idx >= len(rows):
                    continue
                lr = rows[row_idx]
            else:
                lr = layer_c
            old_multi_leases = getattr(lr, "_v41_native_slot_leases", None)
            if old_multi_leases is not None:
                for old_ls in old_multi_leases:
                    old_ls.release()
                lr._v41_native_slot_leases = None
            lr._v41_native_slot_ids = None
            old_lease = getattr(lr, "_v41_native_slot_lease", None)
            if old_lease is not lease:
                lease.acquire()
                lr._v41_native_slot_lease = lease
                if old_lease is not None:
                    old_lease.release()
            lr._v41_native_slot_id = sid
            lr._v41_native_cow_token = None
            lr._v41_native_engine_ref = eng_ref
            lr._v41_native_layer_idx = int(l_idx)
            bound_count += 1
        return bound_count

    def _resolve_cache_slots(self, cache: Any, batch_size: int) -> tuple[list[int], list[Any]]:
        """Map each cache row to a persistent native StatePool slot, restoring prefix caches via
        zero-copy COW fork or full import_slot_state and binding RAII leases on all 40 layers."""
        if cache is None or not len(cache):
            slots: list[int] = []
            try:
                for _ in range(batch_size):
                    s = self.allocate_slot()
                    slots.append(s)
                    if not self.reset_slot(s):
                        raise RuntimeError(f"Native Metal 4.1 StatePool reset_slot({s}) failed (GPU drain timeout)")
            except Exception:
                for s in slots:
                    self.free_slot(s)
                raise
            return slots, []

        c0 = cache[0]
        rows = list(c0._rows) if getattr(c0, "_rows", None) is not None else [c0]
        if len(rows) == 1 and batch_size > 1:
            # Unmerged batch cache: keep RAII slot leases on all layers; release old slots before reallocating!
            leases_list = getattr(c0, "_v41_native_slot_leases", None)
            slot_list = getattr(c0, "_v41_native_slot_ids", None)
            need_alloc = (
                slot_list is None
                or len(slot_list) != batch_size
                or (leases_list is not None and any(ls.released for ls in leases_list))
            )
            cur_sz = int(c0.size()) if hasattr(c0, "size") else 0
            if need_alloc:
                if leases_list is not None:
                    unfreed = [ls.slot_id for ls in leases_list if not ls.release(force=True)]
                    if unfreed:
                        raise RuntimeError(
                            f"Native Metal 4.1 StatePool free_slot failed for old slots {unfreed} (GPU drain timeout)"
                        )
                elif slot_list is not None:
                    unfreed = [int(old_s) for old_s in slot_list if not self.free_slot(int(old_s))]
                    setattr(c0, "_v41_native_slot_ids", unfreed if unfreed else None)
                    if unfreed:
                        raise RuntimeError(
                            f"Native Metal 4.1 StatePool free_slot failed for old slots {unfreed} (GPU drain timeout)"
                        )
                new_leases: list[_NativeSlotLease] = []
                try:
                    for row_i in range(batch_size):
                        s = self.allocate_slot()
                        ls = _NativeSlotLease(self, s)
                        new_leases.append(ls)
                        if cur_sz > 0:
                            self.import_cache_from_mlx(s, cache, row_i, cur_sz)
                        elif self.get_slot_pos(s) != -1:
                            if not self.reset_slot(s):
                                raise RuntimeError(
                                    f"Native Metal 4.1 StatePool reset_slot({s}) failed (GPU drain timeout)"
                                )
                except Exception:
                    for ls in new_leases:
                        ls.release(force=True)
                    raise
                leases_list = new_leases
                slot_list = [ls.slot_id for ls in new_leases]
                eng_ref = weakref.ref(self)
                for l_idx, layer_c in enumerate(cache):
                    old_single_lease = getattr(layer_c, "_v41_native_slot_lease", None)
                    if old_single_lease is not None:
                        old_single_lease.release()
                        setattr(layer_c, "_v41_native_slot_lease", None)
                    setattr(layer_c, "_v41_native_slot_id", None)
                    setattr(layer_c, "_v41_native_cow_token", None)
                    old_layer_leases = getattr(layer_c, "_v41_native_slot_leases", None)
                    if old_layer_leases is not leases_list:
                        for ls in leases_list:
                            ls.acquire()
                        setattr(layer_c, "_v41_native_slot_leases", leases_list)
                        if old_layer_leases is not None:
                            for old_ls in old_layer_leases:
                                old_ls.release()
                    setattr(layer_c, "_v41_native_slot_ids", slot_list)
                    setattr(layer_c, "_v41_native_engine_ref", eng_ref)
                    setattr(layer_c, "_v41_native_layer_idx", int(l_idx))
                # Release creator's local refcount so refcount == exact number of bound layers
                for ls in leases_list:
                    ls.release()
            elif cur_sz == 0:
                for s in slot_list:
                    if not self.reset_slot(s):
                        raise RuntimeError(f"Native Metal 4.1 StatePool reset_slot({s}) failed (GPU drain timeout)")
            return list(slot_list), rows

        if len(rows) < batch_size:
            raise ValueError(f"Cache has {len(rows)} row(s) but batch_size={batch_size}")

        slots = []
        newly_allocated: list[tuple[int, _NativeSlotLease]] = []
        try:
            for row_i, r in enumerate(rows[:batch_size]):
                existing_lease = getattr(r, "_v41_native_slot_lease", None)
                s = getattr(r, "_v41_native_slot_id", None)
                if existing_lease is not None and existing_lease.released:
                    s = None
                    existing_lease = None
                r_sz = int(r.size()) if hasattr(r, "size") else 0
                if s is None:
                    s = self.allocate_slot()
                    lease = _NativeSlotLease(self, s)
                    newly_allocated.append((row_i, lease))
                    if r_sz > 0:
                        if not self._try_fork_cow_from_token(r, s, r_sz):
                            self.import_cache_from_mlx(s, cache, row_i, r_sz)
                    elif self.get_slot_pos(s) != -1:
                        if not self.reset_slot(s):
                            raise RuntimeError(
                                f"Native Metal 4.1 StatePool reset_slot({s}) failed (GPU drain timeout)"
                            )
                    self._bind_row_lease_all_layers(cache, row_i, lease)
                    # Drop creator's local ref so refcount equals exact number of bound layer objects
                    lease.release()
                else:
                    # UP4-P6 hot-loop fast path: skip redundant 40-layer Python re-bind when
                    # existing_lease is already live and bound on both first & last cache layers.
                    last_c = cache[-1]
                    last_rows = getattr(last_c, "_rows", None)
                    last_r = last_rows[row_i] if last_rows is not None else last_c
                    already_bound_all = (
                        existing_lease is not None
                        and not existing_lease.released
                        and getattr(existing_lease, "slot_id", None) == int(s)
                        and getattr(last_r, "_v41_native_slot_lease", None) is existing_lease
                    )
                    if not already_bound_all:
                        created_local = False
                        if existing_lease is None:
                            existing_lease = _NativeSlotLease(self, int(s))
                            created_local = True
                        self._bind_row_lease_all_layers(cache, row_i, existing_lease)
                        if created_local:
                            existing_lease.release()
                    if r_sz == 0 and self.get_slot_pos(s) != -1:
                        if not self.reset_slot(s):
                            raise RuntimeError(
                                f"Native Metal 4.1 StatePool reset_slot({s}) failed (GPU drain timeout)"
                            )
                    elif r_sz > 0 and self.get_slot_pos(s) == -1:
                        if not self._try_fork_cow_from_token(r, int(s), r_sz):
                            self.import_cache_from_mlx(int(s), cache, row_i, r_sz)
                slots.append(int(s))
        except Exception:
            for row_i, lease in newly_allocated:
                if lease.release(force=True):
                    for layer_c in cache:
                        lr = layer_c._rows[row_i] if getattr(layer_c, "_rows", None) is not None else layer_c
                        setattr(lr, "_v41_native_slot_id", None)
                        setattr(lr, "_v41_native_slot_lease", None)
            raise
        return slots, rows

    def _advance_cache_offsets(
        self,
        cache: Any,
        seq_lens: Sequence[int],
        slot_ids: Sequence[int] | None = None,
    ) -> None:
        if slot_ids is not None:
            for sid in slot_ids:
                self._mark_slot_mutated(int(sid))
        if cache is None or not len(cache):
            return
        import mlx.core as mx

        # UP4-P6 (< 80 us hot loop): hoist immutable mx.array([new_sz], int32) and batch deltas
        # OUTSIDE the 40-layer loop, eliminating 40xB Python mx.array allocations per step!
        first_item = cache[0]
        first_rows = getattr(first_item, "_rows", None)
        arr_by_sz: dict[int, Any] = {}
        uniform_seq = len(set(seq_lens)) == 1
        uniform_delta = int(seq_lens[0]) if uniform_seq else 0

        if first_rows is not None:
            new_row_sizes = [
                (int(r.size()) if hasattr(r, "size") else 0) + int(n)
                for r, n in zip(first_rows, seq_lens)
            ]
            row_arrs = []
            for nsz in new_row_sizes:
                arr = arr_by_sz.get(nsz)
                if arr is None:
                    arr = mx.array([nsz], dtype=mx.int32)
                    arr_by_sz[nsz] = arr
                row_arrs.append(arr)
            pairs = list(zip(new_row_sizes, row_arrs))
            r0_probe = first_rows[0] if first_rows else None
            use_inline_dense = (
                r0_probe is not None
                and getattr(r0_probe, "_rows", None) is None
                and getattr(r0_probe, "_dense", None) is not None
                and hasattr(r0_probe, "_size_ref")
                and hasattr(r0_probe, "_size_int")
            )
            use_set_offset = (not use_inline_dense) and r0_probe is not None and hasattr(r0_probe, "set_offset")
            use_set_size = (not use_inline_dense) and (not use_set_offset) and r0_probe is not None and hasattr(r0_probe, "set_size")
            has_advance = hasattr(first_item, "advance")
            uniform_sz = len(arr_by_sz) == 1
            if uniform_sz:
                u_nsz, u_arr = next(iter(arr_by_sz.items()))
            for item in cache:
                rows = getattr(item, "_rows", None)
                if rows is None:
                    continue
                if use_inline_dense:
                    if uniform_sz:
                        for r in rows:
                            r_dense = r._dense
                            if r_dense is not None:
                                r_dense[0] = u_arr
                                r._size_ref = u_arr
                                r._size_int = u_nsz
                            else:
                                r.set_offset(u_nsz, u_arr)
                            r._v41_native_dirty = True
                    else:
                        for r, nsz, arr in zip(rows, new_row_sizes, row_arrs):
                            r_dense = r._dense
                            if r_dense is not None:
                                r_dense[0] = arr
                                r._size_ref = arr
                                r._size_int = nsz
                            else:
                                r.set_offset(nsz, arr)
                            r._v41_native_dirty = True
                elif use_set_offset:
                    for r, (nsz, arr) in zip(rows, pairs):
                        r.set_offset(nsz, arr)
                        r._v41_native_dirty = True
                elif use_set_size:
                    for r, (nsz, _arr) in zip(rows, pairs):
                        r.set_size(nsz)
                        r._v41_native_dirty = True
                else:
                    for r, (_nsz, arr) in zip(rows, pairs):
                        r._dense[0] = arr
                        r._v41_native_dirty = True
                item._dense = None
                if has_advance:
                    if uniform_seq:
                        item.advance(uniform_delta)
                    else:
                        # Option 3B v3 (O3B-P5 / S1-C3): DeepseekV41Cache.advance(N) SUBTRACTS N
                        # from _len and _lp (remaining tokens/padding to consume) and calls _sync_padding()!
                        if getattr(item, "_len", None) is not None:
                            item._len = [int(v) - int(n) for v, n in zip(item._len, seq_lens)]
                        if getattr(item, "_lp", None) is not None:
                            item._lp = [int(v) - int(n) for v, n in zip(item._lp, seq_lens)]
                        if hasattr(item, "_sync_padding"):
                            item._sync_padding()
            return

        if len(seq_lens) > 1:
            seq_deltas = [int(n) for n in seq_lens]
            arr_by_tuple: dict[tuple[int, ...], Any] = {}
            delta_mx_cache: dict[Any, Any] = {}
            for item in cache:
                # Unmerged dense batch cache (batch_size > 1): preserve per-row (B,) offset vector!
                prev_off = item._dense[0] if getattr(item, "_dense", None) is not None else None
                if prev_off is None:
                    prev_vals = [0] * len(seq_deltas)
                elif prev_off.size == len(seq_deltas):
                    prev_vals = [int(v) for v in prev_off.tolist()]
                else:
                    cur = int(item.size()) if hasattr(item, "size") else 0
                    prev_vals = [cur] * len(seq_deltas)
                new_vals = tuple(prev_vals[i] + seq_deltas[i] for i in range(len(seq_deltas)))
                arr = arr_by_tuple.get(new_vals)
                if arr is None:
                    arr = mx.array(list(new_vals), dtype=mx.int32)
                    arr_by_tuple[new_vals] = arr
                if getattr(item, "_dense", None) is None:
                    item._dense = [None] * 7
                item._dense[0] = arr
                item._size_ref = None
                item._v41_native_dirty = True
                if hasattr(item, "advance"):
                    if uniform_seq:
                        item.advance(uniform_delta)
                    else:
                        # Materialize host list updates (delete lazy MLX subtraction chains
                        # that grow unboundedly on ragged multi-row batches, mlx-lm#2023).
                        lens_attr = getattr(item, "lengths", None)
                        if lens_attr is not None:
                            cur_lens = (
                                [int(v) for v in lens_attr.tolist()]
                                if hasattr(lens_attr, "tolist")
                                else [int(v) for v in lens_attr]
                            )
                            new_lens = [
                                cur_lens[i] - int(seq_lens[i]) for i in range(len(seq_lens))
                            ]
                            if hasattr(item, "_len"):
                                item._len = new_lens
                            item.lengths = mx.array(new_lens, dtype=lens_attr.dtype)
                        lp_attr = getattr(item, "left_padding", None)
                        if lp_attr is not None:
                            cur_lp = (
                                [int(v) for v in lp_attr.tolist()]
                                if hasattr(lp_attr, "tolist")
                                else [int(v) for v in lp_attr]
                            )
                            new_lp = [
                                cur_lp[i] - int(seq_lens[i]) for i in range(len(seq_lens))
                            ]
                            if hasattr(item, "_lp"):
                                item._lp = new_lp
                            item.left_padding = mx.array(new_lp, dtype=lp_attr.dtype)
            return

        n = int(seq_lens[0])
        for item in cache:
            new_sz = (int(item.size()) if hasattr(item, "size") else 0) + n
            arr = arr_by_sz.get(new_sz)
            if arr is None:
                arr = mx.array([new_sz], dtype=mx.int32)
                arr_by_sz[new_sz] = arr
            if hasattr(item, "set_offset"):
                item.set_offset(new_sz, arr)
            elif hasattr(item, "set_size"):
                item.set_size(new_sz)
            else:
                if getattr(item, "_dense", None) is None:
                    item._dense = [None] * 7
                item._dense[0] = arr
            item._v41_native_dirty = True
            if hasattr(item, "advance"):
                item.advance(n)

    def embed_gather(self, input_ids: Any) -> Any:
        """Execute native Metal 4.1 SplitZip-12b embed_gather -> (*orig_shape, 5120) mx.bfloat16."""
        import mlx.core as mx
        import numpy as np

        if not self.has_loaded_weights:
            raise RuntimeError(
                "DeepSeekV41Metal41Engine.embed_gather() called before loading weights"
            )
        ids_np = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32))
        orig_shape = ids_np.shape
        flat_ids = np.ascontiguousarray(ids_np.reshape(-1), dtype=np.int32)
        if flat_ids.size == 0:
            return mx.zeros((*orig_shape, 5120), dtype=mx.bfloat16)
        res = dict(self._integrated.embed_gather(flat_ids))
        if not res.get("ok", False):
            raise RuntimeError(f"Native Metal 4.1 embed_gather failed: {res.get('error')}")
        if "output_array" in res:
            arr_u16 = np.ascontiguousarray(res["output_array"], dtype=np.uint16)
        elif "output_bytes" in res:
            arr_u16 = np.frombuffer(res["output_bytes"], dtype=np.uint16)
        else:
            raise RuntimeError("Native Metal 4.1 embed_gather returned neither output_array nor output_bytes")
        dim = int(res.get("output_cols", 5120))
        return mx.array(arr_u16.reshape(*orig_shape, dim)).view(mx.bfloat16)

    @staticmethod
    def _prepare_inputs_embeds_u16(
        inputs_embeds: Any,
        expected_tokens: int,
        *,
        expected_dim: int = 5120,
    ) -> Any:
        if inputs_embeds is None:
            return None
        import mlx.core as mx
        import numpy as np

        if isinstance(inputs_embeds, mx.array):
            if inputs_embeds.dtype == mx.uint16:
                mx.eval(inputs_embeds)
                embeds_u16 = np.ascontiguousarray(np.asarray(inputs_embeds), dtype=np.uint16)
            else:
                emb_bf = mx.contiguous(inputs_embeds.astype(mx.bfloat16))
                mx.eval(emb_bf)
                embeds_u16 = np.ascontiguousarray(np.asarray(emb_bf.view(mx.uint16), dtype=np.uint16))
        else:
            emb_np = np.asarray(inputs_embeds)
            if emb_np.dtype == np.uint16:
                embeds_u16 = np.ascontiguousarray(emb_np, dtype=np.uint16)
            else:
                emb_bf = mx.contiguous(mx.array(emb_np).astype(mx.bfloat16))
                mx.eval(emb_bf)
                embeds_u16 = np.ascontiguousarray(np.asarray(emb_bf.view(mx.uint16), dtype=np.uint16))
        if embeds_u16.ndim == 3:
            embeds_u16 = np.ascontiguousarray(
                embeds_u16.reshape(-1, embeds_u16.shape[-1]), dtype=np.uint16
            )
        elif embeds_u16.ndim != 2:
            raise ValueError(f"inputs_embeds must have 2 or 3 dims, got shape {embeds_u16.shape}")
        if int(embeds_u16.shape[0]) != int(expected_tokens):
            raise ValueError(
                f"inputs_embeds token count {embeds_u16.shape[0]} != input_ids token count {expected_tokens}"
            )
        if int(embeds_u16.shape[-1]) != int(expected_dim):
            raise ValueError(
                f"inputs_embeds hidden dim {embeds_u16.shape[-1]} != expected {expected_dim}"
            )
        return embeds_u16

    @staticmethod
    def _decode_step_output(res: dict[str, Any], out_shape: tuple[int, ...]) -> Any:
        import mlx.core as mx
        import numpy as np

        if "output_array" in res:
            if res["output_array"] is None:
                return None
            arr = res["output_array"].reshape(out_shape)
            if res["output_is_bf16"]:
                return mx.array(arr).view(mx.bfloat16)
            return mx.array(arr, dtype=mx.float32)
        raw = res["output_bytes"]
        if res["output_is_bf16"]:
            arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(out_shape)
            return mx.array(arr_u16).view(mx.bfloat16)
        arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(out_shape)
        return mx.array(arr_f32, dtype=mx.float32)

    def _decode_dspark_hidden(
        self,
        res: dict[str, Any],
        batch_size: int,
        *,
        chunk_start_pos: int = 0,
        seq_lens: Sequence[int] | None = None,
    ) -> Any:
        """Decode captured DSpark hidden taps from `res["dspark_hidden_u16"]`.

        Return contract (S1-M10):
          - Uniform `seq_lens` (or `seq_lens is None`): single `mx.array` of shape `[B, R, cap_cols]` (`bfloat16`).
          - Ragged `seq_lens` (`len(set(seq_lens)) > 1`): `list[mx.array]` of length `B`, where entry `i`
            has shape `[seq_lens[i], cap_cols]` (`bfloat16`).
        """
        import mlx.core as mx
        import numpy as np

        raw_u16 = res.get("dspark_hidden_u16")
        if raw_u16 is None:
            raise RuntimeError(
                "Native Metal 4.1 forward_step(capture_dspark_taps=True) returned no dspark_hidden_u16"
            )
        arr_u16 = np.ascontiguousarray(raw_u16, dtype=np.uint16)
        cap_rows = int(
            res.get("dspark_capture_rows", arr_u16.shape[0] if arr_u16.ndim >= 2 else 0)
        )
        cap_cols = int(
            res.get("dspark_capture_cols", arr_u16.shape[-1] if arr_u16.ndim >= 2 else 15360)
        )
        cap_row_offset = int(res.get("dspark_capture_row_offset", 0))
        if batch_size > 1 and cap_row_offset > 0:
            raise RuntimeError(
                f"Trailing capture offset ({cap_row_offset}) is invalid for multi-sequence batch_size={batch_size}"
            )
        if batch_size <= 0:
            raise RuntimeError(f"Invalid batch_size={batch_size} for dspark_capture_rows={cap_rows}")
        # Option 3B v3 (O3B-P5 Blocker 2 fix): support ragged multi-sequence capture cleanly!
        if seq_lens is not None and len(seq_lens) == batch_size and len(set(int(x) for x in seq_lens)) > 1:
            sl_ints = [int(x) for x in seq_lens]
            if sum(sl_ints) != cap_rows:
                raise RuntimeError(
                    f"Invalid ragged dspark_capture_rows={cap_rows} != sum(seq_lens)={sum(sl_ints)}"
                )
            flat_arr = arr_u16.reshape(cap_rows, cap_cols)
            out_rows: list[Any] = []
            off = 0
            for r_len in sl_ints:
                out_rows.append(mx.array(np.ascontiguousarray(flat_arr[off : off + r_len])).view(mx.bfloat16))
                off += r_len
            return out_rows
        if cap_rows % batch_size != 0:
            raise RuntimeError(
                f"Invalid dspark_capture_rows={cap_rows} for batch_size={batch_size}"
            )
        rows_per_seq = cap_rows // batch_size
        hidden = mx.array(arr_u16.reshape(batch_size, rows_per_seq, cap_cols)).view(mx.bfloat16)
        if cap_row_offset > 0 or int(chunk_start_pos) > 0:
            with self._state_lock:
                if len(self._capture_meta_by_id) >= 8:
                    self._capture_meta_by_id.pop(next(iter(self._capture_meta_by_id)))
                # Retain hidden ref inside bounded 8-entry map so Python cannot reuse id(hidden)
                # while this entry is live (eliminates stale-ID collision risk).
                self._capture_meta_by_id[id(hidden)] = (
                    hidden,
                    tuple(int(d) for d in hidden.shape),
                    cap_row_offset,
                    int(chunk_start_pos),
                )
        return hidden

    def consume_capture_meta(self, hidden: Any) -> tuple[int, int] | None:
        """Consume trailing-128 capture metadata (cap_row_offset, chunk_start_pos) safely."""
        with self._state_lock:
            entry = self._capture_meta_by_id.pop(id(hidden), None)
        if entry is None:
            return None
        ref_arr, shape, cap_off, chunk_start = entry
        if ref_arr is not hidden or tuple(int(d) for d in getattr(hidden, "shape", ())) != shape:
            return None
        return cap_off, chunk_start

    def configure_lossless_ced(
        self,
        *,
        enabled: bool = True,
        tail_mode: str = "exact",
        exact_invariance: bool | None = None,
    ) -> None:
        """Configure opt-in exact lossless CED prefill on the native Metal 4.1 engine."""
        if tail_mode not in ("window", "exact", "exact_flat", "exact_wedge"):
            raise ValueError(
                f"Invalid ced_tail_mode {tail_mode!r}; expected 'exact', 'exact_wedge', 'exact_flat', or 'window'"
            )
        self._lossless_ced_enabled = bool(enabled)
        self._lossless_ced_tail_mode = tail_mode
        if exact_invariance is not None:
            self._lossless_ced_exact_invariance = bool(exact_invariance)

    def configure_opt_in_moe_k5(
        self,
        *,
        enabled: bool = False,
        allow_specdec: bool = False,
    ) -> None:
        """Configure Track B (TB-1) strictly opt-in k=5 unnormalized MoE routing.

        Strictly OFF by default (0.000000% Track A drift). Default Track B scope
        applies to R=1 decode only; SpecDec R>=2 stacking requires allow_specdec=True.
        """
        eff_enabled = bool(enabled)
        eff_specdec = bool(eff_enabled and allow_specdec)
        if self._integrated is not None:
            if not hasattr(self._integrated, "configure_opt_in_moe_k5"):
                if eff_enabled:
                    raise RuntimeError(
                        "Native _v41_metal41_ext IntegratedForwardEngine lacks "
                        "configure_opt_in_moe_k5; rebuild extension for TB-1"
                    )
            else:
                self._integrated.configure_opt_in_moe_k5(eff_enabled, eff_specdec)
        self._opt_in_moe_k5_unnorm = eff_enabled
        self._opt_in_moe_k5_specdec = eff_specdec
        self._invalidate_all_stoch_cache()

    def opt_in_moe_k5_status(self) -> dict[str, bool]:
        """Return current TB-1 opt-in k=5 routing configuration."""
        return {
            "opt_in_moe_k5_unnorm": bool(getattr(self, "_opt_in_moe_k5_unnorm", False)),
            "opt_in_moe_k5_specdec": bool(getattr(self, "_opt_in_moe_k5_specdec", False)),
        }

    def configure_tb4_opt_in(
        self,
        *,
        opt_in_nondet_moe_combine: bool = False,
        opt_in_ane_late_dense: bool = False,
    ) -> None:
        """Configure strictly opt-in Track B TB-4 switches (both default False)."""
        self._opt_in_nondet_moe_combine = bool(opt_in_nondet_moe_combine)
        self._opt_in_ane_late_dense = bool(opt_in_ane_late_dense)

    def _resolve_native_tb4_args(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Resolve TB-4 opt-in forward_step arguments (omits keys when both OFF)."""
        req_atomic = kwargs.get("opt_in_nondet_moe_combine")
        req_ane = kwargs.get("opt_in_ane_late_dense")
        use_atomic = (
            bool(getattr(self, "_opt_in_nondet_moe_combine", False))
            if req_atomic is None
            else bool(req_atomic)
        )
        use_ane = (
            bool(getattr(self, "_opt_in_ane_late_dense", False))
            if req_ane is None
            else bool(req_ane)
        )
        is_echo = bool(kwargs.get("echo", False))
        if not (use_atomic or use_ane or is_echo):
            return {}
        return {
            "opt_in_nondet_moe_combine": use_atomic,
            "opt_in_ane_late_dense": use_ane,
            "echo": is_echo,
        }

    _NP7_FWD_KWARG_KEYS: tuple[str, ...] = (
        "skip_kv_update",
        "stop_after_layer",
        "engram_hist_override_l1",
        "engram_hist_override_l14",
        "layered_prefill_active",
        "layered_start_layer",
        "layered_end_layer_exclusive",
        "layered_group_size",
        "layered_keep_l14_engram",
        "layered_decode_waiting",
        "enable_sme2_splite",
        "sme2_splite_e_cpu",
        "sme2_splite_threads",
        "sme2_splite_policy",
        "sme2_splite_affinity",
        "engram_ssd_async_slot",
    )

    @classmethod
    def _extract_np7_fwd_kwargs(cls, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Forward explicit NP-7 kwargs (shared single source of truth for CED & non-CED paths)."""
        out: dict[str, Any] = {}
        for key in cls._NP7_FWD_KWARG_KEYS:
            if key in kwargs and kwargs[key] is not None:
                out[key] = kwargs[key]
        return out

    def _resolve_native_ced_args(
        self,
        *,
        seq_start: int,
        seq_len: int,
        num_seqs: int,
        kwargs: dict[str, Any],
        return_hidden: bool = False,
    ) -> dict[str, Any]:
        """Translate Python lossless CED kwargs/config into native forward_step arguments."""
        req_flag = kwargs.get("lossless_ced_prefill")
        req_mode = kwargs.get("ced_tail_mode")
        req_exact_inv = kwargs.get("ced_exact_invariance")
        exact_inv_attr = bool(getattr(self, "_lossless_ced_exact_invariance", False))
        ced_enabled = bool(getattr(self, "_lossless_ced_enabled", False))
        ced_mode_attr = getattr(self, "_lossless_ced_tail_mode", "exact")
        enabled = bool(
            (req_flag is True)
            or (req_flag is None and ced_enabled)
            or (req_mode in ("exact", "exact_flat", "exact_wedge"))
        )
        if req_flag is False or not enabled:
            if req_exact_inv is True or (req_exact_inv is None and exact_inv_attr):
                return {"ced_exact_invariance": True}
            return {}
        mode_str = req_mode or (
            ced_mode_attr
            if ced_mode_attr != "window"
            else "exact"
        )
        if mode_str in ("exact", "exact_wedge"):
            mode_code = 1
        elif mode_str == "exact_flat":
            mode_code = 2
        else:
            if req_exact_inv is True or (req_exact_inv is None and exact_inv_attr):
                return {"ced_exact_invariance": True}
            return {}

        remaining = int(kwargs.get("next_prefill_tokens") or 0)
        chunk_end = int(seq_start) + int(seq_len)
        total_L = int(kwargs.get("ced_total_prompt_len") or (chunk_end + remaining))
        tail_override = int(kwargs.get("ced_tail_override") or 0)
        cap_tail_req = max(128, int(kwargs.get("ced_capture_tail") or 0))
        t_eff = tail_override if tail_override > 0 else (cap_tail_req + 19 * 127)

        forbid_snap = bool(kwargs.get("ced_forbid_skip_for_prefix_snapshot", False))
        snap_pos = kwargs.get("prefix_cache_snapshot_pos")
        if snap_pos is not None and int(snap_pos) < (total_L - 1):
            forbid_snap = True
        if bool(kwargs.get("prefix_cache_snapshot", False)) and chunk_end < total_L:
            forbid_snap = True
        _ = (num_seqs,)  # Native C++ guard also enforces short_prompt & multi_seq
        # DEV-09: Keep ced_exact_invariance opt-in (allow False with ced_tail_mode=1 when
        # exact_invariance was not explicitly configured True; fail closed only on contradictory
        # explicit False override when engine was configured with exact_invariance=True).
        if mode_code == 1 and exact_inv_attr and req_exact_inv is False:
            raise ValueError(
                "ced_tail_mode='exact' is incompatible with ced_exact_invariance=False "
                "when engine is configured with exact_invariance=True"
            )
        exact_inv = (
            bool(req_exact_inv)
            if req_exact_inv is not None
            else exact_inv_attr
        )
        out: dict[str, Any] = {
            "ced_tail_mode": int(mode_code),
            "ced_total_prompt_len": int(total_L),
            "ced_tail_override": int(tail_override if tail_override > 0 else (t_eff if cap_tail_req > 128 else 0)),
            "ced_forbid_skip_for_prefix_snapshot": bool(forbid_snap),
            "ced_exact_invariance": exact_inv,
        }
        if "strict_bitwise_ced_invariance" in kwargs or bool(kwargs.get("strict_bitwise_ced_invariance", False)):
            out["strict_bitwise_ced_invariance"] = bool(kwargs.get("strict_bitwise_ced_invariance", False))
        if return_hidden or "return_hidden" in kwargs:
            out["return_hidden"] = bool(return_hidden or kwargs.get("return_hidden", False))
        if "return_final_hidden" in kwargs:
            out["return_final_hidden"] = bool(kwargs.get("return_final_hidden", False))
        out.update(self._extract_np7_fwd_kwargs(kwargs))
        return out

    def forward(
        self,
        input_ids: Any,
        cache: Any = None,
        *,
        inputs_embeds: Any = None,
        skip_logits: bool = False,
        last_token_only: bool = False,
        image_mask: Any = None,
        image_token_id: int | None = None,
        capture_dspark_taps: bool = False,
        capture_layer_ids: Sequence[int] | None = None,
        save_verify_state: bool = False,
        return_hidden: bool = False,
        return_hidden_on_skip_logits: bool = True,
        n_confirmed: int | None = None,
        update_dspark_ring: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Execute ALL loaded layers inside ONE SINGLE MTL4CommandBuffer on P1's shared q4
        and return real mx.array logits ([B, L_out, vocab] float32 or [B, L_out, 5120] bf16),
        or (logits, hidden [B, cap_rows, 15360] bf16) when DSpark tap capture is requested."""
        import mlx.core as mx
        import numpy as np

        fwd_sids = self._extract_slot_ids_from_cache(cache)
        if fwd_sids:
            self._invalidate_stoch_cache_slots(fwd_sids)
        if not self.has_loaded_weights:
            raise RuntimeError(
                "DeepSeekV41Metal41Engine.forward() called before loading weights "
                "(call load_checkpoint_option_a() or load_from_mlx_model() first)"
            )
        self.grow_kv_slab_if_needed()
        ids_np = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32))
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        B, L = int(ids_np.shape[0]), int(ids_np.shape[1])
        ids_flat = np.ascontiguousarray(ids_np.reshape(-1), dtype=np.int32)
        embeds_u16 = self._prepare_inputs_embeds_u16(inputs_embeds, B * L, expected_dim=5120)
        if image_mask is None and embeds_u16 is not None:
            img_tok = int(image_token_id if image_token_id is not None else self._image_token_id)
            image_mask = ids_flat == img_tok
        img_arr = (
            np.ascontiguousarray(np.asarray(image_mask, dtype=np.uint8).reshape(-1), dtype=np.uint8)
            if image_mask is not None
            else np.empty((0,), dtype=np.uint8)
        )
        if img_arr.size not in (0, ids_flat.size):
            raise ValueError(
                f"image_mask size {img_arr.size} must be 0 or match input_ids token count {ids_flat.size}"
            )

        want_capture = bool(capture_dspark_taps or return_hidden)
        auto_dspark_ring = bool(update_dspark_ring and self.dspark_has_native_mtp())
        want_save_verify = bool(
            save_verify_state or (n_confirmed is not None and int(n_confirmed) > 0 and L > 1)
        )
        cap_ids_list = (
            [int(x) for x in capture_layer_ids]
            if capture_layer_ids is not None
            else [37, 38, 39]
        )

        ephemeral_slots = (cache is None or not len(cache))
        slots, _ = self._resolve_cache_slots(cache, B)
        self._clear_stoch_cache_sig(slots)
        before_positions = [max(0, self.get_slot_pos(s) + 1) for s in slots]
        try:
            is_prefill = (L > 1)
            if not is_prefill:
                fwd_args: dict[str, Any] = {
                    "input_ids": ids_flat,
                    "is_prefill": False,
                    "skip_logits": bool(skip_logits),
                    "last_token_only": True,
                    "active_slots": slots,
                    "image_mask": img_arr,
                }
                if embeds_u16 is not None:
                    fwd_args["inputs_embeds_bf16"] = embeds_u16
                if want_capture or auto_dspark_ring:
                    fwd_args["capture_dspark_taps"] = True
                    fwd_args["capture_layer_ids"] = cap_ids_list
                if auto_dspark_ring and B <= 32:
                    # NP-1 (RT1-D1-12): Fuse K=0 / R=1 dspark_append_context into THIS single CB!
                    fwd_args["fuse_dspark_append_context"] = True
                if want_save_verify:
                    fwd_args["save_verify_state"] = True
                tb4_args = self._resolve_native_tb4_args(kwargs)
                if tb4_args:
                    fwd_args.update(tb4_args)
                res = dict(self._integrated.forward_step(**fwd_args))
                if not res.get("ok", False):
                    raise RuntimeError(f"Native Metal 4.1 decode forward_step failed: {res.get('error')}")
                self._last_forward_telemetry = {
                    k: v
                    for k, v in res.items()
                    if k not in ("output_bytes", "output_array", "dspark_hidden_u16")
                }
                # O3B-P3/P4/P5 + NP-1: Skip redundant 2nd CB when dspark_append_context was fused in-CB!
                if auto_dspark_ring and not bool(res.get("dspark_ring_fused_in_cb", False)) and res.get("dspark_hidden_u16") is not None:
                    self.dspark_append_context(slots, res["dspark_hidden_u16"], row_lens=[1] * B)
                if not ephemeral_slots:
                    self._advance_cache_offsets(cache, [1] * B, slot_ids=slots)
                logits = self._decode_step_output(res, (B, 1, int(res["output_cols"])))
                if want_capture:
                    hidden = self._decode_dspark_hidden(
                        res, B, chunk_start_pos=before_positions[0] if B == 1 else 0
                    )
                    return logits, hidden
                return logits

            # Prefill or B>=1 MTP verify via native MultiSeqMeta!
            seq_lens = [L] * B
            seq_starts = list(before_positions)
            emit_mask = [0 if skip_logits else 1] * B
            eff_last_token_only = False if want_save_verify else bool(last_token_only)
            fwd_args = {
                "input_ids": ids_flat,
                "is_prefill": True,
                "skip_logits": bool(skip_logits),
                "return_hidden_on_skip_logits": bool(return_hidden_on_skip_logits),
                "last_token_only": eff_last_token_only,
                "active_slots": slots,
                "image_mask": img_arr,
                "seq_lens": seq_lens,
                "seq_start_pos": seq_starts,
                "seq_slot_ids": slots,
                "emit_logit_mask": emit_mask,
            }
            if embeds_u16 is not None:
                fwd_args["inputs_embeds_bf16"] = embeds_u16
            if want_capture:
                fwd_args["capture_dspark_taps"] = True
                fwd_args["capture_layer_ids"] = cap_ids_list
            if want_save_verify:
                fwd_args["save_verify_state"] = True
            ced_args = self._resolve_native_ced_args(
                seq_start=seq_starts[0],
                seq_len=L,
                num_seqs=B,
                kwargs=kwargs,
                return_hidden=return_hidden,
            )
            if ced_args:
                fwd_args.update(ced_args)
            tb4_args = self._resolve_native_tb4_args(kwargs)
            if tb4_args:
                fwd_args.update(tb4_args)
            np7_args = self._extract_np7_fwd_kwargs(kwargs)
            if np7_args:
                fwd_args.update(np7_args)
            res = dict(self._integrated.forward_step(**fwd_args))
            if not res.get("ok", False):
                raise RuntimeError(f"Native Metal 4.1 prefill forward_step failed: {res.get('error')}")
            self._last_forward_telemetry = {
                k: v
                for k, v in res.items()
                if k not in ("output_bytes", "output_array", "dspark_hidden_u16")
            }
            skip_kv = bool(fwd_args.get("skip_kv_update", False))
            layered_paused = bool(res.get("layered_paused", False))
            if not ephemeral_slots and not skip_kv and not layered_paused:
                self._advance_cache_offsets(cache, seq_lens, slot_ids=slots)
                if want_save_verify and cache is not None and len(cache):
                    ids_mx = mx.array(ids_np)
                    c0_rows = getattr(cache[0], "_rows", None)
                    if B == 1:
                        target_c0 = c0_rows[0] if c0_rows is not None else cache[0]
                        target_c0._mtp_draft_stash = (
                            "native_metal41",
                            ids_mx,
                            int(before_positions[0]),
                            int(L),
                            int(slots[0]),
                        )
                    elif c0_rows is not None and len(c0_rows) >= B:
                        for r in range(B):
                            c0_rows[r]._mtp_draft_stash = (
                                "native_metal41",
                                ids_mx[r : r + 1],
                                int(before_positions[r]),
                                int(L),
                                int(slots[r]),
                            )
            out_rows_n = int(res.get("output_rows", 0))
            out_cols_n = int(res.get("output_cols", 0))
            if layered_paused or out_rows_n == 0:
                out_dt = mx.bfloat16 if bool(res.get("output_is_bf16", False)) else mx.float32
                logits = mx.zeros((B, 0, out_cols_n), out_dt)
                if want_capture:
                    return logits, None
                return logits
            if res.get("output_array") is None and "output_bytes" not in res:
                logits = None
            else:
                l_out = out_rows_n // B
                logits = self._decode_step_output(res, (B, l_out, out_cols_n))
            if want_capture:
                if res.get("dspark_hidden_u16") is None and int(res.get("ced_mode_applied", 0)) != 0:
                    return logits, None
                hidden = self._decode_dspark_hidden(
                    res, B, chunk_start_pos=before_positions[0] if B == 1 else 0
                )
                return logits, hidden
            return logits
        finally:
            if ephemeral_slots:
                for s in slots:
                    self.free_slot(s)

    def forward_verify_batch(
        self,
        inputs: Any,
        row_caches: Sequence[Any],
        *,
        seq_lens: Sequence[int] | None = None,
        skip_logits: bool = False,
        capture_layer_ids: Sequence[int] = (37, 38, 39),
        fused_argmax_lse: bool = False,
        transactional_verify: bool = False,
        tree_anc_masks: Sequence[int] | None = None,
        tree_depths: Sequence[int] | None = None,
        tree_parents: Sequence[int] | None = None,
        use_tree_verify: bool = True,
        allow_t0_k32_shortlist: bool = False,
        sampling_temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        sampling_min_p: float = 0.0,
        sampling_top_k: int = 0,
        request_prompt_logprobs: bool = False,
        has_active_grammar: bool = False,
    ) -> tuple[Any, Any, list[Any]]:
        """Verify B requests' MTP draft blocks (uniform [B, R] OR ragged [R_0, ..., R_{B-1}],
        linear OR branching tree) in ONE native Metal 4.1 verify forward (O3B-P1/P2/P5 Blocker 3 fix).

        Enforces `1 <= R_i <= 64`, `sum(R_i) <= 512`, and `sum(R_i) <= 192` when `B >= 16`
        (guards BM=64 dense 3->4 M-tile cliff). Routes natively through `step_verify_tree_batch`
        when `use_tree_verify=True` (supporting both linear and tree masks!).
        """
        verify_sids = self._extract_slot_ids_from_cache(row_caches)
        if verify_sids:
            self._invalidate_stoch_cache_slots(verify_sids)
        import mlx.core as mx
        import numpy as np

        if not self.has_loaded_weights:
            raise RuntimeError(
                "DeepSeekV41Metal41Engine.forward_verify_batch() called before loading weights"
            )

        is_ragged_input = False
        per_row_ids: list[np.ndarray] = []
        if seq_lens is not None:
            sl_list = [int(x) for x in seq_lens]
            B = len(sl_list)
            ids_flat = np.ascontiguousarray(np.asarray(inputs, dtype=np.int32).reshape(-1), dtype=np.int32)
            if sum(sl_list) != int(ids_flat.size):
                raise ValueError(
                    f"forward_verify_batch sum(seq_lens)={sum(sl_list)} != len(inputs)={int(ids_flat.size)}"
                )
            off = 0
            for r_len in sl_list:
                per_row_ids.append(ids_flat[off : off + r_len])
                off += r_len
            is_ragged_input = len(set(sl_list)) > 1
        elif isinstance(inputs, (list, tuple)) and len(inputs) > 0 and isinstance(inputs[0], (list, tuple, np.ndarray)):
            B = len(inputs)
            sl_list = []
            for row in inputs:
                arr_r = np.ascontiguousarray(np.asarray(row, dtype=np.int32).reshape(-1), dtype=np.int32)
                per_row_ids.append(arr_r)
                sl_list.append(int(arr_r.size))
            ids_flat = np.ascontiguousarray(np.concatenate(per_row_ids, axis=0), dtype=np.int32)
            is_ragged_input = len(set(sl_list)) > 1
        else:
            ids_np = np.ascontiguousarray(np.asarray(inputs, dtype=np.int32))
            if ids_np.ndim == 1:
                ids_np = ids_np[None, :]
            B, R = int(ids_np.shape[0]), int(ids_np.shape[1])
            sl_list = [R] * B
            ids_flat = np.ascontiguousarray(ids_np.reshape(-1), dtype=np.int32)
            per_row_ids = [ids_np[r] for r in range(B)]

        if B != len(row_caches):
            raise ValueError(
                f"forward_verify_batch batch size mismatch: inputs B={B}, len(row_caches)={len(row_caches)}"
            )
        total_r = int(sum(sl_list))
        if B <= 0 or total_r <= 0 or any(r <= 0 or r > _MAX_VERIFY_SEQ_LEN for r in sl_list):
            raise ValueError(
                f"forward_verify_batch requires 1 <= R_i <= {_MAX_VERIFY_SEQ_LEN}, got B={B}, seq_lens={sl_list}"
            )
        if total_r > _MAX_VERIFY_TOTAL_TOKENS:
            raise ValueError(
                f"forward_verify_batch requires sum(R_i) <= {_MAX_VERIFY_TOTAL_TOKENS}, got {total_r}"
            )
        if B >= 16 and total_r > _B16_WATERFILL_SUM_R_CAP:
            raise ValueError(
                f"forward_verify_batch B={B} >= 16 requires sum(R_i) <= {_B16_WATERFILL_SUM_R_CAP}, got {total_r}"
            )

        self.grow_kv_slab_if_needed()
        slots: list[int] = []
        before_list: list[int] = []
        row_caches_list = row_caches if isinstance(row_caches, list) else list(row_caches)
        for r, rc in enumerate(row_caches_list):
            rc_slots, _ = self._resolve_cache_slots(rc, 1)
            slot_r = int(rc_slots[0])
            before_r = int(rc[0].size())
            slots.append(slot_r)
            before_list.append(before_r)
        if len(set(slots)) != len(slots):
            raise RuntimeError(f"forward_verify_batch duplicate StatePool slots across rows: {slots}")

        cap_ids_list = [int(x) for x in capture_layer_ids]
        has_native_tree_fn = use_tree_verify and hasattr(self._integrated, "step_verify_tree_batch")
        if has_native_tree_fn and (
            is_ragged_input
            or transactional_verify
            or fused_argmax_lse
            or tree_anc_masks is not None
            or tree_depths is not None
            or tree_parents is not None
        ):
            res = dict(
                self._integrated.step_verify_tree_batch(
                    input_ids=ids_flat,
                    seq_lens=sl_list,
                    seq_start_pos=before_list,
                    seq_slot_ids=slots,
                    fused_argmax_lse=bool(fused_argmax_lse),
                    transactional_verify=bool(transactional_verify),
                    skip_logits=bool(skip_logits),
                    tree_anc_masks=tree_anc_masks,
                    tree_depths=tree_depths,
                    tree_parents=tree_parents,
                    image_mask=np.empty((0,), dtype=np.uint8),
                    capture_dspark_taps=True,
                    capture_layer_ids=cap_ids_list,
                    allow_t0_k32_shortlist=bool(allow_t0_k32_shortlist),
                    sampling_temperature=float(sampling_temperature),
                    sampling_top_p=float(sampling_top_p),
                    sampling_min_p=float(sampling_min_p),
                    sampling_top_k=int(sampling_top_k),
                    request_prompt_logprobs=bool(request_prompt_logprobs),
                    has_active_grammar=bool(has_active_grammar),
                )
            )
        else:
            fwd_args: dict[str, Any] = {
                "input_ids": ids_flat,
                "is_prefill": True,
                "is_verify": True,
                "fused_argmax_lse": bool(fused_argmax_lse),
                "transactional_verify": bool(transactional_verify),
                "skip_logits": bool(skip_logits),
                "last_token_only": False,
                "active_slots": slots,
                "image_mask": np.empty((0,), dtype=np.uint8),
                "seq_lens": sl_list,
                "seq_start_pos": before_list,
                "seq_slot_ids": slots,
                "emit_logit_mask": [0 if skip_logits else 1] * B,
                "capture_dspark_taps": True,
                "capture_layer_ids": cap_ids_list,
                "save_verify_state": not bool(transactional_verify),
                "allow_t0_k32_shortlist": bool(allow_t0_k32_shortlist),
                "sampling_temperature": float(sampling_temperature),
                "sampling_top_p": float(sampling_top_p),
                "sampling_min_p": float(sampling_min_p),
                "sampling_top_k": int(sampling_top_k),
                "request_prompt_logprobs": bool(request_prompt_logprobs),
                "has_active_grammar": bool(has_active_grammar),
            }
            if tree_anc_masks is not None:
                fwd_args["tree_anc_masks"] = tree_anc_masks
            if tree_depths is not None:
                fwd_args["tree_depths"] = tree_depths
            if tree_parents is not None:
                fwd_args["tree_parents"] = tree_parents
            res = dict(self._integrated.forward_step(**fwd_args))
        if not res.get("ok", False):
            raise RuntimeError(
                f"Native Metal 4.1 forward_verify_batch failed: {res.get('error')}"
            )
        self._last_forward_telemetry = {
            k: v
            for k, v in res.items()
            if k not in ("output_bytes", "output_array", "dspark_hidden_u16")
        }

        if not transactional_verify:
            for r, rc in enumerate(row_caches_list):
                r_len = sl_list[r]
                self._advance_cache_offsets(rc, [r_len], slot_ids=[slots[r]])
                rc[0]._mtp_draft_stash = (
                    "native_metal41",
                    mx.array(per_row_ids[r][None, :]),
                    int(before_list[r]),
                    int(r_len),
                    int(slots[r]),
                )

        if fused_argmax_lse and res.get("argmax_tokens"):
            logits: Any = {
                "argmax_tokens": list(res["argmax_tokens"]),
                "argmax_vals": list(res.get("argmax_vals", [])),
                "lse_vals": list(res.get("lse_vals", [])),
                "h1_vals": list(res.get("h1_vals", [])),
                "seq_lens": list(sl_list),
            }
        elif is_ragged_input:
            out_cols = int(res["output_cols"])
            flat_out = self._decode_step_output(res, (total_r, out_cols))
            logits = []
            off = 0
            for r_len in sl_list:
                logits.append(flat_out[off : off + r_len])
                off += r_len
        else:
            logits = self._decode_step_output(res, (B, sl_list[0], int(res["output_cols"])))
        hidden = self._decode_dspark_hidden(
            res, B, chunk_start_pos=0, seq_lens=sl_list
        )
        return logits, hidden, row_caches_list

    def rollback_slot_verify(self, cache: Any, accepted: int, num_drafts: int) -> bool:
        """Roll back one native Metal 4.1 StatePool slot after MTP verification."""
        import mlx.core as mx
        import numpy as np

        rb_sids = self._extract_slot_ids_from_cache(cache)
        if rb_sids:
            self._invalidate_stoch_cache_slots(rb_sids)
        if not cache:
            return False
        accepted_i = int(accepted)
        num_drafts_i = int(num_drafts)
        if not (0 <= accepted_i <= num_drafts_i):
            return False
        c0_rows = getattr(cache[0], "_rows", None)
        stash_holder = c0_rows[0] if (c0_rows is not None and len(c0_rows) == 1) else cache[0]
        stash = getattr(stash_holder, "_mtp_draft_stash", None)
        if (
            not isinstance(stash, tuple)
            or len(stash) != 5
            or stash[0] != "native_metal41"
        ):
            return False
        _, inputs_row, before, width, slot_id = stash
        before_i = int(before)
        width_i = int(width)
        slot_i = int(slot_id)
        if width_i != num_drafts_i + 1:
            return False
        if any(int(item.size()) != before_i + width_i for item in cache):
            return False
        stash_holder._mtp_draft_stash = None

        count = accepted_i + 1
        end = before_i + count
        ids_np = np.ascontiguousarray(np.asarray(inputs_row, dtype=np.int32).reshape(-1))
        accepted_tokens = [int(t) for t in ids_np[:count]]

        res = dict(
            self._integrated.rollback_slot_verify(
                slot_i,
                accepted_i,
                num_drafts_i,
                accepted_tokens,
            )
        )
        if not res.get("ok", False):
            raise RuntimeError(
                f"Native Metal 4.1 rollback_slot_verify(slot={slot_i}, accepted={accepted_i}, "
                f"num_drafts={num_drafts_i}) failed: {res.get('error')}"
            )
        self._bump_slot_bind_epoch(slot_i)
        self._mark_slot_mutated(slot_i)

        end_mx = mx.array([end], dtype=mx.int32)
        delta_len = count - width_i
        for item in cache:
            rows = getattr(item, "_rows", None)
            target_items = list(rows) if rows is not None else [item]
            for ti in target_items:
                if hasattr(ti, "set_offset"):
                    ti.set_offset(end, end_mx)
                elif hasattr(ti, "set_size"):
                    ti.set_size(end)
                else:
                    if getattr(ti, "_dense", None) is None:
                        ti._dense = [None] * 7
                    ti._dense[0] = end_mx
                ti._v41_native_dirty = True
            if rows is not None:
                item._dense = None
            if delta_len != 0 and (
                getattr(item, "left_padding", None) is not None
                or getattr(item, "lengths", None) is not None
            ):
                item.advance(delta_len)
        return True

    def forward_multiseq_prefill(
        self,
        input_ids: Any,
        multiseq_meta: Any,
        cache: Any = None,
        *,
        inputs_embeds: Any = None,
        skip_logits: bool = False,
        last_token_only: bool = True,
        image_mask: Any = None,
        image_token_id: int | None = None,
        capture_dspark_taps: bool = False,
        capture_layer_ids: Sequence[int] | None = None,
        save_verify_state: bool = False,
        dspark_tail_target_lens: Sequence[int] | None = None,
        dspark_drain_to_ctx_ring: bool = False,
        mode1_direct_paged_ready: bool | None = None,
        step_id: int = 1,
        **kwargs: Any,
    ) -> Any:
        """Execute a REAL native Metal 4.1 MultiSeqMeta boundary-isolated prefill chunk in ONE CB
        and return real mx.array logits ([M_out, vocab] float32 or [M_out, 5120] bf16), or
        (logits, hidden) when capture_dspark_taps=True."""
        import numpy as np

        del step_id
        ms_sids = self._extract_multiseq_slot_ids(multiseq_meta, cache=cache)
        if ms_sids:
            self._invalidate_stoch_cache_slots(ms_sids)
        if not self.has_loaded_weights:
            raise RuntimeError(
                "DeepSeekV41Metal41Engine.forward_multiseq_prefill() called before loading weights"
            )
        ids_np = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).reshape(-1), dtype=np.int32)
        embeds_u16 = self._prepare_inputs_embeds_u16(inputs_embeds, int(ids_np.size), expected_dim=5120)
        if image_mask is None and embeds_u16 is not None:
            img_tok = int(image_token_id if image_token_id is not None else self._image_token_id)
            image_mask = ids_np == img_tok
        img_arr = (
            np.ascontiguousarray(np.asarray(image_mask, dtype=np.uint8).reshape(-1), dtype=np.uint8)
            if image_mask is not None
            else np.empty((0,), dtype=np.uint8)
        )
        if img_arr.size not in (0, ids_np.size):
            raise ValueError(
                f"image_mask size {img_arr.size} must be 0 or match input_ids token count {ids_np.size}"
            )

        def _get(field: str, default: Any = None) -> Any:
            if isinstance(multiseq_meta, dict):
                return multiseq_meta.get(field, default)
            return getattr(multiseq_meta, field, default)

        num_seqs = int(_get("num_seqs", 1))
        if num_seqs <= 0:
            raise ValueError(f"forward_multiseq_prefill: num_seqs must be > 0, got {num_seqs}")
        seq_lens = [int(x) for x in list(_get("seq_lens", _get("seq_len", [int(ids_np.size)])))[:num_seqs]]
        seq_starts = [int(x) for x in list(_get("seq_start_pos", [0] * num_seqs))[:num_seqs]]
        slot_ids = [int(x) for x in list(_get("slot_ids", _get("slot_id", list(range(num_seqs)))))[:num_seqs]]
        raw_emit = _get("emit_logit_mask", None)
        emit_mask = (
            [int(x) for x in list(raw_emit)[:num_seqs]]
            if raw_emit is not None
            else ([0 if skip_logits else 1] * num_seqs)
        )
        if len(seq_lens) != num_seqs or len(seq_starts) != num_seqs or len(slot_ids) != num_seqs or len(emit_mask) != num_seqs:
            raise ValueError(
                f"forward_multiseq_prefill metadata length mismatch for num_seqs={num_seqs}: "
                f"seq_lens={len(seq_lens)}, seq_starts={len(seq_starts)}, "
                f"slot_ids={len(slot_ids)}, emit_mask={len(emit_mask)}"
            )
        if sum(seq_lens) != int(ids_np.size):
            raise ValueError(
                f"forward_multiseq_prefill sum(seq_lens)={sum(seq_lens)} != input_ids.size={int(ids_np.size)}"
            )
        if len(set(slot_ids)) != len(slot_ids):
            raise ValueError(f"forward_multiseq_prefill duplicate slot_ids: {slot_ids}")
        self._clear_stoch_cache_sig(slot_ids)
        # UP3-P4 (B8 Option D+C): multi-sequence ragged DSpark tap capture aliases into
        # sc.verify_pool_bf (256 MiB, dead on !transactional_verify && !is_verify) for B <= 64,
        # with optional Option C tail-only filtering and in-CB tiled drain -> Set 12 ctx_ring.

        self.grow_kv_slab_if_needed()
        # Snapshot prior slot positions before mutating; never restore prev_pos on slots
        # whose KV page tables were already wiped by reset_slot()!
        prior_slot_pos = [(sl, self.get_slot_pos(sl)) for sl in slot_ids]
        did_reset: set[int] = set()
        try:
            # Ensure slot positions match seq_start_pos - 1 (last written token index; -1 when empty)
            for sl, sp in zip(slot_ids, seq_starts):
                if sp == 0 and self.get_slot_pos(sl) != -1:
                    if not self.reset_slot(sl):
                        raise RuntimeError(f"Native Metal 4.1 StatePool reset_slot({sl}) failed (GPU drain timeout)")
                    did_reset.add(sl)
                elif sp > 0:
                    self.set_slot_pos(sl, sp - 1)

            fwd_args: dict[str, Any] = {
                "input_ids": ids_np,
                "is_prefill": True,
                "skip_logits": bool(skip_logits),
                "last_token_only": False if save_verify_state else bool(last_token_only),
                "active_slots": slot_ids,
                "image_mask": img_arr,
                "seq_lens": seq_lens,
                "seq_start_pos": seq_starts,
                "seq_slot_ids": slot_ids,
                "emit_logit_mask": emit_mask,
            }
            if embeds_u16 is not None:
                fwd_args["inputs_embeds_bf16"] = embeds_u16
            if capture_dspark_taps:
                fwd_args["capture_dspark_taps"] = True
                fwd_args["capture_layer_ids"] = (
                    [int(x) for x in capture_layer_ids]
                    if capture_layer_ids is not None
                    else [37, 38, 39]
                )
            if save_verify_state:
                fwd_args["save_verify_state"] = True
            if dspark_tail_target_lens is not None:
                fwd_args["dspark_tail_target_lens"] = [int(x) for x in dspark_tail_target_lens]
            if dspark_drain_to_ctx_ring:
                fwd_args["dspark_drain_to_ctx_ring"] = True
            eff_mode1_ready = (
                self.mode1_direct_paged_ready
                if mode1_direct_paged_ready is None
                else bool(mode1_direct_paged_ready)
            )
            if eff_mode1_ready or mode1_direct_paged_ready is not None:
                fwd_args["mode1_direct_paged_ready"] = eff_mode1_ready
            ced_args = self._resolve_native_ced_args(
                seq_start=seq_starts[0],
                seq_len=seq_lens[0],
                num_seqs=num_seqs,
                kwargs=kwargs,
            )
            if ced_args:
                fwd_args.update(ced_args)
            else:
                fwd_args.update(self._extract_np7_fwd_kwargs(kwargs))
            raw_seq_total_lens = _get("seq_total_prompt_lens", kwargs.get("seq_total_prompt_lens"))
            raw_seq_forbid_snap = _get("seq_forbid_ced_snapshot", kwargs.get("seq_forbid_ced_snapshot"))
            if raw_seq_total_lens is not None:
                seq_total_lens_list = [int(x) for x in list(raw_seq_total_lens)[:num_seqs]]
                if len(seq_total_lens_list) != num_seqs:
                    raise ValueError(
                        f"forward_multiseq_prefill seq_total_prompt_lens length {len(seq_total_lens_list)} != num_seqs={num_seqs}"
                    )
                fwd_args["seq_total_prompt_lens"] = seq_total_lens_list
            if raw_seq_forbid_snap is not None:
                seq_forbid_snap_list = [bool(x) for x in list(raw_seq_forbid_snap)[:num_seqs]]
                if len(seq_forbid_snap_list) != num_seqs:
                    raise ValueError(
                        f"forward_multiseq_prefill seq_forbid_ced_snapshot length {len(seq_forbid_snap_list)} != num_seqs={num_seqs}"
                    )
                fwd_args["seq_forbid_ced_snapshot"] = seq_forbid_snap_list
            res = dict(
                self._call_with_optional_kwargs(
                    self._integrated.forward_step,
                    fwd_args,
                    ("seq_total_prompt_lens", "seq_forbid_ced_snapshot"),
                )
            )
            if not res.get("ok", False):
                raise RuntimeError(f"Native Metal 4.1 forward_multiseq_prefill failed: {res.get('error')}")
        except Exception:
            for sl, prev_pos in prior_slot_pos:
                if sl not in did_reset:
                    self.set_slot_pos(sl, prev_pos)
            raise
        self._last_forward_telemetry = {
            k: v
            for k, v in res.items()
            if k not in ("output_bytes", "output_array", "dspark_hidden_u16")
        }
        skip_kv = bool(fwd_args.get("skip_kv_update", False))
        layered_paused = bool(res.get("layered_paused", False))
        if cache is not None and len(cache) and not skip_kv and not layered_paused:
            self._advance_cache_offsets(cache, seq_lens, slot_ids=slot_ids)
        else:
            for sl in slot_ids:
                self._mark_slot_mutated(sl)
        out_rows_n = int(res.get("output_rows", 0))
        out_cols_n = int(res.get("output_cols", 0))
        if layered_paused or out_rows_n == 0:
            import mlx.core as mx

            out_dt = mx.bfloat16 if bool(res.get("output_is_bf16", False)) else mx.float32
            logits = mx.zeros((0, out_cols_n), out_dt)
            if capture_dspark_taps:
                return logits, None
            return logits
        logits = self._decode_step_output(res, (out_rows_n, out_cols_n))
        if capture_dspark_taps:
            if res.get("dspark_hidden_u16") is None and int(res.get("ced_mode_applied", 0)) != 0:
                return logits, None
            hidden = self._decode_dspark_hidden(
                res,
                num_seqs,
                chunk_start_pos=seq_starts[0] if num_seqs == 1 else 0,
                seq_lens=seq_lens,
            )
            return logits, hidden
        return logits

    def attach_to_model(self, model: Any) -> "DeepSeekV41Metal41Engine":
        """Attach this Metal 4.1 engine to an oMLX DeepSeek-V4.1 Model instance while strictly preserving 32L Vision."""
        try:
            self._attached_models.append(weakref.ref(model))
        except TypeError:
            pass
        setattr(model, "_metal41_engine", self)
        lora_sig = getattr(self, "_wo_b_lora_signature", None)
        if lora_sig:
            setattr(model, "_omlx_lora_signature", lora_sig)
        cfg = getattr(model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "image_token_id"):
                self._image_token_id = int(cfg.image_token_id)
            if getattr(cfg, "vision_enabled", False) and int(getattr(cfg, "vision_n_layers", 0)) == 32:
                # Explicitly record 32L Vision preservation invariant (PREFERENCES_LOCKED_v13)
                setattr(model, "_v41_vision_n_layers_preserved", 32)
        lm = getattr(model, "language_model", None)
        if lm is not None:
            setattr(lm, "_metal41_engine", self)
            if lora_sig:
                setattr(lm, "_omlx_lora_signature", lora_sig)
            if hasattr(lm, "set_native_metal41_engine"):
                lm.set_native_metal41_engine(self)
            if self.has_loaded_weights:
                dim = int(getattr(getattr(lm, "_config", None), "dim", 5120))
                lm.embed = make_native_metal41_embedding(self, dim=dim)
        return self

    def load_wo_b_lora_adapter(
        self,
        adapter_dir: str | Path,
        model: Any | None = None,
    ) -> dict[str, Any]:
        """Load an isolated native Metal 4.1 wo_b LoRA adapter into Set 12.

        Fail-closed: raises RuntimeError if the native engine is not initialized
        or if loading/validation fails (ZERO silent bypass!). Also stamps
        `_omlx_lora_signature` on `model` and `model.language_model` for KV
        prefix cache isolation.
        """
        if self._integrated is None or not self.has_loaded_weights:
            raise RuntimeError(
                "load_wo_b_lora_adapter requires an initialized Metal 4.1 engine with loaded weights"
            )
        from ...lora_adapters import fingerprint as _lora_fingerprint

        resolved = str(Path(adapter_dir).expanduser().resolve())
        res = dict(self._integrated.load_wo_b_lora_adapter(resolved))
        if not res.get("ok", False):
            raise RuntimeError(
                f"Native Metal 4.1 wo_b LoRA load failed for {resolved}: {res.get('error', 'unknown error')}"
            )
        sig = _lora_fingerprint(resolved)
        self._wo_b_lora_signature = sig
        self._wo_b_lora_model = model
        res["signature"] = sig
        if model is not None:
            setattr(model, "_omlx_lora_signature", sig)
            lm = getattr(model, "language_model", None)
            if lm is not None:
                setattr(lm, "_omlx_lora_signature", sig)
        return res

    def clear_wo_b_lora_adapter(self, model: Any | None = None) -> None:
        """Clear the active native Metal 4.1 wo_b LoRA adapter and remove cache signatures."""
        if self._integrated is not None:
            self._integrated.clear_wo_b_lora_adapter()
        self._wo_b_lora_signature = None
        target = model if model is not None else getattr(self, "_wo_b_lora_model", None)
        if target is not None:
            if hasattr(target, "_omlx_lora_signature"):
                delattr(target, "_omlx_lora_signature")
            lm = getattr(target, "language_model", None)
            if lm is not None and hasattr(lm, "_omlx_lora_signature"):
                delattr(lm, "_omlx_lora_signature")
        self._wo_b_lora_model = None

    def wo_b_lora_info(self) -> dict[str, Any]:
        """Return metadata about the active native Metal 4.1 wo_b LoRA adapter."""
        if self._integrated is None:
            return {"loaded": False, "adapter_dir": "", "rank": 0, "alpha": 0.0, "scale": 0.0, "num_layers": 0, "layers": [], "bytes": 0}
        info = dict(self._integrated.wo_b_lora_info())
        info["signature"] = getattr(self, "_wo_b_lora_signature", None)
        return info

    def close(self) -> None:
        """Deterministically release ONLY this engine's Metal resources (never clobber global MLX wired limit!).
        Option 3B v3 (O3B-P0): ALWAYS shut down `_phase2_executor` (wait=True) BEFORE `ig.close()`
        so background Phase 2 threads can never race against teardown/quarantine.
        Attempts every closer and re-raises the first exception instead of silently swallowing errors (DEV-18)."""
        if self._closed:
            return
        self._closed = True
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            for attr in (
                "_capture_meta_by_id",
                "_export_snapshot_cache",
                "_slot_exported_meta",
                "_slot_generations",
            ):
                d = getattr(self, attr, None)
                if d is not None:
                    d.clear()
        finally:
            if lock is not None:
                lock.release()
        self._spec_scheduler = None
        self._native_drafter = None
        self._kv_slab_cache = None
        first_exc: BaseException | None = None
        # O3B-P0 CRITICAL ORDER: join background executor BEFORE closing IntegratedForwardEngine!
        p2_exec = getattr(self, "_phase2_executor", None)
        if p2_exec is not None:
            try:
                p2_exec.shutdown(wait=True, cancel_futures=False)
            except BaseException as exc:
                first_exc = exc
        ig = getattr(self, "_integrated", None)
        self._integrated = None
        if ig is not None and hasattr(ig, "close"):
            try:
                ig.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        h_lock = getattr(self, "_handles_lock", None)
        if h_lock is not None:
            with h_lock:
                handles = list(getattr(self, "_owned_handles", ()))
                if hasattr(self, "_owned_handles"):
                    self._owned_handles.clear()
        else:
            handles = list(getattr(self, "_owned_handles", ()))
            if hasattr(self, "_owned_handles"):
                self._owned_handles.clear()
        for h in handles:
            try:
                h.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        # DEV-09: Break attached model / language_model / embed back-references and clear
        # nanobind runtime & dispatcher refs before gc.unfreeze() + gc.collect() (0 leaked instances).
        attached_refs = list(getattr(self, "_attached_models", ()))
        if hasattr(self, "_attached_models"):
            self._attached_models.clear()
        for m_ref in attached_refs:
            mdl = m_ref()
            if mdl is None:
                continue
            for obj in (
                mdl,
                getattr(mdl, "language_model", None),
                getattr(mdl, "_language_model", None),
            ):
                if obj is None:
                    continue
                for attr in ("_metal41_engine", "_native_metal41_engine"):
                    if getattr(obj, attr, None) is self:
                        try:
                            setattr(obj, attr, None)
                        except Exception:
                            pass
                emb = getattr(obj, "embed", None)
                if emb is not None:
                    for attr in ("_metal41_engine", "_native_metal41_engine"):
                        if getattr(emb, attr, None) is self:
                            try:
                                setattr(emb, attr, None)
                            except Exception:
                                pass
                    if hasattr(emb, "_engine_ref"):
                        try:
                            emb._engine_ref = lambda: None
                        except Exception:
                            pass
        self.dispatcher = None
        rt = getattr(self, "runtime", None)
        self.runtime = None
        if rt is not None and hasattr(rt, "close"):
            try:
                rt.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        # NP-1 (RT1-D1-12) + DEV-09: Always unfreeze + collect on engine teardown so nanobind
        # instances are deterministically reclaimed before interpreter exit!
        was_frozen = bool(getattr(self, "_gc_frozen_by_loader", False))
        self._gc_frozen_by_loader = False
        try:
            import gc as _gc

            if hasattr(_gc, "unfreeze"):
                _gc.unfreeze()
            if was_frozen:
                _gc.set_threshold(700, 10, 10)
            _gc.collect()
        except BaseException as exc:
            if first_exc is None:
                first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "DeepSeekV41Metal41Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class NativeDsparkMetal41Drafter:
    """Option 3B v3 `SpeculativeDrafterProtocol` adapter backed by native Metal 4.1 `q4`
    1214-native DSpark MTP (co-resident in Set 12) + C++20 `SpecBatchScheduler`."""

    def __init__(
        self,
        engine: DeepSeekV41Metal41Engine,
        *,
        head_mode_small_b: str = "q4_g32",
        head_mode_large_b: str = "splitzip12",
    ) -> None:
        self._engine = engine
        self._head_mode_small_b = str(head_mode_small_b)
        self._head_mode_large_b = str(head_mode_large_b)
        self._last_batch_size = 1

    @property
    def kind(self) -> str:
        return "dspark_mtp_1214"

    @property
    def max_draft_len(self) -> int:
        return 5

    @property
    def update_dspark_ring(self) -> bool:
        return True

    @property
    def head_mode(self) -> str:
        return self._head_mode_small_b if self._last_batch_size <= 3 else self._head_mode_large_b

    @property
    def source_kind(self) -> str:
        return "dspark_mtp_1214"

    @property
    def q_is_exact(self) -> bool:
        return True

    def append_context(
        self, main_hidden: Any, cache: Any, *, batch_size: int | None = None
    ) -> None:
        """Unconditionally append target hidden states into native DSparkContextCache(128)."""
        if main_hidden is None:
            return
        if isinstance(cache, (list, tuple)) and cache and isinstance(cache[0], int):
            slots = [int(s) for s in cache]
        else:
            # S1-H5: Infer batch_size cleanly instead of hardcoding batch_size=1!
            eff_b = int(batch_size) if batch_size is not None else 0
            if eff_b <= 0:
                c0 = cache[0] if (isinstance(cache, (list, tuple)) and cache) else None
                rows_attr = getattr(c0, "_rows", None) if c0 is not None else None
                if rows_attr is not None:
                    eff_b = len(rows_attr)
                elif hasattr(main_hidden, "ndim") and int(main_hidden.ndim) == 3:
                    eff_b = int(main_hidden.shape[0])
                elif isinstance(cache, (list, tuple)) and cache and isinstance(cache[0], (list, tuple)):
                    eff_b = len(cache)
                else:
                    eff_b = 1
            if (
                isinstance(cache, (list, tuple))
                and cache
                and isinstance(cache[0], (list, tuple))
            ):
                slots = [self._engine._resolve_cache_slots(rc, 1)[0][0] for rc in cache]
            else:
                slots, _ = self._engine._resolve_cache_slots(cache, eff_b)
        self._engine.dspark_append_context(slots, main_hidden)

    def propose(
        self,
        input_ids: Any,
        main_hidden: Any,
        cache: Any,
        *,
        draft_length: int | None = None,
        draft_lengths: Sequence[int] | None = None,
        temperature: float = 0.0,
        batch_size: int = 1,
        k0_bypass: bool = False,
        append_context: bool = True,
    ) -> Any:
        import numpy as np
        from .dspark import DrafterProposal

        b = max(1, int(batch_size))
        self._last_batch_size = b
        if isinstance(cache, (list, tuple)) and cache and isinstance(cache[0], int):
            slots = [int(s) for s in cache]
        elif isinstance(cache, (list, tuple)) and cache and isinstance(cache[0], (list, tuple)):
            slots = [self._engine._resolve_cache_slots(rc, 1)[0][0] for rc in cache]
        else:
            slots, _ = self._engine._resolve_cache_slots(cache, b)

        if k0_bypass or (draft_length is not None and int(draft_length) <= 0):
            if main_hidden is not None:
                self._engine.dspark_append_context(slots, main_hidden)
            return DrafterProposal(
                tokens=np.zeros((b, 0), dtype=np.int32),
                draft_logits=None,
                confidences=None,
                source_kind="k0_bypass",
                head_mode=self.head_mode,
                q_is_exact=True,
                update_dspark_ring=True,
            )

        eff_k = int(draft_length) if draft_length is not None else (
            max((int(x) for x in draft_lengths), default=self.max_draft_len)
            if draft_lengths is not None
            else self.max_draft_len
        )
        width = max(1, min(eff_k, self.max_draft_len))
        if (
            isinstance(input_ids, (list, tuple))
            and len(input_ids) == b
            and input_ids
            and isinstance(input_ids[0], (list, tuple))
        ):
            seq_lens = [max(1, len(row)) for row in input_ids]
            ids_flat = np.ascontiguousarray(
                np.asarray([int(t) for row in input_ids for t in row], dtype=np.int32),
                dtype=np.int32,
            )
        else:
            ids_flat = np.ascontiguousarray(
                np.asarray(input_ids, dtype=np.int32).reshape(-1), dtype=np.int32
            )
            seq_lens = [max(1, int(ids_flat.size) // b)] * b
        # S1-H5: Pass explicit inferred hidden_cols (and step_speculative_verify_and_draft normalizes mx.array BF16!)
        hidden_cols = (
            int(main_hidden.shape[-1])
            if (main_hidden is not None and hasattr(main_hidden, "shape") and len(main_hidden.shape) >= 2)
            else 0
        )
        draft_only = (main_hidden is not None) or (not append_context)
        res = self._engine.step_speculative_verify_and_draft(
            active_slots=slots,
            draft_tokens=ids_flat,
            seq_lens=seq_lens,
            k_draft=width,
            temperature=float(temperature),
            run_target_verify=not draft_only,
            append_context=bool(append_context),
            supplied_target_argmax=ids_flat.tolist() if draft_only else None,
            supplied_target_lse=[0.0] * int(ids_flat.size) if draft_only else None,
            supplied_hidden_bf16=main_hidden,
            supplied_hidden_cols=hidden_cols,
        )
        next_draft = np.asarray(res.get("next_draft_tokens", []), dtype=np.int32)
        confs = np.asarray(res.get("conf_logits", []), dtype=np.float32)
        raw_alt = res.get("next_alt_root_tokens")
        alt_root = (
            [int(x) if int(x) >= 0 else None for x in raw_alt]
            if raw_alt is not None
            else None
        )
        return DrafterProposal(
            tokens=next_draft,
            draft_logits=None,
            confidences=confs,
            source_kind="dspark_mtp_1214",
            head_mode=self.head_mode,
            q_is_exact=True,
            update_dspark_ring=True,
            alt_root_tokens=alt_root,
        )


# UP4-P4 Option A+: Canonical list of all 11 OpenAI / oMLX sampling features that
# MUST be preserved on the full path (or per-row Option A+ path) with zero silent drops.
# The uniform q4 fast path accepts ONLY uniform {temperature, top_p, top_k, min_p}.
OPENAI_SAMPLING_FEATURES: tuple[str, ...] = (
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "min_tokens",
    "stop",
    "json_schema",
    "xtc_probability",
    "logits_processors",
)


def _extract_uniform_q4_sig(row: Mapping[str, Any]) -> tuple[float, float, int, float, int]:
    """Return canonical `(temp, top_p, top_k, min_p, min_tokens_to_keep)` for a request dict."""
    temp = float(row.get("temperature", 0.0) or 0.0)
    if temp <= 0.0:
        return (0.0, 1.0, 0, 0.0, 1)
    top_p_raw = row.get("top_p", 1.0)
    top_p = float(top_p_raw) if top_p_raw is not None else 1.0
    if not (0.0 < top_p < 1.0):
        top_p = 1.0
    top_k_raw = row.get("top_k", 0)
    top_k = max(0, int(top_k_raw)) if top_k_raw is not None else 0
    min_p_raw = row.get("min_p", 0.0)
    min_p = float(min_p_raw) if min_p_raw is not None else 0.0
    if not (0.0 < min_p <= 1.0):
        min_p = 0.0
    min_keep_raw = row.get("min_tokens_to_keep", 1)
    min_keep = max(1, int(min_keep_raw)) if min_keep_raw is not None else 1
    return (round(temp, 6), round(top_p, 6), top_k, round(min_p, 6), min_keep)


def _row_active_openai_features(row: Mapping[str, Any]) -> list[str]:
    """Return active OpenAI / oMLX features in `row` that disqualify the uniform q4 fast path."""
    active: list[str] = []
    if row.get("logprobs") or row.get("return_logprobs"):
        active.append("logprobs")
    top_lp = row.get("top_logprobs")
    if top_lp is not None and int(top_lp) > 0:
        active.append("top_logprobs")
    if row.get("logit_bias"):
        active.append("logit_bias")
    if float(row.get("frequency_penalty", 0.0) or 0.0) != 0.0:
        active.append("frequency_penalty")
    if float(row.get("presence_penalty", 0.0) or 0.0) != 0.0:
        active.append("presence_penalty")
    rep = row.get("repetition_penalty")
    if rep is not None and float(rep) != 1.0:
        active.append("repetition_penalty")
    if int(row.get("min_tokens", 0) or 0) > 0:
        active.append("min_tokens")
    if row.get("stop"):
        active.append("stop")
    if row.get("json_schema") or row.get("grammar") or row.get("response_format"):
        active.append("json_schema")
    if float(row.get("xtc_probability", 0.0) or 0.0) > 0.0:
        active.append("xtc_probability")
    if row.get("logits_processors"):
        active.append("logits_processors")
    return active


def classify_q4_sampling_route(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Route a batch strictly to `q4_fast_path` (uniform `{T, top_p, top_k, min_p}`)
    or `full_path` (preserving ALL 11 OpenAI/oMLX sampling features with zero drops).
    """
    if not rows:
        return {"route": "q4_fast_path", "reasons": [], "uniform_sig": None}
    reasons: list[str] = []
    sigs: set[tuple[float, float, int, float, int]] = set()
    for row in rows:
        for feat in _row_active_openai_features(row):
            if feat not in reasons:
                reasons.append(feat)
        sigs.add(_extract_uniform_q4_sig(row))
    if len(sigs) > 1:
        reasons.append("heterogeneous_sampler_params")
    if reasons:
        return {"route": "full_path", "reasons": reasons, "uniform_sig": None}
    return {"route": "q4_fast_path", "reasons": [], "uniform_sig": next(iter(sigs))}
