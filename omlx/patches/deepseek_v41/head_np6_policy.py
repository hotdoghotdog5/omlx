# SPDX-License-Identifier: MIT
"""Pure-Python (zero-MLX, zero-numpy) NP-6 unified lm_head policy helpers.

Safe to import and test under `--noconftest` on any bare-metal CI runner.
Defaults `set12_head_option` to `0` (exact SplitZip-12b) pending W0-D4-4 40L KLD / mean_tau
sign-off, while keeping Options C (g128), B (g64), D (Dual g32+g128), and A (g32 M<=64)
fully wired via `OMLX_V41_SET12_HEAD_OPTION` or explicit argument.
"""

from __future__ import annotations

import math
import os
from typing import Any

# NP-6 4-option Set 12 head configuration constants (W0-D4-4 priority: C -> B -> D -> A)
SET12_HEAD_EXACT_SZ12_ONLY = 0
SET12_HEAD_OPTION_C_UNIFIED_G128 = 1
SET12_HEAD_OPTION_B_UNIFIED_G64 = 2
SET12_HEAD_OPTION_D_DUAL_G32_G128 = 3
SET12_HEAD_OPTION_A_G32_MLE64 = 4

_SET12_OPTION_NAME_MAP: dict[str, int] = {
    "0": SET12_HEAD_EXACT_SZ12_ONLY,
    "off": SET12_HEAD_EXACT_SZ12_ONLY,
    "sz12": SET12_HEAD_EXACT_SZ12_ONLY,
    "exact": SET12_HEAD_EXACT_SZ12_ONLY,
    "1": SET12_HEAD_OPTION_C_UNIFIED_G128,
    "c": SET12_HEAD_OPTION_C_UNIFIED_G128,
    "g128": SET12_HEAD_OPTION_C_UNIFIED_G128,
    "option_c": SET12_HEAD_OPTION_C_UNIFIED_G128,
    "unified_g128": SET12_HEAD_OPTION_C_UNIFIED_G128,
    "2": SET12_HEAD_OPTION_B_UNIFIED_G64,
    "b": SET12_HEAD_OPTION_B_UNIFIED_G64,
    "g64": SET12_HEAD_OPTION_B_UNIFIED_G64,
    "option_b": SET12_HEAD_OPTION_B_UNIFIED_G64,
    "unified_g64": SET12_HEAD_OPTION_B_UNIFIED_G64,
    "3": SET12_HEAD_OPTION_D_DUAL_G32_G128,
    "d": SET12_HEAD_OPTION_D_DUAL_G32_G128,
    "dual": SET12_HEAD_OPTION_D_DUAL_G32_G128,
    "option_d": SET12_HEAD_OPTION_D_DUAL_G32_G128,
    "dual_g32_g128": SET12_HEAD_OPTION_D_DUAL_G32_G128,
    "4": SET12_HEAD_OPTION_A_G32_MLE64,
    "a": SET12_HEAD_OPTION_A_G32_MLE64,
    "g32": SET12_HEAD_OPTION_A_G32_MLE64,
    "option_a": SET12_HEAD_OPTION_A_G32_MLE64,
    "g32_mle64": SET12_HEAD_OPTION_A_G32_MLE64,
}


def shortlist_head_k() -> int:
    return 32


def resolve_set12_head_option(raw: int | str | None = None) -> int:
    """Resolve NP-6 Set 12 head selection (safe default `0` = exact SZ12 pending W0-D4-4)."""
    if raw is None:
        raw = os.environ.get("OMLX_V41_SET12_HEAD_OPTION", "0")
    if isinstance(raw, bool):
        raise ValueError(f"Unsupported Set 12 head option boolean: {raw!r}")
    if isinstance(raw, int):
        if raw in (0, 1, 2, 3, 4):
            return raw
        raise ValueError(f"Unsupported Set 12 head option integer: {raw}")
    key = str(raw).strip().lower()
    if key in _SET12_OPTION_NAME_MAP:
        return _SET12_OPTION_NAME_MAP[key]
    raise ValueError(f"Unsupported Set 12 head option string: {raw!r}")


def set12_t0_group_size_for_option(option: int) -> int:
    """Return int4b shortlist group size for Set 12 option (0 for exact SZ12 only)."""
    if option in (SET12_HEAD_OPTION_C_UNIFIED_G128, SET12_HEAD_OPTION_D_DUAL_G32_G128):
        return 128
    if option == SET12_HEAD_OPTION_B_UNIFIED_G64:
        return 64
    if option == SET12_HEAD_OPTION_A_G32_MLE64:
        return 32
    return 0


def allow_t0_k32_shortlist(
    *,
    set12_option: int,
    batch_m: int,
    temperature: float = 0.0,
    top_p: float | None = 1.0,
    min_p: float = 0.0,
    top_k: int = 0,
    prompt_logprobs: Any = None,
    has_active_grammar: bool = False,
) -> bool:
    """NP-6 Hard Track A Quality Guard (mirrors C++ np6_allow_t0_k32_shortlist).

    Hard-routes ALL T>0, top_p!=1.0 (both top_p<1.0 incl. 0.0 and invalid top_p>1.0),
    min_p!=0, top_k>32, prompt_logprobs, active grammar masks, and non-finite/negative
    sampling values to exact SplitZip-12b (0.000 nats). `top_p=None` is treated as unset (1.0).
    Restricts g32 strictly to M<=64 (g32 mc2/mc3 pruned!).
    Note: Stage-1 int4b shortlist logits are approximate; `tau` (default 2.0) is calibrated
    to cover `2 * eps` empirical Stage-1 logit error under Track A Gate 2 Option A KLD.
    """
    gs = set12_t0_group_size_for_option(int(set12_option))
    if gs == 0 or batch_m <= 0 or batch_m > 256:
        return False
    temp = float(temperature)
    tp = 1.0 if top_p is None else float(top_p)
    mp = float(min_p)
    tk = int(top_k)
    if not math.isfinite(temp) or temp != 0.0:
        return False
    if not math.isfinite(tp) or tp != 1.0:
        return False
    if not math.isfinite(mp) or mp != 0.0:
        return False
    if tk < 0 or tk > 32:
        return False
    if prompt_logprobs is not None or bool(has_active_grammar):
        return False
    return not (gs == 32 and batch_m > 64)


def select_sz12_exact_regime(batch_m: int, *, fused_argmax_lse: bool = False) -> str:
    """Return canonical NP-6 exact SplitZip-12b execution regime for batch size M."""
    if batch_m <= 0:
        return "skip"
    if fused_argmax_lse:
        if batch_m <= 8:
            return f"gemv_b{batch_m}_argmax_lse_rpsg2"
        if batch_m <= 12:
            return f"gemv_b{batch_m}_argmax_lse_rpsg1"
        if batch_m <= 64:
            return "bm64_8sg_mt1_fused"
        if batch_m <= 128:
            return "bm128_8sg_1iter_fused"
        if batch_m <= 192:
            return "bm128_64_asym_8sg_fused"
        if batch_m <= 256:
            return "bm128_8sg_2iter_fused"
        return "dram_wx2_or_nax"
    if batch_m <= 16:
        return f"gemv_b{batch_m}"
    if batch_m <= 128:
        return "nax_inline"
    if batch_m <= 192:
        return "bm128_64_asym_8sg_dram"
    if batch_m <= 256:
        return "bm128_8sg_2iter_dram"
    if batch_m <= 320:
        return "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    return "nax_inline_multi_y"
