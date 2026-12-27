# SPDX-License-Identifier: Apache-2.0
"""DSpine block drafter for the batched Lightning MTP verify path.

The drafter replaces the embedded MTP head as the draft source inside
``omlx.patches.mlx_lm_mtp``: the shared verify forward, acceptance, cache
rollback and emission stay the same, and this module only turns captured
target hidden states into the next draft block for every row.

A DSpine checkpoint is a Tencent/DSpine draft export — a small causal
transformer over the target's concatenated layer taps whose layers pass a
*code* between them (``bridge.py``). It is not an mlx-vlm drafter and needs no
architecture registration: ``load_dspine_model`` reads the ``.safetensors``
directly and validates the fixed 71-tensor contract.

Attaching one to DeepSeek-V4.1 also has to reconcile the target's CED
(compressed-encoder-decoder) prefill with the tap list. At the midpoint
(``n_layers // 2``), CED compresses long prompt chunks down to the trailing
``window_size`` rows before running the decoder layers ``> midpoint``, and
replays only the decoder tail when decoding resumes. When the draft checkpoint
names any tap at or before the midpoint (in the encoder half), CED prefill is
turned off for that model with a warning; when every tap is past the midpoint
(decoder half only), CED replay supplies the window and CED is left alone.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ...model_settings import MAX_LIGHTNING_MTP_DRAFT_TOKENS
from .config import DraftConfig, load_draft_config
from .drafter import DSpineDrafter
from .model import load_dspine_model

logger = logging.getLogger(__name__)

# A target with architecture-native verify kernels (DeepSeek-V4.1's
# decode_fused) can hold this many rows in one request's verify forward.
_MAX_VERIFY_ROWS = 16

__all__ = [
    "DSpineDrafter",
    "attach_drafter",
    "context_bytes_per_row",
    "detach_drafter",
    "is_dspine_checkpoint",
    "load_dspine_drafter",
    "quantize_dspine_backbone",
    "resolve_dspine_block_size",
    "serial_tables_bytes",
]


def _read_config(path: str | Path) -> dict | None:
    root = Path(path).expanduser()
    if root.is_file():
        if root.name != "config.json":
            return None
        candidates = [root]
    else:
        candidates = [root / "config.json"]
    for candidate in candidates:
        if candidate.is_file():
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                return None
    return None


def is_dspine_checkpoint(path: str | Path | None) -> bool:
    """True when ``path`` is a Tencent/DSpine draft checkpoint.

    The marker is the ``selected_prefix_code_bridge`` block inside
    ``dflash_config`` (or an explicit ``DSpineDraftModel`` architecture). A
    DFlash checkpoint carries ``dflash_config`` too, so the test is the bridge,
    not the family: without a code bridge the checkpoint drafts by DFlash's
    rule and must stay on that path.
    """
    if not path:
        return False
    config = _read_config(path)
    if not isinstance(config, dict):
        return False
    for scope in (config, config.get("text_config") or {}):
        if not isinstance(scope, dict):
            continue
        dflash = scope.get("dflash_config")
        if isinstance(dflash, dict) and isinstance(
            dflash.get("selected_prefix_code_bridge"), dict
        ):
            return True
        if "DSpineDraftModel" in (scope.get("architectures") or ()):
            return True
    return False


def resolve_dspine_block_size(
    config: DraftConfig, requested: int | None, max_rows: int | None = None
) -> int:
    """Clamp the block (anchor + proposals) to what the target can verify.

    ``max_rows`` is the target's own verify-row ceiling. DeepSeek-V4.1 runs a
    one-request verify through ``decode_fused`` (``MAX_BATCH = 16`` rows), so a
    DSpine block of 16 is signed off there; a target without that facility
    keeps Lightning MTP's own ceiling.
    """
    trained = int(getattr(config, "trained_block_size", 0) or 0)
    block = int(requested or trained or 0)
    if block <= 1:
        raise ValueError("DSpine block size must cover the anchor and one proposal")
    limit = MAX_LIGHTNING_MTP_DRAFT_TOKENS + 1
    if max_rows:
        limit = min(int(max_rows), _MAX_VERIFY_ROWS)
    if trained:
        block = min(block, trained)
    return min(block, max(1, limit))


def context_bytes_per_row(config: dict, window: int | None = None) -> int:
    """Bytes one request's drafter context ring holds, from the draft config.

    A row keeps one BF16 K/V ring per draft layer over the sliding window, the
    ring's free-slot positions, and up to a window of raw target captures that
    no block has consumed yet. The serial tables are *not* included: they are
    one per loaded drafter (see ``serial_tables_bytes``).
    """
    config = config.get("text_config") or config
    hidden = int(config["hidden_size"])
    heads = int(config.get("num_attention_heads") or 1)
    head_dim = int(config.get("head_dim") or hidden // heads)
    kv_heads = int(config.get("num_key_value_heads") or heads)
    layers = int(config["num_hidden_layers"])
    block = int(config.get("block_size") or 16)
    dflash_config = config.get("dflash_config") or {}
    captures = len(
        dflash_config.get("target_layer_ids") or config.get("target_layer_ids") or ()
    )
    span = int(
        window
        or config.get("draft_window_size")
        or config.get("sliding_window")
        or 2048
    )
    capacity = max(1, span - 1 + block)
    # bf16 K and V, every layer, every ring slot, plus the int32 slot positions.
    ring = capacity * (2 * layers * 2 * kv_heads * head_dim + 4 * layers)
    # Captures queued while the row decodes without drafting.
    queued = span * captures * hidden * 2
    return ring + queued


def serial_tables_bytes(config: dict) -> int:
    """Bytes of the greedy refinement tables (``TG`` + ``TSV``) a drafter builds."""
    config = config.get("text_config") or config
    vocab = int(config["vocab_size"])
    bridge = (config.get("dflash_config") or {}).get(
        "selected_prefix_code_bridge"
    ) or {}
    rank = int(bridge.get("rank") or 512)
    # TG [V, R] + TSV [V, 2R], bf16.
    return 2 * vocab * 3 * rank


def resolve_dspine_verify_mode(mode: str | None) -> bool:
    """Whether ``dflash_verify_mode`` lets Lightning MTP adapt verified draft depth."""
    if mode in (None, "adaptive"):
        return True
    if mode in ("dflash", "off"):
        return False
    raise ValueError(f"unknown dflash_verify_mode {mode!r}")


def quantize_dspine_backbone(
    model: Any, *, bits: int = 8, group_size: int = 64, include_fc: bool = True
) -> int:
    """Quantize DSpine backbone Linear layers on load.

    When ``include_fc=False`` (``OMLX_DSPINE_LAYER_BITS``), quantizes ONLY
    ``layers.*`` nn.Linear while preserving ``fc``, ``selected_prefix_bridge``,
    norms, and refinement in BF16.
    """
    bits = int(bits)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported DSpine quant bits: {bits} (expected 4 or 8)")
    count = 0

    def _pred(name: str, module: Any) -> bool:
        nonlocal count
        ok = isinstance(module, nn.Linear) and (
            name.startswith("layers.") or (include_fc and name == "fc")
        )
        if ok:
            count += 1
        return ok

    nn.quantize(model, group_size=int(group_size), bits=bits, class_predicate=_pred)
    return count


def load_dspine_drafter(
    path: str,
    target_model: Any,
    *,
    block_size: int | None = None,
    window_size: int | None = None,
    verify_mode: str | None = None,
) -> DSpineDrafter:
    """Load a DSpine checkpoint and bind it to ``target_model``.

    ``target_model`` is the model whose language model owns the embeddings and
    lm_head the drafter borrows (mlx-lm ``embed_tokens``/``lm_head`` or
    DeepSeek-V4.1's ``language_model.embed``/``language_model.head``).
    """
    adaptive = resolve_dspine_verify_mode(verify_mode)
    model, config = load_dspine_model(path)
    qbits_raw = os.environ.get("OMLX_DSPINE_QUANT_BITS", "0").strip()
    try:
        qbits = int(qbits_raw) if qbits_raw else 0
    except ValueError:
        qbits = 0
    lbits_raw = os.environ.get("OMLX_DSPINE_LAYER_BITS", "0").strip()
    try:
        lbits = int(lbits_raw) if lbits_raw else 0
    except ValueError:
        lbits = 0
    if lbits in (4, 8):
        n_q = quantize_dspine_backbone(model, bits=lbits, group_size=64, include_fc=False)
        logger.info(
            "DSpine selective layers.*-only quantized on load: bits=%d group_size=64 layers=%d (fc/bridge/norms BF16)",
            lbits,
            n_q,
        )
    elif qbits in (4, 8):
        n_q = quantize_dspine_backbone(model, bits=qbits, group_size=64, include_fc=True)
        logger.info(
            "DSpine backbone quantized on load: bits=%d group_size=64 layers=%d",
            qbits,
            n_q,
        )
    language_model = getattr(target_model, "language_model", target_model)
    model.bind(target_model)
    mx.eval(model.parameters())
    max_rows = getattr(language_model, "_omlx_mtp_max_verify_rows", None)
    block = resolve_dspine_block_size(config, block_size, max_rows)
    drafter = DSpineDrafter(
        model,
        block_size=block,
        source_path=str(path),
        window_size=window_size,
        adaptive=adaptive,
    )
    logger.info(
        "DSpine drafter loaded: path=%s block=%d window=%d adaptive=%s "
        "target_layers=%s hidden=%d layers=%d head_topk=%d",
        path,
        block,
        drafter.window,
        drafter.adaptive,
        drafter.target_layer_ids,
        int(config.hidden_size),
        int(config.num_hidden_layers),
        int(config.head_topk),
    )
    return drafter


def _ced_prefill_split(language_model: Any, drafter: DSpineDrafter) -> str | None:
    """Disable CED prefill when any tap lies in the encoder half (``<= midpoint``).

    Returns the log message to emit, or None when nothing had to change.
    """
    config = getattr(language_model, "_config", None)
    if config is None or not getattr(config, "ced_prefill", False):
        return None
    n_layers = int(getattr(config, "n_layers", 0) or 0)
    midpoint = n_layers // 2
    if not n_layers or not drafter.target_layer_ids:
        return None
    low = min(drafter.target_layer_ids)
    if low > midpoint:
        # Every tap is in the decoder half (> midpoint), where CED replay
        # supplies the trailing window.
        return None
    try:
        disabled = dataclasses.replace(config, ced_prefill=False)
    except (TypeError, ValueError) as exc:
        return (
            "DSpine drafter taps encoder-half layer %d <= CED midpoint %d of %d, "
            "but CED prefill could not be disabled (%s); long prompts will fail "
            "or mismatch in deepseek_v41 CED prefill" % (low, midpoint, n_layers, exc)
        )
    language_model._config = disabled
    return (
        "DSpine drafter taps encoder-half layer %d <= CED midpoint %d of %d: "
        "CED prefill disabled for this model (CED compresses at the midpoint and "
        "only replays decoder-half layers > %d)" % (low, midpoint, n_layers, midpoint)
    )


def attach_drafter(language_model: Any, drafter: DSpineDrafter) -> None:
    """Expose the drafter to Lightning MTP through the language model markers."""
    message = _ced_prefill_split(language_model, drafter)
    if message is not None:
        logger.warning(message)
    language_model._omlx_drafter = drafter
    language_model._omlx_mtp_decode_enabled = True
    # Disable any embedded DSpark head on the same language model so prompt
    # priming and shared verify dispatch go exclusively to this DSpine drafter.
    # Preserve the original state across repeated attaches before detach.
    if getattr(language_model, "_omlx_dspine_prev_dspark", None) is None:
        language_model._omlx_dspine_prev_dspark = getattr(
            language_model, "_omlx_dspark_decode_enabled", None
        )
    if getattr(language_model, "_omlx_dspark_decode_enabled", False):
        language_model._omlx_dspark_decode_enabled = False
    language_model._omlx_mtp_multi_request = not getattr(
        language_model, "_omlx_drafter_single_row", False
    )
    language_model._omlx_mtp_batch_rollback = True
    language_model._omlx_mtp_chain = True
    language_model._omlx_mtp_depth = drafter.depth
    # Lightning MTP clamps a chain depth to MAX_LIGHTNING_MTP_DRAFT_TOKENS; a
    # block drafter that has already been sized against the target's verify
    # rows may go deeper than the embedded-head ceiling.
    language_model._omlx_mtp_max_chain_depth = drafter.depth
    language_model._omlx_mtp_head_clone = False
    # Independent-verify targets (DeepSeek-V4.1) verify concurrent requests via
    # mtp_verify_rows and keep exact decode/verify kernel parity per layer.
    if callable(getattr(language_model, "mtp_verify_rows", None)):
        language_model._omlx_mtp_independent_verify = True
        language_model._omlx_mtp_rowwise_unsupported = True
        for layer in getattr(language_model, "layers", ()):
            if layer is not None:
                try:
                    object.__setattr__(layer, "_omlx_verify_exact", True)
                    object.__setattr__(
                        layer,
                        "_omlx_fast_standard_decode",
                        os.environ.get("OMLX_DSPINE_FAST_STANDARD_DECODE", "1") != "0",
                    )
                except (AttributeError, TypeError):
                    pass


def detach_drafter(language_model: Any) -> DSpineDrafter | None:
    drafter = getattr(language_model, "_omlx_drafter", None)
    if drafter is None:
        return None
    drafter.clear()
    language_model._omlx_drafter = None
    language_model._omlx_mtp_decode_enabled = False
    prev_dspark = getattr(language_model, "_omlx_dspine_prev_dspark", None)
    if prev_dspark is not None:
        language_model._omlx_dspark_decode_enabled = prev_dspark
        language_model._omlx_dspine_prev_dspark = None
    # Drop the block drafter's chain ceiling so a later attach without one
    # falls back to the embedded-head maximum.
    language_model._omlx_mtp_max_chain_depth = 0
    for layer in getattr(language_model, "layers", ()):
        if layer is not None:
            try:
                object.__setattr__(layer, "_omlx_fast_standard_decode", False)
            except (AttributeError, TypeError):
                pass
    return drafter
