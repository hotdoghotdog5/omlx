# SPDX-License-Identifier: MIT
"""Lossless UP-5 grammar layer: xgrammar 0.2.9 fixes, GaaD, FP64 LSE, and bitmask dedup."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# Canonical M5 Ultra V4.1-1214 bitmask sizing (M <= 512, V = 129,280).
BITMASK_V41_VOCAB = 129_280
BITMASK_V41_WORDS = (BITMASK_V41_VOCAB + 31) // 32  # 4,040 int32 words
BITMASK_V41_BYTES_PER_NODE = BITMASK_V41_WORDS * 4  # 16,160 B/node
BITMASK_MAX_NODES = 512
BITMASK_V41_MAX_STEP_BYTES = BITMASK_MAX_NODES * BITMASK_V41_BYTES_PER_NODE  # 7.890625 MiB
BITMASK_UNCONSTRAINED_IDX = 0xFFFF

# Mirrors v41_metal41_abi.h:144 kP9ReadoutFlagEmptyMask = (1u << 2) without editing frozen ABI.
P9_READOUT_FLAG_EMPTY_MASK = 1 << 2


@dataclass
class GaadJumpResult:
    """Lossless GaaD jump-forward token extraction result."""

    raw_text: str
    tokens: list[int]
    dropped_trailing_boundary: bool
    utf8_truncated: bool
    re_tokenized_from_bpe: bool


@dataclass
class MaskedSamplingResult:
    """Exact projected-grammar distribution and sampling outcome."""

    probs_fp64: np.ndarray
    residual_fp64: np.ndarray
    lse_fp64: float
    used_masked_fallback: bool
    selected_token: int
    status_flags: int = 0


@dataclass
class DeduplicatedBitmaskPool:
    """Shared-state bitmask pool bounded strictly to <= 7.890625 MiB/step @ M=512."""

    unique_rows: np.ndarray
    node_to_pool_idx: np.ndarray
    bytes_used: int
    bytes_uncached: int
    unconstrained_nodes: int
    deduplicated_hits: int
    max_step_bytes: int = BITMASK_V41_MAX_STEP_BYTES

    @property
    def compression_ratio(self) -> float:
        if self.bytes_used == 0:
            return float("inf") if self.bytes_uncached > 0 else 1.0
        return self.bytes_uncached / float(self.bytes_used)


def apply_stop_token_mask_guarded(
    bitmask_row: np.ndarray,
    stop_token_ids: Sequence[int],
    *,
    vocab_size: int,
    is_completed: bool,
) -> tuple[np.ndarray, bool]:
    """Strip ``stop_token_ids`` when grammar is incomplete, guarding against all-zero masks (G4).

    Pads past ``vocab_size`` are excluded from the non-empty check so unused high bits
    set to 1 in ``np.full(..., -1)`` cannot mask an actual all-zero legal set.

    Returns ``(result_row, all_zero_guarded)``.
    """
    arr = np.asarray(bitmask_row, dtype=np.int32)
    out = arr.copy()
    if is_completed or not stop_token_ids:
        return out, False

    words = out.view(np.uint32).reshape(-1)
    n_words = words.shape[0]
    for raw_tid in stop_token_ids:
        tid = int(raw_tid)
        if 0 <= tid < vocab_size:
            w_idx = tid // 32
            if w_idx < n_words:
                words[w_idx] &= ~np.uint32(1 << (tid % 32))

    full_words = vocab_size // 32
    rem_bits = vocab_size % 32
    has_valid = False
    if full_words > 0 and bool(np.any(words[: min(full_words, n_words)] != 0)):
        has_valid = True
    elif rem_bits > 0 and full_words < n_words:
        tail_mask = np.uint32((1 << rem_bits) - 1)
        has_valid = bool((words[full_words] & tail_mask) != 0)

    if not has_valid:
        # Preserve original unstripped mask rather than emitting an all-zero row (-inf everywhere).
        return arr.copy(), True
    return out, False


def trim_spec_tokens_keep_first_rejected(
    draft_tokens: Sequence[int],
    accepted_count: int,
    *,
    bonus_token: int | None = None,
) -> tuple[list[int], int | None]:
    """Implement vLLM#62818: return strictly accepted tokens plus first rejected/bonus token.

    Guarantees downstream grammar acceptance NEVER feeds rejected tokens past the first
    mismatch into ``GrammarMatcher.accept_token()``.
    """
    n_draft = len(draft_tokens)
    acc = max(0, min(int(accepted_count), n_draft))
    accepted = [int(t) for t in draft_tokens[:acc]]
    if acc < n_draft:
        first_rejected: int | None = int(draft_tokens[acc])
    else:
        first_rejected = int(bonus_token) if bonus_token is not None else None
    return accepted, first_rejected


def _decode_complete_utf8_prefix(raw_bytes: bytes) -> tuple[str, bool]:
    """Decode longest complete UTF-8 prefix safely (guards xgrammar#1012 split multi-byte chars)."""
    if not raw_bytes:
        return "", False
    try:
        return raw_bytes.decode("utf-8"), False
    except UnicodeDecodeError as exc:
        safe_text = raw_bytes[: exc.start].decode("utf-8", errors="ignore")
        return safe_text, True


def extract_lossless_gaad_tokens(
    matcher: Any,
    encode_bpe_fn: Callable[[str], Sequence[int]],
    decode_tokens_fn: Callable[[Sequence[int]], str | bytes] | None = None,
    *,
    drop_trailing_boundary: bool = True,
) -> GaadJumpResult:
    """Extract lossless GaaD jump-forward tokens re-tokenized via target HF BPE (vLLM#74201).

    Replaces non-canonical shortest-token packing (xgrammar#776) by re-tokenizing through
    the target HF BPE encoder, dropping the potentially unstable trailing merge boundary,
    and guarding split UTF-8 sequences (xgrammar#1012).
    """
    utf8_truncated = False
    raw_text = ""
    try:
        jf_str = matcher.find_jump_forward_string()
        if isinstance(jf_str, bytes):
            raw_text, utf8_truncated = _decode_complete_utf8_prefix(jf_str)
        else:
            raw_text = str(jf_str or "")
    except UnicodeDecodeError:
        utf8_truncated = True
        raw_text = ""

    if not raw_text and decode_tokens_fn is not None and hasattr(matcher, "find_jump_forward_tokens"):
        raw_toks = list(matcher.find_jump_forward_tokens())
        if raw_toks:
            try:
                decoded = decode_tokens_fn(raw_toks)
                if isinstance(decoded, bytes):
                    raw_text, utf8_truncated = _decode_complete_utf8_prefix(decoded)
                else:
                    # Reject replacement chars emitted for split UTF-8 prefixes (#1012).
                    if "\ufffd" in decoded:
                        cut = decoded.index("\ufffd")
                        raw_text = decoded[:cut]
                        utf8_truncated = True
                    else:
                        raw_text = decoded
            except UnicodeDecodeError:
                utf8_truncated = True
                raw_text = ""

    if not raw_text:
        return GaadJumpResult(
            raw_text="",
            tokens=[],
            dropped_trailing_boundary=False,
            utf8_truncated=utf8_truncated,
            re_tokenized_from_bpe=False,
        )

    # Confirm valid UTF-8 encoding (catches lone surrogates from faulty decoders).
    try:
        raw_text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raw_text, _ = _decode_complete_utf8_prefix(
            raw_text.encode("utf-8", errors="ignore")
        )
        utf8_truncated = True
        if not raw_text:
            return GaadJumpResult(
                raw_text="",
                tokens=[],
                dropped_trailing_boundary=False,
                utf8_truncated=True,
                re_tokenized_from_bpe=False,
            )

    bpe_tokens = [int(t) for t in encode_bpe_fn(raw_text)]
    dropped = False
    if drop_trailing_boundary and len(bpe_tokens) > 0:
        bpe_tokens = bpe_tokens[:-1]
        dropped = True

    return GaadJumpResult(
        raw_text=raw_text,
        tokens=bpe_tokens,
        dropped_trailing_boundary=dropped,
        utf8_truncated=utf8_truncated,
        re_tokenized_from_bpe=True,
    )


def _apply_filters_after_mask_fp64(
    masked_logits_f64: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    min_tokens_to_keep: int,
) -> np.ndarray:
    """Apply temperature, top_k, top_p, and min_p strictly AFTER grammar bitmasking."""
    logits = masked_logits_f64.copy()
    finite_idx = np.flatnonzero(np.isfinite(logits))
    if finite_idx.size == 0:
        return logits

    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature == 0.0:
        # Exact greedy one-hot projection strictly AFTER grammar bitmasking.
        best = int(finite_idx[int(np.argmax(logits[finite_idx]))])
        out = np.full_like(logits, -np.inf)
        out[best] = 0.0
        return out
    if temperature != 1.0:
        logits[finite_idx] = logits[finite_idx] / float(temperature)

    min_keep = max(1, int(min_tokens_to_keep))
    if top_k > 0 and finite_idx.size > max(top_k, min_keep):
        k_eff = max(int(top_k), min_keep)
        order = finite_idx[np.argsort(logits[finite_idx])[::-1]]
        drop = order[k_eff:]
        logits[drop] = -np.inf
        finite_idx = order[:k_eff]

    if min_p > 0.0 and finite_idx.size > min_keep:
        order = finite_idx[np.argsort(logits[finite_idx])[::-1]]
        max_l = logits[order[0]]
        probs_rel = np.exp(logits[order] - max_l)
        keep_mask = probs_rel >= float(min_p)
        keep_mask[:min_keep] = True
        drop = order[~keep_mask]
        if drop.size > 0:
            logits[drop] = -np.inf
            finite_idx = order[keep_mask]

    if 0.0 < top_p < 1.0 and finite_idx.size > min_keep:
        order = finite_idx[np.argsort(logits[finite_idx])[::-1]]
        max_l = logits[order[0]]
        exps = np.exp(logits[order] - max_l)
        probs_ord = exps / np.sum(exps)
        cum = np.cumsum(probs_ord)
        # Keep the smallest prefix whose cumulative mass >= top_p (and >= min_keep tokens).
        keep_mask = np.zeros(order.shape[0], dtype=bool)
        cut_hits = np.flatnonzero(cum >= float(top_p))
        cut_end = (int(cut_hits[0]) + 1) if cut_hits.size > 0 else order.shape[0]
        keep_end = max(min_keep, cut_end)
        keep_mask[:keep_end] = True
        drop = order[~keep_mask]
        if drop.size > 0:
            logits[drop] = -np.inf

    return logits


def compute_exact_lse_and_probs_fp64(
    logits: np.ndarray,
    legal_mask: np.ndarray | None = None,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
) -> tuple[float, np.ndarray]:
    """Compute FP64 LSE and normalized probabilities with grammar mask BEFORE filters.

    Closes vLLM#61383 (FP32 LSE rounding to max dropping tail mass) and prevents
    top_p/top_k/min_p distortion before grammar projection.
    """
    raw = np.asarray(logits, dtype=np.float64).reshape(-1)
    masked = raw.copy()
    if legal_mask is not None:
        m = np.asarray(legal_mask)
        if m.ndim == 2:
            m = m[0]
        if m.dtype == np.bool_:
            if m.shape[0] != masked.shape[0]:
                raise ValueError(f"mask len {m.shape[0]} != vocab len {masked.shape[0]}")
            masked[~m] = -np.inf
        elif m.dtype in (np.int32, np.uint32):
            words = m.view(np.uint32)
            idx = np.arange(masked.shape[0], dtype=np.int64)
            allowed = ((words[idx // 32] >> (idx % 32)) & 1).astype(bool)
            masked[~allowed] = -np.inf
        else:
            masked[m == 0] = -np.inf

    masked[~np.isfinite(masked)] = -np.inf
    masked = _apply_filters_after_mask_fp64(
        masked,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        min_tokens_to_keep=min_tokens_to_keep,
    )
    finite_idx = np.flatnonzero(np.isfinite(masked))
    if finite_idx.size == 0:
        return -np.inf, np.zeros_like(masked)

    mx = float(np.max(masked[finite_idx]))
    shifted = masked[finite_idx] - mx
    exps = np.exp(shifted)
    sum_exp = float(np.sum(exps))
    lse = mx + float(np.log(sum_exp))
    probs = np.zeros_like(masked)
    probs[finite_idx] = np.exp(masked[finite_idx] - lse)
    # Re-normalize defensively in FP64 (sum == 1.0 within ~1e-15).
    total = float(np.sum(probs))
    if total > 0.0:
        probs /= total
    return lse, probs


def sample_projected_grammar_exact(
    target_logits: np.ndarray,
    draft_logits: np.ndarray | None,
    legal_mask: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    u01: float = 0.5,
) -> MaskedSamplingResult:
    """Compute exact projected-grammar residual sampling with eager masked target fallback.

    Closes vLLM#61383 (BOS-0 underflow) AND degenerate ``p == q`` zero-residual cases:
    never emits unmasked token 0; returns ``selected_token = -1`` with
    ``P9_READOUT_FLAG_EMPTY_MASK`` iff the legal mask itself is empty.
    """
    lse_p, p = compute_exact_lse_and_probs_fp64(
        target_logits,
        legal_mask,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        min_tokens_to_keep=min_tokens_to_keep,
    )
    if not np.isfinite(lse_p) or float(np.sum(p)) <= 0.0:
        return MaskedSamplingResult(
            probs_fp64=p,
            residual_fp64=np.zeros_like(p),
            lse_fp64=-np.inf,
            used_masked_fallback=True,
            selected_token=-1,
            status_flags=P9_READOUT_FLAG_EMPTY_MASK,
        )

    if draft_logits is None:
        residual = p.copy()
    else:
        _, q = compute_exact_lse_and_probs_fp64(
            draft_logits,
            legal_mask,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            min_tokens_to_keep=min_tokens_to_keep,
        )
        residual = np.maximum(p - q, 0.0)

    res_sum = float(np.sum(residual))
    used_fallback = False
    if res_sum <= 0.0 or not np.isfinite(res_sum):
        # Eager masked target argmax fallback (NEVER unmasked BOS token 0!).
        used_fallback = True
        legal_idx = np.flatnonzero(p > 0.0)
        selected = int(legal_idx[int(np.argmax(p[legal_idx]))]) if legal_idx.size > 0 else -1
        norm_res = np.zeros_like(p)
        if selected >= 0:
            norm_res[selected] = 1.0
        return MaskedSamplingResult(
            probs_fp64=p,
            residual_fp64=norm_res,
            lse_fp64=lse_p,
            used_masked_fallback=used_fallback,
            selected_token=selected,
            status_flags=P9_READOUT_FLAG_EMPTY_MASK if selected < 0 else 0,
        )

    norm_res = residual / res_sum
    u_clamped = min(max(float(u01), 0.0), 1.0 - 1e-16)
    cdf = np.cumsum(norm_res)
    pos_idx = np.flatnonzero(norm_res > 0.0)
    idx = int(np.searchsorted(cdf, u_clamped, side="right"))
    if idx >= norm_res.shape[0] or norm_res[idx] <= 0.0:
        idx = int(pos_idx[-1])
    return MaskedSamplingResult(
        probs_fp64=p,
        residual_fp64=norm_res,
        lse_fp64=lse_p,
        used_masked_fallback=False,
        selected_token=idx,
        status_flags=0,
    )


def structural_tag_has_max_tokens(tag_obj: Any) -> bool:
    """Recursively detect any XGrammar ``max_tokens`` budget field inside a structural tag."""
    if isinstance(tag_obj, dict):
        if tag_obj.get("max_tokens") is not None:
            return True
        return any(structural_tag_has_max_tokens(v) for v in tag_obj.values())
    if isinstance(tag_obj, (list, tuple)):
        return any(structural_tag_has_max_tokens(v) for v in tag_obj)
    if isinstance(tag_obj, str):
        stripped = tag_obj.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return structural_tag_has_max_tokens(json.loads(stripped))
            except (ValueError, TypeError):
                return False
    return False


def mark_grammar_max_tokens(compiled_grammar: Any, *, enabled: bool) -> Any:
    """Tag a compiled XGrammar object with ``_omlx_has_max_tokens`` for #1169 gating."""
    with contextlib.suppress(AttributeError):
        compiled_grammar._omlx_has_max_tokens = bool(enabled)
    return compiled_grammar


def validate_max_tokens_tree_guard(
    *,
    has_max_tokens: bool,
    xgrammar_version: str = "0.2.9",
    operation: str = "traverse_draft_tree",
) -> None:
    """Hard-ban XGrammar ``max_tokens`` regions on rollback()/traverse_draft_tree in 0.2.9 (#1169)."""
    if has_max_tokens and xgrammar_version.startswith("0.2."):
        raise ValueError(
            f"xgrammar {xgrammar_version} bug #1169: max_tokens regions are banned during "
            f"{operation}; fall back to linear verification or enforce budget on host"
        )


def rewrite_structural_tag_json_schemas_to_ebnf(
    tag_dict: dict[str, Any],
    *,
    any_whitespace: bool = False,
    separators: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Rewrite tool-call ``json_schema`` nodes inside a structural tag to EBNF ``GrammarFormat``.

    Fixes ``vllm#68990`` live on ``xgrammar 0.2.9``, whose Pydantic ``JSONSchemaFormat``
    drops ``any_whitespace=False`` and kills boilerplate jump-forward.
    """
    from ..._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr
    from xgrammar.structural_tag import GrammarFormat

    def _convert(node: Any) -> Any:
        if isinstance(node, list):
            return [_convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        if node.get("type") == "json_schema" and "json_schema" in node:
            schema = node["json_schema"]
            schema_json = schema if isinstance(schema, str) else json.dumps(schema)
            kwargs: dict[str, Any] = {"any_whitespace": bool(any_whitespace)}
            if separators is not None:
                kwargs["separators"] = separators
            ebnf = str(xgr.Grammar.from_json_schema(schema_json, **kwargs))
            # Construct live xgrammar 0.2.9 GrammarFormat(syntax="ebnf") explicitly!
            gf = GrammarFormat(type="grammar", grammar=ebnf, syntax="ebnf")
            return gf.model_dump()
        return {k: _convert(v) for k, v in node.items()}

    return _convert(copy.deepcopy(tag_dict))


def compile_structural_tag_ebnf(
    compiler: Any,
    tag_dict: dict[str, Any],
    *,
    any_whitespace: bool = False,
    separators: tuple[str, str] | None = None,
) -> Any:
    """Compile a structural tag with ``json_schema`` subgrammars lowered to EBNF ``GrammarFormat``.

    Restores full JSON boilerplate jump-forward on ``xgrammar 0.2.9`` (``vllm#68990``)
    and stamps ``_omlx_has_max_tokens`` so ``#1169`` tree/rollback guards fire automatically.
    """
    rewritten = rewrite_structural_tag_json_schemas_to_ebnf(
        tag_dict, any_whitespace=any_whitespace, separators=separators
    )
    has_mt = structural_tag_has_max_tokens(rewritten)
    payload = json.dumps(rewritten) if isinstance(rewritten, dict) else rewritten
    compiled = compiler.compile_structural_tag(payload)
    return mark_grammar_max_tokens(compiled, enabled=has_mt)


def deduplicate_bitmask_rows(
    rows: np.ndarray,
    *,
    need_apply: Sequence[bool] | None = None,
    max_step_bytes: int = BITMASK_V41_MAX_STEP_BYTES,
) -> DeduplicatedBitmaskPool:
    """Deduplicate identical bitmask rows via BLAKE2b-64 content hash and unconstrained sentinel.

    Because ``xgrammar 0.2.9`` exposes no parser-state equality or hash, deduplication
    combines ``need_apply == False -> 0xFFFF`` skipping with content hashing on the
    remaining rows, enforcing ``bytes_used <= max_step_bytes`` (``7.890625 MiB/step``).
    """
    arr = np.asarray(rows, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D bitmask array (M, W), got shape {arr.shape}")
    m_rows, width = arr.shape
    row_bytes = width * 4
    bytes_uncached = m_rows * row_bytes

    if m_rows > BITMASK_MAX_NODES:
        raise ValueError(f"row count {m_rows} exceeds BITMASK_MAX_NODES={BITMASK_MAX_NODES}")
    if need_apply is not None and len(need_apply) != m_rows:
        raise ValueError(f"need_apply len {len(need_apply)} != row count {m_rows}")

    pool_map: dict[bytes, int] = {}
    unique_list: list[np.ndarray] = []
    node_idx = np.full(m_rows, BITMASK_UNCONSTRAINED_IDX, dtype=np.uint16)
    unconstrained = 0
    hits = 0

    for i in range(m_rows):
        if need_apply is not None and not need_apply[i]:
            node_idx[i] = BITMASK_UNCONSTRAINED_IDX
            unconstrained += 1
            continue
        row = np.ascontiguousarray(arr[i])
        digest = hashlib.blake2b(row.tobytes(), digest_size=8).digest()
        existing = pool_map.get(digest)
        if existing is not None and np.array_equal(unique_list[existing], row):
            # Verify exact byte equality after 64-bit hash match (zero collision risk).
            node_idx[i] = existing
            hits += 1
            continue
        new_idx = len(unique_list)
        if new_idx >= BITMASK_UNCONSTRAINED_IDX:
            raise ValueError("bitmask pool exceeded uint16 index capacity")
        pool_map[digest] = new_idx
        unique_list.append(row)
        node_idx[i] = new_idx

    if unique_list:
        unique_arr = np.stack(unique_list, axis=0)
    else:
        unique_arr = np.empty((0, width), dtype=np.int32)
    bytes_used = int(unique_arr.nbytes)
    if bytes_used > max_step_bytes:
        raise ValueError(
            f"deduplicated bitmask pool {bytes_used} B exceeds cap {max_step_bytes} B"
        )
    return DeduplicatedBitmaskPool(
        unique_rows=unique_arr,
        node_to_pool_idx=node_idx,
        bytes_used=bytes_used,
        bytes_uncached=bytes_uncached,
        unconstrained_nodes=unconstrained,
        deduplicated_hits=hits,
        max_step_bytes=max_step_bytes,
    )
