# SPDX-License-Identifier: Apache-2.0
"""Grammar-constrained decoding via xgrammar.

Provides a logits processor that enforces grammar constraints by masking
invalid tokens at sampling time.  Follows the same ``__call__(tokens, logits)``
interface used by :class:`ThinkingBudgetProcessor`.

Phase-awareness (thinking vs. output) is handled by the *grammar itself*
via xgrammar's structural tag API, not by this processor.  For thinking
models the grammar is compiled as a ``sequence`` of
``[tag(<think>, any_text, </think>), constrained_schema]`` so that the
bitmask is permissive during reasoning and constrained during output.
This keeps the processor simple and enables uniform batched bitmask
computation (parallel model forward || bitmask fill).

The processor supports two usage modes:

1. **Per-request** (original): call ``processor(tokens, logits)`` directly.
   Handles accept + bitmask fill + mask application in one call.

2. **Batched**: call ``processor.advance(tokens)`` to accept the previous
   token, then use ``BatchGrammarMatcher.batch_fill_next_token_bitmask``
   with the exposed ``matcher`` property to fill bitmasks in parallel
   across the batch, and apply the combined bitmask externally.
"""

import logging
from collections.abc import Sequence
from typing import Optional

import mlx.core as mx
import numpy as np

from ..speculative.up5.lossless_grammar import (
    BITMASK_V41_MAX_STEP_BYTES,
    DeduplicatedBitmaskPool,
    apply_stop_token_mask_guarded,
    deduplicate_bitmask_rows,
    trim_spec_tokens_keep_first_rejected,
    validate_max_tokens_tree_guard,
)

logger = logging.getLogger(__name__)

# xgrammar keeps each compiled grammar for the compiler lifetime. Bound its LRU
# so distinct schemas cannot grow the process footprint without limit.
GRAMMAR_CACHE_LIMIT_BYTES = 1024**3


def build_stop_clear_pairs(
    stop_token_ids,
    *,
    bitmask_width: Optional[int] = None,
) -> tuple[tuple[int, int], ...]:
    """Precompute scalar `(word_idx, clear_mask_u32)` pairs for fast stop-token clearing."""
    pairs: list[tuple[int, int]] = []
    for token_id in stop_token_ids:
        tid = int(token_id)
        if tid < 0:
            continue
        word_idx = tid >> 5
        if bitmask_width is not None and word_idx >= int(bitmask_width):
            continue
        pairs.append((word_idx, ~(1 << (tid & 31)) & 0xFFFFFFFF))
    return tuple(pairs)


def scalar_clear_stops(
    bitmask_u32: np.ndarray,
    row_idx: int,
    stop_clear_pairs: tuple[tuple[int, int], ...],
) -> None:
    """Clear stop-token bits for row `row_idx` using scalar uint32 ops (~6.2 us @ B=32)."""
    for word_idx, clear_mask in stop_clear_pairs:
        bitmask_u32[row_idx, word_idx] &= clear_mask


def truncate_invalid_draft_prefix(matcher, draft_tokens) -> int:
    """Return valid draft prefix length under `matcher` (exact w.r.t. mu^proj).

    Unmasked GPU drafts are verified strictly before `p9_filter_logits_row`;
    truncating at the first token rejected by `matcher` preserves exact
    grammar-constrained marginals without speculative GPU draft masking.
    """
    accepted = 0
    for tid in draft_tokens:
        if matcher.is_terminated():
            break
        if not matcher.accept_token(int(tid)):
            break
        accepted += 1
    if accepted:
        matcher.rollback(accepted)
    return accepted


class BatchGrammarBitmaskFiller:
    """`BatchGrammarMatcher(max_threads=1)` bitmask filler with `[3]`-ring host buffers.

    Implements UP4-P9 (RT2-D5-07):
      - `max_threads=1` (`~19.0 us`, avoiding `4T`'s `8.8 ms` spike).
      - No redundant `buf.fill(-1)` before `batch_fill_next_token_bitmask`.
      - Scalar `clear_stops` (`~6.2 us`, avoiding NumPy fancy-index overhead).
      - Pre-allocated `[3]`-ring `(3, max_batch, bitmask_width)` `int32` host buffer
        ready for Phase 3 `UP4-P9b` `exec.mm` bind.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        max_batch: int = 32,
        ring_depth: int = 3,
        stop_token_ids=(),
    ) -> None:
        from .._torch_stub import install as _install_torch_stub

        _install_torch_stub()
        import xgrammar as xgr

        self._vocab_size = int(vocab_size)
        self._max_batch = max(1, int(max_batch))
        self._ring_depth = max(1, int(ring_depth))
        self._bitmask_width = (self._vocab_size + 31) // 32
        self._max_threads = 1
        self._batch_matcher = xgr.BatchGrammarMatcher(max_threads=1)
        self._bitmask_ring = np.full(
            (self._ring_depth, self._max_batch, self._bitmask_width),
            -1,
            dtype=np.int32,
        )
        self._bitmask_ring_u32 = self._bitmask_ring.view(np.uint32)
        self._stop_clear_pairs = build_stop_clear_pairs(
            stop_token_ids, bitmask_width=self._bitmask_width
        )
        self._ring_idx = 0

    @property
    def max_threads(self) -> int:
        return self._max_threads

    @property
    def bitmask_width(self) -> int:
        return self._bitmask_width

    @property
    def ring_depth(self) -> int:
        return self._ring_depth

    def ring_slot(self, slot_idx: int) -> np.ndarray:
        return self._bitmask_ring[int(slot_idx) % self._ring_depth]

    def fill(
        self,
        matchers,
        *,
        ring_slot: Optional[int] = None,
        stop_clear_pairs: Optional[tuple[tuple[int, int], ...]] = None,
    ) -> np.ndarray:
        """Fill bitmasks for `matchers` with `max_threads=1`, no `buf.fill(-1)`, scalar `clear_stops`."""
        b = len(matchers)
        if b == 0:
            return self._bitmask_ring[0, :0]
        if b > self._max_batch:
            raise ValueError(f"Batch size {b} exceeds max_batch {self._max_batch}")
        idx = (self._ring_idx % self._ring_depth) if ring_slot is None else (int(ring_slot) % self._ring_depth)
        self._ring_idx = (idx + 1) % self._ring_depth
        view_i32 = self._bitmask_ring[idx, :b]
        view_u32 = self._bitmask_ring_u32[idx, :b]

        self._batch_matcher.batch_fill_next_token_bitmask(matchers, view_i32)

        # xgrammar >= 0.2.9: stop tokens can match as text; clear them when incomplete.
        pairs = self._stop_clear_pairs if stop_clear_pairs is None else stop_clear_pairs
        if pairs:
            for i, matcher in enumerate(matchers):
                if not matcher.is_completed():
                    scalar_clear_stops(view_u32, i, pairs)
        else:
            for i, matcher in enumerate(matchers):
                if not matcher.is_completed():
                    m_pairs = build_stop_clear_pairs(
                        matcher.stop_token_ids, bitmask_width=self._bitmask_width
                    )
                    if m_pairs:
                        scalar_clear_stops(view_u32, i, m_pairs)
        return view_i32


def create_tokenizer_info(tokenizer, model, *, stop_token_ids):
    """Build an xgrammar `TokenizerInfo` eagerly (off the asyncio event loop)."""
    from .._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    from ..utils.tokenizer import resolve_vocab_size, unwrap_tokenizer

    hf_tokenizer = unwrap_tokenizer(tokenizer)
    vocab_size = resolve_vocab_size(model)
    kwargs = {"stop_token_ids": sorted(stop_token_ids)}
    if vocab_size is not None:
        kwargs["vocab_size"] = vocab_size
    return xgr.TokenizerInfo.from_huggingface(hf_tokenizer, **kwargs)


def create_grammar_compiler(
    tokenizer,
    model,
    *,
    stop_token_ids,
    cache_limit_bytes=GRAMMAR_CACHE_LIMIT_BYTES,
    tokenizer_info=None,
):
    """Create an xgrammar GrammarCompiler for the given tokenizer and model.

    Accepts an optional pre-built ``tokenizer_info`` (eager init path eliminating
    the 156.7 ms lazy event-loop freeze on the first structured-output request).
    """
    from .._torch_stub import install as _install_torch_stub
    _install_torch_stub()
    import xgrammar as xgr

    if tokenizer_info is None:
        tokenizer_info = create_tokenizer_info(tokenizer, model, stop_token_ids=stop_token_ids)
    return xgr.GrammarCompiler(tokenizer_info, cache_limit_bytes=cache_limit_bytes)


def mark_grammar_thinking_phase(
    compiled_grammar, *, enabled: bool, optional: bool = False
):
    """Record whether oMLX compiled a separate reasoning phase.

    Metadata travels with the Python CompiledGrammar wrapper through every
    engine path. Bare or externally compiled grammars are conservative by
    default: their accepted tokens need not include a forced thinking close.
    An optional phase is opened by the model, not by the prompt, so a thinking
    budget must wait for the opener before it counts.
    """
    from .._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    if isinstance(compiled_grammar, xgr.CompiledGrammar):
        compiled_grammar._omlx_has_thinking_phase = enabled
        compiled_grammar._omlx_thinking_phase_optional = optional
    return compiled_grammar


class GrammarConstraintProcessor:
    """Logits processor that enforces grammar constraints via xgrammar bitmask.

    The matcher follows the token history each call receives (see :meth:`sync`).

    Args:
        compiled_grammar: An ``xgrammar.CompiledGrammar`` instance.  For
            thinking models this should already encode the thinking phase
            (compiled from a structural tag).
        vocab_size: Model vocabulary size (from model config, not tokenizer).
    """

    def __init__(self, compiled_grammar, vocab_size: int):
        from .._torch_stub import install as _install_torch_stub
        _install_torch_stub()
        import xgrammar as xgr
        from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx

        self._matcher = xgr.GrammarMatcher(compiled_grammar)
        self._vocab_size = vocab_size
        self._apply_mask = apply_token_bitmask_mlx

        bitmask_width = (vocab_size + 31) // 32
        self._bitmask = np.full((1, bitmask_width), -1, dtype=np.int32)
        self._bitmask_u32 = self._bitmask.view(np.uint32)
        self._stop_clear_pairs = build_stop_clear_pairs(
            self._matcher.stop_token_ids, bitmask_width=bitmask_width
        )
        self._terminated = False
        self._stopped = False
        self._first_call = True
        self._pending = False
        self._base: int | None = None
        self._committed = 0
        self._speculative: list[tuple[int, bool]] = []
        self._has_max_tokens = bool(
            getattr(compiled_grammar, "_omlx_has_max_tokens", False)
        )

    def fork(self) -> "GrammarConstraintProcessor":
        """Clone matcher and cursor state independently for tree/branch verification (G3)."""
        clone = self.__class__.__new__(self.__class__)
        clone._matcher = self._matcher.fork()
        clone._vocab_size = self._vocab_size
        clone._apply_mask = self._apply_mask
        clone._bitmask = self._bitmask.copy()
        clone._terminated = self._terminated
        clone._stopped = self._stopped
        clone._first_call = self._first_call
        clone._pending = self._pending
        clone._base = self._base
        clone._committed = self._committed
        clone._speculative = list(self._speculative)
        clone._has_max_tokens = self._has_max_tokens
        return clone

    def fill_draft_tree_bitmasks(
        self,
        next_tok,
        next_sib,
        draft_tokens,
        *,
        max_step_bytes: int = BITMASK_V41_MAX_STEP_BYTES,
        xgrammar_version: str = "0.2.9",
    ) -> DeduplicatedBitmaskPool:
        """Compute deduplicated per-node bitmasks for a draft tree (G3 + #1169 guard).

        Strictly bans XGrammar ``max_tokens`` regions on ``traverse_draft_tree`` under
        ``xgrammar 0.2.x`` (live bug ``#1169``) and enforces ``<= 7.890625 MiB/step``.
        """
        validate_max_tokens_tree_guard(
            has_max_tokens=self._has_max_tokens,
            xgrammar_version=xgrammar_version,
            operation="traverse_draft_tree",
        )
        nt_arr = np.asarray(next_tok, dtype=np.int64).reshape(-1)
        ns_arr = np.asarray(next_sib, dtype=np.int64).reshape(-1)
        dt_arr = np.asarray(draft_tokens, dtype=np.int64).reshape(-1)
        n_nodes = int(dt_arr.shape[0])
        if nt_arr.shape[0] != n_nodes or ns_arr.shape[0] != n_nodes:
            raise ValueError(
                f"tree array length mismatch: nt={nt_arr.shape[0]} ns={ns_arr.shape[0]} dt={n_nodes}"
            )
        if n_nodes > 0 and int(ns_arr[0]) != -1:
            raise ValueError("root node 0 must have next_sib[0] == -1")

        width = (self._vocab_size + 31) // 32
        if n_nodes == 0:
            return deduplicate_bitmask_rows(
                np.empty((0, width), dtype=np.int32),
                need_apply=[],
                max_step_bytes=max_step_bytes,
            )

        out_masks = np.full((n_nodes, width), -1, dtype=np.int32)
        need_apply = [True] * n_nodes
        stop_ids = list(getattr(self._matcher, "stop_token_ids", ()))

        # Traverse on an isolated fork so the caller's live matcher state is never mutated.
        work = self._matcher.fork()
        if hasattr(work, "traverse_draft_tree"):
            work.traverse_draft_tree(
                np.ascontiguousarray(nt_arr, dtype=np.int64),
                np.ascontiguousarray(ns_arr, dtype=np.int64),
                np.ascontiguousarray(dt_arr, dtype=np.int64),
                out_masks,
            )
            # Determine exact per-node completion state for any node whose raw mask
            # contains a stop token so completed nodes NEVER lose stop tokens!
            parent_of = [-1] * n_nodes
            for p in range(n_nodes):
                c = int(nt_arr[p])
                while c != -1:
                    parent_of[c] = p
                    c = int(ns_arr[c])

            def _node_is_completed(node_idx: int) -> bool:
                path: list[int] = []
                cur = node_idx
                while cur > 0:
                    path.append(int(dt_arr[cur]))
                    cur = parent_of[cur]
                probe = self._matcher.fork()
                for tok in reversed(path):
                    if probe.is_terminated():
                        break
                    if not probe.accept_token(tok):
                        return False
                return bool(probe.is_completed())

            # Apply G4 all-zero guard across every row using true per-node is_completed state.
            for idx in range(n_nodes):
                row_words = out_masks[idx].view(np.uint32)
                has_stop_bit = False
                for raw_sid in stop_ids:
                    sid = int(raw_sid)
                    if 0 <= sid < self._vocab_size:
                        w_i = sid // 32
                        if w_i < row_words.shape[0] and ((int(row_words[w_i]) >> (sid % 32)) & 1):
                            has_stop_bit = True
                            break
                node_completed = _node_is_completed(idx) if has_stop_bit else False
                guarded, _ = apply_stop_token_mask_guarded(
                    out_masks[idx],
                    stop_ids,
                    vocab_size=self._vocab_size,
                    is_completed=node_completed,
                )
                out_masks[idx] = guarded
                # Mark all-1 legal rows as unconstrained so they take sentinel 0xFFFF.
                full_words = self._vocab_size // 32
                rem_bits = self._vocab_size % 32
                words = out_masks[idx].view(np.uint32)
                all_one = bool(np.all(words[:full_words] == np.uint32(0xFFFFFFFF)))
                if all_one and rem_bits > 0:
                    tail_mask = np.uint32((1 << rem_bits) - 1)
                    all_one = bool((words[full_words] & tail_mask) == tail_mask)
                if all_one:
                    need_apply[idx] = False
        else:
            # Explicit fork()-per-node fallback when binding lacks traverse_draft_tree.
            children: dict[int, list[int]] = {}
            for p in range(n_nodes):
                c = int(nt_arr[p])
                while c != -1:
                    children.setdefault(p, []).append(c)
                    c = int(ns_arr[c])
            stack: list[tuple[int, object]] = [(0, work)]
            while stack:
                nid, m_cur = stack.pop()
                row_buf = np.full((1, width), -1, dtype=np.int32)
                need = bool(m_cur.fill_next_token_bitmask(row_buf))
                guarded, _ = apply_stop_token_mask_guarded(
                    row_buf[0],
                    stop_ids,
                    vocab_size=self._vocab_size,
                    is_completed=bool(m_cur.is_completed()),
                )
                out_masks[nid] = guarded
                need_apply[nid] = need
                for child_id in reversed(children.get(nid, ())):
                    m_child = m_cur.fork()
                    if not m_child.is_terminated():
                        m_child.accept_token(int(dt_arr[child_id]))
                    stack.append((child_id, m_child))

        return deduplicate_bitmask_rows(
            out_masks,
            need_apply=need_apply,
            max_step_bytes=max_step_bytes,
        )

    def sync(self, tokens) -> None:
        """Roll the matcher back to the prefix it shares with ``tokens`` and accept
        the rest, up to the first token the grammar rejects. Committed tokens are
        not read."""
        if self._terminated and not self._speculative:
            return
        if self._base is None:
            self._base = len(tokens)
        want: list[int] = []
        if len(tokens) - self._base > self._committed:
            tail = tokens[self._base + self._committed :]
            want = tail.tolist() if hasattr(tail, "tolist") else [int(t) for t in tail]
        held = [token_id for token_id, _ in self._speculative]
        shared = min(len(held), len(want))
        keep = shared
        if held[:shared] != want[:shared]:
            keep = next(i for i in range(shared) if held[i] != want[i])
        undone = sum(accepted for _, accepted in self._speculative[keep:])
        del self._speculative[keep:]
        if undone:
            validate_max_tokens_tree_guard(
                has_max_tokens=self._has_max_tokens,
                operation="rollback",
            )
            self._matcher.rollback(undone)
        stopped = not all(accepted for _, accepted in self._speculative)
        for token_id in want[keep:]:
            accepted = (
                not stopped
                and not self._matcher.is_terminated()
                and self._matcher.accept_token(token_id)
            )
            stopped = not accepted
            self._speculative.append((token_id, accepted))
        self._stopped = stopped
        self._terminated = self._matcher.is_terminated()

    # ------------------------------------------------------------------
    # Per-request mode (original interface)
    # ------------------------------------------------------------------

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        self.sync(tokens)
        if self._terminated:
            return logits

        self._pending = True
        self._matcher.fill_next_token_bitmask(self._bitmask)
        # xgrammar: since 0.2.9 a stop token can match as text and end the grammar.
        # UP5-P5 G4 fix: guard against stripping stop tokens to an all-zero legal mask!
        guarded, all_zero_guarded = apply_stop_token_mask_guarded(
            self._bitmask[0],
            self._matcher.stop_token_ids,
            vocab_size=self._vocab_size,
            is_completed=self._matcher.is_completed(),
        )
        if all_zero_guarded:
            logger.warning(
                "GrammarConstraintProcessor G4 guard preserved stop tokens to avoid all-zero mask"
            )
        self._bitmask[0] = guarded

        mx_bitmask = mx.array(self._bitmask)
        return self._apply_mask(mx_bitmask, logits, self._vocab_size)

    def discard_pending(self) -> None:
        """Forget the in-flight token; its row was dropped before it was sent."""
        self._pending = False

    def accept_token(self, token_id: int) -> bool:
        """Accept a generated token strictly without corrupting ``_committed`` (G1).

        Never feeds tokens past a previously rejected speculative token into
        ``GrammarMatcher.accept_token()`` and only advances ``_committed`` for
        accepted tokens.
        """
        self._pending = False
        if self._terminated:
            return False
        if self._speculative:
            first_rej = next(
                (i for i, (_, ok) in enumerate(self._speculative) if not ok),
                None,
            )
            if first_rej is not None:
                # Commit ONLY the accepted prefix; never pass rejected tokens downstream!
                self._committed += first_rej
                self._speculative.clear()
                self._stopped = True
                logger.warning(
                    "GrammarMatcher refused token %d after rejected speculative prefix",
                    token_id,
                )
                return False
            self._committed += len(self._speculative)
            self._speculative.clear()
        if self._stopped or self._matcher.is_terminated():
            self._terminated = self._matcher.is_terminated()
            return False
        accepted = bool(self._matcher.accept_token(int(token_id)))
        if not accepted:
            self._stopped = True
            logger.warning("GrammarMatcher rejected token %d", token_id)
            return False
        self._committed += 1
        if self._matcher.is_terminated():
            self._terminated = True
        return True

    def accept_speculative_tokens(
        self,
        draft_tokens: Sequence[int],
        accepted_count: int,
        *,
        bonus_token: int | None = None,
    ) -> int:
        """Advance matcher strictly on accepted tokens (vLLM#62818 + G1)."""
        accepted_prefix, _ = trim_spec_tokens_keep_first_rejected(
            draft_tokens, accepted_count, bonus_token=bonus_token
        )
        n_ok = 0
        for tok in accepted_prefix:
            if not self.accept_token(tok):
                break
            n_ok += 1
        return n_ok

    @property
    def pending(self) -> bool:
        """True when a token was sampled for this row and not yet accepted.

        The flag lives on the processor rather than on the generation batch
        because ``GenerationBatch.extend()`` merges rows primed by a
        *different* batch instance, each with its own token already sampled;
        only per-row state survives that merge and the matching ``filter()``.
        """
        return self._pending

    # ------------------------------------------------------------------
    # Batched mode helpers
    # ------------------------------------------------------------------

    @property
    def matcher(self):
        """Return the underlying ``xgrammar.GrammarMatcher``."""
        return self._matcher

    @property
    def is_terminated(self) -> bool:
        return self._terminated

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    def advance(self, tokens: mx.array) -> bool:
        """Accept the previous token and advance grammar state (G2 guard).

        Call this *instead of* ``__call__`` when using batched bitmask
        filling.  Returns ``True`` iff the matcher is still active (neither
        terminated nor stopped/invalid) and should participate in the next
        ``batch_fill_next_token_bitmask`` call.
        """
        if self._terminated or self._stopped:
            return False

        if self._first_call:
            self._first_call = False
        elif len(tokens) > 0:
            last_token = int(tokens[-1])
            if not self._matcher.accept_token(last_token):
                self._stopped = True
                logger.warning("GrammarMatcher rejected token %d", last_token)
                return False
            self._committed += 1
            if self._matcher.is_terminated():
                self._terminated = True
                return False

        return True
