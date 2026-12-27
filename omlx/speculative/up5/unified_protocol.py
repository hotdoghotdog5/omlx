# SPDX-License-Identifier: MIT
"""Unified block-drafter protocol across DFly2, DFlash2, DSpark, SAM/SA, and Canonical-BPE."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import (
    Protocol,
    runtime_checkable,
)

import numpy as np

GrammarMaskFn = Callable[[Sequence[int]], np.ndarray | None]


class DrafterBackendKind(StrEnum):
    """Canonical drafter / deterministic proposal sources in UP-5."""

    DFLY2 = "dfly2"
    DFLASH2 = "dflash2"
    DSPARK = "dspark"
    SAM_64K = "sam_64k"
    SA_256K_F1 = "sa_256k_f1"
    CANONICAL_BPE_FSM = "canonical_bpe_fsm"
    XGRAMMAR_GAAD = "xgrammar_gaad"


class DrafterExecutionMode(StrEnum):
    """Draft execution regime governing Arch A / C / legacy B1 eligibility."""

    MODE_1A_PARALLEL_LC = "mode_1a_parallel_lc"
    MODE_1C_POST_HEAD = "mode_1c_post_head"
    MODE_2A_SEQUENTIAL_HC = "mode_2a_sequential_hc"
    MODE_A_BYPASS = "mode_a_bypass"


@dataclass(frozen=True)
class DrafterCapabilities:
    """Immutable capability descriptor exposed by every unified drafter."""

    backend: DrafterBackendKind
    max_block_size: int
    has_hidden_correction: bool = False
    has_logit_correction: bool = False
    supports_mode_1a: bool = False
    supports_mode_2a: bool = False
    supports_tree_draft: bool = True
    supports_kv_ring_bypass: bool = True
    is_deterministic_source: bool = False
    model_id: str = ""


@dataclass(frozen=True)
class DraftProposalEdge:
    """Single directed edge in a speculative draft proposal tree.

    Node 0 is the anchor root (``parent_id == -1``, ``depth == 0``). All child
    nodes satisfy ``0 <= parent_id < node_id`` and ``depth >= 1``.
    """

    node_id: int
    parent_id: int
    token_id: int
    depth: int
    source: DrafterBackendKind
    log_prob: float = 0.0
    is_graft_det: bool = False
    is_spine_first: bool = False
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class DraftProposalTree:
    """Proposed draft DAG (ordered tree rooted at node 0) from one or more sources."""

    root_token: int
    edges: list[DraftProposalEdge] = field(default_factory=list)
    q_distributions: dict[int, np.ndarray] = field(default_factory=dict)
    source_tag: str = ""
    kv_ring_tax_ms: float = 0.0
    mode: DrafterExecutionMode = DrafterExecutionMode.MODE_1A_PARALLEL_LC

    def to_xgrammar_tree_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert node edges to ``(next_tok, next_sib, draft_tokens)`` int64 arrays.

        Matches ``xgrammar.GrammarMatcher.traverse_draft_tree`` layout where node 0
        is the root and strictly satisfies ``next_sib[0] == -1``.
        """
        n_nodes = len(self.edges) + 1
        draft_tokens = np.empty(n_nodes, dtype=np.int64)
        next_tok = np.full(n_nodes, -1, dtype=np.int64)
        next_sib = np.full(n_nodes, -1, dtype=np.int64)
        draft_tokens[0] = int(self.root_token)

        children_by_parent: dict[int, list[int]] = defaultdict(list)
        for edge in self.edges:
            if edge.node_id <= 0 or edge.node_id >= n_nodes:
                raise ValueError(f"node_id {edge.node_id} out of range [1, {n_nodes - 1}]")
            if edge.parent_id < 0 or edge.parent_id >= edge.node_id:
                raise ValueError(
                    f"invalid DAG parent {edge.parent_id} for node {edge.node_id}"
                )
            draft_tokens[edge.node_id] = int(edge.token_id)
            children_by_parent[edge.parent_id].append(edge.node_id)

        for parent_id, children in children_by_parent.items():
            if not children:
                continue
            next_tok[parent_id] = children[0]
            for idx in range(len(children) - 1):
                next_sib[children[idx]] = children[idx + 1]

        if next_sib[0] != -1:
            raise ValueError("root node 0 must never have siblings")
        return next_tok, next_sib, draft_tokens


@dataclass
class StepContext:
    """Per-step scheduling and constraint context passed to the hybrid router."""

    slot_id: int
    prefix_tokens: list[int]
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    has_grammar_mask: bool = False
    active_grammar_mask_fn: GrammarMaskFn | None = None
    grammar_has_max_tokens: bool = False
    p_canon: float = 0.0
    slo_budget_ms: float = 200.0
    allow_legacy_arch_b1_probe: bool = False
    max_tree_nodes: int = 64
    requested_mode: DrafterExecutionMode = DrafterExecutionMode.MODE_1A_PARALLEL_LC
    gaad_tokens: list[int] = field(default_factory=list)


@runtime_checkable
class UnifiedBlockDrafterProtocol(Protocol):
    """Uniform protocol implemented by neural and deterministic UP-5 draft sources."""

    @property
    def capabilities(self) -> DrafterCapabilities: ...

    def propose_block(self, ctx: StepContext, budget_tokens: int) -> DraftProposalTree: ...

    def commit_accepted(
        self,
        slot_id: int,
        accepted_tokens: Sequence[int],
        rejected_token: int | None = None,
    ) -> None: ...

    def reset_slot(self, slot_id: int) -> None: ...


class NeuralBlockDrafterAdapter:
    """Wraps DFly2, DFlash2, or DSpark step callbacks in UnifiedBlockDrafterProtocol."""

    def __init__(
        self,
        capabilities: DrafterCapabilities,
        propose_fn: Callable[[StepContext, int], DraftProposalTree],
        commit_fn: Callable[[int, Sequence[int], int | None], None] | None = None,
        reset_fn: Callable[[int], None] | None = None,
    ) -> None:
        if capabilities.backend not in (
            DrafterBackendKind.DFLY2,
            DrafterBackendKind.DFLASH2,
            DrafterBackendKind.DSPARK,
        ):
            raise ValueError(f"unsupported neural backend: {capabilities.backend}")
        self._capabilities = capabilities
        self._propose_fn = propose_fn
        self._commit_fn = commit_fn
        self._reset_fn = reset_fn

    @property
    def capabilities(self) -> DrafterCapabilities:
        return self._capabilities

    def propose_block(self, ctx: StepContext, budget_tokens: int) -> DraftProposalTree:
        capped = max(0, min(int(budget_tokens), self._capabilities.max_block_size))
        if capped == 0 or not ctx.prefix_tokens:
            root = int(ctx.prefix_tokens[-1]) if ctx.prefix_tokens else 0
            return DraftProposalTree(
                root_token=root,
                edges=[],
                source_tag=self._capabilities.backend.value,
                kv_ring_tax_ms=0.0,
                mode=DrafterExecutionMode.MODE_A_BYPASS,
            )
        return self._propose_fn(ctx, capped)

    def commit_accepted(
        self,
        slot_id: int,
        accepted_tokens: Sequence[int],
        rejected_token: int | None = None,
    ) -> None:
        if self._commit_fn is not None:
            self._commit_fn(slot_id, accepted_tokens, rejected_token)

    def reset_slot(self, slot_id: int) -> None:
        if self._reset_fn is not None:
            self._reset_fn(slot_id)


class SuffixMatchDrafter:
    """Unified 64K SAM (per-slot rolling) + 256K_F1 SA (shared corpus) suffix matcher.

    Produces zero-KV-ring-tax deterministic continuation chains (`is_graft_det=True`).
    """

    SAM_WINDOW_TOKENS = 65_536
    SA_WINDOW_TOKENS = 262_144

    def __init__(
        self,
        *,
        backend: DrafterBackendKind = DrafterBackendKind.SAM_64K,
        ngram_order: int = 4,
        max_window_tokens: int | None = None,
        max_block_size: int = 32,
    ) -> None:
        if backend not in (DrafterBackendKind.SAM_64K, DrafterBackendKind.SA_256K_F1):
            raise ValueError(f"SuffixMatchDrafter requires SAM_64K or SA_256K_F1, got {backend}")
        default_win = (
            self.SAM_WINDOW_TOKENS
            if backend == DrafterBackendKind.SAM_64K
            else self.SA_WINDOW_TOKENS
        )
        self._max_window = int(max_window_tokens or default_win)
        self._ngram_order = max(2, int(ngram_order))
        self._slot_histories: dict[int, list[int]] = {}
        self._slot_index: dict[int, dict[tuple[int, ...], list[int]]] = {}
        self._capabilities = DrafterCapabilities(
            backend=backend,
            max_block_size=max(1, int(max_block_size)),
            has_hidden_correction=False,
            has_logit_correction=False,
            supports_mode_1a=False,
            supports_mode_2a=False,
            supports_tree_draft=True,
            supports_kv_ring_bypass=True,
            is_deterministic_source=True,
            model_id=backend.value,
        )

    @property
    def capabilities(self) -> DrafterCapabilities:
        return self._capabilities

    def _index_append(self, slot_id: int, tokens: Sequence[int]) -> None:
        if not tokens:
            return
        hist = self._slot_histories.setdefault(slot_id, [])
        idx = self._slot_index.setdefault(slot_id, defaultdict(list))
        for tok in tokens:
            hist.append(int(tok))
            n = len(hist)
            if n >= self._ngram_order:
                key = tuple(hist[n - self._ngram_order : n])
                idx[key].append(n)
        if len(hist) > self._max_window:
            drop = len(hist) - self._max_window
            del hist[:drop]
            rebuilt: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for pos in range(self._ngram_order, len(hist) + 1):
                key = tuple(hist[pos - self._ngram_order : pos])
                rebuilt[key].append(pos)
            self._slot_index[slot_id] = rebuilt

    def _longest_continuation(self, prefix: Sequence[int], slot_id: int, budget: int) -> list[int]:
        if budget <= 0 or len(prefix) < self._ngram_order:
            return []
        hist = self._slot_histories.get(slot_id)
        if not hist:
            hist = list(prefix)
        search_seq = hist if len(hist) >= self._ngram_order else list(prefix)
        n_src = len(search_seq)
        # Prefer the most recent matching suffix (highest match length, then latest offset).
        best_len = 0
        best_cont: list[int] = []
        max_anchor = min(16, len(prefix), n_src)
        anchor_key = tuple(int(t) for t in prefix[-self._ngram_order :])
        positions = self._slot_index.get(slot_id, {}).get(anchor_key, [])
        if positions:
            # Skip the tail self-occurrence when hist already ends with prefix.
            for end_pos in reversed(positions):
                if end_pos >= len(search_seq):
                    continue
                match_len = self._ngram_order
                while (
                    match_len < max_anchor
                    and end_pos - match_len - 1 >= 0
                    and int(search_seq[end_pos - match_len - 1])
                    == int(prefix[len(prefix) - match_len - 1])
                ):
                    match_len += 1
                if match_len > best_len:
                    best_len = match_len
                    best_cont = [int(t) for t in search_seq[end_pos : end_pos + budget]]
                    if best_len == max_anchor and len(best_cont) == budget:
                        break
        else:
            # Fallback scan over caller-provided prefix window (e.g., cold slot).
            limit = max(0, len(prefix) - self._ngram_order)
            for start in range(limit - 1, -1, -1):
                end_pos = start + self._ngram_order
                if tuple(int(t) for t in prefix[start:end_pos]) != anchor_key:
                    continue
                match_len = self._ngram_order
                while (
                    match_len < max_anchor
                    and end_pos - match_len - 1 >= 0
                    and int(prefix[end_pos - match_len - 1])
                    == int(prefix[len(prefix) - match_len - 1])
                ):
                    match_len += 1
                if match_len > best_len:
                    best_len = match_len
                    best_cont = [int(t) for t in prefix[end_pos : end_pos + budget]]
                    if best_len == max_anchor and len(best_cont) == budget:
                        break
        return best_cont[:budget]

    def ingest_corpus(self, slot_id: int, tokens: Sequence[int]) -> None:
        """Populate the suffix index for ``slot_id`` (used for 256K_F1 SA pre-seeding)."""
        self._index_append(slot_id, tokens)

    def propose_block(self, ctx: StepContext, budget_tokens: int) -> DraftProposalTree:
        root = int(ctx.prefix_tokens[-1]) if ctx.prefix_tokens else 0
        budget = max(0, min(int(budget_tokens), self._capabilities.max_block_size))
        cont = self._longest_continuation(ctx.prefix_tokens, ctx.slot_id, budget)
        edges = [
            DraftProposalEdge(
                node_id=idx + 1,
                parent_id=idx,
                token_id=tok,
                depth=idx + 1,
                source=self._capabilities.backend,
                log_prob=0.0,
                is_graft_det=True,
                is_spine_first=(idx == 0),
            )
            for idx, tok in enumerate(cont)
        ]
        return DraftProposalTree(
            root_token=root,
            edges=edges,
            source_tag=self._capabilities.backend.value,
            kv_ring_tax_ms=0.0,
            mode=DrafterExecutionMode.MODE_A_BYPASS,
        )

    def commit_accepted(
        self,
        slot_id: int,
        accepted_tokens: Sequence[int],
        rejected_token: int | None = None,
    ) -> None:
        self._index_append(slot_id, accepted_tokens)

    def reset_slot(self, slot_id: int) -> None:
        self._slot_histories.pop(slot_id, None)
        self._slot_index.pop(slot_id, None)


class CanonicalBpeFsmDrafter:
    """Deterministic Canonical-BPE FSM proposer strictly gated at ``p_canon >= 0.80``."""

    DEFAULT_MIN_P_CANON = 0.80

    def __init__(
        self,
        continuation_fn: Callable[[Sequence[int], int], Sequence[int]],
        *,
        min_p_canon: float = DEFAULT_MIN_P_CANON,
        max_block_size: int = 16,
    ) -> None:
        if not (0.0 < min_p_canon <= 1.0):
            raise ValueError(f"min_p_canon must be in (0, 1], got {min_p_canon}")
        self._continuation_fn = continuation_fn
        self._min_p_canon = float(min_p_canon)
        self._capabilities = DrafterCapabilities(
            backend=DrafterBackendKind.CANONICAL_BPE_FSM,
            max_block_size=max(1, int(max_block_size)),
            has_hidden_correction=False,
            has_logit_correction=False,
            supports_mode_1a=False,
            supports_mode_2a=False,
            supports_tree_draft=True,
            supports_kv_ring_bypass=True,
            is_deterministic_source=True,
            model_id="canonical_bpe_fsm",
        )

    @property
    def capabilities(self) -> DrafterCapabilities:
        return self._capabilities

    @property
    def min_p_canon(self) -> float:
        return self._min_p_canon

    def propose_block(self, ctx: StepContext, budget_tokens: int) -> DraftProposalTree:
        root = int(ctx.prefix_tokens[-1]) if ctx.prefix_tokens else 0
        if ctx.p_canon < self._min_p_canon or budget_tokens <= 0:
            return DraftProposalTree(
                root_token=root,
                edges=[],
                source_tag=self._capabilities.backend.value,
                kv_ring_tax_ms=0.0,
                mode=DrafterExecutionMode.MODE_A_BYPASS,
            )
        budget = min(int(budget_tokens), self._capabilities.max_block_size)
        raw_cont = [int(t) for t in self._continuation_fn(ctx.prefix_tokens, budget)][:budget]
        edges = [
            DraftProposalEdge(
                node_id=idx + 1,
                parent_id=idx,
                token_id=tok,
                depth=idx + 1,
                source=DrafterBackendKind.CANONICAL_BPE_FSM,
                log_prob=0.0,
                is_graft_det=True,
                is_spine_first=(idx == 0),
                metadata={"p_canon": float(ctx.p_canon)},
            )
            for idx, tok in enumerate(raw_cont)
        ]
        return DraftProposalTree(
            root_token=root,
            edges=edges,
            source_tag=self._capabilities.backend.value,
            kv_ring_tax_ms=0.0,
            mode=DrafterExecutionMode.MODE_A_BYPASS,
        )

    def commit_accepted(
        self,
        slot_id: int,
        accepted_tokens: Sequence[int],
        rejected_token: int | None = None,
    ) -> None:
        return None

    def reset_slot(self, slot_id: int) -> None:
        return None
