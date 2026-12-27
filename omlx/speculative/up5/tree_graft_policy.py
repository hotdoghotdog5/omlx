# SPDX-License-Identifier: MIT
"""Arch A graft-splice tree policy with grammar pre-intersection and Arch B1 gating."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .unified_protocol import (
    DrafterBackendKind,
    DrafterCapabilities,
    DrafterExecutionMode,
    DraftProposalEdge,
    DraftProposalTree,
    GrammarMaskFn,
)

DETERMINISTIC_GRAFT_SOURCES: frozenset[DrafterBackendKind] = frozenset(
    {
        DrafterBackendKind.SAM_64K,
        DrafterBackendKind.SA_256K_F1,
        DrafterBackendKind.CANONICAL_BPE_FSM,
        DrafterBackendKind.XGRAMMAR_GAAD,
    }
)


@dataclass
class GraftBuildResult:
    """Result of building an Arch A graft-splice tree."""

    tree: DraftProposalTree
    retained_graft_edges: int
    dropped_illegal_graft_edges: int
    coalesced_edges: int
    all_grafts_dropped_fallback: bool
    warnings: list[str] = field(default_factory=list)


def is_arch_b1_allowed(
    capabilities: DrafterCapabilities,
    mode: DrafterExecutionMode,
    *,
    allow_legacy_mode2a_probe: bool = False,
) -> bool:
    """Return True only for opt-in legacy Mode 2A HiddenCorrection probes.

    Strictly forbids Arch B1 on Wave 2 Mode 1A (LC-only parallel block drafting).
    """
    if mode != DrafterExecutionMode.MODE_2A_SEQUENTIAL_HC:
        return False
    if not allow_legacy_mode2a_probe:
        return False
    return bool(capabilities.has_hidden_correction and capabilities.supports_mode_2a)


def _token_allowed_by_mask(token_id: int, mask: np.ndarray | None) -> bool:
    """Check whether ``token_id`` is legal under a dense bool/0-1 mask or packed int32 bitmask."""
    if mask is None:
        return True
    arr = np.asarray(mask)
    if arr.ndim == 2:
        arr = arr[0]
    if token_id < 0:
        return False
    if arr.dtype == np.bool_:
        return bool(token_id < arr.shape[0] and arr[token_id])
    if arr.dtype in (np.int32, np.uint32):
        # Packed XGrammar bitmask layout: 32 tokens per word (LSB = lowest token id).
        words = arr.view(np.uint32)
        word_idx = token_id // 32
        bit_idx = token_id % 32
        if word_idx >= words.shape[0]:
            return False
        return bool((int(words[word_idx]) >> bit_idx) & 1)
    return bool(token_id < arr.shape[0] and arr[token_id] != 0)


def preintersect_graft_chain(
    prefix_tokens: Sequence[int],
    graft_tokens: Sequence[int],
    mask_fn: GrammarMaskFn | None,
) -> tuple[list[int], int]:
    """Step-by-step pre-intersect a deterministic graft chain with active grammar L_u.

    Keeps the longest legal prefix ``[t_0, ..., t_{k-1}]`` and truncates at the first
    token falling outside ``L_{u + t_0..t_{i-1}}``. Returns ``(kept, dropped_count)``.
    """
    if not graft_tokens:
        return [], 0
    if mask_fn is None:
        return [int(t) for t in graft_tokens], 0

    kept: list[int] = []
    cur_prefix = [int(t) for t in prefix_tokens]
    for raw_tok in graft_tokens:
        tok = int(raw_tok)
        mask = mask_fn(cur_prefix)
        if not _token_allowed_by_mask(tok, mask):
            return kept, len(graft_tokens) - len(kept)
        kept.append(tok)
        cur_prefix.append(tok)
    return kept, 0


def _extract_chain_tokens(tree: DraftProposalTree) -> list[int]:
    """Extract ordered spine tokens from a deterministic chain proposal tree."""
    if not tree.edges:
        return []
    children: dict[int, list[DraftProposalEdge]] = {}
    for edge in tree.edges:
        children.setdefault(edge.parent_id, []).append(edge)
    out: list[int] = []
    cur = 0
    while cur in children and children[cur]:
        nxt = children[cur][0]
        out.append(int(nxt.token_id))
        cur = nxt.node_id
    return out


def build_arch_a_graft_splice_tree(
    prefix_tokens: Sequence[int],
    neural_tree: DraftProposalTree,
    graft_proposals: Sequence[tuple[DrafterBackendKind, Sequence[int] | DraftProposalTree]],
    *,
    mask_fn: GrammarMaskFn | None = None,
    max_tree_nodes: int = 64,
) -> GraftBuildResult:
    """Build an Arch A graft-splice tree enforcing ``is_graft_det=1`` and grammar pre-intersection.

    Every deterministic graft edge is pre-intersected with ``L_u`` *before* insertion
    into the tree. If all grafts are rejected by ``L_u``, the builder cleanly falls
    back to the neural tree (masked under ``L_u`` when ``mask_fn`` is provided).
    """
    if max_tree_nodes < 1:
        raise ValueError(f"max_tree_nodes must be >= 1, got {max_tree_nodes}")

    root_tok = int(neural_tree.root_token)
    out_edges: list[DraftProposalEdge] = []
    out_q: dict[int, np.ndarray] = {}
    child_lookup: dict[tuple[int, int], int] = {}
    node_depth: dict[int, int] = {0: 0}
    node_prefix: dict[int, list[int]] = {0: [int(t) for t in prefix_tokens]}
    remap_neural: dict[int, int] = {0: 0}
    warnings: list[str] = []
    retained_graft = 0
    dropped_graft = 0
    coalesced = 0
    total_graft_tokens_in = 0

    def _add_edge(
        parent_id: int,
        token_id: int,
        source: DrafterBackendKind,
        *,
        log_prob: float,
        is_graft_det: bool,
        is_spine_first: bool,
        metadata: dict[str, object] | None = None,
    ) -> int | None:
        nonlocal coalesced
        key = (parent_id, int(token_id))
        if key in child_lookup:
            existing_id = child_lookup[key]
            existing = out_edges[existing_id - 1]
            # Deterministic graft takes precedence over neural edge on duplicate (parent, token).
            if is_graft_det and not existing.is_graft_det:
                out_edges[existing_id - 1] = DraftProposalEdge(
                    node_id=existing.node_id,
                    parent_id=existing.parent_id,
                    token_id=existing.token_id,
                    depth=existing.depth,
                    source=source,
                    log_prob=0.0,
                    is_graft_det=True,
                    is_spine_first=existing.is_spine_first or is_spine_first,
                    metadata={**existing.metadata, **(metadata or {})},
                )
            coalesced += 1
            return existing_id

        next_id = len(out_edges) + 1
        if next_id >= max_tree_nodes:
            return None
        depth = node_depth[parent_id] + 1
        edge = DraftProposalEdge(
            node_id=next_id,
            parent_id=parent_id,
            token_id=int(token_id),
            depth=depth,
            source=source,
            log_prob=float(log_prob),
            is_graft_det=bool(is_graft_det),
            is_spine_first=bool(is_spine_first),
            metadata=dict(metadata or {}),
        )
        out_edges.append(edge)
        child_lookup[key] = next_id
        node_depth[next_id] = depth
        node_prefix[next_id] = [*node_prefix[parent_id], int(token_id)]
        return next_id

    # 1. Insert neural tree first (mask-checked so illegal neural nodes cannot sneak past L_u).
    if 0 in neural_tree.q_distributions:
        out_q[0] = np.asarray(neural_tree.q_distributions[0], dtype=np.float64).copy()
    for edge in neural_tree.edges:
        old_parent = edge.parent_id
        if old_parent not in remap_neural:
            continue
        new_parent = remap_neural[old_parent]
        if mask_fn is not None and not _token_allowed_by_mask(
            edge.token_id, mask_fn(node_prefix[new_parent])
        ):
            continue
        det_flag = bool(edge.is_graft_det or edge.source in DETERMINISTIC_GRAFT_SOURCES)
        nid = _add_edge(
            new_parent,
            edge.token_id,
            edge.source,
            log_prob=edge.log_prob,
            is_graft_det=det_flag,
            is_spine_first=edge.is_spine_first,
            metadata=edge.metadata,
        )
        if nid is not None:
            remap_neural[edge.node_id] = nid
            if edge.node_id in neural_tree.q_distributions:
                out_q[nid] = np.asarray(
                    neural_tree.q_distributions[edge.node_id], dtype=np.float64
                ).copy()

    # 2. Pre-intersect EVERY deterministic graft chain with active grammar L_u BEFORE splice!
    for source, proposal in graft_proposals:
        raw_chain = (
            _extract_chain_tokens(proposal)
            if isinstance(proposal, DraftProposalTree)
            else [int(t) for t in proposal]
        )
        if not raw_chain:
            continue
        total_graft_tokens_in += len(raw_chain)
        legal_chain, dropped_cnt = preintersect_graft_chain(
            prefix_tokens, raw_chain, mask_fn
        )
        dropped_graft += dropped_cnt
        if dropped_cnt > 0:
            warnings.append(
                f"truncated {dropped_cnt}/{len(raw_chain)} illegal graft tokens from {source.value}"
            )
        parent_id = 0
        for step_idx, tok in enumerate(legal_chain):
            nid = _add_edge(
                parent_id,
                tok,
                source,
                log_prob=0.0,
                is_graft_det=True,  # MANDATORY: every grafted edge carries is_graft_det=1
                is_spine_first=(step_idx == 0 and len(out_edges) == 0),
                metadata={"graft_source": source.value},
            )
            if nid is None:
                warnings.append(f"graft {source.value} hit max_tree_nodes={max_tree_nodes}")
                break
            retained_graft += 1
            parent_id = nid

    all_dropped = total_graft_tokens_in > 0 and retained_graft == 0
    tag_parts = [neural_tree.source_tag or "neural"]
    if retained_graft > 0:
        tag_parts.append("arch_a_graft")
    out_tree = DraftProposalTree(
        root_token=root_tok,
        edges=out_edges,
        q_distributions=out_q,
        source_tag="+".join(tag_parts),
        kv_ring_tax_ms=float(neural_tree.kv_ring_tax_ms),
        mode=neural_tree.mode,
    )
    return GraftBuildResult(
        tree=out_tree,
        retained_graft_edges=retained_graft,
        dropped_illegal_graft_edges=dropped_graft,
        coalesced_edges=coalesced,
        all_grafts_dropped_fallback=all_dropped,
        warnings=warnings,
    )


def validate_graft_tree_invariants(
    prefix_tokens: Sequence[int],
    tree: DraftProposalTree,
    *,
    mask_fn: GrammarMaskFn | None = None,
    max_tree_nodes: int = 512,
) -> None:
    """Assert DAG integrity, uniqueness, ``is_graft_det=1``, and grammar legality on grafts."""
    if len(tree.edges) + 1 > max_tree_nodes:
        raise AssertionError(
            f"tree node count {len(tree.edges) + 1} exceeds max_tree_nodes={max_tree_nodes}"
        )
    seen_pairs: set[tuple[int, int]] = set()
    node_prefix: dict[int, list[int]] = {0: [int(t) for t in prefix_tokens]}
    for expected_id, edge in enumerate(tree.edges, start=1):
        if edge.node_id != expected_id:
            raise AssertionError(f"expected contiguous node_id={expected_id}, got {edge.node_id}")
        if edge.parent_id < 0 or edge.parent_id >= edge.node_id:
            raise AssertionError(f"non-DAG edge parent={edge.parent_id} node={edge.node_id}")
        pair = (edge.parent_id, edge.token_id)
        if pair in seen_pairs:
            raise AssertionError(f"duplicate sibling edge {pair}")
        seen_pairs.add(pair)
        if edge.source in DETERMINISTIC_GRAFT_SOURCES and not edge.is_graft_det:
            raise AssertionError(
                f"graft edge node={edge.node_id} source={edge.source.value} missing is_graft_det=1"
            )
        parent_pref = node_prefix[edge.parent_id]
        if (
            mask_fn is not None
            and edge.is_graft_det
            and not _token_allowed_by_mask(edge.token_id, mask_fn(parent_pref))
        ):
            raise AssertionError(
                f"illegal grafted token {edge.token_id} at node={edge.node_id} violated L_u"
            )
        node_prefix[edge.node_id] = [*parent_pref, int(edge.token_id)]
