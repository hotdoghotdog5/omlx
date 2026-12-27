# SPDX-License-Identifier: MIT
"""Hybrid multi-source compositor routing Arch A, Arch C (Mode A bypass), and gated Arch B1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from .tree_graft_policy import (
    build_arch_a_graft_splice_tree,
    is_arch_b1_allowed,
    preintersect_graft_chain,
    validate_graft_tree_invariants,
)
from .unified_protocol import (
    CanonicalBpeFsmDrafter,
    DrafterBackendKind,
    DrafterExecutionMode,
    DraftProposalEdge,
    DraftProposalTree,
    StepContext,
    SuffixMatchDrafter,
    UnifiedBlockDrafterProtocol,
)


class HybridArchitecture(StrEnum):
    """Active UP-5 hybrid composition topology chosen for a decode step."""

    ARCH_A_GRAFT_SPLICE = "arch_a_graft_splice"
    ARCH_C_MODE_A_BYPASS = "arch_c_mode_a_bypass"
    ARCH_B1_LEGACY_MODE2A_PROBE = "arch_b1_legacy_mode2a_probe"
    NEURAL_ONLY = "neural_only"
    LINEAR_ONLY = "linear_only"


@dataclass(frozen=True)
class HybridCompositorConfig:
    """Policy thresholds for Arch A / Arch C / Arch B1 routing."""

    sam_bypass_min_len: int = 4
    min_p_canon: float = 0.80
    enable_arch_a: bool = True
    enable_arch_c_bypass: bool = True
    allow_legacy_arch_b1_probe: bool = False
    xgrammar_version: str = "0.2.9"
    max_tree_nodes: int = 64
    dfly2_kv_ring_tax_ms: float = 0.35


@dataclass
class ComposedDraftPlan:
    """Output plan emitted by HybridCompositorRouter for one decode cycle."""

    arch: HybridArchitecture
    tree: DraftProposalTree
    neural_invoked: bool
    kv_ring_tax_ms: float
    gaad_tokens: list[int]
    grammar_fallback_linear: bool
    retained_graft_edges: int
    dropped_illegal_graft_edges: int
    all_grafts_dropped_fallback: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def has_zero_kv_ring_tax(self) -> bool:
        return self.kv_ring_tax_ms == 0.0


class HybridCompositorRouter:
    """Composes DFly2/DFlash2/DSpark + 64K SAM + 256K_F1 SA + Canonical-BPE + GaaD."""

    def __init__(
        self,
        neural_drafter: UnifiedBlockDrafterProtocol,
        *,
        sam_64k: SuffixMatchDrafter | None = None,
        sa_256k_f1: SuffixMatchDrafter | None = None,
        canonical_bpe_fsm: CanonicalBpeFsmDrafter | None = None,
        config: HybridCompositorConfig | None = None,
    ) -> None:
        self._neural = neural_drafter
        self._sam = sam_64k
        self._sa = sa_256k_f1
        self._bpe = canonical_bpe_fsm
        self._cfg = config or HybridCompositorConfig()
        self._active_by_slot: dict[int, list[DrafterBackendKind]] = {}

    @property
    def config(self) -> HybridCompositorConfig:
        return self._cfg

    @property
    def neural_drafter(self) -> UnifiedBlockDrafterProtocol:
        return self._neural

    def _gather_deterministic_chains(
        self, ctx: StepContext, budget_tokens: int
    ) -> tuple[list[tuple[DrafterBackendKind, list[int]]], int, list[str]]:
        """Collect and grammar-pre-intersect deterministic proposal chains."""
        chains: list[tuple[DrafterBackendKind, list[int]]] = []
        warnings: list[str] = []
        dropped_total = 0

        raw_candidates: list[tuple[DrafterBackendKind, list[int]]] = []
        if ctx.gaad_tokens:
            raw_candidates.append(
                (DrafterBackendKind.XGRAMMAR_GAAD, [int(t) for t in ctx.gaad_tokens[:budget_tokens]])
            )
        if self._sam is not None:
            sam_tree = self._sam.propose_block(ctx, budget_tokens)
            if sam_tree.edges:
                raw_candidates.append(
                    (DrafterBackendKind.SAM_64K, [e.token_id for e in sam_tree.edges])
                )
        if self._sa is not None:
            sa_tree = self._sa.propose_block(ctx, budget_tokens)
            if sa_tree.edges:
                raw_candidates.append(
                    (DrafterBackendKind.SA_256K_F1, [e.token_id for e in sa_tree.edges])
                )
        if self._bpe is not None and ctx.p_canon >= self._cfg.min_p_canon:
            bpe_tree = self._bpe.propose_block(ctx, budget_tokens)
            if bpe_tree.edges:
                raw_candidates.append(
                    (DrafterBackendKind.CANONICAL_BPE_FSM, [e.token_id for e in bpe_tree.edges])
                )

        mask_fn = ctx.active_grammar_mask_fn if ctx.has_grammar_mask else None
        for source, raw_chain in raw_candidates:
            legal, dropped = preintersect_graft_chain(ctx.prefix_tokens, raw_chain, mask_fn)
            dropped_total += dropped
            if dropped > 0:
                warnings.append(
                    f"pre-intersect dropped {dropped}/{len(raw_chain)} tokens from {source.value}"
                )
            if legal:
                chains.append((source, legal))
        return chains, dropped_total, warnings

    @staticmethod
    def _build_linear_chain_tree(
        root_token: int,
        source: DrafterBackendKind,
        tokens: Sequence[int],
        *,
        is_graft_det: bool,
        mode: DrafterExecutionMode,
        kv_ring_tax_ms: float,
    ) -> DraftProposalTree:
        edges = [
            DraftProposalEdge(
                node_id=idx + 1,
                parent_id=idx,
                token_id=int(tok),
                depth=idx + 1,
                source=source,
                log_prob=0.0,
                is_graft_det=is_graft_det,
                is_spine_first=(idx == 0),
            )
            for idx, tok in enumerate(tokens)
        ]
        return DraftProposalTree(
            root_token=int(root_token),
            edges=edges,
            source_tag=source.value,
            kv_ring_tax_ms=float(kv_ring_tax_ms),
            mode=mode,
        )

    def route_and_compose(self, ctx: StepContext, budget_tokens: int) -> ComposedDraftPlan:
        """Select Arch C, Arch A, gated Arch B1, or linear fallback for ``ctx``."""
        root_tok = int(ctx.prefix_tokens[-1]) if ctx.prefix_tokens else 0
        budget = max(0, int(budget_tokens))
        mask_fn = ctx.active_grammar_mask_fn if ctx.has_grammar_mask else None
        max_nodes = max(1, min(int(ctx.max_tree_nodes), self._cfg.max_tree_nodes))

        chains, dropped_prefilter, warnings = self._gather_deterministic_chains(ctx, budget)
        gaad_legal: list[int] = next(
            (toks for src, toks in chains if src == DrafterBackendKind.XGRAMMAR_GAAD),
            [],
        )

        # 1. Arch C: Mode A bypass at 0.00 ms DFly2 KV-ring tax!
        best_det: tuple[DrafterBackendKind, list[int]] | None = None
        for src, toks in chains:
            if src in (
                DrafterBackendKind.SAM_64K,
                DrafterBackendKind.SA_256K_F1,
                DrafterBackendKind.XGRAMMAR_GAAD,
            ) and (best_det is None or len(toks) > len(best_det[1])):
                best_det = (src, toks)

        if (
            self._cfg.enable_arch_c_bypass
            and best_det is not None
            and (
                len(best_det[1]) >= self._cfg.sam_bypass_min_len
                or (
                    best_det[0] == DrafterBackendKind.XGRAMMAR_GAAD
                    and len(best_det[1]) >= budget
                    and budget > 0
                )
            )
        ):
            src, toks = best_det
            capped = toks[: max(0, max_nodes - 1)]
            bypass_tree = self._build_linear_chain_tree(
                root_tok,
                src,
                capped,
                is_graft_det=True,
                mode=DrafterExecutionMode.MODE_A_BYPASS,
                kv_ring_tax_ms=0.0,
            )
            validate_graft_tree_invariants(
                ctx.prefix_tokens, bypass_tree, mask_fn=mask_fn, max_tree_nodes=max_nodes
            )
            self._active_by_slot[ctx.slot_id] = [src]
            return ComposedDraftPlan(
                arch=HybridArchitecture.ARCH_C_MODE_A_BYPASS,
                tree=bypass_tree,
                neural_invoked=False,
                kv_ring_tax_ms=0.0,
                gaad_tokens=gaad_legal,
                grammar_fallback_linear=bool(ctx.grammar_has_max_tokens),
                retained_graft_edges=len(bypass_tree.edges),
                dropped_illegal_graft_edges=dropped_prefilter,
                all_grafts_dropped_fallback=False,
                warnings=warnings,
            )

        # 2. xgrammar#1169 hard guard: max_tokens regions MUST fall back to linear verification!
        if ctx.grammar_has_max_tokens and self._cfg.xgrammar_version.startswith("0.2."):
            warnings.append(
                f"xgrammar {self._cfg.xgrammar_version} #1169 guard: routing max_tokens region to linear verify"
            )
            neural_tree = self._neural.propose_block(ctx, budget)
            linear_tokens: list[int] = []
            cur = 0
            children: dict[int, list[DraftProposalEdge]] = {}
            for edge in neural_tree.edges:
                children.setdefault(edge.parent_id, []).append(edge)
            while cur in children and children[cur]:
                nxt = children[cur][0]
                linear_tokens.append(int(nxt.token_id))
                cur = nxt.node_id
            linear_legal, dropped_lin = preintersect_graft_chain(
                ctx.prefix_tokens, linear_tokens, mask_fn
            )
            linear_tree = self._build_linear_chain_tree(
                root_tok,
                self._neural.capabilities.backend,
                linear_legal[: max(0, max_nodes - 1)],
                is_graft_det=False,
                mode=ctx.requested_mode,
                kv_ring_tax_ms=float(neural_tree.kv_ring_tax_ms),
            )
            self._active_by_slot[ctx.slot_id] = [self._neural.capabilities.backend]
            return ComposedDraftPlan(
                arch=HybridArchitecture.LINEAR_ONLY,
                tree=linear_tree,
                neural_invoked=True,
                kv_ring_tax_ms=float(linear_tree.kv_ring_tax_ms),
                gaad_tokens=gaad_legal,
                grammar_fallback_linear=True,
                retained_graft_edges=0,
                dropped_illegal_graft_edges=dropped_prefilter + dropped_lin,
                all_grafts_dropped_fallback=False,
                warnings=warnings,
            )

        # 3. Check strictly gated legacy Arch B1 Mode 2A probe (hard-off on Mode 1A!).
        allow_b1 = is_arch_b1_allowed(
            self._neural.capabilities,
            ctx.requested_mode,
            allow_legacy_mode2a_probe=(
                self._cfg.allow_legacy_arch_b1_probe or ctx.allow_legacy_arch_b1_probe
            ),
        )
        neural_tree = self._neural.propose_block(ctx, budget)
        if allow_b1:
            self._active_by_slot[ctx.slot_id] = [self._neural.capabilities.backend]
            return ComposedDraftPlan(
                arch=HybridArchitecture.ARCH_B1_LEGACY_MODE2A_PROBE,
                tree=neural_tree,
                neural_invoked=True,
                kv_ring_tax_ms=float(neural_tree.kv_ring_tax_ms),
                gaad_tokens=gaad_legal,
                grammar_fallback_linear=False,
                retained_graft_edges=0,
                dropped_illegal_graft_edges=dropped_prefilter,
                all_grafts_dropped_fallback=False,
                warnings=warnings,
            )

        # 4. Arch A: Graft-Splice Tree enforcing is_graft_det=1 + pre-intersection with L_u!
        if self._cfg.enable_arch_a and (chains or mask_fn is not None):
            # Pass raw (unfiltered) chains? Already pre-intersected above; pass legal chains
            # so build_arch_a_graft_splice_tree re-verifies DAG/node invariants + neural nodes.
            graft_res = build_arch_a_graft_splice_tree(
                ctx.prefix_tokens,
                neural_tree,
                chains,
                mask_fn=mask_fn,
                max_tree_nodes=max_nodes,
            )
            validate_graft_tree_invariants(
                ctx.prefix_tokens, graft_res.tree, mask_fn=mask_fn, max_tree_nodes=max_nodes
            )
            used_sources = [self._neural.capabilities.backend, *(s for s, _ in chains)]
            self._active_by_slot[ctx.slot_id] = used_sources
            arch = (
                HybridArchitecture.ARCH_A_GRAFT_SPLICE
                if graft_res.retained_graft_edges > 0
                else HybridArchitecture.NEURAL_ONLY
            )
            return ComposedDraftPlan(
                arch=arch,
                tree=graft_res.tree,
                neural_invoked=True,
                kv_ring_tax_ms=float(graft_res.tree.kv_ring_tax_ms),
                gaad_tokens=gaad_legal,
                grammar_fallback_linear=False,
                retained_graft_edges=graft_res.retained_graft_edges,
                dropped_illegal_graft_edges=dropped_prefilter + graft_res.dropped_illegal_graft_edges,
                all_grafts_dropped_fallback=(
                    graft_res.all_grafts_dropped_fallback
                    or (dropped_prefilter > 0 and graft_res.retained_graft_edges == 0)
                ),
                warnings=[*warnings, *graft_res.warnings],
            )

        self._active_by_slot[ctx.slot_id] = [self._neural.capabilities.backend]
        return ComposedDraftPlan(
            arch=HybridArchitecture.NEURAL_ONLY,
            tree=neural_tree,
            neural_invoked=True,
            kv_ring_tax_ms=float(neural_tree.kv_ring_tax_ms),
            gaad_tokens=gaad_legal,
            grammar_fallback_linear=False,
            retained_graft_edges=0,
            dropped_illegal_graft_edges=dropped_prefilter,
            all_grafts_dropped_fallback=(dropped_prefilter > 0),
            warnings=warnings,
        )

    def commit_accepted(
        self,
        slot_id: int,
        accepted_tokens: Sequence[int],
        rejected_token: int | None = None,
    ) -> None:
        """Advance neural and suffix index states strictly on accepted tokens."""
        self._neural.commit_accepted(slot_id, accepted_tokens, rejected_token)
        if self._sam is not None:
            self._sam.commit_accepted(slot_id, accepted_tokens, rejected_token)
        if self._sa is not None:
            self._sa.commit_accepted(slot_id, accepted_tokens, rejected_token)
        if self._bpe is not None:
            self._bpe.commit_accepted(slot_id, accepted_tokens, rejected_token)

    def reset_slot(self, slot_id: int) -> None:
        """Reset all per-slot state across neural and deterministic drafters."""
        self._active_by_slot.pop(slot_id, None)
        self._neural.reset_slot(slot_id)
        if self._sam is not None:
            self._sam.reset_slot(slot_id)
        if self._sa is not None:
            self._sa.reset_slot(slot_id)
        if self._bpe is not None:
            self._bpe.reset_slot(slot_id)
