# SPDX-License-Identifier: Apache-2.0
"""Shared verification with request-local Lightning MTP acceptance and history."""

from __future__ import annotations

import contextlib
import copy
import logging
import time
from collections import defaultdict

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList

# Text-only distributed ranks can run without mlx-vlm installed.
try:
    from mlx_vlm.models import cache as vlm_cache
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction
except ImportError:
    vlm_cache = None
    SpeculativeCacheTransaction = ()

from . import batch_generator as bg
from . import batched_head

logger = logging.getLogger(__name__)


def _supports_batch_rollback(cache):
    if type(cache) is CacheList or (
        vlm_cache is not None and type(cache) is vlm_cache.CacheList
    ):
        return all(_supports_batch_rollback(part) for part in cache.caches)
    return (
        type(cache) in (ArraysCache, BatchKVCache)
        or (
            vlm_cache is not None
            and type(cache) in (vlm_cache.ArraysCache, vlm_cache.BatchKVCache)
        )
        or getattr(type(cache), "_omlx_mtp_batch_rollback_cache", False)
        # Quantized batch caches trim each row in place (_ragged_trim_rows).
        or getattr(type(cache), "_omlx_ragged_trim", False)
    )


def _cache_leaves(caches):
    """Leaf caches of a prompt cache list (CacheList parts flattened)."""
    leaves, stack = [], list(caches)
    while stack:
        entry = stack.pop()
        if entry is None:
            continue
        subs = getattr(entry, "caches", None)
        if subs is not None:
            stack.extend(subs)
        else:
            leaves.append(entry)
    return leaves


def _ragged_mixed_with_plain_kv(caches):
    """Whether ragged-trim caches sit next to a plain batch KV cache.

    The model builds one mask for all attention layers, so both kinds must end
    each row at the same column (``turboquant_skip_last`` makes every batch mixed).
    """
    leaves = _cache_leaves(caches)
    ragged = any(getattr(type(c), "_omlx_ragged_trim", False) for c in leaves)
    plain_kv = any(
        type(c) is BatchKVCache
        or (vlm_cache is not None and type(c) is vlm_cache.BatchKVCache)
        for c in leaves
    )
    return ragged and plain_kv


def _mixed_row_ends(leaf):
    """Each row's written end in one attention layer of a mixed batch, or None.

    A plain layer with a deferred tail ends row ``r`` at ``_idx - tail[r]``.
    """
    if getattr(type(leaf), "_omlx_ragged_trim", False):
        return tuple(leaf._ends())
    if type(leaf) is BatchKVCache or (
        vlm_cache is not None and type(leaf) is vlm_cache.BatchKVCache
    ):
        end = int(leaf._idx)
        tail = getattr(leaf, "__dict__", {}).get("_omlx_tail")
        if tail and any(tail):
            return tuple(end - t for t in tail)
        rows = getattr(leaf, "offset", None)
        count = int(rows.shape[0]) if hasattr(rows, "shape") and rows.ndim else 1
        return tuple([end] * count)
    return None


def _mixed_rows_agree(caches) -> bool:
    """Whether every attention layer of a mixed batch ends each row at the
    same column, so the one mask the model builds fits all of them."""
    layouts = set()
    for leaf in _cache_leaves(caches):
        ends = _mixed_row_ends(leaf)
        if ends is not None:
            layouts.add(ends)
            if len(layouts) > 1:
                return False
    return True


def _align_mixed_rows_if_needed(caches) -> bool:
    """Realign a mixed batch only when its layers disagree on the row ends.

    They disagree after the plain layer realigns its deferred tail.
    """
    if _mixed_rows_agree(caches):
        _trim_common_tail(caches)
        return False
    _align_mixed_rows(caches)
    return True


def _trim_common_tail(caches) -> None:
    """Drop the deferred-tail columns every row shares.

    The plain bank then ends at the longest row, as wide as the quantized layers.
    """
    for leaf in _cache_leaves(caches):
        tail = getattr(leaf, "__dict__", {}).get("_omlx_tail")
        if not tail:
            continue
        common = min(tail)
        if common <= 0:
            continue
        leaf._idx = int(leaf._idx) - common
        rest = [t - common for t in tail]
        if any(rest):
            leaf.__dict__["_omlx_tail"] = rest
        else:
            leaf.__dict__.pop("_omlx_tail", None)


def _align_mixed_rows(caches):
    """End every row at the last column again, in every attention layer."""
    deferred = None
    for leaf in _cache_leaves(caches):
        if getattr(type(leaf), "_omlx_ragged_trim", False):
            align = getattr(leaf, "_align_row_ends", None)
            if callable(align):
                align()
        elif getattr(leaf, "__dict__", {}).get("_omlx_tail"):
            if deferred is None:
                from .. import qwen35_deferred_realign as deferred
            deferred.realign(leaf)


@contextlib.contextmanager
def _ragged_trim_rows(cache, accepted, depth):
    """Trim each row of the ragged-trim caches to ``accepted[b] + 1`` kept tokens.

    They read as speculating meanwhile, so the model's own rollback skips them.
    """
    leaves = [
        entry
        for entry in _cache_leaves(cache)
        if getattr(type(entry), "_omlx_ragged_trim", False)
        and not getattr(entry, "is_speculating", False)
    ]
    drops = [max(0, int(depth) - int(a)) for a in accepted]
    for entry in leaves:
        entry.trim_rows(drops)
        entry.is_speculating = True
    try:
        yield
    finally:
        for entry in leaves:
            entry.__dict__.pop("is_speculating", None)


def _independent_verify(model):
    """These backbones keep a singleton-only context for the draft head."""
    for host in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        if host is None:
            continue
        if getattr(host, "_omlx_mtp_independent_verify", False):
            return True
    return False


def advance(batch, batch_state):
    """Advance empty row queues, sharing equal-depth target verification.

    Models with vector rollback keep the complete target cache in place.
    Other models use a private view per distinct accepted length and their
    existing scalar rollback contract, including QSA caches.
    Sampling, processors and head caches always belong to an individual UID.
    """
    states = [batch_state.states[uid] for uid in batch.uids]
    if (
        len(states) > 1
        and not _independent_verify(batch.model)
        and all(
            state.chain
            and not state.queue
            and state.next_main is not None
            and state.drafts is not None
            for state in states
        )
        and len({int(state.drafts.shape[0]) for state in states}) == 1
    ):
        # The complete batch already has the required row order and padding.
        # Keep it intact until acceptance determines each committed cache.
        rows = [
            (
                index,
                bg._make_row_batch(
                    batch, index, prompt_cache=batch.prompt_cache, state=state
                ),
                state,
            )
            for index, state in enumerate(states)
        ]
        replacements = {}
        retained = _advance_group(
            batch,
            int(states[0].drafts.shape[0]),
            rows,
            replacements,
            cache=batch.prompt_cache,
        )
        if not retained:
            bg._replace_cache_rows(batch, replacements)
        return

    batched_head.flush(batch_state)
    groups = defaultdict(list)
    replacements = {}
    host = _row_verify_host(batch.model)
    limit = bg._shared_verify_width(batch.model) if host is not None else 0
    together = set()
    if limit and len(states) > 1:
        # Wave 28: Batched PCTree verification for B >= 2 embedded DSpark cohorts.
        from . import pctree as _pctree

        if (
            _pctree.batch_pctree_enabled()
            and callable(getattr(host, "mtp_verify_trees", None))
        ):
            # Include BOTH batched PCTree drafts (tuple), B=1 PCTreeDrafts (e.g. a request that
            # finished prefill alone and is joining the cohort!), AND equal-or-longer linear/copy
            # drafts so NO request ever gets stranded in a serial B=1 forward (+35ms penalty!).
            tree_candidates = [
                index
                for index, state in enumerate(states)
                if (
                    not state.queue
                    and state.chain
                    and state.next_main is not None
                    and (
                        state.draft_tree is not None
                        or (state.drafts is not None and int(state.drafts.shape[0]) >= 1)
                    )
                )
            ]
            has_any_tree = any(states[i].draft_tree is not None for i in tree_candidates)
            if (
                has_any_tree
                and _pctree.batch_pctree_min_b()
                <= len(tree_candidates)
                <= _pctree.batch_pctree_max_b()
            ):
                budget = _pctree.batch_pctree_budget(len(tree_candidates), max_verify_rows=limit)
                # MEDIUM #10: Check zero-copy row cache view (and native host capability)
                # BEFORE extracting `_make_row_batch` for every candidate!
                _in_place_chk, _direct_chk = _direct_row_caches_if_inplace(
                    batch, tree_candidates
                )
                _trees_ok = False
                if _in_place_chk:
                    _trees_ok = bg._host_mtp_verify_trees_ok(host, _direct_chk, budget)
                else:
                    _native_m41_fn = getattr(host, "_native_m41_loaded", None)
                    if callable(_native_m41_fn) and _native_m41_fn() is not None:
                        _trees_ok = False
                    else:
                        _chk_caches = [
                            bg._make_row_batch(batch, idx, state=states[idx]).prompt_cache
                            for idx in tree_candidates
                        ]
                        _trees_ok = bg._host_mtp_verify_trees_ok(host, _chk_caches, budget)
                if _trees_ok:
                    tree_members = [
                        i
                        for i in tree_candidates
                        if states[i].draft_tree is not None
                        or int(states[i].drafts.shape[0]) >= budget - 1
                    ]
                    per_forward = max(1, limit // budget)
                    for start in range(0, len(tree_members), per_forward):
                        chunk = tree_members[start : start + per_forward]
                        if len(chunk) > 1 and _verify_trees_together(
                            batch, batch_state, host, chunk, budget, replacements
                        ):
                            together.update(chunk)
        # Each request verifies its own block, but blocks of one width share a forward.
        by_width = defaultdict(list)
        for index, state in enumerate(states):
            if (
                index not in together
                and not state.queue
                and state.chain
                and state.next_main is not None
                and state.drafts is not None
            ):
                by_width[int(state.drafts.shape[0])].append(index)
        for width, members in by_width.items():
            per_forward = max(1, limit // (width + 1))
            for start in range(0, len(members), per_forward):
                chunk = members[start : start + per_forward]
                if len(chunk) > 1 and _verify_rows_together(batch, batch_state, host, chunk, replacements):
                    together.update(chunk)
    for index, uid in enumerate(batch.uids):
        state = batch_state.states[uid]
        if state.queue or index in together:
            continue
        row = bg._make_row_batch(batch, index, state=state)
        if not state.chain or _independent_verify(batch.model):
            bg._set_singleton_mrope_delta(row)
            bg._run_verify_cycle(row, state)
            replacements[index] = row.prompt_cache
            batch._token_context[index] = row._token_context[0]
            continue
        if state.next_main is None or state.drafts is None:
            raise bg._MtpStepFallback(f"missing draft state for uid={uid}")
        groups[int(state.drafts.shape[0])].append((index, row, state))

    for depth, rows in groups.items():
        _advance_group(batch, depth, rows, replacements)

    bg._replace_cache_rows(batch, replacements)


def _row_verify_host(model):
    """The model object that verifies several requests' blocks in one forward while
    keeping each request's own cache and rollback (mtp_verify_rows), or None."""
    if not _independent_verify(model):
        return None
    for host in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        if host is not None and callable(getattr(host, "mtp_verify_rows", None)):
            return host
    return None


def _direct_row_caches_if_inplace(batch, indices):
    """Return `(True, [row_cache_0, ...])` when `batch.prompt_cache` is row-backed
    (DeepseekV41Cache._rows) and can be mutated directly in place with zero extract/merge."""
    pc = getattr(batch, "prompt_cache", None)
    if not pc:
        return False, None
    for item in pc:
        rows_attr = getattr(item, "_rows", None)
        if rows_attr is None or getattr(item, "_len", None) is not None:
            return False, None
    return True, [[item._rows[idx] for item in pc] for idx in indices]


def _verify_trees_together(batch, batch_state, host, indices, budget, replacements):
    """Wave 28/30: One batched branch-aware PCTree verify forward + single-sync lossless
    verification + DSpark overlap + zero-copy in-place tree commit for B >= 2 requests."""
    import os
    from copy import copy

    from . import pctree as _pctree

    in_place, direct_caches = _direct_row_caches_if_inplace(batch, indices)
    if in_place:
        rows = [
            (
                index,
                bg._make_row_batch(
                    batch,
                    index,
                    prompt_cache=direct_caches[k_i],
                    state=batch_state.states[batch.uids[index]],
                ),
            )
            for k_i, index in enumerate(indices)
        ]
    else:
        rows = [
            (index, bg._make_row_batch(batch, index, state=batch_state.states[batch.uids[index]]))
            for index in indices
        ]
    states = [batch_state.states[batch.uids[index]] for index in indices]
    orig_caches = [row.prompt_cache for _, row in rows]
    caches = orig_caches
    if not host.mtp_verify_trees_ok(caches, budget):
        return False
    if any(bg._proc_list(row) is not None for _, row in rows):
        return False

    prof_phase = os.environ.get("OMLX_V41_PHASE_PROFILE") == "1"
    started = time.perf_counter()

    # Single host sync to materialize root tokens (or zero-sync host mirror) and tree plans.
    if all(getattr(s, "_next_main_ref", None) is s.next_main for s in states):
        root_toks = [s._next_main_int for s in states]
    else:
        root_toks = mx.concatenate([s.next_main.reshape(1) for s in states]).tolist()
    b_cnt = len(rows)
    use_waterfill = (
        _pctree.waterfill_tree_enabled()
        and b_cnt >= 2
        and all(isinstance(st.draft_tree, tuple) for st in states)
    )
    if use_waterfill:
        wf_max_r = _pctree.waterfill_max_r(b_cnt)
        wf_min_r = _pctree.waterfill_min_r(b_cnt)
        wf_tot_b = _pctree.waterfill_total_budget(b_cnt, b_cnt * budget)
        plans = _pctree.materialize_pctree_batch_waterfill(
            [st.draft_tree for st in states],
            [int(rt) for rt in root_toks],
            total_budget=wf_tot_b,
            min_r=wf_min_r,
            max_r=wf_max_r,
        )
        if len(plans) != b_cnt or any(len(p.token_ids) < 1 for p in plans):
            return False
    else:
        plans = []
        for r_i, (state, root_tok) in enumerate(zip(states, root_toks)):
            dt = state.draft_tree
            if isinstance(dt, tuple):
                bd, bd_row = dt
                plan = _pctree.materialize_pctree_batch_row(bd, bd_row, int(root_tok), budget=budget)
            elif dt is not None:
                plan = _pctree.materialize_pctree(
                    dt, int(root_tok), budget=budget, use_conf_budget=False
                )
            else:
                # Linear/copy draft joining a tree cohort: wrap as exact linear PCTreePlan (one-hot q).
                d_ids = [int(t) for t in state.drafts[: budget - 1].tolist()]
                if len(d_ids) != budget - 1:
                    return False
                t_ids = tuple([int(root_tok)] + d_ids)
                pars = tuple([-1] + list(range(budget - 1)))
                deps = tuple(range(budget))
                chs = tuple((j + 1,) if j + 1 < budget else () for j in range(budget))
                ancs = tuple(tuple(range(j + 1)) for j in range(budget))
                plan = _pctree.PCTreePlan(
                    token_ids=t_ids,
                    parents=pars,
                    depths=deps,
                    children=chs,
                    ancestors=ancs,
                    joint_lps=(0.0,) * budget,
                    node_q=None,
                )
            if len(plan.token_ids) != budget:
                return False
            plans.append(plan)

    r_ns = [len(p.token_ids) for p in plans]
    r_offs = []
    tot_nodes = 0
    for ri in r_ns:
        r_offs.append(tot_nodes)
        tot_nodes += ri
    is_hetero = any(ri != r_ns[0] for ri in r_ns)
    if is_hetero and not host.mtp_verify_trees_ok(caches, r_ns):
        return False

    for state in states:
        state.draft_tree = None
        state.draft_confs = None

    if is_hetero:
        inputs = mx.array([[tok for plan in plans for tok in plan.token_ids]], dtype=mx.uint32)
    else:
        inputs = mx.array([plan.token_ids for plan in plans], dtype=mx.uint32)
    parents_list = [plan.parents for plan in plans]
    depths_list = [plan.depths for plan in plans]
    t_after_mat = time.perf_counter() if prof_phase else 0.0

    all_greedy = all(bg._is_greedy(row) for _, row in rows)
    all_stoch = all(not bg._is_greedy(row) for _, row in rows)
    samplers = [bg._resolve_sampler(row) for _, row in rows] if all_stoch else None

    # Wave 33B: Zero-scatter shortlist nucleus verify — skip full-vocab FP32 cast_scatter
    # (33 MB write) + fast_nucleus_support_from_logits (33 MB read) when all B requests share
    # an eligible nucleus sampler and none need full logprobs. 100% exact certificate + lazy
    # per-row fallback!
    sl_nuc_ctx = None
    sl_head_mod = None
    use_zero_scatter = False
    if (
        all_stoch
        and samplers
        and mx.default_device() != mx.cpu
        and getattr(getattr(host, "head", None), "weight", None) is not None
        and not any(bg._uid_needs_logprobs(batch.model, st.uid) for st in states)
    ):
        s0_pre = samplers[0]
        k0_pre = getattr(s0_pre, "_mtp_batch_sampling_key", None)
        hw = host.head.weight
        v_est = int(hw.shape[0]) if getattr(hw, "ndim", 0) == 2 else 0
        tk_pre = int(getattr(s0_pre, "top_k", 0) or 0)
        if (
            v_est >= 4096
            and 0 <= tk_pre <= 512
            and bg._nucleus_verify_eligible(s0_pre, v_est)
            and all(
                (s is s0_pre)
                or (k0_pre is not None and getattr(s, "_mtp_batch_sampling_key", None) == k0_pre)
                for s in samplers
            )
        ):
            try:
                from omlx.patches.deepseek_v41 import head as _v41_head

                if _v41_head.zero_scatter_nucleus_enabled() and _v41_head.shortlist_head_mode() == "shortlist":
                    sl_head_mod = _v41_head
                    use_zero_scatter = True
            except Exception:
                use_zero_scatter = False

    use_zero_scatter_greedy = False
    if (
        all_greedy
        and mx.default_device() != mx.cpu
        and getattr(getattr(host, "head", None), "weight", None) is not None
        and not any(bg._uid_needs_logprobs(batch.model, st.uid) for st in states)
    ):
        try:
            from omlx.patches.deepseek_v41 import head as _v41_head

            if (
                _v41_head.shortlist_head_mode() == "shortlist"
                and _v41_head.fast_head_tail_enabled()
                and callable(getattr(_v41_head, "project_logits_shortlist_greedy", None))
            ):
                sl_head_mod = _v41_head
                use_zero_scatter_greedy = True
        except Exception:
            use_zero_scatter_greedy = False

    logits = None
    greedy_targets_mx = None
    _vt_kw = {"tree_r_ns": r_ns} if is_hetero else {}
    if use_zero_scatter:
        try:
            x_norm, hidden, caches = host.mtp_verify_trees(
                inputs, caches, parents_list, depths_list, skip_logits=True, **_vt_kw
            )
        except TypeError:
            use_zero_scatter = False
            logits, hidden, caches = host.mtp_verify_trees(inputs, caches, parents_list, depths_list, **_vt_kw)
        else:
            s0 = samplers[0]
            sl_res = sl_head_mod.project_logits_shortlist_nucleus(
                x_norm,
                host.head.weight,
                float(getattr(s0, "top_p", 0.0) or 0.0),
                float(s0.temp),
                top_k=int(getattr(s0, "top_k", 0) or 0),
            )
            if sl_res is not None:
                sl_nuc_ctx = sl_res
            else:
                logits = sl_head_mod.project_logits(x_norm, host.head.weight)
                use_zero_scatter = False
    elif use_zero_scatter_greedy:
        try:
            x_norm, hidden, caches = host.mtp_verify_trees(
                inputs, caches, parents_list, depths_list, skip_logits=True, **_vt_kw
            )
        except TypeError:
            use_zero_scatter_greedy = False
            logits, hidden, caches = host.mtp_verify_trees(inputs, caches, parents_list, depths_list, **_vt_kw)
        else:
            g_res = sl_head_mod.project_logits_shortlist_greedy(x_norm, host.head.weight)
            if g_res is not None:
                greedy_targets_mx = g_res
            else:
                logits = sl_head_mod.project_logits(x_norm, host.head.weight)
                use_zero_scatter_greedy = False
    else:
        logits, hidden, caches = host.mtp_verify_trees(inputs, caches, parents_list, depths_list, **_vt_kw)
    t_after_fwd = time.perf_counter() if prof_phase else 0.0

    v_cnt = int(host.head.weight.shape[0]) if (sl_nuc_ctx is not None or greedy_targets_mx is not None) else int(logits.shape[-1])
    tree_results = None
    precomputed_lps = None

    if all_greedy:
        if greedy_targets_mx is not None:
            tree_results = _pctree.verify_pctree_greedy_targets_batch(greedy_targets_mx, plans)
        else:
            tree_results = _pctree.verify_pctree_greedy_batch(logits, plans)
    elif all_stoch:
        if sl_nuc_ctx is not None:
            s_ids, s_logp, s_exact, sl_fallback_ctx = sl_nuc_ctx
            tree_results = _pctree.verify_pctree_stochastic_sparse_batch(
                s_ids, s_logp, s_exact, plans
            )
        else:
            s0 = samplers[0]
            k0 = getattr(s0, "_mtp_batch_sampling_key", None)
            same_nucleus = (
                bg._nucleus_verify_eligible(s0, v_cnt)
                and all(
                    (s is s0)
                    or (k0 is not None and getattr(s, "_mtp_batch_sampling_key", None) == k0)
                    for s in samplers
                )
                and mx.default_device() != mx.cpu
                and v_cnt >= 4096
            )
            if same_nucleus:
                from omlx.utils.sampling import (
                    _fast_top_p_enabled,
                    fast_nucleus_support_from_logits,
                )

                if _fast_top_p_enabled():
                    s_ids, s_logp, s_exact = fast_nucleus_support_from_logits(
                        logits.reshape(tot_nodes, v_cnt),
                        float(getattr(s0, "top_p", 0.0) or 0.0),
                        float(s0.temp),
                        top_k=int(getattr(s0, "top_k", 0) or 0),
                    )
                    tree_results = _pctree.verify_pctree_stochastic_sparse_batch(
                        s_ids, s_logp, s_exact, plans
                    )
        if tree_results is None:
            tree_results = [None] * b_cnt
        n_zs_fb = 0
        for i in range(b_cnt):
            if tree_results[i] is not None:
                continue
            if sl_nuc_ctx is not None:
                n_zs_fb += 1
            if logits is not None:
                r_logits = logits[0, r_offs[i] : r_offs[i] + r_ns[i]] if is_hetero else logits[i]
            else:
                raise RuntimeError(
                    "Lossy shortlist head materialization was removed in v3 Pillar 7; "
                    "exact full-vocabulary logits are required."
                )
            r_lp = r_logits - mx.logsumexp(r_logits, axis=-1, keepdims=True)
            if precomputed_lps is None:
                precomputed_lps = [None] * b_cnt
            precomputed_lps[i] = r_lp
            sampler = samplers[i]
            accept_lp_fn = getattr(sampler, "_mtp_accept_lp", None)
            sampling_logits = getattr(sampler, "_mtp_sampling_logits", None)
            if accept_lp_fn is not None:
                accept_rows = accept_lp_fn(r_lp)
            elif sampling_logits is None:
                accept_rows = bg._accept_lp_for(sampler, r_lp)
            else:
                filtered = sampling_logits(r_lp)
                density = filtered.astype(mx.float32)
                accept_rows = density - mx.logsumexp(density, axis=-1, keepdims=True)
            tree_results[i] = _pctree.verify_pctree_stochastic(accept_rows, plans[i])
    else:
        tree_results = []
        precomputed_lps = [None] * b_cnt
        for i, (_, row) in enumerate(rows):
            r_logits = logits[0, r_offs[i] : r_offs[i] + r_ns[i]] if is_hetero else logits[i]
            if bg._is_greedy(row):
                tree_results.append(_pctree.verify_pctree_greedy(r_logits, plans[i]))
            else:
                r_lp = r_logits - mx.logsumexp(r_logits, axis=-1, keepdims=True)
                precomputed_lps[i] = r_lp
                sampler = bg._resolve_sampler(row)
                accept_rows = bg._accept_lp_for(sampler, r_lp)
                tree_results.append(_pctree.verify_pctree_stochastic(accept_rows, plans[i]))

    t_after_acc = time.perf_counter() if prof_phase else 0.0
    verify_ms = (time.perf_counter() - started) * 1000.0 / b_cnt
    jobs = []
    defer_commits = []
    defer_post = []
    tot_acc = 0

    for i, ((index, row), state, cache, plan, tres) in enumerate(
        zip(rows, states, caches, plans, tree_results)
    ):
        row.prompt_cache = cache
        win_nodes, emit_last_id, emit_last_node = tres
        m = len(win_nodes) - 1
        draft_ids = [int(plan.token_ids[v]) for v in win_nodes[1:]]

        align = int(getattr(row.model, "_omlx_mtp_commit_align", 0) or 0)
        if align > 0:
            emitted = len(row.tokens[0])
            to_boundary = ((emitted // align) + 1) * align - emitted
            if 0 < to_boundary < m:
                m = to_boundary
                win_nodes = win_nodes[: m + 1]
                emit_last_id = draft_ids[m]
                emit_last_node = win_nodes[m]

        remaining = row.max_tokens[0] - row._num_tokens[0]
        limit_rem = max(0, remaining - 1)
        matcher = copy(row._matchers[0])
        for j, token in enumerate(draft_ids[:m] + [emit_last_id]):
            if matcher.advance(token):
                limit_rem = min(limit_rem, j)
                break
        if limit_rem < m:
            m = limit_rem
            win_nodes = win_nodes[: m + 1]
            emit_last_id = draft_ids[m]
            emit_last_node = win_nodes[m]

        tot_acc += m
        h_row_i = hidden[0:1, r_offs[i] : r_offs[i] + r_ns[i]] if is_hetero else hidden[i : i + 1]
        if all(int(win_nodes[j]) == j for j in range(m + 1)):
            hidden_rows = h_row_i[:, : m + 1]
        else:
            win_mx = mx.array(win_nodes, dtype=mx.int32)
            hidden_rows = mx.take(h_row_i, win_mx, axis=1)
        committed_ids = [int(d) for d in draft_ids[:m]] + [int(emit_last_id)]
        committed = mx.array(committed_ids, dtype=mx.uint32)
        next_m = committed[-1:]
        state.next_main = next_m
        state._next_main_ref = next_m
        state._next_main_int = int(emit_last_id)
        state.copy_drafts = False
        jobs.append((row, state, hidden_rows, committed, None, committed_ids))
        defer_commits.append((cache, win_nodes, state))
        defer_post.append((i, index, row, state, cache, plan, win_nodes, draft_ids, m, emit_last_id, emit_last_node))

    t_after_prep = time.perf_counter() if prof_phase else 0.0
    # Launch batched DSpark + next PCTree on GPU FIRST, then run stats/queue + B*40L tree
    # cache commits on CPU in parallel with GPU DSpark execution!
    if jobs:
        bg._dspark_draft_jobs(jobs)
    t_after_draft = time.perf_counter() if prof_phase else 0.0

    for i, index, row, state, cache, plan, win_nodes, draft_ids, m, emit_last_id, emit_last_node in defer_post:
        bg._set_singleton_mrope_delta(row)
        row_want_lp = bg._uid_needs_logprobs(batch.model, state.uid)
        row_logits = (
            (logits[0, r_offs[i] : r_offs[i] + r_ns[i]] if is_hetero else logits[i])
            if logits is not None
            else None
        ) if row_want_lp else None
        row_pre_lp = (None if precomputed_lps is None else precomputed_lps[i]) if row_want_lp else None

        def _row_lp(node_idx: int, _rl=row_logits, _pl=row_pre_lp, _w=row_want_lp):
            if not _w:
                return None
            if _pl is not None:
                return _pl[node_idx]
            r1 = _rl[node_idx : node_idx + 1]
            return (r1 - mx.logsumexp(r1, axis=-1, keepdims=True)).squeeze(0)

        state.stats.backbone_ms += verify_ms
        state.stats.cycles += 1
        max_d = max(plan.depths) if plan.depths else 1
        if len(state.stats.depth_drafted) < max_d:
            pad = max_d - len(state.stats.depth_drafted)
            state.stats.depth_drafted.extend([0] * pad)
            state.stats.depth_accepted.extend([0] * pad)
        for j in range(max_d):
            state.stats.depth_drafted[j] += 1
            if j < m:
                state.stats.depth_accepted[j] += 1
            else:
                break
        state.stats.accepts += m
        is_leaf_bonus = m > 0 and len(plan.children[win_nodes[-1]]) == 0
        if not is_leaf_bonus:
            state.stats.rejects += 1

        for j in range(m):
            state.queue.append((int(draft_ids[j]), _row_lp(win_nodes[j]), "draft"))
        state.queue.append(
            (int(emit_last_id), _row_lp(emit_last_node), "bonus" if is_leaf_bonus else "verify")
        )
        if not in_place or cache is not orig_caches[i]:
            replacements[index] = cache
        batch._token_context[index] = row._token_context[0]

    t_rb_post = time.perf_counter() if prof_phase else 0.0
    commit_states = []
    if len(defer_commits) >= 2 and hasattr(host, "mtp_tree_commit_batch"):
        rb_t0 = time.perf_counter()
        ok_cm = host.mtp_tree_commit_batch(
            [cm_c for cm_c, _, _ in defer_commits],
            [cm_w for _, cm_w, _ in defer_commits],
            defer_eval=True,
            commit_arrays=commit_states,
        )
        if not ok_cm:
            raise bg._MtpStepFallback("cache layer rejects batched tree commit")
        per_req_ms = (time.perf_counter() - rb_t0) * 1000.0 / float(len(defer_commits))
        for _, _, cm_state in defer_commits:
            cm_state.stats.cache_ops_ms += per_req_ms
    else:
        for cm_cache, cm_win, cm_state in defer_commits:
            rb_t0 = time.perf_counter()
            try:
                ok_cm = host.mtp_tree_commit(
                    cm_cache, cm_win, defer_eval=True, commit_arrays=commit_states
                )
            except TypeError:
                ok_cm = host.mtp_tree_commit(cm_cache, cm_win, defer_eval=True)
                commit_states.extend(item.state for item in cm_cache)
            if not ok_cm:
                raise bg._MtpStepFallback("cache layer rejects batched tree commit")
            cm_state.stats.cache_ops_ms += (time.perf_counter() - rb_t0) * 1000.0
    t_rb_cm = time.perf_counter() if prof_phase else 0.0
    if in_place:
        for outer_item in batch.prompt_cache:
            outer_item._dense = None
    if commit_states:
        mx.async_eval(commit_states)
    t_after_rb = time.perf_counter() if prof_phase else 0.0
    if prof_phase:
        t_end = time.perf_counter()
        logger.info(
            "V41_PHASE_PROFILE B=%d R=%d TREE acc=%.2f mat_wait=%.2fms fwd_build=%.2fms sync_acc=%.2fms prep=%.2fms draft_launch=%.2fms rb_cpu=%.2fms(p=%.2f,cm=%.2f,ae=%.2f,n=%d) tot=%.2fms zs=%d fb=%d",
            b_cnt,
            budget,
            (tot_acc + b_cnt) / float(b_cnt),
            (t_after_mat - started) * 1000.0,
            (t_after_fwd - t_after_mat) * 1000.0,
            (t_after_acc - t_after_fwd) * 1000.0,
            (t_after_prep - t_after_acc) * 1000.0,
            (t_after_draft - t_after_prep) * 1000.0,
            (t_after_rb - t_after_draft) * 1000.0,
            (t_rb_post - t_after_draft) * 1000.0,
            (t_rb_cm - t_rb_post) * 1000.0,
            (t_after_rb - t_rb_cm) * 1000.0,
            len(commit_states),
            (t_end - started) * 1000.0,
            1 if sl_nuc_ctx is not None else 0,
            n_zs_fb if all_stoch else 0,
        )
    return True


def _verify_rows_together(batch, batch_state, host, indices, replacements):
    """One verify forward for the requests at `indices` (equal draft widths), then
    each request's own acceptance, rollback and next draft. False leaves them to the
    per-request path."""
    import os

    in_place, direct_caches = _direct_row_caches_if_inplace(batch, indices)
    if in_place:
        rows = [
            (
                index,
                bg._make_row_batch(
                    batch,
                    index,
                    prompt_cache=direct_caches[k_i],
                    state=batch_state.states[batch.uids[index]],
                ),
            )
            for k_i, index in enumerate(indices)
        ]
    else:
        rows = [
            (index, bg._make_row_batch(batch, index, state=batch_state.states[batch.uids[index]]))
            for index in indices
        ]
    states = [batch_state.states[batch.uids[index]] for index in indices]
    width = int(states[0].drafts.shape[0]) + 1
    depth = width - 1
    orig_caches = [row.prompt_cache for _, row in rows]
    caches = orig_caches
    if not host.mtp_verify_rows_ok(caches, width):
        return False
    inputs = mx.stack(
        [mx.concatenate([state.next_main, state.drafts]) for state in states]
    )
    prof_phase = os.environ.get("OMLX_V41_PHASE_PROFILE") == "1"
    started = time.perf_counter()
    logits, hidden, caches = host.mtp_verify_rows(inputs, caches)
    t_after_fwd = time.perf_counter() if prof_phase else 0.0

    # Wave 12: Batched single-sync verification (mirrors _advance_group) so B=4/B=8
    # independent-verify models (DeepSeek-V4.1) resolve all B rows in ONE host sync
    # instead of B serial _logprobs + fast_nucleus_support + .tolist() round-trips.
    greedy_results = None
    stochastic_results = None
    precomputed_lps = None
    is_cluster = bg._cluster_mtp(batch.model) is not None
    if depth > 0 and not is_cluster and logits is not None:
        if all(bg._is_greedy(row) and bg._proc_list(row) is None for _, row in rows):
            targets = bg._greedy_targets(logits)
            drafts = inputs[:, 1:].astype(mx.int32)
            matches = (targets[:, :-1] == drafts).astype(mx.int32)
            accepted = mx.cumprod(matches, axis=1).sum(axis=1, keepdims=True)
            greedy_results = mx.concatenate([accepted, targets, drafts], axis=1).tolist()
        elif all(
            not bg._is_greedy(row) and bg._proc_list(row) is None for _, row in rows
        ):
            for state in states:
                if state.draft_tree is not None:
                    state.draft_tree = None
                    if not state.draft_accept_lps:
                        spine_ids = [int(t) for t in state.drafts.tolist()]
                        state.draft_accept_lps = bg._copy_draft_q(
                            spine_ids, int(logits.shape[-1])
                        )
            samplers = [bg._resolve_sampler(row) for _, row in rows]
            b_cnt, r_cnt, v_cnt = (
                int(logits.shape[0]),
                int(logits.shape[1]),
                int(logits.shape[2]),
            )
            logits_2d = logits.reshape(b_cnt * r_cnt, v_cnt)
            s0 = samplers[0]
            k0 = getattr(s0, "_mtp_batch_sampling_key", None)
            same_nucleus = (
                bg._nucleus_verify_eligible(s0, v_cnt)
                and all(
                    (s is s0)
                    or (k0 is not None and getattr(s, "_mtp_batch_sampling_key", None) == k0)
                    for s in samplers
                )
                and mx.default_device() != mx.cpu
                and v_cnt >= 4096
            )
            all_lp = None
            if same_nucleus:
                from omlx.utils.sampling import (
                    _fast_top_p_enabled,
                    fast_nucleus_support_from_logits,
                )

                if _fast_top_p_enabled():
                    nuc_ids, nuc_lp, nuc_ex = fast_nucleus_support_from_logits(
                        logits_2d,
                        float(getattr(s0, "top_p", 0.0) or 0.0),
                        float(s0.temp),
                        top_k=int(getattr(s0, "top_k", 0) or 0),
                    )
                    ids3 = nuc_ids.reshape(b_cnt, r_cnt, -1)
                    lp3 = nuc_lp.reshape(b_cnt, r_cnt, -1)
                    ex2 = nuc_ex.reshape(b_cnt, r_cnt)
                    batched_res = bg._batched_verify_on_support(ids3, lp3, ex2, states)
                    if batched_res is not None:
                        stochastic_results = batched_res.tolist()
                    else:
                        stochastic_results = mx.stack(
                            [
                                mx.concatenate(
                                    [
                                        bg._verify_on_support(
                                            ids3[index],
                                            lp3[index],
                                            state.drafts,
                                            state.draft_accept_lps,
                                        ),
                                        mx.all(ex2[index] != 0).astype(mx.int32).reshape(1),
                                    ]
                                )
                                for index, state in enumerate(states)
                            ]
                        ).tolist()
                else:
                    same_nucleus = False
            if not same_nucleus:
                all_lp = bg._logprobs(logits_2d).reshape(b_cnt, r_cnt, v_cnt)
                precomputed_lps = all_lp
                stochastic_results = mx.stack(
                    [
                        bg._verify_stochastic(
                            samplers[index],
                            all_lp[index],
                            state.drafts,
                            state.draft_accept_lps,
                        )
                        for index, state in enumerate(states)
                    ]
                ).tolist()
            stochastic_results = [
                (
                    host_r[:-1]
                    if host_r[-1]
                    else bg._settled_verify(
                        host_r,
                        samplers[index],
                        all_lp[index] if all_lp is not None else bg._logprobs(logits[index]),
                        state.drafts,
                        state.draft_accept_lps,
                    )
                )
                for index, (host_r, state) in enumerate(zip(stochastic_results, states))
            ]

    t_after_acc = time.perf_counter() if prof_phase else 0.0
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    drafter = bg._drafter_for(batch.model)
    dspark_host = bg._dspark_host(batch.model)
    dspark_dfly2_active = bool(
        dspark_host is not None and getattr(dspark_host, "dspark_dfly2_active", False)
    )
    # External block drafters and embedded DSpark both batch every row's next
    # draft in one forward (greedy or stochastic).
    jobs = (
        []
        if drafter is not None or dspark_host is not None
        else None
    )

    raw_coal = os.environ.get("OMLX_V41_COALESCE_ROLLBACK")
    coalesce_rb = (
        True
        if raw_coal is None
        else raw_coal.strip().lower() not in ("", "0", "false", "no", "off")
    )
    rollback_states = [] if coalesce_rb else None
    # W10-16 / D-0079#4: DFly2 drafts over rolled-back KV, so disable deferred rollbacks when active.
    defer_rollbacks = (
        [] if (jobs is not None and drafter is None and not dspark_dfly2_active) else None
    )
    n_taps = len(drafter.target_layer_ids) if drafter is not None else 0
    for i, ((index, row), state, cache) in enumerate(zip(rows, states, caches)):
        row.prompt_cache = cache
        bg._set_singleton_mrope_delta(row)
        row_hidden = None if hidden is None else hidden[i : i + 1]
        row_captured = None
        if drafter is not None and row_hidden is not None and n_taps > 0:
            width_h = int(row_hidden.shape[-1])
            if width_h % n_taps != 0:
                raise ValueError(
                    f"mtp_verify_rows hidden width {width_h} is not divisible by "
                    f"{n_taps} drafter target taps"
                )
            tap_width = width_h // n_taps
            row_captured = [
                row_hidden[..., t * tap_width : (t + 1) * tap_width]
                for t in range(n_taps)
            ]
        bg._run_verify_cycle_chain(
            row,
            state,
            # A verify-only cluster rank gets no hidden: it never drafts.
            verify_result=(logits[i : i + 1], row_hidden, None, row_captured),
            verify_ms=verify_ms,
            draft_jobs=jobs,
            rollback_states=rollback_states,
            defer_rollbacks=defer_rollbacks,
            greedy_result=None if greedy_results is None else greedy_results[i],
            stochastic_result=(
                None if stochastic_results is None else stochastic_results[i]
            ),
            precomputed_lp=(
                None if precomputed_lps is None else precomputed_lps[i]
            ),
        )
        if not in_place or row.prompt_cache is not orig_caches[i]:
            replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
    if in_place:
        for outer_item in batch.prompt_cache:
            outer_item._dense = None
    # Wave 26: Launch embedded DSpark batched drafting BEFORE executing B*40L backbone
    # cache rollbacks on CPU so DSpark executes on GPU in parallel with rollback graph build!
    # W10-16: Never launch ahead of _chain_rollback when dspark_dfly2_active is True.
    if jobs and drafter is None and not dspark_dfly2_active:
        bg._dspark_draft_jobs(jobs)
        t_after_draft = time.perf_counter() if prof_phase else 0.0
        if defer_rollbacks:
            for rb_model, rb_cache, rb_m, rb_k, rb_gdn, rb_state in defer_rollbacks:
                rb_t0 = time.perf_counter()
                if not bg._chain_rollback(
                    rb_model, rb_cache, rb_m, rb_k, rb_gdn, rollback_states=rollback_states
                ):
                    raise bg._MtpStepFallback("cache layer rejects chain rollback")
                rb_state.stats.cache_ops_ms += (time.perf_counter() - rb_t0) * 1000
        if rollback_states:
            mx.async_eval(rollback_states)
        t_after_rb = time.perf_counter() if prof_phase else 0.0
    else:
        if defer_rollbacks:
            for rb_model, rb_cache, rb_m, rb_k, rb_gdn, rb_state in defer_rollbacks:
                rb_t0 = time.perf_counter()
                if not bg._chain_rollback(
                    rb_model, rb_cache, rb_m, rb_k, rb_gdn, rollback_states=rollback_states
                ):
                    raise bg._MtpStepFallback("cache layer rejects chain rollback")
                rb_state.stats.cache_ops_ms += (time.perf_counter() - rb_t0) * 1000
        if rollback_states:
            mx.async_eval(rollback_states)
        t_after_draft = time.perf_counter() if prof_phase else 0.0
        if jobs:
            if drafter is None:
                bg._dspark_draft_jobs(jobs)
            else:
                drafter.draft(jobs)
        t_after_rb = time.perf_counter() if prof_phase else 0.0
    if prof_phase:
        t_end = time.perf_counter()
        logger.info(
            "V41_PHASE_PROFILE B=%d R=%d fwd_build=%.2fms sync_acc=%.2fms draft_launch=%.2fms rb_cpu=%.2fms tot=%.2fms",
            len(rows),
            width,
            (t_after_fwd - started) * 1000.0,
            (t_after_acc - t_after_fwd) * 1000.0,
            (t_after_draft - t_after_acc) * 1000.0,
            (t_after_rb - t_after_draft) * 1000.0,
            (t_end - started) * 1000.0,
        )
    return True


def _predraft_rows(drafter, rows, captured, host_arr, counts, anchors) -> bool:
    mx.async_eval(host_arr)
    items = [
        (row, state, bg._slice_captured(captured, index), counts[index], anchors[index])
        for index, (_, row, state) in enumerate(rows)
    ]
    return bool(drafter.predraft_batch(items))


def _advance_group(batch, depth, rows, replacements, *, cache=None):
    batch_state = getattr(batch, "_omlx_mtp_batch_state", None)
    drafter = bg._drafter_for(batch.model)
    use_head_batch = (
        drafter is None and cache is not None and batched_head.eligible(batch, rows)
    )
    if not use_head_batch:
        batched_head.flush(batch_state)
    # A block drafter drafts every row after the shared commit, like the
    # batched head, so its jobs are collected the same way.
    draft_jobs = [] if use_head_batch or drafter is not None else None
    if len(rows) == 1:
        index, row, state = rows[0]
        bg._set_singleton_mrope_delta(row)
        bg._run_verify_cycle_chain(row, state)
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
        return

    whole_batch = cache is not None
    if cache is None:
        cache = bg._merge_row_caches([row.prompt_cache for _, row, _ in rows])
    if whole_batch and _ragged_mixed_with_plain_kv(cache):
        # A filter, extend or outside read may have realigned the plain layer.
        _align_mixed_rows_if_needed(cache)
    uids = [state.uid for _, _, state in rows]
    bg._set_batched_mrope_deltas(batch, uids)
    inputs = mx.stack(
        [mx.concatenate([state.next_main, state.drafts]) for _, _, state in rows]
    )
    logger.debug("Lightning MTP shared verify: rows=%d depth=%d", len(rows), depth)
    started = time.perf_counter()
    logits, hidden, gdn, captured = bg._call_backbone_captured(
        batch.model,
        inputs,
        cache,
        n_confirmed=1,
        capture_layer_ids=bg._drafter_capture_ids(batch.model),
    )
    greedy_results = None
    stochastic_results = None
    batch_predrafted = False
    can_batch_predraft = (
        drafter is not None
        and captured is not None
        and callable(getattr(drafter, "predraft_batch", None))
        and not getattr(drafter, "context_copy", False)
    )
    precomputed_lps = None
    if depth > 0 and all(
        bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        # Resolve all acceptance counts and token IDs in one host transfer.
        # Stateful processors and stochastic samplers retain their row path.
        all_lp = bg._logprobs(logits)
        precomputed_lps = all_lp
        targets = bg._greedy_targets(all_lp)
        drafts = inputs[:, 1:].astype(mx.int32)
        matches = (targets[:, :-1] == drafts).astype(mx.int32)
        accepted = mx.cumprod(matches, axis=1).sum(axis=1, keepdims=True)
        host_arr = mx.concatenate([accepted, targets, drafts], axis=1)
        if can_batch_predraft:
            batch_predrafted = _predraft_rows(
                drafter,
                rows,
                captured,
                host_arr,
                accepted + 1,
                mx.take_along_axis(targets, accepted, axis=1),
            )
        greedy_results = host_arr.tolist()
    elif depth > 0 and all(
        not bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        for _, _, state in rows:
            if state.draft_tree is not None:
                state.draft_tree = None
                if not state.draft_accept_lps:
                    spine_ids = [int(t) for t in state.drafts.tolist()]
                    state.draft_accept_lps = bg._copy_draft_q(
                        spine_ids, int(logits.shape[-1])
                    )
        samplers = [bg._resolve_sampler(row) for _, row, _ in rows]
        all_lp = None
        if can_batch_predraft:
            lps = [bg._logprobs(logits[index]) for index in range(len(rows))]
            all_lp = lps
            host_arr = mx.stack(
                [
                    bg._verify_stochastic(
                        samplers[index],
                        lps[index],
                        state.drafts,
                        state.draft_accept_lps,
                        allow_nucleus=False,
                    )
                    for index, (_, _, state) in enumerate(rows)
                ]
            )
            m_arr = host_arr[:, :1]
            anchors = mx.where(
                m_arr < depth,
                mx.take_along_axis(
                    host_arr[:, depth + 1 : 2 * depth + 1],
                    mx.minimum(m_arr, depth - 1),
                    axis=1,
                ),
                host_arr[:, 2 * depth + 1 : 2 * depth + 2],
            )
            batch_predrafted = _predraft_rows(
                drafter, rows, captured, host_arr, m_arr + 1, anchors
            )
            stochastic_results = host_arr.tolist()
        else:
            b_cnt, r_cnt, v_cnt = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
            logits_2d = logits.reshape(b_cnt * r_cnt, v_cnt)
            s0 = samplers[0]
            k0 = getattr(s0, "_mtp_batch_sampling_key", None)
            same_nucleus = (
                bg._nucleus_verify_eligible(s0, v_cnt)
                and all(
                    (s is s0) or (k0 is not None and getattr(s, "_mtp_batch_sampling_key", None) == k0)
                    for s in samplers
                )
                and mx.default_device() != mx.cpu
                and v_cnt >= 4096
            )
            if same_nucleus:
                from omlx.utils.sampling import (
                    _fast_top_p_enabled,
                    fast_nucleus_support_from_logits,
                )

                if _fast_top_p_enabled():
                    nuc_ids, nuc_lp, nuc_ex = fast_nucleus_support_from_logits(
                        logits_2d,
                        float(getattr(s0, "top_p", 0.0) or 0.0),
                        float(s0.temp),
                        top_k=int(getattr(s0, "top_k", 0) or 0),
                    )
                    ids3 = nuc_ids.reshape(b_cnt, r_cnt, -1)
                    lp3 = nuc_lp.reshape(b_cnt, r_cnt, -1)
                    ex2 = nuc_ex.reshape(b_cnt, r_cnt)
                    row_states = [st for _, _, st in rows]
                    batched_res = bg._batched_verify_on_support(ids3, lp3, ex2, row_states)
                    if batched_res is not None:
                        stochastic_results = batched_res.tolist()
                    else:
                        stochastic_results = mx.stack(
                            [
                                mx.concatenate(
                                    [
                                        bg._verify_on_support(
                                            ids3[index], lp3[index], state.drafts, state.draft_accept_lps
                                        ),
                                        mx.all(ex2[index] != 0).astype(mx.int32).reshape(1),
                                    ]
                                )
                                for index, (_, _, state) in enumerate(rows)
                            ]
                        ).tolist()
                else:
                    same_nucleus = False
            if not same_nucleus:
                all_lp = bg._logprobs(logits_2d).reshape(b_cnt, r_cnt, v_cnt)
                precomputed_lps = all_lp
                stochastic_results = mx.stack(
                    [
                        bg._verify_stochastic(
                            samplers[index], all_lp[index], state.drafts, state.draft_accept_lps
                        )
                        for index, (_, _, state) in enumerate(rows)
                    ]
                ).tolist()
        stochastic_results = [
            (
                host[:-1]
                if host[-1]
                else bg._settled_verify(
                    host,
                    samplers[index],
                    all_lp[index] if all_lp is not None else bg._logprobs(logits[index]),
                    state.drafts,
                    state.draft_accept_lps,
                )
            )
            for index, (host, (_, _, state)) in enumerate(zip(stochastic_results, rows))
        ]
    else:
        mx.eval(logits, hidden)
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    vector_rollback = isinstance(gdn, SpeculativeCacheTransaction) or (
        whole_batch
        and gdn is not None
        and all(_supports_batch_rollback(layer) for layer in cache)
        and any(
            getattr(host, "_omlx_mtp_batch_rollback", False)
            for host in (batch.model, getattr(batch.model, "_language_model", None))
            if host is not None
        )
    )
    deferred = []
    committed = {depth: cache}

    def commit(accepted, row_index):
        if accepted not in committed:
            view = copy.deepcopy(cache)
            if not bg._chain_rollback(batch.model, view, accepted, depth, gdn):
                raise bg._MtpStepFallback("batched cache rejects scalar rollback")
            committed[accepted] = view
        result = [layer.extract(row_index) for layer in committed[accepted]]
        bg._clear_rollback(result)
        return result

    for row_index, (index, row, state) in enumerate(rows):
        # Cache capability clamps inspect the actual verify undo state.
        # commit() replaces this shared view before the request's head runs.
        row.prompt_cache = cache
        bg._set_singleton_mrope_delta(row)
        result = bg._run_verify_cycle_chain(
            row,
            state,
            verify_result=(
                logits[row_index : row_index + 1],
                hidden[row_index : row_index + 1],
                None,
                bg._slice_captured(captured, row_index),
            ),
            commit_cache=(
                (
                    lambda accepted, i=row_index, s=state: (
                        cache
                        if whole_batch and not s.boundary_emit_pending
                        else [c.extract(i) for c in cache]
                    )
                )
                if vector_rollback
                else (lambda accepted, i=row_index: commit(accepted, i))
            ),
            verify_ms=verify_ms,
            defer_commit=vector_rollback,
            draft_jobs=draft_jobs,
            greedy_result=None if greedy_results is None else greedy_results[row_index],
            stochastic_result=(
                None if stochastic_results is None else stochastic_results[row_index]
            ),
            precomputed_lp=(
                None if precomputed_lps is None else precomputed_lps[row_index]
            ),
        )
        if vector_rollback:
            deferred.append(result)
            continue
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
    if vector_rollback:
        # The model updates KV padding and selects each row's GDN state in
        # place. No extraction or merge is needed for the next target call.
        started = time.perf_counter()
        accepted_rows = [accepted for accepted, _ in deferred]
        with _ragged_trim_rows(cache, accepted_rows, depth):
            batch.model.rollback_speculative_cache(cache, gdn, accepted_rows, depth + 1)
        if _ragged_mixed_with_plain_kv(cache):
            _align_mixed_rows_if_needed(cache)
        commit_ms = (time.perf_counter() - started) * 1000 / len(rows)
        for (index, row, _), (_, finish) in zip(rows, deferred):
            bg._set_singleton_mrope_delta(row)
            finish(commit_ms)
            # Boundary forwards advance private row caches that must be merged back.
            if not whole_batch or row.prompt_cache is not cache:
                replacements[index] = row.prompt_cache
                batch._token_context[index] = row._token_context[0]
        if whole_batch:
            batch.prompt_cache = cache
    if draft_jobs:
        if drafter is not None:
            results = greedy_results if greedy_results is not None else stochastic_results
            counts = [int(job[2][0].shape[1]) if job[2] else 0 for job in draft_jobs]
            if (
                batch_predrafted
                and [job[1].uid for job in draft_jobs] == uids
                and counts == [int(result[0]) + 1 for result in results]
            ):
                drafter.adopt_predraft_batch([job[1] for job in draft_jobs], counts)
            else:
                if batch_predrafted:
                    drafter.discard_predraft()
                drafter.draft(draft_jobs)
        else:
            batched_head.draft(batch, draft_jobs)
    elif batch_predrafted and drafter is not None:
        drafter.discard_predraft()
    bg._clear_rollback(cache)
    return vector_rollback and whole_batch and not replacements
