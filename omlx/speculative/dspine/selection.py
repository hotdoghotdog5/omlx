# SPDX-License-Identifier: Apache-2.0
"""DSpine proposals: candidate selection, the serial sample chain, the tail.

Ported from Tencent DSpine ``dspine_mlx/dspine_mlx/propose.py`` and
``dspine_mlx/sampler.py`` (Copyright (C) 2026 Tencent, Apache-2.0).

This module is pure MLX math on purpose: it imports nothing from oMLX, so the
refinement tail can be tested against the Tencent reference on its own. The
adapter that turns its output into Lightning MTP's ``SparseDraftQ`` lives in
``drafter.py``.

The refinement tail is what makes DSpine's parallel block exact: the last
draft layer's write is linear in the sender's code, so for a candidate token
``v`` at position ``j`` the post-write hidden state is
``raw_j + rms_j * (gate(...) * (A @ e_v))`` — computable for every candidate
at once from the pre-computed tables. The tail walks positions left to right
and, because each position's gate reads the *predecessor's* code, the choice
at position ``j-1`` selects the row used at ``j``: that is the serial chain.
"""

from __future__ import annotations

import math
import os

import mlx.core as mx

__all__ = [
    "RefinementTail",
    "filter_probs",
    "filter_target_probs",
    "greedy_proposals",
    "log_candidate_probs",
    "sampled_proposals",
    "serial_sample_chain",
    "topk_ids",
]

# Floor for a candidate the request's own filters removed (its q is zero and
# its log density is -inf, which the verifier reads as "impossible here").
_LOG_ZERO = -float("inf")


def _topk_ids_full(logits: mx.array, k: int) -> mx.array:
    order = mx.argsort(-logits.astype(mx.float32), axis=-1)[:, :k]
    return mx.sort(order, axis=-1).astype(mx.int32)


def topk_ids(logits: mx.array, k: int) -> mx.array:
    """Top-k token ids per row, ascending by id (ties: the lower id wins).

    Two-stage chunked stable top-k: the max of each 64-wide chunk, the K
    chunks with the largest maxima (stable, lower chunk id), then the stable
    top-K of those chunks. It matches the full stable argsort's selected ids
    while touching 1/64 of the vocabulary for the sort.
    """
    if logits.ndim != 2:
        raise ValueError("topk_ids expects [n, V] logits")
    n, V = logits.shape
    if n == 0:
        return mx.zeros((0, k), dtype=mx.int32)
    ch = 64
    nch = (V + ch - 1) // ch
    if nch < k:
        return _topk_ids_full(logits, k)
    pad = nch * ch - V
    padded = (
        mx.concatenate(
            [logits, mx.full((n, pad), -mx.inf, dtype=logits.dtype)], axis=-1
        )
        if pad
        else logits
    )
    chunks = padded.reshape(n, nch, ch)
    chunk_max = mx.max(chunks, axis=-1)
    chunk_ids = mx.sort(
        mx.argsort(-chunk_max.astype(mx.float32), axis=-1)[:, :k], axis=-1
    )
    gathered = mx.take_along_axis(
        chunks,
        mx.broadcast_to(chunk_ids[:, :, None], (n, k, ch)),
        axis=1,
    ).reshape(n, k * ch)
    local = mx.argsort(-gathered.astype(mx.float32), axis=-1)[:, :k]
    selected_chunks = mx.take_along_axis(chunk_ids, local // ch, axis=1)
    ids = selected_chunks * ch + (local % ch)
    return mx.sort(ids, axis=-1).astype(mx.int32)


def filter_probs(
    p: mx.array, top_k: int, top_p: float, min_p: float
) -> tuple[mx.array, mx.array]:
    """Joint top-k / top-p + min-p on one chain row; returns (q, keep)."""
    K = p.shape[0]
    lane = mx.arange(K)
    p_c = p[:, None]
    p_d = p[None, :]
    ahead = (p_d > p_c) | ((p_d == p_c) & (lane[None, :] < lane[:, None]))
    rank = mx.sum(ahead.astype(mx.int32), axis=1)
    before = mx.sum(mx.where(ahead, p_d, 0.0), axis=1)
    keep = (rank < int(top_k)) & (before <= float(top_p))
    if min_p > 0:
        keep = keep & (p >= float(min_p) * mx.max(p))
    w = mx.where(keep, p, 0.0)
    q = w / mx.sum(w)
    return q, keep


def filter_target_probs(
    probs: mx.array, top_k: int, top_p: float, min_p: float
) -> mx.array:
    """Vectorized joint top-k / top-p + min-p over [rows, V] target probs."""
    rows, V = probs.shape
    if V == 0:
        return probs
    order = mx.argsort(-probs, axis=-1)  # [rows, V]
    rank = mx.argsort(order, axis=-1)  # inverse permutation: rank of each id
    sorted_p = mx.take_along_axis(probs, order, axis=-1)
    cum = mx.cumsum(sorted_p, axis=-1)
    before_sorted = cum - sorted_p
    before = mx.take_along_axis(before_sorted, rank, axis=-1)
    keep = (rank < int(top_k)) & (before <= float(top_p))
    if min_p > 0:
        keep = keep & (
            probs >= float(min_p) * mx.max(probs, axis=-1, keepdims=True)
        )
    w = mx.where(keep, probs, 0.0)
    return w / mx.sum(w, axis=-1, keepdims=True)


def _chain(idx: mx.array, cand: mx.array) -> mx.array:
    """Walk the K-state greedy table; returns the selected candidate per row."""
    n = cand.shape[0]
    j = idx[0, 0]
    out = []
    for i in range(n):
        out.append(mx.take(cand[i], j))
        if i + 1 < n:
            j = mx.take(idx[i + 1], j)
    return mx.stack(out).astype(mx.int32)


def _chain_batch(idx: mx.array, cand: mx.array) -> mx.array:
    """Walk ``B`` K-state greedy tables in parallel; returns ``[B, n]`` int32."""
    B, n, _ = cand.shape
    j = idx[:, 0, 0]
    b_idx = mx.arange(B, dtype=mx.int32)
    out = []
    for i in range(n):
        out.append(cand[b_idx, i, j])
        if i + 1 < n:
            j = idx[b_idx, i + 1, j]
    return mx.stack(out, axis=1).astype(mx.int32)


def serial_sample_chain(
    table: mx.array,
    cand: mx.array,
    *,
    inv_temp: float,
    top_k: int,
    top_p: float,
    min_p: float,
    uniforms: mx.array,
) -> tuple[mx.array, mx.array]:
    """Sample each row's chain under the request's filters.

    ``table`` is ``[n, K, K]``: row ``i`` gives the score of each successor
    candidate under each predecessor candidate. ``uniforms`` is ``[n]``.
    Returns ``(tokens [n] int32, q [n, K] fp32)`` — ``q`` is the *normalized
    probability* the row actually drew from, over the candidate columns.
    """
    n, K, _ = table.shape
    lane = mx.arange(K)
    sender = mx.array(0, dtype=mx.int32)
    toks = []
    qs = []
    top_p_first = os.environ.get("OMLX_DSPINE_TOP_P_BEFORE_TEMP", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )
    inv_t = float(inv_temp)
    for i in range(n):
        row = mx.take(table[i], sender, axis=0)
        if top_p_first and abs(inv_t - 1.0) > 1e-6:
            p_unscaled = mx.softmax(row, axis=-1)
            _, keep = filter_probs(p_unscaled, top_k, top_p, min_p)
            scaled = mx.where(
                keep,
                row * inv_t,
                mx.array(-float("inf"), dtype=row.dtype),
            )
            q = mx.softmax(scaled, axis=-1)
        else:
            p = mx.softmax(row * inv_t, axis=-1)
            q, keep = filter_probs(p, top_k, top_p, min_p)
        cdf = mx.cumsum(q, axis=-1)
        threshold = uniforms[i] * cdf[-1]
        choice = mx.sum((cdf <= threshold).astype(mx.int32))
        last = mx.max(mx.where(keep, lane, 0))
        choice = mx.minimum(choice, last)
        toks.append(mx.take(cand[i], choice))
        qs.append(q)
        sender = choice
    return mx.stack(toks).astype(mx.int32), mx.stack(qs)


def log_candidate_probs(q: mx.array) -> mx.array:
    """Log of a candidate-set probability row, ``-inf`` where the row is zero.

    The verifier reads these as the draft log density ``q`` restricted to the
    candidate ids, so a filtered-out candidate must stay impossible rather
    than becoming a tiny probability.
    """
    return mx.where(q > 0, mx.log(mx.maximum(q, 1e-30)), _LOG_ZERO)


class RefinementTail:
    """Serial last-write refinement over the proposal rows."""

    def __init__(
        self,
        draft,
        head,
        tg: mx.array,
        tsv: mx.array,
    ):
        self.draft = draft
        self.head = head
        self.tg = tg
        self.tsv = tsv
        self.k = int(draft.head_topk)
        bridge = draft.selected_prefix_bridge
        self.rank = int(bridge.rank)
        self.code_size = int(bridge.code_size)
        self.sqrt_c = math.sqrt(self.code_size)
        self.norm_w = draft.norm.weight.astype(mx.float32)
        self.eps = float(draft.norm.eps)
        self.gate_b = bridge.gate.bias.astype(mx.float32)
        self.codebook = bridge.codebook
        self.pred_gate_w = bridge.predecessor_gate.weight.astype(mx.float32)
        self.prev_w = bridge.prev.weight.astype(mx.float32)
        self.write_w = bridge.feature_write_weights[-1].astype(mx.float32)

    def _split_stash(self, stash: dict, n: int):
        raw = stash["raw"]
        rms = stash["rms"]
        packed = stash["packed"]
        T = n + 1
        if raw.shape[0] != T:
            raise ValueError(
                f"refinement stash has {raw.shape[0]} rows, expected T={T}"
            )
        return (
            raw[1:].astype(mx.float32),  # [n,H]
            rms[1:].astype(mx.float32),  # [n]
            packed[1:, : self.rank].astype(mx.float32),  # [n,R]
        )

    def _sender_ids(self, cand: mx.array, anchor) -> mx.array:
        """``[n,K]`` sender codes: the anchor for row 0, row i-1's candidates else.

        ``anchor`` is a Python int or a lazy ``(1,)`` array, so the drafter can
        hand it over before the host has read it.
        """
        if isinstance(anchor, int):
            anchor_arr = mx.full((1, self.k), anchor, dtype=mx.int32)
        else:
            anchor_arr = mx.broadcast_to(
                anchor.astype(mx.int32).reshape(1, 1), (1, self.k)
            )
        if cand.shape[0] <= 1:
            return anchor_arr
        return mx.concatenate([anchor_arr, cand[:-1]], axis=0)

    def candidates(self, rows: mx.array) -> mx.array:
        logits = self.head.matmul(rows)
        return topk_ids(logits, self.k)

    def greedy(self, rows: mx.array, stash: dict, anchor: int):
        """Returns (draft token ids [n], candidates [n,K])."""
        n = rows.shape[0]
        raw, rms, q = self._split_stash(stash, n)
        cand = self.candidates(rows)

        head_rows = self.head.rows(cand).astype(mx.float32)  # [n,K,H]
        base = mx.sum(
            (raw[:, None, :] * self.norm_w) * head_rows, axis=-1
        )  # [n,K]

        sid = self._sender_ids(cand, anchor)
        tsv_sid = self.tsv[sid].astype(mx.float32)  # [n,K,2R]
        tvg = tsv_sid[..., : self.rank]
        tvv = tsv_sid[..., self.rank :]
        m = mx.sigmoid(q[:, None, :] + tvg + self.gate_b) * tvv  # [n,K,R]
        tg_cand = self.tg[cand].astype(mx.float32)  # [n,K,R]
        s = mx.matmul(m, tg_cand.swapaxes(1, 2))  # [n,K,K]
        score = base[:, None, :] + rms[:, None, None] * s
        idx = mx.argmax(score, axis=-1).astype(mx.int32)  # [n,K]
        return _chain(idx, cand), cand

    def sampled_table(
        self, rows: mx.array, stash: dict, anchor: int
    ) -> tuple[mx.array, mx.array]:
        """Returns (table [n,K,K] fp32, candidates [n,K])."""
        n = rows.shape[0]
        raw, rms, q = self._split_stash(stash, n)
        cand = self.candidates(rows)

        sid = self._sender_ids(cand, anchor)
        e = (
            self.sqrt_c * self.codebook[sid].astype(mx.float32)
        )  # [n,K,C]
        gate = mx.sigmoid(
            q[:, None, :] + mx.matmul(e, self.pred_gate_w.T) + self.gate_b
        )  # [n,K,R]
        value = mx.matmul(e, self.prev_w.T)  # [n,K,R]
        refined = raw[:, None, :] + rms[:, None, None] * mx.matmul(
            gate * value, self.write_w.T
        )  # [n,K,H]
        norm = mx.sqrt(mx.mean(refined * refined, axis=-1, keepdims=True) + self.eps)
        normalized = refined / norm * self.norm_w
        head_rows = self.head.rows(cand).astype(mx.float32)  # [n,K,H]
        table = mx.matmul(normalized, head_rows.swapaxes(1, 2))  # [n,K,K]
        return table, cand

    def sampled(
        self,
        rows: mx.array,
        stash: dict,
        anchor: int,
        *,
        inv_temp: float,
        top_k: int,
        top_p: float,
        min_p: float,
        uniforms: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Returns (draft token ids [n], q rows [n,K] probs, candidates [n,K])."""
        table, cand = self.sampled_table(rows, stash, anchor)
        tokens, q_rows = serial_sample_chain(
            table,
            cand,
            inv_temp=inv_temp,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            uniforms=uniforms,
        )
        return tokens, q_rows, cand

    # --- batched refinement (one vocabulary head read across B requests) ---

    def _split_stash_batch(self, stash: dict, batch: int, n: int):
        raw = stash["raw"]
        rms = stash["rms"]
        packed = stash["packed"]
        T = n + 1
        if raw.shape[0] != batch * T:
            raise ValueError(
                f"refinement stash has {raw.shape[0]} rows, expected B*T={batch * T}"
            )
        H = raw.shape[-1]
        return (
            raw.reshape(batch, T, H)[:, 1:].astype(mx.float32),
            rms.reshape(batch, T)[:, 1:].astype(mx.float32),
            packed.reshape(batch, T, -1)[:, 1:, : self.rank].astype(mx.float32),
        )

    def _sender_ids_batch(self, cand: mx.array, anchors: mx.array) -> mx.array:
        """``[B, n, K]`` sender codes: each row's anchor at 0, row i-1's candidates else."""
        B, n, _ = cand.shape
        anchor_arr = mx.broadcast_to(
            anchors.astype(mx.int32).reshape(B, 1, 1), (B, 1, self.k)
        )
        if n <= 1:
            return anchor_arr
        return mx.concatenate([anchor_arr, cand[:, :-1, :]], axis=1)

    def candidates_batch(self, rows: mx.array) -> mx.array:
        """Top-K candidate ids ``[B, n, K]`` from one target-head matmul."""
        B, n, H = rows.shape
        logits = self.head.matmul(rows.reshape(B * n, H))
        return topk_ids(logits, self.k).reshape(B, n, self.k)

    def greedy_batch(
        self,
        rows: mx.array,
        stash: dict,
        anchors: mx.array,
        *,
        cand: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Batched greedy refinement: returns ``(tokens [B, n], cand [B, n, K])``."""
        B, n, _ = rows.shape
        raw, rms, q = self._split_stash_batch(stash, B, n)
        if cand is None:
            cand = self.candidates_batch(rows)
        head_rows = self.head.rows(cand).astype(mx.float32)  # [B,n,K,H]
        base = mx.sum(
            (raw[:, :, None, :] * self.norm_w) * head_rows, axis=-1
        )  # [B,n,K]
        sid = self._sender_ids_batch(cand, anchors)
        tsv_sid = self.tsv[sid].astype(mx.float32)  # [B,n,K,2R]
        tvg = tsv_sid[..., : self.rank]
        tvv = tsv_sid[..., self.rank :]
        m = mx.sigmoid(q[:, :, None, :] + tvg + self.gate_b) * tvv  # [B,n,K,R]
        tg_cand = self.tg[cand].astype(mx.float32)  # [B,n,K,R]
        s = mx.matmul(m, tg_cand.swapaxes(2, 3))  # [B,n,K,K]
        score = base[:, :, None, :] + rms[:, :, None, None] * s
        idx = mx.argmax(score, axis=-1).astype(mx.int32)  # [B,n,K]
        return _chain_batch(idx, cand), cand

    def sampled_table_batch(
        self,
        rows: mx.array,
        stash: dict,
        anchors: mx.array,
        *,
        cand: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Batched sampled refinement table: ``(table [B, n, K, K], cand [B, n, K])``."""
        B, n, _ = rows.shape
        raw, rms, q = self._split_stash_batch(stash, B, n)
        if cand is None:
            cand = self.candidates_batch(rows)
        sid = self._sender_ids_batch(cand, anchors)
        e = self.sqrt_c * self.codebook[sid].astype(mx.float32)  # [B,n,K,C]
        gate = mx.sigmoid(
            q[:, :, None, :] + mx.matmul(e, self.pred_gate_w.T) + self.gate_b
        )  # [B,n,K,R]
        value = mx.matmul(e, self.prev_w.T)  # [B,n,K,R]
        refined = raw[:, :, None, :] + rms[:, :, None, None] * mx.matmul(
            gate * value, self.write_w.T
        )  # [B,n,K,H]
        norm = mx.sqrt(mx.mean(refined * refined, axis=-1, keepdims=True) + self.eps)
        normalized = refined / norm * self.norm_w
        head_rows = self.head.rows(cand).astype(mx.float32)  # [B,n,K,H]
        table = mx.matmul(normalized, head_rows.swapaxes(2, 3))  # [B,n,K,K]
        return table, cand


def greedy_proposals(tail: RefinementTail, rows: mx.array, stash: dict, anchor: int):
    """Greedy block proposals: ``(tokens [n] int32, accept_lps [])``."""
    tokens, _cand = tail.greedy(rows, stash, anchor)
    return tokens, []


def sampled_proposals(
    tail: RefinementTail,
    rows: mx.array,
    stash: dict,
    anchor: int,
    *,
    inv_temp: float,
    top_k: int,
    top_p: float,
    min_p: float,
    uniforms: mx.array,
):
    """Sampled block proposals: ``(tokens [n] int32, (cand [n,K], logq [n,K]))``.

    The pair is what Lightning MTP's ``SparseDraftQ`` wants: the candidate ids
    and their log densities, with ``-inf`` outside the request's filter.
    """
    tokens, q_rows, cand = tail.sampled(
        rows,
        stash,
        anchor,
        inv_temp=inv_temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        uniforms=uniforms,
    )
    return tokens, (cand, log_candidate_probs(q_rows))
