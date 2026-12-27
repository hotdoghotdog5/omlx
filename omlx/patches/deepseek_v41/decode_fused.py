# SPDX-License-Identifier: MIT
"""Decode paths for DeepSeek V4.1 built from the fused kernels.

Mirror language.Block.__call__ / Attention.__call__ for one decoded token (decode_block),
for one token of each of B requests (decode_block_nb) and for an MTP verify block of R
consecutive tokens of one request (decode_block_verify); never for CED or image spans.
Compressor, indexer and cache bookkeeping are the existing implementations; the
hyper-connection, projection, norm, RoPE, quantization, attention and MoE stages run as
fused kernels (decode_layer.py, decode_moe.py), each of which documents its rounding points
against the DeepSeek-V4.1-Flash-1017 reference.
"""

import os
from functools import lru_cache

import mlx.core as mx
import numpy as np

from . import decode_layer as DL
from . import decode_moe as DM
from . import growth
from .convert import expand_2d_mxfp8_scales_for_dequant, is_mxfp8_2d_scale_tensor
from .kernels import (
    block_max_select_rows,
    index_select,
    index_select_rows,
    packed_index_scores,
    packed_index_scores_rows,
    packed_index_topk,
)
from .quantization import QuantizedProjection, pack_activation, quantize_activation

try:
    from omlx import telemetry_opt210 as _opt210
except Exception:
    _opt210 = None


def _batch_verify_indexer_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_BATCH_VERIFY_INDEXER")
    if raw is None:
        return True
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def batch_index_proj_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_BATCH_INDEX_PROJ", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def nax_woa_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_NAX_WOA", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def nax_csa2_attn_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_NAX_CSA2_ATTN", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def cross_layer_hc_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_CROSS_LAYER_HC", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def nax_aff8_qakv_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_NAX_AFF8_QAKV", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def nax_multibuf_pooled_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_NAX_MULTIBUF_POOLED", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def kv_tail_overlay_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_KV_TAIL_OVERLAY", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def win_tail_overlay_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_WIN_TAIL_OVERLAY", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _cos_sin(c, compressed, start):
    from .language import _rope_table

    params = (
        c.rope_head_dim,
        c.compress_rope_theta if compressed else c.rope_theta,
        c.original_seq_len if compressed else 0,
        c.rope_factor,
        c.beta_fast,
        c.beta_slow,
    )
    cos, sin = _rope_table(params, (start, start + 1, 1))
    return cos.reshape(-1), sin.reshape(-1)


@lru_cache(maxsize=None)
def _window_idx(window, old_len):
    """Attention.__call__ window indices for one query after old_len window rows (host-side,
    cached). They do not depend on the position, so the cache holds at most window + 1 arrays."""
    idx = old_len - window + 1 + np.arange(window)
    return mx.array(np.where(idx >= 0, idx, -1).astype(np.int32)[None, None])


@lru_cache(maxsize=None)
def _const(values, dtype=mx.float32):
    """Small materialized constant (cached): a lazy mx.zeros / mx.full would cost a fill
    dispatch on every decode step."""
    a = mx.array(list(values), dtype)
    mx.eval(a)
    return a


@lru_cache(maxsize=None)
def _empty(shape, dtype):
    a = mx.zeros(shape, dtype)
    mx.eval(a)
    return a


def _dummy(dtype):
    # 8 elements: smaller inputs are passed in constant address space.
    return _const((0,) * 8, dtype)


def _scalars(c):
    return _const((c.norm_eps,)), _const((c.hc_eps,))


def _woa_mxfp8(att):
    """wo_a as native MXFP8 (1D or 2D [ceil(N/32), K/32] UE8M0 scales), or None.

    When wo_a is already a QuantizedProjection(mode='mxfp8') (converted v2 checkpoints),
    return (weight, scales) directly without creating any duplicate BF16 weight or
    32x-expanded scale tensor. For legacy BF16 wo_a (v1 checkpoints), quantize once if
    it round-trips bitwise exactly."""
    if isinstance(att.wo_a, QuantizedProjection):
        if att.wo_a.mode == "mxfp8" and att.wo_a.bits == 8 and att.wo_a.group_size == 32:
            return (att.wo_a.weight, att.wo_a.scales)
        return None
    cached = getattr(att, "_woa_mx", None)
    if cached is None:
        w = att.wo_a.weight
        cached = False
        if w.dtype == mx.bfloat16 and w.shape[-1] % 32 == 0:
            q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
            back = mx.dequantize(q, s, None, group_size=32, bits=8, mode="mxfp8", dtype=w.dtype)
            if bool(mx.array_equal(back, w).item()):
                cached = (q, s)
        object.__setattr__(att, "_woa_mx", cached)
    return cached or None


def _fused_projection(p):
    """A projection the fused GEMVs can read: MXFP8 or affine, FP8-quantized input."""
    return (
        isinstance(p, QuantizedProjection)
        and getattr(p, "quantize_input", False)
        and DM.weight_format(p) not in (None, DM.MXFP4)
    )


def _wb(p):
    """(weight, scales, biases) kernel inputs of a projection; MXFP passes a dummy bias."""
    return p.weight, p.scales, DM._biases(p)


def mix(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    """(optional hc_post of the previous sublayer) + hc_mixes + hc_pre + RMSNorm + act_quant.
    Returns (coefficients[24] = pre, post, comb), normed input bf16, its act_quant, h."""
    coef, xn, xq, h = mix_nb(blk, kind, c, res.reshape(1, -1), pre_in.reshape(1, -1),
                             *(x.reshape(1, -1) if x is not None else None for x in (sub, post, comb)))
    return coef.reshape(-1), xn.reshape(-1), xq.reshape(-1), h.reshape(-1)


def _pair_formats(a, b):
    fa = DM.weight_format(a)
    return (fa, fa if b is None else DM.weight_format(b))


def _pair_inputs(x, a, b):
    dummy = (_dummy(mx.uint32), _dummy(mx.uint8), _dummy(mx.float32))
    return [x, *_wb(a), *(_wb(b) if b is not None else dummy)]


def _affine(formats):
    return any(f[0] == "affine" for f in formats)


def gemv_fp8(x, a, b=None, tiles=False):
    """MXFP8 / affine GEMV of one vector. tiles: affine projections take the matrix-tile
    kernel of gemv_fp8_nb (as verify blocks do) instead of the faster rows kernel."""
    if tiles and _affine(_pair_formats(a, b)):
        ya, yb = gemv_fp8_nb(x.reshape(1, -1), a, b)
        return ya.reshape(-1), (yb.reshape(-1) if b is not None else None)
    na = a.weight.shape[0]
    k = getattr(a, "input_dims", None) or (int(a.weight.shape[1]) * (32 // int(a.bits)))
    nb = 0 if b is None else b.weight.shape[0]
    assert na % 4 == 0 and nb % 4 == 0, "4-row simdgroups must not straddle the two matrices"
    ya, yb = DL.kernel("gemv_fp8", _pair_formats(a, b))(
        inputs=_pair_inputs(x, a, b),
        template=[("NA", na), ("NB", nb), ("K", k)],
        grid=((na + nb + 7) // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(na,), (max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return ya, (yb if b is not None else None)


def attn_mid(att, qa, kv_in, cos, sin, c):
    eps, _ = _scalars(c)
    return DL.kernel("attn_mid")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(c.q_lora_rank,), (c.q_lora_rank,), (c.head_dim + c.head_dim // 32,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.uint8])


def wqb_rope(att, qrq, cos, sin, c, tiles=False):
    if tiles and _affine((DM.weight_format(att.wq_b),)):
        return wqb_rope_nb(att, qrq.reshape(1, -1), cos.reshape(1, -1), sin.reshape(1, -1), c, True).reshape(-1)
    nq = c.n_heads * c.head_dim
    return DL.kernel("wqb_rope", (DM.weight_format(att.wq_b),))(
        inputs=[qrq, *_wb(att.wq_b), cos, sin],
        template=[("N", nq), ("K", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(nq // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(nq,)], output_dtypes=[mx.bfloat16])[0]


def woa(att, oq, c, tiles=False):
    if tiles:
        return woa_nb(att, oq.reshape(1, -1), c, True).reshape(-1)
    wq, ws = _woa_mxfp8(att)
    rows = c.o_groups * c.o_lora_rank
    k_grp = c.n_heads * c.head_dim // c.o_groups
    scale_2d = is_mxfp8_2d_scale_tensor(ws, rows, k_grp)
    return DL.kernel("woa")(
        inputs=[oq, wq, ws],
        template=[("R", c.o_lora_rank), ("K", k_grp), ("SCALE_2D", scale_2d)],
        grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]


def hc_post(f, h, post, comb, c):
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(hc * dim,)], output_dtypes=[mx.bfloat16])[0]


def split_attention(q, window, pooled, wi, ci, sink, cos, sin, c):
    """Single-query sparse attention + o epilogue (see decode_layer._ATTN_SCORES / _ATTN_PV /
    _O_MERGE). q: [H*D] bf16; window / pooled: packed rows; wi / ci: [1, 1, W] / [1, 1, C]."""
    h, d = c.n_heads, c.head_dim
    nw, nc, w, cc = window.shape[1], pooled.shape[1], wi.shape[-1], ci.shape[-1]
    nb = max(1, (w + cc + 63) // 64)
    wi = wi.reshape(-1).astype(mx.int32) if wi.size else _dummy(mx.int32)
    ci = ci.reshape(-1).astype(mx.int32) if ci.size else _dummy(mx.int32)
    window = window.reshape(-1) if window.size else _dummy(mx.uint8)
    pooled = pooled.reshape(-1) if pooled.size else _dummy(mx.uint8)
    meta = mx.array([w, cc, nw, nc, nb], mx.int32)
    grid = (h // 8 * 1024, nb, 1)
    s, bmax = DL.kernel("attn_scores")(
        inputs=[q, window, pooled, wi, ci, meta, _const((d**-0.5,))],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * 64,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv")(
        inputs=[window, pooled, wi, ci, meta, s, bmax],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * d,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge")(
        inputs=[pv, den, bmax, sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(h * d,)], output_dtypes=[mx.float32])[0]


def compress_index(att, x, qr, cache, shared, start, c):
    """Compressor and indexer bookkeeping of one request at `start` (the compressed part of
    Attention.__call__). Returns its compressed rows and selected compressed indices."""
    layer = att._layer
    ratio = c.compress_ratios[layer]
    if not ratio:
        return _empty((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8), _empty((1, 1, 0), mx.int32)
    x3 = x.reshape(1, 1, -1)
    latent = None
    if layer in c.kv_source_layers:
        latent = att.compressor(x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2][:, : start // ratio]
    if layer in c.index_source_layers:
        shared["idx"] = att.indexer(x3, qr.reshape(1, 1, -1), latent, cache, shared, start, ratio)
        if getattr(att, "_dfly_capture_top", False):
            cache._dfly_anchor_top = shared["idx"][0, 0]
            cache._dfly_top_idx = None
    if latent is not None:
        from .language import rope

        compressed = rope(latent, range(start // ratio * ratio, (start + 1) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2] = growth.append(cache, 2, shared["kv"], compressed, start // ratio)
    return shared["kv"], shared["idx"]


def compress_index_nb(att, x, qr, caches, shareds, starts, c):
    """compress_index for B decode requests (x [B, dim], qr [B, q_lora]; row r at starts[r]):
    each request's compressor, key bookkeeping and query projections, then one scoring and
    one selection kernel for the batch. Returns per request (its compressed rows, its
    selected indices), compress_index's for that request."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    b_n = len(starts)
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return [(s["kv"], s["idx"]) for s in shareds]
    latents = [None] * b_n
    if kv_source:
        xs = mx.split(x, b_n)
        for r in range(b_n):
            cache = caches[r]
            latents[r] = att.compressor(xs[r].reshape(1, 1, -1), cache, starts[r])
            if cache[2] is None:
                cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = cache[2][:, : starts[r] // ratio]
    if index_source:
        idx = att.indexer
        for r in range(b_n):
            idx.update_keys(latents[r], caches[r], shareds[r], starts[r], starts[r] + 1, ratio, x.dtype)
        q, w = _index_queries(idx, x[None], qr[None], list(starts))
        for r, ids in enumerate(_index_select_nb(idx, q, w, shareds, starts, ratio, c)):
            shareds[r]["idx"] = ids
            if getattr(att, "_dfly_capture_top", False):
                caches[r]._dfly_anchor_top = ids[0, 0]
                caches[r]._dfly_top_idx = None
    for r in range(b_n):
        if latents[r] is not None:
            first = starts[r] // ratio
            compressed = rope(latents[r], range(first * ratio, (starts[r] + 1) // ratio * ratio, ratio), c, True)
            compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = caches[r][2] = growth.append(caches[r], 2, shareds[r]["kv"], compressed, first)
    return [(s["kv"], s["idx"]) for s in shareds]


# A request's single query scans its visible keys in one tile up to this many (packed_index_topk).
_INDEX_TILE_KEYS = 524288


def _index_select_nb(idx, q, w, shareds, starts, ratio, c):
    """Indexer.select for B decode requests (q [1, B, H, D], w [1, B, H]): one row-batched
    scoring and selection kernel, each row over its own request's keys or candidates (including
    the candidate-source layer when OMLX_V41_BATCH_VERIFY_INDEXER is enabled), or per request
    where those kernels do not apply."""
    layer, b_n = idx._layer, len(starts)
    keys = [s["index_k"] for s in shareds]
    candidates = None
    is_cand_src = layer == c.candidate_source_layer
    batch_cand_src = is_cand_src and _batch_verify_indexer_enabled()
    if (is_cand_src and not batch_cand_src) or not (q.shape[-1] <= 128 and q.shape[2] >= 8):
        widths = None
    elif 0 <= c.candidate_source_layer < layer:
        blocks = [s["candidates"] for s in shareds]
        widths = [b.shape[-1] * c.candidate_block_size for b in blocks]
        counts = [min(c.index_topk, n) for n in widths]
        most = max(b.shape[-1] for b in blocks)
        blocks = mx.concatenate([b if b.shape[-1] == most else mx.pad(b, [(0, 0), (0, 0), (0, most - b.shape[-1])], constant_values=-1)
                                 for b in blocks], 1)
        candidates = idx.candidate_rows(blocks)
    else:
        widths = [min(k.shape[1], (s + 1) // ratio) for k, s in zip(keys, starts)]
        counts = [min(c.index_topk, k.shape[1]) for k in keys]
        if max(widths) > _INDEX_TILE_KEYS:
            widths = None
    if widths is None or not min(widths) or not min(counts):
        return [idx.select(q[:, r : r + 1], w[:, r : r + 1], shareds[r], starts[r], ratio) for r in range(b_n)]
    scores = packed_index_scores_rows(q, keys, w, starts, ratio, widths, candidates)
    if batch_cand_src:
        block_counts = [
            min(c.candidate_topk_blocks, (k.shape[1] + c.candidate_block_size - 1) // c.candidate_block_size)
            for k in keys
        ]
        if min(block_counts):
            cand_blocks = block_max_select_rows(
                scores, widths, block_counts, c.candidate_block_size, starts, ratio
            )
            for r, blk in enumerate(cand_blocks):
                shareds[r]["candidates"] = blk
        else:
            for r in range(b_n):
                shareds[r]["candidates"] = mx.zeros((1, 1, 0), mx.int32)
    return index_select_rows(scores, widths, counts, candidates)


def _rows(p, v):
    """Apply projection p to v ([1, R, K]): batched for multi-request verify (R >= 12)
    when OMLX_V41_BATCH_INDEX_PROJ=1, else row-by-row for strict B=1 single-token bit parity."""
    if v.shape[1] >= 12 and batch_index_proj_enabled() and mx.default_device() != mx.cpu:
        return p(v)
    return mx.concatenate([p(v[:, j : j + 1]) for j in range(v.shape[1])], 1)


def _index_queries(idx, x, qr, positions):
    """The indexer's query and head weights of the rows x [1, R, dim], qr [1, R, q_lora] at
    positions, each row as when it decodes alone."""
    from .language import rope

    c = idx._config
    q = _rows(idx.wq_b, qr).reshape(1, x.shape[1], c.index_n_heads, c.index_head_dim)
    q = quantize_activation(rope(q, positions, c, True), bits=4)
    weights = (
        _rows(idx.weights_proj, x)
        * mx.array(c.index_head_dim**-0.5 * c.index_n_heads**-0.5, mx.float32)
    ).astype(x.dtype).astype(mx.float32)
    return q, weights


def block_index_ok(c, start):
    """Whether compress_index_block applies to a verify block from `start`: every token
    then selects index_topk keys in every compressed layer, so the per-token selections
    have the same width (the -1 padding of a narrower one would move its keys)."""
    for r in {r for r in c.compress_ratios[: c.n_layers] if r}:
        if (start + 1) // r < c.index_topk:
            return False
    src = c.candidate_source_layer
    if src >= 0:
        visible = (start + 1) // c.compress_ratios[src]
        blocks = min(c.candidate_topk_blocks, -(-visible // c.candidate_block_size))
        if blocks * c.candidate_block_size < c.index_topk:
            return False
    return True


def _compress_block(comp, x, cache, start):
    """Compressor.__call__ for the R tokens x [1, R, dim] at once."""
    r = comp.ratio
    if r == 1:
        return comp.norm(_rows(comp.wkv, x))
    x32 = x.astype(mx.float32)
    kv, gate = _rows(comp.wkv, x32), _rows(comp.wgate, x32)
    rem = start % r
    if rem:
        kv = mx.concatenate([cache[4][:, :rem], kv], 1)
        gate = mx.concatenate([cache[5][:, :rem], gate], 1)
    verify_state = getattr(cache, "_mtp_verify_state", None)
    if verify_state is not None:
        verify_state["compressor"] = (kv, gate)
    cutoff = kv.shape[1] // r * r
    cache[4], cache[5] = kv[:, cutoff:], gate[:, cutoff:]
    if not cutoff:
        return None
    pooled = mx.sum(
        kv[:, :cutoff].reshape(1, -1, r, kv.shape[-1])
        * mx.softmax(gate[:, :cutoff].reshape(1, -1, r, gate.shape[-1]), axis=2),
        axis=2,
    )
    return comp.norm(pooled.astype(x.dtype))


def _index_block(idx, x, qr, latent, cache, shared, start, ratio):
    """Indexer.__call__ for the R tokens x [1, R, dim], qr [1, R, q_lora] at once."""
    from .language import rope

    c, layer = idx._config, idx._layer
    r_n = x.shape[1]
    end = start + r_n
    if layer in c.kv_source_layers:
        previous = cache[3]
        previous = (
            previous[:, : start // ratio]
            if previous is not None
            else pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
        )
        if latent is not None:
            pos = range(start // ratio * ratio, end // ratio * ratio, ratio)
            key = pack_activation(rope(idx.k_norm(_rows(idx.wk, latent)), pos, c, True), bits=4)
            previous = growth.append(cache, 3, previous, key, start // ratio)
        shared["block_index_k"] = cache[3] = previous
    key = shared["block_index_k"]
    q, weights = _index_queries(idx, x, qr, range(start, end))
    if not 0 <= c.candidate_source_layer < layer:
        ids, blocks = packed_index_topk(
            q, key, weights, start, ratio, c.index_topk,
            block_count=c.candidate_topk_blocks if layer == c.candidate_source_layer else 0,
            block_size=c.candidate_block_size,
        )
        if layer == c.candidate_source_layer:
            # A token that sees fewer blocks than the block gets leading -1 slots; they
            # only add -inf candidates and keep the order of the others.
            shared["block_candidates"] = blocks
        return ids
    candidates = idx.candidate_rows(shared["block_candidates"])
    scores = packed_index_scores(q, key, weights, start, ratio, candidates)
    return index_select(scores, c.index_topk, candidates)


def compress_index_block(att, x, qr, cache, shared, start, c):
    """compress_index for the R tokens of a verify block at once (x: [R, dim], qr:
    [R, q_lora]; requires block_index_ok), with the cache updates and per-token indices of R
    compress_index calls. Returns per token (the block's compressed rows, its indices)."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return shared["block_parts"]
    r_n = x.shape[0]
    x3 = x.reshape(1, r_n, -1)
    latent = None
    if kv_source:
        latent = _compress_block(att.compressor, x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2][:, : start // ratio]
    if index_source:
        shared["block_idx"] = _index_block(att.indexer, x3, qr.reshape(1, r_n, -1), latent, cache, shared, start, ratio)
    if latent is not None:
        first = start // ratio
        compressed = rope(latent, range(first * ratio, (start + r_n) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2] = growth.append(cache, 2, shared["block_kv"], compressed, first)
    kv, idx = shared["block_kv"], shared["block_idx"]
    if getattr(att, "_dfly_capture_top", False):
        cache._dfly_top_idx = idx[0]
        cache._dfly_anchor_top = idx[0, -1]
    shared["block_parts"] = [(kv, idx[:, j : j + 1]) for j in range(r_n)]
    return shared["block_parts"]


def attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c):
    """One request's attention after its projections: window KV update, compressor, indexer,
    sparse attention and o epilogue. x: [dim] bf16, qr: [q_lora] bf16, q: [H*D] bf16 (RoPE'd),
    packed: the new window row. Returns act_quant(o) [H*D] fp32 (the wo_a input)."""
    new = packed.reshape(1, 1, -1)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    kv = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
    cache[1] = kv[:, -c.window_size:]
    idx = _window_idx(c.window_size, old_len)
    pooled, ci = compress_index(att, x, qr, cache, shared, start, c)
    return split_attention(q.reshape(-1), kv, pooled, idx, ci, att.attn_sink, cos, sin, c)


def decode_attention(att, x, xq, cache, shared, start, c, tiles=False):
    """Attention.__call__ for one token. x: [dim] bf16 (attn_norm output), xq: act_quant(x)."""
    ratio = c.compress_ratios[att._layer]
    qa, kv_in = gemv_fp8(xq, att.wq_a, att.wkv, tiles)
    cos, sin = _cos_sin(c, bool(ratio), start)
    qr, qrq, packed = attn_mid(att, qa, kv_in, cos, sin, c)
    q = wqb_rope(att, qrq, cos, sin, c, tiles)
    oq = attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c)
    yq = woa(att, oq, c, tiles)
    return gemv_fp8(yq, att.wo_b, tiles=tiles)[0]


# ---- batched decode: B requests, one token each --------------------------------------------
MAX_BATCH = 16
FUSED_GEMV_MAX_NB = 16


def gate25_fast_dense_enabled() -> bool:
    """Opt-in Gate 2.5 MXFP8 wo_a (b_n > 16) + vectorized _verify_prepare_nb (default OFF)."""
    val = os.environ.get("OMLX_V41_GATE25_FAST_DENSE", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def fast_wqb_qmm_enabled() -> bool:
    """Route affine wq_b through MLX NAX quantized_matmul + rope_activation (default ON).

    Cold-DRAM 10L->40L M5 Ultra benchmarks (32768x1280 affine 8-bit) show NAX qmm+rope
    beats wqb_rope_mma across every N=1..16 (-0.65ms at N=1, -1.83ms at N=8, -4.44ms at N=16)
    with 1 BF16 ULP parity (max_abs=0.0078, mean_abs=0.00067) and 0 extra RAM.
    """
    val = os.environ.get("OMLX_V41_FAST_WQB_QMM", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def fast_mla_qmm_enabled() -> bool:
    """Route affine wq_a+wkv (fused) and wo_b through MLX NAX quantized_matmul (default ON).

    Cold-DRAM M5 Ultra benchmarks show fused [wq_a; wkv] and wo_b quantized_matmul save
    1.5-1.9ms/step across N=1..16 while keeping fused wqb_rope_mma and woa_mma.
    """
    val = os.environ.get("OMLX_V41_FAST_MLA_QMM", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def nax_aff8_dense_enabled() -> bool:
    """Route 8-bit affine wq_b (N=7..48) and wo_b (N=17..32) via register-direct Metal 4 NAX."""
    val = os.environ.get("OMLX_V41_NAX_AFF8_DENSE", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def _get_fused_ab(a, b):
    cached = getattr(a, "_omlx_fused_ab", None)
    if cached is not None and cached[0] is a.weight and cached[1] is b.weight:
        return cached[2]
    if (
        a.bits != b.bits
        or a.group_size != b.group_size
        or a.mode != b.mode
        or (a.get("biases") is None) != (b.get("biases") is None)
        or getattr(a, "is_2d_scales", False) != getattr(b, "is_2d_scales", False)
    ):
        return None
    if getattr(a, "is_2d_scales", False) and (
        int(a.weight.shape[0]) % 32 != 0 or int(b.weight.shape[0]) % 32 != 0
    ):
        return None
    wab = mx.concatenate([a.weight, b.weight], axis=0)
    sab = mx.concatenate([a.scales, b.scales], axis=0)
    ba, bb = a.get("biases"), b.get("biases")
    bab = mx.concatenate([ba, bb], axis=0) if ba is not None else None
    mx.eval(wab, sab) if bab is None else mx.eval(wab, sab, bab)
    res = (wab, sab, bab, int(a.weight.shape[0]))
    object.__setattr__(a, "_omlx_fused_ab", (a.weight, b.weight, res))
    return res


@lru_cache(maxsize=32)
def _window_slice_idx(w: int, r_n: int) -> mx.array:
    idx = mx.arange(w, dtype=mx.int32)[None, :] + mx.arange(1, r_n + 1, dtype=mx.int32)[:, None]
    mx.eval(idx)
    return idx


def shared_kv_verify_attn_enabled() -> bool:
    """Opt-in Gate 2.5 fused shared-KV verify attention (default OFF)."""
    val = os.environ.get("OMLX_V41_SHARED_KV_VERIFY_ATTN", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def max_verify_rows() -> int:
    raw = os.environ.get("OMLX_DSV41_MAX_VERIFY_ROWS", "").strip()
    if not raw:
        return MAX_BATCH
    try:
        return max(16, min(512, int(raw)))
    except ValueError:
        return MAX_BATCH


def mix_nb(
    blk,
    kind,
    c,
    res,
    pre_in,
    sub=None,
    post=None,
    comb=None,
    *,
    out_bf16: bool = False,
    need_xn: bool = True,
    need_xq: bool = True,
):
    """mix() for B requests (rows of res [B, hc*dim], pre_in [B, hc], sub [B, dim], post [B, hc],
    comb [B, hc*hc]); each request runs the kernels on its own slice."""
    b_n = res.shape[0]
    hc, dim = c.hc_mult, c.dim
    n = hc * dim
    nparts = dim // 64
    mixw = (2 + hc) * hc
    eps, hc_eps = _scalars(c)
    dummy = _dummy(mx.float32)
    posted = sub is not None
    norm = blk.attn_norm if kind == "attn" else blk.ffn_norm
    xq_dt = mx.bfloat16 if out_bf16 else mx.float32
    if mx.default_device() != mx.cpu and hc == 4 and b_n >= 16 and dim % 256 == 0:
        from .moe_expert_tiled import _nb_i32

        if b_n >= 32 and mixw % 4 == 0:
            # Wave 35: ultra-low-SRAM (6.5KB) mix_partial_v4 (-0.43 to -0.67ms/80L, 0.00e+00 bit-exact)
            bt_g = 4 if b_n >= 52 else 2
            nb_tiles = (b_n + 4 * bt_g - 1) // (4 * bt_g)
            partial, hout, xpre = DL.mix_partial_v4_kernel()(
                inputs=[
                    res,
                    blk[f"hc_{kind}_fn"],
                    sub if posted else dummy,
                    post if posted else dummy,
                    comb if posted else dummy,
                    pre_in,
                    _nb_i32(b_n),
                ],
                template=[
                    ("HC", hc),
                    ("DIM", dim),
                    ("MIX", mixw),
                    ("NPART", nparts),
                    ("POST", posted),
                    ("BT_G", bt_g),
                ],
                grid=(nparts * 256, nb_tiles, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * n if posted else 1,), (b_n * dim,)],
                output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
            )
        else:
            bt = 8 if b_n <= 23 else 4
            nb_tiles = (b_n + bt - 1) // bt
            partial, hout, xpre = DL.mix_partial_fast_kernel()(
                inputs=[
                    res,
                    blk[f"hc_{kind}_fn"],
                    sub if posted else dummy,
                    post if posted else dummy,
                    comb if posted else dummy,
                    pre_in,
                    _nb_i32(b_n),
                ],
                template=[
                    ("HC", hc),
                    ("DIM", dim),
                    ("MIX", mixw),
                    ("NPART", nparts),
                    ("POST", posted),
                    ("BT", bt),
                ],
                grid=(nparts * 64, nb_tiles, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * n if posted else 1,), (b_n * dim,)],
                output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
            )
        h = hout.reshape(b_n, n) if posted else res
        n_norm_tg = 2
        coef, xn, xq = DL.mix_final_fast_kernel()(
            inputs=[partial, xpre, norm.weight, blk[f"hc_{kind}_scale"], blk[f"hc_{kind}_base"], eps, hc_eps],
            template=[
                ("HC", hc),
                ("DIM", dim),
                ("MIX", mixw),
                ("NPART", nparts),
                ("ITERS", c.hc_sinkhorn_iters),
                ("N_NORM_TG", n_norm_tg),
                ("NEED_XN", 1 if need_xn else 0),
                ("NEED_XQ", 1 if need_xq else 0),
            ],
            grid=((1 + n_norm_tg) * 256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (b_n * mixw,),
                (b_n * dim if need_xn else 1,),
                (b_n * dim if need_xq else 1,),
            ],
            output_dtypes=[mx.float32, mx.bfloat16, xq_dt],
        )
        return (
            coef.reshape(b_n, mixw),
            (xn.reshape(b_n, dim) if need_xn else None),
            (xq.reshape(b_n, dim) if need_xq else None),
            h,
        )
    partial, hout, xpre = DL.kernel("mix_partial_b")(
        inputs=[res, blk[f"hc_{kind}_fn"], sub if posted else dummy, post if posted else dummy,
                comb if posted else dummy, pre_in],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
        grid=(nparts * 64, b_n, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * n if posted else 1,), (b_n * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16])
    h = hout.reshape(b_n, n) if posted else res
    coef, xn, xq = DL.kernel("mix_final_b")(
        inputs=[partial, xpre, norm.weight, blk[f"hc_{kind}_scale"], blk[f"hc_{kind}_base"], eps, hc_eps],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("ITERS", c.hc_sinkhorn_iters),
                  ("TPG", 1024)],
        grid=((dim // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * mixw,), (b_n * dim,), (b_n * dim,)], output_dtypes=[mx.float32, mx.bfloat16, xq_dt])
    return coef.reshape(b_n, mixw), xn.reshape(b_n, dim), xq.reshape(b_n, dim), h


def _mma_split(tiles, groups):
    """K split for fp8_mma8: enough threadgroups to fill the GPU, whole scale groups each."""
    for ks in ((1,) if tiles >= 2048 else (2, 1) if tiles >= 512 else (4, 2, 1)):
        if groups % ks == 0:
            return ks
    return 1


def _aff_mma_split(tiles, groups):
    """K split for aff_mma8 (fixed per matrix, so results do not depend on the vector count)."""
    for ks in ((1,) if tiles >= 2048 else (4, 2, 1)):
        if groups % ks == 0:
            return ks
    return 1


def gemv_fp8_nb(x, a, b=None, mma=None):
    """gemv_fp8 for x [B, K]: one weight read for all B vectors. MXFP8: bit for bit gemv_fp8
    per vector without matrix tiles (mma=False); default DM.use_mma(B). Affine projections
    always run on matrix tiles (rows kernels are ALU bound there), which give a vector the
    same result for any B, as gemv_fp8(tiles=True) does."""
    b_n = x.shape[0]
    use_qmm = b_n > FUSED_GEMV_MAX_NB or (
        fast_mla_qmm_enabled()
        and mx.default_device() != mx.cpu
        and getattr(a, "mode", None) == "affine"
        and (b is None or getattr(b, "mode", None) == "affine")
    )
    if use_qmm:
        x_bf16 = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
        k_in = int(x_bf16.shape[1])
        if b is not None:
            tiled_ab = getattr(a, "_omlx_tiled_ab", None)
            if (
                tiled_ab is not None
                and tiled_ab[0] is a.weight
                and tiled_ab[1] is b.weight
                and nax_aff8_dense_enabled()
                and 16 <= b_n <= 48
            ):
                from .moe_expert_tiled import aff8_tiled_nax

                wp_ab, n_tot, k_i, na_f = tiled_ab[2]
                # Wave 42A live-verified optimum on 40L qa_kv [1792, 5120]:
                #   16..24: ks=4, sg_n=1, mt=1, sg_m=1 (bit-exact B=4 greedy)
                #   25..32: ks=8, sg_n=1, mt=1, sg_m=2
                #   33..48: ks=4, sg_n=1, mt=1, sg_m=3 (part of 85.91ms B=8 record!)
                #   49..128: fused mx.quantized_matmul (avoids 32KB TG-SRAM 1-TG/core cliff at ks=4,sgm=4)
                if b_n <= 24:
                    yab = aff8_tiled_nax(x_bf16, wp_ab, n_out=n_tot, k_in=k_i, ks=4, sg_n=1, mt=1, sg_m=1)
                elif b_n <= 32:
                    yab = aff8_tiled_nax(x_bf16, wp_ab, n_out=n_tot, k_in=k_i, ks=8, sg_n=1, mt=1, sg_m=2)
                else:
                    yab = aff8_tiled_nax(x_bf16, wp_ab, n_out=n_tot, k_in=k_i, ks=4, sg_n=1, mt=1, sg_m=3)
                return yab[:, :na_f], yab[:, na_f:]
            fused = _get_fused_ab(a, b)
            if fused is not None:
                wab, sab, bab, na_f = fused
                n_tot = int(wab.shape[0])
                if (
                    nax_aff8_dense_enabled()
                    and 16 <= b_n <= 24
                    and a.mode == "affine"
                    and a.bits == 8
                    and a.group_size == 64
                    and bab is not None
                    and n_tot % 32 == 0
                    and k_in % 512 == 0
                ):
                    from .moe_expert_tiled import aff8_regdirect_nax

                    if 17 <= b_n <= 48:
                        yab = aff8_regdirect_nax(x_bf16, wab, sab, bab, ks=8, sg_n=1, mt=2, unroll=1)
                    else:
                        yab = aff8_regdirect_nax(x_bf16, wab, sab, bab, ks=8, sg_n=1, mt=1, unroll=2)
                else:
                    yab = DM.qmm_pad6(
                        x_bf16, wab, sab, bab,
                        group_size=a.group_size, bits=a.bits, mode=a.mode,
                    )
                return yab[:, :na_f], yab[:, na_f:]
        if (
            b is None
            and nax_aff8_dense_enabled()
            and 17 <= b_n <= 64
            and a.mode == "affine"
            and a.bits == 8
            and a.group_size == 64
            and a.get("biases") is not None
            and int(a.weight.shape[0]) % 32 == 0
            and k_in % 256 == 0
        ):
            tiled_w = getattr(a, "_omlx_tiled_w", None)
            if tiled_w is not None and k_in % 512 == 0:
                from .moe_expert_tiled import aff8_tiled_nax

                wp, n_o, k_i = tiled_w
                # Wave 42A true cold-DRAM (>450MB SLC-flushed) optimum on 40L wo_b [5120, 8192]:
                #   17..24: tl(ks=4, sgn=2, sgm=1, m2) (bit-exact B=4 greedy)
                #   25..32: tl(ks=2, sgn=2, sgm=2, m1)
                #   33..48: tl(ks=4, sgn=1, sgm=3, m1)
                #   49..64: tl(ks=4, sgn=1, sgm=4, m1) (3.89ms vs 3.96ms ks=2)
                if b_n <= 24:
                    return aff8_tiled_nax(x_bf16, wp, n_out=n_o, k_in=k_i, ks=4, sg_n=2, mt=2, sg_m=1), None
                if b_n <= 32:
                    return aff8_tiled_nax(x_bf16, wp, n_out=n_o, k_in=k_i, ks=2, sg_n=2, mt=1, sg_m=2), None
                if b_n <= 48:
                    return aff8_tiled_nax(x_bf16, wp, n_out=n_o, k_in=k_i, ks=4, sg_n=1, mt=1, sg_m=3), None
                return aff8_tiled_nax(x_bf16, wp, n_out=n_o, k_in=k_i, ks=2, sg_n=1, mt=1, sg_m=4), None
            if b_n <= 32 and int(a.weight.shape[0]) % 64 == 0 and k_in % 512 == 0:
                from .moe_expert_tiled import aff8_regdirect_nax

                # Wave 24: U2 reg-direct NAX (ks=4, sg_n=2, mt=1) beats aff8_nax32_dense on 40L wo_b
                # by -0.42ms (t_n=24) and -0.49ms (t_n=32) with 0.0000 bit-exactness.
                return aff8_regdirect_nax(x_bf16, a.weight, a.scales, a.biases, ks=4, sg_n=2, mt=1, unroll=2), None
            from .moe_expert_tiled import aff8_nax32_dense

            # Wave 27B: aff8_nax32_dense (sk=4, use_32=False) beats tiled & qmm for b_n=33..64;
            # b_n >= 65 falls through to mx.quantized_matmul (-1.83ms at b_n=80).
            return aff8_nax32_dense(x_bf16, a.weight, a.scales, a.biases, sk=4, use_32=False), None
        ya = DM.qmm_pad6(
            x_bf16, a.weight, a.scales, a.get("biases"),
            group_size=a.group_size, bits=a.bits, mode=a.mode,
        )
        yb = None if b is None else DM.qmm_pad6(
            x_bf16, b.weight, b.scales, b.get("biases"),
            group_size=b.group_size, bits=b.bits, mode=b.mode,
        )
        return ya, yb
    na = a.weight.shape[0]
    k = getattr(a, "input_dims", None) or (int(a.weight.shape[1]) * (32 // int(a.bits)))
    nb = 0 if b is None else b.weight.shape[0]
    assert na % 4 == 0 and nb % 4 == 0
    formats = _pair_formats(a, b)
    affine = _affine(formats)
    is_mxfp8_pair = all(f in (DM.MXFP8, DM.MXFP8_2D) for f in formats)
    if (
        (affine or ((DM.use_mma(b_n) if mma is None else mma) and is_mxfp8_pair))
        and na % 8 == 0
        and nb % 8 == 0
    ):
        tiles = (na + nb) // 8
        group = max(f[2] for f in formats)
        ks = _aff_mma_split(tiles, k // group) if affine else _mma_split(tiles, k // 32)
        ya, yb = DL.kernel("gemv_fp8_mma", formats)(
            inputs=_pair_inputs(x, a, b),
            template=[("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n), ("KS", ks)],
            grid=(tiles * ks * 32, 1, 1), threadgroup=(ks * 32, 1, 1),
            output_shapes=[(b_n * na,), (b_n * max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
        return ya.reshape(b_n, na), (yb.reshape(b_n, nb) if b is not None else None)
    ya, yb = DL.kernel("gemv_fp8_nb", formats)(
        inputs=_pair_inputs(x, a, b),
        template=[("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n)],
        grid=((na + nb + 7) // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * na,), (b_n * max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return ya.reshape(b_n, na), (yb.reshape(b_n, nb) if b is not None else None)


def _cos_sin_nb(c, compressed, starts):
    from .language import _rope_freqs

    freqs = _rope_freqs(
        c.rope_head_dim,
        c.compress_rope_theta if compressed else c.rope_theta,
        c.original_seq_len if compressed else 0,
        c.rope_factor,
        c.beta_fast,
        c.beta_slow,
    )
    pos = np.asarray(starts, dtype=np.float32)
    angles = (pos[:, None] * freqs[None, :]).astype(np.float32).astype(np.float64)
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


def attn_mid_nb(att, qa, kv_in, cos, sin, c, *, out_bf16: bool = False):
    """attn_mid for B rows (each row: the single-row kernel)."""
    b_n = qa.shape[0]
    eps, _ = _scalars(c)
    qrq_dt = mx.bfloat16 if out_bf16 else mx.float32
    qr, qrq, packed = DL.kernel("attn_mid_b")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * c.q_lora_rank,), (b_n * c.q_lora_rank,), (b_n * (c.head_dim + c.head_dim // 32),)],
        output_dtypes=[mx.bfloat16, qrq_dt, mx.uint8])
    return qr.reshape(b_n, -1), qrq.reshape(b_n, -1), packed.reshape(b_n, -1)


def wqb_rope_nb(att, qrq, cos, sin, c, mma, *, defer_rope: bool = False):
    """wqb_rope for B rows: bit for bit per row without matrix tiles (mma=False); affine
    wq_b always runs on matrix tiles (as gemv_fp8_nb).

    When `defer_rope=True` and the QMM path runs, returns unrotated `q_raw` so
    `window_attention_nax(..., rope_q=True)` can fuse the 64-dim RoPE into QK in-register.
    """
    b_n = qrq.shape[0]
    nq = c.n_heads * c.head_dim
    use_qmm = b_n > FUSED_GEMV_MAX_NB or (
        fast_wqb_qmm_enabled()
        and mx.default_device() != mx.cpu
        and getattr(att.wq_b, "mode", None) == "affine"
    )
    if use_qmm:
        qrq_bf16 = qrq if qrq.dtype == mx.bfloat16 else qrq.astype(mx.bfloat16)
        if (
            nax_aff8_dense_enabled()
            and 16 <= b_n <= 48
            and att.wq_b.mode == "affine"
            and att.wq_b.bits == 8
            and att.wq_b.group_size == 64
            and att.wq_b.get("biases") is not None
            and nq >= 16384
            and nq % 128 == 0
            and int(qrq_bf16.shape[1]) % 64 == 0
        ):
            tiled_w = getattr(att.wq_b, "_omlx_tiled_w", None)
            if tiled_w is not None:
                from .moe_expert_tiled import aff8_tiled_nax

                wp, n_o, k_i = tiled_w
                # Wave 42A live-verified optimum on 40L wq_b [32768, 1280]:
                #   16:     ks=1, mt=1, sg_n=4, sg_m=1 (bit-exact B=4 greedy)
                #   17..24: ks=1, mt=2, sg_n=4, sg_m=1 (bit-exact B=4 greedy)
                #   25..32: ks=1, mt=1, sg_n=1, sg_m=4
                #   33..48: ks=2, mt=1, sg_n=1, sg_m=3 (85.91ms B=8 record!)
                #   >=49:   mx.quantized_matmul (beats tiled by -1.7ms live at M=64!)
                if b_n <= 16:
                    q_raw = aff8_tiled_nax(qrq_bf16, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=4, mt=1, sg_m=1)
                elif b_n <= 24:
                    q_raw = aff8_tiled_nax(qrq_bf16, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=4, mt=2, sg_m=1)
                elif b_n <= 32:
                    q_raw = aff8_tiled_nax(qrq_bf16, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=1, mt=1, sg_m=4)
                else:
                    q_raw = aff8_tiled_nax(qrq_bf16, wp, n_out=n_o, k_in=k_i, ks=2, sg_n=1, mt=1, sg_m=3)
            elif b_n <= 32:
                from .moe_expert_tiled import aff8_regdirect_nax

                if 20 <= b_n <= 32:
                    q_raw = aff8_regdirect_nax(
                        qrq_bf16, att.wq_b.weight, att.wq_b.scales, att.wq_b.biases, ks=1, sg_n=4, mt=2, unroll=1
                    )
                else:
                    q_raw = aff8_regdirect_nax(
                        qrq_bf16, att.wq_b.weight, att.wq_b.scales, att.wq_b.biases, ks=1, sg_n=4, mt=1, unroll=2
                    )
            else:
                q_raw = DM.qmm_pad6(
                    qrq_bf16, att.wq_b.weight, att.wq_b.scales, att.wq_b.get("biases"),
                    group_size=att.wq_b.group_size, bits=att.wq_b.bits, mode=att.wq_b.mode,
                )
        else:
            q_raw = DM.qmm_pad6(
                qrq_bf16, att.wq_b.weight, att.wq_b.scales, att.wq_b.get("biases"),
                group_size=att.wq_b.group_size, bits=att.wq_b.bits, mode=att.wq_b.mode,
            )
        if defer_rope:
            return q_raw.reshape(b_n, nq)
        from .activation import rope_activation
        q4 = q_raw.reshape(1, b_n, c.n_heads, c.head_dim)
        q_rot = rope_activation(
            q4, cos.reshape(b_n, -1), sin.reshape(b_n, -1),
            inverse=False, quantize=False, heads_major=False,
        )
        return q_rot.reshape(b_n, nq)
    tmpl = [("N", nq), ("K", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim), ("NB", b_n)]
    fmt = DM.weight_format(att.wq_b)
    affine = _affine((fmt,))
    if affine or (mma and fmt in (DM.MXFP8, DM.MXFP8_2D)):
        ks = (_aff_mma_split if affine else _mma_split)(nq // 8, c.q_lora_rank // fmt[2])
        return DL.kernel("wqb_rope_mma", (fmt,))(
            inputs=[qrq, *_wb(att.wq_b), cos, sin], template=tmpl + [("KS", ks)],
            grid=(nq // 8 * ks * 32, 1, 1), threadgroup=(ks * 32, 1, 1),
            output_shapes=[(b_n * nq,)], output_dtypes=[mx.bfloat16])[0].reshape(b_n, nq)
    return DL.kernel("wqb_rope_nb", (fmt,))(
        inputs=[qrq, *_wb(att.wq_b), cos, sin], template=tmpl,
        grid=(nq // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * nq,)], output_dtypes=[mx.bfloat16])[0].reshape(b_n, nq)


def woa_nb(att, oq, c, mma, *, out_bf16: bool = False):
    """woa (with act_quant) for B rows: bit for bit per row without matrix tiles (mma=False)."""
    b_n = int(oq.shape[0])
    rows = c.o_groups * c.o_lora_rank
    k_grp = c.n_heads * c.head_dim // c.o_groups
    if (
        nax_woa_enabled()
        and 4 <= b_n <= 128
        and mx.default_device() != mx.cpu
        and c.o_lora_rank % 32 == 0
        and k_grp % 256 == 0
    ):
        tiled_woa = getattr(att, "_omlx_tiled_woa", None)
        if tiled_woa is not None and tiled_woa[1] == rows and tiled_woa[2] == k_grp:
            x_bf = (oq if oq.dtype == mx.bfloat16 else oq.astype(mx.bfloat16)).reshape(b_n, c.o_groups * k_grp)
            from .moe_expert_tiled import woa_tiled_nax_bf16

            y_bf = woa_tiled_nax_bf16(
                x_bf, tiled_woa[0], g=c.o_groups, r=c.o_lora_rank, k_grp=k_grp
            )
            return y_bf if out_bf16 else y_bf.astype(mx.float32)
        mx_w = _woa_mxfp8(att)
        if mx_w is not None:
            wq, ws = mx_w
            x_bf = (oq if oq.dtype == mx.bfloat16 else oq.astype(mx.bfloat16)).reshape(b_n, c.o_groups * k_grp)
            from .moe_expert_tiled import woa_regdirect_nax_bf16

            y_bf = woa_regdirect_nax_bf16(
                x_bf, wq, ws, g=c.o_groups, r=c.o_lora_rank, k_grp=k_grp
            )
            return y_bf if out_bf16 else y_bf.astype(mx.float32)
    if b_n > FUSED_GEMV_MAX_NB:
        mx_w = _woa_mxfp8(att)
        if mx_w is not None and (isinstance(att.wo_a, QuantizedProjection) or gate25_fast_dense_enabled()):
            wq, ws = mx_w
            ws_1d = (
                expand_2d_mxfp8_scales_for_dequant(ws, rows)
                if is_mxfp8_2d_scale_tensor(ws, rows, k_grp)
                else ws
            )
            x_g = (oq if oq.dtype == mx.bfloat16 else oq.astype(mx.bfloat16)).reshape(b_n, c.o_groups, -1).swapaxes(0, 1)
            wq_g = wq.reshape(c.o_groups, c.o_lora_rank, -1)
            ws_g = ws_1d.reshape(c.o_groups, c.o_lora_rank, -1)
            y = mx.quantized_matmul(
                x_g, wq_g, ws_g, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
            ).swapaxes(0, 1).reshape(b_n, -1)
            yq = quantize_activation(y, bits=8, group_size=32)
            return yq if out_bf16 else yq.astype(mx.float32)
        grouped = (oq if oq.dtype == mx.bfloat16 else oq.astype(mx.bfloat16)).reshape(b_n, c.o_groups, -1)
        weight = att.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        y = mx.einsum("bgd,grd->bgr", grouped, weight).reshape(b_n, -1)
        yq = quantize_activation(y, bits=8, group_size=32)
        return yq if out_bf16 else yq.astype(mx.float32)
    wq, ws = _woa_mxfp8(att)
    oq_f32 = oq if oq.dtype == mx.float32 else oq.astype(mx.float32)
    scale_2d = is_mxfp8_2d_scale_tensor(ws, rows, k_grp)
    tmpl = [("R", c.o_lora_rank), ("K", k_grp), ("G", c.o_groups), ("NB", b_n), ("SCALE_2D", scale_2d)]
    name, tmpl = ("woa_mma", tmpl + [("KS", 2)]) if mma else ("woa_nb", tmpl)
    return DL.kernel(name)(
        inputs=[oq_f32, wq, ws], template=tmpl, grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b_n * rows,)], output_dtypes=[mx.float32])[0].reshape(b_n, rows)


def hc_post_nb(f, h, post, comb, c):
    b_n = f.shape[0]
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post_b")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, b_n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b_n * hc * dim,)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=None)
def _arange_i32(n):
    a = mx.arange(n, dtype=mx.int32)
    mx.eval(a)
    return a


def batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c):
    """Attention for B requests whose windows are full (start >= window_size): one window
    shift for the batch, compress_index_nb, then the split attention with a
    request grid axis. Each request's keys, their order and the arithmetic are those of
    attention_core (window rows old[1:] + new are exactly the rows it attends to). Returns
    act_quant(o) [B, H*D], or None when a request's window is not full yet."""
    b_n, w = q.shape[0], c.window_size
    if any(
        s < w or caches[r][1] is None or caches[r][1].shape[1] != w for r, s in enumerate(starts)
    ):
        return None
    old = mx.concatenate([caches[r][1] for r in range(b_n)], 0)
    win = mx.concatenate([old[:, 1:], packed[:, None, :]], 1)
    for r in range(b_n):
        caches[r][1] = win[r : r + 1]
    parts = compress_index_nb(att, x, qr, caches, shareds, starts, c) if c.compress_ratios[att._layer] else None
    return window_attention_bq(att, q, win, parts, shareds[0], cos, sin, c)


def _can_use_nax_csa2_attn(t_n: int, c) -> bool:
    return (
        nax_csa2_attn_enabled()
        and mx.default_device() != mx.cpu
        and t_n >= 6
        and c.n_heads == 64
        and c.head_dim == 512
        and c.rope_head_dim == 64
    )


def _prepare_compressed_parts(parts, memo, t_n: int):
    """Build or reuse packed compressed KV buffer & index table across layers sharing a source."""
    if parts is None:
        return _dummy(mx.uint8), [0] * t_n, [0] * t_n, [0] * t_n, _dummy(mx.int32), 1
    key = [a for p in parts for a in p]
    cat = memo.get("_batched_compressed")
    if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
        ncs = [int(p.shape[1]) for p, _ in parts]
        cs_ = [i[0] if isinstance(i, tuple) else int(i.shape[-1]) for _, i in parts]
        cmax = max(max(cs_), 1)
        raw_ci = memo.get("_verify_ci_raw")
        if (
            raw_ci is not None
            and len(raw_ci[0]) == len(key)
            and all(a is b for a, b in zip(raw_ci[0], key))
        ):
            ci = raw_ci[1]
        else:
            ci = mx.concatenate(
                [
                    mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                    if i.shape[-1] < cmax
                    else i.reshape(1, -1).astype(mx.int32)
                    for _, i in parts
                ],
                0,
            )
        if all(p is parts[0][0] for p, _ in parts):
            offs = [0] * t_n
            pooled = parts[0][0].reshape(-1, parts[0][0].shape[-1]) if ncs[0] else _dummy(mx.uint8)
        else:
            valid = (ci >= 0) & (ci < mx.array(ncs, mx.int32)[:, None])
            slots = mx.where(valid, ci, 0)
            rows, offs, total, r = [], [], 0, 0
            while r < t_n:
                p, cnt = parts[r][0], cs_[r]
                end = r + 1
                while end < t_n and parts[end][0] is p and cs_[end] == cnt:
                    end += 1
                if ncs[r] and cnt:
                    rows.append(mx.take(p.reshape(-1, p.shape[-1]), slots[r:end, :cnt].reshape(-1), axis=0))
                    offs += [total + j * cnt for j in range(end - r)]
                    total += (end - r) * cnt
                else:
                    offs += [total] * (end - r)
                r = end
            ncs = [cs_[r] if ncs[r] else 0 for r in range(t_n)]
            pooled = mx.concatenate(rows, 0) if rows else _dummy(mx.uint8)
            ci = mx.where(valid, _arange_i32(1 << (cmax - 1).bit_length())[:cmax], -1)
        cat = (key, pooled, ncs, cs_, offs, ci, cmax)
        memo["_batched_compressed"] = cat
    _, pooled, ncs, cs_, offs, ci, cmax = cat
    return pooled, ncs, cs_, offs, ci, cmax


def _prepare_compressed_parts_mb(parts, memo, t_n: int):
    """Zero-copy multi-buffer compressed KV preparation for B >= 2 requests (2..16 unique buffers)."""
    key = [a for p in parts for a in p]
    cat = memo.get("_batched_compressed_mb")
    if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
        uniq_p = []
        p_ids = []
        for p, _ in parts:
            found = -1
            for ui, up in enumerate(uniq_p):
                if up is p:
                    found = ui
                    break
            if found < 0:
                found = len(uniq_p)
                uniq_p.append(p)
            p_ids.append(found)
        n_uniq = len(uniq_p)
        if n_uniq > 16:
            return None
        n_bufs = 2 if n_uniq <= 2 else 4 if n_uniq <= 4 else 8 if n_uniq <= 8 else 16
        ncs = [int(p.shape[1]) for p, _ in parts]
        cs_ = [i[0] if isinstance(i, tuple) else int(i.shape[-1]) for _, i in parts]
        cmax = max(max(cs_), 1)
        raw_ci = memo.get("_verify_ci_raw")
        if (
            raw_ci is not None
            and len(raw_ci[0]) == len(key)
            and all(a is b for a, b in zip(raw_ci[0], key))
        ):
            ci = raw_ci[1]
        else:
            ci = mx.concatenate(
                [
                    mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                    if i.shape[-1] < cmax
                    else i.reshape(1, -1).astype(mx.int32)
                    for _, i in parts
                ],
                0,
            )
        p_bufs = [
            up.reshape(-1, up.shape[-1]) if int(up.shape[1]) else _dummy(mx.uint8)
            for up in uniq_p
        ]
        while len(p_bufs) < n_bufs:
            p_bufs.append(_dummy(mx.uint8))
        cat = (key, p_bufs, n_bufs, ncs, cs_, p_ids, ci, cmax)
        memo["_batched_compressed_mb"] = cat
    _, p_bufs, n_bufs, ncs, cs_, p_ids, ci, cmax = cat
    return p_bufs, n_bufs, ncs, cs_, p_ids, ci, cmax


def window_attention_nax(
    att,
    q,
    win_buf,
    parts,
    memo,
    cos,
    sin,
    c,
    *,
    w_offs=None,
    wi=None,
    rope_q: bool = False,
    out_bf16: bool = False,
    tail_overlay=None,
    win_tail=None,
):
    """Metal 4 NAX Split-K Shared-KV CSA2 attention (bit-exact to window_attention_bq).

    Supports:
      - Shared linear window (`w_offs=[req*(W+R-1)+j]`, `wi=None`): zero R-way window copy.
      - PCTree gather window (`wi=tree_spec["win_idx"] [T, W]`, `win_buf=full[0]`): zero mx.take copy.
      - Per-query window (`w_offs=None`, `wi=None` -> `w_offs=[i*W]`).
      - Multi-buffer zero-copy compressed KV (`B=2..16` requests): zero mx.take copy of pooled rows.
      - Optional zero-append KV tail overlay (`tail_overlay=(kv_tail, ncs_total, tail_meta)`).
      - Optional fused Q RoPE (`rope_q=True`, eliminates 40 rope_activation dispatches/copies).
      - Optional direct BF16 `act_quant(o)` output (`out_bf16=True`, eliminates 40 fp32->bf16 casts).
    """
    t_n, w = int(q.shape[0]), c.window_size
    h, d = c.n_heads, c.head_dim
    mb_res = None
    if (
        parts is not None
        and nax_multibuf_pooled_enabled()
        and (tail_overlay is not None or not all(p is parts[0][0] for p, _ in parts))
    ):
        mb_res = _prepare_compressed_parts_mb(parts, memo, t_n)

    if mb_res is not None:
        p_bufs, n_bufs, ncs, cs_, offs, ci, cmax = mb_res
    else:
        pooled, ncs, cs_, offs, ci, cmax = _prepare_compressed_parts(parts, memo, t_n)
        p_bufs, n_bufs = None, 0

    use_tail = tail_overlay is not None and n_bufs > 0
    if use_tail:
        kv_tail, ncs_tot, tail_meta = tail_overlay
        ncs = ncs_tot
        kv_tail_in = kv_tail.reshape(-1, kv_tail.shape[-1]) if kv_tail.size else _dummy(mx.uint8)
    else:
        kv_tail_in, tail_meta = None, None

    wis = 1 if wi is not None else 0
    wi_arg = wi if wis else _dummy(mx.int32)
    if w_offs is None:
        w_offs = [0] * t_n if wis else [i * w for i in range(t_n)]

    max_count = max(w + cr for cr in cs_)
    if 16 <= t_n <= 48 and max_count > 128:
        mode_k, sk = "v3_db_bk128", 128
    elif t_n >= 16 and max_count > 128:
        mode_k, sk = "v3_bk128", 128
    elif t_n >= 49:
        mode_k, sk = "v3_multi", 128
    else:
        mode_k, sk = "v3_bk64", 64
    nb = max(1, (max_count + sk - 1) // sk)
    meta_key = (w, tuple(cs_), tuple(ncs), tuple(offs), tuple(w_offs), cmax, nb, n_bufs)
    meta_cache = memo.setdefault("_nax_meta_q", {})
    meta_q = meta_cache.get(meta_key)
    if meta_q is None:
        meta_q = mx.array([[w, cs_[i], ncs[i], offs[i], w_offs[i], cmax, nb] for i in range(t_n)], mx.int32)
        meta_cache[meta_key] = meta_q

    rq_flag = 1 if rope_q else 0
    use_wt = win_tail is not None
    win_args = [win_buf, mx.contiguous(win_tail)] if use_wt else [win_buf]
    if use_tail:
        in_list = [q, *win_args, *p_bufs, kv_tail_in, wi_arg, ci, meta_q, tail_meta, _const((d**-0.5,)), cos, sin]
    elif n_bufs:
        in_list = [q, *win_args, *p_bufs, wi_arg, ci, meta_q, _const((d**-0.5,)), cos, sin]
    else:
        in_list = [q, *win_args, pooled, wi_arg, ci, meta_q, _const((d**-0.5,)), cos, sin]

    if mode_k == "v3_db_bk128":
        kern = (
            DL.attn_nax_v3_db_bk128_mb_kernel(n_bufs, tail=use_tail, win_tail=use_wt)
            if n_bufs
            else DL.attn_nax_v3_db_bk128_kernel(win_tail=use_wt)
        )
        pv, den, bm = kern(
            inputs=in_list,
            template=[("H", h), ("WIS", wis), ("ROPE_Q", rq_flag)],
            grid=(nb * 128, t_n, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_n * h * nb * d,), (t_n * h * nb,), (t_n * h * nb,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
        )
    elif mode_k == "v3_bk128":
        kern = (
            DL.attn_nax_v3_bk128_mb_kernel(n_bufs, tail=use_tail, win_tail=use_wt)
            if n_bufs
            else DL.attn_nax_v3_bk128_kernel(win_tail=use_wt)
        )
        pv, den, bm = kern(
            inputs=in_list,
            template=[("H", h), ("WIS", wis), ("ROPE_Q", rq_flag)],
            grid=(nb * 128, t_n, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_n * h * nb * d,), (t_n * h * nb,), (t_n * h * nb,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
        )
    elif mode_k == "v3_multi":
        kern = (
            DL.attn_nax_v3_multi_mb_kernel(n_bufs, tail=use_tail, win_tail=use_wt)
            if n_bufs
            else DL.attn_nax_v3_multi_kernel(win_tail=use_wt)
        )
        pv, den, bm = kern(
            inputs=in_list,
            template=[("H", h), ("SPLIT_KEYS", sk), ("WIS", wis), ("ROPE_Q", rq_flag)],
            grid=(nb * 128, t_n, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_n * h * nb * d,), (t_n * h * nb,), (t_n * h * nb,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
        )
    else:
        kern = (
            DL.attn_nax_v3_splitk_mb_kernel(n_bufs, tail=use_tail, win_tail=use_wt)
            if n_bufs
            else DL.attn_nax_v3_splitk_kernel(win_tail=use_wt)
        )
        pv, den, bm = kern(
            inputs=in_list,
            template=[("H", h), ("WIS", wis), ("ROPE_Q", rq_flag)],
            grid=(nb * 128, t_n, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_n * h * nb * d,), (t_n * h * nb,), (t_n * h * nb,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
        )
    merge_k = DL.attn_nax_merge_bf16_kernel() if out_bf16 else DL.attn_nax_merge_kernel()
    return merge_k(
        inputs=[pv, den, bm, att.attn_sink, meta_q, cos, sin],
        template=[("H", h), ("SPLIT_KEYS", sk)],
        grid=(h * 128, t_n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_n * h * d,)],
        output_dtypes=[mx.bfloat16 if out_bf16 else mx.float32],
    )[0].reshape(t_n, h * d)


def window_attention_bq(att, q, win, parts, memo, cos, sin, c, *, rope_q: bool = False, out_bf16: bool = False):
    """Split attention of B queries with a query grid axis: query b attends to the full
    window win[b] ([B, window_size, row bytes], oldest first) and to its compressed rows and
    selected indices parts[b] (None for a layer without compression). Per query the keys,
    their order and the arithmetic are attention_core's. memo (a dict that lives for the
    forward) keeps the kernels' compressed rows for the layers that reuse a source layer's
    arrays. Returns act_quant(o) [B, H*D]."""
    b_n, w = q.shape[0], c.window_size
    if _can_use_nax_csa2_attn(int(b_n), c):
        return window_attention_nax(
            att, q, win, parts, memo, cos, sin, c, rope_q=rope_q, out_bf16=out_bf16
        )
    h, d = c.n_heads, c.head_dim
    if parts is not None:
        # Layers that reuse a source layer's rows get the same arrays back: build once.
        # The entry holds those arrays, so an identity match can never be a recycled id().
        key = [a for p in parts for a in p]
        cat = memo.get("_batched_compressed")
        if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
            ncs = [int(p.shape[1]) for p, _ in parts]
            cs_ = [int(i.shape[-1]) for _, i in parts]
            cmax = max(max(cs_), 1)
            ci = mx.concatenate([mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                                 if i.shape[-1] < cmax else i.reshape(1, -1).astype(mx.int32) for _, i in parts], 0)
            if all(p is parts[0][0] for p, _ in parts):
                # One array for the block (compress_index_block): a query's indices stay below
                # its own row count, so all queries can read the block's rows.
                offs = [0] * b_n
                pooled = parts[0][0].reshape(-1, parts[0][0].shape[-1]) if ncs[0] else _dummy(mx.uint8)
            else:
                # Each query's selected rows (slot j reads row j): whole arrays grow with the context.
                # Consecutive queries of one request share a gather.
                valid = (ci >= 0) & (ci < mx.array(ncs, mx.int32)[:, None])
                slots = mx.where(valid, ci, 0)
                rows, offs, total, r = [], [], 0, 0
                while r < b_n:
                    p, cnt = parts[r][0], cs_[r]
                    end = r + 1
                    while end < b_n and parts[end][0] is p and cs_[end] == cnt:
                        end += 1
                    if ncs[r] and cnt:
                        rows.append(mx.take(p.reshape(-1, p.shape[-1]), slots[r:end, :cnt].reshape(-1), axis=0))
                        offs += [total + j * cnt for j in range(end - r)]
                        total += (end - r) * cnt
                    else:
                        offs += [total] * (end - r)
                    r = end
                ncs = [cs_[r] if ncs[r] else 0 for r in range(b_n)]
                pooled = mx.concatenate(rows, 0) if rows else _dummy(mx.uint8)
                # Power-of-two lengths bound the cached aranges while the selection width grows.
                ci = mx.where(valid, _arange_i32(1 << (cmax - 1).bit_length())[:cmax], -1)
            cat = (key, pooled, ncs, cs_, offs, ci, cmax)
            memo["_batched_compressed"] = cat
        _, pooled, ncs, cs_, offs, ci, cmax = cat
    else:
        pooled, ncs, cs_, offs, ci, cmax = _dummy(mx.uint8), [0] * b_n, [0] * b_n, [0] * b_n, _dummy(mx.int32), 1
    nbs = [max(1, (w + cr + 63) // 64) for cr in cs_]
    nbmax = max(nbs)
    # Slots 6 and 7 are the kernels' slice strides: ci's column count and the output block count.
    meta = mx.array([[w, cs_[r], w, ncs[r], nbs[r], offs[r], cmax, nbmax] for r in range(b_n)], mx.int32)
    tmpl = [("D", d), ("H", h), ("WSTRIDE", w * (d + d // 32)), ("WIS", 0)]
    grid = (h // 8 * 1024, nbmax, b_n)
    s, bmax = DL.kernel("attn_scores_bq")(
        inputs=[q, win, pooled, _arange_i32(w), ci, meta, _const((d**-0.5,))],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * 64,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv_bq")(
        inputs=[win, pooled, _arange_i32(w), ci, meta, s, bmax],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * d,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge_bq")(
        inputs=[pv, den, bmax, att.attn_sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * d,)], output_dtypes=[mx.float32])[0].reshape(b_n, h * d)


def window_attention_verify_rq(att, q, win_shared, parts, memo, cos, sin, c, b_n, r_n):
    """Gate 2.5 fused shared-KV verify attention for B >= 1 requests, R >= 2 tokens each.

    win_shared has shape [B, W + R - 1, WROW] (full[:, 1:]), eliminating R-way window
    duplication. Runs single-pass MMA Flash-Verify (Q@K^T + online softmax + P@V +
    sink/conjugate-RoPE/act_quant), eliminating S/PV/DEN/BMAX intermediate DRAM buffers
    and o_merge_bq launches. Returns act_quant(o) [B * R, H * D].
    """
    w, h, d = c.window_size, c.n_heads, c.head_dim
    t_n = b_n * r_n
    if parts is not None:
        key = [a for p in parts for a in p]
        cat = memo.get("_verify_rq_compressed")
        if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
            ncs_all = [int(p.shape[1]) for p, _ in parts]
            cs_all = [int(i.shape[-1]) for _, i in parts]
            cmax = max(max(cs_all), 1)
            ci = mx.concatenate(
                [
                    mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                    if i.shape[-1] < cmax
                    else i.reshape(1, -1).astype(mx.int32)
                    for _, i in parts
                ],
                0,
            )
            if all(p is parts[0][0] for p, _ in parts):
                offs = [0] * t_n
                ncs = [ncs_all[0]] * t_n
                pooled = parts[0][0].reshape(-1, parts[0][0].shape[-1]) if ncs_all[0] else _dummy(mx.uint8)
            else:
                rows, offs, ncs, total = [], [], [], 0
                ci_parts = []
                for req in range(b_n):
                    base_q = req * r_n
                    p0 = parts[base_q][0]
                    nc_r = ncs_all[base_q]
                    c_r = max(cs_all[base_q : base_q + r_n])
                    same_p = all(parts[base_q + j][0] is p0 for j in range(r_n))
                    if nc_r == 0 or c_r == 0:
                        offs += [total] * r_n
                        ncs += [0] * r_n
                        ci_parts.append(mx.full((r_n, cmax), -1, dtype=mx.int32))
                    elif same_p and nc_r <= r_n * c_r:
                        rows.append(p0.reshape(-1, p0.shape[-1]))
                        offs += [total] * r_n
                        ncs += [nc_r] * r_n
                        total += nc_r
                        ci_parts.append(ci[base_q : base_q + r_n])
                    else:
                        ci_req = ci[base_q : base_q + r_n, :c_r]
                        valid = (ci_req >= 0) & (ci_req < nc_r)
                        slots = mx.where(valid, ci_req, 0)
                        if same_p:
                            rows.append(mx.take(p0.reshape(-1, p0.shape[-1]), slots.reshape(-1), axis=0))
                        else:
                            for j in range(r_n):
                                pj = parts[base_q + j][0]
                                rows.append(mx.take(pj.reshape(-1, pj.shape[-1]), slots[j], axis=0))
                        offs += [total + j * c_r for j in range(r_n)]
                        ncs += [c_r] * r_n
                        total += r_n * c_r
                        local_idx = _arange_i32(1 << (c_r - 1).bit_length())[:c_r]
                        mapped = mx.where(valid, local_idx, -1)
                        if c_r < cmax:
                            mapped = mx.pad(mapped, [(0, 0), (0, cmax - c_r)], constant_values=-1)
                        ci_parts.append(mapped)
                pooled = mx.concatenate(rows, 0) if rows else _dummy(mx.uint8)
                ci = mx.concatenate(ci_parts, 0)
            cat = (key, pooled, ncs, cs_all, offs, ci, cmax)
            memo["_verify_rq_compressed"] = cat
        _, pooled, ncs, cs_all, offs, ci, cmax = cat
    else:
        pooled = _dummy(mx.uint8)
        ncs = [0] * t_n
        cs_all = [0] * t_n
        offs = [0] * t_n
        ci = _dummy(mx.int32)
        cmax = 1

    nbs = [max(1, (w + cr + 63) // 64) for cr in cs_all]
    meta_q = mx.array([[w, cs_all[i], ncs[i], nbs[i], offs[i]] for i in range(t_n)], mx.int32)
    return DL.kernel("attn_flash_verify_bq")(
        inputs=[q, win_shared, pooled, ci, meta_q, att.attn_sink, cos, sin, _const((d**-0.5,))],
        template=[("D", d), ("H", h), ("RD", c.rope_head_dim), ("W", w), ("R", r_n), ("CMAX", cmax)],
        grid=(h // 8 * 1024, t_n, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(t_n * h * d,)],
        output_dtypes=[mx.float32],
    )[0].reshape(t_n, h * d)


def decode_block_nb(
    blk, h, pre, caches, shareds, starts, c, together=True, *, prev_hc=None, defer_hc_post=False
):
    """decode_block for B requests at their own positions. h: [B, 1, hc, dim] bf16, pre:
    [B, 1, hc]; caches / shareds / starts: per request. Weight-streaming kernels run once for
    the batch; window, compressor, indexer and attention run per request."""
    b_n = h.shape[0]
    hc, dim = c.hc_mult, c.dim
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    hf = h.reshape(b_n, hc * dim)
    if prev_hc is not None:
        f_prev, fo_prev, fc_prev = prev_hc
        coef_a, x, xq, hf = mix_nb(
            blk, "attn", c, hf, pre.reshape(b_n, hc), sub=f_prev, post=fo_prev, comb=fc_prev
        )
    else:
        coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(b_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    exact = getattr(blk, "_omlx_verify_exact", False) and not getattr(blk, "_omlx_fast_standard_decode", False)
    tiles = DM.use_mma(b_n) or exact
    # Below MMA_MIN_BATCH, MXFP8 projections take matrix tiles only where requests verify
    # together (their shared verify runs on tiles); the rows kernels are faster there.
    mx_tiles = DM.use_mma(b_n) or (together and exact)
    qa, kv_in = gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mx_tiles)
    cs_cache = shareds[0].setdefault("_cos_sin_cache", {})
    cs_key = (bool(ratio), tuple(starts))
    cs_pair = cs_cache.get(cs_key)
    if cs_pair is None:
        cs_pair = _cos_sin_nb(c, bool(ratio), starts)
        cs_cache[cs_key] = cs_pair
    cos, sin = cs_pair
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = wqb_rope_nb(att, qrq, cos, sin, c, mx_tiles)
    oq = batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c)
    if oq is None:   # a request still filling its window: per-request attention
        xs, qrs, qs, ps = mx.split(x, b_n), mx.split(qr, b_n), mx.split(q, b_n), mx.split(packed, b_n)
        cs, ss = mx.split(cos, b_n), mx.split(sin, b_n)
        oq = mx.concatenate([attention_core(att, xs[r].reshape(-1), qrs[r].reshape(-1), qs[r].reshape(-1), ps[r].reshape(-1),
                                            caches[r], shareds[r], starts[r], cs[r].reshape(-1), ss[r].reshape(-1), c)[None]
                             for r in range(b_n)])
    yq = woa_nb(att, oq, c, tiles)
    a = blk.sum_ranks(gemv_fp8_nb(yq, att.wo_b, mma=mx_tiles)[0])
    coef_f, x2, _, h2 = mix_nb(
        blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac, out_bf16=True, need_xq=False
    )
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f_out, moe_idx, _ = DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=tiles, return_flat_idx=True)
    if _opt210 is not None and _opt210.is_enabled():
        _opt210.record_moe_indices(moe_idx)
    f = blk.sum_ranks(f_out)
    if defer_hc_post:
        return h2.reshape(b_n, 1, hc, dim), fp.reshape(b_n, 1, hc), (f, fo, fc)
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, 1, hc, dim), fp.reshape(b_n, 1, hc)


def decode_block_verify(blk, h, pre, cache, shared, start, c, *, prev_hc=None, defer_hc_post=False):
    """Block.__call__ for an MTP verify block: R consecutive tokens of one request at
    positions start .. start + R - 1 (h: [1, R, hc, dim] bf16, pre: [1, R, hc])."""
    return decode_block_verify_nb(
        blk, h, pre, [cache], [shared], [start], c, prev_hc=prev_hc, defer_hc_post=defer_hc_post
    )


@lru_cache(maxsize=64)
def _tree_spec_cached(parents_key, depths_key, window_size):
    """Cached pure-Python/NumPy ancestor paths and base `[T, W]` window indices."""
    t_n = len(parents_key)
    ancestors = []
    win_rows = np.empty((t_n, window_size), dtype=np.int32)
    base_range = np.arange(window_size, dtype=np.int32)
    for j in range(t_n):
        anc = []
        cur = j
        while cur >= 0:
            anc.append(cur)
            cur = parents_key[cur]
        anc.reverse()
        ancestors.append(tuple(anc))
        d = len(anc) - 1
        keep_old = window_size - (d + 1)
        if keep_old > 0:
            win_rows[j, :keep_old] = base_range[d + 1 :]
        for k_a, a in enumerate(anc):
            win_rows[j, keep_old + k_a] = window_size + a
    return tuple(ancestors), win_rows


def build_tree_spec(tree_parents, tree_depths, window_size, *, need_mx: bool = True):
    """Precompute per-node ancestor paths and `[T, W]` local-window gather indices."""
    parents_key = tuple(int(p) for p in tree_parents)
    depths_key = tuple(int(d) for d in tree_depths)
    ancestors, win_rows_np = _tree_spec_cached(parents_key, depths_key, int(window_size))
    return {
        "parents": parents_key,
        "depths": depths_key,
        "ancestors": ancestors,
        "win_idx_np": win_rows_np,
        "win_idx": mx.array(win_rows_np, dtype=mx.int32) if need_mx else None,
    }


def _compress_index_tree(att, x, qr, cache, shared, start, tree_spec, c):
    """Exact branch-aware CSA/HCA compressor + indexer for a B=1 verify tree.

    Zero full-cache copy (uses growth.append's double-buffered O(1) append) and
    zero new Metal kernels; bit-exact to running single-token decode along each
    node's ancestor path for both ratio=1 (layer 20..39) and ratio=2 (layers 2..19).
    """
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return shared["block_parts"]

    t_n = int(x.shape[0])
    x3 = x.reshape(1, t_n, -1)
    parents = tree_spec["parents"]
    depths = tree_spec["depths"]
    ancestors = tree_spec["ancestors"]
    positions = [start + d for d in depths]
    base_n = start // ratio
    state = getattr(cache, "_mtp_verify_state", None)

    if kv_source:
        old_kv = cache[2]
        old_kv = (
            old_kv[:, :base_n]
            if old_kv is not None
            else pack_activation(
                mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True
            )
        )
        old_ik = cache[3]
        old_ik = (
            old_ik[:, :base_n]
            if old_ik is not None
            else pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
        )
        comp = att.compressor
        if ratio == 1:
            latent = comp.norm(_rows(comp.wkv, x3))  # [1, T, head_dim]
            new_pos = positions
            m_new = t_n
            node_new_slots = [list(anc) for anc in ancestors]
            odd_slot = None
            comp_extra = None
        else:
            # ratio == 2 (DeepSeek-V4.1 layers 2, 8, 14)
            x32 = x3.astype(mx.float32)
            kv_new, gate_new = _rows(comp.wkv, x32), _rows(comp.wgate, x32)
            rem = start % ratio
            old_kv4 = cache[4][:, :rem] if rem else None
            old_gate5 = cache[5][:, :rem] if rem else None
            pool_kv = mx.concatenate([old_kv4, kv_new], 1) if rem else kv_new
            pool_gate = mx.concatenate([old_gate5, gate_new], 1) if rem else gate_new
            off = rem
            odd_nodes = [u for u in range(t_n) if (start + depths[u]) % ratio == ratio - 1]
            odd_slot = {u: idx_m for idx_m, u in enumerate(odd_nodes)}
            m_new = len(odd_nodes)
            if m_new > 0:
                pair_idx = []
                for u in odd_nodes:
                    # Collect exact ratio tokens ending at u along its ancestor chain
                    chain = []
                    cur = u
                    pend_idx = rem - 1
                    for _ in range(ratio):
                        if cur >= 0:
                            chain.append(off + cur)
                            cur = parents[cur]
                        else:
                            chain.append(pend_idx)
                            pend_idx -= 1
                    chain.reverse()
                    pair_idx.extend(chain)
                p_arr = mx.array(pair_idx, dtype=mx.int32)
                pkv = mx.take(pool_kv, p_arr, axis=1).reshape(1, m_new, ratio, -1)
                pgate = mx.take(pool_gate, p_arr, axis=1).reshape(1, m_new, ratio, -1)
                pooled = mx.sum(pkv * mx.softmax(pgate, axis=2), axis=2)
                latent = comp.norm(pooled.astype(x.dtype))
                new_pos = [((start + depths[u]) // ratio) * ratio for u in odd_nodes]
            else:
                latent = None
                new_pos = []
            node_new_slots = [
                [odd_slot[u] for u in anc if u in odd_slot] for anc in ancestors
            ]
            comp_extra = (kv_new, gate_new, old_kv4, old_gate5, odd_slot)

        if m_new > 0:
            new_kv = pack_activation(
                rope(latent, new_pos, c, True), bits=4, group_size=16, e4m3_scale=True
            )
            new_ik = pack_activation(
                rope(att.indexer.k_norm(_rows(att.indexer.wk, latent)), new_pos, c, True),
                bits=4,
            )
            all_kv = growth.append(cache, 2, old_kv, new_kv, base_n)
            all_ik = growth.append(cache, 3, old_ik, new_ik, base_n)
        else:
            new_kv = pack_activation(
                mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True
            )
            new_ik = pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
            all_kv = old_kv
            all_ik = old_ik
        cache[2] = all_kv
        cache[3] = all_ik
        if state is not None:
            state["tree_kv_ik"] = (ratio, base_n, new_kv, new_ik, comp_extra)

        shared["tree_kv"] = all_kv
        shared["tree_ik"] = all_ik
        shared["tree_base_n"] = base_n
        shared["tree_m_new"] = m_new
        shared["tree_new_slots"] = node_new_slots

    all_kv = shared["tree_kv"]
    all_ik = shared["tree_ik"]
    base_n = shared["tree_base_n"]
    m_new = shared["tree_m_new"]
    node_new_slots = shared["tree_new_slots"]

    if index_source:
        idx = att.indexer
        q_idx, w_idx = _index_queries(idx, x3, qr.reshape(1, t_n, -1), positions)
        if not (0 <= c.candidate_source_layer < layer):
            total_w = base_n + m_new
            # Single fused packed_index_scores_rows launch over all_ik [base_n + m_new]
            raw_scores = packed_index_scores_rows(
                q_idx,
                [all_ik],
                w_idx,
                [total_w * ratio] * t_n,
                ratio,
                [total_w] * t_n,
                None,
                key_indices=[0] * t_n,
            )
            counts = [
                min(c.index_topk, base_n + len(node_new_slots[j])) for j in range(t_n)
            ]
            if 0 < m_new <= 32:
                # Zero-copy tail bitmask directly inside index_select_rows (avoids copying
                # full [1, T, base_n] raw_scores at 100K/240K!).
                t_masks = []
                for j in range(t_n):
                    m_bits = 0
                    for s in node_new_slots[j]:
                        m_bits |= 1 << int(s)
                    t_masks.append(m_bits)
                ids_list = index_select_rows(
                    raw_scores, [total_w] * t_n, counts, None, tail_base=base_n, tail_masks=t_masks
                )
            elif m_new > 32:
                anc_mask_py = [[False] * m_new for _ in range(t_n)]
                for j in range(t_n):
                    for s in node_new_slots[j]:
                        anc_mask_py[j][s] = True
                anc_mask = mx.array(anc_mask_py, dtype=mx.bool_)[None, :, :]
                neg_inf = mx.array(float("-inf"), dtype=mx.float32)
                tail_masked = mx.where(anc_mask, raw_scores[:, :, base_n:], neg_inf)
                scores = mx.concatenate([raw_scores[:, :, :base_n], tail_masked], axis=-1)
                ids_list = index_select_rows(scores, [total_w] * t_n, counts, None)
            else:
                ids_list = index_select_rows(raw_scores, [total_w] * t_n, counts, None)

            if layer == c.candidate_source_layer:
                bs = c.candidate_block_size
                full_blks = base_n // bs
                rem_hist = base_n - full_blks * bs
                n_logical_list = [base_n + len(node_new_slots[j]) for j in range(t_n)]
                n_blks_list = [(nl + bs - 1) // bs for nl in n_logical_list]
                max_nb = max(n_blks_list)
                nb_tail = max_nb - full_blks

                if full_blks > 0:
                    full_blk_max = mx.max(
                        raw_scores[:, :, : full_blks * bs].reshape(1, t_n, full_blks, bs),
                        axis=-1,
                    )
                else:
                    full_blk_max = mx.zeros((1, t_n, 0), dtype=mx.float32)

                # Vectorized trailing 1..2 block max across all T nodes in ONE gather!
                tail_src = raw_scores[:, :, full_blks * bs : total_w]  # [1, T, rem_hist + m_new]
                pad_slot = rem_hist + m_new
                tail_src_pad = mx.pad(
                    tail_src, [(0, 0), (0, 0), (0, 1)], constant_values=float("-inf")
                )  # [1, T, rem_hist + m_new + 1]
                tail_len = nb_tail * bs
                gather_idx = []
                latest_mask = []
                for j in range(t_n):
                    row_i = list(range(rem_hist)) + [rem_hist + s for s in node_new_slots[j]]
                    row_i.extend([pad_slot] * (tail_len - len(row_i)))
                    gather_idx.append(row_i)
                    latest_rel = (n_logical_list[j] - 1) // bs - full_blks
                    latest_mask.append([b == latest_rel for b in range(nb_tail)])
                g_arr = mx.array(gather_idx, dtype=mx.int32)[None, :, :]  # [1, T, tail_len]
                tail_vals = mx.take_along_axis(tail_src_pad, g_arr, axis=-1)
                tail_blk_max = mx.max(tail_vals.reshape(1, t_n, nb_tail, bs), axis=-1)
                l_mask = mx.array(latest_mask, dtype=mx.bool_)[None, :, :]
                tail_blk_max = mx.where(
                    l_mask, mx.array(float("inf"), dtype=mx.float32), tail_blk_max
                )
                block_scores = mx.concatenate([full_blk_max, tail_blk_max], axis=-1)
                block_counts = [min(c.candidate_topk_blocks, nb) for nb in n_blks_list]
                blk_list = index_select_rows(block_scores, n_blks_list, block_counts, None)
                # Pre-pad block candidates & physical remap table ONCE for layers 24,28,32,36
                max_bc = max(block_counts)
                all_blks = mx.concatenate(
                    [
                        b
                        if int(b.shape[-1]) == max_bc
                        else mx.pad(b, [(0, 0), (0, 0), (0, max_bc - int(b.shape[-1]))], constant_values=-1)
                        for b in blk_list
                    ],
                    axis=1,
                )
                logical_all = idx.candidate_rows(all_blks)  # [1, T, max_bc * bs]
                max_anc = max(len(s) for s in node_new_slots)
                phys_tbl_py = [
                    [base_n + s for s in node_new_slots[j]]
                    + [-1] * (max_anc + 1 - len(node_new_slots[j]))
                    for j in range(t_n)
                ]
                phys_tbl = mx.array(phys_tbl_py, dtype=mx.int32)[None, :, :]  # [1, T, max_anc + 1]
                rel_all = mx.clip(logical_all - base_n, 0, max_anc)
                phys_all = mx.where(
                    logical_all < base_n,
                    logical_all,
                    mx.take_along_axis(phys_tbl, rel_all, axis=-1),
                )
                shared["tree_phys_candidates"] = phys_all
                shared["tree_cand_widths"] = [bc * bs for bc in block_counts]
        else:
            # Candidate-consumer layers (24, 28, 32, 36): zero per-layer candidate rebuild!
            candidates = shared["tree_phys_candidates"]
            widths = shared["tree_cand_widths"]
            counts = [
                min(c.index_topk, base_n + len(node_new_slots[j]), widths[j])
                for j in range(t_n)
            ]
            scores = packed_index_scores_rows(
                q_idx,
                [all_ik],
                w_idx,
                [(base_n + m_new) * ratio] * t_n,
                ratio,
                widths,
                candidates,
                key_indices=[0] * t_n,
            )
            ids_list = index_select_rows(scores, widths, counts, candidates)

        if getattr(att, "_dfly_capture_top", False):
            cache._dfly_top_idx = [x[0, 0] for x in ids_list]
            cache._dfly_anchor_top = ids_list[0][0, 0]
        shared["block_parts"] = [(all_kv, ids_list[j]) for j in range(t_n)]

    return shared["block_parts"]


def _compress_index_tree_nb(att, x, qr, caches, shareds, starts, r_n, c, *, r_ns=None):
    """Wave 28B/37: Batched branch-aware CSA/HCA compressor + sparse indexer across B trees.

    Supports both uniform `r_n` and heterogeneous per-request `r_ns` (Wave 37 water-filling).
    Replaces B serial `_compress_index_tree` calls with ONE batched compressor projection, ONE
    batched `idx.wk` / `_index_queries`, ONE `packed_index_scores_rows`, and ONE
    `index_select_rows` with per-row `tail_base` + `tail_masks`. Bit-exact to per-request.
    """
    from .language import rope

    b_n = len(caches)
    layer = att._layer
    ratio = c.compress_ratios[layer]
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return [part for r in range(b_n) for part in shareds[r]["block_parts"]]

    if r_ns is None:
        r_ns_l = [int(r_n)] * b_n
    else:
        r_ns_l = [int(v) for v in r_ns]
    r_offs = [0] * b_n
    t_n = 0
    for r in range(b_n):
        r_offs[r] = t_n
        t_n += r_ns_l[r]
    specs = [shareds[r]["_tree_spec"] for r in range(b_n)]
    positions_all = [starts[r] + d for r in range(b_n) for d in specs[r]["depths"]]

    if kv_source:
        comp = att.compressor
        old_kvs = []
        old_iks = []
        base_ns = []
        for r in range(b_n):
            bn = starts[r] // ratio
            base_ns.append(bn)
            okv = caches[r][2]
            old_kvs.append(
                okv[:, :bn]
                if okv is not None
                else pack_activation(
                    mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True
                )
            )
            oik = caches[r][3]
            old_iks.append(
                oik[:, :bn]
                if oik is not None
                else pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
            )

        latents = [None] * b_n
        new_pos_list = [[] for _ in range(b_n)]
        m_news = [0] * b_n
        node_new_slots_list = [[] for _ in range(b_n)]
        comp_extras = [None] * b_n

        if ratio == 1:
            lat_all = comp.norm(_rows(comp.wkv, x.reshape(1, t_n, -1)))
            for r in range(b_n):
                ro, ri = r_offs[r], r_ns_l[r]
                latents[r] = lat_all[:, ro : ro + ri]
                new_pos_list[r] = [starts[r] + d for d in specs[r]["depths"]]
                m_news[r] = ri
                node_new_slots_list[r] = [list(anc) for anc in specs[r]["ancestors"]]
        else:
            x32_all = x.reshape(1, t_n, -1).astype(mx.float32)
            fused_comp = (
                _get_fused_ab(comp.wkv, comp.wgate)
                if (
                    batch_index_proj_enabled()
                    and mx.default_device() != mx.cpu
                    and hasattr(comp.wkv, "bits")
                    and hasattr(comp.wgate, "bits")
                )
                else None
            )
            if fused_comp is not None:
                wab, sab, bab, na_f = fused_comp
                kvg_all = mx.quantized_matmul(
                    x32_all, wab, sab, bab, transpose=True,
                    group_size=comp.wkv.group_size, bits=comp.wkv.bits, mode=comp.wkv.mode,
                )
                kv_all, gate_all = kvg_all[..., :na_f], kvg_all[..., na_f:]
            else:
                kv_all = _rows(comp.wkv, x32_all)
                gate_all = _rows(comp.wgate, x32_all)

            # Wave 33B: Vectorized cross-batch ratio==2 pooling (replaces B*7 per-request ops
            # with ONE concatenate + take + softmax + sum + norm per compressor layer, bit-exact!).
            pool_kv_chunks = [kv_all]
            pool_gate_chunks = [gate_all]
            extra_off = t_n
            all_pair_idx = []
            pooled_reqs = []
            for r in range(b_n):
                ro, ri = r_offs[r], r_ns_l[r]
                kv_new = kv_all[:, ro : ro + ri]
                gate_new = gate_all[:, ro : ro + ri]
                start = starts[r]
                parents = specs[r]["parents"]
                depths = specs[r]["depths"]
                ancestors = specs[r]["ancestors"]
                rem = start % ratio
                if rem:
                    old_kv4 = caches[r][4][:, :rem]
                    old_gate5 = caches[r][5][:, :rem]
                    old_base = extra_off
                    pool_kv_chunks.append(old_kv4)
                    pool_gate_chunks.append(old_gate5)
                    extra_off += rem
                else:
                    old_kv4 = None
                    old_gate5 = None
                    old_base = 0
                r_base = ro
                odd_nodes = [u for u in range(ri) if (start + depths[u]) % ratio == ratio - 1]
                odd_slot = {u: idx_m for idx_m, u in enumerate(odd_nodes)}
                m_new = len(odd_nodes)
                m_news[r] = m_new
                if m_new > 0:
                    for u in odd_nodes:
                        chain = []
                        cur = u
                        pend_idx = rem - 1
                        for _ in range(ratio):
                            if cur >= 0:
                                chain.append(r_base + cur)
                                cur = parents[cur]
                            else:
                                chain.append(old_base + pend_idx)
                                pend_idx -= 1
                        chain.reverse()
                        all_pair_idx.extend(chain)
                    pooled_reqs.append((r, m_new))
                    new_pos_list[r] = [((start + depths[u]) // ratio) * ratio for u in odd_nodes]
                node_new_slots_list[r] = [
                    [odd_slot[u] for u in anc if u in odd_slot] for anc in ancestors
                ]
                comp_extras[r] = (kv_new, gate_new, old_kv4, old_gate5, odd_slot)
            if pooled_reqs:
                tot_m = sum(cnt_p for _, cnt_p in pooled_reqs)
                pool_kv_cat = pool_kv_chunks[0] if len(pool_kv_chunks) == 1 else mx.concatenate(pool_kv_chunks, axis=1)
                pool_gate_cat = pool_gate_chunks[0] if len(pool_gate_chunks) == 1 else mx.concatenate(pool_gate_chunks, axis=1)
                p_arr = mx.array(all_pair_idx, dtype=mx.int32)
                pkv = mx.take(pool_kv_cat, p_arr, axis=1).reshape(1, tot_m, ratio, -1)
                pgate = mx.take(pool_gate_cat, p_arr, axis=1).reshape(1, tot_m, ratio, -1)
                pooled_all = mx.sum(pkv * mx.softmax(pgate, axis=2), axis=2).astype(x.dtype)
                normed = comp.norm(pooled_all)
                off_p = 0
                for r, cnt_p in pooled_reqs:
                    latents[r] = normed[:, off_p : off_p + cnt_p]
                    off_p += cnt_p

        non_empty = [(r, latents[r]) for r in range(b_n) if m_news[r] > 0]
        new_kv_map = {}
        new_ik_map = {}
        new_offs = [0] * b_n
        kv_cat = None
        ik_cat = None
        if non_empty:
            lat_cat = (
                non_empty[0][1]
                if len(non_empty) == 1
                else mx.concatenate([lt for _, lt in non_empty], axis=1)
            )
            pos_cat = [p for r, _ in non_empty for p in new_pos_list[r]]
            kv_cat = pack_activation(
                rope(lat_cat, pos_cat, c, True), bits=4, group_size=16, e4m3_scale=True
            )
            ik_cat = pack_activation(
                rope(att.indexer.k_norm(_rows(att.indexer.wk, lat_cat)), pos_cat, c, True),
                bits=4,
            )
            off_c = 0
            for r, _ in non_empty:
                cnt_c = m_news[r]
                new_offs[r] = off_c
                new_kv_map[r] = kv_cat[:, off_c : off_c + cnt_c]
                new_ik_map[r] = ik_cat[:, off_c : off_c + cnt_c]
                off_c += cnt_c

        from .kernels import _nax_cand_indexer_enabled, _nax_decode_indexer_enabled

        use_tail_overlay = (
            kv_tail_overlay_enabled()
            and mx.default_device() != mx.cpu
            and 2 <= b_n <= 16
            and _can_use_nax_csa2_attn(t_n, c)
            and nax_multibuf_pooled_enabled()
            and _nax_decode_indexer_enabled()
            and _nax_cand_indexer_enabled()
            and c.index_head_dim == 128
            and c.index_n_heads in (16, 32, 64)
            and x.dtype == mx.bfloat16
        )

        if use_tail_overlay:
            # Wave 41B: Zero-growth.append verify! Keep old_kvs/old_iks untouched during verify and
            # pass contiguous kv_cat/ik_cat as tail overlay to indexer + NAX attention; winning rows
            # are appended ONCE asynchronously in mtp_tree_commit_batch (100% bit-exact, -1.14ms!).
            kv_cat_in = (
                mx.contiguous(kv_cat)
                if kv_cat is not None
                else _empty((1, 1, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
            )
            ik_cat_in = (
                mx.contiguous(ik_cat)
                if ik_cat is not None
                else _empty((1, 1, c.index_head_dim // 2 + c.index_head_dim // 32), mx.uint8)
            )
            ncs_tot_rows = [base_ns[r] + m_news[r] for r in range(b_n) for _ in range(r_ns_l[r])]
            tail_meta_arr = mx.array(
                [[base_ns[r], new_offs[r]] for r in range(b_n) for _ in range(r_ns_l[r])],
                dtype=mx.int32,
            )
            shareds[0]["_tree_kv_overlay"] = (
                kv_cat_in,
                ik_cat_in,
                list(base_ns),
                list(new_offs),
                list(m_news),
                ncs_tot_rows,
                tail_meta_arr,
            )
            empty_kv_r = None
            empty_ik_r = None
            for r in range(b_n):
                bn = base_ns[r]
                if r in new_kv_map:
                    new_kv_r = new_kv_map[r]
                    new_ik_r = new_ik_map[r]
                else:
                    if empty_kv_r is None:
                        empty_kv_r = _empty((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
                        empty_ik_r = _empty((1, 0, c.index_head_dim // 2 + c.index_head_dim // 32), mx.uint8)
                    new_kv_r = empty_kv_r
                    new_ik_r = empty_ik_r
                st_r = getattr(caches[r], "_mtp_verify_state", None)
                if st_r is not None:
                    st_r["tree_kv_ik"] = (ratio, bn, new_kv_r, new_ik_r, comp_extras[r], True)
                shareds[r]["tree_kv"] = old_kvs[r]
                shareds[r]["tree_ik"] = old_iks[r]
                shareds[r]["tree_base_n"] = bn
                shareds[r]["tree_m_new"] = m_news[r]
                shareds[r]["tree_new_slots"] = node_new_slots_list[r]
        else:
            shareds[0]["_tree_kv_overlay"] = None
            for r in range(b_n):
                bn = base_ns[r]
                if r in new_kv_map:
                    new_kv_r = new_kv_map[r]
                    new_ik_r = new_ik_map[r]
                    all_kv_r = growth.append(caches[r], 2, old_kvs[r], new_kv_r, bn)
                    all_ik_r = growth.append(caches[r], 3, old_iks[r], new_ik_r, bn)
                else:
                    new_kv_r = pack_activation(
                        mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True
                    )
                    new_ik_r = pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
                    all_kv_r = old_kvs[r]
                    all_ik_r = old_iks[r]
                caches[r][2] = all_kv_r
                caches[r][3] = all_ik_r
                st_r = getattr(caches[r], "_mtp_verify_state", None)
                if st_r is not None:
                    st_r["tree_kv_ik"] = (ratio, bn, new_kv_r, new_ik_r, comp_extras[r])
                shareds[r]["tree_kv"] = all_kv_r
                shareds[r]["tree_ik"] = all_ik_r
                shareds[r]["tree_base_n"] = bn
                shareds[r]["tree_m_new"] = m_news[r]
                shareds[r]["tree_new_slots"] = node_new_slots_list[r]

    if index_source:
        idx = att.indexer
        q_idx, w_idx = _index_queries(idx, x[None], qr[None], positions_all)
        req_keys = [shareds[r]["tree_ik"] for r in range(b_n)]
        key_indices = [r for r in range(b_n) for _ in range(r_ns_l[r])]
        total_ws = [shareds[r]["tree_base_n"] + shareds[r]["tree_m_new"] for r in range(b_n)]
        score_pos = [total_ws[r] * ratio for r in range(b_n) for _ in range(r_ns_l[r])]
        raw_ids = None
        ov_info = shareds[0].get("_tree_kv_overlay")
        idx_tail_ov = (
            (ov_info[1], ov_info[2], ov_info[3], ov_info[4])
            if ov_info is not None
            else None
        )

        skip_cands = bool(shareds[0].get("_tree_skip_cands", False))
        if not (0 <= c.candidate_source_layer < layer) or skip_cands:
            widths = [total_ws[r] for r in range(b_n) for _ in range(r_ns_l[r])]
            raw_scores = packed_index_scores_rows(
                q_idx,
                req_keys,
                w_idx,
                score_pos,
                ratio,
                widths,
                None,
                key_indices=key_indices,
                tail_overlay=idx_tail_ov,
            )
            counts = [
                min(c.index_topk, shareds[r]["tree_base_n"] + len(shareds[r]["tree_new_slots"][j]))
                for r in range(b_n)
                for j in range(r_ns_l[r])
            ]
            t_bases = []
            t_masks = []
            for r in range(b_n):
                bn_r = shareds[r]["tree_base_n"]
                m_new_r = shareds[r]["tree_m_new"]
                slots_r = shareds[r]["tree_new_slots"]
                for j in range(r_ns_l[r]):
                    if m_new_r > 0:
                        m_bits = 0
                        for s in slots_r[j]:
                            m_bits |= 1 << int(s)
                        t_bases.append(bn_r)
                        t_masks.append(m_bits)
                    else:
                        t_bases.append(0xFFFFFFFF)
                        t_masks.append(0xFFFFFFFF)
            ks_all_pre = max(counts)
            can_skip_sl = (
                all(cnt == ks_all_pre for cnt in counts)
                and not getattr(att, "_dfly_capture_top", False)
                and _can_use_nax_csa2_attn(t_n, c)
            )
            ids_list, ids_raw = index_select_rows(
                raw_scores, widths, counts, None,
                tail_base=t_bases, tail_masks=t_masks, return_raw=True,
                bf16_scores=(q_idx.dtype == mx.bfloat16),
                skip_slices=can_skip_sl,
            )

            if layer == c.candidate_source_layer:
                bs = c.candidate_block_size
                # Wave 32D: When every request has <= candidate_topk_blocks blocks (all contexts <= 16,384),
                # ALL keys are candidates; skip redundant block-max/select/candidate_rows and let layers
                # 24/28/32/36 run direct contiguous CANDIDATES=False scoring (100% lossless!).
                if all(
                    (shareds[r]["tree_base_n"] + shareds[r]["tree_m_new"] + bs - 1) // bs
                    <= c.candidate_topk_blocks
                    for r in range(b_n)
                ):
                    shareds[0]["_tree_skip_cands"] = True
                else:
                    shareds[0]["_tree_skip_cands"] = False
                    blk_scores_list = []
                    n_blks_all = []
                    blk_counts_all = []
                    max_nblks = 0
                    for r in range(b_n):
                        ro, ri = r_offs[r], r_ns_l[r]
                        bn_r = shareds[r]["tree_base_n"]
                        m_new_r = shareds[r]["tree_m_new"]
                        tot_r = bn_r + m_new_r
                        slots_r = shareds[r]["tree_new_slots"]
                        rs_r = raw_scores[:, ro : ro + ri, :tot_r]
                        full_blks = bn_r // bs
                        rem_hist = bn_r - full_blks * bs
                        n_logical = [bn_r + len(slots_r[j]) for j in range(ri)]
                        n_blks = [(nl + bs - 1) // bs for nl in n_logical]
                        max_nb_r = max(n_blks)
                        nb_tail = max_nb_r - full_blks
                        if full_blks > 0:
                            full_bm = mx.max(
                                rs_r[:, :, : full_blks * bs].reshape(1, ri, full_blks, bs), axis=-1
                            )
                        else:
                            full_bm = mx.zeros((1, ri, 0), dtype=mx.float32)
                        tail_src = rs_r[:, :, full_blks * bs : tot_r]
                        pad_slot = rem_hist + m_new_r
                        tail_pad = mx.pad(
                            tail_src, [(0, 0), (0, 0), (0, 1)], constant_values=float("-inf")
                        )
                        tail_len = nb_tail * bs
                        g_idx = []
                        l_mask_py = []
                        for j in range(ri):
                            row_i = list(range(rem_hist)) + [rem_hist + s for s in slots_r[j]]
                            row_i.extend([pad_slot] * (tail_len - len(row_i)))
                            g_idx.append(row_i)
                            latest_rel = (n_logical[j] - 1) // bs - full_blks
                            l_mask_py.append([b_i == latest_rel for b_i in range(nb_tail)])
                        g_arr = mx.array(g_idx, dtype=mx.int32)[None, :, :]
                        tail_vals = mx.take_along_axis(tail_pad, g_arr, axis=-1)
                        tail_bm = mx.max(tail_vals.reshape(1, ri, nb_tail, bs), axis=-1)
                        tail_bm = mx.where(
                            mx.array(l_mask_py, dtype=mx.bool_)[None, :, :],
                            mx.array(float("inf"), dtype=mx.float32),
                            tail_bm,
                        )
                        bs_r = mx.concatenate([full_bm, tail_bm], axis=-1)
                        blk_scores_list.append(bs_r)
                        n_blks_all.extend(n_blks)
                        blk_counts_all.extend(min(c.candidate_topk_blocks, nb) for nb in n_blks)
                        if int(bs_r.shape[-1]) > max_nblks:
                            max_nblks = int(bs_r.shape[-1])
                    all_bs = mx.concatenate(
                        [
                            bs_r
                            if int(bs_r.shape[-1]) == max_nblks
                            else mx.pad(
                                bs_r, [(0, 0), (0, 0), (0, max_nblks - int(bs_r.shape[-1]))],
                                constant_values=float("-inf"),
                            )
                            for bs_r in blk_scores_list
                        ],
                        axis=1,
                    )
                    blk_list = index_select_rows(all_bs, n_blks_all, blk_counts_all, None)
                    for r in range(b_n):
                        ro, ri = r_offs[r], r_ns_l[r]
                        bn_r = shareds[r]["tree_base_n"]
                        slots_r = shareds[r]["tree_new_slots"]
                        bc_r = blk_counts_all[ro : ro + ri]
                        bl_r = blk_list[ro : ro + ri]
                        max_bc = max(bc_r)
                        all_blks = mx.concatenate(
                            [
                                b_i
                                if int(b_i.shape[-1]) == max_bc
                                else mx.pad(b_i, [(0, 0), (0, 0), (0, max_bc - int(b_i.shape[-1]))], constant_values=-1)
                                for b_i in bl_r
                            ],
                            axis=1,
                        )
                        logical_all = idx.candidate_rows(all_blks)
                        max_anc = max(len(s) for s in slots_r)
                        phys_tbl_py = [
                            [bn_r + s for s in slots_r[j]] + [-1] * (max_anc + 1 - len(slots_r[j]))
                            for j in range(ri)
                        ]
                        phys_tbl = mx.array(phys_tbl_py, dtype=mx.int32)[None, :, :]
                        rel_all = mx.clip(logical_all - bn_r, 0, max_anc)
                        phys_all = mx.where(
                            logical_all < bn_r,
                            logical_all,
                            mx.take_along_axis(phys_tbl, rel_all, axis=-1),
                        )
                        shareds[r]["tree_phys_candidates"] = phys_all
                        shareds[r]["tree_cand_widths"] = [bc * bs for bc in bc_r]
        else:
            cand_list = [shareds[r]["tree_phys_candidates"] for r in range(b_n)]
            most_c = max(int(ca.shape[-1]) for ca in cand_list)
            candidates = mx.concatenate(
                [
                    ca
                    if int(ca.shape[-1]) == most_c
                    else mx.pad(ca, [(0, 0), (0, 0), (0, most_c - int(ca.shape[-1]))], constant_values=-1)
                    for ca in cand_list
                ],
                axis=1,
            )
            widths = [
                shareds[r]["tree_cand_widths"][j]
                for r in range(b_n)
                for j in range(r_ns_l[r])
            ]
            counts = [
                min(c.index_topk, shareds[r]["tree_base_n"] + len(shareds[r]["tree_new_slots"][j]), widths[r_offs[r] + j])
                for r in range(b_n)
                for j in range(r_ns_l[r])
            ]
            scores = packed_index_scores_rows(
                q_idx,
                req_keys,
                w_idx,
                score_pos,
                ratio,
                widths,
                candidates,
                key_indices=key_indices,
                tail_overlay=idx_tail_ov,
            )
            ks_all_pre = max(counts)
            can_skip_sl = (
                all(cnt == ks_all_pre for cnt in counts)
                and not getattr(att, "_dfly_capture_top", False)
                and _can_use_nax_csa2_attn(t_n, c)
            )
            ids_list, ids_raw = index_select_rows(
                scores,
                widths,
                counts,
                candidates,
                return_raw=True,
                bf16_scores=(q_idx.dtype == mx.bfloat16),
                skip_slices=can_skip_sl,
            )

        ks_all = max(counts)
        if all(cnt == ks_all for cnt in counts):
            raw_ids = ids_raw[0]
        if ids_list is None:
            idx_ref = (ks_all, ids_raw)
            for r in range(b_n):
                ri = r_ns_l[r]
                kv_r = shareds[r]["tree_kv"]
                shareds[r]["block_parts"] = [(kv_r, idx_ref) for _ in range(ri)]
        else:
            for r in range(b_n):
                ro, ri = r_offs[r], r_ns_l[r]
                kv_r = shareds[r]["tree_kv"]
                if getattr(att, "_dfly_capture_top", False):
                    caches[r]._dfly_top_idx = [ids_list[ro + j][0, 0] for j in range(ri)]
                    caches[r]._dfly_anchor_top = ids_list[ro][0, 0]
                shareds[r]["block_parts"] = [
                    (kv_r, ids_list[ro + j]) for j in range(ri)
                ]
        if raw_ids is not None:
            all_parts = [part for r in range(b_n) for part in shareds[r]["block_parts"]]
            shareds[0].setdefault("_verify_batch_tree", {})["_verify_ci_raw"] = (
                [a for p in all_parts for a in p],
                raw_ids,
            )
            return all_parts

    return [part for r in range(b_n) for part in shareds[r]["block_parts"]]


def _verify_attention_tree(
    att, x, qr, q, packed, cos, sin, cache, shared, start, tree_spec, c,
    *, rope_q: bool = False, out_bf16: bool = False,
):
    """Exact branch-aware tree verify attention for B=1 (full window)."""
    t_n = int(x.shape[0])
    layer = att._layer
    ratio = c.compress_ratios[layer]
    state = getattr(cache, "_mtp_verify_state", None)
    old = cache[1]
    w = c.window_size
    old_len = min(start, w, 0 if old is None else int(old.shape[1]))
    if old_len != w:
        raise ValueError(f"tree verify requires full window ({w}), got {old_len}")
    new = packed.reshape(1, t_n, -1)
    full = mx.concatenate([old[:, :w], new], 1)  # [1, W + T, WROW]
    cache[1] = full[:, -w:]
    if state is not None:
        state["window"] = full
    parts = (
        _compress_index_tree(att, x, qr, cache, shared, start, tree_spec, c)
        if ratio
        else None
    )
    memo = shared.setdefault("_verify_tree", {})
    if _can_use_nax_csa2_attn(t_n, c):
        return window_attention_nax(
            att, q, full[0], parts, memo, cos, sin, c,
            wi=tree_spec["win_idx"], rope_q=rope_q, out_bf16=out_bf16,
        )
    win = mx.take(full[0], tree_spec["win_idx"], axis=0)  # [T, W, WROW]
    return window_attention_bq(att, q, win, parts, memo, cos, sin, c)


def _verify_attention(
    att, x, qr, q, packed, cos, sin, cache, shared, start, c,
    *, rope_q: bool = False, out_bf16: bool = False,
):
    """The per-request part of a verify block (decode_block_verify): window, compressor,
    indexer and sparse attention of R consecutive tokens from `start`, with the rollback
    states. Returns act_quant(o) [R, H*D]."""
    prepared = _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c)
    if prepared[0] == "done":
        return prepared[1]
    if prepared[0] == "bq_nax_shared":
        _, win_shared, parts, memo = prepared
        r_n = int(q.shape[0])
        return window_attention_nax(
            att, q, win_shared, parts, memo, cos, sin, c,
            w_offs=list(range(r_n)), rope_q=rope_q, out_bf16=out_bf16,
        )
    if prepared[0] == "bq_shared":
        _, win_shared, parts, memo = prepared
        return window_attention_verify_rq(att, q, win_shared, parts, memo, cos, sin, c, 1, int(q.shape[0]))
    _, win, parts, memo = prepared
    return window_attention_bq(att, q, win, parts, memo, cos, sin, c, rope_q=rope_q, out_bf16=out_bf16)


def _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c):
    """_verify_attention up to the split attention. With a full window returns ("bq",
    per-token windows, per-token compressed parts or None, the request's memo) for
    window_attention_bq, which several requests' queries can share; else ("done", oq)."""
    r_n = x.shape[0]
    layer = att._layer
    ratio = c.compress_ratios[layer]
    state = getattr(cache, "_mtp_verify_state", None)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    pooling = state is not None and ratio > 1 and layer in c.kv_source_layers
    if pooling:
        rem = start % ratio
        pending = [(cache[4][:, :rem], cache[5][:, :rem])] if rem else []
    tokens = shared.setdefault("_verify_tokens", [{} for _ in range(r_n)])
    w = c.window_size
    full_win = None
    if old_len == w:
        # Full window: token j attends to rows j+1 .. j+w of (kept window + block rows), the
        # window attention_core builds for it; one dispatch set serves the whole block.
        full = mx.concatenate([old[:, :old_len], packed.reshape(1, r_n, -1)], 1)
        full_win = full
        use_nax_shared = _can_use_nax_csa2_attn(int(r_n), c)
        use_shared_rq = (not use_nax_shared) and shared_kv_verify_attn_enabled() and r_n >= 16
        win = (
            full[:, 1:]
            if (use_nax_shared or use_shared_rq)
            else mx.concatenate([full[:, j + 1 : j + 1 + w] for j in range(r_n)], 0)
        )
        cache[1] = full[:, -w:]
        parts = None
        if ratio and block_index_ok(c, start):
            # Records the compressor's verify state itself.
            parts = compress_index_block(att, x, qr, cache, tokens[0], start, c)
            pooling = False
        elif ratio:
            parts = []
            for j in range(r_n):
                parts.append(compress_index(att, x[j], qr[j], cache, tokens[j], start + j, c))
                if pooling:
                    # Compressor.__call__ recorded (pending rows + this token's projection).
                    kv, gate = state["compressor"]
                    pending.append((kv[:, -1:], gate[:, -1:]))
        res_tag = "bq_nax_shared" if use_nax_shared else ("bq_shared" if use_shared_rq else "bq")
        result = (res_tag, win, parts, tokens[0])
    else:
        oq = []
        for j in range(r_n):
            oq.append(attention_core(att, x[j], qr[j], q[j], packed[j], cache, tokens[j], start + j, cos[j], sin[j], c))
            if pooling:
                kv, gate = state["compressor"]
                pending.append((kv[:, -1:], gate[:, -1:]))
        result = ("done", mx.stack(oq))
    if state is not None:
        # Attention.__call__'s verify-block window: the kept rows, then the block's rows.
        if full_win is not None:
            state["window"] = full_win
        else:
            new = packed.reshape(1, r_n, -1)
            state["window"] = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
        if pooling:
            state["compressor"] = tuple(mx.concatenate([p[i] for p in pending], 1) for i in (0, 1))
    return result


def _verify_prepare_nb(att, x, qr, q, packed, cos, sin, caches, shareds, starts, r_n, c):
    """Batch _verify_prepare across B requests of R verify tokens each, sharing one
    row-batched sparse indexer scoring + selection kernel across all B * R queries.

    Returns the same list of ("bq", win, parts, memo) tuples as running _verify_prepare
    per request, or None when any request needs the per-request fallback (unfilled window,
    short context failing block_index_ok, multi-tile scan, or unsupported indexer shape).
    """
    from .language import rope

    b_n = len(starts)
    t_n = b_n * r_n
    layer = att._layer
    ratio = c.compress_ratios[layer]
    if t_n > max_verify_rows() or b_n < 2:
        return None
    if ratio and not (c.index_head_dim <= 128 and c.index_n_heads >= 8):
        return None
    w = c.window_size
    for r in range(b_n):
        old = caches[r][1]
        old_len = min(starts[r], w, 0 if old is None else int(old.shape[1]))
        if old_len != w or (ratio and not block_index_ok(c, starts[r])):
            return None

    kv_source = bool(ratio) and (layer in c.kv_source_layers)
    index_source = bool(ratio) and (layer in c.index_source_layers)

    # Check key widths up front before mutating caches/shareds if we would exceed _INDEX_TILE_KEYS
    if index_source and not (0 <= c.candidate_source_layer < layer):
        max_vis = max((s + r_n) // ratio for s in starts)
        if max_vis > _INDEX_TILE_KEYS:
            return None

    # 1. Window update + verify rollback window stash for all B requests
    use_nax_shared = _can_use_nax_csa2_attn(t_n, c) and r_n >= 2
    use_shared_rq = (not use_nax_shared) and shared_kv_verify_attn_enabled() and r_n >= 2 and (b_n * r_n) >= 16
    use_shared_win = use_nax_shared or use_shared_rq
    tag = "bq_nax_shared" if use_nax_shared else ("bq_shared" if use_shared_rq else "bq")
    wins = []
    all_tokens = []
    if gate25_fast_dense_enabled() or use_nax_shared:
        old_all = mx.concatenate([caches[r][1][:, :w] for r in range(b_n)], 0)
        full_all = mx.concatenate([old_all, packed.reshape(b_n, r_n, -1)], 1)
        if use_nax_shared:
            # Pass contiguous full_all directly with w_offs = req * (w + r_n) + 1 + j
            # to avoid hidden non-contiguous copy of full_all[:, 1:] on all 40 layers.
            shareds[0]["_verify_win_all"] = full_all
            shareds[0]["_verify_win_full"] = True
            win_all = full_all[:, 1:]
        elif use_shared_win:
            win_all = full_all[:, 1:]
            shareds[0]["_verify_win_all"] = win_all
            shareds[0]["_verify_win_full"] = False
        else:
            win_all = mx.take(full_all, _window_slice_idx(w, r_n), axis=1)
        for r in range(b_n):
            caches[r][1] = full_all[r : r + 1, -w:]
            state = getattr(caches[r], "_mtp_verify_state", None)
            if state is not None:
                state["window"] = full_all[r : r + 1]
            wins.append(win_all[r : r + 1] if use_shared_win else win_all[r])
            all_tokens.append(shareds[r].setdefault("_verify_tokens", [{} for _ in range(r_n)]))
    else:
        for r in range(b_n):
            sl = slice(r * r_n, (r + 1) * r_n)
            old = caches[r][1]
            new = packed[sl].reshape(1, r_n, -1)
            full = mx.concatenate([old[:, :w], new], 1)
            win = full[:, 1:] if use_shared_win else mx.concatenate([full[:, j + 1 : j + 1 + w] for j in range(r_n)], 0)
            caches[r][1] = full[:, -w:]
            state = getattr(caches[r], "_mtp_verify_state", None)
            if state is not None:
                state["window"] = full
            wins.append(win)
            all_tokens.append(shareds[r].setdefault("_verify_tokens", [{} for _ in range(r_n)]))

    # Local-only layers (L0, L1: ratio == 0) need no compressor or indexer.
    if not ratio:
        return [(tag, wins[r], None, all_tokens[r][0]) for r in range(b_n)]

    # Non-source layers simply reuse block_parts from the source layer
    if not (kv_source or index_source):
        return [
            (tag, wins[r], all_tokens[r][0]["block_parts"], all_tokens[r][0])
            for r in range(b_n)
        ]

    # 2. Batched compressor projection across all B * R rows (1 weight read instead of B)
    latents = [None] * b_n
    if kv_source:
        comp = att.compressor
        r_comp = comp.ratio
        if r_comp == 1:
            lat_all = comp.norm(_rows(comp.wkv, x.reshape(1, t_n, -1)))
            for r in range(b_n):
                latents[r] = lat_all[:, r * r_n : (r + 1) * r_n]
        else:
            x32_all = x.reshape(1, t_n, -1).astype(mx.float32)
            fused_comp = (
                _get_fused_ab(comp.wkv, comp.wgate)
                if (
                    batch_index_proj_enabled()
                    and mx.default_device() != mx.cpu
                    and hasattr(comp.wkv, "bits")
                    and hasattr(comp.wgate, "bits")
                )
                else None
            )
            if fused_comp is not None:
                wab, sab, bab, na_f = fused_comp
                kvg_all = mx.quantized_matmul(
                    x32_all,
                    wab,
                    sab,
                    bab,
                    transpose=True,
                    group_size=comp.wkv.group_size,
                    bits=comp.wkv.bits,
                    mode=comp.wkv.mode,
                )
                kv_all, gate_all = kvg_all[..., :na_f], kvg_all[..., na_f:]
            else:
                kv_all = _rows(comp.wkv, x32_all)
                gate_all = _rows(comp.wgate, x32_all)
            pooled_parts = []
            pooled_reqs = []
            for r in range(b_n):
                kv = kv_all[:, r * r_n : (r + 1) * r_n]
                gate = gate_all[:, r * r_n : (r + 1) * r_n]
                rem = starts[r] % r_comp
                if rem:
                    kv = mx.concatenate([caches[r][4][:, :rem], kv], 1)
                    gate = mx.concatenate([caches[r][5][:, :rem], gate], 1)
                verify_state = getattr(caches[r], "_mtp_verify_state", None)
                if verify_state is not None:
                    verify_state["compressor"] = (kv, gate)
                cutoff = kv.shape[1] // r_comp * r_comp
                caches[r][4], caches[r][5] = kv[:, cutoff:], gate[:, cutoff:]
                if cutoff:
                    pooled = mx.sum(
                        kv[:, :cutoff].reshape(1, -1, r_comp, kv.shape[-1])
                        * mx.softmax(gate[:, :cutoff].reshape(1, -1, r_comp, gate.shape[-1]), axis=2),
                        axis=2,
                    ).astype(x.dtype)
                    pooled_parts.append(pooled)
                    pooled_reqs.append((r, int(pooled.shape[1])))
            if pooled_parts:
                if len(pooled_parts) == 1:
                    latents[pooled_reqs[0][0]] = comp.norm(pooled_parts[0])
                else:
                    normed = comp.norm(mx.concatenate(pooled_parts, axis=1))
                    off_p = 0
                    for r, cnt_p in pooled_reqs:
                        latents[r] = normed[:, off_p : off_p + cnt_p]
                        off_p += cnt_p
        for r in range(b_n):
            if caches[r][2] is None:
                caches[r][2] = pack_activation(
                    mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True
                )
            all_tokens[r][0]["block_kv"] = caches[r][2][:, : starts[r] // ratio]

    # 3. Batched sparse indexer across all B * R verify queries
    non_empty_lats = [(r, latents[r]) for r in range(b_n) if latents[r] is not None]
    if index_source:
        idx = att.indexer
        if kv_source:
            packed_ik_map = {}
            if non_empty_lats:
                lat_cat = (
                    non_empty_lats[0][1]
                    if len(non_empty_lats) == 1
                    else mx.concatenate([lt for _, lt in non_empty_lats], axis=1)
                )
                ik_positions = [
                    p
                    for r, _ in non_empty_lats
                    for p in range(starts[r] // ratio * ratio, (starts[r] + r_n) // ratio * ratio, ratio)
                ]
                ik_all = pack_activation(
                    rope(idx.k_norm(_rows(idx.wk, lat_cat)), ik_positions, c, True), bits=4
                )
                off_k = 0
                for r, lt in non_empty_lats:
                    cnt_k = int(lt.shape[1])
                    packed_ik_map[r] = ik_all[:, off_k : off_k + cnt_k]
                    off_k += cnt_k
            for r in range(b_n):
                cache = caches[r]
                start = starts[r]
                previous = cache[3]
                previous = (
                    previous[:, : start // ratio]
                    if previous is not None
                    else pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
                )
                if r in packed_ik_map:
                    previous = growth.append(cache, 3, previous, packed_ik_map[r], start // ratio)
                all_tokens[r][0]["block_index_k"] = cache[3] = previous

        positions = [s + j for s in starts for j in range(r_n)]
        q_idx, w_idx = _index_queries(idx, x[None], qr[None], positions)
        req_keys = [all_tokens[r][0]["block_index_k"] for r in range(b_n)]
        key_indices = [r for r in range(b_n) for _ in range(r_n)]

        raw_ids = None
        if not (0 <= c.candidate_source_layer < layer):
            widths = [
                min(req_keys[r].shape[1], (starts[r] + j + 1) // ratio)
                for r in range(b_n)
                for j in range(r_n)
            ]
            counts = [min(c.index_topk, req_keys[r].shape[1]) for r in range(b_n) for _ in range(r_n)]
            scores = packed_index_scores_rows(
                q_idx, req_keys, w_idx, positions, ratio, widths, None, key_indices=key_indices
            )
            ids_list, ids_raw = index_select_rows(scores, widths, counts, None, return_raw=True)
            if layer == c.candidate_source_layer:
                block_counts = [
                    min(
                        c.candidate_topk_blocks,
                        (req_keys[r].shape[1] + c.candidate_block_size - 1) // c.candidate_block_size,
                    )
                    for r in range(b_n)
                    for _ in range(r_n)
                ]
                blk_list = block_max_select_rows(
                    scores, widths, block_counts, c.candidate_block_size, positions, ratio
                )
                for r in range(b_n):
                    all_tokens[r][0]["block_candidates"] = mx.concatenate(
                        blk_list[r * r_n : (r + 1) * r_n], axis=1
                    )
        else:
            req_blocks = [all_tokens[r][0]["block_candidates"] for r in range(b_n)]
            most = max(b.shape[-1] for b in req_blocks)
            padded_blocks = [
                b if b.shape[-1] == most else mx.pad(b, [(0, 0), (0, 0), (0, most - b.shape[-1])], constant_values=-1)
                for b in req_blocks
            ]
            all_blocks = mx.concatenate(padded_blocks, axis=1)
            candidates = idx.candidate_rows(all_blocks)
            widths = [
                req_blocks[r].shape[-1] * c.candidate_block_size
                for r in range(b_n)
                for _ in range(r_n)
            ]
            counts = [min(c.index_topk, w_i) for w_i in widths]
            scores = packed_index_scores_rows(
                q_idx, req_keys, w_idx, positions, ratio, widths, candidates, key_indices=key_indices
            )
            ids_list, ids_raw = index_select_rows(scores, widths, counts, candidates, return_raw=True)

        ks_all = max(counts)
        if all(cnt == ks_all for cnt in counts):
            raw_ids = ids_raw[0]
            for r in range(b_n):
                all_tokens[r][0]["block_idx"] = ids_raw[:, r * r_n : (r + 1) * r_n, :]
        else:
            for r in range(b_n):
                all_tokens[r][0]["block_idx"] = mx.concatenate(ids_list[r * r_n : (r + 1) * r_n], axis=1)

    # 4. Append newly completed compressed KV rows (batched RoPE + pack_activation)
    packed_kv_map = {}
    if non_empty_lats:
        lat_cat = (
            non_empty_lats[0][1]
            if len(non_empty_lats) == 1
            else mx.concatenate([lt for _, lt in non_empty_lats], axis=1)
        )
        kv_positions = [
            p
            for r, _ in non_empty_lats
            for p in range(starts[r] // ratio * ratio, (starts[r] + r_n) // ratio * ratio, ratio)
        ]
        comp_all = pack_activation(
            rope(lat_cat, kv_positions, c, True), bits=4, group_size=16, e4m3_scale=True
        )
        off_c = 0
        for r, lt in non_empty_lats:
            cnt_c = int(lt.shape[1])
            packed_kv_map[r] = comp_all[:, off_c : off_c + cnt_c]
            off_c += cnt_c
    for r in range(b_n):
        if r in packed_kv_map:
            first = starts[r] // ratio
            all_tokens[r][0]["block_kv"] = caches[r][2] = growth.append(
                caches[r], 2, all_tokens[r][0]["block_kv"], packed_kv_map[r], first
            )
        kv_r, idx_r = all_tokens[r][0]["block_kv"], all_tokens[r][0]["block_idx"]
        if getattr(att, "_dfly_capture_top", False):
            caches[r]._dfly_top_idx = idx_r[0]
            caches[r]._dfly_anchor_top = idx_r[0, -1]
        all_tokens[r][0]["block_parts"] = [(kv_r, idx_r[:, j : j + 1]) for j in range(r_n)]

    if index_source and raw_ids is not None:
        all_parts = [part for r in range(b_n) for part in all_tokens[r][0]["block_parts"]]
        shareds[0].setdefault("_verify_batch", {})["_verify_ci_raw"] = (
            [a for p in all_parts for a in p],
            raw_ids,
        )

    return [
        (tag, wins[r], all_tokens[r][0]["block_parts"], all_tokens[r][0])
        for r in range(b_n)
    ]


def decode_block_verify_nb(
    blk, h, pre, caches, shareds, starts, c, *, prev_hc=None, defer_hc_post=False, r_ns=None
):
    """decode_block_verify for B requests' verify blocks (uniform [B, R, hc, dim] or
    Wave 37 heterogeneous per-request `r_ns` with flat [1, T_N, hc, dim])."""
    if r_ns is not None:
        b_n = len(caches)
        r_ns_l = [int(v) for v in r_ns]
        t_n = sum(r_ns_l)
        r_n = max(r_ns_l)
        h_out_shape = (1, t_n, c.hc_mult, c.dim)
        pre_out_shape = (1, t_n, c.hc_mult)
    else:
        b_n, r_n = h.shape[0], h.shape[1]
        r_ns_l = None
        t_n = b_n * r_n
        h_out_shape = (b_n, r_n, c.hc_mult, c.dim)
        pre_out_shape = (b_n, r_n, c.hc_mult)
    hc, dim = c.hc_mult, c.dim
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    hf = h.reshape(t_n, hc * dim)
    use_bf16_qakv = (
        mx.default_device() != mx.cpu
        and (
            t_n > FUSED_GEMV_MAX_NB
            or (
                fast_mla_qmm_enabled()
                and getattr(att.wq_a, "mode", None) == "affine"
                and getattr(att.wkv, "mode", None) == "affine"
            )
        )
    )
    use_bf16_qrq = (
        mx.default_device() != mx.cpu
        and (
            t_n > FUSED_GEMV_MAX_NB
            or (fast_wqb_qmm_enabled() and getattr(att.wq_b, "mode", None) == "affine")
        )
    )
    _is_bt = b_n > 1 and shareds[0].get("_tree_spec") is not None
    need_attn_xn = (
        (att._layer in c.kv_source_layers or att._layer in c.index_source_layers)
        if _is_bt
        else (bool(ratio) or (b_n == 1))
    )
    if prev_hc is not None:
        f_prev, fo_prev, fc_prev = prev_hc
        coef_a, x, xq, hf = mix_nb(
            blk, "attn", c, hf, pre.reshape(t_n, hc), sub=f_prev, post=fo_prev, comb=fc_prev,
            out_bf16=use_bf16_qakv, need_xn=need_attn_xn,
        )
    else:
        coef_a, x, xq, _ = mix_nb(
            blk, "attn", c, hf, pre.reshape(t_n, hc), out_bf16=use_bf16_qakv, need_xn=need_attn_xn
        )
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    tiles = getattr(blk, "_omlx_verify_exact", False)
    # One request keeps one-token decode's MXFP8 row kernels; several requests run on matrix
    # tiles, as their batched decode does.
    mx_tiles = tiles and b_n > 1
    qa, kv_in = gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mx_tiles)
    tree_spec = shareds[0].get("_tree_spec") if b_n == 1 else None
    has_batch_trees = b_n > 1 and shareds[0].get("_tree_spec") is not None
    cs_cache = shareds[0].setdefault("_cos_sin_cache", {})
    cs_key = (
        bool(ratio),
        tuple(starts),
        r_n,
        id(shareds[0]["_tree_spec"]) if (tree_spec is not None or has_batch_trees) else 0,
    )
    cs_pair = cs_cache.get(cs_key)
    if cs_pair is None:
        if tree_spec is not None:
            positions = [starts[0] + d for d in tree_spec["depths"]]
        elif has_batch_trees:
            positions = [
                starts[r] + d
                for r in range(b_n)
                for d in shareds[r]["_tree_spec"]["depths"]
            ]
        else:
            positions = [s + j for s in starts for j in range(r_n)]
        cs_pair = _cos_sin_nb(c, bool(ratio), positions)
        cs_cache[cs_key] = cs_pair
    cos, sin = cs_pair
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c, out_bf16=use_bf16_qrq)
    all_full_win = all(
        s >= c.window_size and caches[r][1] is not None and int(caches[r][1].shape[1]) == c.window_size
        for r, s in enumerate(starts)
    )
    can_defer_rope = (
        all_full_win
        and _can_use_nax_csa2_attn(t_n, c)
        and (
            t_n > FUSED_GEMV_MAX_NB
            or (fast_wqb_qmm_enabled() and getattr(att.wq_b, "mode", None) == "affine")
        )
    )
    use_bf16_oq = (
        all_full_win
        and _can_use_nax_csa2_attn(t_n, c)
        and nax_woa_enabled()
        and 4 <= t_n <= 128
        and _woa_mxfp8(att) is not None
    )
    use_bf16_yq = (
        mx.default_device() != mx.cpu
        and (t_n > FUSED_GEMV_MAX_NB or (fast_mla_qmm_enabled() and getattr(att.wo_b, "mode", None) == "affine"))
    )
    q = wqb_rope_nb(att, qrq, cos, sin, c, mx_tiles, defer_rope=can_defer_rope)
    if b_n == 1:
        if tree_spec is not None:
            oq = _verify_attention_tree(
                att, x, qr, q, packed, cos, sin, caches[0], shareds[0], starts[0], tree_spec, c,
                rope_q=can_defer_rope, out_bf16=use_bf16_oq,
            )
        else:
            oq = _verify_attention(
                att, x, qr, q, packed, cos, sin, caches[0], shareds[0], starts[0], c,
                rope_q=can_defer_rope, out_bf16=use_bf16_oq,
            )
    elif has_batch_trees:
        w = c.window_size
        wrow = int(packed.shape[-1])
        wi_split = shareds[0].get("_tree_wi_split")
        use_win_split = (
            win_tail_overlay_enabled()
            and wi_split is not None
            and _can_use_nax_csa2_attn(t_n, c)
            and mx.default_device() != mx.cpu
            and 2 <= b_n <= 16
            and wrow % 16 == 0
        )
        if use_win_split:
            # Wave 42B/42E: Zero-copy persistent batched window buffer + deferred Slice views!
            # Eliminates 40x batch_tree_win_pack_var (89MB/step) AND 1,280 lazy MLX Slice nodes/step.
            c_ids = tuple(id(item) for item in caches)
            c_gens = tuple(getattr(item, "_win_gen", -1) for item in caches)
            prev_bw = getattr(att, "_omlx_batched_win", None)
            if (
                prev_bw is not None
                and prev_bw[0] == c_ids
                and prev_bw[1] == c_gens
                and all(
                    (
                        (wb := getattr(caches[r], "_win_batched", None)) is not None
                        and wb[0] is prev_bw[3]
                        and wb[1] == r
                    )
                    or (prev_bw[2][r] is not None and prev_bw[2][r] is caches[r][1])
                    for r in range(b_n)
                )
            ):
                win_old_all = prev_bw[3]
            else:
                old_list = []
                for r in range(b_n):
                    old_r = caches[r][1]
                    if old_r is None or int(old_r.shape[1]) < w:
                        raise ValueError(f"batched tree verify requires full window ({w})")
                    old_list.append(old_r if int(old_r.shape[1]) == w else old_r[:, :w])
                win_old_all = mx.concatenate([mx.contiguous(o) for o in old_list], axis=0)
            r_offs_eff = shareds[0]["_tree_r_offs_eff"]
            r_ns_eff = shareds[0]["_tree_r_ns_eff"]
            for r in range(b_n):
                st_r = getattr(caches[r], "_mtp_verify_state", None)
                if st_r is not None:
                    st_r["window_split"] = (win_old_all, packed, r, r_offs_eff[r], r_ns_eff[r])
            shareds[0].setdefault("_batch_win_split", {})[att._layer] = (att, win_old_all, packed)
            parts = _compress_index_tree_nb(att, x, qr, caches, shareds, starts, r_n, c, r_ns=r_ns_l) if ratio else None
            memo = shareds[0].setdefault("_verify_batch_tree", {})
            ov_info = shareds[0].get("_tree_kv_overlay") if ratio else None
            attn_tail_ov = (ov_info[0], ov_info[5], ov_info[6]) if ov_info is not None else None
            oq = window_attention_nax(
                att, q, win_old_all.reshape(b_n * w, -1), parts, memo, cos, sin, c,
                wi=wi_split, rope_q=can_defer_rope, out_bf16=use_bf16_oq,
                tail_overlay=attn_tail_ov, win_tail=packed,
            )
        else:
            old_list = []
            for r in range(b_n):
                old_r = caches[r][1]
                if old_r is None or int(old_r.shape[1]) < w:
                    raise ValueError(f"batched tree verify requires full window ({w})")
                old_list.append(old_r[:, :w])
            if r_ns_l is not None:
                max_r = max(r_ns_l)
                if max_r <= 6:
                    max_r = 6
                elif max_r <= 8:
                    max_r = 8
                r_meta_arr = shareds[0].get("_tree_r_meta")
                if r_meta_arr is None:
                    rm_l = []
                    off_m = 0
                    for ri in r_ns_l:
                        rm_l.extend((off_m, ri))
                        off_m += ri
                    if len(rm_l) < 8:
                        rm_l.extend([0] * (8 - len(rm_l)))
                    r_meta_arr = mx.array(rm_l, dtype=mx.int32)
                    shareds[0]["_tree_r_meta"] = r_meta_arr
                if mx.default_device() != mx.cpu and 2 <= b_n <= 16 and wrow % 16 == 0:
                    padded_nb = 2 if b_n <= 2 else (4 if b_n <= 4 else (8 if b_n <= 8 else 16))
                    o_in = [mx.contiguous(o) for o in old_list]
                    if padded_nb > b_n:
                        o_in.extend([o_in[0]] * (padded_nb - b_n))
                    full_all = DL.batch_tree_win_pack_var_kernel(padded_nb)(
                        inputs=[*o_in, mx.contiguous(packed), r_meta_arr],
                        template=[("W", w), ("MAX_R", max_r), ("WROW", wrow)],
                        grid=(8 * 128, b_n, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(b_n, w + max_r, wrow)],
                        output_dtypes=[packed.dtype],
                    )[0]
                else:
                    parts_fa = []
                    off_m = 0
                    for r, ri in enumerate(r_ns_l):
                        pk_r = packed[off_m : off_m + ri].reshape(1, ri, wrow)
                        off_m += ri
                        if ri < max_r:
                            pk_r = mx.pad(pk_r, [(0, 0), (0, max_r - ri), (0, 0)])
                        parts_fa.append(mx.concatenate([old_list[r], pk_r], axis=1))
                    full_all = mx.concatenate(parts_fa, axis=0)
                for r in range(b_n):
                    ri = r_ns_l[r]
                    full_r = full_all[r : r + 1, : w + ri]
                    caches[r][1] = full_r[:, -w:]
                    st_r = getattr(caches[r], "_mtp_verify_state", None)
                    if st_r is not None:
                        st_r["window"] = full_r
                shareds[0].setdefault("_batch_full_all", {})[att._layer] = full_all
                parts = _compress_index_tree_nb(att, x, qr, caches, shareds, starts, r_n, c, r_ns=r_ns_l) if ratio else None
                win_all = full_all.reshape(b_n * (w + max_r), -1)
            else:
                if mx.default_device() != mx.cpu and 2 <= b_n <= 16 and wrow % 16 == 0:
                    padded_nb = 2 if b_n <= 2 else (4 if b_n <= 4 else (8 if b_n <= 8 else 16))
                    o_in = [mx.contiguous(o) for o in old_list]
                    if padded_nb > b_n:
                        o_in.extend([o_in[0]] * (padded_nb - b_n))
                    full_all = DL.batch_tree_win_pack_kernel(padded_nb)(
                        inputs=[*o_in, mx.contiguous(packed)],
                        template=[("W", w), ("R", r_n), ("WROW", wrow)],
                        grid=(8 * 128, b_n, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(b_n, w + r_n, wrow)],
                        output_dtypes=[packed.dtype],
                    )[0]
                else:
                    old_all = mx.concatenate(old_list, axis=0)  # [B, W, WROW]
                    full_all = mx.concatenate([old_all, packed.reshape(b_n, r_n, -1)], axis=1)  # [B, W + R, WROW]
                for r in range(b_n):
                    full_r = full_all[r : r + 1]
                    caches[r][1] = full_r[:, -w:]
                    st_r = getattr(caches[r], "_mtp_verify_state", None)
                    if st_r is not None:
                        st_r["window"] = full_r
                shareds[0].setdefault("_batch_full_all", {})[att._layer] = full_all
                parts = _compress_index_tree_nb(att, x, qr, caches, shareds, starts, r_n, c) if ratio else None
                win_all = full_all.reshape(b_n * (w + r_n), -1)
            wi_all = shareds[0]["_tree_wi_all"]
            memo = shareds[0].setdefault("_verify_batch_tree", {})
            ov_info = shareds[0].get("_tree_kv_overlay") if ratio else None
            attn_tail_ov = (ov_info[0], ov_info[5], ov_info[6]) if ov_info is not None else None
            if _can_use_nax_csa2_attn(t_n, c):
                oq = window_attention_nax(
                    att, q, win_all, parts, memo, cos, sin, c,
                    wi=wi_all, rope_q=can_defer_rope, out_bf16=use_bf16_oq,
                    tail_overlay=attn_tail_ov,
                )
            else:
                win_g = mx.take(win_all, wi_all, axis=0)
                oq = window_attention_bq(att, q, win_g, parts, memo, cos, sin, c)
    else:
        rows = [slice(r * r_n, (r + 1) * r_n) for r in range(b_n)]
        prepared = (
            _verify_prepare_nb(att, x, qr, q, packed, cos, sin, caches, shareds, starts, r_n, c)
            if _batch_verify_indexer_enabled()
            else None
        )
        if prepared is None:
            prepared = [
                _verify_prepare(att, x[sl], qr[sl], q[sl], packed[sl], cos[sl], sin[sl],
                                caches[r], shareds[r], starts[r], c)
                for r, sl in enumerate(rows)
            ]
        win_all_batched = shareds[0].pop("_verify_win_all", None)
        win_is_full = shareds[0].pop("_verify_win_full", False)
        if all(p[0] == "bq_nax_shared" for p in prepared):
            win_shared = win_all_batched if win_all_batched is not None else mx.concatenate([p[1] for p in prepared], 0)
            parts = None if prepared[0][2] is None else [part for p in prepared for part in p[2]]
            memo = shareds[0].setdefault("_verify_batch", {})
            if win_all_batched is not None and win_is_full:
                w_stride = c.window_size + r_n
                w_offs = [req * w_stride + 1 + j for req in range(b_n) for j in range(r_n)]
            else:
                w_stride = c.window_size + r_n - 1
                w_offs = [req * w_stride + j for req in range(b_n) for j in range(r_n)]
            oq = window_attention_nax(
                att, q, win_shared, parts, memo, cos, sin, c,
                w_offs=w_offs, rope_q=can_defer_rope, out_bf16=use_bf16_oq,
            )
        elif all(p[0] == "bq_shared" for p in prepared):
            win_shared = mx.concatenate([p[1] for p in prepared], 0)
            parts = None if prepared[0][2] is None else [part for p in prepared for part in p[2]]
            memo = shareds[0].setdefault("_verify_batch", {})
            oq = window_attention_verify_rq(att, q, win_shared, parts, memo, cos, sin, c, b_n, r_n)
        elif all(p[0] == "bq" for p in prepared):
            # Every request's window is full: one split attention for all B * R queries,
            # each over its own window and compressed rows (window_attention_bq is per query).
            win = mx.concatenate([p[1] for p in prepared], 0)
            parts = None if prepared[0][2] is None else [part for p in prepared for part in p[2]]
            memo = shareds[0].setdefault("_verify_batch", {})
            oq = window_attention_bq(
                att, q, win, parts, memo, cos, sin, c,
                rope_q=can_defer_rope, out_bf16=use_bf16_oq,
            )
        else:
            oq = mx.concatenate([
                p[1] if p[0] == "done"
                else (
                    window_attention_nax(att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c, w_offs=list(range(r_n)))
                    if p[0] == "bq_nax_shared"
                    else (
                        window_attention_verify_rq(att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c, 1, r_n)
                        if p[0] == "bq_shared"
                        else window_attention_bq(att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c)
                    )
                )
                for p, sl in zip(prepared, rows)
            ], 0)
    yq = woa_nb(att, oq, c, tiles, out_bf16=use_bf16_yq)
    a = blk.sum_ranks(gemv_fp8_nb(yq, att.wo_b, mma=mx_tiles)[0])
    coef_f, x2, _, h2 = mix_nb(
        blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac, out_bf16=True, need_xq=False
    )
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f_out, moe_idx, _ = DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=tiles, return_flat_idx=True)
    if _opt210 is not None and _opt210.is_enabled():
        _opt210.record_moe_indices(moe_idx)
    f = blk.sum_ranks(f_out)
    if defer_hc_post:
        return h2.reshape(h_out_shape), fp.reshape(pre_out_shape), (f, fo, fc)
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(h_out_shape), fp.reshape(pre_out_shape)


def supported(blk, c):
    """Static support check for a decoder block (cached on the block): the layouts the fused
    kernels read (MXFP8 or affine attention projections with FP8-quantized inputs, an exactly
    MXFP8-representable bf16 wo_a, MXFP4 / MXFP8 / affine routed and MXFP8 / affine shared
    experts) and the shapes they assume. Anything else keeps the unfused path."""
    # Track B (TB-1): fused MLX decode/verify kernels do not implement norm_ref_topk=6
    # unnormalized k=5 routing; force the unfused Gate path so opt_in_moe_k5_unnorm=True
    # can NEVER silently execute k=6. Checked before _fused_decode_ok cache.
    if bool(getattr(c, "opt_in_moe_k5_unnorm", False)):
        return False
    ok = getattr(blk, "_fused_decode_ok", None)
    if ok is None:
        att = blk.attn
        ok = bool(
            c.hc_mult == 4
            and c.dim % 1024 == 0
            and c.head_dim % 256 == 0   # split_attention's layout (V4.1: 512)
            and c.n_heads % 8 == 0
            and all(_fused_projection(getattr(att, n)) for n in ("wq_a", "wkv", "wq_b", "wo_b"))
            and DM.supported(blk.ffn, _empty((1, 1, c.dim), mx.bfloat16), c)
            and _woa_mxfp8(att) is not None
        )
        object.__setattr__(blk, "_fused_decode_ok", ok)
    elif ok:
        # Dynamic LoRA adapters (e.g. LoRALinear applied to att.wo_b after initial load)
        # replace QuantizedProjection modules in-place after _fused_decode_ok was cached.
        # Re-verify live projection types without clobbering the cached base capability so
        # clear_adapter() transparently restores the fused path.
        att = blk.attn
        if not all(_fused_projection(getattr(att, n)) for n in ("wq_a", "wkv", "wq_b", "wo_b")):
            return False
        if hasattr(att.wo_a, "lora_a") or hasattr(att.wo_a, "linear"):
            return False
    return ok


def decode_block(blk, h, pre, cache, shared, start, c, *, prev_hc=None, defer_hc_post=False):
    """Block.__call__ for one token. h: [1, 1, hc, dim] bf16, pre: [1, 1, hc] fp32."""
    hc, dim = c.hc_mult, c.dim
    hf = h.reshape(-1)
    if prev_hc is not None:
        f_prev, fo_prev, fc_prev = prev_hc
        coef_a, x, xq, hf = mix(
            blk, "attn", c, hf, pre.reshape(-1), sub=f_prev, post=fo_prev, comb=fc_prev
        )
    else:
        coef_a, x, xq, _ = mix(blk, "attn", c, hf, pre.reshape(-1))
    ap, ao, ac = coef_a[:hc], coef_a[hc:2 * hc], coef_a[2 * hc:]
    tiles = getattr(blk, "_omlx_verify_exact", False) and not getattr(blk, "_omlx_fast_standard_decode", False)
    a = blk.sum_ranks(decode_attention(blk.attn, x, xq, cache, shared, start, c, tiles))
    coef_f, x2, _, h2 = mix(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:hc], coef_f[hc:2 * hc], coef_f[2 * hc:]
    if tiles:
        f_raw, moe_idx, _ = DM.fused_decode_moe_nb(blk.ffn, x2.reshape(1, -1), c, mma=True, return_flat_idx=True)
        f = f_raw.reshape(-1)
    else:
        f_raw, moe_idx, _ = DM.fused_decode_moe(blk.ffn, x2.reshape(1, 1, -1), c)
        f = f_raw.reshape(-1)
    if _opt210 is not None and _opt210.is_enabled():
        _opt210.record_moe_indices(moe_idx)
    f = blk.sum_ranks(f)
    if defer_hc_post:
        return h2.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc), (f, fo, fc)
    h3 = hc_post(f, h2, fo, fc, c)
    return h3.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc)


def prewarm_m5_ultra_kernels(c) -> None:
    """Compile all Metal 4 NAX & PCTree shader variants once at load time with tiny buffers
    so live inference never suffers cold 300-800 ms JIT compilation stalls."""
    raw = os.environ.get("OMLX_V41_PREWARM_KERNELS", "1").strip().lower()
    if raw in ("", "0", "false", "no", "off") or mx.default_device() == mx.cpu:
        return
    if not (c.n_heads == 64 and c.head_dim == 512 and c.dim == 5120):
        return
    import logging as _logging
    import time as _time

    _log = _logging.getLogger(__name__)
    t0 = _time.perf_counter()
    try:
        from . import kernels as DK
        from . import moe_expert_tiled as MET
        from ..mlx_lm_mtp import pctree as PT

        outs = []
        # 1. CSA2 NAX attention + merge (single-buf + multi-buf 2, 4, 8).
        # IMPORTANT: MLX metal_kernel puts arrays with <= 7 elements into `constant`
        # address space and >= 8 elements into `device` address space (different Metal
        # shader key!). Runtime verify calls have t_n >= 6, so meta_q is (t_n, 7) >= 42
        # elements (`device`). Use t_p = 2 rows here (14 elements -> `device`) so every
        # prewarmed shader matches runtime specialization keys identically.
        t_p = 2
        q1 = mx.zeros((t_p, 64 * 512), mx.bfloat16)
        w1 = mx.zeros((1, 128, 528), mx.uint8)
        p1 = mx.zeros((1, 16, 288), mx.uint8)
        wi1 = mx.zeros((t_p, 128), mx.int32)
        ci1 = mx.zeros((t_p, 16), mx.int32)
        sc1 = _const((512**-0.5,))
        mq64 = mx.array([[128, 16, 16, 0, 0, 16, 3]] * t_p, mx.int32)
        mq128 = mx.array([[128, 16, 16, 0, 0, 16, 2]] * t_p, mx.int32)
        sink = mx.zeros((64,), mx.float32)
        cos1 = mx.zeros((t_p, 32), mx.float32)
        sin1 = mx.zeros((t_p, 32), mx.float32)
        for wis in (0, 1):
            for rq in (0, 1):
                pv, dn, bm = DL.attn_nax_v3_splitk_kernel()(
                    inputs=[q1, w1, p1, wi1 if wis else _dummy(mx.int32), ci1, mq64, sc1, cos1, sin1],
                    template=[("H", 64), ("WIS", wis), ("ROPE_Q", rq)],
                    grid=(3 * 128, t_p, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(t_p * 64 * 3 * 512,), (t_p * 64 * 3,), (t_p * 64 * 3,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )
                outs.append(pv)
        for nb_b in (2, 4, 8, 16):
            for rq in (0, 1):
                pv, _, _ = DL.attn_nax_v3_splitk_mb_kernel(nb_b)(
                    inputs=[q1, w1, *([p1] * nb_b), _dummy(mx.int32), ci1, mq64, sc1, cos1, sin1],
                    template=[("H", 64), ("WIS", 0), ("ROPE_Q", rq)],
                    grid=(3 * 128, t_p, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(t_p * 64 * 3 * 512,), (t_p * 64 * 3,), (t_p * 64 * 3,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )
                outs.append(pv)
        for nb_b in (0, 2, 4, 8, 10, 12, 16):
            kern = DL.attn_nax_v3_bk128_mb_kernel(nb_b) if nb_b else DL.attn_nax_v3_bk128_kernel()
            p_args = [p1] * nb_b if nb_b else [p1]
            wis_vals = (0, 1) if nb_b == 0 else (0,)
            for wis in wis_vals:
                for rq in (0, 1):
                    pv, _, _ = kern(
                        inputs=[q1, w1, *p_args, wi1 if wis else _dummy(mx.int32), ci1, mq128, sc1, cos1, sin1],
                        template=[("H", 64), ("WIS", wis), ("ROPE_Q", rq)],
                        grid=(2 * 128, t_p, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(t_p * 64 * 2 * 512,), (t_p * 64 * 2,), (t_p * 64 * 2,)],
                        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                    )
                    outs.append(pv)
        for nb_b in (0, 4, 8, 16):
            kern = DL.attn_nax_v3_multi_mb_kernel(nb_b) if nb_b else DL.attn_nax_v3_multi_kernel()
            p_args = [p1] * nb_b if nb_b else [p1]
            for rq in (0, 1):
                pv, _, _ = kern(
                    inputs=[q1, w1, *p_args, _dummy(mx.int32), ci1, mq128, sc1, cos1, sin1],
                    template=[("H", 64), ("SPLIT_KEYS", 128), ("WIS", 0), ("ROPE_Q", rq)],
                    grid=(2 * 128, t_p, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(t_p * 64 * 2 * 512,), (t_p * 64 * 2,), (t_p * 64 * 2,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )
                outs.append(pv)
        for sk, nb_s, mq in ((64, 3, mq64), (128, 2, mq128)):
            for mk, odt in ((DL.attn_nax_merge_kernel(), mx.float32), (DL.attn_nax_merge_bf16_kernel(), mx.bfloat16)):
                o = mk(
                    inputs=[mx.zeros((t_p * 64 * nb_s * 512,), mx.bfloat16), mx.ones((t_p * 64 * nb_s,), mx.float32),
                            mx.zeros((t_p * 64 * nb_s,), mx.float32), sink, mq, cos1, sin1],
                    template=[("H", 64), ("SPLIT_KEYS", sk)],
                    grid=(64 * 128, t_p, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(t_p * 64 * 512,)], output_dtypes=[odt],
                )[0]
                outs.append(o)

        # 2. NAX wo_a (register-direct NAX MXFP8 ks=4 covering ALL 4 <= b_n <= 48) + NAX MoE gate + mix/attn_mid bf16 + head rescore
        r_o, g_o, k_o = c.o_lora_rank, c.o_groups, c.n_heads * c.head_dim // c.o_groups
        if r_o % 32 == 0 and k_o % 256 == 0:
            woa_w = mx.zeros((g_o * r_o, k_o // 4), mx.uint32)
            woa_s = mx.zeros((g_o * r_o, k_o // 32), mx.uint8)
            for nb_w, mt_w, ks_w, sgm_w in ((8, 1, 4, 1), (24, 2, 4, 1), (48, 2, 2, 2)):
                outs.append(MET.woa_regdirect_nax_bf16(
                    mx.zeros((nb_w, g_o * k_o), mx.bfloat16), woa_w, woa_s,
                    g=g_o, r=r_o, k_grp=k_o, mt=mt_w, ks=ks_w, sg_m=sgm_w,
                ))
        if getattr(c, "engram_layer_ids", ()):
            from .gemv import mxfp8_gemv_each

            e_k = (c.engram_max_ngram_size - 1) * c.engram_n_heads * c.engram_head_dim
            e_n = c.dim * (c.hc_mult + 1)
            if e_n % 32 == 0 and e_k % 256 == 0:
                ew = mx.zeros((e_n, e_k // 4), mx.uint32)
                es = mx.zeros((e_n, e_k // 32), mx.uint8)
                outs.append(MET.engram_wkv_mxfp8_nax(
                    mx.zeros((12, e_k), mx.bfloat16), ew, es, ks=2, sg_n=1
                ))
                for em in range(2, 9):
                    eg_out = mxfp8_gemv_each(mx.zeros((em, e_k), mx.bfloat16), ew, es)
                    if eg_out is not None:
                        outs.append(eg_out)
        if c.n_routed_experts % 32 == 0 and c.dim % 256 == 0:
            gw_d = mx.zeros((c.n_routed_experts, c.dim), mx.bfloat16)
            gt_d = DM._const((1.0,))
            # Direct bf16 + fp32 _gate_kernel for ALL NB=2..16 (bit-exact FP32 scores, zero cold JIT)
            tpg_g = 256
            ks_g = next(k for k in (4, 2, 1) if c.dim % (256 * k) == 0)
            rows_g = tpg_g // 32 // ks_g
            ntg_g = (c.n_routed_experts + rows_g - 1) // rows_g
            for nb_g in range(1, 17):
                x_g = mx.zeros((nb_g, c.dim), mx.bfloat16)
                for xq_dt in (mx.float32, mx.bfloat16):
                    outs.append(DM._gate_kernel()(
                        inputs=[x_g, gw_d, gt_d],
                        template=[("NE", c.n_routed_experts), ("DIM", c.dim), ("TPG", tpg_g), ("KS", ks_g),
                                  ("NGROUPS_STRIDE", ntg_g * (tpg_g // 32)), ("NB", nb_g)],
                        grid=(ntg_g * tpg_g, 1, 1), threadgroup=(tpg_g, 1, 1),
                        output_shapes=[(nb_g * c.n_routed_experts,), (nb_g * c.dim,)],
                        output_dtypes=[mx.float32, xq_dt],
                    )[0])
            # Wave 34: prewarm register-direct BN=16 KS=16 NAX gate covering ALL NB=9..128
            outs.append(DM._gate_nax_bn16_kernel()(
                inputs=[mx.zeros((20, c.dim), mx.bfloat16), gw_d, gt_d, DM._const_i32(20)],
                template=[("NE", c.n_routed_experts), ("DIM", c.dim), ("KS", 16)],
                grid=((c.n_routed_experts // 16) * 512, 2, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(20 * c.n_routed_experts,), (20 * c.dim,)],
                output_dtypes=[mx.float32, mx.bfloat16],
            )[0])
            # Single runtime-NB Metal 4 NAX _gate_nax_bf16_kernel fallback
            outs.append(DM._gate_nax_bf16_kernel()(
                inputs=[mx.zeros((20, c.dim), mx.bfloat16), gw_d, gt_d, DM._const_i32(20)],
                template=[("NE", c.n_routed_experts), ("DIM", c.dim), ("KS", 8)],
                grid=((c.n_routed_experts // 32) * 256, 2, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(20 * c.n_routed_experts,), (20 * c.dim,)],
                output_dtypes=[mx.float32, mx.bfloat16],
            )[0])
        # Direct bf16 + fp32 variants of mix_final_b, mix_partial_shared_b, and attn_mid_b
        npart_p = c.dim // 64
        eps_p, hc_eps_p = _scalars(c)
        dummy_m = _dummy(mx.float32)
        fn_m = mx.zeros((24, 4 * c.dim), mx.float32)
        for post_m in (False, True):
            outs.append(DL.mix_partial_shared_kernel()(
                inputs=[mx.zeros((4, 4 * c.dim), mx.bfloat16), fn_m,
                        mx.zeros((4, c.dim), mx.bfloat16) if post_m else dummy_m,
                        mx.ones((4, 4), mx.float32) if post_m else dummy_m,
                        mx.ones((4, 16), mx.float32) if post_m else dummy_m,
                        mx.ones((4, 4), mx.float32), MET._nb_i32(4)],
                template=[("HC", 4), ("DIM", c.dim), ("MIX", 24), ("NPART", npart_p), ("POST", post_m), ("BT", 16)],
                grid=(npart_p * 64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(4 * npart_p * 26,), (4 * 4 * c.dim if post_m else 1,), (4 * c.dim,)],
                output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
            )[0])
        for out_dt in (mx.float32, mx.bfloat16):
            outs.append(DL.kernel("mix_final_b")(
                inputs=[mx.zeros((t_p * npart_p * 26,), mx.float32), mx.zeros((t_p * c.dim,), mx.bfloat16),
                        mx.ones((c.dim,), mx.bfloat16), mx.ones((3,), mx.float32), mx.zeros((24,), mx.float32),
                        eps_p, hc_eps_p],
                template=[("HC", 4), ("DIM", c.dim), ("MIX", 24), ("NPART", npart_p), ("ITERS", c.hc_sinkhorn_iters), ("TPG", 1024)],
                grid=((c.dim // 1024 + 1) * 1024, t_p, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(t_p * 24,), (t_p * c.dim,), (t_p * c.dim,)],
                output_dtypes=[mx.float32, mx.bfloat16, out_dt],
            )[2])
            outs.append(DL.kernel("attn_mid_b")(
                inputs=[mx.zeros((t_p, c.q_lora_rank), mx.bfloat16), mx.zeros((t_p, c.head_dim), mx.bfloat16),
                        mx.ones((c.q_lora_rank,), mx.bfloat16), mx.ones((c.head_dim,), mx.bfloat16),
                        cos1, sin1, eps_p],
                template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
                grid=(1024, t_p, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(t_p * c.q_lora_rank,), (t_p * c.q_lora_rank,), (t_p * (c.head_dim + c.head_dim // 32),)],
                output_dtypes=[mx.bfloat16, out_dt, mx.uint8],
            )[1])
        # Note: retired DH._rescore_kernel / DH._cast_scatter_kernel shortlist
        # helpers were removed from head.py (replaced by SplitZip12 + native P7).

        # 3. NAX sparse indexer (n_bufs in 0, 1, 2, 4, 8; CANDIDATES in False, True; RATIO in 1, 2; TILES_PER_SG in 1, 2)
        # Note: for n_bufs >= 2, batch size >= 2 so req_meta is (>=2, 4) -> >= 8 elems (`device`),
        # while for n_bufs == 1, batch size can be 1 (4 elems -> `constant`) or >= 2 (`device`).
        iq1 = mx.zeros((1, 1, 32, 128), mx.bfloat16)
        iq2 = mx.zeros((2, 1, 32, 128), mx.bfloat16)
        ik = mx.zeros((1, 32, 68), mx.uint8)
        iw1 = mx.zeros((1, 1, 32), mx.float32)
        iw2 = mx.zeros((2, 1, 32), mx.float32)
        ic1 = mx.zeros((1, 1, 32), mx.int32)
        ic2 = mx.zeros((2, 1, 32), mx.int32)
        im0 = mx.array([32, 32, 32, 32, 1, 0], mx.int32)
        irm1 = mx.array([[32, 32, 32, 0]], mx.int32)
        irm2 = mx.array([[32, 32, 32, 0], [32, 32, 32, 0]], mx.int32)
        for nb_i in (0, 1, 2, 4, 8, 16):
            k_i = DK._nax_decode_kernel(nb_i)
            variants = (
                [(1, [iq1, ik, iw1, ic1, im0])]
                if nb_i == 0
                else (
                    [(1, [iq1, ik, iw1, ic1, im0, irm1]), (2, [iq2, ik, iw2, ic2, im0, irm2])]
                    if nb_i == 1
                    else [(2, [iq2, *([ik] * nb_i), iw2, ic2, im0, irm2])]
                )
            )
            for b_i, in_i in variants:
                for cand_f in (False, True):
                    for rat in (1, 2):
                        if cand_f and rat == 2:
                            continue  # candidate consumers are all ratio=1 (layers 24,28,32,36)
                        for tps in (1, 2):
                            if cand_f and tps == 2:
                                continue  # candidate width is 4096 (< 32768)
                            outs.append(k_i(
                                inputs=in_i,
                                template=[("CANDIDATES", cand_f), ("HEADS", 32), ("RATIO", rat), ("TILES_PER_SG", tps)],
                                grid=(128, b_i, 1), threadgroup=(128, 1, 1),
                                output_shapes=[(b_i, 1, 32)], output_dtypes=[mx.float32],
                            )[0])

        # Prewarm shared-key NAX indexer (n_bufs in 1, 2, 4, 8, 16; tps in 1, 2, 8)
        ig_sh = mx.array([[0, 2, 32, 32, 0], [0, 0, 0, 0, 0]], mx.int32)
        ip_sh = mx.zeros((8,), mx.int32)
        im_sh = mx.array([32, 0, 32, 0, 1, 0, 0, 0], mx.int32)
        iq_sh = mx.zeros((1, 2, 32, 128), mx.bfloat16)
        iw_sh = mx.zeros((1, 2, 32), mx.float32)
        for nb_s in (1, 2, 4, 8, 16):
            k_sh = DK._nax_decode_shared_kernel(nb_s)
            for rat in (1, 2):
                for tps_s in ((1, 2, 8) if rat == 1 else (1, 2)):
                    outs.append(k_sh(
                        inputs=[iq_sh, *([ik] * nb_s), iw_sh, im_sh, ig_sh, ip_sh],
                        template=[("HEADS", 32), ("RATIO", rat), ("TILES_PER_SG", tps_s)],
                        grid=(128, 1, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(1, 2, 32)], output_dtypes=[mx.float32],
                    )[0])

        # 4. index_select_rows + MoE route_sort_tile + fused w13 + lean w2
        # Use >= 8 elements for tt0, w_sorted, row_ids so MLX binds them as `device` (matching runtime).
        outs.extend(DK.index_select_rows(mx.zeros((1, 1, 64), mx.float32), [64], [8], None, tail_base=60, tail_masks=[0xF]))
        outs.extend(DK.index_select_rows(mx.zeros((1, 1, 64), mx.float32), [64], [8], mx.zeros((1, 1, 64), mx.int32)))
        outs.append(DM._route_sort_tile_kernel()(
            inputs=[mx.zeros((6, c.n_routed_experts), mx.float32), mx.zeros((c.n_routed_experts,), mx.float32), DM._const((c.route_scale,))],
            template=[("NE", c.n_routed_experts), ("TOPK", c.n_activated_experts), ("BM", 16)],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(36,), (36,), (36,), (36,), (c.n_routed_experts + 1,), (1 + 36 * 3,), (36,), (36,)],
            output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
        )[0])
        tt0 = mx.zeros((16,), mx.int32)
        ws0 = mx.zeros((16,), mx.float32)
        ri0 = mx.zeros((16,), mx.int32)
        for bits_e, ks_e in ((2, 1), (3, 2)):
            tpg = 64 if ks_e == 1 else 128
            kw = (c.dim * bits_e) // 32
            w_d = mx.zeros((1, c.moe_inter_dim, kw), mx.uint32)
            s_d = mx.zeros((1, c.moe_inter_dim, c.dim // 64), mx.bfloat16)
            outs.append(MET._fused_w13_direct_kernel()(
                inputs=[mx.zeros((1, c.dim), mx.bfloat16), w_d, s_d, s_d, w_d, s_d, s_d,
                        ws0, ri0, tt0, MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                template=[("N_OUT", c.moe_inter_dim), ("K", c.dim), ("BITS", bits_e), ("KS", ks_e)],
                grid=(tpg, 1, 1), threadgroup=(tpg, 1, 1),
                output_shapes=[(1, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
            )[0])
        for bits_w2, bn_w2, ks_w2 in ((2, 32, 1), (2, 64, 1), (2, 32, 2), (3, 32, 2)):
            kw2 = (c.moe_inter_dim * bits_w2) // 32
            w2_d = mx.zeros((1, c.dim, kw2), mx.uint32)
            s2_d = mx.zeros((1, c.dim, c.moe_inter_dim // 64), mx.bfloat16)
            tpg2 = 32 * (bn_w2 // 32) * ks_w2
            outs.append(MET._lean_w2_nax_kernel()(
                inputs=[mx.zeros((1, c.moe_inter_dim), mx.bfloat16), w2_d, s2_d, s2_d, tt0],
                template=[("N_OUT", c.dim), ("K", c.moe_inter_dim), ("BITS", bits_w2), ("BN", bn_w2), ("KS", ks_w2)],
                grid=(tpg2, 1, 1), threadgroup=(tpg2, 1, 1),
                output_shapes=[(1, c.dim)], output_dtypes=[mx.bfloat16],
            )[0])

        # 5. PCTree fused add+lse+topk (K=3), add+topk (K=20), and stochastic select
        base_d = mx.zeros((4096,), mx.bfloat16)
        bias_d = mx.zeros((1, 4096), mx.float32)
        outs.extend(PT._fused_add_lse_topk(base_d, bias_d, 3))
        qv_d, qi_d = PT._fused_add_topk(base_d, bias_d, 20)
        outs.extend((qv_d, qi_d))
        if hasattr(PT, "_fused_stoch_select"):
            outs.extend(PT._fused_stoch_select(qv_d, qi_d, 3))

        # 6. Wave 7 register-direct NAX kernels (shared_w13, shared_w2_cb, aff8 dense wq_b/wo_b, Q4 head, DSparkAttn)
        if c.dim % 128 == 0 and c.moe_inter_dim % 128 == 0:
            sw1_w = mx.zeros((c.moe_inter_dim, c.dim // 4), mx.uint32)
            sw1_s = mx.zeros((c.moe_inter_dim, c.dim // 64), mx.bfloat16)
            sw2_w = mx.zeros((c.dim, c.moe_inter_dim // 4), mx.uint32)
            sw2_s = mx.zeros((c.dim, c.moe_inter_dim // 64), mx.bfloat16)
            for nb_s, mt_s, un_w13, un_w2 in ((8, 1, 2, 2), (24, 1, 2, 2), (32, 1, 2, 1), (40, 2, 1, 1)):
                xs_d = mx.zeros((nb_s, c.dim), mx.bfloat16)
                hs_d = MET._shared_w13_swiglu_nax_kernel()(
                    inputs=[xs_d, sw1_w, sw1_s, sw1_s, sw1_w, sw1_s, sw1_s,
                            MET._nb_i32(nb_s), MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                    template=[("K", c.dim), ("N_OUT", c.moe_inter_dim), ("MT", mt_s), ("KS", 2), ("UNROLL", un_w13)],
                    grid=(128, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(nb_s, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
                )[0]
                outs.append(hs_d)
                rs_d = mx.zeros((nb_s * 6, 1, c.dim), mx.bfloat16)
                iv_d = mx.zeros((nb_s * 6,), mx.uint32)
                outs.append(MET._shared_w2_combine_nax_kernel()(
                    inputs=[hs_d, sw2_w, sw2_s, sw2_s, rs_d, iv_d, MET._nb_i32(nb_s)],
                    template=[("K", c.moe_inter_dim), ("N_OUT", c.dim), ("MT", mt_s), ("KS", 2), ("UNROLL", un_w2)],
                    grid=(64, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(nb_s, c.dim)], output_dtypes=[mx.bfloat16],
                )[0])
        nq_w = c.n_heads * c.head_dim
        if nq_w >= 16384 and nq_w % 128 == 0 and c.q_lora_rank % 64 == 0:
            wqb_w = mx.zeros((nq_w, c.q_lora_rank // 4), mx.uint32)
            wqb_s = mx.zeros((nq_w, c.q_lora_rank // 64), mx.bfloat16)
            for nb_q, mt_q, sgn_q, un_q in ((16, 1, 4, 2), (24, 2, 4, 1)):
                tpg_q = sgn_q * 32
                outs.append(MET._aff8_regdirect_nax_kernel()(
                    inputs=[mx.zeros((nb_q, c.q_lora_rank), mx.bfloat16), wqb_w, wqb_s, wqb_s, MET._nb_i32(nb_q)],
                    template=[("K", c.q_lora_rank), ("N_OUT", nq_w), ("MT", mt_q), ("KS", 1), ("SG_N", sgn_q), ("UNROLL", un_q)],
                    grid=(tpg_q, 1, 1), threadgroup=(tpg_q, 1, 1),
                    output_shapes=[(nb_q, nq_w)], output_dtypes=[mx.bfloat16],
                )[0])
        k_wob = c.o_groups * c.o_lora_rank
        if k_wob >= 4096 and k_wob % 512 == 0 and c.dim % 64 == 0:
            wob_w = mx.zeros((c.dim, k_wob // 4), mx.uint32)
            wob_s = mx.zeros((c.dim, k_wob // 64), mx.bfloat16)
            outs.append(MET._aff8_regdirect_nax_kernel()(
                inputs=[mx.zeros((24, k_wob), mx.bfloat16), wob_w, wob_s, wob_s, MET._nb_i32(24)],
                template=[("K", k_wob), ("N_OUT", c.dim), ("MT", 1), ("KS", 4), ("SG_N", 2), ("UNROLL", 2)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(24, c.dim)], output_dtypes=[mx.bfloat16],
            )[0])
        # Wave 24: prewarm reg-direct NAX aff8 dense (wq_a+wkv ks=8, sg_n=1, mt in 1,2) + wo_b aff8_nax32_dense (nb>32)
        n_qakv = c.q_lora_rank + c.head_dim
        if n_qakv % 32 == 0 and c.dim % 512 == 0:
            qk_w32 = mx.zeros((n_qakv, c.dim // 4), mx.uint32)
            qk_s32 = mx.zeros((n_qakv, c.dim // 64), mx.bfloat16)
            for nb_qk, mt_qk, un_qk in ((16, 1, 2), (24, 2, 1)):
                outs.append(MET._aff8_regdirect_nax_kernel()(
                    inputs=[mx.zeros((nb_qk, c.dim), mx.bfloat16), qk_w32, qk_s32, qk_s32, MET._nb_i32(nb_qk)],
                    template=[("K", c.dim), ("N_OUT", n_qakv), ("MT", mt_qk), ("KS", 8), ("SG_N", 1), ("UNROLL", un_qk)],
                    grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(nb_qk, n_qakv)], output_dtypes=[mx.bfloat16],
                )[0])
        if k_wob >= 4096 and k_wob % 256 == 0 and c.dim % 32 == 0:
            wb_w32 = mx.zeros((c.dim, k_wob // 4), mx.uint32)
            wb_s32 = mx.zeros((c.dim, k_wob // 64), mx.bfloat16)
            outs.append(MET.aff8_nax32_dense(
                mx.zeros((24, k_wob), mx.bfloat16), wb_w32, wb_s32, wb_s32, sk=4, use_32=False
            ))
        # Wave 19: prewarm BN=16 NAX gate (KS=16 & KS=8, main + DSpark), wide route_sort_tile,
        # BK=128 attn (single + mb7/mb8), DSpark ROPE_Q, and 1-pass BF16 PCTree LSE+TopK.
        ds_ne_p = int(getattr(c, "dspark_n_routed_experts", 0) or 0)
        ds_tk_p = int(getattr(c, "dspark_n_activated_experts", 0) or 0)
        for ne_g in (c.n_routed_experts, ds_ne_p):
            if ne_g >= 16 and ne_g % 16 == 0 and c.dim % 512 == 0:
                gw_p = mx.zeros((ne_g, c.dim), mx.bfloat16)
                for nb_g, ks_g in ((12, 16), (24, 8)):
                    outs.append(DM._gate_nax_bn16_kernel()(
                        inputs=[mx.zeros((nb_g, c.dim), mx.bfloat16), gw_p, DM._const((1.0,)), DM._const_i32(nb_g)],
                        template=[("NE", ne_g), ("DIM", c.dim), ("KS", ks_g)],
                        grid=((ne_g // 16) * (ks_g * 32), (nb_g + 15) // 16, 1),
                        threadgroup=(ks_g * 32, 1, 1),
                        output_shapes=[(nb_g * ne_g,), (nb_g * c.dim,)],
                        output_dtypes=[mx.float32, mx.bfloat16],
                    )[0])
        for ne_rt, tk_rt in ((c.n_routed_experts, c.n_activated_experts), (ds_ne_p, ds_tk_p)):
            if 1 <= ne_rt <= 512 and 1 <= tk_rt <= 8:
                m_rt = 16 * tk_rt
                mt_rt = max(1, min(m_rt, (m_rt + ne_rt * 15) // 16))
                outs.append(DM._route_sort_tile_wide_kernel()(
                    inputs=[mx.zeros((16, ne_rt), mx.float32), mx.zeros((ne_rt,), mx.float32), DM._const((1.0,))],
                    template=[("NE", ne_rt), ("TOPK", tk_rt), ("BM", 16)],
                    grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
                    output_shapes=[(m_rt,), (m_rt,), (m_rt,), (m_rt,), (ne_rt + 1,), (1 + mt_rt * 3,), (m_rt,), (m_rt,)],
                    output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
                )[0])
        if c.n_heads == 64 and c.head_dim == 512 and c.rope_head_dim == 64:
            # Use t_p=2 rows (2*7=14 elems >= 8 -> `device` address space, matching runtime t_n>=40!).
            q_bk = mx.zeros((t_p, 64, 512), mx.bfloat16)
            win_bk = mx.zeros((128, 528), mx.uint8)
            pool_bk = mx.zeros((64, 288), mx.uint8)
            wi_bk = mx.zeros((t_p, 128), mx.int32)
            ci_bk = mx.zeros((t_p, 64), mx.int32)
            mq_bk = mx.array([[128, 64, 64, 0, 0, 64, 2]] * t_p, mx.int32)
            for wis_b in (0, 1):
                for rq_b in (0, 1):
                    outs.append(DL.attn_nax_v3_bk128_kernel()(
                        inputs=[q_bk, win_bk, pool_bk, wi_bk, ci_bk, mq_bk, _const((512.0**-0.5,)), cos1, sin1],
                        template=[("H", 64), ("WIS", wis_b), ("ROPE_Q", rq_b)],
                        grid=(2 * 128, t_p, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(t_p * 64 * 2 * 512,), (t_p * 64 * 2,), (t_p * 64 * 2,)],
                        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                    )[0])
                for nb_mb in (2, 4, 7, 8, 16):
                    outs.append(DL.attn_nax_v3_bk128_mb_kernel(nb_mb)(
                        inputs=[q_bk, win_bk, *([pool_bk] * nb_mb), wi_bk, ci_bk, mq_bk, _const((512.0**-0.5,)), cos1, sin1],
                        template=[("H", 64), ("WIS", wis_b), ("ROPE_Q", 1)],
                        grid=(2 * 128, t_p, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(t_p * 64 * 2 * 512,), (t_p * 64 * 2,), (t_p * 64 * 2,)],
                        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                    )[0])
            try:
                from ..mlx_lm_mtp import pctree as _PT

                if _PT.fused_pctree_topk_enabled():
                    outs.extend(_PT._fused_add_lse_topk(mx.zeros((4096,), mx.bfloat16), mx.zeros((3, 4096), mx.bfloat16), 3))
                    qv_p, qi_p = _PT._fused_add_topk_2d(mx.zeros((2, 4096), mx.bfloat16), mx.zeros((4, 4096), mx.bfloat16), 20, 2)
                    outs.extend((qv_p, qi_p))
                    outs.extend(_PT._fused_stoch_select(qv_p, qi_p, 3))
            except Exception:
                pass
            dq_d = mx.zeros((2, 64, 512), mx.bfloat16)
            dkv_d = mx.zeros((1, 32, 512), mx.bfloat16)
            dms_d = mx.zeros((8,), mx.int32)
            dpr_d = mx.array([2, 32, 0, 0, 0, 0, 0, 0], mx.int32)
            for hm in (0, 1):
                outs.append(DL.dspark_attn_nax_kernel()(
                    inputs=[dq_d, dkv_d, sink, cos1, sin1, dms_d, dpr_d],
                    template=[("HAS_MASK", hm)],
                    grid=(4 * 128, 2, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(2, 64 * 512)], output_dtypes=[mx.bfloat16],
                )[0])
                outs.append(DL.dspark_attn_nax_ropeq_kernel()(
                    inputs=[dq_d, dkv_d, sink, cos1, sin1, dms_d, dpr_d],
                    template=[("HAS_MASK", hm)],
                    grid=(4 * 128, 2, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(2, 64 * 512)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 8: prewarm DSpark NAX MoE gate (NE=128) and exact zero-sort apply_top_p (fp32/bf16)
        ds_ne = int(getattr(c, "dspark_n_routed_experts", 0) or 0)
        if ds_ne >= 32 and ds_ne % 32 == 0 and ds_ne != c.n_routed_experts and c.dim % 256 == 0:
            outs.append(DM._gate_nax_bf16_kernel()(
                inputs=[mx.zeros((20, c.dim), mx.bfloat16), mx.zeros((ds_ne, c.dim), mx.bfloat16),
                        DM._const((1.0,)), DM._const_i32(20)],
                template=[("NE", ds_ne), ("DIM", c.dim), ("KS", 8)],
                grid=((ds_ne // 32) * 256, 2, 1), threadgroup=(256, 1, 1),
                output_shapes=[(20 * ds_ne,), (20 * c.dim,)],
                output_dtypes=[mx.float32, mx.bfloat16],
            )[0])
        from omlx.utils.sampling import (
            apply_add_logprobs_top_p_renorm as _apply_add_top_p_renorm,
            apply_top_p as _apply_top_p,
            apply_top_p_renorm as _apply_top_p_renorm,
            fast_nucleus_support as _fast_nucleus_support,
            fast_nucleus_support_from_logits as _fast_nucleus_support_from_logits,
            fused_residual_logits as _fused_residual_logits,
        )
        for tp_dt in (mx.float32, mx.bfloat16):
            z_tp = mx.zeros((2, 4096), tp_dt)
            outs.append(_apply_top_p(z_tp, 0.95))
            outs.append(_apply_top_p_renorm(z_tp, 0.95, 1.0))
            outs.extend(_fast_nucleus_support(z_tp, 0.95, 1.0))
            outs.extend(_fast_nucleus_support_from_logits(z_tp, 0.95, 1.0))
        outs.append(_apply_add_top_p_renorm(mx.zeros((2, 4096), mx.bfloat16), mx.zeros((2, 4096), mx.bfloat16), 0.95, 1.0))
        outs.append(_apply_add_top_p_renorm(mx.zeros((2, 4096), mx.float32), mx.zeros((2, 4096), mx.bfloat16), 0.95, 1.0))
        from omlx.utils.sampling import (
            apply_add_logprobs_top_p_renorm_sample as _apply_add_top_p_renorm_sample,
            fast_add_nucleus_sample_sparse as _fast_add_nucleus_sample_sparse,
            sparse_q_lookup as _sparse_q_lookup,
        )
        outs.extend(_apply_add_top_p_renorm_sample(mx.zeros((2, 4096), mx.bfloat16), mx.zeros((2, 4096), mx.bfloat16), 0.95, 1.0))
        outs.extend(_apply_add_top_p_renorm_sample(mx.zeros((2, 4096), mx.float32), mx.zeros((2, 4096), mx.bfloat16), 0.95, 1.0))
        # Wave 20: prewarm 1-pass sparse draft nucleus sampler + TG-SRAM hash lookup (both constant & device d_2d)
        for dt_sp in (mx.bfloat16, mx.float32):
            sp_r = _fast_add_nucleus_sample_sparse(mx.zeros((2, 4096), dt_sp), mx.zeros((2, 4096), mx.bfloat16), 0.95, 1.0)
            if sp_r is not None:
                outs.extend(sp_r)
        for b_lk in (1, 2):
            outs.extend(
                _sparse_q_lookup(
                    mx.zeros((b_lk, 5, 512), mx.int32),
                    mx.zeros((b_lk, 5), mx.int32),
                    mx.zeros((b_lk, 5, 512), mx.int32),
                    mx.zeros((b_lk, 5, 512), mx.float32),
                )
            )
        outs.append(_fused_residual_logits(mx.zeros((2, 4096), mx.float32), mx.zeros((2, 4096), mx.float32)))
        # Wave 14B: prewarm Split-K NAX gate + fused Split-K route_sort_tile + Split-K NAX shared_w13/w2_combine
        if c.n_routed_experts % 32 == 0 and c.dim % 256 == 0:
            gw_sk = mx.zeros((c.n_routed_experts, c.dim), mx.bfloat16)
            for nb_sk, u32_sk, ht_sk in ((8, 0, 0), (24, 1, 0), (48, 1, 1)):
                ps_sk, _ = DM._gate_splitk_nax_kernel()(
                    inputs=[mx.zeros((nb_sk, c.dim), mx.bfloat16), gw_sk, MET._nb_i32(nb_sk)],
                    template=[("NE", c.n_routed_experts), ("DIM", c.dim), ("SPLIT_K", 16), ("USE_32", u32_sk), ("HAS_TAIL16", ht_sk)],
                    grid=(32, 16, 1), threadgroup=(32, 1, 1),
                    output_shapes=[(16, nb_sk, c.n_routed_experts), (nb_sk, c.dim)],
                    output_dtypes=[mx.float32, mx.bfloat16],
                )
                outs.append(ps_sk)
            outs.append(DM._route_sort_tile_splitk_kernel()(
                inputs=[mx.zeros((16, 8, c.n_routed_experts), mx.float32), mx.zeros((c.n_routed_experts,), mx.float32),
                        DM._const((c.route_scale,)), DM._const((getattr(c, "gate_temp", 1.0),))],
                template=[("NE", c.n_routed_experts), ("TOPK", c.n_activated_experts), ("BM", 16), ("SPLIT_K", 16)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8 * c.n_activated_experts,), (8 * c.n_activated_experts,), (8 * c.n_activated_experts,),
                               (8 * c.n_activated_experts,), (c.n_routed_experts + 1,), (1 + 8 * c.n_activated_experts * 3,),
                               (8 * c.n_activated_experts,), (8 * c.n_activated_experts,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
            )[0])
        if c.dim % 256 == 0 and c.moe_inter_dim % 128 == 0:
            sw1_w = mx.zeros((c.moe_inter_dim, c.dim // 4), mx.uint32)
            sw1_s = mx.zeros((c.moe_inter_dim, c.dim // 64), mx.bfloat16)
            sw2_w = mx.zeros((c.dim, c.moe_inter_dim // 4), mx.uint32)
            sw2_s = mx.zeros((c.dim, c.moe_inter_dim // 64), mx.bfloat16)
            for nb_sk, u32_sk, ht_sk in ((8, 0, 0), (24, 1, 0), (48, 1, 1)):
                outs.append(MET._shared_w13_splitk_p1_kernel()(
                    inputs=[mx.zeros((nb_sk, c.dim), mx.bfloat16), sw1_w, sw1_s, sw1_s, sw1_w, sw1_s, sw1_s, MET._nb_i32(nb_sk)],
                    template=[("N_OUT", c.moe_inter_dim), ("K", c.dim), ("SPLIT_K", 4), ("USE_32", u32_sk), ("HAS_TAIL16", ht_sk)],
                    grid=(32, 4, 2), threadgroup=(32, 1, 1),
                    output_shapes=[(8, nb_sk, c.moe_inter_dim)], output_dtypes=[mx.float32],
                )[0])
                outs.append(MET._shared_w2_splitk_p1_kernel()(
                    inputs=[mx.zeros((nb_sk, c.moe_inter_dim), mx.bfloat16), sw2_w, sw2_s, sw2_s, MET._nb_i32(nb_sk)],
                    template=[("N_OUT", c.dim), ("K", c.moe_inter_dim), ("SPLIT_K", 2), ("USE_32", u32_sk), ("HAS_TAIL16", ht_sk)],
                    grid=(32, 2, 1), threadgroup=(32, 1, 1),
                    output_shapes=[(2, nb_sk, c.dim)], output_dtypes=[mx.float32],
                )[0])
            outs.append(MET._shared_w13_splitk_p2_kernel()(
                inputs=[mx.zeros((8, 8, c.moe_inter_dim), mx.float32), MET._nb_i32(8), MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                template=[("N_OUT", c.moe_inter_dim), ("SPLIT_K", 4)],
                grid=(c.moe_inter_dim, 8, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
            )[0])
            outs.append(MET._shared_w2_splitk_p2_kernel()(
                inputs=[mx.zeros((2, 8, c.dim), mx.float32), mx.zeros((48, c.dim), mx.bfloat16), mx.zeros((48,), mx.uint32), MET._nb_i32(8)],
                template=[("N_OUT", c.dim), ("SPLIT_K", 2)],
                grid=(c.dim // 4, 8, 1), threadgroup=(256, 1, 1),
                output_shapes=[(8, c.dim)], output_dtypes=[mx.bfloat16],
            )[0])
        # Wave 12/15: prewarm DSpark MXFP4 NAX MoE (NE=128, TOPK=3) + Split-K Gate + block_max_select_rows
        if ds_ne >= 32 and ds_ne % 32 == 0 and c.dim % 128 == 0 and c.moe_inter_dim % 128 == 0:
            ds_tk = int(getattr(c, "dspark_num_experts_per_tok", 3) or 3)
            if c.dim % 256 == 0:
                gw_ds = mx.zeros((ds_ne, c.dim), mx.bfloat16)
                for nb_sk, u32_sk, ht_sk in ((8, 0, 0), (24, 1, 0), (48, 1, 1)):
                    ps_ds, _ = DM._gate_splitk_nax_kernel()(
                        inputs=[mx.zeros((nb_sk, c.dim), mx.bfloat16), gw_ds, MET._nb_i32(nb_sk)],
                        template=[("NE", ds_ne), ("DIM", c.dim), ("SPLIT_K", 16), ("USE_32", u32_sk), ("HAS_TAIL16", ht_sk)],
                        grid=(32, 16, 1), threadgroup=(32, 1, 1),
                        output_shapes=[(16, nb_sk, ds_ne), (nb_sk, c.dim)],
                        output_dtypes=[mx.float32, mx.bfloat16],
                    )
                    outs.append(ps_ds)
                outs.append(DM._route_sort_tile_splitk_kernel()(
                    inputs=[mx.zeros((16, 8, ds_ne), mx.float32), mx.zeros((ds_ne,), mx.float32),
                            DM._const((c.route_scale,)), DM._const((getattr(c, "gate_temp", 1.0),))],
                    template=[("NE", ds_ne), ("TOPK", ds_tk), ("BM", 16), ("SPLIT_K", 16)],
                    grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(8 * ds_tk,), (8 * ds_tk,), (8 * ds_tk,), (8 * ds_tk,),
                                   (ds_ne + 1,), (1 + 8 * ds_tk * 3,), (8 * ds_tk,), (8 * ds_tk,)],
                    output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
                )[0])
            outs.append(DM._route_sort_tile_kernel()(
                inputs=[mx.zeros((20, ds_ne), mx.float32), mx.zeros((ds_ne,), mx.float32), DM._const((c.route_scale,))],
                template=[("NE", ds_ne), ("TOPK", ds_tk), ("BM", 16)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(20 * ds_tk,), (20 * ds_tk,), (20 * ds_tk,), (20 * ds_tk,),
                               (ds_ne + 1,), (1 + 20 * ds_tk * 3,), (20 * ds_tk,), (20 * ds_tk,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
            )[0])
            mw1_d = mx.zeros((1, c.moe_inter_dim, c.dim // 8), mx.uint32)
            ms1_d = mx.zeros((1, c.moe_inter_dim, c.dim // 32), mx.uint8)
            mw2_d = mx.zeros((1, c.dim, c.moe_inter_dim // 8), mx.uint32)
            ms2_d = mx.zeros((1, c.dim, c.moe_inter_dim // 32), mx.uint8)
            outs.append(MET._fused_w13_mxfp4_nax_kernel()(
                inputs=[mx.zeros((1, c.dim), mx.bfloat16), mw1_d, ms1_d, mw1_d, ms1_d,
                        ws0, ri0, tt0, MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                template=[("N_OUT", c.moe_inter_dim), ("K", c.dim), ("KS", 1)],
                grid=(64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(1, 1, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
            )[0])
            outs.append(MET._lean_w2_mxfp4_nax_kernel()(
                inputs=[mx.zeros((1, c.moe_inter_dim), mx.bfloat16), mw2_d, ms2_d, tt0],
                template=[("N_OUT", c.dim), ("K", c.moe_inter_dim), ("BN", 32), ("KS", 2)],
                grid=(64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(1, 1, c.dim)], output_dtypes=[mx.bfloat16],
            )[0])
            # Wave 17/20: prewarm DSpark MXFP8 shared_w13 + shared_w2_combine (TOPK=3, MT in 1, 2)
            sh8_w1 = mx.zeros((c.moe_inter_dim, c.dim // 4), mx.uint32)
            sh8_s1 = mx.zeros((c.moe_inter_dim, c.dim // 32), mx.uint8)
            sh8_w2 = mx.zeros((c.dim, c.moe_inter_dim // 4), mx.uint32)
            sh8_s2 = mx.zeros((c.dim, c.moe_inter_dim // 32), mx.uint8)
            for nb_ds, mt_ds in ((20, 1), (40, 2)):
                hs8 = MET._mxfp8_sh_w13_nax_kernel()(
                    inputs=[mx.zeros((nb_ds, c.dim), mx.bfloat16), sh8_w1, sh8_s1, sh8_w1, sh8_s1,
                            MET._nb_i32(nb_ds), MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                    template=[("K", c.dim), ("N_OUT", c.moe_inter_dim), ("MT", mt_ds), ("KS", 2), ("SCALE_2D", 0)],
                    grid=(128, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(nb_ds, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
                )[0]
                outs.append(hs8)
                outs.append(MET._mxfp8_sh_w2_comb_nax_kernel()(
                    inputs=[hs8, sh8_w2, sh8_s2, mx.zeros((nb_ds * ds_tk, 1, c.dim), mx.bfloat16),
                            mx.zeros((nb_ds * ds_tk,), mx.uint32), MET._nb_i32(nb_ds)],
                    template=[("K", c.moe_inter_dim), ("N_OUT", c.dim), ("MT", mt_ds), ("KS", 2), ("TOPK", ds_tk), ("SCALE_2D", 0)],
                    grid=(64, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(nb_ds, c.dim)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 17: prewarm shared-key multi-query NAX indexer (n_bufs in 1, 4, 8; ratio in 1, 2; tps=2)
        im_sh = mx.array([32, 0, 32, 0, 1, 0, 0, 0], mx.int32)
        ig_sh = mx.array([[0, 2, 32, 32, 0], [0, 0, 0, 0, 0]], mx.int32)
        ip_sh = mx.zeros((8,), mx.int32)
        for nb_sh in (1, 4, 8, 16):
            k_sh = DK._nax_decode_shared_kernel(nb_sh)
            for rat_sh in (1, 2):
                outs.append(k_sh(
                    inputs=[iq2, *([ik] * nb_sh), iw2, im_sh, ig_sh, ip_sh],
                    template=[("HEADS", 32), ("RATIO", rat_sh), ("TILES_PER_SG", 2)],
                    grid=(128, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(1, 2, 32)], output_dtypes=[mx.float32],
                )[0])
        outs.extend(DK.block_max_select_rows(mx.zeros((1, 1, 64), mx.float32), [64], [4], 8, [63], 1))
        # Wave 10/17: prewarm Engram gate_add (bf16/fp32 weights) and MarkovHead Q8 aff8_regdirect_nax (sg_n=2,4)
        from . import engram as DE
        if c.dim % 1024 == 0:
            eh_d = mx.zeros((1, 2, 4, c.dim), mx.bfloat16)
            ekv_d = mx.zeros((1, 2, 5 * c.dim), mx.bfloat16)
            for w_dt in (mx.bfloat16, mx.float32):
                eqw_d = mx.ones((4, c.dim), w_dt)
                outs.append(DE._engram_gate_add_kernel()(
                    inputs=[eh_d, ekv_d, eqw_d, eqw_d, DE._engram_eps_buf(c.norm_eps)],
                    template=[("HC", 4), ("DIM", c.dim), ("T_W", w_dt)],
                    grid=(1024, 8, 1), threadgroup=(1024, 1, 1),
                    output_shapes=[eh_d.shape], output_dtypes=[mx.bfloat16],
                )[0])
        mr = int(getattr(c, "dspark_markov_rank", 256) or 0)
        if mr >= 64 and mr % 64 == 0 and c.vocab_size % 128 == 0:
            mw_d = mx.zeros((c.vocab_size, mr // 4), mx.uint32)
            ms_d = mx.zeros((c.vocab_size, mr // 64), mx.bfloat16)
            un_m = 2 if (mr // 64) % 2 == 0 else 1
            for sg_m in (2, 4):
                outs.append(MET._aff8_regdirect_nax_kernel()(
                    inputs=[mx.zeros((4, mr), mx.bfloat16), mw_d, ms_d, ms_d, MET._nb_i32(4)],
                    template=[("K", mr), ("N_OUT", c.vocab_size), ("MT", 1), ("KS", 1), ("SG_N", sg_m), ("UNROLL", un_m)],
                    grid=(sg_m * 32, 1, 1), threadgroup=(sg_m * 32, 1, 1),
                    output_shapes=[(4, c.vocab_size)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 26B: prewarm hardware-native NAX tile-major MoE & dense kernels (zero cold JIT)
        if c.dim % 128 == 0 and c.moe_inter_dim % 128 == 0:
            tt_pw = mx.array([1, 0, 0, 1, 0, 0, 0, 0], mx.int32)
            ctr_pw = mx.zeros((8,), mx.int32)
            ws_pw = mx.ones((8,), mx.float32)
            ri_pw = mx.zeros((8,), mx.int32)
            outs.append(MET.build_tile_table_sorted(mx.zeros((8,), mx.int32), c.n_routed_experts, bm=16))
            wp2_13 = mx.zeros((1, c.moe_inter_dim // 32, 2, c.dim // 64, 160), mx.uint32)
            wp3_13 = mx.zeros((1, c.moe_inter_dim // 32, 2, c.dim // 64, 224), mx.uint32)
            wp3_2 = mx.zeros((1, c.dim // 32, c.moe_inter_dim // 64, 224), mx.uint32)
            for b_t, wp_t, ks_t, un_t in ((2, wp2_13, 1, 2), (2, wp2_13, 2, 1), (3, wp3_13, 2, 1)):
                tpg_t = 64 if ks_t == 1 else 128
                for dx_t in (0, 1):
                    for dq_t in (0, 1):
                        outs.append(MET._fused_w13_tiled_nax_kernel()(
                            inputs=[mx.zeros((8, c.dim), mx.bfloat16), wp_t, ws_pw, ri_pw, tt_pw,
                                    MET._lim_scalar(float(c.swiglu_limit or 0.0)), ctr_pw],
                            template=[("N_OUT", c.moe_inter_dim), ("K", c.dim), ("BITS", b_t), ("KS", ks_t),
                                      ("UNROLL", un_t), ("DIRECT_X", dx_t), ("DYN_QUEUE", dq_t)],
                            grid=(tpg_t, 1, 1), threadgroup=(tpg_t, 1, 1),
                            output_shapes=[(8, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
                        )[0])
            for dq_t in (0, 1):
                outs.append(MET._lean_w2_tiled_nax_kernel()(
                    inputs=[mx.zeros((8, c.moe_inter_dim), mx.bfloat16), wp3_2, tt_pw, ctr_pw],
                    template=[("N_OUT", c.dim), ("K", c.moe_inter_dim), ("KS", 2), ("DYN_QUEUE", dq_t)],
                    grid=(64, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(8, c.dim)], output_dtypes=[mx.bfloat16],
                )[0])
        if nq_w >= 16384 and nq_w % 128 == 0 and c.q_lora_rank % 64 == 0:
            wp_q = mx.zeros((1, c.q_lora_rank // 64, 544), mx.uint32)
            for ks_q, mt_q, sgn_q, sgm_q, n_q in (
                (1, 1, 4, 1, 16),
                (1, 2, 4, 1, 24),
                (1, 1, 1, 4, 32),
                (2, 1, 1, 3, 48),
                (2, 1, 1, 4, 64),
            ):
                tpg_q = ks_q * sgn_q * sgm_q * 32
                outs.append(MET._dense_aff8_tiled_nax_kernel()(
                    inputs=[mx.zeros((n_q, c.q_lora_rank), mx.bfloat16), wp_q, MET._nb_i32(n_q)],
                    template=[("K", c.q_lora_rank), ("N_OUT", nq_w), ("MT", mt_q), ("KS", ks_q), ("SG_N", sgn_q), ("SG_M", sgm_q)],
                    grid=(tpg_q, 1, 1), threadgroup=(tpg_q, 1, 1),
                    output_shapes=[(n_q, nq_w)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 35: prewarm mix_partial_v4_kernel (BT_G=2,4 x POST=False,True)
        if getattr(c, "hc_mult", 0) == 4 and c.dim % 256 == 0:
            mixw_pw = (2 + c.hc_mult) * c.hc_mult
            npart_pw = c.dim // 64
            fn_pw = mx.zeros((mixw_pw, c.hc_mult * c.dim), mx.float32)
            res_pw = mx.zeros((8, c.hc_mult * c.dim), mx.bfloat16)
            sub_pw = mx.zeros((8, c.dim), mx.bfloat16)
            po_pw = mx.zeros((8, c.hc_mult), mx.float32)
            cb_pw = mx.zeros((8, c.hc_mult * c.hc_mult), mx.float32)
            pr_pw = mx.zeros((8, c.hc_mult), mx.float32)
            dm_pw = _dummy(mx.float32)
            for bt_pw in (2, 4):
                for post_pw in (False, True):
                    outs.append(DL.mix_partial_v4_kernel()(
                        inputs=[res_pw, fn_pw, sub_pw if post_pw else dm_pw, po_pw if post_pw else dm_pw, cb_pw if post_pw else dm_pw, pr_pw, MET._nb_i32(8)],
                        template=[("HC", c.hc_mult), ("DIM", c.dim), ("MIX", mixw_pw), ("NPART", npart_pw), ("POST", post_pw), ("BT_G", bt_pw)],
                        grid=(256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(8 * npart_pw * (mixw_pw + 2),), (8 * c.hc_mult * c.dim if post_pw else 1,), (8 * c.dim,)],
                        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
                    )[0])
        if k_wob >= 4096 and k_wob % 512 == 0 and c.dim % 64 == 0:
            wp_ob = mx.zeros((1, k_wob // 64, 544), mx.uint32)
            for ks_ob, sgn_ob, sgm_ob, mt_ob, n_ob in (
                (4, 2, 1, 2, 24),
                (2, 2, 2, 1, 32),
                (4, 1, 3, 1, 48),
                (2, 1, 4, 1, 64),
            ):
                tpg_ob = ks_ob * sgn_ob * sgm_ob * 32
                outs.append(MET._dense_aff8_tiled_nax_kernel()(
                    inputs=[mx.zeros((n_ob, k_wob), mx.bfloat16), wp_ob, MET._nb_i32(n_ob)],
                    template=[("K", k_wob), ("N_OUT", c.dim), ("MT", mt_ob), ("KS", ks_ob), ("SG_N", sgn_ob), ("SG_M", sgm_ob)],
                    grid=(tpg_ob, 1, 1), threadgroup=(tpg_ob, 1, 1),
                    output_shapes=[(n_ob, c.dim)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 42A: prewarm tiled wq_a+wkv (nb=16..48), tiled shared_w13/w2, and DSpark tiled MXFP4 MoE
        n_qakv = c.q_lora_rank + c.head_dim
        if n_qakv % 64 == 0 and c.dim % 512 == 0:
            wp_qakv = mx.zeros((1, c.dim // 64, 544), mx.uint32)
            for ks_qa, sgm_qa, n_qa in ((4, 1, 24), (8, 2, 32), (4, 3, 48)):
                tpg_qa = ks_qa * sgm_qa * 32
                outs.append(MET._dense_aff8_tiled_nax_kernel()(
                    inputs=[mx.zeros((n_qa, c.dim), mx.bfloat16), wp_qakv, MET._nb_i32(n_qa)],
                    template=[("K", c.dim), ("N_OUT", n_qakv), ("MT", 1), ("KS", ks_qa), ("SG_N", 1), ("SG_M", sgm_qa)],
                    grid=(tpg_qa, 1, 1), threadgroup=(tpg_qa, 1, 1),
                    output_shapes=[(n_qa, n_qakv)], output_dtypes=[mx.bfloat16],
                )[0])
        if c.dim % 128 == 0 and c.moe_inter_dim % 64 == 0:
            wp_sh13 = mx.zeros((1, 2, c.dim // 64, 544), mx.uint32)
            wp_sh2 = mx.zeros((1, c.moe_inter_dim // 64, 544), mx.uint32)
            rs_sh = mx.zeros((16 * 6, c.dim), mx.bfloat16)
            inv_sh = mx.zeros((16 * 6,), mx.uint32)
            for mt_s, sgm_s in ((1, 1), (2, 1), (1, 2), (1, 3), (1, 4)):
                tpg_s = 2 * 2 * sgm_s * 32
                outs.append(MET._sh_w13_tiled_nax_kernel()(
                    inputs=[mx.zeros((16, c.dim), mx.bfloat16), wp_sh13, MET._nb_i32(16), MET._lim_scalar(float(c.swiglu_limit or 0.0))],
                    template=[("K", c.dim), ("N_OUT", c.moe_inter_dim), ("MT", mt_s), ("KS", 2), ("SG_M", sgm_s)],
                    grid=(tpg_s, 1, 1), threadgroup=(tpg_s, 1, 1),
                    output_shapes=[(16, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
                )[0])
            for mt_s, sgm_s in ((1, 1), (2, 1), (1, 3), (1, 4), (2, 2)):
                tpg_w2 = 2 * sgm_s * 32
                outs.append(MET._sh_w2_comb_tiled_nax_kernel()(
                    inputs=[mx.zeros((16, c.moe_inter_dim), mx.bfloat16), wp_sh2, rs_sh, inv_sh, MET._nb_i32(16)],
                    template=[("K", c.moe_inter_dim), ("N_OUT", c.dim), ("MT", mt_s), ("KS", 2), ("SG_M", sgm_s)],
                    grid=(tpg_w2, 1, 1), threadgroup=(tpg_w2, 1, 1),
                    output_shapes=[(16, c.dim)], output_dtypes=[mx.bfloat16],
                )[0])
            wp_ds13 = mx.zeros((1, 1, 2, c.dim // 64, 272), mx.uint32)
            wp_ds2 = mx.zeros((1, 1, c.moe_inter_dim // 64, 272), mx.uint32)
            tt_ds = mx.array([1, 0, 0, 8], mx.int32)
            ws_ds = mx.ones((8,), mx.float32)
            ri_ds = mx.zeros((8,), mx.int32)
            ctr_ds = mx.zeros((8,), mx.int32)
            for ds_ks in (1, 2):
                outs.append(MET._dspark_w13_mxfp4_tiled_nax_kernel()(
                    inputs=[mx.zeros((8, c.dim), mx.bfloat16), wp_ds13, ws_ds, ri_ds, tt_ds,
                            MET._lim_scalar(float(c.swiglu_limit or 0.0)), ctr_ds],
                    template=[("N_OUT", c.moe_inter_dim), ("K", c.dim), ("KS", ds_ks)],
                    grid=(64 * ds_ks, 1, 1), threadgroup=(64 * ds_ks, 1, 1),
                    output_shapes=[(8, c.moe_inter_dim)], output_dtypes=[mx.bfloat16],
                )[0])
            outs.append(MET._dspark_w2_mxfp4_tiled_nax_kernel()(
                inputs=[mx.zeros((8, c.moe_inter_dim), mx.bfloat16), wp_ds2, tt_ds, ctr_ds],
                template=[("N_OUT", c.dim), ("K", c.moe_inter_dim), ("KS", 2)],
                grid=(64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(8, c.dim)], output_dtypes=[mx.bfloat16],
            )[0])
        if c.vocab_size % 32 == 0 and c.dim % 64 == 0:
            wp_q4h = mx.zeros((1, c.dim // 64, 288), mx.uint32)
            for sgm_h in (1, 2):
                tpg_h = 2 * sgm_h * 32
                outs.append(MET._dense_aff4_tiled_nax_kernel()(
                    inputs=[mx.zeros((16 * sgm_h, c.dim), mx.bfloat16), wp_q4h, MET._nb_i32(16 * sgm_h)],
                    template=[("K", c.dim), ("N_OUT", c.vocab_size), ("MT", 1), ("KS", 1), ("SG_N", 2), ("SG_M", sgm_h)],
                    grid=(tpg_h, 1, 1), threadgroup=(tpg_h, 1, 1),
                    output_shapes=[(16 * sgm_h, c.vocab_size)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 36: prewarm 1-stage & 2-stage O(1) csort route kernels, BF16 index_select_rows,
        # and MarkovHead sg_m=4 tiled NAX variants (zero cold JIT!).
        if 1 <= c.n_routed_experts <= 512 and 1 <= c.n_activated_experts <= 8:
            ne_pw, topk_pw = int(c.n_routed_experts), int(c.n_activated_experts)
            nb_pw = 8
            ms_pw = nb_pw * topk_pw
            mt_pw = max(1, min(ms_pw, (ms_pw + ne_pw * 15) // 16))
            sc_pw = mx.zeros((nb_pw, ne_pw), mx.float32)
            bi_pw = mx.zeros((ne_pw,), mx.float32)
            rs_pw = DM._const((float(getattr(c, "route_scale", 1.0)),))
            outs.append(DM._route_1s_csort_kernel()(
                inputs=[sc_pw, bi_pw, rs_pw],
                template=[("NE", ne_pw), ("TOPK", topk_pw), ("BM", 16)],
                grid=(512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(ms_pw,), (ms_pw,), (ms_pw,), (ms_pw,), (ne_pw + 1,), (1 + mt_pw * 3,), (ms_pw,), (ms_pw,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
            )[0])
            fi_pw, w2_pw = DM._route_s1_topk_kernel()(
                inputs=[sc_pw, bi_pw, rs_pw],
                template=[("NE", ne_pw), ("TOPK", topk_pw)],
                grid=(nb_pw * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(ms_pw,), (ms_pw,)],
                output_dtypes=[mx.int32, mx.float32],
            )
            outs.append(DM._route_s2_csort_kernel()(
                inputs=[fi_pw, w2_pw],
                template=[("NE", ne_pw), ("TOPK", topk_pw), ("BM", 16)],
                grid=(512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(ms_pw,), (ms_pw,), (ms_pw,), (ms_pw,), (ne_pw + 1,), (1 + mt_pw * 3,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32],
            )[0])
        for cand_pw in (False, True):
            outs.append(DK._index_select_rows_bf16_kernel()(
                inputs=[
                    mx.zeros((1, 2, 64), mx.float32),
                    mx.zeros((1, 2, 64), mx.int32),
                    mx.array([64, 8, 0, 0, 0, 0, 0, 0], mx.uint32),
                    mx.array([[64, 8, 0xFFFFFFFF, 0xFFFFFFFF]] * 2, mx.uint32),
                ],
                template=[("CAND", cand_pw)],
                grid=(512, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, 2, 8)], output_dtypes=[mx.int32],
            )[0])
        if mr >= 64 and mr % 64 == 0 and c.vocab_size % 128 == 0:
            wp_mk = mx.zeros((1, mr // 64, 544), mx.uint32)
            for sn_mk, sm_mk in ((1, 4), (2, 4)):
                tpg_mk = sn_mk * sm_mk * 32
                outs.append(MET._dense_aff8_tiled_nax_kernel()(
                    inputs=[mx.zeros((16, mr), mx.bfloat16), wp_mk, MET._nb_i32(16)],
                    template=[("K", mr), ("N_OUT", c.vocab_size), ("MT", 1), ("KS", 1), ("SG_N", sn_mk), ("SG_M", sm_mk)],
                    grid=(tpg_mk, 1, 1), threadgroup=(tpg_mk, 1, 1),
                    output_shapes=[(16, c.vocab_size)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 37: prewarm double-buffered BK=128 NAX attention & var-budget tree win_pack
        w_sz_pw = int(getattr(c, "window_size", 0) or 0)
        if c.head_dim == 512 and c.n_heads == 64 and w_sz_pw > 0:
            q_db = mx.zeros((2, c.n_heads * c.head_dim), mx.bfloat16)
            w_db = mx.zeros((w_sz_pw + 4, c.head_dim + c.head_dim // 32), mx.uint8)
            p_db = mx.zeros((4, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
            wi_db = mx.zeros((2, w_sz_pw), mx.int32)
            ci_db = mx.zeros((2, 4), mx.int32)
            mq_db = mx.array([[w_sz_pw, 4, 4, 0, 0, 4, 2]] * 2, mx.int32)
            cs_db = mx.zeros((2, 32), mx.float32)
            for wis_db in (0, 1):
                outs.append(DL.attn_nax_v3_db_bk128_kernel()(
                    inputs=[q_db, w_db, p_db, wi_db, ci_db, mq_db, _const((c.head_dim ** -0.5,)), cs_db, cs_db],
                    template=[("H", c.n_heads), ("WIS", wis_db), ("ROPE_Q", 1)],
                    grid=(256, 2, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(2 * c.n_heads * 2 * c.head_dim,), (2 * c.n_heads * 2,), (2 * c.n_heads * 2,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )[0])
            for nb_db in (2, 4, 8, 16):
                outs.append(DL.attn_nax_v3_db_bk128_mb_kernel(nb_db)(
                    inputs=[q_db, w_db, *([p_db] * nb_db), wi_db, ci_db, mq_db, _const((c.head_dim ** -0.5,)), cs_db, cs_db],
                    template=[("H", c.n_heads), ("WIS", 1), ("ROPE_Q", 1)],
                    grid=(256, 2, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(2 * c.n_heads * 2 * c.head_dim,), (2 * c.n_heads * 2,), (2 * c.n_heads * 2,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )[0])
            wrow_db = c.head_dim + c.head_dim // 32
            o_wp = mx.zeros((1, w_sz_pw, wrow_db), mx.uint8)
            pk_wp = mx.zeros((8, wrow_db), mx.uint8)
            rm_wp = mx.array([0, 4, 4, 4, 0, 0, 0, 0], mx.int32)
            for nb_wp in (2, 4, 8, 16):
                for mr_wp in (4, 6, 8):
                    outs.append(DL.batch_tree_win_pack_var_kernel(nb_wp)(
                        inputs=[*([o_wp] * nb_wp), pk_wp, rm_wp],
                        template=[("W", w_sz_pw), ("MAX_R", mr_wp), ("WROW", wrow_db)],
                        grid=(8 * 128, 2, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(2, w_sz_pw + mr_wp, wrow_db)],
                        output_dtypes=[mx.uint8],
                    )[0])
        # Wave 38: prewarm contiguous tile-major wo_a NAX
        k_grp_pw = (c.n_heads * c.head_dim) // c.o_groups if getattr(c, "o_groups", 0) else 0
        if k_grp_pw >= 256 and k_grp_pw % 256 == 0 and getattr(c, "o_lora_rank", 0) % 32 == 0:
            wp_oa_pw = mx.zeros(((c.o_groups * c.o_lora_rank) // 32, k_grp_pw // 64, 528), mx.uint32)
            for nb_oa, ks_oa, mt_oa, sgm_oa in ((6, 4, 1, 1), (24, 2, 2, 2), (32, 2, 1, 2)):
                tpg_oa = ks_oa * sgm_oa * 32
                outs.append(MET._woa_tiled_nax_kernel()(
                    inputs=[mx.zeros((nb_oa, c.o_groups * k_grp_pw), mx.bfloat16), wp_oa_pw, MET._nb_i32(nb_oa)],
                    template=[("R", c.o_lora_rank), ("G", c.o_groups), ("K", k_grp_pw), ("MT", mt_oa), ("KS", ks_oa), ("SG_M", sgm_oa)],
                    grid=(tpg_oa, 1, 1), threadgroup=(tpg_oa, 1, 1),
                    output_shapes=[(nb_oa, c.o_groups * c.o_lora_rank)], output_dtypes=[mx.bfloat16],
                )[0])
        # Wave 39: prewarm aff4_tiled_nax SG_M=5 KS=2 for M=65..80 (B=15..16 D=5 dspark_logits)
        if c.dim % 64 == 0 and c.vocab_size % 32 == 0:
            wp_q4_pw = mx.zeros((1, c.dim // 64, 288), mx.uint32)
            tpg_q4 = 2 * 1 * 5 * 32
            outs.append(MET._dense_aff4_tiled_nax_kernel()(
                inputs=[mx.zeros((80, c.dim), mx.bfloat16), wp_q4_pw, MET._nb_i32(80)],
                template=[("K", c.dim), ("N_OUT", c.vocab_size), ("MT", 1), ("KS", 2), ("SG_N", 1), ("SG_M", 5)],
                grid=(tpg_q4, 1, 1), threadgroup=(tpg_q4, 1, 1),
                output_shapes=[(80, c.vocab_size)], output_dtypes=[mx.bfloat16],
            )[0])

        # Wave 40: prewarm 512T BF16 index_select_rows (n<=16384) & 8-layer coalesced tree win commit
        for cand_pw in (False, True):
            outs.append(DK._index_select_rows_bf16_512_kernel()(
                inputs=[
                    mx.zeros((1, 2, 64), mx.float32),
                    mx.zeros((1, 2, 64), mx.int32),
                    mx.array([64, 8, 0, 0, 0, 0, 0, 0], mx.uint32),
                    mx.array([[64, 8, 0xFFFFFFFF, 0xFFFFFFFF]] * 2, mx.uint32),
                ],
                template=[("CAND", cand_pw)],
                grid=(1024, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, 2, 8)], output_dtypes=[mx.int32],
            )[0])
        if c.head_dim == 512 and w_sz_pw > 0:
            wrow_cm = c.head_dim + c.head_dim // 32
            f_cm = mx.zeros((2, w_sz_pw + 4, wrow_cm), mx.uint8)
            wi_cm = mx.zeros((1, w_sz_pw), mx.int32)
            rm_cm = mx.zeros((8,), mx.int32)
            mt_cm = mx.array([w_sz_pw + 4, wrow_cm // 16, w_sz_pw, 0, 0, 0, 0, 0], mx.int32)
            outs.append(DL.batch_tree_win_commit_8l_kernel()(
                inputs=[*([f_cm] * 8), wi_cm, rm_cm, mt_cm],
                grid=(128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(1, w_sz_pw, wrow_cm)] * 8,
                output_dtypes=[mx.uint8] * 8,
            )[0])

            # Wave 41B/42B: prewarm zero-append KV/IK + zero-copy window tail-overlay kernels
            # Note: arrays >= 8 elems bind as Metal device*, < 8 elems bind as constant* — match live!
            q_ov = mx.zeros((4, c.n_heads * c.head_dim), mx.bfloat16)
            w_ov = mx.zeros((w_sz_pw + 4, wrow_cm), mx.uint8)
            wpk_ov = mx.zeros((4, wrow_cm), mx.uint8)
            p_ov = mx.zeros((4, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
            wi_ov = mx.zeros((4, w_sz_pw), mx.int32)
            ci_ov = mx.zeros((4, 4), mx.int32)
            mq_ov = mx.array([[w_sz_pw, 4, 4, 0, 0, 4, 2]] * 4, mx.int32)
            mq_ov0 = mx.array([[w_sz_pw, 0, 0, 0, 0, 4, 1]] * 4, mx.int32)
            tm_ov = mx.array([[2, 0]] * 4, mx.int32)
            cs_ov = mx.zeros((4, 32), mx.float32)
            # Non-MB win_tail=True (L0/L1, ratio==0): splitk (bk64), multi (t_n>=49), bk128, db_bk128
            for fn_wt0 in (DL.attn_nax_v3_splitk_kernel, DL.attn_nax_v3_bk128_kernel, DL.attn_nax_v3_db_bk128_kernel):
                outs.append(fn_wt0(win_tail=True)(
                    inputs=[q_ov, w_ov, wpk_ov, p_ov, wi_ov, ci_ov, mq_ov0, _const((c.head_dim ** -0.5,)), cs_ov, cs_ov],
                    template=[("H", c.n_heads), ("WIS", 1), ("ROPE_Q", 1)],
                    grid=(128, 4, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(4 * c.n_heads * c.head_dim,), (4 * c.n_heads,), (4 * c.n_heads,)],
                    output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                )[0])
            outs.append(DL.attn_nax_v3_multi_kernel(win_tail=True)(
                inputs=[q_ov, w_ov, wpk_ov, p_ov, wi_ov, ci_ov, mq_ov0, _const((c.head_dim ** -0.5,)), cs_ov, cs_ov],
                template=[("H", c.n_heads), ("SPLIT_KEYS", 128), ("WIS", 1), ("ROPE_Q", 1)],
                grid=(128, 4, 1), threadgroup=(128, 1, 1),
                output_shapes=[(4 * c.n_heads * c.head_dim,), (4 * c.n_heads,), (4 * c.n_heads,)],
                output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
            )[0])
            for nb_ov in (2, 4, 8, 16):
                for fn_ov in (DL.attn_nax_v3_bk128_mb_kernel, DL.attn_nax_v3_db_bk128_mb_kernel):
                    for wt_ov in (False, True):
                        w_in = [w_ov, wpk_ov] if wt_ov else [w_ov]
                        outs.append(fn_ov(nb_ov, tail=True, win_tail=wt_ov)(
                            inputs=[q_ov, *w_in, *([p_ov] * nb_ov), p_ov, wi_ov, ci_ov, mq_ov, tm_ov, _const((c.head_dim ** -0.5,)), cs_ov, cs_ov],
                            template=[("H", c.n_heads), ("WIS", 1), ("ROPE_Q", 1)],
                            grid=(256, 4, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(4 * c.n_heads * 2 * c.head_dim,), (4 * c.n_heads * 2,), (4 * c.n_heads * 2,)],
                            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                        )[0])
            for nb_ov in (2, 4):
                for wt_ov in (False, True):
                    w_in = [w_ov, wpk_ov] if wt_ov else [w_ov]
                    outs.append(DL.attn_nax_v3_splitk_mb_kernel(nb_ov, tail=True, win_tail=wt_ov)(
                        inputs=[q_ov, *w_in, *([p_ov] * nb_ov), p_ov, wi_ov, ci_ov, mq_ov, tm_ov, _const((c.head_dim ** -0.5,)), cs_ov, cs_ov],
                        template=[("H", c.n_heads), ("WIS", 1), ("ROPE_Q", 1)],
                        grid=(256, 4, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(4 * c.n_heads * 2 * c.head_dim,), (4 * c.n_heads * 2,), (4 * c.n_heads * 2,)],
                        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
                    )[0])
            # Wave 42B: prewarm batch_tree_win_commit_split_4l
            w_old_cm = mx.zeros((2, w_sz_pw, wrow_cm), mx.uint8)
            w_pk_cm = mx.zeros((4, wrow_cm), mx.uint8)
            wi_cm2 = mx.zeros((2, w_sz_pw), mx.int32)
            mt_cm2 = mx.array([2 * w_sz_pw, wrow_cm // 16, w_sz_pw, 0, 0, 0, 0, 0], mx.int32)
            outs.append(DL.batch_tree_win_commit_split_4l_kernel()(
                inputs=[*([w_old_cm] * 4), *([w_pk_cm] * 4), wi_cm2, mt_cm2],
                grid=(2 * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(2, w_sz_pw, wrow_cm)] * 4,
                output_dtypes=[mx.uint8] * 4,
            )[0])
            # Wave 42C: prewarm fused 3L DSpark append + ring_upd_3l + dspark_attn_mid
            eps_ds_pw, _ = _scalars(c)
            nw512_pw = mx.ones((512,), mx.bfloat16)
            outs.append(DL.dspark_append_nraq_3l_kernel()(
                inputs=[mx.zeros((4, 3, 512), mx.bfloat16), nw512_pw, nw512_pw, nw512_pw, cs_ov, cs_ov, eps_ds_pw],
                grid=(4 * 128, 3, 1), threadgroup=(128, 1, 1),
                output_shapes=[(3, 4, 512)], output_dtypes=[mx.bfloat16],
            )[0])
            r_ds_pw = mx.zeros((2, w_sz_pw, 512), mx.bfloat16)
            outs.append(DL.dspark_ring_upd_3l_kernel()(
                inputs=[r_ds_pw, r_ds_pw, r_ds_pw, mx.zeros((3, 4, 512), mx.bfloat16), mx.zeros((8,), mx.int32)],
                grid=(2 * w_sz_pw * 64, 3, 1), threadgroup=(64, 1, 1),
                output_shapes=[(2, w_sz_pw, 512)] * 3, output_dtypes=[mx.bfloat16] * 3,
            )[0])
            outs.append(DL.dspark_attn_mid_kernel()(
                inputs=[mx.zeros((4, c.q_lora_rank), mx.bfloat16), mx.zeros((4, 512), mx.bfloat16),
                        mx.ones((c.q_lora_rank,), mx.bfloat16), nw512_pw, cs_ov, cs_ov, eps_ds_pw],
                template=[("QR", int(c.q_lora_rank))],
                grid=(128, 4, 1), threadgroup=(128, 1, 1),
                output_shapes=[(4, int(c.q_lora_rank)), (4, 512)], output_dtypes=[mx.bfloat16, mx.bfloat16],
            )[0])
            iq_ov = mx.zeros((1, 4, c.index_n_heads, c.index_head_dim), mx.bfloat16)
            ik_ov = mx.zeros((1, 4, c.index_head_dim // 2 + c.index_head_dim // 32), mx.uint8)
            iw_ov = mx.zeros((1, 4, c.index_n_heads), mx.float32)
            ic_const = mx.zeros((1,), mx.int32)
            ic_dev = mx.zeros((1, 4, 8), mx.int32)
            im_ov = mx.array([c.index_n_heads, 0, 8, 0, 2, 0, 0, 0], mx.int32)
            ir_ov = mx.array([[4, 4, 8, i % 2, 2, 0] for i in range(4)], mx.int32)
            ig_ov = mx.array([[0, 2, 4, 4, 0, 2, 0], [2, 2, 4, 4, 1, 2, 0]], mx.int32)
            ip_ov = mx.array([8, 8, 8, 8, 0, 0, 0, 0], mx.int32)
            for nb_ov in (2, 4, 8, 16):
                for cand_ov, ic_arg in ((False, ic_const), (True, ic_dev)):
                    outs.append(DK._nax_decode_kernel(nb_ov, tail=True)(
                        inputs=[iq_ov, *([ik_ov] * nb_ov), ik_ov, iw_ov, ic_arg, im_ov[:6], ir_ov],
                        template=[("CANDIDATES", cand_ov), ("HEADS", c.index_n_heads), ("RATIO", 2), ("TILES_PER_SG", 1)],
                        grid=(128, 4, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(1, 4, 8)], output_dtypes=[mx.float32],
                    )[0])
                for tps_ov in (1, 2):
                    outs.append(DK._nax_decode_shared_kernel(nb_ov, tail=True)(
                        inputs=[iq_ov, *([ik_ov] * nb_ov), ik_ov, iw_ov, im_ov, ig_ov, ip_ov],
                        template=[("HEADS", c.index_n_heads), ("RATIO", 2), ("TILES_PER_SG", tps_ov)],
                        grid=(128, 2, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(1, 4, 8)], output_dtypes=[mx.float32],
                    )[0])

        mx.eval(*outs)
        _log.info("Pre-warmed M5 Ultra Metal 4 kernels in %.2fs", _time.perf_counter() - t0)
    except Exception as exc:
        _log.warning("M5 Ultra kernel prewarm skipped: %s", exc)
