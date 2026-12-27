# SPDX-License-Identifier: MIT
"""MLX reference port of DeepSeek V4.1 CSA2 and single-pass mHC.

The official inference code is the numerical specification. Unlike its global
shared_attn and module buffers, all persistent state belongs to request caches.
Batch rows are evaluated independently so late admission cannot share history.
"""

import math
import os
import threading
from contextlib import contextmanager, nullcontext
from functools import cache, lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.models.switch_layers import SwitchLinear

from omlx.custom_kernels.attention import fast as attention_fast
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.utils.hardware import get_max_working_set_bytes

from ..deepseek_v4.switch_layers import _block_config, _build_mxfp4_blocks
from . import decode_fused, growth
from .a8 import dense_a8_pair, routed_experts_a8, shared_expert_a8
from .activation import (
    quantize_paired_swiglu_activation,
    quantize_swiglu_activation,
    rope_activation,
)
from .cache import DeepseekV41Cache
from .engram import Engram, GpuNgramHash, NgramHash, build_compressed_token_map
from .head import SplitZip12Embed, SplitZip12Head, project_logits
from .hyper_connection import (
    PROJECTION_WIDTH_MULTIPLE,
    fused_gate_fp32,
    fused_hc_post,
    fused_hc_pre_norm,
    fused_hc_projection,
    gpu_counting_sort_routes,
    mhc_layer_sublayer_flags,
    mhc_w0p3v2_fused_step,
    sinkhorn,
    w0p3v2_supported,
)
from .kernels import (
    index_select,
    packed_index_scores,
    packed_index_topk,
    packed_sparse_attention,
)
from .mtp import DSparkMixin
from .packed_attention import nax_packed_sparse_attention
from .quantization import QuantizedProjection, pack_activation, quantize_activation
from .routing import combine_sorted_experts


@mx.compile
def norm(x, weight, eps):
    f = x.astype(mx.float32)
    return (f * mx.rsqrt(mx.mean(f * f, -1, keepdims=True) + eps) * weight).astype(
        x.dtype
    )


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return norm(x, self.weight, self.eps)


def _rope_freqs(d, base, original_seq_len, factor, beta_fast, beta_slow):
    """DeepSeek-V4.1-Flash-1017 inference/model.py precompute_freqs_cis frequencies, fp32.

    Every elementwise step is the reference's own fp32 operation in the reference's order
    (exponent i/d, reciprocal, YaRN ramp and blend). The one transcendental, base**e, is
    taken correctly rounded. The reference evaluates it with CUDA powf, which is not
    correctly rounded, so its accuracy is unspecified; Metal's pow (upstream oMLX computed
    the table on the GPU) is within 1 ulp on these exponents, i.e. at most 0.0015 rad of
    angle at position 200k. The exact value is the closest to the reference formula and the
    same on every platform; the table is built once per parameter set on the host.
    """
    return _rope_freqs_cached(int(d), float(base), int(original_seq_len), float(factor), float(beta_fast), float(beta_slow))


@cache
def _rope_freqs_cached(d, base, original_seq_len, factor, beta_fast, beta_slow):
    exps = (np.arange(0, d, 2, dtype=np.float32) / np.float32(d)).astype(np.float32)
    try:
        import mpmath

        mpmath.mp.prec = 128
        powers = np.array(
            [float(mpmath.power(mpmath.mpf(base), mpmath.mpf(float(e)))) for e in exps],
            np.float64,
        )
    except ImportError:  # float64 pow: < 1 ulp(double), so fp32 rounding is correct
        powers = np.power(np.float64(base), exps.astype(np.float64))
    freqs = (np.float32(1.0) / powers.astype(np.float32)).astype(np.float32)
    if original_seq_len > 0:
        def corrected(rotations):
            return d * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected(beta_fast)), 0)
        high = min(math.ceil(corrected(beta_slow)), d - 1)
        ramp = np.clip(
            ((np.arange(d // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 1e-3))).astype(np.float32),
            0, 1,
        ).astype(np.float32)
        smooth = (np.float32(1) - ramp).astype(np.float32)
        freqs = (
            ((freqs / np.float32(factor)).astype(np.float32) * (np.float32(1) - smooth)).astype(np.float32)
            + (freqs * smooth).astype(np.float32)
        ).astype(np.float32)
    return freqs


def _rope_positions(positions):
    """The _rope_table key of positions: (start, stop, step) of an arithmetic run with a
    nonzero step, else ("at", *positions) (e.g. batched decode rows, which may repeat)."""
    if isinstance(positions, range) and positions.step:
        return positions.start, positions.stop, positions.step
    values = np.asarray(positions, np.int64).reshape(-1)  # host sync unless a list or range
    step = int(values[1] - values[0]) if len(values) > 1 else 0
    if step and np.all(np.diff(values) == step):
        return int(values[0]), int(values[-1]) + step, step
    return ("at", *(int(v) for v in values))


@lru_cache(maxsize=32)   # a decode step or verify block needs one range per RoPE variant
def _rope_table(params, key):
    """cos/sin of the reference's fp32 angles fl32(pos * freq) (torch.outer output is fp32),
    evaluated in float64 and rounded once to fp32: correctly rounded except when the exact
    value lies within ~2^-29 relative of an fp32 midpoint. Computed once per position range
    and shared by every layer of the step."""
    freqs = _rope_freqs(*params)
    pos = np.array(key[1:]) if key[0] == "at" else np.arange(*key)
    angles = (pos.astype(np.float32)[:, None] * freqs[None, :]).astype(np.float32).astype(np.float64)
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


@mx.compile
def _rope_apply(x, cos, sin, inverse):
    d = cos.shape[-1] * 2
    shape = (1, cos.shape[0], *([1] * (x.ndim - 3)), d // 2)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    if inverse:
        sin = -sin  # freqs_cis.conj()
    tail = x[..., -d:].astype(mx.float32).reshape(*x.shape[:-1], d // 2, 2)
    a, b = tail[..., 0], tail[..., 1]
    # Complex product in fp32 (fusion/FMA of a*c - b*s is unspecified in the reference).
    rotated = mx.stack([a * cos - b * sin, a * sin + b * cos], -1)
    return mx.concatenate([x[..., :-d], rotated.reshape(*x.shape[:-1], d).astype(x.dtype)], -1)


def rope(x, positions, config, compressed, inverse=False, quantize=False, heads_major=False):
    """RoPE of x [B, L, ..., D] at positions; quantize: act_quant of the result; heads_major:
    x is [B, H, L, D] and the result [B, L, H, D]."""
    params = (
        config.rope_head_dim,
        config.compress_rope_theta if compressed else config.rope_theta,
        config.original_seq_len if compressed else 0,
        config.rope_factor,
        config.beta_fast,
        config.beta_slow,
    )
    cos, sin = _rope_table(params, _rope_positions(positions))
    if (
        mx.default_device() == mx.gpu
        and x.size
        and x.ndim >= 3
        and (x.ndim == 4 or not heads_major)
        and x.shape[-1] % 32 == 0
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and cos.shape[0] == x.shape[2 if heads_major else 1]
    ):
        return rope_activation(x, cos, sin, inverse, quantize, heads_major)
    if heads_major:
        x = x.transpose(0, 2, 1, 3)
    out = _rope_apply(x, cos, sin, inverse)
    return quantize_activation(out) if quantize else out


def candidate_block_ids(scores, lengths, count, block):
    width = scores.shape[-1]
    if not width:
        return mx.zeros((*scores.shape[:-1], 0), dtype=mx.int32)
    padded = mx.pad(
        scores,
        [(0, 0)] * (scores.ndim - 1) + [(0, -width % block)],
        constant_values=-float("inf"),
    )
    grouped = padded.reshape(*scores.shape[:-1], -1, block).max(-1)
    n = grouped.shape[-1]
    grouped = mx.where(
        (lengths > 0) & (mx.arange(n) == (lengths - 1) // block), float("inf"), grouped
    )
    chosen = mx.argsort(-grouped, axis=-1)[..., : min(count, n)]
    chosen = mx.sort(chosen, axis=-1).astype(mx.int32)
    valid = mx.take_along_axis(grouped, chosen, -1) > -float("inf")
    return mx.where(valid, chosen, -1)


def sparse_attention(q, selected, indices, sink, scale):
    scores = (
        mx.einsum("bshd,bskd->bshk", q.astype(mx.float32), selected.astype(mx.float32))
        * scale
    )
    scores = mx.where(indices[:, :, None, :] >= 0, scores, -float("inf"))
    sinks = mx.broadcast_to(sink[None, None, :, None], (*scores.shape[:-1], 1))
    weights = mx.softmax(mx.concatenate([scores, sinks], -1), axis=-1)[..., :-1]
    return mx.einsum("bshk,bskd->bshd", weights, selected.astype(mx.float32)).astype(
        q.dtype
    )


class Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
        self.norm = RMSNorm(c.head_dim, c.norm_eps)
        self.ratio = ratio
        if ratio > 1:
            self.wgate = nn.Linear(c.dim, c.head_dim, bias=False)

    def __call__(self, x, cache, start, *, skip_kv_update: bool = False):
        if skip_kv_update:
            return None
        r = self.ratio
        if r == 1:
            return self.norm(self.wkv(x))
        kv, gate = self.wkv(x.astype(mx.float32)), self.wgate(x.astype(mx.float32))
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
        return self.norm(pooled.astype(x.dtype))


class Indexer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.wq_b = nn.Linear(
            c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False
        )
        self.weights_proj = nn.Linear(c.dim, c.index_n_heads, bias=False)
        if layer in c.kv_source_layers:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = RMSNorm(c.index_head_dim, c.norm_eps)
        self._config, self._layer = c, layer

    def update_keys(self, latent, cache, shared, start, end, ratio, dtype, latent_start=None):
        """A kv-source layer's index keys of the rows start..end (cache[3], shared["index_k"]);
        latent: their compressed rows (None when none completes)."""
        c = self._config
        if self._layer not in c.kv_source_layers:
            return
        # CED keeps the query path on the tail while the key path still
        # spans the full chunk; latent_start marks that wider key origin.
        kv_start = start if latent_start is None else int(latent_start)
        kv_end = (
            end
            if latent_start is None
            else kv_start + (0 if latent is None else latent.shape[1])
        )
        previous = cache[3]
        previous = (
            previous[:, : kv_start // ratio]
            if previous is not None
            else pack_activation(mx.zeros((1, 0, c.index_head_dim), dtype), bits=4)
        )
        if latent is not None:
            pos = range(kv_start // ratio * ratio, kv_end // ratio * ratio, ratio)
            key = pack_activation(
                rope(self.k_norm(self.wk(latent)), pos, c, True), bits=4
            )
            previous = growth.append(cache, 3, previous, key, kv_start // ratio)
        shared["index_k"] = cache[3] = previous

    def candidate_rows(self, blocks):
        """The candidate key ids [1, L, n * block] of candidate blocks [1, L, n] (-1 stays -1)."""
        c = self._config
        candidates = blocks[..., None] * c.candidate_block_size + mx.arange(
            c.candidate_block_size
        )
        return mx.where(blocks[..., None] >= 0, candidates, -1).reshape(
            1, blocks.shape[1], blocks.shape[-1] * c.candidate_block_size
        )

    def select(self, q, weights, shared, start, ratio):
        """The selected compressed indices of the query rows q / weights from start."""
        c, layer = self._config, self._layer
        key = shared["index_k"]
        if not 0 <= c.candidate_source_layer < layer:
            idx, blocks = packed_index_topk(
                q,
                key,
                weights,
                start,
                ratio,
                c.index_topk,
                block_count=(
                    c.candidate_topk_blocks if layer == c.candidate_source_layer else 0
                ),
                block_size=c.candidate_block_size,
            )
            if layer == c.candidate_source_layer:
                shared["candidates"] = blocks
            return idx
        candidates = self.candidate_rows(shared["candidates"])
        scores = packed_index_scores(q, key, weights, start, ratio, candidates)
        count = min(c.index_topk, scores.shape[-1])
        if q.shape[1] <= 8:
            return index_select(scores, count, candidates)
        order = mx.argsort(-scores, axis=-1)[..., :count].astype(mx.int32)
        valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
        idx = mx.take_along_axis(candidates, order, -1)
        # Keep chronological order; invalid slots are masked by attention.
        return mx.sort(mx.where(valid, idx, -1), axis=-1)

    def __call__(
        self,
        x,
        qr,
        latent,
        cache,
        shared,
        start,
        ratio,
        latent_start=None,
        *,
        skip_key_update: bool = False,
    ):
        c = self._config
        end = start + x.shape[1]
        if skip_key_update:
            if self._layer in c.kv_source_layers:
                shared["index_k"] = cache[3]
        else:
            self.update_keys(latent, cache, shared, start, end, ratio, x.dtype, latent_start)
        q = self.wq_b(qr).reshape(1, x.shape[1], c.index_n_heads, c.index_head_dim)
        q = quantize_activation(rope(q, range(start, end), c, True), bits=4)
        # Reference: weights_proj(x) * scale is a tensor of the activation dtype (bf16).
        weights = (
            self.weights_proj(x)
            * mx.array(c.index_head_dim**-0.5 * c.index_n_heads**-0.5, mx.float32)
        ).astype(x.dtype).astype(mx.float32)
        return self.select(q, weights, shared, start, ratio)


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self._config, self._layer = c, layer
        self.attn_sink = mx.zeros((c.n_heads,), mx.float32)
        self.wq_a = nn.Linear(c.dim, c.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(c.q_lora_rank, c.norm_eps)
        self.wq_b = nn.Linear(c.q_lora_rank, c.n_heads * c.head_dim, bias=False)
        self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
        self.kv_norm = RMSNorm(c.head_dim, c.norm_eps)
        self.wo_a = nn.Linear(
            c.n_heads * c.head_dim // c.o_groups, c.o_groups * c.o_lora_rank, bias=False
        )
        self.wo_b = nn.Linear(c.o_groups * c.o_lora_rank, c.dim, bias=False)
        if layer in c.kv_source_layers:
            self.compressor = Compressor(c, c.compress_ratios[layer])
        if layer in c.index_source_layers:
            self.indexer = Indexer(c, layer)

    def _input_projections(self, x, x_quantized=None):
        if x_quantized is not None and all(
            isinstance(p, QuantizedProjection) and p.quantize_input
            for p in (self.wq_a, self.wkv)
        ):
            return (
                self.wq_a.project_quantized(x_quantized),
                self.wkv.project_quantized(x_quantized),
            )
        pair = dense_a8_pair(self.wq_a, self.wkv, x)
        if pair is not None:
            return pair
        if all(
            isinstance(p, QuantizedProjection) and p.quantize_input
            for p in (self.wq_a, self.wkv)
        ):
            quantized = quantize_activation(x)
            return (
                self.wq_a.project_quantized(quantized),
                self.wkv.project_quantized(quantized),
            )
        return self.wq_a(x), self.wkv(x)

    def __call__(
        self,
        x,
        cache,
        shared,
        start,
        ced_kv=None,
        ced_kv_start=None,
        *,
        x_quantized=None,
        skip_kv_update: bool = False,
        skip_global_kv_update: bool = False,
        prior_window_limit: int | None = None,
    ):
        c, layer = self._config, self._layer
        ratio = c.compress_ratios[layer]
        length = int((x if x is not None else x_quantized).shape[1])
        positions = mx.arange(start, start + length)
        rope_positions = range(start, start + length)
        query, kv_input = self._input_projections(x, x_quantized=x_quantized)
        qr = self.q_norm(query)
        q = rope(
            self.wq_b(qr).reshape(1, length, c.n_heads, c.head_dim),
            rope_positions,
            c,
            bool(ratio),
        )
        new = pack_activation(rope(self.kv_norm(kv_input), rope_positions, c, bool(ratio)))
        old = cache[1]
        # CED clears the stale window whenever bounded replay skips tokens.
        max_prior = (
            c.window_size
            if prior_window_limit is None
            else max(0, min(c.window_size, int(prior_window_limit)))
        )
        old_len = min(start, max_prior, 0 if old is None else int(old.shape[1]))
        if old_len:
            old_slice = old[:, :old_len] if prior_window_limit is None else old[:, -old_len:]
            kv = mx.concatenate([old_slice, new], 1)
        else:
            kv = new
        verify_state = getattr(cache, "_mtp_verify_state", None)
        if verify_state is not None:
            verify_state["window"] = kv
        if not skip_kv_update:
            cache[1] = kv[:, -c.window_size :]
        # List only the causal local window, including the current token.
        if start == 0:
            local = mx.maximum(positions[:, None] - c.window_size + 1, 0)
            local = local + mx.arange(min(length, c.window_size))
        else:
            local = positions[:, None] - c.window_size + 1 + mx.arange(c.window_size)
        valid = (local >= max(0, start - old_len)) & (local <= positions[:, None])
        idx = mx.where(valid, local - (start - old_len), -1)[None]
        pooled = mx.zeros((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
        ci = mx.zeros((1, length, 0), mx.int32)
        if ratio:
            latent = None
            if layer in c.kv_source_layers:
                if skip_kv_update or skip_global_kv_update:
                    shared["kv"] = cache[2]
                else:
                    # CED: global KV projects the full encoder-final hidden state
                    # (ced_kv) even though queries only attend from the tail.
                    kv_x = x if ced_kv is None else ced_kv
                    kv_start = start if ced_kv_start is None else int(ced_kv_start)
                    latent = self.compressor(kv_x, cache, kv_start)
                    if cache[2] is None:
                        cache[2] = pack_activation(
                            mx.zeros((1, 0, c.head_dim), x.dtype),
                            bits=4,
                            group_size=16,
                            e4m3_scale=True,
                        )
                    shared["kv"] = cache[2][:, : kv_start // ratio]
            if layer in c.index_source_layers:
                shared["idx"] = self.indexer(
                    x,
                    qr,
                    latent,
                    cache,
                    shared,
                    start,
                    ratio,
                    latent_start=ced_kv_start,
                    skip_key_update=skip_kv_update,
                )
                if getattr(self, "_dfly_capture_top", False):
                    cache._dfly_anchor_top = shared["idx"][0, -1]
                    cache._dfly_top_idx = None
            if latent is not None:
                compressed = rope(
                    latent,
                    range(kv_start // ratio * ratio, (kv_start + kv_x.shape[1]) // ratio * ratio, ratio),
                    c,
                    True,
                )
                compressed = pack_activation(
                    compressed, bits=4, group_size=16, e4m3_scale=True
                )
                shared["kv"] = cache[2] = growth.append(
                    cache, 2, shared["kv"], compressed, kv_start // ratio
                )
            ci, pooled = shared["idx"], shared["kv"]
        rope_cos = None
        rope_sin = None
        if c.head_dim == 512 and c.rope_head_dim == 64:
            rope_params = (
                c.rope_head_dim,
                c.compress_rope_theta if bool(ratio) else c.rope_theta,
                c.original_seq_len if bool(ratio) else 0,
                c.rope_factor,
                c.beta_fast,
                c.beta_slow,
            )
            rope_cos, rope_sin = _rope_table(rope_params, _rope_positions(rope_positions))
        out = nax_packed_sparse_attention(
            q,
            kv,
            pooled,
            ci,
            self.attn_sink,
            c.head_dim**-0.5,
            start,
            ratio,
            c.window_size,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            o_groups=c.o_groups,
        )
        if out is not None:
            # Pillar 6 W0-P2v3 0-ULP compact fused epilogue (emit_epilogue_qtr) already
            # applied inverse-RoPE (448..511), o_groups=8, and group-32 MXFP8 act_quant
            # directly into [1, length, o_groups, H*512//o_groups].
            grouped = out
        elif (
            length > 8
            and c.n_heads == 64
            and c.head_dim == 512
            and q.dtype == mx.bfloat16
            and attention_fast.has_symbol("packed_sparse_attention")
        ):
            out = attention_fast.packed_sparse_attention(
                q.transpose(0, 2, 1, 3),
                kv[:, None],
                pooled,
                ci[:, None].astype(mx.uint32),
                self.attn_sink,
                c.head_dim**-0.5,
                start,
                max(ratio, 1),
                c.window_size,
            )
            grouped = rope(
                out, rope_positions, c, bool(ratio), inverse=True, quantize=True, heads_major=True
            ).reshape(1, length, c.o_groups, -1)
        else:
            out = packed_sparse_attention(
                q, kv, pooled, idx, ci, self.attn_sink, c.head_dim**-0.5
            )
            grouped = rope(
                out, rope_positions, c, bool(ratio), inverse=True, quantize=True, heads_major=False
            ).reshape(1, length, c.o_groups, -1)
        if isinstance(self.wo_a, QuantizedProjection):
            if self.wo_a.mode == "mxfp8":
                rows = c.o_groups * c.o_lora_rank
                k_grp = c.n_heads * c.head_dim // c.o_groups
                ws_1d = self.wo_a.ephemeral_1d_scales()
                wq_g = self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
                ws_g = ws_1d.reshape(c.o_groups, c.o_lora_rank, -1)
                x_g = grouped.reshape(length, c.o_groups, k_grp).swapaxes(0, 1)
                y = (
                    mx.quantized_matmul(
                        x_g,
                        wq_g,
                        ws_g,
                        None,
                        transpose=True,
                        group_size=32,
                        bits=8,
                        mode="mxfp8",
                    )
                    .swapaxes(0, 1)
                    .reshape(1, length, rows)
                )
                return self.wo_b(y)
            weight = mx.dequantize(
                self.wo_a.weight,
                self.wo_a.ephemeral_1d_scales(),
                self.wo_a.get("biases"),
                group_size=self.wo_a.group_size,
                bits=self.wo_a.bits,
                mode=self.wo_a.mode,
                dtype=grouped.dtype,
            ).reshape(c.o_groups, c.o_lora_rank, -1)
        else:
            weight = self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        return self.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))


class Expert(nn.Module):
    def __init__(self, c, switched=False):
        super().__init__()

        def linear(a, b):
            return (
                SwitchLinear(a, b, c.n_routed_experts, bias=False)
                if switched
                else nn.Linear(a, b, bias=False)
            )

        self.w1, self.w3 = (
            linear(c.dim, c.moe_inter_dim),
            linear(c.dim, c.moe_inter_dim),
        )
        self.w2 = linear(c.moe_inter_dim, c.dim)
        self._limit = c.swiglu_limit

    @property
    def quantizes_input(self):
        return all(
            isinstance(p, QuantizedProjection) and p.quantize_input
            for p in (self.w1, self.w3)
        )

    def __call__(
        self,
        x,
        indices=None,
        weights=None,
        sorted_indices=False,
        *,
        input_quantized=False,
    ):
        if input_quantized and not self.quantizes_input:
            raise ValueError(
                "Prequantized input requires matching quantized projections"
            )
        tiled_w13 = getattr(self, "_omlx_tiled_w13", None)
        tiled_w2 = getattr(self, "_omlx_tiled_w2", None)
        if tiled_w13 is not None and tiled_w2 is not None and indices is not None:
            from .moe_expert_tiled import (
                build_tile_table_sorted,
                gather_qmm_fused_w13_tiled_nax,
                gather_qmm_w2_tiled_nax,
            )
            w13_pk, b13, n_inter, n_dim, ne = tiled_w13
            w2_pk, _, _, _, _ = tiled_w2
            inp = (
                x
                if (input_quantized or not self.quantizes_input)
                else quantize_activation(x)
            )
            inp_bf = inp if inp.dtype == mx.bfloat16 else inp.astype(mx.bfloat16)
            if sorted_indices:
                m_tot = int(indices.size)
                x_2d = inp_bf.reshape(m_tot, n_dim)
                w_s = (
                    mx.ones((m_tot,), mx.float32)
                    if weights is None
                    else weights.reshape(m_tot).astype(mx.float32)
                )
                tt = build_tile_table_sorted(indices.reshape(m_tot), ne, bm=16)
                h_r = gather_qmm_fused_w13_tiled_nax(
                    x_2d,
                    w13_pk,
                    w_s,
                    mx.zeros((8,), mx.int32),
                    tt,
                    n_out=n_inter,
                    k_in=n_dim,
                    bits=b13,
                    swiglu_limit=self._limit,
                    direct_x=True,
                )
                out = gather_qmm_w2_tiled_nax(
                    h_r, w2_pk, tt, n_out=n_dim, k_in=n_inter, ks=2
                )
                return out if x.dtype == mx.bfloat16 else out.astype(x.dtype)
            flat_idx = indices.reshape(-1)
            m_tot = int(flat_idx.size)
            n_tok = inp_bf.size // n_dim
            topk_i = m_tot // n_tok
            order = mx.argsort(flat_idx)
            inv = mx.argsort(order)
            idx_s = flat_idx[order]
            tok_s = (order // topk_i).astype(mx.int32)
            w_s = (
                mx.ones((m_tot,), mx.float32)
                if weights is None
                else weights.reshape(m_tot)[order].astype(mx.float32)
            )
            tt = build_tile_table_sorted(idx_s, ne, bm=16)
            h_r = gather_qmm_fused_w13_tiled_nax(
                inp_bf.reshape(n_tok, n_dim),
                w13_pk,
                w_s,
                tok_s,
                tt,
                n_out=n_inter,
                k_in=n_dim,
                bits=b13,
                swiglu_limit=self._limit,
                direct_x=False,
            )
            out_s = gather_qmm_w2_tiled_nax(
                h_r, w2_pk, tt, n_out=n_dim, k_in=n_inter, ks=2
            )
            out = out_s[inv].reshape(*indices.shape, 1, n_dim)
            return out if x.dtype == mx.bfloat16 else out.astype(x.dtype)
        projections = (self.w1, self.w3, self.w2)
        if (
            indices is not None
            and weights is not None
            and not sorted_indices
            and x.dtype == mx.bfloat16
            and mx.default_device() != mx.cpu
            and all(
                isinstance(p, QuantizedProjection)
                and (
                    (p.mode in ("mxfp4", "mxfp8") and p.group_size == 32)
                    or (
                        p.mode == "affine"
                        and p.bits in (2, 3, 4, 6, 8)
                        and p.get("biases") is not None
                    )
                )
                and p.quantize_input
                for p in projections
            )
            and 1 <= x.size // self.w1.input_dims <= 8
            and x.size // self.w1.input_dims == indices.size // indices.shape[-1]
            and indices.size > 0
            and weights.size == indices.size
            and quant_fast.has_symbol("grouped_expert")
        ):
            # Short DSpark verification blocks share the decode execution
            # pipeline, retaining a distinct quantized input for each token.
            inp = (x if input_quantized else quantize_activation(x)).reshape(
                -1, 1, self.w1.input_dims
            )
            ids = indices.reshape(-1).astype(mx.uint32)
            lhs = mx.arange(ids.size, dtype=mx.uint32) // indices.shape[-1]

            def gather(value, projection, left):
                return mx.gather_qmm(
                    value,
                    projection.weight,
                    projection.scales,
                    projection.get("biases"),
                    lhs_indices=left,
                    rhs_indices=ids,
                    transpose=True,
                    group_size=projection.group_size,
                    bits=projection.bits,
                    mode=projection.mode,
                )

            # Keep these nodes unevaluated for one native execution pipeline.
            gate = gather(inp, self.w1, lhs)
            up = gather(inp, self.w3, lhs)
            y = quantize_swiglu_activation(
                gate, up, weights.reshape(-1), x.dtype, self._limit
            )
            down = gather(y, self.w2, mx.arange(ids.size, dtype=mx.uint32))
            return quant_fast.grouped_expert(gate, up, y, down).reshape(
                *indices.shape, 1, x.shape[-1]
            )
        block_plan = None
        block_kind = None
        if sorted_indices:
            kinds = [
                (
                    p._native_block_kind(x, True)
                    if isinstance(p, QuantizedProjection)
                    else None
                )
                for p in projections
            ]
            if kinds[0] is not None and all(kind == kinds[0] for kind in kinds):
                block_kind = kinds[0]
                bm, variant = _block_config(indices.size, block_kind)
                meta, count = _build_mxfp4_blocks(
                    indices, getattr(self, "num_experts", self.w1.num_experts), bm
                )
                block_plan = (meta, count, variant)

        def project(module, value):
            if indices is None:
                return module(value)
            if isinstance(module, QuantizedProjection):
                return module(value, indices, sorted_indices, block_plan)
            return module(value, indices, sorted_indices=sorted_indices)

        dtype = x.dtype
        pair = None
        if (
            block_plan is not None
            and block_kind == "mxfp4"
            and self.w1.quantize_input == self.w3.quantize_input
            and self.w1.output_dims == self.w3.output_dims
            and quant_fast.has_symbol("mxfp4_gather_qmm_pair_concat_blocks")
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            pair = quant_fast.mxfp4_gather_qmm_pair_concat_blocks(
                inp,
                self.w1.weight,
                self.w1.scales,
                self.w3.weight,
                self.w3.scales,
                *block_plan,
            )
            gate = pair[..., : self.w1.output_dims]
            up = pair[..., self.w1.output_dims :]
        elif (
            block_kind == "affine"
            and self.w1.bits == self.w3.bits
            and self.w1.group_size == self.w3.group_size
            and self.w1.quantize_input == self.w3.quantize_input
            and self.w1.output_dims == self.w3.output_dims
            and quant_fast.has_symbol("affine_gather_qmm_pair_concat_blocks")
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            meta, count, variant = block_plan
            pair = quant_fast.affine_gather_qmm_pair_concat_blocks(
                inp,
                self.w1.weight,
                self.w1.scales,
                self.w1.biases,
                self.w3.weight,
                self.w3.scales,
                self.w3.biases,
                meta,
                count,
                self.w1.group_size,
                self.w1.bits,
                variant,
            )
            gate = pair[..., : self.w1.output_dims]
            up = pair[..., self.w1.output_dims :]
        elif (
            isinstance(self.w1, QuantizedProjection)
            and isinstance(self.w3, QuantizedProjection)
            and self.w1.quantize_input == self.w3.quantize_input
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            gate = self.w1.project_quantized(inp, indices, sorted_indices, block_plan)
            up = self.w3.project_quantized(inp, indices, sorted_indices, block_plan)
        else:
            gate = project(self.w1, x)
            up = project(self.w3, x)
        if (
            isinstance(self.w2, QuantizedProjection)
            and self.w2.quantize_input
            and gate.size
            and gate.shape == up.shape
            and gate.shape[-1] % 32 == 0
            and dtype in (mx.float32, mx.float16, mx.bfloat16)
            and mx.default_device() != mx.cpu
            and (weights is None or weights.size == gate.size // gate.shape[-1])
        ):
            y = (
                quantize_paired_swiglu_activation(pair, weights, dtype, self._limit)
                if pair is not None
                else quantize_swiglu_activation(gate, up, weights, dtype, self._limit)
            )
            return self.w2.project_quantized(y, indices, sorted_indices, block_plan)
        gate, up = gate.astype(mx.float32), up.astype(mx.float32)
        if self._limit:
            gate = mx.minimum(gate, self._limit)
            up = mx.clip(up, -self._limit, self._limit)
        y = nn.silu(gate) * up
        if weights is not None:
            y *= weights[..., None, None]
        return project(self.w2, y.astype(dtype))


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = mx.zeros((c.n_routed_experts, c.dim))
        self.bias = mx.zeros((c.n_routed_experts,))
        if c.vision_enabled:
            self.bias_vl = mx.zeros((c.n_routed_experts,))
        self._config = c

    def __call__(self, x, image_mask, *, is_prefill: bool = False, is_verify: bool = False):
        c = self._config
        emit_topk, norm_ref_topk, _ = c.resolve_moe_topk_routing(
            is_prefill=is_prefill,
            is_verify=is_verify,
        )
        return fused_gate_fp32(
            x,
            self.weight,
            self.bias,
            self.bias_vl if "bias_vl" in self else None,
            image_mask,
            gate_temp=c.gate_temp,
            score_func=c.score_func,
            topk=emit_topk,
            norm_topk_prob=c.norm_topk_prob,
            route_scale=c.route_scale,
            norm_ref_topk=(norm_ref_topk if norm_ref_topk > emit_topk else None),
        )


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate, self.experts, self.shared_experts = (
            Gate(c),
            Expert(c, True),
            Expert(c),
        )
        self._a8_min_tokens = c.a8_prefill_min_tokens if c.a8_prefill else None

    def __call__(
        self,
        x,
        image_mask,
        *,
        x_quantized=None,
        is_prefill: bool | None = None,
        is_verify: bool = False,
    ):
        eff_is_prefill = bool(x.shape[1] > 1) if is_prefill is None else bool(is_prefill)
        idx, weights = self.gate(
            x,
            image_mask,
            is_prefill=eff_is_prefill,
            is_verify=is_verify,
        )
        routed_quantized = self.experts.quantizes_input
        shared_quantized = self.shared_experts.quantizes_input
        # Quantization is row-local; reuse fused W0-P3v2 xq when available.
        if x_quantized is not None and (routed_quantized or shared_quantized):
            quantized = x_quantized
        else:
            quantized = (
                quantize_activation(x) if routed_quantized or shared_quantized else x
            )
        routed_input = quantized if routed_quantized else x
        if x.shape[1] >= 32 and idx.size >= 64:
            shape = idx.shape
            flat = idx.reshape(-1)
            order, inverse, _ = gpu_counting_sort_routes(
                flat, getattr(self.experts, "num_experts", self.experts.w1.num_experts)
            )
            a8 = self._a8_min_tokens is not None
            routed = (
                routed_experts_a8(
                    self.experts, x, flat, order, weights, self._a8_min_tokens
                )
                if a8
                else None
            )
            if routed is None:
                selected = routed_input.reshape(-1, x.shape[-1])[order // shape[-1]][
                    :, None, :
                ]
                routed = self.experts(
                    selected,
                    flat[order],
                    weights.reshape(-1)[order],
                    sorted_indices=True,
                    input_quantized=routed_quantized,
                )
            shared = shared_expert_a8(self.shared_experts, x) if a8 else None
            if shared is None:
                shared = self.shared_experts(
                    quantized if shared_quantized else x,
                    input_quantized=shared_quantized,
                )
            combined = combine_sorted_experts(routed, inverse, shared)
            if combined is not None:
                return combined
            routed = routed[inverse].reshape(*shape, x.shape[-1])
        else:
            routed = self.experts(
                routed_input[..., None, None, :],
                idx,
                weights,
                input_quantized=routed_quantized,
            ).squeeze(-2)
            shared = self.shared_experts(
                quantized if shared_quantized else x, input_quantized=shared_quantized
            )
        return (routed.astype(mx.float32).sum(-2) + shared.astype(mx.float32)).astype(
            x.dtype
        )


# Each cross-rank transfer finishes on the host before GPU work reads it. A
# GPU command buffer that waits for a slower rank fails after about 5 s, and
# this model's stages are uneven by design. It also fixes the order in which
# rows pair their transfers across ranks.


def _receive_stage(h, pre, source):
    """(h, pre) from the rank holding the preceding layers; h keeps its dtype."""
    payload = mx.distributed.recv_like(
        mx.zeros((*h.shape[:-1], h.shape[-1] + 1), mx.float32), source
    )
    mx.eval(payload)
    return payload[..., :-1].astype(h.dtype), payload[..., -1]


def _send_stage(h, pre, destination):
    """One transfer: pre must stay fp32, and bf16 h widens without loss."""
    payload = mx.concatenate([h.astype(mx.float32), pre[..., None]], axis=-1)
    mx.eval(mx.distributed.send(payload, destination))


def _gather_stage(x):
    """Rank 0's rows of ``x``: it holds the last layers."""
    gathered = mx.distributed.all_gather(x)
    mx.eval(gathered)
    return gathered[: x.shape[0]]


# The server pins the cache limit to total memory (#300). Wide prefill bounds
# the pool instead, so odd-size buffers do not pile up through a chunk.
_PREFILL_CACHE_CAP = 8 << 30
_PREFILL_CACHE_SHARE = 16


@cache
def _prefill_cache_limit():
    return min(_PREFILL_CACHE_CAP, get_max_working_set_bytes() // _PREFILL_CACHE_SHARE)


# The cache limit is process-global and each engine runs on its own thread, so
# scopes can exit out of order. Only the last scope to exit restores the limit.
_prefill_cache_scope_lock = threading.Lock()
_prefill_cache_scope_depth = 0
_prefill_cache_scope_saved = None


@contextmanager
def _prefill_cache_scope():
    """Bound the allocator pool for one wide-prefill layer loop."""
    global _prefill_cache_scope_depth, _prefill_cache_scope_saved
    with _prefill_cache_scope_lock:
        if _prefill_cache_scope_depth == 0:
            _prefill_cache_scope_saved = mx.set_cache_limit(_prefill_cache_limit())
        _prefill_cache_scope_depth += 1
    try:
        yield
    finally:
        with _prefill_cache_scope_lock:
            _prefill_cache_scope_depth -= 1
            if _prefill_cache_scope_depth == 0:
                mx.set_cache_limit(_prefill_cache_scope_saved)


@mx.compile
def _hc_mix_weights(mixes, scale, base, n, hc_eps, iters):
    pre = mx.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + hc_eps
    post = 2 * mx.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[..., 2 * n :] * scale[2] + base[2 * n :]).reshape(
        *mixes.shape[:-1], n, n
    )
    comb = mx.softmax(comb, -1) + hc_eps
    return pre, post, sinkhorn(comb, hc_eps, iters)


@mx.compile
def _hc_mixes(x, fn, scale, base, n, norm_eps, hc_eps, iters):
    flat = x.flatten(-2).astype(mx.float32)
    mixes = (flat @ fn.T) * mx.rsqrt(mx.mean(flat * flat, -1, keepdims=True) + norm_eps)
    return _hc_mix_weights(mixes, scale, base, n, hc_eps, iters)


def hc_mixes(x, fn, scale, base, c):
    # One row keeps the FP32 GEMV. Multi-row MLX matmuls run at TF32 on M5.
    if (
        x.ndim == 4
        and x.shape[1] >= 2
        and x.shape[-2] == c.hc_mult == 4
        and x.shape[-1] > 0
        and x.dtype == mx.bfloat16
        and fn.dtype == mx.float32
        and fn.shape == (24, 4 * x.shape[-1])
        and (4 * x.shape[-1]) % PROJECTION_WIDTH_MULTIPLE == 0
        and mx.default_device() == mx.gpu
    ):
        mixes = fused_hc_projection(x, fn, c.norm_eps)
        return _hc_mix_weights(
            mixes, scale, base, c.hc_mult, c.hc_eps, c.hc_sinkhorn_iters
        )
    return _hc_mixes(
        x, fn, scale, base, c.hc_mult, c.norm_eps, c.hc_eps, c.hc_sinkhorn_iters
    )


@mx.compile
def hc_pre(x, pre):
    return mx.sum(x.astype(mx.float32) * pre[..., None], axis=-2).astype(x.dtype)


def hc_pre_norm(x, pre, weight, eps):
    if (
        x.ndim == 4
        and x.size
        and x.shape[-2] == 4
        and x.shape[-1] <= 8192
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and pre.dtype == mx.float32
        and pre.shape == x.shape[:-1]
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
    ):
        return fused_hc_pre_norm(x, pre, weight, eps)
    return norm(hc_pre(x, pre), weight, eps)


@mx.compile
def _hc_post_reference(x, residual, post, comb):
    return (
        post[..., None] * x[..., None, :]
        + mx.einsum("bsij,bsid->bsjd", comb, residual.astype(mx.float32))
    ).astype(x.dtype)


def hc_post(x, residual, post, comb):
    if (
        x.ndim == 3
        and x.size
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and residual.dtype == x.dtype
        and residual.shape == (*x.shape[:-1], 4, x.shape[-1])
        and post.shape == (*x.shape[:-1], 4)
        and comb.shape == (*x.shape[:-1], 4, 4)
        and post.dtype == mx.float32
        and comb.dtype == mx.float32
        and mx.default_device() == mx.gpu
    ):
        return fused_hc_post(x, residual, post, comb)
    return _hc_post_reference(x, residual, post, comb)


class Block(nn.Module):
    # Set on tensor-parallel ranks, whose sublayers return partial sums.
    _tensor_group = None

    def __init__(self, c, layer):
        super().__init__()
        self._config = c
        self._layer_idx = layer
        self.attn, self.ffn = Attention(c, layer), MoE(c)
        self.attn_norm, self.ffn_norm = (
            RMSNorm(c.dim, c.norm_eps),
            RMSNorm(c.dim, c.norm_eps),
        )
        size = (2 + c.hc_mult) * c.hc_mult
        for kind in ("attn", "ffn"):
            self[f"hc_{kind}_fn"] = mx.zeros((size, c.hc_mult * c.dim))
            self[f"hc_{kind}_base"] = mx.zeros((size,))
            self[f"hc_{kind}_scale"] = mx.ones((3,))
        if layer in c.engram_layer_ids:
            self.engram = Engram(c, list(c.engram_layer_ids).index(layer))

    def sum_ranks(self, x):
        group = self._tensor_group
        return x if group is None else mx.distributed.all_sum(x, group=group)

    def prefill_kv_only(
        self,
        h,
        pre,
        cache,
        shared,
        start,
        *,
        use_w0p3v2: bool = False,
        prev_hc=None,
        skip_kv_update: bool = False,
    ):
        """Lossless CED midpoint prefix-only pass (e.g., L20):
        runs ONLY hc_pre_norm (fusing optional deferred L19 hc_post_ffn when use_w0p3v2=True)
        + compressor + global KV append + indexer.update_keys, completely skipping
        hc_mixes, wq_a/wkv/wq_b, O(L^2) indexer query scan, CSA2 attention, wo_a/wo_b, and MoE.
        Returns updated `h` (with deferred L19 hc_post applied).
        """
        c = self._config
        ratio = c.compress_ratios[self._layer_idx]
        if (
            use_w0p3v2
            and h.shape[1] >= 2
            and w0p3v2_supported(h, self.hc_attn_fn, self.attn_norm.weight)
        ):
            has_prev = prev_hc is not None
            h, _, _, _, x, _ = mhc_w0p3v2_fused_step(
                h,
                prev_hc[0] if has_prev else None,
                prev_hc[1] if has_prev else None,
                prev_hc[2] if has_prev else None,
                pre,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.attn_norm.weight,
                eps_norm=self.attn_norm.eps,
                eps_hc=c.hc_eps,
                sinkhorn_iters=c.hc_sinkhorn_iters,
                post=has_prev,
                need_x=True,
                do_quant=False,
                is_prefill=True,
            )
        else:
            if prev_hc is not None:
                h = hc_post(prev_hc[0], h, prev_hc[1], prev_hc[2])
            x = hc_pre_norm(h, pre, self.attn_norm.weight, self.attn_norm.eps)
        if skip_kv_update:
            shared["kv"] = cache[2]
            if hasattr(self.attn, "indexer"):
                shared["index_k"] = cache[3]
            return h
        latent = self.attn.compressor(x, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(
                mx.zeros((1, 0, c.head_dim), x.dtype),
                bits=4,
                group_size=16,
                e4m3_scale=True,
            )
        shared["kv"] = cache[2][:, : start // ratio]
        if latent is not None:
            compressed = rope(
                latent,
                range(
                    start // ratio * ratio,
                    (start + x.shape[1]) // ratio * ratio,
                    ratio,
                ),
                c,
                True,
            )
            compressed = pack_activation(
                compressed, bits=4, group_size=16, e4m3_scale=True
            )
            shared["kv"] = cache[2] = growth.append(
                cache, 2, shared["kv"], compressed, start // ratio
            )
        if hasattr(self.attn, "indexer"):
            self.attn.indexer.update_keys(
                latent, cache, shared, start, start + x.shape[1], ratio, x.dtype
            )
        return h

    def __call__(
        self,
        h,
        pre,
        cache,
        shared,
        start,
        image_mask,
        ced_tail=None,
        *,
        prev_hc=None,
        defer_hc_post: bool = False,
        skip_final_post: bool = False,
        use_w0p3v2: bool = False,
        skip_kv_update: bool = False,
        skip_global_kv_update: bool = False,
        prior_window_limit: int | None = None,
        post_attn_keep_tail: int | None = None,
        is_prefill: bool | None = None,
        is_verify: bool = False,
    ):
        eff_is_prefill = bool(h.shape[1] > 1) if is_prefill is None else bool(is_prefill)
        if (
            ced_tail is None
            and not skip_kv_update
            and prior_window_limit is None
            and post_attn_keep_tail is None
            and image_mask is None
            and not eff_is_prefill
            and not is_verify
            and h.shape[0] == 1
            and h.shape[1] == 1
            and getattr(cache, "_mtp_verify_state", None) is None
            and decode_fused.supported(self, self._config)
        ):
            return decode_fused.decode_block(self, h, pre, cache, shared, start, self._config)
        if (
            shared.get("_verify_rows")
            and ced_tail is None
            and not skip_kv_update
            and prior_window_limit is None
            and post_attn_keep_tail is None
            and image_mask is None
            and not bool(getattr(self._config, "opt_in_moe_k5_unnorm", False))
            and getattr(cache, "_mtp_verify_state", None) is not None
        ):
            return decode_fused.decode_block_verify(self, h, pre, cache, shared, start, self._config)
        # Pillar 8 Live-Proven W0-P3v2 Pure-GPU mHC prefill fast-path (ZERO SME2p1 / Dual-ANE splits!)
        if (
            use_w0p3v2
            and ced_tail is None
            and w0p3v2_supported(h, self.hc_attn_fn, self.attn_norm.weight)
            and w0p3v2_supported(h, self.hc_ffn_fn, self.ffn_norm.weight)
        ):
            c = self._config
            attn_quant_ok = all(
                isinstance(p, QuantizedProjection) and p.quantize_input
                for p in (self.attn.wq_a, self.attn.wkv)
            )
            _, attn_need_x_sched, _ = mhc_layer_sublayer_flags(
                self._layer_idx, is_ffn=False, n_layers=c.n_layers
            )
            attn_need_x = (
                attn_need_x_sched
                or (not attn_quant_ok)
                or (self._layer_idx in c.kv_source_layers)
                or (self._layer_idx in c.index_source_layers)
            )
            has_prev = prev_hc is not None
            h, ap, ao, ac, x_attn, xq_attn = mhc_w0p3v2_fused_step(
                h,
                prev_hc[0] if has_prev else None,
                prev_hc[1] if has_prev else None,
                prev_hc[2] if has_prev else None,
                pre,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.attn_norm.weight,
                eps_norm=self.attn_norm.eps,
                eps_hc=c.hc_eps,
                sinkhorn_iters=c.hc_sinkhorn_iters,
                post=has_prev,
                need_x=attn_need_x,
                do_quant=attn_quant_ok,
                is_prefill=True,
            )
            attn_out = self.sum_ranks(
                self.attn(
                    x_attn,
                    cache,
                    shared,
                    start,
                    x_quantized=xq_attn if attn_quant_ok else None,
                    skip_kv_update=skip_kv_update,
                    skip_global_kv_update=skip_global_kv_update,
                    prior_window_limit=prior_window_limit,
                )
            )
            if post_attn_keep_tail is not None:
                keep = int(post_attn_keep_tail)
                if keep <= 0:
                    return h[:, :0], ap[:, :0]
                if keep < h.shape[1]:
                    h = h[:, -keep:]
                    attn_out = attn_out[:, -keep:]
                    ao = ao[:, -keep:]
                    ac = ac[:, -keep:]
                    ap = ap[:, -keep:]
                    if image_mask is not None:
                        image_mask = image_mask[:, -keep:]
                    if "idx" in shared and shared["idx"] is not None and shared["idx"].shape[1] > keep:
                        shared["idx"] = shared["idx"][:, -keep:]
                    if "candidates" in shared and shared["candidates"] is not None and shared["candidates"].shape[1] > keep:
                        shared["candidates"] = shared["candidates"][:, -keep:]
            if h.shape[1] < 2:
                h = hc_post(attn_out, h, ao, ac)
                fp, fo, fc = hc_mixes(
                    h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
                )
                ffn_out = self.sum_ranks(
                    self.ffn(
                        hc_pre_norm(h, ap, self.ffn_norm.weight, self.ffn_norm.eps),
                        image_mask,
                        is_prefill=eff_is_prefill,
                        is_verify=is_verify,
                    )
                )
                if skip_final_post:
                    return h, fp
                if defer_hc_post:
                    return h, fp, (ffn_out, fo, fc)
                h = hc_post(ffn_out, h, fo, fc)
                return h, fp
            ffn_quant_ok = (
                self.ffn.experts.quantizes_input or self.ffn.shared_experts.quantizes_input
            )
            h, fp, fo, fc, x_ffn, xq_ffn = mhc_w0p3v2_fused_step(
                h,
                attn_out,
                ao,
                ac,
                ap,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.ffn_norm.weight,
                eps_norm=self.ffn_norm.eps,
                eps_hc=c.hc_eps,
                sinkhorn_iters=c.hc_sinkhorn_iters,
                post=True,
                need_x=True,
                do_quant=ffn_quant_ok,
                is_prefill=True,
            )
            ffn_out = self.sum_ranks(
                self.ffn(
                    x_ffn,
                    image_mask,
                    x_quantized=xq_ffn if ffn_quant_ok else None,
                    is_prefill=eff_is_prefill,
                    is_verify=is_verify,
                )
            )
            if skip_final_post:
                # Dead L39 hc_post_ffn skipped on skip_logits=True (v3 Pillar 8!)
                return h, fp
            if defer_hc_post:
                return h, fp, (ffn_out, fo, fc)
            h = hc_post(ffn_out, h, fo, fc)
            return h, fp
        ced_kv = ced_kv_start = None
        if ced_tail is not None:
            # CED bounded replay: queries, SWA KV and MoE run on the tail
            # only. The midpoint CSA2 layer still projects global KV from the
            # full encoder-final hidden states it receives as ced_kv.
            tail = min(int(ced_tail), h.shape[1])
            full_len = h.shape[1]
            if hasattr(self.attn, "compressor"):
                ap, ao, ac = hc_mixes(
                    h,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self._config,
                )
                x = hc_pre_norm(
                    h, pre, self.attn_norm.weight, self.attn_norm.eps
                )
                ced_kv, ced_kv_start = x, start
                ap, ao, ac = ap[:, -tail:], ao[:, -tail:], ac[:, -tail:]
            else:
                h, pre = h[:, -tail:], pre[:, -tail:]
                ap, ao, ac = hc_mixes(
                    h,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self._config,
                )
                x = hc_pre_norm(
                    h, pre, self.attn_norm.weight, self.attn_norm.eps
                )
            # Bounded replay skipped every position before the tail, so the
            # stored window is non-contiguous with these queries: drop it.
            if not skip_kv_update:
                cache[1] = None
            h, pre, x = h[:, -tail:], pre[:, -tail:], x[:, -tail:]
            if image_mask is not None:
                image_mask = image_mask[:, -tail:]
            start = start + full_len - tail
        else:
            ap, ao, ac = hc_mixes(
                h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config
            )
            x = hc_pre_norm(h, pre, self.attn_norm.weight, self.attn_norm.eps)
        attn_out = self.sum_ranks(
            self.attn(
                x,
                cache,
                shared,
                start,
                ced_kv=ced_kv,
                ced_kv_start=ced_kv_start,
                skip_kv_update=skip_kv_update,
                skip_global_kv_update=skip_global_kv_update,
                prior_window_limit=prior_window_limit,
            )
        )
        if post_attn_keep_tail is not None:
            keep = int(post_attn_keep_tail)
            if keep <= 0:
                return h[:, :0], ap[:, :0]
            if keep < h.shape[1]:
                h = h[:, -keep:]
                attn_out = attn_out[:, -keep:]
                ao = ao[:, -keep:]
                ac = ac[:, -keep:]
                ap = ap[:, -keep:]
                if image_mask is not None:
                    image_mask = image_mask[:, -keep:]
                if "idx" in shared and shared["idx"] is not None and shared["idx"].shape[1] > keep:
                    shared["idx"] = shared["idx"][:, -keep:]
                if "candidates" in shared and shared["candidates"] is not None and shared["candidates"].shape[1] > keep:
                    shared["candidates"] = shared["candidates"][:, -keep:]
        h = hc_post(attn_out, h, ao, ac)
        fp, fo, fc = hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
        )
        h = hc_post(
            self.sum_ranks(
                self.ffn(
                    hc_pre_norm(h, ap, self.ffn_norm.weight, self.ffn_norm.eps),
                    image_mask,
                    is_prefill=eff_is_prefill,
                    is_verify=is_verify,
                )
            ),
            h,
            fo,
            fc,
        )
        return h, fp


class LanguageModel(DSparkMixin, PipelineMixin, nn.Module):
    # An external block drafter may name its own capture taps; this class
    # serves them (see ``_capture_targets``).
    supports_capture_layer_ids = True
    supports_skip_lm_head = True

    def __init__(self, config):
        super().__init__()
        self._config = config
        config.validate()
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.layers = [Block(config, i) for i in range(config.n_layers)]
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.preserve_mtp:
            from .dspark import make_stages

            self.mtp = make_stages(config)
        self._hasher = None
        self._gpu_hasher = None
        self._splitzip12_head = None
        self._native_metal41_engine = None
        from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed

        self.configure_mtp(config.preserve_mtp and is_mtp_active(), get_mtp_depth())
        self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    def set_native_metal41_engine(self, engine) -> None:
        """Bind the Pillar 1-8 native C++20/ObjC++ Metal 4.1 direct-dispatch engine."""
        self._native_metal41_engine = engine

    def native_metal41_resident_bytes(self) -> int:
        """Return native Metal 4.1 wired residency bytes for ProcessMemoryEnforcer."""
        eng = getattr(self, "_native_metal41_engine", None)
        if eng is None:
            return 0
        fn = getattr(eng, "resident_bytes", None)
        return int(fn()) if callable(fn) else 0

    def forward_multiseq_prefill(
        self,
        input_ids,
        multiseq_meta,
        cache=None,
        *,
        skip_logits: bool = False,
        image_mask=None,
        **kwargs,
    ):
        """Native Metal 4.1 MultiSeqMeta boundary-isolated prefill entry hook.

        Replaces omlx/prefill/packed.py (PackedRows) with zero-bleed per-sequence
        NgramHash, FP32 Compressor, SWA-128 + win_ring race-guarded prefill.
        """
        eng = getattr(self, "_native_metal41_engine", None)
        if eng is not None and hasattr(eng, "forward_multiseq_prefill"):
            return eng.forward_multiseq_prefill(
                input_ids,
                multiseq_meta,
                cache=cache,
                skip_logits=skip_logits,
                image_mask=image_mask,
                **kwargs,
            )
        raise RuntimeError(
            "forward_multiseq_prefill requires an attached native Metal 4.1 engine"
        )

    def _resolve_lossless_ced_plan(
        self,
        *,
        start: int,
        chunk_len: int,
        skip_logits: bool,
        last_token_only: bool,
        capture: bool,
        verify_states,
        stage,
        kwargs: dict,
    ) -> dict:
        """Delegate to ModelConfig.resolve_lossless_ced_plan (single source of truth)."""
        distributed = bool(
            self.pipeline_size > 1
            or (stage and stage[0][1]._tensor_group is not None)
        )
        ced_kw = dict(kwargs)
        ced_kw["capture"] = bool(capture)
        drafter = getattr(self, "_omlx_drafter", None)
        if drafter is not None and "drafter" not in ced_kw:
            ced_kw["drafter"] = drafter
        return self._config.resolve_lossless_ced_plan(
            start=start,
            chunk_len=chunk_len,
            skip_logits=skip_logits,
            last_token_only=last_token_only,
            verify_states=verify_states,
            distributed=distributed,
            kwargs=ced_kw,
        )

    def _safe_last_token_only(
        self,
        *,
        requested: bool,
        skip_logits: bool,
        capture: bool,
        verify_states,
        begin: int,
        end: int,
        seq_width: int,
        kwargs: dict,
    ) -> bool:
        """Strict v3 Pillar 7/8 guard for slicing h[:, -1:], pre[:, -1:] before lm_head."""
        return bool(
            requested
            and not skip_logits
            and not capture
            and not kwargs.get("return_hidden", False)
            and not kwargs.get("return_final_hidden", False)
            and not kwargs.get("return_dspark_hidden", False)
            and kwargs.get("capture_layer_ids") is None
            and verify_states is None
            and getattr(self, "_omlx_drafter", None) is None
            and kwargs.get("drafter") is None
            and not kwargs.get("echo", False)
            and kwargs.get("prompt_logprobs") is None
            and begin == 0
            and end == seq_width
            and (end - begin) > 1
        )

    def make_dspark_cache(self):
        from .dspark import make_cache

        return make_cache(self._config)

    def forward_spec(self, input_ids, main_hidden, cache, *, temperature=0.0):
        from .dspark import forward_spec

        return forward_spec(
            self, input_ids, main_hidden, cache, temperature=temperature
        )

    def set_tokenizer(self, tokenizer):
        mapping, _ = build_compressed_token_map(tokenizer)
        self.set_token_map(mapping)

    def set_token_map(self, token_map):
        if self._config.engram_layer_ids:
            self._hasher = NgramHash(self._config, token_map)
            self._gpu_hasher = None

    def get_gpu_hasher(self):
        """Return lazily constructed Metal 4.1 GpuNgramHash bound to self._hasher."""
        if self._hasher is None:
            return None
        if self._gpu_hasher is None and mx.default_device() != mx.cpu:
            self._gpu_hasher = GpuNgramHash(self._hasher)
        return self._gpu_hasher

    def enable_splitzip12_head(self):
        """Pack self.head.weight into unified SplitZip-12b lossless storage on Metal 4.1."""
        if self._splitzip12_head is None and hasattr(self, "head") and self.head is not None:
            w = self.head.weight
            if (
                w.ndim == 2
                and w.dtype == mx.bfloat16
                and int(w.shape[0]) % 64 == 0
                and int(w.shape[1]) % 64 == 0
            ):
                self._splitzip12_head = SplitZip12Head.from_mlx_weight(w)
        return self._splitzip12_head

    def enable_splitzip12_embed(self):
        """Replace nn.Embedding with lossless SplitZip-12b unified Metal 4.1 embedding."""
        if isinstance(self.embed, SplitZip12Embed):
            return self.embed
        w = self.embed.weight
        if w.ndim == 2 and w.dtype == mx.bfloat16 and int(w.shape[1]) % 32 == 0:
            self.embed = SplitZip12Embed.from_mlx_weight(w)
        return self.embed

    def make_cache(self):
        return [
            DeepseekV41Cache(
                self._config.compress_ratios[i]
                if i in self._config.kv_source_layers
                else 0
            )
            for i in range(self.start_idx, self.start_idx + len(self.pipeline_layers))
        ]

    def _stage(self):
        """(global layer id, block) for the layers this rank holds."""
        return list(enumerate(self.pipeline_layers, self.start_idx))

    def _next_engram(self, stage, layer_id):
        """The first Engram block after ``layer_id`` in this stage, or None."""
        return next(
            (i for i, layer in stage if i > layer_id and "engram" in layer), None
        )

    def prefetch_engram(self, next_ids, current_ids, cache=None):
        """Start the next prefill chunk's first Engram table while this chunk runs.

        Table 0 is consumed immediately after layer 0; the next chunk's read
        otherwise starts only at its first Engram layer. Hashes and history are
        already known at the chunk boundary, so a byte-bounded worker can finish
        the read during this chunk's GPU work. The carry stays in a separate
        manager until the next forward activates it; the current forward's drain
        cannot discard it.
        """
        hasher = getattr(self, "_hasher", None)
        current = getattr(self, "_engram_prefetch", None)
        following = getattr(self, "_engram_next_prefetch", None)
        if hasher is None or current is None or following is None:
            return
        current_ids = np.asarray(current_ids, dtype=np.int64)
        next_ids = np.asarray(next_ids, dtype=np.int64)
        if current_ids.ndim != 2 or next_ids.ndim != 2:
            return
        if current_ids.shape[1] == 0:
            # A new request's first chunk starts with no active rows; discard
            # any stale carry left by a different request before installing the
            # current table read.
            following.drain()
            current_ids_are_empty = True
        else:
            current_ids_are_empty = False
            if following.has_pending():
                # Activate the carry that belongs to this chunk. A carry from
                # another request can still be installed; its requested IDs
                # will mismatch at the layer and fall back to a synchronous read.
                self._engram_prefetch, self._engram_next_prefetch = (
                    following,
                    current,
                )
                current, following = following, current
                current.activate()
        if next_ids.shape[1] == 0:
            return
        stage = self._stage()
        first = self._next_engram(stage, -1)
        if first is None:
            return
        engram_ids = list(self._config.engram_layer_ids)
        ix = engram_ids.index(first)
        depth = self._config.engram_max_ngram_size - 1
        history = None
        if cache:
            c0 = cache[0]
            # UP3-P1 (F-PRE-2): never trigger _sync_from_native() via cache[0][6]
            # when layer 0 is resident in native Metal 4.1 StatePool.
            if getattr(c0, "_v41_native_slot_id", None) is not None or bool(
                getattr(c0, "_v41_native_slot_ids", None)
            ):
                eng_ref = getattr(c0, "_v41_native_engine_ref", None)
                eng = eng_ref() if eng_ref is not None else None
                slot0 = getattr(c0, "_v41_native_slot_id", None)
                if eng is not None and slot0 is not None and hasattr(eng, "get_engram_hist"):
                    try:
                        history = np.asarray(eng.get_engram_hist(int(slot0)), dtype=np.int64).reshape(1, -1)
                    except (TypeError, ValueError, RuntimeError):
                        history = None
            else:
                try:
                    history = np.asarray(c0[6], dtype=np.int64)
                except (IndexError, TypeError, ValueError):
                    history = None
        batch = int(next_ids.shape[0])
        if history is None or history.ndim != 2 or history.shape[0] != batch:
            history = np.full((batch, depth), -1, dtype=np.int64)
        elif history.shape[1] != depth:
            history = np.full((batch, depth), -1, dtype=np.int64)
        if not current_ids_are_empty:
            if current_ids.shape[0] != batch:
                history = np.full((batch, depth), -1, dtype=np.int64)
            else:
                tokens = hasher.token_map[current_ids]
                history = np.concatenate([history, tokens], axis=1)[:, -depth:]
        hashes, _ = hasher(next_ids, history)
        ids = hashes[:, :, ix]
        embed = self.layers[first].engram.embed
        if current_ids_are_empty:
            current.submit(embed, ids)
        else:
            following.submit_carry(embed, ids)

    def _stage_output(self, h, pre, skip_logits, *, return_final_hidden=False):
        """Hand the stage to the next rank, then logits from rank 0's hidden."""
        if self.pipeline_rank != 0:
            _send_stage(h, pre, self.pipeline_rank - 1)
        x = self.norm(hc_pre(h, pre))
        if self.pipeline_size > 1:
            x = _gather_stage(x)
        head_w = self._splitzip12_head if self._splitzip12_head is not None else self.head.weight
        out = x if skip_logits else project_logits(x, head_w)
        return (out, x) if return_final_hidden else out

    def _capture_targets(self) -> tuple[int, ...]:
        """Decoder layers whose pre-layer hidden states this forward captures.

        An attached external block drafter (``_omlx_drafter``) names its own
        taps: the DSpine draft checkpoint was trained on the target layers it
        declares, which need not be the embedded DSpark head's taps. Without a
        drafter the embedded DSpark taps apply, so an embedded head keeps its
        exact behaviour.
        """
        if getattr(self, "_dfly2", None) is not None:
            return ()
        drafter = getattr(self, "_omlx_drafter", None)
        if drafter is not None:
            ids = getattr(drafter, "target_layer_ids", None)
            if ids:
                return tuple(int(i) for i in ids)
        return tuple(self._config.dspark_target_layer_ids)

    def _batched_decode_ok(self, shape, cache, masks, inputs_embeds, capture, kwargs):
        """One token per request at a valid position, through supported fused layers.

        Batches wider than the fused kernels are split into MAX_BATCH-row chunks. A DSpark
        target capture also needs every target layer on this rank, so the hidden is complete
        before any cache advances.
        """
        b_n, width = shape
        if not (
            width == 1
            and b_n >= 2
            and inputs_embeds is None
            and kwargs.get("mtp_verify_states") is None
            and not kwargs.get("_ced_prefill", False)
        ):
            return False
        if capture:
            if getattr(self, "_dfly2", None) is not None:
                if self.pipeline_size > 1:
                    return False
            else:
                targets = set(self._capture_targets())
                if (
                    not targets
                    or self.pipeline_size > 1
                    or not targets <= {i for i, _ in self._stage()}
                ):
                    return False
        if masks is not None and not bool(np.all(np.asarray(masks))):
            return False
        # A pending decoder replay runs on its row in the per-row path.
        if any(item.has_pending() for item in cache):
            return False
        return all(not item.empty() for item in cache) and self._stages_decode_fused()

    def _replay_decoder(self, rc, stage, mid, capture=False):
        """Run the decoder layers on the window a CED chunk skipped, so their
        window caches match a chunk that ran them. With ``capture``, returns the
        DSpark target-layer hidden of that window."""
        h, pre, idx, candidates = rc[mid].pending()
        start = rc[mid].size() - h.shape[1]
        shared = {
            "kv": rc[mid][2],
            "index_k": rc[mid][3],
            "idx": idx,
            "candidates": candidates,
        }
        captured = {}
        targets = self._capture_targets()
        for j in range(mid + 1, len(stage)):
            i, layer = stage[j]
            if capture and i in targets:
                captured[i] = mx.mean(h, axis=2)
            h, pre = layer(
                h, pre, rc[j], shared, start, None, ced_tail=h.shape[1],
                is_prefill=True, is_verify=False,
            )
            mx.async_eval(h, pre)
        rc[mid].set_pending(None)
        return captured

    def _stages_decode_fused(self):
        """Whether the fused decode supports the layers of every stage.

        The batched path changes the stage transfers, so the stages agree once.
        Each rank asks at the same forward: the checks before it read only the
        requests, which every stage shares.
        """
        if bool(getattr(self._config, "opt_in_moe_k5_unnorm", False)):
            return False
        agreed = getattr(self, "_fused_stages", None)
        if agreed is None:
            agreed = all(
                decode_fused.supported(layer, self._config)
                for layer in self.pipeline_layers
            )
            if self.pipeline_size > 1:
                # On the CPU stream: no GPU command buffer waits for a peer.
                votes = mx.distributed.all_sum(mx.array(int(agreed)), stream=mx.cpu)
                mx.eval(votes)
                agreed = votes.item() == self.pipeline_size
            self._fused_stages = agreed
        return agreed

    def _forward_decode_batched(self, input_ids, cache, skip_logits=False, capture=False):
        """_forward for B single-token requests with weights shared within each chunk.

        Same per-request semantics as the row loop below (positions, caches, Engram history,
        cache bookkeeping). decode_fused.decode_block_nb, Engram (each request's row projected
        on its own) and project_logits give each request its single-request result: bit for
        bit below decode_moe.MMA_MIN_BATCH requests, and within the fp32 summation rounding of
        the simdgroup-matrix GEMVs from there on.
        """
        c = self._config
        b_n = input_ids.shape[0]
        if b_n > decode_fused.max_verify_rows():
            results, hiddens, rows = [], [], [[] for _ in cache]
            for start in range(0, b_n, decode_fused.max_verify_rows()):
                end = min(start + decode_fused.max_verify_rows(), b_n)
                chunk = [
                    DeepseekV41Cache.merge([item.extract(r) for r in range(start, end)])
                    for item in cache
                ]
                out = self._forward_decode_batched(
                    input_ids[start:end], chunk, skip_logits, capture=capture
                )
                if capture:
                    chunk_logits, chunk_hidden = out
                    results.append(chunk_logits)
                    hiddens.append(chunk_hidden)
                else:
                    results.append(out)
                for i, item in enumerate(chunk):
                    rows[i].extend(item.extract(r) for r in range(end - start))
            for item, updated in zip(cache, rows):
                item.adopt_rows(updated)
                item.advance(1)
            logits = mx.concatenate(results, axis=0)
            if capture:
                return logits, mx.concatenate(hiddens, axis=0)
            return logits
        import time as _time
        from omlx import telemetry_opt210 as _opt210

        _prof = _opt210.is_profile_mode()
        _fwd_t0 = _time.perf_counter() if _prof else 0.0
        _engram_hash_ms = 0.0
        _engram_layer_ms: dict[int, float] = {}
        _opt210.begin_forward("standard", b_n, 1)
        try:
            rcs = [[item.extract(row) for item in cache] for row in range(b_n)]
            starts = []
            for rc in rcs:
                start = rc[0].size()
                if any(item.size() != start for item in rc):
                    raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
                starts.append(start)
            hashes, histories = None, None
            if self._hasher is not None:
                _ht0 = _time.perf_counter() if _prof else 0.0
                per_row = [self._hasher(input_ids[r : r + 1], rcs[r][0][6], None) for r in range(b_n)]
                hashes = np.concatenate([p[0] for p in per_row], 0)
                histories = [p[1] for p in per_row]
                if _prof:
                    _engram_hash_ms = (_time.perf_counter() - _ht0) * 1000.0
            h = self.embed(input_ids)
            h = mx.repeat(h[..., None, :], c.hc_mult, -2)
            pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
            if self.pipeline_rank < self.pipeline_size - 1:
                h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
            shareds = [{} for _ in range(b_n)]
            captured = {}
            targets = self._capture_targets() if capture else ()
            engram_ids = list(c.engram_layer_ids)
            stage = self._stage()
            shared_rows = getattr(self, "mtp_shared_verify_rows", None)
            together = callable(shared_rows) and shared_rows() > 0
            prefetch = None if _opt210.engram_no_prefetch() else getattr(self, "_engram_prefetch", None)
            with prefetch.forward() if prefetch is not None else nullcontext():
                first = self._next_engram(stage, -1)
                if prefetch is not None and first is not None:
                    prefetch.submit(
                        self.layers[first].engram.embed, hashes[:, :, engram_ids.index(first)]
                    )
                cross_hc = decode_fused.cross_layer_hc_enabled() and b_n >= 2
                prev_hc = None
                for j, (i, layer) in enumerate(stage):
                    if "engram" in layer:
                        ix = engram_ids.index(i)
                        if _prof:
                            mx.eval(h, pre)
                            _et0 = _time.perf_counter()
                            h = layer.engram(h, hashes[:, :, ix], None)
                            mx.eval(h)
                            _engram_layer_ms[int(i)] = (_time.perf_counter() - _et0) * 1000.0
                        else:
                            if prefetch is not None:
                                mx.async_eval(h, pre)
                            h = layer.engram(h, hashes[:, :, ix], None)
                        following = self._next_engram(stage, i)
                        if prefetch is not None and following is not None:
                            prefetch.submit(
                                self.layers[following].engram.embed,
                                hashes[:, :, engram_ids.index(following)],
                            )
                    if capture and i in targets:
                        captured[i] = mx.mean(h, axis=2)
                    can_defer = (
                        cross_hc
                        and j + 1 < len(stage)
                        and "engram" not in stage[j + 1][1]
                        and not (capture and stage[j + 1][0] in targets)
                    )
                    if can_defer:
                        h, pre, prev_hc = decode_fused.decode_block_nb(
                            layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c, together,
                            prev_hc=prev_hc, defer_hc_post=True,
                        )
                        mx.async_eval(h, pre, *prev_hc)
                    else:
                        h, pre = decode_fused.decode_block_nb(
                            layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c, together,
                            prev_hc=prev_hc, defer_hc_post=False,
                        )
                        prev_hc = None
                        # Submit each layer: the GPU runs it while the next one is built.
                        mx.async_eval(h, pre)
                    for r in range(b_n):
                        rc = rcs[r]
                        rc[j][0] = mx.array([starts[r] + 1], mx.int32)
                        if histories is not None and j == 0:
                            h_arr = mx.array(histories[r], mx.int64)
                            rc[j][6] = h_arr
                            rc[j]._engram_hist_np = histories[r]
                            rc[j]._engram_hist_ref = h_arr
                        for slot in range(1, 7):
                            if rc[j][slot] is None:
                                width = c.index_head_dim if slot == 3 else c.head_dim
                                empty = mx.zeros((1, 0, width), h.dtype)
                                if slot == 1:
                                    empty = pack_activation(empty)
                                elif slot == 2:
                                    empty = pack_activation(empty, 4, 16, True)
                                elif slot == 3:
                                    empty = pack_activation(empty, 4)
                                rc[j][slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty
            _want_dfly_hidden = capture and getattr(self, "_dfly2", None) is not None
            if _want_dfly_hidden:
                logits, final_x = self._stage_output(
                    h, pre, skip_logits, return_final_hidden=True
                )
            else:
                logits = self._stage_output(h, pre, skip_logits)
                final_x = None
            if _prof:
                mx.eval(logits)
                _opt210.record_engram_profile(
                    kind="standard",
                    batch_size=b_n,
                    width=1,
                    hash_ms=_engram_hash_ms,
                    layer_ms=_engram_layer_ms,
                    forward_total_ms=(_time.perf_counter() - _fwd_t0) * 1000.0,
                    prefetch_enabled=prefetch is not None,
                )
        finally:
            _opt210.finish_forward()
        for i, item in enumerate(cache):
            item.adopt_rows([rcs[r][i] for r in range(b_n)])
            item.advance(1)
        if capture:
            if _want_dfly_hidden:
                return logits, final_x
            if not targets or set(captured) != set(targets):
                raise ValueError("Incomplete DSpark target hidden capture")
            return logits, mx.concatenate([captured[i] for i in targets], axis=-1)
        return logits

    def _batched_verify_ok(self, input_ids, cache, masks, inputs_embeds, kwargs):
        """B >= 2 requests' MTP verify blocks of one width, run through the fused layers:
        the B * R rows fit the multi-vector kernels and no request has a pending replay."""
        b_n, r_n = input_ids.shape
        if not (
            b_n >= 2
            and b_n * r_n <= decode_fused.max_verify_rows()
            and inputs_embeds is None
            and not kwargs.get("_ced_prefill", False)
            and self._stage()[0][1]._tensor_group is None
        ):
            return False
        if masks is not None and not bool(np.all(np.asarray(masks))):
            return False
        if any(item.has_pending() for item in cache):
            return False
        return all(not item.empty() for item in cache) and self._stages_decode_fused()

    def _forward_verify_batched(
        self,
        input_ids,
        cache,
        verify_states,
        capture,
        skip_logits=False,
        *,
        tree_parents=None,
        tree_depths=None,
        tree_r_ns=None,
        direct_row_caches=None,
    ):
        """_forward for B requests' verify blocks ([B, R] tokens, [B, T] uniform PCTree,
        or Wave 37 heterogeneous `tree_r_ns` with flat `[1, T_N]` PCTree nodes):
        each request gets the result of its own verify forward (decode_block_verify_nb),
        with the weights read once for all total rows. verify_states[r] holds request r's
        per-layer rollback/tree-commit states."""
        c = self._config
        if tree_r_ns is not None:
            r_ns_l = [int(v) for v in tree_r_ns]
            b_n = len(r_ns_l)
            r_offs = [0] * b_n
            t_n_tot = 0
            for _ri_i, _ri_v in enumerate(r_ns_l):
                r_offs[_ri_i] = t_n_tot
                t_n_tot += _ri_v
            r_n = max(r_ns_l)
            if r_n <= 6:
                r_n = 6
            elif r_n <= 8:
                r_n = 8
        else:
            r_ns_l = None
            r_offs = None
            b_n, r_n = input_ids.shape
            t_n_tot = b_n * r_n
        has_trees = tree_parents is not None and tree_depths is not None
        import time as _time
        from omlx import telemetry_opt210 as _opt210

        _prof = _opt210.is_profile_mode()
        _fwd_t0 = _time.perf_counter() if _prof else 0.0
        _engram_hash_ms = 0.0
        _engram_layer_ms: dict[int, float] = {}
        _opt210.begin_forward("verify", b_n, r_n)
        try:
            if direct_row_caches is not None:
                rcs = direct_row_caches
            else:
                rcs = [[item.extract(row) for item in cache] for row in range(b_n)]
            starts = []
            for rc, states in zip(rcs, verify_states):
                start = rc[0].size()
                if any(item.size() != start for item in rc):
                    raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
                starts.append(start)
                for item, state in zip(rc, states):
                    item._mtp_verify_state = state
            engram_ids = list(c.engram_layer_ids)
            stage = self._stage()
            prefetch = None if _opt210.engram_no_prefetch() else getattr(self, "_engram_prefetch", None)
            first = self._next_engram(stage, -1)
            _defer_env = os.environ.get("OMLX_V41_DEFER_ENGRAM_HASH", "0").strip().lower()
            defer_hash = (
                self._hasher is not None
                and _defer_env not in ("", "0", "false", "no", "off")
                and len(stage) > 0
                and "engram" not in stage[0][1]
                and self.pipeline_rank == self.pipeline_size - 1
            )

            def _compute_engram_hashes():
                nonlocal _engram_hash_ms
                _ht0 = _time.perf_counter() if _prof else 0.0
                ids_np = np.asarray(input_ids, dtype=np.int64)
                raw_hists = [rcs[r][0][6] for r in range(b_n)]
                cached_nps = [
                    getattr(rcs[r][0], "_engram_hist_np", None)
                    if getattr(rcs[r][0], "_engram_hist_ref", None) is raw_hists[r]
                    else None
                    for r in range(b_n)
                ]
                if has_trees:
                    prev_nps = [
                        cached_nps[r]
                        if cached_nps[r] is not None
                        else (None if raw_hists[r] is None else np.asarray(raw_hists[r], dtype=np.int64))
                        for r in range(b_n)
                    ]
                    if r_ns_l is not None:
                        h_out = np.concatenate(
                            [
                                self._hasher.hash_tree(
                                    ids_np[:, r_offs[r] : r_offs[r] + r_ns_l[r]],
                                    tree_parents[r],
                                    prev_nps[r],
                                )
                                for r in range(b_n)
                            ],
                            axis=1,
                        )
                    else:
                        h_out = np.concatenate(
                            [
                                self._hasher.hash_tree(ids_np[r : r + 1], tree_parents[r], prev_nps[r])
                                for r in range(b_n)
                            ],
                            axis=0,
                        )
                    hists_out = None
                elif (
                    all(cn is not None for cn in cached_nps)
                    and len({cn.shape for cn in cached_nps}) == 1
                ):
                    hist_all = np.concatenate(cached_nps, axis=0)
                    h_out, hist_next = self._hasher(ids_np, hist_all, None)
                    hists_out = [hist_next[r : r + 1] for r in range(b_n)]
                    prev_nps = cached_nps
                elif (
                    all(h_i is not None for h_i in raw_hists)
                    and len({tuple(h_i.shape) for h_i in raw_hists}) == 1
                ):
                    hist_all = np.asarray(mx.concatenate(raw_hists, axis=0), dtype=np.int64)
                    h_out, hist_next = self._hasher(ids_np, hist_all, None)
                    hists_out = [hist_next[r : r + 1] for r in range(b_n)]
                    prev_nps = [hist_all[r : r + 1] for r in range(b_n)]
                else:
                    prev_nps = [
                        cached_nps[r]
                        if cached_nps[r] is not None
                        else (None if raw_hists[r] is None else np.asarray(raw_hists[r], dtype=np.int64))
                        for r in range(b_n)
                    ]
                    per_row = [self._hasher(ids_np[r : r + 1], prev_nps[r], None) for r in range(b_n)]
                    h_out = np.concatenate([p[0] for p in per_row], 0)
                    hists_out = [p[1] for p in per_row]
                for r in range(b_n):
                    if r_ns_l is not None:
                        rcs[r][0]._verify_engram_ctx = (
                            ids_np[:, r_offs[r] : r_offs[r] + r_ns_l[r]],
                            prev_nps[r],
                        )
                    else:
                        rcs[r][0]._verify_engram_ctx = (ids_np[r : r + 1], prev_nps[r])
                if _prof:
                    _engram_hash_ms = (_time.perf_counter() - _ht0) * 1000.0
                return h_out, hists_out

            hashes, histories = (None, None)
            if self._hasher is not None and not defer_hash:
                hashes, histories = _compute_engram_hashes()
            with prefetch.forward() if prefetch is not None else nullcontext():
                if prefetch is not None and first is not None and hashes is not None:
                    prefetch.submit(
                        self.layers[first].engram.embed, hashes[:, :, engram_ids.index(first)]
                    )
                h = self.embed(input_ids)
                h = mx.repeat(h[..., None, :], c.hc_mult, -2)
                pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
                if self.pipeline_rank < self.pipeline_size - 1:
                    h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
                shareds = [{} for _ in range(b_n)]
                if has_trees:
                    w_sz = c.window_size
                    wi_all_np = np.empty((t_n_tot, w_sz), dtype=np.int32)
                    wi_split_np = np.empty((t_n_tot, w_sz), dtype=np.int32)
                    stride_w = w_sz + r_n
                    w_tot = b_n * w_sz
                    r_offs_eff = []
                    r_ns_eff = []
                    for r in range(b_n):
                        ts = decode_fused.build_tree_spec(
                            tree_parents[r], tree_depths[r], w_sz, need_mx=False
                        )
                        shareds[r]["_tree_spec"] = ts
                        if r_ns_l is not None:
                            ro, ri = r_offs[r], r_ns_l[r]
                        else:
                            ro, ri = r * r_n, r_n
                        r_offs_eff.append(ro)
                        r_ns_eff.append(ri)
                        w_loc = ts["win_idx_np"]
                        wi_all_np[ro : ro + ri] = w_loc + (r * stride_w)
                        wi_split_np[ro : ro + ri] = np.where(
                            w_loc < w_sz,
                            w_loc + (r * w_sz),
                            (w_tot + ro) + (w_loc - w_sz),
                        )
                    shareds[0]["_tree_wi_all"] = mx.array(wi_all_np, dtype=mx.int32)
                    shareds[0]["_tree_wi_split"] = mx.array(wi_split_np, dtype=mx.int32)
                    shareds[0]["_tree_r_offs_eff"] = r_offs_eff
                    shareds[0]["_tree_r_ns_eff"] = r_ns_eff
                captured = {}
                targets = self._capture_targets()
                cross_hc = decode_fused.cross_layer_hc_enabled() and t_n_tot >= 2
                prev_hc = None
                _raw_ae = os.environ.get("OMLX_V41_ASYNC_EVAL_STRIDE", "1").strip()
                _ae_stride = int(_raw_ae) if _raw_ae.isdigit() and int(_raw_ae) >= 1 else 1
                end_arrs = [
                    mx.array([starts[r] + (r_ns_l[r] if r_ns_l is not None else r_n)], mx.int32)
                    for r in range(b_n)
                ]
                for j, (i, layer) in enumerate(stage):
                    if "engram" in layer:
                        ix = engram_ids.index(i)
                        if _prof:
                            mx.eval(h, pre)
                            _et0 = _time.perf_counter()
                            h = layer.engram(h, hashes[:, :, ix], None)
                            mx.eval(h)
                            _engram_layer_ms[int(i)] = (_time.perf_counter() - _et0) * 1000.0
                        else:
                            if prefetch is not None:
                                mx.async_eval(h, pre)
                            h = layer.engram(h, hashes[:, :, ix], None)
                        following = self._next_engram(stage, i)
                        if prefetch is not None and following is not None:
                            prefetch.submit(
                                self.layers[following].engram.embed,
                                hashes[:, :, engram_ids.index(following)],
                            )
                    if capture and i in targets:
                        captured[i] = mx.mean(h, axis=2)
                    can_defer = (
                        cross_hc
                        and j + 1 < len(stage)
                        and "engram" not in stage[j + 1][1]
                        and not (capture and stage[j + 1][0] in targets)
                    )
                    if can_defer:
                        h, pre, prev_hc = decode_fused.decode_block_verify_nb(
                            layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c,
                            prev_hc=prev_hc, defer_hc_post=True, r_ns=r_ns_l,
                        )
                        if j == 0 or ((j + 1) % _ae_stride == 0):
                            mx.async_eval(h, pre, *prev_hc)
                    else:
                        h, pre = decode_fused.decode_block_verify_nb(
                            layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c,
                            prev_hc=prev_hc, defer_hc_post=False, r_ns=r_ns_l,
                        )
                        prev_hc = None
                        if j == 0 or ((j + 1) % _ae_stride == 0):
                            mx.async_eval(h, pre)
                    if j == 0 and defer_hash:
                        # L0 has been queued asynchronously right behind DSpark with zero host
                        # sync bubble; now run input_ids sync + Engram hash + L1 NVMe prefetch
                        # on CPU/SSD in parallel with L0 executing on the GPU.
                        hashes, histories = _compute_engram_hashes()
                        if prefetch is not None and first is not None and hashes is not None:
                            prefetch.submit(
                                self.layers[first].engram.embed,
                                hashes[:, :, engram_ids.index(first)],
                            )
                    for r in range(b_n):
                        rc_j = rcs[r][j]
                        ri_end = starts[r] + (r_ns_l[r] if r_ns_l is not None else r_n)
                        if hasattr(rc_j, "set_offset"):
                            rc_j.set_offset(ri_end, end_arrs[r])
                        else:
                            rc_j[0] = end_arrs[r]
                        if histories is not None and j == 0:
                            h_arr = mx.array(histories[r], mx.int64)
                            rc_j[6] = h_arr
                            rc_j._engram_hist_np = histories[r]
                            rc_j._engram_hist_ref = h_arr
                        if not getattr(rc_j, "_slots_init", False):
                            for slot in range(1, 7):
                                if rc_j[slot] is None:
                                    width = c.index_head_dim if slot == 3 else c.head_dim
                                    empty = mx.zeros((1, 0, width), h.dtype)
                                    if slot == 1:
                                        empty = pack_activation(empty)
                                    elif slot == 2:
                                        empty = pack_activation(empty, 4, 16, True)
                                    elif slot == 3:
                                        empty = pack_activation(empty, 4)
                                    rc_j[slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty
                            rc_j._slots_init = True
            _want_dfly_hidden = capture and getattr(self, "_dfly2", None) is not None
            if _want_dfly_hidden:
                logits, final_x = self._stage_output(
                    h, pre, skip_logits, return_final_hidden=True
                )
            else:
                logits = self._stage_output(h, pre, skip_logits)
                final_x = None
            if _prof:
                mx.eval(logits)
                _opt210.record_engram_profile(
                    kind="verify",
                    batch_size=b_n,
                    width=r_n,
                    hash_ms=_engram_hash_ms,
                    layer_ms=_engram_layer_ms,
                    forward_total_ms=(_time.perf_counter() - _fwd_t0) * 1000.0,
                    prefetch_enabled=prefetch is not None,
                )
        finally:
            _opt210.finish_forward()
        bfa = shareds[0].get("_batch_full_all") if has_trees else None
        if bfa is not None and direct_row_caches is not None and rcs:
            rcs[0][0]._mtp_batch_full_all = (bfa, {id(rc): idx_r for idx_r, rc in enumerate(rcs)})
        bws = shareds[0].get("_batch_win_split") if has_trees else None
        if bws is not None and direct_row_caches is not None and rcs:
            rcs[0][0]._mtp_batch_win_split = (
                bws,
                {id(rc): idx_r for idx_r, rc in enumerate(rcs)},
                shareds[0].get("_tree_r_offs_eff"),
                shareds[0].get("_tree_r_ns_eff"),
            )
        for rc in rcs:
            for item in rc:
                del item._mtp_verify_state
        if direct_row_caches is None:
            for i, item in enumerate(cache):
                item.adopt_rows([rcs[r][i] for r in range(b_n)])
                item.advance(r_n)
        else:
            for r_idx, rc in enumerate(rcs):
                adv_n = r_ns_l[r_idx] if r_ns_l is not None else r_n
                for item in rc:
                    if item.lengths is not None:
                        item.advance(adv_n)
        if capture:
            if _want_dfly_hidden:
                return logits, final_x
            if set(captured) != set(targets):
                raise ValueError("Incomplete DSpark target hidden capture")
            return logits, mx.concatenate([captured[i] for i in targets], axis=-1)
        return logits

    def _forward(
        self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs
    ):
        c = self._config
        cache = self.make_cache() if cache is None else cache
        stage = self._stage()
        skip_logits = bool(kwargs.get("skip_logits", False) or kwargs.get("skip_lm_head", False))
        # Native Metal 4.1 C++20/ObjC++ engine entry hook (single MTL4CommandBuffer, ZERO CB splits).
        # Handles text-only, multimodal (inputs_embeds + image_mask), DSpark prefill priming,
        # B=1/batched hidden tap capture, and B=1/batched MTP verification!
        native_eng = getattr(self, "_native_metal41_engine", None)
        if (
            native_eng is not None
            and getattr(native_eng, "has_loaded_weights", False)
            and self.pipeline_size == 1
        ):
            image_mask = kwargs.get("image_mask")
            if image_mask is None and inputs_embeds is not None and input_ids is not None:
                image_mask = input_ids == c.image_token_id
            multiseq_meta = kwargs.get("multiseq_meta")
            want_capture = bool(
                kwargs.get("return_dspark_hidden", False)
                or kwargs.get("return_hidden", False)
                or kwargs.get("capture_layer_ids") is not None
            )
            cap_ids = kwargs.get("capture_layer_ids")
            if want_capture and cap_ids is None:
                cap_ids = self._capture_targets()
            save_verify = bool(kwargs.get("_native_save_verify_state", False))
            if not save_verify and kwargs.get("mtp_verify_states") is not None:
                save_verify = int(input_ids.shape[1]) > 1
            extra_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "multiseq_meta",
                    "skip_logits",
                    "skip_lm_head",
                    "image_mask",
                    "return_dspark_hidden",
                    "return_hidden",
                    "capture_layer_ids",
                    "mtp_verify_states",
                    "_native_save_verify_state",
                    "_dspark_prime",
                    "_tree_parents",
                    "_tree_depths",
                    "_ced_prefill",
                )
            }
            if kwargs.get("_tree_parents") is not None or kwargs.get("_tree_depths") is not None:
                raise NotImplementedError(
                    "Tree speculative verification (_tree_parents/_tree_depths) is not supported on native Metal 4.1"
                )
            if save_verify:
                extra_kwargs["last_token_only"] = False
            if multiseq_meta is not None and hasattr(native_eng, "forward_multiseq_prefill"):
                return native_eng.forward_multiseq_prefill(
                    input_ids,
                    multiseq_meta,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    skip_logits=skip_logits,
                    image_mask=image_mask,
                    capture_dspark_taps=want_capture,
                    capture_layer_ids=cap_ids,
                    save_verify_state=save_verify,
                    **extra_kwargs,
                )
            if hasattr(native_eng, "forward"):
                return native_eng.forward(
                    input_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    skip_logits=skip_logits,
                    image_mask=image_mask,
                    capture_dspark_taps=want_capture,
                    capture_layer_ids=cap_ids,
                    save_verify_state=save_verify,
                    **extra_kwargs,
                )
        if len(cache) != len(stage):
            raise ValueError("DeepSeek V4.1 cache layer count mismatch")
        for i, item in enumerate(cache, self.start_idx):
            ratio = c.compress_ratios[i] if i in c.kv_source_layers else 0
            if item.compress_ratio is None:
                item.compress_ratio = ratio  # Upgrade a legacy full snapshot.
            elif item.compress_ratio != ratio:
                raise ValueError("DeepSeek V4.1 cache compression layout mismatch")
        if c.engram_layer_ids and self._hasher is None:
            raise ValueError(
                "DeepSeek V4.1 requires its tokenizer-derived Engram token map"
            )
        masks = cache[0].make_mask(input_ids.shape[1])
        capture = bool(kwargs.get("return_dspark_hidden", False))
        if self._batched_decode_ok(input_ids.shape, cache, masks, inputs_embeds, capture, kwargs):
            return self._forward_decode_batched(input_ids, cache, skip_logits, capture=capture)
        verify_rows = kwargs.get("mtp_verify_states")
        if verify_rows is not None and input_ids.shape[0] > 1:
            if not self._batched_verify_ok(input_ids, cache, masks, inputs_embeds, kwargs):
                raise ValueError("DeepSeek V4.1 cannot verify these requests together")
            return self._forward_verify_batched(
                input_ids,
                cache,
                verify_rows,
                capture,
                skip_logits,
                tree_parents=kwargs.get("_tree_parents"),
                tree_depths=kwargs.get("_tree_depths"),
            )
        if capture and input_ids.shape[0] != 1:
            raise ValueError(
                "DSpark target capture currently requires one unpadded row"
            )
        captured, replayed, skip_decoder = {}, None, False
        capture_len = 0
        _want_dfly_hidden = capture and getattr(self, "_dfly2", None) is not None
        dfly_final_hiddens = []
        engram_ids = list(c.engram_layer_ids)
        results, rows = [], [[] for _ in stage]
        any_stopped_early = False
        for row in range(input_ids.shape[0]):
            valid = (
                np.ones(input_ids.shape[1], bool)
                if masks is None
                else np.asarray(masks[row])
            )
            positions = np.flatnonzero(valid)
            if not len(positions):
                width = c.dim if skip_logits else c.vocab_size
                results.append(mx.zeros((1, input_ids.shape[1], width)))
                for i, item in enumerate(cache):
                    rows[i].append(item.extract(row))
                continue
            begin, end = int(positions[0]), int(positions[-1]) + 1
            capture_len = end - begin
            if capture and (begin != 0 or end != input_ids.shape[1]):
                raise ValueError("DSpark target capture requires an unpadded row")
            if end - begin != len(positions):
                raise ValueError("Prefill padding must be contiguous")
            rc = [item.extract(row) for item in cache]
            verify_states = kwargs.get("mtp_verify_states")
            ced_capture_tail = int(kwargs.get("ced_capture_tail") or 0)
            ced_chunk = (
                c.ced_prefill
                and kwargs.get("_ced_prefill", False)
                and verify_states is None
                and end - begin > c.window_size
            )
            if ced_capture_tail > 0 and ced_chunk and ced_capture_tail >= (end - begin):
                # Entire chunk lies inside the drafter's trailing capture window:
                # run decoder layers contiguously with no CED tail drop.
                ced_chunk = False
            mid = c.n_layers // 2 - self.start_idx
            # DSpark prompt priming reads the decoder target layers. When they all
            # follow the midpoint, a skipped chunk captures nothing (the next
            # chunk restarts the draft context) and a replay captures its window.
            targets = self._capture_targets()
            prime_decoder = bool(kwargs.get("_dspark_prime")) and bool(targets)
            prime_decoder = prime_decoder and min(targets) > c.n_layers // 2
            if 0 <= mid < len(rc) and rc[mid].has_pending():
                if ced_chunk:
                    # This chunk replaces every decoder window.
                    rc[mid].set_pending(None)
                else:
                    replayed = self._replay_decoder(rc, stage, mid, prime_decoder)
            if verify_states is not None:
                for item, state in zip(rc, verify_states):
                    item._mtp_verify_state = state
            start = rc[0].size()
            if any(item.size() != start for item in rc):
                raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
            ids = input_ids[row : row + 1, begin:end]
            explicit_img_mask = kwargs.get("image_mask")
            if explicit_img_mask is not None:
                image_mask = explicit_img_mask[row : row + 1, begin:end]
            elif inputs_embeds is not None:
                image_mask = ids == c.image_token_id
            else:
                image_mask = None
            skip_kv_update = bool(kwargs.get("skip_kv_update", False))
            stop_after_layer = kwargs.get("stop_after_layer")
            if stop_after_layer is not None:
                stop_after_layer = int(stop_after_layer)
                if stop_after_layer < 0 or stop_after_layer >= c.n_layers:
                    raise ValueError(
                        f"stop_after_layer {stop_after_layer} out of range [0, {c.n_layers - 1}]"
                    )
                if stop_after_layer < c.n_layers - 1 and not skip_kv_update:
                    raise ValueError(
                        f"NP-7 guard: stop_after_layer={stop_after_layer} (< {c.n_layers - 1}) requires skip_kv_update=True"
                    )
            if skip_kv_update and (end - begin) > 4096:
                raise ValueError(
                    f"NP-7 C1 guard: skip_kv_update=True requires chunk width <= 4096 (got {end - begin})"
                )
            engram_ovr_l1 = kwargs.get("engram_hist_override_l1")
            engram_ovr_l14 = kwargs.get("engram_hist_override_l14")
            h = (
                self.embed(ids)
                if inputs_embeds is None
                else inputs_embeds[row : row + 1, begin:end]
            )
            import time as _time
            from omlx import telemetry_opt210 as _opt210

            _row_len = end - begin
            _is_decode_or_verify = (
                inputs_embeds is None
                and input_ids.shape[0] == 1
                and 1 <= _row_len <= decode_fused.max_verify_rows()
            )
            _row_kind = "verify" if verify_states is not None else "standard"
            _prof = _is_decode_or_verify and _opt210.is_profile_mode()
            _fwd_t0 = _time.perf_counter() if _prof else 0.0
            _engram_hash_ms = 0.0
            _engram_layer_ms: dict[int, float] = {}
            if _is_decode_or_verify:
                _opt210.begin_forward(_row_kind, 1, _row_len)
            try:
                tree_parents = kwargs.get("_tree_parents")
                tree_depths = kwargs.get("_tree_depths")
                hashes, history = (None, None)
                hashes_by_ix: dict[int, object] = {}
                if self._hasher is not None:
                    _ht0 = _time.perf_counter() if _prof else 0.0
                    raw_h = rc[0][6]
                    prev_h_np = (
                        getattr(rc[0], "_engram_hist_np", None)
                        if getattr(rc[0], "_engram_hist_ref", None) is raw_h
                        else None
                    )
                    if prev_h_np is None and raw_h is not None:
                        prev_h_np = np.asarray(raw_h, dtype=np.int64)
                    ids_np_1 = np.asarray(ids, dtype=np.int64)
                    if tree_parents is not None:
                        hashes = self._hasher.hash_tree(ids_np_1, tree_parents, prev_h_np)
                        history = None
                    else:
                        hashes, history = self._hasher(ids_np_1, prev_h_np, image_mask)
                        if skip_kv_update:
                            history = None
                        if engram_ovr_l1 is not None:
                            h_l1, _ = self._hasher(
                                ids_np_1, np.asarray(engram_ovr_l1, dtype=np.int64), image_mask
                            )
                            hashes_by_ix[0] = h_l1
                        if engram_ovr_l14 is not None:
                            h_l14, _ = self._hasher(
                                ids_np_1, np.asarray(engram_ovr_l14, dtype=np.int64), image_mask
                            )
                            hashes_by_ix[1] = h_l14
                    rc[0]._verify_engram_ctx = (ids_np_1, prev_h_np)
                    if _prof:
                        _engram_hash_ms = (_time.perf_counter() - _ht0) * 1000.0
                prefetch = (
                    None
                    if (_prof and _opt210.engram_no_prefetch())
                    else getattr(self, "_engram_prefetch", None)
                )
                # A fully lazy prefill loop pins every intermediate until the logits
                # eval (+14.5GB per 2048-token chunk). Prefill bounds that under a
                # bounded pool: each layer is submitted, then the previous layer is
                # waited on, so the CPU builds layer k+1 while the GPU runs layer k
                # and at most two layers' intermediates are alive. Decode/verify
                # widths are only submitted (async_eval).
                prefill_backpressure = end - begin >= 256
                lagged = None
                with (
                    _prefill_cache_scope() if prefill_backpressure else nullcontext(),
                    prefetch.forward() if prefetch is not None else nullcontext(),
                ):
                    first = self._next_engram(stage, -1)
                    if prefetch is not None and first is not None and hashes is not None:
                        prefetch.submit(
                            self.layers[first].engram.embed,
                            hashes[:, :, engram_ids.index(first)],
                        )
                    h = mx.repeat(h[..., None, :], c.hc_mult, -2)
                    pre = mx.broadcast_to(
                        (mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1]
                    )
                    # A prefill helper ran the layers before this stage on another Mac.
                    stage_input = kwargs.get("_stage_input")
                    if stage_input is not None:
                        h, pre = stage_input["h"], stage_input["pre"]
                    elif self.pipeline_rank < self.pipeline_size - 1:
                        h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
                    shared = {} if stage_input is None else dict(stage_input["shared"])
                    # An MTP verify block runs through the fused decode kernels token-exactly
                    # (decode_fused.decode_block_verify: each token gets its single-token decode
                    # result, so speculation cannot change greedy output) when every layer has them.
                    if (
                        verify_states is not None
                        and inputs_embeds is None
                        and 1 <= end - begin <= decode_fused.max_verify_rows()
                        and all(decode_fused.supported(layer, c) for _, layer in stage)
                    ):
                        shared["_verify_rows"] = True
                        if tree_parents is not None and tree_depths is not None:
                            shared["_tree_spec"] = decode_fused.build_tree_spec(
                                tree_parents, tree_depths, c.window_size
                            )
                    # Only cache-only scheduler calls may omit decoder logits. A short
                    # contiguous suffix retains its existing window rather than
                    # pretending that a full replay window was present in this chunk.
                    lossless_ced_plan = self._resolve_lossless_ced_plan(
                        start=start,
                        chunk_len=end - begin,
                        skip_logits=skip_logits,
                        last_token_only=bool(kwargs.get("last_token_only", False)),
                        capture=capture,
                        verify_states=verify_states,
                        stage=stage,
                        kwargs=kwargs,
                    )
                    self._last_lossless_ced_info = lossless_ced_plan
                    lossless_ced_active = bool(lossless_ced_plan["active"])
                    lossless_ced_skipped_out = False
                    if lossless_ced_active:
                        ced_chunk = False
                    ced_tail = (
                        max(c.window_size, min(end - begin, ced_capture_tail))
                        if ced_chunk
                        else None
                    )
                    ced_mid = c.n_layers // 2
                    # The next CED chunk replays the decoder layers from its own tail, so a
                    # cache-only chunk followed by one stops at the midpoint. It keeps the
                    # midpoint output of its window for a forward that needs the windows.
                    skip_decoder = (
                        ced_tail is not None
                        and ced_capture_tail <= 0
                        and (not capture or prime_decoder)
                        and image_mask is None
                        and self.pipeline_size == 1
                        and stage[0][1]._tensor_group is None
                        and int(kwargs.get("next_prefill_tokens") or 0) > c.window_size
                    )
                    _verify_cross_hc = (
                        decode_fused.cross_layer_hc_enabled()
                        and not bool(getattr(c, "opt_in_moe_k5_unnorm", False))
                        and bool(shared.get("_verify_rows"))
                        and ced_tail is None
                        and not lossless_ced_active
                        and image_mask is None
                        and not skip_decoder
                        and (end - begin) >= 2
                    )
                    _r1_cross_hc = (
                        decode_fused.cross_layer_hc_enabled()
                        and not bool(getattr(c, "opt_in_moe_k5_unnorm", False))
                        and not bool(shared.get("_verify_rows"))
                        and ced_tail is None
                        and not lossless_ced_active
                        and image_mask is None
                        and not skip_decoder
                        and (end - begin) == 1
                    )
                    _prev_hc = None
                    _w0p3v2_prefill = (
                        ced_tail is None
                        and not skip_decoder
                        and not _verify_cross_hc
                        and not _r1_cross_hc
                        and not c.a8_prefill
                        and (end - begin) >= 2
                        and self.pipeline_size == 1
                        and stage[0][1]._tensor_group is None
                        and w0p3v2_supported(h, stage[0][1].hc_attn_fn, stage[0][1].attn_norm.weight)
                    )
                    _prev_hc_prefill = None
                    stopped_early_layer = False
                    for j, (i, layer) in enumerate(stage):
                        if "engram" in layer:
                            if _prev_hc_prefill is not None:
                                h = hc_post(_prev_hc_prefill[0], h, _prev_hc_prefill[1], _prev_hc_prefill[2])
                                _prev_hc_prefill = None
                            ix = engram_ids.index(i)
                            layer_hashes = hashes_by_ix.get(ix, hashes)
                            if _prof:
                                mx.eval(h, pre)
                                _et0 = _time.perf_counter()
                                h = layer.engram(h, layer_hashes[:, :, ix], image_mask)
                                mx.eval(h)
                                _engram_layer_ms[int(i)] = (_time.perf_counter() - _et0) * 1000.0
                            else:
                                if prefetch is not None:
                                    mx.async_eval(h, pre)
                                h = layer.engram(h, layer_hashes[:, :, ix], image_mask)
                            following = self._next_engram(stage, i)
                            if prefetch is not None and following is not None:
                                f_ix = engram_ids.index(following)
                                f_hashes = hashes_by_ix.get(f_ix, hashes)
                                prefetch.submit(
                                    self.layers[following].engram.embed,
                                    f_hashes[:, :, f_ix],
                                )
                        if lossless_ced_active and i >= ced_mid:
                            a_l = lossless_ced_plan["a_len"][i]
                            a_s = lossless_ced_plan["a_start"][i]
                            p_lim = lossless_ced_plan["prior_limit"][i]
                            if i == ced_mid:
                                if a_l == (end - begin):
                                    # Full-tail chunk: normal L20 layer() handles fused L19 hc_post + KV + attn in 1 pass!
                                    pass
                                else:
                                    # Prefix or straddling chunk: populate 100% of global L20 KV + idx keys across ALL chunk tokens.
                                    h = layer.prefill_kv_only(
                                        h,
                                        pre,
                                        rc[j],
                                        shared,
                                        start,
                                        use_w0p3v2=_w0p3v2_prefill,
                                        prev_hc=_prev_hc_prefill,
                                        skip_kv_update=skip_kv_update,
                                    )
                                    _prev_hc_prefill = None
                            elif _prev_hc_prefill is not None and (
                                a_l == 0
                                or lossless_ced_skipped_out
                                or h.shape[1] > a_l
                                or not (_w0p3v2_prefill and a_l >= 2)
                                or (capture and i in targets)
                            ):
                                h = hc_post(_prev_hc_prefill[0], h, _prev_hc_prefill[1], _prev_hc_prefill[2])
                                _prev_hc_prefill = None
                            if a_l == 0 or lossless_ced_skipped_out:
                                if not skip_kv_update:
                                    rc[j][1] = None
                                lossless_ced_skipped_out = True
                            else:
                                if h.shape[1] > a_l:
                                    h = h[:, -a_l:]
                                    pre = pre[:, -a_l:]
                                    if image_mask is not None:
                                        image_mask = image_mask[:, -a_l:]
                                    if "idx" in shared and shared["idx"] is not None and shared["idx"].shape[1] > a_l:
                                        shared["idx"] = shared["idx"][:, -a_l:]
                                    if "candidates" in shared and shared["candidates"] is not None and shared["candidates"].shape[1] > a_l:
                                        shared["candidates"] = shared["candidates"][:, -a_l:]
                                if p_lim == 0:
                                    rc[j][1] = None
                                if capture and i in targets:
                                    if _prev_hc_prefill is not None:
                                        h = hc_post(_prev_hc_prefill[0], h, _prev_hc_prefill[1], _prev_hc_prefill[2])
                                        _prev_hc_prefill = None
                                    captured[i] = mx.mean(h, axis=2)
                                next_keep = None
                                if lossless_ced_plan["wedge"]:
                                    if i + 1 < c.n_layers:
                                        next_keep = lossless_ced_plan["a_len"][i + 1]
                                    elif (
                                        i == c.n_layers - 1
                                        and not skip_logits
                                        and bool(kwargs.get("last_token_only", False))
                                        and not capture
                                        and not kwargs.get("return_hidden", False)
                                        and not kwargs.get("return_final_hidden", False)
                                        and kwargs.get("_stage_capture") is None
                                    ):
                                        next_keep = 1
                                is_last_layer = (j == len(stage) - 1) and (i == c.n_layers - 1)
                                skip_final_post = bool(
                                    is_last_layer
                                    and skip_logits
                                    and not capture
                                    and not kwargs.get("return_hidden", False)
                                    and not kwargs.get("return_final_hidden", False)
                                    and kwargs.get("_stage_capture") is None
                                )
                                use_w0_l = bool(_w0p3v2_prefill and a_l >= 2)
                                can_defer_ced = bool(
                                    use_w0_l
                                    and not is_last_layer
                                    and not lossless_ced_plan["wedge"]
                                    and not (capture and stage[j + 1][0] in targets)
                                )
                                if can_defer_ced:
                                    h, pre, _prev_hc_prefill = layer(
                                        h,
                                        pre,
                                        rc[j],
                                        shared,
                                        a_s,
                                        image_mask,
                                        prev_hc=_prev_hc_prefill,
                                        defer_hc_post=True,
                                        skip_final_post=False,
                                        use_w0p3v2=True,
                                        skip_kv_update=skip_kv_update,
                                        skip_global_kv_update=bool(i == ced_mid and a_l < (end - begin)),
                                        prior_window_limit=p_lim,
                                        post_attn_keep_tail=next_keep,
                                        is_prefill=True,
                                        is_verify=False,
                                    )
                                else:
                                    h, pre = layer(
                                        h,
                                        pre,
                                        rc[j],
                                        shared,
                                        a_s,
                                        image_mask,
                                        prev_hc=_prev_hc_prefill,
                                        defer_hc_post=False,
                                        skip_final_post=skip_final_post,
                                        use_w0p3v2=use_w0_l,
                                        skip_kv_update=skip_kv_update,
                                        skip_global_kv_update=bool(i == ced_mid and a_l < (end - begin)),
                                        prior_window_limit=p_lim,
                                        post_attn_keep_tail=next_keep,
                                        is_prefill=True,
                                        is_verify=False,
                                    )
                                    _prev_hc_prefill = None
                                if next_keep is not None and next_keep <= 0:
                                    lossless_ced_skipped_out = True
                        else:
                            if (
                                capture
                                and i in targets
                                and not (skip_decoder and i > ced_mid)
                            ):
                                if _prev_hc_prefill is not None:
                                    h = hc_post(_prev_hc_prefill[0], h, _prev_hc_prefill[1], _prev_hc_prefill[2])
                                    _prev_hc_prefill = None
                                captured[i] = mx.mean(h, axis=2)
                            query_start = start
                            if ced_tail is not None and i > ced_mid:
                                # The midpoint layer already advanced h to the tail.
                                query_start = start + end - begin - ced_tail
                            if skip_decoder and i > ced_mid:
                                rc[j][1] = None
                            elif _verify_cross_hc and getattr(rc[j], "_mtp_verify_state", None) is not None:
                                can_defer = (
                                    j + 1 < len(stage)
                                    and "engram" not in stage[j + 1][1]
                                    and not (capture and stage[j + 1][0] in targets)
                                    and getattr(rc[j + 1], "_mtp_verify_state", None) is not None
                                )
                                if can_defer:
                                    h, pre, _prev_hc = decode_fused.decode_block_verify(
                                        layer, h, pre, rc[j], shared, query_start, c,
                                        prev_hc=_prev_hc, defer_hc_post=True,
                                    )
                                else:
                                    h, pre = decode_fused.decode_block_verify(
                                        layer, h, pre, rc[j], shared, query_start, c,
                                        prev_hc=_prev_hc, defer_hc_post=False,
                                    )
                                    _prev_hc = None
                            elif (
                                _r1_cross_hc
                                and decode_fused.supported(layer, c)
                                and rc[j] is not None
                                and not bool(shared.get("_verify_rows"))
                            ):
                                can_defer = (
                                    j + 1 < len(stage)
                                    and "engram" not in stage[j + 1][1]
                                    and not (capture and stage[j + 1][0] in targets)
                                    and decode_fused.supported(stage[j + 1][1], c)
                                )
                                if can_defer:
                                    h, pre, _prev_hc = decode_fused.decode_block(
                                        layer, h, pre, rc[j], shared, query_start, c,
                                        prev_hc=_prev_hc, defer_hc_post=True,
                                    )
                                else:
                                    h, pre = decode_fused.decode_block(
                                        layer, h, pre, rc[j], shared, query_start, c,
                                        prev_hc=_prev_hc, defer_hc_post=False,
                                    )
                                    _prev_hc = None
                            elif _w0p3v2_prefill:
                                is_last_layer = (j == len(stage) - 1) and (i == c.n_layers - 1)
                                skip_final_post = bool(
                                    is_last_layer
                                    and skip_logits
                                    and not capture
                                    and not kwargs.get("return_hidden", False)
                                    and not kwargs.get("return_final_hidden", False)
                                    and kwargs.get("_stage_capture") is None
                                )
                                can_defer_pref = (
                                    not is_last_layer
                                    and j + 1 < len(stage)
                                    and "engram" not in stage[j + 1][1]
                                    and not (capture and stage[j + 1][0] in targets)
                                )
                                if can_defer_pref:
                                    h, pre, _prev_hc_prefill = layer(
                                        h,
                                        pre,
                                        rc[j],
                                        shared,
                                        query_start,
                                        image_mask,
                                        prev_hc=_prev_hc_prefill,
                                        defer_hc_post=True,
                                        skip_final_post=False,
                                        use_w0p3v2=True,
                                        is_prefill=True,
                                        is_verify=bool(verify_states is not None or shared.get("_verify_rows")),
                                        skip_kv_update=skip_kv_update,
                                    )
                                else:
                                    h, pre = layer(
                                        h,
                                        pre,
                                        rc[j],
                                        shared,
                                        query_start,
                                        image_mask,
                                        prev_hc=_prev_hc_prefill,
                                        defer_hc_post=False,
                                        skip_final_post=skip_final_post,
                                        use_w0p3v2=True,
                                        is_prefill=True,
                                        is_verify=bool(verify_states is not None or shared.get("_verify_rows")),
                                        skip_kv_update=skip_kv_update,
                                    )
                                    _prev_hc_prefill = None
                            else:
                                _is_verify_step = bool(verify_states is not None or shared.get("_verify_rows"))
                                _is_prefill_step = bool(
                                    (end - begin) > 1
                                    or ced_tail is not None
                                    or lossless_ced_active
                                    or start == 0
                                    or _is_verify_step
                                )
                                h, pre = layer(
                                    h,
                                    pre,
                                    rc[j],
                                    shared,
                                    query_start,
                                    image_mask,
                                    ced_tail=ced_tail if i >= ced_mid else None,
                                    is_prefill=_is_prefill_step,
                                    is_verify=_is_verify_step,
                                    skip_kv_update=skip_kv_update,
                                )
                            if skip_decoder and i == ced_mid:
                                rc[j].set_pending(
                                    (
                                        h,
                                        pre,
                                        shared["idx"],
                                        shared.get("candidates", mx.zeros((1, 0, 0), mx.int32)),
                                    )
                                )
                        if prefill_backpressure:
                            if _prev_hc_prefill is not None:
                                mx.async_eval(h, pre, *_prev_hc_prefill)
                            else:
                                mx.async_eval(h, pre)
                            if lagged is not None:
                                mx.eval(*lagged)
                            lagged = (h, pre, *_prev_hc_prefill) if _prev_hc_prefill is not None else (h, pre)
                        else:
                            if _prev_hc is not None:
                                mx.async_eval(h, pre, *_prev_hc)
                            elif _prev_hc_prefill is not None:
                                mx.async_eval(h, pre, *_prev_hc_prefill)
                            else:
                                mx.async_eval(h, pre)
                        if not skip_kv_update:
                            rc[j][0] = mx.array([start + end - begin], mx.int32)
                            if history is not None and j == 0:
                                h_arr = mx.array(history, mx.int64)
                                rc[j][6] = h_arr
                                rc[j]._engram_hist_np = history
                                rc[j]._engram_hist_ref = h_arr
                            for slot in range(1, 7):
                                if rc[j][slot] is None:
                                    width = c.index_head_dim if slot == 3 else c.head_dim
                                    empty = mx.zeros((1, 0, width), h.dtype)
                                    if slot == 1:
                                        empty = pack_activation(empty)
                                    elif slot == 2:
                                        empty = pack_activation(empty, 4, 16, True)
                                    elif slot == 3:
                                        empty = pack_activation(empty, 4)
                                    rc[j][slot] = (
                                        mx.zeros((1, 0), mx.int64) if slot == 6 else empty
                                    )
                        rows[j].append(rc[j])
                        if stop_after_layer is not None and i == stop_after_layer:
                            if _prev_hc_prefill is not None:
                                h = hc_post(_prev_hc_prefill[0], h, _prev_hc_prefill[1], _prev_hc_prefill[2])
                                _prev_hc_prefill = None
                            stopped_early_layer = (i < c.n_layers - 1)
                            if stopped_early_layer:
                                any_stopped_early = True
                            break
                stage_capture = kwargs.get("_stage_capture")
                if stage_capture is not None:
                    stage_capture.update(h=h, pre=pre, shared=shared)
                safe_last_tok = self._safe_last_token_only(
                    requested=bool(kwargs.get("last_token_only", False)),
                    skip_logits=skip_logits,
                    capture=capture,
                    verify_states=verify_states,
                    begin=begin,
                    end=end,
                    seq_width=input_ids.shape[1],
                    kwargs=kwargs,
                )
                if skip_decoder or lossless_ced_skipped_out or stopped_early_layer:
                    # Cache-only: a skipped chunk has no decoder output to project.
                    width = c.dim if skip_logits else c.vocab_size
                    if lossless_ced_skipped_out and kwargs.get("last_token_only", False):
                        safe_last_tok = True
                        out_len = 1
                    else:
                        out_len = (end - begin) if lossless_ced_skipped_out else h.shape[1]
                    logits = mx.zeros((1, out_len, width), h.dtype)
                elif _want_dfly_hidden:
                    logits, final_x = self._stage_output(
                        h, pre, skip_logits, return_final_hidden=True
                    )
                    dfly_final_hiddens.append(final_x)
                elif safe_last_tok or (
                    lossless_ced_active
                    and lossless_ced_plan["wedge"]
                    and not skip_logits
                    and bool(kwargs.get("last_token_only", False))
                ):
                    safe_last_tok = True
                    logits = self._stage_output(h[:, -1:], pre[:, -1:], skip_logits)
                else:
                    logits = self._stage_output(h, pre, skip_logits)
                if _prof:
                    mx.eval(logits)
                    _opt210.record_engram_profile(
                        kind=_row_kind,
                        batch_size=1,
                        width=_row_len,
                        hash_ms=_engram_hash_ms,
                        layer_ms=_engram_layer_ms,
                        forward_total_ms=(_time.perf_counter() - _fwd_t0) * 1000.0,
                        prefetch_enabled=prefetch is not None,
                    )
            finally:
                if _is_decode_or_verify:
                    _opt210.finish_forward()
            # The scheduler discards this tail-only result. Ordinary forward
            # calls still return real logits for every input token.
            if safe_last_tok:
                results.append(logits)
            else:
                results.append(
                    mx.pad(
                        logits,
                        [
                            (0, 0),
                            (begin, input_ids.shape[1] - end),
                            (0, 0),
                        ],
                    )
                )
        for i, item in enumerate(cache):
            # Rows ran in place on the copies extract() handed out; a batch keeps them as
            # rows rather than re-concatenating every slot of every layer each step.
            if rows[i] and not skip_kv_update:
                item.adopt_rows(rows[i])
            if not skip_kv_update and not any_stopped_early:
                item.advance(input_ids.shape[1])
        width = max(row.shape[1] for row in results)
        results = [
            row
            if row.shape[1] == width
            else mx.pad(row, [(0, 0), (width - row.shape[1], 0), (0, 0)])
            for row in results
        ]
        logits = mx.concatenate(results, 0)
        if capture:
            if skip_decoder or lossless_ced_skipped_out or any_stopped_early:
                return logits, None
            if _want_dfly_hidden:
                return logits, mx.concatenate(dfly_final_hiddens, 0)
            if not targets or set(captured) != set(targets):
                raise ValueError("Incomplete DSpark target hidden capture")
            eff_cap_len = min(capture_len, *(int(captured[i].shape[1]) for i in targets))
            hidden = mx.concatenate(
                [captured[i][:, -eff_cap_len:] for i in targets],
                axis=-1,
            )
            if replayed:
                # The replayed window directly precedes this forward's rows.
                before = [replayed[i] for i in targets]
                hidden = mx.concatenate([mx.concatenate(before, -1), hidden], 1)
            return logits, hidden
        return logits
