# SPDX-License-Identifier: Apache-2.0
"""DSpine draft model: backbone, target-context attention and head access.

Ported from Tencent DSpine ``dspine_mlx/dspine_mlx/model.py`` and
``dspine_mlx/target.py:HeadAccess`` (Copyright (C) 2026 Tencent,
Apache-2.0).

Two forward paths share one set of parameters:

``__call__``
    The reference path. Context is handed in as target features and the
    block attention rebuilds the context K/V each call (bounded by the
    checkpoint's sliding window). Used by the parity tests and by any caller
    that drafts once from a materialised context.

``block_forward``
    The streaming path a serving drafter needs. Context K/V live in a bounded
    per-layer ring keyed by absolute position, so a request can draft for
    hours without the context cache growing. The attention math, the bridge
    threading and the BF16 rounding points are identical to ``__call__`` — a
    ring that holds the whole context reproduces it.

``DraftAttention.causal`` is set explicitly to ``True``. A DSpine block must
be causal: position ``j``'s write reads position ``j-1``'s gate, and the
refinement tail inverts that write assuming every earlier position is
visible. Any code path that infers causality from an attribute on the
attention module therefore sees the truth.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3 import MLP
from mlx_lm.models.rope_utils import initialize_rope

from .bridge import DSpineCodeBridge
from .config import DraftConfig, load_draft_config, resolve_draft_path

__all__ = [
    "DSpineDraftModel",
    "DraftAttention",
    "DraftDecoderLayer",
    "HeadAccess",
    "load_dspine_model",
]

# Config-time version scalars: validated at load, never model parameters.
_VERSION_KEYS = ("draft_block_causal_version", "last_write_refine_version")


class DraftAttention(nn.Module):
    """Qwen3-style attention over target context plus the draft block.

    Context K/V are computed from the shared fc-projected target features;
    block K/V are transient. DSpine requires causal attention inside the block
    while every context row stays visible, hence ``causal = True``.
    """

    def __init__(self, cfg: DraftConfig):
        super().__init__()
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.scale = self.head_dim**-0.5
        dim = int(cfg.hidden_size)
        # Explicit: a DSpine block is always causal (see module docstring).
        self.causal = True

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        # None = full attention. Otherwise a query at absolute position p sees
        # keys p-window+1 .. p (Qwen3.8-27B-DSpine-b16: 8192).
        self.window = cfg.sliding_window

    # --- building blocks ---------------------------------------------------

    def _heads(self, x: mx.array, proj: nn.Linear, norm, rope, offset: int):
        """Project, per-head norm and RoPE one [B,n,D] tensor."""
        B, S, _ = x.shape
        out = proj(x)
        out = norm(out.reshape(B, S, -1, self.head_dim)).transpose(0, 2, 1, 3)
        return rope(out, offset=offset)

    def context_kv(self, x_ctx: mx.array, rope, base: int):
        """Context K/V after k-norm and RoPE at absolute ``base``.

        Returns ``(keys, values)`` of shape ``[B, n_kv, S, D]``.
        """
        B, S, _ = x_ctx.shape
        ctx_keys = self.k_proj(x_ctx)
        ctx_values = self.v_proj(x_ctx)
        ctx_keys = self.k_norm(
            ctx_keys.reshape(B, S, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        ctx_values = ctx_values.reshape(
            B, S, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        return rope(ctx_keys, offset=base), ctx_values

    def block_qkv(self, x: mx.array, rope, offset: int):
        B, L, _ = x.shape
        queries = self.q_norm(
            self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        prop_keys = self.k_norm(
            self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        prop_values = self.v_proj(x).reshape(
            B, L, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        return (
            rope(queries, offset=offset),
            rope(prop_keys, offset=offset),
            prop_values,
        )

    def attend(self, queries, keys, values):
        out = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask="causal" if self.causal else None,
        )
        B, _, L, _ = out.shape
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    def attend_masked(self, queries, keys, values, mask):
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        B, _, L, _ = out.shape
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    # --- reference path ----------------------------------------------------

    def __call__(self, x, x_ctx, rope, cache: KVCache | None = None):
        B, L, _ = x.shape
        S = 0 if x_ctx is None else x_ctx.shape[1]

        queries = self.q_proj(x)
        prop_keys = self.k_proj(x)
        prop_values = self.v_proj(x)

        queries = self.q_norm(
            queries.reshape(B, L, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        prop_keys = self.k_norm(
            prop_keys.reshape(B, L, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        prop_values = prop_values.reshape(
            B, L, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)

        if cache is not None:
            offset = cache.offset
            queries = rope(queries, offset=offset + S)
            prop_keys = rope(prop_keys, offset=offset + S)
            if S > 0:
                ctx_keys, ctx_values = self.context_kv(x_ctx, rope, offset)
                keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
            elif cache.keys is None:
                keys = prop_keys
                values = prop_values
            else:
                keys = cache.keys[:, :, :offset, :]
                values = cache.values[:, :, :offset, :]
        else:
            if x_ctx is None:
                raise ValueError(
                    "DraftAttention needs target context or a prefilled cache"
                )
            ctx_keys, ctx_values = self.context_kv(x_ctx, rope, 0)
            queries = rope(queries)
            prop_keys = rope(prop_keys)
            keys, values = ctx_keys, ctx_values

        # Context keys sit at positions 0..K-L-1, the block at K-L..K-1.
        K = keys.shape[2] + L
        W = self.window
        if W is None or K <= W:
            keys = mx.concatenate([keys, prop_keys], axis=2)
            values = mx.concatenate([values, prop_values], axis=2)
            mask = "causal"
        else:
            # Slice before concatenating so a long context cache is not
            # copied every round; keys older than the window are never seen.
            q0 = K - L
            start = max(0, q0 - (W - 1))
            keys = mx.concatenate([keys[:, :, start:, :], prop_keys], axis=2)
            values = mx.concatenate([values[:, :, start:, :], prop_values], axis=2)
            kpos = mx.arange(start, K)[None, :]
            qpos = mx.arange(q0, K)[:, None]
            mask = (kpos <= qpos) & (kpos > qpos - W)

        output = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)

    def append_context(self, x_ctx, rope, cache: KVCache) -> None:
        """Append target-context K/V to ``cache`` without drafting a block."""
        if x_ctx is None or x_ctx.shape[1] == 0:
            return
        ctx_keys, ctx_values = self.context_kv(x_ctx, rope, cache.offset)
        cache.update_and_fetch(ctx_keys, ctx_values)


class DraftDecoderLayer(nn.Module):
    def __init__(self, cfg: DraftConfig):
        super().__init__()
        self.self_attn = DraftAttention(cfg)
        self.mlp = MLP(int(cfg.hidden_size), int(cfg.intermediate_size))
        self.input_layernorm = nn.RMSNorm(
            int(cfg.hidden_size), eps=cfg.rms_norm_eps
        )
        self.post_attention_layernorm = nn.RMSNorm(
            int(cfg.hidden_size), eps=cfg.rms_norm_eps
        )

    def __call__(self, x_normed, residual, x_ctx, rope, cache=None):
        # ``x_normed`` is the layer input already normalized (layer 0 by its
        # own input_layernorm, later layers by the fused bridge write).
        attn_out = self.self_attn(x_normed, x_ctx, rope, cache)
        h = residual + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(h))
        return h + mlp_out


class HeadAccess:
    """Uniform dense / quantized access to the target LM head.

    ``rows`` and ``rows_range`` return dense BF16 rows, used by the DSpine
    refinement tail; ``matmul`` runs the pass-1 logits with the head's native
    quantized kernel.
    """

    def __init__(self, lm_head: nn.Module):
        self.module = lm_head
        self._native_adapter = None
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            if (
                callable(getattr(lm_head, "matmul", None))
                and callable(getattr(lm_head, "rows", None))
                and callable(getattr(lm_head, "rows_range", None))
            ):
                self._native_adapter = lm_head
                self.weight = None
                self.quantized = False
                self.vocab_size = int(getattr(lm_head, "vocab_size", 0))
                self.hidden_size = int(getattr(lm_head, "hidden_size", 0))
                return
            raise AttributeError(
                f"{type(lm_head).__name__} has no .weight to read a vocabulary head from"
            )
        self.weight = weight
        self.quantized = hasattr(lm_head, "scales")
        if self.quantized:
            self.scales = lm_head.scales
            self.biases = getattr(lm_head, "biases", None)
            self.group_size = int(lm_head.group_size)
            self.bits = int(lm_head.bits)
            mode = getattr(lm_head, "mode", "affine")
            self.mode = mode if isinstance(mode, str) else str(mode)
            self.vocab_size = int(self.weight.shape[0])
            self.hidden_size = int(self.scales.shape[1]) * self.group_size
        else:
            self.vocab_size, self.hidden_size = (int(x) for x in self.weight.shape)
            if self.weight.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                raise ValueError(
                    f"unsupported target lm_head dtype {self.weight.dtype}"
                )

    def rows(self, ids: mx.array) -> mx.array:
        if self._native_adapter is not None:
            return self._native_adapter.rows(ids)
        if not self.quantized:
            return self.weight[ids]
        biases = None if self.biases is None else self.biases[ids]
        return mx.dequantize(
            self.weight[ids],
            self.scales[ids],
            biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            dtype=mx.bfloat16,
        )

    def rows_range(self, start: int, end: int) -> mx.array:
        if self._native_adapter is not None:
            return self._native_adapter.rows_range(start, end)
        if not self.quantized:
            return self.weight[start:end]
        biases = None if self.biases is None else self.biases[start:end]
        return mx.dequantize(
            self.weight[start:end],
            self.scales[start:end],
            biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            dtype=mx.bfloat16,
        )

    def matmul(self, x: mx.array) -> mx.array:
        if self._native_adapter is not None:
            return self._native_adapter.matmul(x)
        if not self.quantized:
            return mx.matmul(x, self.weight.T)
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )


def _find_embed(target_model: Any):
    """Locate the target's token embedding (mlx-lm, mlx-vlm and V4.1 shapes)."""
    language_model = getattr(target_model, "language_model", None)
    candidates = []
    if language_model is not None:
        candidates.append((language_model, "embed"))
        candidates.append((language_model, "embed_tokens"))
        inner = getattr(language_model, "model", None)
        if inner is not None:
            candidates.append((inner, "embed_tokens"))
            candidates.append((inner, "embed"))
    inner = getattr(target_model, "model", None)
    if inner is not None:
        candidates.append((inner, "embed_tokens"))
        candidates.append((inner, "embed"))
    candidates.append((target_model, "embed_tokens"))
    candidates.append((target_model, "embed"))
    for owner, name in candidates:
        embed = getattr(owner, name, None)
        if embed is not None and (hasattr(embed, "weight") or callable(embed)):
            return embed
    raise AttributeError(
        f"Cannot find a token embedding on {type(target_model).__name__}"
    )


def _find_head(target_model: Any):
    """Locate the target's vocabulary head (mlx-lm and DeepSeek-V4.1 shapes)."""
    language_model = getattr(target_model, "language_model", None)
    candidates = []
    if language_model is not None:
        candidates.append((language_model, "head"))
        candidates.append((language_model, "lm_head"))
        inner = getattr(language_model, "model", None)
        if inner is not None:
            candidates.append((inner, "lm_head"))
            candidates.append((inner, "head"))
    candidates.append((target_model, "lm_head"))
    candidates.append((target_model, "head"))
    inner = getattr(target_model, "model", None)
    if inner is not None:
        candidates.append((inner, "lm_head"))
        candidates.append((inner, "head"))
    for owner, name in candidates:
        head = getattr(owner, name, None)
        if head is not None and hasattr(head, "weight"):
            return head
    raise AttributeError(
        f"Cannot find a vocabulary head on {type(target_model).__name__}"
    )


class DSpineDraftModel(nn.Module):
    """DFlash-style block draft plus the DSpine code bridge.

    ``__call__`` returns ``(final_normed_block_hidden, stash)``. The
    refinement tail turns rows 1..T-1 into proposals and uses ``stash`` — the
    last write's pre-write raw / rms / packed state.
    """

    def __init__(self, cfg: DraftConfig):
        super().__init__()
        self.config = cfg
        self.hidden_size = int(cfg.hidden_size)
        self.vocab_size = int(cfg.vocab_size)
        self.block_size = int(cfg.block_size)
        self.trained_block_size = int(cfg.trained_block_size)
        self.head_topk = int(cfg.head_topk)
        self.mask_token_id = int(cfg.mask_token_id)
        self.target_layer_ids = tuple(cfg.target_layer_ids)

        self.fc = nn.Linear(int(cfg.concat_size), self.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DraftDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self.selected_prefix_bridge = DSpineCodeBridge(cfg)
        self.rope = initialize_rope(
            int(cfg.head_dim),
            base=float(cfg.rope_theta),
            traditional=False,
            scaling_config=None,
            max_position_embeddings=int(cfg.max_position_embeddings),
        )
        # Underscore-prefixed: borrowed from the target, never a parameter.
        self._embed_tokens: nn.Module | None = None
        self._head: HeadAccess | None = None

    # --- target binding ----------------------------------------------------

    def bind(self, target_model) -> "DSpineDraftModel":
        """Borrow the target's token embedding and vocabulary head.

        Supports the mlx-lm layout (``embed_tokens`` / ``lm_head``) and
        DeepSeek-V4.1's mlx-vlm layout (``language_model.embed`` /
        ``language_model.head``).
        """
        self._embed_tokens = _find_embed(target_model)
        self._head = HeadAccess(_find_head(target_model))
        return self

    @property
    def head(self) -> HeadAccess:
        if self._head is None:
            raise RuntimeError("Call bind(target_model) before reading the head")
        return self._head

    @property
    def embed_tokens(self) -> nn.Module:
        if self._embed_tokens is None:
            raise RuntimeError("Call bind(target_model) before embedding a block")
        return self._embed_tokens

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.layers]

    def set_block_size(self, block_size: int) -> None:
        self.config.validate_served_block_size(block_size)
        self.block_size = int(block_size)
        self.selected_prefix_bridge.set_block_size(block_size)

    def project_context(self, target_hidden: mx.array) -> mx.array:
        """Project concatenated target taps into draft width: ``hidden_norm(fc(x))``."""
        return self.hidden_norm(self.fc(target_hidden))

    @property
    def num_parameters(self) -> int:
        return sum(p.size for _, p in tree_flatten(self.parameters()))

    # --- reference forward -------------------------------------------------

    def __call__(self, target_hidden, block_ids, caches=None):
        if self._embed_tokens is None:
            raise RuntimeError("Call bind(target_model) before the draft forward")
        B, T = block_ids.shape
        if caches is None:
            caches = [None] * len(self.layers)
        if len(caches) != len(self.layers):
            raise ValueError("draft cache length != number of draft layers")

        W = self.config.sliding_window
        if (
            W is not None
            and target_hidden is not None
            and target_hidden.shape[1] > W
            and all(c is not None and c.offset == 0 for c in caches)
        ):
            # A fresh cache only needs the last W context rows: no block query
            # can see older ones. RoPE is relative and the window mask is
            # shift-consistent, so this changes nothing but the cost.
            target_hidden = target_hidden[:, -W:]

        x = self._embed_tokens(block_ids)
        if target_hidden is not None:
            if target_hidden.shape[0] != B:
                raise ValueError(
                    f"target hidden batch {target_hidden.shape[0]} != block batch {B}"
                )
            ctx = self.project_context(target_hidden)
        else:
            # Context K/V is already in ``caches`` (see append_context).
            ctx = None

        residual = x
        x_in = self.layers[0].input_layernorm(x)
        last = len(self.layers) - 1
        stash_out: dict | None = None
        for i, layer in enumerate(self.layers):
            out = layer(x_in, residual, ctx, self.rope, caches[i])
            next_norm = self.layers[i + 1].input_layernorm if i < last else self.norm
            stash = {} if i == last else None
            x_in, residual = self.selected_prefix_bridge(
                out, None, block_ids, i, next_norm, stash
            )
            if stash is not None:
                stash_out = stash
        return x_in, stash_out

    # --- streaming forward (bounded context ring) --------------------------

    def ring_capacity(self, block_size: int | None = None, window: int | None = None) -> int:
        """Ring slots one request holds per draft layer."""
        block = int(block_size or self.block_size)
        span = int(window or self.config.sliding_window or 0)
        if span <= 0:
            # Full attention: the ring is as long as the caller's window.
            return max(1, block)
        return max(1, span - 1 + block)

    def block_forward(
        self,
        block_ids: mx.array,
        *,
        ctx_proj: mx.array | None = None,
        rings: list | None = None,
        base: int = 0,
        committed: mx.array | None = None,
        capacity: int | None = None,
        window: int | None = None,
    ):
        """Forward one draft block against a per-layer context ring.

        ``ctx_proj`` holds already-projected context rows ``[1, n, H]`` to
        append at absolute positions ``base .. base+n-1``. ``rings`` holds one
        ``(keys, values, pos)`` tuple per draft layer — RoPE'd context K/V of
        shape ``[1, n_kv, capacity, D]`` and their absolute slots ``[1,cap]``
        (``-1`` for a free slot) — or ``None`` for a fresh request.

        When ``committed`` is ``None``, all ``n`` rows are live and the first
        block query sits at absolute position ``base + n``. When ``committed``
        is a lazy ``(1,)`` int32 array (the predraft path), all ``n`` verify
        rows are written into the ring, but only positions ``< base + committed``
        are visible to attention and block queries are RoPE'd at offset
        ``base + committed`` with zero host sync.

        Returns ``(normed_block, stash, rings)``; ``rings`` is the updated ring
        list and is what the caller stores for the next block.
        """
        if self._embed_tokens is None:
            raise RuntimeError("Call bind(target_model) before the draft forward")
        B, T = block_ids.shape
        if B != 1:
            raise ValueError("DSpine ring drafting runs one request row at a time")
        W = self.config.sliding_window if window is None else (int(window) or None)
        _rw_raw = os.environ.get("OMLX_DSPINE_RING_WINDOW", "0").strip()
        if _rw_raw.isdigit() and int(_rw_raw) > 0:
            _rw_cap = int(_rw_raw)
            W = _rw_cap if W is None else min(int(W), _rw_cap)
        n = 0 if ctx_proj is None else int(ctx_proj.shape[1])
        live = rings is not None
        if live:
            capacity = int(rings[0][0].shape[2])
        else:
            capacity = int(capacity or self.ring_capacity(window=W))
        if not live:
            dtype = self.fc.weight.dtype
            shape = (1, int(self.config.num_key_value_heads), capacity, int(self.config.head_dim))
            rings = [
                (mx.zeros(shape, dtype=dtype), mx.zeros(shape, dtype=dtype),
                 mx.full((1, capacity), -1, dtype=mx.int32))
                for _ in self.layers
            ]

        if committed is None:
            q_offset: int | mx.array = base + n
            live_end: int | mx.array = base + n
            qpos = mx.arange(base + n, base + n + T, dtype=mx.int32)[:, None]
        else:
            live_end_arr = mx.array([base], dtype=mx.int32) + committed.reshape(1).astype(
                mx.int32
            )
            q_offset = live_end_arr
            live_end = live_end_arr.reshape(())
            qpos = live_end + mx.arange(T, dtype=mx.int32)[:, None]

        b_idx = mx.arange(T, dtype=mx.int32)
        block_visible = b_idx[None, :] <= b_idx[:, None]
        if W is not None:
            block_visible = block_visible & (b_idx[None, :] > b_idx[:, None] - int(W))
        slots = None
        if n:
            if capacity <= 0:
                raise ValueError("DSpine context ring has no capacity")
            slots = mx.array(
                [(base + j) % capacity for j in range(n)], dtype=mx.int32
            )[None]

        x = self._embed_tokens(block_ids)
        residual = x
        x_in = self.layers[0].input_layernorm(x)
        last = len(self.layers) - 1
        stash_out: dict | None = None
        new_rings: list = []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            keys, values, pos = rings[i]
            if n:
                ctx_keys, ctx_values = attn.context_kv(ctx_proj, self.rope, base)
                keys = mx.stop_gradient(keys)
                values = mx.stop_gradient(values)
                keys[0, :, slots[0], :] = ctx_keys[0]
                values[0, :, slots[0], :] = ctx_values[0]
                pos = mx.stop_gradient(pos)
                pos[0, slots[0]] = mx.arange(base, base + n, dtype=mx.int32)

            queries, prop_keys, prop_values = attn.block_qkv(x_in, self.rope, q_offset)
            all_keys = mx.concatenate([keys, prop_keys], axis=2)
            all_values = mx.concatenate([values, prop_values], axis=2)
            # Context slots are visible iff written (>= 0), strictly before the
            # committed boundary (excluding rejected predraft verify rows), and
            # within the sliding window of each block query position.
            ctx_visible = (pos >= 0) & (pos < live_end)
            if W is not None:
                ctx_visible = ctx_visible & (pos > qpos - int(W))
            else:
                ctx_visible = mx.broadcast_to(ctx_visible, (T, capacity))
            visible = mx.concatenate([ctx_visible, block_visible], axis=1)
            attn_out = attn.attend_masked(
                queries, all_keys, all_values, visible[None, None]
            )
            new_rings.append((keys, values, pos))

            out = residual + attn_out
            mlp_out = layer.mlp(layer.post_attention_layernorm(out))
            out = out + mlp_out
            next_norm = self.layers[i + 1].input_layernorm if i < last else self.norm
            stash = {} if i == last else None
            x_in, residual = self.selected_prefix_bridge(
                out, None, block_ids, i, next_norm, stash
            )
            if stash is not None:
                stash_out = stash
        return x_in, stash_out, new_rings

    def append_ring_context_batched(
        self,
        *,
        ctx_proj: mx.array,
        lengths: list[int],
        ring_keys: list[mx.array],
        ring_values: list[mx.array],
        ring_pos: mx.array,
        bases: list[int],
    ) -> tuple[list[mx.array], list[mx.array], mx.array]:
        """Write projected context rows into stacked per-layer rings without drafting."""
        capacity = int(ring_pos.shape[1])
        if capacity <= 0:
            raise ValueError("DSpine context ring has no capacity")
        base_arr = mx.array(bases, dtype=mx.int32)
        write_slots = [
            mx.array([(b + j) % capacity for j in range(n)], dtype=mx.int32)
            if n
            else None
            for b, n in zip(bases, lengths)
        ]
        pos = mx.stop_gradient(ring_pos)
        for b, (base_b, n_b, slots_b) in enumerate(zip(bases, lengths, write_slots)):
            if n_b:
                pos[b, slots_b] = mx.arange(base_b, base_b + n_b, dtype=mx.int32)
        new_keys: list[mx.array] = []
        new_values: list[mx.array] = []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            rk = mx.stop_gradient(ring_keys[i])
            rv = mx.stop_gradient(ring_values[i])
            ctx_k, ctx_v = attn.context_kv(ctx_proj, self.rope, base_arr)
            for b, (n_b, slots_b) in enumerate(zip(lengths, write_slots)):
                if n_b:
                    rk[b, :, slots_b, :] = ctx_k[b, :, :n_b, :]
                    rv[b, :, slots_b, :] = ctx_v[b, :, :n_b, :]
            new_keys.append(rk)
            new_values.append(rv)
        return new_keys, new_values, pos

    def block_forward_batched(
        self,
        block_ids: mx.array,
        *,
        ctx_proj: mx.array | None = None,
        lengths: list[int] | None = None,
        ring_keys: list[mx.array],
        ring_values: list[mx.array],
        ring_pos: mx.array,
        bases: list[int],
        committed: mx.array | None = None,
        window: int | None = None,
    ) -> tuple[mx.array, dict | None, list[mx.array], list[mx.array], mx.array]:
        """Forward ``B`` draft blocks together against stacked per-layer rings.

        Reads every draft layer's weights once across all ``B`` requests while
        preserving each request's own RoPE offsets, sliding window, and ring
        positions. Mirrors ``block_forward`` math identically for any block
        prefix ``2 <= T <= trained_block_size``.
        """
        if self._embed_tokens is None:
            raise RuntimeError("Call bind(target_model) before the draft forward")
        B, T = block_ids.shape
        if len(bases) != B:
            raise ValueError(f"bases length {len(bases)} != batch {B}")
        if lengths is None:
            lengths = [0] * B
        if len(lengths) != B:
            raise ValueError(f"lengths length {len(lengths)} != batch {B}")
        W = self.config.sliding_window if window is None else (int(window) or None)
        capacity = int(ring_pos.shape[1])
        has_ctx = ctx_proj is not None and any(lengths)
        if has_ctx and capacity <= 0:
            raise ValueError("DSpine context ring has no capacity")

        base_arr = mx.array(bases, dtype=mx.int32)
        if committed is None:
            live_end = mx.array(
                [b + n for b, n in zip(bases, lengths)], dtype=mx.int32
            )
        else:
            live_end = base_arr + committed.reshape(B).astype(mx.int32)
        qpos = live_end[:, None] + mx.arange(T, dtype=mx.int32)[None, :]

        write_slots = [
            mx.array([(b + j) % capacity for j in range(n)], dtype=mx.int32)
            if n
            else None
            for b, n in zip(bases, lengths)
        ]
        pos = mx.stop_gradient(ring_pos)
        if has_ctx:
            for b, (base_b, n_b, slots_b) in enumerate(zip(bases, lengths, write_slots)):
                if n_b:
                    pos[b, slots_b] = mx.arange(base_b, base_b + n_b, dtype=mx.int32)

        # Active-length ring slicing (RC-4b): when no row has wrapped around
        # ``capacity``, all valid slots live in ``[0, max_end)`` so we only
        # attend over a 128-aligned prefix instead of all 8,207 slots.
        max_end = max((b + n for b, n in zip(bases, lengths)), default=0)
        use_slice = (
            os.environ.get("OMLX_DSPINE_ACTIVE_RING_SLICE", "1").strip().lower()
            not in ("0", "false", "no", "off")
            and 0 < max_end < capacity
        )
        active_len = (
            min(capacity, ((max_end + 127) // 128) * 128) if use_slice else capacity
        )
        pos_eff = pos[:, :active_len] if active_len < capacity else pos

        # Build the [B, 1, T, active_len + T] attention mask once for every layer:
        # every layer shares the same slot positions ``pos_eff``.
        ctx_visible = (pos_eff[:, None, :] >= 0) & (
            pos_eff[:, None, :] < live_end[:, None, None]
        )
        if W is not None:
            ctx_visible = ctx_visible & (pos_eff[:, None, :] > qpos[:, :, None] - int(W))
        else:
            ctx_visible = mx.broadcast_to(ctx_visible, (B, T, active_len))
        b_idx = mx.arange(T, dtype=mx.int32)
        block_visible = b_idx[None, :] <= b_idx[:, None]
        if W is not None:
            block_visible = block_visible & (b_idx[None, :] > b_idx[:, None] - int(W))
        block_visible = mx.broadcast_to(block_visible[None, :, :], (B, T, T))
        visible = mx.concatenate([ctx_visible, block_visible], axis=2)[:, None, :, :]

        x = self._embed_tokens(block_ids)
        residual = x
        x_in = self.layers[0].input_layernorm(x)
        last = len(self.layers) - 1
        stash_out: dict | None = None
        new_keys: list[mx.array] = []
        new_values: list[mx.array] = []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            rk = mx.stop_gradient(ring_keys[i])
            rv = mx.stop_gradient(ring_values[i])
            if has_ctx:
                ctx_k, ctx_v = attn.context_kv(ctx_proj, self.rope, base_arr)
                for b, (n_b, slots_b) in enumerate(zip(lengths, write_slots)):
                    if n_b:
                        rk[b, :, slots_b, :] = ctx_k[b, :, :n_b, :]
                        rv[b, :, slots_b, :] = ctx_v[b, :, :n_b, :]
            queries, prop_keys, prop_values = attn.block_qkv(x_in, self.rope, live_end)
            rk_eff = rk[:, :, :active_len, :] if active_len < capacity else rk
            rv_eff = rv[:, :, :active_len, :] if active_len < capacity else rv
            all_keys = mx.concatenate([rk_eff, prop_keys], axis=2)
            all_values = mx.concatenate([rv_eff, prop_values], axis=2)
            attn_out = attn.attend_masked(queries, all_keys, all_values, visible)
            new_keys.append(rk)
            new_values.append(rv)

            out = residual + attn_out
            mlp_out = layer.mlp(layer.post_attention_layernorm(out))
            out = out + mlp_out
            next_norm = self.layers[i + 1].input_layernorm if i < last else self.norm
            stash = {} if i == last else None
            x_in, residual = self.selected_prefix_bridge(
                out, None, block_ids, i, next_norm, stash
            )
            if stash is not None:
                stash_out = stash
        return x_in, stash_out, new_keys, new_values, pos

    def append_context(self, target_hidden, caches) -> None:
        """Append target-context K/V to every draft layer's cache."""
        if target_hidden is None or target_hidden.shape[1] == 0:
            return
        if len(caches) != len(self.layers):
            raise ValueError("draft cache length != number of draft layers")
        ctx = self.project_context(target_hidden)
        for layer, cache in zip(self.layers, caches):
            if cache is None:
                raise ValueError("append_context requires per-layer caches")
            layer.self_attn.append_context(ctx, self.rope, cache)


def _load_weights(path: Path) -> dict[str, mx.array]:
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    weights: dict[str, mx.array] = {}
    for f in files:
        for name, tensor in mx.load(str(f)).items():
            if name in weights:
                raise ValueError(f"duplicate DSpine tensor across shards: {name}")
            weights[name] = tensor
    return weights


def load_dspine_model(
    path: str | Path, *, expect_tensors: int | None = None
) -> tuple[DSpineDraftModel, DraftConfig]:
    """Load a DSpine draft checkpoint with strict name, shape and version checks.

    A Tencent/DSpine export of depth ``L`` holds ``3 + 11*L + 13`` tensors
    (``71`` for the standard 5-layer draft): all model parameters plus the two
    config-time version scalars (``draft_block_causal_version`` and
    ``last_write_refine_version``). A missing key, an extra key, a missing or
    unsupported version scalar, or a shape mismatch fails the load.
    """
    root = resolve_draft_path(path)
    cfg = load_draft_config(root)
    model = DSpineDraftModel(cfg)
    weights = _load_weights(root)

    expected = dict(tree_flatten(model.parameters()))
    cleaned: dict[str, mx.array] = {}
    dropped: list[str] = []
    for name, tensor in weights.items():
        short = name.removeprefix("model.")
        if short in _VERSION_KEYS:
            if int(tensor.item()) != 1:
                raise ValueError(f"Unsupported {short}: {int(tensor.item())}")
            dropped.append(short)
            continue
        cleaned[short] = tensor

    missing_versions = sorted(set(_VERSION_KEYS) - set(dropped))
    if missing_versions:
        raise ValueError(
            f"DSpine draft missing required version scalar(s): {missing_versions}"
        )
    missing = sorted(set(expected) - set(cleaned))
    extra = sorted(set(cleaned) - set(expected))
    if missing or extra:
        raise ValueError(
            f"DSpine draft weight mismatch: missing={missing} extra={extra}"
        )
    target_count = (
        len(expected) + len(_VERSION_KEYS)
        if expect_tensors is None
        else int(expect_tensors)
    )
    if len(weights) != target_count:
        raise ValueError(
            f"DSpine draft has {len(weights)} tensors, expected {target_count}"
        )
    for name, dest in expected.items():
        src = cleaned[name]
        if tuple(src.shape) != tuple(dest.shape):
            raise ValueError(
                f"DSpine draft shape mismatch for {name}: {src.shape} vs {dest.shape}"
            )
        if src.dtype != dest.dtype and dest.dtype in (mx.int32, mx.int64):
            cleaned[name] = src.astype(dest.dtype)
    model.load_weights(list(cleaned.items()), strict=True)
    model.selected_prefix_bridge.prepare()
    return model, cfg


def read_draft_config_json(path: str | Path) -> dict[str, Any]:
    """Raw ``config.json`` of a draft directory (used by checkpoint detection)."""
    root = Path(path).expanduser()
    cfg_path = root / "config.json" if root.is_dir() else root
    if not cfg_path.is_file():
        raise FileNotFoundError(f"no config.json at {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)
