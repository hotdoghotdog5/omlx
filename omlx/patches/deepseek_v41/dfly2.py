# SPDX-License-Identifier: MIT
"""DFly2 block-parallel speculative drafter for DeepSeek-V4.1-Flash on Apple Silicon / M5 Ultra.

Implements ``DFlyDeepseekV41DraftModel`` (AngelSlim/DS-V4.1-Flash-DFly2-B6):
- 3 mHC (4-stream) MoE layers (128 MXFP4 routed experts, top-3 + 1 MXFP8 shared expert)
  paired with target layers ``[28, 32, 36]`` (reading target layer 20's uncompressed
  ratio=1 FP4 latent KV cache at each paired layer's top-512 indexer positions + 128-token
  near window + the block's own 6 non-causal keys). Zero KV cache of its own.
- Slot-0 ``mtp_fusion`` fusing the anchor embedding with the target's post-final-norm hidden.
- Slot-by-slot ``hidden_correction`` (SwiGLU) + ``DSV41AttentiveCorrection`` (context read
  over paired layer 36 + gated causal intra-block read).
- Accelerated with oMLX's M5 Ultra Metal 4 NAX kernels (MXFP4 routed MoE, MXFP8 shared
  expert + wo_a, Aff8 dense projections, fused 4-stream mHC mix/post).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from omlx.cache.paged_ssd_cache import _load_safetensors_with_nocache_gate

from . import decode_fused, decode_moe, dspark
from .head import project_logits, project_logits_coarse_q4
from .language import RMSNorm, hc_mixes, hc_post, hc_pre, rope
from .quantization import unpack_activation


def dfly2_model_path() -> Optional[str]:
    """Optional path to a converted DeepSeek-V4.1 DFly2 MLX checkpoint."""
    raw = os.environ.get("OMLX_V41_DFLY2_PATH", "").strip()
    return raw if raw else None


@dataclass
class DFly2Config:
    n_layers: int = 3
    block_size: int = 6
    causal_block: bool = False
    target_kv_layers: Tuple[int, ...] = (28, 32, 36)
    target_index_layers: Tuple[int, ...] = (28, 32, 36)
    kv_source_layer: int = 20
    index_topk: int = 512
    context_local_window: int = 128
    mask_token_id: int = 128799
    hidden_correction_inter: int = 5120
    acorr_source_layer: int = 2
    acorr_block_keys: bool = True
    acorr_block_gated: bool = True
    acorr_max_block_slots: int = 16
    n_routed_experts: int = 128
    n_activated_experts: int = 3
    moe_inter_dim: int = 2304
    route_scale: float = 1.5
    swiglu_limit: float = 10.0

    @classmethod
    def from_json(cls, raw: dict, target_cfg) -> "DFly2Config":
        dc = raw.get("dfly_config") or {}
        tc = raw.get("text_config") or {}
        kv_layers = tuple(int(x) for x in dc.get("target_kv_layers", (28, 32, 36)))
        idx_layers = tuple(int(x) for x in dc.get("target_index_layers", kv_layers))
        n_layers = len(kv_layers)
        kv_sources = [int(s) for s in tc.get("kv_source_layer_ids", target_cfg.kv_source_layers)]
        kv_src = max(s for s in kv_sources if s <= min(kv_layers))
        hc = dc.get("hidden_correction") or {}
        ac = dc.get("attentive_correction") or {}
        src_l = int(ac.get("source_layer", -1)) % n_layers
        return cls(
            n_layers=n_layers,
            block_size=int(dc.get("block_size", 6)),
            causal_block=bool(dc.get("causal_block", False)),
            target_kv_layers=kv_layers,
            target_index_layers=idx_layers,
            kv_source_layer=kv_src,
            index_topk=int(dc.get("index_topk", 512)),
            context_local_window=int(tc.get("sliding_window", 128)),
            mask_token_id=int(dc.get("mask_token_id", 128799)),
            hidden_correction_inter=int(hc.get("intermediate_size") or target_cfg.dim),
            acorr_source_layer=src_l,
            acorr_block_keys=bool(ac.get("block_keys", True)),
            acorr_block_gated=str(ac.get("block_mode", "gated")) == "gated",
            acorr_max_block_slots=int(ac.get("max_block_slots", 16)),
            n_routed_experts=128,
            n_activated_experts=3,
            moe_inter_dim=int(tc.get("moe_intermediate_size", target_cfg.moe_inter_dim)),
            route_scale=float(tc.get("routed_scaling_factor", target_cfg.route_scale)),
            swiglu_limit=float(tc.get("swiglu_limit", target_cfg.swiglu_limit)),
        )


def _make_linear(in_dims: int, out_dims: int, q_spec: Optional[dict]) -> nn.Module:
    lin = nn.Linear(in_dims, out_dims, bias=False)
    if q_spec is not None:
        return nn.QuantizedLinear.from_linear(
            lin,
            group_size=int(q_spec["group_size"]),
            bits=int(q_spec["bits"]),
            mode=str(q_spec["mode"]),
        )
    return lin


def _fast_linear(x: mx.array, mod: nn.Module) -> mx.array:
    """Apply nn.Linear or QuantizedLinear, routing affine-8 through Metal 4 NAX when fast."""
    if isinstance(mod, nn.QuantizedLinear):
        nb = int(x.size // x.shape[-1])
        if (
            mod.mode == "affine"
            and mod.bits == 8
            and mod.group_size == 64
            and mod.get("biases") is not None
            and x.dtype == mx.bfloat16
            and mx.default_device() != mx.cpu
            and nb >= 1
        ):
            k_in = int(x.shape[-1])
            n_out = int(mod.weight.shape[0])
            x2 = x.reshape(nb, k_in)
            if n_out >= 16384 and n_out % 128 == 0 and k_in % 64 == 0 and 4 <= nb <= 48:
                from .moe_expert_tiled import aff8_regdirect_nax

                sg_n = 2 if (nb <= 8 or nb > 32) else 4
                return aff8_regdirect_nax(
                    x2, mod.weight, mod.scales, mod.biases, ks=1, sg_n=sg_n
                ).reshape(*x.shape[:-1], n_out)
            if k_in >= 4096 and k_in % 256 == 0 and n_out % 32 == 0 and 17 <= nb <= 48:
                from .moe_expert_tiled import aff8_nax32_dense

                return aff8_nax32_dense(
                    x2, mod.weight, mod.scales, mod.biases, sk=4, use_32=False
                ).reshape(*x.shape[:-1], n_out)
        scales_use = mod.scales
        if mod.mode == "mxfp8" and getattr(mod, "is_2d_scales", False):
            from .decode_moe import expand_2d_mxfp8_scales_for_dequant

            scales_use = expand_2d_mxfp8_scales_for_dequant(
                scales_use, int(mod.weight.shape[0])
            )
        return mx.quantized_matmul(
            x,
            mod.weight,
            scales_use,
            mod.get("biases"),
            transpose=True,
            group_size=mod.group_size,
            bits=mod.bits,
            mode=mod.mode,
        )
    return mod(x)


def _grouped_wo(out: mx.array, cos: mx.array, sin: mx.array, wo_a: nn.Module, wo_b: nn.Module, c) -> mx.array:
    """Inverse RoPE on last rope_dim channels + grouped wo_a + wo_b.

    ``out`` is ``[B, L, H, D]`` BF16; ``cos, sin`` are ``[B*L, rope_dim//2]`` FP32.
    """
    b, length, h, d = (int(out.shape[0]), int(out.shape[1]), int(out.shape[2]), int(out.shape[3]))
    t_n = b * length
    rd = c.rope_head_dim
    tail = out[..., -rd:].astype(mx.float32).reshape(t_n, h, rd // 2, 2)
    cs = cos.reshape(t_n, 1, rd // 2)
    sn = -sin.reshape(t_n, 1, rd // 2)
    r0, r1 = tail[..., 0], tail[..., 1]
    rot = mx.stack([r0 * cs - r1 * sn, r0 * sn + r1 * cs], axis=-1).reshape(b, length, h, rd).astype(out.dtype)
    oq = mx.concatenate([out[..., :-rd], rot], axis=-1)

    g = c.o_groups
    r_o = c.o_lora_rank
    k_grp = (h * d) // g
    if (
        isinstance(wo_a, nn.QuantizedLinear)
        and wo_a.mode == "mxfp8"
        and wo_a.bits == 8
        and wo_a.group_size == 32
        and oq.dtype == mx.bfloat16
        and mx.default_device() != mx.cpu
        and 4 <= t_n <= 48
        and r_o % 32 == 0
        and k_grp % 256 == 0
    ):
        from .moe_expert_tiled import woa_regdirect_nax_bf16

        mt = 1 if t_n <= 16 else (2 if t_n <= 32 else 3)
        yq = woa_regdirect_nax_bf16(
            oq.reshape(t_n, h * d),
            wo_a.weight,
            wo_a.scales,
            g=g,
            r=r_o,
            k_grp=k_grp,
            mt=mt,
            ks=4,
        )
        return _fast_linear(yq.reshape(b, length, g * r_o), wo_b)

    # Fallback grouped matmul (works for any t_n=1..N, BF16 or QuantizedLinear)
    oq_g = oq.reshape(t_n, g, k_grp)
    if isinstance(wo_a, nn.QuantizedLinear):
        w_g = wo_a.weight.reshape(g, r_o, -1)
        s_g = wo_a.scales.reshape(g, r_o, -1)
        b_g = wo_a.biases.reshape(g, r_o, -1) if wo_a.get("biases") is not None else None
        parts = [
            mx.quantized_matmul(
                oq_g[:, gi, :],
                w_g[gi],
                s_g[gi],
                None if b_g is None else b_g[gi],
                transpose=True,
                group_size=wo_a.group_size,
                bits=wo_a.bits,
                mode=wo_a.mode,
            )
            for gi in range(g)
        ]
        yq = mx.concatenate(parts, axis=-1).reshape(b, length, g * r_o)
    else:
        w_g = wo_a.weight.reshape(g, r_o, k_grp)
        yq = mx.einsum("tgd,grd->tgr", oq_g, w_g).reshape(b, length, g * r_o)
    return _fast_linear(yq, wo_b)


def _apply_rope_flat(x: mx.array, cos: mx.array, sin: mx.array, rd: int, inverse: bool = False) -> mx.array:
    """Apply interleaved RoPE to the last ``rd`` channels of ``x`` with leading ``t_n``."""
    orig_shape = x.shape
    t_n = int(cos.shape[0])
    # x has shape [t_n, ..., D]
    lead_extra = orig_shape[1:-1] if x.ndim > 2 else ()
    tail_shape = (t_n,) + (1,) * len(lead_extra) + (rd // 2,)
    cs = cos.reshape(tail_shape)
    sn = (-sin if inverse else sin).reshape(tail_shape)
    tail = x[..., -rd:].astype(mx.float32).reshape(orig_shape[:-1] + (rd // 2, 2))
    r0, r1 = tail[..., 0], tail[..., 1]
    rot = mx.stack([r0 * cs - r1 * sn, r0 * sn + r1 * cs], axis=-1).reshape(orig_shape[:-1] + (rd,)).astype(x.dtype)
    return mx.concatenate([x[..., :-rd], rot], axis=-1)


class DFly2MTPFusion(nn.Module):
    """Slot-0 fusion: ``E[anchor] + gate * eh_proj([enorm(E[anchor]), hnorm(h_{a-1})])``."""

    def __init__(self, c, q_meta: dict):
        super().__init__()
        self.enorm = RMSNorm(c.dim, c.norm_eps)
        self.hnorm = RMSNorm(c.dim, c.norm_eps)
        self.eh_proj = _make_linear(2 * c.dim, c.dim, q_meta.get("mtp_fusion.eh_proj"))
        self.gate = mx.zeros((c.dim,), dtype=mx.bfloat16)

    def __call__(self, anchor_emb: mx.array, prev_hidden: mx.array) -> mx.array:
        z = mx.concatenate([self.enorm(anchor_emb), self.hnorm(prev_hidden.astype(anchor_emb.dtype))], axis=-1)
        fused = _fast_linear(z, self.eh_proj)
        return anchor_emb + (self.gate.astype(fused.dtype) * fused)


class DFly2Attention(nn.Module):
    """DeepSeek-V4.1 latent MQA over shared target KV (layer 20) + block's own 6 keys."""

    def __init__(self, c, layer_idx: int, q_meta: dict):
        super().__init__()
        p = f"layers.{layer_idx}.attn"
        self._config = c
        self._layer_idx = layer_idx
        self.attn_sink = mx.zeros((c.n_heads,), dtype=mx.float32)
        self.wq_a = _make_linear(c.dim, c.q_lora_rank, q_meta.get(f"{p}.wq_a"))
        self.q_norm = RMSNorm(c.q_lora_rank, c.norm_eps)
        self.wq_b = _make_linear(c.q_lora_rank, c.n_heads * c.head_dim, q_meta.get(f"{p}.wq_b"))
        self.wkv = _make_linear(c.dim, c.head_dim, q_meta.get(f"{p}.wkv"))
        self.kv_norm = RMSNorm(c.head_dim, c.norm_eps)
        self.wo_a = _make_linear(
            c.n_heads * c.head_dim // c.o_groups, c.o_groups * c.o_lora_rank, q_meta.get(f"{p}.wo_a")
        )
        self.wo_b = _make_linear(c.o_groups * c.o_lora_rank, c.dim, q_meta.get(f"{p}.wo_b"))

    def __call__(
        self,
        x: mx.array,
        ctx_latent: mx.array,
        ctx_mask: Optional[mx.array],
        cos: mx.array,
        sin: mx.array,
        *,
        causal_block: bool = False,
    ) -> mx.array:
        """``x``: [B, L, D]; ``ctx_latent``: [B, S_ctx, 512] BF16; ``ctx_mask``: [B, S_ctx] bool or None."""
        c = self._config
        b, length, _ = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        t_n = b * length
        q = _fast_linear(self.q_norm(_fast_linear(x, self.wq_a)), self.wq_b)
        q = _apply_rope_flat(q.reshape(t_n, c.n_heads, c.head_dim), cos, sin, c.rope_head_dim)
        q = q.reshape(b, length, c.n_heads, c.head_dim)

        draft_kv = self.kv_norm(_fast_linear(x, self.wkv))
        draft_kv = _apply_rope_flat(draft_kv.reshape(t_n, c.head_dim), cos, sin, c.rope_head_dim)
        draft_kv = draft_kv.reshape(b, length, c.head_dim)

        s_ctx = int(ctx_latent.shape[1])
        kv = mx.concatenate([ctx_latent.astype(draft_kv.dtype), draft_kv], axis=1) if s_ctx > 0 else draft_kv
        s_tot = s_ctx + length

        mask = None
        if ctx_mask is not None or causal_block:
            if ctx_mask is not None:
                blk_ok = mx.ones((b, length), dtype=mx.bool_)
                allow_k = mx.concatenate([ctx_mask, blk_ok], axis=1)[:, None, None, :]  # [B, 1, 1, S_tot]
            else:
                allow_k = mx.ones((b, 1, 1, s_tot), dtype=mx.bool_)
            if causal_block:
                rows = mx.arange(length)[:, None]
                cols = mx.arange(s_tot)[None, :]
                c_ok = ((cols < s_ctx) | ((cols - s_ctx) <= rows))[None, None, :, :]
                allow = allow_k & c_ok
            else:
                allow = mx.broadcast_to(allow_k, (b, 1, length, s_tot))
            mask = allow

        # Native MLX FlashAttention (NAX on M5 Ultra) with per-head sinks; FP32 accum for exactness.
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3),
            kv[:, None, :, :],
            kv[:, None, :, :],
            scale=c.head_dim**-0.5,
            mask=mask,
            sinks=self.attn_sink.astype(q.dtype),
        ).transpose(0, 2, 1, 3)
        return _grouped_wo(out, cos, sin, self.wo_a, self.wo_b, c)


class DFly2SharedExpert(nn.Module):
    def __init__(self, c, layer_idx: int, q_meta: dict):
        super().__init__()
        p = f"layers.{layer_idx}.ffn.shared_experts"
        self.w1 = _make_linear(c.dim, c.moe_inter_dim, q_meta.get(f"{p}.w1"))
        self.w2 = _make_linear(c.moe_inter_dim, c.dim, q_meta.get(f"{p}.w2"))
        self.w3 = _make_linear(c.dim, c.moe_inter_dim, q_meta.get(f"{p}.w3"))


class DFly2MoE(nn.Module):
    """128-expert MXFP4 MoE (top-3) + 1 MXFP8 shared expert, reusing DSpark's Metal 4 NAX kernels."""

    def __init__(self, c, dcfg: DFly2Config, layer_idx: int, q_meta: dict):
        super().__init__()
        self._config = c
        self._dcfg = dcfg
        self.gate = nn.Module()
        self.gate.weight = mx.zeros((dcfg.n_routed_experts, c.dim), dtype=mx.bfloat16)
        self.gate.bias = mx.zeros((dcfg.n_routed_experts,), dtype=mx.float32)
        self.gate.bias_vl = mx.zeros((dcfg.n_routed_experts,), dtype=mx.float32)
        self.experts = nn.Module()
        for name, (nout, kin) in (
            ("w1", (dcfg.moe_inter_dim, c.dim)),
            ("w2", (c.dim, dcfg.moe_inter_dim)),
            ("w3", (dcfg.moe_inter_dim, c.dim)),
        ):
            proj = nn.Module()
            proj.weight = mx.zeros((dcfg.n_routed_experts, nout, kin // 8), dtype=mx.uint32)
            proj.scales = mx.zeros((dcfg.n_routed_experts, nout, kin // 32), dtype=mx.uint8)
            proj.bits = 4
            proj.group_size = 32
            proj.mode = "mxfp4"
            setattr(self.experts, name, proj)
        self.shared_experts = DFly2SharedExpert(c, layer_idx, q_meta)

    def __call__(self, x: mx.array) -> mx.array:
        c = self._config
        dcfg = self._dcfg
        orig_shape = x.shape
        nb = int(x.size // c.dim)
        x2 = x.reshape(nb, c.dim)
        ne = dcfg.n_routed_experts
        topk = dcfg.n_activated_experts
        lim = float(dcfg.swiglu_limit)

        # Fast Metal 4 NAX path for MXFP4 routed experts + MXFP8 shared expert
        if (
            mx.default_device() != mx.cpu
            and x2.dtype == mx.bfloat16
            and 2 <= nb <= 64
            and ne == 128
            and topk == 3
        ):
            from .moe_expert_tiled import (
                gather_qmm_fused_w13_mxfp4_nax,
                gather_qmm_w2_mxfp4_nax,
                shared_w2_combine_mxfp8_nax,
                shared_w13_mxfp8_nax,
            )

            # 1. Gate + route_sort_tile
            if nb >= 9:
                ks_g = 16 if nb <= 16 else 8
                tpg_g = ks_g * 32
                sc_flat, _ = decode_moe._gate_nax_bn16_kernel()(
                    inputs=[mx.contiguous(x2), mx.contiguous(self.gate.weight), decode_moe._const((1.0,)), decode_moe._const_i32(nb)],
                    template=[("NE", ne), ("DIM", c.dim), ("KS", ks_g)],
                    grid=((ne // 16) * tpg_g, (nb + 15) // 16, 1),
                    threadgroup=(tpg_g, 1, 1),
                    output_shapes=[(nb * ne,), (nb * c.dim,)],
                    output_dtypes=[mx.float32, mx.bfloat16],
                )
                scores = sc_flat.reshape(nb, ne)
            else:
                logits = mx.matmul(x2.astype(mx.float32), self.gate.weight.astype(mx.float32).T)
                scores = mx.sqrt(mx.logaddexp(mx.zeros_like(logits), logits))

            m_tot = nb * topk
            max_tiles = max(1, min(m_tot, (m_tot + ne * 15) // 16))
            use_wide = nb >= 16
            rt_k = decode_moe._route_sort_tile_wide_kernel() if use_wide else decode_moe._route_sort_tile_kernel()
            rt_tpg = 1024 if use_wide else 256
            _, tok_idx, inv, w_sorted, _, tile_table, _, _ = rt_k(
                inputs=[mx.contiguous(scores), mx.contiguous(self.gate.bias.astype(mx.float32)), decode_moe._const((dcfg.route_scale,))],
                template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                grid=(rt_tpg, 1, 1),
                threadgroup=(rt_tpg, 1, 1),
                output_shapes=[(m_tot,), (m_tot,), (m_tot,), (m_tot,), (ne + 1,), (1 + max_tiles * 3,), (m_tot,), (m_tot,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
            )
            h_sorted = gather_qmm_fused_w13_mxfp4_nax(
                x2,
                self.experts.w1.weight, self.experts.w1.scales,
                self.experts.w3.weight, self.experts.w3.scales,
                w_sorted, tok_idx, tile_table,
                swiglu_limit=lim, ks=1,
            )
            r_sorted = gather_qmm_w2_mxfp4_nax(
                h_sorted, self.experts.w2.weight, self.experts.w2.scales, tile_table,
                bn=32, ks=2,
            )
            s = self.shared_experts
            if (
                9 <= nb <= 48
                and isinstance(s.w1, nn.QuantizedLinear) and s.w1.mode == "mxfp8"
                and isinstance(s.w2, nn.QuantizedLinear) and s.w2.mode == "mxfp8"
                and isinstance(s.w3, nn.QuantizedLinear) and s.w3.mode == "mxfp8"
            ):
                sh = shared_w13_mxfp8_nax(
                    x2, s.w1.weight, s.w1.scales, s.w3.weight, s.w3.scales,
                    swiglu_limit=lim, ks=2,
                )
                out = shared_w2_combine_mxfp8_nax(
                    sh, s.w2.weight, s.w2.scales, r_sorted, inv.astype(mx.uint32),
                    topk=topk, ks=2,
                )
                return out.reshape(orig_shape)
            # Combine routed + shared (nb <= 8 or BF16 shared)
            routed_unsorted = mx.take(r_sorted.reshape(m_tot, c.dim), inv, axis=0).reshape(nb, topk, c.dim)
            routed = mx.sum(routed_unsorted.astype(mx.float32), axis=1)
            sg = _fast_linear(x2, s.w1).astype(mx.float32)
            su = _fast_linear(x2, s.w3).astype(mx.float32)
            if lim > 0.0:
                sg = mx.minimum(sg, lim)
                su = mx.clip(su, -lim, lim)
            sh = (sg * mx.sigmoid(sg) * su).astype(mx.bfloat16)
            shared = _fast_linear(sh, s.w2).astype(mx.float32)
            return (routed + shared).astype(mx.bfloat16).reshape(orig_shape)

        # Pure MLX fallback (CPU / synthetic test / nb==1)
        logits = mx.matmul(x2.astype(mx.float32), self.gate.weight.astype(mx.float32).T)
        scores = mx.sqrt(mx.logaddexp(mx.zeros_like(logits), logits))
        sel = scores + self.gate.bias.astype(mx.float32)
        idx = mx.argpartition(-sel, kth=topk - 1, axis=-1)[:, :topk].astype(mx.uint32)
        w = mx.take_along_axis(scores, idx, axis=-1)
        w = (w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)) * dcfg.route_scale
        routed = mx.zeros((nb, c.dim), dtype=mx.float32)
        for ti in range(topk):
            ei = idx[:, ti]
            g = mx.gather_qmm(
                x2[:, None, :], self.experts.w1.weight, self.experts.w1.scales, None,
                rhs_indices=ei, transpose=True, group_size=32, bits=4, mode="mxfp4",
            )[:, 0, :].astype(mx.float32)
            u = mx.gather_qmm(
                x2[:, None, :], self.experts.w3.weight, self.experts.w3.scales, None,
                rhs_indices=ei, transpose=True, group_size=32, bits=4, mode="mxfp4",
            )[:, 0, :].astype(mx.float32)
            if lim > 0.0:
                g = mx.minimum(g, lim)
                u = mx.clip(u, -lim, lim)
            h_e = (g * mx.sigmoid(g) * u * w[:, ti : ti + 1]).astype(mx.bfloat16)
            y_e = mx.gather_qmm(
                h_e[:, None, :], self.experts.w2.weight, self.experts.w2.scales, None,
                rhs_indices=ei, transpose=True, group_size=32, bits=4, mode="mxfp4",
            )[:, 0, :].astype(mx.float32)
            routed = routed + y_e
        s = self.shared_experts
        sg = _fast_linear(x2, s.w1).astype(mx.float32)
        su = _fast_linear(x2, s.w3).astype(mx.float32)
        if lim > 0.0:
            sg = mx.minimum(sg, lim)
            su = mx.clip(su, -lim, lim)
        sh = (sg * mx.sigmoid(sg) * su).astype(x2.dtype)
        shared = _fast_linear(sh, s.w2).astype(mx.float32)
        return (routed + shared).astype(x2.dtype).reshape(orig_shape)


class DFly2Block(nn.Module):
    """One 4-stream mHC DFly2 layer (Attention over target KV + block keys, then 128-expert MoE)."""

    def __init__(self, c, dcfg: DFly2Config, layer_idx: int, q_meta: dict):
        super().__init__()
        self._config = c
        self._dcfg = dcfg
        hc = c.hc_mult
        mixw = hc * (hc + 2)
        self.attn_norm = RMSNorm(c.dim, c.norm_eps)
        self.attn = DFly2Attention(c, layer_idx, q_meta)
        self.ffn_norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn = DFly2MoE(c, dcfg, layer_idx, q_meta)
        self.hc_attn_fn = mx.zeros((mixw, hc * c.dim), dtype=mx.float32)
        self.hc_attn_scale = mx.zeros((3,), dtype=mx.float32)
        self.hc_attn_base = mx.zeros((mixw,), dtype=mx.float32)
        self.hc_ffn_fn = mx.zeros((mixw, hc * c.dim), dtype=mx.float32)
        self.hc_ffn_scale = mx.zeros((3,), dtype=mx.float32)
        self.hc_ffn_base = mx.zeros((mixw,), dtype=mx.float32)

    def __call__(
        self,
        h: mx.array,
        pre: mx.array,
        ctx_latent: mx.array,
        ctx_mask: Optional[mx.array],
        cos: mx.array,
        sin: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        c = self._config
        b, length = int(h.shape[0]), int(h.shape[1])
        t_n = b * length
        hc, dim = c.hc_mult, c.dim
        if mx.default_device() != mx.cpu and h.dtype == mx.bfloat16 and 2 <= t_n <= 64:
            hf = h.reshape(t_n, hc * dim)
            coef_a, x_a, _, _ = decode_fused.mix_nb(self, "attn", c, hf, pre.reshape(t_n, hc), out_bf16=True)
            ap, ao, ac = coef_a[:, :hc], coef_a[:, hc : 2 * hc], coef_a[:, 2 * hc :]
            a = self.attn(
                x_a.reshape(b, length, dim), ctx_latent, ctx_mask, cos, sin,
                causal_block=self._dcfg.causal_block,
            ).reshape(t_n, dim)
            coef_f, x_f, _, h2 = decode_fused.mix_nb(
                self, "ffn", c, hf, ap, sub=a, post=ao, comb=ac, out_bf16=True
            )
            fp, fo, fc = coef_f[:, :hc], coef_f[:, hc : 2 * hc], coef_f[:, 2 * hc :]
            f = self.ffn(x_f).reshape(t_n, dim)
            h3 = decode_fused.hc_post_nb(f, h2, fo, fc, c)
            return h3.reshape(b, length, hc, dim), fp.reshape(b, length, hc)

        ap, ao, ac = hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, c)
        a = self.attn(
            self.attn_norm(hc_pre(h, pre)), ctx_latent, ctx_mask, cos, sin,
            causal_block=self._dcfg.causal_block,
        )
        h = hc_post(a, h, ao, ac)
        fp, fo, fc = hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, c)
        f = self.ffn(self.ffn_norm(hc_pre(h, ap)))
        h = hc_post(f, h, fo, fc)
        return h, fp


class DSV41AttentiveCorrection(nn.Module):
    """Per-slot context cross-attention + gated causal intra-block attention."""

    def __init__(self, c, dcfg: DFly2Config, q_meta: dict):
        super().__init__()
        self._config = c
        self._dcfg = dcfg
        p = "hidden_correction.attention"
        self.q_in = _make_linear(2 * c.dim, c.q_lora_rank, q_meta.get(f"{p}.q_in"))
        self.q_norm = RMSNorm(c.q_lora_rank, c.norm_eps)
        self.wq_b = _make_linear(c.q_lora_rank, c.n_heads * c.head_dim, q_meta.get(f"{p}.wq_b"))
        self.attn_sink = mx.zeros((c.n_heads,), dtype=mx.float32)
        self.wo_a = _make_linear(
            c.n_heads * c.head_dim // c.o_groups, c.o_groups * c.o_lora_rank, q_meta.get(f"{p}.wo_a")
        )
        self.wo_b = _make_linear(c.o_groups * c.o_lora_rank, c.dim, q_meta.get(f"{p}.wo_b"))
        self.kv_in = _make_linear(2 * c.dim, c.head_dim, q_meta.get(f"{p}.kv_in"))
        self.kv_norm = RMSNorm(c.head_dim, c.norm_eps)
        self.block_sink = mx.zeros((c.n_heads,), dtype=mx.float32)
        self.block_rel_bias = mx.zeros((c.n_heads, dcfg.acorr_max_block_slots), dtype=mx.float32)
        self.block_gate = nn.Linear(2 * c.dim, c.n_heads, bias=False)
        self.block_gate_bias = mx.zeros((c.n_heads, dcfg.acorr_max_block_slots), dtype=mx.float32)

    def make_block_key(self, inputs_j: mx.array, cos_j: mx.array, sin_j: mx.array) -> mx.array:
        """Project and RoPE-rotate one slot's block key: ``[B, 1, 512]``."""
        c = self._config
        b = int(inputs_j.shape[0])
        bk = self.kv_norm(_fast_linear(inputs_j, self.kv_in))
        bk = _apply_rope_flat(bk.reshape(b, c.head_dim), cos_j, sin_j, c.rope_head_dim)
        return bk.reshape(b, 1, c.head_dim)

    def step(
        self,
        inputs_j: mx.array,
        slot_idx: int,
        cos_j: mx.array,
        sin_j: mx.array,
        ctx_latent: mx.array,
        ctx_mask: Optional[mx.array],
        block_keys_prev: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """Compute attentive correction delta for slot ``slot_idx`` and updated ``block_keys``.

        ``inputs_j``: ``[B, 10240]`` ([h_norm, e_norm]); ``cos_j, sin_j``: ``[B, 32]`` FP32.
        """
        c = self._config
        b = int(inputs_j.shape[0])
        scale = c.head_dim**-0.5

        q = _fast_linear(self.q_norm(_fast_linear(inputs_j, self.q_in)), self.wq_b)
        q = _apply_rope_flat(q.reshape(b, c.n_heads, c.head_dim), cos_j, sin_j, c.rope_head_dim)
        q4 = q.reshape(b, 1, c.n_heads, c.head_dim)

        bk_j = self.make_block_key(inputs_j, cos_j, sin_j)  # [B, 1, 512]
        block_keys = mx.concatenate([block_keys_prev, bk_j], axis=1)  # [B, slot+1, 512]

        # 1. Context attention over paired target layer's latents
        s_ctx = int(ctx_latent.shape[1])
        if s_ctx > 0:
            if ctx_mask is not None:
                alive_ctx = mx.any(ctx_mask, axis=-1)  # [B]
                safe_mask = ctx_mask[:, None, None, :]
            else:
                alive_ctx = None
                safe_mask = None
            ctx_read = mx.fast.scaled_dot_product_attention(
                q4.transpose(0, 2, 1, 3),
                ctx_latent[:, None, :, :].astype(q.dtype),
                ctx_latent[:, None, :, :].astype(q.dtype),
                scale=scale,
                mask=safe_mask,
                sinks=self.attn_sink.astype(q.dtype),
            ).transpose(0, 2, 1, 3).astype(mx.float32)  # [B, 1, 64, 512]
            if alive_ctx is not None:
                ctx_read = mx.where(alive_ctx[:, None, None, None], ctx_read, mx.array(0.0, dtype=mx.float32))
        else:
            ctx_read = mx.zeros((b, 1, c.n_heads, c.head_dim), dtype=mx.float32)

        # 2. Gated causal intra-block read over block_keys [B, slot+1, 512] (<= 6 keys!)
        n_bk = int(block_keys.shape[1])
        q_f = q.astype(mx.float32)  # [B, 64, 512]
        k_f = block_keys.astype(mx.float32)  # [B, n_bk, 512]
        logits_b = mx.matmul(q_f, k_f.transpose(0, 2, 1)) * scale  # [B, 64, n_bk]
        back_idx = mx.array([slot_idx - k for k in range(n_bk)], dtype=mx.int32)
        logits_b = logits_b + mx.take(self.block_rel_bias.astype(mx.float32), back_idx, axis=1)[None, :, :]
        total_b = mx.logaddexp(
            mx.logsumexp(logits_b, axis=-1, keepdims=True),
            self.block_sink.astype(mx.float32)[None, :, None],
        )
        w_b = mx.exp(logits_b - total_b)  # [B, 64, n_bk]
        blk_read = mx.matmul(w_b, k_f)  # [B, 64, 512]
        gate = mx.tanh(
            self.block_gate(inputs_j).astype(mx.float32)
            + self.block_gate_bias.astype(mx.float32)[:, slot_idx][None, :]
        )  # [B, 64]
        read = (ctx_read[:, 0] + blk_read * gate[:, :, None]).astype(inputs_j.dtype)  # [B, 64, 512]

        out = _grouped_wo(read[:, None, :, :], cos_j, sin_j, self.wo_a, self.wo_b, c)[:, 0, :]
        return out, block_keys


class DSV41HiddenCorrection(nn.Module):
    """TreeFlash SwiGLU hidden correction + DSV41AttentiveCorrection."""

    def __init__(self, c, dcfg: DFly2Config, q_meta: dict):
        super().__init__()
        self.hidden_norm = RMSNorm(c.dim, c.norm_eps)
        self.embed_norm = RMSNorm(c.dim, c.norm_eps)
        inter = dcfg.hidden_correction_inter
        self.gate_proj = _make_linear(2 * c.dim, inter, q_meta.get("hidden_correction.gate_proj"))
        self.up_proj = _make_linear(2 * c.dim, inter, q_meta.get("hidden_correction.up_proj"))
        self.down_proj = _make_linear(inter, c.dim, q_meta.get("hidden_correction.down_proj"))
        self.attention = DSV41AttentiveCorrection(c, dcfg, q_meta)

    def init_block_keys(self, h_norm_0: mx.array, anchor_emb: mx.array, cos_0: mx.array, sin_0: mx.array) -> mx.array:
        e_norm_0 = self.embed_norm(anchor_emb.astype(h_norm_0.dtype))
        in_0 = mx.concatenate([h_norm_0, e_norm_0], axis=-1)
        return self.attention.make_block_key(in_0, cos_0, sin_0)

    def step(
        self,
        h_j: mx.array,
        h_norm_j: mx.array,
        prev_emb: mx.array,
        slot_idx: int,
        cos_j: mx.array,
        sin_j: mx.array,
        ctx_latent: mx.array,
        ctx_mask: Optional[mx.array],
        block_keys_prev: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        e_norm_j = self.embed_norm(prev_emb.astype(h_j.dtype))
        in_j = mx.concatenate([h_norm_j, e_norm_j], axis=-1)
        g = _fast_linear(in_j, self.gate_proj).astype(mx.float32)
        u = _fast_linear(in_j, self.up_proj).astype(mx.float32)
        mlp_in = (g * mx.sigmoid(g) * u).astype(h_j.dtype)
        delta_mlp = _fast_linear(mlp_in, self.down_proj)
        delta_attn, block_keys = self.attention.step(
            in_j, slot_idx, cos_j, sin_j, ctx_latent, ctx_mask, block_keys_prev
        )
        return (h_j + delta_mlp + delta_attn).astype(h_j.dtype), block_keys


class DFly2Model(nn.Module):
    """Complete DeepSeek-V4.1 DFly2 drafter."""

    def __init__(self, target_cfg, dcfg: DFly2Config, q_meta: Optional[dict] = None):
        super().__init__()
        q_meta = q_meta or {}
        self._config = target_cfg
        self.cfg = dcfg
        self.mtp_fusion = DFly2MTPFusion(target_cfg, q_meta)
        self.layers = [DFly2Block(target_cfg, dcfg, i, q_meta) for i in range(dcfg.n_layers)]
        self.final_norm = RMSNorm(target_cfg.dim, target_cfg.norm_eps)
        self.hidden_correction = DSV41HiddenCorrection(target_cfg, dcfg, q_meta)

    @classmethod
    def from_pretrained(cls, model_path: str, target_cfg) -> "DFly2Model":
        p = Path(model_path)
        raw_cfg = json.loads((p / "config.json").read_text())
        dcfg = DFly2Config.from_json(raw_cfg, target_cfg)
        q_meta = raw_cfg.get("mlx_quantization") or {}
        model = cls(target_cfg, dcfg, q_meta)
        weights = {}
        for sf in sorted(p.glob("*.safetensors")):
            weights.update(_load_safetensors_with_nocache_gate(sf, return_metadata=False))
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model

    def gather_context_latents(
        self,
        target_caches: Sequence[Any],
        anchor_positions: Sequence[int],
    ) -> Tuple[List[mx.array], List[Optional[mx.array]]]:
        """Gather & unpack per-layer two-segment context latents ``[B, S_ctx, 512]`` BF16:

        DeepSeek-V4.1 DFly2 uses AngelSpec's ``window_global`` two-segment layout:
          1. Global sparse segment: target layer 20's uncompressed FP4 KV cache (``tc[20][2]``)
             at all valid ``top_512`` positions selected by paired layer ``idx_l``'s indexer
             (``0 <= idx < anchor_pos``; NOT filtered against the local window because the
             two segments live in different latent subspaces).
          2. Local window segment: paired target layer ``kv_l``'s own 128-token FP8 window KV
             cache (``tc[kv_l][1]``, already rotated with ``compress_rope_theta = 160000`` YaRN).
        """
        c = self._config
        dcfg = self.cfg
        b = len(target_caches)
        w = dcfg.context_local_window
        kv_src = dcfg.kv_source_layer

        max_pos = max(anchor_positions) if anchor_positions else 0
        if max_pos <= 0:
            empty = mx.zeros((b, 0, c.head_dim), dtype=mx.bfloat16)
            return [empty] * dcfg.n_layers, [None] * dcfg.n_layers

        latents_per_layer: List[mx.array] = []
        masks_per_layer: List[Optional[mx.array]] = []

        for kv_layer, idx_layer in zip(dcfg.target_kv_layers, dcfg.target_index_layers):
            row_latents = []
            row_masks = []
            max_s = 0
            any_mask = False

            for r in range(b):
                tc = target_caches[r]
                pos = int(anchor_positions[r])
                pool = tc[kv_src][2]  # [1, >=pos, 288] packed FP4 (bits=4, gs=16, e4m3_scale=True)
                win = tc[kv_layer][1]  # [1, <=128, 528] packed FP8 (bits=8, gs=32, e4m3_scale=False)
                if pos <= 0 or (
                    (pool is None or int(pool.shape[1]) == 0)
                    and (win is None or int(win.shape[1]) == 0)
                ):
                    row_latents.append(mx.zeros((0, c.head_dim), dtype=mx.bfloat16))
                    row_masks.append(mx.zeros((0,), dtype=mx.bool_))
                    any_mask = True
                    continue

                parts_l = []
                parts_m = []

                # Segment 1: Global top-512 latents from target kv_source_layer (layer 20)
                if pool is not None and int(pool.shape[1]) > 0:
                    avail = min(pos, int(pool.shape[1]))
                    top_idx = getattr(tc[idx_layer], "_dfly_anchor_top", None)
                    if top_idx is not None and int(top_idx.size) > 0:
                        t_ids = top_idx.reshape(-1).astype(mx.int32)
                        t_valid = (t_ids >= 0) & (t_ids < avail)
                        t_safe = mx.where(t_valid, t_ids, mx.array(0, dtype=mx.int32))
                        p_sel = mx.take(pool[0], t_safe, axis=0)
                        g_lat = unpack_activation(
                            p_sel[None], bits=4, group_size=16, e4m3_scale=True
                        )[0]
                        parts_l.append(g_lat)
                        parts_m.append(t_valid)
                        any_mask = True
                    else:
                        take_g = min(avail, dcfg.index_topk)
                        p_slice = pool[0, avail - take_g : avail]
                        g_lat = unpack_activation(
                            p_slice[None], bits=4, group_size=16, e4m3_scale=True
                        )[0]
                        parts_l.append(g_lat)
                        parts_m.append(mx.ones((take_g,), dtype=mx.bool_))

                # Segment 2: Paired target layer's own 128-token FP8 local window KV
                if win is not None and int(win.shape[1]) > 0:
                    win_len = min(pos, int(win.shape[1]), w)
                    w_slice = win[0, -win_len:]
                    w_lat = unpack_activation(
                        w_slice[None], bits=8, group_size=32, e4m3_scale=False
                    )[0]
                    parts_l.append(w_lat)
                    parts_m.append(mx.ones((win_len,), dtype=mx.bool_))

                lat = parts_l[0] if len(parts_l) == 1 else mx.concatenate(parts_l, axis=0)
                msk = parts_m[0] if len(parts_m) == 1 else mx.concatenate(parts_m, axis=0)
                row_latents.append(lat)
                row_masks.append(msk)
                max_s = max(max_s, int(lat.shape[0]))

            # Pad rows to common max_s across batch B
            if b == 1:
                lat_b = row_latents[0][None]
                msk_b = row_masks[0][None] if any_mask else None
            else:
                padded_l, padded_m = [], []
                for lat, msk in zip(row_latents, row_masks):
                    sl = int(lat.shape[0])
                    if sl < max_s:
                        any_mask = True
                        lat = mx.pad(lat, [(0, max_s - sl), (0, 0)])
                        msk = mx.pad(msk, [(0, max_s - sl)], constant_values=False)
                    padded_l.append(lat)
                    padded_m.append(msk)
                lat_b = mx.stack(padded_l, axis=0)
                msk_b = mx.stack(padded_m, axis=0) if any_mask else None

            latents_per_layer.append(lat_b)
            masks_per_layer.append(msk_b)

        return latents_per_layer, masks_per_layer

    def prepare_block(
        self,
        embed_fn,
        prev_hidden: mx.array,
        anchor_ids: mx.array,
        target_caches: Sequence[Any],
        anchor_positions: Sequence[int],
        *,
        draft_length: Optional[int] = None,
    ) -> dict:
        """Run MTPFusion + 3-layer DFly2 backbone and return opaque state for slot-by-slot drafting.

        ``prev_hidden``: ``[B, D]`` target post-final-norm hidden of each anchor's predecessor.
        ``anchor_ids``: ``[B]`` uint32/int32 anchor token IDs.
        """
        c = self._config
        dcfg = self.cfg
        b = int(anchor_ids.shape[0])
        # Always run the full trained block_size (6) so bidirectional intra-block attention
        # matches training distribution identically even when controller depth < block_size - 1.
        width = int(dcfg.block_size)
        dl = width - 1

        # 1. Build [anchor, MASK x dl] embeddings and apply slot-0 MTPFusion
        anc = anchor_ids.reshape(b, 1).astype(mx.int32)
        mask_ids = mx.full((b, dl), dcfg.mask_token_id, dtype=mx.int32)
        ids = mx.concatenate([anc, mask_ids], axis=1)  # [B, width]
        x = embed_fn(ids).astype(mx.bfloat16)  # [B, width, D]
        anc_emb = x[:, 0, :]
        fused_0 = self.mtp_fusion(anc_emb, prev_hidden.reshape(b, c.dim))
        # Mask out fusion if anchor_pos == 0 (no predecessor)
        if any(p <= 0 for p in anchor_positions):
            has_prev = mx.array([p > 0 for p in anchor_positions], dtype=mx.bool_)[:, None]
            fused_0 = mx.where(has_prev, fused_0, anc_emb)
        x = mx.concatenate([fused_0[:, None, :], x[:, 1:, :]], axis=1)

        # 2. RoPE cos/sin for all B * width block positions (compress_rope_theta = 160000 YaRN!)
        positions = [int(p) + j for p in anchor_positions for j in range(width)]
        cos_all, sin_all = decode_fused._cos_sin_nb(c, True, positions)

        # 3. Gather paired target context latents for layers 0, 1, 2
        ctx_latents, ctx_masks = self.gather_context_latents(target_caches, anchor_positions)

        # 4. Run 3 mHC MoE DFly2 blocks
        h = mx.repeat(x[:, :, None, :], c.hc_mult, axis=-2)  # [B, width, 4, D]
        pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), (b, width, c.hc_mult))
        for i, layer in enumerate(self.layers):
            h, pre = layer(h, pre, ctx_latents[i], ctx_masks[i], cos_all, sin_all)
        draft_hidden = self.final_norm(hc_pre(h, pre))  # [B, width, D]

        # 5. Precompute hidden_norm & slot-0 block key for attentive correction
        h_norm_all = self.hidden_correction.hidden_norm(draft_hidden)
        cos_b = cos_all.reshape(b, width, -1)
        sin_b = sin_all.reshape(b, width, -1)
        block_keys = self.hidden_correction.init_block_keys(
            h_norm_all[:, 0, :], anc_emb, cos_b[:, 0, :], sin_b[:, 0, :]
        )

        ac_l = dcfg.acorr_source_layer
        return {
            "draft_hidden": draft_hidden,
            "h_norm_all": h_norm_all,
            "cos_b": cos_b,
            "sin_b": sin_b,
            "ctx_latent": ctx_latents[ac_l],
            "ctx_mask": ctx_masks[ac_l],
            "block_keys": block_keys,
            "width": width,
        }

    def step_hidden(self, state: dict, draft_idx: int, prev_token_ids: mx.array, embed_fn) -> mx.array:
        """Advance slot ``slot_idx = draft_idx + 1`` (1..5), updating ``state['block_keys']``
        and returning corrected hidden ``[B, D]`` ready for the target LM head."""
        slot_idx = int(draft_idx) + 1
        b = int(state["draft_hidden"].shape[0])
        prev_emb = embed_fn(prev_token_ids.reshape(b, 1).astype(mx.int32))[:, 0, :]
        h_corr, new_bk = self.hidden_correction.step(
            state["draft_hidden"][:, slot_idx, :],
            state["h_norm_all"][:, slot_idx, :],
            prev_emb,
            slot_idx,
            state["cos_b"][:, slot_idx, :],
            state["sin_b"][:, slot_idx, :],
            state["ctx_latent"],
            state["ctx_mask"],
            state["block_keys"],
        )
        state["block_keys"] = new_bk
        return h_corr

    def step_hidden_immutable(
        self,
        state: dict,
        draft_idx: int,
        prev_token_ids: mx.array,
        embed_fn,
        *,
        block_keys_in: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Wave-1 in-distribution 1P BFS-HC step returning ``(h_corr, new_block_keys)``
        WITHOUT mutating ``state['block_keys']`` (6 KiB immutable branch snapshot @ B6).

        Enforces the ``acorr_max_block_slots`` / ``block_size`` OOB guard (`L <= 5/15`).
        """
        from omlx.speculative.up5.diffusion_tree_verifier import bfs_hc_check_slot_bounds

        dcfg = self.cfg
        width = int(state.get("width", dcfg.block_size))
        if not bfs_hc_check_slot_bounds(
            int(draft_idx),
            block_size=width,
            acorr_max_block_slots=int(dcfg.acorr_max_block_slots),
            strict_wave1=(width <= 6),
        ):
            raise ValueError(
                f"1P BFS-HC draft_idx={draft_idx} out of bounds for width={width}, "
                f"acorr_max_block_slots={dcfg.acorr_max_block_slots}"
            )
        slot_idx = int(draft_idx) + 1
        bk_prev = state["block_keys"] if block_keys_in is None else block_keys_in
        b = int(state["draft_hidden"].shape[0])
        prev_emb = embed_fn(prev_token_ids.reshape(b, 1).astype(mx.int32))[:, 0, :]
        h_corr, new_bk = self.hidden_correction.step(
            state["draft_hidden"][:, slot_idx, :],
            state["h_norm_all"][:, slot_idx, :],
            prev_emb,
            slot_idx,
            state["cos_b"][:, slot_idx, :],
            state["sin_b"][:, slot_idx, :],
            state["ctx_latent"],
            state["ctx_mask"],
            bk_prev,
        )
        return h_corr, new_bk

    def bfs_hc_expand_wave1(
        self,
        state: dict,
        draft_idx: int,
        fork_token_ids: mx.array,
        embed_fn,
        *,
        block_keys_in: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Batched Wave-1 in-distribution 1P BFS-HC expansion for ``K_forks in [1..8]``.

        ``fork_token_ids``: ``[B, K_forks]``; evaluates all forks in ONE batched
        ``DSV41HiddenCorrection`` call without mutating ``state['block_keys']`` and
        with zero ``C_{j+2:5}`` lookahead (preserving RRSw exactness).
        Returns ``(h_corr [B, K_forks, D], new_block_keys [B, K_forks, slot+1, 512])``.
        """
        from omlx.speculative.up5.diffusion_tree_verifier import (
            K_BFS_HC_MAX_FORKS,
            bfs_hc_check_slot_bounds,
        )

        dcfg = self.cfg
        width = int(state.get("width", dcfg.block_size))
        if not bfs_hc_check_slot_bounds(
            int(draft_idx),
            block_size=width,
            acorr_max_block_slots=int(dcfg.acorr_max_block_slots),
            strict_wave1=(width <= 6),
        ):
            raise ValueError(
                f"1P BFS-HC draft_idx={draft_idx} out of bounds for width={width}, "
                f"acorr_max_block_slots={dcfg.acorr_max_block_slots}"
            )
        b = int(state["draft_hidden"].shape[0])
        toks = fork_token_ids.reshape(b, -1).astype(mx.int32)
        k_forks = int(toks.shape[1])
        if k_forks < 1 or k_forks > K_BFS_HC_MAX_FORKS:
            raise ValueError(f"1P BFS-HC requires 1 <= K_forks <= {K_BFS_HC_MAX_FORKS}, got {k_forks}")

        slot_idx = int(draft_idx) + 1
        bk_prev = state["block_keys"] if block_keys_in is None else block_keys_in
        bk_len = int(bk_prev.shape[1])
        d_dim = int(state["draft_hidden"].shape[-1])
        bk_dim = int(bk_prev.shape[-1])
        n_rep = b * k_forks

        prev_emb = embed_fn(toks.reshape(n_rep, 1))[:, 0, :]
        h_j = mx.repeat(state["draft_hidden"][:, slot_idx, :], k_forks, axis=0)
        h_nj = mx.repeat(state["h_norm_all"][:, slot_idx, :], k_forks, axis=0)
        cos_j = mx.repeat(state["cos_b"][:, slot_idx, :], k_forks, axis=0)
        sin_j = mx.repeat(state["sin_b"][:, slot_idx, :], k_forks, axis=0)
        ctx_lat = mx.repeat(state["ctx_latent"], k_forks, axis=0)
        ctx_msk = (
            mx.repeat(state["ctx_mask"], k_forks, axis=0)
            if state["ctx_mask"] is not None
            else None
        )
        bk_rep = mx.repeat(bk_prev, k_forks, axis=0)
        h_corr, new_bk = self.hidden_correction.step(
            h_j, h_nj, prev_emb, slot_idx, cos_j, sin_j, ctx_lat, ctx_msk, bk_rep
        )
        return (
            h_corr.reshape(b, k_forks, d_dim),
            new_bk.reshape(b, k_forks, bk_len + 1, bk_dim),
        )
