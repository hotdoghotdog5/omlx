# SPDX-License-Identifier: MIT
"""V4.1 DSpark stages, following the published single-pass mHC forward.

The physical context ring is shared with the V4 implementation. Draft keys
never enter that ring. Server acceptance/rollback is a separate integration.
"""

import os
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn

from ..mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache
from . import decode_fused, decode_moe
from .head import project_logits, project_logits_coarse_q4
from .language import Attention, Block, RMSNorm, hc_mixes, hc_post, hc_pre, rope
from .quantization import QuantizedProjection, quantize_activation


def fast_dspark_enabled() -> bool:
    """Enable lossless DSpark optimizations (MXFP8 wo_a NAX, fused DSparkBlock, Q4 draft logits, Q8 MarkovHead)."""
    val = os.environ.get("OMLX_V41_FAST_DSPARK", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def nax_dspark_attn_enabled() -> bool:
    """Use fused Metal 4 NAX DSparkAttention (BF16->FP32 NAX + FP32 sink + inv-RoPE + act_quant)."""
    val = os.environ.get("OMLX_V41_NAX_DSPARK_ATTN", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


class DSparkAttention(Attention):
    def append_context(self, main_x, cache, *, start_offset=None):
        c = self._config
        start = cache.offset if start_offset is None else start_offset
        positions = range(start, start + main_x.shape[1])
        kv = quantize_activation(
            rope(self.kv_norm(self.wkv(main_x)), positions, c, False)
        )
        cache.append(kv[:, None], start_offset=start_offset)
        if getattr(self, "_omlx_batched_rings", None) is not None:
            object.__setattr__(self, "_omlx_batched_rings", None)

    def append_context_rows(self, main_xs, caches, *, projected_cat=None, row_lens=None):
        """append_context for several requests' newly committed rows in one projection."""
        c = self._config
        if projected_cat is not None and row_lens is not None:
            positions = [
                p
                for l_i, item in zip(row_lens, caches)
                for p in range(item.offset, item.offset + l_i)
            ]
            kv = quantize_activation(
                rope(self.kv_norm(self.wkv(projected_cat)), positions, c, False)
            )
            lens_seq = row_lens
        else:
            lens_seq = [int(x.shape[1]) for x in main_xs]
            positions = [
                p
                for l_i, item in zip(lens_seq, caches)
                for p in range(item.offset, item.offset + l_i)
            ]
            kv = quantize_activation(
                rope(self.kv_norm(self.wkv(mx.concatenate(main_xs, axis=1))), positions, c, False)
            )
        b_n = len(caches)
        if (
            b_n >= 2
            and mx.default_device() != mx.cpu
            and fast_dspark_enabled()
            and kv.dtype == mx.bfloat16
            and int(kv.shape[-1]) == 512
            and all(
                item.keys is not None
                and item.keys.dtype == mx.bfloat16
                and int(item.keys.shape[2]) == item.max_size
                and item.max_size == caches[0].max_size
                and 0 < l_i < item.max_size
                for l_i, item in zip(lens_seq, caches)
            )
        ):
            from . import decode_layer as DL

            w_ring = int(caches[0].max_size)
            c_ids = tuple(id(item) for item in caches)
            c_gens = tuple(getattr(item, "_ring_gen", -1) for item in caches)
            prev_br = getattr(self, "_omlx_batched_rings", None)
            if prev_br is not None and prev_br[0] == c_ids and prev_br[1] == c_gens:
                old_rings = prev_br[2]
            else:
                old_rings = mx.concatenate([item.keys[:, 0] for item in caches], axis=0)
            meta_list = []
            at = 0
            for l_i, item in zip(lens_seq, caches):
                meta_list.extend((int(item.offset % w_ring), l_i, at))
                at += l_i
            if len(meta_list) < 8:
                meta_list.extend([0] * (8 - len(meta_list)))
            meta_arr = mx.array(meta_list, dtype=mx.int32)
            (new_rings,) = DL.dspark_ring_update_batch_kernel()(
                inputs=[mx.contiguous(old_rings), mx.contiguous(kv[0]), meta_arr],
                grid=(b_n * w_ring * 64, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(b_n, w_ring, 512)],
                output_dtypes=[mx.bfloat16],
            )
            new_gens = []
            for b_i, (l_i, item) in enumerate(zip(lens_seq, caches)):
                item.keys = new_rings[b_i : b_i + 1, None]
                item.offset += l_i
                ng = getattr(item, "_ring_gen", 0) + 1
                item._ring_gen = ng
                new_gens.append(ng)
            object.__setattr__(self, "_omlx_batched_rings", (c_ids, tuple(new_gens), new_rings))
            return
        if getattr(self, "_omlx_batched_rings", None) is not None:
            object.__setattr__(self, "_omlx_batched_rings", None)
        at = 0
        for l_i, item in zip(lens_seq, caches):
            item.append(kv[:, None, at : at + l_i])
            at += l_i

    def _fast_dspark_attn_flags(self):
        flags = getattr(self, "_omlx_fast_dspark_attn", None)
        if flags is None:
            has_woa = decode_fused._woa_mxfp8(self) is not None
            has_wqb = decode_moe.weight_format(self.wq_b) in (decode_moe.MXFP8, decode_moe.MXFP8_2D)
            has_wob = decode_moe.weight_format(self.wo_b) in (decode_moe.MXFP8, decode_moe.MXFP8_2D)
            flags = (has_woa, has_wqb, has_wob)
            object.__setattr__(self, "_omlx_fast_dspark_attn", flags)
        return flags

    def __call__(self, x, cache, *, cos_sin=None, draft_lengths=None):
        c = self._config
        caches = cache if isinstance(cache, list) else [cache]
        batch, length, _ = x.shape
        t_n = batch * length
        positions = [p for item in caches for p in range(item.offset, item.offset + length)]

        def flat(t):
            return t.reshape(1, batch * length, *t.shape[2:])

        use_fast = (
            fast_dspark_enabled()
            and mx.default_device() != mx.cpu
            and 2 <= t_n <= 512
        )
        has_woa, has_wqb, has_wob = self._fast_dspark_attn_flags() if use_fast else (False, False, False)

        cos, sin = cos_sin if cos_sin is not None else (None, None)
        sizes = [item.keys.shape[2] for item in caches]
        top = max(sizes)
        s_len = top + length
        can_nax_attn = (
            use_fast
            and has_woa
            and nax_dspark_attn_enabled()
            and c.n_heads == 64
            and c.head_dim == 512
            and c.rope_head_dim == 64
            and 1 <= s_len <= 192
        )
        # Wave 19: fuse wq_a + wkv MXFP8 into one weight read when t_n > 16, and defer
        # Q RoPE into dspark_attn_nax_ropeq_kernel (0.000000 bit-exact, skips 3x rope_activation).
        can_fused_qakv = (
            use_fast
            and t_n > decode_fused.FUSED_GEMV_MAX_NB
            and decode_moe.weight_format(self.wq_a) in (decode_moe.MXFP8, decode_moe.MXFP8_2D)
            and decode_moe.weight_format(self.wkv) in (decode_moe.MXFP8, decode_moe.MXFP8_2D)
            and getattr(self.wq_a, "quantize_input", False) == getattr(self.wkv, "quantize_input", False)
            and x.dtype == mx.bfloat16
        )
        if can_fused_qakv:
            fab = decode_fused._get_fused_ab(self.wq_a, self.wkv)
        else:
            fab = None
        if fab is not None:
            wab, sab, bab, na_q = fab
            x_qakv = x.reshape(t_n, -1)
            if getattr(self.wq_a, "quantize_input", False):
                x_qakv = quantize_activation(x_qakv)
            qakv = decode_moe.qmm_pad6(
                x_qakv, wab, sab, bab,
                group_size=self.wq_a.group_size, bits=self.wq_a.bits, mode=self.wq_a.mode,
            )
            qa_2d, kv_2d = qakv[:, :na_q], qakv[:, na_q:]
        else:
            qa_2d, kv_2d = None, None

        defer_q_rope = bool(can_nax_attn and has_wqb and t_n > decode_fused.FUSED_GEMV_MAX_NB)
        draft_kv = None
        if use_fast and has_wqb:
            if cos is None:
                cos, sin = decode_fused._cos_sin_nb(c, False, positions)
            if (
                qa_2d is not None
                and kv_2d is not None
                and c.head_dim == 512
                and c.rope_head_dim == 64
                and qa_2d.dtype == mx.bfloat16
                and kv_2d.dtype == mx.bfloat16
            ):
                from . import decode_layer as _DL_ds

                eps_ds, _ = decode_fused._scalars(c)
                qr, dkv_2d = _DL_ds.dspark_attn_mid_kernel()(
                    inputs=[
                        mx.contiguous(qa_2d),
                        mx.contiguous(kv_2d),
                        self.q_norm.weight,
                        self.kv_norm.weight,
                        mx.contiguous(cos),
                        mx.contiguous(sin),
                        eps_ds,
                    ],
                    template=[("QR", int(c.q_lora_rank))],
                    grid=(128, t_n, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(t_n, int(c.q_lora_rank)), (t_n, 512)],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
                draft_kv = dkv_2d.reshape(batch, length, 512)
            else:
                qa_in = qa_2d if qa_2d is not None else self.wq_a(x).reshape(t_n, -1)
                qr = self.q_norm(qa_in)
                qr = quantize_activation(qr)
            wqb_q4 = getattr(self.wq_b, "_omlx_q4_shadow", None) if (defer_q_rope and batch >= 4) else None
            if wqb_q4 is not None:
                q = mx.quantized_matmul(
                    qr.astype(mx.bfloat16), wqb_q4[0], wqb_q4[1], wqb_q4[2],
                    transpose=True, group_size=64, bits=4, mode="affine",
                ).reshape(batch, length, c.n_heads, c.head_dim)
            else:
                q_in_wqb = qr if defer_q_rope else qr.astype(mx.float32)
                q = decode_fused.wqb_rope_nb(
                    self, q_in_wqb, cos, sin, c, mma=True, defer_rope=defer_q_rope
                ).reshape(batch, length, c.n_heads, c.head_dim)
        else:
            q = rope(
                flat(self.wq_b(self.q_norm(qa_2d.reshape(batch, length, -1) if qa_2d is not None else self.wq_a(x))).reshape(batch, length, c.n_heads, c.head_dim)),
                positions,
                c,
                False,
            ).reshape(batch, length, c.n_heads, c.head_dim)
        if draft_kv is None:
            kv_raw = kv_2d.reshape(batch, length, -1) if kv_2d is not None else self.wkv(x)
            draft_kv = quantize_activation(
                rope(flat(self.kv_norm(kv_raw)), positions, c, False)
            ).reshape(batch, length, -1)
        has_end_mask = (
            draft_lengths is not None
            and len(draft_lengths) == batch
            and any(int(dl) < length for dl in draft_lengths)
        )
        if batch == 1:
            rings = caches[0].keys[:, 0]
            mask = None
        else:
            all_same = min(sizes) == top
            prev_br = getattr(self, "_omlx_batched_rings", None) if all_same else None
            if (
                prev_br is not None
                and len(prev_br[0]) == batch
                and prev_br[0] == tuple(id(item) for item in caches)
                and prev_br[1] == tuple(getattr(item, "_ring_gen", -1) for item in caches)
            ):
                rings = prev_br[2]
            else:
                rings = mx.concatenate(
                    [item.keys[:, 0] for item in caches]
                    if all_same
                    else [mx.pad(item.keys[:, 0], [(0, 0), (top - size, 0), (0, 0)]) if size < top else item.keys[:, 0] for item, size in zip(caches, sizes)]
                )
            mask = None
            if not all_same:
                mask = mx.arange(top + length) >= mx.array([top - size for size in sizes])[:, None, None, None]
        if has_end_mask:
            end_m = mx.arange(top + length) < mx.array([top + int(dl) for dl in draft_lengths])[:, None, None, None]
            mask = end_m if mask is None else (mask & end_m)
        s_len = top + length
        if (
            can_nax_attn
            and q.dtype == mx.bfloat16
            and rings.dtype == mx.bfloat16
            and draft_kv.dtype == mx.bfloat16
        ):
            from . import decode_layer as DL

            if cos is None:
                cos, sin = decode_fused._cos_sin_nb(c, False, positions)
            has_start_mask = 1 if (batch > 1 and min(sizes) != top) else 0
            # Pad params & mask_starts to >= 8 int32s so MLX always binds `device` address space.
            b_stride = max(8, batch) if has_end_mask else 0
            ms_list = [top - size for size in sizes] if has_start_mask else [0] * batch
            if len(ms_list) < max(8, batch):
                ms_list = ms_list + [0] * (max(8, batch) - len(ms_list))
            if has_end_mask:
                me_list = [top + int(dl) for dl in draft_lengths]
                if len(me_list) < b_stride:
                    me_list = me_list + [s_len] * (b_stride - len(me_list))
                ms_list = ms_list + me_list
            ms_arr = mx.array(ms_list, dtype=mx.int32)
            sink_f32 = getattr(self, "_omlx_attn_sink_f32", None)
            if sink_f32 is None or sink_f32[0] is not self.attn_sink:
                s32 = self.attn_sink.astype(mx.float32)
                mx.eval(s32)
                sink_f32 = (self.attn_sink, s32)
                object.__setattr__(self, "_omlx_attn_sink_f32", sink_f32)
            if top > 0 and top % 32 == 0:
                params_arr = mx.array([length, s_len, b_stride, top, 0, 0, 0, 0], dtype=mx.int32)
                ds_attn_k = (
                    DL.dspark_attn_nax_ropeq_split_kernel()
                    if defer_q_rope
                    else DL.dspark_attn_nax_split_kernel()
                )
                (oq,) = ds_attn_k(
                    inputs=[
                        mx.contiguous(q.reshape(t_n, 64, 512)),
                        mx.contiguous(rings),
                        mx.contiguous(draft_kv),
                        sink_f32[1],
                        mx.contiguous(cos),
                        mx.contiguous(sin),
                        ms_arr,
                        params_arr,
                    ],
                    template=[("HAS_MASK", has_start_mask)],
                    grid=(4 * 128, t_n, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(t_n, 64 * 512)],
                    output_dtypes=[mx.bfloat16],
                )
            else:
                kv = mx.concatenate([rings, draft_kv], axis=1)
                params_arr = mx.array([length, s_len, b_stride, 0, 0, 0, 0, 0], dtype=mx.int32)
                ds_attn_k = DL.dspark_attn_nax_ropeq_kernel() if defer_q_rope else DL.dspark_attn_nax_kernel()
                (oq,) = ds_attn_k(
                    inputs=[
                        mx.contiguous(q.reshape(t_n, 64, 512)),
                        mx.contiguous(kv),
                        sink_f32[1],
                        mx.contiguous(cos),
                        mx.contiguous(sin),
                        ms_arr,
                        params_arr,
                    ],
                    template=[("HAS_MASK", has_start_mask)],
                    grid=(4 * 128, t_n, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(t_n, 64 * 512)],
                    output_dtypes=[mx.bfloat16],
                )
            yq = decode_fused.woa_nb(self, oq, c, mma=True, out_bf16=(not has_wob or t_n > decode_fused.FUSED_GEMV_MAX_NB))
            wob_q4 = getattr(self.wo_b, "_omlx_q4_shadow", None) if (batch >= 4 and t_n > decode_fused.FUSED_GEMV_MAX_NB) else None
            if wob_q4 is not None:
                y = mx.quantized_matmul(
                    yq.astype(mx.bfloat16), wob_q4[0], wob_q4[1], wob_q4[2],
                    transpose=True, group_size=64, bits=4, mode="affine",
                )
                return y.reshape(batch, length, -1)
            if has_wob:
                y, _ = decode_fused.gemv_fp8_nb(yq, self.wo_b, None, mma=True)
                return y.reshape(batch, length, -1)
            return self.wo_b(yq.astype(q.dtype).reshape(batch, length, -1))
        kv = mx.concatenate([rings, draft_kv], axis=1)
        # V4.1 does not apply V4's per-head query RMS normalization.
        # The checkpoint's sink and attention accumulation are FP32. SDPA
        # requires a matching sink dtype, so promote this small draft block
        # instead of rounding the learned sink down to BF16.
        out = (
            mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32).transpose(0, 2, 1, 3),
                kv[:, None].astype(mx.float32),
                kv[:, None].astype(mx.float32),
                scale=c.head_dim**-0.5,
                mask=mask,
                sinks=self.attn_sink.astype(mx.float32),
            )
            .transpose(0, 2, 1, 3)
            .astype(q.dtype)
        )
        out = rope(flat(out), positions, c, False, inverse=True).reshape(
            batch, length, c.n_heads, c.head_dim
        )
        # 1017 reference DSparkAttention: act_quant(o) before the wo_a einsum.
        if use_fast and has_woa:
            oq = quantize_activation(out.reshape(t_n, -1))
            yq = decode_fused.woa_nb(self, oq, c, mma=True, out_bf16=(not has_wob or t_n > decode_fused.FUSED_GEMV_MAX_NB))
            if has_wob:
                y, _ = decode_fused.gemv_fp8_nb(yq, self.wo_b, None, mma=True)
                return y.reshape(batch, length, -1)
            return self.wo_b(yq.astype(out.dtype).reshape(batch, length, -1))
        grouped = quantize_activation(out.reshape(batch, length, c.o_groups, -1))
        if isinstance(self.wo_a, QuantizedProjection) and self.wo_a.mode == "mxfp8":
            x_g = grouped.reshape(batch * length, c.o_groups, -1).swapaxes(0, 1)
            wq_g = self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
            # 2D MXFP8 scales expanded to 1D via ephemeral_1d_scales() before quantized_matmul
            ws_g = self.wo_a.ephemeral_1d_scales().reshape(c.o_groups, c.o_lora_rank, -1)
            proj = (
                mx.quantized_matmul(
                    x_g, wq_g, ws_g, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                .swapaxes(0, 1)
                .reshape(batch, length, -1)
            )
            return self.wo_b(proj)
        weight = self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        return self.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))


class MarkovHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab_size, c.dspark_markov_rank)
        self.head = nn.Linear(c.dspark_markov_rank, c.vocab_size, bias=False)

    def _get_q8_head(self):
        w = self.head.weight
        cached = getattr(self, "_omlx_q8_markov", None)
        if cached is not None and cached[0] is w:
            return cached[1]
        wq, sc, bi = mx.quantize(w, group_size=64, bits=8, mode="affine")
        mx.eval(wq, sc, bi)
        packed = (wq, sc, bi)
        object.__setattr__(self, "_omlx_q8_markov", (w, packed))
        return packed

    def __call__(self, ids, *, return_bf16: bool = False):
        embedding = self.embed(ids)
        w = self.head.weight
        if (
            fast_dspark_enabled()
            and mx.default_device() != mx.cpu
            and w.ndim == 2
            and w.dtype == mx.bfloat16
            and int(w.shape[0]) >= 32768
            and int(w.shape[1]) % 64 == 0
        ):
            wq, sc, bi = self._get_q8_head()
            orig_shape = embedding.shape
            e_2d = embedding.reshape(-1, int(w.shape[1])).astype(mx.bfloat16)
            m_rows = int(e_2d.shape[0])
            tiled_mh = getattr(self, "_omlx_tiled_markov", None)
            if (
                tiled_mh is not None
                and tiled_mh[0] is w
                and 1 <= m_rows <= 64
                and decode_fused.nax_aff8_dense_enabled()
            ):
                from .moe_expert_tiled import aff8_tiled_nax

                _, wp, n_o, k_i = tiled_mh
                if m_rows <= 8:
                    raw = aff8_tiled_nax(e_2d, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=2, mt=1, sg_m=1)
                elif m_rows <= 15:
                    raw = aff8_tiled_nax(e_2d, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=2, mt=1, sg_m=2)
                elif m_rows <= 24:
                    # Wave 36 cold-DRAM optimum on MarkovHead [129280, 256]: 0.167ms vs 0.253ms!
                    raw = aff8_tiled_nax(e_2d, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=1, mt=1, sg_m=4)
                else:
                    # Wave 36 cold-DRAM optimum for m_rows=25..64: 0.173ms vs 0.253ms!
                    raw = aff8_tiled_nax(e_2d, wp, n_out=n_o, k_in=k_i, ks=1, sg_n=2, mt=1, sg_m=4)
            elif (
                1 <= m_rows <= 8
                and int(w.shape[0]) % 128 == 0
                and decode_fused.nax_aff8_dense_enabled()
            ):
                from .moe_expert_tiled import aff8_regdirect_nax

                raw = aff8_regdirect_nax(
                    e_2d, wq, sc, bi, ks=1, sg_n=2, mt=1
                )
            else:
                raw = decode_moe.qmm_pad6(
                    e_2d, wq, sc, bi, group_size=64, bits=8, mode="affine"
                )
            logits = (
                raw if return_bf16 else raw.astype(mx.float32)
            ).reshape(*orig_shape[:-1], int(w.shape[0]))
            return logits, embedding
        return (
            project_logits(embedding, w),
            embedding,
        )


class ConfidenceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.dim + c.dspark_markov_rank, 1, bias=False)

    def __call__(self, h, markov):
        joined = mx.concatenate([h, markov], axis=-1).astype(mx.float32)
        return (joined @ self.proj.weight.astype(mx.float32).T).squeeze(-1)


def _dspark_sorted_mxfp4_moe(moe, x_2d, c):
    """Sorted MXFP4 routed MoE + fused MXFP8 shared_experts for DSpark batches (t_n > 16)."""
    from .activation import quantize_paired_swiglu_activation, quantize_swiglu_activation

    nb, dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    e, s = moe.experts, moe.shared_experts
    ne = int(c.n_routed_experts)
    topk = int(c.n_activated_experts)
    _env_topk = int(os.environ.get("OMLX_V41_DSPARK_TOPK", "0") or "0")
    if _env_topk > 0 and _env_topk < topk and nb >= 24:
        topk = _env_topk
    inter = int(c.moe_inter_dim)
    m_slots = nb * topk

    can_nax_mxfp4 = (
        mx.default_device() != mx.cpu
        and e.w1.mode == "mxfp4"
        and e.w3.mode == "mxfp4"
        and e.w2.mode == "mxfp4"
        and e.w1.group_size == 32
        and e.w3.group_size == 32
        and e.w2.group_size == 32
        and dim % 128 == 0
        and inter % 128 == 0
        and ne <= 512
        and topk <= 8
        and nb <= 512
    )
    if can_nax_mxfp4:
        from .moe_expert_tiled import (
            _nb_i32,
            gather_qmm_fused_w13_mxfp4_nax,
            gather_qmm_w2_mxfp4_nax,
        )

        max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
        # Wave 38: Use BN=16 NAX gate + Wave 36 1s/2s csort for nb >= 16 (-0.08 to -0.13ms across 3L
        # DSpark at nb=16..48 on real NE=128 vs splitk_gate, and replaces legacy O(M^2) route at nb > 48!).
        use_splitk_gate = (
            decode_moe._fused_moe_route_enabled()
            and 8 <= nb <= 15
            and m_slots <= 512
            and ne % 32 == 0
            and dim % 256 == 0
            and x_2d.dtype == mx.bfloat16
            and moe.gate.weight.dtype == mx.bfloat16
        )
        if use_splitk_gate:
            sk_g = 16
            u32_g = 1 if nb >= 17 else 0
            ht16_g = 0
            p_scores, xq = decode_moe._gate_splitk_nax_kernel()(
                inputs=[mx.contiguous(x_2d), mx.contiguous(moe.gate.weight), _nb_i32(nb)],
                template=[("NE", ne), ("DIM", dim), ("SPLIT_K", sk_g), ("USE_32", u32_g), ("HAS_TAIL16", ht16_g)],
                grid=((ne // 32) * 32, sk_g, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(sk_g, nb, ne), (nb, dim)],
                output_dtypes=[mx.float32, mx.bfloat16],
            )
            _, tok_idx, inv, w_sorted, _, tile_table, _, _ = decode_moe._route_sort_tile_splitk_kernel()(
                inputs=[
                    p_scores,
                    moe.gate.bias,
                    decode_moe._const((c.route_scale,)),
                    decode_moe._const((getattr(c, "gate_temp", 1.0),)),
                ],
                template=[("NE", ne), ("TOPK", topk), ("BM", 16), ("SPLIT_K", sk_g)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (m_slots,), (m_slots,), (m_slots,), (m_slots,),
                    (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,),
                ],
                output_dtypes=[
                    mx.uint32, mx.int32, mx.int32, mx.float32,
                    mx.int32, mx.int32, mx.int32, mx.float32,
                ],
            )
        else:
            scores, xq = decode_moe._gate(moe, x_2d, c, out_bf16=True)
            scores = scores.reshape(nb, ne)
            xq = xq.reshape(nb, dim)
            if decode_moe._fused_moe_route_enabled() and m_slots <= 1024:
                if nb >= 25:
                    flat_idx, w_2d_flat = decode_moe._route_s1_topk_kernel()(
                        inputs=[mx.contiguous(scores.astype(mx.float32)), mx.contiguous(moe.gate.bias.astype(mx.float32)), decode_moe._const((c.route_scale,))],
                        template=[("NE", ne), ("TOPK", topk)],
                        grid=(nb * 32, 1, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(m_slots,), (m_slots,)],
                        output_dtypes=[mx.int32, mx.float32],
                    )
                    _, tok_idx, inv, w_sorted, _, tile_table = decode_moe._route_s2_csort_kernel()(
                        inputs=[flat_idx, w_2d_flat],
                        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                        grid=(512, 1, 1),
                        threadgroup=(512, 1, 1),
                        output_shapes=[
                            (m_slots,), (m_slots,), (m_slots,), (m_slots,),
                            (ne + 1,), (1 + max_tiles * 3,),
                        ],
                        output_dtypes=[
                            mx.uint32, mx.int32, mx.int32, mx.float32,
                            mx.int32, mx.int32,
                        ],
                    )
                else:
                    _, tok_idx, inv, w_sorted, _, tile_table, _, _ = decode_moe._route_1s_csort_kernel()(
                        inputs=[mx.contiguous(scores.astype(mx.float32)), mx.contiguous(moe.gate.bias.astype(mx.float32)), decode_moe._const((c.route_scale,))],
                        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                        grid=(512, 1, 1),
                        threadgroup=(512, 1, 1),
                        output_shapes=[
                            (m_slots,), (m_slots,), (m_slots,), (m_slots,),
                            (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,),
                        ],
                        output_dtypes=[
                            mx.uint32, mx.int32, mx.int32, mx.float32,
                            mx.int32, mx.int32, mx.int32, mx.float32,
                        ],
                    )
            elif m_slots <= 1024:
                _, tok_idx, inv, w_sorted, _, tile_table, _, _ = decode_moe._route_sort_tile_kernel()(
                    inputs=[
                        mx.contiguous(scores.astype(mx.float32)),
                        mx.contiguous(moe.gate.bias.astype(mx.float32)),
                        decode_moe._const((c.route_scale,)),
                    ],
                    template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[
                        (m_slots,), (m_slots,), (m_slots,), (m_slots,),
                        (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,),
                    ],
                    output_dtypes=[
                        mx.uint32, mx.int32, mx.int32, mx.float32,
                        mx.int32, mx.int32, mx.int32, mx.float32,
                    ],
                )
            else:
                # W14-09 zero-nerf override: for m_slots > 1024, bypass fixed-1024 threadgroup
                # sel_e/sel_w in _route_sort_tile_kernel() while keeping tiled NAX MoE active.
                from .moe_expert_tiled import build_tile_table_sorted

                scores_f32 = scores.astype(mx.float32)
                biased = scores_f32 + moe.gate.bias.astype(mx.float32)
                idx_2d = mx.argpartition(-biased, kth=topk - 1, axis=-1)[:, :topk]
                w_raw = mx.take_along_axis(scores_f32, idx_2d, axis=-1)
                w_2d = (w_raw / (mx.sum(w_raw, axis=-1, keepdims=True) + 1e-20)) * c.route_scale
                flat = idx_2d.reshape(-1)
                order = mx.argsort(flat)
                inv = mx.argsort(order).astype(mx.int32)
                rhs_s = flat[order]
                tok_idx = (order // topk).astype(mx.int32)
                w_sorted = w_2d.reshape(-1)[order].astype(mx.float32)
                tile_table = build_tile_table_sorted(rhs_s, ne, bm=16)
        tiled_aff13 = getattr(e, "_omlx_tiled_aff_w13", None)
        tiled_aff2 = getattr(e, "_omlx_tiled_aff_w2", None)
        tiled_ds13 = getattr(e, "_omlx_tiled_mxfp4_w13", None)
        tiled_ds2 = getattr(e, "_omlx_tiled_mxfp4_w2", None)
        if tiled_aff13 is not None and tiled_aff2 is not None:
            from .moe_expert_tiled import (
                gather_qmm_fused_w13_tiled_nax,
                gather_qmm_w2_tiled_nax,
            )

            dw13_pk, b13, d_inter, d_dim, _ = tiled_aff13
            dw2_pk, _, _, _, _ = tiled_aff2
            h = gather_qmm_fused_w13_tiled_nax(
                xq, dw13_pk, w_sorted, tok_idx, tile_table,
                n_out=d_inter, k_in=d_dim, bits=b13, swiglu_limit=c.swiglu_limit, direct_x=False,
            )
            r = gather_qmm_w2_tiled_nax(
                h, dw2_pk, tile_table,
                n_out=d_dim, k_in=d_inter, ks=2,
            )
        elif tiled_ds13 is not None and tiled_ds2 is not None:
            from .moe_expert_tiled import (
                gather_qmm_fused_w13_mxfp4_tiled_nax,
                gather_qmm_w2_mxfp4_tiled_nax,
            )

            dw13_pk, d_inter, d_dim, _ = tiled_ds13
            dw2_pk, _, _, _ = tiled_ds2
            h = gather_qmm_fused_w13_mxfp4_tiled_nax(
                xq, dw13_pk, w_sorted, tok_idx, tile_table,
                n_out=d_inter, k_in=d_dim, swiglu_limit=c.swiglu_limit, ks=(2 if nb >= 24 else 1),
            )
            r = gather_qmm_w2_mxfp4_tiled_nax(
                h, dw2_pk, tile_table,
                n_out=d_dim, k_in=d_inter, ks=2,
            )
        else:
            h = gather_qmm_fused_w13_mxfp4_nax(
                xq, e.w1.weight, e.w1.scales, e.w3.weight, e.w3.scales,
                w_sorted, tok_idx, tile_table,
                swiglu_limit=c.swiglu_limit, ks=1,
            )
            r = gather_qmm_w2_mxfp4_nax(
                h, e.w2.weight, e.w2.scales, tile_table, bn=32, ks=2,
            )
        r_sorted = r
    else:
        scores, xq = decode_moe._gate(moe, x_2d, c, out_bf16=True)
        scores = scores.reshape(nb, ne)
        xq = xq.reshape(nb, dim)
        biased = scores + moe.gate.bias
        idx_2d = mx.argpartition(-biased, kth=topk - 1, axis=-1)[:, :topk]
        w_raw = mx.take_along_axis(scores, idx_2d, axis=-1)
        w_2d = (w_raw / (mx.sum(w_raw, axis=-1, keepdims=True) + 1e-20)) * c.route_scale
        flat = idx_2d.reshape(-1)
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        rhs_s = flat[order]
        xs = xq[order // topk][:, None, :]
        ws = w_2d.reshape(-1)[order][:, None]
        g = mx.gather_qmm(
            xs, e.w1.weight, e.w1.scales, None, rhs_indices=rhs_s,
            transpose=True, group_size=e.w1.group_size, bits=e.w1.bits, mode=e.w1.mode, sorted_indices=True,
        )
        u = mx.gather_qmm(
            xs, e.w3.weight, e.w3.scales, None, rhs_indices=rhs_s,
            transpose=True, group_size=e.w3.group_size, bits=e.w3.bits, mode=e.w3.mode, sorted_indices=True,
        )
        h = quantize_swiglu_activation(g, u, ws, mx.bfloat16, c.swiglu_limit)
        r_sorted = mx.gather_qmm(
            h, e.w2.weight, e.w2.scales, None, rhs_indices=rhs_s,
            transpose=True, group_size=e.w2.group_size, bits=e.w2.bits, mode=e.w2.mode, sorted_indices=True,
        )
    if (
        mx.default_device() != mx.cpu
        and 2 <= nb <= 512
        and getattr(s.w1, "mode", None) == "mxfp8"
        and getattr(s.w3, "mode", None) == "mxfp8"
        and getattr(s.w2, "mode", None) == "mxfp8"
        and getattr(s.w1, "is_2d_scales", False) == getattr(s.w3, "is_2d_scales", False)
        and getattr(s.w1, "group_size", 0) == 32
        and getattr(s.w2, "group_size", 0) == 32
        and dim % 128 == 0
        and inter % 128 == 0
        and xq.dtype == mx.bfloat16
        and r_sorted.dtype == mx.bfloat16
    ):
        from .moe_expert_tiled import shared_w13_mxfp8_nax, shared_w2_combine_mxfp8_nax

        # W14-08: SCALE_2D inferred automatically inside shared_w13_mxfp8_nax & shared_w2_combine_mxfp8_nax.
        sh = shared_w13_mxfp8_nax(
            xq, s.w1.weight, s.w1.scales, s.w3.weight, s.w3.scales,
            swiglu_limit=float(c.swiglu_limit or 0.0), ks=2,
        )
        return shared_w2_combine_mxfp8_nax(
            sh, s.w2.weight, s.w2.scales, r_sorted, inv.astype(mx.uint32),
            topk=topk, ks=2,
        )
    fw = decode_moe._get_fused_shared_w13(s)
    if fw is not None:
        gu = decode_moe.qmm_pad6(
            xq, fw[0], fw[1], fw[2],
            group_size=s.w1.group_size, bits=s.w1.bits, mode=s.w1.mode,
        )
        sh = quantize_paired_swiglu_activation(gu, None, mx.bfloat16, c.swiglu_limit)
    else:
        sg = decode_moe.qmm_pad6(
            xq, s.w1.weight, s.w1.scales, s.w1.get("biases"),
            group_size=s.w1.group_size, bits=s.w1.bits, mode=s.w1.mode,
        )
        su = decode_moe.qmm_pad6(
            xq, s.w3.weight, s.w3.scales, s.w3.get("biases"),
            group_size=s.w3.group_size, bits=s.w3.bits, mode=s.w3.mode,
        )
        sh = quantize_swiglu_activation(sg, su, None, mx.bfloat16, c.swiglu_limit)
    so = decode_moe.qmm_pad6(
        sh, s.w2.weight, s.w2.scales, s.w2.get("biases"),
        group_size=s.w2.group_size, bits=s.w2.bits, mode=s.w2.mode,
    )
    combined = decode_moe.combine_sorted_experts(r_sorted, inv.astype(mx.uint32), so[None])
    if combined is not None:
        return combined[0]
    r = r_sorted[inv].reshape(nb, topk, dim)
    return (r.astype(mx.float32).sum(axis=1) + so.astype(mx.float32)).astype(mx.bfloat16)


class DSparkBlock(Block):
    def __init__(self, c, stage):
        experts, active = c.get_moe_config(c.n_layers + stage)
        draft = replace(
            c,
            n_routed_experts=experts,
            n_activated_experts=active,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            # Drafts keep the A16 path, as their dense projections do.
            a8_prefill=False,
        )
        super().__init__(draft, c.n_layers + stage)
        self.attn = DSparkAttention(draft, c.n_layers + stage)
        if stage == 0:
            self.main_proj = nn.Linear(
                c.dim * len(c.dspark_target_layer_ids), c.dim, bias=False
            )
            self.main_norm = RMSNorm(c.dim, c.norm_eps)
        if stage == c.n_mtp_layers - 1:
            self.norm = RMSNorm(c.dim, c.norm_eps)
            self.markov_head = MarkovHead(c)
            self.confidence_head = ConfidenceHead(c)

    def _can_fused_block(self, t_n: int, dtype) -> bool:
        c = self._config
        return (
            fast_dspark_enabled()
            and mx.default_device() != mx.cpu
            and 2 <= t_n <= 512
            and c.hc_mult == 4
            and c.dim % 1024 == 0
            and dtype == mx.bfloat16
        )

    def _forward_fused_flat(
        self, hf, pre, batch: int, length: int, cache, *, pending_post=None, defer_post: bool = False, cos_sin=None, draft_lengths=None
    ):
        c = self._config
        hc, dim = c.hc_mult, c.dim
        t_n = batch * length
        if pending_post is None:
            coef_a, x, _, _ = decode_fused.mix_nb(self, "attn", c, hf, pre, out_bf16=True, need_xq=False)
        else:
            f_prev, fo_prev, fc_prev = pending_post
            coef_a, x, _, hf = decode_fused.mix_nb(
                self, "attn", c, hf, pre, sub=f_prev, post=fo_prev, comb=fc_prev, out_bf16=True, need_xq=False
            )
        ap, ao, ac = coef_a[:, :hc], coef_a[:, hc : 2 * hc], coef_a[:, 2 * hc :]
        a = self.attn(x.reshape(batch, length, dim), cache, cos_sin=cos_sin, draft_lengths=draft_lengths).reshape(t_n, dim)
        coef_f, x2, _, h2 = decode_fused.mix_nb(
            self, "ffn", c, hf, ap, sub=a, post=ao, comb=ac, out_bf16=True, need_xq=False
        )
        fp, fo, fc = coef_f[:, :hc], coef_f[:, hc : 2 * hc], coef_f[:, 2 * hc :]
        use_fused_moe = getattr(self, "_omlx_dspark_fused_moe", None)
        if use_fused_moe is None:
            use_fused_moe = bool(
                decode_moe.supported(self.ffn, mx.zeros((1, 1, dim), mx.bfloat16), c)
            )
            object.__setattr__(self, "_omlx_dspark_fused_moe", use_fused_moe)
        if use_fused_moe and t_n <= decode_fused.FUSED_GEMV_MAX_NB:
            f, _, _ = decode_moe.fused_decode_moe_nb(self.ffn, x2, c, mma=(t_n >= 2))
        elif (
            use_fused_moe
            and t_n > decode_fused.FUSED_GEMV_MAX_NB
            and getattr(self.ffn.experts.w1, "mode", None) == "mxfp4"
            and getattr(self.ffn.shared_experts.w1, "mode", None) in ("mxfp8", "affine")
        ):
            f = _dspark_sorted_mxfp4_moe(self.ffn, x2, c)
        else:
            f = self.ffn(x2.reshape(1, t_n, dim), None).reshape(t_n, dim)
        if defer_post:
            return h2, fp, (f, fo, fc)
        h3 = decode_fused.hc_post_nb(f, h2, fo, fc, c).reshape(t_n, hc * dim)
        return h3, fp, None

    def __call__(self, h, pre, cache, *, draft_lengths=None):
        c = self._config
        batch, length = int(h.shape[0]), int(h.shape[1])
        t_n = batch * length
        if self._can_fused_block(t_n, h.dtype):
            hc, dim = c.hc_mult, c.dim
            h3, fp, _ = self._forward_fused_flat(
                h.reshape(t_n, hc * dim), pre.reshape(t_n, hc), batch, length, cache,
                draft_lengths=draft_lengths,
            )
            return h3.reshape(batch, length, hc, dim), fp.reshape(batch, length, hc)
        ap, ao, ac = hc_mixes(
            h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config
        )
        h = hc_post(self.attn(self.attn_norm(hc_pre(h, pre)), cache, draft_lengths=draft_lengths), h, ao, ac)
        fp, fo, fc = hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
        )
        h = hc_post(self.ffn(self.ffn_norm(hc_pre(h, ap)), None), h, fo, fc)
        return h, fp


def make_stages(c):
    if c.dspark_block_size <= 0 or c.n_mtp_layers <= 0 or not c.dspark_target_layer_ids:
        raise ValueError("MTP preservation requires a complete DSpark configuration")
    if any(i < 0 or i >= c.n_layers for i in c.dspark_target_layer_ids):
        raise ValueError("Invalid DSpark target layer")
    if len(c.compress_ratios) < c.n_layers + c.n_mtp_layers or any(
        c.compress_ratios[c.n_layers : c.n_layers + c.n_mtp_layers]
    ):
        raise ValueError("DSpark stages require uncompressed local attention")
    return [DSparkBlock(c, i) for i in range(c.n_mtp_layers)]


def make_cache(c):
    return [DSparkContextCache(c.window_size) for _ in range(c.n_mtp_layers)]


def forward_spec(model, input_ids, main_hidden, cache, *, temperature=0.0):
    """Seed context on the first call; subsequently propose a full draft block.

    main_hidden must contain only newly committed target positions. Calls after
    priming append exactly one position, matching the published DSpark contract.
    Returned proposals still require verification by the target model.
    """
    c = model._config
    if not c.preserve_mtp:
        raise ValueError("This checkpoint was loaded without DSpark weights")
    if not getattr(model, "mtp", None):
        raise RuntimeError(
            "NP-11 FAIL-CLOSED (RT1-D1-24): forward_spec requires MLX model.mtp stages, "
            "but model.mtp is None (native Metal 4.1 DSpark MTP owns the drafter)"
        )
    if len(cache) != len(model.mtp) or len({item.offset for item in cache}) != 1:
        raise ValueError("DSpark stage cache offsets differ")
    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
        raise ValueError("DSpark requires one initial token per batch row")
    if (
        main_hidden.ndim != 3
        or main_hidden.shape[0] != input_ids.shape[0]
        or main_hidden.shape[-1] != c.dim * len(c.dspark_target_layer_ids)
    ):
        raise ValueError("Invalid DSpark target hidden shape")
    initial = cache[0].offset == 0
    if main_hidden.shape[1] < 1 or (not initial and main_hidden.shape[1] != 1):
        raise ValueError("DSpark decode appends exactly one committed target position")
    first = model.mtp[0]
    main_x = first.main_norm(first.main_proj(main_hidden))
    for stage, item in zip(model.mtp, cache):
        stage.attn.append_context(main_x, item)
    if initial:
        return None
    logits, h = proposal_forward(model, input_ids, cache)
    final = model.mtp[-1]
    proposed, biases, embeddings = [input_ids[:, 0]], [], []
    for i in range(c.dspark_block_size):
        bias, embedding = final.markov_head(proposed[-1])
        step = logits[:, i] + bias
        token = (
            mx.argmax(step, axis=-1)
            if temperature == 0
            else mx.random.categorical(step / temperature)
        )
        proposed.append(token.astype(input_ids.dtype))
        biases.append(step)
        embeddings.append(embedding)
    return (
        mx.stack(proposed, axis=1),
        mx.stack(biases, axis=1),
        final.confidence_head(h, mx.stack(embeddings, axis=1)),
    )


def proposal_forward(model, input_ids, cache, draft_length=None):
    """Compute parallel draft logits; the shared loop applies Markov biases."""
    if not getattr(model, "mtp", None):
        raise RuntimeError(
            "NP-11 FAIL-CLOSED (RT1-D1-24): proposal_forward requires MLX model.mtp stages, "
            "but model.mtp is None"
        )
    h = proposal_hidden(model, input_ids, cache, draft_length)
    native_eng = getattr(model, "_native_metal41_engine", None)
    if native_eng is not None and getattr(native_eng, "has_loaded_weights", False):
        return model.dspark_logits(h), h
    final = model.mtp[-1]
    proj = project_logits_coarse_q4 if fast_dspark_enabled() else project_logits
    return proj(final.norm(h), model.head.weight), h


def proposal_hidden(model, input_ids, cache, draft_length=None, *, draft_lengths=None):
    """The last stage's output of proposal_forward, before its norm and vocabulary head
    (several requests' blocks can share one head projection)."""
    if not getattr(model, "mtp", None):
        raise RuntimeError(
            "NP-11 FAIL-CLOSED (RT1-D1-24): proposal_hidden requires MLX model.mtp stages, "
            "but model.mtp is None"
        )
    c = model._config
    width = max(1, min(draft_length or c.dspark_block_size, c.dspark_block_size))
    input_ids = input_ids.reshape(input_ids.shape[0], -1)[:, -1:]
    ids = mx.concatenate(
        [
            input_ids,
            mx.full(
                (input_ids.shape[0], width - 1),
                c.dspark_noise_token_id,
                dtype=input_ids.dtype,
            ),
        ],
        axis=1,
    )
    h = mx.repeat(model.embed(ids)[..., None, :], c.hc_mult, -2)
    pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
    batch, length = int(h.shape[0]), int(h.shape[1])
    t_n = batch * length
    if (
        len(model.mtp) >= 2
        and decode_fused.cross_layer_hc_enabled()
        and all(
            isinstance(st, DSparkBlock) and st._can_fused_block(t_n, h.dtype)
            for st in model.mtp
        )
    ):
        hc, dim = c.hc_mult, c.dim
        hf = h.reshape(t_n, hc * dim)
        pf = pre.reshape(t_n, hc)
        pending = None
        last_idx = len(model.mtp) - 1
        first_caches = cache[0] if isinstance(cache[0], list) else [cache[0] for _ in range(batch)]
        positions0 = [p for item in first_caches for p in range(item.offset, item.offset + length)]
        shared_cos_sin = decode_fused._cos_sin_nb(c, False, positions0) if (2 <= t_n <= 512) else None
        for idx, (stage, item) in enumerate(zip(model.mtp, cache)):
            hf, pf, pending = stage._forward_fused_flat(
                hf, pf, batch, length, item,
                pending_post=pending,
                defer_post=(idx < last_idx),
                cos_sin=shared_cos_sin,
                draft_lengths=draft_lengths,
            )
            if idx < last_idx and batch >= 4 and pending is not None:
                # Wave 32A/42E: Wake GPU immediately after DSpark L0 AND L1 while CPU
                # builds L1/L2 + dspark_logits + MarkovHead PCTree graph!
                mx.async_eval(hf, pf, *pending)
        out = hc_pre(hf.reshape(batch, length, hc, dim), pf.reshape(batch, length, hc))
        if batch >= 4:
            mx.async_eval(out)
        return out
    for stage, item in zip(model.mtp, cache):
        h, pre = stage(h, pre, item, draft_lengths=draft_lengths)
    return hc_pre(h, pre)


# ============================================================================
# Option 3B v3 (O3B-P5 / RT1-D5-11): Unified SpeculativeDrafterProtocol +
# 1214-Native DSpark Adapter (standby plug-in ready for future 1214 DFly2)
# ============================================================================

from dataclasses import dataclass as _dataclass
from typing import Any as _Any, Optional as _Optional, Protocol as _Protocol, Sequence as _Sequence, runtime_checkable as _runtime_checkable


@_dataclass
class DrafterProposal:
    """Unified proposal output returned by any SpeculativeDrafterProtocol implementation."""

    tokens: _Any  # [B, K] draft token IDs
    draft_logits: _Optional[_Any] = None  # [B, K, V] or sparse q
    confidences: _Optional[_Any] = None  # [B, K] raw sigmoid confidence scores
    source_kind: str = "dspark_mtp_1214"  # "dspark_mtp_1214" | "sa_sam_mode_a" | "dfly2_plugin" | "k0_bypass"
    head_mode: str = "splitzip12"  # "q4_g32" | "mxfp4_g32" | "splitzip12"
    q_is_exact: bool = True  # False for deterministic Mode A/B grafts
    update_dspark_ring: bool = True  # ALWAYS True in Option 3B v3 (prevents DSparkContextCache desync!)
    tree_plan: _Optional[_Any] = None
    alt_root_tokens: _Optional[_Any] = None


@_runtime_checkable
class SpeculativeDrafterProtocol(_Protocol):
    """Unified drafter protocol locked by Option 3B v3 (RT1-D5-11 / O3B-P5).

    Supports the default 1214-native DSpark MTP drafter in Set 12 and keeps
    plug-in readiness for any future 1214-native external drafter checkpoint
    without loading legacy 1017 DFly2-B6 by default.
    """

    @property
    def kind(self) -> str: ...

    @property
    def max_draft_len(self) -> int: ...

    @property
    def update_dspark_ring(self) -> bool: ...

    @property
    def head_mode(self) -> str: ...

    @property
    def source_kind(self) -> str: ...

    @property
    def q_is_exact(self) -> bool: ...

    def append_context(self, main_hidden: _Any, cache: _Any) -> None: ...

    def propose(
        self,
        input_ids: _Any,
        main_hidden: _Optional[_Any],
        cache: _Any,
        *,
        draft_length: _Optional[int] = None,
        draft_lengths: _Optional[_Sequence[int]] = None,
        temperature: float = 0.0,
        batch_size: int = 1,
        k0_bypass: bool = False,
    ) -> DrafterProposal: ...


class DSparkDrafterAdapter:
    """Option 3B v3 SpeculativeDrafterProtocol adapter for 1214-native DSpark MTP."""

    def __init__(
        self,
        model: _Any,
        *,
        head_mode_small_b: str = "q4_g32",
        head_mode_large_b: str = "splitzip12",
    ) -> None:
        self._model = model
        self._head_mode_small_b = str(head_mode_small_b)
        self._head_mode_large_b = str(head_mode_large_b)
        self._last_batch_size = 1

    @property
    def kind(self) -> str:
        return "dspark_mtp_1214"

    @property
    def max_draft_len(self) -> int:
        c = getattr(self._model, "_config", None)
        return int(getattr(c, "dspark_block_size", 5))

    @property
    def update_dspark_ring(self) -> bool:
        # Option 3B v3 invariant: ALWAYS keep DSparkContextCache(128) contiguous!
        return True

    @property
    def head_mode(self) -> str:
        # v3 locked draft head law (BOTH T=0 & T>0): Q4 g32 / MXFP4 for B<=3, SplitZip-12b for B>=4
        return self._head_mode_small_b if self._last_batch_size <= 3 else self._head_mode_large_b

    @property
    def source_kind(self) -> str:
        return "dspark_mtp_1214"

    @property
    def q_is_exact(self) -> bool:
        return True

    def head_mode_for_batch(self, batch_size: int) -> str:
        self._last_batch_size = max(1, int(batch_size))
        return self.head_mode

    def append_context(self, main_hidden: _Any, cache: _Any) -> None:
        """Unconditionally update DSparkContextCache ring (runs even on K=0 and Mode A steps!)."""
        if main_hidden is None:
            return
        if not getattr(self._model, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): DSparkDrafterAdapter.append_context requires "
                "MLX self._model.mtp stages, but self._model.mtp is None"
            )
        first = self._model.mtp[0]
        main_x = first.main_norm(first.main_proj(main_hidden))
        for stage, item in zip(self._model.mtp, cache):
            stage.attn.append_context(main_x, item)

    def propose(
        self,
        input_ids: _Any,
        main_hidden: _Optional[_Any],
        cache: _Any,
        *,
        draft_length: _Optional[int] = None,
        draft_lengths: _Optional[_Sequence[int]] = None,
        temperature: float = 0.0,
        batch_size: int = 1,
        k0_bypass: bool = False,
    ) -> DrafterProposal:
        b = max(1, int(batch_size))
        self._last_batch_size = b
        if not getattr(self._model, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): DSparkDrafterAdapter.propose requires "
                "MLX self._model.mtp stages, but self._model.mtp is None"
            )
        if main_hidden is not None:
            self.append_context(main_hidden, cache)

        if k0_bypass or (draft_length is not None and int(draft_length) <= 0):
            # K=0 fast bypass: ring context was updated above, skip 3L proposal_hidden + Head + MarkovHead!
            return DrafterProposal(
                tokens=mx.zeros((b, 0), dtype=mx.uint32),
                draft_logits=None,
                confidences=None,
                source_kind="k0_bypass",
                head_mode=self.head_mode,
                q_is_exact=True,
                update_dspark_ring=True,
            )

        width = max(1, min(int(draft_length or self.max_draft_len), self.max_draft_len))
        h = proposal_hidden(
            self._model,
            input_ids,
            cache,
            draft_length=width,
            draft_lengths=draft_lengths,
        )
        native_eng = getattr(self._model, "_native_metal41_engine", None)
        if native_eng is not None and getattr(native_eng, "has_loaded_weights", False):
            logits = self._model.dspark_logits(h)
        else:
            final = self._model.mtp[-1]
            proj = project_logits_coarse_q4 if (b <= 3 and fast_dspark_enabled()) else project_logits
            logits = proj(final.norm(h), self._model.head.weight)

        final = self._model.mtp[-1]
        prev = input_ids.reshape(b, -1)[:, -1]
        proposed, step_logits, embeddings = [], [], []
        for i in range(width):
            bias, embedding = final.markov_head(prev)
            step = logits[:, i] + bias
            tok = (
                mx.argmax(step, axis=-1)
                if temperature == 0.0
                else mx.random.categorical(step / float(temperature))
            )
            tok = tok.astype(mx.uint32)
            proposed.append(tok)
            step_logits.append(step)
            embeddings.append(embedding)
            prev = tok

        confs = final.confidence_head(h, mx.stack(embeddings, axis=1))
        return DrafterProposal(
            tokens=mx.stack(proposed, axis=1),
            draft_logits=mx.stack(step_logits, axis=1),
            confidences=confs,
            source_kind="dspark_mtp_1214",
            head_mode=self.head_mode,
            q_is_exact=True,
            update_dspark_ring=True,
        )

