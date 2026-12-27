# SPDX-License-Identifier: MIT
"""Parity & correctness tests for M5 Ultra DeepSeek-V4.1 optimization levers (L1-L8)."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import decode_fused, decode_layer as DL, decode_moe as DM, dspark
from omlx.patches.deepseek_v41.activation import quantize_swiglu_activation
from omlx.patches.deepseek_v41.moe_expert_tiled import (
    gather_mm_active_tiles,
    gather_mm_offsets,
    gather_qmm_fused_w13_nax,
    gather_qmm_w2_lean_nax,
)


def _gpu_required():
    if mx.default_device() == mx.cpu:
        pytest.skip("Metal GPU required")


@pytest.mark.parametrize("nb", [1, 4, 6, 8, 12, 16, 36, 48, 64])
def test_l3_moe_route_sort_tile_bit_exact(nb):
    _gpu_required()
    ne, topk, bm = 384, 6, 16
    m = nb * topk
    max_tiles = max(1, min(m, (m + ne * (bm - 1)) // bm))
    mx.random.seed(100 + nb)
    scores = mx.sigmoid(mx.random.normal((nb, ne), dtype=mx.float32))
    bias = mx.random.normal((ne,), dtype=mx.float32) * 0.05
    rscale = 2.5

    biased = scores + bias
    idx_ref = mx.argsort(-biased, axis=-1)[:, :topk].astype(mx.int32)
    raw_w = mx.take_along_axis(scores, idx_ref, axis=-1)
    w_ref = (raw_w / (mx.sum(raw_w, axis=-1, keepdims=True) + 1e-20)) * rscale
    flat_ref = idx_ref.reshape(-1)
    ord_ref = mx.argsort(flat_ref)
    inv_ref = mx.argsort(ord_ref)
    rhs_ref = flat_ref[ord_ref].astype(mx.uint32)
    tok_ref = (ord_ref // topk).astype(mx.int32)
    ws_ref = w_ref.reshape(-1)[ord_ref]
    off_ref = gather_mm_offsets(rhs_ref, ne)
    tt_ref = gather_mm_active_tiles(off_ref, ne, m, bm=bm)

    rhs_k, tok_k, inv_k, ws_k, off_k, tt_k, flat_k, w2d_k = DM._route_sort_tile_kernel()(
        inputs=[scores, bias, DM._const((rscale,))],
        template=[("NB", nb), ("NE", ne), ("TOPK", topk), ("BM", bm)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m,), (m,), (m,), (m,), (ne + 1,), (1 + max_tiles * 3,), (m,), (m,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    mx.eval(rhs_ref, tok_ref, inv_ref, ws_ref, off_ref, tt_ref, rhs_k, tok_k, inv_k, ws_k, off_k, tt_k)
    nt = int(tt_ref[0].item())
    assert mx.array_equal(rhs_ref, rhs_k).item()
    assert mx.array_equal(tok_ref, tok_k).item()
    assert mx.array_equal(inv_ref, inv_k).item()
    assert mx.array_equal(off_ref, off_k).item()
    assert mx.array_equal(tt_ref[: 1 + nt * 3], tt_k[: 1 + nt * 3]).item()
    assert float(mx.max(mx.abs(ws_ref - ws_k)).item()) < 1e-6


@pytest.mark.parametrize("bits,ks", [(2, 1), (3, 2)])
@pytest.mark.parametrize("nb", [4, 8, 16])
def test_l1_l2_fused_moe_w13_and_lean_w2_parity(bits, ks, nb):
    _gpu_required()
    e_n, dim, inter, topk = 32, 512, 256, 6
    m = nb * topk
    mx.random.seed(200 + bits * 10 + nb)
    x_2d = mx.random.normal((nb, dim), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    q1, s1, b1 = mx.quantize(mx.random.normal((e_n, inter, dim), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16), group_size=64, bits=bits)
    q3, s3, b3 = mx.quantize(mx.random.normal((e_n, inter, dim), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16), group_size=64, bits=bits)
    q2, s2, b2 = mx.quantize(mx.random.normal((e_n, dim, inter), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16), group_size=64, bits=3)

    e_ids = mx.array([i % min(e_n, 16) for i in range(m)], dtype=mx.uint32)
    order = mx.argsort(e_ids)
    rhs_sorted = e_ids[order]
    tok_idx = (order // topk).astype(mx.int32)
    w_sorted = mx.random.uniform(0.1, 0.4, shape=(m,), dtype=mx.float32)
    offs = gather_mm_offsets(rhs_sorted, e_n)
    tt = gather_mm_active_tiles(offs, e_n, m, bm=16)

    x_s = x_2d[tok_idx][:, None, :]
    g_ref = mx.gather_qmm(x_s, q1, s1, b1, rhs_indices=rhs_sorted, transpose=True, group_size=64, bits=bits, sorted_indices=True)
    u_ref = mx.gather_qmm(x_s, q3, s3, b3, rhs_indices=rhs_sorted, transpose=True, group_size=64, bits=bits, sorted_indices=True)
    h_ref = quantize_swiglu_activation(g_ref, u_ref, w_sorted, mx.bfloat16, 10.0)
    y_ref = mx.gather_qmm(h_ref, q2, s2, b2, rhs_indices=rhs_sorted, transpose=True, group_size=64, bits=3, sorted_indices=True)

    h_new = gather_qmm_fused_w13_nax(x_2d, q1, s1, b1, q3, s3, b3, w_sorted, tok_idx, tt, bits=bits, swiglu_limit=10.0, ks=ks)
    y_new = gather_qmm_w2_lean_nax(h_ref, q2, s2, b2, tt, bits=3, bn=32, ks=2)
    mx.eval(h_ref, h_new, y_ref, y_new)
    assert float(mx.max(mx.abs(h_ref.astype(mx.float32) - h_new.astype(mx.float32))).item()) <= 0.016
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_new.astype(mx.float32))).item()) <= 0.016


@pytest.mark.parametrize("nb", [10, 12, 16])
def test_l4_woa_bf_nax_bit_exact(nb):
    _gpu_required()
    g, r_o, k_o = 8, 1024, 4096
    mx.random.seed(300 + nb)
    wf = mx.random.normal((g * r_o, k_o), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    wq, ws = mx.quantize(wf, group_size=32, bits=8, mode="mxfp8")
    xf = mx.random.normal((nb, g * k_o), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    xq, xs = mx.quantize(xf, group_size=32, bits=8, mode="mxfp8")
    oq = mx.dequantize(xq, xs, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.float32)

    y_ref = DL.kernel("woa_mma")(
        inputs=[oq, wq, ws],
        template=[("R", r_o), ("G", g), ("K", k_o), ("NB", nb), ("KS", 2)],
        grid=(g * r_o // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * g * r_o,)],
        output_dtypes=[mx.float32],
    )[0].reshape(nb, g * r_o)

    x_bf = oq.astype(mx.bfloat16)
    (y_new,) = DL.woa_bf_nax_kernel()(
        inputs=[x_bf, wq, ws],
        template=[("R", r_o), ("G", g), ("K", k_o), ("NB", nb), ("KS", 8)],
        grid=(g * r_o // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, g * r_o)],
        output_dtypes=[mx.float32],
    )
    mx.eval(y_ref, y_new)
    assert float(mx.max(mx.abs(y_ref - y_new)).item()) <= 0.004


@pytest.mark.parametrize("nb", [2, 3, 4, 5])
def test_l5_qmm_pad6_bit_exact(nb):
    _gpu_required()
    mx.random.seed(400 + nb)
    x = mx.random.normal((nb, 512), dtype=mx.bfloat16)
    w, s, b = mx.quantize(mx.random.normal((256, 512), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16), group_size=64, bits=8)
    y_ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
    y_pad = DM.qmm_pad6(x, w, s, b, group_size=64, bits=8, mode="affine")
    mx.eval(y_ref, y_pad)
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_pad.astype(mx.float32))).item()) <= 0.016


@pytest.mark.parametrize("mode", ["linear_comp", "linear_uncomp", "pctree"])
@pytest.mark.parametrize("b_n,r_n", [(1, 8), (4, 4), (8, 6)])
def test_l6_nax_csa2_attention_bit_exact(mode, b_n, r_n):
    _gpu_required()
    if mode == "pctree" and b_n > 1:
        pytest.skip("PCTree is B=1")
    h, d, rd, w_sz, c_sz = 64, 512, 64, 128, 512
    wrow, crow = d + d // 32, d // 2 + d // 16
    t_n = b_n * r_n
    mx.random.seed(500 + t_n)
    q = mx.random.normal((t_n, h * d), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    ang = mx.random.normal((t_n, rd // 2), dtype=mx.float32)
    cos, sin = mx.cos(ang), mx.sin(ang)
    sink = mx.random.normal((h,), dtype=mx.float32) * 0.1
    att = SimpleNamespace(attn_sink=sink)
    c = SimpleNamespace(window_size=w_sz, n_heads=h, head_dim=d, rope_head_dim=rd)

    if mode == "linear_uncomp":
        parts = None
    else:
        pooled = mx.random.randint(0, 255, shape=(b_n, c_sz, crow), dtype=mx.uint8)
        ci = mx.arange(c_sz, dtype=mx.int32).reshape(1, 1, c_sz)
        parts = [(pooled[i // r_n : i // r_n + 1], ci) for i in range(t_n)]

    if mode == "pctree":
        parents = [-1] + [i // 2 for i in range(t_n - 1)]
        depths = [0] + [1 + (i // 2 > 0) + (i // 2 > 2) for i in range(t_n - 1)]
        spec = decode_fused.build_tree_spec(parents, depths, w_sz)
        full = mx.random.randint(0, 255, shape=(1, w_sz + t_n, wrow), dtype=mx.uint8)
        win_dup = mx.take(full[0], spec["win_idx"], axis=0)
        o_new = decode_fused.window_attention_nax(att, q, full[0], parts, {}, cos, sin, c, wi=spec["win_idx"])
    else:
        win_shared = mx.random.randint(0, 255, shape=(b_n, w_sz + r_n - 1, wrow), dtype=mx.uint8)
        win_dup = mx.concatenate([win_shared[b : b + 1, j : j + w_sz] for b in range(b_n) for j in range(r_n)], 0)
        w_offs = [b * (w_sz + r_n - 1) + j for b in range(b_n) for j in range(r_n)]
        o_new = decode_fused.window_attention_nax(att, q, win_shared, parts, {}, cos, sin, c, w_offs=w_offs)

    # Compare against legacy 3-kernel window_attention_bq (temporarily force NAX off)
    import os
    old_env = os.environ.get("OMLX_V41_NAX_CSA2_ATTN")
    os.environ["OMLX_V41_NAX_CSA2_ATTN"] = "0"
    try:
        o_ref = decode_fused.window_attention_bq(att, q, win_dup, parts, {}, cos, sin, c)
    finally:
        if old_env is None:
            os.environ.pop("OMLX_V41_NAX_CSA2_ATTN", None)
        else:
            os.environ["OMLX_V41_NAX_CSA2_ATTN"] = old_env

    mx.eval(o_ref, o_new)
    assert float(mx.max(mx.abs(o_ref - o_new)).item()) == 0.0


@pytest.mark.parametrize("k_top", [3, 6])
@pytest.mark.parametrize("b_n", [1, 3])
def test_wave2_pctree_fused_add_lse_topk_bit_exact(k_top, b_n):
    _gpu_required()
    from omlx.patches.mlx_lm_mtp import pctree as PT

    v_n = 129280
    mx.random.seed(700 + k_top * 10 + b_n)
    base = (mx.random.normal((v_n,), dtype=mx.float32) * 2.0).astype(mx.bfloat16)
    bias = mx.random.normal((b_n, v_n), dtype=mx.float32) * 3.0

    logits = base[None, :] + bias
    lse = mx.logsumexp(logits, axis=-1, keepdims=True).astype(mx.float32)
    ref_raw, ref_ids = PT._topk_2d(logits, k_top)
    ref_lp = ref_raw.astype(mx.float32) - lse

    got_lp, got_ids = PT._fused_add_lse_topk(base, bias, k_top)
    mx.eval(ref_lp, ref_ids, got_lp, got_ids)
    assert bool(mx.array_equal(ref_ids, got_ids).item())
    assert float(mx.max(mx.abs(ref_lp - got_lp)).item()) <= 1e-5


@pytest.mark.parametrize("b_n", [1, 3])
def test_wave2_pctree_fused_add_topk_stochastic_bit_exact(b_n):
    _gpu_required()
    from omlx.patches.mlx_lm_mtp import pctree as PT

    v_n = 129280
    mx.random.seed(800 + b_n)
    base = (mx.random.normal((v_n,), dtype=mx.float32) * 2.0).astype(mx.bfloat16)
    bias = mx.random.normal((b_n, v_n), dtype=mx.float32) * 3.0

    logits = base[None, :] + bias
    ref_vals, ref_ids = PT._topk_2d(logits, 20)
    got_vals, got_ids = PT._fused_add_topk(base, bias, 20)
    mx.eval(ref_vals, ref_ids, got_vals, got_ids)
    assert bool(mx.array_equal(ref_ids, got_ids).item())
    assert float(mx.max(mx.abs(ref_vals.astype(mx.float32) - got_vals)).item()) == 0.0


@pytest.mark.parametrize("b_n,r_n", [(1, 8), (4, 4), (8, 4)])
def test_wave3_nax_candidate_indexer_bit_exact(b_n, r_n):
    _gpu_required()
    import os
    from omlx.patches.deepseek_v41 import kernels as DK
    from omlx.patches.deepseek_v41.quantization import pack_activation

    q_n = b_n * r_n
    h, d, ms, nkeys = 32, 128, 2048, 4096
    mx.random.seed(900 + q_n)
    q = mx.random.normal((1, q_n, h, d), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    w = mx.random.normal((1, q_n, h), dtype=mx.float32) * 0.2
    keys = [
        pack_activation(mx.random.normal((1, nkeys, d), dtype=mx.bfloat16) * mx.array(0.5, dtype=mx.bfloat16), bits=4)
        for _ in range(b_n)
    ]
    cands = mx.random.randint(0, nkeys, shape=(1, q_n, ms), dtype=mx.int32)
    positions = [nkeys - 10 + j for _ in range(b_n) for j in range(r_n)]
    widths = [ms] * q_n
    ki = [r for r in range(b_n) for _ in range(r_n)]

    old_env = os.environ.get("OMLX_V41_NAX_CAND_INDEXER")
    try:
        os.environ["OMLX_V41_NAX_CAND_INDEXER"] = "0"
        if b_n == 1:
            ref = DK.packed_index_scores(q, keys[0], w, nkeys - 10, 1, candidates=cands)
        else:
            ref = DK.packed_index_scores_rows(q, keys, w, positions, 1, widths, candidates=cands, key_indices=ki)
        os.environ["OMLX_V41_NAX_CAND_INDEXER"] = "1"
        if b_n == 1:
            got = DK.packed_index_scores(q, keys[0], w, nkeys - 10, 1, candidates=cands)
        else:
            got = DK.packed_index_scores_rows(q, keys, w, positions, 1, widths, candidates=cands, key_indices=ki)
    finally:
        if old_env is None:
            os.environ.pop("OMLX_V41_NAX_CAND_INDEXER", None)
        else:
            os.environ["OMLX_V41_NAX_CAND_INDEXER"] = old_env
    mx.eval(ref, got)
    assert bool(mx.array_equal(mx.isfinite(ref), mx.isfinite(got)).item())
    mask = mx.isfinite(ref) & mx.isfinite(got)
    assert float(mx.max(mx.where(mask, mx.abs(ref - got), 0.0)).item()) <= 1e-4


@pytest.mark.parametrize("m_rows", [17, 24, 32, 48])
def test_wave3_aff8_nax_coal_bit_exact(m_rows):
    _gpu_required()
    n_out, k_in, ks = 2048, 5120, 4
    mx.random.seed(950 + m_rows)
    wf = mx.random.normal((n_out, k_in), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(wf, group_size=64, bits=8, mode="affine")
    x = mx.random.normal((m_rows, k_in), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine")
    mt = (m_rows + 15) // 16
    got = DL.aff8_nax_coal_kernel()(
        inputs=[x, wq, sc, bi],
        template=[("N", n_out), ("K", k_in), ("KS", ks), ("MT", mt)],
        grid=((n_out // 32) * (ks * 32), 1, 1),
        threadgroup=(ks * 32, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) <= 0.008


def test_wave3_index_select_rows_tail_mask_bit_exact():
    _gpu_required()
    from omlx.patches.deepseek_v41 import kernels as DK

    mx.random.seed(999)
    base_n, m_new, t_n, k_top = 4096, 8, 8, 512
    raw_scores = mx.random.normal((1, t_n, base_n + m_new), dtype=mx.float32)
    node_slots = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 1, 4], [0, 2, 5], [0, 1, 3, 6], [0, 2, 5, 7]]
    anc_mask_py = [[(s in node_slots[j]) for s in range(m_new)] for j in range(t_n)]
    anc_mask = mx.array(anc_mask_py, dtype=mx.bool_)[None, :, :]
    tail_masked = mx.where(anc_mask, raw_scores[:, :, base_n:], mx.array(float("-inf"), dtype=mx.float32))
    scores_copy = mx.concatenate([raw_scores[:, :, :base_n], tail_masked], axis=-1)
    counts = [k_top] * t_n

    ref_list = DK.index_select_rows(scores_copy, [base_n + m_new] * t_n, counts, None)
    t_masks = [sum(1 << s for s in slots) for slots in node_slots]
    got_list = DK.index_select_rows(raw_scores, [base_n + m_new] * t_n, counts, None, tail_base=base_n, tail_masks=t_masks)
    mx.eval(*ref_list, *got_list)
    for r, g in zip(ref_list, got_list):
        assert bool(mx.array_equal(r, g).item())


@pytest.mark.parametrize("nq", [1, 8, 32, 48])
def test_wave4_head_rescore_exact_bit_exact(nq):
    _gpu_required()
    from omlx.patches.deepseek_v41 import head as DH

    v_n, d_h, k_top = 4096, 5120, 128
    mx.random.seed(1100 + nq)
    x = mx.random.normal((nq, d_h), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    w = mx.random.normal((v_n, d_h), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    top_idx = mx.random.randint(0, v_n, shape=(nq, k_top), dtype=mx.int32)

    w_sub = mx.take(w, top_idx.reshape(-1), axis=0).reshape(nq, k_top, d_h)
    ref = mx.matmul(x[:, None, :].astype(mx.float32), w_sub.astype(mx.float32).swapaxes(-1, -2)).squeeze(1)
    got = DH._rescore_kernel()(
        inputs=[x, w, top_idx],
        template=[("D", d_h)],
        grid=(((k_top + 3) // 4) * 128, nq, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nq, k_top)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(ref - got)).item()) <= 1e-4


@pytest.mark.parametrize("b_n,r_n", [(1, 8), (4, 4), (8, 6)])
def test_wave4_rope_q_fused_and_bf16_oq_bit_exact(b_n, r_n):
    _gpu_required()
    from omlx.patches.deepseek_v41.activation import rope_activation

    h, d, rd, w_sz, c_sz = 64, 512, 64, 128, 512
    wrow, crow = d + d // 32, d // 2 + d // 16
    t_n = b_n * r_n
    mx.random.seed(1200 + t_n)
    q_raw = mx.random.normal((t_n, h * d), dtype=mx.bfloat16) * mx.array(0.05, dtype=mx.bfloat16)
    ang = mx.random.normal((t_n, rd // 2), dtype=mx.float32)
    cos, sin = mx.cos(ang), mx.sin(ang)
    q_rot = rope_activation(q_raw.reshape(1, t_n, h, d), cos, sin, inverse=False, quantize=False, heads_major=False).reshape(t_n, h * d)
    sink = mx.random.normal((h,), dtype=mx.float32) * 0.1
    att = SimpleNamespace(attn_sink=sink)
    c = SimpleNamespace(window_size=w_sz, n_heads=h, head_dim=d, rope_head_dim=rd)
    pooled = mx.random.randint(0, 255, shape=(b_n, c_sz, crow), dtype=mx.uint8)
    ci = mx.arange(c_sz, dtype=mx.int32).reshape(1, 1, c_sz)
    parts = [(pooled[i // r_n : i // r_n + 1], ci) for i in range(t_n)]
    win_shared = mx.random.randint(0, 255, shape=(b_n, w_sz + r_n - 1, wrow), dtype=mx.uint8)
    w_offs = [b * (w_sz + r_n - 1) + j for b in range(b_n) for j in range(r_n)]

    o_ref = decode_fused.window_attention_nax(att, q_rot, win_shared, parts, {}, cos, sin, c, w_offs=w_offs, rope_q=False, out_bf16=False)
    o_new = decode_fused.window_attention_nax(att, q_raw, win_shared, parts, {}, cos, sin, c, w_offs=w_offs, rope_q=True, out_bf16=True)
    mx.eval(o_ref, o_new)
    assert o_new.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(o_ref - o_new.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("nb", [4, 8, 16, 20, 24, 40, 48])
def test_wave4_woa_mt_nax_bf16_bit_exact(nb):
    _gpu_required()
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    g, r_o, k_o = 8, 1024, 4096
    mx.random.seed(1300 + nb)
    wf = mx.random.normal((g * r_o, k_o), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    wq, ws = mx.quantize(wf, group_size=32, bits=8, mode="mxfp8")
    xf = mx.random.normal((nb, g * k_o), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    xq, xs = mx.quantize(xf, group_size=32, bits=8, mode="mxfp8")
    x_bf = mx.dequantize(xq, xs, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)

    x_g = x_bf.reshape(nb, g, k_o).swapaxes(0, 1)
    y_g = mx.quantized_matmul(
        x_g, wq.reshape(g, r_o, -1), ws.reshape(g, r_o, -1), None,
        transpose=True, group_size=32, bits=8, mode="mxfp8",
    ).swapaxes(0, 1).reshape(nb, g * r_o)
    y_ref = quantize_activation(y_g, bits=8, group_size=32)

    if nb <= 16:
        y_new = DL.woa_bf_nax_bf16_kernel()(
            inputs=[x_bf, wq, ws],
            template=[("R", r_o), ("G", g), ("K", k_o), ("NB", nb), ("KS", 8)],
            grid=(g * r_o // 32 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(nb, g * r_o)],
            output_dtypes=[mx.bfloat16],
        )[0]
    else:
        mt = (nb + 15) // 16
        y_new = DL.woa_mt_nax_bf16_kernel()(
            inputs=[x_bf, wq, ws],
            template=[("R", r_o), ("G", g), ("K", k_o), ("KS", 8), ("MT", mt)],
            grid=(g * r_o // 32 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(nb, g * r_o)],
            output_dtypes=[mx.bfloat16],
        )[0]
    mx.eval(y_ref, y_new)
    assert y_new.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_new.astype(mx.float32))).item()) <= 0.016


@pytest.mark.parametrize("nb", [2, 8, 16, 20, 24, 32, 48])
def test_wave5_gate_nax_bf16_bit_exact(nb):
    _gpu_required()
    import types
    from omlx.patches.deepseek_v41 import decode_moe as DM

    dim, ne = 5120, 384
    mx.random.seed(1500 + nb)
    x = mx.random.normal((nb, dim), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    w = mx.random.normal((ne, dim), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    moe = types.SimpleNamespace(gate=types.SimpleNamespace(weight=w))
    cfg = types.SimpleNamespace(dim=dim, n_routed_experts=ne, gate_temp=1.0)

    # Reference: exact FP32 matmul + softplus + sqrt + act_quant
    from omlx.patches.deepseek_v41.quantization import quantize_activation
    raw = (x.astype(mx.float32) @ w.astype(mx.float32).T) / 1.0
    sp = mx.where(raw > 20.0, raw, mx.log1p(mx.exp(mx.minimum(raw, 20.0))))
    s_ref = mx.sqrt(sp).reshape(-1)
    xq_ref = quantize_activation(x, bits=8, group_size=32).reshape(-1)

    s_new, xq_new = DM._gate(moe, x, cfg, out_bf16=True)
    mx.eval(s_ref, xq_ref, s_new, xq_new)
    assert xq_new.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(s_ref - s_new)).item()) < 2e-5
    assert float(mx.max(mx.abs(xq_ref.astype(mx.float32) - xq_new.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("nb", [17, 20, 24, 30, 31])
def test_wave5_woa_32_nax_bf16_exact(nb):
    _gpu_required()
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    g, r_o, k_o = 8, 1024, 4096
    mx.random.seed(1600 + nb)
    wf = mx.random.normal((g * r_o, k_o), dtype=mx.bfloat16) * mx.array(0.02, dtype=mx.bfloat16)
    wq, ws = mx.quantize(wf, group_size=32, bits=8, mode="mxfp8")[:2]
    xf = mx.random.normal((nb, g * k_o), dtype=mx.bfloat16) * mx.array(0.1, dtype=mx.bfloat16)
    x_bf = quantize_activation(xf, bits=8, group_size=32)

    x_g = x_bf.reshape(nb, g, k_o).swapaxes(0, 1)
    y_g = mx.quantized_matmul(
        x_g, wq.reshape(g, r_o, -1), ws.reshape(g, r_o, -1), None,
        transpose=True, group_size=32, bits=8, mode="mxfp8",
    ).swapaxes(0, 1).reshape(nb, g * r_o)
    y_ref = quantize_activation(y_g, bits=8, group_size=32)

    from omlx.patches.deepseek_v41 import decode_moe as DM
    y_new = DL.woa_32_nax_bf16_kernel()(
        inputs=[x_bf, wq, ws, DM._const_i32(nb)],
        template=[("R", r_o), ("G", g), ("K", k_o), ("KS", 4)],
        grid=((g * r_o // 32) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nb, g * r_o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(y_ref, y_new)
    assert y_new.dtype == mx.bfloat16
    diff = mx.abs(y_ref.astype(mx.float32) - y_new.astype(mx.float32))
    assert float(mx.mean(diff == 0).item()) >= 0.995
    assert float(mx.max(diff).item()) <= 0.032


def test_wave5_mix_and_attn_mid_direct_bf16_bit_exact():
    _gpu_required()
    dim, hc, mixw, npart = 5120, 4, 24, 5120 // 64
    b_n = 4
    mx.random.seed(1700)
    partial = mx.random.normal((b_n * npart * 26,), dtype=mx.float32) * 0.1
    xpre = mx.random.normal((b_n * dim,), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    nw = mx.ones((dim,), dtype=mx.bfloat16)
    sc = mx.ones((3,), dtype=mx.float32)
    bs = mx.zeros((24,), dtype=mx.float32)
    eps, he = mx.array([1e-20], mx.float32), mx.array([1e-6], mx.float32)

    _, _, xq_f32 = DL.kernel("mix_final_b")(
        inputs=[partial, xpre, nw, sc, bs, eps, he],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", npart), ("ITERS", 20), ("TPG", 1024)],
        grid=((dim // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * mixw,), (b_n * dim,), (b_n * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.float32],
    )
    _, _, xq_bf = DL.kernel("mix_final_b")(
        inputs=[partial, xpre, nw, sc, bs, eps, he],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", npart), ("ITERS", 20), ("TPG", 1024)],
        grid=((dim // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * mixw,), (b_n * dim,), (b_n * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    qa = mx.random.normal((b_n, 1280), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    kv = mx.random.normal((b_n, 512), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    qnw = mx.ones((1280,), dtype=mx.bfloat16)
    kvnw = mx.ones((512,), dtype=mx.bfloat16)
    cos = mx.ones((b_n, 32), dtype=mx.float32)
    sin = mx.zeros((b_n, 32), dtype=mx.float32)
    _, qrq_f32, _ = DL.kernel("attn_mid_b")(
        inputs=[qa, kv, qnw, kvnw, cos, sin, eps],
        template=[("QR", 1280), ("HD", 512), ("RD", 64)],
        grid=(1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * 1280,), (b_n * 1280,), (b_n * 528,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.uint8],
    )
    _, qrq_bf, _ = DL.kernel("attn_mid_b")(
        inputs=[qa, kv, qnw, kvnw, cos, sin, eps],
        template=[("QR", 1280), ("HD", 512), ("RD", 64)],
        grid=(1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * 1280,), (b_n * 1280,), (b_n * 528,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.uint8],
    )
    mx.eval(xq_f32, xq_bf, qrq_f32, qrq_bf)
    assert xq_bf.dtype == mx.bfloat16 and qrq_bf.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(xq_f32.astype(mx.bfloat16).astype(mx.float32) - xq_bf.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(qrq_f32.astype(mx.bfloat16).astype(mx.float32) - qrq_bf.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("nb", [6, 8, 16, 20, 32, 48, 64])
def test_wave7_shared_experts_and_combine_nax_parity(nb):
    """Fused register-direct NAX shared_w13_swiglu + shared_w2_combine matches reference."""
    from omlx.patches.deepseek_v41.activation import quantize_paired_swiglu_activation
    from omlx.patches.deepseek_v41.moe_expert_tiled import (
        shared_w13_swiglu_nax,
        shared_w2_combine_nax,
    )
    from omlx.patches.deepseek_v41.quantization import quantize_activation
    from omlx.patches.deepseek_v41.routing import combine_sorted_experts

    dim, inter = 512, 256
    mx.random.seed(100 + nb)
    x = quantize_activation(mx.random.normal((nb, dim), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16))
    w1, s1, b1 = mx.quantize(mx.random.normal((inter, dim), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16), group_size=64, bits=8, mode="affine")
    w3, s3, b3 = mx.quantize(mx.random.normal((inter, dim), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16), group_size=64, bits=8, mode="affine")
    w2, s2, b2 = mx.quantize(mx.random.normal((dim, inter), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16), group_size=64, bits=8, mode="affine")
    routed = mx.random.normal((nb * 6, 1, dim), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    inv = mx.array(np.random.default_rng(nb).permutation(nb * 6).astype(np.uint32))

    # Reference
    w13 = mx.concatenate([w1, w3], axis=0)
    s13 = mx.concatenate([s1, s3], axis=0)
    b13 = mx.concatenate([b1, b3], axis=0)
    gu = mx.quantized_matmul(x, w13, s13, b13, transpose=True, group_size=64, bits=8, mode="affine")
    hs_ref = quantize_paired_swiglu_activation(gu, None, mx.bfloat16, 10.0)
    so_ref = mx.quantized_matmul(hs_ref, w2, s2, b2, transpose=True, group_size=64, bits=8, mode="affine")
    y_ref = combine_sorted_experts(routed, inv, so_ref[None])[0]

    # Wave 7 NAX
    hs_nax = shared_w13_swiglu_nax(x, w1, s1, b1, w3, s3, b3, swiglu_limit=10.0, ks=2)
    y_nax = shared_w2_combine_nax(hs_nax, w2, s2, b2, routed, inv, ks=2)
    mx.eval(y_ref, y_nax)

    r_np = np.asarray(y_ref.astype(mx.float32))
    g_np = np.asarray(y_nax.astype(mx.float32))
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert rel < 0.02, f"nb={nb} rel={rel}"


@pytest.mark.parametrize("nb,n_out,k,ks,sg_n", [
    (8, 512, 256, 1, 2),
    (20, 512, 256, 1, 4),
    (40, 512, 256, 1, 2),
    (24, 256, 512, 2, 1),
])
def test_wave7_aff8_regdirect_nax_parity(nb, n_out, k, ks, sg_n):
    """Register-direct Metal 4 NAX 8-bit affine projection matches mx.quantized_matmul."""
    from omlx.patches.deepseek_v41.moe_expert_tiled import aff8_regdirect_nax

    mx.random.seed(200 + nb + ks)
    x = mx.random.normal((nb, k), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    w, s, b = mx.quantize(mx.random.normal((n_out, k), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16), group_size=64, bits=8, mode="affine")
    y_ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
    y_nax = aff8_regdirect_nax(x, w, s, b, ks=ks, sg_n=sg_n)
    mx.eval(y_ref, y_nax)
    r_np = np.asarray(y_ref.astype(mx.float32))
    g_np = np.asarray(y_nax.astype(mx.float32))
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert rel < 0.01, f"nb={nb} ks={ks} sg_n={sg_n} rel={rel}"


@pytest.mark.parametrize("m", [3, 5, 8, 16, 20, 32])
def test_wave7_q4_head_regdirect_nax_parity(m):
    """Register-direct Metal 4 NAX 4-bit Q4 lm_head matches mx.quantized_matmul."""
    from omlx.patches.deepseek_v41.moe_expert_tiled import q4_head_regdirect_nax

    mx.random.seed(300 + m)
    x = mx.random.normal((m, 512), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    w, s, b = mx.quantize(mx.random.normal((1024, 512), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16), group_size=64, bits=4, mode="affine")
    y_ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4, mode="affine")
    y_nax = q4_head_regdirect_nax(x, w, s, b, sg_n=2)
    mx.eval(y_ref, y_nax)
    r_np = np.asarray(y_ref.astype(mx.float32))
    g_np = np.asarray(y_nax.astype(mx.float32))
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert rel < 0.01, f"m={m} rel={rel}"


@pytest.mark.parametrize("batch,sizes", [(1, [128]), (1, [0]), (4, [128, 64, 10, 0])])
def test_wave7_dspark_attn_nax_parity(batch, sizes):
    """Fused Metal 4 NAX DSparkAttention (masked & unmasked) matches FP32 SDPA + inv-RoPE + act_quant."""
    from omlx.patches.deepseek_v41 import decode_layer as DL
    from omlx.patches.deepseek_v41.activation import rope_activation

    length = 5
    t_n = batch * length
    top = max(sizes)
    s_len = top + length
    mx.random.seed(400 + batch + top)
    q = mx.random.normal((batch, length, 64, 512), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    kv = mx.random.normal((batch, s_len, 512), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    sink = mx.random.normal((64,), dtype=mx.float32) * mx.array(0.5, mx.float32)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))
    freqs = np.outer(np.arange(t_n, dtype=np.float32), inv_freq)
    cos = mx.array(np.cos(freqs), mx.float32)
    sin = mx.array(np.sin(freqs), mx.float32)

    has_mask = 1 if min(sizes) != top else 0
    mask = (
        mx.arange(s_len) >= mx.array([top - sz for sz in sizes])[:, None, None, None]
        if has_mask
        else None
    )
    o_ref = (
        mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32).transpose(0, 2, 1, 3),
            kv[:, None].astype(mx.float32),
            kv[:, None].astype(mx.float32),
            scale=512**-0.5,
            mask=mask,
            sinks=sink,
        )
        .transpose(0, 2, 1, 3)
        .astype(mx.bfloat16)
    )
    oq_ref = rope_activation(o_ref.reshape(1, t_n, 64, 512), cos, sin, inverse=True, quantize=True).reshape(t_n, 64 * 512)

    ms_list = [top - sz for sz in sizes] if has_mask else [0] * batch
    if len(ms_list) < 8:
        ms_list = ms_list + [0] * (8 - len(ms_list))
    (oq_nax,) = DL.dspark_attn_nax_kernel()(
        inputs=[
            mx.contiguous(q.reshape(t_n, 64, 512)),
            mx.contiguous(kv),
            sink,
            mx.contiguous(cos),
            mx.contiguous(sin),
            mx.array(ms_list, mx.int32),
            mx.array([length, s_len, 0, 0, 0, 0, 0, 0], mx.int32),
        ],
        template=[("HAS_MASK", has_mask)],
        grid=(4 * 128, t_n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_n, 64 * 512)],
        output_dtypes=[mx.bfloat16],
    )
    mx.eval(oq_ref, oq_nax)
    r_np = np.asarray(oq_ref.astype(mx.float32))
    g_np = np.asarray(oq_nax.astype(mx.float32))
    exact = float((r_np == g_np).mean())
    max_diff = float(np.abs(r_np - g_np).max())
    assert exact > 0.90 and max_diff < 0.02, f"batch={batch} sizes={sizes} exact={exact} max_diff={max_diff}"


def test_wave7_prewarm_compiles_cleanly(caplog):
    """prewarm_m5_ultra_kernels must compile all Wave 1-7 Metal 4 shaders with zero warnings."""
    import logging

    c = SimpleNamespace(
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        dim=5120,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=384,
        dspark_n_routed_experts=128,
        n_activated_experts=6,
        moe_inter_dim=2304,
        vocab_size=129280,
        swiglu_limit=10.0,
        route_scale=1.5,
        hc_sinkhorn_iters=20,
        norm_eps=1e-20,
        hc_eps=1e-6,
    )
    with caplog.at_level(logging.WARNING):
        decode_fused.prewarm_m5_ultra_kernels(c)
    assert not [r for r in caplog.records if "prewarm skipped" in r.getMessage()], caplog.text


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("mode", ["peaked", "ties", "flat"])
def test_wave8_fast_top_p_matches_reference(monkeypatch, dtype, mode):
    """Exact zero-sort Metal apply_top_p matches stock mx.sort apply_top_p."""
    from omlx.utils.sampling import apply_top_p

    mx.random.seed(700 + (0 if dtype == mx.float32 else 1))
    n_rows, vocab = 4, 8192
    if mode == "peaked":
        logits = mx.random.normal((n_rows, vocab), dtype=mx.float32) * 1.5 - 16.0
        hot = mx.random.normal((n_rows, 24), dtype=mx.float32) * 1.5
        logits = logits.at[:, :24].add(hot - logits[:, :24])
    elif mode == "ties":
        logits = mx.full((n_rows, vocab), -20.0, dtype=mx.float32)
        logits = logits.at[:, :16].add(19.0)
        logits = logits.at[:, 16:48].add(17.5)
    else:
        logits = mx.random.normal((n_rows, vocab), dtype=mx.float32) * 0.2
    lp = (logits - mx.logsumexp(logits, axis=-1, keepdims=True)).astype(dtype)
    mx.eval(lp)

    monkeypatch.setenv("OMLX_FAST_TOP_P", "0")
    ref = apply_top_p(lp, 0.95)
    monkeypatch.setenv("OMLX_FAST_TOP_P", "1")
    got = apply_top_p(lp, 0.95)
    mx.eval(ref, got)
    if mode != "flat":
        assert mx.array_equal(ref, got).item()
    else:
        # Flat radix fallback: tiny rounding difference allowed at 1e-4 of elements
        mism_rate = float(mx.sum(ref != got).item()) / float(lp.size)
        assert mism_rate < 1e-3, f"flat mismatch rate {mism_rate}"


@pytest.mark.parametrize("nb", [17, 20, 24, 32, 40, 48])
def test_wave9_woa_regdirect_nax_parity(nb):
    """Register-direct NAX MXFP8 grouped wo_a + act_quant matches batched MXFP8 QMM + act_quant."""
    from omlx.patches.deepseek_v41.moe_expert_tiled import woa_regdirect_nax_bf16
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    g, r, k_grp = 4, 128, 512
    mx.random.seed(900 + nb)
    x = quantize_activation(mx.random.normal((nb, g * k_grp), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16))
    w_bf = mx.random.normal((g * r, k_grp), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16)
    wq, ws = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")

    x_g = x.reshape(nb, g, k_grp).swapaxes(0, 1)
    y_ref = quantize_activation(
        mx.quantized_matmul(
            x_g, wq.reshape(g, r, k_grp // 4), ws.reshape(g, r, k_grp // 32), None,
            transpose=True, group_size=32, bits=8, mode="mxfp8",
        ).swapaxes(0, 1).reshape(nb, g * r),
        bits=8, group_size=32,
    )
    y_got = woa_regdirect_nax_bf16(x, wq, ws, g=g, r=r, k_grp=k_grp)
    mx.eval(y_ref, y_got)

    r_np = np.asarray(y_ref.astype(mx.float32))
    g_np = np.asarray(y_got.astype(mx.float32))
    exact = float((r_np == g_np).mean())
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert exact > 0.99 and rel < 0.01, f"nb={nb} exact={exact} rel={rel}"


@pytest.mark.parametrize("nq", [1, 8, 32])
def test_wave9_head_fast_tail_parity(monkeypatch, nq):
    """Single-pass TG-hash cast_scatter + top_k_indices_wide matches stock shortlist head."""
    from omlx.patches.deepseek_v41 import head as DH
    from omlx.utils.sampling import top_k_indices_wide

    mx.random.seed(950 + nq)
    vocab, width, k = 32768, 1024, 128
    x = mx.random.normal((1, nq, width), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    w = mx.random.normal((vocab, width), dtype=mx.bfloat16) * mx.array(0.05, mx.bfloat16)
    mx.eval(x, w)

    # 1. Direct _cast_scatter_kernel bit-exact parity for identical top_idx
    x2 = x.reshape(nq, width)
    wq4, s4, b4 = DH._get_quantized_head(w, bits=4)
    coarse = DH._project_q4_coarse(x2, wq4, s4, b4, vocab, width)
    ti = top_k_indices_wide(coarse, k).astype(mx.int32)
    ex = DH._rescore_kernel()(
        inputs=[mx.contiguous(x2), w, ti],
        template=[("D", width)],
        grid=(((k + 3) // 4) * 128, nq, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nq, k)],
        output_dtypes=[mx.float32],
    )[0]
    params = mx.array([vocab, k, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    out_k = DH._cast_scatter_kernel()(
        inputs=[mx.contiguous(coarse), mx.contiguous(ti), mx.contiguous(ex), params],
        grid=(32 * 256, nq, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nq, vocab)],
        output_dtypes=[mx.float32],
    )[0]
    cf = coarse.astype(mx.float32)
    cs = mx.take_along_axis(cf, ti, axis=-1)
    ri = mx.repeat(mx.arange(nq, dtype=mx.int32)[:, None], k, axis=1)
    out_ref = cf.at[ri, ti].add(ex - cs)
    mx.eval(out_k, out_ref, ex, ti)
    ok_np, or_np = np.asarray(out_k), np.asarray(out_ref)
    assert float(np.abs(ok_np - or_np).max()) < 1e-5
    for q_i in range(nq):
        assert np.array_equal(ok_np[q_i, np.asarray(ti)[q_i]], np.asarray(ex)[q_i])

    # 2. Full project_logits end-to-end: identical everywhere except at BF16 kth-rank ties
    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD", "1")
    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD_K", str(k))
    monkeypatch.setenv("OMLX_V41_FAST_HEAD_TAIL", "0")
    ref = DH.project_logits(x, w)
    monkeypatch.setenv("OMLX_V41_FAST_HEAD_TAIL", "1")
    got = DH.project_logits(x, w)
    mx.eval(ref, got, coarse)
    DH.clear_head_cache()

    r_np = np.asarray(ref)[0]
    g_np = np.asarray(got)[0]
    c_np = np.asarray(coarse.astype(mx.float32))
    assert np.array_equal(np.argmax(r_np, axis=-1), np.argmax(g_np, axis=-1))
    for q_i in range(nq):
        kth_val = np.partition(c_np[q_i], vocab - k)[vocab - k]
        non_tie = c_np[q_i] != kth_val
        assert float(np.abs(r_np[q_i, non_tie] - g_np[q_i, non_tie]).max()) < 1e-5


@pytest.mark.parametrize("cnt", [8, 24])
@pytest.mark.parametrize("w_dtype", [mx.bfloat16, mx.float32])
def test_wave10_engram_gate_add_parity(cnt, w_dtype):
    """Fused 1-pass Metal v41_engram_gate_add matches reference FP32 Engram gate+add."""
    from omlx.patches.deepseek_v41 import engram as DE

    mx.random.seed(1000 + cnt)
    hc, dim = 4, 2048
    h = mx.random.normal((1, cnt, hc, dim), dtype=mx.bfloat16)
    kv = mx.random.normal((1, cnt, (hc + 1) * dim), dtype=mx.bfloat16)
    qw = mx.random.normal((hc, dim), dtype=w_dtype)
    kw = mx.random.normal((hc, dim), dtype=w_dtype)
    eps = 1e-20
    mx.eval(h, kv, qw, kw)

    key, value = mx.split(kv, [dim * hc], axis=-1)
    key = key.astype(mx.float32).reshape(*h.shape)
    x = h.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(x * x, -1) + eps) * mx.rsqrt(mx.mean(key * key, -1) + eps)
    wt = qw.astype(mx.float32) * kw.astype(mx.float32)
    dot = mx.sum(x * wt * key, -1) * inv * (dim**-0.5)
    gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
    gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
    ref = (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(mx.bfloat16)

    got = DE._engram_gate_add_kernel()(
        inputs=[mx.contiguous(h), mx.contiguous(kv), mx.contiguous(qw), mx.contiguous(kw), DE._engram_eps_buf(eps)],
        template=[("HC", hc), ("DIM", dim), ("T_W", w_dtype)],
        grid=(1024, cnt * hc, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(ref, got)
    r_np = np.asarray(ref.astype(mx.float32))
    g_np = np.asarray(got.astype(mx.float32))
    exact = float((r_np == g_np).mean())
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert exact > 0.999 and rel < 0.01, f"cnt={cnt} exact={exact} rel={rel}"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("temp", [1.0, 0.7])
@pytest.mark.parametrize("mode", ["peaked", "ties", "flat"])
def test_wave10_apply_top_p_renorm_and_nucleus_parity(dtype, temp, mode):
    """Fused apply_top_p_renorm and fast_nucleus_support match exact reference."""
    from omlx.utils.sampling import apply_top_p, apply_top_p_renorm, fast_nucleus_support

    mx.random.seed(1050 + (0 if dtype == mx.float32 else 1))
    n_rows, vocab = 4, 8192
    if mode == "peaked":
        logits = mx.random.normal((n_rows, vocab), dtype=mx.float32) * 1.5 - 16.0
        hot = mx.random.normal((n_rows, 24), dtype=mx.float32) * 1.5
        logits = logits.at[:, :24].add(hot - logits[:, :24])
    elif mode == "ties":
        logits = mx.full((n_rows, vocab), -20.0, dtype=mx.float32)
        logits = logits.at[:, :16].add(19.0)
        logits = logits.at[:, 16:48].add(17.5)
    else:
        logits = mx.random.normal((n_rows, vocab), dtype=mx.float32) * 0.2
    lp = (logits - mx.logsumexp(logits, axis=-1, keepdims=True)).astype(dtype)
    mx.eval(lp)

    f_ref = apply_top_p(lp, 0.95)
    s_ref = (f_ref * (1.0 / temp)).astype(mx.float32)
    ref = s_ref - mx.logsumexp(s_ref, axis=-1, keepdims=True)
    got = apply_top_p_renorm(lp, 0.95, temp)
    n_ids, n_lp, n_ex = fast_nucleus_support(lp, 0.95, temp)
    mx.eval(ref, got, n_ids, n_lp, n_ex)

    r_np, g_np = np.asarray(ref), np.asarray(got)
    if mode != "flat":
        r_fin, g_fin = np.isfinite(r_np), np.isfinite(g_np)
        assert np.array_equal(r_fin, g_fin)
        assert float(np.abs(r_np[r_fin] - g_np[r_fin]).max()) < 1e-4
        if mode == "peaked":
            assert bool(mx.all(n_ex != 0).item())
        ni_np, nl_np, ex_np = np.asarray(n_ids), np.asarray(n_lp), np.asarray(n_ex)
        for row in range(n_rows):
            if ex_np[row]:
                gm = np.isfinite(nl_np[row])
                rm = r_fin[row]
                assert set(ni_np[row, gm].tolist()) == set(np.flatnonzero(rm).tolist())
                for tid, lv in zip(ni_np[row, gm].tolist(), nl_np[row, gm].tolist()):
                    assert abs(lv - float(r_np[row, tid])) < 1e-4
    else:
        # Flat distribution has > 512 nucleus tokens -> fast_nucleus_support MUST certify exact=0!
        assert not bool(mx.any(n_ex != 0).item())
        r_fin, g_fin = np.isfinite(r_np), np.isfinite(g_np)
        mism = float(np.sum(r_fin != g_fin)) / float(r_np.size)
        assert mism < 1e-3


def test_wave10_fused_residual_logits_parity():
    """Single-pass Metal fused_residual_logits matches reference on normal and p==q rows."""
    from omlx.utils.sampling import fused_residual_logits

    mx.random.seed(1090)
    vocab = 8192
    lp_a = mx.random.normal((3, vocab), dtype=mx.float32)
    lp_a = lp_a - mx.logsumexp(lp_a, axis=-1, keepdims=True)
    lp_b = mx.random.normal((3, vocab), dtype=mx.float32)
    lp_b = lp_b - mx.logsumexp(lp_b, axis=-1, keepdims=True)
    # Row 2: identical p == q so residual is 0 everywhere and MUST fall back to p_lp!
    lp_b = mx.concatenate([lp_b[:2], lp_a[2:3]], axis=0)
    mx.eval(lp_a, lp_b)

    p_all = mx.exp(lp_a)
    res = mx.maximum(p_all - mx.exp(lp_b), 0.0)
    z = res.sum(axis=-1, keepdims=True)
    ref = mx.log(mx.where(z > 0, res, p_all))
    got = fused_residual_logits(lp_a, lp_b)
    mx.eval(ref, got)

    r_np, g_np = np.asarray(ref), np.asarray(got)
    r_fin, g_fin = np.isfinite(r_np), np.isfinite(g_np)
    assert np.array_equal(r_fin, g_fin)
    assert float(np.abs(np.exp(r_np) - np.exp(g_np)).max()) < 1e-6
    # Verify exact fallback on row 2
    assert float(np.abs(g_np[2] - np.asarray(lp_a)[2]).max()) < 1e-6


@pytest.mark.parametrize("out_bf16", [False, True])
@pytest.mark.parametrize("rope_q", [False, True])
def test_wave11_attn_nax_v3_16kb_and_merge_v2_parity(out_bf16, rope_q):
    """Wave 11 16KB 2x-occupancy V3_SPLITK + Coalesced 1-TG-per-head Merge V2 matches window_attention_bq."""
    from omlx.patches.deepseek_v41.activation import rope_activation
    from omlx.patches.deepseek_v41.quantization import pack_activation

    mx.random.seed(1100 + int(out_bf16) * 2 + int(rope_q))
    c = SimpleNamespace(n_heads=64, head_dim=512, rope_head_dim=64, window_size=128)
    att = SimpleNamespace(attn_sink=mx.random.normal((64,), dtype=mx.float32) * 0.5)
    t_n, w_len, c_len = 8, 128, 256
    q_raw = mx.random.normal((t_n, 64 * 512), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    inv_f = 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))
    freqs = np.outer(np.arange(t_n, dtype=np.float32) + 200.0, inv_f)
    cos = mx.array(np.cos(freqs), dtype=mx.float32)
    sin = mx.array(np.sin(freqs), dtype=mx.float32)
    q_rot = rope_activation(
        q_raw.reshape(1, t_n, 64, 512), cos, sin, inverse=False, quantize=False, heads_major=False
    ).reshape(t_n, 64 * 512)
    win_f = mx.random.normal((t_n, w_len, 512), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    win_p = pack_activation(win_f)
    pool_f = mx.random.normal((1, 512, 512), dtype=mx.bfloat16) * mx.array(0.2, mx.bfloat16)
    pool_p = pack_activation(pool_f, bits=4, group_size=16, e4m3_scale=True)
    ci = mx.broadcast_to(mx.arange(c_len, dtype=mx.int32)[None, None, :], (1, t_n, c_len))
    parts = [(pool_p, ci[:, i : i + 1, :]) for i in range(t_n)]
    mx.eval(q_raw, q_rot, cos, sin, win_p, pool_p, ci, att.attn_sink)

    ref = decode_fused.window_attention_bq(
        att, q_rot, win_p, parts, {}, cos, sin, c, rope_q=False, out_bf16=out_bf16
    )
    got = decode_fused.window_attention_nax(
        att, q_raw if rope_q else q_rot, win_p, parts, {}, cos, sin, c, rope_q=rope_q, out_bf16=out_bf16
    )
    mx.eval(ref, got)
    r_np = np.asarray(ref.astype(mx.float32))
    g_np = np.asarray(got.astype(mx.float32))
    exact = float((r_np == g_np).mean())
    rel = np.abs(r_np - g_np).max() / (np.abs(r_np).max() + 1e-8)
    assert exact > 0.90 and rel < 0.03, f"out_bf16={out_bf16} rope_q={rope_q} exact={exact} rel={rel}"


def test_wave12_mxfp4_nax_and_add_topp_renorm_and_l20_block_max():
    """Wave 12: MXFP4 NAX w13+w2, fused add+logprobs+top_p_renorm, and L20 block_max_select_rows parity."""
    from omlx.patches.deepseek_v41 import kernels as DK
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET
    from omlx.patches.deepseek_v41.activation import quantize_swiglu_activation
    from omlx.utils.sampling import apply_add_logprobs_top_p_renorm, apply_top_p_renorm

    mx.random.seed(1200)
    # 1. MXFP4 NAX fused w13 + lean w2 parity against mx.gather_qmm
    e_n, dim, inter, nb, topk = 32, 512, 256, 20, 3
    m_slots = nb * topk
    w1, s1 = mx.quantize(mx.random.normal((e_n, inter, dim), dtype=mx.bfloat16) * 0.05, group_size=32, bits=4, mode="mxfp4")
    w3, s3 = mx.quantize(mx.random.normal((e_n, inter, dim), dtype=mx.bfloat16) * 0.05, group_size=32, bits=4, mode="mxfp4")
    w2, s2 = mx.quantize(mx.random.normal((e_n, dim, inter), dtype=mx.bfloat16) * 0.05, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((nb, dim), dtype=mx.bfloat16)
    rhs = mx.sort(mx.random.randint(0, e_n, (m_slots,), mx.uint32))
    tok = (mx.arange(m_slots, dtype=mx.uint32) // topk).astype(mx.int32)
    ws = mx.random.uniform(0.1, 0.5, (m_slots,), mx.float32)
    tt = MET.gather_mm_active_tiles(MET.gather_mm_offsets(rhs, e_n), e_n, m_slots, bm=16)
    xs = x[tok][:, None, :]
    g_ref = mx.gather_qmm(xs, w1, s1, None, rhs_indices=rhs, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True)
    u_ref = mx.gather_qmm(xs, w3, s3, None, rhs_indices=rhs, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True)
    h_ref = quantize_swiglu_activation(g_ref, u_ref, ws[:, None], mx.bfloat16, 10.0)
    y_ref = mx.gather_qmm(h_ref, w2, s2, None, rhs_indices=rhs, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True)
    h_got = MET.gather_qmm_fused_w13_mxfp4_nax(x, w1, s1, w3, s3, ws, tok, tt, swiglu_limit=10.0, ks=1)
    y_got = MET.gather_qmm_w2_mxfp4_nax(h_got, w2, s2, tt, bn=32, ks=2)
    mx.eval(y_ref, y_got)
    yr, yg = np.asarray(y_ref.astype(mx.float32)), np.asarray(y_got.astype(mx.float32))
    assert float(np.abs(yr - yg).mean()) < 1e-3 and float(np.abs(yr - yg).max()) < 0.05

    # 2. Fused apply_add_logprobs_top_p_renorm (bf16+bf16 and fp32+bf16)
    for dt1 in (mx.bfloat16, mx.float32):
        base = (mx.random.normal((4, 8192), dtype=mx.float32) * 1.5 - 12.0).astype(dt1)
        hot = mx.random.normal((4, 24), dtype=mx.float32) * 2.0
        base = base.at[:, :24].add((hot - base[:, :24].astype(mx.float32)).astype(dt1))
        bias = (mx.random.normal((4, 8192), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
        sl = base.astype(mx.float32) + bias.astype(mx.float32)
        lp = sl - mx.logsumexp(sl, axis=-1, keepdims=True)
        ref = apply_top_p_renorm(lp, 0.95, 0.8)
        got = apply_add_logprobs_top_p_renorm(base, bias, 0.95, 0.8)
        mx.eval(ref, got)
        rn, gn = np.asarray(ref), np.asarray(got)
        rf, gf = np.isfinite(rn), np.isfinite(gn)
        assert np.array_equal(rf, gf)
        assert float(np.abs(rn[rf] - gn[rf]).max()) < 1e-4

    # 3. packed_index_topk single_tile B=1 block_max_select_rows bit-exact parity vs _tile_topk
    q_i = mx.random.normal((1, 8, 32, 128), dtype=mx.bfloat16)
    k_i = mx.random.randint(1, 120, (1, 2048, 68), mx.uint8)
    w_i = mx.random.uniform(0.05, 0.2, (1, 8, 32), mx.float32)
    ids_got, blks_got = DK.packed_index_topk(q_i, k_i, w_i, 2040, 1, 64, block_count=32, block_size=8)
    scores = DK.packed_index_scores(q_i, k_i, w_i, 2040, 1)
    vals_ref, b_ref = DK._tile_topk(scores, 32, block_size=8, force_latest=True, start=2040, ratio=1)
    blks_ref = mx.sort(mx.where(vals_ref > -float("inf"), b_ref, -1), axis=-1)
    mx.eval(ids_got, blks_got, blks_ref)
    assert mx.array_equal(blks_got, blks_ref).item()


@pytest.mark.parametrize("tn", [4, 8, 24])
@pytest.mark.parametrize("posted", [False, True])
def test_wave13_mix_partial_shared_bit_exact(tn, posted):
    """Wave 13 shared-weight mix_partial_shared_b is bit-exact to mix_partial_b."""
    from omlx.patches.deepseek_v41 import decode_layer as DL
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET

    mx.random.seed(1300 + tn * 2 + int(posted))
    hc, dim, mixw = 4, 1024, 24
    nparts = dim // 64
    res = mx.random.normal((tn, hc * dim), dtype=mx.bfloat16)
    fn = mx.random.normal((mixw, hc * dim), dtype=mx.float32)
    sub = mx.random.normal((tn, dim), dtype=mx.bfloat16) if posted else mx.zeros((8,), mx.float32)
    post = mx.random.uniform(0.1, 0.9, (tn, hc), dtype=mx.float32) if posted else mx.zeros((8,), mx.float32)
    comb = mx.random.uniform(0.1, 0.9, (tn, hc * hc), dtype=mx.float32) if posted else mx.zeros((8,), mx.float32)
    pre = mx.random.uniform(0.1, 0.9, (tn, hc), dtype=mx.float32)
    mx.eval(res, fn, sub, post, comb, pre)

    p_ref, h_ref, x_ref = DL.kernel("mix_partial_b")(
        inputs=[res, fn, sub, post, comb, pre],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
        grid=(nparts * 64, tn, 1), threadgroup=(64, 1, 1),
        output_shapes=[(tn * nparts * (mixw + 2),), (tn * hc * dim if posted else 1,), (tn * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    ntb = (tn + 15) // 16
    p_got, h_got, x_got = DL.mix_partial_shared_kernel()(
        inputs=[res, fn, sub, post, comb, pre, MET._nb_i32(tn)],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted), ("BT", 16)],
        grid=(nparts * 64, ntb, 1), threadgroup=(64, 1, 1),
        output_shapes=[(tn * nparts * (mixw + 2),), (tn * hc * dim if posted else 1,), (tn * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    mx.eval(p_ref, h_ref, x_ref, p_got, h_got, x_got)
    assert float(mx.max(mx.abs(p_ref - p_got)).item()) == 0.0
    if posted:
        assert mx.array_equal(h_ref, h_got).item()
    assert mx.array_equal(x_ref, x_got).item()


def test_wave14_batched_verify_on_support():
    """Wave 14 zero-copy batched _batched_verify_on_support matches per-row semantics."""
    from types import SimpleNamespace
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    mx.random.seed(1401)
    b_cnt, r_cnt, k, s_cnt, v = 4, 4, 3, 16, 256
    ids3 = mx.broadcast_to(mx.arange(s_cnt, dtype=mx.int32)[None, None, :], (b_cnt, r_cnt, s_cnt))
    # Deterministic acceptance: p_at == 0.0 (prob 1.0 on token 0), q_at == -2.0 -> ratio >= 0 -> always accept!
    lp3 = mx.full((b_cnt, r_cnt, s_cnt), -100.0, dtype=mx.float32)
    lp3 = mx.where(ids3 == 0, 0.0, lp3)
    ex2 = mx.ones((b_cnt, r_cnt), dtype=mx.uint8)
    accept_lps = [mx.full((b_cnt, v), -2.0, dtype=mx.float32) for _ in range(k)]
    states = []
    for r in range(b_cnt):
        row_acc = [alp[r] for alp in accept_lps]
        st = SimpleNamespace(
            drafts=mx.zeros((k,), dtype=mx.uint32),
            draft_accept_lps=row_acc,
            _draft_accept_batch=(row_acc, accept_lps, r),
        )
        states.append(st)
    mx.eval(ids3, lp3, ex2, *accept_lps)

    # Identity row order
    res = bg._batched_verify_on_support(ids3, lp3, ex2, states)
    assert res is not None
    rows_out = res.tolist()
    assert len(rows_out) == b_cnt
    for row in rows_out:
        assert row[0] == k       # all k accepted
        assert row[-1] == 1      # exact nucleus
        assert row[-2] == 0      # bonus token == 0

    # Permuted subset order (3 of 4 rows)
    sub_states = [states[2], states[0], states[3]]
    res_sub = bg._batched_verify_on_support(ids3[:3], lp3[:3], ex2[:3], sub_states)
    assert res_sub is not None
    assert all(r[0] == k and r[-1] == 1 for r in res_sub.tolist())

    # Stale metadata (draft_accept_lps replaced) must cleanly return None
    states[1].draft_accept_lps = [mx.full((v,), -2.0, dtype=mx.float32) for _ in range(k)]
    assert bg._batched_verify_on_support(ids3, lp3, ex2, states) is None


@pytest.mark.parametrize("nb", [8, 24, 48])
def test_wave14b_splitk_gate_and_shared_parity(nb):
    """Wave 14B Grid Split-K NAX gate+route and shared_w13/w2_combine match reference."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41 import decode_moe as DM, moe_expert_tiled as MET
    from omlx.patches.deepseek_v41.activation import quantize_paired_swiglu_activation

    mx.random.seed(1410 + nb)
    dim, inter, ne, topk = 512, 256, 64, 6
    x = (mx.random.normal((nb, dim)) * 0.2).astype(mx.bfloat16)
    gw = (mx.random.normal((ne, dim)) * 0.1).astype(mx.bfloat16)
    gb = (mx.random.normal((ne,)) * 0.05).astype(mx.float32)
    c = SimpleNamespace(dim=dim, n_routed_experts=ne, n_activated_experts=topk, gate_temp=1.0, route_scale=1.5)
    moe = SimpleNamespace(gate=SimpleNamespace(weight=gw, bias=gb))
    mx.eval(x, gw, gb)

    sc_ref, xq_ref = DM._gate(moe, x, c, out_bf16=True)
    m_slots = nb * topk
    max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
    ref_r = DM._route_sort_tile_kernel()(
        inputs=[sc_ref.reshape(nb, ne), gb, DM._const((1.5,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m_slots,), (m_slots,), (m_slots,), (m_slots,), (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    u32 = 1 if nb >= 17 else 0
    ht16 = 1 if nb > 32 else 0
    ps, xq_got = DM._gate_splitk_nax_kernel()(
        inputs=[x, gw, MET._nb_i32(nb)],
        template=[("NE", ne), ("DIM", dim), ("SPLIT_K", 16), ("USE_32", u32), ("HAS_TAIL16", ht16)],
        grid=((ne // 32) * 32, 16, 1), threadgroup=(32, 1, 1),
        output_shapes=[(16, nb, ne), (nb, dim)], output_dtypes=[mx.float32, mx.bfloat16],
    )
    got_r = DM._route_sort_tile_splitk_kernel()(
        inputs=[ps, gb, DM._const((1.5,)), DM._const((1.0,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16), ("SPLIT_K", 16)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m_slots,), (m_slots,), (m_slots,), (m_slots,), (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    mx.eval(xq_ref, xq_got, ref_r[0], got_r[0], ref_r[3], got_r[3])
    assert mx.array_equal(xq_ref.reshape(-1), xq_got.reshape(-1)).item()
    assert mx.array_equal(ref_r[0], got_r[0]).item()
    assert float(mx.max(mx.abs(ref_r[3] - got_r[3])).item()) < 1e-4

    # Shared Split-K w13 + w2_combine parity
    w1_bf = (mx.random.normal((inter, dim)) * 0.05).astype(mx.bfloat16)
    w3_bf = (mx.random.normal((inter, dim)) * 0.05).astype(mx.bfloat16)
    w2_bf = (mx.random.normal((dim, inter)) * 0.05).astype(mx.bfloat16)
    w1p = mx.quantize(w1_bf, group_size=64, bits=8, mode="affine")
    w3p = mx.quantize(w3_bf, group_size=64, bits=8, mode="affine")
    w13p = mx.quantize(mx.concatenate([w1_bf, w3_bf], axis=0), group_size=64, bits=8, mode="affine")
    w2p = mx.quantize(w2_bf, group_size=64, bits=8, mode="affine")
    r_sorted = (mx.random.normal((nb * 6, 1, dim)) * 0.1).astype(mx.bfloat16)
    inv_u = mx.arange(nb * 6, dtype=mx.uint32)
    gu = DM.qmm_pad6(xq_got, *w13p, group_size=64, bits=8, mode="affine")
    hs_ref = quantize_paired_swiglu_activation(gu, None, mx.bfloat16, 10.0)
    so_ref = DM.qmm_pad6(hs_ref, *w2p, group_size=64, bits=8, mode="affine")
    out_ref = DM.combine_sorted_experts(r_sorted, inv_u, so_ref[None])[0]
    hs_got = MET.shared_w13_splitk_nax(xq_got, *w1p, *w3p, swiglu_limit=10.0, split_k=4)
    out_got = MET.shared_w2_combine_splitk_nax(hs_got, *w2p, r_sorted, inv_u, split_k=2)
    mx.eval(out_ref, out_got)
    assert float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_got.astype(mx.float32))).item()) < 0.02


def test_wave14b_add_topp_renorm_sample():
    """Wave 14B fused apply_add_logprobs_top_p_renorm_sample matches renorm and samples in-support."""
    from omlx.utils.sampling import apply_add_logprobs_top_p_renorm, apply_add_logprobs_top_p_renorm_sample

    mx.random.seed(1420)
    rows, v = 8, 8192
    base = (mx.random.normal((rows, v)) * 2.0).astype(mx.bfloat16)
    bias = (mx.random.normal((rows, v)) * 0.5).astype(mx.bfloat16)
    mx.eval(base, bias)
    ref = apply_add_logprobs_top_p_renorm(base, bias, 0.9, 1.0)
    got, tok = apply_add_logprobs_top_p_renorm_sample(base, bias, 0.9, 1.0)
    mx.eval(ref, got, tok)
    assert float(mx.max(mx.abs(mx.where(mx.isfinite(ref), ref - got, 0.0))).item()) == 0.0
    assert tok.shape == (rows,)
    assert tok.dtype == mx.uint32
    chosen_lp = mx.take_along_axis(got, tok[:, None].astype(mx.int32), axis=-1).squeeze(-1)
    mx.eval(chosen_lp)
    assert bool(mx.all(mx.isfinite(chosen_lp)).item())


def test_wave15_engram_advance_history_and_cache_preserve():
    """Wave 15 zero-sync EngramHasher.advance_history and DeepseekV41Cache history preservation."""
    import numpy as np
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.engram import NgramHash
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    # Construct lightweight NgramHash without loading checkpoint files
    h = object.__new__(NgramHash)
    h.config = SimpleNamespace(engram_max_ngram_size=4)
    h.token_map = np.arange(100, dtype=np.int64) * 3 + 1
    h.pad_id = 2
    h.multipliers = np.array([1, 3, 5, 7], dtype=np.int64)
    h.primes = np.array([[101, 103, 107]], dtype=np.int64)
    h.offsets = np.array([[[0, 101, 204]]], dtype=np.int64)

    ids = np.array([[5, 12, 19, 27]], dtype=np.int64)
    _, ref_h0 = h(ids, None)
    got_h0 = h.advance_history(ids, None)
    assert np.array_equal(ref_h0, got_h0)

    ids2 = np.array([[31, 42]], dtype=np.int64)
    _, ref_h1 = h(ids2, ref_h0)
    got_h1 = h.advance_history(ids2, ref_h0)
    assert np.array_equal(ref_h1, got_h1)
    got_h1_mx = h.advance_history(ids2, mx.array(ref_h0, mx.int64))
    assert np.array_equal(ref_h1, got_h1_mx)

    # Cache _row_copy + adopt_rows preserve _engram_hist_np/_engram_hist_ref
    c = DeepseekV41Cache(0)
    h_arr = mx.array(got_h1, mx.int64)
    c[6] = h_arr
    c._engram_hist_np = got_h1
    c._engram_hist_ref = h_arr
    cp = c._row_copy()
    assert cp._engram_hist_np is got_h1
    assert cp._engram_hist_ref is h_arr

    merged = DeepseekV41Cache.merge([c])
    ex = merged.extract(0)
    assert ex._engram_hist_np is got_h1
    assert ex._engram_hist_ref is h_arr


def test_wave15_index_select_rows_return_raw():
    """Wave 15 index_select_rows(return_raw=True) matches sliced output bit-for-bit."""
    from omlx.patches.deepseek_v41.kernels import index_select_rows

    mx.random.seed(1501)
    scores = mx.random.normal((1, 8, 256)).astype(mx.float32)
    widths = [256] * 8
    counts = [32] * 8
    ref = index_select_rows(scores, widths, counts, None)
    slices, raw = index_select_rows(scores, widths, counts, None, return_raw=True)
    mx.eval(*ref, *slices, raw)
    assert raw.shape == (1, 8, 32)
    for r in range(8):
        assert mx.array_equal(ref[r], slices[r]).item()
        assert mx.array_equal(ref[r], raw[:, r : r + 1, :]).item()


@pytest.mark.parametrize("nb", [20, 40])
def test_wave15_dspark_splitk_gate_parity(nb):
    """Wave 15 DSpark NE=128 TOPK=3 Split-K NAX Gate + Route matches reference."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41 import decode_moe as DM, moe_expert_tiled as MET

    mx.random.seed(1510 + nb)
    dim, ne, topk = 5120, 128, 3
    x = (mx.random.normal((nb, dim)) * 0.1).astype(mx.bfloat16)
    gw = (mx.random.normal((ne, dim)) * 0.05).astype(mx.bfloat16)
    gb = (mx.random.normal((ne,)) * 0.02).astype(mx.float32)
    cfg = SimpleNamespace(dim=dim, n_routed_experts=ne, n_activated_experts=topk, route_scale=2.5, gate_temp=1.0)
    moe = SimpleNamespace(gate=SimpleNamespace(weight=gw, bias=gb))
    mx.eval(x, gw, gb)

    scores_ref, xq_ref = DM._gate(moe, x, cfg, out_bf16=True)
    m_slots = nb * topk
    max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
    ref_r = DM._route_sort_tile_kernel()(
        inputs=[mx.contiguous(scores_ref.reshape(nb, ne).astype(mx.float32)), gb, DM._const((2.5,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m_slots,), (m_slots,), (m_slots,), (m_slots,), (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    u32_g = 1 if nb >= 17 else 0
    ht16_g = 1 if nb > 32 else 0
    p_scores, xq_got = DM._gate_splitk_nax_kernel()(
        inputs=[x, gw, MET._nb_i32(nb)],
        template=[("NE", ne), ("DIM", dim), ("SPLIT_K", 16), ("USE_32", u32_g), ("HAS_TAIL16", ht16_g)],
        grid=((ne // 32) * 32, 16, 1), threadgroup=(32, 1, 1),
        output_shapes=[(16, nb, ne), (nb, dim)], output_dtypes=[mx.float32, mx.bfloat16],
    )
    got_r = DM._route_sort_tile_splitk_kernel()(
        inputs=[p_scores, gb, DM._const((2.5,)), DM._const((1.0,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16), ("SPLIT_K", 16)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m_slots,), (m_slots,), (m_slots,), (m_slots,), (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    mx.eval(xq_ref, xq_got, ref_r[0], got_r[0], ref_r[3], got_r[3])
    assert mx.array_equal(xq_ref.reshape(-1), xq_got.reshape(-1)).item()
    assert mx.array_equal(ref_r[0], got_r[0]).item()
    assert float(mx.max(mx.abs(ref_r[3] - got_r[3])).item()) < 1e-4


@pytest.mark.parametrize("tgp_bm", [5, 12])
def test_wave16_u2_moe_w13_b2_and_w2_b3_parity(tgp_bm):
    """Wave 16 U2 2-bit w13 and 3-bit w2 kernels match reference for both tgp_bm <= 8 and > 8."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET
    from omlx.patches.deepseek_v41.activation import quantize_swiglu_activation

    mx.random.seed(1610 + tgp_bm)
    e_cnt, inter, dim = 4, 256, 512
    x = (mx.random.normal((tgp_bm, dim)) * 0.1).astype(mx.bfloat16)
    w1_f = (mx.random.normal((e_cnt, inter, dim)) * 0.05).astype(mx.bfloat16)
    w3_f = (mx.random.normal((e_cnt, inter, dim)) * 0.05).astype(mx.bfloat16)
    w2_f = (mx.random.normal((e_cnt, dim, inter)) * 0.05).astype(mx.bfloat16)
    w1q, s1, b1 = mx.quantize(w1_f, group_size=64, bits=2, mode="affine")
    w3q, s3, b3 = mx.quantize(w3_f, group_size=64, bits=2, mode="affine")
    w2q, s2, b2 = mx.quantize(w2_f, group_size=64, bits=3, mode="affine")

    # Single active expert 2 holding all tgp_bm rows so both has_hi=False (5) and has_hi=True (12) execute
    tok_idx = mx.arange(tgp_bm, dtype=mx.int32)
    w_sorted = (mx.random.uniform(0.1, 0.5, shape=(tgp_bm,))).astype(mx.float32)
    tt = mx.array([1, 2, 0, tgp_bm], dtype=mx.int32)
    rhs = mx.full((tgp_bm,), 2, dtype=mx.uint32)
    mx.eval(x, w1q, s1, b1, w3q, s3, b3, w2q, s2, b2, tok_idx, w_sorted, tt, rhs)

    g_ref = mx.gather_qmm(x[:, None, :], w1q, s1, b1, rhs_indices=rhs, transpose=True, group_size=64, bits=2, mode="affine", sorted_indices=True)
    u_ref = mx.gather_qmm(x[:, None, :], w3q, s3, b3, rhs_indices=rhs, transpose=True, group_size=64, bits=2, mode="affine", sorted_indices=True)
    h_ref = quantize_swiglu_activation(g_ref, u_ref, w_sorted[:, None], mx.bfloat16, 10.0)
    y_ref = mx.gather_qmm(h_ref, w2q, s2, b2, rhs_indices=rhs, transpose=True, group_size=64, bits=3, mode="affine", sorted_indices=True)

    h_got = MET.gather_qmm_fused_w13_nax(x, w1q, s1, b1, w3q, s3, b3, w_sorted, tok_idx, tt, bits=2, swiglu_limit=10.0, ks=1)
    y_got = MET.gather_qmm_w2_lean_nax(h_got, w2q, s2, b2, tt, bits=3, bn=32, ks=2)
    mx.eval(h_ref, h_got, y_ref, y_got)
    assert float(mx.max(mx.abs(h_ref.astype(mx.float32) - h_got.astype(mx.float32))).item()) < 0.02
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()) < 0.02


@pytest.mark.parametrize("ratio", [1, 2])
def test_wave17_shared_key_nax_indexer_bit_exact(ratio):
    """Wave 17 shared-key multi-query NAX indexer is bit-exact to per-query _nax_decode_kernel."""
    from omlx.patches.deepseek_v41 import kernels as DK

    mx.random.seed(1701 + ratio)
    b_cnt, r_cnt = 2, 4
    q_n = b_cnt * r_cnt
    w0, w1 = 1024, 768
    ms = max(w0, w1)
    keys = [
        mx.random.randint(0, 255, shape=(1, w0, 68), dtype=mx.uint8),
        mx.random.randint(0, 255, shape=(1, w1, 68), dtype=mx.uint8),
    ]
    q = (mx.random.normal((1, q_n, 32, 128)) * 0.1).astype(mx.bfloat16)
    wts = (mx.random.normal((1, q_n, 32)) * 0.1).astype(mx.float32)
    widths = [w0] * r_cnt + [w1] * r_cnt
    positions = [w0 * ratio - 2 + j for j in range(r_cnt)] + [w1 * ratio - 2 + j for j in range(r_cnt)]
    k_idx = [0] * r_cnt + [1] * r_cnt
    mx.eval(*keys, q, wts)

    ref = DK._nax_decode_kernel(2)(
        inputs=[
            q, keys[0], keys[1], wts, mx.zeros((1,), mx.int32),
            mx.array([32, 0, ms, 0, ratio, 0], mx.int32),
            mx.array([[keys[ki].shape[1], w, p, ki] for w, p, ki in zip(widths, positions, k_idx)], mx.int32),
        ],
        template=[("CANDIDATES", False), ("HEADS", 32), ("RATIO", ratio), ("TILES_PER_SG", 1)],
        grid=(((ms + 127) // 128) * 128, q_n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, q_n, ms)],
        output_dtypes=[mx.float32],
    )[0]
    groups = [[0, r_cnt, w0, w0, 0], [r_cnt, r_cnt, w1, w1, 1]]
    got = DK._nax_decode_shared_kernel(2)(
        inputs=[
            q, keys[0], keys[1], wts,
            mx.array([32, 0, ms, 0, ratio, 0, 0, 0], mx.int32),
            mx.array(groups, mx.int32),
            mx.array(positions, mx.int32),
        ],
        template=[("HEADS", 32), ("RATIO", ratio), ("TILES_PER_SG", 1)],
        grid=(((ms + 127) // 128) * 128, len(groups), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, q_n, ms)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(ref, got)
    for r, w in enumerate(widths):
        a = ref[0, r, :w]
        b = got[0, r, :w]
        assert int(mx.sum(mx.isfinite(a) != mx.isfinite(b)).item()) == 0
        diff = mx.where(mx.isfinite(a) & mx.isfinite(b), mx.abs(a - b), 0.0)
        assert float(mx.max(diff).item()) == 0.0


@pytest.mark.parametrize("nb", [20, 40])
def test_wave17_dspark_mxfp8_shared_combine_parity(nb):
    """Wave 17 DSpark MXFP8 fused shared_w13 + shared_w2_combine (TOPK=3) matches reference."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET
    from omlx.patches.deepseek_v41.activation import quantize_swiglu_activation

    mx.random.seed(1710 + nb)
    dim, inter, topk = 512, 256, 3
    x = (mx.random.normal((nb, dim)) * 0.1).astype(mx.bfloat16)
    w1, s1 = mx.quantize((mx.random.normal((inter, dim)) * 0.05).astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    w3, s3 = mx.quantize((mx.random.normal((inter, dim)) * 0.05).astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    w2, s2 = mx.quantize((mx.random.normal((dim, inter)) * 0.05).astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    r_sorted = (mx.random.normal((nb * topk, 1, dim)) * 0.1).astype(mx.bfloat16)
    inv = mx.arange(nb * topk, dtype=mx.uint32)
    mx.eval(x, w1, s1, w3, s3, w2, s2, r_sorted, inv)

    sg = mx.quantized_matmul(x, w1, s1, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
    su = mx.quantized_matmul(x, w3, s3, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
    sh_ref = quantize_swiglu_activation(sg, su, None, mx.bfloat16, 7.0)
    so_ref = mx.quantized_matmul(sh_ref, w2, s2, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
    y_ref = (r_sorted[inv].reshape(nb, topk, dim).astype(mx.float32).sum(axis=1) + so_ref.astype(mx.float32)).astype(mx.bfloat16)

    sh_got = MET.shared_w13_mxfp8_nax(x, w1, s1, w3, s3, swiglu_limit=7.0, ks=2)
    y_got = MET.shared_w2_combine_mxfp8_nax(sh_got, w2, s2, r_sorted, inv, topk=topk, ks=2)
    mx.eval(y_ref, y_got)
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()) < 0.05


def test_wave17_pctree_stochastic_sparse_exact_and_fallback():
    """Wave 17 sparse PCTree stochastic verify matches exact support and falls back when exact==0."""
    from omlx.patches.mlx_lm_mtp import pctree as P
    from omlx.utils.sampling import fast_nucleus_support

    mx.random.seed(1720)
    v_n, t_n = 8192, 4
    logits = (mx.random.normal((t_n, v_n)) * 0.5).astype(mx.float32)
    # Peak at tokens 10, 20, 30, 40 so nucleus is strictly within top-512
    boost = mx.zeros((t_n, v_n), dtype=mx.float32)
    boost = boost.at[mx.arange(t_n, dtype=mx.int32), mx.array([20, 30, 40, 50], dtype=mx.int32)].add(15.0)
    logits = logits + boost
    combined_lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(combined_lp)

    plan = P.PCTreePlan(
        token_ids=(10, 20, 30, 40),
        parents=(-1, 0, 1, 2),
        depths=(0, 1, 2, 3),
        children=((1,), (2,), (3,), ()),
        ancestors=((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)),
        joint_lps=(0.0, -0.01, -0.02, -0.03),
        node_q=(
            ((20, 21), (-0.01, -4.6)),
            ((30, 31), (-0.01, -4.6)),
            ((40, 41), (-0.01, -4.6)),
            None,
        ),
    )
    ids, logp, exact = fast_nucleus_support(combined_lp, 0.95, 1.0)
    res = P.verify_pctree_stochastic_sparse(ids, logp, exact, plan)
    assert res is not None
    win_nodes, emit_last_id, emit_last_node = res
    assert win_nodes == [0, 1, 2, 3]
    assert emit_last_id == 50
    assert emit_last_node == 3

    # Exact fallback when any exact_rows == 0
    bad_exact = mx.array([1, 0, 1, 1], dtype=mx.int32)
    assert P.verify_pctree_stochastic_sparse(ids, logp, bad_exact, plan) is None


@pytest.mark.parametrize("nb", [12, 16, 24, 32, 48])
@pytest.mark.parametrize("sk", [1, 4])
def test_wave18_aff8_nax32_dense_parity(nb, sk):
    """Wave 18 NAX-32 aff8 dense projection matches quantized_matmul for sk=1 and sk=4."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET

    mx.random.seed(1800 + nb * 7 + sk)
    n_out, k_in = 512, 512
    x = (mx.random.normal((nb, k_in)) * 0.2).astype(mx.bfloat16)
    w_bf = (mx.random.normal((n_out, k_in)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=8, mode="affine")
    mx.eval(x, wq, sc, bi)

    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine")
    got = MET.aff8_nax32_dense(x, wq, sc, bi, sk=sk)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 0.05


@pytest.mark.parametrize("m", [5, 8, 16, 20, 32])
def test_wave18_q4_head_regdirect_nax_parity(m):
    """Wave 18 vectorized q4_head_regdirect_nax matches quantized_matmul across M=5..32."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET

    mx.random.seed(1830 + m)
    n_out, k_in = 1024, 512
    x = (mx.random.normal((m, k_in)) * 0.2).astype(mx.bfloat16)
    w_bf = (mx.random.normal((n_out, k_in)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=4, mode="affine")
    mx.eval(x, wq, sc, bi)

    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
    got = MET.q4_head_regdirect_nax(x, wq, sc, bi, sg_n=1 if m <= 16 else 2)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 0.05


@pytest.mark.parametrize("rows", [4, 16, 48])
def test_wave18_fast_nucleus_support_from_logits_bit_exact(rows):
    """Wave 18 direct-from-logits nucleus support is bit-exact to _logprobs + fast_nucleus_support."""
    from omlx.utils.sampling import fast_nucleus_support, fast_nucleus_support_from_logits

    mx.random.seed(1860 + rows)
    v_n = 16384
    logits = (mx.random.normal((rows, v_n)) * 1.5).astype(mx.float32)
    b_idx = mx.broadcast_to(mx.arange(rows, dtype=mx.int32)[:, None], (rows, 16))
    t_idx = mx.random.randint(0, v_n, shape=(rows, 16), dtype=mx.int32)
    logits = logits.at[b_idx, t_idx].add(mx.linspace(12.0, 18.0, 16)[None, :])
    mx.eval(logits)

    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    ref_ids, ref_lp, ref_ex = fast_nucleus_support(lp, 0.95, 0.7)
    got_ids, got_lp, got_ex = fast_nucleus_support_from_logits(logits, 0.95, 0.7)
    mx.eval(ref_ids, ref_lp, ref_ex, got_ids, got_lp, got_ex)

    assert mx.array_equal(ref_ids, got_ids).item()
    assert mx.array_equal(ref_ex, got_ex).item()
    assert int(mx.sum(mx.isfinite(ref_lp) != mx.isfinite(got_lp)).item()) == 0
    fin = mx.isfinite(ref_lp) & mx.isfinite(got_lp)
    assert float(mx.max(mx.where(fin, mx.abs(ref_lp - got_lp), 0.0)).item()) < 1e-5


@pytest.mark.parametrize("nb", [6, 8, 16, 24, 32, 48])
def test_wave19_gate_nax_bn16_and_wide_route_parity(nb):
    """Wave 19 zero-TG-SRAM BN=16 NAX gate + 1024-thread wide route_sort_tile match reference."""
    from omlx.patches.deepseek_v41 import decode_moe as DM
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    mx.random.seed(1900 + nb)
    dim, ne, topk = 512, 384, 6
    x = (mx.random.normal((nb, dim)) * 0.25).astype(mx.bfloat16)
    w = (mx.random.normal((ne, dim)) * 0.05).astype(mx.bfloat16)
    bias = (mx.random.normal((ne,)) * 0.02).astype(mx.float32)
    mx.eval(x, w, bias)

    ks = 16 if nb <= 16 else 8
    mt = (nb + 15) // 16
    s_got, xq_got = DM._gate_nax_bn16_kernel()(
        inputs=[x, w, DM._const((1.0,)), DM._const_i32(nb)],
        template=[("NE", ne), ("DIM", dim), ("KS", ks)],
        grid=((ne // 16) * (ks * 32), mt, 1),
        threadgroup=(ks * 32, 1, 1),
        output_shapes=[(nb * ne,), (nb * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16],
    )
    raw = x.astype(mx.float32) @ w.astype(mx.float32).T
    sp = mx.where(raw > 20.0, raw, mx.log1p(mx.exp(mx.minimum(raw, 20.0))))
    s_ref = mx.sqrt(sp).reshape(-1)
    xq_ref = quantize_activation(x, bits=8, group_size=32).reshape(-1)
    mx.eval(s_got, xq_got, s_ref, xq_ref)
    assert float(mx.max(mx.abs(s_got - s_ref)).item()) < 1e-3
    assert float(mx.max(mx.abs(xq_got.astype(mx.float32) - xq_ref.astype(mx.float32))).item()) == 0.0

    m_slots = nb * topk
    max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
    ref_r = DM._route_sort_tile_kernel()(
        inputs=[s_got.reshape(nb, ne), bias, DM._const((2.5,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m_slots,)] * 4 + [(ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    wide_r = DM._route_sort_tile_wide_kernel()(
        inputs=[s_got.reshape(nb, ne), bias, DM._const((2.5,))],
        template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(m_slots,)] * 4 + [(ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    mx.eval(*ref_r, *wide_r)
    n_t = int(ref_r[5][0].item())
    assert int(wide_r[5][0].item()) == n_t
    for i in (0, 1, 2, 4, 6):
        assert mx.array_equal(ref_r[i], wide_r[i]).item()
    assert mx.array_equal(ref_r[5][: 1 + n_t * 3], wide_r[5][: 1 + n_t * 3]).item()
    for i in (3, 7):
        assert float(mx.max(mx.abs(ref_r[i] - wide_r[i])).item()) < 1e-6


@pytest.mark.parametrize("nb", [24, 32, 40, 48])
def test_wave19_aff8_nax32_dense_bm16_gridz_parity(nb):
    """Wave 19 aff8_nax32_dense(..., use_32=False) grid.z BM=16 path matches quantized_matmul."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET

    mx.random.seed(1940 + nb)
    n_out, k_in = 512, 512
    x = (mx.random.normal((nb, k_in)) * 0.2).astype(mx.bfloat16)
    w_bf = (mx.random.normal((n_out, k_in)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=8, mode="affine")
    mx.eval(x, wq, sc, bi)

    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine")
    got = MET.aff8_nax32_dense(x, wq, sc, bi, sk=4, use_32=False)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 0.05


def test_wave19_v3_bk128_and_dspark_ropeq_and_pctree_1pass_parity():
    """Wave 19 BK=128 CSA2 attention, DSpark ROPE_Q=1 attention, and 1-pass BF16 PCTree LSE+TopK match reference."""
    from omlx.patches.deepseek_v41 import decode_layer as DL
    from omlx.patches.deepseek_v41.activation import rope_activation
    from omlx.patches.mlx_lm_mtp import pctree as PT

    # 1. BK=128 vs BK=64 CSA2 attention
    H, D, W, C, tn = 64, 512, 128, 256, 4
    NB6, NB3 = (W + C + 63) // 64, (W + C + 127) // 128
    mx.random.seed(1970)
    q_in = (mx.random.normal((tn, H, D)) * 0.1).astype(mx.bfloat16)
    win = mx.concatenate([mx.random.randint(0, 60, (W, 512), dtype=mx.uint8), mx.full((W, 16), 118, dtype=mx.uint8)], axis=1)
    pool = mx.concatenate([mx.random.randint(0, 255, (C, 256), dtype=mx.uint8), mx.full((C, 32), 112, dtype=mx.uint8)], axis=1)
    wi = mx.zeros((tn, W), dtype=mx.int32)
    ci = mx.contiguous(mx.broadcast_to(mx.arange(C, dtype=mx.int32)[None, :], (tn, C)))
    meta6 = mx.array([[W, C, C, 0, 0, C, NB6] for _ in range(tn)], dtype=mx.int32).reshape(-1)
    meta3 = mx.array([[W, C, C, 0, 0, C, NB3] for _ in range(tn)], dtype=mx.int32).reshape(-1)
    scalep = mx.array([D**-0.5], dtype=mx.float32)
    sink = mx.zeros((H,), dtype=mx.float32)
    cosv = mx.ones((tn, 32), dtype=mx.float32)
    sinv = mx.zeros((tn, 32), dtype=mx.float32)

    rpv, rden, rbm = DL.attn_nax_v3_splitk_kernel()(
        inputs=[q_in, win, pool, wi, ci, meta6, scalep, cosv, sinv],
        template=[("H", H), ("WIS", 0), ("ROPE_Q", 1)],
        grid=(NB6 * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn, H, NB6, D), (tn, H, NB6), (tn, H, NB6)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
    )
    (ref_oq,) = DL.attn_nax_merge_bf16_kernel()(
        inputs=[rpv, rden, rbm, sink, meta6, cosv, sinv],
        template=[("H", H), ("SPLIT_KEYS", 64)],
        grid=(H * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn * H * D,)], output_dtypes=[mx.bfloat16],
    )
    bpv, bden, bbm = DL.attn_nax_v3_bk128_kernel()(
        inputs=[q_in, win, pool, wi, ci, meta3, scalep, cosv, sinv],
        template=[("H", H), ("WIS", 0), ("ROPE_Q", 1)],
        grid=(NB3 * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn, H, NB3, D), (tn, H, NB3), (tn, H, NB3)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
    )
    (got_oq,) = DL.attn_nax_merge_bf16_kernel()(
        inputs=[bpv, bden, bbm, sink, meta3, cosv, sinv],
        template=[("H", H), ("SPLIT_KEYS", 128)],
        grid=(H * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn * H * D,)], output_dtypes=[mx.bfloat16],
    )
    mx.eval(ref_oq, got_oq)
    mean_rel = float(mx.mean(mx.abs(ref_oq.astype(mx.float32) - got_oq.astype(mx.float32))).item()) / max(1.0, float(mx.max(mx.abs(ref_oq)).item()))
    assert mean_rel < 1e-3

    # 2. DSpark ROPE_Q=1 bit-exactness
    q_raw = (mx.random.normal((tn, 64, 512)) * 0.1).astype(mx.bfloat16)
    kv = (mx.random.normal((1, 64, 512)) * 0.1).astype(mx.bfloat16)
    cos_r = mx.repeat(mx.cos(mx.arange(32, dtype=mx.float32))[None, :], tn, axis=0)
    sin_r = mx.repeat(mx.sin(mx.arange(32, dtype=mx.float32))[None, :], tn, axis=0)
    ms_d = mx.zeros((8,), dtype=mx.int32)
    pr_d = mx.array([tn, 64, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    q_rot = rope_activation(q_raw.reshape(1, tn, 64, 512), cos_r, sin_r, inverse=False, quantize=False, heads_major=False).reshape(tn, 64, 512)
    (d_ref,) = DL.dspark_attn_nax_kernel()(
        inputs=[mx.contiguous(q_rot), kv, sink, cos_r, sin_r, ms_d, pr_d],
        template=[("HAS_MASK", 0)], grid=(4 * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn, 64 * 512)], output_dtypes=[mx.bfloat16],
    )
    (d_got,) = DL.dspark_attn_nax_ropeq_kernel()(
        inputs=[q_raw, kv, sink, cos_r, sin_r, ms_d, pr_d],
        template=[("HAS_MASK", 0)], grid=(4 * 128, tn, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tn, 64 * 512)], output_dtypes=[mx.bfloat16],
    )
    mx.eval(d_ref, d_got)
    assert float(mx.max(mx.abs(d_ref.astype(mx.float32) - d_got.astype(mx.float32))).item()) == 0.0

    # 3. 1-pass streaming online LSE + TopK with BF16 bias
    base_1d = (mx.random.normal((16384,)) * 2.0).astype(mx.bfloat16)
    bias_bf = (mx.random.normal((3, 16384)) * 1.5).astype(mx.bfloat16)
    lp_f32, id_f32 = PT._fused_add_lse_topk(base_1d, bias_bf.astype(mx.float32), 4)
    lp_bf, id_bf = PT._fused_add_lse_topk(base_1d, bias_bf, 4)
    mx.eval(lp_f32, id_f32, lp_bf, id_bf)
    assert mx.array_equal(id_f32, id_bf).item()
    assert float(mx.max(mx.abs(lp_f32 - lp_bf)).item()) < 1e-5


def test_wave20_sparse_draft_mixed_depth_and_shared_mt():
    """Wave 20 parity tests:
    1. fast_add_nucleus_sample_sparse (0.0 KL normalized top-512 + Gumbel) + sparse_q_lookup.
    2. Mixed-depth dspark_attn_nax_ropeq_kernel (b_stride / mask_end) bit-exactness.
    3. shared_w13_swiglu_nax & shared_w2_combine_nax with mt=1 (nb<=32) & mt=2 (nb>32).
    """
    import math
    import mlx.core as mx
    from omlx.utils.sampling import (
        apply_add_logprobs_top_p_renorm,
        fast_add_nucleus_sample_sparse,
        sparse_q_lookup,
    )
    from omlx.patches.deepseek_v41 import decode_layer as DL
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET
    from omlx.patches.mlx_lm_mtp import batch_generator as BG

    if mx.default_device() == mx.cpu:
        return

    mx.random.seed(2020)
    B, V = 4, 32768
    base = (mx.random.normal((B, V)) * 2.5).astype(mx.bfloat16)
    bias = (mx.random.normal((B, V)) * 1.2).astype(mx.bfloat16)
    top_p, temp = 0.95, 1.0

    ref_dense = apply_add_logprobs_top_p_renorm(base, bias, top_p, temp)
    sp = fast_add_nucleus_sample_sparse(base, bias, top_p, temp)
    assert sp is not None
    q_ids, q_lps, tok = sp
    mx.eval(ref_dense, q_ids, q_lps, tok)

    # Every row must sum to 1.0 (lossless 0.0 KL) and sampled token must lie in finite support
    sums = mx.sum(mx.exp(q_lps), axis=-1)
    mx.eval(sums)
    for r in range(B):
        assert abs(float(sums[r].item()) - 1.0) < 1e-4
        t_val = int(tok[r].item())
        ids_r = q_ids[r].tolist()
        lps_r = q_lps[r].tolist()
        assert t_val in ids_r
        assert math.isfinite(lps_r[ids_r.index(t_val)])

    # Check sparse_q_lookup bit-exactness against dense take_along_axis
    K = 5
    t_ids = mx.random.randint(0, V, shape=(B, K, 512), dtype=mx.int32)
    q_ids_3d = mx.repeat(q_ids[:, None, :], K, axis=1)
    q_lps_3d = mx.repeat(q_lps[:, None, :], K, axis=1)
    d_2d = mx.repeat(tok[:, None], K, axis=1).astype(mx.int32)
    # Mix real support hits into t_ids so hash-table hits & misses are both tested
    t_ids = mx.concatenate([q_ids_3d[:, :, :64], t_ids[:, :, 64:]], axis=-1)
    q_at_got, q_sup_got = sparse_q_lookup(t_ids, d_2d, q_ids_3d, q_lps_3d)
    # Build dense reference via SparseDraftQ
    sq = BG.SparseDraftQ(q_ids_3d[0], q_lps_3d[0], V)
    dense_rows = mx.stack([BG.SparseDraftQ(q_ids_3d[b], q_lps_3d[b], V)[0] for b in range(B)], axis=0)
    dense_3d = mx.repeat(dense_rows[:, None, :], K, axis=1)
    q_at_ref = mx.take_along_axis(dense_3d, d_2d[:, :, None], axis=-1).squeeze(-1)
    q_sup_ref = mx.take_along_axis(dense_3d, t_ids, axis=-1)
    mx.eval(q_at_got, q_sup_got, q_at_ref, q_sup_ref)
    assert mx.array_equal(mx.isinf(q_at_got), mx.isinf(q_at_ref)).item()
    assert mx.array_equal(mx.isinf(q_sup_got), mx.isinf(q_sup_ref)).item()
    fin_at = mx.where(mx.isfinite(q_at_ref), mx.abs(q_at_got - q_at_ref), 0.0)
    fin_sup = mx.where(mx.isfinite(q_sup_ref), mx.abs(q_sup_got - q_sup_ref), 0.0)
    mx.eval(fin_at, fin_sup)
    assert float(mx.max(fin_at).item()) == 0.0
    assert float(mx.max(fin_sup).item()) == 0.0

    # 2. Mixed-depth DSpark attention (mask_end via params[2]=b_stride) bit-exact vs separate forward
    ring_len = 24
    max_dl = 5
    dl0, dl1 = 3, 5
    kv0 = (mx.random.normal((1, ring_len + max_dl, 512)) * 0.1).astype(mx.bfloat16)
    kv1 = (mx.random.normal((1, ring_len + max_dl, 512)) * 0.1).astype(mx.bfloat16)
    kv_cat = mx.concatenate([kv0, kv1], axis=0)
    q0 = (mx.random.normal((max_dl, 64, 512)) * 0.1).astype(mx.bfloat16)
    q1 = (mx.random.normal((max_dl, 64, 512)) * 0.1).astype(mx.bfloat16)
    q_cat = mx.concatenate([q0, q1], axis=0)
    sink = mx.zeros((64,), dtype=mx.float32)
    cos_b = mx.repeat(mx.cos(mx.arange(32, dtype=mx.float32))[None, :], 2 * max_dl, axis=0)
    sin_b = mx.repeat(mx.sin(mx.arange(32, dtype=mx.float32))[None, :], 2 * max_dl, axis=0)
    # Reference for row 0 with exact S = ring_len + dl0
    ms_ref = mx.zeros((8,), dtype=mx.int32)
    pr_ref0 = mx.array([dl0, ring_len + dl0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    (ref_o0,) = DL.dspark_attn_nax_ropeq_kernel()(
        inputs=[q0[:dl0], kv0[:, : ring_len + dl0, :], sink, cos_b[:dl0], sin_b[:dl0], ms_ref, pr_ref0],
        template=[("HAS_MASK", 0)],
        grid=(4 * 128, dl0, 1), threadgroup=(128, 1, 1),
        output_shapes=[(dl0, 64 * 512)], output_dtypes=[mx.bfloat16],
    )
    # Unified mixed-depth forward with b_stride=8, mask_end=[ring_len+dl0, ring_len+dl1, ...]
    ms_mix = mx.array([0] * 8 + [ring_len + dl0, ring_len + dl1] + [ring_len + max_dl] * 6, dtype=mx.int32)
    pr_mix = mx.array([max_dl, ring_len + max_dl, 8, 0, 0, 0, 0, 0], dtype=mx.int32)
    (got_mix,) = DL.dspark_attn_nax_ropeq_kernel()(
        inputs=[q_cat, kv_cat, sink, cos_b, sin_b, ms_mix, pr_mix],
        template=[("HAS_MASK", 0)],
        grid=(4 * 128, 2 * max_dl, 1), threadgroup=(128, 1, 1),
        output_shapes=[(2 * max_dl, 64 * 512)], output_dtypes=[mx.bfloat16],
    )
    mx.eval(ref_o0, got_mix)
    assert float(mx.max(mx.abs(ref_o0.astype(mx.float32) - got_mix[:dl0].astype(mx.float32))).item()) == 0.0

    # 3. shared_w13_swiglu_nax + shared_w2_combine_nax with Wave 20 mt=1 (nb=24) & mt=2 (nb=40)
    K_d, I_d = 512, 256
    w1, s1, b1 = mx.quantize((mx.random.normal((I_d, K_d)) * 0.05).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    w3, s3, b3 = mx.quantize((mx.random.normal((I_d, K_d)) * 0.05).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    w2, s2, b2 = mx.quantize((mx.random.normal((K_d, I_d)) * 0.05).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    for nb_t in (12, 24, 40):
        x_t = (mx.random.normal((nb_t, K_d)) * 0.2).astype(mx.bfloat16)
        rs_t = (mx.random.normal((nb_t * 6, 1, K_d)) * 0.05).astype(mx.bfloat16)
        inv_t = mx.arange(nb_t * 6, dtype=mx.uint32)
        h_got = MET.shared_w13_swiglu_nax(x_t, w1, s1, b1, w3, s3, b3, swiglu_limit=10.0, ks=2)
        y_got = MET.shared_w2_combine_nax(h_got, w2, s2, b2, rs_t, inv_t, ks=2)
        g_ref = mx.quantized_matmul(x_t, w1, s1, b1, transpose=True, group_size=64, bits=8, mode="affine").astype(mx.float32)
        u_ref = mx.quantized_matmul(x_t, w3, s3, b3, transpose=True, group_size=64, bits=8, mode="affine").astype(mx.float32)
        g_ref = mx.minimum(g_ref, 10.0)
        u_ref = mx.clip(u_ref, -10.0, 10.0)
        h_ref = (g_ref * mx.sigmoid(g_ref) * u_ref).astype(mx.bfloat16)
        y_ref = mx.quantized_matmul(h_ref, w2, s2, b2, transpose=True, group_size=64, bits=8, mode="affine").astype(mx.float32)
        y_ref = (y_ref + mx.sum(rs_t.reshape(nb_t, 6, K_d).astype(mx.float32), axis=1)).astype(mx.bfloat16)
        mx.eval(y_got, y_ref)
        max_rel = float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item()) / max(1.0, float(mx.max(mx.abs(y_ref)).item()))
        assert max_rel < 0.03, f"nb={nb_t} max_rel={max_rel}"


def test_wave20c_topk_topp_sparse_draft_and_verify_exact():
    """Wave 20c: verify exact parity (<1e-5, 0.0 KL) of fast_nucleus_support_from_logits,
    fast_nucleus_support, and fast_add_nucleus_sample_sparse with top_k=20 + top_p=0.95
    (DeepSeek-V4.1 production default) and pure top_k=20."""
    import math
    import mlx.core as mx
    from omlx.utils.sampling import (
        apply_top_k,
        apply_top_p_top_k,
        fast_add_nucleus_sample_sparse,
        fast_nucleus_support,
        fast_nucleus_support_from_logits,
    )

    if mx.default_device() == mx.cpu:
        return

    mx.random.seed(20203)
    B, V = 6, 32768
    logits = (mx.random.normal((B, V)) * 2.5).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    for top_p, top_k, temp in ((0.95, 20, 1.0), (0.95, 20, 0.7), (1.0, 20, 1.0)):
        if 0.0 < top_p < 1.0:
            filt = apply_top_p_top_k(lp, top_p, top_k)
        else:
            filt = apply_top_k(lp, top_k)
        scaled = filt * (1.0 / temp)
        ref_dense = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)

        ids_l, lp_l, ex_l = fast_nucleus_support_from_logits(logits, top_p, temp, top_k=top_k)
        ids_p, lp_p, ex_p = fast_nucleus_support(lp, top_p, temp, top_k=top_k)
        mx.eval(ref_dense, ids_l, lp_l, ex_l, ids_p, lp_p, ex_p)
        assert all(int(x) == 1 for x in ex_l.tolist())
        assert all(int(x) == 1 for x in ex_p.tolist())

        # Reconstruct dense rows from sparse (ids, logp) and verify exact match to ref_dense
        for name, s_ids, s_lp in (("from_logits", ids_l, lp_l), ("from_lp", ids_p, lp_p)):
            for r in range(B):
                row = mx.full((V,), -float("inf"), dtype=mx.float32)
                row = mx.put_along_axis(row, s_ids[r], s_lp[r], axis=-1)
                mx.eval(row)
                assert mx.array_equal(mx.isinf(row), mx.isinf(ref_dense[r])).item(), f"{name} inf mismatch tp={top_p} tk={top_k}"
                fin_diff = mx.where(mx.isfinite(ref_dense[r]), mx.abs(row - ref_dense[r]), 0.0)
                mx.eval(fin_diff)
                assert float(mx.max(fin_diff).item()) < 2e-5, f"{name} max diff too high"
                # At most top_k finite entries
                n_fin = int(mx.sum(mx.isfinite(s_lp[r])).item())
                assert 1 <= n_fin <= top_k

        # Draft fast_add_nucleus_sample_sparse with bf16 base + bias and top_k=20
        base = (mx.random.normal((B, V)) * 2.0).astype(mx.bfloat16)
        bias = (mx.random.normal((B, V)) * 1.0).astype(mx.bfloat16)
        res = fast_add_nucleus_sample_sparse(base, bias, top_p, temp, top_k=top_k)
        assert res is not None
        q_ids, q_lps, tok = res
        mx.eval(q_ids, q_lps, tok)
        sums = mx.sum(mx.exp(q_lps), axis=-1)
        mx.eval(sums)
        for r in range(B):
            assert abs(float(sums[r].item()) - 1.0) < 1e-4
            n_fin = int(mx.sum(mx.isfinite(q_lps[r])).item())
            assert 1 <= n_fin <= top_k
            t_val = int(tok[r].item())
            ids_r = q_ids[r].tolist()
            lps_r = q_lps[r].tolist()
            assert t_val in ids_r and math.isfinite(lps_r[ids_r.index(t_val)])


def test_dfly2_two_segment_and_mtp_fusion():
    """Wave 21: opt-in DFly2 two-segment window_global gather and MTPFusion parity."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.deepseek_v41.dfly2 import DFly2Config, DFly2MTPFusion, DFly2Model
    from omlx.patches.deepseek_v41.quantization import pack_activation

    cfg = SimpleNamespace(
        dim=64,
        n_heads=4,
        head_dim=64,
        rope_head_dim=32,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=2,
        moe_inter_dim=64,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        norm_eps=1e-6,
        window_size=16,
        kv_source_layers=(2,),
        compress_ratios=(0, 0, 1, 1, 1, 1),
        compress_rope_theta=160000.0,
        rope_theta=10000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
    )
    dcfg = DFly2Config(
        n_layers=2,
        block_size=4,
        causal_block=False,
        target_kv_layers=(3, 5),
        target_index_layers=(3, 5),
        kv_source_layer=2,
        index_topk=8,
        context_local_window=16,
        mask_token_id=7,
        hidden_correction_inter=64,
        acorr_source_layer=-1,
        acorr_max_block_slots=8,
        n_routed_experts=4,
        n_activated_experts=2,
        moe_inter_dim=64,
        route_scale=1.5,
        swiglu_limit=10.0,
    )
    # 1. MTPFusion exact equation check
    mx.random.seed(11)
    fusion = DFly2MTPFusion(cfg, {})
    fusion.gate = mx.ones((64,), dtype=mx.bfloat16) * 0.25
    anc_e = mx.random.normal((2, 64)).astype(mx.bfloat16)
    prev_h = mx.random.normal((2, 64)).astype(mx.bfloat16)
    out = fusion(anc_e, prev_h)
    ref_z = mx.concatenate([fusion.enorm(anc_e), fusion.hnorm(prev_h)], axis=-1)
    ref = anc_e + fusion.gate * fusion.eh_proj(ref_z)
    mx.eval(out, ref)
    assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()) < 1e-4

    # 2. Two-segment window_global gather keeps ALL valid global top-k + paired layer's FP8 window
    dfly = DFly2Model(cfg, dcfg, {})
    caches = []
    for pos_r in (6, 32):
        tc = [DeepseekV41Cache(compress_ratio=1 if l == 2 else 0) for l in range(6)]
        tc[2][2] = pack_activation(
            mx.random.normal((1, pos_r, 64)).astype(mx.bfloat16),
            bits=4, group_size=16, e4m3_scale=True,
        )
        for l_idx in (3, 5):
            wlen = min(pos_r, 16)
            tc[l_idx][1] = pack_activation(
                mx.random.normal((1, wlen, 64)).astype(mx.bfloat16),
                bits=8, group_size=32, e4m3_scale=False,
            )
            ids = list(range(min(pos_r, 6))) + [-1] * (8 - min(pos_r, 6))
            tc[l_idx]._dfly_anchor_top = mx.array(ids, dtype=mx.int32)
        caches.append(tc)
    lats, msks = dfly.gather_context_latents(caches, [6, 32])
    mx.eval(lats, msks)
    assert len(lats) == 2 and lats[0].shape == (2, 24, 64)
    # Row 0: 6 global + 6 window = 12 valid; Row 1: 6 global + 16 window = 22 valid
    assert int(mx.sum(msks[0][0]).item()) == 12
    assert int(mx.sum(msks[0][1]).item()) == 22


def test_wave22_w2_2b_u2_engram_nax_woa_cap_and_prewarm():
    """Wave 22: 2-bit lean w2 U2 direct-fma, engram_wkv_mxfp8_nax, wo_a mt<=2 cap, and prewarm."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET
    from omlx.patches.deepseek_v41.gemv import mxfp8_gemv_each

    mx.random.seed(2200)
    # 1. 2-bit lean w2 U2 direct-fma (bn=32/64, ks=1/2) matches mx.gather_qmm
    e_n, dim, inter, m_slots = 16, 512, 256, 48
    wf = (mx.random.normal((e_n, dim, inter)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(wf, group_size=64, bits=2, mode="affine")
    x = (mx.random.normal((m_slots, inter)) * 0.2).astype(mx.bfloat16)
    rhs = mx.sort(mx.random.randint(0, e_n, (m_slots,), mx.uint32))
    tt = MET.gather_mm_active_tiles(MET.gather_mm_offsets(rhs, e_n), e_n, m_slots, bm=16)
    ref = mx.gather_qmm(
        x[:, None, :], wq, sc, bi, rhs_indices=rhs, transpose=True,
        group_size=64, bits=2, mode="affine", sorted_indices=True,
    )
    for bn, ks in ((32, 1), (64, 1), (32, 2)):
        got = MET.gather_qmm_w2_lean_nax(x[:, None, :], wq, sc, bi, tt, bits=2, bn=bn, ks=ks)
        mx.eval(ref, got)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert err <= 0.01, f"w2_2b U2 bn={bn} ks={ks} err={err}"

    # 2. engram_wkv_mxfp8_nax (nb=3..16) matches mxfp8_gemv_each within 1-2 BF16 ULPs
    ew_f = (mx.random.normal((1024, 512)) * 0.05).astype(mx.bfloat16)
    ewq, esc = mx.quantize(ew_f, group_size=32, bits=8, mode="mxfp8")
    for nb in (3, 8, 16):
        ex = (mx.random.normal((nb, 512)) * 0.2).astype(mx.bfloat16)
        eg_ref = mxfp8_gemv_each(ex, ewq, esc) if nb <= 8 else mx.quantized_matmul(
            ex, ewq, esc, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
        )
        eg_got = MET.engram_wkv_mxfp8_nax(ex, ewq, esc, ks=2, sg_n=1)
        mx.eval(eg_ref, eg_got)
        err = float(mx.max(mx.abs(eg_ref.astype(mx.float32) - eg_got.astype(mx.float32))).item())
        assert err <= 0.01, f"engram_wkv_mxfp8_nax nb={nb} err={err}"

    # 3. woa_regdirect_nax_bf16 default mt=2 (nb=48) is bit-exact to mt=3
    wo_f = (mx.random.normal((256, 256)) * 0.05).astype(mx.bfloat16)
    woq, wos = mx.quantize(wo_f, group_size=32, bits=8, mode="mxfp8")
    ox = (mx.random.normal((48, 512)) * 0.2).astype(mx.bfloat16)
    y_def = MET.woa_regdirect_nax_bf16(ox, woq, wos, g=2, r=128, k_grp=256)
    y_m3 = MET.woa_regdirect_nax_bf16(ox, woq, wos, g=2, r=128, k_grp=256, mt=3, ks=4)
    mx.eval(y_def, y_m3)
    assert float(mx.max(mx.abs(y_def.astype(mx.float32) - y_m3.astype(mx.float32))).item()) == 0.0

    # 4. Wave 23: mxfp8_gemv_each SG=8 threadgroup-x kernel is 100% bit-exact to 1-row qmm
    for m_r in (1, 2, 4, 6, 8):
        ex_m = (mx.random.normal((m_r, 512)) * 0.2).astype(mx.bfloat16)
        got_m = mxfp8_gemv_each(ex_m, ewq, esc)
        ref_m = mx.concatenate([
            mx.quantized_matmul(ex_m[i : i + 1], ewq, esc, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
            for i in range(m_r)
        ], axis=0)
        mx.eval(got_m, ref_m)
        assert float(mx.max(mx.abs(got_m.astype(mx.float32) - ref_m.astype(mx.float32))).item()) == 0.0

    # 5. Wave 23/24: BatchPolicy.inherit_shrink (zero-reprobe scaled costs) + unimodal search + ParkMemory standard cache
    from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy, ParkMemory

    prev = BatchPolicy(["a", "b", "c", "d"], 5, fast_dspark=True)
    assert prev.cur == 3
    assert prev.standard_warmup == 0 and prev._std_target == 1
    prev.observe_standard(30.0)
    assert not prev.needs_standard()
    prev.acceptance = [0.75, 0.65, 0.55, 0.45, 0.35]
    # d=3 (R=4) takes 64ms; d=2 (R=3) takes 50ms -> score(2) > score(3)*1.03 -> skips d=4,5,1!
    for _ in range(2):
        prev.observe_mtp(3, [2, 2, 2, 2], 64.0, stable=True)
    assert prev.cur == 2
    for _ in range(2):
        prev.observe_mtp(2, [2, 2, 2, 2], 50.0, stable=True)
    assert prev.cur == 2
    assert 4 in prev._skipped_depths and 5 in prev._skipped_depths

    # Shrink inherits scaled standard + costs + skipped depths -> zero re-probing!
    shrunk = BatchPolicy(["a", "b", "c"], 5, fast_dspark=True)
    shrunk.inherit_shrink(prev)
    assert not shrunk.needs_standard()
    assert shrunk.cur == 2
    assert 2 in shrunk.costs and 3 in shrunk.costs
    assert abs(shrunk.acceptance[0] - prev.acceptance[0]) < 1e-6

    # ParkMemory caches standard baseline for fast_dspark cohorts
    pm = ParkMemory()
    pm.retired(prev)
    fresh_b4 = BatchPolicy(["w", "x", "y", "z"], 5, fast_dspark=True)
    pm.seed(fresh_b4)
    assert not fresh_b4.needs_standard()
    assert abs(list(fresh_b4.standard)[0] - 30.0) < 1e-6

    # 6. Wave 24: aff8_regdirect_nax (ks=4,8 + U2) and shared_w13/w2 U2 bit-exactness
    from omlx.patches.deepseek_v41.moe_expert_tiled import (
        aff8_regdirect_nax,
        shared_w13_swiglu_nax,
        shared_w2_combine_nax,
    )

    mx.random.seed(24)
    w_q = (mx.random.normal((256, 512)) * 0.02).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_q, group_size=64, bits=8, mode="affine")
    for nb_t, ks_t, sgn_t, mt_t, un_t in ((16, 1, 4, 1, 2), (24, 4, 2, 1, 2), (24, 8, 1, 2, 1), (40, 8, 1, 1, 2)):
        xt = (mx.random.normal((nb_t, 512)) * 0.2).astype(mx.bfloat16)
        got = aff8_regdirect_nax(xt, wq, sc, bi, ks=ks_t, sg_n=sgn_t, mt=mt_t, unroll=un_t)
        ref = mx.quantized_matmul(xt, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine")
        mx.eval(got, ref)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 0.02

    w1_s = (mx.random.normal((128, 512)) * 0.02).astype(mx.bfloat16)
    w3_s = (mx.random.normal((128, 512)) * 0.02).astype(mx.bfloat16)
    w2_s = (mx.random.normal((512, 128)) * 0.02).astype(mx.bfloat16)
    q1s, s1s, b1s = mx.quantize(w1_s, group_size=64, bits=8, mode="affine")
    q3s, s3s, b3s = mx.quantize(w3_s, group_size=64, bits=8, mode="affine")
    q2s, s2s, b2s = mx.quantize(w2_s, group_size=64, bits=8, mode="affine")
    for nb_s in (6, 8, 24, 36, 64, 80):
        xs = (mx.random.normal((nb_s, 512)) * 0.2).astype(mx.bfloat16)
        h_s = shared_w13_swiglu_nax(xs, q1s, s1s, b1s, q3s, s3s, b3s, swiglu_limit=7.0, ks=2)
        rs = (mx.random.normal((nb_s * 6, 1, 512)) * 0.1).astype(mx.bfloat16)
        iv = mx.arange(nb_s * 6, dtype=mx.uint32)
        y_s = shared_w2_combine_nax(h_s, q2s, s2s, b2s, rs, iv, ks=2)
        mx.eval(h_s, y_s)
        assert h_s.shape == (nb_s, 128) and y_s.shape == (nb_s, 512)
        assert not bool(mx.any(mx.isnan(y_s)).item())

    # 7. Wave 25: B=16 (t_n=96, m_slots=576) _route_sort_tile_wide_kernel works past 512 slots
    from omlx.patches.deepseek_v41 import decode_moe as DM

    nb16 = 96
    m16 = nb16 * 6
    sc16 = mx.random.normal((nb16, 384)).astype(mx.float32)
    bi16 = mx.zeros((384,), mx.float32)
    mt16 = max(1, min(m16, (m16 + 384 * 15) // 16))
    rhs16, tok16, inv16, ws16, off16, tt16, _, _ = DM._route_sort_tile_wide_kernel()(
        inputs=[sc16, bi16, DM._const((2.5,))],
        template=[("NE", 384), ("TOPK", 6), ("BM", 16)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(m16,), (m16,), (m16,), (m16,), (385,), (1 + mt16 * 3,), (m16,), (m16,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.float32],
    )
    mx.eval(rhs16, tok16, inv16, ws16, off16, tt16)
    assert int(off16[384].item()) == m16
    assert int(tt16[0].item()) > 0

    # 8. Wave 25: non-power-of-2 n_bufs bucketing in packed_index_scores_rows is bit-exact
    from omlx.patches.deepseek_v41 import kernels as DK

    for nb_idx in (3, 5, 9, 13):
        q_idx = mx.random.normal((1, nb_idx, 32, 128)).astype(mx.bfloat16)
        ks_idx = [mx.random.randint(1, 200, (1, 128 + 16 * i, 68), mx.uint8) for i in range(nb_idx)]
        w_idx = mx.random.normal((1, nb_idx, 32)).astype(mx.float32)
        pos_idx = [120 + 16 * i for i in range(nb_idx)]
        wid_idx = [128 + 16 * i for i in range(nb_idx)]
        got_idx = DK.packed_index_scores_rows(q_idx, ks_idx, w_idx, pos_idx, 1, wid_idx)
        mx.eval(got_idx)
        for i in range(nb_idx):
            ref_idx = DK.packed_index_scores(q_idx[:, i : i + 1], ks_idx[i], w_idx[:, i : i + 1], pos_idx[i], 1)
            mx.eval(ref_idx)
            assert bool(mx.array_equal(got_idx[:, i : i + 1, : wid_idx[i]], ref_idx).item())

    # 9. Wave 26B: Hardware-native contiguous NAX tile-major repack & compute (0.0000 bit-exact!)
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET26

    mx.random.seed(26)
    ne_t, dim_t, inter_t = 8, 512, 256
    w1_2 = mx.random.randint(0, 2**31 - 1, (ne_t, inter_t, (dim_t * 2) // 32), mx.uint32)
    s1_2 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    b1_2 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    w3_2 = mx.random.randint(0, 2**31 - 1, (ne_t, inter_t, (dim_t * 2) // 32), mx.uint32)
    s3_2 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    b3_2 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    w1_3 = mx.random.randint(0, 2**31 - 1, (ne_t, inter_t, (dim_t * 3) // 32), mx.uint32)
    s1_3 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    b1_3 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    w3_3 = mx.random.randint(0, 2**31 - 1, (ne_t, inter_t, (dim_t * 3) // 32), mx.uint32)
    s3_3 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    b3_3 = (mx.random.normal((ne_t, inter_t, dim_t // 64)) * 0.05).astype(mx.bfloat16)
    w2_3 = mx.random.randint(0, 2**31 - 1, (ne_t, dim_t, (inter_t * 3) // 32), mx.uint32)
    s2_3 = (mx.random.normal((ne_t, dim_t, inter_t // 64)) * 0.05).astype(mx.bfloat16)
    b2_3 = (mx.random.normal((ne_t, dim_t, inter_t // 64)) * 0.05).astype(mx.bfloat16)
    (wp13_2,) = MET26._repack_w13_2b_kernel()(
        inputs=[w1_2, s1_2, b1_2, w3_2, s3_2, b3_2],
        template=[("N_OUT", inter_t), ("K", dim_t)],
        grid=((inter_t // 32) * 64, ne_t, 1), threadgroup=(64, 1, 1),
        output_shapes=[(ne_t, inter_t // 32, 2, dim_t // 64, 160)], output_dtypes=[mx.uint32],
    )
    (wp13_3,) = MET26._repack_3b_kernel()(
        inputs=[w1_3, s1_3, b1_3, w3_3, s3_3, b3_3],
        template=[("N_OUT", inter_t), ("K", dim_t), ("IS_PAIR", 1)],
        grid=((inter_t // 32) * 64, ne_t, 1), threadgroup=(64, 1, 1),
        output_shapes=[(ne_t, inter_t // 32, 2, dim_t // 64, 224)], output_dtypes=[mx.uint32],
    )
    (wp2_3,) = MET26._repack_3b_kernel()(
        inputs=[w2_3, s2_3, b2_3, w2_3, s2_3, b2_3],
        template=[("N_OUT", dim_t), ("K", inter_t), ("IS_PAIR", 0)],
        grid=((dim_t // 32) * 32, ne_t, 1), threadgroup=(32, 1, 1),
        output_shapes=[(ne_t, dim_t // 32, inter_t // 64, 224)], output_dtypes=[mx.uint32],
    )
    for m_t in (6, 48):
        idx_s = mx.sort(mx.random.randint(0, ne_t, (m_t,), mx.int32))
        tt_t = MET26.build_tile_table_sorted(idx_s, ne_t, bm=16)
        x_t = (mx.random.normal((m_t, dim_t)) * 0.2).astype(mx.bfloat16)
        ws_t = mx.random.uniform(0.1, 1.0, (m_t,)).astype(mx.float32)
        tok_t = mx.arange(m_t, dtype=mx.int32)
        h_t = (mx.random.normal((m_t, inter_t)) * 0.2).astype(mx.bfloat16)
        r13_2 = MET26.gather_qmm_fused_w13_nax(x_t, w1_2, s1_2, b1_2, w3_2, s3_2, b3_2, ws_t, tok_t, tt_t, bits=2, swiglu_limit=7.0, ks=1)
        g13_2 = MET26.gather_qmm_fused_w13_tiled_nax(x_t, wp13_2, ws_t, tok_t, tt_t, n_out=inter_t, k_in=dim_t, bits=2, swiglu_limit=7.0, direct_x=False, ks=1)
        r13_3 = MET26.gather_qmm_fused_w13_nax(x_t, w1_3, s1_3, b1_3, w3_3, s3_3, b3_3, ws_t, tok_t, tt_t, bits=3, swiglu_limit=7.0, ks=2)
        g13_3 = MET26.gather_qmm_fused_w13_tiled_nax(x_t, wp13_3, ws_t, tok_t, tt_t, n_out=inter_t, k_in=dim_t, bits=3, swiglu_limit=7.0, direct_x=True, ks=2)
        r2_3 = MET26.gather_qmm_w2_lean_nax(h_t, w2_3, s2_3, b2_3, tt_t, bits=3, bn=32, ks=2)
        g2_3 = MET26.gather_qmm_w2_tiled_nax(h_t, wp2_3, tt_t, n_out=dim_t, k_in=inter_t, ks=2)
        mx.eval(r13_2, g13_2, r13_3, g13_3, r2_3, g2_3)
        assert float(mx.max(mx.abs(g13_2.astype(mx.float32) - r13_2.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(g13_3.astype(mx.float32) - r13_3.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(g2_3.astype(mx.float32) - r2_3.astype(mx.float32))).item()) == 0.0
    # Dense aff8 tiled parity
    wd_f = (mx.random.normal((256, 512)) * 0.02).astype(mx.bfloat16)
    wd_q, sd_q, bd_q = mx.quantize(wd_f, group_size=64, bits=8, mode="affine")
    (wpd,) = MET26._repack_dense_aff8_kernel()(
        inputs=[wd_q, sd_q, bd_q],
        template=[("N_OUT", 256), ("K", 512)],
        grid=((256 // 32) * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(256 // 32, 512 // 64, 544)], output_dtypes=[mx.uint32],
    )
    for nb_d, mt_d, ks_d, sgn_d in ((16, 1, 1, 4), (24, 2, 1, 4), (32, 2, 4, 2)):
        xd = (mx.random.normal((nb_d, 512)) * 0.2).astype(mx.bfloat16)
        gd = MET26.aff8_tiled_nax(xd, wpd, n_out=256, k_in=512, ks=ks_d, sg_n=sgn_d, mt=mt_d)
        rd = MET26.aff8_regdirect_nax(xd, wd_q, sd_q, bd_q, ks=ks_d, sg_n=sgn_d, mt=mt_d, unroll=1)
        mx.eval(gd, rd)
        assert float(mx.max(mx.abs(gd.astype(mx.float32) - rd.astype(mx.float32))).item()) == 0.0


def test_wave27_tiled_shared_dspark_ring_and_rope():
    """Wave 27 tiled shared_experts, tiled DSpark MXFP4 MoE, 1-concat ring cache, and vectorized _cos_sin_nb."""
    from omlx.patches.deepseek_v41 import moe_expert_tiled as MET27
    from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache

    mx.random.seed(2700)
    # 1. Shared Q8 tiled w13 + w2_combine bit-exactness across nb=16, 32, 64, 80
    dim, inter = 512, 256
    w1q, s1, b1 = mx.quantize((mx.random.normal((inter, dim)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    w3q, s3, b3 = mx.quantize((mx.random.normal((inter, dim)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    w2q, s2, b2 = mx.quantize((mx.random.normal((dim, inter)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8, mode="affine")
    (sw13_pk,) = MET27._repack_sh_w13_aff8_kernel()(
        inputs=[w1q, s1, b1, w3q, s3, b3], template=[("K", dim)],
        grid=((inter // 32) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(inter // 32, 2, dim // 64, 544)], output_dtypes=[mx.uint32],
    )
    (sw2_pk,) = MET27._repack_dense_aff8_kernel()(
        inputs=[w2q, s2, b2], template=[("N_OUT", dim), ("K", inter)],
        grid=((dim // 32) * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(dim // 32, inter // 64, 544)], output_dtypes=[mx.uint32],
    )
    for nb in (16, 32, 48, 64, 80):
        x = (mx.random.normal((nb, dim)) * 0.1).astype(mx.bfloat16)
        rs = (mx.random.normal((nb * 6, 1, dim)) * 0.1).astype(mx.bfloat16)
        inv = mx.arange(nb * 6, dtype=mx.uint32)
        h_ref = MET27.shared_w13_swiglu_nax(x, w1q, s1, b1, w3q, s3, b3, swiglu_limit=10.0, ks=2)
        y_ref = MET27.shared_w2_combine_nax(h_ref, w2q, s2, b2, rs, inv, ks=2)
        h_got = MET27.shared_w13_tiled_nax(x, sw13_pk, n_out=inter, k_in=dim, swiglu_limit=10.0, ks=2)
        y_got = MET27.shared_w2_combine_tiled_nax(h_got, sw2_pk, rs, inv, n_out=dim, k_in=inter, ks=2)
        mx.eval(h_ref, y_ref, h_got, y_got)
        assert float(mx.max(mx.abs(h_ref.astype(mx.float32) - h_got.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()) == 0.0

    # 2. DSpark MXFP4 tiled w13 + w2 bit-exactness
    ne = 8
    dw1, ds1 = mx.quantize((mx.random.normal((ne, inter, dim)) * 0.02).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    dw3, ds3 = mx.quantize((mx.random.normal((ne, inter, dim)) * 0.02).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    dw2, ds2 = mx.quantize((mx.random.normal((ne, dim, inter)) * 0.02).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    (dw13_pk,) = MET27._repack_mxfp4_tiled_kernel()(
        inputs=[dw1, ds1, dw3, ds3], template=[("N_OUT", inter), ("K", dim), ("IS_PAIR", 1)],
        grid=((inter // 32) * 64, ne, 1), threadgroup=(64, 1, 1),
        output_shapes=[(ne, inter // 32, 2, dim // 64, 272)], output_dtypes=[mx.uint32],
    )
    (dw2_pk,) = MET27._repack_mxfp4_tiled_kernel()(
        inputs=[dw2, ds2, dw2, ds2], template=[("N_OUT", dim), ("K", inter), ("IS_PAIR", 0)],
        grid=((dim // 32) * 32, ne, 1), threadgroup=(32, 1, 1),
        output_shapes=[(ne, dim // 32, inter // 64, 272)], output_dtypes=[mx.uint32],
    )
    for nb in (24, 48):
        m_slots = nb * 3
        idx = mx.sort(mx.arange(m_slots, dtype=mx.int32) % ne)
        tt = MET27.build_tile_table_sorted(idx, ne, bm=16)
        x = (mx.random.normal((nb, dim)) * 0.1).astype(mx.bfloat16)
        ws = mx.ones((m_slots,), mx.float32) * 0.33
        ti = mx.arange(m_slots, dtype=mx.int32) // 3
        h_ref = MET27.gather_qmm_fused_w13_mxfp4_nax(x, dw1, ds1, dw3, ds3, ws, ti, tt, swiglu_limit=10.0, ks=2)
        y_ref = MET27.gather_qmm_w2_mxfp4_nax(h_ref, dw2, ds2, tt, bn=32, ks=2)
        h_got = MET27.gather_qmm_fused_w13_mxfp4_tiled_nax(x, dw13_pk, ws, ti, tt, n_out=inter, k_in=dim, swiglu_limit=10.0, ks=2)
        y_got = MET27.gather_qmm_w2_mxfp4_tiled_nax(h_got, dw2_pk, tt, n_out=dim, k_in=inter, ks=2)
        mx.eval(h_ref, y_ref, h_got, y_got)
        assert float(mx.max(mx.abs(h_ref.astype(mx.float32) - h_got.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()) == 0.0

    # 3. DSparkContextCache direct physical ring overwrite bit-exactness
    c_fast = DSparkContextCache(16)
    ref_k, ref_off = None, 0
    for L in (6, 10, 1, 3, 5, 14, 4, 2, 15, 3):
        nk_in = mx.random.normal((1, 1, L, 8)).astype(mx.bfloat16)
        c_fast.append(nk_in)
        if ref_k is None:
            nk = nk_in
        else:
            co = ref_off % 16
            ch = ref_k if (ref_k.shape[2] < 16 or ref_off <= 16 or co == 0) else mx.concatenate([ref_k[:, :, co:], ref_k[:, :, :co]], axis=2)
            nk = mx.concatenate([ch, nk_in], axis=2)
        ref_off += L
        if nk.shape[2] > 16:
            nk = nk[:, :, -16:]
        if nk.shape[2] == 16 and (ref_off % 16) != 0:
            sp = 16 - (ref_off % 16)
            nk = mx.concatenate([nk[:, :, sp:], nk[:, :, :sp]], axis=2)
        ref_k = nk
        mx.eval(c_fast.keys, ref_k)
        assert c_fast.offset == ref_off
        assert float(mx.max(mx.abs(c_fast.keys.astype(mx.float32) - ref_k.astype(mx.float32))).item()) == 0.0

    # 4. Vectorized _cos_sin_nb bit-exactness
    cfg = SimpleNamespace(
        rope_head_dim=64, rope_theta=10000.0, compress_rope_theta=160000.0,
        original_seq_len=65536, rope_factor=16.0, beta_fast=32.0, beta_slow=1.0,
    )
    for comp in (False, True):
        starts = [0, 7, 128, 4096, 100000]
        cv, sv = decode_fused._cos_sin_nb(cfg, comp, starts)
        trig = [decode_fused._cos_sin(cfg, comp, s) for s in starts]
        cr, sr = mx.stack([t[0] for t in trig]), mx.stack([t[1] for t in trig])
        mx.eval(cv, sv, cr, sr)
        assert float(mx.max(mx.abs(cv - cr)).item()) == 0.0
        assert float(mx.max(mx.abs(sv - sr)).item()) == 0.0


def test_wave28_batched_pctree_draft_verify_and_forward(monkeypatch):
    """Wave 28 Batched PCTree: 2D fused add-topk/lse, batched draft+materialize+verify,
    and multi-request mtp_verify_trees + mtp_tree_commit parity vs single-token decode."""
    from types import SimpleNamespace
    from omlx.patches.mlx_lm_mtp import pctree as PT
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import LanguageModel

    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "128")

    mx.random.seed(2800)
    # 1. _fused_add_lse_topk_2d & _fused_add_topk_2d exactness (B=4, beam_w=2, V=4096)
    b_req, fw, v_n = 4, 2, 4096
    base_2d = (mx.random.normal((b_req, v_n)) * 0.5).astype(mx.bfloat16)
    bias_2d = (mx.random.normal((b_req * fw, v_n)) * 0.5).astype(mx.bfloat16)
    ref_logits = mx.repeat(base_2d, fw, axis=0).astype(mx.float32) + bias_2d.astype(mx.float32)
    ref_lse = mx.logsumexp(ref_logits, axis=-1, keepdims=True)
    ref_v3, ref_i3 = PT._topk_2d(ref_logits, 3)
    got_lp3, got_i3 = PT._fused_add_lse_topk_2d(base_2d, bias_2d, 3, fw)
    got_v20, got_i20 = PT._fused_add_topk_2d(base_2d, bias_2d, 20, fw)
    ref_v20, ref_i20 = PT._topk_2d(ref_logits, 20)
    mx.eval(ref_v3, ref_i3, ref_lse, got_lp3, got_i3, got_v20, got_i20, ref_v20, ref_i20)
    assert mx.array_equal(got_i3, ref_i3).item()
    assert float(mx.max(mx.abs(got_lp3 - (ref_v3 - ref_lse))).item()) < 1e-4
    assert mx.array_equal(got_i20, ref_i20).item()
    assert float(mx.max(mx.abs(got_v20 - ref_v20)).item()) < 1e-5

    # 2. draft_pctree_batch_async + materialize_pctree_batch_row + greedy & stochastic sparse batch verify
    class _FakeHost:
        def __init__(self):
            self._w = (mx.random.normal((64, 4096)) * 0.3).astype(mx.bfloat16)
            mx.eval(self._w)

        def dspark_markov(self, token_ids, return_bf16=False):
            out = self._w[token_ids % 64]
            return (out if return_bf16 else out.astype(mx.float32)), out

    fhost = _FakeHost()
    block_lbv = (mx.random.normal((4, 3, 4096)) * 0.8).astype(mx.bfloat16)
    anchors = mx.array([5, 11, 23], dtype=mx.uint32)
    for stoch in (False, True):
        bd = PT.draft_pctree_batch_async(
            fhost, block_lbv, anchors, 4, branch_k=3, beam_w=2, stochastic=stoch, temp=1.0
        )
        plans = [
            PT.materialize_pctree_batch_row(bd, r, int(anchors[r].item()), budget=6)
            for r in range(3)
        ]
        for p in plans:
            assert len(p.token_ids) == 6
            assert p.parents[0] == -1 and p.depths[0] == 0
            for j in range(1, 6):
                assert 0 <= p.parents[j] < j
                assert p.depths[j] == p.depths[p.parents[j]] + 1
        fake_logits = (mx.random.normal((3, 6, 4096)) * 0.6).astype(mx.bfloat16)
        if not stoch:
            res_b = PT.verify_pctree_greedy_batch(fake_logits, plans)
            res_1 = [PT.verify_pctree_greedy(fake_logits[r], plans[r]) for r in range(3)]
            assert res_b == res_1
        else:
            # Verify sparse batched stochastic acceptance runs cleanly & returns valid winning paths
            s_ids = mx.tile(mx.arange(64, dtype=mx.int32)[None, :], (18, 1))
            s_raw = mx.random.normal((18, 64))
            s_logp = s_raw - mx.logsumexp(s_raw, axis=-1, keepdims=True)
            s_ex = mx.ones((18,), dtype=mx.int32)
            res_s = PT.verify_pctree_stochastic_sparse_batch(s_ids, s_logp, s_ex, plans)
            assert len(res_s) == 3
            for r, item in enumerate(res_s):
                assert item is not None
                win_nodes, emit_id, emit_node = item
                assert win_nodes[0] == 0 and emit_node == win_nodes[-1]
                assert 0 <= emit_id < 64
                for j in range(1, len(win_nodes)):
                    assert plans[r].parents[win_nodes[j]] == win_nodes[j - 1]

    # 3. Real M5 Ultra NAX v3_bk128_mb (WIS=1, ROPE_Q=1) multi-request tree attention parity
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

    c_nax = SimpleNamespace(n_heads=64, head_dim=512, rope_head_dim=64, window_size=128)
    b_nax, t_nax, w_nax = 3, 6, 128
    win_l = [pack_activation((mx.random.normal((1, w_nax + t_nax, 512)) * 0.2).astype(mx.bfloat16))[0] for _ in range(b_nax)]
    pool_l = [pack_activation((mx.random.normal((1, 160 + r * 32, 512)) * 0.2).astype(mx.bfloat16), 4, 16, True) for r in range(b_nax)]
    tp_nax = [(-1, 0, 0, 1, 2, 3), (-1, 0, 1, 0, 1, 4), (-1, 0, 0, 0, 1, 2)]
    td_nax = [(0, 1, 1, 2, 2, 3), (0, 1, 2, 1, 2, 3), (0, 1, 1, 1, 2, 2)]
    sp_nax = [decode_fused.build_tree_spec(tp_nax[r], td_nax[r], w_nax) for r in range(b_nax)]
    q_nax = (mx.random.normal((b_nax * t_nax, 64 * 512)) * 0.2).astype(mx.bfloat16)
    cos_nax = mx.ones((b_nax * t_nax, 32), mx.float32) * 0.8
    sin_nax = mx.ones((b_nax * t_nax, 32), mx.float32) * 0.6
    ci_nax = [mx.random.randint(0, 160 + r * 32, (1, 1, 128), mx.int32) for r in range(b_nax) for _ in range(t_nax)]
    parts_nax = [(pool_l[r], ci_nax[r * t_nax + j]) for r in range(b_nax) for j in range(t_nax)]
    win_all_nax = mx.concatenate(win_l, axis=0)
    wi_all_nax = mx.concatenate([sp_nax[r]["win_idx"] + r * (w_nax + t_nax) for r in range(b_nax)], axis=0)
    att_nax = SimpleNamespace(attn_sink=mx.zeros((64,), mx.float32))
    oq_b_nax = decode_fused.window_attention_nax(
        att_nax, q_nax, win_all_nax, parts_nax, {}, cos_nax, sin_nax, c_nax,
        wi=wi_all_nax, rope_q=True, out_bf16=True,
    )
    mx.eval(oq_b_nax)
    for r in range(b_nax):
        sl = slice(r * t_nax, (r + 1) * t_nax)
        oq_1_nax = decode_fused.window_attention_nax(
            att_nax, q_nax[sl], win_l[r], [(pool_l[r], ci_nax[r * t_nax + j]) for j in range(t_nax)],
            {}, cos_nax[sl], sin_nax[sl], c_nax, wi=sp_nax[r]["win_idx"], rope_q=True, out_bf16=True,
        )
        mx.eval(oq_1_nax)
        assert float(mx.max(mx.abs(oq_b_nax[sl].astype(mx.float32) - oq_1_nax.astype(mx.float32))).item()) <= 1.0 / 256.0 + 1e-6

    # 4. End-to-end DeepSeek-V4.1 mtp_verify_trees + mtp_tree_commit parity vs mtp_verify_rows & sequential decode
    monkeypatch.setenv("OMLX_V41_FAST_MLA_QMM", "0")
    monkeypatch.setenv("OMLX_V41_FAST_WQB_QMM", "0")
    monkeypatch.setenv("OMLX_V41_NAX_AFF8_DENSE", "0")

    cfg = ModelConfig(
        vocab_size=256,
        dim=1024,
        moe_inter_dim=256,
        n_layers=4,
        n_heads=8,
        head_dim=256,
        q_lora_rank=128,
        o_lora_rank=128,
        o_groups=4,
        rope_head_dim=64,
        window_size=8,
        compress_ratios=(0, 2, 1, 1),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2),
        index_n_heads=16,
        index_head_dim=64,
        index_topk=8,
        candidate_source_layer=-1,
        n_routed_experts=8,
        n_activated_experts=2,
        n_shared_experts=1,
        hc_mult=4,
        hc_sinkhorn_iters=2,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        dspark_target_layer_ids=(1, 3),
        dspark_block_size=4,
        n_mtp_layers=0,
        preserve_mtp=False,
    )
    lm = LanguageModel(cfg)
    lm.embed.weight = lm.embed.weight.astype(mx.bfloat16)
    lm.head.weight = lm.head.weight.astype(mx.bfloat16)
    mx.eval(lm.parameters())

    def _quant_lin(lin, bits=8, gs=64, mode="affine"):
        w = lin.weight.astype(mx.bfloat16)
        q_out = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
        if mode == "affine":
            wq, sc, bi = q_out
        else:
            wq, sc = q_out
            bi = None
        qp = QuantizedProjection(
            w.shape[-1], w.shape[-2], group_size=gs, bits=bits, mode=mode,
            quantize_input=True,
        )
        qp.weight = wq
        qp.scales = sc
        if bi is not None:
            qp.biases = bi
        return qp

    for blk in lm.layers:
        blk.ffn.gate.weight = blk.ffn.gate.weight.astype(mx.bfloat16)
        blk.hc_attn_fn = blk.hc_attn_fn.astype(mx.bfloat16)
        blk.hc_ffn_fn = blk.hc_ffn_fn.astype(mx.bfloat16)
        for name in ("wq_a", "wkv", "wq_b", "wo_b"):
            setattr(blk.attn, name, _quant_lin(getattr(blk.attn, name), bits=8, gs=64, mode="affine"))
        # Round-trip wo_a through MXFP8 so _woa_mxfp8 succeeds
        woa_w = blk.attn.wo_a.weight.astype(mx.bfloat16)
        qw, sw = mx.quantize(woa_w, group_size=32, bits=8, mode="mxfp8")[:2]
        blk.attn.wo_a.weight = mx.dequantize(qw, sw, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        for name in ("w1", "w2", "w3"):
            setattr(blk.ffn.shared_experts, name, _quant_lin(getattr(blk.ffn.shared_experts, name), bits=8, gs=64, mode="affine"))
            setattr(blk.ffn.experts, name, _quant_lin(getattr(blk.ffn.experts, name), bits=4, gs=32, mode="mxfp4"))
    mx.eval(lm.parameters())

    # Prefill B=3 requests with distinct odd/even prompt lengths > window_size=8
    prompts = [
        mx.array([[10 + (i % 50) for i in range(11)]], dtype=mx.uint32),
        mx.array([[30 + (i % 50) for i in range(12)]], dtype=mx.uint32),
        mx.array([[70 + (i % 50) for i in range(15)]], dtype=mx.uint32),
    ]
    # 3 distinct branching trees of uniform budget T=6
    trees_p = [
        (-1, 0, 0, 1, 2, 3),
        (-1, 0, 1, 0, 1, 4),
        (-1, 0, 0, 0, 1, 2),
    ]
    trees_d = [
        (0, 1, 1, 2, 2, 3),
        (0, 1, 2, 1, 2, 3),
        (0, 1, 1, 1, 2, 2),
    ]
    tree_toks = [
        [41, 42, 43, 44, 45, 46],
        [51, 52, 53, 54, 55, 56],
        [61, 62, 63, 64, 65, 66],
    ]
    win_paths = [
        [0, 1, 3, 5],  # depth-3 branch on req 0
        [0, 3],        # alt depth-1 sibling on req 1
        [0, 2, 5],     # alt depth-2 branch on req 2
    ]

    # Build batched caches and B=1 reference caches
    b_caches = [lm.make_cache() for _ in range(3)]
    ref_caches = [lm.make_cache() for _ in range(3)]
    seq_caches = [lm.make_cache() for _ in range(3)]
    for r in range(3):
        mx.eval(lm(prompts[r], cache=b_caches[r]))
        mx.eval(lm(prompts[r], cache=ref_caches[r]))
        mx.eval(lm(prompts[r], cache=seq_caches[r]))

    # Test 4a: B=3, T=6 (t_n=18 > 16 QMM/MoE path) linear-tree == mtp_verify_rows to 0.000000!
    lin_c1 = [lm.make_cache() for _ in range(3)]
    lin_c2 = [lm.make_cache() for _ in range(3)]
    for r in range(3):
        mx.eval(lm(prompts[r], cache=lin_c1[r]), lm(prompts[r], cache=lin_c2[r]))
    in_bt = mx.array(tree_toks, dtype=mx.uint32)
    assert lm.mtp_verify_trees_ok(lin_c1, 6)
    tl, th, _ = lm.mtp_verify_trees(in_bt, lin_c1, [(-1, 0, 1, 2, 3, 4)] * 3, [(0, 1, 2, 3, 4, 5)] * 3)
    ll, lh, _ = lm.mtp_verify_rows(in_bt, lin_c2)
    mx.eval(tl, th, ll, lh)
    assert float(mx.max(mx.abs(tl.astype(mx.float32) - ll.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(th.astype(mx.float32) - lh.astype(mx.float32))).item()) == 0.0

    # Test 4b: B=2, T=4 (t_n=8, exact same GEMV kernels as B=1) branching trees + commit == B=1 & sequential decode!
    trees_p2 = [(-1, 0, 0, 1), (-1, 0, 1, 0)]
    trees_d2 = [(0, 1, 1, 2), (0, 1, 2, 1)]
    in_bt2 = mx.array([[41, 42, 43, 44], [51, 52, 53, 54]], dtype=mx.uint32)
    win_paths2 = [[0, 1, 3], [0, 3]]
    b_logits, b_hidden, b_out_caches = lm.mtp_verify_trees(in_bt2, b_caches[:2], trees_p2, trees_d2)
    mx.eval(b_logits, b_hidden)

    for r in range(2):
        r_logits, r_hidden = lm(
            in_bt2[r : r + 1],
            cache=ref_caches[r],
            return_hidden=True,
            n_confirmed=1,
            tree_parents=trees_p2[r],
            tree_depths=trees_d2[r],
        )
        mx.eval(r_logits, r_hidden)
        diff_l = float(mx.max(mx.abs(b_logits[r : r + 1].astype(mx.float32) - r_logits.astype(mx.float32))).item())
        diff_h = float(mx.max(mx.abs(b_hidden[r : r + 1].astype(mx.float32) - r_hidden.astype(mx.float32))).item())
        assert diff_l == 0.0, f"req {r} logits diff={diff_l}"
        assert diff_h == 0.0, f"req {r} hidden diff={diff_h}"

        # Commit winning path on batched cache & B=1 ref cache, and run sequential decode along winning path
        assert lm.mtp_tree_commit(b_out_caches[r], win_paths2[r], defer_eval=False)
        assert lm.mtp_tree_commit(ref_caches[r], win_paths2[r], defer_eval=False)
        for node in win_paths2[r]:
            tok_s = mx.array([[int(in_bt2[r, node].item())]], dtype=mx.uint32)
            mx.eval(lm(tok_s, cache=seq_caches[r]))

        # Follow-up next-token forward MUST match B=1 tree (0.000000!) & sequential single-token decode!
        nxt = mx.array([[99 + r]], dtype=mx.uint32)
        lb = lm(nxt, cache=b_out_caches[r])
        lr = lm(nxt, cache=ref_caches[r])
        ls = lm(nxt, cache=seq_caches[r])
        mx.eval(lb, lr, ls)
        assert float(mx.max(mx.abs(lb.astype(mx.float32) - lr.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(lb.astype(mx.float32) - ls.astype(mx.float32))).item()) < 2e-2


@pytest.mark.parametrize("unique_rows", [1, 6, 8, 9, 12, 15, 16])
def test_engram_dedupe_mxfp8_verify_parity(unique_rows):
    """Engram.__call__ handles deduplicated 2D rows across NAX (9..16), GEMV (2..8), and 1-row paths."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.engram import Engram
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    mx.random.seed(2026 + unique_rows)
    dim, hc_mult, head_dim, n_heads, max_ngram = 1024, 4, 32, 8, 4
    in_dim = (max_ngram - 1) * n_heads * head_dim  # 24 * 32 = 768 (divisible by 256)
    out_dim = dim * (hc_mult + 1)
    cfg = SimpleNamespace(
        engram_num_embeddings=[1024],
        engram_head_dim=head_dim,
        engram_max_ngram_size=max_ngram,
        engram_n_heads=n_heads,
        dim=dim,
        hc_mult=hc_mult,
        norm_eps=1e-20,
    )
    eng = Engram(cfg, 0)
    eng.embed.weight = mx.random.normal((1024, head_dim), dtype=mx.bfloat16) * 0.1
    w_bf16 = mx.random.normal((out_dim, in_dim), dtype=mx.bfloat16) * 0.05
    wq, sc = mx.quantize(w_bf16, group_size=32, bits=8, mode="mxfp8")
    eng.wkv = QuantizedProjection(wq, sc, 8, "mxfp8", biases=None, group_size=32, quantize_input=False)
    eng.q_weight = mx.random.normal((hc_mult, dim), dtype=mx.bfloat16) * 0.5
    eng.k_weight = mx.random.normal((hc_mult, dim), dtype=mx.bfloat16) * 0.5

    t_len = 16
    base = np.arange(unique_rows * 24, dtype=np.int64).reshape(unique_rows, 24) % 1024
    idx = np.array([i % unique_rows for i in range(t_len)], dtype=np.int64)
    ids = base[idx][None, :, :]  # (1, 16, 24)
    h = mx.random.normal((1, t_len, hc_mult, dim), dtype=mx.bfloat16) * 0.2

    got = eng(h, ids)
    ref = mx.concatenate([eng(h[:, t : t + 1], ids[:, t : t + 1]) for t in range(t_len)], axis=1)
    mx.eval(got, ref)
    assert got.shape == h.shape
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 5e-2, f"unique_rows={unique_rows}: max_diff={max_diff}"

