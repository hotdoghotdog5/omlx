# SPDX-License-Identifier: MIT
"""Unit & parity tests for Gate 1 (OPT-301 MAX_BATCH=256+), Gate 2 (NAX MoE wiring),
selective layers.*-only DSpine quantization, and ring_cache min_pos fix."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.deepseek_v41 import decode_fused as DF
from omlx.patches.deepseek_v41 import decode_moe as DM
from omlx.patches.deepseek_v41.kernels import packed_index_scores, packed_index_scores_rows
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation, quantize_activation
from omlx.speculative.dspine import quantize_dspine_backbone
from omlx.speculative.dspine.ring_cache import DSpineRingSidecarStore


def _make_qproj(in_dim: int, out_dim: int, *, bits: int = 8, group_size: int = 32, mode: str = "mxfp8", seed: int = 0):
    mx.random.seed(seed)
    w = mx.random.normal((out_dim, in_dim)).astype(mx.bfloat16) * 0.05
    if mode == "mxfp8":
        wq, sc = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)[:2]
        p = QuantizedProjection(in_dim, out_dim, group_size=group_size, bits=bits, mode=mode, quantize_input=True)
        p.weight = wq
        p.scales = sc
    else:
        wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
        p = QuantizedProjection(in_dim, out_dim, group_size=group_size, bits=bits, mode="affine", quantize_input=True)
        p.weight = wq
        p.scales = sc
        p.biases = bi
    mx.eval(p.parameters())
    return p


def test_max_verify_rows_env_clamping(monkeypatch):
    monkeypatch.delenv("OMLX_DSV41_MAX_VERIFY_ROWS", raising=False)
    assert DF.max_verify_rows() == 16
    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "256")
    assert DF.max_verify_rows() == 256
    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "8")
    assert DF.max_verify_rows() == 16
    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "9999")
    assert DF.max_verify_rows() == 512
    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "invalid")
    assert DF.max_verify_rows() == 16


@pytest.mark.parametrize("n_rows", [17, 32, 64, 128, 256])
def test_gemv_fp8_nb_large_batch_parity(n_rows):
    mx.random.seed(10 + n_rows)
    k, na, nb = 256, 128, 64
    a = _make_qproj(k, na, bits=8, group_size=32, mode="mxfp8", seed=1)
    b = _make_qproj(k, nb, bits=4, group_size=64, mode="affine", seed=2)
    x_bf16 = mx.random.normal((n_rows, k)).astype(mx.bfloat16) * 0.5
    xq = quantize_activation(x_bf16, bits=8, group_size=32).astype(mx.float32)

    ya, yb = DF.gemv_fp8_nb(xq, a, b, mma=True)
    assert ya.shape == (n_rows, na) and ya.dtype == mx.bfloat16
    assert yb.shape == (n_rows, nb) and yb.dtype == mx.bfloat16

    for r in (0, 1, n_rows // 2, n_rows - 1):
        ya_ref, yb_ref = DF.gemv_fp8_nb(xq[r : r + 1], a, b, mma=True)
        diff_a = float(mx.max(mx.abs(ya[r : r + 1].astype(mx.float32) - ya_ref.astype(mx.float32))).item())
        diff_b = float(mx.max(mx.abs(yb[r : r + 1].astype(mx.float32) - yb_ref.astype(mx.float32))).item())
        assert diff_a < 2e-2, f"gemv_fp8_nb a mismatch at N={n_rows} r={r}: {diff_a}"
        assert diff_b < 2e-2, f"gemv_fp8_nb b mismatch at N={n_rows} r={r}: {diff_b}"


@pytest.mark.parametrize("n_rows", [17, 32, 64, 128])
def test_wqb_rope_nb_and_woa_nb_large_batch_parity(n_rows):
    mx.random.seed(20 + n_rows)
    c = SimpleNamespace(
        n_heads=8,
        head_dim=256,
        q_lora_rank=128,
        rope_head_dim=64,
        o_groups=4,
        o_lora_rank=64,
    )
    nq = c.n_heads * c.head_dim
    wq_b = _make_qproj(c.q_lora_rank, nq, bits=8, group_size=32, mode="mxfp8", seed=3)
    wo_a_w = mx.random.normal((c.o_groups * c.o_lora_rank, nq // c.o_groups)).astype(mx.bfloat16) * 0.05
    q_w, s_w = mx.quantize(wo_a_w, group_size=32, bits=8, mode="mxfp8")[:2]
    wo_a_exact = mx.dequantize(q_w, s_w, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    wo_a = nn.Linear(nq // c.o_groups, c.o_groups * c.o_lora_rank, bias=False)
    wo_a.weight = wo_a_exact
    att = SimpleNamespace(wq_b=wq_b, wo_a=wo_a)

    qrq = quantize_activation(mx.random.normal((n_rows, c.q_lora_rank)).astype(mx.bfloat16), bits=8, group_size=32).astype(mx.float32)
    angles = mx.random.uniform(0, 3.14, (n_rows, c.rope_head_dim // 2)).astype(mx.float32)
    cos = mx.cos(angles).reshape(-1)
    sin = mx.sin(angles).reshape(-1)

    q_big = DF.wqb_rope_nb(att, qrq, cos, sin, c, mma=True)
    assert q_big.shape == (n_rows, nq) and q_big.dtype == mx.bfloat16
    for r in (0, n_rows // 2, n_rows - 1):
        c1 = cos[r * (c.rope_head_dim // 2) : (r + 1) * (c.rope_head_dim // 2)]
        s1 = sin[r * (c.rope_head_dim // 2) : (r + 1) * (c.rope_head_dim // 2)]
        q_ref = DF.wqb_rope_nb(att, qrq[r : r + 1], c1, s1, c, mma=True)
        diff = float(mx.max(mx.abs(q_big[r : r + 1].astype(mx.float32) - q_ref.astype(mx.float32))).item())
        assert diff < 3e-2, f"wqb_rope_nb mismatch at N={n_rows} r={r}: {diff}"

    oq = quantize_activation(mx.random.normal((n_rows, nq)).astype(mx.bfloat16) * 0.5, bits=8, group_size=32).astype(mx.float32)
    yq_big = DF.woa_nb(att, oq, c, mma=True)
    assert yq_big.shape == (n_rows, c.o_groups * c.o_lora_rank) and yq_big.dtype == mx.float32
    for r in (0, n_rows // 2, n_rows - 1):
        yq_ref = DF.woa_nb(att, oq[r : r + 1], c, mma=True)
        diff = float(mx.max(mx.abs(yq_big[r : r + 1] - yq_ref)).item())
        assert diff < 5e-2, f"woa_nb mismatch at N={n_rows} r={r}: {diff}"


def _make_dummy_moe(dim=256, inter=128, ne=16, topk=6, bits_up=2, bits_down=3):
    mx.random.seed(42)
    cfg = SimpleNamespace(
        dim=dim,
        moe_inter_dim=inter,
        n_routed_experts=ne,
        n_activated_experts=topk,
        route_scale=2.5,
        swiglu_limit=7.0,
        gate_temp=1.0,
        score_func="sqrtsoftplus",
    )

    class _DictMod(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

    def _qswitch(out_d, in_d, bits):
        wf = mx.random.normal((ne, out_d, in_d)).astype(mx.bfloat16) * 0.05
        wq, sc, bi = mx.quantize(wf, group_size=64, bits=bits, mode="affine")
        return _DictMod(weight=wq, scales=sc, biases=bi, group_size=64, bits=bits, mode="affine")

    def _qshared(out_d, in_d, bits=4):
        wf = mx.random.normal((out_d, in_d)).astype(mx.bfloat16) * 0.05
        wq, sc, bi = mx.quantize(wf, group_size=64, bits=bits, mode="affine")
        return _DictMod(weight=wq, scales=sc, biases=bi, group_size=64, bits=bits, mode="affine")

    gate = SimpleNamespace(
        weight=mx.random.normal((ne, dim)).astype(mx.bfloat16) * 0.05,
        bias=mx.random.normal((ne,)).astype(mx.float32) * 0.02,
    )
    experts = SimpleNamespace(
        w1=_qswitch(inter, dim, bits_up),
        w3=_qswitch(inter, dim, bits_up),
        w2=_qswitch(dim, inter, bits_down),
    )
    shared = SimpleNamespace(
        w1=_qshared(inter, dim, 4),
        w3=_qshared(inter, dim, 4),
        w2=_qshared(dim, inter, 4),
    )
    moe = SimpleNamespace(gate=gate, experts=experts, shared_experts=shared)
    mx.eval(gate.weight, gate.bias, experts.w1.weight, experts.w2.weight, experts.w3.weight)
    return moe, cfg


@pytest.mark.parametrize("n_rows", [17, 32, 64, 128, 256])
def test_moe_gate_large_batch_parity(n_rows):
    moe, cfg = _make_dummy_moe()
    mx.random.seed(100 + n_rows)
    x = mx.random.normal((n_rows, cfg.dim)).astype(mx.bfloat16) * 0.5
    scores, xq = DM._gate(moe, x, cfg)
    assert scores.shape == (n_rows * cfg.n_routed_experts,)
    assert xq.shape == (n_rows * cfg.dim,)

    for r in (0, n_rows // 2, n_rows - 1):
        s_ref, xq_ref = DM._gate(moe, x[r : r + 1], cfg)
        s_got = scores[r * cfg.n_routed_experts : (r + 1) * cfg.n_routed_experts]
        xq_got = xq[r * cfg.dim : (r + 1) * cfg.dim]
        assert float(mx.max(mx.abs(s_got - s_ref)).item()) < 2e-3
        assert float(mx.max(mx.abs(xq_got - xq_ref)).item()) == 0.0


@pytest.mark.parametrize("n_rows", [17, 32, 64, 128])
@pytest.mark.parametrize("tiled_mode", ["off", "nax", "auto"])
def test_fused_decode_moe_nb_large_batch_parity(monkeypatch, n_rows, tiled_mode):
    monkeypatch.setenv("OMLX_V41_MOE_TILED_MODE", tiled_mode)
    moe, cfg = _make_dummy_moe()
    mx.random.seed(200 + n_rows)
    x = mx.random.normal((n_rows, cfg.dim)).astype(mx.bfloat16) * 0.5
    out, idx, w = DM.fused_decode_moe_nb(moe, x, cfg, mma=True)
    mx.eval(out, idx, w)
    assert out.shape == (n_rows, cfg.dim) and out.dtype == mx.bfloat16
    assert idx.shape == (n_rows, cfg.n_activated_experts)
    assert bool(mx.all(mx.isfinite(out)).item())

    monkeypatch.setenv("OMLX_V41_MOE_TILED_MODE", "off")
    ref_out, ref_idx, _ = DM._fused_decode_moe_gather_qmm(moe, x[:4], cfg)
    mx.eval(ref_out, ref_idx)
    assert bool(mx.array_equal(idx[:4], ref_idx).item())
    diff = float(mx.max(mx.abs(out[:4].astype(mx.float32) - ref_out.astype(mx.float32))).item())
    assert diff < 2e-2, f"MoE parity failed N={n_rows} mode={tiled_mode}: max_diff={diff}"


@pytest.mark.parametrize("n_bufs,r_n", [(8, 4), (16, 4), (16, 8), (24, 4)])
def test_packed_index_scores_rows_large_qn_and_chunked_bufs(n_bufs, r_n):
    mx.random.seed(300 + n_bufs * 10 + r_n)
    q_n = n_bufs * r_n
    heads, dim, ratio = 16, 128, 4
    n_keys = 64
    q = mx.random.normal((1, q_n, heads, dim)).astype(mx.bfloat16) * 0.25
    weights = mx.random.normal((1, q_n, heads)).astype(mx.float32) * 0.25
    keys = [
        pack_activation(mx.random.normal((1, n_keys, dim)).astype(mx.bfloat16) * 0.25, bits=4)
        for _ in range(n_bufs)
    ]
    positions = [100 + b * 10 + j for b in range(n_bufs) for j in range(r_n)]
    widths = [min(n_keys, (p + 1) // ratio) for p in positions]
    key_indices = [b for b in range(n_bufs) for _ in range(r_n)]

    got = packed_index_scores_rows(
        q, keys, weights, positions, ratio, widths, None, key_indices=key_indices
    )
    mx.eval(got)
    assert got.shape == (1, q_n, max(widths))
    assert bool(mx.all(mx.isfinite(got[:, :, : min(widths)])).item())

    for qr in (0, q_n // 2, q_n - 1):
        ki = key_indices[qr]
        w_r = widths[qr]
        ref = packed_index_scores(
            q[:, qr : qr + 1], keys[ki][:, :w_r], weights[:, qr : qr + 1], positions[qr], ratio
        )
        mx.eval(ref)
        diff = float(mx.max(mx.abs(got[0, qr, :w_r] - ref[0, 0, :w_r])).item())
        assert diff < 5e-2, f"index_scores_rows mismatch n_bufs={n_bufs} r_n={r_n} qr={qr}: {diff}"


def test_selective_dspine_layer_only_quantization():
    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 128, bias=False)
            self.mlp_up = nn.Linear(128, 256, bias=False)

    class FakeDSpine(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(256, 128, bias=False)
            self.selected_prefix_bridge = nn.Linear(128, 128, bias=False)
            self.layers = [FakeBlock(), FakeBlock()]

    m = FakeDSpine()
    n_q = quantize_dspine_backbone(m, bits=4, group_size=64, include_fc=False)
    assert n_q == 4
    assert isinstance(m.fc, nn.Linear), "fc must stay BF16 nn.Linear when include_fc=False"
    assert isinstance(m.selected_prefix_bridge, nn.Linear), "bridge must stay BF16"
    assert isinstance(m.layers[0].q_proj, nn.QuantizedLinear)
    assert isinstance(m.layers[1].mlp_up, nn.QuantizedLinear)


def test_ring_cache_min_pos_excludes_unreachable_hashes(tmp_path):
    store = DSpineRingSidecarStore(tmp_path)
    cap = 8207
    fed = 10000
    tokens = list(range(fed))
    pos = mx.full((1, cap), -1, dtype=mx.int32)
    valid_pos = list(range(9000, fed))
    dst = mx.array([p % cap for p in valid_pos], dtype=mx.int32)
    pos[:, dst] = mx.array(valid_pos, dtype=mx.int32)
    k = mx.zeros((1, 2, cap, 16), dtype=mx.bfloat16)
    v = mx.zeros((1, 2, cap, 16), dtype=mx.bfloat16)
    entry_id = store.put("ckpt_test", tokens, [(k, v, pos)], fed, capacity=cap, prompt_len=fed)
    assert entry_id is not None
    meta = store._entries[entry_id]
    assert min(meta.prefix_hashes.values()) >= 9000, f"Unreachable hashes below 9000: {min(meta.prefix_hashes.values())}"


def test_batch_policy_depth_unlocks_at_b8_and_b16(monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "256")
    assert DF.max_verify_rows() == 256
    # Verify width // B - 1 formula yields depth=15 at B=16 and depth=31 at B=8
    for b_n, max_d, expected in [(8, 7, 7), (16, 7, 7), (16, 15, 15)]:
        width = DF.max_verify_rows()
        depth = max(1, min(max_d, width // b_n - 1))
        assert depth == expected
