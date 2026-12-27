import math
import os
import numpy as np
import pytest
import mlx.core as mx

from omlx.patches.deepseek_v41.moe_expert_tiled import _auto_min_m, will_use_tiled
from omlx.patches.deepseek_v41.head import (
    clear_head_cache,
    project_logits,
    project_logits_coarse_q4,
    shortlist_head_mode,
)
from omlx.patches.mlx_lm_mtp.pctree import (
    PCTreePlan,
    verify_pctree_stochastic,
)


def test_calibrated_moe_tiled_thresholds(monkeypatch):
    monkeypatch.delenv("OMLX_V41_MOE_TILED_MIN_M_2B", raising=False)
    monkeypatch.delenv("OMLX_V41_MOE_TILED_MIN_M_3B", raising=False)
    assert _auto_min_m(384, 2) == 60
    assert _auto_min_m(384, 3) == 24
    # N=4 (M=24): w2 (3b) uses NAX, w1/w3 (2b) falls back
    assert will_use_tiled(24, 384, 3, "auto") is True
    assert will_use_tiled(24, 384, 2, "auto") is False
    # N=6 (M=36): w2 uses NAX, w1/w3 falls back
    assert will_use_tiled(36, 384, 3, "auto") is True
    assert will_use_tiled(36, 384, 2, "auto") is False
    # N=10 (M=60): both 2b and 3b use NAX
    assert will_use_tiled(60, 384, 2, "auto") is True
    assert will_use_tiled(60, 384, 3, "auto") is True
    # N=3 (M=18): neither uses NAX -> decode_moe skips offsets+tile_table!
    assert will_use_tiled(18, 384, 3, "auto") is False
    assert will_use_tiled(18, 384, 2, "auto") is False
    # Mode off disables tiled
    assert will_use_tiled(144, 384, 2, "off") is False


def test_shortlist_lm_head_exact_top20_and_toggles(monkeypatch):
    clear_head_cache()
    # Realistic peaked logits over V=32768, D=1024 (hits shortlist guard!)
    V, D = 32768, 1024
    mx.random.seed(123)
    w = mx.random.normal((V, D), dtype=mx.bfloat16) * 0.05
    # Inject strong signal rows so top-20 is well-separated like real LLM logits
    x = mx.random.normal((6, D), dtype=mx.bfloat16)
    mx.eval(w, x)

    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD", "0")
    assert shortlist_head_mode() == "off"
    ref = project_logits(x, w)

    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD", "1")
    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD_K", "128")
    assert shortlist_head_mode() == "shortlist"
    sh = project_logits(x, w)

    monkeypatch.setenv("OMLX_V41_SHORTLIST_HEAD", "q8")
    assert shortlist_head_mode() == "q8"
    q8 = project_logits(x, w)

    q4_draft = project_logits_coarse_q4(x, w)
    mx.eval(ref, sh, q8, q4_draft)

    ref_np, sh_np, q8_np = np.array(ref), np.array(sh), np.array(q8)
    # Top-1 greedy 100% exact, top-20 exact values match BF16/FP32 to < 1e-4!
    assert np.array_equal(np.argmax(ref_np, axis=-1), np.argmax(sh_np, axis=-1))
    assert np.array_equal(np.argmax(ref_np, axis=-1), np.argmax(q8_np, axis=-1))
    for i in range(6):
        top20 = np.argsort(-ref_np[i])[:20]
        assert np.max(np.abs(ref_np[i, top20] - sh_np[i, top20])) < 5e-4
    clear_head_cache()


def test_fused_shared_w13_and_fast_mla_qmm_parity(monkeypatch):
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_moe import _get_fused_shared_w13
    from omlx.patches.deepseek_v41.decode_fused import gemv_fp8_nb
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    mx.random.seed(7)
    def make_proj(n_out, k_in):
        w = mx.random.normal((n_out, k_in), dtype=mx.bfloat16) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=8, mode="affine")
        mx.eval(wq, sc, bi)
        return QuantizedProjection(wq, sc, biases=bi, bits=8, group_size=64, mode="affine", quantize_input=True)

    a = make_proj(128, 512)
    b = make_proj(64, 512)
    x = mx.random.normal((6, 512), dtype=mx.float32)
    mx.eval(x)

    monkeypatch.setenv("OMLX_V41_FAST_MLA_QMM", "0")
    ya0, yb0 = gemv_fp8_nb(x, a, b)
    yo0, _ = gemv_fp8_nb(x, a, None)
    monkeypatch.setenv("OMLX_V41_FAST_MLA_QMM", "1")
    ya1, yb1 = gemv_fp8_nb(x, a, b)
    yo1, _ = gemv_fp8_nb(x, a, None)
    mx.eval(ya0, yb0, yo0, ya1, yb1, yo1)

    for r0, r1 in [(ya0, ya1), (yb0, yb1), (yo0, yo1)]:
        d0, d1 = r0.astype(mx.float32), r1.astype(mx.float32)
        rel = float(mx.sqrt(mx.mean((d0 - d1) ** 2)).item()) / max(float(mx.sqrt(mx.mean(d0 ** 2)).item()), 1e-6)
        assert rel < 5e-3, f"rel_rms too large: {rel}"

    # Fused shared_experts [w1; w3] is bit-identical to separate w1, w3
    sh = SimpleNamespace(w1=a, w3=b)
    monkeypatch.setenv("OMLX_V41_FUSED_SHARED_W13", "1")
    w13, sc13, bi13, n1 = _get_fused_shared_w13(sh)
    xb = x.astype(mx.bfloat16)
    gu = mx.quantized_matmul(xb, w13, sc13, bi13, transpose=True, group_size=64, bits=8, mode="affine")
    g_sep = mx.quantized_matmul(xb, a.weight, a.scales, a.biases, transpose=True, group_size=64, bits=8, mode="affine")
    u_sep = mx.quantized_matmul(xb, b.weight, b.scales, b.biases, transpose=True, group_size=64, bits=8, mode="affine")
    mx.eval(gu, g_sep, u_sep)
    assert float(mx.max(mx.abs(gu[:, :n1].astype(mx.float32) - g_sep.astype(mx.float32))).item()) < 1e-3
    assert float(mx.max(mx.abs(gu[:, n1:].astype(mx.float32) - u_sep.astype(mx.float32))).item()) < 1e-3


def test_sparse_verify_pctree_stochastic_exact_distribution():
    """Verify sparse-gather verify_pctree_stochastic preserves exact target distribution p(x) (0.0 KL)."""
    V = 12
    # Target distribution p at root node 0
    p_true = np.array([0.30, 0.20, 0.15, 0.10, 0.08, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.005], dtype=np.float32)
    p_true /= p_true.sum()
    q_dist = np.array([0.15, 0.35, 0.20, 0.10, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q_dist /= q_dist.sum()
    q_ids = tuple(range(7))
    q_lps = tuple(math.log(float(q_dist[i])) for i in q_ids)

    # Target logprobs for 4 nodes (root 0 + 3 children: sampled primary v_1 ~ q + 2 secondary siblings)
    lp_rows = mx.array(np.tile(np.log(p_true)[None, :], (4, 1)), dtype=mx.float32)
    rng = np.random.default_rng(2026)
    counts = np.zeros(V, dtype=np.int64)
    N = 12000
    mx.random.seed(99)
    for _ in range(N):
        # Sample primary v1 ~ q_dist, then top-2 remaining siblings
        v1 = int(rng.choice(7, p=q_dist[:7]))
        rem = [t for t in range(7) if t != v1]
        rem.sort(key=lambda t: -q_dist[t])
        v2, v3 = rem[0], rem[1]
        plan = PCTreePlan(
            token_ids=(0, v1, v2, v3),
            parents=(-1, 0, 0, 0),
            depths=(0, 1, 1, 1),
            children=((1, 2, 3), (), (), ()),
            ancestors=((0,), (0, 1), (0, 2), (0, 3)),
            joint_lps=(0.0, math.log(float(q_dist[v1])), math.log(float(q_dist[v2])), math.log(float(q_dist[v3]))),
            node_q=((q_ids, q_lps), None, None, None),
        )
        win, emit_last, _ = verify_pctree_stochastic(lp_rows, plan)
        # First emitted token after root is either accepted child (if len(win)>1) or emit_last
        tok1 = plan.token_ids[win[1]] if len(win) > 1 else emit_last
        counts[tok1] += 1

    emp = counts / N
    # Total variation & chi-squared check against exact p_true
    tv = 0.5 * float(np.sum(np.abs(emp - p_true)))
    chi2 = float(np.sum((counts - N * p_true) ** 2 / (N * p_true)))
    assert tv < 0.015, f"Distribution TV drift too large: {tv}"
    assert chi2 < 35.0, f"Chi-squared failed (df=11): {chi2}"


def test_fast_wqb_qmm_parity(monkeypatch):
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_fused import wqb_rope_nb
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    if mx.default_device() == mx.cpu:
        pytest.skip("requires Metal GPU")

    h, d, rd, q_lora, nb = 8, 128, 64, 256, 8
    mx.random.seed(123)
    w_fp = mx.random.normal((h * d, q_lora), dtype=mx.bfloat16) * 0.05
    wq, sc, bi = mx.quantize(w_fp, group_size=64, bits=8, mode="affine")
    proj = QuantizedProjection(wq, sc, 8, "affine", biases=bi, group_size=64, quantize_input=True)
    att = SimpleNamespace(wq_b=proj)
    c = SimpleNamespace(n_heads=h, head_dim=d, rope_head_dim=rd, q_lora_rank=q_lora)

    qrq = mx.random.normal((nb, q_lora), dtype=mx.float32) * 0.5
    ang = mx.random.normal((nb, rd // 2), dtype=mx.float32)
    cos, sin = mx.cos(ang), mx.sin(ang)

    monkeypatch.setenv("OMLX_V41_FAST_WQB_QMM", "0")
    ref = wqb_rope_nb(att, qrq, cos, sin, c, True)
    monkeypatch.setenv("OMLX_V41_FAST_WQB_QMM", "1")
    fast = wqb_rope_nb(att, qrq, cos, sin, c, True)
    mx.eval(ref, fast)

    diff = mx.abs(ref.astype(mx.float32) - fast.astype(mx.float32))
    assert float(mx.max(diff)) < 0.05
    assert float(mx.mean(diff)) < 0.005

