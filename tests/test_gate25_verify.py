import os
import tempfile
from pathlib import Path

import mlx.core as mx
import pytest

from omlx.speculative.dspine.ring_cache import DSpineRingSidecarStore


def test_nb3_ring_cache_exact_256_boundary(monkeypatch, tmp_path):
    """NB-3 regression test: exact 256-token boundary (e.g. 8192) where min(pos_list)==8192
    must NOT register prefix 8192 because get() filters pos < cached (yielding 0 rows)."""
    monkeypatch.setenv("OMLX_DSPINE_RING_CACHE", "1")
    cache = DSpineRingSidecarStore(tmp_path / "rc", max_bytes=64 * 1024 * 1024)
    capacity = 512
    fed = 8448  # 8192 + 256 -> valid ring positions are [8192..8447] (min == 8192)
    tokens = list(range(fed + 4))
    pos = mx.arange(8192, 8448, dtype=mx.int32).reshape(1, 256)
    k = mx.zeros((1, 1, 256, 4), dtype=mx.bfloat16)
    v = mx.zeros((1, 1, 256, 4), dtype=mx.bfloat16)
    entry_id = cache.put("ckpt-nb3", tokens, [(k, v, pos)], fed=fed, capacity=capacity)
    assert entry_id is not None

    # Exact boundary 8192 has 0 rows with pos < 8192 -> must NOT be advertised by has_prefix()
    assert cache.has_prefix("ckpt-nb3", tokens, 8192, capacity) is False
    assert cache.get("ckpt-nb3", tokens, 8192, capacity=capacity, n_layers=1) is None

    # Next 256-tok block 8448 (and exact fed) MUST hit and return valid rows
    assert cache.has_prefix("ckpt-nb3", tokens, 8448, capacity) is True
    loaded = cache.get("ckpt-nb3", tokens, 8448, capacity=capacity, n_layers=1)
    assert loaded is not None


def test_min_m_2b_default_144_and_env_override(monkeypatch):
    """Gate 2.5 fix #1: default OMLX_V41_MOE_TILED_MIN_M_2B is 144 for E>=128, env override works."""
    import omlx.patches.deepseek_v41.moe_expert_tiled as met

    monkeypatch.delenv("OMLX_V41_MOE_TILED_MIN_M_2B", raising=False)
    monkeypatch.setenv("OMLX_V41_MOE_TILED_MODE", "auto")

    calls = []
    orig_nax = met._run_nax_reg

    def spy_nax(*args, **kwargs):
        calls.append("nax")
        return orig_nax(*args, **kwargs)

    monkeypatch.setattr(met, "_run_nax_reg", spy_nax)

    E, N_out, K_in = 128, 64, 128
    w = mx.random.randint(0, 2**31 - 1, (E, N_out, K_in * 2 // 32), dtype=mx.uint32)
    scales = mx.ones((E, N_out, K_in // 64), dtype=mx.bfloat16) * 0.05
    biases = mx.zeros((E, N_out, K_in // 64), dtype=mx.bfloat16)

    # M=144 -> must dispatch to NAX under default 144
    M = 144
    x = mx.random.normal((M, 1, K_in)).astype(mx.bfloat16)
    idx = mx.sort(mx.random.randint(0, E, (M,), dtype=mx.uint32))
    out = met.gather_qmm_o25e(x, w, scales, biases, idx, bits=2, group_size=64, mode="auto")
    mx.eval(out)
    assert calls == ["nax"]

    # Env override to 288 -> M=144 must fall back to stock gather_qmm
    calls.clear()
    monkeypatch.setenv("OMLX_V41_MOE_TILED_MIN_M_2B", "288")
    out2 = met.gather_qmm_o25e(x, w, scales, biases, idx, bits=2, group_size=64, mode="auto")
    mx.eval(out2)
    assert calls == []


@pytest.mark.parametrize(
    "B,R,W,C,NC,divergent",
    [
        (1, 2, 128, 0, 0, False),
        (1, 5, 128, 256, 256, True),
        (4, 3, 128, 128, 256, True),
        (4, 4, 32, 64, 128, True),
        (8, 5, 128, 256, 256, True),
        (8, 6, 128, 512, 256, False),
        (16, 6, 128, 256, 256, True),
        (4, 8, 128, 128, 256, True),
        (2, 12, 128, 128, 256, True),
        (4, 6, 128, 128, 2000, True),
    ],
)
def test_shared_kv_flash_verify_attention_parity(B, R, W, C, NC, divergent):
    """Gate 2.5 fix #3: fused shared-KV Flash-Verify attention matches window_attention_bq."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_fused import (
        pack_activation,
        window_attention_bq,
        window_attention_verify_rq,
    )

    H, D, RD = 64, 512, 64
    mx.random.seed(B * 100 + R * 10 + C)
    c = SimpleNamespace(window_size=W, n_heads=H, head_dim=D, rope_head_dim=RD)
    att = SimpleNamespace(attn_sink=mx.random.normal((H,)).astype(mx.bfloat16) * 0.2)
    q = (mx.random.normal((B * R, H * D)) * 0.5).astype(mx.bfloat16)
    full = pack_activation((mx.random.normal((B, W + R, D)) * 0.5).astype(mx.bfloat16), bits=8, group_size=32)
    win_sh = full[:, 1:]
    win_bq = mx.concatenate([full[b : b + 1, j + 1 : j + 1 + W] for b in range(B) for j in range(R)], 0)
    cos = mx.cos(mx.random.uniform(0, 3.14, (B * R, RD // 2))).astype(mx.float32)
    sin = mx.sin(mx.random.uniform(0, 3.14, (B * R, RD // 2))).astype(mx.float32)
    if C > 0 and NC > 0:
        parts = []
        for b in range(B):
            kv_c = pack_activation((mx.random.normal((1, NC, D)) * 0.5).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            base_idx = mx.sort(mx.random.randint(0, NC, (1, 1, C), dtype=mx.int32), axis=-1)
            for j in range(R):
                if divergent and j > 0:
                    idx_j = mx.where(mx.arange(C) % 3 == 0, base_idx, (base_idx + j) % NC)
                    if j == R - 1:
                        idx_j = mx.where(mx.arange(C) >= C - 4, -1, idx_j)
                else:
                    idx_j = base_idx
                parts.append((kv_c, idx_j))
    else:
        parts = None

    o_ref = window_attention_bq(att, q, win_bq, parts, {}, cos, sin, c)
    o_new = window_attention_verify_rq(att, q, win_sh, parts, {}, cos, sin, c, B, R)
    mx.eval(o_ref, o_new)
    diff = mx.abs(o_ref - o_new)
    rel_rms = float(mx.sqrt(mx.mean(diff ** 2)) / (mx.sqrt(mx.mean(o_ref ** 2)) + 1e-12))
    pct_exact = float(mx.mean((diff == 0).astype(mx.float32))) * 100.0
    assert rel_rms < 1e-3, f"rel_rms={rel_rms} too high (exact={pct_exact:.2f}%)"
    assert pct_exact > 99.9, f"pct_exact={pct_exact:.2f}% too low"


@pytest.mark.parametrize("b_n", [24, 40, 48, 96])
def test_gate25_mxfp8_woa_nb_parity(monkeypatch, b_n):
    """Gate 2.5 fix #4a: MXFP8 wo_a for b_n > 16 matches BF16 einsum (rel_rms < 2e-3)."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_fused import woa_nb

    G, R, K_g = 8, 256, 512
    mx.random.seed(123 + b_n)
    raw_w = mx.random.normal((G * R, K_g)).astype(mx.bfloat16)
    wq, ws = mx.quantize(raw_w, group_size=32, bits=8, mode="mxfp8")[:2]
    # Exact MXFP8-representable BF16 weight (same invariant as DeepSeek-V4.1 checkpoint)
    w_exact = mx.dequantize(wq, ws, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    att = SimpleNamespace(wo_a=SimpleNamespace(weight=w_exact))
    c = SimpleNamespace(o_groups=G, o_lora_rank=R, n_heads=64, head_dim=64)
    oq = (mx.random.normal((b_n, G * K_g)) * 0.5).astype(mx.float32)
    mx.eval(w_exact, oq)

    monkeypatch.setenv("OMLX_V41_GATE25_FAST_DENSE", "0")
    y_ref = woa_nb(att, oq, c, mma=True)
    monkeypatch.setenv("OMLX_V41_GATE25_FAST_DENSE", "1")
    y_fast = woa_nb(att, oq, c, mma=True)
    mx.eval(y_ref, y_fast)

    diff = mx.abs(y_ref - y_fast)
    rel_rms = float(mx.sqrt(mx.mean(diff ** 2)) / (mx.sqrt(mx.mean(y_ref ** 2)) + 1e-12))
    assert rel_rms < 2e-3, f"wo_a MXFP8 rel_rms={rel_rms} exceeded 2e-3"


def test_gate25_vectorized_window_slice_parity():
    """Gate 2.5 fix #4b: vectorized _window_slice_idx gather matches per-request slice loop bit-exact."""
    from omlx.patches.deepseek_v41.decode_fused import _window_slice_idx

    B, R, W, WROW = 8, 6, 128, 528
    mx.random.seed(77)
    old_all = mx.random.randint(0, 255, (B, W, WROW), dtype=mx.uint8)
    packed = mx.random.randint(0, 255, (B * R, WROW), dtype=mx.uint8)
    full_all = mx.concatenate([old_all, packed.reshape(B, R, WROW)], 1)

    win_vec = mx.take(full_all, _window_slice_idx(W, R), axis=1)
    win_loop = mx.stack(
        [mx.concatenate([full_all[b : b + 1, j + 1 : j + 1 + W] for j in range(R)], 0) for b in range(B)],
        axis=0,
    )
    mx.eval(win_vec, win_loop)
    assert mx.array_equal(win_vec, win_loop).item() is True


@pytest.mark.parametrize("r_n,expect_shared", [(2, False), (5, False), (15, False), (16, True)])
def test_gate25_shared_rq_b1_threshold(monkeypatch, r_n, expect_shared):
    """Gate 2.5 B=1 guard: single-request verify uses attn_flash_verify_bq only when r_n >= 16."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_fused import _verify_prepare

    monkeypatch.setenv("OMLX_V41_SHARED_KV_VERIFY_ATTN", "1")
    W, D_PACKED = 16, 32
    c = SimpleNamespace(
        window_size=W,
        compress_ratios=[0],
        kv_source_layers=(),
        index_source_layers=(),
    )
    att = SimpleNamespace(_layer=0)
    cache = [None, mx.zeros((1, W, D_PACKED), dtype=mx.uint8), None, None, None, None]
    x = mx.zeros((r_n, 16), dtype=mx.bfloat16)
    qr = mx.zeros((r_n, 16), dtype=mx.bfloat16)
    q = mx.zeros((r_n, 16), dtype=mx.bfloat16)
    packed = mx.zeros((r_n, D_PACKED), dtype=mx.uint8)
    cos = mx.zeros((r_n, 4), dtype=mx.float32)
    sin = mx.zeros((r_n, 4), dtype=mx.float32)

    res = _verify_prepare(att, x, qr, q, packed, cos, sin, cache, {}, W, c)
    expected_tag = "bq_shared" if expect_shared else "bq"
    assert res[0] == expected_tag, f"B=1, R={r_n}: got {res[0]}, expected {expected_tag}"


@pytest.mark.parametrize(
    "b_n,r_n,expect_shared",
    [(2, 4, False), (3, 5, False), (4, 4, True), (8, 5, True)],
)
def test_gate25_shared_rq_batched_threshold(monkeypatch, b_n, r_n, expect_shared):
    """Gate 2.5 batched guard: _verify_prepare_nb uses bq_shared only when b_n * r_n >= 16."""
    from types import SimpleNamespace
    from omlx.patches.deepseek_v41.decode_fused import _verify_prepare_nb

    monkeypatch.setenv("OMLX_V41_SHARED_KV_VERIFY_ATTN", "1")
    monkeypatch.setenv("OMLX_V41_GATE25_FAST_DENSE", "1")
    monkeypatch.setenv("OMLX_DSV41_MAX_VERIFY_ROWS", "256")
    W, D_PACKED = 16, 32
    c = SimpleNamespace(
        n_layers=2,
        window_size=W,
        compress_ratios=[4, 4],
        kv_source_layers=(),
        index_source_layers=(),
        index_head_dim=64,
        index_n_heads=8,
        candidate_source_layer=-1,
        num_dense_layers=0,
        block_size=4,
        index_topk=8,
        dense_index_layers=(),
    )
    att = SimpleNamespace(_layer=1)
    caches = [
        [None, mx.zeros((1, W, D_PACKED), dtype=mx.uint8), None, None, None, None]
        for _ in range(b_n)
    ]
    shareds = [{"_verify_tokens": [{"block_parts": None} for _ in range(r_n)]} for _ in range(b_n)]
    starts = [64] * b_n
    x = mx.zeros((b_n * r_n, 16), dtype=mx.bfloat16)
    qr = mx.zeros((b_n * r_n, 16), dtype=mx.bfloat16)
    q = mx.zeros((b_n * r_n, 16), dtype=mx.bfloat16)
    packed = mx.zeros((b_n * r_n, D_PACKED), dtype=mx.uint8)
    cos = mx.zeros((b_n * r_n, 4), dtype=mx.float32)
    sin = mx.zeros((b_n * r_n, 4), dtype=mx.float32)

    res = _verify_prepare_nb(att, x, qr, q, packed, cos, sin, caches, shareds, starts, r_n, c)
    assert res is not None and len(res) == b_n
    expected_tag = "bq_shared" if expect_shared else "bq"
    for r, item in enumerate(res):
        assert item[0] == expected_tag, f"B={b_n}, R={r_n} req {r}: got {item[0]}, expected {expected_tag}"
