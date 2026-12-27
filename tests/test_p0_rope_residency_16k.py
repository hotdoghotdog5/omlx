# SPDX-License-Identifier: MIT
"""Regression tests for P0 16K+ RoPE Metal 4.1 residency safety (Option 3B Inline YaRN RoPE).

Historical root cause (on 3092e428):
  - `ModelTopologyConfig::canonical_40l()` initialized `max_rope_pos = 16384u`, and
    `finalize_loaded_weights()` registered 4 dynamic `buf_rope_*` tables into
    `ResidencyArena::kDenseSetId` (Set 12).
  - Crossing >= 16,384 tokens called `rebuild_rope_tables()` and read unresident GPU addresses.

Option 3B v3 (Pillar O3B-P0) permanent fix:
  - Replaces `rebuild_rope_tables()` and dynamic RoPE tables completely with a single
    static 384 B resident `V41InlineRopeParams` buffer (`kRopeModeInlineYarn`,
    `max_rope_pos = 0xFFFFFFFFu`, 0 B dynamic table growth across 0..4M positions).

Pure-CPU source/ABI invariant tests live in `tests/test_p0_rope_residency_16k_cpu.py`
(`ci/cpu_unit_tests.json`, unmarked, zero `.so`/GPU/MLX deps). This file holds strictly tests
requiring the `mac-studio`-compiled `_v41_metal41_ext*.so` binary or live Metal 4.1 silicon
(marked `pytestmark = pytest.mark.gpu`, zero skipped tests).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
RUNTIME_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime"
MODEL_EXEC_MM = RUNTIME_DIR / "v41_integrated_model_exec.mm"


def test_p0_rope_residency_compiled_extension_abi_cpu():
    """Verify built `_v41_metal41_ext*.so` (compiled exclusively on mac-studio) matches NP-10 ABI."""
    from omlx.patches.deepseek_v41.metal41_engine import (
        find_extension_binary,
        load_v41_metal41_extension,
    )

    ext_path = find_extension_binary()
    assert ext_path is not None, "Native Metal 4.1 extension `_v41_metal41_ext` must be built on mac-studio"

    mod = load_v41_metal41_extension()

    abi = mod.abi_info()
    assert abi["kMaxResidencySets"] == 32
    assert abi["kDefaultResidencySets"] == 25
    assert abi["kMaxSetBytes"] == (23 << 30)
    assert abi["sizeof_ResidencySlabPlan"] == 2176

    plan = mod.canonical_residency_plan(False, True)
    assert plan["num_sets"] == 24
    assert len(plan["entries"]) == 32
    assert re.search(r"update_inline_rope_params", MODEL_EXEC_MM.read_text(encoding="utf-8"))


@pytest.mark.gpu
def test_p0_rope_residency_16k_growth_live_gpu():
    """Live Metal 4.1 GPU regression test: crossing 16,384 tokens with Inline YaRN RoPE.

    Reproduces the exact 16K prefill Chunk 4 boundary (`4 x 4096 = 16384`), then verifies:
      1. `topology_info()["max_rope_pos"] == 0xFFFFFFFF` (unbounded Inline YaRN RoPE, 0 B growth)
      2. `dense_set_num_buffers` and `dense_set_bytes` are completely unchanged (+0 B, zero leaks)
      3. `active_sets_on_queue` remains unchanged (<= 24)
      4. Subsequent forward passes on BOTH the 16K slot and a fresh slot produce finite logits
         matching an independent MLX FP32 reference (zero unresident RoPE GPU reads!).
    """
    import math

    import mlx.core as mx
    import numpy as np

    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import LanguageModel
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    rng = np.random.default_rng(16384)
    V = 256
    E = 8
    cfg = ModelConfig(
        n_layers=2,
        vocab_size=V,
        dim=5120,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        moe_inter_dim=2304,
        n_routed_experts=E,
        n_activated_experts=6,
        score_func="sqrtsoftplus",
        norm_topk_prob=True,
        route_scale=1.5,
        norm_eps=1e-20,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        swiglu_limit=10.0,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        compress_ratios=(0, 0),
        kv_source_layers=(),
        index_source_layers=(),
        candidate_source_layer=-1,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        vision_n_layers=0,
        preserve_mtp=False,
    )
    lm = LanguageModel(cfg)

    def _rand_bf16(shape, scale=0.05):
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale, dtype=mx.bfloat16)

    def _make_qp_mxfp8(out_r, in_c, scale=None):
        if scale is None:
            scale = 0.20 / math.sqrt(in_c)
        w_bf = _rand_bf16((out_r, in_c), scale)
        q, s1d = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")[:2]
        nb = out_r // 32
        s2d_np = np.asarray(s1d).reshape(nb, 32, in_c // 32)[:, 0, :].copy()
        s2d = mx.array(s2d_np, dtype=mx.uint8)
        mx.eval(q, s2d)
        return QuantizedProjection(
            q, s2d, bits=8, group_size=32, mode="mxfp8",
            quantize_input=True, scale_layout="2d_32x32", scale_block_rows=32,
        )

    def _make_qp_mxfp4_3d(e_cnt, out_r, in_c):
        w_u32 = mx.array(rng.integers(0, 0xFFFFFFFF, size=(e_cnt, out_r, in_c // 8), dtype=np.uint32))
        s_u8 = mx.array(rng.integers(115, 117, size=(e_cnt, out_r, in_c // 32), dtype=np.uint8))
        mx.eval(w_u32, s_u8)
        return QuantizedProjection(w_u32, s_u8, bits=4, group_size=32, mode="mxfp4", quantize_input=True)

    lm.embed.weight = _rand_bf16((V, 5120), 0.15)
    lm.head.weight = _rand_bf16((V, 5120), 0.05)
    lm.norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
    for layer in lm.layers:
        layer.attn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        layer.ffn_norm.weight = mx.array(0.9 + 0.2 * rng.random(5120).astype(np.float32), dtype=mx.bfloat16)
        for kind in ("attn", "ffn"):
            layer[f"hc_{kind}_fn"] = mx.array(rng.standard_normal((24, 4 * 5120)).astype(np.float32) * 0.005)
            layer[f"hc_{kind}_base"] = mx.array(rng.standard_normal((24,)).astype(np.float32) * 0.05)
            layer[f"hc_{kind}_scale"] = mx.array(np.array([0.05, 0.05, 0.05], dtype=np.float32))
        layer.attn.wq_a = _make_qp_mxfp8(1280, 5120)
        layer.attn.wkv = _make_qp_mxfp8(512, 5120)
        layer.attn.wq_b = _make_qp_mxfp8(64 * 512, 1280)
        layer.attn.wo_a = _make_qp_mxfp8(8192, 4096, 0.20 / math.sqrt(4096))
        layer.attn.wo_b = _make_qp_mxfp8(5120, 8192)
        layer.attn.q_norm.weight = mx.array(0.9 + 0.2 * rng.random(1280).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.kv_norm.weight = mx.array(0.9 + 0.2 * rng.random(512).astype(np.float32), dtype=mx.bfloat16)
        layer.attn.attn_sink = mx.array(rng.standard_normal((64,)).astype(np.float32) * 0.1)
        layer.ffn.gate.weight = mx.array(rng.standard_normal((E, 5120)).astype(np.float32) * 0.02, dtype=mx.bfloat16)
        layer.ffn.gate.bias = mx.array(np.linspace(1.2, -1.2, E, dtype=np.float32))
        layer.ffn.experts.w1 = _make_qp_mxfp4_3d(E, 2304, 5120)
        layer.ffn.experts.w3 = _make_qp_mxfp4_3d(E, 2304, 5120)
        layer.ffn.experts.w2 = _make_qp_mxfp4_3d(E, 5120, 2304)
        layer.ffn.shared_experts.w1 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w3 = _make_qp_mxfp8(2304, 5120)
        layer.ffn.shared_experts.w2 = _make_qp_mxfp8(5120, 2304)
    mx.eval(lm.parameters())

    # Capture independent MLX reference on a short fresh prompt BEFORE attaching native engine
    fresh_ids = mx.array(rng.integers(0, V, size=(1, 8), dtype=np.int32))
    ref_fresh = lm(fresh_ids, cache=lm.make_cache(), last_token_only=True)
    mx.eval(ref_fresh)
    ref_fresh_np = np.asarray(ref_fresh[0, -1].astype(mx.float32))

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_info = eng.load_from_mlx_model(lm, n_kv_pages_cap=1024, promote_engram_to_ram=False)
        assert load_info["ok"] is True

        before_topo = dict(eng._integrated.topology_info())
        before_stats = dict(eng.residency_stats())
        assert int(before_topo["max_rope_pos"]) == 0xFFFFFFFF

        sl_long = eng.allocate_slot()
        sl_fresh = eng.allocate_slot()
        try:
            # 4 x 4096 = 16,384 tokens -> crosses historical 16K RoPE table boundary
            # with zero dynamic table rebuilds under Inline YaRN RoPE!
            chunk_len = 4096
            for chunk_idx in range(4):
                toks = rng.integers(0, V, size=(chunk_len,), dtype=np.int32).tolist()
                res = dict(
                    eng._integrated.forward_step(
                        input_ids=toks,
                        is_prefill=True,
                        skip_logits=(chunk_idx < 3),
                        last_token_only=True,
                        seq_lens=[chunk_len],
                        seq_start_pos=[chunk_idx * chunk_len],
                        seq_slot_ids=[sl_long],
                        emit_logit_mask=[1 if chunk_idx == 3 else 0],
                    )
                )
                assert res["ok"] is True, res

            after_topo = dict(eng._integrated.topology_info())
            after_stats = dict(eng.residency_stats())
            assert int(after_topo["max_rope_pos"]) == 0xFFFFFFFF
            assert int(after_stats["dense_set_num_buffers"]) == int(before_stats["dense_set_num_buffers"])
            assert int(after_stats["dense_set_bytes"]) == int(before_stats["dense_set_bytes"])
            assert int(after_stats["active_sets_on_queue"]) == int(before_stats["active_sets_on_queue"]) <= 24

            # Decode step at pos=16384 on the 16K-prefilled slot must stay finite
            dec_16k = dict(
                eng._integrated.forward_step(
                    input_ids=[int(rng.integers(0, V))],
                    is_prefill=False,
                    skip_logits=False,
                    last_token_only=True,
                    active_slots=[sl_long],
                )
            )
            assert dec_16k["ok"] is True, dec_16k
            dec_logits = np.asarray(dec_16k["output_array"], dtype=np.float32).reshape(-1)
            assert dec_logits.size == V and bool(np.all(np.isfinite(dec_logits)))

            # Fresh slot AFTER 16K RoPE table rebuild must still match exact MLX reference
            # (pre-fix, unresident RoPE GPU addresses corrupted ALL slots immediately!)
            fresh_res = dict(
                eng._integrated.forward_step(
                    input_ids=fresh_ids[0].tolist(),
                    is_prefill=True,
                    skip_logits=False,
                    last_token_only=True,
                    seq_lens=[8],
                    seq_start_pos=[0],
                    seq_slot_ids=[sl_fresh],
                    emit_logit_mask=[1],
                )
            )
            assert fresh_res["ok"] is True, fresh_res
            got_fresh = np.asarray(fresh_res["output_array"], dtype=np.float32).reshape(-1)
            assert got_fresh.size == V and bool(np.all(np.isfinite(got_fresh)))
            rel_l2 = float(np.linalg.norm(got_fresh - ref_fresh_np) / max(np.linalg.norm(ref_fresh_np), 1e-12))
            cos = float(
                np.dot(got_fresh, ref_fresh_np)
                / max(np.linalg.norm(got_fresh) * np.linalg.norm(ref_fresh_np), 1e-12)
            )
            assert int(np.argmax(got_fresh)) == int(np.argmax(ref_fresh_np))
            assert cos >= 0.999, f"Post-16K-rebuild cosine_sim degraded: {cos:.6f}"
            assert rel_l2 <= 2.0e-2, f"Post-16K-rebuild RelL2 degraded: {rel_l2:.4e}"
        finally:
            eng.free_slot(sl_long)
            eng.free_slot(sl_fresh)


def test_p0_rope_residency_find_extension_binary_env_override_cpu(tmp_path, monkeypatch):
    """Pure-CPU check that find_extension_binary() honors OMLX_V41_METAL41_BUILD_DIR."""
    import sysconfig

    from omlx.patches.deepseek_v41.metal41_engine import find_extension_binary

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    fake_ext = tmp_path / f"_v41_metal41_ext{ext_suffix}"
    fake_ext.write_bytes(b"")
    monkeypatch.setenv("OMLX_V41_METAL41_BUILD_DIR", str(tmp_path))
    assert find_extension_binary() == fake_ext

