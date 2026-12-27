# SPDX-License-Identifier: MIT
"""Apple Silicon / MLX / native-extension TB-1 tests (split from pure-CPU manifest).

Isolated behind top-level ``pytestmark = pytest.mark.gpu`` (directly in module AST body)
so Linux proof-fleet Gate 4 (which lacks ``mlx``, ``transformers``, and built macOS
``_v41_metal41_ext*.so``) defers cleanly without skipping inside the CPU test file.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from omlx.patches.deepseek_v41 import metal41_engine
from omlx.patches.deepseek_v41.config import ModelConfig

pytestmark = pytest.mark.gpu


def _make_stub_mod(
    name: str,
    *,
    pkg_path: list[str] | None = None,
    attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    mod = types.ModuleType(name)
    if pkg_path is not None:
        mod.__dict__["__path__"] = pkg_path
    if attrs:
        mod.__dict__.update(attrs)
    return mod


def test_tb1_loading_and_metal41_init_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise loading.load() TB-1 env/arg wiring & DeepSeekV41Metal41Engine init."""
    mx = pytest.importorskip("mlx.core")
    transformers = pytest.importorskip("transformers")
    _stub_mlx_lm_if_missing(monkeypatch, mx)
    from omlx.patches.deepseek_v41 import loading as v41_loading

    # 1. Exercise real DeepSeekV41Metal41Engine.__init__ & init_integrated_40l_engine
    #    using a pure-CPU stub extension (zero Metal GPU initialization!)
    configured_calls: list[tuple[bool, bool]] = []

    class _FakeInteg:
        def __init__(self, _rt: Any, _root: str) -> None:
            self._ready = False

        def is_ready(self) -> bool:
            return self._ready

        def initialize(self, _cap: int) -> dict[str, Any]:
            self._ready = True
            return {"ok": True}

        def set_engram_mode_hybrid_ssd(self) -> None:
            return None

        def configure_opt_in_moe_k5(self, enabled: bool, allow_sd: bool) -> None:
            configured_calls.append((enabled, allow_sd))

        def init_summary(self) -> dict[str, Any]:
            return {"ok": True}

    class _FakeExt:
        IntegratedForwardEngine = _FakeInteg

        @staticmethod
        def default_device_name() -> str:
            return "stub-cpu"

        class Metal41Runtime:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                return None

            def is_ready(self) -> bool:
                return True

            def init_error(self) -> str:
                return ""

        class StepDispatcher:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                return None

            def is_ready(self) -> bool:
                return True

    monkeypatch.setattr(
        metal41_engine, "load_v41_metal41_extension", lambda **_kw: _FakeExt
    )
    monkeypatch.setattr(
        metal41_engine.DeepSeekV41Metal41Engine,
        "register_shader_file",
        lambda *_a, **_kw: {},
    )
    eng = metal41_engine.DeepSeekV41Metal41Engine(
        engram_posture="disk_stream", archive_dir=None
    )
    try:
        assert eng._opt_in_moe_k5_unnorm is False
        assert eng._opt_in_moe_k5_specdec is False
        eng.configure_opt_in_moe_k5(enabled=True, allow_specdec=True)
        eng.init_integrated_40l_engine(n_kv_pages_cap=64)
        assert configured_calls == [(True, True)]
    finally:
        eng._phase2_executor.shutdown(wait=True)

    # 2. Exercise loading.load() TB-1 env/arg resolution & engine configuration
    ckpt = tmp_path / "mini_v41"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "omlx_deepseek_v41": {"version": 2, "engram_tables": {}},
                "text_config": {
                    "dim": 5120,
                    "n_heads": 64,
                    "head_dim": 512,
                    "num_hidden_layers": 1,
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "vocab_size": 129280,
                },
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    load_calls: list[tuple[bool, bool]] = []

    class _FakeModel:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.language_model = argparse.Namespace(
                _config=config,
                layers=[],
                pipeline_layers=[],
                norm=None,
                head=None,
                set_tokenizer=lambda _t: None,
            )

        def eval(self) -> None:
            return None

        def parameters(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    class _FakeM41Engine:
        def __init__(self, **kw: Any) -> None:
            self._cfg = (False, False)
            self.engram_posture = kw.get("engram_posture", "disk_stream")

        def configure_lossless_ced(self, **_kw: Any) -> None:
            return None

        def configure_opt_in_moe_k5(
            self, *, enabled: bool = False, allow_specdec: bool = False
        ) -> None:
            load_calls.append((enabled, allow_specdec))
            self._cfg = (enabled, allow_specdec)

        def load_checkpoint_option_a(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "layers_loaded": 1,
                "c4_layers": 0,
                "b2_layers": 1,
                "mtp_tensors_skipped": 0,
                "arena_active_sets": 1,
                "total_resident_bytes": 0,
                "elapsed_ms": 1.0,
                "engram_posture": "disk_stream",
            }

        def attach_to_model(self, _m: Any) -> None:
            return None

        def dspark_has_native_mtp(self) -> bool:
            return False

        def close(self) -> None:
            return None

    monkeypatch.setattr(v41_loading, "Model", _FakeModel)
    monkeypatch.setattr(v41_loading, "Processor", lambda *_a: object())
    monkeypatch.setattr(
        transformers.PreTrainedTokenizerFast,
        "from_pretrained",
        staticmethod(lambda _p: argparse.Namespace()),
    )
    monkeypatch.setattr(
        metal41_engine, "DeepSeekV41Metal41Engine", _FakeM41Engine
    )
    monkeypatch.setattr(
        metal41_engine, "find_extension_binary", lambda: Path("/fake.so")
    )
    from omlx.patches.deepseek_v41 import decode_fused as v41_decode_fused
    from omlx.patches.deepseek_v41 import dfly2 as v41_dfly2
    from omlx.patches.deepseek_v41 import indexer_bridge as v41_idx_bridge
    from omlx.patches.deepseek_v41 import moe_expert_tiled as v41_moe_tiled

    monkeypatch.setattr(v41_dfly2, "dfly2_model_path", lambda: None)
    monkeypatch.setattr(v41_decode_fused, "prewarm_m5_ultra_kernels", lambda _c: None)
    monkeypatch.setattr(v41_idx_bridge, "install_w0p1v2_indexer_bridge", lambda: None)
    monkeypatch.setattr(v41_moe_tiled, "repack_v41_weights_tiled", lambda _lm: None)
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_UNNORM", "1")
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_SPECDEC", "1")

    # Force mx.default_device() != mx.cpu branch without touching GPU
    prev_dev = mx.default_device()
    monkeypatch.setattr(mx, "default_device", lambda: "mock-gpu")
    try:
        model, _proc = v41_loading.load(
            ckpt, native_metal41_only=True, engram_ssd_offload=True
        )
        assert model.config.opt_in_moe_k5_unnorm is True
        assert model.config.opt_in_moe_k5_specdec is True
        assert load_calls == [(True, True)]

        model_off, _ = v41_loading.load(
            ckpt,
            native_metal41_only=True,
            engram_ssd_offload=True,
            opt_in_moe_k5_unnorm=False,
            opt_in_moe_k5_specdec=True,
        )
        assert model_off.config.opt_in_moe_k5_unnorm is False
        assert model_off.config.opt_in_moe_k5_specdec is False

        # Non-native_metal41_only engine attach path configures TB-1
        load_calls.clear()
        model_hyb, _ = v41_loading.load(
            ckpt,
            native_metal41_only=False,
            engram_ssd_offload=True,
            opt_in_moe_k5_unnorm=True,
            opt_in_moe_k5_specdec=False,
        )
        assert model_hyb.config.opt_in_moe_k5_unnorm is True
        assert load_calls == [(True, False)]
    finally:
        monkeypatch.setattr(mx, "default_device", lambda: prev_dev)



def test_tb1_pure_cpu_mlx_fused_gate_and_moe_gate_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real hyper_connection.fused_gate_fp32 and language.Gate on mx.cpu."""
    np = pytest.importorskip("numpy")
    mx = pytest.importorskip("mlx.core")
    _stub_mlx_lm_if_missing(monkeypatch, mx)

    from omlx.patches.deepseek_v41 import decode_fused
    from omlx.patches.deepseek_v41 import language as v41_lang
    from omlx.patches.deepseek_v41.hyper_connection import fused_gate_fp32
    from omlx.patches.deepseek_v41.language import Gate

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(7)
        x_np = rng.normal(0.0, 0.5, size=(2, 1, 32)).astype(np.float32)
        w_np = rng.normal(0.0, 0.2, size=(12, 32)).astype(np.float32)
        b_np = rng.normal(0.0, 0.05, size=(12,)).astype(np.float32)
        x = mx.array(x_np, dtype=mx.bfloat16)
        w = mx.array(w_np, dtype=mx.float32)
        b = mx.array(b_np, dtype=mx.float32)

        idx6, wt6 = fused_gate_fp32(
            x,
            w,
            b,
            None,
            None,
            gate_temp=1.0,
            score_func="sqrtsoftplus",
            topk=6,
            norm_topk_prob=True,
            route_scale=1.5,
        )
        idx5, wt5 = fused_gate_fp32(
            x,
            w,
            b,
            None,
            None,
            gate_temp=1.0,
            score_func="sqrtsoftplus",
            topk=5,
            norm_topk_prob=True,
            route_scale=1.5,
            norm_ref_topk=6,
        )
        mx.eval(idx6, wt6, idx5, wt5)
        assert idx5.shape == (2, 1, 5)
        assert wt5.shape == (2, 1, 5)
        assert np.array_equal(np.asarray(idx5), np.asarray(idx6)[..., :5])
        assert np.allclose(
            np.asarray(wt5), np.asarray(wt6)[..., :5], rtol=1e-6, atol=1e-6
        )
        assert np.all(np.sum(np.asarray(wt5), axis=-1) < 1.5)

        cfg = ModelConfig(
            dim=32,
            n_routed_experts=12,
            n_activated_experts=6,
            gate_temp=1.0,
            score_func="sqrtsoftplus",
            norm_topk_prob=True,
            route_scale=1.5,
            opt_in_moe_k5_unnorm=True,
            opt_in_moe_k5_specdec=False,
        )
        gate = Gate(cfg)
        gate.weight = w
        gate.bias = b
        gi_dec, gw_dec = gate(x, None, is_prefill=False, is_verify=False)
        gi_ver, _ = gate(x, None, is_prefill=True, is_verify=True)
        gi_pf, _ = gate(x, None, is_prefill=True, is_verify=False)
        mx.eval(gi_dec, gw_dec, gi_ver, gi_pf)
        assert gi_dec.shape[-1] == 5
        assert gi_ver.shape[-1] == 6
        assert gi_pf.shape[-1] == 6

        # Exact norm_topk_prob=False parity against top-5 slice of topk=6
        idx6_un, wt6_un = fused_gate_fp32(
            x,
            w,
            b,
            None,
            None,
            gate_temp=1.0,
            score_func="sqrtsoftplus",
            topk=6,
            norm_topk_prob=False,
            route_scale=1.5,
        )
        idx5_un, wt5_un = fused_gate_fp32(
            x,
            w,
            b,
            None,
            None,
            gate_temp=1.0,
            score_func="sqrtsoftplus",
            topk=5,
            norm_topk_prob=False,
            route_scale=1.5,
            norm_ref_topk=6,
        )
        mx.eval(idx6_un, wt6_un, idx5_un, wt5_un)
        assert idx5_un.shape[-1] == 5
        assert np.array_equal(np.asarray(idx5_un), np.asarray(idx6_un)[..., :5])
        assert np.array_equal(np.asarray(wt5_un), np.asarray(wt6_un)[..., :5])

        # Also exercise MoE.__call__ forwarding (is_prefill=None from shape[1])
        moe = v41_lang.MoE.__new__(v41_lang.MoE)
        dict.__init__(moe)
        moe.gate = gate
        seen_topk: list[int] = []

        class _StubExperts:
            quantizes_input = False

            def __call__(self, inp, idx, wts, **_kw):
                _ = wts
                seen_topk.append(int(idx.shape[-1]))
                return mx.zeros((*idx.shape, 1, int(inp.shape[-1])), dtype=mx.bfloat16)

        class _StubShared:
            quantizes_input = False

            def __call__(self, inp, **_kw):
                return mx.zeros_like(inp)

        moe.experts = _StubExperts()
        moe.shared_experts = _StubShared()
        moe._a8_min_tokens = None
        mx.eval(moe(x, None))  # T=1 => R=1 decode => k=5
        mx.eval(
            moe(mx.concatenate([x, x], axis=1), None, is_verify=False)
        )  # T=2 => k=6
        assert seen_topk == [5, 6]

        # decode_fused.supported() and _stages_decode_fused() MUST fail closed
        fake_blk = argparse.Namespace(_fused_decode_ok=True)
        assert decode_fused.supported(fake_blk, cfg) is False
        cfg_off = ModelConfig(opt_in_moe_k5_unnorm=False)
        assert decode_fused.supported(fake_blk, cfg_off) is True

        class _StubLM(v41_lang.LanguageModel):
            def __init__(self, lm_cfg: Any, stub_layer: Any) -> None:
                dict.__init__(self)
                self._config = lm_cfg
                self._fused_stages = True
                self._hasher = None
                self.pipeline_size = 1
                self.pipeline_rank = 0
                self.start_idx = 0
                self.layers = [stub_layer]
                self.embed = lambda ids: mx.zeros((*ids.shape, 4), dtype=mx.bfloat16)
                self.norm = lambda t: t
                self.head = lambda t: mx.zeros((*t.shape[:-1], 8), dtype=mx.float32)

            def _stage(self) -> list[tuple[int, Any]]:
                return [(0, self.layers[0])]

            def _capture_targets(self) -> tuple[int, ...]:
                return ()

            def _resolve_lossless_ced_plan(self, **_kw: Any) -> dict[str, Any]:
                return {"active": False}

            def _next_engram(self, _stage: Any, _idx: int) -> None:
                return None

            def _safe_last_token_only(self, **_kw: Any) -> bool:
                return False

            def _stage_output(
                self,
                h: Any,
                pre: Any,
                skip_logits: bool,
                *,
                return_final_hidden: bool = False,
            ) -> Any:
                out = mx.zeros((h.shape[0], h.shape[1], 8), dtype=mx.float32)
                return (out, h) if return_final_hidden else out

        lm_seen: list[tuple[bool | None, bool]] = []

        class _StubLayer(dict[str, Any]):
            _tensor_group = None

            def __call__(
                self,
                h: Any,
                pre: Any,
                *_a: Any,
                is_prefill: bool | None = None,
                is_verify: bool = False,
                **_kw: Any,
            ) -> tuple[Any, Any]:
                lm_seen.append((is_prefill, is_verify))
                return h, pre

        _stub_layer = _StubLayer()

        lm_stub = _StubLM(cfg, _stub_layer)
        assert lm_stub._stages_decode_fused() is False
        lm_stub._config = cfg_off
        assert lm_stub._stages_decode_fused() is True
        lm_stub._config = ModelConfig(
            dim=4,
            vocab_size=8,
            n_layers=1,
            hc_mult=2,
            compress_ratios=(0,),
            kv_source_layers=(),
            index_source_layers=(),
            engram_layer_ids=(),
            opt_in_moe_k5_unnorm=True,
        )

        class _StubCache:
            def __init__(self, sz: int, pending: Any = None) -> None:
                self._sz = sz
                self._pending = pending
                self._mtp_verify_state: Any = None
                self.compress_ratio = 0
                self.buf: dict[int, Any] = {
                    k: mx.zeros((1, 0), dtype=mx.int64) for k in range(1, 7)
                }

            def __getitem__(self, k: int) -> Any:
                return self.buf.get(k)

            def __setitem__(self, k: int, v: Any) -> None:
                self.buf[k] = v

            def make_mask(self, _n: int) -> None:
                return None

            def extract(self, _row: int) -> _StubCache:
                return self

            def size(self) -> int:
                return self._sz

            def empty(self) -> bool:
                return self._sz == 0

            def has_pending(self) -> bool:
                return self._pending is not None

            def pending(self) -> Any:
                return self._pending

            def set_pending(self, val: Any) -> None:
                self._pending = val

            def merge(self, _rows: Any) -> None:
                return None

            def adopt_rows(self, _rows: Any) -> None:
                return None

            def advance(self, _n: int) -> None:
                return None

        # Exercise _replay_decoder (always is_prefill=True, is_verify=False)
        rc_mid = _StubCache(
            2,
            pending=(
                mx.zeros((1, 1, 2, 4), dtype=mx.bfloat16),
                mx.ones((1, 1, 2), dtype=mx.float32),
                None,
                None,
            ),
        )
        lm_stub._replay_decoder([rc_mid, _StubCache(2)], [(0, _stub_layer), (1, _stub_layer)], 0)
        assert lm_seen[-1] == (True, False)

        # Exercise LanguageModel._forward general path: 1-tok prefill, 1-tok decode, 1-tok verify
        lm_seen.clear()
        monkeypatch.setattr(v41_lang, "w0p3v2_supported", lambda *_a, **_kw: False)
        mx.eval(lm_stub._forward(mx.array([[5]], dtype=mx.int32), [_StubCache(0)]))
        mx.eval(lm_stub._forward(mx.array([[5]], dtype=mx.int32), [_StubCache(1)]))
        mx.eval(
            lm_stub._forward(
                mx.array([[5]], dtype=mx.int32),
                [_StubCache(1)],
                mtp_verify_states=[object()],
            )
        )
        assert lm_seen == [(True, False), (False, False), (True, True)]

        # Block.__call__ forwards explicit is_prefill / is_verify (no T==1 leak)
        forwarded: list[tuple[bool | None, bool]] = []

        class _StubNorm:
            def __init__(self) -> None:
                self.weight = mx.ones((4,), dtype=mx.float32)
                self.eps = 1e-6

        class _StubAttn:
            wq_a = None
            wkv = None

            def __call__(self, inp, *_a, **_kw):
                return inp

        class _StubFFN:
            quantizes_input = False

            def __init__(self) -> None:
                self.experts = argparse.Namespace(quantizes_input=False)
                self.shared_experts = argparse.Namespace(quantizes_input=False)

            def __call__(
                self,
                inp,
                _mask,
                *,
                x_quantized=None,
                is_prefill: bool | None = None,
                is_verify: bool = False,
            ):
                _ = x_quantized
                forwarded.append((is_prefill, is_verify))
                return mx.zeros_like(inp)

        class _StubBlock(v41_lang.Block):
            def sum_ranks(self, tensor: Any) -> Any:
                return tensor

        blk = _StubBlock.__new__(_StubBlock)
        dict.__init__(blk)
        blk._config = ModelConfig(
            dim=4,
            hc_mult=2,
            hc_sinkhorn_iters=1,
            hc_eps=1e-6,
            opt_in_moe_k5_unnorm=True,
        )
        blk._layer_idx = 0
        blk.attn = _StubAttn()
        blk.ffn = _StubFFN()
        blk.attn_norm = _StubNorm()
        blk.ffn_norm = _StubNorm()
        blk.hc_attn_fn = mx.zeros((8, 8), dtype=mx.float32)
        blk.hc_attn_scale = mx.zeros((3,), dtype=mx.float32)
        blk.hc_attn_base = mx.zeros((8,), dtype=mx.float32)
        blk.hc_ffn_fn = mx.zeros((8, 8), dtype=mx.float32)
        blk.hc_ffn_scale = mx.zeros((3,), dtype=mx.float32)
        blk.hc_ffn_base = mx.zeros((8,), dtype=mx.float32)
        blk._fused_decode_ok = True

        h1 = mx.zeros((1, 1, 2, 4), dtype=mx.bfloat16)
        pre1 = mx.ones((1, 1, 2), dtype=mx.float32)
        # 1-token prefill must stay is_prefill=True even though h.shape[1] == 1
        mx.eval(*blk(h1, pre1, [None, None], {}, 0, None, is_prefill=True, is_verify=False))
        # 1-token decode stays is_prefill=False
        mx.eval(*blk(h1, pre1, [None, None], {}, 1, None, is_prefill=False, is_verify=False))

        # Test w0p3v2 branches (both h.shape[1] < 2 after post_attn_keep_tail=1 and h.shape[1] == 2)
        monkeypatch.setattr(v41_lang, "w0p3v2_supported", lambda *_a, **_kw: True)
        monkeypatch.setattr(
            v41_lang,
            "mhc_w0p3v2_fused_step",
            lambda h, *_a, **_kw: (
                h,
                mx.ones(h.shape[:-1], dtype=mx.float32),
                mx.ones(h.shape[:-1], dtype=mx.float32),
                mx.ones(h.shape[:-2] + (h.shape[-2], h.shape[-2]), dtype=mx.float32),
                h[:, :, 0, :],
                None,
            ),
        )
        h2 = mx.zeros((1, 2, 2, 4), dtype=mx.bfloat16)
        pre2 = mx.ones((1, 2, 2), dtype=mx.float32)
        mx.eval(
            *blk(
                h2,
                pre2,
                [None, None],
                {},
                0,
                None,
                use_w0p3v2=True,
                post_attn_keep_tail=1,
                is_prefill=True,
                is_verify=False,
            )
        )
        mx.eval(
            *blk(
                h2,
                pre2,
                [None, None],
                {},
                0,
                None,
                use_w0p3v2=True,
                is_prefill=True,
                is_verify=True,
            )
        )
        assert forwarded == [
            (True, False),
            (False, False),
            (True, False),
            (True, True),
        ]
    finally:
        mx.set_default_device(prev_dev)



def test_native_ext_resolve_moe_topk_routing_if_built() -> None:
    """When _v41_metal41_ext is built, test real resolve_moe_topk_routing (0 GPU)."""
    if metal41_engine.find_extension_binary() is None:
        pytest.skip("_v41_metal41_ext not built in this environment")
    ext = metal41_engine.load_v41_metal41_extension()
    if not hasattr(ext, "resolve_moe_topk_routing"):
        pytest.skip("_v41_metal41_ext predates TB-1 build")

    assert ext.resolve_moe_topk_routing(6, False, False, False, False) == {
        "emit_topk": 6,
        "norm_ref_topk": 0,
        "tb1_active": False,
    }
    assert ext.resolve_moe_topk_routing(6, False, False, True, False) == {
        "emit_topk": 5,
        "norm_ref_topk": 6,
        "tb1_active": True,
    }
    assert ext.resolve_moe_topk_routing(6, False, True, True, False) == {
        "emit_topk": 6,
        "norm_ref_topk": 0,
        "tb1_active": False,
    }
    assert ext.resolve_moe_topk_routing(6, False, True, True, True) == {
        "emit_topk": 5,
        "norm_ref_topk": 6,
        "tb1_active": True,
    }
    assert ext.resolve_moe_topk_routing(6, True, True, True, False) == {
        "emit_topk": 6,
        "norm_ref_topk": 0,
        "tb1_active": False,
    }
    assert ext.resolve_moe_topk_routing(6, True, True, True, True) == {
        "emit_topk": 5,
        "norm_ref_topk": 6,
        "tb1_active": True,
    }
    assert ext.resolve_moe_topk_routing(6, True, False, True, True) == {
        "emit_topk": 6,
        "norm_ref_topk": 0,
        "tb1_active": False,
    }



def test_tb1_all_nan_logits_cpu_bounds() -> None:
    """All-NaN logits stay in-bounds [0, n_experts) on pure-CPU MLX fused_gate_fp32."""
    mx = pytest.importorskip("mlx.core")
    from omlx.patches.deepseek_v41.hyper_connection import fused_gate_fp32

    with mx.stream(mx.cpu):
        old_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            x = mx.full((1, 1, 32), float("nan"), dtype=mx.bfloat16)
            w = mx.zeros((16, 32), dtype=mx.float32)
            b = mx.zeros((16,), dtype=mx.float32)
            idx, wt = fused_gate_fp32(
                x,
                w,
                b,
                None,
                None,
                gate_temp=1.0,
                score_func="softmax",
                topk=5,
                norm_topk_prob=True,
                route_scale=1.5,
                norm_ref_topk=6,
            )
            mx.eval(idx, wt)
            assert idx.shape == (1, 1, 5)
            idx_list = idx.tolist()[0][0]
            assert idx_list == [0, 1, 2, 3, 4]
            assert all(0 <= int(e) < 16 for e in idx_list)
            assert wt.shape == (1, 1, 5)
            assert wt.dtype == mx.float32
            wt_list = wt.tolist()[0][0]
            assert len(wt_list) == 5
            assert all(math.isnan(float(v)) for v in wt_list)
        finally:
            mx.set_default_device(old_dev)



def _stub_mlx_lm_if_missing(
    monkeypatch: pytest.MonkeyPatch,
    mx: types.ModuleType,
) -> None:
    """Install minimal pure-MLX mlx_lm stubs only when mlx_lm is absent (e.g. macbook ci-venv)."""
    try:
        has_mlx_lm = importlib.util.find_spec("mlx_lm") is not None
    except ModuleNotFoundError:
        has_mlx_lm = False
    if has_mlx_lm:
        return

    def _stub_swiglu(a, b):
        nn = mx.__dict__.get("sigmoid")
        if callable(nn):
            return (a * nn(a)) * b
        return a

    class _StubPipelineMixin:
        pipeline_rank = 0
        pipeline_size = 1

    class _StubGenBatch:
        _step = staticmethod(lambda *_a, **_kw: None)
        filter = staticmethod(lambda *_a, **_kw: None)

    class _StubPPB:
        split = staticmethod(lambda *_a, **_kw: None)
        prompt = staticmethod(lambda *_a, **_kw: None)

    class _StubStopSequences:
        pass

    class _StubKVCache:
        extract_cache = staticmethod(lambda *_a, **_kw: None)

    monkeypatch.setitem(sys.modules, "mlx_lm", _make_stub_mod("mlx_lm", pkg_path=[]))
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.generate",
        _make_stub_mod(
            "mlx_lm.generate",
            attrs={
                "wired_limit": lambda *_a, **_kw: contextlib.nullcontext(),
                "generation_stream": None,
                "_merge_caches": lambda *_a, **_kw: None,
                "BatchGenerator": _StubKVCache,
                "GenerationBatch": _StubGenBatch,
                "PromptProcessingBatch": _StubPPB,
                "StopSequences": _StubStopSequences,
            },
        ),
    )
    monkeypatch.setitem(
        sys.modules, "mlx_lm.models", _make_stub_mod("mlx_lm.models", pkg_path=[])
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.activations",
        _make_stub_mod("mlx_lm.models.activations", attrs={"swiglu": _stub_swiglu}),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.base",
        _make_stub_mod("mlx_lm.models.base", attrs={"BaseModelArgs": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.cache",
        _make_stub_mod(
            "mlx_lm.models.cache",
            attrs={
                "ArraysCache": _StubKVCache,
                "KVCache": _StubKVCache,
                "BatchKVCache": _StubKVCache,
                "RotatingKVCache": _StubKVCache,
                "ChunkedKVCache": _StubKVCache,
                "CacheList": _StubKVCache,
                "dynamic_roll": lambda *_a, **_kw: None,
                "make_prompt_cache": lambda *_a, **_kw: [],
            },
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.pipeline",
        _make_stub_mod(
            "mlx_lm.models.pipeline", attrs={"PipelineMixin": _StubPipelineMixin}
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.rope_utils",
        _make_stub_mod(
            "mlx_lm.models.rope_utils",
            attrs={"initialize_rope": lambda *_a, **_kw: None},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.utils",
        _make_stub_mod("mlx_lm.utils"),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.models.switch_layers",
        _make_stub_mod(
            "mlx_lm.models.switch_layers",
            attrs={
                "SwitchLinear": object,
                "SwitchGLU": object,
                "_gather_sort": lambda *_a, **_kw: None,
                "_scatter_unsort": lambda *_a, **_kw: None,
            },
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.sample_utils",
        _make_stub_mod(
            "mlx_lm.sample_utils",
            attrs={"make_logits_processors": lambda *_a, **_kw: []},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_lm.tokenizer_utils",
        _make_stub_mod("mlx_lm.tokenizer_utils", attrs={"_byte_decoder": {}}),
    )
    try:
        has_mlx_vlm = importlib.util.find_spec("mlx_vlm") is not None
    except ModuleNotFoundError:
        has_mlx_vlm = False
    if not has_mlx_vlm:
        monkeypatch.setitem(
            sys.modules, "mlx_vlm", _make_stub_mod("mlx_vlm", pkg_path=[])
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.models",
            _make_stub_mod("mlx_vlm.models", pkg_path=[]),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.models.base",
            _make_stub_mod(
                "mlx_vlm.models.base", attrs={"InputEmbeddingsFeatures": object}
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.models.cache",
            _make_stub_mod(
                "mlx_vlm.models.cache",
                attrs={
                    "ArraysCache": _StubKVCache,
                    "BatchKVCache": _StubKVCache,
                    "CacheList": _StubKVCache,
                    "ChunkedKVCache": _StubKVCache,
                    "KVCache": _StubKVCache,
                    "RotatingKVCache": _StubKVCache,
                },
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative",
            _make_stub_mod(
                "mlx_vlm.speculative",
                pkg_path=[],
                attrs={"load_drafter": lambda *_a, **_kw: None},
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative.common",
            _make_stub_mod(
                "mlx_vlm.speculative.common", attrs={"generation_stream": None}
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative.mtp",
            _make_stub_mod(
                "mlx_vlm.speculative.mtp",
                attrs={"_buffer_mtp_target_cache": lambda *_a, **_kw: None},
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative.utils",
            _make_stub_mod(
                "mlx_vlm.speculative.utils",
                attrs={
                    "_mtp_rounds": lambda *_a, **_kw: None,
                    "_mtp_rounds_batch": lambda *_a, **_kw: None,
                },
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative.ops",
            _make_stub_mod("mlx_vlm.speculative.ops", pkg_path=[]),
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.speculative.ops.linear",
            _make_stub_mod(
                "mlx_vlm.speculative.ops.linear",
                attrs={"_target_verify_linear": lambda *_a, **_kw: None},
            ),
        )

