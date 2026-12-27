# SPDX-License-Identifier: MIT
"""Comprehensive pure-CPU unit tests for NP-12:
  1. All 10 VisionFeatureSSDCache ABI fixes for deepseek_v41 (incl. image_mask forwarding for DeepSeek V4.1 vision callers)
  2. 100%-ANE M2_c4_fixed branchless RMSNorm, activations, host 2D RoPE (Anemll#60),
     per-op per-row s_W + runtime ||X_sc||_inf<=128, MIL 1.3 generation, Dual-ANE
     per-die async executor (off _mlx_executor), and Dual-Regime S_max_ane policy.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import queue
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

import omlx
from omlx.cache import vision_feature_cache as vfc_mod
from omlx.cache.vision_feature_cache import (
    VisionFeatureSSDCache,
    _composite_key,
)
from omlx.custom_kernels.quant_matmul import ane as ane_mod
from omlx.engine.vlm import (
    VLM_LANGUAGE_PROMPT_KWARGS,
    VLMBatchedEngine,
)
from omlx.patches.deepseek_v41 import ane_vit as ane_vit_mod
from omlx.patches.deepseek_v41.ane_vit import (
    S_MAX_ANE_DENSE_16H,
    S_MAX_ANE_FUSED_CEILING,
    VISION_BACKEND_ANE_M2,
    VISION_BACKEND_GPU_BF16,
    AneViTRoutingPolicy,
    AneWeightBlob,
    DualAneVisionExecutor,
    ane_prescaled_linear_fp16,
    ane_sdpa_max_shifted_fp16,
    apply_rotary_ane_fp16,
    build_m2_c4_fixed_aligner_mil,
    build_m2_c4_fixed_block_mil,
    build_m2_c4_fixed_final_norm_mil,
    build_m2_c4_fixed_patch_embed_mil,
    compute_host_2d_rope_cos_sin_fp16,
    gelu_ane_fp16_safe,
    pow2_shift_for_bound,
    prescale_weight_rows_pow2,
    rms_norm_m2_c4_fixed,
    run_m2_c4_fixed_vit_aligner_cpu_ref,
    silu_ane_fp16_safe,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.model import Model
from omlx.patches.deepseek_v41.processing import (
    Processor,
    image_patches,
    plan_image_grid,
)
from omlx.utils.image import (
    compute_image_hash,
    compute_per_image_hashes,
    image_hash_prefixes,
    vision_config_hash,
)


# Pure-CPU mlx+numpy+PIL unit tests (intended for ci/apple_cpu_unit_tests.json).
# Runs strictly on mx.cpu with zero Metal GPU or ANE hardware execution.
@pytest.fixture(autouse=True)
def _force_mlx_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_v41_config(**overrides: Any) -> ModelConfig:
    base: dict[str, Any] = dict(
        vocab_size=256,
        dim=32,
        moe_inter_dim=32,
        n_layers=1,
        n_mtp_layers=0,
        n_heads=4,
        head_dim=32,
        rope_head_dim=8,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=16,
        n_routed_experts=2,
        n_activated_experts=1,
        compress_ratios=(0,),
        kv_source_layers=(),
        index_source_layers=(),
        vision_n_layers=1,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_patch_size=14,
        vision_downsample_ratio=2,
        vision_max_n_token=1024,
        vision_min_pixels=28 * 28,
        vision_max_wh_ratio=None,
        image_token_id=250,
    )
    base.update(overrides)
    return ModelConfig(**base)


class _NotifyingPendingKeySet(set[Any]):
    """Set wrapper that wakes Condition waiters whenever a pending write key clears."""

    def __init__(self, initial: set[Any], cond: threading.Condition) -> None:
        super().__init__(initial)
        self.cond = cond

    def discard(self, element: object) -> None:
        super().discard(element)
        self.cond.notify_all()


def _attach_pending_write_monitor(
    cache: VisionFeatureSSDCache,
) -> threading.Condition:
    with cache._pending_lock:
        current = cache._pending_write_keys
        if isinstance(current, _NotifyingPendingKeySet):
            return current.cond
        cond = threading.Condition(cache._pending_lock)
        cache._pending_write_keys = _NotifyingPendingKeySet(current, cond)
        return cond


def _wait_pending_writes(
    cache: VisionFeatureSSDCache,
    predicate: Any = None,
    timeout: float = 5.0,
) -> bool:
    cond = _attach_pending_write_monitor(cache)
    deadline = time.monotonic() + timeout
    with cond:
        while (
            cache._pending_write_keys
            or cache._pending_overwrite_requests
            or (predicate is not None and not predicate())
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            cond.wait(timeout=remaining)
    return True


def _make_v41_model_with_nonzero_weights(cfg: ModelConfig) -> Model:
    model = Model(cfg)
    rng = np.random.default_rng(1214)

    def _fill_linear(lin, scale=0.2):
        lin.weight = mx.array(
            rng.normal(0.0, scale, lin.weight.shape).astype(np.float32)
        ).astype(mx.bfloat16)
        if "bias" in lin:
            lin.bias = mx.array(
                rng.normal(0.0, scale * 0.5, lin.bias.shape).astype(np.float32)
            ).astype(mx.bfloat16)

    _fill_linear(model.vision.patch_embed.proj, 0.25)
    for blk in model.vision.blocks:
        blk.norm1.weight = mx.ones(blk.norm1.weight.shape, dtype=mx.bfloat16)
        _fill_linear(blk.attn.wqkv, 0.2)
        _fill_linear(blk.attn.wo, 0.2)
        blk.norm2.weight = mx.ones(blk.norm2.weight.shape, dtype=mx.bfloat16)
        _fill_linear(blk.ffn.w1, 0.2)
        _fill_linear(blk.ffn.w2, 0.2)
    model.vision.norm.weight = mx.ones(model.vision.norm.weight.shape, dtype=mx.bfloat16)
    _fill_linear(model.aligner.w1, 0.2)
    _fill_linear(model.aligner.w2, 0.2)
    model.image_start = mx.full((cfg.dim,), 0.5, dtype=mx.bfloat16)
    model.image_newline = mx.full((cfg.dim,), -0.5, dtype=mx.bfloat16)
    model.image_end = mx.full((cfg.dim,), 0.25, dtype=mx.bfloat16)
    mx.eval(model.parameters())
    return model


class _FakeV41Tokenizer:
    def __init__(self, image_token_id: int = 250):
        self.image_token_id = image_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for tok_word in text.split(" "):
            if tok_word == "<image>":
                out.append(self.image_token_id)
            elif tok_word:
                out.append(10 + (sum(ord(c) for c in tok_word) % 100))
        return out

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        **_kw: Any,
    ) -> str:
        return " ".join(
            m["content"]
            if isinstance(m["content"], str)
            else " ".join(
                "<image>" if p.get("type") == "image" else p.get("text", "")
                for p in m["content"]
            )
            for m in messages
        )


# ============================================================================
# Part 1: All 10 VisionFeatureSSDCache ABI Fixes for deepseek_v41
# ============================================================================


def test_abi_fix_1_2_7_encode_images_cached_splice_and_pixel_values_none():
    """ABI #1 (encode_images), #2 (cached_image_features splice), #7 (pixel_values=None)."""
    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    it = cfg.image_token_id

    img0 = Image.new("RGB", (28, 28), (100, 120, 140))
    img1 = Image.new("RGB", (28, 56), (40, 200, 80))
    p0, h0, w0, k0 = image_patches(img0, cfg)
    p1, h1, w1, k1 = image_patches(img1, cfg)
    pv = mx.concatenate([p0, p1], axis=0)
    grids = [(h0, w0), (h1, w1)]
    ids_list = [5] + [it] * len(k0) + [7] + [it] * len(k1) + [9]
    spans = [(1, len(k0)), (2 + len(k0), len(k1))]
    types = [k0, k1]
    input_ids = mx.array([ids_list], dtype=mx.int32)

    # Uncached reference path
    ref_emb = model.get_input_embeddings(
        input_ids, pv, image_grids=grids, image_spans=spans, image_types=types
    )
    mx.eval(ref_emb.inputs_embeds)

    # ABI #1: encode_images returns per-image aligned tensors
    encoded = model.encode_images(pv, image_grids=grids)
    assert len(encoded) == 2
    assert int(encoded[0].shape[0]) == k0.count(1)
    assert int(encoded[1].shape[0]) == k1.count(1)
    mx.eval(*encoded)

    # ABI #2 & #7: pixel_values=None + cached_image_features splices bit-exact without calling ViT!
    with patch.object(model, "vision", side_effect=AssertionError("ViT must not run on cache hit")):
        cached_emb_list = model.get_input_embeddings(
            input_ids,
            pixel_values=None,
            image_grids=grids,
            image_spans=spans,
            image_types=types,
            cached_image_features=encoded,
        )
        cached_emb_flat = model.get_input_embeddings(
            input_ids,
            pixel_values=None,
            image_grids=grids,
            image_spans=spans,
            image_types=types,
            cached_image_features=mx.concatenate(encoded, axis=0),
        )
    mx.eval(cached_emb_list.inputs_embeds, cached_emb_flat.inputs_embeds)
    assert mx.array_equal(ref_emb.inputs_embeds, cached_emb_list.inputs_embeds)
    assert mx.array_equal(ref_emb.inputs_embeds, cached_emb_flat.inputs_embeds)

    # Still raises ValueError when BOTH pixel_values and cached_image_features are None
    with pytest.raises(ValueError, match="Missing pixels"):
        model.get_input_embeddings(
            input_ids, pixel_values=None, image_grids=grids, image_spans=spans, image_types=types
        )

    # Model.__call__ with pixel_values=None + cached_image_features forwards image_mask!
    captured = {}

    def _spy_lm(ids, cache=None, inputs_embeds=None, **kw):
        captured["inputs_embeds"] = inputs_embeds
        captured["image_mask"] = kw.get("image_mask")
        return mx.zeros((1, int(ids.shape[1]), cfg.vocab_size))

    model.language_model = _spy_lm
    model.language_model.embed = lambda ids: mx.zeros((1, int(ids.shape[1]), cfg.dim), dtype=mx.bfloat16)
    out = model(
        input_ids,
        pixel_values=None,
        image_grids=grids,
        image_spans=spans,
        image_types=types,
        cached_image_features=encoded,
    )
    mx.eval(out)
    assert captured["inputs_embeds"] is not None
    assert captured["image_mask"] is not None
    assert captured["image_mask"][0].tolist() == [t == it for t in ids_list]


def test_abi_fix_3_4_8_10_vlm_engine_grid_delimiter_partial_hit_and_image_mask():
    """ABI #3 (image_grids adapter), #4 (nh*nw delimiter count), #8 (partial hit + no None overwrite), #10 (image_mask)."""
    assert "image_mask" in VLM_LANGUAGE_PROMPT_KWARGS

    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=16, min_rms=1e-4)
    try:
        eng: Any = VLMBatchedEngine.__new__(VLMBatchedEngine)
        eng._vlm_model = model
        eng._model_name = "deepseek-v41-test"
        eng._vision_cache = cache
        eng._vision_cache_enabled = True
        eng._processor = SimpleNamespace(tokenizer=_FakeV41Tokenizer(cfg.image_token_id))

        img0 = Image.new("RGB", (28, 28), (90, 140, 210))
        img1 = Image.new("RGB", (28, 56), (200, 60, 110))
        p0, h0, w0, k0 = image_patches(img0, cfg)
        p1, h1, w1, k1 = image_patches(img1, cfg)
        pv = mx.concatenate([p0, p1], axis=0)
        grids = [(h0, w0), (h1, w1)]
        it = cfg.image_token_id
        ids_list = [11] + [it] * len(k0) + [12] + [it] * len(k1) + [13]
        input_ids = mx.array([ids_list], dtype=mx.int32)
        extras = {
            "image_grids": grids,
            "image_spans": [(1, len(k0)), (2 + len(k0), len(k1))],
            "image_types": [k0, k1],
            "image_mask": input_ids == it,
        }

        # ABI #10: _language_prompt_kwargs preserves image_mask for DeepSeek V4.1 gate.bias_vl
        lang_kw = VLMBatchedEngine._language_prompt_kwargs(extras)
        assert "image_mask" in lang_kw

        # ABI #4: _expected_vision_feature_token_count counts nh*nw (kind==1), NOT delimiter-inflated nh*(nw+1)+2!
        total_it = eng._image_token_count(input_ids)
        feat_count = eng._expected_vision_feature_token_count(input_ids, extras)
        assert total_it == len(k0) + len(k1)
        assert feat_count == k0.count(1) + k1.count(1)
        assert feat_count < total_it

        # ABI #1 + #3: _compute_vision_features & _split_vision_features work with image_grids!
        all_feats = eng._compute_vision_features(pv, extras)
        mx.eval(all_feats)
        assert eng._vision_features_match_image_tokens(all_feats, feat_count)
        split = eng._split_vision_features(all_feats, 2, extras)
        assert split is not None and len(split) == 2
        assert int(split[0].shape[0]) == k0.count(1)
        assert int(split[1].shape[0]) == k1.count(1)

        # ABI #8: partial hit encodes ONLY the missing image!
        per_hashes = compute_per_image_hashes([img0, img1], vision_config=cfg)
        cache_kw = eng._deepseek_v41_vision_cache_kwargs(grids)
        cache.put(per_hashes[0], eng._model_name, split[0], grid=[1, h0, w0], **cache_kw)

        encode_calls = []
        orig_encode = model.encode_images

        def _spy_encode(pv_in, **kw):
            encode_calls.append(kw.get("image_grids"))
            return orig_encode(pv_in, **kw)

        with patch.object(model, "encode_images", side_effect=_spy_encode):
            partial = eng._encode_missing_vision_features(
                pv,
                extras,
                [cache.get(per_hashes[0], eng._model_name, **cache_kw), None],
                per_hashes,
                feat_count,
                cache_kwargs=cache_kw,
            )
        assert partial is not None
        assert encode_calls == [[(h1, w1)]]
        assert mx.allclose(partial, all_feats, atol=1e-4)
        # Missing image was stored with 3-tuple [1, h1, w1] grid!
        assert cache.get_grid(
            per_hashes[1], eng._model_name, numerics=cache_kw["numerics"]
        ) == [1, h1, w1]

        # ABI #7 + #3 + #10: processor-free fast path returns pixel_values=None + cached_image_features + image_mask!
        with patch.object(model, "encode_images", side_effect=AssertionError("all-hit fast path must not encode")):
            fast = eng._try_build_cached_vision_inputs("hi <image> mid <image> bye", [img0, img1])
        assert fast is not None
        assert fast["pixel_values"] is None
        assert fast["image_grids"] == grids
        assert "image_mask" in fast
        assert int(fast["cached_image_features"].shape[0]) == feat_count
    finally:
        cache.close()


def test_abi_fix_5_6_9_numerics_isolation_norm_guard_config_hash_and_stale_overwrite(tmp_path: Path):
    """ABI #5 (per-call #numerics=), #6 (finite 0.0 guard), #9 (vision_* config hash + stale SSD overwrite + [1,h,w])."""
    img = Image.new("RGB", (64, 64), (127, 127, 127))
    cfg_a = _tiny_v41_config(vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=1024)
    cfg_b = _tiny_v41_config(vision_patch_size=14, vision_downsample_ratio=2, vision_max_n_token=1024)
    cfg_c = _tiny_v41_config(vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=512)

    # ABI #9: vision_* config hash rotates on geometry changes
    assert vision_config_hash(cfg_a) != vision_config_hash(cfg_b)
    assert vision_config_hash(cfg_a) != vision_config_hash(cfg_c)
    assert compute_per_image_hashes([img], vision_config=cfg_a) != compute_per_image_hashes(
        [img], vision_config=cfg_b
    )
    assert compute_image_hash([img], vision_config=cfg_a) != compute_image_hash(
        [img], vision_config=cfg_b
    )

    cache_dir = tmp_path / "vc_np12"
    cache = VisionFeatureSSDCache(cache_dir=cache_dir, max_memory_entries=8, min_rms=1e-4)
    _attach_pending_write_monitor(cache)
    try:
        f_gpu = mx.full((4, 32), 1.5, dtype=mx.bfloat16)
        f_ane = mx.full((4, 32), -2.0, dtype=mx.bfloat16)
        f_zero = mx.zeros((4, 32), dtype=mx.bfloat16)
        mx.eval(f_gpu, f_ane, f_zero)

        # ABI #6: finite all-zero collapsed tensor is REJECTED by put()!
        cache.put("img0", "m", f_zero, grid=[1, 4, 4], numerics="ane_fp16_m2_v1")
        assert cache.get("img0", "m", numerics="ane_fp16_m2_v1") is None

        # ABI #5: per-call #numerics= cleanly isolates gpu_bf16 vs ane_fp16_m2_v1!
        cache.put("img0", "m", f_gpu, grid=[1, 4, 4], numerics="gpu_bf16")
        cache.put("img0", "m", f_ane, grid=[1, 4, 4], numerics="ane_fp16_m2_v1")
        assert _wait_pending_writes(cache)

        got_gpu = cache.get("img0", "m", numerics="gpu_bf16")
        got_ane = cache.get("img0", "m", numerics="ane_fp16_m2_v1")
        assert got_gpu is not None and got_ane is not None
        assert float(got_gpu[0, 0].item()) == pytest.approx(1.5, abs=1e-2)
        assert float(got_ane[0, 0].item()) == pytest.approx(-2.0, abs=1e-2)

        # ABI #9: stale SSD entry without grid is overwritten atomically when grid is supplied!
        cache.put("img_stale", "m", f_gpu, grid=None, numerics="gpu_bf16")
        assert _wait_pending_writes(cache)
        assert cache.get_grid("img_stale", "m", numerics="gpu_bf16") is None

        f_fresh = mx.full((4, 32), 3.25, dtype=mx.bfloat16)
        mx.eval(f_fresh)
        cache.put("img_stale", "m", f_fresh, grid=[1, 4, 4], numerics="gpu_bf16")
        assert _wait_pending_writes(cache)
    finally:
        cache.close()

    # Reopen from SSD: both backends AND upgraded grid + overwritten values survive restart!
    reopened = VisionFeatureSSDCache(cache_dir=cache_dir, max_memory_entries=8, min_rms=1e-4)
    try:
        r_gpu = reopened.get("img0", "m", numerics="gpu_bf16")
        r_ane = reopened.get("img0", "m", numerics="ane_fp16_m2_v1")
        assert r_gpu is not None and float(r_gpu[0, 0].item()) == pytest.approx(1.5, abs=1e-2)
        assert r_ane is not None and float(r_ane[0, 0].item()) == pytest.approx(-2.0, abs=1e-2)

        assert reopened.get_grid("img_stale", "m", numerics="gpu_bf16") == [1, 4, 4]
        r_stale = reopened.get("img_stale", "m", numerics="gpu_bf16")
        assert r_stale is not None and float(r_stale[0, 0].item()) == pytest.approx(3.25, abs=1e-2)

        # ABI #6 on load: externally corrupted finite 0.0 file is rejected & deleted on SSD load!
        key = _composite_key(reopened._model_key("m", numerics="gpu_bf16"), "img0")
        fp = reopened._ssd_index[key].file_path
        mx.save_safetensors(str(fp), {"feature": mx.zeros((4, 32), dtype=mx.bfloat16)})
        with reopened._memory_lock:
            reopened._memory_cache.clear()
        assert reopened.get("img0", "m", numerics="gpu_bf16") is None
        assert not fp.exists()
    finally:
        reopened.close()


# ============================================================================
# Part 2: 100%-ANE M2_c4_fixed Numerics, Host 2D RoPE, MIL, & Dual-Regime Policy
# ============================================================================


def test_m2_c4_fixed_rmsnorm_pure_zero_and_adversarial_edges():
    """Verify M2_c4_fixed branchless RMSNorm: 0.0 err & 0 NaN on pure_zero, 0 collapse on spiky/tiny."""
    rng = np.random.default_rng(42)
    w = np.ones((1024,), dtype=np.float32)

    # pure_zero MUST produce exact 0.0 and ZERO NaNs (fixes coremltools#2822 eps<2^-18 FTZ!)
    y_zero = rms_norm_m2_c4_fixed(np.zeros((4, 1024), dtype=np.float32), w)
    assert np.all(np.isfinite(y_zero))
    assert float(np.max(np.abs(y_zero))) == 0.0

    # Adversarial pad_gray_127 (-0.0039216), white_border (+1.0), spiky_1344, near_inf_30000
    cases = {
        "pad_gray_127": np.full((4, 1024), (127.0 / 255.0) * 2.0 - 1.0, dtype=np.float32),
        "white_border": np.ones((4, 1024), dtype=np.float32),
        "tiny_1e-4": rng.normal(0.0, 1e-4, (4, 1024)).astype(np.float32),
        "spiky_1344": rng.normal(0.0, 0.1, (4, 1024)).astype(np.float32),
        "near_inf_30000": rng.normal(0.0, 0.1, (4, 1024)).astype(np.float32),
    }
    cases["spiky_1344"][:, 0] = 1344.0
    cases["near_inf_30000"][:, 0] = 30000.0

    for name, vec in cases.items():
        y = rms_norm_m2_c4_fixed(vec, w)
        assert np.all(np.isfinite(y)), f"non-finite output on {name}"
        assert np.all(np.max(np.abs(y), axis=-1) > 0.0), f"silent 0.0 collapse on {name}"
        ref = (vec / np.sqrt(np.mean(vec * vec, axis=-1, keepdims=True) + 1e-6)) * w
        rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
        assert rel < 0.03, f"unexpected rel_l2={rel} on {name}"


def test_anemll60_host_2d_rope_wpos_ge_2048():
    """Host-precomputed FP64->FP16 2D RoPE fixes Anemll#60 (14.74% -> <= 5e-4 at wpos=3063)."""
    n_h, n_w = 3, 3063
    cos_h, sin_h = compute_host_2d_rope_cos_sin_fp16(n_h, n_w, rope_dim=32, theta=10000.0)
    assert cos_h.shape == (n_h * n_w, 1, 32) and cos_h.dtype == np.float16
    assert sin_h.shape == (n_h * n_w, 1, 32) and sin_h.dtype == np.float16

    inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float64) / 32))
    hpos = np.broadcast_to(np.arange(n_h, dtype=np.float64)[:, None], (n_h, n_w))
    wpos = np.broadcast_to(np.arange(n_w, dtype=np.float64)[None, :], (n_h, n_w))
    freqs = (np.stack([hpos, wpos], axis=-1).reshape(-1, 2, 1) * inv_freq).reshape(-1, 32)
    ref_cos = np.cos(freqs)[:, None, :]
    ref_sin = np.sin(freqs)[:, None, :]

    assert float(np.max(np.abs(cos_h.astype(np.float64) - ref_cos))) <= 5e-4
    assert float(np.max(np.abs(sin_h.astype(np.float64) - ref_sin))) <= 5e-4

    # Verify rotary application stays finite & accurate vs FP64 reference
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (16, 2, 64)).astype(np.float32)
    rot = apply_rotary_ane_fp16(x, cos_h[-16:], sin_h[-16:])
    assert np.all(np.isfinite(rot))
    x64 = x.astype(np.float64)
    c64 = cos_h[-16:].astype(np.float64)
    s64 = sin_h[-16:].astype(np.float64)
    rot_ref = np.concatenate(
        [x64[..., :32] * c64 - x64[..., 32:] * s64, x64[..., :32] * s64 + x64[..., 32:] * c64],
        axis=-1,
    )
    assert float(np.max(np.abs(rot.astype(np.float64) - rot_ref))) < 5e-3


def test_prescaled_linear_activations_and_mil_builders():
    """Verify per-row s_W (||W_sc||_1 <= 128), branchless SiLU, A&S GELU, and MIL 1.3 builders."""
    rng = np.random.default_rng(99)
    # Construct weight with row L1 > 200 (like aligner.w1 max_row_L1=212.07)
    w = rng.normal(0.0, 0.5, (64, 512)).astype(np.float32)
    w_sc, w_unsc, sw = prescale_weight_rows_pow2(w)
    assert float(np.max(np.sum(np.abs(w_sc.astype(np.float64)), axis=1))) <= 128.0 + 1e-3
    assert np.all(np.isfinite(w_unsc))

    # Spiky input ||X||_inf = 1344 must NOT overflow FP16 matmul!
    x = rng.normal(0.0, 0.1, (8, 512)).astype(np.float32)
    x[0, 0] = 1344.0
    b = rng.normal(0.0, 0.1, (64,)).astype(np.float32)
    y_ane = ane_prescaled_linear_fp16(x, w, b)
    y_ref = x @ w.T + b[None, :]
    assert np.all(np.isfinite(y_ane))
    rel = float(np.linalg.norm(y_ane - y_ref) / np.linalg.norm(y_ref))
    assert rel < 5e-3

    # Branchless SiLU & clamped A&S GELU across [-200, +200] -> 0 NaN/Inf and no negative leak
    vals = np.linspace(-200.0, 200.0, 2048, dtype=np.float32)
    silu_vals = silu_ane_fp16_safe(vals)
    gelu_vals = gelu_ane_fp16_safe(vals)
    assert np.all(np.isfinite(silu_vals))
    assert np.all(np.isfinite(gelu_vals))
    assert float(abs(silu_ane_fp16_safe(np.array([-200.0], dtype=np.float32))[0])) < 1e-6
    assert float(abs(silu_ane_fp16_safe(np.array([-2000.0], dtype=np.float32))[0] * 2000.0)) < 1e-6
    vals_small = np.linspace(-6.0, 6.0, 257, dtype=np.float32)
    vals64 = vals_small.astype(np.float64)
    silu_ref = vals64 / (1.0 + np.exp(-vals64))
    assert float(np.max(np.abs(silu_ane_fp16_safe(vals_small).astype(np.float64) - silu_ref))) < 5e-3
    assert float(np.max(np.abs(gelu_ane_fp16_safe(np.array([0.0, -20.0, 20.0], dtype=np.float32)) - np.array([0.0, 0.0, 20.0], dtype=np.float32)))) < 2e-2
    with pytest.raises(ValueError, match="non-finite"):
        pow2_shift_for_bound(np.array([1.0, np.inf]), 128.0)
    with pytest.raises(ValueError, match="1 <= dim <= 20480"):
        rms_norm_m2_c4_fixed(np.ones((1, 20481), dtype=np.float32), np.ones((20481,), dtype=np.float32))

    # MIL 1.3 emission checks (fused SDPA + dense max-shifted fallback + Aligner + zero GPU_BF16 pin)
    pe_mil, pe_blob = build_m2_c4_fixed_patch_embed_mil(
        rng.normal(0, 0.05, (32, 12)).astype(np.float32), np.zeros((32,), np.float32), 16
    )
    blk_args = dict(
        n1=np.ones((32,), np.float32),
        wqkv_w=rng.normal(0, 0.05, (96, 32)).astype(np.float32),
        wqkv_b=np.zeros((96,), np.float32),
        wo_w=rng.normal(0, 0.05, (32, 32)).astype(np.float32),
        wo_b=np.zeros((32,), np.float32),
        n2=np.ones((32,), np.float32),
        w1_w=rng.normal(0, 0.05, (128, 32)).astype(np.float32),
        w2_w=rng.normal(0, 0.05, (32, 64)).astype(np.float32),
        seq_len=16,
        n_heads=2,
    )
    bf_mil, bf_blob = build_m2_c4_fixed_block_mil(**blk_args, use_fused_sdpa=True)
    bd_mil, bd_blob = build_m2_c4_fixed_block_mil(**blk_args, use_fused_sdpa=False)
    vn_mil, vn_blob = build_m2_c4_fixed_final_norm_mil(np.ones((32,), np.float32), 16)
    al_mil, al_blob = build_m2_c4_fixed_aligner_mil(
        rng.normal(0, 0.05, (64, 128)).astype(np.float32),
        np.zeros((64,), np.float32),
        rng.normal(0, 0.05, (64, 64)).astype(np.float32),
        np.zeros((64,), np.float32),
        4,
    )
    # Verify row L1 prescaling clamps lo=0 (zero y_sc magnification risk on row_L1 < 128)
    w_small = np.full((8, 64), 0.01, dtype=np.float32)  # row_L1 = 0.64 < 128
    _, w_unsc_sm, sw_sm = prescale_weight_rows_pow2(w_small)
    assert np.all(sw_sm == 0) and np.all(w_unsc_sm == 1.0)
    w_212 = np.full((4, 212), 1.0, dtype=np.float32)
    _, _, sw_212 = prescale_weight_rows_pow2(w_212)
    assert np.all(sw_212 == 1)
    w_1125 = np.full((4, 1125), 1.0, dtype=np.float32)
    _, _, sw_1125 = prescale_weight_rows_pow2(w_1125)
    assert np.all(sw_1125 == 4)

    # Exercise all valid c_scale tiers (<=1024 -> 4.0, <=5120 -> 2.0, <=20480 -> 1.0)
    for d_test in (1025, 5121):
        rn_in = np.ones((1, d_test), dtype=np.float32) * 3.0
        rn_out = rms_norm_m2_c4_fixed(rn_in, np.ones((d_test,), dtype=np.float32))
        assert float(np.max(np.abs(rn_out - 1.0))) < 5e-3

    # Verify ane_sdpa_max_shifted_fp16 stays finite on spiky inputs and matches FP64 reference
    q_sp = rng.normal(0.0, 20.0, (2, 16, 64)).astype(np.float32)
    k_sp = rng.normal(0.0, 20.0, (2, 16, 64)).astype(np.float32)
    v_sp = rng.normal(0.0, 1.0, (2, 16, 64)).astype(np.float32)
    o_sp = ane_sdpa_max_shifted_fp16(q_sp, k_sp, v_sp)
    assert np.all(np.isfinite(o_sp))
    q_n = rng.normal(0.0, 1.0, (2, 16, 64)).astype(np.float32)
    k_n = rng.normal(0.0, 1.0, (2, 16, 64)).astype(np.float32)
    v_n = rng.normal(0.0, 1.0, (2, 16, 64)).astype(np.float32)
    o_n = ane_sdpa_max_shifted_fp16(q_n, k_n, v_n)
    scores_ref = (q_n.astype(np.float64) @ np.swapaxes(k_n.astype(np.float64), -1, -2)) / np.sqrt(64.0)
    scores_ref -= np.max(scores_ref, axis=-1, keepdims=True)
    probs_ref = np.exp(scores_ref)
    probs_ref /= np.sum(probs_ref, axis=-1, keepdims=True)
    o_ref = probs_ref @ v_n.astype(np.float64)
    assert float(np.max(np.abs(o_n.astype(np.float64) - o_ref))) < 1e-2

    # MIL 1.3 const() binding check + NO nested op syntax + exact sdpa_tgt + SwiGLU dynamic guard
    assert "program(1.3)" in pe_mil and "conv(" in pe_mil
    assert "pe_xmsafe = maximum(x=pe_xm, y=pe_xtgt)" in pe_mil
    assert "scaled_dot_product_attention(" in bf_mil and "cos_t" in bf_mil and "sin_t" in bf_mil
    assert "q_ab = abs(x=q_sc0)" in bd_mil and "k_ab = abs(x=k_rot)" in bd_mil
    assert "reduce_max(x=q_ab," in bd_mil and "reduce_max(x=k_ab," in bd_mil
    assert "val=fp16(22.6274)" in bd_mil  # sqrt(8192 / 16) for tiny head_dim=16
    assert "sshift = sub(" in bd_mil and "softmax(" in bd_mil and "qk_u2" in bd_mil
    assert "n1_msafe = maximum(" in bf_mil and "n1_reps = mul(" in bf_mil
    assert "sw_gs = real_div(" in bf_mil and "w2_unex0 = real_div(" in bf_mil and "w2_unex1 = real_div(" in bf_mil
    assert "_c11 =" not in bf_mil and "_clp = minimum(" not in bf_mil
    assert "algelu_erf = select(" in al_mil

    # Also verify exact real head_dim=64 dense SDPA bound == sqrt(8192/64) = 11.3137
    bd64_mil, _ = build_m2_c4_fixed_block_mil(
        n1=np.ones((64,), np.float32),
        wqkv_w=rng.normal(0, 0.05, (192, 64)).astype(np.float32),
        wqkv_b=np.zeros((192,), np.float32),
        wo_w=rng.normal(0, 0.05, (64, 64)).astype(np.float32),
        wo_b=np.zeros((64,), np.float32),
        n2=np.ones((64,), np.float32),
        w1_w=rng.normal(0, 0.05, (128, 64)).astype(np.float32),
        w2_w=rng.normal(0, 0.05, (64, 64)).astype(np.float32),
        seq_len=16,
        n_heads=1,
        use_fused_sdpa=False,
    )
    assert "val=fp16(11.3137)" in bd64_mil

    nested_op_re = re.compile(r"=\s*[a-zA-Z_][a-zA-Z0-9_]*\([^;\n]*=\s*[a-zA-Z_][a-zA-Z0-9_]*\(")
    for name_mil, mil_txt in (
        ("pe", pe_mil),
        ("bf", bf_mil),
        ("bd", bd_mil),
        ("bd64", bd64_mil),
        ("vn", vn_mil),
        ("al", al_mil),
    ):
        for ln in mil_txt.splitlines():
            s = ln.strip()
            if "= const()[" in s or not s or s.startswith(("program", "[", "func ", "}")):
                continue
            stmt_no_attr = s.split("[name=", 1)[0]
            assert nested_op_re.search(stmt_no_attr) is None, f"nested MIL op in {name_mil}: {s}"
            assert "fp16(" not in s, f"bare inline fp16 literal in {name_mil}: {s}"
            assert "bool(" not in s, f"bare inline bool literal in {name_mil}: {s}"
            assert "int32(" not in s, f"bare inline int32 literal in {name_mil}: {s}"
            assert "tensor<int32," not in s, f"bare inline tensor literal in {name_mil}: {s}"
            assert 'string("valid")' not in s, f"bare inline string literal in {name_mil}: {s}"
    assert all(len(b) > 64 for b in (pe_blob, bf_blob, bd_blob, vn_blob, al_blob))

    # AneWeightBlob rejects Inf/NaN and ANE FP16 Inf cliff (>= 32768.0)
    blob = AneWeightBlob()
    with pytest.raises(ValueError):
        blob.add_fp16(np.array([float("nan")], dtype=np.float32))
    with pytest.raises(ValueError):
        blob.add_fp16(np.array([32768.0], dtype=np.float32))


def test_dual_regime_s_max_ane_policy_and_dual_die_executor():
    """Verify Dual-Regime S_max_ane gating (W0-5 default OFF) and per-die async executor."""
    # Default policy is safely OFF until W0-5 pass
    p_default = AneViTRoutingPolicy.from_env_and_config(None)
    assert not p_default.active
    assert p_default.select_backend_for_grids([(39, 39)]) == VISION_BACKEND_GPU_BF16

    # Enabled without W0-5 pass stays safely OFF!
    p_ungated = AneViTRoutingPolicy(enabled=True, w0_5_verified=False, fused_sdpa_available=True)
    assert not p_ungated.active
    assert p_ungated.select_backend_for_grids([(32, 32)]) == VISION_BACKEND_GPU_BF16

    # Dense 16h regime: S_max_ane = 1024
    p_dense = AneViTRoutingPolicy(enabled=True, w0_5_verified=True, fused_sdpa_available=False)
    assert p_dense.s_max_ane == S_MAX_ANE_DENSE_16H == 1024
    assert p_dense.select_backend_for_grids([(32, 32)]) == VISION_BACKEND_ANE_M2
    assert p_dense.select_backend_for_grids([(39, 39)]) == VISION_BACKEND_GPU_BF16

    # Native fused SDPA regime: S_max_ane in [4096, 6144], homogeneous multi-image fallback!
    p_fused = AneViTRoutingPolicy(
        enabled=True,
        w0_5_verified=True,
        fused_sdpa_available=True,
        s_max_ane_fused=S_MAX_ANE_FUSED_CEILING,
    )
    assert p_fused.s_max_ane == 6144
    assert p_fused.select_backend_for_grids([(64, 64), (64, 96)]) == VISION_BACKEND_ANE_M2
    # Mixed request where one image exceeds S_max_ane routes ALL images to GPU_BF16 (homogeneous!)
    assert p_fused.select_backend_for_grids([(39, 39), (96, 96)]) == VISION_BACKEND_GPU_BF16

    # DualAneVisionExecutor pins image 0 -> die 1 and image 1 -> die 2 via mock compiler (pure CPU!)
    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    compiled_dies: list[int] = []

    class _MockAneProgram:
        def __init__(self, out_shapes, die_id):
            self.out_shapes = out_shapes
            self.die_id = die_id

        def evaluate(self, inputs):
            return [mx.ones(tuple(sh), dtype=mx.float16) * float(self.die_id) for sh in self.out_shapes]

    def _mock_compile(mil, blob, in_shapes, out_shapes, ane_instance):
        compiled_dies.append(ane_instance)
        return _MockAneProgram(out_shapes, ane_instance)

    exec_ane = DualAneVisionExecutor(
        model.vision, model.aligner, policy=p_dense, compile_fn=_mock_compile
    )
    try:
        p0 = mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16)
        p1 = mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16)
        outs = exec_ane.encode_images_async([p0, p1], [(2, 2), (2, 2)])
        assert len(outs) == 2
        assert outs[0].shape == (1, cfg.dim) and outs[0].dtype == mx.bfloat16
        assert outs[1].shape == (1, cfg.dim) and outs[1].dtype == mx.bfloat16
        assert 1 in compiled_dies and 2 in compiled_dies
        assert float(outs[0][0, 0].item()) == pytest.approx(1.0)
        assert float(outs[1][0, 0].item()) == pytest.approx(2.0)
        assert bool(mx.all(outs[0] == 1.0).item())
        assert bool(mx.all(outs[1] == 2.0).item())
    finally:
        exec_ane.close()


def test_ane_py_wrappers_and_error_guards():
    """Cover ane.py ane_compile_program / ane_multi_io_available / ane_compile_multi_io_program wrappers."""
    blob = mx.zeros((128,), dtype=mx.uint8)
    fake_ext = SimpleNamespace(
        ane_available=lambda: True,
        ane_compile_program=lambda mil, b, i, o, s, inst=0: ("prog", inst),
        ane_compile_multi_io_program=lambda mil, b, ins, outs, inst=0: ("multi", inst),
    )
    with patch.object(ane_mod, "_ext", fake_ext):
        assert ane_mod.ane_multi_io_available() is True
        assert ane_mod.ane_compile_program("mil", blob, 16, 16, 32, ane_instance=2) == ("prog", 2)
        assert ane_mod.ane_compile_multi_io_program("mil", blob, [[1, 16, 1, 32]], [[1, 16, 1, 32]], 1) == ("multi", 1)

    # Legacy 5-arg ane_compile_program fallback (ane_instance=0 succeeds, ane_instance>0 raises)
    legacy_ext = SimpleNamespace(
        ane_available=lambda: True,
        ane_compile_program=lambda mil, b, i, o, s: ("legacy", s),
    )
    with patch.object(ane_mod, "_ext", legacy_ext):
        assert ane_mod.ane_multi_io_available() is False
        assert ane_mod.ane_compile_program("mil", blob, 16, 16, 32, ane_instance=0) == ("legacy", 32)
        with pytest.raises(RuntimeError, match="instance pinning"):
            ane_mod.ane_compile_program("mil", blob, 16, 16, 32, ane_instance=1)
        with pytest.raises(RuntimeError, match="multi-IO"):
            ane_mod.ane_compile_multi_io_program("mil", blob, [[1, 16, 1, 32]], [[1, 16, 1, 32]], 1)

    with patch.object(ane_mod, "_ext", None):
        assert ane_mod.ane_multi_io_available() is False
        with pytest.raises(RuntimeError, match="unavailable"):
            ane_mod.ane_compile_program("mil", blob, 16, 16, 32)


def test_m2_c4_fixed_cpu_ref_end_to_end_and_error_branches():
    """Cover run_m2_c4_fixed_vit_aligner_cpu_ref, model.py error paths, and cache validation edges."""
    rng = np.random.default_rng(77)
    dim, n_heads, inter, ratio = 16, 2, 32, 2
    nh, nw = 3, 3  # exercises pad_h & pad_w non-zero in aligner_spatial_merge_np!
    patches = rng.normal(0.0, 0.5, (nh * nw, 12)).astype(np.float32)
    pe_w = rng.normal(0.0, 0.08, (dim, 12)).astype(np.float32)
    pe_b = np.zeros((dim,), dtype=np.float32)
    blk = {
        "n1": np.ones((dim,), dtype=np.float32),
        "wqkv_w": rng.normal(0.0, 0.08, (3 * dim, dim)).astype(np.float32),
        "wqkv_b": np.zeros((3 * dim,), dtype=np.float32),
        "wo_w": rng.normal(0.0, 0.08, (dim, dim)).astype(np.float32),
        "wo_b": np.zeros((dim,), dtype=np.float32),
        "n2": np.ones((dim,), dtype=np.float32),
        "w1_w": rng.normal(0.0, 0.08, (2 * inter, dim)).astype(np.float32),
        "w2_w": rng.normal(0.0, 0.08, (dim, inter)).astype(np.float32),
    }
    vnorm_w = np.ones((dim,), dtype=np.float32)
    al_w1 = rng.normal(0.0, 0.08, (32, dim * ratio * ratio)).astype(np.float32)
    al_b1 = np.zeros((32,), dtype=np.float32)
    al_w2 = rng.normal(0.0, 0.08, (32, 32)).astype(np.float32)
    al_b2 = np.zeros((32,), dtype=np.float32)

    xn, al, col, nf = run_m2_c4_fixed_vit_aligner_cpu_ref(
        patches,
        nh,
        nw,
        pe_w=pe_w,
        pe_b=pe_b,
        blocks=[blk],
        vnorm_w=vnorm_w,
        al_w1=al_w1,
        al_b1=al_b1,
        al_w2=al_w2,
        al_b2=al_b2,
        n_heads=n_heads,
        downsample_ratio=ratio,
    )
    assert xn.shape == (nh * nw, dim)
    assert al.shape == (4, 32)  # ceil(3/2)*ceil(3/2) == 4
    assert col == 0 and nf == 0

    # Also exercise DualAneVisionExecutor single-image path, cache eviction, & closed error
    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    pol = AneViTRoutingPolicy(enabled=True, w0_5_verified=True, fused_sdpa_available=False)

    class _MockProg:
        def __init__(self, out_shapes):
            self.out_shapes = out_shapes

        def evaluate(self, inputs):
            return [mx.ones(tuple(sh), dtype=mx.float16) for sh in self.out_shapes]

    exec_one = DualAneVisionExecutor(
        model.vision,
        model.aligner,
        policy=pol,
        compile_fn=lambda mil, b, ins, outs, die: _MockProg(outs),
        max_cached_shapes=1,
    )
    p0 = mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16)
    out1 = exec_one.encode_images_async([p0], [(2, 2)])
    assert len(out1) == 1 and out1[0].shape == (1, cfg.dim)
    # Second shape triggers LRU eviction of first shape in _program_cache
    p_big = mx.zeros((16, 3, 14, 14), dtype=mx.bfloat16)
    out2 = exec_one.encode_images_async([p_big], [(4, 4)])
    assert len(out2) == 1 and out2[0].shape == (4, cfg.dim)
    with pytest.raises(ValueError, match="lengths differ"):
        exec_one.encode_images_async([p0], [(2, 2), (2, 2)])
    with pytest.raises(ValueError, match="exceeds S_max_ane"):
        exec_one.encode_single_image_on_die(p0, 64, 64, die_id=1)
    exec_one.close()
    with pytest.raises(RuntimeError, match="closed"):
        exec_one.encode_single_image_on_die(p0, 2, 2, die_id=1)

    # Model.encode_images ANE routing + error validation + close()
    model._ane_vit_policy = pol
    model._ane_vision_executor = DualAneVisionExecutor(
        model.vision,
        model.aligner,
        policy=pol,
        compile_fn=lambda mil, b, ins, outs, die: _MockProg(outs),
    )
    ane_res = model.encode_images(p0, image_grids=[(2, 2)])
    assert len(ane_res) == 1 and ane_res[0].shape == (1, cfg.dim)
    with pytest.raises(ValueError, match="Missing image_grids"):
        model.encode_images(p0, image_grids=[])
    with pytest.raises(ValueError, match="shorter than"):
        model.encode_images(p0, image_grids=[(4, 4)])
    with pytest.raises(ValueError, match="Unused image patches"):
        model.encode_images(p_big, image_grids=[(2, 2)])
    model.close()

    # VisionFeatureSSDCache._validate_features shape/dtype/empty guards + memory eviction of corrupted entry
    vc = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=4, numerics="base", min_rms=1e-4)
    try:
        assert vc._model_key("m", numerics="sub") == "m#numerics=base|sub"
        assert vc._model_key("m", numerics="base") == "m#numerics=base"
        assert not VisionFeatureSSDCache._validate_features([])
        assert not VisionFeatureSSDCache._validate_features(
            mx.ones((2, 4), dtype=mx.float32), expected_dtype=mx.bfloat16
        )
        assert not VisionFeatureSSDCache._validate_features(
            mx.ones((2, 4), dtype=mx.float32), expected_shape=(2, 8)
        )
        assert not VisionFeatureSSDCache._validate_features(
            mx.ones((2, 4), dtype=mx.float32), expected_shape=(2, 4, 1)
        )
        assert not VisionFeatureSSDCache._validate_features(
            mx.zeros((0, 4), dtype=mx.float32), min_rms=1e-4
        )
        # Corrupt an in-memory entry directly and confirm get() evicts it and returns None
        good = mx.ones((2, 4), dtype=mx.bfloat16)
        mx.eval(good)
        vc.put("k1", "m", good, numerics="gpu")
        comp_k = _composite_key(vc._model_key("m", numerics="gpu"), "k1")
        vc._memory_cache[comp_k] = mx.zeros((2, 4), dtype=mx.bfloat16)
        assert vc.get("k1", "m", numerics="gpu") is None
        assert comp_k not in vc._memory_cache
    finally:
        vc.close()


def test_vlm_prepare_vision_inputs_deepseek_v41_end_to_end(tmp_path: Path):
    """Exercise full VLMBatchedEngine._prepare_vision_inputs for deepseek_v41: miss -> store -> fast all-hit -> partial hit."""
    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    cache = VisionFeatureSSDCache(cache_dir=tmp_path / "vc", max_memory_entries=16, min_rms=1e-4)
    _attach_pending_write_monitor(cache)
    try:
        eng: Any = VLMBatchedEngine.__new__(VLMBatchedEngine)
        eng._vlm_model = model
        eng._model_name = "deepseek-v41-e2e"
        eng._vision_cache = cache
        eng._vision_cache_enabled = True
        eng._enable_thinking = False
        eng._prefix_tokens = None
        tok = _FakeV41Tokenizer(cfg.image_token_id)
        eng._processor = Processor(tok, cfg)
        eng._tokenizer = tok

        img0 = Image.new("RGB", (28, 28), (110, 130, 150))
        img1 = Image.new("RGB", (28, 56), (50, 180, 90))
        img2 = Image.new("RGB", (56, 28), (210, 90, 40))
        msgs_1 = [{"role": "user", "content": "describe this"}]
        msgs_2 = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare"},
                    {"type": "image"},
                    {"type": "text", "text": "and"},
                    {"type": "image"},
                ],
            }
        ]

        def _fake_apply_tpl(formatted, **kw):
            return " ".join(
                m["content"] if isinstance(m["content"], str) else " ".join(
                    "<image>" if p.get("type") == "image" else p.get("text", "")
                    for p in m["content"]
                )
                for m in formatted
            )

        def _fake_prepare_inputs(proc, images=None, prompts=None, **kw):
            return proc(text=prompts, images=images)

        with (
            patch.object(eng._processor, "apply_chat_template", _fake_apply_tpl),
            patch.object(tok, "apply_chat_template", _fake_apply_tpl),
            patch("mlx_vlm.utils.prepare_inputs", _fake_prepare_inputs),
        ):
            # Turn 1: cold miss -> computes & caches per-image features + grid [1, h, w] + propagates image_mask!
            t1_ids, t1_emb, t1_extra, t1_hash, _, _ = eng._prepare_vision_inputs(msgs_1, [img0])
            assert t1_emb is not None
            assert t1_extra is not None and "image_mask" in t1_extra
            assert t1_hash is not None
            assert _wait_pending_writes(cache)

            # Turn 2: same image -> processor-free fast path (pixel_values=None) -> bit-exact embeddings + image_mask!
            with patch.object(model, "vision", side_effect=AssertionError("Turn 2 must hit cache")):
                t2_ids, t2_emb, t2_extra, _, _, _ = eng._prepare_vision_inputs(msgs_1, [img0])
            assert t2_ids == t1_ids
            assert mx.array_equal(t1_emb, t2_emb)
            assert t2_extra is not None and "image_mask" in t2_extra

            # Turn 3: 2 images (img0 cached + img1 miss) -> fast path partial miss encodes ONLY img1!
            encode_grids = []
            orig_enc = model.encode_images

            def _spy(pv_in, **kw):
                encode_grids.append(kw.get("image_grids"))
                return orig_enc(pv_in, **kw)

            with patch.object(model, "encode_images", side_effect=_spy):
                t3_ids, t3_emb, t3_extra, _, _, _ = eng._prepare_vision_inputs(msgs_2, [img0, img1])
            assert t3_emb is not None and "image_mask" in t3_extra
            assert len(encode_grids) == 1 and len(encode_grids[0]) == 1

            # Also verify non-fast-path full _prepare_vision_inputs all-hit AND partial-hit branches!
            with patch.object(VLMBatchedEngine, "_try_build_cached_vision_inputs", return_value=None):
                t4_ids, t4_emb, t4_extra, _, _, _ = eng._prepare_vision_inputs(msgs_2, [img0, img1])
            assert t4_ids == t3_ids
            assert mx.array_equal(t3_emb, t4_emb)
            assert "image_mask" in t4_extra

            encode_grids.clear()
            with (
                patch.object(VLMBatchedEngine, "_try_build_cached_vision_inputs", return_value=None),
                patch.object(model, "encode_images", side_effect=_spy),
            ):
                t5_ids, t5_emb, t5_extra, _, _, _ = eng._prepare_vision_inputs(msgs_2, [img0, img2])
            assert t5_emb is not None and "image_mask" in t5_extra
            assert len(encode_grids) == 1 and len(encode_grids[0]) == 1
            assert _wait_pending_writes(cache)

            # Non-fast-path per_image_usable: reject v41_grids=None, len mismatch, and row-count mismatch
            encode_grids.clear()
            with (
                patch.object(VLMBatchedEngine, "_try_build_cached_vision_inputs", return_value=None),
                patch.object(eng, "_deepseek_v41_grids_hw", return_value=None),
                patch.object(model, "encode_images", side_effect=_spy),
            ):
                eng._prepare_vision_inputs(msgs_2, [img0, img1])
            assert len(encode_grids) == 1 and len(encode_grids[0]) == 2

            encode_grids.clear()
            with (
                patch.object(VLMBatchedEngine, "_try_build_cached_vision_inputs", return_value=None),
                patch.object(eng, "_deepseek_v41_grids_hw", return_value=[(14, 14)]),
                patch.object(model, "encode_images", side_effect=_spy),
            ):
                eng._prepare_vision_inputs(msgs_2, [img0, img1])
            assert len(encode_grids) == 1 and len(encode_grids[0]) == 2

            per_h2 = compute_per_image_hashes([img0, img1], vision_config=cfg)

            def _bad_row_get(ih: str, mname: str, **kw: Any) -> Any:
                if ih == per_h2[0]:
                    return mx.ones((99, cfg.dim), dtype=mx.bfloat16)
                if ih == per_h2[1]:
                    return mx.ones((99, cfg.dim), dtype=mx.bfloat16)
                return None

            encode_grids.clear()
            with (
                patch.object(VLMBatchedEngine, "_try_build_cached_vision_inputs", return_value=None),
                patch.object(cache, "get", side_effect=_bad_row_get),
                patch.object(model, "encode_images", side_effect=_spy),
            ):
                eng._prepare_vision_inputs(msgs_2, [img0, img1])
            assert len(encode_grids) == 1 and len(encode_grids[0]) == 2

            # Verify verify_np12_w05_fifo run_cpu_verify_only + _verify_production_ane_executor_live (MLX)
            if omlx.__file__ is None:
                raise RuntimeError("omlx.__file__ is unexpectedly None")
            script_path = (
                Path(omlx.__file__).resolve().parents[1]
                / "scripts"
                / "verify_np12_w05_fifo.py"
            )
            spec = importlib.util.spec_from_file_location("verify_np12_w05_fifo_mod", script_path)
            assert spec is not None and spec.loader is not None
            v_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(v_mod)
            cpu_out = tmp_path / "np12_cpu_verify.json"
            assert v_mod.run_cpu_verify_only(cpu_out) == 0

            rng_w = np.random.default_rng(13)
            pe_w = rng_w.normal(0, 0.05, (64, 12)).astype(np.float32)
            pe_b = np.zeros((64,), np.float32)
            vnorm_w = np.ones((64,), np.float32)
            al_w1 = rng_w.normal(0, 0.05, (64, 64 * 9)).astype(np.float32)
            al_b1 = np.zeros((64,), np.float32)
            al_w2 = rng_w.normal(0, 0.05, (64, 64)).astype(np.float32)
            al_b2 = np.zeros((64,), np.float32)
            block0: dict[str, np.ndarray] = {
                "n1": np.ones((64,), np.float32),
                "wqkv_w": rng_w.normal(0, 0.05, (192, 64)).astype(np.float32),
                "wqkv_b": np.zeros((192,), np.float32),
                "wo_w": rng_w.normal(0, 0.05, (64, 64)).astype(np.float32),
                "wo_b": np.zeros((64,), np.float32),
                "n2": np.ones((64,), np.float32),
                "w1_w": rng_w.normal(0, 0.05, (128, 64)).astype(np.float32),
                "w2_w": rng_w.normal(0, 0.05, (64, 64)).astype(np.float32),
            }
            fake_w = {
                "pe_w": pe_w,
                "pe_b": pe_b,
                "vnorm_w": vnorm_w,
                "al_w1": al_w1,
                "al_b1": al_b1,
                "al_w2": al_w2,
                "al_b2": al_b2,
                "block0": block0,
            }
            rng_p = np.random.default_rng(20261229)
            p_check = rng_p.uniform(-0.8, 0.8, (144, 12)).astype(np.float32)
            _, ref_al_c, _, _ = run_m2_c4_fixed_vit_aligner_cpu_ref(
                p_check, 12, 12, pe_w=pe_w, pe_b=pe_b,
                blocks=[block0], vnorm_w=vnorm_w,
                al_w1=al_w1, al_b1=al_b1,
                al_w2=al_w2, al_b2=al_b2,
                n_heads=1, downsample_ratio=3,
            )
            ref_al_planar = mx.array(np.ascontiguousarray(ref_al_c.T.reshape(1, 64, 1, 16), np.float16))

            class _ExactMockProg:
                def __init__(self, out_shapes: list[list[int]]):
                    self.out_shapes = out_shapes

                def evaluate(self, inputs: list[mx.array]) -> list[mx.array]:
                    if tuple(self.out_shapes[0]) == (1, 64, 1, 16):
                        return [ref_al_planar]
                    return [mx.zeros(tuple(sh), dtype=mx.float16) for sh in self.out_shapes]

            prod_res = v_mod._verify_production_ane_executor_live(
                tmp_path,
                compile_fn=lambda mil, b, ins, outs, die: _ExactMockProg(outs),
                weights=fake_w,
            )
            assert set(prod_res.keys()) == {"fused_sdpa", "dense_16h", "vm_stat"}
            assert "die1" in prod_res["fused_sdpa"] and "die2" in prod_res["dense_16h"]

            # Clean check_vm_stat=True records comp_delta_gib & comp_abs_gib
            with patch.object(
                v_mod,
                "_snapshot_vm_stat",
                side_effect=[
                    {"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0},
                    {"pageouts": 10, "swapouts": 0, "compressor_gib": 2.5},
                ],
            ):
                vm_ok_res = v_mod._verify_production_ane_executor_live(
                    tmp_path,
                    compile_fn=lambda mil, b, ins, outs, die: _ExactMockProg(outs),
                    weights=fake_w,
                    check_vm_stat=True,
                )
            assert vm_ok_res["vm_stat"]["comp_delta_gib"] == pytest.approx(1.5)
            assert vm_ok_res["vm_stat"]["comp_abs_gib"] == pytest.approx(2.5)

            # Fail closed on pageouts>0, swapouts>0, comp_delta_gib>2.0, comp_abs_gib>16.0, or None snapshots
            for vm_pair, err_re in (
                (
                    [
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0},
                        {"pageouts": 11, "swapouts": 0, "compressor_gib": 1.0},
                    ],
                    "VM pressure",
                ),
                (
                    [
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0},
                        {"pageouts": 10, "swapouts": 1, "compressor_gib": 1.0},
                    ],
                    "VM pressure",
                ),
                (
                    [
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0},
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 3.1},
                    ],
                    "comp_delta_gib=",
                ),
                (
                    [
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 15.0},
                        {"pageouts": 10, "swapouts": 0, "compressor_gib": 16.1},
                    ],
                    "comp_abs_gib=",
                ),
                (
                    [None, {"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0}],
                    "snapshot unavailable",
                ),
                (
                    [{"pageouts": 10, "swapouts": 0, "compressor_gib": 1.0}, None],
                    "snapshot unavailable",
                ),
            ):
                with (
                    patch.object(v_mod, "_snapshot_vm_stat", side_effect=vm_pair),
                    pytest.raises(RuntimeError, match=err_re),
                ):
                    v_mod._verify_production_ane_executor_live(
                        tmp_path,
                        compile_fn=lambda mil, b, ins, outs, die: _ExactMockProg(outs),
                        weights=fake_w,
                        check_vm_stat=True,
                    )

            with patch("sys.argv", ["verify_np12_w05_fifo.py", "--cpu-verify-only", "--out", str(cpu_out)]):
                assert v_mod.main() == 0
    finally:
        cache.close()


def test_vlm_deepseek_v41_helper_edge_guards():
    """Cover uncovered defensive branches in vlm.py DeepSeek V4.1 vision cache helpers."""
    cfg = _tiny_v41_config()
    model = _make_v41_model_with_nonzero_weights(cfg)
    cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=4, min_rms=1e-4)
    try:
        eng: Any = VLMBatchedEngine.__new__(VLMBatchedEngine)
        eng._vlm_model = model
        eng._model_name = "deepseek-v41-edges"
        eng._vision_cache = cache
        eng._vision_cache_enabled = True

        # _deepseek_v41_vision_cache_kwargs returns {} for non-deepseek_v41
        eng_other = VLMBatchedEngine.__new__(VLMBatchedEngine)
        eng_other._vlm_model = SimpleNamespace(model_type="qwen3_vl", config=SimpleNamespace())
        assert eng_other._deepseek_v41_vision_cache_kwargs() == {}
        assert eng_other._expected_vision_feature_token_count(mx.array([[1, 2]]), {}) is None

        # _deepseek_v41_grids_hw covers image_grid_hw, image_grid_thw, and None
        assert eng._deepseek_v41_grids_hw({"image_grid_hw": mx.array([[2, 4]])}) == [(2, 4)]
        assert eng._deepseek_v41_grids_hw({"image_grid_thw": mx.array([[1, 3, 5]])}) == [(3, 5)]
        assert eng._deepseek_v41_grids_hw({}) is None

        # _expected_vision_feature_token_count span mismatch returns -1
        ids = mx.array([[cfg.image_token_id, cfg.image_token_id]], dtype=mx.int32)
        assert eng._expected_vision_feature_token_count(ids, {"image_types": [[0, 1, 2, 3]]}) == -1

        # _encode_missing_vision_features defensive guards
        pv = mx.zeros((8, 3, 14, 14), dtype=mx.bfloat16)
        good_feat = mx.ones((1, cfg.dim), dtype=mx.bfloat16)
        assert eng._encode_missing_vision_features(None, {}, [None], ["h"], 1) is None
        assert eng._encode_missing_vision_features(pv, {"image_grids": [(2, 2)]}, [good_feat, None], ["a", "b"], 2) is None
        assert eng._encode_missing_vision_features(pv, {"image_grids": [(2, 2), (2, 2)]}, [None, None], ["a", "b"], 2) is None
        assert eng._encode_missing_vision_features(pv[:4], {"image_grids": [(2, 2), (2, 2)]}, [good_feat, None], ["a", "b"], 2) is None
        assert eng._encode_missing_vision_features(
            pv, {"image_grids": [(2, 2), (2, 2)], "image_types": [[0, 1, 1, 2, 3], [0, 1, 2, 3]]}, [good_feat, None], ["a", "b"], 2
        ) is None
        assert eng._encode_missing_vision_features(
            pv, {"image_grids": [(2, 2), (2, 2)]}, [mx.ones((2, cfg.dim), dtype=mx.bfloat16), None], ["a", "b"], 2
        ) is None
        with patch.object(model, "encode_images", return_value=[]):
            assert eng._encode_missing_vision_features(
                pv, {"image_grids": [(2, 2), (2, 2)]}, [good_feat, None], ["a", "b"], 2
            ) is None
        # Token count mismatch after combine
        assert eng._encode_missing_vision_features(
            pv, {"image_grids": [(2, 2), (2, 2)]}, [good_feat, None], ["a", "b"], 999
        ) is None
        # Exception during encode_images returns None cleanly
        with patch.object(model, "encode_images", side_effect=RuntimeError("boom")):
            assert eng._encode_missing_vision_features(
                pv, {"image_grids": [(2, 2), (2, 2)]}, [good_feat, None], ["a", "b"], 2
            ) is None
    finally:
        cache.close()


def test_vision_cache_safety_lru_hash_and_image_mask(tmp_path: Path):
    """Cover vision cache safety, LRU hit, hash geometry, overwrite retry, and image_mask invariants."""
    # #4 & #11: image_hash_prefixes + vision_config_hash fold full tower geometry & dim
    img = Image.new("RGB", (32, 32), (100, 120, 140))
    cfg_base = _tiny_v41_config()
    h_base = vision_config_hash(cfg_base)
    for field_name, alt_val in (
        ("dim", 64),
        ("vision_n_layers", 2),
        ("vision_dim", 32),
        ("vision_n_heads", 4),
        ("vision_inter_dim", 64),
        ("vision_rope_theta", 50000.0),
    ):
        assert vision_config_hash(_tiny_v41_config(**{field_name: alt_val})) != h_base
    assert image_hash_prefixes([img], vision_config=cfg_base) != image_hash_prefixes(
        [img], vision_config=_tiny_v41_config(vision_dim=32)
    )

    # #11: model.__call__(..., image_mask=None) still populates image_mask
    model: Any = _make_v41_model_with_nonzero_weights(cfg_base)
    p0, h0, w0, k0 = image_patches(img, cfg_base)
    ids_m = mx.array([[cfg_base.image_token_id] * len(k0)], dtype=mx.int32)
    seen_mask: dict[str, Any] = {}
    model.language_model = lambda ids, cache=None, inputs_embeds=None, **kw: (
        seen_mask.update(mask=kw.get("image_mask")) or mx.zeros((1, int(ids.shape[1]), cfg_base.vocab_size))
    )
    model.language_model.embed = lambda ids: mx.zeros((1, int(ids.shape[1]), cfg_base.dim), dtype=mx.bfloat16)
    out_m = model(ids_m, p0, image_grids=[(h0, w0)], image_spans=[(0, len(k0))], image_types=[k0], image_mask=None)
    mx.eval(out_m)
    assert seen_mask["mask"] is not None

    # #5, #6, #7: cache zero-sync memory LRU hit, stricter min_rms re-check, non-unlinking shape mismatch,
    # and overwrite keeps prev_entry live until post-rename + self-eviction & oversize guards
    cdir = tmp_path / "vc_r2"
    cache = VisionFeatureSSDCache(cache_dir=cdir, max_size_bytes=2048, max_memory_entries=4, min_rms=1e-4)
    _attach_pending_write_monitor(cache)
    try:
        good = mx.full((2, 8), 1.0, dtype=mx.bfloat16)
        mx.eval(good)
        cache.put("h1", "m", good, grid=[1, 2, 2], numerics="gpu")
        assert _wait_pending_writes(cache)
        key = _composite_key(cache._model_key("m", numerics="gpu"), "h1")
        ssd_fp = cache._ssd_index[key].file_path
        assert ssd_fp.exists()

        # #7: warm memory-LRU hit MUST NOT call _validate_features again at same min_rms!
        with patch.object(
            VisionFeatureSSDCache,
            "_validate_features",
            side_effect=AssertionError("warm memory hit must not re-run GPU .item() validation"),
        ):
            hit = cache.get("h1", "m", numerics="gpu", expected_shape=(2, 8), expected_dtype=mx.bfloat16)
        assert hit is not None
        # Warm memory-LRU shape mismatch returns None WITHOUT evicting the valid entry
        assert cache.get("h1", "m", numerics="gpu", expected_shape=(9, 9)) is None
        with cache._memory_lock:
            assert key in cache._memory_cache

        # Stricter caller min_rms returns None WITHOUT evicting the valid memory entry
        assert cache.get("h1", "m", numerics="gpu", min_rms=10.0) is None
        with cache._memory_lock:
            assert key in cache._memory_cache
            assert cache._memory_validated_ref[key][0] is good

        # Evict memory entry explicitly so SSD mismatch checks run against disk
        with cache._memory_lock:
            cache._memory_cache.pop(key, None)
            cache._memory_entry_bytes.pop(key, None)
            cache._memory_grid.pop(key, None)
            cache._memory_validated_ref.pop(key, None)

        # #6: SSD shape/dtype mismatch returns None WITHOUT deleting the valid SSD file!
        assert cache.get("h1", "m", numerics="gpu", expected_shape=(9, 9)) is None
        assert cache.get("h1", "m", numerics="gpu", expected_dtype=mx.float32) is None
        assert ssd_fp.exists() and key in cache._ssd_index
        # Valid load still succeeds afterwards!
        assert cache.get("h1", "m", numerics="gpu", expected_shape=(2, 8), expected_dtype=mx.bfloat16) is not None

        # Oversize entry (> max_size_bytes) skipped cleanly without leaving orphan or pending retry
        huge = mx.full((256, 16), 1.0, dtype=mx.bfloat16)
        mx.eval(huge)
        cache.put("huge", "m", huge, grid=[1, 16, 16], numerics="gpu")
        assert _wait_pending_writes(cache)
        huge_key = _composite_key(cache._model_key("m", numerics="gpu"), "huge")
        assert huge_key not in cache._ssd_index
        assert huge_key not in cache._pending_overwrite_requests

        # Real coalesced overwrite retry drained through _writer_loop()
        # with ZERO MLX (_extract_tensor_bytes) calls on vision-cache-writer thread!
        first_started = threading.Event()
        release_first = threading.Event()
        write_calls: list[str] = []
        writer_mlx_violations: list[str] = []
        real_write_st = vfc_mod._write_safetensors_no_mx
        real_extract = vfc_mod._extract_tensor_bytes

        def _gated_write(path: str, tensors_raw: Any, metadata: dict[str, str]) -> int:
            write_calls.append(metadata.get("grid_thw", ""))
            if len(write_calls) == 1:
                first_started.set()
                release_first.wait(timeout=5.0)
            return real_write_st(path, tensors_raw, metadata)

        def _guard_extract(arr: Any) -> Any:
            if threading.current_thread().name == "vision-cache-writer":
                writer_mlx_violations.append(threading.current_thread().name)
                raise AssertionError("MLX extraction called on vision-cache-writer thread")
            return real_extract(arr)

        updated = mx.full((2, 8), 2.0, dtype=mx.bfloat16)
        mx.eval(updated)
        retry_key = _composite_key(cache._model_key("m", numerics="gpu"), "h_retry")
        with (
            patch.object(vfc_mod, "_write_safetensors_no_mx", side_effect=_gated_write),
            patch.object(vfc_mod, "_extract_tensor_bytes", side_effect=_guard_extract),
        ):
            cache.put("h_retry", "m", good, grid=[1, 2, 2], numerics="gpu")
            assert first_started.wait(timeout=5.0)
            # While first write is live on vision-cache-writer, enqueue coalesced overwrite
            cache.put(
                "h_retry",
                "m",
                updated,
                grid=[1, 4, 4],
                numerics="gpu",
                force_overwrite=True,
            )
            assert retry_key in cache._pending_overwrite_requests
            release_first.set()
            assert _wait_pending_writes(
                cache,
                lambda: retry_key not in cache._pending_overwrite_requests
                and len(write_calls) == 2,
            )
        assert not writer_mlx_violations
        assert cache._ssd_index[retry_key].grid == [1, 4, 4]
        with cache._memory_lock:
            cache._memory_cache.pop(retry_key, None)
            cache._memory_entry_bytes.pop(retry_key, None)
            cache._memory_grid.pop(retry_key, None)
            cache._memory_validated_ref.pop(retry_key, None)
        reloaded = cache.get("h_retry", "m", numerics="gpu")
        assert reloaded is not None and mx.array_equal(reloaded, updated)

        # Skip-unchanged path atomically pops & submits pending pure-Python retry
        prep_retry = cache._prepare_ssd_write_payload(
            "h_retry", "m#numerics=gpu", good, [1, 8, 8]
        )
        with cache._pending_lock:
            cache._pending_overwrite_requests[retry_key] = (
                "h_retry",
                "m#numerics=gpu",
                prep_retry,
                [1, 8, 8],
                True,
            )
        cache._enqueue_ssd_write(
            retry_key, "h_retry", "m#numerics=gpu", updated, [1, 4, 4], force_overwrite=False
        )
        assert _wait_pending_writes(
            cache,
            lambda: retry_key not in cache._pending_overwrite_requests,
        )
        assert cache._ssd_index[retry_key].grid == [1, 8, 8]

        # Oversize write retries any smaller valid coalesced overwrite instead of discarding it
        with cache._pending_lock:
            cache._pending_overwrite_requests[retry_key] = (
                "h_retry",
                "m#numerics=gpu",
                prep_retry,
                [1, 9, 9],
                True,
            )
        cache._submit_prepared_ssd_write(
            retry_key,
            "h_retry",
            "m#numerics=gpu",
            ({}, {}, 1, cache._max_size_bytes + 1),
            new_grid=[1, 9, 9],
            force_overwrite=True,
        )
        assert _wait_pending_writes(
            cache,
            lambda: retry_key not in cache._pending_overwrite_requests,
        )
        assert cache._ssd_index[retry_key].grid == [1, 9, 9]

        # Oversize write with no pending retry clears tracking immediately
        cache._submit_prepared_ssd_write(
            "oversize_only",
            "h_ov",
            "m#numerics=gpu",
            ({}, {}, 1, cache._max_size_bytes + 1),
            new_grid=[1, 2, 2],
            force_overwrite=True,
        )
        assert "oversize_only" not in cache._pending_write_keys
        assert "oversize_only" not in cache._pending_overwrite_requests

        # exclude_key prevents self-eviction when another entry is present
        cache.put("h2", "m", good, grid=[1, 2, 2], numerics="gpu")
        assert _wait_pending_writes(cache)
        key2 = _composite_key(cache._model_key("m", numerics="gpu"), "h2")
        with cache._ssd_lock:
            saved_max = cache._max_size_bytes
            cache._max_size_bytes = 1
            cache._evict_ssd_if_needed(exclude_key=key)
            cache._max_size_bytes = saved_max
        assert key in cache._ssd_index and key2 not in cache._ssd_index

        # Failed overwrite leaves prev_entry live & intact on disk
        prev_entry = cache._ssd_index[key]
        with patch("omlx.cache.vision_feature_cache._write_safetensors_no_mx", side_effect=OSError("disk err")):
            cache.put("h1", "m", good, grid=[1, 4, 4], numerics="gpu", force_overwrite=True)
            assert _wait_pending_writes(cache)
        assert cache._ssd_index[key] is prev_entry
        assert ssd_fp.exists()

        # Full write queue during non-overwrite drops cleanly without dangling index or retry entry
        key3 = _composite_key(cache._model_key("m", numerics="gpu"), "h3")
        with cache._pending_lock:
            cache._pending_overwrite_requests[key3] = (
                "h3",
                "m#numerics=gpu",
                prep_retry,
                [1, 2, 2],
                True,
            )
        with patch.object(cache._write_queue, "put_nowait", side_effect=queue.Full):
            cache.put("h3", "m", good, grid=[1, 2, 2], numerics="gpu")
        assert key3 not in cache._ssd_index
        assert key3 not in cache._pending_write_keys
        assert key3 not in cache._pending_overwrite_requests
    finally:
        cache.close()

    # #10: DualAneVisionExecutor true LRU + close() shuts down pool before clearing cache
    pol = AneViTRoutingPolicy(enabled=True, w0_5_verified=True, fused_sdpa_available=False)

    class _P:
        def __init__(self, outs: list[list[int]]):
            self.outs = outs

        def evaluate(self, inputs: list[mx.array]) -> list[mx.array]:
            return [mx.ones(tuple(s), dtype=mx.float16) for s in self.outs]

    exe = DualAneVisionExecutor(
        model.vision, model.aligner, policy=pol,
        compile_fn=lambda mil, b, ins, outs, die: _P(outs),
        max_cached_shapes=2,
    )
    exe.encode_single_image_on_die(mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16), 2, 2, die_id=1)
    exe.encode_single_image_on_die(mx.zeros((9, 3, 14, 14), dtype=mx.bfloat16), 3, 3, die_id=1)
    # Touch (2,2) again so (3,3) becomes LRU victim!
    exe.encode_single_image_on_die(mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16), 2, 2, die_id=1)
    exe.encode_single_image_on_die(mx.zeros((16, 3, 14, 14), dtype=mx.bfloat16), 4, 4, die_id=1)
    keys_left = [k[0] for k in exe._program_cache]
    assert 4 in keys_left and 16 in keys_left and 9 not in keys_left
    exe.close()
    assert len(exe._program_cache) == 0
    with pytest.raises(RuntimeError, match="closed"):
        exe._get_or_compile_programs(2, 2, 1)


def test_np12_vision_cache_and_vlm_branch_edges(tmp_path: Path) -> None:
    """Cover remaining real edge/error branches across image.py, model.py, vision_feature_cache.py, and vlm.py."""
    # 1. omlx/utils/image.py: vision_config=None branches -> 100% line & 100% branch
    img = Image.new("RGB", (14, 14), color=(10, 20, 30))
    assert compute_image_hash([img], vision_config=None) == compute_image_hash([img])
    assert compute_per_image_hashes([img], vision_config=None) == compute_per_image_hashes([img])
    assert image_hash_prefixes([img], vision_config=None) == image_hash_prefixes([img])
    assert compute_image_hash([], vision_config=None) is None

    # 2. omlx/patches/deepseek_v41/model.py: edge/error branches + lazy ANE executor creation
    no_vis_cfg = _tiny_v41_config(vision_n_layers=0)
    no_vis_model = Model(no_vis_cfg)
    with pytest.raises(ValueError, match="No vision encoder"):
        no_vis_model.encode_images(mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16), image_grids=[(2, 2)])

    vis_cfg = _tiny_v41_config()
    vis_model = Model(vis_cfg)
    fake_exec = SimpleNamespace(
        encode_images_async=lambda slices, grids: [mx.ones((1, vis_cfg.dim), dtype=mx.bfloat16)] * len(grids)
    )
    with patch("omlx.patches.deepseek_v41.model.DualAneVisionExecutor", return_value=fake_exec) as ctor:
        out_ane = vis_model.encode_images(
            mx.zeros((4, 3, 14, 14), dtype=mx.bfloat16),
            image_grids=[(2, 2)],
            vision_backend=VISION_BACKEND_ANE_M2,
        )
        assert ctor.call_count == 1
        assert len(out_ane) == 1

    tok_ids = mx.array([[1, vis_cfg.image_token_id, 2]])
    with pytest.raises(ValueError, match="count differs"):
        vis_model.get_input_embeddings(
            tok_ids,
            image_grids=[(2, 2)],
            image_spans=[(1, 1)],
            image_types=[[1]],
            cached_image_features=[mx.ones((1, vis_cfg.dim)), mx.ones((1, vis_cfg.dim))],
        )
    with pytest.raises(ValueError, match="rows do not match"):
        vis_model.get_input_embeddings(
            tok_ids,
            image_grids=[(2, 2)],
            image_spans=[(1, 1)],
            image_types=[[1]],
            cached_image_features=mx.ones((3, vis_cfg.dim)),
        )
    emb_single = vis_model.get_input_embeddings(
        tok_ids,
        image_grids=[(2, 2)],
        image_spans=[(1, 1)],
        image_types=[[1]],
        cached_image_features=mx.ones((1, vis_cfg.dim), dtype=mx.bfloat16),
    )
    assert emb_single.inputs_embeds.shape == (1, 3, vis_cfg.dim)

    # 3. omlx/cache/vision_feature_cache.py: validation, list payload, coalesced errors & skip-retry branches
    assert VisionFeatureSSDCache._features_finite([]) is False
    assert VisionFeatureSSDCache._matches_shape_dtype([]) is False
    assert VisionFeatureSSDCache._validate_features(mx.zeros((0, 4)), min_rms=0.1) is False
    assert VisionFeatureSSDCache._validate_features([]) is False

    list_payload = VisionFeatureSSDCache._prepare_ssd_write_payload(
        "hl", "m#numerics=gpu", [mx.ones((2, 4)), mx.ones((2, 4))], [1, 2, 2]
    )
    assert list_payload[2] == 2 and "feature_0" in list_payload[0] and "feature_1" in list_payload[0]

    cache = VisionFeatureSSDCache(
        cache_dir=tmp_path / "vfc_edges",
        max_size_bytes=4096,
        min_rms=1e-4,
    )
    _attach_pending_write_monitor(cache)
    try:
        good = mx.full((2, 8), 1.0, dtype=mx.bfloat16)
        mx.eval(good)
        cache.put("hk", "m", good, grid=[1, 2, 2], numerics="gpu")
        assert _wait_pending_writes(cache)
        ck = _composite_key(cache._model_key("m", numerics="gpu"), "hk")

        # Memory hit re-validating missing metadata + stricter eff_min_rms that passes
        with cache._memory_lock:
            cache._memory_validated_ref.pop(ck, None)
        assert cache.get("hk", "m", numerics="gpu") is not None
        assert cache.get("hk", "m", numerics="gpu", min_rms=0.5) is not None
        with cache._memory_lock:
            assert cache._memory_validated_ref[ck][1] == pytest.approx(0.5)

        # Duplicate non-overwrite without grid returns immediately
        with cache._pending_lock:
            cache._pending_write_keys.add("dup_k")
        cache._enqueue_ssd_write("dup_k", "dup", "m#numerics=gpu", good, None, force_overwrite=False)
        with cache._pending_lock:
            cache._pending_write_keys.discard("dup_k")

        # Coalesced _prepare_ssd_write_payload exception + oversize skip
        with cache._pending_lock:
            cache._pending_write_keys.add("coal_err")
        with patch.object(cache, "_prepare_ssd_write_payload", side_effect=RuntimeError("boom")):
            cache._enqueue_ssd_write("coal_err", "ce", "m#numerics=gpu", good, [1, 2, 2], force_overwrite=True)
        with patch.object(cache, "_prepare_ssd_write_payload", return_value=({}, {}, 1, 999999)):
            cache._enqueue_ssd_write("coal_err", "ce", "m#numerics=gpu", good, [1, 2, 2], force_overwrite=True)
        with cache._pending_lock:
            cache._pending_write_keys.discard("coal_err")

        # Initial _prepare_ssd_write_payload exception discards pending key & retry
        with cache._pending_lock:
            cache._pending_overwrite_requests["init_err"] = ("ie", "m#numerics=gpu", list_payload, [1, 2, 2], True)
        with patch.object(cache, "_prepare_ssd_write_payload", side_effect=RuntimeError("boom")):
            cache._enqueue_ssd_write("init_err", "ie", "m#numerics=gpu", good, [1, 2, 2], force_overwrite=False)
        assert "init_err" not in cache._pending_write_keys
        assert "init_err" not in cache._pending_overwrite_requests

        # Coalesced race where key cleared before re-acquiring _pending_lock
        orig_prep = cache._prepare_ssd_write_payload

        def _prep_and_clear(*args: Any, **kwargs: Any) -> Any:
            res = orig_prep(*args, **kwargs)
            with cache._pending_lock:
                cache._pending_write_keys.discard("race_k")
            return res

        with cache._pending_lock:
            cache._pending_write_keys.add("race_k")
        with (
            patch.object(cache, "_prepare_ssd_write_payload", side_effect=_prep_and_clear),
            patch.object(cache, "_submit_prepared_ssd_write") as sub_spy,
        ):
            cache._enqueue_ssd_write("race_k", "rk", "m#numerics=gpu", good, [1, 2, 2], force_overwrite=True)
        assert sub_spy.call_count == 1
        with cache._pending_lock:
            cache._pending_write_keys.discard("race_k")

        # _submit_prepared_ssd_write skip-existing pops pending overwrite retry
        prep_ok = orig_prep("hk", "m#numerics=gpu", good, [1, 4, 4])
        with cache._pending_lock:
            cache._pending_write_keys.add(ck)
            cache._pending_overwrite_requests[ck] = ("hk", "m#numerics=gpu", prep_ok, [1, 4, 4], True)
        cache._submit_prepared_ssd_write(ck, "hk", "m#numerics=gpu", prep_ok, new_grid=[1, 2, 2], force_overwrite=False)
        assert _wait_pending_writes(cache, lambda: ck not in cache._pending_overwrite_requests)
        assert cache._ssd_index[ck].grid == [1, 4, 4]
    finally:
        cache.close()

    # 4. omlx/engine/vlm.py: fast-path guard branches
    eng_stub: Any = object.__new__(VLMBatchedEngine)
    eng_stub._model_name = "m"
    eng_stub._vlm_model = None
    eng_stub._vision_cache = None
    eng_stub._processor = SimpleNamespace(tokenizer=None)
    assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("p", [img]) is None

    eng_stub._vlm_model = vis_model
    eng_stub._vision_cache = SimpleNamespace(
        get=lambda *a, **kw: None,
        get_grid=lambda *a, **kw: None,
        put=lambda *a, **kw: None,
    )
    assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("p", [img]) is None

    eng_stub._processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda p, add_special_tokens=False: [1, 2]))
    assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("p", [img]) is None

    # Exception inside fast path -> returns None safely
    eng_stub._processor = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda p, add_special_tokens=False: (_ for _ in ()).throw(RuntimeError("tok")))
    )
    assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("p", [img]) is None

    # Partial-hit encode length mismatch -> returns None safely
    nh_p, nw_p, bh_p, bw_p = plan_image_grid(img.width, img.height, vis_cfg)
    exp_h = bh_p // int(vis_cfg.vision_patch_size)
    exp_w = bw_p // int(vis_cfg.vision_patch_size)
    eng_stub._processor = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda p, add_special_tokens=False: [vis_cfg.image_token_id, vis_cfg.image_token_id])
    )
    with (
        patch.object(
            vis_model,
            "encode_images",
            return_value=[],
        ),
        patch.object(
            eng_stub._vision_cache,
            "get",
            side_effect=[mx.ones((nh_p * nw_p, vis_cfg.dim)), None],
        ),
        patch.object(
            eng_stub._vision_cache,
            "get_grid",
            side_effect=[[1, exp_h, exp_w], None],
        ),
    ):
        assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("ii", [img, img]) is None


def test_np12_vision_cache_validation_and_overwrite_invariants(tmp_path: Path) -> None:
    # 1. Cache-before-check ordering: mismatched row count must NOT persist to vision_cache.
    vis_cfg = _tiny_v41_config()
    vis_model = _make_v41_model_with_nonzero_weights(vis_cfg)
    eng_stub: Any = object.__new__(VLMBatchedEngine)
    eng_stub._model_name = "m"
    eng_stub._vlm_model = vis_model
    eng_stub._vision_cache = VisionFeatureSSDCache(cache_dir=None)
    img = Image.new("RGB", (28, 28), color=(32, 64, 96))
    nh_p, nw_p, best_h, best_w = plan_image_grid(img.width, img.height, vis_cfg)
    exp_h = best_h // vis_cfg.vision_patch_size
    exp_w = best_w // vis_cfg.vision_patch_size
    eng_stub._processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            encode=lambda p, add_special_tokens=False: [
                vis_cfg.image_token_id,
                vis_cfg.image_token_id,
            ]
        )
    )
    bad_miss = mx.ones((nh_p * nw_p + 1, vis_cfg.dim), dtype=mx.bfloat16)
    put_calls: list[Any] = []
    with (
        patch.object(vis_model, "encode_images", return_value=[bad_miss]),
        patch.object(
            eng_stub._vision_cache,
            "get",
            side_effect=[mx.ones((nh_p * nw_p, vis_cfg.dim), dtype=mx.bfloat16), None],
        ),
        patch.object(
            eng_stub._vision_cache,
            "get_grid",
            side_effect=[[1, exp_h, exp_w], None],
        ),
        patch.object(
            eng_stub._vision_cache,
            "put",
            side_effect=lambda *a, **kw: put_calls.append((a, kw)),
        ),
    ):
        assert eng_stub._try_build_deepseek_v41_cached_vision_inputs("ii", [img, img]) is None
    assert put_calls == []

    # 2. ane.py narrow TypeError catch: unrelated TypeError must propagate cleanly.
    wb = mx.zeros((16,), dtype=mx.uint8)

    def _bad_type(*_a: Any, **_kw: Any) -> Any:
        raise TypeError("input_dim must be int")

    fake_ext_type = SimpleNamespace(ane_compile_program=_bad_type)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_type),
    ):
        with pytest.raises(TypeError, match="input_dim must be int"):
            ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=1)
        with pytest.raises(TypeError, match="input_dim must be int"):
            ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=0)

    def _five_arg(mil: str, blob: Any, in_d: int, out_d: int, seq: int) -> str:
        return f"ok:{in_d}:{out_d}:{seq}"

    fake_ext_5 = SimpleNamespace(ane_compile_program=_five_arg)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_5),
    ):
        assert ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=0) == "ok:4:4:2"
        with pytest.raises(RuntimeError, match="does not support ANE instance pinning"):
            ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=1)

    def _kw_err(*_a: Any, **_kw: Any) -> Any:
        raise TypeError("got an unexpected keyword argument 'ane_instance'")

    fake_ext_kw = SimpleNamespace(ane_compile_program=_kw_err)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_kw),
        pytest.raises(RuntimeError, match="does not support ANE instance pinning"),
    ):
        ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=2)

    def _nb_err(*_a: Any, **_kw: Any) -> Any:
        raise TypeError("ane_compile_program(): incompatible function arguments")

    fake_ext_nb = SimpleNamespace(ane_compile_program=_nb_err)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_nb),
        pytest.raises(RuntimeError, match="does not support ANE instance pinning"),
    ):
        ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=1)

    def _nb_bad_type(*_a: Any, **_kw: Any) -> Any:
        raise TypeError("incompatible function arguments: expected Tensor")

    fake_ext_nb_bad = SimpleNamespace(ane_compile_program=_nb_bad_type)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_nb_bad),
        pytest.raises(TypeError, match="expected Tensor"),
    ):
        ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=1)

    def _nb_inst_type(*_a: Any, **_kw: Any) -> Any:
        raise TypeError("ane_compile_program(): incompatible function arguments for 'ane_instance'")

    fake_ext_nb_inst = SimpleNamespace(ane_compile_program=_nb_inst_type)
    with (
        patch.object(ane_mod, "ane_available", return_value=True),
        patch.object(ane_mod, "_ext", fake_ext_nb_inst),
        pytest.raises(TypeError, match="ane_instance"),
    ):
        ane_mod.ane_compile_program("mil", wb, 4, 4, 2, ane_instance=1)

    # 3. VisionFeatureSSDCache.get() must NOT hold _memory_lock across _validate_features().
    cache = VisionFeatureSSDCache(cache_dir=tmp_path / "vc_lock", min_rms=1e-4)
    try:
        good = mx.full((2, 8), 1.0, dtype=mx.bfloat16)
        zero = mx.zeros((2, 8), dtype=mx.bfloat16)
        mx.eval(good, zero)
        cache.put("ok_k", "m", good, grid=[1, 2, 2])
        cache.put("bad_k", "m", zero, grid=[1, 2, 2])
        k_ok = _composite_key(cache._model_key("m"), "ok_k")
        k_bad = _composite_key(cache._model_key("m"), "bad_k")
        with cache._memory_lock:
            cache._memory_cache[k_bad] = zero
            cache._memory_entry_bytes[k_bad] = int(zero.nbytes)
            cache._memory_validated_ref.pop(k_ok, None)
            cache._memory_validated_ref.pop(k_bad, None)

        lock_states: list[bool] = []
        orig_validate = cache._validate_features

        def _spy_validate(feat: Any, *, min_rms: float | None = None) -> bool:
            lock_states.append(cache._memory_lock.locked())
            return orig_validate(feat, min_rms=min_rms)

        with patch.object(cache, "_validate_features", side_effect=_spy_validate):
            assert cache.get("ok_k", "m") is not None
            assert cache.get("bad_k", "m") is None
        assert lock_states == [False, False]
        with cache._memory_lock:
            assert k_bad not in cache._memory_cache
    finally:
        cache.close()

    # 4. VisionFeatureSSDCache._model_key() treats empty string "" identically to None.
    empty_num = VisionFeatureSSDCache(cache_dir=None, numerics="")
    try:
        assert empty_num._model_key("m", numerics="gpu") == "m#numerics=gpu"
        assert empty_num._model_key("m", numerics="") == "m"
        assert empty_num._model_key("m", numerics=None) == "m"
    finally:
        empty_num.close()

    base_num = VisionFeatureSSDCache(cache_dir=None, numerics="base")
    try:
        assert base_num._model_key("m", numerics="") == "m#numerics=base"
        assert base_num._model_key("m", numerics="gpu") == "m#numerics=base|gpu"
        assert base_num._model_key("m", numerics="base") == "m#numerics=base"
    finally:
        base_num.close()

    # 5. _encode_missing_vision_features must NOT persist mismatched features to cache.
    pv_2 = mx.zeros((exp_h * exp_w * 2, 12), dtype=mx.float32)
    miss_puts: list[Any] = []
    enc_calls: list[Any] = []
    cached_hit = mx.ones((nh_p * nw_p, vis_cfg.dim), dtype=mx.bfloat16)

    def _spy_enc(*a: Any, **kw: Any) -> list[mx.array]:
        enc_calls.append((a, kw))
        return [bad_miss]

    assert eng_stub.model_type == "deepseek_v41"
    with (
        patch.object(vis_model, "encode_images", side_effect=_spy_enc),
        patch.object(
            eng_stub._vision_cache,
            "put",
            side_effect=lambda *a, **kw: miss_puts.append((a, kw)),
        ),
    ):
        out_miss = eng_stub._encode_missing_vision_features(
            pv_2,
            {"image_grids": [(exp_h, exp_w), (exp_h, exp_w)]},
            [cached_hit, None],
            ["h0", "h1"],
            nh_p * nw_p * 2,
        )
    assert len(enc_calls) == 1
    assert out_miss is None
    assert miss_puts == []

    # 6. _encode_missing_vision_features rejects image_types length mismatch cleanly.
    enc_calls_mismatch: list[int] = []

    def _record_enc_call(*_a: Any, **_kw: Any) -> list[Any]:
        enc_calls_mismatch.append(1)
        return []

    with patch.object(
        vis_model,
        "encode_images",
        side_effect=_record_enc_call,
    ):
        assert (
            eng_stub._encode_missing_vision_features(
                pv_2,
                {
                    "image_grids": [(exp_h, exp_w), (exp_h, exp_w)],
                    "image_types": [[1] * (nh_p * nw_p)],
                },
                [cached_hit, None],
                ["h0", "h1"],
                nh_p * nw_p * 2,
            )
            is None
        )
    assert enc_calls_mismatch == []
    eng_stub._vision_cache.close()

    # 7. Coalesced _pending_overwrite_requests preserves force_overwrite=True and prev grid.
    coalesce_cache = VisionFeatureSSDCache(cache_dir=tmp_path / "vc_coal", min_rms=1e-4)
    _attach_pending_write_monitor(coalesce_cache)
    try:
        t_feat = mx.full((2, 8), 1.0, dtype=mx.bfloat16)
        mx.eval(t_feat)
        ck_c = _composite_key(coalesce_cache._model_key("m"), "ck")
        # Hold writer thread idle by registering in-flight key before submitting.
        with coalesce_cache._pending_lock:
            coalesce_cache._pending_write_keys.add(ck_c)
        coalesce_cache._enqueue_ssd_write(
            ck_c, "ck", "m", t_feat, grid=[1, 2, 2], force_overwrite=True
        )
        coalesce_cache._enqueue_ssd_write(
            ck_c, "ck", "m", t_feat, grid=None, force_overwrite=False
        )
        with coalesce_cache._pending_lock:
            merged_req = coalesce_cache._pending_overwrite_requests[ck_c]
            coalesce_cache._pending_write_keys.discard(ck_c)
            coalesce_cache._pending_overwrite_requests.pop(ck_c, None)
        assert merged_req[3] == [1, 2, 2]
        assert merged_req[4] is True

        # 7b. Coalesced grid=None overwrite preserves the in-flight first write's grid.
        coalesce_cache._pending_write_grids[ck_c] = [1, 3, 5]
        with coalesce_cache._pending_lock:
            coalesce_cache._pending_write_keys.add(ck_c)
        coalesce_cache._enqueue_ssd_write(
            ck_c, "ck", "m", t_feat, grid=None, force_overwrite=True
        )
        with coalesce_cache._pending_lock:
            preserved_req = coalesce_cache._pending_overwrite_requests[ck_c]
            coalesce_cache._pending_write_keys.discard(ck_c)
            coalesce_cache._pending_write_grids.pop(ck_c, None)
            coalesce_cache._pending_overwrite_requests.pop(ck_c, None)
        assert preserved_req[3] == [1, 3, 5]
        assert preserved_req[4] is True

        # 7c. put() enforces max(self._min_rms, min_rms) so weaker overrides cannot bypass cache floor.
        weak_feat = mx.full((2, 8), 1e-5, dtype=mx.bfloat16)
        mx.eval(weak_feat)
        coalesce_cache.put("weak_k", "m", weak_feat, grid=[1, 2, 2], min_rms=1e-7)
        assert coalesce_cache.get("weak_k", "m", min_rms=1e-7) is None

        # 8. SSD promotion records max(self._min_rms, eff_min_rms).
        coalesce_cache.put("p_ssd", "m", t_feat, grid=[1, 2, 2])
        pk = _composite_key(coalesce_cache._model_key("m"), "p_ssd")
        assert _wait_pending_writes(
            coalesce_cache,
            lambda: pk in coalesce_cache._ssd_index,
        )
        with coalesce_cache._memory_lock:
            coalesce_cache._memory_cache.pop(pk, None)
            coalesce_cache._memory_entry_bytes.pop(pk, None)
            coalesce_cache._memory_validated_ref.pop(pk, None)
        assert coalesce_cache.get("p_ssd", "m", min_rms=1e-6) is not None
        with coalesce_cache._memory_lock:
            assert coalesce_cache._memory_validated_ref[pk][1] == pytest.approx(1e-4)
    finally:
        coalesce_cache.close()


def _write_synthetic_safetensors(
    path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> None:
    header: dict[str, Any] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _load_verify_np12_mod() -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "verify_np12_w05_fifo.py"
    spec = importlib.util.spec_from_file_location("verify_np12_w05_fifo_cov_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_np12_w05_fifo_complete_branches_and_fail_closed(tmp_path: Path) -> None:
    """Pure-CPU branch coverage for scripts/verify_np12_w05_fifo.py helpers, errors, and CLI."""
    v_mod = _load_verify_np12_mod()
    repo_root = v_mod.REPO_ROOT

    # 1. _rel_l2 and _cos_sim edge branches
    assert v_mod._rel_l2(np.array([1.0]), np.array([0.0])) == pytest.approx(1.0)
    assert v_mod._rel_l2(np.array([1.0]), np.array([2.0])) == pytest.approx(0.5)
    assert v_mod._cos_sim(np.zeros(4), np.zeros(4)) == pytest.approx(1.0)
    assert v_mod._cos_sim(np.zeros(4), np.ones(4)) == pytest.approx(0.0)
    assert v_mod._cos_sim(np.ones(4), np.ones(4)) == pytest.approx(1.0)

    # 2. _snapshot_vm_stat parsing (16 KiB, 4 KiB, non-digit ignored, incomplete, FileNotFoundError)
    vm_16k = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pageouts:                                   12.\n"
        "Swapouts:                                    0.\n"
        "Pages occupied by compressor:            65536.\n"
    )
    with patch.object(v_mod.subprocess, "check_output", return_value=vm_16k):
        s16 = v_mod._snapshot_vm_stat()
        assert s16 is not None and s16["pageouts"] == 12 and s16["compressor_gib"] == pytest.approx(1.0)
    vm_4k = (
        "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
        "Pageouts:                                    3.\n"
        "Swapouts:                                    1.\n"
        "Pages occupied by compressor:           262144.\n"
    )
    with patch.object(v_mod.subprocess, "check_output", return_value=vm_4k):
        s4 = v_mod._snapshot_vm_stat()
        assert s4 is not None and s4["swapouts"] == 1 and s4["compressor_gib"] == pytest.approx(1.0)
    vm_nondigit = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pageouts:                                  abc.\n"
        "Swapouts:                                    0.\n"
        "Pages occupied by compressor:                0.\n"
    )
    with patch.object(v_mod.subprocess, "check_output", return_value=vm_nondigit):
        assert v_mod._snapshot_vm_stat() is None
    with patch.object(v_mod.subprocess, "check_output", side_effect=FileNotFoundError("missing")):
        assert v_mod._snapshot_vm_stat() is None

    # 3. _check_ane_multi_io_in_child & _ensure_quant_matmul_ane_ext (success + fail-closed)
    with patch.object(
        v_mod.subprocess,
        "run",
        side_effect=[subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 1)],
    ):
        assert v_mod._check_ane_multi_io_in_child() is True
        assert v_mod._check_ane_multi_io_in_child() is False

    fake_ane_ok = SimpleNamespace(ane_multi_io_available=lambda: True)
    fake_qm_ok = SimpleNamespace(ane=fake_ane_ok)
    saved_path = list(sys.path)
    try:
        sys.path[:] = [p for p in sys.path if p != str(repo_root)]
        with (
            patch.object(v_mod, "_check_ane_multi_io_in_child", side_effect=[False, True]),
            patch.object(v_mod.subprocess, "check_call", return_value=0) as build_mock,
            patch.dict(
                "sys.modules",
                {
                    "omlx.custom_kernels.quant_matmul": fake_qm_ok,
                    "omlx.custom_kernels.quant_matmul.ane": fake_ane_ok,
                },
            ),
        ):
            v_mod._ensure_quant_matmul_ane_ext()
            assert "--with-custom-kernel" in build_mock.call_args.args[0]
            assert str(repo_root) in sys.path
    finally:
        sys.path[:] = saved_path

    with (
        patch.object(v_mod, "_check_ane_multi_io_in_child", side_effect=[False, False]),
        patch.object(v_mod.subprocess, "check_call", return_value=0),
        pytest.raises(RuntimeError, match="still False"),
    ):
        v_mod._ensure_quant_matmul_ane_ext()

    fake_ane_bad = SimpleNamespace(ane_multi_io_available=lambda: False)
    with (
        patch.object(v_mod, "_check_ane_multi_io_in_child", return_value=True),
        patch.dict(
            "sys.modules",
            {
                "omlx.custom_kernels.quant_matmul": SimpleNamespace(ane=fake_ane_bad),
                "omlx.custom_kernels.quant_matmul.ane": fake_ane_bad,
            },
        ),
        pytest.raises(RuntimeError, match="False in parent"),
    ):
        v_mod._ensure_quant_matmul_ane_ext()

    # 4. _load_real_compact_vit_weights covering BF16, F32, F16, and unsupported dtype error
    def _bf16_bytes(arr: np.ndarray) -> bytes:
        return bytes((arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes())

    d_t = 64
    w_model = tmp_path / "model_dir"
    w_model.mkdir()
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "vision.patch_embed.proj.weight": ("BF16", (d_t, 12), _bf16_bytes(np.ones((d_t, 12), np.float32))),
        "vision.patch_embed.proj.bias": ("F32", (d_t,), np.zeros((d_t,), np.float32).tobytes()),
        "vision.norm.weight": ("F16", (d_t,), np.ones((d_t,), np.float16).tobytes()),
        "aligner.w1.weight": ("F32", (d_t, d_t * 9), np.zeros((d_t, d_t * 9), np.float32).tobytes()),
        "aligner.w1.bias": ("F32", (d_t,), np.zeros((d_t,), np.float32).tobytes()),
        "aligner.w2.weight": ("F32", (d_t, d_t), np.zeros((d_t, d_t), np.float32).tobytes()),
        "aligner.w2.bias": ("F32", (d_t,), np.zeros((d_t,), np.float32).tobytes()),
        "vision.blocks.0.norm1.weight": ("F32", (d_t,), np.ones((d_t,), np.float32).tobytes()),
        "vision.blocks.0.attn.wqkv.weight": ("F32", (3 * d_t, d_t), np.zeros((3 * d_t, d_t), np.float32).tobytes()),
        "vision.blocks.0.attn.wqkv.bias": ("F32", (3 * d_t,), np.zeros((3 * d_t,), np.float32).tobytes()),
        "vision.blocks.0.attn.wo.weight": ("F32", (d_t, d_t), np.zeros((d_t, d_t), np.float32).tobytes()),
        "vision.blocks.0.attn.wo.bias": ("F32", (d_t,), np.zeros((d_t,), np.float32).tobytes()),
        "vision.blocks.0.norm2.weight": ("F32", (d_t,), np.ones((d_t,), np.float32).tobytes()),
        "vision.blocks.0.ffn.w1.weight": ("F32", (2 * d_t, d_t), np.zeros((2 * d_t, d_t), np.float32).tobytes()),
        "vision.blocks.0.ffn.w2.weight": ("F32", (d_t, d_t), np.zeros((d_t, d_t), np.float32).tobytes()),
    }
    _write_synthetic_safetensors(w_model / "shard.safetensors", tensors)
    (w_model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    loaded = v_mod._load_real_compact_vit_weights(w_model)
    assert loaded["pe_w"].shape == (d_t, 12) and np.allclose(loaded["pe_w"], 1.0)
    assert loaded["vnorm_w"].shape == (d_t,) and np.allclose(loaded["vnorm_w"], 1.0)

    bad_model = tmp_path / "bad_model"
    bad_model.mkdir()
    bad_tensors = dict(tensors)
    bad_tensors["vision.norm.weight"] = ("I32", (d_t,), np.zeros((d_t,), np.int32).tobytes())
    _write_synthetic_safetensors(bad_model / "shard.safetensors", bad_tensors)
    (bad_model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard.safetensors" for k in bad_tensors}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        v_mod._load_real_compact_vit_weights(bad_model)

    # 5. _validate_w05_results_fail_closed: PASS + every fail-closed rejection branch
    good_w05: dict[str, Any] = {
        "status": "PASS",
        "vm_guard": {"vm_guard_ok": True},
        "items_6_and_8_dual_ane_mil_clpc": {
            "clpc_rootless_available": True,
            "s_max_ane_fused_sdpa": 4096,
            "s_max_ane_dense_16h": 1024,
        },
        "item_7_anemll60_2d_rope": {"all_host_iosurface_pass": True},
        "item_10a_vision_cache_10_breaks": {"remaining_np12_breaks_to_fix": 0},
        "items_1_to_5_vit_aligner_sweep": {
            "S_1521": {
                "img0": {
                    "vit_dual_parity": {"collapsed": 0, "nonfinite": 0, "dual_parity_pass": True},
                    "aligner_dual_parity": {"collapsed": 0, "nonfinite": 0, "dual_parity_pass": True},
                }
            }
        },
        "item_9_b3_to_b7_uma_droop": {"B3": {"uma_droop_pct": 0.1}},
        "item_10b_40l_multimodal_gate2_kld": {"m2_vs_fp32_ref": {"gate2": {"gate2_option_a_pass": True}}},
    }
    v_mod._validate_w05_results_fail_closed(good_w05)

    for mutate_fn, match in (
        (lambda d: d.__setitem__("status", "FAIL"), "status != PASS"),
        (lambda d: d["vm_guard"].__setitem__("vm_guard_ok", False), "vm_guard_ok"),
        (lambda d: d["items_6_and_8_dual_ane_mil_clpc"].__setitem__("clpc_rootless_available", False), "clpc_rootless_available"),
        (
            lambda d: d["items_6_and_8_dual_ane_mil_clpc"].update(s_max_ane_fused_sdpa=0, s_max_ane_dense_16h=0),
            "both fused and dense",
        ),
        (lambda d: d["item_7_anemll60_2d_rope"].__setitem__("all_host_iosurface_pass", False), "2D RoPE failed"),
        (lambda d: d["item_10a_vision_cache_10_breaks"].__setitem__("remaining_np12_breaks_to_fix", 1), "10-break cache audit"),
        (lambda d: d.__setitem__("items_1_to_5_vit_aligner_sweep", {}), "missing or empty"),
        (lambda d: d["items_1_to_5_vit_aligner_sweep"].__setitem__("S_1521", {}), "shape empty"),
        (
            lambda d: d["items_1_to_5_vit_aligner_sweep"]["S_1521"]["img0"]["vit_dual_parity"].__setitem__("dual_parity_pass", False),
            "dual parity failed",
        ),
        (lambda d: d.__setitem__("item_9_b3_to_b7_uma_droop", {}), "uma_droop"),
        (
            lambda d: d["item_10b_40l_multimodal_gate2_kld"]["m2_vs_fp32_ref"]["gate2"].__setitem__("gate2_option_a_pass", False),
            "Gate 2 KLD failed",
        ),
    ):
        bad = copy.deepcopy(good_w05)
        mutate_fn(bad)
        with pytest.raises(RuntimeError, match=match):
            v_mod._validate_w05_results_fail_closed(bad)

    # 6. run_phase_b_live failure (pytest_rc != 0) + mocked PASS + main() default Phase B route
    phase_b_out = tmp_path / "phase_b_out.json"
    args_pb = SimpleNamespace(
        model_path=w_model,
        build_dir=tmp_path / "build",
        w05_script=tmp_path / "w05.py",
        mil_probe_bin=tmp_path / "mil_probe",
        ane_reps=3,
        out=phase_b_out,
    )
    with (
        patch.object(v_mod, "_ensure_quant_matmul_ane_ext"),
        patch.object(v_mod.subprocess, "call", return_value=2),
        pytest.raises(RuntimeError, match="unit/cache verification failed rc=2"),
    ):
        v_mod.run_phase_b_live(args_pb)

    def _fake_w05_call(cmd: list[str]) -> int:
        out_idx = cmd.index("--out") + 1
        Path(cmd[out_idx]).write_text(json.dumps(good_w05), encoding="utf-8")
        return 0

    with (
        patch.object(v_mod, "_ensure_quant_matmul_ane_ext"),
        patch.object(v_mod.subprocess, "call", return_value=0),
        patch.object(v_mod, "_verify_production_ane_executor_live", return_value={"ok": True}),
        patch.object(v_mod.subprocess, "check_call", side_effect=_fake_w05_call),
    ):
        assert v_mod.run_phase_b_live(args_pb) == 0
    saved_pb = json.loads(phase_b_out.read_text(encoding="utf-8"))
    assert saved_pb["mode"] == "phase_b_live" and saved_pb["status"] == "PASS"

    captured_main: dict[str, Any] = {}
    with (
        patch("sys.argv", ["verify_np12_w05_fifo.py"]),
        patch.object(
            v_mod,
            "run_phase_b_live",
            side_effect=lambda a: captured_main.update(out=a.out) or 0,
        ),
    ):
        assert v_mod.main() == 0
    assert (repo_root / "artifacts") not in Path(captured_main["out"]).parents

    # 7. _verify_production_ane_executor_live error branches (ref_col, parity, vm_stat missing & pressure)
    def _synth_weights() -> dict[str, Any]:
        rng = np.random.default_rng(7)
        return {
            "pe_w": rng.normal(0, 0.05, (d_t, 12)).astype(np.float32),
            "pe_b": np.zeros((d_t,), np.float32),
            "vnorm_w": np.ones((d_t,), np.float32),
            "al_w1": rng.normal(0, 0.05, (d_t, d_t * 9)).astype(np.float32),
            "al_b1": np.zeros((d_t,), np.float32),
            "al_w2": rng.normal(0, 0.05, (d_t, d_t)).astype(np.float32),
            "al_b2": np.zeros((d_t,), np.float32),
            "block0": {
                "n1": np.ones((d_t,), np.float32),
                "wqkv_w": rng.normal(0, 0.05, (3 * d_t, d_t)).astype(np.float32),
                "wqkv_b": np.zeros((3 * d_t,), np.float32),
                "wo_w": rng.normal(0, 0.05, (d_t, d_t)).astype(np.float32),
                "wo_b": np.zeros((d_t,), np.float32),
                "n2": np.ones((d_t,), np.float32),
                "w1_w": rng.normal(0, 0.05, (2 * d_t, d_t)).astype(np.float32),
                "w2_w": rng.normal(0, 0.05, (d_t, d_t)).astype(np.float32),
            },
        }

    w_syn = _synth_weights()
    with (
        patch.object(
            ane_vit_mod,
            "run_m2_c4_fixed_vit_aligner_cpu_ref",
            return_value=(np.zeros((144, d_t)), np.zeros((16, d_t)), 1, 0),
        ),
        pytest.raises(RuntimeError, match="CPU ref failed"),
    ):
        v_mod._verify_production_ane_executor_live(w_model, weights=w_syn, check_vm_stat=False)

    with (
        patch.object(
            ane_vit_mod.DualAneVisionExecutor,
            "encode_single_image_on_die",
            return_value=np.full((16, d_t), np.nan, dtype=np.float32),
        ),
        patch.object(v_mod, "_snapshot_vm_stat", return_value=None),
        pytest.raises(RuntimeError, match="parity failed"),
    ):
        v_mod._verify_production_ane_executor_live(
            w_model,
            compile_fn=lambda *_a, **_kw: None,
            weights=w_syn,
            check_vm_stat=False,
        )

    def _ok_exec_parity() -> np.ndarray:
        _, ref_al, _, _ = ane_vit_mod.run_m2_c4_fixed_vit_aligner_cpu_ref(
            np.random.default_rng(20261229).uniform(-0.8, 0.8, (144, 12)).astype(np.float32),
            12,
            12,
            pe_w=w_syn["pe_w"],
            pe_b=w_syn["pe_b"],
            blocks=[w_syn["block0"]],
            vnorm_w=w_syn["vnorm_w"],
            al_w1=w_syn["al_w1"],
            al_b1=w_syn["al_b1"],
            al_w2=w_syn["al_w2"],
            al_b2=w_syn["al_b2"],
            n_heads=1,
            downsample_ratio=3,
        )
        return ref_al

    good_al = _ok_exec_parity()
    with (
        patch.object(
            ane_vit_mod.DualAneVisionExecutor,
            "encode_single_image_on_die",
            return_value=good_al,
        ),
        patch.object(v_mod, "_snapshot_vm_stat", return_value=None),
        pytest.raises(RuntimeError, match="vm_stat snapshot unavailable"),
    ):
        v_mod._verify_production_ane_executor_live(
            w_model,
            compile_fn=lambda *_a, **_kw: None,
            weights=w_syn,
            check_vm_stat=True,
        )

    vm0 = {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0}
    vm1 = {"pageouts": 1, "swapouts": 0, "compressor_gib": 1.0}
    with (
        patch.object(
            ane_vit_mod.DualAneVisionExecutor,
            "encode_single_image_on_die",
            return_value=good_al,
        ),
        patch.object(v_mod, "_snapshot_vm_stat", side_effect=[vm0, vm1]),
        pytest.raises(RuntimeError, match="VM pressure detected"),
    ):
        v_mod._verify_production_ane_executor_live(
            w_model,
            compile_fn=lambda *_a, **_kw: None,
            weights=w_syn,
            check_vm_stat=True,
        )

    # 8. run_cpu_verify_only guard failure branches (+ REPO_ROOT sys.path insertion)
    cpu_out = tmp_path / "cpu_fail.json"
    saved_path = list(sys.path)
    try:
        sys.path[:] = [p for p in sys.path if p != str(repo_root)]
        with (
            patch.object(
                ane_vit_mod,
                "rms_norm_m2_c4_fixed",
                side_effect=lambda x, _w: np.full_like(x, np.nan),
            ),
            pytest.raises(AssertionError, match="RMSNorm failed"),
        ):
            v_mod.run_cpu_verify_only(cpu_out)
        assert str(repo_root) in sys.path
    finally:
        sys.path[:] = saved_path

    with (
        patch.object(
            ane_vit_mod,
            "compute_host_2d_rope_cos_sin_fp16",
            side_effect=lambda h, w, rope_dim=32: (
                np.full((h, w, rope_dim), 2.0, dtype=np.float16),
                np.zeros((h, w, rope_dim), dtype=np.float16),
            ),
        ),
        pytest.raises(AssertionError, match="RoPE max_err"),
    ):
        v_mod.run_cpu_verify_only(cpu_out)

    with (
        patch.object(ane_vit_mod, "silu_ane_fp16_safe", side_effect=lambda x: np.full_like(x, np.nan)),
        pytest.raises(AssertionError, match="silu_ane_fp16_safe produced non-finite"),
    ):
        v_mod.run_cpu_verify_only(cpu_out)

    with (
        patch.object(ane_vit_mod, "silu_ane_fp16_safe", side_effect=lambda x: np.full_like(x, 1.0)),
        pytest.raises(AssertionError, match="leaked non-zero"),
    ):
        v_mod.run_cpu_verify_only(cpu_out)

    with (
        patch.object(ane_vit_mod, "gelu_ane_fp16_safe", side_effect=lambda x: np.full_like(x, np.nan)),
        pytest.raises(AssertionError, match="gelu_ane_fp16_safe produced non-finite"),
    ):
        v_mod.run_cpu_verify_only(cpu_out)

    with (
        patch.object(ane_vit_mod, "build_m2_c4_fixed_patch_embed_mil", return_value=("broken", b"x" * 128)),
        pytest.raises(AssertionError, match="MIL overflow guards missing"),
    ):
        v_mod.run_cpu_verify_only(cpu_out)
