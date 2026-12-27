# SPDX-License-Identifier: MIT
"""Pillar 7 (v3) Verification Suite:
  - Unified 0.927 GiB SplitZip-12b lm_head (B=1..16 GEMV + B=17..256 Inline-tgmem NAX, 0.00e+00 parity)
  - SplitZip-12b random-row embed.weight gather (0.926 GiB, 0 bit mismatches)
  - ECF4_BitPack & ECF8_Opt Engram (158.21 GiB, 7 sets, 0 bit mismatches, Format-A 1-bit scales)
  - GPU NgramHash (517 KiB map, OOB/negative clamp, image_mask -1->pad_id, Slot 6 engram_hist)
  - 1-TG/stream (1024 thr) _engram_gate_add (exact sign(dot)*sqrt(max(|dot|, 1e-6f)))
  - head.py (Q4 shortlist & _Q4_HEAD_CACHE deleted, FP32 output always), model.py, vlm.py
"""

import ctypes
import json
import mmap
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.models.vlm import VLMModelAdapter, _SKIP_LOGITS_MODEL_TYPES
from omlx.patches.deepseek_v41 import engram as engram_mod
from omlx.patches.deepseek_v41 import head as head_mod
from omlx.patches.deepseek_v41.engram import (
    ENGRAM_MODE_ECF4_BITPACK_RAM,
    ENGRAM_MODE_ECF8_OPT_RAM,
    ENGRAM_MODE_HYBRID_SSD,
    ECF4EngramEmbedding,
    GpuNgramHash,
    HybridEngramPolicy,
    NgramHash,
    _engram_eps_buf,
    _engram_gate_add_kernel,
    _engram_gate_add_masked_kernel,
    default_engram_mode,
    engram_ram_promote_enabled,
)
from omlx.patches.deepseek_v41.head import (
    SplitZip12Embed,
    SplitZip12Head,
    _bf16_matmul_min_nq,
    _get_native_p7,
    project_logits,
    safe_last_token_only,
    shortlist_head_mode,
    splitzip12_head_enabled,
)
from omlx.patches.deepseek_v41.model import Model as DeepseekV41Model

pytestmark = pytest.mark.gpu


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _fp8_e4m3_table_f32() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b & 0x80) << 24
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            if m == 0:
                val = np.uint32(s).view(np.float32)
            else:
                val = np.float32(m / 512.0)
                if s:
                    val = -val
        else:
            bits = np.uint32(s | ((e + 120) << 23) | (m << 20))
            val = bits.view(np.float32)
        lut[b] = val
    return lut


def _generate_realistic_bf16_weight(
    n_rows: int, k_cols: int, normal_esc: float, special_esc: float, seed: int = 1234
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Realistic head.weight / embed.weight exponent distribution centered in [112..126]
    fast_exps = np.array([124, 124, 124, 124, 123, 123, 123, 122, 122, 125, 125, 121, 120, 119, 118, 117], dtype=np.uint16)
    signs = rng.integers(0, 2, size=(n_rows, k_cols), dtype=np.uint16)
    mants = rng.integers(0, 128, size=(n_rows, k_cols), dtype=np.uint16)
    exps = fast_exps[rng.integers(0, 16, size=(n_rows, k_cols))]

    # Inject escapes outside [112..126]
    u = rng.random(size=(n_rows, k_cols))
    esc_mask = u < normal_esc
    if special_esc != normal_esc and n_rows >= 1280:
        special_start = max(0, n_rows - 1280)
        esc_mask[special_start:, :] = u[special_start:, :] < special_esc
    n_esc = int(esc_mask.sum())
    if n_esc > 0:
        esc_exps = rng.integers(104, 112, size=n_esc, dtype=np.uint16)
        exps[esc_mask] = esc_exps

    return ((signs << np.uint16(15)) | (exps << np.uint16(7)) | mants).astype(np.uint16)


# ============================================================================
# 1. PYTHON UNIT TESTS: head.py, model.py, vlm.py
# ============================================================================
def test_head_no_q4_shortlist_and_always_fp32():
    # _Q4_HEAD_CACHE permanently deleted; shortlist disabled; BF16 truncation disabled; SplitZip12 ON by default
    assert not hasattr(head_mod, "_Q4_HEAD_CACHE")
    assert not hasattr(head_mod, "_Q4_TILED_HEAD_CACHE")
    assert shortlist_head_mode() == "off"
    assert _bf16_matmul_min_nq() == 0
    assert splitzip12_head_enabled() is True
    assert head_mod._native_paths()[0].parent.name == "build"

    # Test NQ = 1, 12, 24, 32: previously NQ >= 12 truncated through BF16 (step ~0.0625 around 15.0)
    mx.random.seed(42)
    w = (mx.random.normal((4096, 512)) * 0.5).astype(mx.bfloat16)
    for nq in (1, 12, 24, 32):
        x = (mx.random.normal((nq, 512)) * 0.5).astype(mx.bfloat16)
        y = project_logits(x, w)
        mx.eval(y)
        assert y.dtype == mx.float32
        assert y.shape == (nq, 4096)
        ref = (
            np.asarray(x.astype(mx.float32)).astype(np.float64)
            @ np.asarray(w.astype(mx.float32)).astype(np.float64).T
        )
        max_err = float(np.max(np.abs(np.asarray(y, dtype=np.float32) - ref)))
        # BF16 truncation at magnitude ~15 would cause ~0.0625 error; FP32 acc is < 5e-4!
        assert max_err < 5e-4, f"BF16 truncation detected at nq={nq}: max_err={max_err}"


def test_vlm_and_model_skip_logits_and_safe_last_token_only():
    assert "deepseek_v41" in _SKIP_LOGITS_MODEL_TYPES

    recorded = {}

    class _DummyLM:
        def __call__(self, input_ids, **kwargs):
            recorded.clear()
            recorded["input_ids"] = input_ids
            recorded.update(kwargs)
            return mx.zeros((1, 1, 8), dtype=mx.float32)

        def embed(self, input_ids):
            recorded["embed_called"] = True
            return mx.zeros((*input_ids.shape, 8), dtype=mx.bfloat16)

    dummy_vlm = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41", image_token_id=999999),
        language_model=_DummyLM(),
    )
    adapter = VLMModelAdapter(dummy_vlm)
    assert adapter.supports_skip_lm_head is True

    ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    adapter(ids, skip_lm_head=True)
    assert recorded.get("skip_logits") is True

    # Test DeepseekV41Model forwarding both skip_lm_head and skip_logits without duplicate embed()
    m = DeepseekV41Model.__new__(DeepseekV41Model)
    dict.__init__(m)
    m.config = dummy_vlm.config
    m.language_model = _DummyLM()

    recorded.clear()
    # DEV-18: Verify text-only Model.__call__ triggers ZERO mx.any(...).item() GPU syncs!
    orig_any = mx.any
    any_calls = []

    def _forbid_any(*args, **kwargs):
        any_calls.append(True)
        return orig_any(*args, **kwargs)

    mx.any = _forbid_any
    try:
        m(ids, skip_lm_head=True, last_token_only=True)
        assert "embed_called" not in recorded  # No wasted duplicate embed() when pixel_values is None!
        # DEV-08: Verify text-only get_input_embeddings() also triggers ZERO mx.any(...).item() GPU syncs!
        emb_feat = m.get_input_embeddings(ids)
        assert emb_feat.inputs_embeds.shape == (1, 3, 8)
    finally:
        mx.any = orig_any
    assert recorded.get("skip_logits") is True
    assert recorded.get("last_token_only") is True
    assert len(any_calls) == 0

    # Verify image metadata without pixels still raises ValueError cleanly (no GPU sync!)
    with pytest.raises(ValueError, match="Missing pixels"):
        m(ids, image_grids=[(1, 1)])
    with pytest.raises(ValueError, match="Missing pixels"):
        m.get_input_embeddings(ids, image_grids=[(1, 1)])

    recorded.clear()
    m(ids, skip_logits=True)
    assert recorded.get("skip_logits") is True

    # Verify safe_last_token_only safety predicate rejects EVERY unsafe condition
    assert safe_last_token_only(last_token_only=True) is True
    assert safe_last_token_only(last_token_only=False) is False
    for flag in (
        {"capture": True},
        {"return_final_hidden": True},
        {"return_hidden": True},
        {"return_dspark_hidden": True},
        {"verify_states": [1]},
        {"drafter": object()},
        {"echo": True},
        {"prompt_logprobs": 5},
        {"padded": True},
    ):
        assert safe_last_token_only(last_token_only=True, **flag) is False


# ============================================================================
# 2. UNIFIED SPLITZIP-12B LM_HEAD: 0.00e+00 NAX PARITY + B=256 <= 3.89ms + B=1..16 GEMV
# ============================================================================
def test_splitzip12_unified_head_nax_bit_exact_and_speed():
    lib, ctx = _get_native_p7()
    lib.v41_p7_head_ab_verify_nax.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_ab_verify_nax.restype = ctypes.c_int

    N, K = 129280, 5120
    rng = np.random.default_rng(2026)
    x_u16 = _f32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(256, K)).astype(np.float32))

    # Scenario 1: Real 0.0159% uniform escapes across B=16, 32, 64, 128, 256 + footprint + B=256 <= 3.89 ms
    w_uniform = _generate_realistic_bf16_weight(N, K, 0.000159, 0.000159, seed=101)
    sz_head = SplitZip12Head(w_uniform)
    try:
        gib = sz_head.footprint_bytes / float(1 << 30)
        assert sz_head.tile_esc_off_count == 161601
        assert gib < 0.94, f"Unified SplitZip-12b head too large: {gib:.4f} GiB"
        print(f"\n[P7 Head] Unified SplitZip-12b footprint = {gib:.4f} GiB, tile_esc_off = {sz_head.tile_esc_off_count}")

        # Verify B=1, 3, 8, 16 GEMV + B=17, 33 inline NAX via SplitZip12Head.project()
        w_f64 = _bf16_u16_to_f32(w_uniform[:4096]).astype(np.float64)
        for b_test in (1, 3, 8, 16, 17):
            xb = mx.array(x_u16[:b_test], dtype=mx.uint16).view(mx.bfloat16)
            yb = sz_head.project(xb)
            mx.eval(yb)
            assert yb.dtype == mx.float32
            assert yb.shape == (b_test, N)
            ref = _bf16_u16_to_f32(x_u16[:b_test]).astype(np.float64) @ w_f64.T
            got = np.asarray(yb[:, :4096], dtype=np.float32)
            err = float(np.max(np.abs(got - ref)))
            assert err < 2e-3, f"SplitZip-12b head B={b_test} FP64 drift too high: {err}"
    finally:
        sz_head.close()

    for B in (16, 32, 64, 128, 256):
        raw_ms, sz_ms, max_err, exact_pct = (
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
        )
        iters = 9 if B == 256 else 3
        rc = lib.v41_p7_head_ab_verify_nax(
            ctx,
            w_uniform.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            B,
            N,
            K,
            112,
            iters,
            ctypes.byref(raw_ms),
            ctypes.byref(sz_ms),
            ctypes.byref(max_err),
            ctypes.byref(exact_pct),
        )
        assert rc == 0
        print(
            f"[P7 Head Uniform 0.0159%] B={B:3d} | RawNAX={raw_ms.value:.3f} ms | "
            f"SZ12_InlineTG={sz_ms.value:.3f} ms | max_err={max_err.value:.2e} | exact={exact_pct.value:.2f}%"
        )
        assert max_err.value == 0.0, f"Non-zero drift at uniform B={B}: {max_err.value}"
        assert exact_pct.value == 100.0
        if B == 256:
            assert sz_ms.value <= 3.89, f"B=256 SplitZip-12b NAX exceeded 3.89 ms locked v3 RT2 gate: {sz_ms.value:.3f} ms"

    # Scenarios 2 & 3: 5% and 25% clustered escapes on special tokens [128000..129279]
    for label, sp_esc in (("5%_Clustered", 0.05), ("25%_Pathological", 0.25)):
        w_clust = _generate_realistic_bf16_weight(N, K, 0.000159, sp_esc, seed=202 if sp_esc == 0.05 else 303)
        for B in (16, 64, 256):
            raw_ms, sz_ms, max_err, exact_pct = (
                ctypes.c_double(),
                ctypes.c_double(),
                ctypes.c_double(),
                ctypes.c_double(),
            )
            rc = lib.v41_p7_head_ab_verify_nax(
                ctx,
                w_clust.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                B,
                N,
                K,
                112,
                3,
                ctypes.byref(raw_ms),
                ctypes.byref(sz_ms),
                ctypes.byref(max_err),
                ctypes.byref(exact_pct),
            )
            assert rc == 0
            print(
                f"[P7 Head {label:16s}] B={B:3d} | RawNAX={raw_ms.value:.3f} ms | "
                f"SZ12_InlineTG={sz_ms.value:.3f} ms | max_err={max_err.value:.2e} | exact={exact_pct.value:.2f}%"
            )
            assert max_err.value == 0.0, f"Non-zero drift at {label} B={B}: {max_err.value}"
            assert exact_pct.value == 100.0


# ============================================================================
# 3. SPLITZIP-12B RANDOM-ROW EMBED.WEIGHT GATHER (0.926 GiB, 0 BIT MISMATCHES)
# ============================================================================
def test_splitzip12_embed_gather_zero_mismatches():
    N, K = 129280, 5120
    w_emb = _generate_realistic_bf16_weight(N, K, 0.000233, 0.000233, seed=777)
    emb = SplitZip12Embed(w_emb)
    try:
        gib = emb.footprint_bytes / float(1 << 30)
        assert gib < 0.94, f"SplitZip-12b embed footprint too large: {gib:.4f} GiB"
        print(f"\n[P7 Embed] SplitZip-12b footprint = {gib:.4f} GiB (saves {1.2329 - gib:.4f} GiB)")

        rng = np.random.default_rng(888)
        for M in (1, 32, 256, 4096):
            toks = rng.integers(0, N, size=(M,), dtype=np.int32)
            out = emb(mx.array(toks, dtype=mx.int32))
            mx.eval(out)
            got_u16 = np.asarray(out.view(mx.uint16), dtype=np.uint16)
            ref_u16 = w_emb[toks]
            mismatches = int(np.count_nonzero(got_u16 != ref_u16))
            print(f"[P7 Embed] M={M:4d} | gpu_ms={emb.last_gpu_ms:.4f} | bit_mismatches={mismatches}")
            assert mismatches == 0

        # OOB / negative token clamp safety -> clamps safely to row 0 without GPU fault
        oob_toks = np.array([-5, -1, 0, N, N + 999], dtype=np.int32)
        out_oob = emb(mx.array(oob_toks, dtype=mx.int32))
        mx.eval(out_oob)
        got_oob = np.asarray(out_oob.view(mx.uint16), dtype=np.uint16)
        assert np.array_equal(got_oob, np.repeat(w_emb[0:1], 5, axis=0))
    finally:
        emb.close()


# ============================================================================
# 4. ECF4_BitPack & ECF8_Opt ENGRAM (0 BIT MISMATCHES + 158.21 GiB 7-SET)
# ============================================================================
def test_ecf4_engram_bit_exact_and_7set_footprint():
    rng = np.random.default_rng(4141)
    n_rows = 65536
    # Real L14 exponent distribution & 1.45% scale escapes spanning [116..125]
    real_p = np.array([
        0.0091, 0.0098, 0.0191, 0.0379, 0.0750, 0.1509, 0.3004, 0.6012,
        1.2030, 2.4036, 4.7877, 9.4249, 17.7243, 28.0862, 26.4159, 8.7512,
    ])
    real_p /= real_p.sum()
    exps = rng.choice(16, size=(n_rows, 256), p=real_p).astype(np.uint8)
    signs = rng.integers(0, 2, size=(n_rows, 256), dtype=np.uint8)
    mants = rng.integers(0, 8, size=(n_rows, 256), dtype=np.uint8)
    # Avoid FP8 E4M3 NaN (exp=15, mant=7)
    mants[(exps == 15) & (mants == 7)] = 6
    w_fp8 = ((signs << 7) | (exps << 3) | mants).astype(np.uint8)

    # Real L14 scales: 73.83% = 120, 24.72% = 119, 1.45% escapes across [116,117,118,121,122,123,124,125]
    u = rng.random(size=(n_rows, 8))
    s8 = np.full((n_rows, 8), 120, dtype=np.uint8)
    s8[(u >= 0.7383) & (u < 0.9855)] = 119
    esc_mask = u >= 0.9855
    esc_pool = np.array([116, 117, 118, 121, 122, 123, 124, 125], dtype=np.uint8)
    s8[esc_mask] = rng.choice(esc_pool, size=int(esc_mask.sum()))

    fp8_lut = _fp8_e4m3_table_f32()
    row_ids = rng.integers(0, n_rows, size=(2048 * 24,), dtype=np.uint32)

    # Exact bit-for-bit BF16 oracle from raw FP8 + 8-bit UE8M0 scales
    ref_w = fp8_lut[w_fp8[row_ids]]  # [49152, 256] float32
    ref_s = (s8[row_ids].astype(np.uint32) << np.uint32(23)).view(np.float32)  # [49152, 8]
    ref_bf16 = _f32_to_bf16_u16(ref_w * np.repeat(ref_s, 32, axis=1))

    # Real L1 (0.449% esc) & L14 (1.451% esc) exact w0_p7_results.json weighted 768M-row footprint!
    u_l1 = rng.random(size=(n_rows, 8))
    s8_l1 = np.full((n_rows, 8), 120, dtype=np.uint8)
    s8_l1[(u_l1 >= 0.69265) & (u_l1 < 0.99551)] = 119
    esc_l1 = u_l1 >= 0.99551
    s8_l1[esc_l1] = rng.choice(np.array([117, 118, 121, 122], dtype=np.uint8), size=int(esc_l1.sum()))

    tbl_l1 = ECF4EngramEmbedding(w_fp8, s8_l1, table_idx=0, mode=ENGRAM_MODE_ECF4_BITPACK_RAM)
    try:
        bpr_l1 = tbl_l1.footprint_bytes / float(n_rows)
    finally:
        tbl_l1.close()

    for name, mode in (("ECF4_BitPack", ENGRAM_MODE_ECF4_BITPACK_RAM), ("ECF8_Opt", ENGRAM_MODE_ECF8_OPT_RAM)):
        tbl = ECF4EngramEmbedding(w_fp8, s8, table_idx=1, mode=mode)
        try:
            bpr_l14 = tbl.footprint_bytes / float(n_rows)
            if mode == ENGRAM_MODE_ECF4_BITPACK_RAM:
                proj_gib = (bpr_l1 * 384006168 + bpr_l14 * 384016682) / float(1 << 30)
            else:
                proj_gib = (bpr_l14 * (384006168 + 384016682)) / float(1 << 30)
            out = tbl(row_ids.reshape(2048, 24))
            mx.eval(out)
            got_bf16 = np.asarray(out.view(mx.uint16), dtype=np.uint16).reshape(-1, 256)
            mismatches = int(np.count_nonzero(got_bf16 != ref_bf16))
            print(
                f"\n[P7 Engram {name}] L1={bpr_l1:.2f} L14={bpr_l14:.2f} B/row -> proj_768M={proj_gib:.3f} GiB "
                f"(7 sets={proj_gib / 7.0:.2f} GiB/set) | 12.58M BF16 mismatches={mismatches}"
            )
            assert mismatches == 0
            if mode == ENGRAM_MODE_ECF4_BITPACK_RAM:
                assert proj_gib <= 158.26, f"ECF4 footprint exceeded v3 bound: {proj_gib:.3f} GiB"
                assert proj_gib / 7.0 <= 22.61, f"Per-set bytes exceeded 22.61 GiB: {proj_gib / 7.0:.3f} GiB"
        finally:
            tbl.close()

    # Option 3B PREFERENCES_LOCKED_v12/v13 canonical default: RAM ECF4 bitpacked, with explicit SSD
    # opt-out (`OMLX_V41_ENGRAM_SSD_OFFLOAD=1` / `OMLX_V41_ENGRAM_RAM_PROMOTE=0` / `start_in_ram=False`)
    # and automatic Un-map-Before-Grow SSD spill when KV > 42 GiB!
    prev_ssd_env = os.environ.pop("OMLX_V41_ENGRAM_SSD_OFFLOAD", None)
    prev_ram_env = os.environ.pop("OMLX_V41_ENGRAM_RAM_PROMOTE", None)
    try:
        assert engram_ram_promote_enabled() is True
        assert default_engram_mode() == ENGRAM_MODE_ECF4_BITPACK_RAM

        # Default HybridEngramPolicy() starts in RAM ECF4 and spills via Un-map-Before-Grow at KV > 42 GiB
        ram_events = []
        default_policy = HybridEngramPolicy(
            on_transition_to_hybrid_ssd=lambda: ram_events.append("arena_transition_to_hybrid_ssd"),
            on_promote_to_ram=lambda: ram_events.append("arena_promote_to_ram"),
        )
        assert default_policy.mode == ENGRAM_MODE_ECF4_BITPACK_RAM
        assert default_policy.active_engram_sets == 7 and default_policy.active_kv_sets == 3
        assert default_policy.update(42.5) is True
        assert default_policy.mode == ENGRAM_MODE_HYBRID_SSD
        assert default_policy.active_engram_sets == 1 and default_policy.active_kv_sets == 9
        assert default_policy.transition_log[-2:] == ["detach_engram_6_sets", "grow_kv_to_9_sets"]
        assert ram_events == ["arena_transition_to_hybrid_ssd"]
        assert default_policy.update(35.5) is True
        assert default_policy.mode == ENGRAM_MODE_ECF4_BITPACK_RAM
        assert ram_events == ["arena_transition_to_hybrid_ssd", "arena_promote_to_ram"]

        # Explicit SSD opt-out via OMLX_V41_ENGRAM_SSD_OFFLOAD=1
        os.environ["OMLX_V41_ENGRAM_SSD_OFFLOAD"] = "1"
        assert engram_ram_promote_enabled() is False
        assert default_engram_mode() == ENGRAM_MODE_HYBRID_SSD
        env_ssd_policy = HybridEngramPolicy()
        assert env_ssd_policy.mode == ENGRAM_MODE_HYBRID_SSD
        assert env_ssd_policy.active_engram_sets == 1 and env_ssd_policy.active_kv_sets == 9
        os.environ.pop("OMLX_V41_ENGRAM_SSD_OFFLOAD", None)

        # Explicit SSD opt-out via OMLX_V41_ENGRAM_RAM_PROMOTE=0
        os.environ["OMLX_V41_ENGRAM_RAM_PROMOTE"] = "0"
        assert engram_ram_promote_enabled() is False
        assert default_engram_mode() == ENGRAM_MODE_HYBRID_SSD
        os.environ.pop("OMLX_V41_ENGRAM_RAM_PROMOTE", None)
    finally:
        if prev_ssd_env is None:
            os.environ.pop("OMLX_V41_ENGRAM_SSD_OFFLOAD", None)
        else:
            os.environ["OMLX_V41_ENGRAM_SSD_OFFLOAD"] = prev_ssd_env
        if prev_ram_env is None:
            os.environ.pop("OMLX_V41_ENGRAM_RAM_PROMOTE", None)
        else:
            os.environ["OMLX_V41_ENGRAM_RAM_PROMOTE"] = prev_ram_env

    # Explicit start_in_ram=False still verifies bottleneck-gated RAM promotion + rollback!
    cb_events = []
    policy = HybridEngramPolicy(
        on_transition_to_hybrid_ssd=lambda: cb_events.append("arena_transition_to_hybrid_ssd"),
        on_promote_to_ram=lambda: cb_events.append("arena_promote_to_ram"),
        start_in_ram=False,
    )
    assert policy.mode == ENGRAM_MODE_HYBRID_SSD
    assert policy.active_engram_sets == 1 and policy.active_kv_sets == 9
    # Disk streaming NOT a bottleneck -> stay on disk!
    assert policy.maybe_promote_to_ram(disk_engram_ms=0.20, bottleneck_threshold_ms=0.50, active_kv_gib=10.0) is False
    assert policy.mode == ENGRAM_MODE_HYBRID_SSD
    # Disk streaming IS a measured bottleneck and KV <= 36 GiB -> promote to 7-set ECF4 RAM!
    assert policy.maybe_promote_to_ram(disk_engram_ms=1.80, bottleneck_threshold_ms=0.50, active_kv_gib=10.0) is True
    assert policy.mode == ENGRAM_MODE_ECF4_BITPACK_RAM
    assert policy.active_engram_sets == 7 and policy.active_kv_sets == 3
    assert cb_events == ["arena_promote_to_ram"]
    # DEV-06: Verify C++ HybridEngramController AND Python HybridEngramPolicy atomic rollback on callback failure!
    lib, _ = _get_native_p7()
    lib.v41_p7_test_hybrid_controller_rollback.argtypes = []
    lib.v41_p7_test_hybrid_controller_rollback.restype = ctypes.c_int
    assert lib.v41_p7_test_hybrid_controller_rollback() == 0

    fail_policy = HybridEngramPolicy(
        on_transition_to_hybrid_ssd=lambda: False,
        start_in_ram=True,
    )
    assert fail_policy.update(45.0) is False
    assert fail_policy.unmap_before_grow_state == 0  # Rolled back cleanly (NOT stuck at state=1!)
    assert fail_policy.active_engram_sets == 7 and fail_policy.active_kv_sets == 3
    assert fail_policy.mode == ENGRAM_MODE_ECF4_BITPACK_RAM
    assert fail_policy.transition_log == []

    # KV pressure > 42 GiB -> Un-map-Before-Grow (detach 6 Engram sets BEFORE growing KV 3->9) + callback!
    assert policy.update(41.5) is False
    assert policy.update(42.5) is True
    assert policy.mode == ENGRAM_MODE_HYBRID_SSD
    assert policy.active_engram_sets == 1 and policy.active_kv_sets == 9
    assert policy.transition_log[-2:] == ["detach_engram_6_sets", "grow_kv_to_9_sets"]
    assert cb_events == ["arena_promote_to_ram", "arena_transition_to_hybrid_ssd"]
    assert policy.update(38.0) is False  # Hysteresis holds
    assert policy.update(35.5) is True
    assert policy.active_engram_sets == 7 and policy.active_kv_sets == 3
    assert policy.transition_log[-2:] == ["shrink_kv_to_3_sets", "reattach_engram_6_sets"]


# ============================================================================
# 5. GPU NgramHash (DECODE + MULTI-SEQ PREFILL + image_mask + OOB + Slot 6 hist)
# ============================================================================
def test_gpu_ngram_hash_bit_exact_decode_and_prefill():
    vocab_size = 1024
    comp_vocab = 256
    rng = np.random.default_rng(555)
    token_map = rng.integers(0, comp_vocab, size=(vocab_size,), dtype=np.int64)
    token_map[0] = 0
    token_map[comp_vocab - 1] = comp_vocab - 1
    # Ensure exact compressed vocab max == comp_vocab - 1
    for v in range(comp_vocab):
        token_map[v] = v

    # Compute official prime sums for 2 layers
    def _next_primes(start, count, seen):
        out = []
        cur = start
        while len(out) < count:
            cur += 1
            if cur >= 2 and all(cur % d for d in range(2, int(cur**0.5) + 1)) and cur not in seen:
                seen.add(cur)
                out.append(cur)
        return out

    seen = set()
    p_l1 = _next_primes(99, 24, seen)
    p_l14 = _next_primes(99, 24, seen)
    cfg = SimpleNamespace(
        engram_compressed_vocab_size=comp_vocab,
        engram_pad_id=7,
        engram_layer_ids=(1, 14),
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_vocab_size=100,
        engram_num_embeddings=(sum(p_l1), sum(p_l14)),
    )
    cpu_hasher = NgramHash(cfg, token_map.tolist())
    gpu_hasher = GpuNgramHash(cpu_hasher)

    # Multi-step decode with B=8 slots (non-contiguous slot IDs + image_mask + initial -1 hist)
    B = 8
    slots = np.array([0, 3, 17, 42, 99, 128, 200, 255], dtype=np.uint16)
    gpu_hist = np.full((256, 3), -1, dtype=np.int64)
    cpu_hist = np.full((B, 3), -1, dtype=np.int64)

    for step in range(6):
        step_ids = rng.integers(0, vocab_size, size=(B, 1), dtype=np.int64)
        img_mask = (rng.random((B, 1)) < 0.25)
        ref_hashes, cpu_hist = cpu_hasher(step_ids, history=cpu_hist, image_mask=img_mask)

        # Table 0 (do not update history yet), then Table 1 (update Slot 6 history!)
        g0 = gpu_hasher.hash_decode(
            step_ids[:, 0], slots, gpu_hist, table_idx=0, image_mask=img_mask[:, 0], update_history=False
        )
        g1 = gpu_hasher.hash_decode(
            step_ids[:, 0], slots, gpu_hist, table_idx=1, image_mask=img_mask[:, 0], update_history=True
        )
        np.testing.assert_array_equal(g0, ref_hashes[:, 0, 0, :].astype(np.uint32))
        np.testing.assert_array_equal(g1, ref_hashes[:, 0, 1, :].astype(np.uint32))
        np.testing.assert_array_equal(gpu_hist[slots], cpu_hist)

    # Verify OOB / negative token clamping in GPU NgramHash (clamps to pad_id without crashing)
    oob_ids = np.array([-10, -1, vocab_size, vocab_size + 500], dtype=np.int32)
    oob_slots = np.array([10, 11, 12, 13], dtype=np.uint16)
    pad_ids = np.full((4, 1), cfg.engram_pad_id, dtype=np.int64)
    ref_oob, _ = cpu_hasher(pad_ids, history=np.full((4, 3), -1, dtype=np.int64))
    got_oob = gpu_hasher.hash_decode(oob_ids, oob_slots, np.full((256, 3), -1, dtype=np.int64), table_idx=0)
    np.testing.assert_array_equal(got_oob, ref_oob[:, 0, 0, :].astype(np.uint32))

    # Verify signed int64 bit-63-set floor-modulo parity (DEV-17 #1):
    # Force negative rolling XOR (bit 63 set) via a negative int64 multiplier and verify 100% match with NumPy floor-mod!
    neg_mults = np.array([-1000003, 97, 193, 389], dtype=np.int64)
    gpu_hasher_neg = GpuNgramHash(cpu_hasher)
    gpu_hasher_neg.mults_i64[0] = np.ascontiguousarray(neg_mults, dtype=np.int64)
    test_ids = np.array([[5], [12], [37], [99]], dtype=np.int64)
    test_hist = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.int64)
    # Compute Python/NumPy signed int64 floor-mod oracle directly
    t0 = token_map[test_ids[:, 0]]
    lb = np.stack([t0, test_hist[:, 2], test_hist[:, 1], test_hist[:, 0]], axis=-1)
    prod = lb * neg_mults[None, :]
    r1 = np.bitwise_xor(prod[:, 0], prod[:, 1])
    assert bool(np.all(r1 < 0)), "Expected bit-63-set negative signed int64 rolling value"
    r2 = np.bitwise_xor(r1, prod[:, 2])
    r3 = np.bitwise_xor(r2, prod[:, 3])
    expected_neg = np.concatenate(
        [
            r1[:, None] % cpu_hasher.primes[0, 0][None, :],
            r2[:, None] % cpu_hasher.primes[0, 1][None, :],
            r3[:, None] % cpu_hasher.primes[0, 2][None, :],
        ],
        axis=-1,
    ) + cpu_hasher.offsets[0][None, :]
    hist_buf = np.full((256, 3), -1, dtype=np.int64)
    hist_buf[:4] = test_hist
    got_neg = gpu_hasher_neg.hash_decode(
        test_ids[:, 0].astype(np.int32),
        np.arange(4, dtype=np.uint16),
        hist_buf,
        table_idx=0,
        update_history=False,
    )
    np.testing.assert_array_equal(got_neg, expected_neg.astype(np.uint32))

    # Verify Multi-Seq Prefill GPU NgramHash + engram_hist commit (ZERO cross-sequence bleed!)
    class _MultiSeqMetaC(ctypes.Structure):
        _fields_ = [
            ("num_seqs", ctypes.c_uint32),
            ("total_tokens", ctypes.c_uint32),
            ("chunk_cap", ctypes.c_uint32),
            ("flags", ctypes.c_uint32),
            ("seq_id", ctypes.c_uint16 * 8192),
            ("tok_in_seq", ctypes.c_uint16 * 8192),
            ("slot_id", ctypes.c_uint16 * 256),
            ("seq_offset", ctypes.c_uint32 * 256),
            ("seq_len", ctypes.c_uint32 * 256),
            ("seq_start_pos", ctypes.c_int32 * 256),
            ("emit_logit_mask", ctypes.c_uint8 * 256),
            ("_pad_ms", ctypes.c_uint8 * 112),
        ]

    assert ctypes.sizeof(_MultiSeqMetaC) == 36736
    lib, ctx = _get_native_p7()
    lib.v41_p7_engram_ngram_hash_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(_MultiSeqMetaC),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.v41_p7_engram_ngram_hash_prefill.restype = ctypes.c_int

    seq_lens = [5, 1, 4]
    seq_slots = [2, 19, 77]
    seqs = [rng.integers(0, vocab_size, size=(L,), dtype=np.int32) for L in seq_lens]
    masks = [rng.random((L,)) < 0.25 for L in seq_lens]
    flat_ids = np.ascontiguousarray(np.concatenate(seqs), dtype=np.int32)
    flat_mask = np.ascontiguousarray(np.concatenate(masks).astype(np.uint8), dtype=np.uint8)
    meta = _MultiSeqMetaC()
    meta.num_seqs = len(seq_lens)
    meta.total_tokens = int(flat_ids.size)
    meta.chunk_cap = 4096
    off = 0
    for s_i, (L, sl) in enumerate(zip(seq_lens, seq_slots)):
        meta.slot_id[s_i] = sl
        meta.seq_offset[s_i] = off
        meta.seq_len[s_i] = L
        for t_i in range(L):
            meta.seq_id[off + t_i] = s_i
            meta.tok_in_seq[off + t_i] = t_i
        off += L

    pf_hist = np.full((256, 3), -1, dtype=np.int64)
    # Seed non-trivial history on seq 1 (slot 19) to verify short-seq tail merge!
    pf_hist[19] = np.array([11, 22, 33], dtype=np.int64)
    out_pf = np.empty((meta.total_tokens, 24), dtype=np.uint32)
    rc = lib.v41_p7_engram_ngram_hash_prefill(
        ctx,
        flat_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(meta),
        pf_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        flat_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        1,
        gpu_hasher.token_map_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        vocab_size,
        gpu_hasher.pad_id,
        gpu_hasher.mults_i64[0].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        gpu_hasher.primes_u64[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        gpu_hasher.offsets_u64[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        gpu_hasher.table_rows[0],
        1,
        out_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    assert rc == 0
    off = 0
    for s_i, (seq_arr, m_arr, sl) in enumerate(zip(seqs, masks, seq_slots)):
        init_h = np.array([[11, 22, 33]], dtype=np.int64) if sl == 19 else np.full((1, 3), -1, dtype=np.int64)
        ref_h, ref_new_hist = cpu_hasher(seq_arr[None, :].astype(np.int64), history=init_h, image_mask=m_arr[None, :])
        np.testing.assert_array_equal(out_pf[off : off + len(seq_arr)], ref_h[0, :, 0, :].astype(np.uint32))
        np.testing.assert_array_equal(pf_hist[sl], ref_new_hist[0])
        off += len(seq_arr)


# ============================================================================
# 6. 1-TG/STREAM (1024 THR) _engram_gate_add (NATIVE METAL 4.1 + MLX)
# ============================================================================
def test_engram_gate_add_1024thr_exact():
    M, HC, DIM = 8, 4, 5120
    eps = 1e-20
    rng = np.random.default_rng(9001)
    h_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.8, size=(M, HC, DIM)).astype(np.float32))
    kv_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.8, size=(M, (HC + 1) * DIM)).astype(np.float32))
    qw_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(HC, DIM)).astype(np.float32))
    kw_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(HC, DIM)).astype(np.float32))
    # Force exact dot == 0.0 on token 0, stream 0 to verify sigmoid(0.001) branch!
    kv_u16[0, :DIM] = 0
    img_mask = np.array([0, 1, 0, 0, 1, 0, 0, 0], dtype=np.uint8)

    # FP64 reference matching engram.py:380-396
    h_f = _bf16_u16_to_f32(h_u16).astype(np.float64)
    kv_f = _bf16_u16_to_f32(kv_u16).astype(np.float64)
    key_f = kv_f[:, : HC * DIM].reshape(M, HC, DIM)
    val_f = kv_f[:, HC * DIM :]
    w_f = _bf16_u16_to_f32(qw_u16).astype(np.float64) * _bf16_u16_to_f32(kw_u16).astype(np.float64)
    inv = (1.0 / np.sqrt(np.mean(h_f * h_f, axis=-1) + eps)) * (
        1.0 / np.sqrt(np.mean(key_f * key_f, axis=-1) + eps)
    )
    dot = np.sum(h_f * w_f[None, :, :] * key_f, axis=-1) * inv * (DIM**-0.5)
    signed_mag = np.where(dot == 0.0, 0.001, np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))
    gate = 1.0 / (1.0 + np.exp(-signed_mag))
    gate_masked = np.where(img_mask[:, None] != 0, 0.0, gate)
    ref_unmasked = _bf16_u16_to_f32(_f32_to_bf16_u16((h_f + gate[:, :, None] * val_f[:, None, :]).astype(np.float32)))
    ref_masked = _bf16_u16_to_f32(_f32_to_bf16_u16((h_f + gate_masked[:, :, None] * val_f[:, None, :]).astype(np.float32)))

    # 1) Native Metal 4.1 p7_engram_gate_add (unmasked + masked)
    lib, ctx = _get_native_p7()
    engram_mod._bind_p7_engram_api(lib)
    for use_mask, ref_arr in ((0, ref_unmasked), (1, ref_masked)):
        out_u16 = np.empty_like(h_u16)
        gpu_ms = ctypes.c_double(0.0)
        rc = lib.v41_p7_engram_gate_add(
            ctx,
            h_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kv_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            qw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            img_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            use_mask,
            M,
            HC,
            DIM,
            ctypes.c_float(eps),
            out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(gpu_ms),
        )
        assert rc == 0
        got_f32 = _bf16_u16_to_f32(out_u16)
        max_err = float(np.max(np.abs(got_f32 - ref_arr)))
        assert max_err <= 2e-2, f"Native p7_engram_gate_add mask={use_mask} err={max_err}"

    # 2) MLX engram.py 1-TG/stream (1024 thr) kernels (unmasked + masked)
    h_mx = mx.array(h_u16, dtype=mx.uint16).view(mx.bfloat16)
    kv_mx = mx.array(kv_u16, dtype=mx.uint16).view(mx.bfloat16)
    qw_mx = mx.array(qw_u16, dtype=mx.uint16).view(mx.bfloat16)
    kw_mx = mx.array(kw_u16, dtype=mx.uint16).view(mx.bfloat16)
    got_mlx = _engram_gate_add_kernel()(
        inputs=[h_mx, kv_mx, qw_mx, kw_mx, _engram_eps_buf(eps)],
        template=[("HC", HC), ("DIM", DIM), ("T_W", mx.bfloat16)],
        grid=(1024, M * HC, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[h_mx.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
    got_mlx_masked = _engram_gate_add_masked_kernel()(
        inputs=[h_mx, kv_mx, qw_mx, kw_mx, _engram_eps_buf(eps), mx.array(img_mask, dtype=mx.uint8)],
        template=[("HC", HC), ("DIM", DIM), ("T_W", mx.bfloat16)],
        grid=(1024, M * HC, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[h_mx.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(got_mlx, got_mlx_masked)
    assert float(np.max(np.abs(np.asarray(got_mlx.astype(mx.float32)) - ref_unmasked))) <= 2e-2
    assert float(np.max(np.abs(np.asarray(got_mlx_masked.astype(mx.float32)) - ref_masked))) <= 2e-2

    # DEV-17 #2: Verify exact 3-way identity on dot == 0.0f row (token 0, stream 0) across
    # Native Metal 4.1 p7_engram_gate_add, MLX _engram_gate_add_kernel, and MLX fallback!
    key_mx, val_mx = mx.split(kv_mx, [DIM * HC], axis=-1)
    key_mx = key_mx.astype(mx.float32).reshape(*h_mx.shape)
    x_mx = h_mx.astype(mx.float32)
    inv_mx = mx.rsqrt(mx.mean(x_mx * x_mx, -1) + eps) * mx.rsqrt(mx.mean(key_mx * key_mx, -1) + eps)
    w_mx = qw_mx.astype(mx.float32) * kw_mx.astype(mx.float32)
    dot_mx = mx.sum(x_mx * w_mx * key_mx, -1) * inv_mx * (DIM**-0.5)
    gate_mx = mx.sigmoid(mx.sign(dot_mx) * mx.sqrt(mx.maximum(mx.abs(dot_mx), 1e-6)))
    gate_mx = mx.where(dot_mx == 0, mx.sigmoid(mx.array(0.001)), gate_mx)
    fallback_mx = (x_mx + gate_mx[..., None] * val_mx.astype(mx.float32)[..., None, :]).astype(mx.bfloat16)
    mx.eval(fallback_mx)

    # Re-run native Metal 4.1 unmasked for exact bit comparison on dot==0 row
    out_native_unmasked = np.empty_like(h_u16)
    assert (
        lib.v41_p7_engram_gate_add(
            ctx,
            h_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kv_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            qw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            img_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            0,
            M,
            HC,
            DIM,
            ctypes.c_float(eps),
            out_native_unmasked.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(ctypes.c_double(0.0)),
        )
        == 0
    )
    mlx_u16 = np.asarray(got_mlx.view(mx.uint16), dtype=np.uint16)
    fb_u16 = np.asarray(fallback_mx.view(mx.uint16), dtype=np.uint16)
    np.testing.assert_array_equal(out_native_unmasked[0, 0], mlx_u16[0, 0])
    np.testing.assert_array_equal(out_native_unmasked[0, 0], fb_u16[0, 0])


# ============================================================================
# 7. DEV-18: LIVE MTL4ComputeCommandEncoder + MTL4ArgumentTable DISPATCH TEST
# ============================================================================
def test_mtl4_native_encoder_dispatch_bit_exact():
    lib, ctx = _get_native_p7()
    lib.v41_p7_verify_mtl4_head_dispatch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.v41_p7_verify_mtl4_head_dispatch.restype = ctypes.c_int

    N, K = 4096, 512
    w_u16 = _generate_realistic_bf16_weight(N, K, 0.005, 0.05, seed=4242)
    rng = np.random.default_rng(4243)
    x_u16 = _f32_to_bf16_u16(rng.uniform(-1.0, 1.0, size=(64, K)).astype(np.float32))
    sz = SplitZip12Head(w_u16)
    try:
        for B in (1, 8, 32, 64):
            y_mtl4 = np.empty((B, N), dtype=np.float32)
            rc = lib.v41_p7_verify_mtl4_head_dispatch(
                ctx,
                sz._handle,
                x_u16[:B].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                B,
                y_mtl4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            assert rc == 0, f"MTL4 dispatch failed at B={B}: rc={rc}"
            y_ref = np.asarray(
                sz.project(mx.array(x_u16[:B], dtype=mx.uint16).view(mx.bfloat16)),
                dtype=np.float32,
            )
            np.testing.assert_array_equal(y_mtl4, y_ref)
    finally:
        sz.close()


# ============================================================================
# 8. DEV-06 & DEV-14: REAL CHECKPOINT w0_p7_results.json + REAL HEAD/EMBED
# ============================================================================
def _load_safetensors_bf16_u16(ckpt_dir: Path, tensor_name: str) -> np.ndarray:
    idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
    shard = ckpt_dir / idx["weight_map"][tensor_name]
    with shard.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        entry = hdr[tensor_name]
        assert entry["dtype"] == "BF16"
        start, end = entry["data_offsets"]
        data_off = 8 + hdr_len + start
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            view = np.frombuffer(mm, dtype=np.uint16, count=(end - start) // 2, offset=data_off).reshape(entry["shape"])
            out = np.array(view, copy=True)
            del view
            return out
        finally:
            mm.close()


def _sample_safetensors_rows(
    shard_path: Path, tensor_name: str, row_starts: list[int], rows_per_slice: int
) -> np.ndarray:
    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        entry = hdr[tensor_name]
        dtype_str = entry["dtype"]
        shape = entry["shape"]
        cols = int(shape[1])
        elem_bytes = 2 if dtype_str == "BF16" else 1
        np_dt = np.uint16 if dtype_str == "BF16" else np.uint8
        base_off = 8 + hdr_len + int(entry["data_offsets"][0])
        fd = f.fileno()
        chunks = []
        chunk_bytes = rows_per_slice * cols * elem_bytes
        for r0 in row_starts:
            byte_off = base_off + r0 * cols * elem_bytes
            raw = b""
            while len(raw) < chunk_bytes:
                more = os.pread(fd, chunk_bytes - len(raw), byte_off + len(raw))
                if not more:
                    raise ValueError(f"Short pread on {tensor_name}")
                raw += more
            chunks.append(np.frombuffer(raw, dtype=np_dt).reshape(rows_per_slice, cols))
        return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def test_real_checkpoint_w0_p7_head_embed_and_ecf4_size():
    w0_path = Path("/Users/omlx/dsp41-dspine/omlx-085/.unbounded-pillars/probes/wave0_gates/w0_p7_results.json")
    assert w0_path.exists(), f"Missing Wave 0 P7 receipt: {w0_path}"
    w0 = json.loads(w0_path.read_text())

    assert "bf16_tables" in w0
    assert "language_model.head.weight" in w0["bf16_tables"]
    assert "language_model.embed.weight" in w0["bf16_tables"]

    head_meta = w0["bf16_tables"]["language_model.head.weight"]
    emb_meta = w0["bf16_tables"]["language_model.embed.weight"]
    assert head_meta["total_escapes_outside_112_126"] == 105241
    assert head_meta["rows_gt_1pct"] == 0
    assert emb_meta["total_escapes_outside_112_126"] == 153974
    assert emb_meta["min_exp"] == 0 and emb_meta["max_exp"] == 128

    ckpt_dir = Path(w0["checkpoint"])
    if not (ckpt_dir / "model.safetensors.index.json").exists():
        pytest.skip(f"Checkpoint not mounted at {ckpt_dir}")

    # 1. REAL language_model.head.weight [129280, 5120] BF16 -> B=1..16 GEMV + 0.00e+00 NAX & B=256 <= 3.89 ms!
    real_head = _load_safetensors_bf16_u16(ckpt_dir, "language_model.head.weight")
    N, K = real_head.shape
    assert (N, K) == (129280, 5120)
    rng = np.random.default_rng(1214)
    x_u16 = _f32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(256, K)).astype(np.float32))

    sz_head = SplitZip12Head(real_head)
    try:
        gib = sz_head.footprint_bytes / float(1 << 30)
        assert sz_head.tile_esc_off_count == 161601
        assert gib < 0.935, f"Real head SplitZip-12b footprint too large: {gib:.4f} GiB"
        print(f"\n[REAL CKPT Head] SplitZip-12b = {gib:.4f} GiB, tile_esc_off = {sz_head.tile_esc_off_count}")
        # DEV-17: Verify real head.weight B=1..16 GEMV + B=17 Inline NAX via SplitZip12Head.project()!
        w_sub_f64 = _bf16_u16_to_f32(real_head[:4096]).astype(np.float64)
        for b_gemv in (1, 2, 3, 4, 8, 16, 17):
            xb = mx.array(x_u16[:b_gemv], dtype=mx.uint16).view(mx.bfloat16)
            yb = sz_head.project(xb)
            mx.eval(yb)
            assert yb.dtype == mx.float32 and yb.shape == (b_gemv, N)
            ref = _bf16_u16_to_f32(x_u16[:b_gemv]).astype(np.float64) @ w_sub_f64.T
            got = np.asarray(yb[:, :4096], dtype=np.float32)
            err = float(np.max(np.abs(got - ref)))
            assert err < 2e-3, f"REAL CKPT head B={b_gemv} drift too high: {err}"
    finally:
        sz_head.close()

    lib, ctx = _get_native_p7()
    lib.v41_p7_head_ab_verify_nax.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_ab_verify_nax.restype = ctypes.c_int
    for B in (16, 64, 256):
        raw_ms, sz_ms, max_err, exact_pct = (
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
        )
        rc = lib.v41_p7_head_ab_verify_nax(
            ctx,
            real_head.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            B,
            N,
            K,
            112,
            9 if B in (64, 256) else 3,
            ctypes.byref(raw_ms),
            ctypes.byref(sz_ms),
            ctypes.byref(max_err),
            ctypes.byref(exact_pct),
        )
        assert rc == 0
        print(
            f"[REAL CKPT Head] B={B:3d} | RawNAX={raw_ms.value:.3f} ms | "
            f"SZ12_InlineTG={sz_ms.value:.3f} ms | max_err={max_err.value:.2e} | exact={exact_pct.value:.2f}%"
        )
        assert max_err.value == 0.0
        assert exact_pct.value == 100.0
        if B == 64:
            assert sz_ms.value <= 1.80, f"REAL CKPT B=64 SZ12 regressed: {sz_ms.value:.3f} ms"
        if B == 256:
            assert sz_ms.value <= 3.89, f"REAL CKPT B=256 SZ12 exceeded 3.89 ms locked v3 RT2 gate: {sz_ms.value:.3f} ms"

    # DEV-08: Interleaved back-to-back B=64 SZ12 vs RawNAX A/B in the same process (eliminates drift/P-state bias)
    b64_raw_trials = []
    b64_sz_trials = []
    for trial in range(5):
        r_ms, s_ms, m_err, ex_pct = (
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
            ctypes.c_double(),
        )
        rc = lib.v41_p7_head_ab_verify_nax(
            ctx,
            real_head.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            64,
            N,
            K,
            112,
            7,
            ctypes.byref(r_ms),
            ctypes.byref(s_ms),
            ctypes.byref(m_err),
            ctypes.byref(ex_pct),
        )
        assert rc == 0 and m_err.value == 0.0 and ex_pct.value == 100.0
        b64_raw_trials.append(r_ms.value)
        b64_sz_trials.append(s_ms.value)
    b64_raw_med = float(np.median(b64_raw_trials))
    b64_sz_med = float(np.median(b64_sz_trials))
    print(
        f"[REAL CKPT Head B=64 INTERLEAVED x5] RawNAX_med={b64_raw_med:.3f} ms | "
        f"SZ12_InlineTG_med={b64_sz_med:.3f} ms | ratio={b64_sz_med / b64_raw_med:.3f}x | "
        f"trials_raw={[round(v, 3) for v in b64_raw_trials]} | trials_sz12={[round(v, 3) for v in b64_sz_trials]}"
    )
    assert b64_sz_med <= 1.80, f"Interleaved B=64 SZ12 exceeded 1.80 ms: {b64_sz_med:.3f} ms"
    del real_head

    # 2. REAL language_model.embed.weight [129280, 5120] BF16 -> 0 bit mismatches incl. >1% rows & exp=0/128!
    real_emb = _load_safetensors_bf16_u16(ckpt_dir, "language_model.embed.weight")
    assert real_emb.shape == (129280, 5120)
    exps_e = (real_emb >> np.uint16(7)) & np.uint16(0xFF)
    row_esc_counts = np.sum((exps_e < 112) | (exps_e > 126), axis=1)
    hot_rows = np.flatnonzero(row_esc_counts > 51).astype(np.int32)
    exp0_rows = np.flatnonzero(np.any(exps_e == 0, axis=1)).astype(np.int32)
    exp128_rows = np.flatnonzero(np.any(exps_e == 128, axis=1)).astype(np.int32)
    assert len(hot_rows) == emb_meta["rows_gt_1pct"] == 5
    assert len(exp0_rows) > 0 and len(exp128_rows) > 0
    must_rows = np.unique(np.concatenate([hot_rows, exp0_rows[:32], exp128_rows[:32]])).astype(np.int32)
    rand_rows = rng.integers(0, 129280, size=(4096 - len(must_rows),), dtype=np.int32)
    test_toks = np.concatenate([must_rows, rand_rows])
    # Explicitly assert exp=0 and exp=128 ARE present in the tested slice (DEV-17)!
    sampled_exps = (real_emb[test_toks] >> np.uint16(7)) & np.uint16(0xFF)
    assert bool(np.any(sampled_exps == 0)) and bool(np.any(sampled_exps == 128))

    sz_emb = SplitZip12Embed(real_emb)
    try:
        egib = sz_emb.footprint_bytes / float(1 << 30)
        assert egib < 0.935, f"Real embed SplitZip-12b footprint too large: {egib:.4f} GiB"
        out_emb = sz_emb(mx.array(test_toks, dtype=mx.int32))
        mx.eval(out_emb)
        got_emb = np.asarray(out_emb.view(mx.uint16), dtype=np.uint16)
        mismatches = int(np.count_nonzero(got_emb != real_emb[test_toks]))
        print(
            f"[REAL CKPT Embed] SplitZip-12b = {egib:.4f} GiB | M=4096 (incl. 5 >1% rows, "
            f"{int(np.sum(sampled_exps == 0))} exp=0, {int(np.sum(sampled_exps == 128))} exp=128) | "
            f"gpu_ms={sz_emb.last_gpu_ms:.4f} | bit_mismatches={mismatches}"
        )
        assert mismatches == 0
    finally:
        sz_emb.close()
    del real_emb

    # 3. DEV-13: REAL L1 & L14 Engram ECF4_BitPack bytes/row & bit-exact parity from real 1214 safetensors!
    idx_map = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]
    fp8_lut = _fp8_e4m3_table_f32()
    n_slices = 32
    rows_per_slice = 4096  # 131,072 real rows per layer across full [0..384M) span!
    real_bpr = {}
    for layer_id, total_rows in ((1, 384006168), (14, 384016682)):
        w_key = f"language_model.layers.{layer_id}.engram.embed.weight"
        s_key = f"language_model.layers.{layer_id}.engram.embed.scales"
        # Superblock-64 aligned stratified row offsets spanning the entire 384M-row table
        starts = [((total_rows - rows_per_slice) * i // (n_slices - 1)) & ~63 for i in range(n_slices)]
        w_real = _sample_safetensors_rows(ckpt_dir / idx_map[w_key], w_key, starts, rows_per_slice)
        s_real = _sample_safetensors_rows(ckpt_dir / idx_map[s_key], s_key, starts, rows_per_slice)
        n_samp = int(w_real.shape[0])

        tbl = ECF4EngramEmbedding(w_real, s_real, table_idx=0 if layer_id == 1 else 1, mode=ENGRAM_MODE_ECF4_BITPACK_RAM)
        try:
            bpr = tbl.footprint_bytes / float(n_samp)
            real_bpr[layer_id] = bpr
            # Verify 0 BF16 bit mismatches across 8,192 random real rows (2.10M BF16 values per layer!)
            check_ids = rng.integers(0, n_samp, size=(8192,), dtype=np.uint32)
            out_g = tbl(check_ids)
            mx.eval(out_g)
            got_u16 = np.asarray(out_g.view(mx.uint16), dtype=np.uint16)
            ref_w = fp8_lut[w_real[check_ids]]
            ref_s = (s_real[check_ids].astype(np.uint32) << np.uint32(23)).view(np.float32)
            ref_u16 = _f32_to_bf16_u16(ref_w * np.repeat(ref_s, 32, axis=1))
            mm = int(np.count_nonzero(got_u16 != ref_u16))
            print(f"[REAL CKPT Engram L{layer_id:2d} ECF4] sampled={n_samp} rows | avg={bpr:.2f} B/row | bit_mismatches={mm}")
            assert mm == 0
        finally:
            tbl.close()

    real_proj_gib = (real_bpr[1] * 384006168 + real_bpr[14] * 384016682) / float(1 << 30)
    print(
        f"[REAL CKPT Engram ECF4 131,072-ROW/LAYER STRATIFIED PROJECTION] "
        f"L1={real_bpr[1]:.2f} L14={real_bpr[14]:.2f} B/row -> "
        f"proj_768M={real_proj_gib:.3f} GiB (vs v3 158.213 GiB: {real_proj_gib - 158.213:+.3f} GiB | "
        f"7 sets={real_proj_gib / 7.0:.2f} GiB/set < 23 GiB; full 100% 768M-row scan runs if RAM promotion triggers)"
    )
    assert real_proj_gib / 7.0 < 23.0, f"Real ECF4 7-set size exceeded 23 GiB/set: {real_proj_gib / 7.0:.3f} GiB"


def test_gpu_cleanup():
    head_mod.clear_head_cache()
    if hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(0)
    mx.clear_cache()
