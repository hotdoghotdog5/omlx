# SPDX-License-Identifier: MIT
"""Native C++20 extension, numpy, and Metal 4.1 GPU parity tests for Track B (TB-3).

Separated from pure-stdlib tests/test_tb3_opt_in_engram_moe_q3.py for Linux proof-fleet Gate 4 safety.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension
from omlx.patches.deepseek_v41.tb3_codecs import (
    ENGRAM_L14_ROWS,
    MOE_Q3_G64_TILE_BYTES,
    MOE_Q3_G64_TOTAL_40L_BYTES,
    MOE_Q3_G64_W2_LAYER_BYTES,
    MOE_Q3_G64_W13_LAYER_BYTES,
    TB3_ENGRAM_CODEC_FP6_E2M3_NZ,
    TB3_ENGRAM_CODEC_FP6_SC127,
    TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ,
    TB3_ENGRAM_CODEC_M5ENG_PQ,
    TB3_ENGRAM_CODEC_NONE,
    TB3_ENGRAM_CODEC_Q4_G64,
    TB3_ENGRAM_CODEC_Q5_G256,
    engram_codec_full_model_bytes,
    moe_q3_g64_byte_accounting,
)

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
P7_SHADER_PATH = NATIVE_ROOT / "shaders/p7_head_embed_engram.metal"
ABI_HEADER_PATH = NATIVE_ROOT / "include/v41_metal41_abi.h"


def _make_realistic_engram_fp8_rows(num_rows: int, seed: int = 1214) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(seed)
    exps = rng.choice(
        np.array([1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8),
        size=(num_rows, 256),
        p=[0.005, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.18, 0.28, 0.24, 0.08],
    )
    mants = rng.integers(0, 8, size=(num_rows, 256), dtype=np.uint8)
    mants = np.where((exps == 15) & (mants == 7), 6, mants).astype(np.uint8)
    signs = rng.integers(0, 2, size=(num_rows, 256), dtype=np.uint8)
    w_fp8 = ((signs << 7) | (exps << 3) | mants).astype(np.uint8)
    w_fp8[0, 0] = (0 << 7) | (0 << 3) | 1
    w_fp8[0, 1] = (1 << 7) | (0 << 3) | 2
    s8 = rng.choice(np.array([119, 120], dtype=np.uint8), size=(num_rows, 8), p=[0.30, 0.70])
    return w_fp8.tobytes(), s8.tobytes()


def _f32_array_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    return bytes(bf16.tobytes())


def _get_ext():
    return load_v41_metal41_extension()


def test_tb3_native_byte_accounting_parity():
    ext = _get_ext()
    acc = moe_q3_g64_byte_accounting()
    nat = dict(ext.tb3_moe_q3_g64_byte_accounting())
    assert nat["tile_bytes"] == MOE_Q3_G64_TILE_BYTES
    assert nat["w13_layer_bytes"] == MOE_Q3_G64_W13_LAYER_BYTES
    assert nat["w2_layer_bytes"] == MOE_Q3_G64_W2_LAYER_BYTES
    assert nat["total_40l_bytes"] == MOE_Q3_G64_TOTAL_40L_BYTES
    assert abs(float(nat["total_40l_gib"]) - 221.484375) < 1e-9
    assert abs(float(nat["delta_vs_2c_default_gib"]) - float(acc["delta_vs_2c_default_gib"])) < 1e-9

    for name, cid, pq_b in (
        ("none", TB3_ENGRAM_CODEC_NONE, 16),
        ("fp6_e2m3_if_g2_fail", TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 16),
        ("fp6_e2m3_nz", TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 16),
        ("l1_lossless_l14_fp6_nz", TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ, 16),
        ("fp6_sc127", TB3_ENGRAM_CODEC_FP6_SC127, 16),
        ("q5_g256", TB3_ENGRAM_CODEC_Q5_G256, 16),
        ("q4_g64", TB3_ENGRAM_CODEC_Q4_G64, 16),
        ("m5eng_pq", TB3_ENGRAM_CODEC_M5ENG_PQ, 8),
        ("m5eng_pq", TB3_ENGRAM_CODEC_M5ENG_PQ, 16),
        ("m5eng_pq", TB3_ENGRAM_CODEC_M5ENG_PQ, 24),
    ):
        assert engram_codec_full_model_bytes(name, pq_code_bytes=pq_b) == int(ext.tb3_engram_full_model_bytes(cid, pq_b))


def test_tb3_engram_all_codecs_cpu_roundtrip_and_sqnr():
    ext = _get_ext()
    num_rows = 64
    w_fp8, s8 = _make_realistic_engram_fp8_rows(num_rows, seed=2026)

    r_fp6_nz = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_FP6_E2M3_NZ, w_fp8, s8, num_rows, 16))
    assert r_fp6_nz["packed_bytes"] == num_rows * 192 + (num_rows + 3) // 4
    assert r_fp6_nz["exact_zero_underflow_count"] == 0
    assert r_fp6_nz["nonzero_input_count"] == num_rows * 256
    assert r_fp6_nz["sqnr_db"] >= 33.0
    assert r_fp6_nz["max_abs_err"] <= 0.13

    r_hyb = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ, w_fp8, s8, num_rows, 16))
    assert r_hyb["exact_zero_underflow_count"] == 0
    assert r_hyb["sqnr_db"] >= 36.0
    assert r_hyb["max_abs_err"] <= 0.13

    r_sc127 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_FP6_SC127, w_fp8, s8, num_rows, 16))
    assert r_sc127["packed_bytes"] == num_rows * 192
    assert r_sc127["sqnr_db"] >= 26.0
    assert r_sc127["max_abs_err"] <= 0.13

    r_q5 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_Q5_G256, w_fp8, s8, num_rows, 16))
    assert r_q5["packed_bytes"] == num_rows * 164
    assert r_q5["sqnr_db"] >= 22.0

    r_q4 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_Q4_G64, w_fp8, s8, num_rows, 16))
    assert r_q4["packed_bytes"] == num_rows * 144
    assert r_q4["sqnr_db"] >= 18.0

    r_pq8 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_M5ENG_PQ, w_fp8, s8, num_rows, 8))
    r_pq16 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_M5ENG_PQ, w_fp8, s8, num_rows, 16))
    r_pq24 = dict(ext.tb3_engram_cpu_roundtrip(TB3_ENGRAM_CODEC_M5ENG_PQ, w_fp8, s8, num_rows, 24))
    assert r_pq8["packed_bytes"] == num_rows * 8 + 128 * 1024
    assert r_pq16["packed_bytes"] == num_rows * 16 + 128 * 1024
    assert r_pq24["packed_bytes"] == num_rows * 24 + 256 * 1024
    assert r_pq24["sqnr_db"] >= r_pq16["sqnr_db"]
    assert r_pq8["sqnr_db"] >= 15.0


def test_tb3_moe_q3_g64_cpu_roundtrip_idempotence_and_sqnr():
    ext = _get_ext()
    rng = np.random.default_rng(777)

    w13 = rng.normal(0.0, 0.08, size=(2 * 2304, 5120)).astype(np.float32)
    r_w13 = dict(ext.tb3_moe_q3_g64_cpu_roundtrip(False, _f32_array_to_bf16_bytes(w13)))
    assert r_w13["packed_bytes"] == 72 * 40 * 3584
    assert r_w13["idempotent_bit_mismatches"] <= int(0.0005 * w13.size)
    assert r_w13["sqnr_db"] >= 14.0

    w2 = rng.normal(0.0, 0.08, size=(5120, 2304)).astype(np.float32)
    r_w2 = dict(ext.tb3_moe_q3_g64_cpu_roundtrip(True, _f32_array_to_bf16_bytes(w2)))
    assert r_w2["packed_bytes"] == 80 * 18 * 3584
    assert r_w2["idempotent_bit_mismatches"] <= int(0.0005 * w2.size)
    assert r_w2["sqnr_db"] >= 14.0


def test_tb3_engram_multislab_bounds_and_m5eng_pq_twopass():
    ext = _get_ext()
    for cid, exp_slabs in (
        (TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 6),
        (TB3_ENGRAM_CODEC_FP6_SC127, 6),
        (TB3_ENGRAM_CODEC_Q5_G256, 6),
        (TB3_ENGRAM_CODEC_Q4_G64, 5),
        (TB3_ENGRAM_CODEC_M5ENG_PQ, 1),
    ):
        bounds = list(ext.tb3_engram_slab_bounds_cpu(ENGRAM_L14_ROWS, cid))
        assert len(bounds) == exp_slabs + 1
        assert bounds[0] == 0
        assert bounds[-1] == ENGRAM_L14_ROWS
        for i in range(1, exp_slabs):
            assert bounds[i] % 64 == 0
            assert bounds[i - 1] <= bounds[i]

    rng_pq = np.random.default_rng(404)
    n_modes = 16
    mode_exps = rng_pq.choice(np.array([10, 11, 12, 13, 14], dtype=np.uint8), size=(n_modes, 256))
    mode_mants = rng_pq.integers(0, 8, size=(n_modes, 256), dtype=np.uint8)
    mode_signs = rng_pq.integers(0, 2, size=(n_modes, 256), dtype=np.uint8)
    modes_w = ((mode_signs << 7) | (mode_exps << 3) | mode_mants).astype(np.uint8)

    def _sample_clustered(n_rows: int, seed: int) -> tuple[bytes, bytes]:
        r = np.random.default_rng(seed)
        idx = r.integers(0, n_modes, size=n_rows)
        w = modes_w[idx].copy()
        flip = r.random(w.shape) < 0.04
        w[flip] = w[flip] ^ np.uint8(1)
        s = np.full((n_rows, 8), 120, dtype=np.uint8)
        return w.tobytes(), s.tobytes()

    sample_w, sample_s = _sample_clustered(128, seed=404)
    data_w, data_s = _sample_clustered(64, seed=505)
    sqnrs = []
    for pq_b, exp_cb1 in ((8, 0), (16, 0), (24, 65536)):
        res = dict(ext.tb3_engram_m5eng_pq_twopass_cpu(sample_w, sample_s, 128, data_w, data_s, 64, pq_b))
        assert res["cb0_len"] == 65536
        assert res["cb1_len"] == exp_cb1
        assert res["packed_bytes"] == 64 * pq_b + (65536 + exp_cb1) * 2
        sqnrs.append(float(res["sqnr_db"]))
    assert sqnrs[0] >= 15.0
    assert sqnrs[2] >= sqnrs[1] >= sqnrs[0]


def test_tb3_moe_q3_g64_mxfp4_direct_pack_and_tile_builder():
    ext = _get_ext()
    rng = np.random.default_rng(2027)

    w1_fp4 = rng.integers(0, 256, size=(2304, 5120 // 2), dtype=np.uint8).tobytes()
    s1_u8 = rng.choice(np.array([119, 120, 121], dtype=np.uint8), size=(2304, 5120 // 32)).tobytes()
    w3_fp4 = rng.integers(0, 256, size=(2304, 5120 // 2), dtype=np.uint8).tobytes()
    s3_u8 = rng.choice(np.array([119, 120, 121], dtype=np.uint8), size=(2304, 5120 // 32)).tobytes()
    r13 = dict(ext.tb3_moe_q3_g64_mxfp4_cpu_roundtrip(False, w1_fp4, s1_u8, w3_fp4, s3_u8))
    assert r13["packed_bytes"] == 72 * 40 * 3584
    assert r13["idempotent_word_diffs"] == 0

    w2_fp4 = rng.integers(0, 256, size=(5120, 2304 // 2), dtype=np.uint8).tobytes()
    s2_u8 = rng.choice(np.array([119, 120, 121], dtype=np.uint8), size=(5120, 2304 // 32)).tobytes()
    r2 = dict(ext.tb3_moe_q3_g64_mxfp4_cpu_roundtrip(True, w2_fp4, s2_u8))
    assert r2["packed_bytes"] == 80 * 18 * 3584
    assert r2["idempotent_word_diffs"] == 0

    counts = [0, 3, 16, 17, 33, 0, 1]
    tiles = list(ext.tb3_moe_q3_g64_build_m16_tiles_cpu(counts, 64))
    assert tiles == [
        (1, 0, 3),
        (2, 3, 19),
        (3, 19, 35),
        (3, 35, 36),
        (4, 36, 52),
        (4, 52, 68),
        (4, 68, 69),
        (6, 69, 70),
    ]


def test_tb3_verify_script_mxfp4_decode_and_main_orchestration(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("verify_tb3_gpu_nat_test", REPO_ROOT / "scripts/verify_tb3_gpu.py")
    assert spec is not None and spec.loader is not None
    verify_tb3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify_tb3)

    w_fp4 = bytes([0x21, 0xA9] + [0x00] * 14)  # nibbles: +0.5, +1.0, -0.5, -1.0
    bf = np.frombuffer(verify_tb3._decode_mxfp4_to_bf16_bytes(w_fp4, bytes([127]), 1, 32), dtype=np.uint16)
    vals = (bf.astype(np.uint32) << np.uint32(16)).view(np.float32)
    assert np.allclose(vals[:4], [0.5, 1.0, -0.5, -1.0])
    assert np.all(vals[4:] == 0.0)

    w_raw = bytes(range(256)) * 2
    s_raw = bytes([120] * 16)
    fake_model_dir = tmp_path / "model"
    fake_model_dir.mkdir()
    for fname, layer_idx in (("model-00002-of-00082.safetensors", 1), ("model-00001-of-00082.safetensors", 14)):
        hdr = json.dumps(
            {
                f"language_model.layers.{layer_idx}.engram.embed.weight": {"shape": [2, 256], "data_offsets": [0, len(w_raw)]},
                f"language_model.layers.{layer_idx}.engram.embed.scales": {
                    "shape": [2, 8],
                    "data_offsets": [len(w_raw), len(w_raw) + len(s_raw)],
                },
            }
        ).encode("utf-8")
        (fake_model_dir / fname).write_bytes(struct.pack("<Q", len(hdr)) + hdr + w_raw + s_raw)

    def _write_stub_moe(path: Path, entries: list[tuple[str, list[int], int]]) -> None:
        meta: dict[str, Any] = {}
        cur = 0
        for k, sh, elem_b in entries:
            n = elem_b
            for d in sh:
                n *= d
            meta[k] = {"shape": sh, "data_offsets": [cur, cur + n]}
            cur += n
        hdr = json.dumps(meta).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(cur))

    _write_stub_moe(
        fake_model_dir / "model-00023-of-00082.safetensors",
        [
            ("language_model.layers.0.ffn.experts.w1.weight", [1, 2304, 640], 4),
            ("language_model.layers.0.ffn.experts.w1.scales", [1, 2304, 160], 1),
            ("language_model.layers.0.ffn.experts.w3.weight", [1, 2304, 640], 4),
            ("language_model.layers.0.ffn.experts.w3.scales", [1, 2304, 160], 1),
        ],
    )
    _write_stub_moe(
        fake_model_dir / "model-00024-of-00082.safetensors",
        [
            ("language_model.layers.0.ffn.experts.w2.weight", [1, 5120, 288], 4),
            ("language_model.layers.0.ffn.experts.w2.scales", [1, 5120, 72], 1),
        ],
    )

    class _StubExt:
        def tb3_engram_cpu_roundtrip(self, *_a: Any) -> dict[str, Any]:
            return {"sqnr_db": 35.0, "max_abs_err": 0.05, "exact_zero_underflow_count": 0}

        def tb3_engram_gpu_verify(self, *_a: Any) -> dict[str, Any]:
            return {"bit_mismatches": 0, "gpu_ms": 0.1}

        def tb3_engram_multislab_gpu_verify(self, *_a: Any) -> dict[str, Any]:
            return {"bit_mismatches": 0, "gpu_ms": 0.1}

        def tb3_moe_q3_g64_mxfp4_cpu_roundtrip(self, *_a: Any) -> dict[str, Any]:
            return {"idempotent_word_diffs": 0, "packed_bytes": 10321920}

        def tb3_moe_q3_g64_gpu_verify(self, *_a: Any) -> dict[str, Any]:
            return {"unpack_bit_mismatches": 0, "nax_rel_l2": 0.001, "gpu_ms": 0.2}

        def tb3_moe_q3_g64_grouped_gpu_verify(self, *_a: Any) -> dict[str, Any]:
            return {"rel_l2": 0.001, "gpu_ms": 0.3}

    out_json = tmp_path / "tb3_out.json"
    fake_vm = {
        "__page_size_bytes__": 16384,
        "Pageouts": 0,
        "Swapouts": 0,
        "Pages occupied by compressor": 1000,
    }
    with (
        patch.object(verify_tb3, "MODEL_DIR", fake_model_dir),
        patch.object(verify_tb3, "_vm_stat_snapshot", return_value=fake_vm),
        patch("omlx.patches.deepseek_v41.metal41_engine.load_v41_metal41_extension", return_value=_StubExt()),
        patch("sys.argv", ["verify_tb3_gpu.py", "--num-engram-rows", "2", "--moe-m", "16", "--skip-agx3", "--out", str(out_json)]),
    ):
        assert verify_tb3.main() == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["overall_ok"] is True
    assert payload["moe_real_expert0_source"] == "real_1214_shards_23_and_24_expert_0"
    assert payload["vm_stat"]["comp_delta_bytes"] == 0
    assert len(payload["engram_codecs"]) == 8


def test_tb3_gpu_engram_and_moe_q3_g64_parity():
    ext = _get_ext()
    num_rows = 512
    w_fp8, s8 = _make_realistic_engram_fp8_rows(num_rows, seed=31415)
    row_ids = [0, 1, 63, 64, 127, 128, 191, 192, 255, 256, 319, 320, 383, 384, 447, 448, 511, 512]

    for cid, pq_b in (
        (TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 16),
        (TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ, 16),
        (TB3_ENGRAM_CODEC_FP6_SC127, 16),
        (TB3_ENGRAM_CODEC_Q5_G256, 16),
        (TB3_ENGRAM_CODEC_Q4_G64, 16),
        (TB3_ENGRAM_CODEC_M5ENG_PQ, 8),
        (TB3_ENGRAM_CODEC_M5ENG_PQ, 16),
        (TB3_ENGRAM_CODEC_M5ENG_PQ, 24),
    ):
        res = dict(
            ext.tb3_engram_gpu_verify(str(P7_SHADER_PATH), str(ABI_HEADER_PATH), cid, w_fp8, s8, num_rows, row_ids, pq_b)
        )
        assert res["bit_mismatches"] == 0
        assert res["total_elements"] == len(row_ids) * 256

        res_slab = dict(
            ext.tb3_engram_multislab_gpu_verify(
                str(P7_SHADER_PATH), str(ABI_HEADER_PATH), cid, w_fp8, s8, num_rows, row_ids, pq_b
            )
        )
        assert res_slab["bit_mismatches"] == 0
        assert res_slab["total_elements"] == len(row_ids) * 256

    rng = np.random.default_rng(999)
    m_rows = 16
    w13 = rng.normal(0.0, 0.05, size=(2 * 2304, 5120)).astype(np.float32)
    x_w13 = rng.normal(0.0, 0.25, size=(m_rows, 5120)).astype(np.float32)
    rw = [0.25] * m_rows
    res_w13 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(
            str(NATIVE_ROOT), False, m_rows, _f32_array_to_bf16_bytes(w13), _f32_array_to_bf16_bytes(x_w13), rw, 10.0
        )
    )
    assert res_w13["unpack_bit_mismatches"] == 0
    assert res_w13["nax_rel_l2"] < 1e-2

    w2 = rng.normal(0.0, 0.05, size=(5120, 2304)).astype(np.float32)
    x_w2 = rng.normal(0.0, 0.25, size=(m_rows, 2304)).astype(np.float32)
    res_w2 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(
            str(NATIVE_ROOT), True, m_rows, _f32_array_to_bf16_bytes(w2), _f32_array_to_bf16_bytes(x_w2), [], 10.0
        )
    )
    assert res_w2["unpack_bit_mismatches"] == 0
    assert res_w2["nax_rel_l2"] < 1e-2

    g_b, g_e, g_topk = 18, 4, 2
    g_w1 = rng.normal(0.0, 0.05, size=(g_e, 2304, 5120)).astype(np.float32)
    g_w3 = rng.normal(0.0, 0.05, size=(g_e, 2304, 5120)).astype(np.float32)
    g_w2 = rng.normal(0.0, 0.05, size=(g_e, 5120, 2304)).astype(np.float32)
    g_x = rng.normal(0.0, 0.25, size=(g_b, 5120)).astype(np.float32)
    g_ids: list[int] = []
    g_wts: list[float] = []
    for b in range(g_b):
        if b < 17:
            g_ids.extend([2, 3])
            g_wts.extend([0.6, 0.4])
        else:
            g_ids.extend([0, 1])
            g_wts.extend([0.7, 0.3])
    res_grouped = dict(
        ext.tb3_moe_q3_g64_grouped_gpu_verify(
            str(NATIVE_ROOT),
            g_b,
            g_e,
            g_topk,
            _f32_array_to_bf16_bytes(g_w1),
            _f32_array_to_bf16_bytes(g_w3),
            _f32_array_to_bf16_bytes(g_w2),
            _f32_array_to_bf16_bytes(g_x),
            g_ids,
            g_wts,
            10.0,
        )
    )
    assert res_grouped["rel_l2"] < 1e-2

    # Gate 3 #1412 regression check: mismatched rw.size() must throw ValueError (std::invalid_argument).
    with pytest.raises(ValueError, match="rw size mismatch"):
        ext.tb3_moe_q3_g64_gpu_verify(
            str(NATIVE_ROOT),
            False,
            m_rows,
            _f32_array_to_bf16_bytes(w13),
            _f32_array_to_bf16_bytes(x_w13),
            [0.25] * (m_rows - 1),
            10.0,
        )
