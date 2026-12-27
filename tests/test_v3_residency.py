# SPDX-License-Identifier: MIT
"""Unit and real-checkpoint tests for DEV-02 (`deepseek_v41_residency_estimate`).

Covers:
  - Converted (`omlx_deepseek_v41` spec v1/v2) and source (non-spec `deepseek_v41`) layouts
  - `native_metal41=True/False` x `preserve_mtp=True/False`
  - Canonical 256-dim FP8 ECF4_BitPack Engram sizing (221.19 B/row * 1.025 margin,
    citing `v41_integrated_model_exec.mm:725` & `ecf4_engram_pack.h:51`)
  - Proportional scaling for non-256 Engram row dimensions (`(22119 * D) // 256`) and U32-packed rows
  - Real `DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` checkpoint verification
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41.residency import (
    _CANONICAL_ENGRAM_ROW_DIM,
    _ECF4_CENTIBYTES_PER_CANONICAL_ROW,
    _ECF4_SLAB_OVERHEAD_MARGIN,
    _ecf4_engram_centibytes,
    deepseek_v41_residency_estimate,
)

REAL_OQ4E_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a valid safetensors file whose header declares exact dtypes/shapes/byte sizes.

    `tensors` maps tensor_name -> (dtype_str, shape, nbytes).
    Only the header + tiny payload are written? No: `header_with_offset` checks
    `length <= size - 8`, and `tensor_bytes` reads `data_offsets` from the header,
    so we allocate a sparse file of exact total size via `truncate` (instant, zero disk bloat!).
    """
    header = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + int(nbytes)],
        }
        offset += int(nbytes)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        # Ensure file size >= 8 + len(hdr_bytes) (data_offsets are metadata-only)
        fh.truncate(8 + len(hdr_bytes) + min(offset, 64))


def _make_converted_checkpoint(
    root: Path,
    *,
    engram_rows: int = 100_000,
    engram_dim: int = 256,
    engram_dtype: str = "F8_E4M3",
    version: int = 2,
) -> dict[str, int]:
    """Create a synthetic converted `omlx_deepseek_v41` checkpoint with known exact byte sizes."""
    root.mkdir(parents=True, exist_ok=True)
    base_other = 4_000_000
    moe_scales = 2_000_000
    head_bytes = 1_600_000
    embed_bytes = 1_600_000
    mtp_weight = 1_000_000
    mtp_moe_scales = 400_000

    elem_bytes = 4 if engram_dtype == "U32" else 1
    engram_w_bytes = engram_rows * engram_dim * elem_bytes
    eff_dim = engram_dim * 4 if engram_dtype == "U32" else engram_dim
    engram_s_bytes = engram_rows * max(1, eff_dim // 32)

    shard0 = "model-00001-of-00002.safetensors"
    shard1 = "model-00002-of-00002.safetensors"
    _write_fake_safetensors(
        root / shard0,
        {
            "language_model.layers.0.attn.wq_a.weight": ("U32", [1024, 1000], base_other),
            "language_model.layers.0.ffn.experts.w1.scales": ("U8", [128, 15625], moe_scales),
            "language_model.head.weight": ("BF16", [1000, 800], head_bytes),
            "language_model.embed.weight": ("BF16", [1000, 800], embed_bytes),
            "language_model.mtp.0.attn.wq_a.weight": ("U32", [500, 500], mtp_weight),
            "language_model.mtp.0.ffn.experts.w1.scales": ("U8", [128, 3125], mtp_moe_scales),
        },
    )
    _write_fake_safetensors(
        root / shard1,
        {
            "language_model.layers.1.engram.embed.weight": (
                engram_dtype,
                [engram_rows, engram_dim],
                engram_w_bytes,
            ),
            "language_model.layers.1.engram.embed.scales": (
                "U8",
                [engram_rows, max(1, eff_dim // 32)],
                engram_s_bytes,
            ),
        },
    )
    weight_map = {
        "language_model.layers.0.attn.wq_a.weight": shard0,
        "language_model.layers.0.ffn.experts.w1.scales": shard0,
        "language_model.head.weight": shard0,
        "language_model.embed.weight": shard0,
        "language_model.mtp.0.attn.wq_a.weight": shard0,
        "language_model.mtp.0.ffn.experts.w1.scales": shard0,
        "language_model.layers.1.engram.embed.weight": shard1,
        "language_model.layers.1.engram.embed.scales": shard1,
    }
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = {
        "model_type": "deepseek_v41",
        "omlx_deepseek_v41": {
            "version": version,
            "engram_tables": {
                "language_model.layers.1.engram.embed": {
                    "weight_file": shard1,
                    "weight_key": "language_model.layers.1.engram.embed.weight",
                    "scale_file": shard1,
                    "scale_key": "language_model.layers.1.engram.embed.scales",
                }
            },
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    return {
        "base_no_mtp": base_other + moe_scales + head_bytes + embed_bytes,
        "mtp_total": mtp_weight + mtp_moe_scales,
        "moe_scales": moe_scales,
        "head_embed": head_bytes + embed_bytes,
        "engram_raw": engram_w_bytes + engram_s_bytes,
        "engram_rows": engram_rows,
        "eff_dim": eff_dim,
    }


def _make_source_checkpoint(
    root: Path,
    *,
    engram_rows: int = 100_000,
    engram_dim: int = 256,
) -> dict[str, int]:
    """Create a synthetic source (non-spec) `deepseek_v41` checkpoint with `mtp.*` tensors."""
    root.mkdir(parents=True, exist_ok=True)
    attn_w = 4_000_000
    attn_s = 125_000
    moe_w = 8_000_000
    moe_s = 2_000_000
    head_fp8 = 800_000  # expands x2 to 1,600,000 BF16
    head_s = 25_000     # dropped when expanded to BF16
    embed_fp8 = 800_000 # expands x2 to 1,600,000 BF16
    embed_s = 25_000
    mtp_w = 1_200_000
    mtp_moe_s = 400_000

    engram_w = engram_rows * engram_dim
    engram_s = engram_rows * max(1, engram_dim // 32)

    shard0 = "model-00001-of-00002.safetensors"
    shard1 = "model-00002-of-00002.safetensors"
    _write_fake_safetensors(
        root / shard0,
        {
            "layers.0.attn.wq_a.weight": ("F8_E4M3", [2000, 2000], attn_w),
            "layers.0.attn.wq_a.scale": ("U8", [63, 63], attn_s),
            "layers.0.ffn.experts.w1.weight": ("U8", [128, 62500], moe_w),
            "layers.0.ffn.experts.w1.scale": ("U8", [128, 15625], moe_s),
            "head.weight": ("F8_E4M3", [1000, 800], head_fp8),
            "head.scale": ("U8", [32, 25], head_s),
            "embed.weight": ("F8_E4M3", [1000, 800], embed_fp8),
            "embed.scale": ("U8", [32, 25], embed_s),
            "mtp.0.attn.wq_a.weight": ("F8_E4M3", [1200, 1000], mtp_w),
            "mtp.0.ffn.experts.w1.weight": ("U8", [128, 3125], 400_000),
            "mtp.0.ffn.experts.w1.scale": ("U8", [128, 3125], mtp_moe_s),
        },
    )
    _write_fake_safetensors(
        root / shard1,
        {
            "layers.1.engram.embed.weight": ("F8_E4M3", [engram_rows, engram_dim], engram_w),
            "layers.1.engram.embed.scale": ("U8", [engram_rows, max(1, engram_dim // 32)], engram_s),
        },
    )
    weight_map = {
        "layers.0.attn.wq_a.weight": shard0,
        "layers.0.attn.wq_a.scale": shard0,
        "layers.0.ffn.experts.w1.weight": shard0,
        "layers.0.ffn.experts.w1.scale": shard0,
        "head.weight": shard0,
        "head.scale": shard0,
        "embed.weight": shard0,
        "embed.scale": shard0,
        "mtp.0.attn.wq_a.weight": shard0,
        "mtp.0.ffn.experts.w1.weight": shard0,
        "mtp.0.ffn.experts.w1.scale": shard0,
        "layers.1.engram.embed.weight": shard1,
        "layers.1.engram.embed.scale": shard1,
    }
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    return {
        "base_no_mtp": attn_w + attn_s + moe_w + moe_s + head_fp8 * 2 + embed_fp8 * 2,
        "mtp_total": mtp_w + 400_000 + mtp_moe_s,
        "moe_scales": moe_s,
        "head_embed": head_fp8 * 2 + embed_fp8 * 2,
        "engram_raw": engram_w + engram_s,
        "engram_rows": engram_rows,
        "eff_dim": engram_dim,
    }


def test_converted_spec_native_and_preserve_mtp_matrix(tmp_path: Path):
    meta = _make_converted_checkpoint(tmp_path / "conv", engram_rows=100_000, engram_dim=256)
    ckpt = tmp_path / "conv"

    e_mlx_nomtp = deepseek_v41_residency_estimate(ckpt, native_metal41=False, preserve_mtp=False)
    e_mlx_mtp = deepseek_v41_residency_estimate(ckpt, native_metal41=False, preserve_mtp=True)
    e_m41_nomtp = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=False)
    e_m41_mtp = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=True)

    assert all(e.supported for e in (e_mlx_nomtp, e_mlx_mtp, e_m41_nomtp, e_m41_mtp))

    # Non-native MLX path exact formulas
    assert e_mlx_nomtp.engram_bytes == meta["engram_raw"]
    assert e_mlx_nomtp.resident_bytes == int((meta["base_no_mtp"] + meta["engram_raw"]) * 1.05)
    assert e_mlx_mtp.resident_bytes == int(
        (meta["base_no_mtp"] + meta["mtp_total"] + meta["engram_raw"]) * 1.05
    )
    assert e_mlx_mtp.mmap_bytes > e_mlx_nomtp.mmap_bytes

    # Native Metal 4.1 exact formulas: C4 50% backbone MoE scales + SplitZip-12b 25% head/embed + ECF4 Engram
    # MTP scales remain MLX (NOT halved by C4)!
    expected_ecf4 = int(((meta["engram_rows"] * 22119 + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN)
    assert e_m41_nomtp.engram_bytes == expected_ecf4
    assert e_m41_mtp.engram_bytes == expected_ecf4
    assert expected_ecf4 < meta["engram_raw"]

    base_native_nomtp = meta["base_no_mtp"] - meta["moe_scales"] // 2 - meta["head_embed"] // 4
    base_native_mtp = base_native_nomtp + meta["mtp_total"]
    assert e_m41_nomtp.resident_bytes == int((base_native_nomtp + expected_ecf4) * 1.02)
    assert e_m41_mtp.resident_bytes == int((base_native_mtp + expected_ecf4) * 1.02)
    assert e_m41_mtp.mmap_bytes - e_m41_nomtp.mmap_bytes == int(
        base_native_mtp * 1.02
    ) - int(base_native_nomtp * 1.02)
    assert e_m41_nomtp.resident_bytes < e_mlx_nomtp.resident_bytes


def test_source_non_spec_respects_preserve_mtp_dev02(tmp_path: Path):
    """DEV-02 regression: non-spec source branch MUST gate MTP skipping on `not preserve_mtp`."""
    meta = _make_source_checkpoint(tmp_path / "src", engram_rows=50_000, engram_dim=256)
    ckpt = tmp_path / "src"

    e_mlx_nomtp = deepseek_v41_residency_estimate(ckpt, native_metal41=False, preserve_mtp=False)
    e_mlx_mtp = deepseek_v41_residency_estimate(ckpt, native_metal41=False, preserve_mtp=True)
    e_m41_nomtp = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=False)
    e_m41_mtp = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=True)

    assert all(e.supported for e in (e_mlx_nomtp, e_mlx_mtp, e_m41_nomtp, e_m41_mtp))

    # Critical DEV-02 assertion: preserve_mtp=True MUST include mtp.* weights on non-spec layout!
    assert e_mlx_mtp.resident_bytes == int(
        (meta["base_no_mtp"] + meta["mtp_total"] + meta["engram_raw"]) * 1.05
    )
    assert e_mlx_nomtp.resident_bytes == int((meta["base_no_mtp"] + meta["engram_raw"]) * 1.05)
    assert e_mlx_mtp.resident_bytes > e_mlx_nomtp.resident_bytes
    assert e_mlx_mtp.mmap_bytes > e_mlx_nomtp.mmap_bytes

    expected_ecf4 = int(((meta["engram_rows"] * 22119 + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN)
    assert e_m41_nomtp.engram_bytes == expected_ecf4
    assert e_m41_mtp.engram_bytes == expected_ecf4
    base_native_nomtp = meta["base_no_mtp"] - meta["moe_scales"] // 2 - meta["head_embed"] // 4
    base_native_mtp = base_native_nomtp + meta["mtp_total"]
    assert e_m41_nomtp.resident_bytes == int((base_native_nomtp + expected_ecf4) * 1.02)
    assert e_m41_mtp.resident_bytes == int((base_native_mtp + expected_ecf4) * 1.02)


@pytest.mark.parametrize("row_dim", [128, 256, 512, 1280])
def test_ecf4_row_dim_validation_and_proportional_scaling(tmp_path: Path, row_dim: int):
    rows = 10_000
    ckpt = tmp_path / f"dim_{row_dim}"
    _make_converted_checkpoint(ckpt, engram_rows=rows, engram_dim=row_dim)
    est = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=False)

    expected_cb_per_row = (
        _ECF4_CENTIBYTES_PER_CANONICAL_ROW
        if row_dim == _CANONICAL_ENGRAM_ROW_DIM
        else (_ECF4_CENTIBYTES_PER_CANONICAL_ROW * row_dim) // _CANONICAL_ENGRAM_ROW_DIM
    )
    expected_engram = int(((rows * expected_cb_per_row + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN)
    assert est.engram_bytes == expected_engram


def test_ecf4_u32_packed_engram_dim_handling(tmp_path: Path):
    """A U32-packed 256-dim FP8 row has shape[1]==64 (4 bytes/u32) -> eff_dim==256 -> exact 22119."""
    rows = 10_000
    ckpt = tmp_path / "u32_packed"
    _make_converted_checkpoint(ckpt, engram_rows=rows, engram_dim=64, engram_dtype="U32")
    est = deepseek_v41_residency_estimate(ckpt, native_metal41=True, preserve_mtp=False)
    expected = int(((rows * 22119 + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN)
    assert est.engram_bytes == expected
    assert _ecf4_engram_centibytes({"shape": [rows], "dtype": "F8_E4M3"}) == 0


@pytest.mark.skipif(
    not REAL_OQ4E_CHECKPOINT.is_dir(),
    reason="Real oQ4e-ngram-mtp checkpoint not present on disk",
)
def test_real_oq4e_ngram_mtp_checkpoint_residency():
    e_mlx_nomtp = deepseek_v41_residency_estimate(
        REAL_OQ4E_CHECKPOINT, native_metal41=False, preserve_mtp=False
    )
    e_mlx_mtp = deepseek_v41_residency_estimate(
        REAL_OQ4E_CHECKPOINT, native_metal41=False, preserve_mtp=True
    )
    e_m41_nomtp = deepseek_v41_residency_estimate(
        REAL_OQ4E_CHECKPOINT, native_metal41=True, preserve_mtp=False
    )
    e_m41_mtp = deepseek_v41_residency_estimate(
        REAL_OQ4E_CHECKPOINT, native_metal41=True, preserve_mtp=True
    )

    assert all(e.supported for e in (e_mlx_nomtp, e_mlx_mtp, e_m41_nomtp, e_m41_mtp))

    # Real checkpoint has 384,006,168 + 384,016,682 = 768,022,850 rows x 256 FP8 dim
    total_rows = 384_006_168 + 384_016_682
    expected_ecf4 = int(((total_rows * 22119 + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN)
    assert e_m41_nomtp.engram_bytes == expected_ecf4
    assert e_m41_mtp.engram_bytes == expected_ecf4
    assert 160.0 <= e_m41_nomtp.engram_bytes / (1 << 30) <= 165.0
    assert 185.0 <= e_mlx_nomtp.engram_bytes / (1 << 30) <= 192.0

    # Preserving the 3-layer DSpark MTP drafter adds ~4-12 GiB cleanly
    assert e_mlx_mtp.mmap_bytes > e_mlx_nomtp.mmap_bytes
    assert e_m41_mtp.mmap_bytes > e_m41_nomtp.mmap_bytes
    assert e_m41_mtp.resident_bytes > e_m41_nomtp.resident_bytes

    # Native Metal 4.1 significantly reduces both resident and mmap estimates
    assert e_m41_nomtp.mmap_bytes < e_mlx_nomtp.mmap_bytes - (5 << 30)
    assert e_m41_nomtp.resident_bytes < e_mlx_nomtp.resident_bytes - (30 << 30)
    assert e_m41_mtp.resident_bytes < e_mlx_mtp.resident_bytes - (30 << 30)
