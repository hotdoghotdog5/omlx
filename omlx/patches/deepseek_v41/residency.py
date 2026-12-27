# SPDX-License-Identifier: Apache-2.0
"""Original and converted V4.1 residency estimates from tensor headers."""

import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class EngramResidencyEstimate:
    supported: bool
    resident_bytes: int
    mmap_bytes: int
    engram_bytes: int

    def force_ssd_offload(self, memory_ceiling):
        return (
            self.supported
            and memory_ceiling > 0
            and self.resident_bytes > memory_ceiling >= self.mmap_bytes
        )


@lru_cache(maxsize=128)
def header_with_offset(filename, size, mtime_ns):
    """A shard's safetensors header and the file offset of its tensor data."""
    with open(filename, "rb") as file:
        raw = file.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensors header")
        length = struct.unpack("<Q", raw)[0]
        if length > size - 8:
            raise ValueError("Invalid safetensors header length")
        return json.loads(file.read(length)), 8 + length


def _header(filename, size, mtime_ns):
    return header_with_offset(filename, size, mtime_ns)[0]


def checkpoint_signature(model_path):
    """Sizes and mtimes of every file a residency estimate depends on."""
    path = Path(model_path).expanduser().resolve()
    files = [path / "config.json", path / "model.safetensors.index.json"]
    files.extend(path.glob("*.safetensors"))
    files.extend((path / "engram").glob("*.safetensors"))
    return tuple(
        (str(f), st.st_size, st.st_mtime_ns)
        for f in sorted(files)
        for st in (f.stat(),)
    )


def deepseek_v41_residency_estimate(
    model_path,
    *,
    native_metal41: bool = False,
    preserve_mtp: bool = True,
):
    path = Path(model_path).expanduser().resolve()
    return _estimate(
        str(path),
        checkpoint_signature(path),
        bool(native_metal41),
        bool(preserve_mtp),
    )


# Canonical ECF4_BitPack Engram sizing (v41_integrated_model_exec.mm:725, ecf4_engram_pack.h:51):
# Each physical Engram FP8_E4M3 table row has `engram_head_dim == 256` elements
# (+ 8 UE8M0 scale bytes = 264 B/row raw) and packs to 221.19 B/row (22119 / 100 B/row),
# giving 158.212 GiB across 768,022,850 rows (7 x 22.60 GiB/set), or ~162.17 GiB
# with the 1.025 slab alignment/metadata margin.
_CANONICAL_ENGRAM_ROW_DIM = 256
_ECF4_CENTIBYTES_PER_CANONICAL_ROW = 22119
_ECF4_SLAB_OVERHEAD_MARGIN = 1.025


def _ecf4_engram_centibytes(wt_entry: dict) -> int:
    """Estimate packed ECF4_BitPack Engram footprint in centibytes (0.01 B) for one table.

    Validates ``wt_shape[1]`` against the canonical 256-dim FP8 row layout
    (``v41_integrated_model_exec.mm:725``, ``ecf4_engram_pack.h:51``). For any
    other row dimension ``D``, scales proportionally as ``(22119 * D) // 256``.
    Handles U32-packed FP8 tensors (4 FP8 elements per u32 word) if encountered.
    Returns 0 when shape metadata is missing/incomplete so callers fall back cleanly.
    """
    wt_shape = wt_entry.get("shape") or []
    if len(wt_shape) < 2:
        return 0
    rows = int(wt_shape[0])
    raw_dim = int(wt_shape[1])
    if rows <= 0 or raw_dim <= 0:
        return 0
    wt_dtype = str(wt_entry.get("dtype") or "")
    eff_dim = raw_dim * 4 if wt_dtype == "U32" else raw_dim
    if eff_dim == _CANONICAL_ENGRAM_ROW_DIM:
        row_cb = _ECF4_CENTIBYTES_PER_CANONICAL_ROW
    else:
        row_cb = (_ECF4_CENTIBYTES_PER_CANONICAL_ROW * eff_dim) // _CANONICAL_ENGRAM_ROW_DIM
    return rows * row_cb


@lru_cache(maxsize=128)
def _estimate(model_path, signature, native_metal41=False, preserve_mtp=True):
    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    spec = config.get("omlx_deepseek_v41")
    if spec is not None and spec.get("version") not in (1, 2):
        return EngramResidencyEstimate(False, 0, 0, 0)
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    headers = {}
    stats = {name: (size, mtime) for name, size, mtime in signature}

    def entry(filename, key):
        if filename not in headers:
            full = str(path / filename)
            headers[filename] = _header(full, *stats[full])
        return headers[filename][key]

    def tensor_bytes(filename, key):
        start, end = entry(filename, key)["data_offsets"]
        if start < 0 or end < start:
            raise ValueError("Invalid Engram tensor offsets")
        return end - start

    base, engram = 0, 0
    moe_scale_bytes = 0
    head_embed_bytes = 0
    engram_ecf4_centibytes = 0
    if spec is not None:
        tables = spec.get("engram_tables", {})
        if not tables:
            return EngramResidencyEstimate(False, 0, 0, 0)
        engram_keys = {
            table[key]
            for table in tables.values()
            for key in ("weight_key", "scale_key", "bias_key")
            if table.get(key)
        }
        for key, filename in mapping.items():
            if key in engram_keys:
                continue
            is_mtp_key = key.startswith("language_model.mtp.") or key.startswith("mtp.")
            if not preserve_mtp and is_mtp_key:
                continue
            sz = tensor_bytes(filename, key)
            base += sz
            if native_metal41 and not is_mtp_key:
                if ".experts." in key and key.endswith(".scales"):
                    moe_scale_bytes += sz
                elif key in (
                    "language_model.lm_head.weight",
                    "language_model.model.embed_tokens.weight",
                    "language_model.head.weight",
                    "language_model.embed.weight",
                    "head.weight",
                    "embed.weight",
                ):
                    head_embed_bytes += sz
        for table in tables.values():
            wt_entry = entry(table["weight_file"], table["weight_key"])
            engram_ecf4_centibytes += _ecf4_engram_centibytes(wt_entry)
            engram += tensor_bytes(table["weight_file"], table["weight_key"])
            if table.get("scale_key"):
                engram += tensor_bytes(
                    table.get("scale_file") or table["weight_file"], table["scale_key"]
                )
            if table.get("bias_key"):
                engram += tensor_bytes(
                    table.get("scale_file") or table["weight_file"], table["bias_key"]
                )
    else:
        if config.get("model_type") != "deepseek_v41":
            return EngramResidencyEstimate(False, 0, 0, 0)
        for key, filename in mapping.items():
            is_mtp_key = key.startswith("mtp.") or key.startswith("language_model.mtp.")
            if not preserve_mtp and is_mtp_key:
                continue
            size = tensor_bytes(filename, key)
            if ".engram.embed." in key:
                engram += size
                if key.endswith(".weight"):
                    engram_ecf4_centibytes += _ecf4_engram_centibytes(
                        entry(filename, key)
                    )
                continue
            weight_key = (
                key.removesuffix(".scale") + ".weight"
                if key.endswith(".scale")
                else key
            )
            # v3/v4 Pillar 4: wo_a stays native 2D [32,32] MXFP8 (no duplicate BF16 wo_a!).
            # Only head.weight and embed.weight expand to BF16 (or SplitZip-12b).
            dense = weight_key in ("head.weight", "embed.weight")
            weight = entry(mapping[weight_key], weight_key)
            if weight["dtype"].startswith("F8_E4M3"):
                if key.endswith(".scale"):
                    # Keep native 2D [ceil(N/32), ceil(K/32)] UE8M0 scale footprint (ZERO 32x bloat!).
                    size = 0 if dense else size
                elif dense:
                    size *= 2
            base += size
            if native_metal41 and not is_mtp_key:
                if ".experts." in key and (key.endswith(".scale") or key.endswith(".scales")):
                    moe_scale_bytes += size
                elif dense and not key.endswith(".scale"):
                    head_embed_bytes += size

    if native_metal41 and engram > 0:
        # Native Metal 4.1 packed residency (v3/v4, v41_integrated_model_exec.mm:725):
        #   - C4 MoE 4-bit inline scales save 50% of 8-bit backbone MoE scale bytes (~7.91 GiB)
        #   - SplitZip-12b head + embed save 25% of BF16 weight bytes (~0.61 GiB)
        #   - ECF4_BitPack Engram packs 256-dim FP8 rows to 221.19 B/row
        #     (+2.5% slab overhead margin = ~162.17 GiB across 768M rows)
        base_native = max(0, base - (moe_scale_bytes // 2) - (head_embed_bytes // 4))
        if engram_ecf4_centibytes > 0:
            engram_ecf4 = int(
                ((engram_ecf4_centibytes + 99) // 100) * _ECF4_SLAB_OVERHEAD_MARGIN
            )
        else:
            engram_ecf4 = int(engram * 0.858)
        # Include ~2% for StatePool/KV/scratch overhead (~3.5 GiB).
        return EngramResidencyEstimate(
            True,
            int((base_native + engram_ecf4) * 1.02),
            int(base_native * 1.02) + 32 * 1024 * 1024,
            engram_ecf4,
        )

    return EngramResidencyEstimate(
        engram > 0,
        int((base + engram) * 1.05),
        int(base * 1.05) + 32 * 1024 * 1024,
        engram,
    )
