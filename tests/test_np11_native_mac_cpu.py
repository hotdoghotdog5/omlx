# SPDX-License-Identifier: MIT
"""NP-11 macOS Native Extension & Real 82-Shard Checkpoint Pure-CPU Verification Suite.

Marked `pytestmark = pytest.mark.gpu` at top level because `macbook` runners do not compile
`_v41_metal41_ext*.so`; this defers macOS-only native-ext and 82-shard checkpoint checks
to the `mac-studio` runner (zero skipped tests, zero silent early returns!). macOS Gate 1 &
Phase B execute these on CPU with ZERO Metal GPU, Dual-ANE, or 40L model loading.
"""

from __future__ import annotations

import ctypes
import errno as _errno
import fcntl
import functools
import importlib.util
import json
import mmap as _mmap
import struct
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Deferred to mac-studio because macbook CI runners do not build _v41_metal41_ext*.so.
pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


@functools.lru_cache(maxsize=1)
def _load_native_ext():
    """Load the locally built `_v41_metal41_ext` nanobind extension once (pure CPU symbols)."""
    candidates = [
        *sorted((REPO_ROOT / "build").glob("_v41_metal41_ext*.so")),
        *sorted(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime").glob(
                "_v41_metal41_ext*.so"
            )
        ),
    ]
    assert candidates, "Built _v41_metal41_ext*.so must exist for NP-11 native CPU verification"
    spec = importlib.util.spec_from_file_location("_v41_metal41_ext", candidates[0])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v41_metal41_ext"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_np11_eof_safe_dma_edge_cases_and_tail_zeroing(tmp_path: Path) -> None:
    import numpy as np

    ext = _load_native_ext()

    # Case A: model-00003 RT1-D1-22 witness where read_len_roundup > tail_span, <= mapped_len
    sp = ext.np11_compute_eof_safe_dma_span(0, 6766963, 2758045503)
    assert sp["valid"] is True
    assert sp["aligned_min"] == 0
    assert sp["tail_span"] == 6766963
    assert sp["mapped_len"] == 6782976
    assert sp["bulk_len"] + sp["read_len_roundup"] > sp["tail_span"]
    assert sp["bulk_len"] + sp["read_len_roundup"] <= sp["mapped_len"]
    assert sp["bulk_end"] + sp["read_len_roundup"] <= 2758045503

    # Case B: Exact EOF in last 16 KiB (tail_span < 16K, bulk_len == 0)
    sp_eof = ext.np11_compute_eof_safe_dma_span(296, 1500, 1500)
    assert sp_eof["valid"] is True
    assert sp_eof["bulk_len"] == 0
    assert sp_eof["read_len_roundup"] == 1500
    assert sp_eof["bulk_end"] + sp_eof["read_len_roundup"] == 1500
    assert sp_eof["mapped_len"] == 16384

    # Case C: Invalid bounds (abs_end > file_size or abs_end < abs_begin) rejected fail-closed
    assert ext.np11_compute_eof_safe_dma_span(100, 200, 150)["valid"] is False
    assert ext.np11_compute_eof_safe_dma_span(200, 100, 300)["valid"] is False

    # Live file read test across: mid-file unaligned, exact EOF, <16K, and multi-4MiB bulk
    file_size = 5 * 1024 * 1024 + 13731
    rng = np.random.default_rng(11)
    blob = rng.integers(0, 256, size=file_size, dtype=np.uint8).tobytes()
    fpath = tmp_path / "shard_eof_test.bin"
    fpath.write_bytes(blob)

    # Measure dispatch delta cleanly (never rely on process-global absolute counter!)
    base_res = ext.np11_pread_eof_safe_bytes(str(fpath), 296, 1500, file_size)
    before_dispatches = int(base_res["io_pool_dispatches"])

    spans = [
        (296, 1500),                         # tiny <16K mid-file (bulk_len == 0 -> 0 wakeups)
        (296, 65536 + 777),                  # multi-page mid-file (bulk_len > 0 -> +1 dispatch)
        (file_size - 9123, file_size),       # exact EOF <16K (bulk_len == 0 -> 0 wakeups)
        (16384 * 2 + 511, file_size),        # >4 MiB bulk + exact EOF (bulk_len > 0 -> +1 dispatch)
        (0, 4 * 1024 * 1024),                # exact 4 MiB aligned (bulk_len > 0 -> +1 dispatch)
    ]
    spawns_seen: list[int] = []
    last_res = base_res
    for beg, end in spans:
        res = ext.np11_pread_eof_safe_bytes(str(fpath), beg, end, file_size)
        assert res["payload"] == blob[beg:end]
        assert res["tail_nonzero"] == 0
        spawns_seen.append(int(res["io_pool_spawns"]))
        last_res = res

    # Persistent 8T IO pool: strictly == 8 thread spawns total & exactly 3 bulk dispatches!
    assert all(s == 8 for s in spawns_seen)
    assert int(last_res["io_pool_dispatches"]) - before_dispatches == 3


def test_np11_82_shard_real_headers_eof_safe_bounds() -> None:
    """Verify compute_eof_safe_dma_span across ALL 82 real checkpoint shards (zero silent return)."""
    ext = _load_native_ext()
    assert (CHECKPOINT_DIR / "model.safetensors.index.json").is_file()

    shards = sorted(CHECKPOINT_DIR.glob("model-*-of-00082.safetensors"))
    assert len(shards) == 82
    total_tensors = 0
    total_runs = 0
    k_gap = 16 * 1024 * 1024

    for spath in shards:
        fsize = spath.stat().st_size
        with open(spath, "rb") as f:
            (hdr_len,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        entries = []
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b0, b1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            if b1 > b0:
                entries.append((data_base + b0, data_base + b1))
        total_tensors += len(entries)
        entries.sort()
        i = 0
        while i < len(entries):
            r_min, r_max = entries[i]
            j = i + 1
            while j < len(entries) and entries[j][0] - r_max <= k_gap:
                r_max = max(r_max, entries[j][1])
                j += 1
            sp = ext.np11_compute_eof_safe_dma_span(r_min, r_max, fsize)
            assert sp["valid"] is True, f"Invalid span on {spath.name}: [{r_min}, {r_max}) / {fsize}"
            assert sp["bulk_end"] + sp["read_len_roundup"] <= fsize
            assert sp["bulk_len"] + sp["read_len_roundup"] <= sp["mapped_len"]
            total_runs += 1
            i = j

    assert total_tensors == 1836
    assert total_runs >= 82


def test_np11_ecf4_neon_u64_bit_exact_vs_scalar_edge_cases() -> None:
    """Verify pack_chunk_ecf4_neon_u64 vs scalar bit-exactness and lazy persistent pool (<= 32T)."""
    import numpy as np

    ext = _load_native_ext()

    rng = np.random.default_rng(20261225)
    cases = [
        (
            "single_row_all_hi",
            1,
            119,
            120,
            np.arange(256, dtype=np.uint8),
            np.full((1, 8), 120, dtype=np.uint8),
            1,
        ),
        (
            "64_rows_all_lo_and_escapes",
            64,
            119,
            120,
            rng.integers(0, 256, size=(64, 256), dtype=np.uint8),
            rng.choice(np.array([0, 1, 9, 10, 118, 119, 120, 121, 254, 255], dtype=np.uint8), size=(64, 8)),
            8,
        ),
        (
            "edge_scale_lo_eq_scale_hi",
            128,
            120,
            120,
            rng.integers(0, 256, size=(128, 256), dtype=np.uint8),
            rng.choice(np.array([119, 120, 121], dtype=np.uint8), size=(128, 8)),
            16,
        ),
        (
            "non_mult64_2500_rows_28t",
            2500,
            119,
            120,
            rng.integers(0, 256, size=(2500, 256), dtype=np.uint8),
            rng.choice(np.array([119, 120, 120, 120, 118, 121], dtype=np.uint8), size=(2500, 8)),
            28,
        ),
        (
            "all_worst_case_8bit_exp_escapes_32t",
            512,
            119,
            120,
            np.full((512, 256), 0x00, dtype=np.uint8),
            np.full((512, 8), 115, dtype=np.uint8),
            32,
        ),
    ]

    prev_spawns = 0
    for name, nrows, slo, shi, w_arr, s_arr, nthr in cases:
        res = ext.np11_verify_ecf4_neon_vs_scalar(
            w_arr.tobytes(), s_arr.tobytes(), nrows, slo, shi, nthr
        )
        assert res["bit_diffs"] == 0, f"NEON vs scalar bit mismatch on {name}: {res}"
        assert res["decode_diffs"] == 0, f"BF16 decode mismatch on {name}: {res}"
        assert res["mt_huff_diffs"] == 0, f"Multi-thread packed table/stream mismatch on {name}: {res}"
        spawns = int(res["pack_pool_spawns"])
        assert 0 <= spawns <= 32
        if nrows >= 512:
            assert spawns >= 1, f"Expected persistent pack pool worker spawns for {name}"
        assert spawns >= prev_spawns
        prev_spawns = spawns


def test_np11_native_crc32c_and_disk_headroom_gate(tmp_path: Path) -> None:
    from omlx.patches.deepseek_v41 import m5pack_manifest as mp

    ext = _load_native_ext()
    for payload in (b"", b"123456789", b"M5PACKV3" * 4099):
        py_crc = mp.crc32c_bytes(payload)
        hw_crc = int(ext.np11_crc32c_arm64(payload, 0))
        assert py_crc == hw_crc
    assert mp.crc32c_bytes(b"123456789") == 0xE3069283

    native_gate = ext.np11_check_m5pack_disk_headroom(str(tmp_path), 10 * (1 << 40))
    assert native_gate["ok"] is False
    assert native_gate["avail_bytes"] >= 0
    native_gate_ok = ext.np11_check_m5pack_disk_headroom(str(tmp_path), 1024)
    assert native_gate_ok["ok"] is True
    assert native_gate_ok["avail_bytes"] >= 1024 + (64 * (1 << 30))

    # Re-check 4-codec exact sizes fail live 468.83 GB free gate
    live_free_vfs = SimpleNamespace(f_frsize=4096, f_bsize=4096, f_bavail=468_831_780_864 // 4096)
    for codec_name, sz in mp.M5PACK_EXACT_CODEC_SIZES_BYTES.items():
        ok, info = mp.check_m5pack_disk_gate(
            tmp_path,
            sz,
            allow_co_resident_internal=True,
            statvfs_fn=lambda _p: live_free_vfs,
            is_external_fn=lambda _p: False,
        )
        assert ok is False, f"Expected live 468.83 GB free to block {codec_name}"
        assert info["deficit_bytes"] > 50_000_000_000


def _write_test_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        chunks.append(payload)
        offset += len(payload)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


# ============================================================================
# 1. Safe self.mtp = None Across ALL 6+ Missed Sites & Fallback Guards (RT1-D1-24)
# ============================================================================




def test_np11_self_mtp_none_all_6_sites_and_fail_closed_guards() -> None:
    from omlx.cluster import inference_worker
    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.deepseek_v41 import dspark
    from omlx.patches.deepseek_v41 import mtp as ds_mtp
    from omlx.patches.mlx_lm_mtp import batch_generator, prompt_priming

    class _FakeNativeEngine:
        def __init__(self, has_mtp: bool) -> None:
            self.has_loaded_weights = True
            self._has_mtp = has_mtp

        def dspark_has_native_mtp(self) -> bool:
            return self._has_mtp

    class _FakeLangModel:
        def __init__(self, mtp_val=None, native_mtp: bool = False) -> None:
            self.mtp = mtp_val
            self._native_metal41_engine = _FakeNativeEngine(native_mtp) if native_mtp else None
            self._omlx_mtp_decode_enabled = True
            self._omlx_mtp_chain = True
            self._omlx_drafter = None
            self._config = SimpleNamespace(preserve_mtp=True, dim=5120, dspark_target_layer_ids=[0])

        def _native_m41_loaded(self):
            return self._native_metal41_engine

    m_native = SimpleNamespace(language_model=_FakeLangModel(mtp_val=None, native_mtp=True))
    m_none = SimpleNamespace(language_model=_FakeLangModel(mtp_val=None, native_mtp=False))

    # Site 1: batch_generator._model_has_mtp_module
    assert batch_generator._model_has_mtp_module(m_native) is True
    assert batch_generator._model_has_mtp_module(m_none) is False

    # Site 2: prompt_priming._host_eligible
    assert prompt_priming._host_eligible(m_native.language_model) is True
    assert prompt_priming._host_eligible(m_none.language_model) is False

    # Site 3: inference_worker._arm_cluster_mtp
    class _FakeArray:
        def __init__(self, v: int) -> None:
            self._v = v

        def item(self) -> int:
            return self._v

    class _FakeDistributed:
        @staticmethod
        def all_sum(arr, group=None, stream=None):
            return arr

    class _FakeMx:
        cpu = object()
        distributed = _FakeDistributed

        @staticmethod
        def array(v: int):
            return _FakeArray(v)

    group = SimpleNamespace(size=lambda: 1)
    assert inference_worker._arm_cluster_mtp(m_native, group, 0, _FakeMx) is not None
    assert inference_worker._arm_cluster_mtp(m_none, group, 0, _FakeMx) is None

    # Site 4: VLMModelAdapter.mtp & has_native_mtp
    adapter = VLMModelAdapter.__new__(VLMModelAdapter)
    adapter._language_model = m_native.language_model
    assert adapter.mtp is None
    assert adapter.has_native_mtp is True
    adapter._language_model = m_none.language_model
    assert adapter.has_native_mtp is False

    # Direct _native_metal41_engine fallback branches across all 4 sites
    eng_only = SimpleNamespace(has_loaded_weights=True, dspark_has_native_mtp=lambda: True)
    host_eng_only = SimpleNamespace(_native_metal41_engine=eng_only)
    assert inference_worker._host_has_native_m41_mtp(host_eng_only) is True
    assert batch_generator._has_native_m41_mtp(SimpleNamespace(language_model=None, _native_metal41_engine=eng_only)) is True
    assert prompt_priming._host_has_native_mtp(host_eng_only) is True
    vlm_none = VLMModelAdapter.__new__(VLMModelAdapter)
    vlm_none._language_model = None
    assert vlm_none.has_native_mtp is False
    vlm_eng = VLMModelAdapter.__new__(VLMModelAdapter)
    vlm_eng._language_model = host_eng_only
    assert vlm_eng.has_native_mtp is True

    # Site 5: mtp.py DSparkMixin guards
    lm_mixin = ds_mtp.DSparkMixin.__new__(ds_mtp.DSparkMixin)
    lm_mixin.mtp = None
    lm_mixin._native_metal41_engine = _FakeNativeEngine(True)
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_logits(None)
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_hidden_rows([], [], [])
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_markov(None)
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_confidence(None, None)
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_confidence_split(None)
    lm_mixin._native_metal41_engine = None
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_append_context(None, [])
    with pytest.raises(RuntimeError, match="self.mtp is None"):
        lm_mixin.dspark_logits(None)

    # Positive truthy-mtp branches for mtp.py (verify guards pass through cleanly)
    lm_mixin_ok = ds_mtp.DSparkMixin.__new__(ds_mtp.DSparkMixin)
    lm_mixin_ok._native_metal41_engine = SimpleNamespace(
        has_loaded_weights=True,
        project_lm_head=lambda x: ("proj", x),
    )
    fake_stage = SimpleNamespace(
        norm=lambda x: ("norm", x),
        markov_head=lambda ids, return_bf16=False: ("markov", ids, return_bf16),
        confidence_head=None,
    )
    lm_mixin_ok.mtp = [fake_stage]
    assert lm_mixin_ok.dspark_logits("h") == ("proj", ("norm", "h"))
    assert lm_mixin_ok.dspark_markov("ids") == ("markov", "ids", False)
    assert lm_mixin_ok.dspark_confidence("h", "e") is None
    assert lm_mixin_ok.dspark_confidence_split("h") is None

    # Site 6: dspark.py fallback guards
    fake_model = _FakeLangModel(mtp_val=None, native_mtp=True)
    with pytest.raises(RuntimeError, match="model.mtp is None"):
        dspark.forward_spec(fake_model, None, None, [])
    with pytest.raises(RuntimeError, match="model.mtp is None"):
        dspark.proposal_forward(fake_model, None, [])
    with pytest.raises(RuntimeError, match="model.mtp is None"):
        dspark.proposal_hidden(fake_model, None, [])
    dadapter = dspark.DSparkDrafterAdapter(fake_model)
    with pytest.raises(RuntimeError, match="self._model.mtp is None"):
        dadapter.append_context(object(), [])
    with pytest.raises(RuntimeError, match="self._model.mtp is None"):
        dadapter.propose(None, None, [])

    # Positive truthy-mtp branches for dspark.py (verify guards pass through cleanly)
    ok_stage = SimpleNamespace(
        main_norm=lambda x: x,
        main_proj=lambda x: x,
        attn=SimpleNamespace(append_context=lambda *_a, **_k: None),
    )
    fake_model_ok = _FakeLangModel(mtp_val=[ok_stage], native_mtp=True)
    fake_model_ok._native_metal41_engine = SimpleNamespace(has_loaded_weights=False)
    fake_model_ok.dspark_logits = lambda h: ("logits", h)
    with pytest.raises(ValueError, match="DSpark stage cache offsets differ"):
        dspark.forward_spec(fake_model_ok, None, None, [])
    with patch.object(dspark, "proposal_hidden", return_value="hid"):
        fake_model_ok._native_metal41_engine = SimpleNamespace(has_loaded_weights=True)
        assert dspark.proposal_forward(fake_model_ok, None, []) == (("logits", "hid"), "hid")
    fake_model_ok._config = SimpleNamespace(dspark_block_size=1, preserve_mtp=True, dspark_noise_token_id=0)
    fake_ids = SimpleNamespace(
        shape=(1, 1),
        dtype="int32",
        reshape=lambda *_s: SimpleNamespace(__getitem__=lambda _self, _k: "last_tok"),
    )
    with patch.object(dspark, "mx") as mock_dspark_mx:
        mock_dspark_mx.concatenate.return_value = "cat_ids"
        mock_dspark_mx.full.return_value = "noise"
        mock_dspark_mx.zeros.return_value = "zeros"
        mock_dspark_mx.expand_dims.return_value = "emb"
        fake_model_ok.embed = lambda _ids: "emb"
        # Post-guard execution reaches forward_spec cleanly instead of raising RuntimeError/AttributeError
        with patch.object(dspark, "forward_spec", return_value="post_guard_hidden") as mock_fs:
            assert dspark.proposal_hidden(fake_model_ok, fake_ids, []) == "post_guard_hidden"
            mock_fs.assert_called_once()
    dadapter_ok = dspark.DSparkDrafterAdapter(fake_model_ok)
    dadapter_ok._model._config = SimpleNamespace(dspark_block_size=1, preserve_mtp=True)
    fake_cache = SimpleNamespace(append_context=lambda *_a, **_k: None, offset=0)
    dadapter_ok.append_context(object(), [fake_cache])
    with (
        patch.object(
            dspark, "proposal_forward", return_value=("fake_logits", "fake_hidden")
        ) as mock_pf,
        patch.object(dspark, "mx") as mock_mx_prop,
    ):
        mock_mx_prop.argmax.return_value = SimpleNamespace(
            astype=lambda _dt: "draft_tokens",
            reshape=lambda *_s: SimpleNamespace(tolist=lambda: [[1]]),
        )
        mock_mx_prop.int32 = "int32"
        proposal = dadapter_ok.propose(fake_ids, None, [fake_cache])
        mock_pf.assert_called_once()
        assert proposal is not None

    loading_src = (REPO_ROOT / "omlx/patches/deepseek_v41/loading.py").read_text(encoding="utf-8")
    assert "config.preserve_mtp = False" in loading_src
    assert "if want_mtp and not m41_engine.dspark_has_native_mtp():" in loading_src
    assert "model.language_model.mtp = None" in loading_src


# ============================================================================
# 2. Cache Header-Only Alignment & F_NOCACHE >= 2 MiB Gate (RT1-D1-27)
# ============================================================================


def test_np11_cache_header_only_alignment_and_nocache_2mib_gate(tmp_path: Path) -> None:
    import numpy as np

    from omlx.cache import paged_ssd_cache as psc

    small_st = tmp_path / "small_chunk.safetensors"
    bf16_u16 = np.array([[0x3F80, 0x4000], [0xBF80, 0x0000]], dtype=np.uint16)
    fp8_u8 = np.array([0x38, 0x40, 0xB8, 0x00], dtype=np.uint8)
    e8m0_u8 = np.array([119, 120, 121, 127], dtype=np.uint8)
    _write_test_safetensors(
        small_st,
        {
            "k_bf16": ("BF16", [2, 2], bf16_u16.tobytes()),
            "k_fp8": ("F8_E4M3", [4], fp8_u8.tobytes()),
            "k_sc": ("F8_E8M0", [4], e8m0_u8.tobytes()),
        },
        metadata={"block_hash": "deadbeef", "omlx_cache_format_version": "3", "image_hash": "img1"},
    )

    with patch.object(psc, "mx", SimpleNamespace(load=lambda *a, **k: (_ for _ in ()).throw(AssertionError("mx.load must not be called")))):
        meta = psc._read_safetensors_metadata_only(small_st)
        assert meta["block_hash"] == "deadbeef"
        assert meta["image_hash"] == "img1"

    assert psc._should_use_nocache_for_file(psc.CACHE_NOCACHE_MIN_BYTES - 1) is False
    assert psc._should_use_nocache_for_file(psc.CACHE_NOCACHE_MIN_BYTES) is True

    class _FakeArr:
        def __init__(self, arr: np.ndarray, dtype_name: str | None = None) -> None:
            self.arr = arr
            self.dtype_name = dtype_name or str(arr.dtype)

        def view(self, target_dtype):
            return _FakeArr(self.arr, dtype_name=str(target_dtype))

        def reshape(self, shape):
            return _FakeArr(self.arr.reshape(shape), dtype_name=self.dtype_name)

    fake_mx = SimpleNamespace(
        bfloat16="mx.bfloat16",
        array=lambda a: _FakeArr(np.array(a, copy=True)),
        load=lambda *a, **k: (_ for _ in ()).throw(AssertionError("mx.load fallback should not trigger")),
    )

    fcntl_calls: list[tuple[int, int]] = []
    real_fcntl = fcntl.fcntl

    def _spy_fcntl(fd, op, arg=0):
        fcntl_calls.append((op, arg))
        return real_fcntl(fd, op, arg)

    with patch.object(psc, "mx", fake_mx), patch.object(psc.fcntl, "fcntl", side_effect=_spy_fcntl):
        res_small = psc._load_safetensors_with_nocache_gate(small_st, return_metadata=True)
        assert isinstance(res_small, tuple)
        arrs_small, meta_small = res_small
        assert meta_small["block_hash"] == "deadbeef"
        assert isinstance(arrs_small["k_bf16"], _FakeArr)
        assert arrs_small["k_bf16"].dtype_name == "mx.bfloat16"
        assert np.array_equal(arrs_small["k_bf16"].arr, bf16_u16)
        assert isinstance(arrs_small["k_fp8"], _FakeArr)
        assert np.array_equal(arrs_small["k_fp8"].arr, fp8_u8)
        assert isinstance(arrs_small["k_sc"], _FakeArr)
        assert np.array_equal(arrs_small["k_sc"].arr, e8m0_u8)
        assert fcntl_calls == []

        # Large >= 2 MiB file with odd unaligned tail triggers 16 KiB bulk + exact tail & F_NOCACHE=1
        large_st = tmp_path / "large_chunk.safetensors"
        big_payload = np.arange(2 * 1024 * 1024 + 777, dtype=np.uint8).tobytes()
        _write_test_safetensors(large_st, {"big_fp8": ("F8_E4M3", [len(big_payload)], big_payload)})
        arrs_big = psc._load_safetensors_with_nocache_gate(large_st, return_metadata=False)
        assert isinstance(arrs_big, dict)
        assert isinstance(arrs_big["big_fp8"], _FakeArr)
        assert arrs_big["big_fp8"].arr.shape == (len(big_payload),)
        assert arrs_big["big_fp8"].arr.tobytes() == big_payload
        f_nocache = getattr(fcntl, "F_NOCACHE", None)
        f_rdahead = getattr(fcntl, "F_RDAHEAD", None)
        if f_nocache is not None:
            assert (f_nocache, 1) in fcntl_calls
        if f_rdahead is not None:
            assert (f_rdahead, 0) in fcntl_calls

    # Header-only & loader validation error paths (incl. hdr_len > file_size - 8 & byte-size check)
    bad_tiny = tmp_path / "tiny.safetensors"
    bad_tiny.write_bytes(b"123")
    with pytest.raises(ValueError, match="Truncated"):
        psc._read_safetensors_header_only(bad_tiny)
    with pytest.raises(ValueError, match="Truncated"):
        psc._load_safetensors_with_nocache_gate(bad_tiny)

    bad_hdr_huge = tmp_path / "hdr_huge.safetensors"
    bad_hdr_huge.write_bytes(struct.pack("<Q", 4096) + b"{}")
    with pytest.raises(ValueError, match="Invalid"):
        psc._read_safetensors_header_only(bad_hdr_huge)
    with pytest.raises(ValueError, match="Invalid"):
        psc._load_safetensors_with_nocache_gate(bad_hdr_huge)

    bad_list_json = tmp_path / "list.safetensors"
    bad_list_json.write_bytes(struct.pack("<Q", 2) + b"[]")
    with pytest.raises(ValueError, match="JSON object"):
        psc._read_safetensors_header_only(bad_list_json)
    with pytest.raises(ValueError, match="JSON object"):
        psc._load_safetensors_with_nocache_gate(bad_list_json)

    no_meta = tmp_path / "nometa.safetensors"
    _write_test_safetensors(no_meta, {"a": ("F16", [1], b"\x00\x3c")})
    assert psc._read_safetensors_metadata_only(no_meta) == {}

    bad_entry = tmp_path / "bad_entry.safetensors"
    hdr_e = json.dumps({"x": "not_a_dict"}).encode("utf-8")
    bad_entry.write_bytes(struct.pack("<Q", len(hdr_e)) + hdr_e)
    with pytest.raises(ValueError, match="Malformed"):
        psc._load_safetensors_with_nocache_gate(bad_entry)

    bad_shape = tmp_path / "bad_shape.safetensors"
    hdr_sh = json.dumps({"x": {"dtype": "F16", "shape": [True], "data_offsets": [0, 2]}}).encode("utf-8")
    bad_shape.write_bytes(struct.pack("<Q", len(hdr_sh)) + hdr_sh + b"\x00\x00")
    with pytest.raises(ValueError, match="Malformed shape"):
        psc._load_safetensors_with_nocache_gate(bad_shape)

    bad_size = tmp_path / "bad_size.safetensors"
    hdr_sz = json.dumps({"x": {"dtype": "F16", "shape": [4], "data_offsets": [0, 2]}}).encode("utf-8")
    bad_size.write_bytes(struct.pack("<Q", len(hdr_sz)) + hdr_sz + b"\x00\x00")
    with pytest.raises(ValueError, match="Byte size mismatch"):
        psc._load_safetensors_with_nocache_gate(bad_size)

    bad_oob = tmp_path / "bad_oob.safetensors"
    hdr_o = json.dumps({"x": {"dtype": "F16", "shape": [2], "data_offsets": [0, 100]}}).encode("utf-8")
    bad_oob.write_bytes(struct.pack("<Q", len(hdr_o)) + hdr_o)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        psc._load_safetensors_with_nocache_gate(bad_oob)

    # Exotic dtype fallback closes mv/mm cleanly BEFORE invoking mx.load!
    exotic = tmp_path / "exotic.safetensors"
    _write_test_safetensors(exotic, {"d": ("F64", [1], b"\x00" * 8)})
    sentinel = {"d": "fallback"}
    with patch.object(psc, "mx", SimpleNamespace(load=lambda *a, **k: sentinel)):
        assert psc._load_safetensors_with_nocache_gate(exotic) is sentinel

    # _pread_into_aligned_mmap: non-16 KiB short pread in bulk region fails closed, plus EINTR/EOF/EIO
    mm = _mmap.mmap(-1, 32768, access=_mmap.ACCESS_WRITE)
    try:
        seq: list[int] = [-1, 16384, 512]
        calls = {"i": 0}

        class _PreadStub:
            argtypes = None
            restype = None

            def __call__(self, _fd, _buf, _req, _off):
                idx = calls["i"]
                calls["i"] += 1
                return seq[idx]

        fake_cdll = SimpleNamespace(pread=_PreadStub())
        with (
            patch.object(ctypes, "CDLL", return_value=fake_cdll),
            patch.object(ctypes, "get_errno", return_value=_errno.EINTR),
            pytest.raises(OSError, match="Unaligned short pread"),
        ):
            psc._pread_into_aligned_mmap(0, mm, 32768, tmp_path / "x")
        calls["i"] = 0
        seq[:] = [16384, 0]
        with (
            patch.object(ctypes, "CDLL", return_value=fake_cdll),
            pytest.raises(ValueError, match="Unexpected EOF"),
        ):
            psc._pread_into_aligned_mmap(0, mm, 32768, tmp_path / "x")
        calls["i"] = 0
        seq[:] = [-1]
        with (
            patch.object(ctypes, "CDLL", return_value=fake_cdll),
            patch.object(ctypes, "get_errno", return_value=_errno.EIO),
            pytest.raises(OSError),
        ):
            psc._pread_into_aligned_mmap(0, mm, 32768, tmp_path / "x")
    finally:
        mm.close()

    vfc_src = (REPO_ROOT / "omlx/cache/vision_feature_cache.py").read_text(encoding="utf-8")
    assert "_read_safetensors_metadata_only(" in vfc_src
    assert "_load_safetensors_with_nocache_gate(" in vfc_src

    # Verify BoundarySnapshotSSDStore.load & load_file route through _load_safetensors_with_nocache_gate
    from omlx.cache import boundary_snapshot_store as bss
    from omlx.cache import vision_feature_cache as vfc

    snap_root = tmp_path / "snap_parent" / "snaps"
    snap_root.mkdir(parents=True)
    snap_file = snap_root / "req1_8.safetensors"
    _write_test_safetensors(snap_file, {"t": ("F16", [1], b"\x00\x3c")}, metadata={"k": "v"})
    bstore = bss.BoundarySnapshotSSDStore.__new__(bss.BoundarySnapshotSSDStore)
    bstore._snapshot_root = snap_root
    bstore._pending_lock = threading.Lock()
    bstore._pending_writes = {}
    with (
        patch.object(bss, "HAS_MLX", True),
        patch.object(bstore, "_file_path", return_value=snap_file),
        patch.object(bstore, "_is_safe_snapshot_path", return_value=True),
        patch.object(
            bstore,
            "_reconstruct_from_safetensors",
            side_effect=lambda arrs, meta: [{"arrs": arrs, "meta": meta}],
        ),
        patch.object(
            bss,
            "_load_safetensors_with_nocache_gate",
            return_value=({"t": "val"}, {"k": "v"}),
        ) as mock_bss_load,
        patch.object(bss, "mx", SimpleNamespace(eval=lambda *_a: None)),
    ):
        assert bstore.load("req1", 8) is not None
        assert bstore.load_file(snap_file) is not None
        assert mock_bss_load.call_count == 2

    # Verify VisionFeatureSSDCache._load_from_ssd & _scan_existing_files route cleanly
    vdir = tmp_path / "vcache"
    sub = vdir / "a"
    sub.mkdir(parents=True)
    vfile = sub / "abc.safetensors"
    _write_test_safetensors(
        vfile,
        {"feature": ("F16", [1], b"\x00\x3c")},
        metadata={"image_hash": "ih1", "model_name": "m1", "num_tensors": "1"},
    )
    vc = vfc.VisionFeatureSSDCache.__new__(vfc.VisionFeatureSSDCache)
    vc._cache_dir = vdir
    vc._ssd_lock = threading.RLock()
    vc._ssd_index = OrderedDict()
    vc._ssd_total_size = 0
    vc._stats = {"errors": 0}
    with (
        patch.object(vc, "_features_finite", return_value=True),
        patch.object(
            vfc,
            "_read_safetensors_metadata_only",
            return_value={"image_hash": "ih1", "model_name": "m1", "num_tensors": "1"},
        ) as mock_vfc_meta,
    ):
        vc._scan_existing_files()
        assert mock_vfc_meta.call_count == 1
    assert len(vc._ssd_index) == 1
    only_key = next(iter(vc._ssd_index))
    with (
        patch.object(vc, "_features_finite", return_value=True),
        patch.object(
            vfc,
            "_load_safetensors_with_nocache_gate",
            return_value={"feature": "feat_arr"},
        ) as mock_vfc_load,
    ):
        assert vc._load_from_ssd(only_key) == "feat_arr"
        assert mock_vfc_load.call_count == 1




def test_np11_ctypes_sysctlbyname_all_3_callers_and_loading_dfly2(tmp_path: Path) -> None:
    from omlx import process_memory_enforcer as pme
    from omlx.patches.deepseek_v41 import dfly2, loading

    # 1. Verify zero subprocess.run calls inside get_iogpu_wired_limit_bytes()
    with patch("subprocess.run", side_effect=AssertionError("subprocess.run forbidden for sysctl")):
        val = pme.get_iogpu_wired_limit_bytes()
        assert isinstance(val, int) and val >= 0
        if sys.platform == "darwin":
            assert pme._sysctlbyname_int("hw.pagesize") in (4096, 16384)
            assert pme._sysctlbyname_int("omlx.nonexistent.sysctl.key") is None

    # Verify ALL 3 callers (process_memory_enforcer, admin/routes, admin/model_recommender)
    pme_src = (REPO_ROOT / "omlx/process_memory_enforcer.py").read_text(encoding="utf-8")
    routes_src = (REPO_ROOT / "omlx/admin/routes.py").read_text(encoding="utf-8")
    rec_src = (REPO_ROOT / "omlx/admin/model_recommender.py").read_text(encoding="utf-8")
    assert "/usr/sbin/sysctl" not in pme_src
    assert "libc.sysctlbyname" in pme_src
    assert "/usr/sbin/sysctl" not in routes_src
    assert "get_effective_metal_cap_bytes" in routes_src
    assert "/usr/sbin/sysctl" not in rec_src
    assert "get_iogpu_wired_limit_bytes" in rec_src

    # _sysctlbyname_int edge branches
    with patch.object(pme.sys, "platform", "linux"):
        assert pme._sysctlbyname_int("hw.pagesize") is None
    with patch.object(pme.ctypes, "CDLL", side_effect=OSError("no libc")):
        assert pme._sysctlbyname_int("hw.pagesize") is None

    def _fake_sysctl_4b(_name, buf, sz_ptr, _newp, _newlen):
        ctypes.memmove(buf, struct.pack("<i", 16384), 4)
        sz_ptr._obj.value = 4
        return 0

    class _SysctlStub:
        argtypes = None
        restype = None

        def __call__(self, *args):
            return _fake_sysctl_4b(*args)

    class _Lib4B:
        sysctlbyname = _SysctlStub()

    with (
        patch.object(pme.sys, "platform", "darwin"),
        patch.object(pme.ctypes, "CDLL", return_value=_Lib4B()),
    ):
        assert pme._sysctlbyname_int("hw.pagesize") == 16384

    # 2. dfly2.DFly2Model.from_pretrained routes through _load_safetensors_with_nocache_gate
    df_dir = tmp_path / "dfly2_dir"
    df_dir.mkdir()
    (df_dir / "config.json").write_text("{}", encoding="utf-8")
    _write_test_safetensors(df_dir / "model.safetensors", {"w": ("F16", [2], b"\x00\x3c\x00\x40")})

    class _FakeDFly2:
        loaded_items = None

        def __init__(self, _tcfg, _dcfg, _qm):
            pass

        def load_weights(self, items, strict=True):
            assert strict is True
            self.loaded_items = items

        def parameters(self):
            return []

    with (
        patch.object(dfly2.DFly2Config, "from_json", return_value=SimpleNamespace()),
        patch.object(dfly2.mx, "eval"),
        patch(
            "omlx.cache.paged_ssd_cache._load_safetensors_with_nocache_gate",
            return_value={"w": "arr"},
        ),
    ):
        out_df = dfly2.DFly2Model.__dict__["from_pretrained"].__func__(
            _FakeDFly2, str(df_dir), SimpleNamespace()
        )
        assert out_df.loaded_items == [("w", "arr")]

    # 3. loading.load(native_metal41_only=True): preserve_mtp=False + fail-closed if no native MTP
    class _FakeCfg:
        dim = 5120
        n_heads = 64
        head_dim = 512
        n_layers = 40
        n_mtp_layers = 3
        vision_enabled = False
        vision_n_layers = 0
        preserve_mtp = True
        lossless_ced_prefill = False
        ced_tail_mode = "auto"
        ced_prefill = False
        a8_prefill = False
        engram_layer_ids = ()
        dtype = "bfloat16"

    seen_preserve: list[bool] = []

    class _FakeModel:
        def __init__(self, cfg):
            seen_preserve.append(cfg.preserve_mtp)
            self.config = cfg
            self.language_model = SimpleNamespace(
                layers=[],
                norm=None,
                head=None,
                mtp="should_be_cleared",
                configure_mtp=lambda *_a: None,
            )

        def eval(self):
            return self

    def _make_fake_m41_engine(has_mtp_flag: bool, closed_ref: dict[str, bool]):
        class _FakeM41Engine:
            def __init__(self, **_kw):
                pass

            def load_checkpoint_option_a(self, *_a, **_kw):
                return {
                    "layers_loaded": 40,
                    "c4_layers": 4,
                    "b2_layers": 36,
                    "mtp_tensors_skipped": 0,
                    "arena_active_sets": 24,
                    "total_resident_bytes": 1 << 30,
                    "elapsed_ms": 1.0,
                }

            def dspark_has_native_mtp(self):
                return has_mtp_flag

            def attach_to_model(self, _m):
                pass

            def get_native_drafter(self):
                return object()

            def close(self):
                closed_ref["closed"] = True

        return _FakeM41Engine

    ckpt_tmp = tmp_path / "ckpt_mock"
    ckpt_tmp.mkdir(exist_ok=True)
    (ckpt_tmp / "config.json").write_text(
        '{"model_type": "deepseek_v41", "omlx_deepseek_v41": {"version": 2}}\n',
        encoding="utf-8",
    )
    (ckpt_tmp / "model.safetensors.index.json").write_text('{"weight_map": {}}\n', encoding="utf-8")

    for native_has_mtp in (False, True):
        seen_preserve.clear()
        closed_flag = {"closed": False}
        fake_m41_mod = SimpleNamespace(
            DeepSeekV41Metal41Engine=_make_fake_m41_engine(native_has_mtp, closed_flag),
            find_extension_binary=lambda: Path("/fake.so"),
        )
        with (
            patch.dict(sys.modules, {"omlx.patches.deepseek_v41.metal41_engine": fake_m41_mod}),
            patch.object(loading, "mx", SimpleNamespace(default_device=lambda: "gpu", cpu="cpu")),
            patch.object(loading, "Model", _FakeModel),
            patch.object(loading.PreTrainedTokenizerFast, "from_pretrained", return_value=SimpleNamespace()),
            patch.object(loading.ModelConfig, "from_dict", return_value=_FakeCfg()),
            patch.object(loading, "get_mtp_depth", return_value=5),
            patch.object(loading, "Processor", lambda *_a, **_k: object()),
        ):
            if not native_has_mtp:
                with pytest.raises(RuntimeError, match="dspark_has_native_mtp"):
                    loading.load(ckpt_tmp, native_metal41_only=True, preserve_mtp=True)
                assert closed_flag["closed"] is True
            else:
                mdl, _proc = loading.load(ckpt_tmp, native_metal41_only=True, preserve_mtp=True)
                assert mdl.language_model.mtp is None
                assert mdl._metal41_load_result["mtp_mlx_skipped_native_only"] is True
            assert seen_preserve == [False]
