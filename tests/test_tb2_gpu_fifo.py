# SPDX-License-Identifier: MIT
"""Phase B Live-Silicon GPU Verification Harness for Track B Pillar TB-2.

Executed strictly inside the global FIFO hardware mutex via
`/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh` after pre-test audit PASS.
ZERO GPU execution during Phase A!

Checks:
  1. `formal/silicon/check_applegpu_nt.py --anticheat --fail-on-spill`:
     verifies 0 B AGX3 stack spill across all 9 shaders AND exact <= 16,384 B TGMem
     on `p5_turbo2_postcand_soa128` (restores `APPLEGPU_NT_REPORT.md` to keep tree clean).
  2. Real Metal 4.1 ObjC++ GPU harness (`tests/tb2_gpu_harness.mm`) compiled with
     Cryptex `metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror` and
     `clang++ -std=c++20 -O2 -Wall -Wextra -Werror`, dispatching ALL 9 TB-2 kernels
     on real DeepSeek-V4.1-Flash-1214 Layer 2 BF16 checkpoint tensors under BOTH
     `MTL_SHADER_VALIDATION=0` and `MTL_SHADER_VALIDATION=1`!
  3. Verifies GPU-vs-CPU parity (TQ3 & TQ2-unbiased), B1/B2 decode & verify attention,
     `force_yarn_rope` (`has_pooled==false && ratio==0`), `vis_per_req_ptr` strict `< vis`
     causal masking (`0x007F` OOB), `P_IDX_RECALL_LYAP` (`ok_lyap is True` + low-recall
     fallback trigger), randomized interleaved cold-SLC (`128 MiB >= 96 MiB` GPU flush)
     A/B timing, and `vm_stat` watchdog bounds.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
SDK_PATH = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"
VM_STAT_BIN = "/usr/bin/vm_stat"
VM_PAGE_BYTES = 16384


def _read_vm_stat() -> dict[str, int]:
    out = subprocess.check_output([VM_STAT_BIN], text=True)
    vals: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", line.strip())
        if m:
            vals[m.group(1).strip()] = int(m.group(2))
    page_size = VM_PAGE_BYTES
    m_ps = re.search(r"page size of (\d+) bytes", out)
    if m_ps:
        page_size = int(m_ps.group(1))
    vals["_page_size"] = page_size
    return vals


def _assert_vm_safe(vm0: dict[str, int], vm1: dict[str, int]) -> None:
    ps = vm1["_page_size"]
    pageouts_d = vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0)
    swapouts_d = vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0)
    comp0_gib = (vm0.get("Pages occupied by compressor", 0) * ps) / float(1 << 30)
    comp1_gib = (vm1.get("Pages occupied by compressor", 0) * ps) / float(1 << 30)
    assert pageouts_d == 0, f"VM watchdog violation: pageouts_delta={pageouts_d}"
    assert swapouts_d == 0, f"VM watchdog violation: swapouts_delta={swapouts_d}"
    assert (comp1_gib - comp0_gib) <= 2.0, f"Compressor delta spike: {comp1_gib - comp0_gib:.3f} GiB"
    assert comp1_gib <= 16.0, f"Compressor abs spike: {comp1_gib:.3f} GiB"


def _find_cryptex_metal() -> Path:
    mnt = Path("/private/var/run/com.apple.security.cryptexd/mnt")
    matches = sorted(mnt.glob("*/Metal.xctoolchain/usr/bin/metal"))
    assert matches, f"Cryptex Metal 4.1 compiler not found under {mnt}"
    return matches[-1]


def _read_real_safetensors_bf16_or_f32(
    shard_path: Path, tensor_key: str, expected_dtype: str, max_elems: int, elem_offset: int = 0
) -> np.ndarray:
    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        info = header[tensor_key]
        dtype = info["dtype"]
        assert dtype == expected_dtype, f"Expected real {expected_dtype} for {tensor_key}, got {dtype}"
        start, end = info["data_offsets"]
        elem_bytes = 2 if dtype == "BF16" else 4
        byte_off = elem_offset * elem_bytes
        nbytes = min((end - start) - byte_off, max_elems * elem_bytes)
        f.seek(8 + hdr_len + start + byte_off)
        raw = f.read(nbytes)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).copy()
    return np.frombuffer(raw, dtype=np.float32).copy()


def _write_real_layer2_fixture(dst_bin: Path) -> dict[str, np.ndarray]:
    assert MODEL_DIR.exists(), f"Real checkpoint missing at {MODEL_DIR}"
    wm = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def load_key(key: str, dtype: str, n: int, elem_offset: int = 0) -> np.ndarray:
        assert key in wm, f"Missing checkpoint tensor {key}"
        arr = _read_real_safetensors_bf16_or_f32(MODEL_DIR / wm[key], key, dtype, n, elem_offset=elem_offset)
        assert arr.size == n and np.all(np.isfinite(arr)), f"Invalid real slice {key}: size={arr.size}"
        return arr

    # Strictly real Layer 2 BF16/F32 tensors (ZERO uint8/64 fallback, ZERO synthetic weights!)
    kv_rows = load_key("language_model.layers.2.attn.compressor.wkv.weight", "BF16", 128 * 512)
    comp_nw = load_key("language_model.layers.2.attn.compressor.norm.weight", "BF16", 512)
    idx_k = load_key("language_model.layers.2.attn.indexer.wk.weight", "BF16", 128 * 128)
    idx_knw = load_key("language_model.layers.2.attn.indexer.k_norm.weight", "BF16", 128)
    q_rows = load_key("language_model.layers.2.attn.wo_a.weight", "BF16", 64 * 512)
    attn_sink = load_key("language_model.layers.2.attn.attn_sink", "F32", 64)
    # Distinct non-overlapping tensor slice for idx_q (wo_a rows past q_rows, NOT self-dot-product of idx_k!)
    idx_q = load_key("language_model.layers.2.attn.wo_a.weight", "BF16", 32 * 128, elem_offset=64 * 512)
    idx_w_full = load_key("language_model.layers.2.attn.indexer.weights_proj.weight", "BF16", 32 * 5120)
    idx_w = idx_w_full.reshape(32, 5120)[:, 0].astype(np.float32)

    with dst_bin.open("wb") as f:
        f.write(struct.pack("<IIII", 0x54423252, 128, 128, 64))
        for arr in (kv_rows, comp_nw, idx_k, idx_knw, q_rows, attn_sink, idx_q, idx_w):
            f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return {
        "idx_k": idx_k.reshape(128, 128),
        "idx_knw": idx_knw.reshape(128),
        "idx_q": idx_q.reshape(32, 128),
        "idx_w": idx_w.reshape(32),
        "kv_rows": kv_rows.reshape(128, 512),
    }


def _build_tb2_gpu_harness(tmp_dir: Path) -> Path:
    metal = _find_cryptex_metal()
    metallib_bin = metal.parent / "metallib"
    inc_dir = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include"
    shader_dir = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders"
    for name in (
        "p1_barriers_common",
        "p2_decode_attn_bk64",
        "p5_indexer_w0p1v2",
        "p6_csa2_w0p2v3",
    ):
        air = tmp_dir / f"{name}.air"
        lib = tmp_dir / f"{name}.metallib"
        subprocess.run(
            [
                str(metal),
                "-isysroot", SDK_PATH,
                "-std=metal4.1",
                "-fmetal-math-mode=safe",
                "-mmacos-version-min=27.0",
                "-Wall", "-Wextra", "-Werror",
                "-I", str(inc_dir),
                "-c", str(shader_dir / f"{name}.metal"),
                "-o", str(air),
            ],
            check=True,
        )
        subprocess.run([str(metallib_bin), str(air), "-o", str(lib)], check=True)

    harness_bin = tmp_dir / "tb2_gpu_harness"
    subprocess.run(
        [
            "/usr/bin/clang++",
            "-isysroot", SDK_PATH,
            "-std=c++20", "-O2",
            "-Wall", "-Wextra", "-Werror",
            "-fobjc-arc", "-ObjC++",
            "-mmacos-version-min=27.0",
            "-framework", "Foundation",
            "-framework", "Metal",
            "-I", str(inc_dir),
            str(REPO_ROOT / "tests" / "tb2_gpu_harness.mm"),
            "-o", str(harness_bin),
        ],
        check=True,
    )
    return harness_bin


def test_tb2_agx3_zero_spill_and_postcand_tgmem_16k() -> None:
    report_path = REPO_ROOT / "formal" / "silicon" / "APPLEGPU_NT_REPORT.md"
    orig_bytes = report_path.read_bytes() if report_path.exists() else None
    vm0 = _read_vm_stat()
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"), "--anticheat", "--fail-on-spill"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        vm1 = _read_vm_stat()
        _assert_vm_safe(vm0, vm1)
        assert res.returncode == 0, f"check_applegpu_nt failed:\n{res.stdout}\n{res.stderr}"
        assert report_path.exists(), f"Missing AGX3 report: {report_path}"
        text = report_path.read_text(encoding="utf-8")
        m = re.search(r"`p5_turbo2_postcand_soa128`[^|]*\|[^|]*\|[^|]*\|\s*(\d+)\s*\|\s*(\d+)", text)
        assert m is not None, "p5_turbo2_postcand_soa128 missing from AGX3 report"
        stack_b = int(m.group(1))
        tgmem_b = int(m.group(2))
        assert stack_b == 0, f"p5_turbo2_postcand_soa128 spilled {stack_b} B"
        assert tgmem_b <= 16384, f"p5_turbo2_postcand_soa128 TGMem {tgmem_b} B > 16,384 B"
    finally:
        if orig_bytes is not None:
            report_path.write_bytes(orig_bytes)


def test_tb2_all_9_kernels_real_weights_and_val0_val1() -> None:
    ext = importlib.import_module("omlx.native.deepseek_v41_metal41.runtime._v41_metal41_ext")
    from omlx.patches.deepseek_v41.turbo_kv_codec import check_idx_turbo2_lyapunov_gate

    with tempfile.TemporaryDirectory(prefix="tb2_gpu_fifo_") as td:
        tmp = Path(td)
        fixture_bin = tmp / "real_l2.bin"
        real = _write_real_layer2_fixture(fixture_bin)
        harness_bin = _build_tb2_gpu_harness(tmp)

        # Run ALL 9 TB-2 Metal 4.1 kernels under BOTH MTL_SHADER_VALIDATION=0 and =1
        gpu_idx_scores: np.ndarray | None = None
        for val_mode in ("0", "1"):
            vm0 = _read_vm_stat()
            out_json = tmp / f"tb2_val{val_mode}.json"
            env = dict(os.environ)
            env["MTL_SHADER_VALIDATION"] = val_mode
            proc = subprocess.run(
                [
                    str(harness_bin),
                    "--metallib-dir", str(tmp),
                    "--real-bf16-bin", str(fixture_bin),
                    "--out-json", str(out_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            vm1 = _read_vm_stat()
            _assert_vm_safe(vm0, vm1)
            assert proc.returncode == 0, f"tb2_gpu_harness VAL={val_mode} failed:\n{proc.stdout}\n{proc.stderr}"
            data = json.loads(out_json.read_text(encoding="utf-8"))
            assert data["ok"] is True, data
            assert data["kernels_dispatched"] == 9
            assert data["max_kv_pack_norm_err_tq3"] <= 1e-2
            assert data["max_kv_pack_norm_err_tq2"] <= 1e-2
            assert data["max_kv_byte_mismatch_frac_tq3"] <= 0.02
            assert data["max_kv_byte_mismatch_frac_tq2"] <= 0.02
            assert data["max_unpack_err_tq3"] <= 1e-4
            assert data["max_unpack_err_tq2"] <= 1e-4
            assert data["max_unpack_vs_cpupack_tq3"] <= 0.05
            assert data["max_unpack_vs_cpupack_tq2"] <= 0.05
            assert data["max_idx_pack_norm_err"] <= 1e-2
            assert data["idx_byte_mismatch_frac"] <= 0.02
            assert data["max_dec_b1_abs"] > 0.0 and data["max_dec_b2_abs"] > 0.0
            assert data["max_dec_b1_err_tq3"] <= 2e-2 and data["max_dec_b2_err_tq3"] <= 2e-2
            assert data["max_dec_b1_err_tq2"] <= 2e-2 and data["max_dec_b2_err_tq2"] <= 2e-2
            assert data["max_ver_abs"] > 0.0
            assert data["max_ver_b1_err"] <= 2e-2 and data["max_ver_b2_err"] <= 2e-2
            assert data["force_yarn_diff"] > 0.0, "force_yarn_rope did not switch inv_freq_comp vs inv_freq_10k"
            assert data["max_iscore_err"] <= 2e-2 and data["max_ipost_err"] <= 2e-2
            assert data["iscore_nonzero"] > 0
            assert data["hist_sum"] == data["vis_b"]
            assert data["latest_bmax_hex"] == "0xFF80"
            assert data["postcand_oob_violations"] == 0
            assert data["postcand_valid_finite"] == data["vis_b"]
            assert data["slc_flush_mib"] >= 96
            assert data["b1_mean_gpu_ms"] > 0.0 and data["b2_mean_gpu_ms"] > 0.0
            if val_mode == "0":
                gpu_idx_scores = np.asarray(data["gpu_idx_scores"], dtype=np.float32)

        # Real IntegratedForwardEngine init parity (Track A OFF default vs TB-2 opt-in + fail-closed export)
        vm0 = _read_vm_stat()
        rt = ext.Metal41Runtime(str(REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"))
        eng_off = ext.IntegratedForwardEngine(rt, str(REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"))
        assert dict(eng_off.initialize(1024)).get("ok") is True
        assert dict(eng_off.topology_info())["opt_in_kv_codec"] == 0
        eng_off.close()

        eng_tb2 = ext.IntegratedForwardEngine(rt, str(REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"))
        assert dict(eng_tb2.initialize(1024, 1, 1, 0)).get("ok") is True
        exp = dict(eng_tb2.export_slot_state(0))
        assert exp.get("ok", False) is False and "TB-2 SoA-128" in str(exp.get("error", ""))
        eng_tb2.close()
        _assert_vm_safe(vm0, _read_vm_stat())

        # Strict P_IDX_RECALL_LYAP gate comparing ACTUAL GPU p5_turbo2_score_soa128 outputs
        # against exact unquantized RMSNorm+RoPE reference using DISTINCT real Layer 2 idx_q vs idx_k!
        assert gpu_idx_scores is not None and gpu_idx_scores.size == 75
        vis_b = int(gpu_idx_scores.size)
        keys_idx = real["idx_k"][:vis_b].astype(np.float64)
        k_nw = real["idx_knw"].astype(np.float64)
        q_idx = real["idx_q"].astype(np.float64)
        w_idx = real["idx_w"].astype(np.float64)
        inv = 1.0 / np.sqrt(np.mean(keys_idx * keys_idx, axis=1, keepdims=True) + 1e-6)
        kn = keys_idx * inv * k_nw[None, :]
        inv_freq_comp = np.power(160000.0, -2.0 * np.arange(32, dtype=np.float64) / 64.0)
        pos = 1024.0 + 2.0 * np.arange(vis_b, dtype=np.float64)
        theta = pos[:, None] * inv_freq_comp[None, :]
        cs, sn = np.cos(theta), np.sin(theta)
        r0, r1 = kn[:, 64::2].copy(), kn[:, 65::2].copy()
        kn[:, 64::2] = r0 * cs - r1 * sn
        kn[:, 65::2] = r1 * cs + r0 * sn
        s_ref = np.sum(np.maximum(q_idx @ kn.T, 0.0) * w_idx[:, None], axis=0)
        k_top = 64
        top_ref = set(np.argsort(-s_ref)[:k_top].tolist())
        top_gpu = set(np.argsort(-gpu_idx_scores)[:k_top].tolist())
        recall = len(top_ref & top_gpu) / float(k_top)
        ok_lyap, msg_lyap = check_idx_turbo2_lyapunov_gate(recall)
        assert ok_lyap is True and recall >= 0.90, f"Lyapunov gate failed on GPU p5_turbo2_score_soa128: recall={recall:.4f} ({msg_lyap})"
        ok_low, _ = check_idx_turbo2_lyapunov_gate(0.50)
        assert ok_low is False, "Lyapunov gate failed to trigger fallback on low recall"
