#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Planned Phase B FIFO Pre-Merge Hardware Test for Pillar NP-3 (SD-02 + Full Parity + AGX3 0-Spill).

DO NOT RUN outside /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh inside a granted FIFO slot!
Covers:
  1. AGX3 applegpu_g17d 0-spill check (stack_bytes == 0) for ALL NP-3 kernels via MTLBinaryArchive
     (while respecting pre-existing v41_p2_nax_h64_bk64 <= 128 B ceiling in check_applegpu_nt.py).
  2. Standalone & 40L parity (DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp, promote_engram_to_ram=False
     <= 340 GiB wired cap, true randomized interleaved A/B order):
       - bf16_sd2_unpack_sk (linear M=6, M=24 AND branching tree is_tree=1 M=5, M=20)
         vs genuine sequential M=1 B=1 R=1 (SK=1) FP32 reference at ctx=128 AND ctx=4096!
       - H5 -(r_cand+2) partitioned union for B=4 branching tree vs 4x individual B=1 tree calls
         AND vs independent M=1 SK=1 root-to-node replay
       - M=257..512 (M=320, M=512) 2x256 chunked fused SZ12 argmax+LSE vs full-logits FP32 reference
       - MODE1 direct-paged V3_64H_PACKED (ced_exact_invariance=True) vs V3_SHORT (False) numeric parity
       - P > 256K (sp=262144, len=65 -> num_pooled=262209 > 262144) select_csa2_branch_v25 auto-routing
  3. Deferred SD-02 40L Real-Weight ZKC-C Toggles:
       - zkc_c_enabled=True vs False at B=32 R=6 (ctx=128 fast parity + ctx=4096 real >32K union overflow)
       - verify_pool_bf_rows_override sweep in {32768, 65536, 98304, 131072} verifying zero clobber
         and zero dropped keys under 32 MiB fallback AND 64 MiB single-pass ZKC-C
       - Genuine HWM shrink transitions verified via get_scratch_capacities():
         * p6_unpack_pool: drive need_p6_pool_sum >= 65536 (ctx=65536, len=256) -> verify shrinks to 512 + parity
         * verify_pool_bf_rows: drive R=16 (98304 = 96 MiB) -> R=6 override=0 shrinks to 65536 (64 MiB) + parity
  4. MTL_SHADER_VALIDATION=0 AND =1 clean run + vm_stat pageouts/swapouts == 0 +
     comp_delta_gib <= 2.0 + comp_abs_gib <= 16.0 (dynamic page size).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_DIR = pathlib.Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
AGX3_REPORT = REPO_ROOT / "formal" / "silicon" / "APPLEGPU_NT_REPORT.md"

NP3_ZERO_SPILL_KERNELS = (
    "rt1_union_pairwise_merge_tree",
    "rt2_compute_union_base",
    "rt2_remap_topk_to_union",
    "rt2_fused_paged_dedup_unpack_bf16",
    "rt2_batched_v3_short_verify",
    "rt2_batched_v3_short_verify_raw",
    "rt2_v3s_bf16_sk_sd2",
    "rt2_v3s_splitk_merge_epi",
    "p6_csa2_w0p2v3_64h_mode1_paged_bf16",
    "p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16",
    "p7_head_sz12_bm128_8sg_2iter_fused",
    "p7_head_sz12_argmax_lse_final",
)


def _vm_stat_snapshot() -> dict[str, int]:
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page_size = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page_size = int(m.group(1))
    res: dict[str, int] = {"page_size_bytes": page_size}
    for line in out.splitlines():
        for k, tag in (
            ("pageouts", "Pageouts:"),
            ("swapouts", "Swapouts:"),
            ("compressor_pages", "Pages occupied by compressor:"),
            ("wired_pages", "Pages wired down:"),
        ):
            if line.strip().startswith(tag):
                res[k] = int(line.split(":")[1].strip().rstrip("."))
    return res


def _load_ext():
    so_matches = sorted((REPO_ROOT / "build").glob("_v41_metal41_ext*.so"))
    if not so_matches:
        raise FileNotFoundError("Run runtime/build_ext.py before Phase B FIFO execution")
    spec = importlib.util.spec_from_file_location("_v41_metal41_ext", so_matches[0])
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ext_so_imports_cleanly_on_macos() -> None:
    """Verify macOS-built _v41_metal41_ext*.so imports cleanly (kept in GPU file for Linux proof-fleet)."""
    mod = _load_ext()
    assert hasattr(mod, "IntegratedForwardEngine")


def _check_agx3_zero_spill() -> dict:
    checker = REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"
    r = subprocess.run([sys.executable, str(checker)], cwd=REPO_ROOT, capture_output=True, text=True)
    np3_rows: dict[str, int] = {}
    if AGX3_REPORT.is_file():
        pat = re.compile(
            r"^\|\s*`[^`]+`\s*\|\s*`([^`]+)`\s*\|\s*(-?\d+)\s*\|\s*(-?\d+)\s*\|\s*(-?\d+)\s*\|"
        )
        for line in AGX3_REPORT.read_text(encoding="utf-8").splitlines():
            m = pat.match(line.strip())
            if not m:
                continue
            kname = m.group(1).split("[", 1)[0]
            stack_b = int(m.group(4))
            if kname in NP3_ZERO_SPILL_KERNELS:
                np3_rows[kname] = max(np3_rows.get(kname, 0), stack_b)
    missing = [k for k in NP3_ZERO_SPILL_KERNELS if k not in np3_rows]
    spilling = {k: v for k, v in np3_rows.items() if v > 0}
    ok = (r.returncode == 0) and (not missing) and (not spilling)
    return {
        "ok": ok,
        "rc": r.returncode,
        "np3_kernel_stack_bytes": np3_rows,
        "missing_kernels": missing,
        "spilling_kernels": spilling,
        "tail": "\n".join((r.stdout + "\n" + r.stderr).splitlines()[-30:]),
    }


def _logits_argmax_lse(logits_row: np.ndarray) -> tuple[int, float]:
    row = np.asarray(logits_row, dtype=np.float32)
    m = float(np.max(row))
    lse = float(m + np.log(np.sum(np.exp(row - m))))
    return int(np.argmax(row)), lse


def _prime_slot_chunked(eng, slot: int, toks: list[int], chunk: int = 4096, start_pos: int = 0) -> None:
    pos = start_pos
    i = 0
    while i < len(toks):
        part = toks[i : i + chunk]
        pr = eng.forward_step(
            input_ids=part, is_prefill=True, last_token_only=True,
            seq_lens=[len(part)], seq_start_pos=[pos], seq_slot_ids=[slot],
            ced_exact_invariance=False,
        )
        assert pr["ok"], f"prime slot={slot} pos={pos} len={len(part)} failed: {pr['error']}"
        pos += len(part)
        i += len(part)


def _sequential_m1_linear_ref(eng, ref_slot: int, prefix: list[int], cont_toks: list[int]) -> tuple[list[int], list[float]]:
    """Genuine M=1 B=1 R=1 (SK=1, full FP32 logits) sequential reference."""
    eng.reset_slot(ref_slot)
    _prime_slot_chunked(eng, ref_slot, prefix)
    ref_toks: list[int] = []
    ref_lse: list[float] = []
    ctx = len(prefix)
    for k, tok in enumerate(cont_toks):
        r1 = eng.forward_step(
            input_ids=[tok], is_prefill=True, last_token_only=True,
            seq_lens=[1], seq_start_pos=[ctx + k], seq_slot_ids=[ref_slot],
            ced_exact_invariance=False,
        )
        assert r1["ok"], f"M=1 SK=1 linear ref ctx={ctx} k={k} failed: {r1['error']}"
        logits = np.asarray(r1["output_array"], dtype=np.float32)
        tk, lv = _logits_argmax_lse(logits[0])
        ref_toks.append(tk)
        ref_lse.append(lv)
    return ref_toks, ref_lse


def _sequential_m1_tree_ref(eng, ref_slot: int, prefix: list[int], tree_toks: list[int]) -> tuple[list[int], list[float]]:
    """Genuine M=1 B=1 R=1 (SK=1) root-to-node replay for tree masks [0x1, 0x3, 0x5, 0xB, 0x15]."""
    ctx = len(prefix)
    out_toks = [0] * 5
    out_lse = [0.0] * 5

    def _run_path(path_nodes: list[int], record_nodes: set[int]) -> None:
        eng.reset_slot(ref_slot)
        _prime_slot_chunked(eng, ref_slot, prefix)
        for depth, ni in enumerate(path_nodes):
            r1 = eng.forward_step(
                input_ids=[tree_toks[ni]], is_prefill=True, last_token_only=True,
                seq_lens=[1], seq_start_pos=[ctx + depth], seq_slot_ids=[ref_slot],
                ced_exact_invariance=False,
            )
            assert r1["ok"], f"M=1 SK=1 tree ref ctx={ctx} node={ni} failed: {r1['error']}"
            if ni in record_nodes:
                logits = np.asarray(r1["output_array"], dtype=np.float32)
                tk, lv = _logits_argmax_lse(logits[0])
                out_toks[ni] = tk
                out_lse[ni] = lv

    _run_path([0, 1, 3], {0, 1, 3})
    _run_path([0, 2, 4], {2, 4})
    return out_toks, out_lse


def _commit_zero(eng, n_slots: int) -> None:
    cm = eng.commit_verify_accepted([0] * n_slots)
    assert cm["ok"], f"commit_verify_accepted([0]*{n_slots}) failed: {cm['error']}"


def _check_logits_parity(label: str, a_arr, b_arr, max_abs_lim: float = 1e-3, rmse_lim: float = 2e-4) -> dict:
    a = np.asarray(a_arr, dtype=np.float32)
    b = np.asarray(b_arr, dtype=np.float32)
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    diff = np.abs(a - b)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    a_tok = np.argmax(a, axis=-1).tolist()
    b_tok = np.argmax(b, axis=-1).tolist()
    assert a_tok == b_tok, f"{label}: argmax mismatch {a_tok} vs {b_tok} (max_abs={max_abs}, rmse={rmse})"
    assert max_abs <= max_abs_lim and rmse <= rmse_lim, (
        f"{label}: diff exceeded limits (max_abs={max_abs:.6g} > {max_abs_lim}, rmse={rmse:.6g} > {rmse_lim})"
    )
    return {"max_abs": max_abs, "rmse": rmse, "argmax_exact": True}


def run_sd02_40l_zkc_toggles(out_json: pathlib.Path, mode: str) -> int:
    vm0 = _vm_stat_snapshot()
    report: dict = {
        "pillar": "NP-3",
        "mode": mode,
        "mtl_shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "0"),
        "vm_stat_start": vm0,
    }
    if mode in ("all", "agx3"):
        agx = _check_agx3_zero_spill()
        report["agx3_zero_spill"] = agx
        if not agx["ok"]:
            raise RuntimeError(f"AGX3 check failed: missing={agx['missing_kernels']} spilling={agx['spilling_kernels']} tail={agx['tail']}")

    if mode in ("all", "40l"):
        mod = _load_ext()
        rt = mod.Metal41Runtime("")
        eng = mod.IntegratedForwardEngine(rt, str(NATIVE_ROOT))
        try:
            init_res = eng.initialize(n_kv_pages_cap=8192)
            assert init_res["ok"], f"IntegratedForwardEngine.initialize failed: {init_res['error']}"
            load_res = eng.load_checkpoint_option_a(str(MODEL_DIR), promote_engram_to_ram=False)
            assert load_res["ok"], f"load_checkpoint_option_a failed: {load_res['error']}"
            report["checkpoint_load"] = {
                "layers_loaded": load_res["layers_loaded"],
                "total_resident_bytes": load_res["total_resident_bytes"],
                "elapsed_ms": load_res["elapsed_ms"],
            }

            rng = np.random.default_rng(20261225)
            b_cnt, r_cnt = 32, 6
            slots = list(range(b_cnt))
            report["sd02_zkc_c_toggle"] = []
            pool_sweep = [32768, 65536, 98304, 131072]

            masks_1 = [0x1, 0x3, 0x5, 0xB, 0x15]
            depths_1 = [0, 1, 1, 2, 2]
            parents_1 = [0xFFFF, 0, 0, 1, 2]

            # 1) Prime 32 slots with IDENTICAL ctx=128 prefix so slot 31 can serve as exact M=1 SK=1 ref copy
            prefix_128 = rng.integers(10, 50000, size=128, dtype=np.int32).tolist()
            for sl in slots:
                _prime_slot_chunked(eng, sl, prefix_128)

            # 2) bf16_sd2_unpack_sk (linear M=6, M=24 AND tree is_tree=1 M=5, M=20) vs genuine M=1 SK=1 ref (ctx=128)
            v_toks_sk = rng.integers(10, 50000, size=4 * 6, dtype=np.int32).tolist()
            ref_toks_128, ref_lse_128 = _sequential_m1_linear_ref(eng, 31, prefix_128, v_toks_sk[:6])
            eng.reset_slot(31)
            _prime_slot_chunked(eng, 31, prefix_128)

            vr_m24 = eng.step_verify_tree_batch(
                input_ids=v_toks_sk, seq_lens=[6] * 4, seq_start_pos=[128] * 4,
                seq_slot_ids=[0, 1, 2, 3], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=False,
            )
            assert vr_m24["ok"], f"bf16_sd2_unpack_sk M=24 failed: {vr_m24['error']}"
            _commit_zero(eng, 4)

            vr_m6 = eng.step_verify_tree_batch(
                input_ids=v_toks_sk[:6], seq_lens=[6], seq_start_pos=[128],
                seq_slot_ids=[0], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=False,
            )
            assert vr_m6["ok"], f"bf16_sd2_unpack_sk M=6 failed: {vr_m6['error']}"
            _commit_zero(eng, 1)

            assert vr_m6["argmax_tokens"] == ref_toks_128, "M=6 vs M=1 SK=1 (ctx=128) argmax mismatch"
            assert vr_m24["argmax_tokens"][:6] == ref_toks_128, "M=24 vs M=1 SK=1 (ctx=128) slot0 argmax mismatch"
            lse_m6_128 = float(np.max(np.abs(np.asarray(vr_m6["lse_vals"], dtype=np.float32) - np.asarray(ref_lse_128, dtype=np.float32))))
            lse_m24_128 = float(np.max(np.abs(np.asarray(vr_m24["lse_vals"][:6], dtype=np.float32) - np.asarray(ref_lse_128, dtype=np.float32))))
            assert lse_m6_128 <= 5e-3 and lse_m24_128 <= 5e-3, f"ctx=128 SK vs M=1 LSE mismatch: m6={lse_m6_128} m24={lse_m24_128}"

            # 2b) Branching tree is_tree=1 through bf16_sd2_unpack_sk (M=5 & M=20) vs M=1 SK=1 root-to-node replay
            tree_toks = rng.integers(10, 50000, size=20, dtype=np.int32).tolist()
            tree_ref_toks_128, tree_ref_lse_128 = _sequential_m1_tree_ref(eng, 31, prefix_128, tree_toks[:5])
            eng.reset_slot(31)
            _prime_slot_chunked(eng, 31, prefix_128)

            tr_m5 = eng.step_verify_tree_batch(
                input_ids=tree_toks[:5], seq_lens=[5], seq_start_pos=[128], seq_slot_ids=[0],
                fused_argmax_lse=True, transactional_verify=True,
                tree_anc_masks=masks_1, tree_depths=depths_1, tree_parents=parents_1,
            )
            assert tr_m5["ok"], f"bf16_sd2_unpack_sk tree M=5 failed: {tr_m5['error']}"
            _commit_zero(eng, 1)

            tr_b4 = eng.step_verify_tree_batch(
                input_ids=tree_toks, seq_lens=[5] * 4, seq_start_pos=[128] * 4, seq_slot_ids=[0, 1, 2, 3],
                fused_argmax_lse=True, transactional_verify=True,
                tree_anc_masks=masks_1 * 4, tree_depths=depths_1 * 4, tree_parents=parents_1 * 4,
            )
            assert tr_b4["ok"], f"H5 B=4 tree verify failed: {tr_b4['error']}"
            _commit_zero(eng, 4)

            assert tr_m5["argmax_tokens"] == tree_ref_toks_128, "tree M=5 vs M=1 SK=1 (ctx=128) argmax mismatch"
            assert tr_b4["argmax_tokens"][:5] == tree_ref_toks_128, "tree M=20 vs M=1 SK=1 (ctx=128) slot0 argmax mismatch"
            tree_lse_m5_128 = float(np.max(np.abs(np.asarray(tr_m5["lse_vals"], dtype=np.float32) - np.asarray(tree_ref_lse_128, dtype=np.float32))))
            tree_lse_b4_128 = float(np.max(np.abs(np.asarray(tr_b4["lse_vals"][:5], dtype=np.float32) - np.asarray(tree_ref_lse_128, dtype=np.float32))))
            assert tree_lse_m5_128 <= 5e-3 and tree_lse_b4_128 <= 5e-3, (
                f"ctx=128 tree SK vs M=1 LSE mismatch: m5={tree_lse_m5_128} m20={tree_lse_b4_128}"
            )
            report["bf16_sd2_unpack_sk_ctx128"] = {
                "m6_vs_m1_lse_max_abs": lse_m6_128,
                "m24_vs_m1_lse_max_abs": lse_m24_128,
                "tree_m5_vs_m1_lse_max_abs": tree_lse_m5_128,
                "tree_m20_vs_m1_lse_max_abs": tree_lse_b4_128,
            }

            # H5 B=4 vs 4x individual B=1 tree verifies
            ref_tree_toks: list[int] = []
            ref_tree_lse: list[float] = []
            for bi in range(4):
                tr_1 = eng.step_verify_tree_batch(
                    input_ids=tree_toks[bi * 5 : (bi + 1) * 5], seq_lens=[5], seq_start_pos=[128], seq_slot_ids=[bi],
                    fused_argmax_lse=True, transactional_verify=True,
                    tree_anc_masks=masks_1, tree_depths=depths_1, tree_parents=parents_1,
                )
                assert tr_1["ok"], f"H5 B=1 slot {bi} tree verify failed: {tr_1['error']}"
                _commit_zero(eng, 1)
                ref_tree_toks.extend(tr_1["argmax_tokens"])
                ref_tree_lse.extend(tr_1["lse_vals"])
            assert tr_b4["argmax_tokens"] == ref_tree_toks, "H5 B=4 vs 4xB=1 tree argmax mismatch"
            tree_lse_err = float(np.max(np.abs(np.asarray(tr_b4["lse_vals"], dtype=np.float32) - np.asarray(ref_tree_lse, dtype=np.float32))))
            assert tree_lse_err <= 1e-4, f"H5 B=4 vs 4xB=1 tree LSE mismatch {tree_lse_err}"
            report["h5_b4_tree_parity"] = {"argmax_exact": True, "lse_max_abs": tree_lse_err}

            # 3) Fast ctx=128 ZKC-C toggle parity & timing (true randomized interleaved A/B order)
            v_toks = rng.integers(10, 50000, size=b_cnt * r_cnt, dtype=np.int32).tolist()
            ref_128 = None
            for pool_rows in pool_sweep:
                for trial in range(3):
                    order = [False, True]
                    rng.shuffle(order)
                    for zkc_on in order:
                        t0 = time.perf_counter()
                        vr = eng.step_verify_tree_batch(
                            input_ids=v_toks,
                            seq_lens=[r_cnt] * b_cnt,
                            seq_start_pos=[128] * b_cnt,
                            seq_slot_ids=slots,
                            fused_argmax_lse=True,
                            transactional_verify=True,
                            zkc_c_enabled=zkc_on,
                            verify_pool_bf_rows_override=pool_rows,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        assert vr["ok"], f"SD-02 ctx=128 pool={pool_rows} zkc={zkc_on} failed: {vr['error']}"
                        _commit_zero(eng, b_cnt)
                        if ref_128 is None:
                            ref_128 = (vr["argmax_tokens"], np.asarray(vr["lse_vals"], dtype=np.float32))
                        else:
                            assert vr["argmax_tokens"] == ref_128[0], f"ctx=128 argmax mismatch pool={pool_rows} zkc={zkc_on}"
                            lse_diff = float(np.max(np.abs(np.asarray(vr["lse_vals"], dtype=np.float32) - ref_128[1])))
                            assert lse_diff <= 1e-4, f"ctx=128 LSE mismatch {lse_diff} pool={pool_rows} zkc={zkc_on}"
                        report["sd02_zkc_c_toggle"].append({
                            "ctx": 128, "pool_rows": pool_rows, "zkc_c_enabled": zkc_on,
                            "trial": trial, "order": list(order), "wall_ms": round(dt_ms, 4),
                        })

            # 4) M=257..512 2x256 chunked fused SZ12 argmax+LSE parity (M=320, M=512) + verify_pool_bf_rows HWM shrink!
            report["mcap_512_fused_head"] = []
            for r_big in (10, 16):
                big_toks = rng.integers(10, 50000, size=b_cnt * r_big, dtype=np.int32).tolist()
                rf = eng.step_verify_tree_batch(
                    input_ids=big_toks, seq_lens=[r_big] * b_cnt, seq_start_pos=[128] * b_cnt,
                    seq_slot_ids=slots, fused_argmax_lse=False, transactional_verify=True,
                    zkc_c_enabled=True, verify_pool_bf_rows_override=0,
                )
                assert rf["ok"], f"M={b_cnt * r_big} full logits failed: {rf['error']}"
                _commit_zero(eng, b_cnt)
                ff = eng.step_verify_tree_batch(
                    input_ids=big_toks, seq_lens=[r_big] * b_cnt, seq_start_pos=[128] * b_cnt,
                    seq_slot_ids=slots, fused_argmax_lse=True, transactional_verify=True,
                    zkc_c_enabled=True, verify_pool_bf_rows_override=0,
                )
                assert ff["ok"], f"M={b_cnt * r_big} fused head failed: {ff['error']}"
                _commit_zero(eng, b_cnt)
                assert rf["output_array"] is not None, "expected full logits array when fused_argmax_lse=False"
                logits = np.asarray(rf["output_array"], dtype=np.float32)
                ref_tok = np.argmax(logits, axis=-1).tolist()
                ref_max = np.max(logits, axis=-1, keepdims=True)
                ref_lse = (ref_max[:, 0] + np.log(np.sum(np.exp(logits - ref_max), axis=-1))).astype(np.float32)
                lse_err = float(np.max(np.abs(np.asarray(ff["lse_vals"], dtype=np.float32) - ref_lse)))
                assert ff["argmax_tokens"] == ref_tok, f"M={b_cnt * r_big} chunked fused SZ12 argmax mismatch"
                assert lse_err <= 5e-3, f"M={b_cnt * r_big} chunked fused SZ12 LSE err {lse_err}"
                report["mcap_512_fused_head"].append({"M": b_cnt * r_big, "argmax_exact": True, "lse_max_abs": lse_err})

            caps_after_r16 = eng.get_scratch_capacities()
            assert caps_after_r16["verify_pool_bf_rows"] == 98304, (
                f"Expected verify_pool_bf_rows=98304 after R=16, got {caps_after_r16}"
            )
            vr_shrink = eng.step_verify_tree_batch(
                input_ids=v_toks, seq_lens=[r_cnt] * b_cnt, seq_start_pos=[128] * b_cnt,
                seq_slot_ids=slots, fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=True, verify_pool_bf_rows_override=0,
            )
            assert vr_shrink["ok"], f"R=6 verify_pool_bf shrink failed: {vr_shrink['error']}"
            _commit_zero(eng, b_cnt)
            caps_after_r6 = eng.get_scratch_capacities()
            assert caps_after_r6["verify_pool_bf_rows"] == 65536, (
                f"Expected verify_pool_bf_rows to shrink back to 65536 after R=6, got {caps_after_r6}"
            )
            assert ref_128 is not None
            assert vr_shrink["argmax_tokens"] == ref_128[0], "post-verify_pool-shrink argmax mismatch"
            report["verify_pool_hwm_shrink"] = {
                "after_r16_rows": caps_after_r16["verify_pool_bf_rows"],
                "after_r6_rows": caps_after_r6["verify_pool_bf_rows"],
                "parity_ok": True,
            }

            # 5) MODE1 ced_exact_invariance=True vs V3_SHORT (False) numerical parity
            ced_toks = rng.integers(10, 50000, size=512, dtype=np.int32).tolist()
            eng.reset_slot(0)
            eng.reset_slot(1)
            m_short = eng.forward_step(
                input_ids=ced_toks, is_prefill=True, last_token_only=True,
                seq_lens=[512], seq_start_pos=[0], seq_slot_ids=[0], ced_exact_invariance=False,
            )
            m_mode1 = eng.forward_step(
                input_ids=ced_toks, is_prefill=True, last_token_only=True,
                seq_lens=[512], seq_start_pos=[0], seq_slot_ids=[1], ced_exact_invariance=True,
            )
            assert m_short["ok"] and m_mode1["ok"], f"MODE1 check failed: {m_short['error']} / {m_mode1['error']}"
            report["mode1_ced_invariance_parity"] = _check_logits_parity(
                "MODE1_vs_V3_SHORT_512", m_short["output_array"], m_mode1["output_array"]
            )

            # 6) Real long-context SD-02 ZKC-C overflow test + sparse-pooled bf16_sd2_unpack_sk vs M=1 SK=1 (ctx=4096)
            prefix_4k = rng.integers(10, 50000, size=4096, dtype=np.int32).tolist()
            for sl in slots:
                eng.reset_slot(sl)
                _prime_slot_chunked(eng, sl, prefix_4k)

            # 6a) Genuine M=1 SK=1 ref at ctx=4096 (sparse topk=512 pooled!) for linear M=6/M=24 and tree M=5/M=20
            ref_toks_4k, ref_lse_4k = _sequential_m1_linear_ref(eng, 31, prefix_4k, v_toks_sk[:6])
            eng.reset_slot(31)
            _prime_slot_chunked(eng, 31, prefix_4k)
            vr4_m24 = eng.step_verify_tree_batch(
                input_ids=v_toks_sk, seq_lens=[6] * 4, seq_start_pos=[4096] * 4,
                seq_slot_ids=[0, 1, 2, 3], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=False,
            )
            assert vr4_m24["ok"], f"ctx=4096 bf16_sd2_unpack_sk M=24 failed: {vr4_m24['error']}"
            _commit_zero(eng, 4)
            vr4_m6 = eng.step_verify_tree_batch(
                input_ids=v_toks_sk[:6], seq_lens=[6], seq_start_pos=[4096],
                seq_slot_ids=[0], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=False,
            )
            assert vr4_m6["ok"], f"ctx=4096 bf16_sd2_unpack_sk M=6 failed: {vr4_m6['error']}"
            _commit_zero(eng, 1)
            assert vr4_m6["argmax_tokens"] == ref_toks_4k, "M=6 vs M=1 SK=1 (ctx=4096) argmax mismatch"
            assert vr4_m24["argmax_tokens"][:6] == ref_toks_4k, "M=24 vs M=1 SK=1 (ctx=4096) slot0 argmax mismatch"
            lse_m6_4k = float(np.max(np.abs(np.asarray(vr4_m6["lse_vals"], dtype=np.float32) - np.asarray(ref_lse_4k, dtype=np.float32))))
            lse_m24_4k = float(np.max(np.abs(np.asarray(vr4_m24["lse_vals"][:6], dtype=np.float32) - np.asarray(ref_lse_4k, dtype=np.float32))))
            assert lse_m6_4k <= 5e-3 and lse_m24_4k <= 5e-3, f"ctx=4096 SK vs M=1 LSE mismatch: m6={lse_m6_4k} m24={lse_m24_4k}"

            tree_ref_toks_4k, tree_ref_lse_4k = _sequential_m1_tree_ref(eng, 31, prefix_4k, tree_toks[:5])
            eng.reset_slot(31)
            _prime_slot_chunked(eng, 31, prefix_4k)
            tr4_m5 = eng.step_verify_tree_batch(
                input_ids=tree_toks[:5], seq_lens=[5], seq_start_pos=[4096], seq_slot_ids=[0],
                fused_argmax_lse=True, transactional_verify=True,
                tree_anc_masks=masks_1, tree_depths=depths_1, tree_parents=parents_1,
            )
            assert tr4_m5["ok"], f"ctx=4096 tree M=5 failed: {tr4_m5['error']}"
            _commit_zero(eng, 1)
            tr4_m20 = eng.step_verify_tree_batch(
                input_ids=tree_toks, seq_lens=[5] * 4, seq_start_pos=[4096] * 4, seq_slot_ids=[0, 1, 2, 3],
                fused_argmax_lse=True, transactional_verify=True,
                tree_anc_masks=masks_1 * 4, tree_depths=depths_1 * 4, tree_parents=parents_1 * 4,
            )
            assert tr4_m20["ok"], f"ctx=4096 tree M=20 failed: {tr4_m20['error']}"
            _commit_zero(eng, 4)
            assert tr4_m5["argmax_tokens"] == tree_ref_toks_4k, "tree M=5 vs M=1 SK=1 (ctx=4096) argmax mismatch"
            assert tr4_m20["argmax_tokens"][:5] == tree_ref_toks_4k, "tree M=20 vs M=1 SK=1 (ctx=4096) slot0 argmax mismatch"
            tree_lse_m5_4k = float(np.max(np.abs(np.asarray(tr4_m5["lse_vals"], dtype=np.float32) - np.asarray(tree_ref_lse_4k, dtype=np.float32))))
            tree_lse_m20_4k = float(np.max(np.abs(np.asarray(tr4_m20["lse_vals"][:5], dtype=np.float32) - np.asarray(tree_ref_lse_4k, dtype=np.float32))))
            assert tree_lse_m5_4k <= 5e-3 and tree_lse_m20_4k <= 5e-3, (
                f"ctx=4096 tree SK vs M=1 LSE mismatch: m5={tree_lse_m5_4k} m20={tree_lse_m20_4k}"
            )
            report["bf16_sd2_unpack_sk_ctx4096"] = {
                "m6_vs_m1_lse_max_abs": lse_m6_4k,
                "m24_vs_m1_lse_max_abs": lse_m24_4k,
                "tree_m5_vs_m1_lse_max_abs": tree_lse_m5_4k,
                "tree_m20_vs_m1_lse_max_abs": tree_lse_m20_4k,
            }

            ref_4k = None
            for pool_rows in pool_sweep:
                for trial in range(2):
                    order = [False, True]
                    rng.shuffle(order)
                    for zkc_on in order:
                        t0 = time.perf_counter()
                        vr4 = eng.step_verify_tree_batch(
                            input_ids=v_toks,
                            seq_lens=[r_cnt] * b_cnt,
                            seq_start_pos=[4096] * b_cnt,
                            seq_slot_ids=slots,
                            fused_argmax_lse=True,
                            transactional_verify=True,
                            zkc_c_enabled=zkc_on,
                            verify_pool_bf_rows_override=pool_rows,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        assert vr4["ok"], f"SD-02 ctx=4096 pool={pool_rows} zkc={zkc_on} failed: {vr4['error']}"
                        _commit_zero(eng, b_cnt)
                        if ref_4k is None:
                            ref_4k = (vr4["argmax_tokens"], np.asarray(vr4["lse_vals"], dtype=np.float32))
                        else:
                            assert vr4["argmax_tokens"] == ref_4k[0], f"ctx=4096 argmax mismatch pool={pool_rows} zkc={zkc_on}"
                            lse_diff = float(np.max(np.abs(np.asarray(vr4["lse_vals"], dtype=np.float32) - ref_4k[1])))
                            assert lse_diff <= 1e-4, f"ctx=4096 LSE mismatch {lse_diff} pool={pool_rows} zkc={zkc_on}"
                        report["sd02_zkc_c_toggle"].append({
                            "ctx": 4096, "pool_rows": pool_rows, "zkc_c_enabled": zkc_on,
                            "trial": trial, "order": list(order), "wall_ms": round(dt_ms, 4),
                        })

            # 7) Free slots 1..31 before long-ctx priming, then run genuine p6_unpack_pool HWM shrink test
            #    (drive need_p6_pool_sum >= 65536 -> shrink to 512 + parity!)
            for sl in slots:
                eng.reset_slot(sl)
            toks_65k = rng.integers(10, 50000, size=65536, dtype=np.int32).tolist()
            _prime_slot_chunked(eng, 0, toks_65k, chunk=4096, start_pos=0)
            toks_256 = rng.integers(10, 50000, size=256, dtype=np.int32).tolist()
            pr_hi = eng.forward_step(
                input_ids=toks_256, is_prefill=True, last_token_only=True,
                seq_lens=[256], seq_start_pos=[65536], seq_slot_ids=[0],
                ced_exact_invariance=False,
            )
            assert pr_hi["ok"], f"65536+256 prefill failed: {pr_hi['error']}"
            caps_hi = eng.get_scratch_capacities()
            assert caps_hi["cap_p6_pool_total"] >= 65536, (
                f"Expected cap_p6_pool_total >= 65536 after ctx=65536+256 prefill, got {caps_hi}"
            )
            vr_post_hwm = eng.step_verify_tree_batch(
                input_ids=v_toks_sk[:6], seq_lens=[6], seq_start_pos=[65792],
                seq_slot_ids=[0], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=True, verify_pool_bf_rows_override=0,
            )
            assert vr_post_hwm["ok"], f"post-HWM verify failed: {vr_post_hwm['error']}"
            _commit_zero(eng, 1)
            caps_lo = eng.get_scratch_capacities()
            assert caps_lo["cap_p6_pool_total"] == 512, (
                f"Expected cap_p6_pool_total to shrink back to 512 after verify, got {caps_lo}"
            )
            # Verify post-shrink fused vs full-logits parity at ctx=65792
            m1_toks_65k: list[int] = []
            m1_lse_65k: list[float] = []
            vr_post_hwm_ref = eng.step_verify_tree_batch(
                input_ids=v_toks_sk[:6], seq_lens=[6], seq_start_pos=[65792],
                seq_slot_ids=[0], fused_argmax_lse=False, transactional_verify=True,
                zkc_c_enabled=True, verify_pool_bf_rows_override=0,
            )
            assert vr_post_hwm_ref["ok"], f"post-HWM full-logits check failed: {vr_post_hwm_ref['error']}"
            _commit_zero(eng, 1)
            for row_logits in np.asarray(vr_post_hwm_ref["output_array"], dtype=np.float32):
                tk, lv = _logits_argmax_lse(row_logits)
                m1_toks_65k.append(tk)
                m1_lse_65k.append(lv)
            assert vr_post_hwm["argmax_tokens"] == m1_toks_65k, "post-HWM shrink argmax mismatch"
            hwm_lse_err = float(np.max(np.abs(np.asarray(vr_post_hwm["lse_vals"], dtype=np.float32) - np.asarray(m1_lse_65k, dtype=np.float32))))
            assert hwm_lse_err <= 5e-3, f"post-HWM shrink LSE mismatch {hwm_lse_err}"
            report["hwm_shrink_transition"] = {
                "p6_pool_before_shrink": caps_hi["cap_p6_pool_total"],
                "p6_pool_after_shrink": caps_lo["cap_p6_pool_total"],
                "post_shrink_fused_vs_full_lse_max_abs": hwm_lse_err,
                "ok": True,
            }

            # 8) P > 256K select_csa2_branch_v25 auto-routing check (sp=262144, len=65 -> num_pooled=262209 > 262144!)
            #    ratio=1 MUST auto-route to MODE1 (0 B p6_pool), while ratio=2 (131104 <= 262144) stays V3_SHORT!
            extra_to_256k = rng.integers(10, 50000, size=(262144 - 65792), dtype=np.int32).tolist()
            _prime_slot_chunked(eng, 0, extra_to_256k, chunk=4096, start_pos=65792)
            # Shrink back to 512 before the P > 256K auto-routing probe
            vr_pre256k = eng.step_verify_tree_batch(
                input_ids=v_toks_sk[:1], seq_lens=[1], seq_start_pos=[262144],
                seq_slot_ids=[0], fused_argmax_lse=True, transactional_verify=True,
                zkc_c_enabled=True, verify_pool_bf_rows_override=0,
            )
            assert vr_pre256k["ok"], f"pre-256K shrink verify failed: {vr_pre256k['error']}"
            _commit_zero(eng, 1)
            toks_65 = rng.integers(10, 50000, size=65, dtype=np.int32).tolist()
            pr_256k = eng.forward_step(
                input_ids=toks_65, is_prefill=True, last_token_only=True,
                seq_lens=[65], seq_start_pos=[262144], seq_slot_ids=[0],
                ced_exact_invariance=False,
            )
            assert pr_256k["ok"], f"P>256K auto-route prefill failed: {pr_256k['error']}"
            out_256k = np.asarray(pr_256k["output_array"], dtype=np.float32)
            assert np.isfinite(out_256k).all(), "P>256K output contains NaN/Inf"
            caps_256k = eng.get_scratch_capacities()
            assert caps_256k["cap_p6_pool_total"] < 200000, (
                f"Expected ratio=1 at P=262209 to auto-route to MODE1 (0 B pool, only ratio=2<=131104 allocated), got {caps_256k}"
            )
            report["p_gt_256k_autoroute"] = {
                "num_pooled_r1": 262209,
                "cap_p6_pool_total": caps_256k["cap_p6_pool_total"],
                "output_finite": True,
            }
        finally:
            eng.close()
            rt.close()

    vm1 = _vm_stat_snapshot()
    po_d = vm1["pageouts"] - vm0["pageouts"]
    so_d = vm1["swapouts"] - vm0["swapouts"]
    page_sz = vm1["page_size_bytes"]
    comp_abs_gib = (vm1["compressor_pages"] * page_sz) / (1024.0 ** 3)
    comp_delta_gib = ((vm1["compressor_pages"] - vm0["compressor_pages"]) * page_sz) / (1024.0 ** 3)
    report["vm_stat_end"] = vm1
    report["pageouts_delta"] = po_d
    report["swapouts_delta"] = so_d
    report["comp_abs_gib"] = round(comp_abs_gib, 4)
    report["comp_delta_gib"] = round(comp_delta_gib, 4)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    assert po_d == 0 and so_d == 0, f"VM violation: pageouts_delta={po_d} swapouts_delta={so_d}"
    assert comp_delta_gib <= 2.0 and comp_abs_gib <= 16.0, (
        f"VM compressor violation: comp_delta_gib={comp_delta_gib:.4f} (<=2.0) comp_abs_gib={comp_abs_gib:.4f} (<=16.0)"
    )
    return 0


def test_np3_v3short_zkc_mode1_gpu() -> None:
    """Deferred Phase B FIFO GPU test entrypoint (skipped on pure-CPU pytest -m 'not gpu')."""
    rc = run_sd02_40l_zkc_toggles(REPO_ROOT / "build" / "np3_fifo_results.json", "all")
    assert rc == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("all", "agx3", "40l"), default="all")
    ap.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "build" / "np3_fifo_results.json")
    args = ap.parse_args()
    return run_sd02_40l_zkc_toggles(args.out_json, args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
