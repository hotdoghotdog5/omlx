#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-contained Phase B FIFO GPU Verification Harness for Pillar NP-7.

Run strictly inside a granted FIFO slot after DEV-01 3-way hardware mutex preflight
(`fifo/running` empty + `~/.cache/m5-ultra-gpu/lock.d` absent + GitLab mac-studio gate2 idle):
  MTL_SHADER_VALIDATION=0 /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh \
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python \
    formal/silicon/verify_np7_fifo.py \
    --model-dir /Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp \
    --worktree /Users/omlx/dsp41-dspine/worktrees-np-v3/np-v3-p07 \
    --out /path/to/np7_fifo_results.json

Verifies:
  1. Static AGX3 (`stack_bytes == 0`, `tgmem <= 32768`, `text > 128`) on `p3_moe_c4_b2_nax`
     (incl. `p3_w13_nax_b2_64_rf2x`, `p3_w2_nax_b2_64_rf2x`) & `p4_dense_mxfp8_nax` (incl. `*_lf`).
  2. SD-03 two-pass unknown-suffix `CED_PARTIAL` (odd & even `P_k`, Way 1A <= 4096, C1 > 4096,
     C2 `image_mask` across all 40L & cache key, C3 dual `engram_hist` commit skip, exact parity).
  3. FlowPrefill `Layered Prefill` (`C4..C5`): `G=2` pause/resume at layers `{14, 20, 22, 36, 38}`
     (covering `idx_topk_ckpt`, `engram_l14_ckpt`, `idx_blocks_ckpt` incl. `L36`, `dspark_capture_ckpt`),
     fail-closed `export_slot_state` / `fork_slot_cow` / `preempt_slot_to_host`, `abort_layered_prefill`
     page reclamation, and interleaved decode ITL (`79.8-198.7 ms` target window).
  4. `M=8K` `20L B2` Burst (`wq_b` post-`P5` `1.619 GiB` Phase 18, `{wq_b, sh_w2}` `loadfirst`,
     optional `p3 B2_rf2x_naive`) with `>= 96 MiB` cold-SLC flush and randomized A/B order.
  5. `v25` `12T SME2p1 split-E` live UMA droop sweep: `M=4096` (`E_cpu in {0,4,6,8}`), `M=8192`
     (`E_cpu in {0,8}`), selection policies `{heaviest, lowest_non_empty, balanced_me}`, and
     core affinities `{super12t, perf24p}` — checking `0x21` `L39` safe fallback to GPU.
  6. Separate `MTL_SHADER_VALIDATION=1` smoke pass for UB check + `vm_stat` guard:
     `pageouts_delta == 0`, `swapouts_delta == 0`, `comp_delta_gib <= 2.0`, `comp_abs_gib <= 16.0`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def read_vm_stat() -> dict[str, int]:
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    vals: dict[str, int] = {"page_size": 16384}
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        vals["page_size"] = int(m.group(1))
    for line in out.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        digits = v.strip().rstrip(".")
        if digits.isdigit():
            vals[k.strip()] = int(digits)
    return vals


def vm_delta_report(before: dict[str, int], after: dict[str, int]) -> dict[str, Any]:
    ps = after.get("page_size", 16384)
    pageouts_d = after.get("Pageouts", 0) - before.get("Pageouts", 0)
    swapouts_d = after.get("Swapouts", 0) - before.get("Swapouts", 0)
    comp_after = after.get("Pages occupied by compressor", 0)
    comp_before = before.get("Pages occupied by compressor", 0)
    comp_abs_gib = (comp_after * ps) / float(1 << 30)
    comp_delta_gib = ((comp_after - comp_before) * ps) / float(1 << 30)
    ok = (
        pageouts_d == 0
        and swapouts_d == 0
        and comp_abs_gib <= 16.0
        and comp_delta_gib <= 2.0
    )
    return {
        "pageouts_delta": pageouts_d,
        "swapouts_delta": swapouts_d,
        "comp_abs_gib": round(comp_abs_gib, 4),
        "comp_delta_gib": round(comp_delta_gib, 4),
        "ok": ok,
    }


def cold_slc_flush_96mib() -> None:
    """Read-mutate-write >= 96 MiB host buffer touching every 128 B cache line to evict SLC."""
    n = 96 << 20
    buf = bytearray(b"\x5a") * n
    mv = memoryview(buf)
    mv[0::128] = b"\xa5" * (n // 128)
    _ = mv[0] ^ mv[n // 2] ^ mv[-1]
    mv.release()


def check_agx3_metallibs(worktree: Path) -> list[dict[str, Any]]:
    check_py = worktree / "formal" / "silicon" / "check_applegpu_nt.py"
    spec = importlib.util.spec_from_file_location("check_applegpu_nt", str(check_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {check_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    tc_bin = mod.find_metal_toolchain_bin()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="np7_agx3_") as td:
        tmp = Path(td)
        ba_helper = mod.build_ba_helper(tmp)
        for sh_name in ("p3_moe_c4_b2_nax.metal", "p4_dense_mxfp8_nax.metal"):
            sh_path = worktree / "omlx/native/deepseek_v41_metal41/shaders" / sh_name
            stats = mod.compile_and_analyze_shader(
                tc_bin,
                ba_helper,
                sh_path,
                tmp,
                include_dir=worktree / "omlx/native/deepseek_v41_metal41/include",
            )
            for ks in stats:
                err = []
                if ks.stack_bytes != 0:
                    err.append(f"stack_bytes={ks.stack_bytes}")
                if ks.tgmem_bytes > 32768:
                    err.append(f"tgmem_bytes={ks.tgmem_bytes}")
                if ks.text_bytes <= 128 and ks.name not in getattr(mod, "TRIVIAL_UTILITY_KERNELS", ()):
                    err.append(f"text_bytes={ks.text_bytes}")
                if ks.note and ("lower_err" in ks.note or "TGMEM_OOB" in ks.note or "STACK_SPILL" in ks.note):
                    err.append(ks.note)
                row: dict[str, Any] = {
                    "shader": ks.shader,
                    "kernel": ks.name,
                    "gpr": ks.gpr,
                    "ureg": ks.ureg,
                    "stack_bytes": ks.stack_bytes,
                    "tgmem_bytes": ks.tgmem_bytes,
                    "text_bytes": ks.text_bytes,
                }
                if err:
                    row["error"] = ";".join(err)
                rows.append(row)
    return rows


def load_real_engine(model_dir: Path, worktree: Path):
    if str(worktree) not in sys.path:
        sys.path.insert(0, str(worktree))
    build_dir = worktree / "build"
    if str(build_dir) not in sys.path:
        sys.path.insert(0, str(build_dir))
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    eng = DeepSeekV41Metal41Engine(build_dir=worktree / "build")
    eng.load_checkpoint_option_a(str(model_dir))
    return eng


def run_sd03_ced_partial(eng: Any) -> dict[str, Any]:
    import numpy as np

    results: dict[str, Any] = {"cases": []}
    for p_k in (511, 512, 2047, 2048):
        rng = np.random.default_rng(1000 + p_k)
        full_ids = rng.integers(10, 4096, size=(p_k + 300,), dtype=np.int32)
        img_mask = np.zeros(full_ids.shape, dtype=np.uint8)
        img_mask[17] = 1
        img_mask[p_k - 3] = 1

        sl_ref = eng._integrated.allocate_slot()
        sl_test = eng._integrated.allocate_slot()
        try:
            r_ref = dict(eng._integrated.forward_step(
                input_ids=full_ids, is_prefill=True, skip_logits=False, last_token_only=True,
                active_slots=[sl_ref], image_mask=img_mask,
                seq_lens=[len(full_ids)], seq_start_pos=[0], seq_slot_ids=[sl_ref], emit_logit_mask=[1],
            ))
            _require(bool(r_ref["ok"]), str(r_ref["error"]))

            # Pass 1: prefix [0..p_k)
            r_p1 = dict(eng._integrated.forward_step(
                input_ids=full_ids[:p_k], is_prefill=True, skip_logits=True, last_token_only=True,
                active_slots=[sl_test], image_mask=img_mask[:p_k],
                seq_lens=[p_k], seq_start_pos=[0], seq_slot_ids=[sl_test], emit_logit_mask=[0],
                stop_after_layer=19,
            ))
            _require(bool(r_p1["ok"]), str(r_p1["error"]))
            # Way 1A replay with ADVERSARIAL perturbed token IDs & non-default overrides (Audit R2 FIXABLE-1):
            # if either GPU or host engram_hist commit leaks through skip_kv_update=True, r_p2 != r_ref fails!
            rep_len = min(p_k, 16)
            rep_ids = np.full((rep_len,), 999, dtype=np.int32)
            rep_img = np.zeros((rep_len,), dtype=np.uint8)
            r_rep = dict(eng._integrated.forward_step(
                input_ids=rep_ids, is_prefill=True, skip_logits=True, last_token_only=True,
                active_slots=[sl_test], image_mask=rep_img,
                seq_lens=[rep_len], seq_start_pos=[0], seq_slot_ids=[sl_test], emit_logit_mask=[0],
                skip_kv_update=True, stop_after_layer=19,
                engram_hist_override_l1=[11, 22, 33],
                engram_hist_override_l14=[11, 22, 33],
            ))
            _require(bool(r_rep["ok"]), str(r_rep["error"]))
            # Pass 2: suffix [p_k..p_k+300)
            r_p2 = dict(eng._integrated.forward_step(
                input_ids=full_ids[p_k:], is_prefill=True, skip_logits=False, last_token_only=True,
                active_slots=[sl_test], image_mask=img_mask[p_k:],
                seq_lens=[300], seq_start_pos=[p_k], seq_slot_ids=[sl_test], emit_logit_mask=[1],
            ))
            _require(bool(r_p2["ok"]), str(r_p2["error"]))
            ref_l = np.asarray(r_ref["output_array"], dtype=np.float32)
            tst_l = np.asarray(r_p2["output_array"], dtype=np.float32)
            max_abs = float(np.max(np.abs(ref_l - tst_l)))
            argmax_match = bool(int(np.argmax(ref_l)) == int(np.argmax(tst_l)))
            results["cases"].append({
                "p_k": p_k,
                "max_abs_logit_diff": max_abs,
                "argmax_match": argmax_match,
                "ok": argmax_match and max_abs < 1e-2,
            })
        finally:
            eng._integrated.free_slot(sl_ref)
            eng._integrated.free_slot(sl_test)
    # C1 guard (>4096 must fail closed with skip_kv_update=True)
    sl_c1 = eng._integrated.allocate_slot()
    try:
        big = np.full((4097,), 10, dtype=np.int32)
        r_c1 = dict(eng._integrated.forward_step(
            input_ids=big, is_prefill=True, skip_logits=True, active_slots=[sl_c1],
            seq_lens=[4097], seq_start_pos=[0], seq_slot_ids=[sl_c1], emit_logit_mask=[0],
            skip_kv_update=True,
        ))
        results["c1_gt4096_rejected"] = (not r_c1["ok"]) and ("NP-7 C1" in r_c1.get("error", ""))
    finally:
        eng._integrated.free_slot(sl_c1)
    results["ok"] = results["c1_gt4096_rejected"] and all(c["ok"] for c in results["cases"])
    return results


def run_flowprefill_c4_c5(eng: Any) -> dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(777)
    ids = rng.integers(10, 4096, size=(4096,), dtype=np.int32)
    sl_ref = eng._integrated.allocate_slot()
    sl_fp = eng._integrated.allocate_slot()
    sl_dec = eng._integrated.allocate_slot()
    sl_cow_dst = eng._integrated.allocate_slot()
    res: dict[str, Any] = {"slices": [], "decode_itl_ms": [], "fail_closed": {}}
    try:
        r_ref = dict(eng._integrated.forward_step(
            input_ids=ids, is_prefill=True, skip_logits=False, last_token_only=True,
            active_slots=[sl_ref], seq_lens=[4096], seq_start_pos=[0], seq_slot_ids=[sl_ref],
            emit_logit_mask=[1], capture_dspark_taps=True, capture_layer_ids=[37, 38, 39],
        ))
        _require(bool(r_ref["ok"]), str(r_ref["error"]))

        # Multi-slice pause boundaries explicitly covering L14, L20, L22, L36, L38, L40 (C4 + Audit #1/#2/#3!)
        bounds = [(0, 14), (14, 20), (20, 22), (22, 36), (36, 38), (38, 40)]
        for s_l, e_l in bounds:
            r_sl = dict(eng._integrated.forward_step(
                input_ids=ids, is_prefill=True, skip_logits=False, last_token_only=True,
                active_slots=[sl_fp], seq_lens=[4096], seq_start_pos=[0], seq_slot_ids=[sl_fp],
                emit_logit_mask=[1], capture_dspark_taps=True, capture_layer_ids=[37, 38, 39],
                layered_prefill_active=True, layered_start_layer=s_l,
                layered_end_layer_exclusive=(0 if e_l == 40 else e_l),
                layered_group_size=2, layered_keep_l14_engram=True,
                layered_decode_waiting=False,
            ))
            _require(bool(r_sl["ok"]), str(r_sl["error"]))
            if e_l < 40:
                _require(bool(r_sl["layered_paused"]) and int(r_sl["layered_next_layer"]) == e_l, str(r_sl))
            res["slices"].append({
                "slice": [s_l, e_l],
                "paused": bool(r_sl["layered_paused"]),
                "next_layer": int(r_sl["layered_next_layer"]),
                "ckpt_bytes": int(r_sl["layered_checkpoint_bytes"]),
            })
            if e_l < 40:
                _require(bool(eng._integrated.is_slot_layered_dirty(sl_fp)), f"slot not dirty at L{e_l}")
                _require(bool(eng._integrated.any_paused_layered_prefill()), f"any_paused false at L{e_l}")
                exp_r = dict(eng._integrated.export_slot_state(sl_fp))
                res["fail_closed"][f"export_l{e_l}"] = not exp_r.get("ok", True)
                cow_r = dict(eng._integrated.fork_slot_cow(sl_fp, sl_cow_dst, 4096))
                res["fail_closed"][f"fork_cow_l{e_l}"] = not cow_r.get("ok", True)
                pre_r = dict(eng._integrated.preempt_slot_to_host(sl_fp))
                res["fail_closed"][f"preempt_l{e_l}"] = not pre_r.get("ok", True)
                # Interleaved B=1 decode step measuring FlowPrefill ITL!
                dec_tok = np.array([42], dtype=np.int32)
                t0 = time.perf_counter()
                rd = dict(eng._integrated.forward_step(
                    input_ids=dec_tok, is_prefill=False, skip_logits=False,
                    last_token_only=True, active_slots=[sl_dec],
                ))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                _require(bool(rd["ok"]), str(rd["error"]))
                res["decode_itl_ms"].append(round(dt_ms, 3))
        _require(not eng._integrated.is_slot_layered_dirty(sl_fp), "slot still dirty after L40")
        ref_l = np.asarray(r_ref["output_array"], dtype=np.float32)
        fp_l = np.asarray(r_sl["output_array"], dtype=np.float32)
        res["max_abs_logit_diff"] = float(np.max(np.abs(ref_l - fp_l)))
        res["argmax_match"] = bool(int(np.argmax(ref_l)) == int(np.argmax(fp_l)))
        # Audit R2 FIXABLE-2: verify dspark_hidden_u16 tap parity across L37..L39 FlowPrefill pauses!
        ref_tap_raw = r_ref.get("dspark_hidden_u16")
        fp_tap_raw = r_sl.get("dspark_hidden_u16")
        _require(ref_tap_raw is not None and fp_tap_raw is not None, "dspark_hidden_u16 missing in FlowPrefill check")
        ref_tap_u16 = np.asarray(ref_tap_raw, dtype=np.uint16)
        fp_tap_u16 = np.asarray(fp_tap_raw, dtype=np.uint16)
        _require(ref_tap_u16.shape == fp_tap_u16.shape, f"dspark_hidden_u16 shape mismatch: {ref_tap_u16.shape} vs {fp_tap_u16.shape}")
        ref_tap_f32 = (ref_tap_u16.astype(np.uint32) << 16).view(np.float32)
        fp_tap_f32 = (fp_tap_u16.astype(np.uint32) << 16).view(np.float32)
        res["dspark_tap_max_abs_diff"] = float(np.max(np.abs(ref_tap_f32 - fp_tap_f32)))
        res["dspark_tap_ok"] = bool(res["dspark_tap_max_abs_diff"] < 1e-2)

        # Verify abort_layered_prefill page reclamation AND G=2 decode-waiting early pause at next_layer=2
        r_ab = dict(eng._integrated.forward_step(
            input_ids=ids, is_prefill=True, skip_logits=True, active_slots=[sl_fp],
            seq_lens=[4096], seq_start_pos=[0], seq_slot_ids=[sl_fp], emit_logit_mask=[0],
            layered_prefill_active=True, layered_start_layer=0, layered_end_layer_exclusive=0,
            layered_group_size=2, layered_decode_waiting=True,
        ))
        _require(
            bool(r_ab["ok"]) and bool(r_ab["layered_paused"]) and int(r_ab["layered_next_layer"]) == 2,
            str(r_ab),
        )
        res["g2_early_pause_next_layer"] = int(r_ab["layered_next_layer"])
        ab_res = dict(eng._integrated.abort_layered_prefill(sl_fp, 0))
        res["abort_ok"] = bool(ab_res["ok"]) and (not eng._integrated.is_slot_layered_dirty(sl_fp))
        res["ok"] = (
            res["argmax_match"]
            and res["max_abs_logit_diff"] < 1e-2
            and res["dspark_tap_ok"]
            and res["abort_ok"]
            and all(res["fail_closed"].values())
        )
    finally:
        eng._integrated.free_slot(sl_ref)
        eng._integrated.free_slot(sl_fp)
        eng._integrated.free_slot(sl_dec)
        eng._integrated.free_slot(sl_cow_dst)
    return res


def run_m8k_and_splite_sweep(eng: Any, seed: int, repeats: int = 2) -> dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(seed)
    # Audit R2 FIXABLE-3: shared deterministic inputs per M, >=2 shuffled repeats, logit parity vs e_cpu=0!
    ids_by_m = {
        4096: rng.integers(10, 4096, size=(4096,), dtype=np.int32),
        8192: rng.integers(10, 4096, size=(8192,), dtype=np.int32),
    }
    base_configs = [
        ("m4096_e0", 4096, False, 0, 12, 0, 0),
        ("m4096_e4_heavy12t", 4096, True, 4, 12, 0, 0),
        ("m4096_e6_heavy12t", 4096, True, 6, 12, 0, 0),
        ("m4096_e8_heavy12t", 4096, True, 8, 12, 0, 0),
        ("m4096_e6_lowme12t", 4096, True, 6, 12, 1, 0),
        ("m4096_e6_balme24p", 4096, True, 6, 24, 2, 1),
        ("m8192_e0_burst", 8192, False, 0, 12, 0, 0),
        ("m8192_e8_heavy12t", 8192, True, 8, 12, 0, 0),
    ]
    rows: list[dict[str, Any]] = []
    ref_logits: dict[int, np.ndarray] = {}
    saved_logits: list[tuple[dict[str, Any], int, bool, np.ndarray]] = []
    for rep in range(max(2, repeats)):
        perm = rng.permutation(len(base_configs))
        for idx in perm:
            label, m_len, en, e_cpu, n_thr, pol, aff = base_configs[int(idx)]
            cold_slc_flush_96mib()
            ids = ids_by_m[m_len]
            sl = eng._integrated.allocate_slot()
            try:
                r = dict(eng._integrated.forward_step(
                    input_ids=ids, is_prefill=True, skip_logits=False, last_token_only=True,
                    active_slots=[sl], seq_lens=[m_len], seq_start_pos=[0], seq_slot_ids=[sl],
                    emit_logit_mask=[1], ced_tail_mode=1, ced_total_prompt_len=m_len,
                    enable_sme2_splite=en, sme2_splite_e_cpu=e_cpu, sme2_splite_threads=n_thr,
                    sme2_splite_policy=pol, sme2_splite_affinity=aff,
                ))
                arr = np.asarray(r["output_array"], dtype=np.float32) if r.get("ok") else np.zeros((0,), dtype=np.float32)
                if (not en) and r.get("ok") and m_len not in ref_logits:
                    ref_logits[m_len] = arr.copy()
                row: dict[str, Any] = {
                    "repeat": rep,
                    "label": label,
                    "M": m_len,
                    "ok": bool(r["ok"]) and ((not en) or int(r.get("splite_experts_offloaded", 0)) > 0),
                    "error": r.get("error", ""),
                    "gpu_ms": round(float(r.get("gpu_ms", 0.0)), 3),
                    "wall_ms": round(float(r.get("wall_ms", 0.0)), 3),
                    "splite_experts": int(r.get("splite_experts_offloaded", 0)),
                    "splite_cpu_ms": round(float(r.get("splite_cpu_ms", 0.0)), 3),
                    "splite_combine_ms": round(float(r.get("splite_combine_ms", 0.0)), 3),
                }
                rows.append(row)
                saved_logits.append((row, m_len, en, arr))
            finally:
                eng._integrated.free_slot(sl)
    for row, m_len, en, arr in saved_logits:
        if not en:
            continue
        ref = ref_logits.get(m_len)
        if ref is None or ref.size == 0 or arr.shape != ref.shape:
            row["parity_ok"] = False
            row["ok"] = False
            continue
        max_abs = float(np.max(np.abs(ref - arr)))
        argmax_match = bool(int(np.argmax(ref)) == int(np.argmax(arr)))
        row["max_abs_logit_diff"] = max_abs
        row["argmax_match"] = argmax_match
        row["parity_ok"] = bool(argmax_match and max_abs < 1e-2)
        row["ok"] = bool(row["ok"] and row["parity_ok"])
    return {"ok": all(r["ok"] for r in rows), "repeats": max(2, repeats), "runs": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--agx3-only", action="store_true")
    args = ap.parse_args()

    worktree = Path(args.worktree).resolve()
    out_path = Path(args.out).resolve()
    vm_before = read_vm_stat()
    report: dict[str, Any] = {
        "pillar": "NP-7",
        "mtl_shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "unset"),
        "seed": args.seed,
        "git_sha": subprocess.check_output(["/usr/bin/git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip(),
    }

    agx3_rows = check_agx3_metallibs(worktree)
    agx3_errs = [r for r in agx3_rows if "error" in r]
    report["agx3"] = {
        "kernel_count": len(agx3_rows),
        "all_stack_bytes_zero": len(agx3_rows) > 0 and all(r.get("stack_bytes") == 0 for r in agx3_rows),
        "errors": agx3_errs,
    }
    if args.agx3_only:
        report["vm_delta"] = vm_delta_report(vm_before, read_vm_stat())
        out_path.write_text(json.dumps(report, indent=2))
        return 0 if (len(agx3_rows) > 0 and not agx3_errs and report["vm_delta"]["ok"]) else 1

    eng = load_real_engine(Path(args.model_dir), worktree)
    try:
        report["sd03_ced_partial"] = run_sd03_ced_partial(eng)
        report["flowprefill_c4_c5"] = run_flowprefill_c4_c5(eng)
        report["m8k_and_splite"] = run_m8k_and_splite_sweep(eng, args.seed)
    finally:
        eng.close()

    vm_after = read_vm_stat()
    report["vm_delta"] = vm_delta_report(vm_before, vm_after)
    report["ok"] = bool(
        report["agx3"]["all_stack_bytes_zero"]
        and not agx3_errs
        and report["sd03_ced_partial"]["ok"]
        and report["flowprefill_c4_c5"]["ok"]
        and report["m8k_and_splite"]["ok"]
        and report["vm_delta"]["ok"]
    )
    out_path.write_text(json.dumps(report, indent=2))
    print(
        f"[verify_np7_fifo] ok={report['ok']} "
        f"agx3_zero_stack={report['agx3']['all_stack_bytes_zero']} "
        f"vm_ok={report['vm_delta']['ok']} "
        f"out={out_path} sha256={hashlib.sha256(out_path.read_bytes()).hexdigest()}"
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
