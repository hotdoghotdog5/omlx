#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""FIFO GPU Silicon Verification Script for Track B Pillar TB-1.

Verifies `--opt-in-moe-k5-unnorm` on real
DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp checkpoint weights (~28 GiB wired for
4 layers + SplitZip-12b head/embed + Engram disk-stream):
  1. Single-Layer Exact Router Parity (`max_layers=1`, B=1/8/32):
     - Covers BOTH `encode_gate_stage_b_mtl4` (B=1) and `encode_gate_fp32_mtl4` (B=8,32), both dispatching `p8_gate_fp32_topk`.
     - Proves `idx5 == idx6[:, :5]` (0 mismatches) and
       `max_abs(wt5 - wt6[:, :5]) <= 1e-6` (exact un-renormalized k=6 mass).
  2. Track A Default Bit-Exact Identity (`opt_in_moe_k5_unnorm=False`):
     - `moe_topk_applied == 6` across B=1 and B=8 decode.
     - Bit-exact `0.000000e+00` logit & `0.000000` nat KL identity when
       `opt_in_moe_k5_specdec=True` is passed with master OFF (fail-closed!).
  3. Multi-Layer Track B Routing & SpecDec/Prefill Gating:
     - `moe_topk_applied == 5` on B=1, B=8, B=32 R=1 decode (`M_slots = M * 5`).
     - Live `gate_topk_idx`/`gate_topk_wt` finite, distinct, in `[0, n_experts)`,
       with `sum(wt6) == route_scale` and `sum(wt5) < route_scale`.
     - `is_verify=True` stays `6` with `opt_in_moe_k5_specdec=False`, switches to
       `5` ONLY with `opt_in_moe_k5_specdec=True`; pure prefill stays `6`.
  4. Randomized Interleaved Cold-SLC A/B Timing (`k=6` vs `k=5` unnorm) at
     B=1, B=8, B=32 with >= 96 MiB RMW cold-SLC flush and `vm_stat`
     `pageouts_delta == 0` & `swapouts_delta == 0`.

Phase A (`--cpu-verify-only`): 100% pure-CPU self-test (ZERO Metal GPU access).
Phase B (FIFO GPU slot):
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh tb1-gpu-verify -- \\
    env MTL_SHADER_VALIDATION=0 \\
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python \\
      formal/silicon/verify_tb1_opt_in_moe_k5.py \\
      --max-layers 4 --reps 5 --out-json artifacts/tb1_gpu_verify_val0.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CKPT_DIR = "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"


def _require(cond: bool, msg: str) -> None:
    """Fail-closed check active even under `python -O` (no bare assert)."""
    if not cond:
        raise RuntimeError(msg)


def load_checkpoint_routing_meta(model_path: str | pathlib.Path) -> dict[str, Any]:
    """Read real routing metadata from checkpoint config.json (no hardcoding)."""
    cfg_path = pathlib.Path(model_path) / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw.get("text_config", raw)
    return {
        "n_routed_experts": int(tc["n_routed_experts"]),
        "num_experts_per_tok": int(tc["num_experts_per_tok"]),
        "routed_scaling_factor": float(tc["routed_scaling_factor"]),
        "norm_topk_prob": bool(tc.get("norm_topk_prob", True)),
        "vocab_size": int(tc.get("vocab_size", 129280)),
    }


def read_vm_stat() -> dict[str, int]:
    """Parse macOS vm_stat counters (pure CPU, no GPU)."""
    vm_stat_bin = shutil.which("vm_stat") or "/usr/bin/vm_stat"
    out = subprocess.check_output([vm_stat_bin], text=True)
    page_size = 16384
    stats: dict[str, int] = {}
    for line in out.splitlines():
        if "page size of" in line:
            toks = line.split("page size of", 1)[1].split()
            if toks and toks[0].isdigit():
                page_size = int(toks[0])
        elif ":" in line:
            k, v = line.split(":", 1)
            val_str = v.strip().rstrip(".")
            if val_str.isdigit():
                stats[k.strip()] = int(val_str)
    stats["page_size"] = page_size
    for req_key in ("Pageouts", "Swapouts", "Pages occupied by compressor"):
        _require(
            req_key in stats,
            f"vm_stat output missing required counter: {req_key!r}",
        )
    return stats


def exact_float64_kl_nats(
    logits_ref: np.ndarray,
    logits_var: np.ndarray,
) -> tuple[float, float, float]:
    """Return (fwd_kl_mean_nats, rev_kl_mean_nats, max_abs_diff) in float64."""
    r = np.asarray(logits_ref, dtype=np.float64)
    v = np.asarray(logits_var, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
        v = v[None, :]
    max_abs = float(np.max(np.abs(r - v)))
    if max_abs == 0.0:
        return 0.0, 0.0, 0.0
    rm = r - np.max(r, axis=-1, keepdims=True)
    vm = v - np.max(v, axis=-1, keepdims=True)
    log_p = rm - np.log(np.sum(np.exp(rm), axis=-1, keepdims=True))
    log_q = vm - np.log(np.sum(np.exp(vm), axis=-1, keepdims=True))
    p = np.exp(log_p)
    q = np.exp(log_q)
    fwd = float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))
    rev = float(np.mean(np.sum(q * (log_q - log_p), axis=-1)))
    return max(0.0, fwd), max(0.0, rev), max_abs


def cold_slc_flush_cpu(flush_buf: np.ndarray) -> int:
    """Read-mutate-write >= 96 MiB buffer to evict SLC before timed trials."""
    flush_buf ^= np.uint8(0x5A)
    return int(flush_buf[0]) ^ int(flush_buf[-1])


def _reset_slots(integ: Any, slots: list[int], bsz: int) -> None:
    for s in slots[:bsz]:
        integ.reset_slot(int(s))


def _check_single_layer_exact_router(
    integ: Any,
    slots: list[int],
    seed_toks: np.ndarray,
    routing_meta: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact idx5 == idx6[:, :5] & wt5 == wt6[:, :5] on layer 0."""
    n_exp = int(routing_meta["n_routed_experts"])
    r_scale = float(routing_meta["routed_scaling_factor"])
    out: dict[str, Any] = {}
    for bsz in (1, 8, 32):
        _reset_slots(integ, slots, bsz)
        r6 = dict(
            integ.forward_step(
                input_ids=seed_toks[:bsz, 0].tolist(),
                is_prefill=False,
                active_slots=slots[:bsz],
                opt_in_moe_k5_unnorm=False,
            )
        )
        _require(bool(r6["ok"]) and int(r6["moe_topk_applied"]) == 6, f"L0 k6: {r6}")
        idx6 = (
            np.frombuffer(
                integ.read_scratch_bytes("gate_topk_idx", 0, bsz * 6 * 4),
                dtype=np.int32,
            )
            .reshape(bsz, 6)
            .copy()
        )
        wt6 = (
            np.frombuffer(
                integ.read_scratch_bytes("gate_topk_wt", 0, bsz * 6 * 4),
                dtype=np.float32,
            )
            .reshape(bsz, 6)
            .copy()
        )

        _reset_slots(integ, slots, bsz)
        r5 = dict(
            integ.forward_step(
                input_ids=seed_toks[:bsz, 0].tolist(),
                is_prefill=False,
                active_slots=slots[:bsz],
                opt_in_moe_k5_unnorm=True,
                opt_in_moe_k5_specdec=False,
            )
        )
        _require(bool(r5["ok"]) and int(r5["moe_topk_applied"]) == 5, f"L0 k5: {r5}")
        idx5 = (
            np.frombuffer(
                integ.read_scratch_bytes("gate_topk_idx", 0, bsz * 5 * 4),
                dtype=np.int32,
            )
            .reshape(bsz, 5)
            .copy()
        )
        wt5 = (
            np.frombuffer(
                integ.read_scratch_bytes("gate_topk_wt", 0, bsz * 5 * 4),
                dtype=np.float32,
            )
            .reshape(bsz, 5)
            .copy()
        )

        _require(bool(np.all((idx5 >= 0) & (idx5 < n_exp))), f"OOB id at B={bsz}")
        _require(
            bool(np.array_equal(idx5, idx6[:, :5])),
            f"Layer-0 top-5 index mismatch at B={bsz}: {idx5[0]} vs {idx6[0, :5]}",
        )
        wt_max_err = float(np.max(np.abs(wt5 - wt6[:, :5])))
        _require(
            wt_max_err <= 1e-6,
            f"Layer-0 unnorm weight mismatch at B={bsz}: max_err={wt_max_err}",
        )
        wt5_sums = np.sum(wt5, axis=-1)
        _require(
            bool(np.all(wt5_sums <= r_scale + 1e-6)),
            f"Layer-0 k=5 sum must be <= {r_scale} + 1e-6, got {wt5_sums[:4]}",
        )
        dropped_mask = wt6[:, 5] > 1e-6
        dropped_rows = int(np.sum(dropped_mask))
        _require(
            dropped_rows > 0,
            f"Layer-0 non-vacuous check failed: zero rows had wt6[:, 5] > 1e-6 at B={bsz}",
        )
        _require(
            bool(np.all(wt5_sums[dropped_mask] < r_scale)),
            f"Layer-0 k=5 sum must be < {r_scale} on rows with wt6[:, 5] > 1e-6",
        )
        out[f"B{bsz}"] = {
            "exact_top5_idx_match": True,
            "wt_max_abs_err": wt_max_err,
            "wt5_unnorm_sum_mean": round(float(np.mean(wt5_sums)), 6),
            "dropped_mass_rows": dropped_rows,
        }
    return out


def run_cpu_verify_only(
    out_json: pathlib.Path | None,
    model_path: str = CKPT_DIR,
) -> int:
    """Phase A pure-CPU self-test (ZERO Metal GPU/ANE access)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 2.0, size=(8, 128)).astype(np.float32)
    fk0, rk0, ma0 = exact_float64_kl_nats(ref, ref.copy())
    _require(fk0 == 0.0 and rk0 == 0.0 and ma0 == 0.0, "KL identity failed")

    var = ref + rng.normal(0.0, 0.05, size=ref.shape).astype(np.float32)
    fk1, rk1, ma1 = exact_float64_kl_nats(ref, var)
    _require(fk1 > 0.0 and rk1 > 0.0 and ma1 > 0.0, "KL perturbation failed")

    vm = read_vm_stat()
    _require(vm.get("page_size", 0) >= 4096, f"Bad page_size: {vm}")

    tiny_buf = np.zeros(1024, dtype=np.uint8)
    _require(cold_slc_flush_cpu(tiny_buf) == 0, "Cold SLC XOR parity failed")

    routing_meta: dict[str, Any] | None = None
    if (pathlib.Path(model_path) / "config.json").is_file():
        routing_meta = load_checkpoint_routing_meta(model_path)
        _require(routing_meta["num_experts_per_tok"] == 6, f"Meta: {routing_meta}")

    from omlx.patches.deepseek_v41 import metal41_engine

    ext_checked = False
    if metal41_engine.find_extension_binary() is not None:
        ext = metal41_engine.load_v41_metal41_extension()
        if hasattr(ext, "resolve_moe_topk_routing"):
            cases = [
                ((6, False, False, False, False), 6),
                ((6, False, False, True, False), 5),
                ((6, False, True, True, False), 6),
                ((6, False, True, True, True), 5),
                ((6, True, True, True, False), 6),
                ((6, True, True, True, True), 5),
                ((6, True, False, True, True), 6),
            ]
            for c_args, expected in cases:
                got = ext.resolve_moe_topk_routing(*c_args)["emit_topk"]
                _require(got == expected, f"{c_args} -> {got} != {expected}")
            ext_checked = True

    payload = {
        "script": "verify_tb1_opt_in_moe_k5",
        "mode": "cpu_verify_only",
        "ok": True,
        "ext_resolve_checked": ext_checked,
        "routing_meta": routing_meta,
        "kl_identity_nats": fk0,
        "kl_perturbed_nats": round(fk1, 6),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def verify_p8_gate_agx3_zero_spill() -> dict[str, Any]:
    """Verify AGX3 stack_bytes == 0 and tgmem_bytes <= 16384 for p8_gate_fp32_topk.

    Uses formal/silicon/check_applegpu_nt.py inside an isolated /tmp directory so
    APPLEGPU_NT_REPORT.md is never modified. Runs only during live Phase B GPU runs.
    """
    import importlib.util

    checker_path = REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"
    spec = importlib.util.spec_from_file_location("_tb1_check_applegpu_nt", checker_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {checker_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_tb1_check_applegpu_nt"] = mod
    spec.loader.exec_module(mod)

    tc_bin = mod.find_metal_toolchain_bin()
    shader_path = (
        REPO_ROOT
        / "omlx"
        / "native"
        / "deepseek_v41_metal41"
        / "shaders"
        / "p8_mhc_gate_w0p3v2.metal"
    )
    with tempfile.TemporaryDirectory(prefix="tb1_agx3_") as td:
        tmp_dir = pathlib.Path(td)
        ba_helper = mod.build_ba_helper(tmp_dir)
        stats = mod.compile_and_analyze_shader(tc_bin, ba_helper, shader_path, tmp_dir)

    gate_stats = [s for s in stats if s.name == "p8_gate_fp32_topk"]
    _require(len(gate_stats) == 1, f"Expected 1 p8_gate_fp32_topk entry, got {gate_stats}")
    gs = gate_stats[0]
    _require(gs.gpr >= 0, f"p8_gate_fp32_topk failed AGX3 lowering: {gs}")
    _require(
        gs.stack_bytes == 0,
        f"AGX3 register spill detected in p8_gate_fp32_topk: stack_bytes={gs.stack_bytes}",
    )
    _require(
        gs.tgmem_bytes <= 16384,
        f"p8_gate_fp32_topk tgmem_bytes={gs.tgmem_bytes} exceeds 16384B shader validation cap",
    )
    _require(
        gs.text_bytes > 128,
        f"p8_gate_fp32_topk text_bytes={gs.text_bytes} looks like a dead stub",
    )
    return {
        "shader": gs.shader,
        "name": gs.name,
        "gpr": int(gs.gpr),
        "ureg": int(gs.ureg),
        "stack_bytes": int(gs.stack_bytes),
        "tgmem_bytes": int(gs.tgmem_bytes),
        "text_bytes": int(gs.text_bytes),
        "note": gs.note,
    }


def run_gpu_verify(
    args: argparse.Namespace,
    *,
    engine_cls: Any = None,
    agx3_verifier: Any = None,
    flush_bytes: int = 96 * 1024 * 1024,
) -> int:
    """Phase B live M5 Ultra verification (run inside run_exclusive.sh FIFO)."""
    is_live_engine = engine_cls is None
    if is_live_engine:
        from omlx.patches.deepseek_v41 import metal41_engine

        engine_cls = metal41_engine.DeepSeekV41Metal41Engine

    agx3_p8_gate_stats: dict[str, Any] | None = None
    eff_agx3_verifier = agx3_verifier if agx3_verifier is not None else (
        verify_p8_gate_agx3_zero_spill if is_live_engine else None
    )
    if eff_agx3_verifier is not None:
        agx3_p8_gate_stats = dict(eff_agx3_verifier())
        _require(
            int(agx3_p8_gate_stats["stack_bytes"]) == 0,
            f"AGX3 stack_bytes != 0 for p8_gate_fp32_topk: {agx3_p8_gate_stats}",
        )
        _require(
            int(agx3_p8_gate_stats["tgmem_bytes"]) <= 16384,
            f"AGX3 tgmem_bytes > 16384 for p8_gate_fp32_topk: {agx3_p8_gate_stats}",
        )

    routing_meta = load_checkpoint_routing_meta(args.model_path)
    n_exp = int(routing_meta["n_routed_experts"])
    r_scale = float(routing_meta["routed_scaling_factor"])
    vocab_size = int(routing_meta["vocab_size"])

    vm_before = read_vm_stat()
    t_start = time.perf_counter()
    rng = np.random.default_rng(20261225)
    seed_toks = rng.integers(100, min(50000, vocab_size), size=(32, 4), dtype=np.int32)

    # 1. Exact single-layer (max_layers=1) router parity across B=1, 8, 32
    l0_exact: dict[str, Any] = {}
    if int(args.max_layers) > 1:
        eng_l0 = engine_cls(engram_posture="disk_stream")
        try:
            eng_l0.load_checkpoint_option_a(
                args.model_path,
                promote_engram_to_ram=False,
                max_layers=1,
                load_dspark_mtp=False,
            )
            integ_l0 = eng_l0._integrated
            _require(integ_l0 is not None and integ_l0.is_ready(), "L0 not ready")
            slots_l0: list[int] = []
            try:
                slots_l0 = [integ_l0.allocate_slot() for _ in range(32)]
                _require(all(s >= 0 for s in slots_l0), "L0 slot alloc failed")
                l0_exact = _check_single_layer_exact_router(
                    integ_l0, slots_l0, seed_toks, routing_meta
                )
            finally:
                for s in slots_l0:
                    if s >= 0:
                        integ_l0.free_slot(int(s))
        finally:
            eng_l0.close()

    # 2. Multi-layer Track A default identity, TB-1 routing, gating & cold-SLC A/B
    eng = engine_cls(engram_posture="disk_stream")
    try:
        load_res = eng.load_checkpoint_option_a(
            args.model_path,
            promote_engram_to_ram=False,
            max_layers=int(args.max_layers),
            load_dspark_mtp=bool(getattr(args, "load_dspark_mtp", False)),
        )
        integ = eng._integrated
        _require(integ is not None and integ.is_ready(), "Engine not ready")
        _require(integ.opt_in_moe_k5_unnorm_enabled() is False, "Default ON!")
        _require(integ.opt_in_moe_k5_specdec_enabled() is False, "SD default ON!")

        slots: list[int] = []
        try:
            slots = [integ.allocate_slot() for _ in range(32)]
            _require(all(s >= 0 for s in slots), "Slot alloc failed")

            if int(args.max_layers) == 1:
                l0_exact = _check_single_layer_exact_router(
                    integ, slots, seed_toks, routing_meta
                )

            # 2a. Track A bit-exact identity when opt_in_moe_k5_unnorm=False
            track_a_checks: dict[str, Any] = {}
            baseline_b1_logits: np.ndarray | None = None
            for bsz in (1, 8):
                _reset_slots(integ, slots, bsz)
                r_def = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:bsz, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:bsz],
                        opt_in_moe_k5_unnorm=False,
                        opt_in_moe_k5_specdec=False,
                    )
                )
                _require(
                    bool(r_def["ok"]) and int(r_def["moe_topk_applied"]) == 6,
                    f"default decode failed: {r_def}",
                )
                logits_def = np.asarray(r_def["output_array"], dtype=np.float32).copy()
                if bsz == 1:
                    baseline_b1_logits = logits_def.copy()

                _reset_slots(integ, slots, bsz)
                r_fc = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:bsz, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:bsz],
                        opt_in_moe_k5_unnorm=False,
                        opt_in_moe_k5_specdec=True,
                    )
                )
                _require(
                    bool(r_fc["ok"]) and int(r_fc["moe_topk_applied"]) == 6,
                    f"{r_fc}",
                )
                logits_fc = np.asarray(r_fc["output_array"], dtype=np.float32).copy()

                fk, rk, ma = exact_float64_kl_nats(logits_def, logits_fc)
                bit_diffs = int(
                    np.sum(logits_def.view(np.uint32) != logits_fc.view(np.uint32))
                )
                _require(
                    bit_diffs == 0 and fk == 0.0 and rk == 0.0 and ma == 0.0,
                    f"Track A drift at B={bsz}: bit_diffs={bit_diffs}, kl={fk}",
                )
                track_a_checks[f"B{bsz}"] = {
                    "moe_topk_applied": 6,
                    "bit_diffs": bit_diffs,
                    "fwd_kl_nats": fk,
                    "max_abs_diff": ma,
                }

            # 2b. Final-layer router sanity & KL vs k=6 across B=1, 8, 32
            router_checks: dict[str, Any] = {}
            for bsz in (1, 8, 32):
                _reset_slots(integ, slots, bsz)
                r6 = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:bsz, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:bsz],
                        opt_in_moe_k5_unnorm=False,
                    )
                )
                _require(bool(r6["ok"]) and int(r6["moe_topk_applied"]) == 6, f"{r6}")
                wt6 = (
                    np.frombuffer(
                        integ.read_scratch_bytes("gate_topk_wt", 0, bsz * 6 * 4),
                        dtype=np.float32,
                    )
                    .reshape(bsz, 6)
                    .copy()
                )

                _reset_slots(integ, slots, bsz)
                r5 = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:bsz, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:bsz],
                        opt_in_moe_k5_unnorm=True,
                        opt_in_moe_k5_specdec=False,
                    )
                )
                _require(bool(r5["ok"]) and int(r5["moe_topk_applied"]) == 5, f"{r5}")
                idx5 = (
                    np.frombuffer(
                        integ.read_scratch_bytes("gate_topk_idx", 0, bsz * 5 * 4),
                        dtype=np.int32,
                    )
                    .reshape(bsz, 5)
                    .copy()
                )
                wt5 = (
                    np.frombuffer(
                        integ.read_scratch_bytes("gate_topk_wt", 0, bsz * 5 * 4),
                        dtype=np.float32,
                    )
                    .reshape(bsz, 5)
                    .copy()
                )

                _require(bool(np.all((idx5 >= 0) & (idx5 < n_exp))), f"OOB id at B={bsz}")
                _require(
                    bool(np.all(np.isfinite(wt5)) and np.all(wt5 >= 0.0)),
                    f"Invalid wt5 at B={bsz}",
                )
                wt5_sums = np.sum(wt5, axis=-1)
                wt6_sums = np.sum(wt6, axis=-1)
                _require(
                    bool(np.allclose(wt6_sums, r_scale, rtol=1e-4, atol=1e-4)),
                    f"k=6 sum != {r_scale}: {wt6_sums[:4]}",
                )
                _require(
                    bool(np.all(wt5_sums <= r_scale + 1e-6)),
                    f"k=5 unnorm sum must be <= {r_scale} + 1e-6, got {wt5_sums[:4]}",
                )
                dropped_mask = wt6[:, 5] > 1e-6
                dropped_rows = int(np.sum(dropped_mask))
                _require(
                    dropped_rows > 0,
                    f"Non-vacuous check failed: zero rows had wt6[:, 5] > 1e-6 at B={bsz}",
                )
                _require(
                    bool(np.all(wt5_sums[dropped_mask] < r_scale)),
                    f"k=5 sum must be < {r_scale} when wt6[:, 5] > 1e-6 at B={bsz}",
                )
                for r_i in range(bsz):
                    _require(
                        len(set(idx5[r_i].tolist())) == 5,
                        f"Duplicate expert in row {r_i}: {idx5[r_i]}",
                    )

                logits6 = np.asarray(r6["output_array"], dtype=np.float32)
                logits5 = np.asarray(r5["output_array"], dtype=np.float32)
                _require(bool(np.all(np.isfinite(logits5))), f"Non-finite k5 at B={bsz}")
                fk5, _, ma5 = exact_float64_kl_nats(logits6, logits5)
                router_checks[f"B{bsz}"] = {
                    "moe_topk_applied": 5,
                    "M_slots": bsz * 5,
                    "wt6_sum_mean": round(float(np.mean(wt6_sums)), 6),
                    "wt5_unnorm_sum_mean": round(float(np.mean(wt5_sums)), 6),
                    "wt5_unnorm_sum_max": round(float(np.max(wt5_sums)), 6),
                    "dropped_mass_rows": dropped_rows,
                    "fwd_kl_vs_k6_nats": round(fk5, 6),
                    "max_abs_logit_diff": round(ma5, 6),
                    "all_finite_distinct": True,
                }

            # 2c. SpecDec secondary opt-in gate + pure prefill isolation
            _reset_slots(integ, slots, 2)
            r_ver_off = dict(
                integ.step_verify_tree_batch(
                    input_ids=[101, 102, 103, 104, 201, 202, 203, 204],
                    seq_lens=[4, 4],
                    seq_start_pos=[0, 0],
                    seq_slot_ids=[slots[0], slots[1]],
                    fused_argmax_lse=False,
                    transactional_verify=True,
                    opt_in_moe_k5_unnorm=True,
                    opt_in_moe_k5_specdec=False,
                )
            )
            _require(
                bool(r_ver_off["ok"]) and int(r_ver_off["moe_topk_applied"]) == 6,
                f"verify off: {r_ver_off}",
            )

            _reset_slots(integ, slots, 2)
            r_ver_on = dict(
                integ.step_verify_tree_batch(
                    input_ids=[101, 102, 103, 104, 201, 202, 203, 204],
                    seq_lens=[4, 4],
                    seq_start_pos=[0, 0],
                    seq_slot_ids=[slots[0], slots[1]],
                    fused_argmax_lse=False,
                    transactional_verify=True,
                    opt_in_moe_k5_unnorm=True,
                    opt_in_moe_k5_specdec=True,
                )
            )
            _require(
                bool(r_ver_on["ok"]) and int(r_ver_on["moe_topk_applied"]) == 5,
                f"verify on: {r_ver_on}",
            )

            _reset_slots(integ, slots, 1)
            r_pf = dict(
                integ.forward_step(
                    input_ids=seed_toks[:16, 0].tolist(),
                    is_prefill=True,
                    seq_lens=[16],
                    seq_start_pos=[0],
                    seq_slot_ids=[slots[0]],
                    opt_in_moe_k5_unnorm=True,
                    opt_in_moe_k5_specdec=True,
                )
            )
            _require(
                bool(r_pf["ok"]) and int(r_pf["moe_topk_applied"]) == 6,
                f"pure prefill: {r_pf}",
            )

            # 2c-ii. Per-request std::optional<bool> Track A override
            _require(baseline_b1_logits is not None, "Missing B=1 baseline logits")
            try:
                integ.configure_opt_in_moe_k5(True, True)
                _reset_slots(integ, slots, 1)
                r_inh = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:1, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:1],
                        opt_in_moe_k5_unnorm=None,
                        opt_in_moe_k5_specdec=None,
                    )
                )
                _require(
                    bool(r_inh["ok"]) and int(r_inh["moe_topk_applied"]) == 5,
                    f"optional inherit failed: {r_inh}",
                )
                _reset_slots(integ, slots, 1)
                r_ovr = dict(
                    integ.forward_step(
                        input_ids=seed_toks[:1, 0].tolist(),
                        is_prefill=False,
                        active_slots=slots[:1],
                        opt_in_moe_k5_unnorm=False,
                        opt_in_moe_k5_specdec=None,
                    )
                )
                _require(
                    bool(r_ovr["ok"]) and int(r_ovr["moe_topk_applied"]) == 6,
                    f"optional Track A override failed: {r_ovr}",
                )
                ovr_logits = np.asarray(r_ovr["output_array"], dtype=np.float32)
                if baseline_b1_logits is None:
                    raise RuntimeError("Missing B=1 baseline logits")
                ovr_bits = int(
                    np.sum(
                        baseline_b1_logits.view(np.uint32)
                        != ovr_logits.view(np.uint32)
                    )
                )
                _require(
                    ovr_bits == 0,
                    f"Per-request False override diverged from Track A: {ovr_bits}",
                )
                _reset_slots(integ, slots, 2)
                r_sd_ovr = dict(
                    integ.step_verify_tree_batch(
                        input_ids=[101, 102, 103, 104, 201, 202, 203, 204],
                        seq_lens=[4, 4],
                        seq_start_pos=[0, 0],
                        seq_slot_ids=[slots[0], slots[1]],
                        fused_argmax_lse=False,
                        transactional_verify=True,
                        opt_in_moe_k5_unnorm=None,
                        opt_in_moe_k5_specdec=False,
                    )
                )
                _require(
                    bool(r_sd_ovr["ok"]) and int(r_sd_ovr["moe_topk_applied"]) == 6,
                    f"optional specdec override failed: {r_sd_ovr}",
                )
                override_checks = {
                    "inherit_engine_on_topk": int(r_inh["moe_topk_applied"]),
                    "request_false_override_topk": int(r_ovr["moe_topk_applied"]),
                    "request_false_bit_diffs_vs_track_a": ovr_bits,
                    "verify_request_specdec_false_override_topk": int(
                        r_sd_ovr["moe_topk_applied"]
                    ),
                }
            finally:
                integ.configure_opt_in_moe_k5(False, False)

            # 2c-iii. step_speculative_verify_and_draft ext_enc4 check
            specdec_draft_checks: dict[str, Any] = {}
            if bool(eng.dspark_has_native_mtp()):
                _reset_slots(integ, slots, 2)
                r_sd_r1 = dict(
                    integ.step_speculative_verify_and_draft(
                        active_slots=slots[:2],
                        draft_tokens=[101, 201],
                        seq_lens=[1, 1],
                        seq_start_pos=[0, 0],
                        k_draft=0,
                        opt_in_moe_k5_unnorm=True,
                        opt_in_moe_k5_specdec=False,
                    )
                )
                _require(
                    bool(r_sd_r1["ok"]) and int(r_sd_r1["moe_topk_applied"]) == 5,
                    f"speculative fast_r1_decode failed: {r_sd_r1}",
                )
                _reset_slots(integ, slots, 2)
                r_sd_r2_off = dict(
                    integ.step_speculative_verify_and_draft(
                        active_slots=slots[:2],
                        draft_tokens=[101, 102, 201, 202],
                        seq_lens=[2, 2],
                        seq_start_pos=[0, 0],
                        k_draft=1,
                        opt_in_moe_k5_unnorm=True,
                        opt_in_moe_k5_specdec=False,
                    )
                )
                _require(
                    bool(r_sd_r2_off["ok"])
                    and int(r_sd_r2_off["moe_topk_applied"]) == 6,
                    f"speculative R>=2 specdec=False failed: {r_sd_r2_off}",
                )
                _reset_slots(integ, slots, 2)
                r_sd_r2_on = dict(
                    integ.step_speculative_verify_and_draft(
                        active_slots=slots[:2],
                        draft_tokens=[101, 102, 201, 202],
                        seq_lens=[2, 2],
                        seq_start_pos=[0, 0],
                        k_draft=1,
                        opt_in_moe_k5_unnorm=True,
                        opt_in_moe_k5_specdec=True,
                    )
                )
                _require(
                    bool(r_sd_r2_on["ok"])
                    and int(r_sd_r2_on["moe_topk_applied"]) == 5,
                    f"speculative R>=2 specdec=True failed: {r_sd_r2_on}",
                )
                specdec_draft_checks = {
                    "dspark_loaded": True,
                    "fast_r1_decode_topk": int(r_sd_r1["moe_topk_applied"]),
                    "r2_specdec_off_topk": int(r_sd_r2_off["moe_topk_applied"]),
                    "r2_specdec_on_topk": int(r_sd_r2_on["moe_topk_applied"]),
                }
            else:
                specdec_draft_checks = {
                    "dspark_loaded": False,
                    "skipped": "dspark_mtp_not_loaded",
                }

            # 2d. Randomized interleaved cold-SLC A/B timing (k=6 vs k=5 unnorm)
            flush_buf = np.zeros(flush_bytes, dtype=np.uint8)
            ab_timings: dict[str, Any] = {}
            for bsz in (1, 8, 32):
                for flag in (False, True):
                    _reset_slots(integ, slots, bsz)
                    rw = dict(
                        integ.forward_step(
                            input_ids=seed_toks[:bsz, 1].tolist(),
                            is_prefill=False,
                            active_slots=slots[:bsz],
                            opt_in_moe_k5_unnorm=flag,
                        )
                    )
                    _require(bool(rw["ok"]), f"warmup failed: {rw}")

                sched = [False] * args.reps + [True] * args.reps
                rng.shuffle(sched)
                ms_k6: list[float] = []
                ms_k5: list[float] = []
                for idx_t, use_k5 in enumerate(sched):
                    _ = cold_slc_flush_cpu(flush_buf)
                    _reset_slots(integ, slots, bsz)
                    rt = dict(
                        integ.forward_step(
                            input_ids=seed_toks[:bsz, idx_t % 4].tolist(),
                            is_prefill=False,
                            active_slots=slots[:bsz],
                            opt_in_moe_k5_unnorm=use_k5,
                        )
                    )
                    want_k = 5 if use_k5 else 6
                    _require(
                        bool(rt["ok"]) and int(rt["moe_topk_applied"]) == want_k,
                        f"timed trial failed: {rt}",
                    )
                    (ms_k5 if use_k5 else ms_k6).append(float(rt["gpu_ms"]))

                med6 = float(np.median(ms_k6))
                med5 = float(np.median(ms_k5))
                ab_timings[f"B{bsz}"] = {
                    "k6_gpu_ms_median": round(med6, 4),
                    "k5_gpu_ms_median": round(med5, 4),
                    "speedup_k5_vs_k6": round(med6 / max(med5, 1e-9), 4),
                    "k6_samples_ms": [round(x, 4) for x in ms_k6],
                    "k5_samples_ms": [round(x, 4) for x in ms_k5],
                }
        finally:
            for s in slots:
                if s >= 0:
                    integ.free_slot(int(s))

        vm_after = read_vm_stat()
        page_sz = int(vm_after["page_size"])
        pageouts_delta = vm_after["Pageouts"] - vm_before["Pageouts"]
        swapouts_delta = vm_after["Swapouts"] - vm_before["Swapouts"]
        comp_before = vm_before["Pages occupied by compressor"]
        comp_after = vm_after["Pages occupied by compressor"]
        comp_abs_gib = (comp_after * page_sz) / float(1 << 30)
        comp_delta_gib = ((comp_after - comp_before) * page_sz) / float(1 << 30)
        _require(
            pageouts_delta == 0
            and swapouts_delta == 0
            and comp_delta_gib <= 2.0
            and comp_abs_gib <= 16.0,
            f"VM safety violation: pageouts={pageouts_delta}, "
            f"swapouts={swapouts_delta}, comp_delta_gib={comp_delta_gib:.3f}, "
            f"comp_abs_gib={comp_abs_gib:.3f}",
        )

        payload = {
            "script": "verify_tb1_opt_in_moe_k5",
            "mode": "gpu_live",
            "shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "0"),
            "max_layers": int(args.max_layers),
            "routing_meta": routing_meta,
            "load_elapsed_ms": round(float(load_res.get("elapsed_ms", 0.0)), 2),
            "total_resident_gib": round(
                float(load_res.get("total_resident_bytes", 0)) / float(1 << 30), 3
            ),
            "single_layer_exact_router": l0_exact,
            "track_a_bit_exact_default": track_a_checks,
            "tb1_router_checks": router_checks,
            "specdec_and_prefill_gating": {
                "verify_k5_specdec_off_topk": int(r_ver_off["moe_topk_applied"]),
                "verify_k5_specdec_on_topk": int(r_ver_on["moe_topk_applied"]),
                "pure_prefill_topk": int(r_pf["moe_topk_applied"]),
            },
            "per_request_optional_overrides": override_checks,
            "specdec_verify_and_draft_checks": specdec_draft_checks,
            "cold_slc_ab_timings": ab_timings,
            "agx3_p8_gate_stats": agx3_p8_gate_stats,
            "vm_stat_deltas": {
                "pageouts_delta": pageouts_delta,
                "swapouts_delta": swapouts_delta,
                "compressor_delta_gib": round(comp_delta_gib, 4),
                "compressor_abs_gib": round(comp_abs_gib, 4),
            },
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "ok": True,
        }
        out_txt = json.dumps(payload, indent=2) + "\n"
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(out_txt, encoding="utf-8")
            sha = hashlib.sha256(out_txt.encode("utf-8")).hexdigest()
            print(f"Wrote {args.out_json} (sha256={sha})")
        print(out_txt)
        return 0
    finally:
        eng.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="TB-1 (--opt-in-moe-k5-unnorm) CPU/GPU verification harness"
    )
    ap.add_argument(
        "--cpu-verify-only",
        action="store_true",
        help="Pure-CPU self-test (ZERO GPU/ANE access)",
    )
    ap.add_argument(
        "--model-path",
        default=CKPT_DIR,
        help="Path to DeepSeek-V4.1 checkpoint",
    )
    ap.add_argument(
        "--max-layers",
        type=int,
        default=4,
        help="Layers to load for small-RAM FIFO GPU gate",
    )
    ap.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Interleaved A/B timing repetitions per batch size",
    )
    ap.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=None,
        help="Optional output JSON receipt path",
    )
    ap.add_argument(
        "--load-dspark-mtp",
        action="store_true",
        help="Load co-resident DSpark MTP to verify step_speculative_verify_and_draft",
    )
    args = ap.parse_args(argv)

    if args.cpu_verify_only:
        return run_cpu_verify_only(args.out_json, model_path=args.model_path)
    return run_gpu_verify(args)


if __name__ == "__main__":
    sys.exit(main())
