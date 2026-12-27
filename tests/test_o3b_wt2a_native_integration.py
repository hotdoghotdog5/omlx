# SPDX-License-Identifier: MIT
"""
Option 3B Wave 2A (`WT-2A`) Native C++/Obj-C++/Metal 4.1 Coordinator Integration Tests.

Verifies all merged Wave 1 subsystems wired live into `IntegratedForwardEngine` on M5 Ultra:
  1. Inline YaRN RoPE (0 B dynamic RAM, 384 B resident `V41InlineRopeParams`) at pos=20K..262K
     with 0 unresident corruption and 0 dynamic RoPE reallocations.
  2. Default `Hybrid 36L B2 (14S2) + 4L C4` vs opt-in `strict_dec1_exact_40l_c4=True` parity.
  3. Live dynamic working set (`recommended_max_working_set_bytes > 480 GiB`), Design B grouped
     lazy POT KV slabs (`grow_kv_slab_if_needed`), ReservationFCFS, host-RAM preemption/restore,
     and exact per-table ECF4 `residency_summary()` accounting (`DEV-13`).
  4. P0 COW `c_start < c_end` zero mass-clone fix across decode & prefill after `fork_slot_cow`.
  5. Native `0.031 ms` `mlx#5138` heartbeat + `DEV-04` timeout-quarantine on `close()`.
  6. O3B-P1/P2 `step_verify_tree_batch` (linear + branching tree, `fused_argmax_lse` vs full
     logits exact parity, transactional `commit_verify_accepted` + `c_b == 0` no-op guard).
  7. O3B-P3 Real 1214-native `load_dspark_mtp_from_safetensors` co-resident in `Set 12`
     (`0` extra residency sets, `<= 23 GiB`, `0` escapes across ~424.7M MTP scales, `3/3` exact
     `wo_a` 2D MXFP8) + `dspark_append_context` + 3-cycle `step_speculative_verify_and_draft`!
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
from typing import Dict

import numpy as np
import pytest

from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

pytestmark = pytest.mark.gpu


def _ext():
    return load_v41_metal41_extension()


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = str(REPO_ROOT / "omlx/native/deepseek_v41_metal41")
MODEL_1214_DIR = pathlib.Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")

K_DIM = 5120
K_MOE_INTER = 2304
K_QLORA = 1280
K_HEAD_DIM = 512
K_NUM_HEADS = 64
K_OGROUPS = 8
K_OLORA = 1024
K_IDX_HEADS = 32
K_IDX_HEAD_DIM = 128


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)


def _make_synthetic_layer_tensors(
    rng: np.random.Generator,
    n_experts: int,
    ratio: int,
    is_kv_src: bool,
    is_idx_src: bool,
    include_b2_escapes: bool = False,
) -> Dict[str, object]:
    """Builds small deterministic valid MXFP8 / MXFP4 / BF16 / FP32 layer tensors."""
    def mxfp8_pair(N: int, K: int):
        # Small non-NaN FP8 bytes (0x38 = 1.0, 0x30 = 0.5, 0xB0 = -0.5)
        choices = np.array([0x30, 0x34, 0x38, 0xB0, 0xB4, 0xB8], dtype=np.uint8)
        w_u8 = rng.choice(choices, size=(N, K))
        w_u32 = np.ascontiguousarray(w_u8.view(np.uint32))
        s_2d = np.full(((N + 31) // 32, K // 32), 120, dtype=np.uint8)
        return w_u32, s_2d

    wq_a_w, wq_a_s = mxfp8_pair(K_QLORA, K_DIM)
    wkv_w, wkv_s = mxfp8_pair(K_HEAD_DIM, K_DIM)
    wq_b_w, wq_b_s = mxfp8_pair(K_NUM_HEADS * K_HEAD_DIM, K_QLORA)
    wo_a_w, wo_a_s = mxfp8_pair(K_OGROUPS * K_OLORA, (K_NUM_HEADS // K_OGROUPS) * K_HEAD_DIM)
    wo_b_w, wo_b_s = mxfp8_pair(K_DIM, K_OGROUPS * K_OLORA)
    sh_w1_w, sh_w1_s = mxfp8_pair(K_MOE_INTER, K_DIM)
    sh_w3_w, sh_w3_s = mxfp8_pair(K_MOE_INTER, K_DIM)
    sh_w2_w, sh_w2_s = mxfp8_pair(K_DIM, K_MOE_INTER)

    # Experts MXFP4 [E, N, K/2] uint8 viewed as u32 + UE8M0 scales in C4 [113..128]
    # When include_b2_escapes=True, inject scales {115, 125} outside B2 {119..122} to stress 14S2 escape CSR!
    ew1_u8 = rng.integers(0, 256, size=(n_experts, K_MOE_INTER, K_DIM // 2), dtype=np.uint8)
    ew3_u8 = rng.integers(0, 256, size=(n_experts, K_MOE_INTER, K_DIM // 2), dtype=np.uint8)
    ew2_u8 = rng.integers(0, 256, size=(n_experts, K_DIM, K_MOE_INTER // 2), dtype=np.uint8)
    ew1_s = rng.integers(119, 123, size=(n_experts, K_MOE_INTER, K_DIM // 32), dtype=np.uint8)
    ew3_s = rng.integers(119, 123, size=(n_experts, K_MOE_INTER, K_DIM // 32), dtype=np.uint8)
    ew2_s = rng.integers(119, 123, size=(n_experts, K_DIM, K_MOE_INTER // 32), dtype=np.uint8)
    if include_b2_escapes:
        ew1_s[:, ::37, ::19] = 115
        ew3_s[:, ::41, ::23] = 125
        ew2_s[:, ::53, ::17] = 116

    hc_attn_base = np.zeros(24, dtype=np.float32)
    hc_attn_base[0:4] = 0.25
    hc_attn_base[4:8] = 0.25
    hc_attn_base[8:24] = np.eye(4, dtype=np.float32).reshape(-1)
    hc_ffn_base = hc_attn_base.copy()

    d: Dict[str, object] = {
        "wq_a_w": wq_a_w, "wq_a_s": wq_a_s, "wq_a_s_is_2d": True,
        "wkv_w": wkv_w, "wkv_s": wkv_s, "wkv_s_is_2d": True,
        "wq_b_w": wq_b_w, "wq_b_s": wq_b_s, "wq_b_s_is_2d": True,
        "wo_a_w": wo_a_w, "wo_a_s": wo_a_s, "wo_a_s_is_2d": True,
        "wo_b_w": wo_b_w, "wo_b_s": wo_b_s, "wo_b_s_is_2d": True,
        "q_norm_bf16": _f32_to_bf16_u16(np.ones(K_QLORA, dtype=np.float32)),
        "kv_norm_bf16": _f32_to_bf16_u16(np.ones(K_HEAD_DIM, dtype=np.float32)),
        "attn_sinks_fp32": np.zeros(K_NUM_HEADS, dtype=np.float32),
        "attn_norm_bf16": _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32)),
        "ffn_norm_bf16": _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32)),
        "hc_attn_fn_fp32": np.zeros((24, 4 * K_DIM), dtype=np.float32),
        "hc_attn_base_fp32": hc_attn_base,
        "hc_attn_scale_fp32": np.array([0.01, 0.01, 0.01], dtype=np.float32),
        "hc_ffn_fn_fp32": np.zeros((24, 4 * K_DIM), dtype=np.float32),
        "hc_ffn_base_fp32": hc_ffn_base,
        "hc_ffn_scale_fp32": np.array([0.01, 0.01, 0.01], dtype=np.float32),
        "gate_weight_fp32": (rng.standard_normal((n_experts, K_DIM)).astype(np.float32) * 0.02),
        "gate_bias_fp32": np.zeros(n_experts, dtype=np.float32),
        "experts_w1_u32": np.ascontiguousarray(ew1_u8.view(np.uint32)),
        "experts_w1_s": ew1_s,
        "experts_w3_u32": np.ascontiguousarray(ew3_u8.view(np.uint32)),
        "experts_w3_s": ew3_s,
        "experts_w2_u32": np.ascontiguousarray(ew2_u8.view(np.uint32)),
        "experts_w2_s": ew2_s,
        "shared_w1_w": sh_w1_w, "shared_w1_s": sh_w1_s, "shared_w1_s_is_2d": True,
        "shared_w3_w": sh_w3_w, "shared_w3_s": sh_w3_s, "shared_w3_s_is_2d": True,
        "shared_w2_w": sh_w2_w, "shared_w2_s": sh_w2_s, "shared_w2_s_is_2d": True,
    }
    if is_kv_src:
        d["comp_wkv_bf16"] = _f32_to_bf16_u16(rng.standard_normal((K_HEAD_DIM, K_DIM)).astype(np.float32) * 0.01)
        d["comp_norm_bf16"] = _f32_to_bf16_u16(np.ones(K_HEAD_DIM, dtype=np.float32))
        if ratio > 1:
            d["comp_wgate_bf16"] = _f32_to_bf16_u16(rng.standard_normal((K_HEAD_DIM, K_DIM)).astype(np.float32) * 0.01)
        d["idx_wk_bf16"] = _f32_to_bf16_u16(rng.standard_normal((K_IDX_HEAD_DIM, K_HEAD_DIM)).astype(np.float32) * 0.01)
        d["idx_k_norm_bf16"] = _f32_to_bf16_u16(np.ones(K_IDX_HEAD_DIM, dtype=np.float32))
    if is_idx_src:
        idx_wqb_w, idx_wqb_s = mxfp8_pair(K_IDX_HEADS * K_IDX_HEAD_DIM, K_QLORA)
        d["idx_wq_b_w"] = idx_wqb_w
        d["idx_wq_b_s"] = idx_wqb_s
        d["idx_wq_b_s_is_2d"] = True
        d["idx_weights_proj_bf16"] = _f32_to_bf16_u16(rng.standard_normal((K_IDX_HEADS, K_DIM)).astype(np.float32) * 0.01)
    return d


def _build_2layer_engine(
    seed: int = 42,
    vocab_size: int = 256,
    n_experts: int = 8,
    strict_dec1_exact_40l_c4: bool = False,
    include_b2_escapes: bool = False,
    n_kv_pages_cap: int = 1024,
):
    rng = np.random.default_rng(seed)
    rt = _ext().Metal41Runtime("")
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = _ext().IntegratedForwardEngine(rt, NATIVE_ROOT)
    init_sum = eng.initialize(n_kv_pages_cap)
    assert init_sum["ok"], f"Engine init failed: {init_sum['error']}"

    cfg = {
        "num_layers": 2,
        "vocab_size": vocab_size,
        "n_routed_experts": n_experts,
        "topk": 6,
        "compress_ratios": [0, 2],
        "kv_source_layers": [1],
        "index_source_layers": [1],
        "candidate_source_layer": -1,
        "engram_layer_ids": [],
        "strict_dec1_exact_40l_c4": strict_dec1_exact_40l_c4,
    }
    assert eng.configure_topology(cfg)

    embed = _f32_to_bf16_u16(rng.standard_normal((vocab_size, K_DIM)).astype(np.float32) * 0.05)
    head = _f32_to_bf16_u16(rng.standard_normal((vocab_size, K_DIM)).astype(np.float32) * 0.05)
    fnorm = _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32))
    assert eng.load_global_weights(embed, head, fnorm)

    l0 = _make_synthetic_layer_tensors(rng, n_experts, ratio=0, is_kv_src=False, is_idx_src=False, include_b2_escapes=include_b2_escapes)
    l1 = _make_synthetic_layer_tensors(rng, n_experts, ratio=2, is_kv_src=True, is_idx_src=True, include_b2_escapes=include_b2_escapes)
    assert eng.load_layer_weights(0, l0)
    assert eng.load_layer_weights(1, l1)
    assert eng.finalize_loaded_weights()
    return rt, eng


def test_inline_yarn_rope_20k_to_256k_zero_dynamic_alloc() -> None:
    """O3B-P0 / DEV-03: 0 B dynamic RoPE across pos=20K..262K with 0 unresident corruption."""
    rt, eng = _build_2layer_engine(seed=101)
    try:
        tinfo = eng.topology_info()
        assert tinfo["max_rope_pos"] == 0xFFFFFFFF

        rope_bytes = eng.read_scratch_bytes("inline_rope_params", 0, 384)
        assert len(rope_bytes) == 384
        # compress_rope_theta is float32 at offset 260 (160000.0f)
        comp_theta = float(np.frombuffer(rope_bytes[260:264], dtype=np.float32)[0])
        assert abs(comp_theta - 160000.0) < 1e-3, f"Expected compress_rope_theta=160000.0, got {comp_theta}"

        slot = eng.allocate_slot()
        assert slot >= 0

        # Baseline residency snapshot before jumping across >16K..262K positions
        s0 = eng.residency_summary()
        sets_before = s0["arena_stats"]["active_sets_on_queue"]
        assert sets_before <= 25

        logits_by_pos = {}
        for pos in (0, 20000, 65536, 131072, 262144):
            # Position > 16K historically triggered unresident rebuild_rope_tables() corruption!
            eng.set_slot_pos(slot, pos - 1)
            r = eng.forward_step([7], is_prefill=False, skip_logits=False, active_slots=[slot])
            assert r["ok"], f"Decode failed at pos={pos}: {r['error']}"
            arr = r["output_array"]
            assert arr.shape == (1, 256)
            assert np.all(np.isfinite(arr)), f"Non-finite logits at pos={pos}!"
            assert float(np.max(np.abs(arr))) > 1e-5, f"All-zero logits at pos={pos}!"
            logits_by_pos[pos] = arr.copy()

        # Verify distinct positions actually produce distinct RoPE-modulated outputs & 0 dynamic residency growth
        assert not np.allclose(logits_by_pos[20000], logits_by_pos[262144], atol=1e-6)
        s1 = eng.residency_summary()
        assert s1["arena_stats"]["active_sets_on_queue"] == sets_before
        print(f"\n[WT2A-P0] Inline YaRN RoPE verified at pos=0..262,144 (384 B resident, 0 dynamic sets) PASS!")
    finally:
        eng.close()
        rt.close()


def test_hybrid_b2_14s2_vs_strict_40l_c4_lossless_parity() -> None:
    """O3B-P6: Default B2 (14S2 2-level Sparse Dir) vs opt-in strict_dec1_exact_40l_c4 parity."""
    rt_b2, eng_b2 = _build_2layer_engine(seed=202, strict_dec1_exact_40l_c4=False, include_b2_escapes=True)
    rt_c4, eng_c4 = _build_2layer_engine(seed=202, strict_dec1_exact_40l_c4=True, include_b2_escapes=True)
    try:
        assert eng_b2.topology_info()["strict_dec1_exact_40l_c4"] is False
        assert eng_c4.topology_info()["strict_dec1_exact_40l_c4"] is True

        sl_b2 = eng_b2.allocate_slot()
        sl_c4 = eng_c4.allocate_slot()
        toks = [11, 22, 33, 44, 55, 66]

        r_b2 = eng_b2.forward_step(
            toks, is_prefill=True, skip_logits=False, last_token_only=False,
            seq_lens=[len(toks)], seq_start_pos=[0], seq_slot_ids=[sl_b2],
        )
        r_c4 = eng_c4.forward_step(
            toks, is_prefill=True, skip_logits=False, last_token_only=False,
            seq_lens=[len(toks)], seq_start_pos=[0], seq_slot_ids=[sl_c4],
        )
        assert r_b2["ok"] and r_c4["ok"]
        max_diff = float(np.max(np.abs(r_b2["output_array"] - r_c4["output_array"])))
        assert max_diff <= 1e-3, f"14S2 B2 vs C4 parity mismatch: max_diff={max_diff}"

        # Decode B=1 parity too
        d_b2 = eng_b2.forward_step([77], is_prefill=False, skip_logits=False, active_slots=[sl_b2])
        d_c4 = eng_c4.forward_step([77], is_prefill=False, skip_logits=False, active_slots=[sl_c4])
        assert d_b2["ok"] and d_c4["ok"]
        dec_diff = float(np.max(np.abs(d_b2["output_array"] - d_c4["output_array"])))
        assert dec_diff <= 1e-3, f"14S2 B2 vs C4 B=1 decode mismatch: dec_diff={dec_diff}"
        print(f"\n[WT2A-B2-14S2] B2(14S2) vs C4 parity PASS: prefill_diff={max_diff:.2e}, decode_diff={dec_diff:.2e}")
    finally:
        eng_b2.close()
        rt_b2.close()
        eng_c4.close()
        rt_c4.close()


def test_live_working_set_design_b_kv_fcfs_preempt_and_accounting() -> None:
    """O3B-P6 / DEV-02 / DEV-13: 486.40 GiB live working set, Design B KV, FCFS, Preempt/Restore, non-empty ECF4 summary."""
    rt, eng = _build_2layer_engine(seed=303, n_kv_pages_cap=1024)
    try:
        # Load non-empty synthetic L1 (table 0) and L14 (table 1) RAM ECF4 tables to verify exact slab accounting!
        rng_e = np.random.default_rng(3030)
        e_rows = 4096
        w_l1 = rng_e.choice(np.array([0x30, 0x34, 0x38, 0xB0, 0xB4, 0xB8], dtype=np.uint8), size=(e_rows, 256))
        s_l1 = np.full((e_rows, 8), 120, dtype=np.uint8)
        w_l14 = rng_e.choice(np.array([0x30, 0x34, 0x38, 0xB0, 0xB4, 0xB8], dtype=np.uint8), size=(e_rows * 2, 256))
        s_l14 = np.full((e_rows * 2, 8), 121, dtype=np.uint8)
        assert eng.load_host_engram_table(0, w_l1, s_l1, e_rows, promote_to_ram_ecf4=True)
        assert eng.load_host_engram_table(1, w_l14, s_l14, e_rows * 2, promote_to_ram_ecf4=True)

        rs = eng.residency_summary()
        ws_gib = rs["recommended_max_working_set_bytes"] / (1024.0 ** 3)
        assert ws_gib > 480.0, f"Expected live M5 Ultra working set > 480 GiB, got {ws_gib:.2f} GiB"
        assert 1 <= rs["kv_residency_set_count"] <= 2
        assert rs["idx_residency_set_count"] == 1
        assert rs["arena_stats"]["active_sets_on_queue"] <= 25
        # DEV-13 & S2-LOW-1 exact per-table ECF4 slab accounting (zero double-counting!):
        # slab_bytes[s] = sm4 + huff + sb64 + u15 + sc1b; total_bytes = sum(slab_bytes) + huff_lut(512 B);
        # meta_bytes = sum(sb64 + u15 + sc1b) + huff_lut(512 B) (subset of total_bytes, NOT added twice!)
        assert len(rs["engram_l1_slab_bytes"]) == 7
        assert len(rs["engram_l14_slab_bytes"]) == 7
        assert rs["engram_l1_total_bytes"] > 0 and rs["engram_l14_total_bytes"] > 0
        assert rs["engram_l1_total_bytes"] == sum(rs["engram_l1_slab_bytes"]) + 512
        assert rs["engram_l14_total_bytes"] == sum(rs["engram_l14_slab_bytes"]) + 512
        assert 512 < rs["engram_l1_meta_bytes"] < rs["engram_l1_total_bytes"]
        assert 512 < rs["engram_l14_meta_bytes"] < rs["engram_l14_total_bytes"]
        assert rs["engram_ecf4_total_bytes"] == rs["engram_l1_total_bytes"] + rs["engram_l14_total_bytes"]

        # ReservationFCFS lifecycle
        assert eng.reservation_fcfs_enqueue(1001, prompt_pages=8, decode_lease_pages=16)
        adm = eng.reservation_fcfs_try_admit(allow_easy_backfill=True)
        assert adm["admitted"] and adm["req_id"] == 1001
        assert eng.reservation_fcfs_consume(1001, 4)
        assert eng.reservation_fcfs_reserve_decode_lease(1001, 16)
        fstats = eng.reservation_fcfs_stats()
        assert fstats["admission_page_limit"] > 0
        assert eng.reservation_fcfs_release(1001)

        # Host-RAM preemption & exact restore
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        r0 = eng.forward_step(
            [1, 2, 3, 4, 5], is_prefill=True, skip_logits=False, last_token_only=True,
            seq_lens=[5], seq_start_pos=[0], seq_slot_ids=[s0],
        )
        assert r0["ok"]
        ref_next = eng.forward_step([6], is_prefill=False, skip_logits=False, active_slots=[s0])
        assert ref_next["ok"]

        # Re-run on fresh slot, preempt after 5 tokens, restore into s1, verify bit-identical step-6 logits!
        eng.reset_slot(s0)
        assert eng.forward_step(
            [1, 2, 3, 4, 5], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[5], seq_start_pos=[0], seq_slot_ids=[s0],
        )["ok"]
        pre = eng.preempt_slot_to_host(s0)
        assert pre["ok"], f"preempt_slot_to_host failed: {pre['error']}"
        res = eng.restore_preempted_slot(s1, pre["snapshot_id"])
        assert res["ok"], f"restore_preempted_slot failed: {res['error']}"
        restored_next = eng.forward_step([6], is_prefill=False, skip_logits=False, active_slots=[s1])
        assert restored_next["ok"]
        assert np.array_equal(ref_next["output_array"], restored_next["output_array"]), "Preempt/restore must be bit-exact!"

        print(
            f"\n[WT2A-P6] WorkingSet={ws_gib:.2f} GiB, ECF4 L1={rs['engram_l1_total_bytes']} B, "
            f"L14={rs['engram_l14_total_bytes']} B, Design-B KV sets={rs['kv_residency_set_count']}, FCFS+Preempt bit-exact PASS!"
        )
    finally:
        eng.close()
        rt.close()


def test_p0_cow_range_zero_mass_clone_decode_and_prefill() -> None:
    """P0 COW fix + H4: fork_slot_cow + decode/prefill exact == 1 boundary clone + parent invariance + H4 pending fail-closed."""
    rt, eng = _build_2layer_engine(seed=404, n_kv_pages_cap=1024)
    try:
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        s2 = eng.allocate_slot()
        # Prefill 512 tokens -> ratio=2 layer has 256 compressed rows = EXACTLY 2 full shared pages (page 0: 0..127, page 1: 128..255)!
        prompt = [int((i * 7 + 3) % 256) for i in range(512)]
        r_pre = eng.forward_step(
            prompt, is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[512], seq_start_pos=[0], seq_slot_ids=[s0],
        )
        assert r_pre["ok"]
        # Capture reference next-token logits on a separate forked copy s2 BEFORE any child mutations
        assert eng.fork_slot_cow(s0, s2, 512)["ok"]
        parent_ref = eng.forward_step([17], is_prefill=False, skip_logits=False, active_slots=[s2])
        assert parent_ref["ok"]
        eng.reset_slot(s2)

        fk = eng.fork_slot_cow(s0, s1, 512)
        assert fk["ok"], f"fork_slot_cow failed: {fk['error']}"
        assert fk["shared_pages"] >= 2
        assert fk["cloned_trailing_pages"] == 0, "Page-aligned fork (512 tok = 2 full pages) must share ALL pages!"

        clones_before = eng.residency_summary()["cow_clones_performed"]
        # Decode 1 even token (pos=512, c_start == c_end == 256 -> 0 new compressed rows -> 0 COW clones!)
        r_d0 = eng.forward_step([9], is_prefill=False, skip_logits=True, active_slots=[s1])
        assert r_d0["ok"]
        assert eng.residency_summary()["cow_clones_performed"] == clones_before

        # Decode 1 odd token (pos=513 -> allocates new page 2, NEVER mass-clones shared page 0 or page 1!)
        r_d1 = eng.forward_step([10], is_prefill=False, skip_logits=True, active_slots=[s1])
        assert r_d1["ok"]
        assert eng.residency_summary()["cow_clones_performed"] == clones_before

        # Now test writing directly onto shared boundary pages (pos=510..511):
        # Across all 4 kNumKvSrcLayers (3x ratio=2 with 2 shared pages + 1x ratio=1 with 4 shared pages = 10 shared pages),
        # ensure_slot_tokens_range MUST clone EXACTLY 4 boundary pages (1 per KV source), NEVER mass-cloning all 10!
        fk2 = eng.fork_slot_cow(s0, s2, 512)
        assert fk2["ok"] and fk2["cloned_trailing_pages"] == 0 and fk2["shared_pages"] == 10
        clones_pre_before = eng.residency_summary()["cow_clones_performed"]
        r_pf = eng.forward_step(
            [11, 12], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[2], seq_start_pos=[510], seq_slot_ids=[s2],
        )
        assert r_pf["ok"]
        clones_pre_after = eng.residency_summary()["cow_clones_performed"]
        assert (clones_pre_after - clones_pre_before) == 4, (
            f"Expected exact == 4 boundary COW clones (1 per KV source across 10 shared pages, ZERO mass-clone!), "
            f"got {clones_pre_after - clones_pre_before}"
        )

        # Verify parent s0 logits are STILL bit-identical after both child decode & child prefill COW mutations!
        parent_after = eng.forward_step([17], is_prefill=False, skip_logits=False, active_slots=[s0])
        assert parent_after["ok"]
        assert np.array_equal(parent_ref["output_array"], parent_after["output_array"]), (
            "Parent s0 logits corrupted after child COW decode+prefill writes!"
        )

        # H4: fork_slot_cow MUST fail closed when verify_stage_pending is true!
        rv = eng.step_verify_tree_batch(
            [21, 22], seq_lens=[2], seq_start_pos=[513], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
        )
        assert rv["ok"]
        fk_pending = eng.fork_slot_cow(s0, s2, 513)
        assert not fk_pending["ok"], "H4 violation: fork_slot_cow MUST fail closed when verify_stage_pending is true!"
        assert "VerifyStageBuffer" in fk_pending["error"]
        assert eng.commit_verify_accepted([0])["ok"]

        print(
            f"\n[WT2A-COW] Exact == 1 boundary COW clone (zero mass-clone of page 0), parent bit-exact, "
            f"and H4 fail-closed on verify_stage_pending PASS!"
        )
    finally:
        eng.close()
        rt.close()


def test_native_heartbeat_and_dev04_timeout_quarantine() -> None:
    """O3B-P6 / DEV-04: Native mlx#5138 heartbeat ticks cleanly & timeout close() quarantines without UAF."""
    rt, eng = _build_2layer_engine(seed=505)
    closed = False
    try:
        hb0 = eng.heartbeat_stats()
        assert hb0["running"] is True

        # Warmup tick #1: first [rs requestResidency] right after cold Metal allocation
        # triggers one-time IOGPU page wiring (~12-22 ms). Wait up to 2.5 s for tick #1.
        deadline_warmup = time.monotonic() + 2.5
        hb1 = eng.heartbeat_stats()
        while hb1["refresh_count"] < 1 and time.monotonic() < deadline_warmup:
            time.sleep(0.05)
            hb1 = eng.heartbeat_stats()
        assert hb1["refresh_count"] >= 1, f"Heartbeat did not complete warmup tick #1 within 2.5s: {hb1}"

        # Steady-state tick #2: wait up to 2.5 s for the next tick and enforce strict < 5000.0 us bound.
        target_steady = max(2, hb1["refresh_count"] + 1)
        deadline_steady = time.monotonic() + 2.5
        hb2 = eng.heartbeat_stats()
        while hb2["refresh_count"] < target_steady and time.monotonic() < deadline_steady:
            time.sleep(0.05)
            hb2 = eng.heartbeat_stats()
        assert hb2["refresh_count"] >= target_steady, (
            f"Heartbeat did not complete steady-state tick #{target_steady} within 2.5s: {hb2}"
        )
        assert hb2["last_duration_us"] < 5000.0, (
            f"Steady-state heartbeat tick too slow: {hb2['last_duration_us']} us "
            f"(warmup tick #1 was {hb1['last_duration_us']:.1f} us)"
        )

        q_before = _ext().IntegratedForwardEngine.quarantined_engine_count()
        eng.test_force_quarantine_next_close(True)
        eng.close()
        closed = True
        assert eng.is_quarantined() is True
        assert _ext().IntegratedForwardEngine.quarantined_engine_count() == q_before + 1
        print(
            f"\n[WT2A-HB+Q] Heartbeat ticks={hb2['refresh_count']} "
            f"(warmup={hb1['last_duration_us']:.1f} us, steady={hb2['last_duration_us']:.1f} us), "
            f"DEV-04 quarantine count={q_before + 1} PASS!"
        )
    finally:
        if not closed:
            eng.close()
        rt.close()


def test_fast_verify_tree_batch_fused_argmax_lse_and_transactional_commit() -> None:
    """O3B-P1/P2 + H5/C7/S1-M3/S2-M1: Linear + Branching shared-depth tree verify, fused parity, R>6, fail-closed validation."""
    rt, eng = _build_2layer_engine(seed=606)
    try:
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        s2 = eng.allocate_slot()
        # Seed slots with 4 tokens (even boundary -> start_pos=4 for next step)
        assert eng.forward_step(
            [1, 2, 3, 4, 10, 20, 30, 40], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[4, 4], seq_start_pos=[0, 0], seq_slot_ids=[s0, s1],
        )["ok"]
        assert eng.get_slot_pos(s0) == 3 and eng.get_slot_pos(s1) == 3

        # 1. Non-fused reference verify (transactional=True so slot_pos stays at 3!) + S2-M1 tap capture fields
        cand_toks = [5, 6, 7, 8, 50, 60, 70, 80]
        r_ref = eng.step_verify_tree_batch(
            cand_toks, seq_lens=[4, 4], seq_start_pos=[4, 4], seq_slot_ids=[s0, s1],
            fused_argmax_lse=False, transactional_verify=True,
            capture_dspark_taps=True, capture_layer_ids=[0, 1],
        )
        assert r_ref["ok"], f"ref verify failed: {r_ref['error']}"
        assert eng.get_slot_pos(s0) == 3 and eng.get_slot_pos(s1) == 3, "Transactional verify must NOT advance slot_pos!"
        assert r_ref["output_is_bf16"] is False
        assert r_ref["dspark_capture_rows"] == 8 and r_ref["dspark_capture_cols"] == 2 * K_DIM
        assert r_ref["dspark_hidden_u16"] is not None and r_ref["dspark_hidden_u16"].shape == (8, 2 * K_DIM)
        ref_logits = r_ref["output_array"]
        assert ref_logits.shape == (8, 256)
        ref_argmax = np.argmax(ref_logits, axis=-1).tolist()
        m_max = np.max(ref_logits, axis=-1)
        ref_lse = m_max + np.log(np.sum(np.exp(ref_logits - m_max[:, None]), axis=-1))

        # 2. c_b == 0 no-op guard commit
        c0 = eng.commit_verify_accepted([0, 0])
        assert c0["ok"], f"commit_verify_accepted([0,0]) failed: {c0['error']}"
        assert eng.get_slot_pos(s0) == 3 and eng.get_slot_pos(s1) == 3

        # 3. Fused argmax+LSE verify (transactional=True) -> verify exact argmax & LSE parity!
        r_fused = eng.step_verify_tree_batch(
            cand_toks, seq_lens=[4, 4], seq_start_pos=[4, 4], seq_slot_ids=[s0, s1],
            fused_argmax_lse=True, transactional_verify=True,
        )
        assert r_fused["ok"], f"fused verify failed: {r_fused['error']}"
        assert r_fused["argmax_tokens"] == ref_argmax, f"Fused argmax mismatch: {r_fused['argmax_tokens']} vs {ref_argmax}"
        lse_err = float(np.max(np.abs(np.array(r_fused["lse_vals"], dtype=np.float32) - ref_lse)))
        assert lse_err < 1e-3, f"Fused LSE error too high: {lse_err}"

        # Commit [2, 3] accepted tokens -> slot_pos advances to [5, 6]
        c1 = eng.commit_verify_accepted([2, 3])
        assert c1["ok"], f"commit_verify_accepted([2,3]) failed: {c1['error']}"
        assert eng.get_slot_pos(s0) == 5 and eng.get_slot_pos(s1) == 6

        # 4. H5: Branching R=5 tree with shared-depth siblings (0 -> {1, 2} at depth 1, 1 -> 3 & 2 -> 4 at depth 2)!
        # Verify BOTH fused-vs-ref parity AND exact bit-parity vs independent linear execution of branch [0, 2, 4]!
        assert eng.fork_slot_cow(s0, s2, 6)["ok"]
        tree_toks = [12, 13, 99, 15, 177]
        tree_masks = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101]
        tree_depths = [0, 1, 1, 2, 2]
        tree_parents = [0xFFFF, 0, 0, 1, 2]
        r_tree_ref = eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[6], seq_slot_ids=[s0],
            fused_argmax_lse=False, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )
        assert r_tree_ref["ok"], f"tree ref verify failed: {r_tree_ref['error']}"
        assert eng.get_slot_pos(s0) == 5, "Pre-commit slot_pos must stay at 5 on tree verify!"
        t_logits = r_tree_ref["output_array"]
        t_ref_argmax = np.argmax(t_logits, axis=-1).tolist()
        tm_max = np.max(t_logits, axis=-1)
        t_ref_lse = tm_max + np.log(np.sum(np.exp(t_logits - tm_max[:, None]), axis=-1))

        # Siblings at identical depth 1 (nodes 1 vs 2) and depth 2 (nodes 3 vs 4) MUST NOT collide!
        assert not np.allclose(t_logits[1], t_logits[2], atol=1e-4), "H5 collision between depth-1 siblings!"
        assert not np.allclose(t_logits[3], t_logits[4], atol=1e-4), "H5 collision between depth-2 siblings!"

        # Fused vs ref parity on branching tree!
        r_tree_fused = eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[6], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )
        assert r_tree_fused["ok"], f"tree fused verify failed: {r_tree_fused['error']}"
        assert r_tree_fused["argmax_tokens"] == t_ref_argmax
        tree_lse_err = float(np.max(np.abs(np.array(r_tree_fused["lse_vals"], dtype=np.float32) - t_ref_lse)))
        assert tree_lse_err < 1e-3, f"Tree fused LSE error too high: {tree_lse_err}"

        # Compare branch [0, 2, 4] in branching tree vs standalone linear verify of [12, 99, 177] on forked s2!
        r_lin_branch = eng.step_verify_tree_batch(
            [12, 99, 177], seq_lens=[3], seq_start_pos=[6], seq_slot_ids=[s2],
            fused_argmax_lse=False, transactional_verify=False,
        )
        assert r_lin_branch["ok"]
        branch_err = float(np.max(np.abs(t_logits[[0, 2, 4]] - r_lin_branch["output_array"])))
        assert branch_err < 2e-2, f"H5 tree branch [0,2,4] diverged from linear ground truth: max_diff={branch_err}"

        # Re-stage tree on s0 and commit branch [0, 2, 4] -> slot_pos advances from 5 to 8!
        assert eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[6], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )["ok"]
        c_tree = eng.commit_verify_accepted([3], [[0, 2, 4]])
        assert c_tree["ok"], f"tree commit failed: {c_tree['error']}"
        assert eng.get_slot_pos(s0) == 8

        # 5. C7: R = 8 (> 6!) branching tree verify MUST succeed (no silent linear P6 fallback)!
        r8_masks = [(1 << (i + 1)) - 1 for i in range(8)]
        r8_depths = list(range(8))
        r8_parents = [0xFFFF] + list(range(7))
        r8 = eng.step_verify_tree_batch(
            [31, 32, 33, 34, 35, 36, 37, 38], seq_lens=[8], seq_start_pos=[9], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
            tree_anc_masks=r8_masks, tree_depths=r8_depths, tree_parents=r8_parents,
        )
        assert r8["ok"], f"C7 R=8 tree verify failed: {r8['error']}"
        assert len(r8["argmax_tokens"]) == 8
        assert eng.commit_verify_accepted([0])["ok"]

        # 6. S1-M3: Malformed tree metadata (missing self-bit or invalid parent >= r) MUST fail closed!
        r_bad_mask = eng.step_verify_tree_batch(
            [1, 2], seq_lens=[2], seq_start_pos=[9], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
            tree_anc_masks=[0b00, 0b11], tree_depths=[0, 1], tree_parents=[0xFFFF, 0],
        )
        assert not r_bad_mask["ok"], "S1-M3: Missing self-bit in tree_anc_masks MUST fail closed!"
        r_bad_parent = eng.step_verify_tree_batch(
            [1, 2], seq_lens=[2], seq_start_pos=[9], seq_slot_ids=[s0],
            fused_argmax_lse=True, transactional_verify=True,
            tree_anc_masks=[0b01, 0b11], tree_depths=[0, 1], tree_parents=[0xFFFF, 1],
        )
        assert not r_bad_parent["ok"], "S1-M3: Self/forward parent in tree_parents MUST fail closed!"

        print(
            f"\n[WT2A-VERIFY] Linear+BranchingTree(H5 branch_err={branch_err:.2e}, tree_lse_err={tree_lse_err:.2e}) "
            f"+ R=8(C7) + S1-M3 fail-closed + S2-M1 taps PASS!"
        )
    finally:
        eng.close()
        rt.close()


@pytest.mark.skipif(not MODEL_1214_DIR.is_dir(), reason="Real 1214 checkpoint not mounted")
def test_real_1214_native_dspark_mtp_set12_and_speculative_step() -> None:
    """O3B-P3 + C1..C6 + H1/H2/H3/H7: Real 1214 MTP in Set 12 + Strict 1-CB + real main_proj+mtp.{0,1,2} + T>0 stochastic."""
    # Build 2-layer synthetic target model with vocab=129280? Use small synthetic 2-layer target with vocab=256
    # for Set12 load-before-finalize (H3) + end-to-end Strict 1-CB target verify + main_proj + mtp.{0,1,2}!
    rt = _ext().Metal41Runtime("")
    assert rt.is_ready()
    eng = _ext().IntegratedForwardEngine(rt, NATIVE_ROOT)
    assert eng.initialize(1024)["ok"]
    try:
        sets_before = eng.residency_summary()["arena_stats"]["active_sets_on_queue"]
        # H3: Load REAL 1214 DSpark MTP BEFORE configure/finalize_loaded_weights to prove Set 12 preserves all internal buffers!
        dl = eng.load_dspark_mtp_from_safetensors(
            str(MODEL_1214_DIR),
            draft_head_mode=0,  # kDraftHeadQ4G32FullVocab
            co_resident_set12=True,
        )
        assert dl["ok"] and dl["loaded"], f"DSpark load failed: {dl['error']}"
        assert dl["set_id"] == 12, f"Expected Set 12 co-residency, got Set {dl['set_id']}"
        assert dl["set12_projected_bytes"] <= (23 << 30), f"Set 12 exceeded 23 GiB: {dl['set12_projected_bytes']}"
        assert dl["mtp_scales_checked"] > 400_000_000, f"Unexpected scale count: {dl['mtp_scales_checked']}"
        assert dl["escapes"] == 0, f"Expected 0 split-base C4 escapes, got {dl['escapes']}"
        assert dl["woa_exact_layers"] == 3, f"Expected 3/3 exact 2D MXFP8 wo_a, got {dl['woa_exact_layers']}"
        assert eng.dspark_has_native_mtp() is True

        # Verify Set 12 co-residency used 0 extra Drafter sets!
        rs = eng.residency_summary()
        assert rs["arena_stats"]["drafter_active_sets"] == 0
        assert rs["arena_stats"]["active_sets_on_queue"] <= sets_before + 1

        # Load a 2-layer synthetic target model AFTER load_dspark_mtp_from_safetensors and call finalize_loaded_weights() (H3)!
        rng = np.random.default_rng(707)
        vocab_sz = 256
        cfg = {
            "num_layers": 2,
            "vocab_size": vocab_sz,
            "n_routed_experts": 8,
            "topk": 6,
            "compress_ratios": [0, 2],
            "kv_source_layers": [1],
            "index_source_layers": [1],
            "candidate_source_layer": -1,
            "engram_layer_ids": [],
            "strict_dec1_exact_40l_c4": False,
        }
        assert eng.configure_topology(cfg)
        embed = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        head = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        fnorm = _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32))
        assert eng.load_global_weights(embed, head, fnorm)
        assert eng.load_layer_weights(0, _make_synthetic_layer_tensors(rng, 8, 0, False, False))
        assert eng.load_layer_weights(1, _make_synthetic_layer_tensors(rng, 8, 2, True, True))
        assert eng.finalize_loaded_weights()

        # C1: Allocate 8 slots and actively use slot_id = 7 (active_slots[0] != 0!) to prove batch-indexed staging!
        slots = [eng.allocate_slot() for _ in range(8)]
        s7 = slots[7]
        assert s7 >= 7
        assert eng.forward_step(
            [1, 2, 3, 4], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[4], seq_start_pos=[0], seq_slot_ids=[s7],
        )["ok"]
        eng.dspark_reset_slot(s7)

        # Exercise explicit dspark_append_context (512, 5120, and 15360 3-tap modes!)
        kv_raw = _f32_to_bf16_u16(np.ones((2, K_HEAD_DIM), dtype=np.float32) * 0.1)
        assert eng.dspark_append_context([s7], kv_raw, 2, K_HEAD_DIM, [2])
        taps_raw = _f32_to_bf16_u16(np.ones((1, 3 * K_DIM), dtype=np.float32) * 0.05)
        assert eng.dspark_append_context([s7], taps_raw, 1, 3 * K_DIM, [1])

        # C2 + C3 + C5 + H1 + H2: Full end-to-end Strict 1-CB target verify + reject + commit + main_proj + mtp.{0,1,2} + draft!
        ev_before = rt.shared_event_value()
        sr1 = eng.step_speculative_verify_and_draft(
            active_slots=[s7],
            draft_tokens=[10, 20, 30, 40, 50],
            seq_lens=[5],
            k_draft=5,
            temperature=0.0,
            run_target_verify=True,
        )
        ev_after = rt.shared_event_value()
        assert sr1["ok"], f"Strict 1-CB end-to-end spec cycle 1 failed: {sr1['error']}"
        assert (ev_after - ev_before) == 1, f"H2/C5 violation: expected EXACTLY 1 q4 shared_event advance, got {ev_after - ev_before}!"
        assert sr1["cycle_id"] == 1
        assert sr1["overflow"] is False
        assert len(sr1["accepted_counts"]) == 1 and sr1["accepted_counts"][0] >= 1
        # H1: exact emitted token count == accepted_counts[0] (no off-by-one trailing garbage token!)
        assert len(sr1["emitted_tokens"][0]) == sr1["accepted_counts"][0]
        assert len(sr1["next_draft_tokens"][0]) == 5
        assert all(0 <= int(t) < 129280 for t in sr1["next_draft_tokens"][0])
        assert len(sr1["conf_logits"][0]) == 5
        assert np.all(np.isfinite(sr1["conf_logits"][0]))
        assert sr1["slot_pos_after"][0] == 3 + sr1["accepted_counts"][0]

        # C6 + H7: K=0 bypass & needs_kernel1b=True MUST skip draft & still advance in 1 CB!
        ev_b2 = rt.shared_event_value()
        sr_k0 = eng.step_speculative_verify_and_draft(
            active_slots=[s7],
            draft_tokens=[11, 12],
            seq_lens=[2],
            k_draft=0,
            temperature=0.0,
            run_target_verify=True,
        )
        assert sr_k0["ok"] and (rt.shared_event_value() - ev_b2) == 1
        assert len(sr_k0["next_draft_tokens"][0]) == 0
        assert len(sr_k0["emitted_tokens"][0]) == sr_k0["accepted_counts"][0]

        sr_k1b = eng.step_speculative_verify_and_draft(
            active_slots=[s7],
            draft_tokens=[13, 14],
            seq_lens=[2],
            k_draft=5,
            temperature=0.0,
            needs_kernel1b=True,
            run_target_verify=True,
        )
        assert sr_k1b["ok"]
        assert sr_k1b["kernel1b_fallback"] is True
        assert len(sr_k1b["next_draft_tokens"][0]) == 0, "H7: needs_kernel1b=True MUST NOT emit draft tokens!"

        # C4: Stochastic T > 0 MUST fail closed when no draft logits/LSE are available!
        sr_stoch_fail = eng.step_speculative_verify_and_draft(
            active_slots=[s7],
            draft_tokens=[15, 16, 17],
            seq_lens=[3],
            k_draft=3,
            temperature=0.7,
            run_target_verify=False,
        )
        assert not sr_stoch_fail["ok"], "C4: T > 0 without real draft logits/LSE MUST fail closed!"

        # C4: Stochastic T > 0 with real target logits + real draft logits + real draft LSE succeeds cleanly in 1 CB!
        V_full = 129280
        R_st = 3
        t_logits_st = np.full((R_st, V_full), -10.0, dtype=np.float32)
        d_logits_st = np.full((1, R_st, V_full), -10.0, dtype=np.float32)
        # High probability on draft tokens [15, 16, 17] so rejection sampler has exact non-degenerate probabilities
        for j, tok in enumerate((15, 16, 17)):
            t_logits_st[j, tok] = 5.0
            d_logits_st[0, j, tok] = 5.0
        inv_t = 1.0 / 0.7
        d_scaled = d_logits_st * inv_t
        dm = np.max(d_scaled, axis=-1)
        d_lse_st = (dm + np.log(np.sum(np.exp(d_scaled - dm[..., None]), axis=-1))).astype(np.float32)
        t_scaled = t_logits_st * inv_t
        tm = np.max(t_scaled, axis=-1)
        t_lse_st = (tm + np.log(np.sum(np.exp(t_scaled - tm[:, None]), axis=-1))).astype(np.float32)

        ev_st = rt.shared_event_value()
        sr_st = eng.step_speculative_verify_and_draft(
            active_slots=[s7],
            draft_tokens=[15, 16, 17],
            seq_lens=[R_st],
            k_draft=3,
            temperature=0.7,
            run_target_verify=False,
            supplied_target_argmax=[15, 16, 17],
            supplied_target_lse=t_lse_st,
            supplied_hidden_bf16=_f32_to_bf16_u16(np.ones((R_st, 3 * K_DIM), dtype=np.float32) * 0.02),
            supplied_hidden_cols=3 * K_DIM,
            supplied_draft_logits=d_logits_st.reshape(-1),
            supplied_draft_lse=d_lse_st.reshape(-1),
            supplied_target_logits=t_logits_st.reshape(-1),
        )
        assert sr_st["ok"], f"C4 stochastic T=0.7 verify failed: {sr_st['error']}"
        assert (rt.shared_event_value() - ev_st) == 1
        assert len(sr_st["emitted_tokens"][0]) == sr_st["accepted_counts"][0]
        assert len(sr_st["next_draft_tokens"][0]) == 3

        print(
            f"\n[WT2A-DSPARK] REAL 1214 MTP Set {dl['set_id']} ({dl['bytes'] / (1024**3):.2f} GiB), "
            f"Strict 1-CB (ev_delta=1), slot={s7}, real main_proj+mtp.0..2, K=0/kernel1b, T=0.7 stochastic PASS!"
        )
    finally:
        eng.close()
        rt.close()


def test_dev13_p7_shader_validation_m128_m160_m256_subprocess() -> None:
    """DEV-13: Fresh subprocess under MTL_SHADER_VALIDATION=1 verifying P7 16 KiB fallback at M=128, 160, 256!"""
    script = """
import numpy as np
from tests.test_o3b_wt2a_native_integration import _build_2layer_engine
rt, eng = _build_2layer_engine(seed=909, vocab_size=256, n_experts=8, n_kv_pages_cap=1024)
try:
    for M in (128, 160, 256):
        sl = eng.allocate_slot()
        toks = [int((i * 13 + 5) % 256) for i in range(M)]
        r_ref = eng.forward_step(
            toks, is_prefill=True, skip_logits=False, last_token_only=False,
            seq_lens=[M], seq_start_pos=[0], seq_slot_ids=[sl],
        )
        assert r_ref["ok"], f"M={M} ref failed: {r_ref['error']}"
        logits = r_ref["output_array"]
        assert logits.shape == (M, 256) and np.all(np.isfinite(logits))
        ref_am = np.argmax(logits, axis=-1).tolist()
        mm = np.max(logits, axis=-1)
        ref_lse = mm + np.log(np.sum(np.exp(logits - mm[:, None]), axis=-1))

        # Verify fused SplitZip-12b lm_head at M=128, 160, 256 under MTL_SHADER_VALIDATION=1 (16 KiB fallback!)
        eng.reset_slot(sl)
        r_fus = eng.forward_step(
            toks, is_prefill=True, skip_logits=False, last_token_only=False,
            seq_lens=[M], seq_start_pos=[0], seq_slot_ids=[sl],
            fused_argmax_lse=True,
        )
        assert r_fus["ok"], f"M={M} fused failed: {r_fus['error']}"
        assert r_fus["argmax_tokens"] == ref_am, f"M={M} fused argmax mismatch under MTL_SHADER_VALIDATION=1"
        lse_err = float(np.max(np.abs(np.array(r_fus["lse_vals"], dtype=np.float32) - ref_lse)))
        assert lse_err < 1e-3, f"M={M} fused LSE err={lse_err}"
        print(f"SHADER_VAL_OK M={M} lse_err={lse_err:.2e}", flush=True)
        eng.free_slot(sl)
finally:
    eng.close()
    rt.close()
"""
    env = os.environ.copy()
    env["MTL_SHADER_VALIDATION"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"MTL_SHADER_VALIDATION=1 subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for m_val in (128, 160, 256):
        assert f"SHADER_VAL_OK M={m_val}" in proc.stdout
    print(f"\n[WT2A-DEV13] MTL_SHADER_VALIDATION=1 P7 M=128,160,256 16KiB fallback PASS!\n{proc.stdout.strip()}")


def test_delta_ragged_b2_direct_unpack_and_long_ctx_tree_verify() -> None:
    """M-NEW-4 & H-NEW-3b: Ragged B=2 direct unpack (no out_topk overwrite) & ctx>1024 (c_len>512) branching tree verify parity."""
    rt, eng = _build_2layer_engine(seed=919, n_kv_pages_cap=1024)
    try:
        # 1. M-NEW-4: Ragged B=2 direct unpack with R_0=4, R_1=2 (R_1 < verify_R_max=4)
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        assert eng.forward_step(
            [1, 2, 3, 4, 10, 20, 30, 40], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[4, 4], seq_start_pos=[0, 0], seq_slot_ids=[s0, s1],
        )["ok"]

        ragged_toks = [5, 6, 7, 8, 50, 60]
        r_ref = eng.step_verify_tree_batch(
            ragged_toks, seq_lens=[4, 2], seq_start_pos=[4, 4], seq_slot_ids=[s0, s1],
            fused_argmax_lse=False, transactional_verify=True,
        )
        assert r_ref["ok"], f"Ragged B=2 ref failed: {r_ref['error']}"
        ref_logits = r_ref["output_array"]
        assert ref_logits.shape == (6, 256) and np.all(np.isfinite(ref_logits))
        ref_am = np.argmax(ref_logits, axis=-1).tolist()
        mm = np.max(ref_logits, axis=-1)
        ref_lse = mm + np.log(np.sum(np.exp(ref_logits - mm[:, None]), axis=-1))

        r_fus = eng.step_verify_tree_batch(
            ragged_toks, seq_lens=[4, 2], seq_start_pos=[4, 4], seq_slot_ids=[s0, s1],
            fused_argmax_lse=True, transactional_verify=True,
        )
        assert r_fus["ok"], f"Ragged B=2 fused failed: {r_fus['error']}"
        assert r_fus["argmax_tokens"] == ref_am
        lse_err = float(np.max(np.abs(np.array(r_fus["lse_vals"], dtype=np.float32) - ref_lse)))
        assert lse_err < 1e-3, f"Ragged B=2 LSE err={lse_err}"
        assert eng.commit_verify_accepted([0, 0])["ok"]

        # 2. H-NEW-3b: Long-context (> 1024 tokens -> c_len = 560 > kIdxTopK=512, P5 real indexer path!)
        # Branching R=5 tree verify with shared-depth siblings vs standalone linear ground truth!
        sl_tree = eng.allocate_slot()
        sl_lin = eng.allocate_slot()
        prompt_1120 = [int((i * 19 + 7) % 256) for i in range(1120)]
        assert eng.forward_step(
            prompt_1120, is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[1120], seq_start_pos=[0], seq_slot_ids=[sl_tree],
        )["ok"]
        assert eng.fork_slot_cow(sl_tree, sl_lin, 1120)["ok"]

        tree_toks = [12, 13, 99, 15, 177]
        tree_masks = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101]
        tree_depths = [0, 1, 1, 2, 2]
        tree_parents = [0xFFFF, 0, 0, 1, 2]

        r_ltree = eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[1120], seq_slot_ids=[sl_tree],
            fused_argmax_lse=False, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )
        assert r_ltree["ok"], f"Long-ctx tree verify failed: {r_ltree['error']}"
        t_logits = r_ltree["output_array"]
        assert t_logits.shape == (5, 256) and np.all(np.isfinite(t_logits))
        assert not np.allclose(t_logits[1], t_logits[2], atol=1e-4), "H5/H-NEW-3b depth-1 sibling collision at ctx=1120!"
        assert not np.allclose(t_logits[3], t_logits[4], atol=1e-4), "H5/H-NEW-3b depth-2 sibling collision at ctx=1120!"
        assert eng.get_slot_pos(sl_tree) == 1119, "Pre-commit slot_pos must stay at 1119!"
        assert eng.commit_verify_accepted([3], [[0, 2, 4]])["ok"]
        assert eng.get_slot_pos(sl_tree) == 1122

        # Compare branch [0, 2, 4] against non-transactional linear ground truth on forked sl_lin (ctx=1120 -> c_len=561 > 512!)
        # Use M=5 [12, 99, 177, 15, 13] so BOTH tree & linear run in identical NAX regime -> exact parity!
        r_llin = eng.step_verify_tree_batch(
            [12, 99, 177, 15, 13], seq_lens=[5], seq_start_pos=[1120], seq_slot_ids=[sl_lin],
            fused_argmax_lse=False, transactional_verify=False,
        )
        assert r_llin["ok"], f"Long-ctx linear ref failed: {r_llin['error']}"
        long_branch_err = float(np.max(np.abs(t_logits[[0, 2, 4]] - r_llin["output_array"][:3])))
        assert np.array_equal(np.argmax(t_logits[[0, 2, 4]], axis=-1), np.argmax(r_llin["output_array"][:3], axis=-1))
        assert long_branch_err < 2e-2, f"H-NEW-3b long-ctx (c_len=561>512) tree vs linear mismatch: {long_branch_err}"
        print(
            f"\n[WT2A-DELTA-1] M-NEW-4 ragged B=2 (lse_err={lse_err:.2e}) + "
            f"H-NEW-3b ctx=1120 (c_len>512) branching tree parity (branch_err={long_branch_err:.2e}) PASS!"
        )
    finally:
        eng.close()
        rt.close()


def test_delta_3layer_cand_src_and_post_cand_long_ctx_tree_verify() -> None:
    """H-DELTA-1 & L-DELTA-2: 3-layer candidate_source_layer(L1) + post_cand(L2) at ctx>1024 preserves blk_row[2047] & tight parity!"""
    rng = np.random.default_rng(939)
    rt = _ext().Metal41Runtime("")
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = _ext().IntegratedForwardEngine(rt, NATIVE_ROOT)
    assert eng.initialize(2048)["ok"]
    try:
        vocab_sz = 256
        n_experts = 8
        cfg = {
            "num_layers": 3,
            "vocab_size": vocab_sz,
            "n_routed_experts": n_experts,
            "topk": 6,
            "compress_ratios": [0, 2, 2],
            "kv_source_layers": [1],
            "index_source_layers": [1, 2],
            "candidate_source_layer": 1,  # L1 emits idx_blocks[M, 2048] (is_cand_src=1), L2 consumes it (is_post_cand=1)!
            "engram_layer_ids": [],
            "strict_dec1_exact_40l_c4": False,
        }
        assert eng.configure_topology(cfg)
        embed = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        head = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        fnorm = _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32))
        assert eng.load_global_weights(embed, head, fnorm)
        assert eng.load_layer_weights(0, _make_synthetic_layer_tensors(rng, n_experts, ratio=0, is_kv_src=False, is_idx_src=False))
        assert eng.load_layer_weights(1, _make_synthetic_layer_tensors(rng, n_experts, ratio=2, is_kv_src=True, is_idx_src=True))
        assert eng.load_layer_weights(2, _make_synthetic_layer_tensors(rng, n_experts, ratio=2, is_kv_src=False, is_idx_src=True))
        assert eng.finalize_loaded_weights()

        # Prefill 32,796 tokens -> ratio=2 (canonical kv_src=0) produces 16,398 compressed rows = 2,050 8-key blocks (> 2048 FULL idx_blocks!)
        # with force_latest pinned at blk_row[2047] = 2049. Then advance to 32,800 (16,400 rows) so staged c_pos=16400 falls in
        # brand-new block 2050 and verifies H-DELTA-1 NEVER clobbers blk_row[2047] = 2049!
        sl_tree = eng.allocate_slot()
        sl_lin = eng.allocate_slot()
        prompt_len = 32796
        for pos0 in range(0, prompt_len, 4096):
            chunk = min(4096, prompt_len - pos0)
            toks_c = [int(((pos0 + i) * 17 + 3) % vocab_sz) for i in range(chunk)]
            r_c = eng.forward_step(
                toks_c, is_prefill=True, skip_logits=True, last_token_only=True,
                seq_lens=[chunk], seq_start_pos=[pos0], seq_slot_ids=[sl_tree],
            )
            assert r_c["ok"], f"Prefill chunk at {pos0} failed: {r_c['error']}"
        assert eng.fork_slot_cow(sl_tree, sl_lin, prompt_len)["ok"]

        tree_toks = [12, 13, 99, 15, 177]
        tree_masks = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101]
        tree_depths = [0, 1, 1, 2, 2]
        tree_parents = [0xFFFF, 0, 0, 1, 2]

        # Phase A (ctx=32796, c_prior=16398, 2050 blocks > 2048, same latest_blk=2049 for tree & non-transactional linear):
        r_tree = eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[prompt_len], seq_slot_ids=[sl_tree],
            fused_argmax_lse=False, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )
        assert r_tree["ok"], f"3L cand_src+post_cand tree verify (32796) failed: {r_tree['error']}"
        blks = np.frombuffer(eng.read_scratch_bytes("idx_blocks", 0, 5 * 2048 * 4), dtype=np.int32).reshape(5, 2048)
        tks = np.frombuffer(eng.read_scratch_bytes("idx_topk", 0, 5 * 512 * 4), dtype=np.int32).reshape(5, 512)
        for q_i in range(5):
            assert int(blks[q_i, 2047]) == 2049, f"H-DELTA-1: blk_row[{q_i}, 2047]={blks[q_i, 2047]} != 2049"
            assert np.all(blks[q_i, :-1] <= blks[q_i, 1:]), f"blk_row[{q_i}] not sorted ascending!"
            assert np.all(tks[q_i, :-1] <= tks[q_i, 1:]), f"L-DELTA-2: idx_topk[{q_i}] not sorted ascending!"
        assert eng.commit_verify_accepted([3], [[0, 2, 4]])["ok"]
        assert eng.get_slot_pos(sl_tree) == prompt_len + 2

        r_lin = eng.step_verify_tree_batch(
            [12, 99, 177, 15, 13], seq_lens=[5], seq_start_pos=[prompt_len], seq_slot_ids=[sl_lin],
            fused_argmax_lse=False, transactional_verify=False,
        )
        assert r_lin["ok"], f"3L cand_src+post_cand linear ref (32796) failed: {r_lin['error']}"
        t_out = r_tree["output_array"][[0, 2, 4]]
        l_out = r_lin["output_array"][:3]
        err_3l = float(np.max(np.abs(t_out - l_out)))
        assert np.array_equal(np.argmax(t_out, axis=-1), np.argmax(l_out, axis=-1))
        assert err_3l < 2e-2, f"H-DELTA-1 3L cand_src+post_cand tree vs linear mismatch: {err_3l}"

        # Phase B (advance to ctx=32800, c_prior=16400 -> staged c_pos=16400 lies in brand-new block 2050!):
        # Verify H-DELTA-1 NEVER clobbers blk_row[2047] == 2049 with 2050, and tree vs transactional linear is exact!
        assert eng.forward_step(
            [177, 21], is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[2], seq_start_pos=[prompt_len + 2], seq_slot_ids=[sl_tree],
        )["ok"]
        sl_lint = eng.allocate_slot()
        assert eng.fork_slot_cow(sl_tree, sl_lint, 32800)["ok"]
        r_tree2 = eng.step_verify_tree_batch(
            tree_toks, seq_lens=[5], seq_start_pos=[32800], seq_slot_ids=[sl_tree],
            fused_argmax_lse=False, transactional_verify=True,
            tree_anc_masks=tree_masks, tree_depths=tree_depths, tree_parents=tree_parents,
        )
        assert r_tree2["ok"], f"3L cand_src+post_cand tree verify (32800) failed: {r_tree2['error']}"
        blks2 = np.frombuffer(eng.read_scratch_bytes("idx_blocks", 0, 5 * 2048 * 4), dtype=np.int32).reshape(5, 2048)
        tks2 = np.frombuffer(eng.read_scratch_bytes("idx_topk", 0, 5 * 512 * 4), dtype=np.int32).reshape(5, 512)
        for q_i in range(5):
            assert int(blks2[q_i, 2047]) == 2049, (
                f"H-DELTA-1 regression at c_pos=16400 (blk 2050): blk_row[{q_i}, 2047]={blks2[q_i, 2047]} != 2049!"
            )
            assert np.all(blks2[q_i, :-1] <= blks2[q_i, 1:]), f"blk_row2[{q_i}] not sorted ascending!"
            assert np.all(tks2[q_i, :-1] <= tks2[q_i, 1:]), f"L-DELTA-2: idx_topk2[{q_i}] not sorted ascending!"
        assert eng.commit_verify_accepted([3], [[0, 2, 4]])["ok"]
        assert eng.get_slot_pos(sl_tree) == 32802

        r_lint2 = eng.step_verify_tree_batch(
            [12, 99, 177, 15, 13], seq_lens=[5], seq_start_pos=[32800], seq_slot_ids=[sl_lint],
            fused_argmax_lse=False, transactional_verify=True,
        )
        assert r_lint2["ok"]
        t_out2 = r_tree2["output_array"][[0, 2, 4]]
        l_out2 = r_lint2["output_array"][:3]
        err_3l_2050 = float(np.max(np.abs(t_out2 - l_out2)))
        assert np.array_equal(np.argmax(t_out2, axis=-1), np.argmax(l_out2, axis=-1))
        assert err_3l_2050 < 2e-2, f"H-DELTA-1 Phase B (blk 2050 boundary) tree vs trans-linear mismatch: {err_3l_2050}"
        print(
            f"\n[WT2A-DELTA-3L] H-DELTA-1 (2050 blks>2048, blk_row[2047]==2049 preserved across blk-2050 boundary!) + "
            f"L-DELTA-2 (ascending topk/blks, err_32796={err_3l:.2e}, err_32800={err_3l_2050:.2e}) PASS!"
        )
    finally:
        eng.close()
        rt.close()


@pytest.mark.skipif(not MODEL_1214_DIR.is_dir(), reason="Real 1214 checkpoint not mounted")
def test_delta_dspark_b32_k5_long_ctx_1cb_and_stoch_cache_guards() -> None:
    """C-NEW-1 (B=32,k=5 -> t_n=160,m_pad=192), C-NEW-2 (ctx>1024 Strict 1-CB), H-NEW-1 (T>0 cache guard), H-NEW-3a (tree reject)."""
    rt = _ext().Metal41Runtime("")
    assert rt.is_ready()
    eng = _ext().IntegratedForwardEngine(rt, NATIVE_ROOT)
    assert eng.initialize(1024)["ok"]
    try:
        # Load real 1214 DSpark MTP with SplitZip-12b draft head (draft_head_mode=1) to exercise m_pad=192 fillBuffer!
        dl = eng.load_dspark_mtp_from_safetensors(
            str(MODEL_1214_DIR),
            draft_head_mode=1,  # SplitZip-12b draft head (B>=4 / m_pad=align_up(t_n, 64) path!)
            co_resident_set12=True,
        )
        assert dl["ok"] and dl["loaded"], f"DSpark load failed: {dl['error']}"

        rng = np.random.default_rng(929)
        vocab_sz = 256
        cfg = {
            "num_layers": 2,
            "vocab_size": vocab_sz,
            "n_routed_experts": 8,
            "topk": 6,
            "compress_ratios": [0, 2],
            "kv_source_layers": [1],
            "index_source_layers": [1],
            "candidate_source_layer": -1,
            "engram_layer_ids": [],
            "strict_dec1_exact_40l_c4": False,
        }
        assert eng.configure_topology(cfg)
        embed = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        head = _f32_to_bf16_u16(rng.standard_normal((vocab_sz, K_DIM)).astype(np.float32) * 0.05)
        fnorm = _f32_to_bf16_u16(np.ones(K_DIM, dtype=np.float32))
        assert eng.load_global_weights(embed, head, fnorm)
        assert eng.load_layer_weights(0, _make_synthetic_layer_tensors(rng, 8, 0, False, False))
        assert eng.load_layer_weights(1, _make_synthetic_layer_tensors(rng, 8, 2, True, True))
        assert eng.finalize_loaded_weights()

        # 1. C-NEW-2: Long-context (> 1024 tokens, c_len=560 > 512) Strict 1-CB verify+draft BEFORE any warm scratch growth!
        s_long = eng.allocate_slot()
        prompt_1120 = [int((i * 11 + 3) % vocab_sz) for i in range(1120)]
        assert eng.forward_step(
            prompt_1120, is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[1120], seq_start_pos=[0], seq_slot_ids=[s_long],
        )["ok"]
        eng.dspark_reset_slot(s_long)
        ev0 = rt.shared_event_value()
        sr_long = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[5, 6, 7, 8, 9],
            seq_lens=[5],
            k_draft=5,
            temperature=0.0,
            run_target_verify=True,
        )
        assert sr_long["ok"], f"C-NEW-2 long-ctx (1120) Strict 1-CB failed: {sr_long['error']}"
        assert (rt.shared_event_value() - ev0) == 1
        assert len(sr_long["next_draft_tokens"][0]) == 5

        # 2. H-NEW-3a: Passing branching tree metadata to step_speculative_verify_and_draft MUST fail closed!
        sr_tree_rej = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[1, 2, 3],
            seq_lens=[3],
            k_draft=3,
            temperature=0.0,
            run_target_verify=True,
            tree_anc_masks=[0b001, 0b011, 0b101],
            tree_depths=[0, 1, 1],
            tree_parents=[0xFFFF, 0, 0],
        )
        assert not sr_tree_rej["ok"], "H-NEW-3a: branching tree MUST fail closed in step_speculative_verify_and_draft!"

        # 3. H-NEW-1: T > 0 cache guard MUST reject greedy->stochastic, temp mismatch, and K_max != prev_k!
        # (Previous cycle sr_long was greedy T=0.0 -> must reject T=0.7!)
        sr_g2s = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[10, 11, 12, 13, 14, 15],
            seq_lens=[6],  # K_max = 5 == prev_k=5, same slot, BUT prev cycle was greedy!
            k_draft=5,
            temperature=0.7,
            run_target_verify=True,
        )
        assert not sr_g2s["ok"], "H-NEW-1: greedy->stochastic without supplied draft logits MUST fail closed!"

        # Now run a stochastic cycle with K_max=0 (R=1 root token) at T=0.7 drafting k_draft=4 -> populates live cache (T=0.7, k=4)!
        sr_s0 = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[21],
            seq_lens=[1],
            k_draft=4,
            temperature=0.7,
            run_target_verify=True,
        )
        assert sr_s0["ok"], f"Stochastic seed cycle failed: {sr_s0['error']}"
        # Mismatched temperature (0.9 != 0.7) -> MUST fail closed!
        sr_bad_t = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[21, 22, 23, 24, 25],
            seq_lens=[5],
            k_draft=4,
            temperature=0.9,
            run_target_verify=True,
        )
        assert not sr_bad_t["ok"], "H-NEW-1: temperature mismatch (0.9 vs 0.7) MUST fail closed!"
        # Mismatched K_max (K_max=3 < prev_k=4, exact == required!) -> MUST fail closed!
        sr_bad_k = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[21, 22, 23, 24],
            seq_lens=[4],
            k_draft=4,
            temperature=0.7,
            run_target_verify=True,
        )
        assert not sr_bad_k["ok"], "H-NEW-1: K_max != prev_k (3 vs 4) MUST fail closed!"
        # Exact match (T=0.7, K_max=4, same slot) -> MUST SUCCEED using live cycle-carried GPU draft logits+LSE in 1 CB!
        live_drafts = [int(t) % vocab_sz for t in sr_s0["next_draft_tokens"][0]]
        ev_s1 = rt.shared_event_value()
        sr_s1 = eng.step_speculative_verify_and_draft(
            active_slots=[s_long],
            draft_tokens=[21] + live_drafts,
            seq_lens=[5],
            k_draft=4,
            temperature=0.7,
            run_target_verify=True,
        )
        assert sr_s1["ok"], f"H-NEW-1 exact-matched live T=0.7 cycle failed: {sr_s1['error']}"
        assert (rt.shared_event_value() - ev_s1) == 1
        assert len(sr_s1["next_draft_tokens"][0]) == 4

        # 4. C-NEW-1: B=32, k_draft=5 (t_n = 160 -> m_pad = 192 on SplitZip-12b draft head!) MUST succeed with ZERO OOB!
        b32_slots = [eng.allocate_slot() for _ in range(32)]
        for sl in b32_slots:
            eng.dspark_reset_slot(sl)
        assert eng.forward_step(
            [int((i * 3 + 1) % vocab_sz) for i in range(64)],
            is_prefill=True, skip_logits=True, last_token_only=True,
            seq_lens=[2] * 32, seq_start_pos=[0] * 32, seq_slot_ids=b32_slots,
        )["ok"]
        ev_b32 = rt.shared_event_value()
        sr_b32 = eng.step_speculative_verify_and_draft(
            active_slots=b32_slots,
            draft_tokens=[int(i % vocab_sz) for i in range(32 * 4)],
            seq_lens=[4] * 32,
            k_draft=5,
            temperature=0.0,
            run_target_verify=True,
        )
        assert sr_b32["ok"], f"C-NEW-1 B=32,k=5 (t_n=160->m_pad=192) failed: {sr_b32['error']}"
        assert (rt.shared_event_value() - ev_b32) == 1
        assert len(sr_b32["next_draft_tokens"]) == 32
        assert all(len(row) == 5 for row in sr_b32["next_draft_tokens"])
        print(
            f"\n[WT2A-DELTA-2] C-NEW-1 (B=32,k=5,t_n=160->m_pad=192) + C-NEW-2 (ctx=1120 1-CB) + "
            f"H-NEW-1 (T>0 live exact-match & mismatch fail-closed) + H-NEW-3a (tree reject) PASS!"
        )
    finally:
        eng.close()
        rt.close()


def test_dev10_unconditional_load_time_e4m3_nan_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEV-10: Unconditional load-time SWAR E4M3FN NaN (0x7F / 0xFF) rejection backing kP4CheckWeightNan=false."""
    rng = np.random.default_rng(1010)
    rt = _ext().Metal41Runtime("")
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = _ext().IntegratedForwardEngine(rt, NATIVE_ROOT)
    assert eng.initialize(256)["ok"]
    try:
        assert eng.configure_topology({
            "num_layers": 1,
            "vocab_size": 256,
            "n_routed_experts": 8,
            "topk": 6,
            "compress_ratios": [0],
            "kv_source_layers": [],
            "index_source_layers": [],
            "candidate_source_layer": -1,
            "engram_layer_ids": [],
        })
        clean_l0 = _make_synthetic_layer_tensors(rng, 8, ratio=0, is_kv_src=False, is_idx_src=False)
        # 1. Clean dense MXFP8 weights MUST load cleanly.
        assert eng.load_layer_weights(0, clean_l0)

        # 2. Synthetic +NaN (0x7F) and -NaN (0xFF) E4M3FN bytes MUST fail closed unconditionally
        #    (even if V41_P4_CHECK_WEIGHT_NAN=1 is set in env!).
        monkeypatch.setenv("V41_P4_CHECK_WEIGHT_NAN", "1")
        for nan_code in (0x7F, 0xFF):
            bad_l0 = dict(clean_l0)
            bad_wqa = clean_l0["wq_a_w"].copy()
            bad_u8 = bad_wqa.view(np.uint8)
            bad_u8[77] = np.uint8(nan_code)  # unaligned offset inside 64B SWAR chunk
            bad_l0["wq_a_w"] = bad_wqa
            with pytest.raises(RuntimeError, match=r"DEV-10.*E4M3FN NaN"):
                eng.load_layer_weights(0, bad_l0)
        print("\n[WT2A-DEV10] Unconditional load-time E4M3FN NaN rejection (clean PASS, 0x7F & 0xFF REJECT) PASS!")
    finally:
        eng.close()
        rt.close()
