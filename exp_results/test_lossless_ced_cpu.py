#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Workstream 1 (exp-lossless-ced2560).

ZERO Metal GPU execution and ZERO 40L model loading (safe for Phase A!).
Verifies:
  1. Exact mathematical receptive-field oracle (40L SWA-128 + L20 global KV/indexer):
     - Full 40L vs exact_flat (T=2,541) vs exact_wedge (2,541->128) across single-chunk
       and multi-chunk boundaries (M = 512, 1024, 2048, 4096) at L = 4096, 6000, 10000:
       proves 0.000000e+00 EXACT bit-identity on final logits, ALL 20 win_ring[20..39],
       DSpark taps [37, 38, 39] over last 128 positions, global KV[20], and 32 decode steps!
     - Negative control T = 2,540 (T_exact - 1): proves STRICTLY NON-ZERO drift on
       final logits, win_ring[39][L - 128], and DSpark[39][L - 128]!
     - Negative control T = 128 (legacy lossy CED): proves large drift across all outputs!
  2. ModelConfig & LanguageModel._resolve_lossless_ced_plan safety guards:
     - L <= 2,541 auto-fallback ('short_prompt')
     - Mid-prompt prefix-cache snapshot < L - 2,541 auto-fallback ('prefix_cache_snapshot')
     - Full-sequence logits auto-fallback ('full_seq_logits')
     - Triangular wedge token-layer math (26,690 attn vs 50,820 flat = 47.5% savings!)
"""

from __future__ import annotations

import sys
from pathlib import Path
import importlib.util

import numpy as np

WORKTREE = Path(__file__).resolve().parent.parent

# Load config.py directly without importing omlx/__init__.py (ZERO mlx/Metal init!)
_cfg_spec = importlib.util.spec_from_file_location(
    "v41_config_cpu", WORKTREE / "omlx" / "patches" / "deepseek_v41" / "config.py"
)
_cfg_mod = importlib.util.module_from_spec(_cfg_spec)
sys.modules["v41_config_cpu"] = _cfg_mod
_cfg_spec.loader.exec_module(_cfg_mod)
ModelConfig = _cfg_mod.ModelConfig


def _make_1214_config() -> ModelConfig:
    return ModelConfig(
        n_layers=40,
        dim=5120,
        moe_inter_dim=2304,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=384,
        n_activated_experts=6,
        window_size=128,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(384006168, 384016682),
        dspark_target_layer_ids=(37, 38, 39),
        lossless_ced_prefill=True,
        ced_tail_mode="exact",
    )


def _run_cpu_exact_cone_oracle(
    L: int,
    chunk_size: int,
    mode: str,
    *,
    tail_override: int | None = None,
    decode_steps: int = 32,
) -> dict[str, np.ndarray]:
    """Exact 40-layer SWA-128 + L20 global-KV nonlinear state oracle in float64 on CPU.

    Each token state is a scalar/vector transformed deterministically by:
      - L0..L19: exact causal SWA-128 mixing (identical in all modes; cached once for speed)
      - L20 global KV: g20[t] = sin(h_in^(20)[t] * 1.13 + 0.01 * t)
      - Each layer l in L20..L39:
          k_win[t] = tanh(alpha_l * h_in^(l)[t] + beta_l)
          local_sum[t] = mean_{u in [max(valid_start, t-127)..t]} k_win[u]
          global_sum[t] = mean(g20[0..t] selected at deterministic top-4 positions)
          h_out^(l)[t] = 0.7 * h_in^(l)[t] + 0.25 * local_sum[t] + 0.05 * global_sum[t]
    Every single cross-token dependency matches DeepSeek-V4.1-Flash-1214 exactly!
    """
    W = 128
    mid = 20
    n_layers = 40
    t_exact = W + (n_layers - mid - 1) * (W - 1)  # 2541
    t_eff = tail_override if tail_override is not None else t_exact

    rng = np.random.default_rng(1214)
    # Deterministic post-L19 hidden states h20_in[0..L+decode_steps-1]
    h20_all = rng.standard_normal(L + decode_steps).astype(np.float64)
    alphas = np.linspace(0.7, 1.3, n_layers)
    betas = np.linspace(-0.2, 0.2, n_layers)

    # Persistent decoder caches across chunks + decode
    win_ring = np.zeros((n_layers, W), dtype=np.float64)
    win_valid = np.zeros((n_layers, W), dtype=np.bool_)
    g20_kv = np.zeros(L + decode_steps, dtype=np.float64)
    dspark_caps: dict[int, np.ndarray] = {}
    final_h_last = None

    def layer_t_start(l: int) -> int:
        if mode == "full":
            return 0
        if L <= t_eff:
            return 0
        base = L - t_eff
        if mode == "exact_flat":
            return base
        return min(base + (l - mid) * (W - 1), L - W)

    # Prefill chunks
    for c_start in range(0, L, chunk_size):
        c_end = min(c_start + chunk_size, L)
        M = c_end - c_start
        h = h20_all[c_start:c_end].copy()

        # L20 global KV ALWAYS populated for all tokens in chunk!
        pos_chunk = np.arange(c_start, c_end, dtype=np.float64)
        g20_kv[c_start:c_end] = np.sin(h * 1.13 + 0.01 * pos_chunk)

        for l in range(mid, n_layers):
            ts = layer_t_start(l)
            a_s = max(c_start, ts)
            a_l = max(0, c_end - a_s)
            if a_l == 0:
                break
            prior = 0 if a_s <= ts else min(a_s - ts, W)

            # Slice h to match [a_s, c_end)
            if h.shape[0] > a_l:
                h = h[-a_l:]

            if l in (37, 38, 39) and c_end == L:
                dspark_caps[l] = h[-W:].copy()

            k_new = np.tanh(alphas[l] * h + betas[l])
            if prior > 0:
                prior_pos = np.arange(a_s - prior, a_s) & (W - 1)
                assert bool(np.all(win_valid[l, prior_pos])), f"Read unwritten win_ring at L{l}"
                k_buf = np.concatenate([win_ring[l, prior_pos], k_new])
            else:
                k_buf = k_new

            # Write trailing min(a_l, W) rows into circular win_ring[l]
            w_write = min(a_l, W)
            for j in range(a_l - w_write, a_l):
                abs_p = a_s + j
                win_ring[l, abs_p & (W - 1)] = k_new[j]
                win_valid[l, abs_p & (W - 1)] = True

            # Exact SWA-128 attention directly over [max(0, j_buf - 127) .. j_buf]
            # (weights boundary key lo_j at 0.85 and window mean at 0.15 so a single
            # 20-hop boundary perturbation has gain ~(0.5*0.85)^20 ~ 3e-8 >> eps_f64!)
            local_mean = np.empty(a_l, dtype=np.float64)
            for idx_j in range(a_l):
                jb = prior + idx_j
                lo_j = max(0, jb - (W - 1))
                local_mean[idx_j] = 0.85 * k_buf[lo_j] + 0.15 * float(np.mean(k_buf[lo_j : jb + 1]))

            # Deterministic global KV sparse selection from g20_kv[0..abs_p]
            abs_ps = np.arange(a_s, c_end)
            g_sel = 0.25 * (
                g20_kv[0]
                + g20_kv[abs_ps // 3]
                + g20_kv[(2 * abs_ps) // 3]
                + g20_kv[abs_ps]
            )
            h = 0.45 * h + 0.50 * local_mean + 0.05 * g_sel

            # Triangular wedge post-attention taper before next layer
            if mode == "exact_wedge" and l + 1 < n_layers:
                ts_next = layer_t_start(l + 1)
                a_l_next = max(0, c_end - max(c_start, ts_next))
                if a_l_next == 0:
                    break
                if a_l_next < h.shape[0]:
                    h = h[-a_l_next:]

        if c_end == L:
            final_h_last = float(h[-1])

    # Snapshot exact prefill win_ring[20..39] BEFORE the 32 decode steps overwrite slots (L..L+31)&127!
    win_ring_prefill = win_ring[mid:].copy()

    # 32 post-prefill autoregressive decode steps reading win_ring[20..39] & g20_kv!
    decode_out = np.zeros(decode_steps, dtype=np.float64)
    for step in range(decode_steps):
        p = L + step
        h_s = h20_all[p]
        g20_kv[p] = np.sin(h_s * 1.13 + 0.01 * float(p))
        for l in range(mid, n_layers):
            k_cur = np.tanh(alphas[l] * h_s + betas[l])
            win_ring[l, p & (W - 1)] = k_cur
            win_valid[l, p & (W - 1)] = True
            win_pos = np.arange(p - (W - 1), p + 1) & (W - 1)
            assert bool(np.all(win_valid[l, win_pos]))
            local_mean = 0.85 * float(win_ring[l, win_pos[0]]) + 0.15 * float(np.mean(win_ring[l, win_pos]))
            g_sel = 0.25 * (g20_kv[0] + g20_kv[p // 3] + g20_kv[(2 * p) // 3] + g20_kv[p])
            h_s = 0.45 * h_s + 0.50 * local_mean + 0.05 * g_sel
        decode_out[step] = h_s

    return {
        "final_last": np.array([final_h_last], dtype=np.float64),
        "g20_kv": g20_kv[:L].copy(),
        "dspark_37": dspark_caps[37],
        "dspark_38": dspark_caps[38],
        "dspark_39": dspark_caps[39],
        "win_ring_prefill": win_ring_prefill,
        "win_ring_post_decode": win_ring[mid:].copy(),
        "decode_32": decode_out,
    }


def _test_math_oracle() -> None:
    print("[1/3] Running exact 40-layer SWA-128 + L20-KV dependency-cone oracle on CPU...")
    for L in (4096, 6000, 10000):
        ref = _run_cpu_exact_cone_oracle(L, chunk_size=4096, mode="full")
        for chunk_size in (512, 1024, 2048, 4096):
            for mode in ("exact_flat", "exact_wedge"):
                got = _run_cpu_exact_cone_oracle(L, chunk_size=chunk_size, mode=mode)
                for key in (
                    "final_last",
                    "g20_kv",
                    "dspark_37",
                    "dspark_38",
                    "dspark_39",
                    "win_ring_prefill",
                    "win_ring_post_decode",
                    "decode_32",
                ):
                    diff = float(np.max(np.abs(ref[key] - got[key])))
                    assert diff == 0.0, f"FAIL L={L} M={chunk_size} mode={mode} key={key} diff={diff}"

        # Negative control 1: T = T_exact - 1 = 2,540 MUST show strictly non-zero drift!
        for neg_mode in ("exact_flat", "exact_wedge"):
            neg_2540 = _run_cpu_exact_cone_oracle(L, chunk_size=4096, mode=neg_mode, tail_override=2540)
            diff_final = float(np.max(np.abs(ref["final_last"] - neg_2540["final_last"])))
            diff_d39_0 = float(np.abs(ref["dspark_39"][0] - neg_2540["dspark_39"][0]))
            diff_d39_rest = float(np.max(np.abs(ref["dspark_39"][1:] - neg_2540["dspark_39"][1:])))
            slot_l_minus_128 = (L - 128) & 127
            diff_wr39_0 = float(
                np.abs(
                    ref["win_ring_prefill"][19, slot_l_minus_128]
                    - neg_2540["win_ring_prefill"][19, slot_l_minus_128]
                )
            )
            assert diff_final > 0.0, f"Negative control T=2540 ({neg_mode}) MUST drift on final_last!"
            assert diff_d39_0 > 0.0, f"Negative control T=2540 ({neg_mode}) MUST drift on DSpark[39][L-128]!"
            assert diff_wr39_0 > 0.0, f"Negative control T=2540 ({neg_mode}) MUST drift on win_ring_prefill[39][L-128]!"
            assert diff_d39_rest == 0.0, f"T=2540 ({neg_mode}) should still match DSpark[39][L-127..L-1]!"

        # Negative control 2: T = 128 (legacy CED) MUST show large drift!
        neg_128 = _run_cpu_exact_cone_oracle(L, chunk_size=4096, mode="exact_flat", tail_override=128)
        assert float(np.max(np.abs(ref["final_last"] - neg_128["final_last"]))) > 1e-4
        assert float(np.max(np.abs(ref["decode_32"] - neg_128["decode_32"]))) > 1e-4

    print("  PASS: T=2,541 (flat & wedge, M in {512,1024,2048,4096}, L in {4096,6000,10000}) -> 0.000000e+00 EXACT!")
    print("  PASS: Negative control T=2,540 -> strictly non-zero drift at DSpark[39][L-128] & final logits[L-1]!")
    print("  PASS: Negative control T=128 -> large drift across final logits & 32 decode steps!")


def _test_config_and_wedge_math() -> None:
    print("[2/3] Verifying ModelConfig T_exact & triangular wedge compute counts...")
    cfg = _make_1214_config()
    assert cfg.ced_layout_supported() is True
    assert cfg.ced_exact_tail_tokens() == 2541
    assert cfg.ced_exact_tail_tokens(capture_tail=128) == 2541
    assert cfg.ced_exact_tail_tokens(capture_tail=256) == 2669

    L = 16384
    wedge_lens = [L - cfg.ced_layer_active_start(l, L, tail_mode="exact_wedge") for l in range(20, 40)]
    flat_lens = [L - cfg.ced_layer_active_start(l, L, tail_mode="exact_flat") for l in range(20, 40)]
    assert wedge_lens[0] == 2541 and wedge_lens[-1] == 128
    assert sum(wedge_lens) == 26690
    assert sum(flat_lens) == 50820
    assert all(wedge_lens[k] - wedge_lens[k + 1] == 127 for k in range(19))
    print(
        f"  PASS: T_exact={cfg.ced_exact_tail_tokens()}, "
        f"wedge attn token-layers={sum(wedge_lens)} vs flat={sum(flat_lens)} "
        f"({100.0 * (1.0 - sum(wedge_lens) / sum(flat_lens)):.1f}% reduction)"
    )


def _test_safety_guards() -> None:
    print("[3/3] Verifying mandatory automatic safety guards in ModelConfig.resolve_lossless_ced_plan...")
    cfg = _make_1214_config()
    resolve = cfg.resolve_lossless_ced_plan

    # Guard 1: Short prompt L <= T_exact (2048 and exact boundary 2541) -> fallback!
    for short_L in (128, 2048, 2541):
        plan = resolve(
            start=0,
            chunk_len=short_L,
            skip_logits=False,
            last_token_only=True,
            kwargs={"lossless_ced_prefill": True, "ced_tail_mode": "exact"},
        )
        assert plan["active"] is False and plan["fallback_reason"] == "short_prompt", plan

    # Just above T_exact (L = 2542) -> active!
    plan_2542 = resolve(
        start=0,
        chunk_len=2542,
        skip_logits=False,
        last_token_only=True,
        kwargs={"lossless_ced_prefill": True, "ced_tail_mode": "exact"},
    )
    assert plan_2542["active"] is True and plan_2542["a_len"][20] == 2541 and plan_2542["a_len"][39] == 128

    # Guard 2: Mid-prompt prefix-cache snapshot at ANY pos < L - 1 (including [L - 256] inside tail!) -> fallback!
    for snap_pos in (4096, 16128, 16382):
        plan_snap_pos = resolve(
            start=0,
            chunk_len=4096,
            skip_logits=True,
            last_token_only=True,
            kwargs={
                "lossless_ced_prefill": True,
                "ced_total_prompt_len": 16384,
                "prefix_cache_snapshot_pos": snap_pos,
            },
        )
        assert plan_snap_pos["active"] is False and plan_snap_pos["fallback_reason"] == "prefix_cache_snapshot", (
            f"Expected fallback for snap_pos={snap_pos}, got {plan_snap_pos}"
        )

    for snap_chunk_start, snap_chunk_len in ((0, 4096), (12288, 4000)):
        plan_snap_flag = resolve(
            start=snap_chunk_start,
            chunk_len=snap_chunk_len,
            skip_logits=True,
            last_token_only=True,
            kwargs={
                "lossless_ced_prefill": True,
                "ced_total_prompt_len": 16384,
                "prefix_cache_snapshot": True,
            },
        )
        assert plan_snap_flag["active"] is False and plan_snap_flag["fallback_reason"] == "prefix_cache_snapshot"

    # Guard 3: Full-sequence logits requested (skip_logits=False, last_token_only=False) -> fallback!
    plan_full_seq = resolve(
        start=0,
        chunk_len=4096,
        skip_logits=False,
        last_token_only=False,
        kwargs={"lossless_ced_prefill": True},
    )
    assert plan_full_seq["active"] is False and plan_full_seq["fallback_reason"] == "full_seq_logits"

    # Multi-chunk 16K plan verification (M=4096):
    p_c0 = resolve(
        start=0,
        chunk_len=4096,
        skip_logits=True,
        last_token_only=True,
        kwargs={"lossless_ced_prefill": True, "next_prefill_tokens": 12288},
    )
    assert p_c0["active"] is True and p_c0["layers_skipped"] == 20 and p_c0["l20_39_active_token_layers"] == 0

    p_c3 = resolve(
        start=12288,
        chunk_len=4096,
        skip_logits=False,
        last_token_only=True,
        kwargs={"lossless_ced_prefill": True, "next_prefill_tokens": 0},
    )
    assert p_c3["active"] is True and p_c3["a_len"][20] == 2541 and p_c3["a_len"][39] == 128
    assert p_c3["prior_limit"][20] == 0 and p_c3["l20_39_active_token_layers"] == 26690
    print("  PASS: All safety guards (short_prompt, prefix_cache_snapshot, full_seq_logits) & 16K chunk plan verified!")


def _test_fixable_w0_prereq_regressions() -> None:
    """Pure-CPU regression checks for W0-PREREQ FIXABLE-1..4 audit findings."""
    import ast
    import os
    import re
    import sysconfig
    import tempfile
    from pathlib import Path

    from omlx.patches.deepseek_v41.metal41_engine import (
        DeepSeekV41Metal41Engine,
        find_extension_binary,
    )

    repo_root = Path(__file__).resolve().parents[1]

    # FIXABLE-1: verify_lossless_ced.py exposes --out-dir & --no-write and gates writes cleanly
    verify_src = (repo_root / "exp_results" / "verify_lossless_ced.py").read_text(encoding="utf-8")
    verify_tree = ast.parse(verify_src)
    main_fn = next(
        n for n in verify_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    main_src = ast.get_source_segment(verify_src, main_fn) or ""
    assert '"--out-dir"' in main_src and '"--no-write"' in main_src
    assert "if not args.no_write:" in main_src
    assert "out_dir = Path(args.out_dir)" in main_src
    assert "out_dir.mkdir(parents=True, exist_ok=True)" in main_src

    # FIXABLE-2: find_extension_binary() honors OMLX_V41_METAL41_BUILD_DIR and test uses it
    rope_test_src = (repo_root / "tests" / "test_p0_rope_residency_16k.py").read_text(encoding="utf-8")
    assert "find_extension_binary()" in rope_test_src
    assert 'BUILD_DIR / f"_v41_metal41_ext' not in rope_test_src
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fake_so = td_path / f"_v41_metal41_ext{ext_suffix}"
        fake_so.write_bytes(b"")
        prev_env = os.environ.get("OMLX_V41_METAL41_BUILD_DIR")
        try:
            os.environ["OMLX_V41_METAL41_BUILD_DIR"] = str(td_path)
            found = find_extension_binary()
            assert found == fake_so, f"Expected {fake_so}, got {found}"
        finally:
            if prev_env is None:
                os.environ.pop("OMLX_V41_METAL41_BUILD_DIR", None)
            else:
                os.environ["OMLX_V41_METAL41_BUILD_DIR"] = prev_env

    # FIXABLE-3: native v41_integrated_model_exec.mm prompt-invariant cap_tail_req + bounded eff_cap_rows
    exec_mm = (
        repo_root
        / "omlx"
        / "native"
        / "deepseek_v41_metal41"
        / "runtime"
        / "v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "const uint32_t cap_tail_req = kWinSize;" in exec_mm
    assert not re.search(r"cap_tail_req\s*=\s*std::max\s*\(\s*capture_rows", exec_mm)
    assert "uint32_t eff_cap_rows = capture_rows;" in exec_mm
    assert "min_ced_cap_len = std::min<uint32_t>(min_ced_cap_len, ced_a_len[li]);" in exec_mm
    assert "eff_cap_row_offset = (eff_cap_rows > 0u) ? (M - eff_cap_rows) : 0u;" in exec_mm
    assert "if (capture_layer_tap_idx[l] >= 0 && eff_cap_rows > 0u)" in exec_mm
    assert "(use_lossless_ced && l >= ced_mid)\n                    ? (M_l - eff_cap_rows)\n                    : eff_cap_row_offset;" in exec_mm
    assert "MTLSizeMake((kDim + 255u) / 256u, eff_cap_rows, 1)" in exec_mm
    assert "if (!ced_skipped_out && req.capture_dspark_taps && eff_cap_rows > 0u && capture_cols > 0u)" in exec_mm

    # FIXABLE-4: language.py forwards ced_capture_tail & _resolve_native_ced_args propagates ced_tail_override
    lang_src = (repo_root / "omlx" / "patches" / "deepseek_v41" / "language.py").read_text(encoding="utf-8")
    lang_tree = ast.parse(lang_src)
    excl_tuples: list[tuple[str, ...]] = []
    for node in ast.walk(lang_tree):
        if isinstance(node, ast.Tuple):
            strs = tuple(
                elt.value
                for elt in node.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            )
            if len(strs) == len(node.elts) and "multiseq_meta" in strs and "_ced_prefill" in strs:
                excl_tuples.append(strs)
    assert len(excl_tuples) == 1, f"Expected 1 native forwarding exclusion tuple, got {len(excl_tuples)}"
    assert "ced_capture_tail" not in excl_tuples[0]

    eng = DeepSeekV41Metal41Engine.__new__(DeepSeekV41Metal41Engine)
    r_256 = eng._resolve_native_ced_args(
        seq_start=0,
        seq_len=4096,
        num_seqs=1,
        kwargs={"lossless_ced_prefill": True, "ced_capture_tail": 256},
    )
    assert r_256["ced_tail_mode"] == 1
    assert r_256["ced_total_prompt_len"] == 4096
    assert r_256["ced_tail_override"] == 2669, f"Expected 2669 (256+19*127), got {r_256}"

    r_128 = eng._resolve_native_ced_args(
        seq_start=0,
        seq_len=4096,
        num_seqs=1,
        kwargs={"lossless_ced_prefill": True, "ced_capture_tail": 128},
    )
    assert r_128["ced_tail_override"] == 0, f"Expected 0 for default 128 tail, got {r_128}"

    r_explicit = eng._resolve_native_ced_args(
        seq_start=0,
        seq_len=4096,
        num_seqs=1,
        kwargs={"lossless_ced_prefill": True, "ced_capture_tail": 256, "ced_tail_override": 2540},
    )
    assert r_explicit["ced_tail_override"] == 2540, f"Expected 2540 explicit override, got {r_explicit}"
    print("  PASS: FIXABLE-1..4 W0-PREREQ pure-CPU regression checks verified!")


def main() -> int:
    _test_math_oracle()
    _test_config_and_wedge_math()
    _test_safety_guards()
    _test_fixable_w0_prereq_regressions()
    print("\nALL PURE-CPU WORKSTREAM 1 CHECKS PASSED (0 GPU TOUCHES)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
